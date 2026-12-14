"""The initial state is evidence, not a new seed or an automatic novelty verdict."""
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import auto_idea as app
from autoidea.discovery import compare_candidates
from autoidea.position import position_context
from autoidea.reading_plan import ReadingBudget, ReadingPlanner, SCREEN, READ_PLAN
from autoidea.research import ResearchWorkflow
from autoidea.research_map import GENERAL, briefing, choose_map, load_map, reading_notes, valid_plan, verify_passages
from test_position import work, initial_plan
from test_workflow import ASSESSMENT, HYPOTHESIS

SEEDS = ["W1001", "W1002", "W1003"]


def library_fixture(seeds, mechanism_first=False):
    front_ids = ("information", "choice", "measurement", "mechanism", "transfer")
    fronts = [{"id": name, "name": f"Viewpoint {i}", "question": f"Test question {i}"}
              for i, name in enumerate(front_ids, 1)]
    papers = []
    for i in range(1, 7):
        paper = {"id": f"L{i:02d}", "front": front_ids[(i - 1) % len(front_ids)],
                 "title": f"Synthetic paper {i}", "url": f"https://example.invalid/paper-{i}",
                 "publication": "Synthetic test fixture", "quote": f"Synthetic quote {i}",
                 "finding": f"Synthetic finding {i}", "limit": f"Synthetic limitation {i}"}
        if i != 3:
            paper.update(pdf=f"https://example.invalid/paper-{i}.pdf",
                         page=5 if i == 6 else 1, sha256="0" * 64)
        papers.append(paper)
    return {"name": "Synthetic reading map", "fronts": fronts, "papers": papers,
            "seed_sets": [list(seeds)], "mechanism_first": mechanism_first}


class ResearchMapTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        library_directory = self.root / "library"
        library_directory.mkdir()
        (library_directory / "synthetic.json").write_text(json.dumps(library_fixture(SEEDS)))
        library_patch = patch("autoidea.research_map.LIBRARY", library_directory)
        library_patch.start()
        self.addCleanup(library_patch.stop)
        self.library = choose_map("auto", SEEDS)

    def test_exact_match_and_disable(self):
        aliases = ["https://openalex.org/" + s for s in reversed(SEEDS)]
        self.assertEqual(choose_map("auto", aliases), self.library)
        for other in ([], SEEDS[:1], SEEDS + ["W9123"]):
            self.assertIsNone(choose_map("auto", other))
        self.assertIsNone(choose_map("none", SEEDS))
        papers = briefing(self.library)["literature"]
        self.assertEqual(len({p["front"] for p in papers.values()}), 5)
        self.assertEqual(papers["L03"]["scope"], "abstract")
        self.assertEqual(papers["L06"]["scope"], "passage")
        self.assertTrue(papers["L06"]["source"].endswith("#page=5"))

    def test_malformed_or_duplicate_sources_fail_before_calls(self):
        path = self.root / "library.json"
        for change in ({"id": "L02"}, {"front": "absent"}, {"pdf": "file:///tmp/file"},
                       {"page": 0}, {"quote": " "}, {"sha256": "bad"}):
            data = choose_map("auto", SEEDS)
            data["papers"][0].update(change)
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_map(path)

    def test_plan_must_diverge_in_questions_and_terms(self):
        self.assertTrue(valid_plan(initial_plan(), "", GENERAL))
        for key in ("question", "front", "query"):
            data = initial_plan()
            value = data["routes"][0][key]
            data["routes"][1][key] = value if key == "front" else "  " + value.upper()
            self.assertFalse(valid_plan(data, "", GENERAL))
        self.assertFalse(valid_plan(initial_plan("one OR two"), "", GENERAL))

    def test_reading_notes_include_sources_and_evidence_scope(self):
        notes = reading_notes(self.library, level=1)
        self.assertTrue(notes.startswith("# Synthetic reading map"))
        for paper in self.library["papers"]:
            self.assertIn(paper["title"], notes)
            self.assertIn(paper["url"], notes)
            self.assertIn(paper["finding"], notes)
            self.assertIn(paper["limit"], notes)
        self.assertIn("https://example.invalid/paper-6.pdf#page=5", notes)
        self.assertIn("仅摘要", notes)

    def test_local_pdf_validation_catches_wrong_file_and_wrong_page(self):
        paper, _, abstract = self.library["papers"][:3]
        library = {"papers": [paper, abstract]}
        path = self.root / (paper["id"] + ".pdf")
        path.write_bytes(b"fixture")
        with self.assertRaisesRegex(ValueError, "版本"):
            verify_passages(library, self.root)
        paper["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        with patch("pypdf.PdfReader") as pdf:
            pages = pdf.return_value.pages = [Mock() for _ in range(paper["page"])]
            pages[-1].extract_text.return_value = paper["quote"].replace(" ", "\n")
            self.assertEqual(verify_passages(library, self.root), [paper["id"]])
            pages[-1].extract_text.return_value = "different content"
            with self.assertRaisesRegex(ValueError, "短引"):
                verify_passages(library, self.root)
            pages.pop()
            with self.assertRaisesRegex(ValueError, "页码"):
                verify_passages(library, self.root)

    def test_generation_context_omits_raw_index_without_changing_audit(self):
        report = {"queries": {"zero": [], "failed": {"error": "timeout"}, "some": ["W2"]},
                  "cards": {"W1": "facts"}, "research_map": {"name": "archive"}, "reading_pool": ["W2"],
                  "search_results": {"W2": "unverified"}, "reading_gaps": ["keep me"],
                  "reading": {"branches": {"other": {"unread": ["W2"]}}, "actions": ["reason"]}}
        context = position_context(report)
        self.assertNotIn("search_results", context)
        self.assertNotIn("reading_pool", context)
        self.assertNotIn("actions", context["reading"])
        self.assertEqual(report["reading"]["branches"]["other"]["unread"], ["W2"])
        self.assertEqual(context["reading"]["branches"]["other"]["unread"], 1)
        self.assertEqual(context["queries"], {"zero": 0, "failed": {"error": "timeout"}, "some": 1})
        for k in ("cards", "research_map", "reading_gaps"):
            self.assertEqual(context[k], report[k])

    def test_plan_only_preserves_seeds_and_never_calls_search(self):
        args = ["auto-idea", "generate", "场景", "--plan-only", "--out", str(self.root)]
        for wid in SEEDS:
            args += ["--seed-work", wid]
        plan = initial_plan()
        for route, front in zip(plan["routes"], ("information", "choice")):
            route["front"] = front
        with patch("sys.argv", args), patch("autoidea.position.search") as search, \
             patch.object(app, "Models") as factory, redirect_stdout(io.StringIO()):
            m = factory.return_value
            m.generator, m.reviewer = "writer", "reviewer"
            m.complete.return_value = json.dumps(plan)
            app.main()
            search.assert_not_called()
            self.assertEqual(m.complete.call_count, 1)
            material = json.loads(m.complete.call_args.args[1][1]["content"])
            self.assertEqual(material["selected_seeds"], SEEDS)
            self.assertEqual(len(material["fronts"]), 5)
        run, = self.root.glob("generate-*")
        snapshot = json.loads((run / "initial-state.json").read_text())
        self.assertEqual(snapshot["plan"]["selected_seeds"], SEEDS)
        self.assertEqual(json.loads((run / "result.json").read_text())["status"], "planned")
        self.assertIn("L06", (run / "initial-state.md").read_text())
        self.assertFalse((run / "idea.md").exists())
        self.assertFalse((run / "citation-graph.json").exists())

    def test_reviewer_cannot_invent_a_comparator(self):
        m = Mock(generator="writer", reviewer="judge")
        wf = ResearchWorkflow(m, "taste", research_map=self.library)
        def response(wid):
            return json.dumps({"ranking": [{"id": "C1", "assessment": ASSESSMENT,
                               "comparison_work": {"paper": wid, "difference": "仅常数噪声下成立"}}],
                               "comparison": "核对理论边界"})
        m.complete.side_effect = [response("W123"), response("L06")]
        report = compare_candidates(wf, {}, {"C1": HYPOTHESIS})
        self.assertEqual(m.complete.call_count, 2)
        self.assertEqual(report["ranking"][0]["comparison_work"]["paper"], "L06")
        inputs = json.loads(m.complete.call_args.args[1][1]["content"])
        self.assertIn("L06", inputs["research_map"]["literature"])
        self.assertNotIn("writer", str(inputs["candidates"]))

    def reader(self, budget, waive=False, abstract=False, early=False, pending=False):
        graph = SimpleNamespace(aliases={}, seeds={"W1": "W1"}, nodes={"W1": work(1)},
                                layers={"W1": {"references_1": [], "citing_1": []}},
                                snapshot=lambda: {"missing_node_metadata": []})
        hits = {"W"+str(i): work(i) for i in range(2, 6)}
        def complete(model, messages):
            stage = messages[0]["content"]
            m = json.loads(messages[1]["content"])
            if stage == SCREEN:
                return json.dumps({"candidates": [{"id": wid, "branch": "own-branch",
                    "front": "target" if wid in ("W2", "W3") else "mechanism",
                    "roles": ["强基线"], "reason": "a live competitor",
                    "priority": "medium" if wid == "W5" else "high"} for wid in hits], "excluded": []})
            self.assertEqual(stage, READ_PLAN)
            reads = [] if early or m["remaining"]["papers"] < 2 else [
                {"id": "W2", "reason": "same"}, {"id": "W3", "reason": "same"}]
            return json.dumps({"reads": reads, "queries": [], "reason": "selected strongest",
                "defer": [{"front": "mechanism", "reason": "same study as the seed"}] if waive else [],
                "ready": not reads and not pending, "gaps": ["missing comparator"] if pending else []})

        def loader(row, queries):
            f = {"value": "finding", "location": "abstract" if abstract else "pdf-p3"}
            return {"title": row["title"], "facts": {"task": f, "contribution": f}}, {}
        workflow = SimpleNamespace(models=SimpleNamespace(generator="writer", complete=complete))
        return ReadingPlanner(self.root, workflow, graph, hits, {"q": list(hits)}, {"fronts": GENERAL},
                              ReadingBudget(papers=budget, searches=0), loader)

    def test_high_priority_unseen_front_precedes_duplicate_and_cost_is_unchanged(self):
        reader = self.reader(2)
        reader.collect()
        self.assertEqual(reader.attempted, ["W2", "W4"])
        self.assertEqual(reader.summary()["front_coverage"]["mechanism"]["body"], ["W4"])
        self.assertEqual(reader.actions[0]["original_reads"][1]["id"], "W3")

    def test_explicit_deferral_is_traceable(self):
        reader = self.reader(2, waive=True)
        gaps = reader.collect()
        self.assertEqual(reader.attempted, ["W2", "W3"])
        self.assertIn("same study", str(gaps))
        self.assertIn("deferred", reader.coverage()["mechanism"])

    def test_focused_read_refreshes_missing_evidence_without_losing_original_history(self):
        reader = self.reader(3, waive=True)
        self.assertIn("W4", str(reader.collect()))
        state = reader.material
        old_complete = reader.workflow.models.complete
        def focused(model, messages):
            m = json.loads(messages[1]["content"])
            if "W4" in m["cards"]:
                return old_complete(model, messages)
            return json.dumps({"reads": [{"id": "W4", "reason": "specific issue"}], "queries": [],
                               "ready": False, "gaps": [], "reason": "follow up"})
        reader.workflow.models.complete = focused
        gaps = reader.collect(focus={"gap": "check W4", "draft": "first hypothesis"})
        self.assertNotIn("W4", str(gaps))
        self.assertNotIn("deferred", reader.coverage()["mechanism"])
        self.assertEqual(reader.attempted, ["W2", "W3", "W4"])
        self.assertIs(reader.material, state)
        self.assertIn("same study", str(reader.actions[0]))

    def test_ready_cannot_hide_unread_high_or_promote_abstract_to_body(self):
        reader = self.reader(1, early=True, abstract=True)
        gaps = reader.collect()
        self.assertEqual(len(reader.attempted), 1)
        self.assertEqual(reader.coverage()["target"]["limited"], ["W2"])
        self.assertIn("W4", str(gaps))
        self.assertIn("W2", str(gaps))

    def test_zero_budget_records_unread_high(self):
        reader = self.reader(0, early=True)
        self.assertIn("W4", str(reader.collect()))
        self.assertEqual(reader.attempted, [])

    def test_gap_only_stop_does_not_skip_unread_high(self):
        reader = self.reader(2, early=True, pending=True)
        self.assertIn("missing comparator", reader.collect())
        self.assertEqual(reader.attempted, ["W2", "W4"])

    def test_zero_partial_and_failed_routes_are_distinct(self):
        reader = self.reader(0, early=True)
        reader.material["initial_state"] = initial_plan("q", "zero")
        reader.material["initial_state"]["routes"].append({"query": "fail", "front": "transfer"})
        reader.queries.update(zero=[], fail={"error": "timeout"})
        reader.search_coverage["q"] = {"complete": False}
        gaps = reader.collect()
        self.assertEqual([r["status"] for r in reader.initial_routes()], ["partial", "empty", "failed"])
        self.assertIn("零命中", str(gaps))
        notes = (self.root / "reading-coverage.md").read_text()
        for phrase in ("仅部分取回", "零命中", "检索失败", "W4", "Paper 4"):
            self.assertIn(phrase, notes)
