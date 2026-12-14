"""Offline coverage, cost bounds, and evidence-driven supplementary reading."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import auto_idea as app
from autoidea import citations, position
from autoidea.reading_plan import ReadingBudget, ReadingPlanner, SCREEN, READ_PLAN, candidate_pool
from test_position import work, CitationIndex, initial_plan


def card(row, queries):
    fact = {"value": "known comparison", "location": "pdf-p2", "quote": "comparison"}
    return {"title": row["title"], "facts": {"task": fact, "contribution": fact}}, {"pdf-p2": "comparison"}


def screened(material):
    return {"candidates": [{"id": row["id"], "branch": "branch " + str(int(row["id"][1:]) % 2),
        "front": "target" if material.get("fronts") else "other",
        "roles": ["强基线"], "priority": "high", "reason": "possible competing explanation"}
        for row in material["papers"]], "excluded": []}


def ready():
    return {"reads": [], "queries": [], "ready": True, "gaps": [], "reason": "comparison supported"}


class ReadingPlanTest(unittest.TestCase):
    def make_reader(self, folder, upstream=(), downstream=(), hits=(), budget=None, plan=None):
        graph = citations.CitationGraph()
        graph.seeds = {"W1": "W1"}
        rows = [work(1), *[work(n) for n in set(upstream) | set(downstream)]]
        graph.nodes = {citations.work_id(r): r for r in rows}
        graph.layers = {"W1": {"references_1": [f"W{n}" for n in upstream], "citing_1": [f"W{n}" for n in downstream]}}
        graph.edges = {("W1", f"W{n}") for n in upstream} | {(f"W{n}", "W1") for n in downstream}
        hit_rows = {citations.work_id(r): r for r in hits}
        queries = {"independent query": list(hit_rows)}
        model = Mock(generator="writer")
        self.plan_inputs = []
        def reply(_model, messages):
            prompt = messages[0]["content"]
            material = json.loads(messages[1]["content"])
            if prompt == SCREEN:
                return json.dumps(screened(material))
            self.assertEqual(prompt, READ_PLAN)
            self.plan_inputs.append(material)
            return json.dumps(plan(material) if plan else ready())
        model.complete.side_effect = reply
        loader = Mock(side_effect=card)
        reader = ReadingPlanner(folder, SimpleNamespace(models=model), graph, hit_rows, queries,
            {"task": "sales", "draft": ""}, budget or ReadingBudget(), loader)
        return reader, model, loader

    def test_no_direction_cap_and_shared_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            reader, _, _ = self.make_reader(tmp, upstream=range(2, 32), downstream=[40], hits=[work(2), work(99)])
            pool = candidate_pool(reader.graph, reader.hits, reader.queries)
            self.assertEqual(len(pool), 32)
            self.assertIn("W31", pool)
            self.assertEqual({r["kind"] for r in pool["W2"]["origins"]}, {"references_1", "search"})
            self.assertEqual(pool["W40"]["origins"], [{"kind": "citing_1", "seed": "W1"}])

    def test_more_than_four_papers_with_empty_downstream_and_early_stop(self):
        def plan(m):
            remaining = [p for p in m["candidates"] if p["id"] in {"W2", "W3", "W4", "W5", "W6", "W7"}]
            if not remaining:
                return ready()
            return {"reads": [{"id": p["id"], "reason": "cover a competing result"} for p in remaining[:4]],
                "queries": [], "ready": False, "gaps": [], "reason": "read incrementally"}
        with tempfile.TemporaryDirectory() as tmp:
            reader, _, loader = self.make_reader(tmp, upstream=range(2, 15), plan=plan)
            self.assertEqual(reader.collect(), [])
            self.assertEqual(len(reader.attempted), 6)
            self.assertEqual(len(reader.cards), 7)
            self.assertEqual(loader.call_count, 7)
            self.assertEqual([len(m["cards"]) for m in self.plan_inputs], [1, 5, 7])
            self.assertEqual(self.plan_inputs[-1]["coverage"]["W1"]["citing_1"], 0)
            self.assertEqual(reader.summary()["unscreened"], [])
            self.assertEqual(len(reader.screened), 13)

    def test_gap_search_can_find_work_outside_citation_graph(self):
        def plan(m):
            if "new independent mechanism" not in m["searched_queries"]:
                return {"reads": [], "queries": [{"query": "new independent mechanism", "gap": "alternative mechanism"}],
                    "ready": False, "gaps": [], "reason": "no known candidate covers it"}
            if "W99" not in m["cards"]:
                return {"reads": [{"id": "W99", "reason": "test external explanation"}],
                    "queries": [], "ready": False, "gaps": [], "reason": "external comparator"}
            return ready()
        with tempfile.TemporaryDirectory() as tmp, patch("autoidea.reading_plan.search", return_value=[work(99)]) as search:
            reader, _, _ = self.make_reader(tmp, plan=plan)
            self.assertEqual(reader.collect(), [])
            search.assert_called_once_with("new independent mechanism")
            self.assertEqual(reader.attempted, ["W99"])
            self.assertEqual(reader.graph.layers["W1"]["citing_1"], [])
            self.assertEqual(reader.pool["W99"]["origins"][0]["kind"], "search")

    def test_read_budget_counts_failures_and_does_not_re_read(self):
        def plan(m):
            if m["remaining"]["papers"]:
                return {"reads": [{"id": "W2", "reason": "necessary baseline"}], "queries": [],
                    "ready": False, "gaps": [], "reason": "check baseline"}
            self.assertNotIn("W2", [p["id"] for p in m["candidates"]])
            return {"reads": [], "queries": [], "ready": False, "gaps": ["baseline body unavailable; budget exhausted"], "reason": "need evidence"}
        with tempfile.TemporaryDirectory() as tmp:
            reader, _, loader = self.make_reader(tmp, upstream=[2, 3], budget=ReadingBudget(papers=1, searches=0), plan=plan)
            loader.side_effect = lambda row, queries: card(row, queries) if row["id"].endswith("W1") else (_ for _ in ()).throw(OSError("unavailable"))
            gaps = reader.collect()
            self.assertIn("budget exhausted", gaps[0])
            self.assertEqual(reader.attempted, ["W2"])
            self.assertEqual(loader.call_count, 2)
            self.assertEqual(reader.failures[0]["paper"], "W2")

    def test_screening_budget_never_silently_discards_unseen_papers(self):
        with tempfile.TemporaryDirectory() as tmp:
            reader, _, _ = self.make_reader(tmp, upstream=range(2, 40), downstream=[80], budget=ReadingBudget(screening=2))
            gaps = reader.collect()
            self.assertTrue(any("未筛选" in gap for gap in gaps))
            self.assertEqual(len(reader.screened), 2)
            saved = json.loads((Path(tmp) / "reading-catalog.json").read_text())
            self.assertEqual(len(saved["unscreened"]), 37)
            self.assertEqual(len(saved["papers"]), 39)
            self.assertEqual(saved["screened"], 2)

    def test_search_failure_and_successful_zero_are_distinct(self):
        for outcome in [[], OSError("rate limited")]:
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as tmp:
                def plan(m):
                    if m["remaining"]["searches"]:
                        return {"reads": [], "queries": [{"query": "check missing branch", "gap": "external coverage"}],
                            "ready": False, "gaps": [], "reason": "check competing work"}
                    return ready() if not m["failures"] else {**ready(), "ready": False, "gaps": ["search failed"]}
                reader, _, _ = self.make_reader(tmp, budget=ReadingBudget(searches=1), plan=plan)
                with patch("autoidea.reading_plan.search", side_effect=outcome if isinstance(outcome, Exception) else None, return_value=[]):
                    gaps = reader.collect()
                self.assertEqual(bool(gaps), isinstance(outcome, Exception))
                record = reader.queries["check missing branch"]
                self.assertIsInstance(record, dict if isinstance(outcome, Exception) else list)

    def test_partial_reading_survives_model_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            reader, model, _ = self.make_reader(tmp, upstream=[2])
            model.complete.side_effect = ValueError("invalid model output")
            with self.assertRaises(ValueError):
                reader.collect()
            saved = json.loads((Path(tmp) / "reading-catalog.json").read_text())
            self.assertEqual(saved["cards"], ["W1"])
            self.assertEqual(saved["unscreened"], ["W2"])

    def test_default_screens_entire_pool_including_records_beyond_200(self):
        with tempfile.TemporaryDirectory() as tmp:
            reader, _, _ = self.make_reader(tmp, upstream=range(2, 243))
            self.assertEqual(reader.collect(), [])
            self.assertEqual(len(reader.screened), 241)
            self.assertIn("W242", reader.screened)
            self.assertEqual(reader.summary()["unscreened"], [])

    def test_explicit_references_are_read_without_becoming_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            reader, _, loader = self.make_reader(tmp)
            reader.graph.nodes["W90"] = work(90)
            reader.graph.nodes["W91"] = work(91)
            reader.references = ["W90", "W91"]
            self.assertEqual(reader.collect(), [])
            self.assertEqual(reader.attempted, ["W90", "W91"])
            self.assertEqual(reader.graph.seeds, {"W1": "W1"})
            self.assertEqual(list(reader.graph.layers), ["W1"])
            self.assertEqual(loader.call_count, 3)

    def test_zero_citing_results_are_success_not_query_failure(self):
        index = CitationIndex()
        with patch("autoidea.citations.request", side_effect=index):
            graph = citations.CitationGraph().build(["W5"])
        self.assertEqual(graph.layers["W5"]["citing_1"], [])
        self.assertTrue(graph.snapshot()["complete"])

    def test_invalid_budget_fails_before_constructing_model(self):
        with patch.object(app, "Models") as models, patch("sys.argv", ["auto-idea", "generate", "task", "--reading-budget", "-1"]):
            with self.assertRaises(SystemExit):
                app.main()
            models.assert_not_called()

    def test_model_cannot_exceed_reading_budget(self):
        def plan(m):
            return {"reads": [{"id": wid, "reason": "baseline"} for wid in ["W2", "W3"]],
                "queries": [], "ready": False, "gaps": [], "reason": "read"}
        with tempfile.TemporaryDirectory() as tmp:
            reader, _, loader = self.make_reader(tmp, upstream=[2, 3], budget=ReadingBudget(papers=1), plan=plan)
            with self.assertRaises(ValueError):
                reader.collect()
            self.assertEqual(loader.call_count, 1)
            self.assertEqual(reader.attempted, [])

    def test_unfinished_screening_blocks_independent_review(self):
        index = CitationIndex()
        stages = []
        def reply(_model, messages):
            stage = messages[0]["content"]
            stages.append(stage)
            if stage == position.PLAN:
                return json.dumps(initial_plan("task", "other branch"))
            if stage == SCREEN:
                return json.dumps(screened(json.loads(messages[1]["content"])))
            self.assertEqual(stage, READ_PLAN)
            return json.dumps(ready())
        model = Mock(generator="writer", reviewer="judge")
        model.complete.side_effect = reply
        with tempfile.TemporaryDirectory() as tmp, patch("autoidea.citations.request", side_effect=index), patch("autoidea.position.paper_card", side_effect=lambda _wf, row, queries, _date, _task: card(row, queries)):
            report = position.prepare_position(tmp, SimpleNamespace(models=model), "task", seeds=["W1"],
                reading_budget=ReadingBudget(screening=1))
            self.assertEqual(report["status"], "pending")
            self.assertNotIn(position.LOCATE, stages)
            self.assertEqual(len(report["reading"]["unscreened"]), 1)
            self.assertTrue(any("未筛选" in gap for gap in report["gaps"]))
            saved = json.loads((Path(tmp) / "research-position.json").read_text())
            self.assertEqual(saved["reading"]["budget"]["screening"], 1)

    def test_cli_passes_budget_to_both_workflows(self):
        with tempfile.TemporaryDirectory() as tmp:
            idea = Path(tmp) / "idea.md"
            idea.write_text("draft")
            for cmd in ["generate", "refine"]:
                target = "prepare_position" if cmd == "generate" else "refine"
                with self.subTest(cmd=cmd), patch.object(app, "Models") as models, patch.object(app, target) as call:
                    models.return_value.generator = "writer"
                    models.return_value.reviewer = "judge"
                    call.return_value = {"status": "pending", "gaps": ["needs material"]}
                    argv = ["auto-idea", cmd, "task" if cmd == "generate" else str(idea), "--out", tmp,
                        "--reading-budget", "7", "--screening-budget", "40", "--gap-search-budget", "1"]
                    with patch("sys.argv", argv):
                        app.main()
                    self.assertEqual(call.call_args.kwargs["reading_budget"], ReadingBudget(7, 40, 1))


if __name__ == "__main__":
    unittest.main()
