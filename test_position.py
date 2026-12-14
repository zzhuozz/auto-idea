"""Offline direct-citation and publication-assessment regression cases."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import auto_idea as app
from autoidea import citations, position
from autoidea.literature import Paragraphs
from autoidea.research import JUDGE, DIMENSIONS, ResearchWorkflow
from autoidea.refinement import refine
from autoidea.reading import supplied_excerpts
from autoidea.reading_plan import SCREEN, READ_PLAN
from test_workflow import scored_reply


def initial_plan(first="feedback task", second="active elicitation"):
    return {"seeds": [], "target": "control for feedback", "givens": [],
            "routes": [{"front": "target", "question": "effect on decisions", "query": first},
                       {"front": "mechanism", "question": "effect of the interaction", "query": second}]}


def work(n, refs=()):
    return {"id":f"https://openalex.org/W{n}", "title":f"Paper {n}", "doi":f"https://doi.org/10.1234/{n}",
            "publication_year":2024, "cited_by_count":0,
            "referenced_works":[f"https://openalex.org/W{i}" for i in refs]}


class CitationIndex:
    # W1 -> W2 -> W3, W1 <- W4 <- W5. A second seed shares both first-hop neighbors.
    def __init__(self):
        self.rows = {r["id"].split("/")[-1]: r for r in
                     [work(1,[2]),work(2,[3]),work(3),work(4,[1,6]),work(5,[4]),work(6,[2])]}
        self.fail = None

    def __call__(self,path="",**params):
        if path:
            return self.rows[path.strip("/")]
        if "search" in params:
            return {"results":[self.rows["W1"]], "meta": {"count": 1}}
        kind, ids = params["filter"].split(":")
        selected = set(ids.split("|"))
        if kind == "openalex_id":
            return {"results":[self.rows[v] for v in selected if v in self.rows]}
        if self.fail and self.fail in selected:
            raise OSError("HTTP 429")
        rows = [r for r in self.rows.values() if any(url.split("/")[-1] in selected for url in r["referenced_works"])]
        return {"results":rows,"meta":{"count":len(rows)}}


class PositionTest(unittest.TestCase):
    def setUp(self):
        self.index = CitationIndex()
        net = patch("autoidea.citations.request", side_effect=self.index)
        self.net = net.start()
        self.addCleanup(net.stop)

    def test_both_directions_shared_seeds_and_edge_orientation(self):
        g = citations.CitationGraph().build(["W1","W6"])
        s = g.snapshot()
        self.assertTrue(s["complete"])
        expected = {"references_1": ["W2"], "citing_1": ["W4"]}
        self.assertEqual(g.layers, {"W1":expected,"W6":expected})
        self.assertEqual(g.edges, {("W1", "W2"), ("W6", "W2"), ("W4", "W1"), ("W4", "W6")})
        self.assertEqual(set(g.nodes), {"W1", "W2", "W4", "W6"})
        self.assertEqual([request["cites"] for request in g.requests], [["W1", "W6"]])
        metadata_calls = [call.kwargs for call in self.net.call_args_list
                          if call.kwargs.get("filter", "").startswith("openalex_id:")]
        self.assertEqual(metadata_calls, [{"filter": "openalex_id:W2", "select": citations.FIELDS, "per_page": 1}])

    def test_missing_second_hop_records_do_not_create_a_gap(self):
        del self.index.rows["W3"]
        self.index.fail = "W4"
        graph = citations.CitationGraph().build(["W1"]).snapshot()
        self.assertTrue(graph["complete"])
        self.assertEqual(graph["missing_node_metadata"], [])

    def test_missing_reference_metadata_preserves_known_edge(self):
        del self.index.rows["W2"]
        graph = citations.CitationGraph().build(["W1"]).snapshot()
        self.assertTrue(graph["complete"])
        self.assertEqual(graph["missing_node_metadata"], ["W2"])
        self.assertEqual(graph["metadata_gaps"][0]["ids"], ["W2"])
        self.assertIn(("W1", "W2"), graph["edges_citing_to_cited"])

    def test_batch_omission_recovers_canonical_first_hop(self):
        original = self.index.rows.pop("W2")
        replacement = {**original, "id": "https://openalex.org/W7"}
        self.index.rows["W7"] = replacement

        def merged_index(path="", **params):
            return replacement if path == "/W2" else self.index(path, **params)

        self.net.side_effect = merged_index
        graph = citations.CitationGraph().build(["W1"]).snapshot()
        self.assertTrue(graph["complete"])
        self.assertEqual(graph["aliases"], {"W2": "W7"})
        self.assertEqual(graph["layers"]["W1"]["references_1"], ["W7"])
        self.assertIn(("W1", "W7"), graph["edges_citing_to_cited"])

    def test_failed_citing_lookup_persists_partial_without_any_publication_review(self):
        self.index.fail = "W1"
        model = Mock(generator="writer", reviewer="reviewer")
        model.complete.return_value = json.dumps(initial_plan("feedback task", "active elicitation"))
        with tempfile.TemporaryDirectory() as tmp:
            output = refine(Path(tmp),4,"original idea","goal",ResearchWorkflow(model,"framework"),seeds=["W1"])
            graph = json.loads(output.with_name("citation-graph.json").read_text())
            result = json.loads(output.with_name("result.json").read_text())
            self.assertFalse(graph["complete"])
            self.assertEqual(graph["gaps"][0]["ids"], ["W1"])
            self.assertEqual(graph["layers"]["W1"], {"references_1": ["W2"], "citing_1": []})
            self.assertEqual(result["status"],"insufficient_evidence")
            self.assertEqual(output.read_text(),"original idea")
            self.assertNotIn("selected_review",result)
            self.assertEqual(model.complete.call_count,1)

    def test_failed_generate_creates_no_proposal(self):
        self.index.fail = "W1"
        with tempfile.TemporaryDirectory() as tmp, patch.object(app,"Models") as factory:
            factory.return_value.generator = "writer"
            factory.return_value.reviewer = "reviewer"
            factory.return_value.complete.return_value = json.dumps(initial_plan("search", "alternative"))
            dst=Path(tmp)/"saved.md"
            with patch("sys.argv",["auto-idea","generate","topic","--seed-work","W1","--out",tmp,"--save",str(dst)]):
                app.main()
            self.assertFalse(dst.exists())
            result,=Path(tmp).glob("generate-*/research-position.json")
            self.assertEqual(json.loads(result.read_text())["status"],"pending")
            self.assertEqual(factory.return_value.complete.call_count,1)

    def test_pagination_and_incomplete_totals(self):
        rows = [work(10,[1]),work(11,[1])]
        for ending in [rows[1:],[]]:
            with self.subTest(ending=ending), patch.dict("os.environ",{"OPENALEX_API_KEY":""}):
                with patch("autoidea.citations.request",side_effect=[
                    {"meta":{"count":2},"results":rows[:1]}, {"meta":{"count":2},"results":ending}]) as net:
                    g=citations.CitationGraph()
                    g.incoming(["W1"])
                    self.assertEqual(net.call_args_list[1].kwargs["page"],2)
                    self.assertEqual(bool(g.gaps),not ending)
                    self.assertEqual(len(g.citing["W1"]),1+len(ending))

    def test_search_paginates_beyond_eight_and_retains_partial_failures(self):
        first = [work(n) for n in range(20, 29)]
        second = [work(n) for n in range(29, 33)]
        with patch("autoidea.citations.request", side_effect=[
            {"meta": {"count": 13}, "results": first}, {"meta": {"count": 13}, "results": second}]) as net:
            result = citations.search("specific research question")
        self.assertEqual(len(result), 13)
        self.assertTrue(result.coverage["complete"])
        self.assertEqual(net.call_args_list[1].kwargs["page"], 2)
        with patch("autoidea.citations.request", side_effect=[
            {"meta": {"count": 13}, "results": first}, OSError("rate limited")]):
            partial = citations.search("specific research question")
        self.assertEqual(len(partial), 9)
        self.assertFalse(partial.coverage["complete"])
        self.assertIn("rate limited", partial.coverage["error"])

    def test_search_zero_is_complete_but_repeated_page_is_not(self):
        with patch("autoidea.citations.request", return_value={"meta": {"count": 0}, "results": []}):
            self.assertTrue(citations.search("no hits").coverage["complete"])
        repeated = {"meta": {"count": 2}, "results": [work(1)]}
        with patch("autoidea.citations.request", return_value=repeated) as net:
            result = citations.search("repeated page")
        self.assertEqual(net.call_count, 2)
        self.assertFalse(result.coverage["complete"])

    def exercise_reading(self, folder, location, reading_gaps=()):
        stages=[]
        passages = {location:"Our study compares a greedy policy with a choice query."}
        def reply(model,messages):
            stage = messages[0]["content"]
            stages.append(stage)
            if stage == position.PLAN:
                return json.dumps(initial_plan("dialogue", "choice query"))
            if stage == position.PICK:
                return json.dumps({"ids":["W1"]})
            if stage == SCREEN:
                material = json.loads(messages[1]["content"])
                return json.dumps({"candidates": [], "excluded": [r["id"] for r in material["papers"]]})
            if stage == READ_PLAN:
                return json.dumps({"reads": [], "queries": [], "ready": not reading_gaps,
                                   "gaps": list(reading_gaps), "reason": "按已读证据与缺口交接"})
            if stage == position.CARD:
                fact={"value":"compares methods","location":location,"quote":"compares a greedy policy"}
                return json.dumps({k:fact if k in ("task","contribution","baselines") else None for k in position.FACTS})
            if stage == position.LOCATE:
                self.assertEqual(json.loads(messages[1]["content"])["reading_gaps"], list(reading_gaps))
                return json.dumps({"status":"located","closest":"W1","overlap":"shared task","difference":"scope",
                    "baseline":"choice query","test":"controlled comparison","gaps":[],
                    "branches":[{"paper":"W1","comparison":"greedy vs choice query"}],"relations":[],
                    "evidence":[{"paper":"W1","field":"baselines"}]})
            self.assertEqual(stage,JUDGE)
            ctx = json.loads(messages[1]["content"])["brief"]
            self.assertEqual(ctx["research_position"]["position"]["closest"],"W1")
            return scored_reply(dict.fromkeys(DIMENSIONS, 5), "checked")
        m=Mock(generator="writer",reviewer="judge")
        m.complete.side_effect=reply
        with patch("autoidea.position.paper_passages",return_value=(passages,{location:"https://example.org/paper"})):
            out=refine(folder,1,"draft comparing Paper 1","scope",ResearchWorkflow(m,"framework"))
        return json.loads(out.with_name("research-position.json").read_text()),stages

    def test_position_before_review_and_abstract_only_cannot_pass(self):
        for location, expected in [("abstract","pending"),("pdf-p2-c1","located")]:
            with self.subTest(location=location), tempfile.TemporaryDirectory() as tmp:
                report,stages=self.exercise_reading(Path(tmp),location)
                self.assertEqual(report["status"],expected)
                self.assertEqual(stages.count(JUDGE),int(expected=="located"))
                self.assertEqual(report["coverage"]["W1"], {"references_1": 1, "citing_1": 1})
                if expected=="located":
                    self.assertLess(stages.index(position.LOCATE),stages.index(JUDGE))

    def test_reading_budget_notes_reach_independent_position_without_forcing_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            report, stages = self.exercise_reading(Path(tmp), "pdf-p2-c1", ["需判断另一分支是否与当前边界有关"])
            self.assertEqual(report["status"], "located")
            self.assertEqual(report["reading_gaps"], ["需判断另一分支是否与当前边界有关"])
            self.assertIn(position.LOCATE, stages)

    def test_cannot_score_bare_notes_and_only_matching_source_header_is_read(self):
        workflow=ResearchWorkflow(Mock(),"")
        with self.assertRaisesRegex(ValueError,"科研定位"):
            workflow.evaluate({"input":{"research_task":"notes"}},"draft")
        workflow.models.complete.assert_not_called()
        notes={"papers":[{"id":"P1","file":"notes.md","text":"mentions https://doi.org/10.1234/1\nA note."},
                         {"id":"P2","file":"original.md","text":"Source: https://doi.org/10.1234/1\nOriginal text."}]}
        excerpts, urls=supplied_excerpts(json.dumps(notes),work(1),[])
        self.assertEqual(excerpts,{"P2-c1":"Original text."})
        self.assertIn("original.md",urls["P2-c1"])
        self.assertFalse(position.supported({"location":"P2-c1","quote":"made up"},excerpts))

    def test_arxiv_abstract_is_not_indexed_as_body(self):
        parser = Paragraphs()
        abstract = "This abstract paragraph is too general to support the comparison claimed in the draft."
        body = "The methods section identifies the features held fixed for the two baselines in the experiment."
        parser.feed(f'<div class="ltx_abstract"><div><p class="ltx_p">{abstract}</p></div></div>'
                    f'<section><p class="ltx_p">{body}</p></section>')
        self.assertEqual(parser.paragraphs, [body])
