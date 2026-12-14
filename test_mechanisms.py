"""Offline exercises of the mechanism gate, the paper map and continued discovery."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from autoidea.discovery import CHALLENGE, DISCOVER, discover
from autoidea.mechanisms import DERIVE, mechanism_context
from autoidea.merit import INNOVATION_CHECK, INNOVATION_FIELDS, discovery_outcome
from autoidea.research import ResearchWorkflow
from autoidea.research_map import choose_map, valid_transfer
from test_discovery import CARDS, SECOND, VETO
from test_workflow import ASSESSMENT, HYPOTHESIS
from test_research_map import library_fixture

SEEDS = ["W2001", "W2002", "W2003", "W2004", "W2005", "W2006"]
ROUTE = {"sources": [{"paper": "W1", "field": "contribution"}],
         "assumption": "假设", "conflict": "冲突", "derivation": "推导", "test": "干预",
         "transfer": {"paper": None, "field": "统计", "principle": "选择", "broken_condition": "分布变化"}}
CHECK = {**dict.fromkeys(INNOVATION_FIELDS, "具体理由"), "verdict": "survives"}


class MechanismTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        self.models = Mock(generator="writer", reviewer="critic")
        self.wf = ResearchWorkflow(self.models, "preferences", mechanism_first=True)

    def test_auto_map_and_explicit_override(self):
        library_directory = self.run / "library"
        library_directory.mkdir()
        (library_directory / "synthetic.json").write_text(
            json.dumps(library_fixture(SEEDS, mechanism_first=True)))
        library_patch = patch("autoidea.research_map.LIBRARY", library_directory)
        library_patch.start()
        self.addCleanup(library_patch.stop)
        lib = choose_map("auto", SEEDS[::-1])
        self.assertEqual(len({x["front"] for x in lib["papers"]}), 5)
        self.assertTrue(ResearchWorkflow(self.models, "", research_map=lib).mechanism_first)
        self.assertFalse(ResearchWorkflow(self.models, "", research_map=lib, mechanism_first=False).mechanism_first)
        self.assertIsNone(choose_map("auto", SEEDS[:-1]))
        self.assertFalse(valid_transfer({**ROUTE["transfer"], "paper": "L999"}, lib))

    def test_continuation_is_anonymous_and_direct_transfer_cannot_win(self):
        calls = []

        def reply(model, messages):
            stage = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            calls.append(stage.splitlines()[0])
            if stage == DERIVE:
                self.assertEqual(payload["previous_attempts"], [SECOND])
                return json.dumps({"routes": [ROUTE], "reason": "derived"})
            if stage.startswith(DISCOVER):
                idea = HYPOTHESIS if model == "writer" else {**HYPOTHESIS, "question": "另一个问题"}
                return json.dumps({"ideas": [{**SECOND, "route": "M1"}, {**idea, "route": "M1"}],
                                   "reason": "private"})
            self.assertNotIn("private", str(payload))
            self.assertNotIn("writer", str(payload))
            self.assertEqual(set(payload["candidates"]), {"C1", "C2"})
            if stage == INNOVATION_CHECK:
                return json.dumps({"checks": {"C1": {**CHECK, "verdict": "direct_transfer"}, "C2": CHECK}})
            self.assertEqual(stage, CHALLENGE)
            self.assertNotIn("direct_transfer", str(payload))
            return json.dumps({"ranking": [{"id": k, "assessment": ASSESSMENT} for k in ("C1", "C2")],
                               "comparison": "两个解释"})

        self.models.complete.side_effect = reply
        result = discover(self.run, self.wf, "task", CARDS, [], first_round=5, previous_attempts=[SECOND])
        self.assertEqual(result["selected"]["id"], "C2")
        record, = result["rounds"]
        self.assertEqual(record["round"], 5)
        self.assertEqual(len(calls), 5)
        self.assertEqual(record["eligible"], ["C2"])
        self.assertEqual(record["ranking"][0]["outcome"], "reject")
        self.assertEqual(mechanism_context(record, "C2")["hypothesis"], ROUTE)
        self.assertIn("机制审查", (self.run/"discovery.md").read_text())

    def test_two_gates_and_missing_evidence(self):
        gap = {**CHECK, "verdict": "insufficient"}
        self.assertEqual(discovery_outcome(ASSESSMENT, gap), "pending")
        self.assertEqual(discovery_outcome(VETO, gap), "reject")
        self.assertEqual(discovery_outcome(ASSESSMENT, {**CHECK, "verdict": "not_distinguishable"}), "reject")
        with self.assertRaises(ValueError):
            discovery_outcome(ASSESSMENT, {**CHECK, "counterexample": ""})

    def test_no_route_stops_without_claiming_a_scientific_rejection(self):
        self.models.complete.return_value = json.dumps({"routes": [], "reason": "资料不足"})
        result = discover(self.run, self.wf, "task", CARDS, [], rounds=1)
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(self.models.complete.call_count, 1)

    def test_routes_need_two_distinct_supported_sources_when_available(self):
        self.models.complete.return_value = json.dumps({"routes": [ROUTE], "reason": "not enough"})
        with self.assertRaises(ValueError):
            discover(self.run, self.wf, "task", {**CARDS, "W2": CARDS["W1"]}, [])
        self.assertEqual(self.models.complete.call_count, 2)

    def test_route_and_audit_ids_must_match_exactly(self):
        from autoidea.mechanisms import audit_candidates
        self.models.complete.return_value = json.dumps({"checks": {"C2": CHECK}})
        with self.assertRaises(ValueError):
            audit_candidates(self.wf, {}, {"C1": HYPOTHESIS}, {"C1": "M1"})
        self.models.complete.side_effect = [
            json.dumps({"routes": [ROUTE], "reason": "ok"}),
            *[json.dumps({"ideas": [{**HYPOTHESIS, "route": "M99"}], "reason": "unknown"})] * 2]
        with self.assertRaises(ValueError):
            discover(self.run, self.wf, "task", CARDS, [], rounds=1)
        self.assertEqual(json.loads((self.run/"discovery.json").read_text())["status"], "interrupted")

    def test_review_does_not_get_a_different_scoring_prompt_or_scale(self):
        from autoidea.research import DIMENSIONS, JUDGE
        from test_workflow import LOCATED_POSITION, scored_reply
        self.models.complete.return_value = scored_reply(dict.fromkeys(DIMENSIONS, 4), "offline")
        data = {"input": {"research_position": LOCATED_POSITION}}
        baseline = ResearchWorkflow(self.models, "preferences")
        reviews = [wf.evaluate(data, "proposal") for wf in (baseline, self.wf)]
        before, after = self.models.complete.call_args_list
        self.assertEqual(before, after)
        self.assertEqual(after.args[1][0]["content"], JUDGE)
        self.assertEqual(reviews[0], reviews[1])
        self.assertEqual(reviews[1].score, 4 / 5)

    def test_innovation_gap_is_passed_to_the_next_round(self):
        seen = []

        def reply(model, messages):
            prompt, payload = messages[0]["content"], json.loads(messages[1]["content"])
            if prompt == DERIVE:
                seen.append(payload["previous_attempts"])
                return json.dumps({"routes": [ROUTE], "reason": "evidence"})
            if prompt.startswith(DISCOVER):
                return json.dumps({"ideas": [{**HYPOTHESIS, "route": "M1"}], "reason": "ok"})
            if prompt == INNOVATION_CHECK:
                return json.dumps({"checks": {"C1": {**CHECK, "verdict": "insufficient"}}})
            self.assertEqual(prompt, CHALLENGE)
            return json.dumps({"ranking": [{"id": "C1", "assessment": ASSESSMENT}], "comparison": "ok"})

        self.models.complete.side_effect = reply
        result = discover(self.run, self.wf, "task", CARDS, [], rounds=2)
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(seen[1][0]["innovation_check"]["verdict"], "insufficient")
        self.assertEqual(result["rounds"][1]["candidates"], {})
