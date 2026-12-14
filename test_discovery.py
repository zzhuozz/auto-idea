"""Run real selection and GEPA logic using controlled, offline model judgments."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

import auto_idea as app
from autoidea import position
from autoidea.discovery import CHALLENGE, DISCOVER, discover
from autoidea.merit import disposition, scientific_status
from autoidea.optimization import optimize
from autoidea.reading_plan import SCREEN, READ_PLAN
from autoidea.refinement import refine, run_direction, selection_score
from autoidea.research import DIMENSIONS, JUDGE, ResearchWorkflow, parse_review
from autoidea.topics import decide
from test_position import CitationIndex, initial_plan
from test_workflow import ASSESSMENT, HYPOTHESIS, LOCATED_POSITION, scored_reply

RULE = {**HYPOTHESIS, "question": "执行标准化规则是否增加分类准确率？",
        "insight": "按任务要求统一特征量纲。"}
VETO = {"gain": "routine_rule", "impact": "trivial", "stress": "survives",
        "residual": "任务已规定标准化操作，执行要求没有额外贡献。",
        "counterexample": "相同标准化规则的对照也会得到同样的输入。",
        "decision": "把标准化放回共同基线。"}
SECOND = {**HYPOTHESIS, "question": "训练次序是否影响分类结果？",
          "insight": "比较不同训练次序的影响。"}
PERFECT = dict.fromkeys(DIMENSIONS, 5)
CARDS = {"W1": {"title": "Example", "url": "https://example.org",
                "facts": {"contribution": {"value": "compares methods"}, "metrics": None}}}


def load(path):
    return json.loads(path.read_text())


class DiscoveryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.models = Mock(generator="writer", reviewer="critic", reflector="reflector")
        self.workflow = ResearchWorkflow(self.models, "研究取向")

    def exercise(self, *flags, ideas=(RULE, HYPOTHESIS), covered=(), final=ASSESSMENT, weak=VETO,
                 need_followup=False):
        self.events = []

        def respond(model, messages):
            stage = messages[0]["content"]
            material = json.loads(messages[1]["content"])
            if stage == position.PLAN:
                self.assertEqual(material["research_preferences"], app.read_prompt(app.FRAMEWORK))
                self.assertFalse(material["draft"])
                return initial_plan("feedback", "interaction")
            if stage == SCREEN:
                if need_followup:
                    return {"candidates": [{"id": "W2", "branch": "mechanism", "front": "mechanism",
                            "roles": ["关键假设"], "priority": "medium", "reason": "possible mechanism"}],
                            "excluded": [r["id"] for r in material["papers"] if r["id"] != "W2"]}
                return {"candidates": [], "excluded": [r["id"] for r in material["papers"]]}
            if stage == READ_PLAN:
                if material.get("focus") and "W2" not in material["cards"]:
                    self.assertEqual(material["focus"], "check conditional result in W2")
                    self.assertIn(HYPOTHESIS["question"], material["draft"])
                    self.assertEqual(material["remaining"]["papers"], 1)
                    return {"reads": [{"id": "W2", "reason": "check condition"}], "queries": [],
                            "ready": False, "gaps": [], "reason": "found relevant work"}
                return {"reads": [], "queries": [], "ready": True, "gaps": [], "reason": "已读种子"}
            if stage == position.CARD:
                fact = {"value": "compares methods", "location": "pdf-p2-c1", "quote": "compares policies"}
                return {k: fact if k in ("task", "contribution", "baselines") else None for k in position.FACTS}
            if stage.startswith(DISCOVER):
                self.assertIn("研究者明天必须做的选择", stage)
                self.assertNotIn("## 把参照与方案写具体", stage)
                self.events.append((model, material["previous_attempts"]))
                self.assertNotIn("position", material)
                self.assertNotIn("candidates", material)
                proposal = ideas[0 if model == "writer" else 1]
                return {"ideas": [proposal] if proposal else [], "reason": "private rationale"}
            if stage == CHALLENGE:
                self.assertEqual(model, "critic")
                self.assertNotIn("研究者明天必须做的选择", stage)
                self.assertNotIn("private rationale", str(material))
                self.assertNotIn("writer", str(material))
                self.events.append(("challenge", len(material["candidates"])))
                ordered = sorted(material["candidates"].items(), key=lambda pair: ideas.index(pair[1]))
                return {"ranking": [{"id": k, "assessment": weak if i == RULE else ASSESSMENT}
                                    for k, i in ordered], "comparison": "先保留可区分的解释。"}
            if stage == position.VERIFY_IDEA:
                question = material["draft"].splitlines()[0][2:]
                self.events.append(("verify", question))
                self.assertNotIn("ranking", material)
                check = {"status": "located", "closest": "W1", "overlap": "shared task", "difference": "scope",
                        "baseline": "choice query", "test": "paired", "gaps": [],
                        "branches": [{"paper": "W1", "comparison": "matched vs unmatched"}], "relations": [],
                        "evidence": [{"paper": "W1", "field": "baselines"}],
                        "assessment": {**ASSESSMENT, "gain": "covered"} if question in covered else ASSESSMENT}
                if need_followup and "W2" not in material["cards"]:
                    check.update(status="pending", followup="check conditional result in W2",
                                 gaps=["missing comparison"], assessment={**ASSESSMENT, "gain": "unknown"})
                elif need_followup:
                    self.assertIn(["W1", "W2"], material["edges_citing_to_cited"])
                    self.assertIn("W2", material["reading"]["front_coverage"]["mechanism"]["body"])
                return check
            if stage == JUDGE:
                self.events.append(("judge", material["proposal"]))
                return json.loads(scored_reply(PERFECT, "满分", assessment=final))
            self.events.append(("draft", material["research_position"]["selected_idea"]))
            self.assertEqual(model, "writer")
            return "标准化规则" if final == VETO else "正文"

        def complete(model, messages):
            result = respond(model, messages)
            return result if isinstance(result, str) else json.dumps(result)

        self.models.complete.side_effect = complete
        args = ["auto-idea", "generate", "研究交互式推荐", "--seed-work", "W1", "--out", str(self.root), *flags]
        passages = ({"pdf-p2-c1": "Our study compares policies."}, {"pdf-p2-c1": "https://example.org"})
        with patch("autoidea.citations.request", side_effect=CitationIndex()), \
             patch("autoidea.position.paper_passages", return_value=passages), \
             patch.object(app, "Models", return_value=self.models), patch("sys.argv", args), \
             redirect_stdout(io.StringIO()):
            app.main()
        run, = self.root.glob("generate-*")
        return run, load(run / "result.json"), load(run / "discovery.json")

    def test_pending_candidate_can_reuse_remaining_budget_once(self):
        run, result, _ = self.exercise("--discover-only", "--reading-budget", "1",
                                       "--gap-search-budget", "0", need_followup=True)
        self.assertEqual(result["status"], "shortlisted")
        report = load(run / "research-position.json")
        self.assertEqual(report["followups"][0]["new_cards"], ["W2"])
        self.assertEqual(report["followups"][0]["first_check"]["status"], "pending")
        self.assertEqual(report["reading"]["supplementary_attempted"], ["W2"])
        self.assertEqual(len([e for e in self.events if e[0] == "verify"]), 2)

    def test_pending_with_no_budget_keeps_gap_and_skips_draft(self):
        run, result, _ = self.exercise("--discover-only", "--reading-budget", "0",
                                       "--discovery-rounds", "1", need_followup=True)
        self.assertEqual(result["status"], "insufficient_evidence")
        report = load(run / "research-position.json")
        self.assertNotIn("followups", report)
        self.assertEqual(report["reading"]["supplementary_attempted"], [])
        self.assertEqual(len([e for e in self.events if e[0] == "verify"]), 1)
        self.assertFalse((run / "draft.md").exists())

    def test_top_ranked_routine_loses_before_position_and_no_long_draft(self):
        run, result, log = self.exercise("--discover-only")
        self.assertEqual(result["status"], "shortlisted")
        self.assertEqual(self.events, [("writer", []), ("critic", []), ("challenge", 2),
                                       ("verify", HYPOTHESIS["question"])])
        self.assertEqual(log["rounds"][0]["ranking"][0]["outcome"], "reject")
        self.assertEqual(log["selected"]["idea"], HYPOTHESIS)
        notes = (run / "discovery.md").read_text()
        self.assertIn("提出者　writer", notes)
        self.assertIn("提出者　critic", notes)
        self.assertIn(VETO["counterexample"], notes)
        self.assertIn("匿名比较淘汰", notes)
        self.assertIn(HYPOTHESIS["question"], (run / "hypothesis.md").read_text())
        self.assertFalse((run / "idea.md").exists())
        self.assertFalse((run / "draft.md").exists())

    def test_all_rejected_feedback_to_both_no_repeat_no_export(self):
        saved = self.root / "copy.md"
        run, result, log = self.exercise("--save", str(saved), ideas=(RULE, RULE))
        self.assertEqual(result["status"], "no_viable_idea")
        self.assertEqual(len(log["rounds"]), 2)
        self.assertEqual(self.events[2], ("challenge", 1))
        for _, previous in self.events[3:]:
            self.assertEqual(previous[0]["assessment"], VETO)
        self.assertEqual(len(self.events), 5)
        self.assertEqual({p.name for p in run.glob("*.md")},
                         {"initial-state.md", "reading-coverage.md", "discovery.md"})
        self.assertIn("本次没有入围问题", (run / "discovery.md").read_text())
        self.assertFalse(saved.exists())

    def test_unknown_is_pending_and_round_cap_is_enforced(self):
        _, result, log = self.exercise("--discovery-rounds", "1", ideas=(None, RULE),
                                       weak={**ASSESSMENT, "gain": "unknown"})
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(len(log["rounds"]), 1)

    def test_full_position_can_overturn_first_critic_and_use_next_idea(self):
        run, result, log = self.exercise(ideas=(HYPOTHESIS, SECOND), covered=[HYPOTHESIS["question"]])
        self.assertEqual(result["status"], "reviewed")
        self.assertEqual([c["outcome"] for c in log["rounds"][0]["position_checks"]], ["reject", "advance"])
        self.assertEqual(log["selected"]["idea"], SECOND)
        self.assertEqual(self.events[-2], ("draft", SECOND))
        self.assertTrue((run / "idea.md").is_file())

    def test_no_shortlist_if_everything_is_covered(self):
        run, result, log = self.exercise("--discover-only", covered=[HYPOTHESIS["question"]])
        self.assertEqual(result["status"], "no_viable_idea")
        self.assertIsNone(log["selected"])
        self.assertEqual(self.events[-1][1][-1]["assessment"]["gain"], "covered")
        self.assertFalse((run / "hypothesis.md").exists())

    def test_perfect_draft_can_regress_to_rule_and_is_not_exported(self):
        saved = self.root / "copy.md"
        run, report, _ = self.exercise("--save", str(saved), final=VETO)
        self.assertEqual(report["status"], "rejected")
        self.assertEqual(report["review"]["score"], 1)
        self.assertEqual((run / "draft.md").read_text().strip(), "标准化规则")
        self.assertFalse((run / "idea.md").exists())
        self.assertFalse(saved.exists())

    def test_bad_anchors_are_errors_not_scientific_rejection(self):
        for key, value in (("paper", "W99"), ("field", "metrics"), ("field", "repository")):
            with self.subTest(value=value):
                idea = {**RULE, "anchor": {**RULE["anchor"], key: value}}
                self.models.complete.return_value = json.dumps({"ideas": [idea], "reason": "test"})
                with self.assertRaisesRegex(ValueError, "无法核验"):
                    discover(self.root, self.workflow, "task", CARDS, [])
                self.assertEqual(load(self.root / "discovery.json")["status"], "interrupted")

    def test_live_reviews_require_a_complete_counterexample(self):
        reply = json.loads(scored_reply(PERFECT, "高分"))
        del reply["assessment"]["counterexample"]
        self.models.complete.return_value = json.dumps(reply)
        with self.assertRaisesRegex(ValueError, "counterexample"):
            self.workflow.evaluate({"input": "task"}, "proposal", design_only=True)
        self.assertEqual(self.models.complete.call_count, 2)

    def test_controls_can_support_real_work_but_vetoes_cannot_be_averaged_away(self):
        adequate = parse_review(scored_reply(dict.fromkeys(DIMENSIONS, 3), "标准化规则为共同基线"))
        self.assertEqual(scientific_status(adequate), "advance")
        for change in ({"gain": "routine_rule"}, {"gain": "artificial_gap"}, {"gain": "covered"},
                       {"impact": "trivial"}, {"stress": "fatal"}):
            assessment = {**ASSESSMENT, **change}
            rejected = parse_review(scored_reply(PERFECT, "满分", assessment=assessment))
            self.assertEqual(disposition(assessment), "reject")
            self.assertLess(selection_score(rejected), selection_score(adequate))
        for axis in ("contribution", "relevance", "paper_sufficiency"):
            low = parse_review(scored_reply({**PERFECT, axis: 2}, "分项不足"))
            self.assertEqual(scientific_status(low), "reject")

    def test_plain_refine_stops_without_polishing_a_rejected_idea(self):
        self.models.complete.return_value = scored_reply(PERFECT, "满分", assessment=VETO)
        with patch("autoidea.refinement.prepare_position", return_value=LOCATED_POSITION):
            path = refine(self.root, 4, "标准化", "task", self.workflow)
        self.assertEqual(path.name, "draft.md")
        self.assertEqual(load(path.with_name("result.json"))["status"], "rejected")
        self.assertEqual(self.models.complete.call_count, 1)

    def test_keep_requires_support_for_the_same_claim_and_park_needs_a_user_constraint(self):
        project = {"research_task": "task", "initial_draft_for_scope": "a b"}
        audit = {"claims": [{"claim": "a", "matches": [{}]}, {"claim": "b", "matches": []}]}
        for action, basis in (("keep", None), ("park", {"source": "project", "quote": self.workflow.framework}),
                              ("decline", {"source": "draft", "quote": "a"})):
            data = {"action": action, "claim": "b", "reason": "reason", "next_step": "test",
                    "basis": basis, "queries": []}
            self.models.complete.return_value = json.dumps(data)
            with self.assertRaisesRegex(ValueError, "无法核验"):
                decide(self.workflow, "a b", project, audit, [], False, None)

    def test_resumed_budget_uses_saved_review_only_on_matching_evidence(self):
        review = parse_review(scored_reply(PERFECT, "checked"))
        topic = {"id": "T1", "draft": "draft", "seed": "draft", "review": review._asdict()}
        revisions = [{"topic_id": "T1", "shared_checks": [1]}]
        with patch("autoidea.refinement.direction_decision", return_value={"action": "keep"}):
            for key, expected in [(1, "round_limit"), (2, "awaiting_revision")]:
                self.assertEqual(run_direction(topic, {}, Mock(), self.workflow, revisions, 1,
                                               history=[{"check_id": key}]), expected)
        self.models.complete.assert_not_called()

    def run_gepa(self):
        self.models.complete.side_effect = lambda model, messages: (
            "标准化" if model == "writer" else scored_reply(PERFECT, "高分", assessment=VETO))
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            optimize(self.root, 4, [{"input": "train"}], [{"input": "val"}], "prompt", self.workflow)

    def test_real_gepa_does_not_export_after_a_swallowed_reflection_failure(self):
        self.models.reflect.side_effect = ValueError("offline failure")
        with self.assertRaisesRegex(ValueError, "反思失败"):
            self.run_gepa()
        run, = self.root.glob("run-*")
        self.assertEqual(load(run / "result.json")["status"], "reflection_failed")
        self.assertFalse((run / "best-prompt.md").exists())
        self.assertEqual(self.models.reflect.call_count, 1)

    def test_real_gepa_does_not_export_an_all_veto_prompt(self):
        self.models.reflect.return_value = "candidate"
        self.run_gepa()
        run, = self.root.glob("run-*")
        result = load(run / "result.json")
        self.assertEqual(result["status"], "no_viable_prompt")
        self.assertGreater(result["completed_reflections"], 0)
        self.assertFalse((run / "best-prompt.md").exists())


if __name__ == "__main__":
    unittest.main()
