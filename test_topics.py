"""End-to-end direction changes with scripted model calls and real GEPA selection."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import auto_idea as app
from autoidea.refinement import REVISE
from autoidea.research import DIMENSIONS
from test_workflow import scored_reply
from autoidea.scoop import AXES, COMPARE, PLAN, RANK
from autoidea.topics import DECIDE


OLD = "# 分类方法\n检验不同分类器。"
NEXT = "# 比较特征缩放\n检验相同预算下的处理策略。"
QUOTE = "The baseline compares feature scaling methods."
LINK = "https://doi.org/10.1234/policy"
BRIEF = "使用公开分类数据和固定训练预算。"


def verdict(data, action):
    claim = data["draft"].splitlines()[0]
    answer = {"action": action, "claim": claim, "basis": None, "queries": [],
              "reason": "等预算对照可以区分预测。", "next_step": "比较两种策略在同一数据集上的配对差值。"}
    if action == "retire":
        answer.update(reason="核心动作和预测已被前作覆盖，现有设置没有额外可区分的预测。",
                      basis={"source": "S1", "quote": QUOTE})
    if action == "park":
        answer.update(reason="需要额外训练，当前项目训练预算固定。", basis={"source": "project", "quote": "固定训练预算"})
    if action == "investigate":
        answer.update(reason="缺是否有同训练预算比较的证据。", queries=["matched training cost"])
    return answer


class TopicLoopTest(unittest.TestCase):
    def exercise(self, root, gate, alternatives=(), use_generated=False, rewrite=None, search=None, rounds=1):
        source = root / "idea.md"
        source.write_text(OLD)
        args = ["auto-idea", "refine", str(source), "--brief", BRIEF, "--rounds", str(rounds), "--out", str(root)]
        if alternatives and not use_generated:
            for i, doc in enumerate(alternatives):
                path = root / f"candidate-{i}.md"
                path.write_text(doc)
                args += ["--candidate", str(path)]
        else:
            args += ["--scoop-check"]
        events = []

        def respond(model, messages):
            system = messages[0]["content"]
            data = json.loads(messages[1]["content"])
            if system == PLAN:
                events.append(("check", data["draft"]))
                return json.dumps({"claims": [{"claim": data["draft"].splitlines()[0],
                    "queries": ["classification baseline", "feature scaling", "training data"]}]})
            if system == RANK:
                return json.dumps({"ids": [p["id"] for p in data["papers"]][:1]})
            if system == COMPARE:
                pid = next(iter(data["papers"]))
                return json.dumps({"matches": [{"id": pid, "axes": dict.fromkeys(AXES, "已有相应动作"),
                    "overlap": "high", "delta": "需要不同预测", "location": "abstract", "quote": QUOTE}]})
            if system == DECIDE:
                self.assertEqual(model, "judge")
                self.assertEqual(data["research_preferences"], app.read_prompt(app.FRAMEWORK))
                events.append(("gate", data))
                return json.dumps(gate(data))
            if system.startswith(REVISE):
                events.append(("revise", data))
                self.assertIsNotNone(rewrite)
                return rewrite(data)
            self.assertEqual(model, "judge")
            events.append(("review", data))
            points = 5 if LINK in data["proposal"] else 3
            return scored_reply(dict.fromkeys(DIMENSIONS, points), "请增加同等训练预算对照。")

        paper = {"title": "Prior policy", "url": LINK, "doi": "10.1234/policy", "abstract": QUOTE}
        def records(query):
            return [paper] if search is None or search(query) else []

        def shortlist(run, workflow, task, cards, gaps, *, closed, initial_state=None):
            self.assertTrue(use_generated)
            events.append(("pool", closed))
            return {"selected": bool(alternatives), "rounds": [
                {"eligible": list(range(len(alternatives))), "candidates": alternatives}]}

        with patch("autoidea.refinement.prepare_position", return_value={"status": "located", "cards": {}}), \
             patch("autoidea.topics.discover", side_effect=shortlist), \
             patch("autoidea.topics.short_draft", side_effect=lambda text, cards: text), \
             patch.object(app, "Models") as factory, patch.object(sys, "argv", args), redirect_stdout(io.StringIO()), \
             patch("autoidea.literature.semantic_scholar", side_effect=records), \
             patch("autoidea.literature.openalex", return_value=[]):
            models = factory.return_value
            models.generator, models.reviewer, models.complete.side_effect = "writer", "judge", respond
            app.main()
        run, = root.glob("refine-*")
        self.assertEqual(source.read_text(), OLD)
        return run, json.loads((run / "result.json").read_text()), events

    def test_retires_before_edit_switches_and_reviews_new_direction(self):
        def gate(data):
            if data["draft"] == OLD:
                return verdict(data, "retire")
            self.assertEqual(data["project"]["closed_directions"][0]["claim"], OLD.splitlines()[0])
            return verdict(data, "keep")

        revised = NEXT + "\n[前作](" + LINK + ")"
        def rewrite(data):
            self.assertEqual(data["direction_decision"]["action"], "keep")
            self.assertEqual(data["context"]["initial_draft_for_scope"], NEXT)
            self.assertEqual(data["context"]["project_seed_for_resources"], OLD)
            self.assertEqual(data["context"]["research_task"], BRIEF)
            self.assertNotIn("last_unsuccessful_revision", data)
            return revised

        with tempfile.TemporaryDirectory() as folder:
            run, report, events = self.exercise(Path(folder), gate, [NEXT], rewrite=rewrite)
            self.assertEqual((run / "idea.md").read_text(), revised)
            self.assertEqual([d["draft"] for op, d in events if op == "gate"], [OLD, NEXT, revised])
            self.assertEqual([t["status"] for t in report["topics"]], ["retired", "selected"])
            self.assertEqual(report["topics"][0]["decisions"][0]["basis"]["quote"], QUOTE)
            self.assertEqual((report["selected_topic"], report["switches"][0]["to"]), ("T2", "T2"))
            self.assertEqual([r["topic_id"] for r in report["revisions"]], ["T2"])

    def test_decline_trivial_direction_without_claiming_prior_work_covered_it(self):
        def gate(data):
            if data["draft"] == OLD:
                decision = verdict(data, "decline")
                decision.update(basis={"source": "draft", "quote": decision["claim"]},
                                reason="仅比较两个预先规定的动作，未提出独立的分叉预测。")
                return decision
            self.assertEqual(data["project"]["closed_directions"][0]["action"], "decline")
            return verdict(data, "keep")

        with tempfile.TemporaryDirectory() as folder:
            _, report, events = self.exercise(Path(folder), gate, [NEXT], rewrite=lambda d: NEXT + "\n" + LINK)
            self.assertEqual([t["status"] for t in report["topics"]], ["declined", "selected"])
            self.assertEqual([d["current_draft"] for op, d in events if op == "revise"], [NEXT])

    def test_rechecks_changed_draft_at_budget_boundary_and_exhausts_finite_pool(self):
        def gate(data):
            if data["draft"] == OLD:
                return verdict(data, "keep")
            return verdict(data, "park" if data["draft"] == NEXT else "retire")

        with tempfile.TemporaryDirectory() as folder:
            run, report, events = self.exercise(Path(folder), gate, [NEXT, NEXT], use_generated=True,
                rewrite=lambda d: OLD + "\n修订后的主张 " + LINK)
            self.assertEqual(report["status"], "pool_exhausted")
            self.assertIsNone(report["selected_topic"])
            self.assertFalse((run / "idea.md").exists())
            self.assertEqual([t["status"] for t in report["topics"]], ["retired", "parked"])
            self.assertEqual(len(report["revisions"]), 1)
            self.assertEqual([s["to"] for s in report["switches"]], ["T2", None])
            self.assertEqual(len([op for op, _ in events if op == "pool"]), 1)
            self.assertIn("修订后的主张", report["topics"][0]["draft"])

    def test_targeted_lookup_can_turn_an_unknown_into_a_viable_direction(self):
        def gate(data):
            action = "keep" if any(c["matches"] for c in data["active_check"]["claims"]) else "investigate"
            return verdict(data, action)

        with tempfile.TemporaryDirectory() as folder:
            run, report, events = self.exercise(Path(folder), gate, rewrite=lambda d: d["current_draft"],
                search=lambda query: query == "matched training cost")
            actions = [d["action"] for d in report["topics"][0]["decisions"]]
            self.assertEqual(actions, ["investigate", "keep"])
            self.assertEqual(report["status"], "unchanged_draft")
            self.assertEqual(report["selected_topic"], "T1")
            snapshot = json.loads((run / "scoop-check.json").read_text())
            self.assertEqual(snapshot["checks"][-1]["additional_queries"], ["matched training cost"])
            self.assertEqual([op for op, _ in events if op in ("gate", "revise")], ["gate", "gate", "revise"])

    def test_direction_gate_runs_again_before_another_edit_of_the_same_topic(self):
        attempts = []
        def gate(data):
            attempts.append(data["draft"])
            return verdict(data, "keep" if len(attempts) == 1 else "retire")

        with tempfile.TemporaryDirectory() as folder:
            run, report, events = self.exercise(Path(folder), gate, use_generated=True, rounds=3,
                                                rewrite=lambda d: OLD + "\n仅换措辞")
            self.assertEqual(attempts, [OLD, OLD])
            self.assertEqual(len([op for op, _ in events if op == "revise"]), 1)
            self.assertFalse((run / "idea.md").exists())

    def test_unverified_citation_cannot_retire_a_topic(self):
        def gate(data):
            answer = verdict(data, "retire")
            answer["basis"]["source"] = "S999"
            return answer

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                self.exercise(root, gate, [NEXT])
            run, = root.glob("refine-*")
            report = json.loads((run / "result.json").read_text())
            self.assertEqual(report["status"], "interrupted")
            self.assertFalse(report["switches"])
            self.assertFalse(report["revisions"])
            self.assertEqual(report["topics"][1]["status"], "queued")

    def test_switched_topic_with_no_remaining_budget_is_a_pending_draft(self):
        def gate(data):
            return verdict(data, "retire" if LINK in data["draft"] else "keep")

        with tempfile.TemporaryDirectory() as folder:
            run, report, _ = self.exercise(Path(folder), gate, [NEXT], rewrite=lambda d: OLD + "\n" + LINK)
            self.assertEqual(report["status"], "awaiting_revision")
            self.assertEqual(report["pending_topic"], "T2")
            self.assertIsNone(report["selected_topic"])
            self.assertEqual((run / "draft.md").read_text(), NEXT)
            self.assertFalse((run / "idea.md").exists())
