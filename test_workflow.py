"""Offline integration check using scripted chat completions and the real GEPA engine."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import httpx
from openai import OpenAI

import auto_idea as app
from autoidea import models
from autoidea.research import CONTRIBUTION_CHECKS, DIMENSIONS, ResearchWorkflow, parse_review


REFERENCE = {"title": "Closest Baseline", "url": "https://doi.org/10.1234/baseline", "passage_urls": {}}
HYPOTHESIS = {"question": "固定数据划分后模型差异是否仍然存在？",
              "anchor": {"paper": "W1", "field": "contribution"},
              "observation": "测试样例使用了不同的数据划分。",
              "assumption": "模型结构造成准确率差异。",
              "insight": "需要控制数据划分后再比较模型。",
              "alternative": "差异来自样本组成。",
              "prediction": "统一留出集后两种解释产生不同预测。",
              "probe": "在同一留出集上比较。",
              "stakes": "决定优先核对数据还是模型。"}
LOCATED_POSITION = {"status": "located", "position": {"closest": "W1"}, "cards": {"W1": REFERENCE},
                    "selected_idea": HYPOTHESIS}
ASSESSMENT = {"gain": "empirical", "impact": "meaningful", "stress": "survives",
              "residual": "区分模型与数据划分的影响。",
              "counterexample": "同一数据划分下仍可比较不同模型。",
              "decision": "决定核对模型还是数据。"}
REFERENCE_SENTENCE = f"\n沿用 [Closest Baseline]({REFERENCE['url']}) 的固定数据划分对照。"


def scored_reply(scores, feedback, *, contribution_checks=None, evidence_issue=None, writing_notes=None,
                 scope_issue=None, assessment=ASSESSMENT):
    return json.dumps({
        "assessment": assessment,
        "scores": scores,
        "contribution_checks": contribution_checks or dict.fromkeys(CONTRIBUTION_CHECKS, scores["contribution"]),
        "evidence_issue": evidence_issue,
        "writing_notes": writing_notes,
        "scope_issue": scope_issue,
        "feedback": feedback,
    })


class WorkflowTest(unittest.TestCase):
    def test_hybrid_profile_routes_gemini_api_and_chatgpt_reviewer(self):
        calls = []

        def respond(request):
            payload = json.loads(request.content)
            name = payload["model"]
            calls.append((str(request.url), name, request.headers["Authorization"], payload.get("reasoning_effort")))
            return httpx.Response(200, json={
                "id": "offline", "object": "chat.completion", "created": 0, "model": name,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "OK"}}],
            })

        env = {"NEWAPI_BASE_URL": "https://newapi.example.invalid/v1", "NEWAPI_KEY": "test-gemini", "OPUS_KEY": "test-opus",
               "OPENAI_API_KEY": "unused", "OPENAI_BASE_URL": "http://unused.invalid/v1"}
        with tempfile.TemporaryDirectory() as tmp, httpx.Client(transport=httpx.MockTransport(respond)) as http:
            env["AUTO_IDEA_USAGE_LOG"] = str(Path(tmp) / "usage.jsonl")
            def client(**kwargs):
                self.assertEqual(kwargs["api_key"], "test-gemini")
                self.assertEqual(kwargs["max_retries"], 0)
                return OpenAI(http_client=http, **kwargs)

            with patch.dict("os.environ", env), patch.object(models, "OpenAI", side_effect=client), \
                 patch.object(models, "CodexTextClient") as codex_factory:
                codex = codex_factory.return_value
                codex.complete.return_value = "OK"
                codex.last_usage = {"input_tokens": 42, "output_tokens": 2}
                codex.last_thread_id = "offline-review"
                selected = models.Models("newapi")
                messages = [{"role": "user", "content": "材料"}]
                selected.complete(selected.generator, messages)
                selected.complete(selected.reviewer, messages)
                selected.reflect("训练反馈")
                self.assertEqual(selected.reviewer, "gpt-6.3-astra")
                self.assertEqual(selected.reflector, selected.reviewer)
                codex_factory.assert_called_once_with(model="gpt-6.3-astra")
                self.assertEqual(codex.complete.call_count, 2)
                reflected = codex.complete.call_args.args[0]
                self.assertEqual([m["role"] for m in reflected], ["system", "user"])
                self.assertEqual(reflected[-1]["content"], "训练反馈")
                records = [json.loads(line) for line in Path(env["AUTO_IDEA_USAGE_LOG"]).read_text().splitlines()]
                self.assertEqual([r["backend"] for r in records],
                                 ["openai-compatible-api", "codex-chatgpt", "codex-chatgpt"])
                self.assertTrue(all(r["reasoning_effort"] == "xhigh" for r in records))
        endpoint = "https://newapi.example.invalid/v1/chat/completions"
        self.assertEqual(calls, [(endpoint, "gemini-4-neon", "Bearer test-gemini", "xhigh")])

    def test_truncated_api_answer_keeps_reported_usage(self):
        def respond(request):
            return httpx.Response(200, json={
                "id": "truncated", "object": "chat.completion", "created": 0, "model": "writer",
                "choices": [{"index": 0, "finish_reason": "length",
                             "message": {"role": "assistant", "content": "partial"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            })
        with tempfile.TemporaryDirectory() as tmp, httpx.Client(transport=httpx.MockTransport(respond)) as http:
            env = {"AUTO_IDEA_MODEL": "writer", "AUTO_IDEA_USAGE_LOG": str(Path(tmp) / "usage.jsonl")}
            client = OpenAI(api_key="offline", http_client=http)
            with patch.dict("os.environ", env), patch.object(models, "OpenAI", return_value=client):
                selected = models.Models()
                with self.assertRaisesRegex(ValueError, "截断"):
                    selected.complete("writer", [{"role": "user", "content": "material"}])
            record = json.loads(Path(env["AUTO_IDEA_USAGE_LOG"]).read_text())
            self.assertEqual(record["status"], "error")
            self.assertEqual(record["usage"]["completion_tokens"], 20)
            self.assertEqual(record["request_id"], "truncated")

    def test_optimize_then_generate(self):
        reflections = []
        writer_inputs = []
        judge_inputs = []
        framework = app.read_prompt(app.FRAMEWORK)
        replacement = "## 如何发现问题\n请比较配对样本，预先定义否证条件。\n\n## 正文\n写出预期差异。"

        def respond(request):
            payload = json.loads(request.content)
            messages = payload["messages"]
            model = payload["model"]
            if model == "reflect":
                reflections.append(messages[-1]["content"])
                text = f"```\n{replacement}\n```"
            elif model == "judge":
                material = json.loads(messages[-1]["content"])
                self.assertEqual(material["research_preferences"], framework)
                judge_inputs.append(material["brief"])
                idea = material["proposal"]
                value = 5 if "配对对照" in idea else 2
                text = scored_reply(dict.fromkeys(DIMENSIONS, value), "请预先定义配对差值。",
                                    scope_issue="目标过大，应收敛到一项可验证贡献。" if value == 2 else None)
            else:
                self.assertEqual(model, "writer")
                self.assertEqual(messages[0]["content"].count(framework), 1)
                writer_inputs.append(messages[-1]["content"])
                text = "配对对照方案" + REFERENCE_SENTENCE if messages[0]["content"].startswith(replacement) else "初始方案"
            return httpx.Response(200, json={
                "id": "offline", "object": "chat.completion", "created": 0, "model": model,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": text}}],
            })

        env = {"AUTO_IDEA_MODEL": "writer", "AUTO_IDEA_JUDGE_MODEL": "judge",
               "AUTO_IDEA_REFLECTION_MODEL": "reflect"}
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", env):
            root = Path(tmp)
            briefs = root / "briefs.json"
            paper_a, paper_b = root / "a.md", root / "b.txt"
            paper_a.write_text("训练论文记录", encoding="utf-8")
            paper_b.write_text("留出论文记录", encoding="utf-8")
            briefs.write_text(json.dumps({
                "train": [{"brief": "训练题", "papers": ["a.md"]}],
                "validation": [{"brief": "留出题", "papers": ["b.txt"]}],
            }))
            client = OpenAI(api_key="offline", http_client=httpx.Client(transport=httpx.MockTransport(respond)))
            with client, patch.object(models, "OpenAI", return_value=client):
                with patch("sys.argv", ["auto-idea", "optimize", "--budget", "5",
                                        "--data", str(briefs), "--out", str(root)]), redirect_stdout(io.StringIO()):
                    app.main()
                winner, = root.glob("run-*/best-prompt.md")
                self.assertEqual(winner.read_text().strip(), replacement)
                self.assertTrue(reflections)
                self.assertIn("请预先定义配对差值", reflections[0])
                self.assertIn("训练题", reflections[0])
                self.assertIn("训练论文记录", reflections[0])
                self.assertNotIn("留出题", "\n".join(reflections))
                self.assertNotIn("留出论文记录", "\n".join(reflections))
                self.assertEqual(winner.with_name("framework.md").read_text().strip(), framework)
                self.assertNotIn(framework, winner.read_text())
                report = json.loads(winner.with_name("result.json").read_text())
                self.assertEqual(report["max_dimension_score"], 5)
                self.assertEqual(report["result"]["val_aggregate_scores"], [-1.0, 1.0])
                output = io.StringIO()
                saved = root / "idea.md"
                generate = ["auto-idea", "generate", "新任务", "--out", tmp, "--prompt", str(winner),
                            "--paper", str(paper_a), "--paper", str(paper_b), "--save", str(saved)]
                with patch("sys.argv", generate), redirect_stdout(output), \
                     patch.object(app, "prepare_position", return_value=LOCATED_POSITION) as locate:
                    app.main()
                self.assertEqual(locate.call_args.args[1].strategy, "请比较配对样本，预先定义否证条件。")
                self.assertIn("配对对照方案", output.getvalue())
                self.assertIn("综合分 1.000", output.getvalue())
                self.assertEqual(saved.read_text(), "配对对照方案" + REFERENCE_SENTENCE + "\n")
                self.assertEqual(json.loads(writer_inputs[-1]), judge_inputs[-1])
                evidence = json.loads(judge_inputs[-1]["research_task"])
                self.assertEqual(evidence["brief"], "新任务")
                self.assertEqual([p["id"] for p in evidence["papers"]], ["P1", "P2"])
                self.assertEqual([p["text"] for p in evidence["papers"]], ["训练论文记录", "留出论文记录"])

    def test_refine_compares_actual_markdown_and_retains_better_version(self):
        seed = "# 图像分类\n使用统一的数据划分。\n"
        tied = "# 图像分类\n将同一项贡献换一种表述。"
        improved = "# 图像分类\n在统一的留出集上比较准确率。\n```text\n主指标\n```" + REFERENCE_SENTENCE
        drafts = iter([tied, improved, seed])
        values = {seed: [1, 0, 2, 1, 1], tied: [1, 0, 2, 1, 1], improved: [3, 3, 2, 2, 3]}
        writer_calls, judge_calls = [], []

        def complete(model, messages):
            material = json.loads(messages[-1]["content"])
            if model == "writer":
                writer_calls.append(material)
                return next(drafts)
            self.assertEqual(model, "judge")
            self.assertEqual(material["research_preferences"], app.read_prompt(app.FRAMEWORK))
            judge_calls.append(material)
            doc = material["proposal"]
            return scored_reply(dict(zip(DIMENSIONS, values[doc])), "检查各组的数据划分，见 P1。" + doc.splitlines()[1])

        with tempfile.TemporaryDirectory() as tmp, patch.object(app, "Models") as factory:
            root = Path(tmp)
            source = root / "idea.md"
            source.write_text(seed)
            paper = root / "paper.md"
            paper.write_text("各组的数据划分应相同。")
            api = factory.return_value
            api.generator, api.reviewer, api.complete.side_effect = "writer", "judge", complete
            args = ["auto-idea", "refine", str(source), "--rounds", "3", "--brief", "控制数据集",
                    "--paper", str(paper), "--out", str(root)]
            with patch("sys.argv", args), redirect_stdout(io.StringIO()), \
                 patch("autoidea.refinement.prepare_position", return_value=LOCATED_POSITION):
                app.main()
            winner, = root.glob("refine-*/idea.md")
            report = json.loads(winner.with_name("result.json").read_text())
            self.assertEqual(source.read_text(), seed)
            self.assertEqual(winner.read_text(), improved)
            self.assertEqual([r["accepted"] for r in report["revisions"]], [False, True, False])
            self.assertEqual([j["proposal"] for j in judge_calls], [seed, tied, improved])
            self.assertEqual([w["current_draft"] for w in writer_calls], [seed, seed, improved])
            self.assertEqual(writer_calls[1]["last_unsuccessful_revision"]["draft"], tied)
            self.assertIn("数据划分", writer_calls[0]["feedback"])
            for context in [w["context"] for w in writer_calls] + [j["brief"] for j in judge_calls]:
                self.assertEqual(context["initial_draft_for_scope"], seed)
                task = json.loads(context["research_task"])
                self.assertEqual(task["brief"], "控制数据集")
                self.assertEqual(task["papers"][0]["text"], paper.read_text())

    def test_only_full_marks_stop_before_revision(self):
        initial = "# 已有提案" + REFERENCE_SENTENCE + "\n"
        improved = "# 完成验证设计的提案" + REFERENCE_SENTENCE
        perfect_review = scored_reply(dict.fromkeys(DIMENSIONS, 5), "充分")
        for initial_points, paper_points in ((3, 3), (4, 4), (5, 2), (5, 5)):
            with self.subTest(initial_points=initial_points, paper_points=paper_points), tempfile.TemporaryDirectory() as tmp, \
                 patch.object(app, "Models") as factory:
                root = Path(tmp)
                source = root / "idea.md"
                source.write_text(initial)
                api = factory.return_value
                initial_scores = {**dict.fromkeys(DIMENSIONS, initial_points), "paper_sufficiency": paper_points}
                first_review = scored_reply(initial_scores, "评审意见")
                api.complete.side_effect = [first_review, improved, perfect_review]
                api.generator, api.reviewer = "writer", "judge"
                with patch("sys.argv", ["auto-idea", "refine", str(source), "--out", tmp]), redirect_stdout(io.StringIO()), \
                     patch("autoidea.refinement.prepare_position", return_value=LOCATED_POSITION):
                    app.main()
                winner, = root.glob("refine-*/idea.md")
                report = json.loads(winner.with_name("result.json").read_text())
                needs_revision = initial_points < 5 or paper_points < 5
                self.assertEqual(winner.read_text(), improved if needs_revision else initial)
                self.assertEqual(api.complete.call_count, 3 if needs_revision else 1)
                self.assertEqual(report["max_dimension_score"], 5)
                self.assertEqual(report["initial_review"]["score"], sum(initial_scores.values()) / 25)
                self.assertEqual(report["initial_review"]["objective_scores"]["paper_sufficiency"], paper_points)
                self.assertEqual(report["status"], "perfect_review")
                self.assertEqual(len(report["revisions"]), int(needs_revision))

    def test_reject_invalid_judge_scores(self):
        for invalid in (True, -1, 6, 2.0, "2"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_review(json.dumps({"scores": dict.fromkeys(DIMENSIONS, invalid), "feedback": "x"}))

    def test_auxiliary_scores_do_not_overwrite_scientific_judgment(self):
        scores = {**dict.fromkeys(DIMENSIONS, 5), "contribution": 4}
        checks = {"innovation": 5, "novelty": 3, "distinction": 5}
        reply = scored_reply(scores, "请补做原文对照。", contribution_checks=checks)
        review = parse_review(reply, check_position=True)
        self.assertEqual(review.objective_scores["contribution"], 4)
        self.assertEqual(review.objective_scores["novelty"], 3)
        self.assertEqual(review.objective_scores["relevance"], 5)
        self.assertNotIn("acl_language", review.objective_scores)
        self.assertEqual(review.score, 24 / 25)
        self.assertIn("区分度 5/5", review.feedback)
        legacy = json.loads(reply)
        legacy["acl_language"] = 1
        recovered = parse_review(json.dumps(legacy), check_position=True)
        self.assertEqual(recovered, review)

    def test_missing_citation_in_prose_does_not_lower_scientific_score(self):
        with patch.object(models, "Models") as factory:
            api = factory.return_value
            api.complete.return_value = scored_reply(
                dict.fromkeys(DIMENSIONS, 5), "暂未识别缺口。",
                writing_notes="正文补上 Closest Baseline 的引用。",
            )
            position = {**LOCATED_POSITION, "cards": {
                **LOCATED_POSITION["cards"],
                "W2": {"title": "Another Baseline", "url": "https://doi.org/10.1234/another"},
            }}
            context = {"research_task": json.dumps({"brief": "AI 领域的研究选题"}, ensure_ascii=False),
                       "research_position": position}
            review = ResearchWorkflow(api, "").evaluate({"input": context}, "新研究引用 Another Baseline")
            self.assertEqual(api.complete.call_count, 1)
            self.assertNotIn("acl_language", api.complete.call_args.args[1][0]["content"])
            self.assertEqual(review.score, 1.0)
            self.assertIsNone(review.evidence_issue)
            self.assertIn("Closest Baseline", review.writing_notes)

    def test_scientific_evidence_gap_blocks_selection_without_replacing_scores(self):
        invalid = [
            ({"status": "located"}, None, "缺少可核对的参照论文证据"),
            (LOCATED_POSITION, "决定新颖性的 baseline 实测范围尚无法核验。", "baseline 实测范围"),
        ]
        for position, issue, expected_note in invalid:
            with self.subTest(issue=issue), tempfile.TemporaryDirectory() as tmp, \
                 patch.object(app, "Models") as factory:
                draft = "按相同预算比较检索方法。"
                source = Path(tmp) / "idea.md"
                source.write_text(draft)
                api = factory.return_value
                api.generator, api.reviewer = "writer", "judge"
                full_marks = scored_reply(dict.fromkeys(DIMENSIONS, 5), "评分意见", evidence_issue=issue)
                api.complete.side_effect = [full_marks, draft]
                with patch("sys.argv", ["auto-idea", "refine", str(source), "--out", tmp, "--rounds", "1"]), \
                     redirect_stdout(io.StringIO()), \
                     patch("autoidea.refinement.prepare_position", return_value=position):
                    app.main()
                record, = Path(tmp).glob("refine-*/result.json")
                report = json.loads(record.read_text())
                self.assertEqual(report["status"], "awaiting_revision")
                self.assertNotIn("selected_review", report)
                self.assertEqual(report["last_review"]["score"], 1.0)
                self.assertEqual(report["last_review"]["objective_scores"]["contribution"], 5)
                self.assertIn(expected_note, report["last_review"]["evidence_issue"])
                self.assertIn(expected_note, report["last_review"]["feedback"])

    def test_writing_advice_does_not_trigger_another_idea_revision(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(app, "Models") as factory:
            draft = "同一数据集下调整特征缩放，判断差异来自预处理还是分类器。"
            root = Path(tmp)
            source = root / "idea.md"
            source.write_text(draft)
            api = factory.return_value
            api.generator, api.reviewer = "writer", "judge"
            api.complete.return_value = scored_reply(dict.fromkeys(DIMENSIONS, 5), "该诊断有独立信息价值。",
                writing_notes="把输入已有的参照标题和链接补入正文，稍后列出样本规模。")
            with patch("sys.argv", ["auto-idea", "refine", str(source), "--out", tmp]), \
                 redirect_stdout(io.StringIO()), \
                 patch("autoidea.refinement.prepare_position", return_value=LOCATED_POSITION):
                app.main()
            output, = root.glob("refine-*/result.json")
            result = json.loads(output.read_text())
            self.assertEqual(api.complete.call_count, 1)
            self.assertEqual(result["status"], "perfect_review")
            self.assertEqual(result["revisions"], [])
            self.assertIn("样本规模", result["selected_review"]["writing_notes"])

    def test_scope_issue_requires_revision_even_with_high_scientific_scores(self):
        for issue in ("过小，仅修复一个人为组合而没有可复用认识。", "过大，同时解决多个独立问题。"):
            with self.subTest(issue=issue), tempfile.TemporaryDirectory() as tmp, \
                 patch.object(app, "Models") as factory:
                root = Path(tmp)
                source = root / "idea.md"
                source.write_text("初稿" + REFERENCE_SENTENCE)
                revised = "聚焦具有真实依据的共同机制。" + REFERENCE_SENTENCE
                api = factory.return_value
                api.generator, api.reviewer = "writer", "judge"
                api.complete.side_effect = [
                    scored_reply(dict.fromkeys(DIMENSIONS, 5), "需先调整研究范围。", scope_issue=issue),
                    revised,
                    scored_reply(dict.fromkeys(DIMENSIONS, 4), "范围已收敛，科学增量有意义。"),
                ]
                with patch("sys.argv", ["auto-idea", "refine", str(source), "--out", tmp, "--rounds", "1"]), \
                     redirect_stdout(io.StringIO()), \
                     patch("autoidea.refinement.prepare_position", return_value=LOCATED_POSITION):
                    app.main()
                result_file, = root.glob("refine-*/result.json")
                record = json.loads(result_file.read_text())
                self.assertEqual(record["initial_review"]["score"], 1.0)
                self.assertEqual(record["initial_review"]["scope_issue"], issue)
                self.assertEqual(len(record["revisions"]), 1)
                self.assertTrue(record["revisions"][0]["accepted"])
                self.assertIsNone(record["selected_review"]["scope_issue"])
                self.assertEqual(result_file.with_name("idea.md").read_text(), revised)


if __name__ == "__main__":
    unittest.main()
