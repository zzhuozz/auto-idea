"""GEPA search, validation and export of the selected instruction."""

from pathlib import Path
from tempfile import mkdtemp

import gepa

from autoidea.discovery import strategy_from_prompt
from autoidea.evidence import write_json
from autoidea.merit import scientific_status
from autoidea.research import MAX_DIMENSION_SCORE


REFLECTION_PROMPT = """你负责改进跨研究任务复用的生成指令。

当前候选指令
<curr_param>

训练样例及反馈
<side_info>

工作步骤
1. 对照每条输入、实际输出和评语，定位生成器漏掉的行为。区分单题材料缺失、评语错误和可跨题修复的指令缺陷。
2. 先读每次评审的剩余增量、反例和投入判断。发现把规格当创新、靠罕见条件制造空白、推论被反例推翻时，改变选题或推理步骤。说明怎样在新任务上主动寻找能推翻原想法的例子、比较不同解释和放弃无价值的问题。
区分科学评价与 writing_notes。改写排版、补写材料中已有的引用或扩充章节属于表达修正，不能当作 idea 科学质量提高的依据。
3. 选择能覆盖实际失误的少量修改，写成可执行动作。明确输入中找什么证据、正文交代什么，以及证据不足时如何处理。
4. 保留已经有用的结构和输出约定。新增模块、硬门槛或统一样本数需有跨题依据。某篇训练论文、特定数据集答案或个人信息不要写成所有任务的要求。
5. 样例中针对诊断、理论、方法或资源的建议应按题型适用。真实用户结果和受控反例的证据要求分别说明。
6. 核对修改能否纠正所见失误，以及会不会让另一条样例更难得到有依据的提案。评语仅按其给出的证据采用。
7. 保留单独的二级标题「## 如何发现问题」。在该节提炼可迁移的构思方法，重点写遇到失败时如何改变问题或区分解释。程序会单独抽取本节交给构思者。在下一节再写长稿格式、引用规范和实验模板。

输出
只给一份完整的新版生成指令，放在一个 Markdown 代码围栏中。
指令需可直接替换当前候选，并保留对参照文章、可比 baseline、可证伪实验和缺口处理的要求。
不添加对本次训练成绩的承诺或模型自评分。
"""


def optimize(out, budget, train, validation, prompt, workflow):
    def evaluate_candidate(data, proposal):
        review = workflow.evaluate(data, proposal, design_only=True)
        if review.scope_issue or review.evidence_issue or scientific_status(review) != "advance":
            return review._replace(score=-1.0)
        return review

    failure = None
    reflections = 0

    def reflect(messages):
        # GEPA may catch a failed batched reflection and retry it per task.
        nonlocal failure, reflections
        if failure is not None:
            raise failure
        try:
            response = workflow.models.reflect(messages)
        except Exception as error:
            failure = error
            raise
        reflections += 1
        return response

    out.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="run-", dir=out))
    print(f"本轮记录保存到 {run}", flush=True)
    (run / "framework.md").write_text(workflow.framework + "\n", encoding="utf-8")
    result = gepa.optimize(
        seed_candidate={"generator": prompt},
        trainset=train,
        valset=validation,
        task_lm=workflow.generate,
        evaluator=evaluate_candidate,
        reflection_lm=reflect,
        reflection_prompt_template=REFLECTION_PROMPT,
        reflection_minibatch_size=min(2, len(train)),
        candidate_selection_strategy="pareto",
        max_metric_calls=budget,
        stop_callbacks=[lambda state: failure is not None],
        run_dir=str(run),
    )
    report = {
        "generator": workflow.models.generator,
        "reviewer": workflow.models.reviewer,
        "reflector": workflow.models.reflector,
        "completed_reflections": reflections,
        "max_dimension_score": MAX_DIMENSION_SCORE,
        "validation_briefs": [item["input"] for item in validation],
        "result": result.to_dict(),
    }
    if failure is not None:
        write_json(run / "result.json", {**report, "status": "reflection_failed",
                                         "error_type": type(failure).__name__})
        raise ValueError(f"GEPA 反思失败（{type(failure).__name__}），未导出提示词。{failure}") from failure
    require_strategy = bool(strategy_from_prompt(prompt))
    eligible = [i for i, scores in enumerate(result.val_subscores)
                if len(scores) == len(validation) and all(score >= 0 for score in scores.values())
                and (not require_strategy or strategy_from_prompt(result.candidates[i]["generator"]))]
    if not eligible:
        write_json(run / "result.json", {**report, "status": "no_viable_prompt"})
        print("没有通过全部验证任务科学审查并保留原有构思章节的提示词，本次未导出。")
        return
    selected = max(eligible, key=result.val_aggregate_scores.__getitem__)
    write_json(run / "result.json", {**report, "status": "selected", "selected_idx": selected})
    winner = run / "best-prompt.md"
    winner.write_text(result.candidates[selected]["generator"] + "\n", encoding="utf-8")
    print(f"验证集均分（满分 1）：初始 {result.val_aggregate_scores[0]:.3f}，"
          f"入选 {result.val_aggregate_scores[selected]:.3f}\n入选提示词：{winner}")
