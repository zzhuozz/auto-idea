"""GEPA search, validation and export of the selected instruction."""

import json
from pathlib import Path
from tempfile import mkdtemp

import gepa

from autoidea.research import MAX_DIMENSION_SCORE


REFLECTION_PROMPT = """你负责改进跨研究任务复用的生成指令。

当前候选指令
<curr_param>

训练样例及反馈
<side_info>

工作步骤
1. 对照每条输入、实际输出和评语，定位生成器漏掉的行为。区分单题材料缺失、评语错误和可跨题修复的指令缺陷。
2. 优先处理阻碍科研判断的问题，例如核心主张无引用、没有强 baseline、领域迁移缺事实依据、对照信息不公平或指标无法区分预测。
区分科学评价与 writing_notes。改写排版、补写材料中已有的引用或扩充章节属于表达修正，不能当作 idea 科学质量提高的依据。
3. 选择能覆盖实际失误的少量修改，写成可执行动作。明确输入中找什么证据、正文交代什么，以及证据不足时如何处理。
4. 保留已经有用的结构和输出约定。新增模块、硬门槛或统一样本数需有跨题依据。某篇训练论文、特定数据集答案或个人信息不要写成所有任务的要求。
5. 样例中针对诊断、理论、方法或资源的建议应按题型适用。真实用户结果和受控反例的证据要求分别说明。
6. 核对修改能否纠正所见失误，以及会不会让另一条样例更难得到有依据的提案。评语仅按其给出的证据采用。

输出
只给一份完整的新版生成指令，放在一个 Markdown 代码围栏中。
指令需可直接替换当前候选，并保留对参照文章、可比 baseline、可证伪实验和缺口处理的要求。
不添加对本次训练成绩的承诺或模型自评分。
"""


def optimize(out, budget, train, validation, prompt, workflow):
    def evaluate_candidate(data, proposal):
        review = workflow.evaluate(data, proposal, design_only=True)
        if review.scope_issue:
            return review._replace(score=-1.0)
        return review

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
        reflection_lm=workflow.models.reflect,
        reflection_prompt_template=REFLECTION_PROMPT,
        reflection_minibatch_size=min(2, len(train)),
        candidate_selection_strategy="pareto",
        max_metric_calls=budget,
        run_dir=str(run),
    )
    report = {
        "generator": workflow.models.generator,
        "reviewer": workflow.models.reviewer,
        "reflector": workflow.models.reflector,
        "max_dimension_score": MAX_DIMENSION_SCORE,
        "validation_briefs": [item["input"] for item in validation],
        "result": result.to_dict(),
    }
    (run / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    winner = run / "best-prompt.md"
    winner.write_text(result.best_candidate["generator"] + "\n", encoding="utf-8")
    print(f"验证集均分（满分 1）：初始 {result.val_aggregate_scores[0]:.3f}，"
          f"入选 {result.val_aggregate_scores[result.best_idx]:.3f}\n入选提示词：{winner}")
