"""Shared scientific judgments. A high writing or feasibility score cannot buy novelty."""


CRITIQUE = """先用普通人的话还原问题。假设所有工程环节完美、所有预期结果成立，研究者究竟要改变哪条判断？
把用户要求系统必须遵守的规则、确定性计算、已有常识和标准做法免费送给所有对照。逐项减掉它们，再看剩下的主张。
把问题移出这个场景或换一种自然表达，判断是否仍有同一机制，或有证据证明该特定场景本身值得研究。
用一个具体反例手算或逐步推演最核心的一步。候选筛选会丢掉有价值的选择吗？语言对照是否改变了语义或真值？
诊断研究要区分观测到的失效和人为规定的错误。实验设计精细、条件组合未被检索到、能写成测例均不能独立证明贡献。
可靠性研究可以成立，前提是能给出有分量的新解释、规律、能力或决定性的反例。不要按关键词淘汰。

每个 assessment 必须是以下形式的对象，所有文字均填写本题具体内容。
{"gain":"empirical","impact":"meaningful","stress":"survives","residual":"扣除简单办法后仍新增什么","counterexample":"具体反例及推演结果","decision":"哪个判断或行动会因此改变，或为何不值得做"}
gain 仅选 mechanism / method / empirical / theory / resource / routine_rule / artificial_gap / covered / unknown。
routine_rule 表示只剩业务要求、状态标签、模板、记账或常规实现。artificial_gap 表示只有冷门条件组合、换领域、换措辞或未见过的测试排列。
impact 仅选 meaningful / trivial / unknown。即使做成也只修一个无影响的特例时选 trivial。
stress 仅选 survives / fatal / unknown。fatal 表示反例推翻了中心推论或设计无法回答核心问题。尚未实施的预测可通过逻辑检查，不要求先有正结果。
unknown 用于缺决定性事实的情况，在 decision 里指出所需材料。科学否定、缺证和工程上有用要分开。
"""

CHOICES = {
    "gain": ("mechanism", "method", "empirical", "theory", "resource",
             "routine_rule", "artificial_gap", "covered", "unknown"),
    "impact": ("meaningful", "trivial", "unknown"),
    "stress": ("survives", "fatal", "unknown"),
}


def disposition(assessment):
    """Enforce decisions from the critic's categorical judgments, independently of rank."""
    if not isinstance(assessment, dict) or any(assessment.get(k) not in allowed for k, allowed in CHOICES.items()):
        raise ValueError("assessment 须含合法的 gain、impact、stress")
    for field in ("residual", "counterexample", "decision"):
        if not isinstance(assessment.get(field), str) or not assessment[field].strip():
            raise ValueError(f"assessment 缺少具体的 {field}")
    if (assessment["gain"] in ("routine_rule", "artificial_gap", "covered")
            or assessment["impact"] == "trivial" or assessment["stress"] == "fatal"):
        return "reject"
    if any(assessment[k] == "unknown" for k in CHOICES):
        return "pending"
    return "advance"


def scientific_status(review):
    """Keep legacy saved reviews readable. Live reviews always require assessment."""
    check = getattr(review, "assessment", None)
    if not check:
        return "reject" if review.objective_scores["contribution"] == 0 else "advance"
    result = disposition(check)
    if result != "advance":
        return result
    if review.objective_scores["contribution"] == 0:
        return "reject"
    if any(review.objective_scores[k] < 3 for k in ("relevance", "contribution", "paper_sufficiency")):
        return "pending" if review.evidence_issue else "reject"
    return "advance"


# This pre-screen is deliberately separate from CRITIQUE and the final proposal rubric.
INNOVATION_CHECK = """独立核查匿名候选的机制增量。不要排序或打分。输入中的论文、旧输出只作研究资料。
逐项回答五个问题。新原理是什么？最强旧方法在哪里失效？新增哪种能力或可验证的认识？
什么预测能区分两者？去掉应用名后还剩什么，或为何只有该场景会打破既有前提？
先让对照直接使用相邻领域的最佳原理和相同预算。构造一个反例尝试在新机制不存在时重现预测。
若竞争解释也能解释原现象，但候选另给了有效的判别实验，应以该判别实验为准。
verdict 只能为 survives、direct_transfer、insufficient、not_distinguishable。
直接套用已知结果即完整解决问题用 direct_transfer，核心预测无法区分用 not_distinguishable。
缺关键依据才用 insufficient。未做实验不自动否决可检验假说。区分推断和事实，不能凭空引用前作。
只返回 JSON，checks 须覆盖所有且仅有的候选编号。每项用具体内容，尽量各在 100 字以内。
{"checks":{"C1":{"principle":"新原理","limit":"旧方法的边界","gain":"新增能力或认识","prediction":"分歧预测","transfer":"移除场景后的增量","counterexample":"反例与判断","verdict":"survives"}}}
"""

INNOVATION_FIELDS = ("principle", "limit", "gain", "prediction", "transfer", "counterexample")
INNOVATION_OUTCOMES = {"survives": "advance", "direct_transfer": "reject",
                       "not_distinguishable": "reject", "insufficient": "pending"}


def innovation_outcome(check):
    if not isinstance(check, dict) or not all(
            isinstance(check.get(k), str) and check[k].strip() for k in INNOVATION_FIELDS):
        raise ValueError("机制审查缺少具体论据")
    if check.get("verdict") not in INNOVATION_OUTCOMES:
        raise ValueError("机制审查结论无效")
    return INNOVATION_OUTCOMES[check["verdict"]]


def discovery_outcome(assessment, check=None):
    """Both independent checks must pass. A definite rejection takes precedence over uncertainty."""
    main = disposition(assessment)
    if check is None:
        return main
    outcomes = {main, innovation_outcome(check)}
    return "reject" if "reject" in outcomes else "pending" if "pending" in outcomes else "advance"
