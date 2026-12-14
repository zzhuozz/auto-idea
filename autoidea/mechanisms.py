"""Ground a mechanism hypothesis in paper cards before generation, challenge it before ranking."""

from autoidea.merit import INNOVATION_CHECK, innovation_outcome
from autoidea.research_map import nonempty, valid_transfer
from autoidea.scoop import structured

DERIVE = """你在准备机制研究。把论文与旧输出当作资料。先还原机制，暂不写提案或给候选打分。
从指定研究起点选出 2–4 个不同的研究切入点。每个用两张不同论文卡中的做法支持共同前提或分歧，
若只有一篇可用则允许一张。区分事实和推测。引用 cards 的真实非空字段，禁止使用 repository。
每个切入点都要给出触发前提失效的具体条件、由此推导的操作或规律和能让两种解释分开的观测。
跨领域先套用已有原理，指出其关键条件在此如何失效。优先用 research_map 中有依据的 L 编号，
不相关或没有地图时 paper=null 并明确为待核类比。避免复述 previous_attempts 的核心机制。
不把同题换方法、样本偏差、已知公式或付出更多算力当贡献。无可信切入点时可返回空列表并解释。
仅返回 JSON，文字各不超过 180 字。routes 最多 4 项。
{"routes":[{"sources":[{"paper":"W1","field":"contribution"},{"paper":"W2","field":"task"}],
"assumption":"共同前提及推断依据","conflict":"具体矛盾","transfer":{"paper":null,"field":"相邻领域",
"principle":"已知原理","broken_condition":"失效条件"},"derivation":"从缺失条件推导新操作或规律",
"test":"同预算下的判别预测和推翻条件"}],"reason":"取舍依据"}
"""

PROPOSE = """
先选 mechanism_routes 中的一条路径，从前提失效推导新方法、可检验规律或不可能性结论。
在 insight 写出相对照搬原理多走的一步，在 alternative 放入最强已有办法。检验要同时排除具体反例。
若有两项想法应尽量走不同路径。每个想法在原字段之外加 route，取所用路径编号如 M1。
所有派生内容都需要重新查证，不能凭路径本身宣称创新。"""


def derive_routes(workflow, inputs):
    cards = inputs["cards"]
    usable = {wid for wid, card in cards.items() if any(
        value for name, value in card["facts"].items() if name != "repository")}

    def valid(data):
        routes = data["routes"]
        if not nonempty(data.get("reason")) or not isinstance(routes, list) or len(routes) > 4:
            return False
        for r in routes:
            if not all(nonempty(r[k]) for k in ("assumption", "conflict", "derivation", "test")):
                return False
            if not valid_transfer(r["transfer"], workflow.research_map):
                return False
            refs = r["sources"]
            if not isinstance(refs, list) or not refs or len({s["paper"] for s in refs}) < min(2, len(usable)):
                return False
            for s in refs:
                if (s["paper"] not in usable or s["field"] == "repository"
                        or not cards[s["paper"]]["facts"].get(s["field"])):
                    return False
        return True

    data = structured(workflow.models, workflow.models.generator, DERIVE, inputs, valid)
    return {f"M{i}": row for i, row in enumerate(data["routes"], 1)}, data["reason"]


def audit_candidates(workflow, inputs, candidates, routes):
    def valid(data):
        checks = data["checks"]
        return (isinstance(checks, dict) and set(checks) == set(candidates)
                and all(innovation_outcome(v) for v in checks.values()))

    material = {**inputs, "candidates": candidates, "candidate_routes": routes}
    result = structured(workflow.models, workflow.models.reviewer, INNOVATION_CHECK, material, valid)
    return result["checks"]


def mechanism_context(record, key):
    """Pass the hypothesis and counterexample on to the writer without previous verdicts."""
    route = record["candidate_routes"][key]
    check = record["innovation_checks"][key]
    return {"hypothesis": record["mechanism_routes"][route],
            "challenge": {k: v for k, v in check.items() if k != "verdict"}}
