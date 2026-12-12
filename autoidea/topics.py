"""Judge a research direction against its evidence and maintain a finite candidate pool."""

import json

from autoidea.literature import normalized
from autoidea.research import CORE_REFERENCE_REQUIREMENTS, PAPER_SCOPE_REQUIREMENTS, REFERENCE_REQUIREMENTS
from autoidea.scoop import strings, structured


DECIDE = """你负责判断当前方向是否值得继续投入一次研究验证。

输入
project 包含研究目标、原始资源限制、research_position 及可能的 closed_directions。
research_preferences 给用户的研究取向。判断剩余差异的优先级时，指出相关偏好及其在方法或验证中的具体体现。证据与决策价值优先，不能凭偏好标签决定继续。
draft 是当前稿。active_check 是本稿查新，earlier_checks 是同方向旧稿的查新。
previous_revision 记录最近返修结果，already_supplemented 表示本次判断已补查过一次。
当前稿决定研究问题，项目初稿用于核对共享范围。旧证据只在仍匹配当前主张时使用。

判断顺序
1. 锁定一条当前贡献，逐字选取 draft 中的连续原文作为 claim。
2. 找最强前作或简单方案，说明剩余差异具体影响谁的什么判断。
3. 核对前作已实测、只提出方案和未知部分。已核验正文及后续补充比摘要提供的支持更具体。
未录用、在审、arXiv 预印本和非顶会论文也可支持重合或剩余增量判断。不能因发表状态忽略相关证据，亦不能将未验证的作者主张当作已确立结果。
4. 判断是否有一个现有资源可以执行、结果能改变立项决定的最小实验。诊断、反例或合成控制实验按其实际主张范围评价。
5. 检查前一轮异议是否已处理，避免仅因稿件更长、轮次增加或分数提高而继续。
6. 核对研究范围是否适合一篇论文。只剩琐碎特例且缺少现实价值或共同机制时，说明如何提升问题或退出。目标过大时，先找可独立成文的核心子问题。keep 的 next_step 须落实有依据的范围调整。

动作含义
keep 表示有独立且值得检验的增量。可修复的表述、baseline 或实验细节在 next_step 指定一项优先修改。
investigate 表示决定重合范围的文献事实仍未查清。指出缺的是哪篇论文的哪个结果。queries 用 1–3 个简短公开检索词组，每条至多 180 字符。已经补查且仍缺证据时允许 queries=[]。
retire 表示已核验前作覆盖核心增量，或用户明确的目标使剩余差异失去价值。引用直接支持该判断的材料，并说明为什么收窄也不足以继续。
park 表示项目明确的资源、预算或权限限制，使最小关键验证无法执行。引用限制原文，并写具体重启条件。
资源「未确认」先检查能否用更小的验证回答当前问题。样本数、购买渠道或受试者数量等作者自定门槛，不能自动当作用户硬要求。
模型自身知识截止、检索限流、论文缺失或一次低分均不能证明方向已被覆盖。

输出约束
只输出 JSON。reason 写结论依据，next_step 写一项能改变判断的操作。
keep 的 basis 为 null 且 queries=[]。它需要 active_check 至少有一项已核验 matches。
investigate 的 basis 为 null。retire、park 的 queries=[] 且必须有可核对的 basis。
retire 引用 S 编号时，claim 用该匹配所属主张原句，basis 原样复用其 source 与整条短引，重合度须为 high 或 partial。也可用 P 编号及所给材料原句。
因目标不符而 retire，或因资源而 park 时，basis.source="project"，quote 逐字来自研究任务或项目初稿。
{"action": "keep", "claim": "当前稿中的连续原文", "reason": "前作、剩余差异及决策价值", "next_step": "最重要的一步验证或改动", "basis": null, "queries": []}
"""
ALTERNATIVES = r"""你负责在原方向退出后提出有证据依据的备选研究方向。

输入
project 给研究场景、硬约束、用户资源与已核验的科研定位。
previous_directions 给已尝试的稿件和退出决定。先确认每项退出理由及其证据适用于哪些主张。

构思步骤
1. 提取用户仍希望回答的上位问题，以及当前真正可用的数据、工具和方法。
2. 从已给参考论文的具体限制或已有分歧找候选。性能改进须有强 baseline，垂直迁移须有源方法及场景依据。
3. 对照退出理由，改变核心问题、机制或可检验预测。确认新题有哪项最小验证可以执行。
4. 若真实数据未落实，明确现有材料能回答多大的问题。受控诊断、理论或离线实验都应把结论限定到证据所支持的范围。
5. 选最有依据的一项。第二项只有在回答不同决策且具备独立验证路径时才给出。材料不足以形成任何合理候选时返回空列表。

每份草稿
用具体研究问题作标题。正文写明参照论文、已有发现、剩余差异、方法或诊断机制、最强对照、最小实验及退出条件。
引用输入中的真实标题和链接。把核心假设与已核验事实分开，给出支持简单方案的可能结果。
草稿以当前新问题为中心，保留所有仍适用的用户硬约束。

返回格式
只输出 {"drafts": ["# 具体研究问题\n完整 Markdown 草稿"]}。
drafts 最多两项，每项是完整字符串。换行按 JSON 标准转义。
""" + "\n" + REFERENCE_REQUIREMENTS + "\n" + CORE_REFERENCE_REQUIREMENTS + "\n" + PAPER_SCOPE_REQUIREMENTS


def project_sources(context):
    task = context["research_task"]
    sources = {}
    try:
        parsed = json.loads(task)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("papers"), list):
        sources = {p["id"]: p["text"] for p in parsed["papers"] if isinstance(p, dict)
                   and isinstance(p.get("id"), str) and isinstance(p.get("text"), str)}
        task = str(parsed.get("brief", task))
    return [task, context["initial_draft_for_scope"]], sources


def decide(workflow, draft, project, audit, history, supplemented, previous_revision):
    constraints, notes = project_sources(project)
    constraints.append(workflow.framework)

    def valid(data):
        action = data["action"]
        if not strings([data["claim"], data["reason"], data["next_step"]], 3) or data["claim"] not in draft:
            return False
        queries = data["queries"]
        if not strings(queries, 3) or any(len(q) > 180 for q in queries):
            return False
        if action == "investigate":
            return bool(queries) or supplemented
        if queries:
            return False
        if action == "keep":
            return any(claim["matches"] for claim in audit["claims"])
        basis = data["basis"]
        if not isinstance(basis, dict) or not strings([basis["source"], basis["quote"]], 2):
            return False
        source, quote = basis["source"], normalized(basis["quote"])
        if source == "project" and action in {"retire", "park"}:
            return any(quote in normalized(s) for s in constraints)
        if action == "retire":
            if source in notes:
                return quote in normalized(notes[source])
            return any(m.get("id") == source and m.get("overlap") in {"high", "partial"}
                       and quote == normalized(m.get("quote", ""))
                       for c in audit["claims"] if c["claim"] == data["claim"] for m in c["matches"])
        return False

    material = {"project": project, "draft": draft, "active_check": audit,
                "research_preferences": workflow.framework,
                "earlier_checks": [check for check in history if check != audit],
                "previous_revision": previous_revision,
                "already_supplemented": supplemented}
    return structured(workflow.models, workflow.models.reviewer, DECIDE, material, valid)


class TopicPool:
    def __init__(self, seed, candidates):
        self.entries = []
        self.auto_fill = not candidates
        self.add(seed, "initial")
        for source, draft in candidates:
            self.add(draft, source)

    def add(self, draft, source):
        key = normalized(draft).casefold()
        if any(key in (normalized(t["seed"]).casefold(), normalized(t["draft"]).casefold()) for t in self.entries):
            return
        self.entries.append({"id": f"T{len(self.entries) + 1}", "source": source,
                             "seed": draft, "draft": draft, "status": "queued", "decisions": []})

    def next_after_exit(self, workflow, project):
        if self.auto_fill:
            self.auto_fill = False
            closed = [{"draft": t["draft"], "decision": t["decisions"][-1]} for t in self.entries]
            material = {"project": project, "previous_directions": closed}
            instruction = ALTERNATIVES + "\n\n" + workflow.framework
            data = structured(workflow.models, workflow.models.generator, instruction, material,
                              lambda d: strings(d["drafts"], 2))
            for draft in data["drafts"]:
                self.add(draft, "generated")
        return next((t for t in self.entries if t["status"] == "queued"), None)
