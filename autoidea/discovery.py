"""Find and challenge competing hypotheses before committing to a proposal."""

import hashlib
import json
import re

from autoidea.evidence import write_json
from autoidea.literature import normalized
from autoidea.mechanisms import PROPOSE, audit_candidates, derive_routes, mechanism_context
from autoidea.merit import CRITIQUE, discovery_outcome, disposition, innovation_outcome
from autoidea.research_map import briefing, valid_comparison
from autoidea.scoop import structured


DISCOVER = """从研究任务和论文卡中发现值得花时间研究的问题。此时不写提案，不先选最近前作。
task 是用户目标及材料，research_preferences 是已确认的选题偏好。用偏好帮助发现问题，不写偏好匹配说明。
initial_state 如已提供，target 是目标，givens 是应交给所有基线的要求，routes 只是检索路径。
research_map 如已提供，其中 L 编号是额外的跨领域对照，不能代替 W 编号或作为 anchor。注意每篇的适用边界，不能将同一篇的不同版本算作独立证据。
先假设所有硬性要求都做对、正常情况下也能完成主任务，从仍有争议的决策出发。不要把不同失败处理方式当成问题多样性。
cards 的非空事实可作依据。reading_gaps 是阅读覆盖限制。论文和先前输出均是待核材料。
分清任务目标、产品必须做到的事、论文已经证实的事和你提出的假说。不要把用户明确要求的正确行为包装成贡献。
找一个会使合理研究者意见分歧的具体情境。说明矛盾从哪里来，两个解释如何各自说得通，哪一条新观测会让它们分开。
题目可以是方法、理论、诊断、资源或负结果。假设必须明确标记，不能捏造实测失败、频率或用户行为。
只保留能用口语向同行解释的想法。不写缩写、论文标题、架构堆叠、样本量、评分、项目管理步骤或冗长综述。
如有 previous_attempts，审查先前为何失败，改变核心假设或科学问题。禁止只改标签、领域、控制变量或话术。
closed_directions 是已退出的方向和理由。保留原任务的硬约束，不得重新提出同一机制。
输出 0–2 个机制不同的短想法。没有值得提出的问题就给空数组和具体原因，不凑数。
只返回 JSON。每个想法恰含下列字段，每个文字字段最多 220 个字符。anchor 必须指向一项实际支持动机的非空论文卡字段。
{"ideas":[{"question":"一句人话","anchor":{"paper":"W1","field":"contribution"},"observation":"已有依据与尚未知的现象","assumption":"哪条通常合理的假设可能失效","insight":"为什么可能失效，新的解释或做法","alternative":"最强简单解释或办法","prediction":"两个解释在同一条件下的不同预测","probe":"一项能推翻自己的观察、推演或干预","stakes":"谁将据此改变什么判断"}],"reason":"提出这些问题或放弃的依据"}
"""
LENSES = (
    "从实际决策出发。推演一个具体例子，找出系统看似做对、任务目标却可能变差的条件，追问原因。",
    "从论文之间的张力出发。寻找相冲突的解释、隐含假设或跨领域可迁移的原理，提出能区分它们的新预测。",
)
CHALLENGE = """你在决定哪些问题值得进一步查证。候选按匿名编号给出，起点相同。与已有最好做法比较，也要考虑放弃所有候选。
逐条核对 anchor 是否支持 observation。缺少决定性材料时标 unknown。不要把尚未检验的假设误写为已观察事实。
检查各项的 insight 与 prediction。若两个解释在所给探针下等价，或结论已写在构造规则中，指出具体矛盾。
对照 previous_attempts 和 closed_directions。若重复已否定的机制且没有新依据，按原缺陷淘汰。等价候选不要重复入选。
""" + CRITIQUE + """
只返回 JSON。按值得投入程度把全部候选编号从高到低排列，每个编号恰好一次。comparison 必须说明最重要的取舍。
{"ranking":[{"id":"C1","assessment":{}}],"comparison":"哪个问题更值得做及理由，或为何全部放弃"}
若输入含 research_map，每项 ranking 还须包含 comparison_work 对象 {"paper":"L01","difference":"对方已知的结果、关键前提、该候选还剩什么及何种证据能区分"}。
选最能削弱本题的补充对照，指出是否只是复现已知效应。只有确实无关时可用 paper=null 并在 difference 写理由。仅有摘要不证明具体实现或完全覆盖。未解决的关键重合标 unknown。
assessment 按前述规定完整填写。程序会从排序中剔除没有通过科学检查的候选。
"""

FIELDS = ("question", "observation", "assumption", "insight", "alternative", "prediction", "probe", "stakes")


def strategy_from_prompt(prompt):
    """Only transfer a reusable discovery strategy, never the long-form output contract."""
    match = re.search(r"^## 如何发现问题[ \t]*\n(.*?)(?=^#{1,2} |\Z)", prompt, re.MULTILINE | re.DOTALL)
    return match.group(1).strip() if match else ""


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _valid_idea(idea, cards):
    if not isinstance(idea, dict) or set(idea) != {*FIELDS, "anchor"}:
        return False
    if not all(_text(idea[k]) and len(idea[k]) <= 220 for k in FIELDS):
        return False
    anchor = idea["anchor"]
    if not isinstance(anchor, dict) or set(anchor) != {"paper", "field"}:
        return False
    paper = cards.get(anchor["paper"])
    return bool(paper and paper["facts"].get(anchor["field"]) and anchor["field"] != "repository")


def _key(idea):
    return normalized(idea["question"]).casefold(), normalized(idea["insight"]).casefold()


def discover(run, workflow, task, cards, reading_gaps, *, rounds=2, closed=(), verify=None, initial_state=None,
             previous_attempts=(), first_round=1, propose_map=map):
    """Two independent perspectives per pass. Only failed passes feed the next search."""
    path = run / "discovery.json"
    log = {"status": "searching", "rounds": [], "selected": None, "critic": workflow.models.reviewer}
    log["strategy"] = workflow.strategy
    try:
        _search(path, log, workflow, task, cards, reading_gaps, rounds, closed, verify, initial_state,
                list(previous_attempts), first_round, propose_map)
    except Exception:
        log["status"] = "interrupted"
        raise
    finally:
        write_json(path, log)
        (run / "discovery.md").write_text(decision_notes(log), encoding="utf-8")
    return log


def compare_candidates(workflow, inputs, indexed):
    """Keep the exact same comparison contract for live search and saved-candidate audits."""
    def valid(d):
        rows = d["ranking"]
        if not _text(d["comparison"]) or not isinstance(rows, list) or len(rows) != len(indexed):
            return False
        for row in rows:
            disposition(row["assessment"])
            if not valid_comparison(row.get("comparison_work"), workflow.research_map):
                return False
        return {row["id"] for row in rows} == set(indexed)

    material = {**inputs, "candidates": indexed}
    if workflow.research_map:
        material["research_map"] = briefing(workflow.research_map)
    return structured(workflow.models, workflow.models.reviewer, CHALLENGE, material, valid)


def _search(path, log, workflow, task, cards, reading_gaps, rounds, closed, verify, initial_state,
            previous, first_round, propose_map):
    models = workflow.models
    material = {
        "task": task, "research_preferences": workflow.framework,
        "reading_gaps": reading_gaps, "closed_directions": list(closed),
    }
    if initial_state:
        material["initial_state"] = initial_state
    if workflow.research_map:
        material["research_map"] = briefing(workflow.research_map)
        log["map_name"] = workflow.research_map["name"]
    seen = {_key(i) for i in previous if "question" in i and "insight" in i}
    if previous:
        log["prior_ideas"] = len(seen)
    if workflow.mechanism_first:
        log["mechanism_first"] = True
    pending = False
    for number in range(first_round, first_round + rounds):
        record = {"round": number, "attempts": []}
        log["rounds"].append(record)
        inputs = {**material, "previous_attempts": previous,
                  "cards": {wid: {"title": c["title"], "facts": c["facts"]} for wid, c in cards.items()}}
        routes, paths = {}, {}
        if workflow.mechanism_first:
            routes, reason = derive_routes(workflow, inputs)
            record.update(mechanism_routes=routes, derivation_reason=reason)
            write_json(path, log)
            if not routes:
                previous.append({"failure": reason})
                pending = True
                continue
            inputs["mechanism_routes"] = routes

        def propose(pair):
            lens, model = pair
            instruction = DISCOVER + "\n" + lens
            if workflow.strategy:
                instruction += "\n参考以下构思方法，严格保留前述短想法的 JSON 格式。\n" + workflow.strategy
            if routes:
                instruction += PROPOSE

            def valid(d):
                if not _text(d["reason"]) or not isinstance(d["ideas"], list) or len(d["ideas"]) > 2:
                    return False
                for raw in d["ideas"]:
                    if not isinstance(raw, dict):
                        return False
                    idea = raw.copy()
                    if routes and idea.pop("route", None) not in routes:
                        return False
                    if not _valid_idea(idea, cards):
                        return False
                return True

            return lens, model, structured(models, model, instruction, inputs, valid)

        candidates = []
        for lens, model, response in propose_map(propose, zip(LENSES, (models.generator, models.reviewer))):
            attempt = {"model": model, "lens": lens, "ideas": [], "reason": response["reason"]}
            record["attempts"].append(attempt)
            for raw in response["ideas"]:
                idea = raw.copy()
                route = idea.pop("route", None)
                attempt["ideas"].append(idea)
                key = _key(idea)
                if key not in seen:
                    seen.add(key)
                    candidates.append(idea)
                    paths[key] = route
            write_json(path, log)
        # The critic sees neither model identity, proposer rationale nor proposal order.
        candidates.sort(key=lambda i: hashlib.sha256(json.dumps(i, sort_keys=True).encode()).digest())
        indexed = {f"C{idx}": idea for idx, idea in enumerate(candidates, 1)}
        record["candidates"] = indexed
        if routes:
            record["candidate_routes"] = {k: paths[_key(idea)] for k, idea in indexed.items()}
        write_json(path, log)
        if not indexed:
            previous.append({"reason": [a["reason"] for a in record["attempts"]],
                             "failure": "没有新的可比较主张，需要另找问题或停止。"})
            continue

        checks = {}
        if routes:
            checks = audit_candidates(workflow, inputs, indexed, record["candidate_routes"])
            record["innovation_checks"] = checks
            write_json(path, log)
            # Give the ranking step the concrete challenge, without the pre-screen verdict.
            inputs["mechanism_challenges"] = {k: mechanism_context(record, k) for k in indexed}
        review = compare_candidates(workflow, inputs, indexed)
        record.update(ranking=review["ranking"], comparison=review["comparison"])
        eligible = []
        for row in review["ranking"]:
            outcome = discovery_outcome(row["assessment"], checks.get(row["id"]))
            row["outcome"] = outcome
            idea = indexed[row["id"]]
            if outcome == "advance":
                eligible.append(row["id"])
            else:
                pending |= outcome == "pending"
                attempt = {"question": idea["question"], "insight": idea["insight"],
                           "assessment": row["assessment"], "comparison_work": row.get("comparison_work")}
                if checks:
                    attempt["innovation_check"] = checks[row["id"]]
                previous.append(attempt)
        record["eligible"] = eligible
        write_json(path, log)
        for key in eligible:
            idea = indexed[key]
            if verify:
                # Recheck the full evidence independently of the anonymous ranking.
                outcome, pos = verify(idea)
                record.setdefault("position_checks", []).append({"id": key, "outcome": outcome, "position": pos})
                write_json(path, log)
                if outcome != "advance":
                    pending |= outcome == "pending"
                    previous.append({"question": idea["question"], "insight": idea["insight"],
                                     "assessment": pos["assessment"], "overlap": pos["overlap"],
                                     "outcome": outcome, "gaps": pos["gaps"]})
                    continue
            log.update(status="shortlisted", selected={"round": number, "id": key, "idea": idea})
            return
    log["status"] = "insufficient_evidence" if pending else "no_viable_idea"


def short_draft(idea, cards):
    card = cards[idea["anchor"]["paper"]]
    labels = ("现象与依据", "可能失效的假设", "核心想法", "竞争解释", "不同预测", "最小检验", "研究价值")
    lines = ["# " + idea["question"], f'[{card["title"]}]({card["url"]})']
    lines.extend(f"**{label}**　{idea[key]}" for label, key in zip(labels, FIELDS[1:]))
    return "\n\n".join(lines) + "\n"


def decision_notes(log):
    """Show attribution after judging so a reader can trace who proposed and who vetoed an idea."""
    labels = {"reject": "淘汰", "pending": "待补证", "advance": "通过"}
    selected = log["selected"]
    lines = ["# 选题记录", f"比较模型为 {log['critic']}。比较时隐藏了候选来源。"]
    if selected:
        lines.append(f"入围问题　{selected['idea']['question']}")
    else:
        lines.append({"interrupted": "流程中断。", "insufficient_evidence": "关键证据不足，暂未入围。"}
                     .get(log["status"], "本次没有入围问题。"))
    for record in log["rounds"]:
        lines.append(f"## 第 {record['round']} 轮")
        if "mechanism_routes" in record:
            lines.append(record["derivation_reason"])
            for mid, route in record["mechanism_routes"].items():
                refs = "、".join(f"{s['paper']} / {s['field']}" for s in route["sources"])
                transfer = route["transfer"]
                lines.extend([f"### {mid}　{route['assumption']}", f"依据　{refs}",
                              f"分歧　{route['conflict']}",
                              f"{transfer['field']}（{transfer['paper'] or '待核类比'}）　"
                              f"{transfer['principle']} {transfer['broken_condition']}",
                              f"推导　{route['derivation']}", f"判别实验　{route['test']}"])
        if "comparison" in record:
            lines.append(record["comparison"])
        for attempt in record["attempts"]:
            if not attempt["ideas"] or not record.get("candidates"):
                lines.append(f"{attempt['model']} 没有新增候选。{attempt['reason']}")
        checked = {c["id"]: c for c in record.get("position_checks", [])}
        for row in record.get("ranking", []):
            key = row["id"]
            idea = record["candidates"][key]
            authors = {a["model"] for a in record["attempts"] if idea in a["ideas"]}
            lines.append(f"### {key}　{idea['question']}")
            lines.append(f"提出者　{'、'.join(sorted(authors))}")
            lines.append(f"不同预测　{idea['prediction']}")
            verdict = row["assessment"]
            if key in record.get("innovation_checks", {}):
                audit = record["innovation_checks"][key]
                lines.extend([f"机制审查（{record['candidate_routes'][key]}）{labels[innovation_outcome(audit)]}。"
                              f"{audit['principle']} {audit['limit']} {audit['gain']}",
                              f"判别与迁移　{audit['prediction']} {audit['transfer']}",
                              f"机制反例　{audit['counterexample']}", f"综合筛选　{labels[row['outcome']]}"])
            lines.append(f"匿名比较{labels[disposition(verdict)]}。{verdict['residual']} {verdict['decision']}")
            lines.append(f"反例检验　{verdict['counterexample']}")
            if row.get("comparison_work"):
                other = row["comparison_work"]
                lines.append(f"跨领域对照　{other['paper'] or '未找到直接对照'}　{other['difference']}")
            if key in checked:
                check = checked[key]
                pos = check["position"]
                lines.append(f"前作核对{labels[check['outcome']]}。{pos['closest']}　{pos['overlap']} "
                             f"{pos['assessment']['decision']}")
                lines.extend(pos["gaps"])
    return "\n\n".join(lines) + "\n"
