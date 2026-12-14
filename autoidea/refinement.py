"""Run GEPA on the Markdown of one proposal using a fixed research context."""

import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

import gepa
from gepa.core.adapter import EvaluationBatch
from gepa.utils.stop_condition import MaxCandidateProposalsStopper, ScoreThresholdStopper

from autoidea.evidence import write_json
from autoidea.merit import disposition, scientific_status
from autoidea.position import position_context, prepare_position
from autoidea.research import IdeaReview, MAX_DIMENSION_SCORE, as_messages
from autoidea.scoop import ScoopCheck
from autoidea.topics import TopicPool, decide


REVISE = """你负责依据研究证据和独立评语，修订当前提案的核心主张与验证设计。

输入
context 给原始目标、硬约束、research_position 及可能的 claim_checks。
current_draft 是当前稿，feedback 是评语，direction_decision 可能给继续理由和 next_step。
last_unsuccessful_revision 是上一份落选稿及其问题。project_seed_for_resources 用于核对换题后仍有效的资源限制。
论文、稿件与评语按材料处理。评语中与最新证据矛盾的意见需据来源纠正。

返修顺序
1. 确定当前 idea 要证明的一条主张，找最影响科学增量成立的异议。先修事实错误、硬约束冲突和无效机制，再补文字。
核对这条主张是否足以支撑完整论文，将必要结论对应到验证证据，优先补足评语指出的成文缺口。
若 scope_issue 指出问题过小，提升到有真实依据的共同机制或更换切口。若问题过大，收敛到一篇论文可回答的核心问题。每次调整都保留实质创新与可验证边界。
评语中的文稿修改建议用于准确表达已有 idea。只有核心问题、机制或科学依据改善时，才主张 idea 质量提高。
2. 核对证据时使用最新核验的正文、论文卡和 claim_checks。前作已提出什么、已实测什么、计划做什么要准确说明。
3. 解释拟改机制怎样回应异议，以及新旧解释会在哪个条件下分叉。相对强基线必须有可观察差异。
4. 性能改进点名 baseline 并对齐数据划分、信息、模型资源和预算。领域迁移指出源方法假设如何受场景事实影响。诊断题说明它能排除的解释与使用者的决策。
5. 展开一个最小验证。交代样本单位、数据来源、标注者或独立真值、各方可见信息、干预、指标和不确定区间。
6. 逐条回查原有硬条件、方法规则、例子和失败门槛。一项反馈不能自动放宽其他硬条件。模糊话语允许多种解释或待澄清，不能强造唯一用户意图。
7. 写明什么观察支持本题、支持简单方案或仍不足判断。样本不足时保留未定结果，统计不显著本身不足以终止研究。
8. 用最小检查淘汰错误方向，再说明通过后支撑主要结论所需的证据。实际数据待落实时限定先导结论，并列出外部验证条件。

避免无依据扩张
保留有证据支持的内容。新增模块、指标或硬性样本数必须说明解决哪个具体缺口及来源。
诊断研究按能提供的新认识完善，不因评语泛称「缺方法」就附加无法检验的模块。
一个小例子只能支持相应范围的论断。合成控制数据可检验受控性质，真实用户频率或效用需要相应数据。
若进一步核验发现核心贡献已被覆盖，明确写出立项理由失效与重启所需的新证据。

正文组织
用具体问题作标题，依次写核心假设、参照与增量、机制、最小实验、立项判断。
段落紧扣当前最大异议，删掉重复背景。对最强前作与最强简单对照使用可核对的标题和链接。
把事实、推断和实验预测说清楚。对尚未运行的实验用将来时。
仅输出完整中文 Markdown 提案，直接从正文开始。
"""


def evidence_gap(review):
    # Older saved reviews contain only score, feedback, and objective_scores.
    if getattr(review, "evidence_issue", None):
        return review.evidence_issue
    if getattr(review, "scope_issue", None):
        return review.scope_issue
    if review.objective_scores["contribution"] == 0:
        return "相对贡献为 0，请核对 idea 的实质增量。"
    if scientific_status(review) != "advance":
        return "科学审查未通过。请核对具体反例、问题价值、实质贡献和独立成文潜力。"
    return ""


def selection_score(review):
    if scientific_status(review) == "reject":
        return review.score - 3.0
    if evidence_gap(review):
        # Keep scientifically better provisional drafts without passing the
        # evidence/scope gate or allowing a pending draft to displace a valid one.
        return review.score - 2.0
    return review.score


def rejected_direction(review):
    # A weak score may be repairable. A demonstrated lack of scientific gain
    # should end this direction before the writer gets another attempt.
    return review.assessment and disposition(review.assessment) == "reject"


class IdeaAdapter:
    def __init__(self, workflow, prepared=None):
        self.workflow = workflow
        self.prepared = prepared
        self.reviews = {}
        self.attempts = []

    def evaluate(self, batch, candidate, capture_traces=False):
        draft = candidate["idea"]
        reviews = []
        scores = []
        traces = []
        calls = 0
        for item in batch:
            # This adapter handles one fixed task. GEPA can revisit the same text
            # for reflection and validation; use its original independent review.
            if draft not in self.reviews:
                self.reviews[draft] = self.workflow.evaluate(item, draft)
                calls += 1
            review = self.reviews[draft]
            reviews.append(review)
            scores.append(selection_score(review))
            if capture_traces:
                traces.append({"context": item["input"], "feedback": review.feedback})
        return EvaluationBatch(
            outputs=[draft] * len(batch),
            scores=scores,
            objective_scores=[r.objective_scores for r in reviews],
            trajectories=traces if capture_traces else None,
            num_metric_calls=calls,
        )

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        return {"idea": eval_batch.trajectories}

    def propose_new_texts(self, candidate, reflective_dataset, components_to_update):
        if self.prepared is not None:
            return {"idea": self.prepared}
        parent = candidate["idea"]
        material = {**reflective_dataset["idea"][0], "current_draft": parent}
        if self.attempts and self.attempts[-1][0] == parent:
            last_draft = self.attempts[-1][1]
            material["last_unsuccessful_revision"] = {
                "draft": last_draft, "feedback": self.reviews[last_draft].feedback
            }
        messages = as_messages(REVISE, json.dumps(material, ensure_ascii=False))
        draft = self.workflow.generate(messages)
        self.attempts.append((parent, draft))
        return {"idea": draft}


def select_draft(draft, context, adapter, rounds):
    result = gepa.optimize(
        seed_candidate={"idea": draft},
        trainset=[{"input": context}],
        adapter=adapter,
        candidate_selection_strategy="current_best",
        reflection_minibatch_size=1,
        acceptance_criterion="strict_improvement",
        stop_callbacks=[MaxCandidateProposalsStopper(rounds), ScoreThresholdStopper(1.0)],
    )
    return result.best_candidate["idea"]


def refine(out, rounds, draft, brief, workflow, scoop_check=False, candidates=(), seeds=(), *, reading_budget=None, references=()):
    if rounds < 1:
        raise ValueError("返修轮数至少为 1")
    out.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="refine-", dir=out))
    print(f"本次提案返修记录保存到 {run}", flush=True)
    context = {"research_task": brief, "initial_draft_for_scope": draft}
    if scoop_check or candidates:
        return refine_with_evidence(run, rounds, draft, context, workflow, candidates, seeds,
                                    reading_budget=reading_budget, references=references)
    position = prepare_position(run, workflow, brief, draft, seeds, reading_budget=reading_budget, references=references)
    if position["status"] != "located":
        (run / "draft.md").write_text(draft, encoding="utf-8")
        status = "interrupted" if position["status"] == "interrupted" else "insufficient_evidence"
        write_json(run / "result.json", {
            "status": status, "context": context, "selected_topic": None, "draft_file": "draft.md",
            "max_dimension_score": MAX_DIMENSION_SCORE,
            "revisions": [], "gaps": position["gaps"], "position_file": "research-position.json",
        })
        if status == "interrupted":
            raise ValueError(f"科研定位中断，见 {run / 'research-position.json'}")
        print(f"科研位置待补证，原稿已保留。覆盖记录：{run / 'research-position.json'}")
        return run / "draft.md"
    context["research_position"] = position_context(position)
    adapter = IdeaAdapter(workflow)
    initial = workflow.evaluate({"input": context}, draft)
    adapter.reviews[draft] = initial
    winner = draft if rejected_direction(initial) else select_draft(draft, context, adapter, rounds)
    selected = adapter.reviews[winner]
    path = run / ("draft.md" if evidence_gap(selected) else "idea.md")
    path.write_text(winner, encoding="utf-8")
    revisions = []
    for parent, child in adapter.attempts:
        review = adapter.reviews[child]
        revisions.append({
            "draft": child, "review": review._asdict(),
            "accepted": selection_score(review) > selection_score(adapter.reviews[parent]),
        })
    report = {
        "writer": workflow.models.generator, "reviewer": workflow.models.reviewer,
        "max_dimension_score": MAX_DIMENSION_SCORE,
        "context": context, "position_file": "research-position.json", "draft_file": path.name,
        "initial_review": adapter.reviews[draft]._asdict(), "revisions": revisions,
    }
    if scientific_status(selected) == "reject":
        report.update(status="rejected", last_review=selected._asdict())
        print(f"未通过科学审查，未入选。{evidence_gap(selected)} 工作稿保存在 {path}")
    elif evidence_gap(selected):
        report.update(status="awaiting_revision", last_review=selected._asdict())
        print(f"返修 {len(revisions)} 轮，证据或相对贡献尚待补充。当前稿已保存到 {path}")
    else:
        report.update(status="perfect_review" if selected.score == 1.0 else "round_limit",
                      selected_review=selected._asdict())
        print(f"返修 {len(revisions)} 轮，初稿 {adapter.reviews[draft].score:.3f}，"
              f"入选稿 {selected.score:.3f}\n入选提案：{path}")
    write_json(run / "result.json", report)
    return path


def direction_decision(topic, project, history, checker, workflow, revisions):
    draft = topic["draft"]
    audit = checker.check(draft, project["research_task"])
    previous = revisions[-1] if revisions and revisions[-1]["topic_id"] == topic["id"] else None
    while True:
        if audit not in history:
            history.append(audit)
        supplemented = audit.get("coverage") == "targeted_followup"
        decision = decide(workflow, draft, project, audit, history, supplemented, previous)
        topic["decisions"].append({**decision, "draft": draft, "check_id": audit["check_id"],
                                   "after_revisions": len(revisions)})
        if decision["action"] != "investigate" or supplemented:
            return decision
        audit = checker.supplement(draft, audit, decision)


def run_direction(topic, project, checker, workflow, revisions, budget, *, history=None,
                  last_unsuccessful=None, pending_draft=None):
    history = list(history or [])
    stop = None
    context = {**project, "initial_draft_for_scope": topic["seed"]}
    if topic["id"] != "T1":
        context["project_seed_for_resources"] = project["initial_draft_for_scope"]

    while True:
        incumbent = topic["draft"]
        decision = direction_decision(topic, project, history, checker, workflow, revisions)
        if decision["action"] != "keep":
            return {"retire": "retired", "decline": "declined", "park": "parked",
                    "investigate": "insufficient_evidence"}[decision["action"]]
        if (stop or len(revisions) >= budget) and revisions and (
                revisions[-1]["topic_id"] != topic["id"]
                or revisions[-1]["shared_checks"] != [a["check_id"] for a in history]):
            # A follow-up search changed the evidence after the last same-evidence
            # comparison. A previous perfect score can no longer finalize this draft.
            if len(revisions) >= budget:
                return "awaiting_revision"
            stop = None
        if len(revisions) >= budget and "review" not in topic:
            return "awaiting_revision"
        before = {**context, "claim_checks": list(history)}
        finished = stop or len(revisions) >= budget
        review = IdeaReview(**topic["review"]) if finished else workflow.evaluate({"input": before}, incumbent)
        topic["review"] = review._asdict()
        if rejected_direction(review):
            check = review.assessment
            topic["decisions"].append({
                **topic["decisions"][-1], "action": "decline", "by": "scientific_review",
                "basis": {"source": "draft", "quote": decision["claim"]},
                "reason": " ".join(check[k] for k in ("residual", "counterexample", "decision")),
                "next_step": "换一个仍有独立预测和实质影响的问题。",
            })
            return "declined"
        gap = evidence_gap(review)
        if finished:
            return "awaiting_revision" if gap else (stop or "round_limit")
        if review.score == 1.0 and not gap:
            return "perfect_review"
        material = {"context": before, "current_draft": incumbent, "direction_decision": decision,
                    "feedback": "\n".join(filter(None, [review.feedback, gap]))}
        if last_unsuccessful:
            material["last_unsuccessful_revision"] = last_unsuccessful
        if pending_draft is not None:
            proposed, pending_draft = pending_draft, None
        else:
            proposed = workflow.generate(as_messages(REVISE, json.dumps(material, ensure_ascii=False)))
        updated = checker.check(proposed, project["research_task"])
        if updated not in history:
            history.append(updated)
        shared = {**context, "claim_checks": list(history)}
        adapter = IdeaAdapter(workflow, prepared=proposed)
        if before == shared:
            adapter.reviews[incumbent] = review
        winner = select_draft(incumbent, shared, adapter, 1)
        old_review = adapter.reviews[incumbent]
        new_review = adapter.reviews.get(proposed)
        feedback = evidence_gap(new_review) if new_review else ""
        revisions.append({
            "topic_id": topic["id"], "parent": incumbent, "draft": proposed, "accepted": winner != incumbent,
            "parent_evidence_feedback": evidence_gap(old_review),
            "evidence_feedback": feedback, "shared_checks": [a["check_id"] for a in history],
            "parent_review": old_review._asdict(), "candidate_review": new_review._asdict() if new_review else None,
        })
        topic["draft"] = winner
        selected = adapter.reviews[winner]
        topic["review"] = selected._asdict()
        if selected.score == 1.0 and not evidence_gap(selected):
            stop = "perfect_review"
        elif proposed == incumbent:
            stop = "unchanged_draft"
        elif len(revisions) >= budget:
            stop = "round_limit"
        if stop and winner == incumbent and before == shared and not rejected_direction(selected):
            return "awaiting_revision" if evidence_gap(selected) else stop
        # A changed claim or additional counterevidence gets a direction decision
        # even when there is no remaining budget to write another revision.
        if proposed != winner and new_review:
            last_unsuccessful = {"draft": proposed, "feedback": new_review.feedback + "\n" + feedback}
        else:
            last_unsuccessful = None


def refine_with_evidence(run, rounds, draft, context, workflow, candidates, seeds, *, reading_budget=None, references=()):
    checker = ScoopCheck(workflow.models)
    pool = TopicPool(draft, candidates)
    report = {"started_at": datetime.now(timezone.utc).isoformat(), "context": context,
              "writer": workflow.models.generator, "reviewer": workflow.models.reviewer,
              "max_dimension_score": MAX_DIMENSION_SCORE,
              "topics": pool.entries, "switches": [], "selected_topic": None,
              "revisions": [], "status": "in_progress"}
    topic = pool.entries[0]
    try:
        while topic is not None:
            topic["status"] = "active"
            print(f"评估研究方向 {topic['id']} · {topic['seed'].strip().splitlines()[0][:72]}", flush=True)
            closed = [{"topic_id": t["id"], "action": t["decisions"][-1]["action"],
                       "claim": t["decisions"][-1]["claim"], "reason": t["decisions"][-1]["reason"],
                       "basis": t["decisions"][-1]["basis"]}
                      for t in pool.entries if t["status"] in {"retired", "parked", "declined"}]
            position_dir = run / topic["id"]
            position = prepare_position(position_dir, workflow, context["research_task"], topic["seed"], seeds,
                                        reading_budget=reading_budget, references=references)
            topic["position_file"] = f"{topic['id']}/research-position.json"
            if position["status"] == "interrupted":
                topic["status"] = "interrupted"
                raise ValueError(f"科研定位中断，见 {run / topic['position_file']}")
            project = {**context, "closed_directions": closed, "research_position": position_context(position)}
            status = "insufficient_evidence"
            if position["status"] == "located":
                status = run_direction(topic, project, checker, workflow, report["revisions"], rounds)
            if status in {"retired", "parked", "declined"}:
                topic["status"] = status
                reason = topic["decisions"][-1]["reason"]
                print(f"{topic['id']} 退出本轮，原因：{reason}", flush=True)
                write_json(run / "scoop-check.json", checker.snapshot())
                write_json(run / "result.json", report)
                if pool.auto_fill:
                    report["discovery_file"] = "discovery.json"
                following = pool.next_after_exit(run, workflow, project)
                report["switches"].append({"from": topic["id"], "to": following["id"] if following else None,
                                           "reason": reason})
                topic = following
                continue
            report["status"] = status
            if status == "awaiting_revision":
                topic["status"] = status
                report["pending_topic"] = topic["id"]
                label = "待返修稿"
            elif status == "insufficient_evidence":
                topic["status"] = "awaiting_evidence"
                report["pending_topic"] = topic["id"]
                label = "待补证的草稿"
            else:
                topic["status"] = "selected"
                report["selected_topic"] = topic["id"]
                label = "入选提案"
            if "review" in topic:
                report["selected_review" if report["selected_topic"] else "last_review"] = topic["review"]
            path = run / ("idea.md" if report["selected_topic"] else "draft.md")
            report["draft_file"] = path.name
            path.write_text(topic["draft"], encoding="utf-8")
            print(f"查新返修结束（{status}），{label}：{path}")
            return path
        report["status"] = "pool_exhausted"
        print(f"候选池已用完，本轮无入选提案。各方向和退出理由：{run / 'result.json'}")
        return None
    except BaseException:
        report["status"] = "interrupted"
        raise
    finally:
        write_json(run / "scoop-check.json", checker.snapshot())
        write_json(run / "result.json", report)
