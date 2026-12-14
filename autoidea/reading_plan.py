"""Budgeted, branch-aware reading of direct neighbors and independent search hits."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from openai import OpenAIError

from autoidea.citations import search, work_id
from autoidea.scoop import strings, structured


@dataclass(frozen=True)
class ReadingBudget:
    papers: int = 12
    screening: int = 0
    searches: int = 4

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) is not int or value < 0:
                raise ValueError(f"文献预算 {name} 必须为非负整数")


ROLES = ("同任务前作", "方法来源", "关键假设", "强基线", "后续改进", "反例", "复现", "跨领域机制", "评测与数据")
SCREEN_BATCH = 50
READ_BATCH = 4

SCREEN = """你负责按研究分支初筛论文，供后续核对正文。

task 给原始场景，draft 是待核设想，seeds 是起点论文，papers 是这一批真实检索记录。
每篇有 id、题名、可用摘要及 origins。references_1 是种子引用的论文；citing_1 是直接引用种子的论文；search 是独立检索来源。同一篇可有多个来源。
引用边只证明引用，不能证明方法继承、改进或复现。摘要缺失时，只把题名作为待核线索。

按同任务、同机制、关键假设或评测对象识别实质分支，分支名称根据本次材料填写，不固定研究方向。
输入有 fronts 时，每篇保留的候选还必须填 front，选与这篇工作实质最相关的一个 fronts.id。若均不合适填 other。branch 继续记录论文自身的具体分支。不要按检索式来源机械分组。
上游重点留意方法来源、关键假设和强 baseline；下游留意后续改进、反例、复现和覆盖当前主张的工作；图外工作按同样的实质标准比较。
这些是阅读线索，不是方向名额。同一侧可以占多数，另一侧可以没有相关论文。不能为凑数量保留无关文献，也不能因缺少被引就推断新颖。
不得按引用量、年份或题名词匹配直接淘汰可能重要的分支。预印本及非顶会论文也可用于查新和比较，不因此升级为合格核心参考。
保留每篇可能改变定位判断的论文，包括可能推翻设想的简单方案。roles 表示待核作用，不是已经证实的论文贡献。优先级 high/medium/low 根据实质相关性与核验价值给出。

仅返回 JSON：
{"candidates": [{"id": "W1", "branch": "具体研究分支", "roles": ["强基线"], "priority": "high", "reason": "根据可见材料，核对它可能改变什么判断"}], "excluded": ["W2"]}
每个输入 id 恰好出现在 candidates 或 excluded 一次。候选没有固定篇数或方向配额；确定无关才放入 excluded。不确定但可能重要的论文保留为候选。roles 从以下范围取值：同任务前作、方法来源、关键假设、强基线、后续改进、反例、复现、跨领域机制、评测与数据。
"""

READ_PLAN = """你负责根据已读证据和分支覆盖，决定下一批要核对的论文或补查问题。

task/draft 是原始任务与待核设想；cards 是已经带出处核对的论文卡；candidates 是尚未阅读的初筛线索，不是已核验事实。
coverage 记录每篇种子的上下游数量；failures 是获取失败或证据缺失；remaining 给可用阅读与检索预算；max_batch 是本次最多可读篇数。
seed 文献已单独阅读，不占额外论文预算。预算只限制本次自动工作的成本，不是用户研究资源或科学结论的门槛。
场景很宽且还没有具体主张时，可以留出阅读和检索预算给候选形成后的核验。若有 focus，当前已进入核验补查，只解决其中的关键事实。优先从未读候选中找同机制工作，必要时用不同领域的术语补查，不要重复初次泛搜。

先判断现有证据能否解释本题的文献位置、关键假设、主要竞争分支和最强简单对照。只读会改变这些判断的材料，不要求用满预算。
不同分支、方法来源、强 baseline、后续改进、反例或复现按实际证据需要覆盖；一篇可承担多个作用，种子本身也可提供对照。无需每个标签都有一篇，更不能强制上下游数量相等。
阅读顺序按关键证据缺口和竞争解释决定，避免某个大分支因论文多而占满名额，也不要忽略同一分支里实质不同的强前作。
front_coverage 记录自动选读的各视角，种子和指定参考另计。先在有高优先级候选但尚未尝试的视角中各挑最有价值的前作，再深化已有分支。
initial_routes 仅记录初始检索。若决定性方向没有结果，尝试更短的公认术语或替代叫法。检索失败、零命中、命中后没有合适的文章是三种不同情况。
若某个未读视角已经有等价证据，或不会改变本题判断，用可选的 defer 数组逐项说明，例如 [{"front":"视角编号","reason":"已读哪项证据以及为何足够"}]。
未明确推迟时，程序会在总预算内调整重复视角的选读。不要把只有摘要的证据当成已核对正文。
下游为零或很少是合法覆盖情况；独立检索继续用于寻找没有引用种子的同任务或跨领域工作。无被引不能说明没有前作。
若现有候选无法补足具体缺口，提出至多两条新的短英文检索式。说明缺口，不因只剩预算就搜索。已读论文只缺具体全文而没有新的候选可补时，标明需要的章节或材料，避免重复消耗阅读预算。
首次可先读少量最关键论文；每批后对照新论文卡更新判断。只有摘要时不得声称完成了全文验证。

仅返回 JSON：
{"reads": [{"id": "W1", "reason": "这次阅读将解决的具体缺口"}], "queries": [{"query": "short English search terms", "gap": "这条检索要核对的缺口"}], "ready": false, "gaps": [], "reason": "本次选择或停止的理由"}
reads 只能使用 candidates 的 id，去重且不超过 max_batch 和 remaining.papers；queries 不重复且不超过 2 和 remaining.searches，每条至多 180 字符，不能重复 searched_queries。
ready=true 表示在明确的检索覆盖范围内，现有证据足以进入独立科研定位，reads、queries、gaps 此时均为空。
ready=false 且无后续动作时，gaps 必须写清尚缺的论文、材料或分支。预算不足时保留未解决问题，不把它写成科学否定，也不自称完成全部文献体系。
"""


def abstract_text(row):
    if row.get("abstract"):
        return row["abstract"]
    return " ".join(word for _, word in sorted(
        (i, word) for word, positions in (row.get("abstract_inverted_index") or {}).items() for i in positions))


def candidate_pool(graph, hits, queries):
    """Keep every known direct neighbor; provenance survives deduplication."""
    pool = {}

    def add(wid, origin, row=None):
        wid = graph.aliases.get(wid, wid)
        row = graph.nodes.get(wid) or row
        if row is None:
            return
        record = pool.setdefault(wid, {"id": wid, "title": row.get("title"),
            "url": row.get("doi") or row["id"], "abstract": abstract_text(row), "origins": []})
        if origin not in record["origins"]:
            record["origins"].append(origin)

    for seed, layers in sorted(graph.layers.items()):
        for direction, ids in layers.items():
            for wid in ids:
                add(wid, {"kind": direction, "seed": seed})
    for query, ids in queries.items():
        if isinstance(ids, list):
            for wid in ids:
                if wid in hits:
                    add(wid, {"kind": "search", "query": query}, hits[wid])
    return pool


def screening_order(pool, queries):
    """Stable processing order, never a relevance-based prefilter."""
    return sorted(pool)


class ReadingPlanner:
    def __init__(self, run, workflow, graph, hits, queries, material, budget, card_loader, references=(), search_coverage=None):
        self.run = Path(run)
        self.workflow, self.graph, self.hits, self.queries = workflow, graph, hits, queries
        self.material, self.budget, self.card_loader = material, budget, card_loader
        self.seeds = list(dict.fromkeys(graph.seeds.values()))
        self.references = list(dict.fromkeys(wid for wid in references if wid not in self.seeds))
        self.search_coverage = search_coverage if search_coverage is not None else {}
        self.cards, self.passages, self.screened, self.attempted = {}, {}, {}, []
        self.failures, self.actions, self.searches = [], [], []
        self.pool = {}
        self.fronts = {f["id"]: f["name"] for f in material.get("fronts", [])}
        self.deferred = {}
        self.initial_gaps = []

    def coverage(self):
        """Only automated supplementary reads count here. User-selected works stay independent."""
        result = {k: {"name": name, "body": [], "limited": [], "failed": [], "unread_high": []}
                  for k, name in self.fronts.items()}
        for wid, record in self.screened.items():
            front = record.get("front")
            if front not in result:
                continue
            if wid not in self.attempted:
                if record["priority"] == "high":
                    result[front]["unread_high"].append(wid)
                continue
            if wid not in self.cards:
                result[front]["failed"].append(wid)
                continue
            facts = self.cards[wid]["facts"]
            has_body = any(facts.get(k) and not facts[k]["location"].startswith(("abstract", "pdf-front"))
                           for k in ("contribution", "baselines", "baseline_rationale", "metrics", "data"))
            result[front]["body" if has_body else "limited"].append(wid)
        for k, reason in self.deferred.items():
            if not result[k]["body"]:
                result[k]["deferred"] = reason
        return result

    def initial_routes(self):
        routes = []
        for r in self.material.get("initial_state", {}).get("routes", []):
            query = r["query"]
            hits = self.queries.get(query)
            meta = self.search_coverage.get(query, {})
            if not isinstance(hits, list) or not meta.get("complete", True):
                status = "partial" if hits and isinstance(hits, list) else "failed"
            else:
                status = "retrieved" if hits else "empty"
            routes.append({"front": r["front"], "query": query, "status": status,
                           "returned": len(hits) if isinstance(hits, list) else 0})
        return routes

    def diversify(self, decision, remaining):
        """Give an unseen high-priority perspective a chance before a repeated read."""
        self.deferred.update({d["front"]: d["reason"] for d in decision.get("defer", [])})
        coverage = self.coverage()
        waiting = {k: v["unread_high"] for k, v in coverage.items()
                   if v["unread_high"] and not (v["body"] or v["limited"] or k in self.deferred)}
        requested = decision["reads"]
        if not waiting or not remaining or (not requested and decision["queries"]):
            return decision
        count = min(remaining, READ_BATCH, len(requested) or len(waiting))
        chosen = []
        for item in requested:
            front = self.screened[item["id"]].get("front")
            if front in waiting and item["id"] in waiting[front]:
                chosen.append(item)
                del waiting[front]
        def priority(wid):
            entry = self.screened[wid]
            return (not bool(set(entry["roles"]) & {"强基线", "反例", "关键假设"}),
                    not bool(self.pool[wid].get("abstract")), wid)
        for front, ids in waiting.items():
            if len(chosen) >= count:
                break
            wid = min(ids, key=priority)
            chosen.append({"id": wid, "reason": f"优先核对未读视角「{self.fronts[front]}」。{self.screened[wid]['reason']}"})
        chosen.extend(item for item in requested if item not in chosen)
        chosen = chosen[:count]
        if {i["id"] for i in chosen} == {i["id"] for i in requested}:
            return decision
        return {**decision, "ready": False, "reads": chosen, "original_reads": requested,
                "adjustment": "优先覆盖尚未尝试且有高优先级前作的视角"}

    def summary(self):
        unseen = sorted(set(self.pool) - set(self.seeds) - set(self.attempted) - self.screened.keys())
        branches = {}
        for wid, entry in self.screened.items():
            if entry["decision"] != "candidate":
                continue
            branch = branches.setdefault(entry["branch"], {"read": [], "unread": [], "failed": []})
            category = "read" if wid in self.cards else "failed" if wid in self.attempted else "unread"
            branch[category].append({"id": wid, "roles": entry["roles"], "priority": entry["priority"]})
        return {"budget": asdict(self.budget), "screened": len(self.screened),
            "pool_size": len(set(self.pool) - set(self.seeds)), "unscreened": unseen,
            "supplementary_attempted": list(self.attempted), "cards": list(self.cards),
            "gap_searches": list(self.searches), "actions": list(self.actions), "failures": list(self.failures),
            "required_references": self.references, "search_coverage": self.search_coverage,
            "initial_routes": self.initial_routes(), "branches": branches, "front_coverage": self.coverage(),
            "catalog_file": "reading-catalog.json"}

    def write_coverage(self):
        if not self.fronts:
            return
        lines = ["# 选读覆盖", "", "以下统计只计自动选读。种子、指定参考和本地补充文献另计。",
                 "", "| 视角 | 正文证据 | 证据有限 | 获取失败 | 高优先级未读 |", "|---|---:|---:|---:|---:|"]
        coverage = self.coverage()
        for row in coverage.values():
            counts = " | ".join(str(len(row[k])) for k in ("body", "limited", "failed", "unread_high"))
            lines.append(f"| {row['name']} | {counts} |")
        lines.extend(["", "## 初始检索情况", ""])
        status = {"retrieved": "取回", "empty": "零命中", "partial": "仅部分取回", "failed": "检索失败"}
        for r in self.initial_routes():
            lines.append(f"- {self.fronts.get(r['front'], r['front'])} · {status[r['status']]} {r['returned']} 篇 · {r['query']}")
        for row in coverage.values():
            if not (row["unread_high"] or row.get("deferred") or row["failed"] or row["limited"]):
                continue
            lines.extend(["", "## " + row["name"], ""])
            if row.get("deferred"):
                lines.append("暂缓依据　" + row["deferred"])
            for key, label in [("failed", "未获取"), ("limited", "证据有限"), ("unread_high", "高优先级未读")]:
                for wid in row[key][:3]:
                    lines.append(f"- {label} · {wid} · {self.pool[wid]['title']}。{self.screened[wid]['reason']}")
        lines.extend(["", "每类至多展示三条线索。完整记录见同目录的 reading-catalog.json。"])
        (self.run / "reading-coverage.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def save(self):
        data = {"papers": self.pool, "screening": self.screened, **self.summary()}
        path = self.run / "reading-catalog.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    def screen(self):
        self.pool = candidate_pool(self.graph, self.hits, self.queries)
        for wid in self.references:
            row = self.graph.nodes[wid]
            self.pool.setdefault(wid, {"id": wid, "title": row["title"], "url": row.get("doi") or row["id"],
                "abstract": abstract_text(row), "origins": [{"kind": "supplied_reference"}]})
        unread = {wid: row for wid, row in self.pool.items()
                  if wid not in self.seeds and wid not in self.screened and wid not in self.attempted}
        ids = screening_order(unread, self.queries)
        if self.budget.screening:
            ids = ids[:max(0, self.budget.screening - len(self.screened))]
        for offset in range(0, len(ids), SCREEN_BATCH):
            batch = ids[offset:offset + SCREEN_BATCH]
            def valid(d):
                entries = d["candidates"]
                if not isinstance(entries, list) or not strings(d["excluded"], len(batch)):
                    return False
                if not all(isinstance(e, dict) and strings([e["id"], e["branch"], e["reason"]], 3)
                    and (not self.fronts or e.get("front") in self.fronts or e.get("front") == "other")
                    and strings(e["roles"], len(ROLES)) and bool(e["roles"]) and set(e["roles"]) <= set(ROLES)
                    and e["priority"] in ("high", "medium", "low") for e in entries):
                    return False
                returned = [e["id"] for e in entries] + d["excluded"]
                return len(returned) == len(set(returned)) and set(returned) == set(batch)
            result = structured(self.workflow.models, self.workflow.models.generator, SCREEN,
                {**self.material, "seeds": [{"id": s, "title": self.graph.nodes[s]["title"]} for s in self.seeds],
                 "papers": [self.pool[wid] for wid in batch]}, valid)
            self.screened.update({e["id"]: {**e, "decision": "candidate"} for e in result["candidates"]})
            self.screened.update({wid: {"id": wid, "decision": "excluded"} for wid in result["excluded"]})
            self.save()

    def read(self, wid, seed=False):
        if not seed:
            self.attempted.append(wid)
        row = self.graph.nodes.get(wid) or self.hits[wid]
        try:
            card, passages = self.card_loader(row, list(self.queries))
            self.cards[wid], self.passages[wid] = card, passages
            missing = [key for key in ("task", "contribution") if not card["facts"].get(key)]
            if missing:
                self.failures.append({"paper": wid, "missing": missing})
        except (OSError, ValueError, KeyError, OpenAIError) as err:
            self.failures.append({"paper": wid, "error": type(err).__name__ if isinstance(err, OpenAIError) else str(err)})
        self.save()

    def collect(self, *, focus=None):
        original = self.material
        try:
            if focus:
                self.material = {**original, "draft": focus["draft"], "focus": focus["gap"]}
                return self._plan()
            for wid in self.seeds:
                self.read(wid, seed=True)
            if self.failures:
                return ["种子论文缺少可核验材料，见 reading.failures。"]
            if len(self.references) > self.budget.papers:
                return ["指定补充参考超过额外阅读预算，请调整预算；不能静默丢弃指定参考。"]
            for wid in self.references:
                self.read(wid)
            return self._plan()
        finally:
            self.material = original
            self.save()
            self.write_coverage()

    def _plan(self):
        focused = "focus" in self.material
        if focused:
            self.actions.append({"focus": self.material["focus"], "draft": self.material["draft"]})
        while True:
            self.screen()
            remaining = {"papers": self.budget.papers - len(self.attempted),
                "searches": self.budget.searches - len(self.searches)}
            candidates = [{**r, "title": self.pool[wid]["title"], "origins": self.pool[wid]["origins"]}
                for wid, r in self.screened.items() if r["decision"] == "candidate" and wid not in self.attempted]
            choices = {r["id"] for r in candidates}
            searched = {q.casefold().strip() for q in self.queries}
            def valid(d):
                reads, queries = d["reads"], d["queries"]
                deferred = d.get("defer", [])
                if not isinstance(deferred, list) or not all(isinstance(row, dict) and
                        row["front"] in self.fronts and strings([row["reason"]], 1) for row in deferred):
                    return False
                if type(d["ready"]) is not bool or not strings(d["gaps"], 20) or not strings([d["reason"]], 1):
                    return False
                if not isinstance(reads, list) or len(reads) > min(READ_BATCH, remaining["papers"]):
                    return False
                if not all(isinstance(r, dict) and strings([r["id"], r["reason"]], 2) for r in reads):
                    return False
                ids = [r["id"] for r in reads]
                if len(ids) != len(set(ids)) or not set(ids) <= choices:
                    return False
                if not isinstance(queries, list) or len(queries) > min(2, remaining["searches"]):
                    return False
                if not all(isinstance(q, dict) and strings([q["query"], q["gap"]], 2) and len(q["query"]) <= 180 for q in queries):
                    return False
                terms = [q["query"].casefold().strip() for q in queries]
                if len(terms) != len(set(terms)) or set(terms) & searched:
                    return False
                return not (reads or queries or d["gaps"]) if d["ready"] else bool(reads or queries or d["gaps"])
            decision = structured(self.workflow.models, self.workflow.models.generator, READ_PLAN,
                {**self.material, "cards": self.cards, "candidates": candidates, "front_coverage": self.coverage(),
                 "coverage": {s: {k: len(v) for k, v in ls.items()} for s, ls in self.graph.layers.items()},
                 "initial_routes": self.initial_routes(),
                 "search_results": {q: len(v) if isinstance(v, list) else v for q, v in self.queries.items()},
                 "failures": self.failures, "unscreened_count": len(self.summary()["unscreened"]),
                 "remaining": remaining, "max_batch": min(READ_BATCH, remaining["papers"]),
                 "searched_queries": list(self.queries)}, valid)
            if not focused:
                decision = self.diversify(decision, remaining["papers"])
            self.actions.append(decision)
            self.save()
            if not decision["reads"] and not decision["queries"]:
                if not focused:
                    self.initial_gaps = list(decision["gaps"])
                # Rebuild coverage notes from current cards after a focused read.
                # Keep unresolved scientific questions separate from these counts.
                gaps = list(dict.fromkeys([*self.initial_gaps, *decision["gaps"]]))
                for route in self.initial_routes():
                    if route["status"] != "retrieved":
                        name = self.fronts.get(route["front"], route["front"])
                        reason = "零命中" if route["status"] == "empty" else "取回不完整"
                        gaps.append(f"「{name}」初始检索{reason}。请对照后续补查判断覆盖范围，不能据此断言没有前作。")
                for row in self.coverage().values():
                    if not row["body"] and (row["limited"] or row["unread_high"] or row["failed"]):
                        ids = (row["limited"] + row["failed"] + row["unread_high"])[:3]
                        gaps.append(f"自动选读视角「{row['name']}」缺正文核对。线索 {', '.join(ids)}。"
                                    + row.get("deferred", "按本题需要判断是否影响定位。"))
                if self.summary()["unscreened"]:
                    gaps.append("摘要初筛预算已用完，仍有直接邻居或检索结果未筛选，见 reading.unscreened；不能将未筛选视为无关。")
                if self.graph.snapshot()["missing_node_metadata"]:
                    gaps.append("引文图有已知引用边缺篇目信息，需补核后再判断分支覆盖。")
                if any(not value["complete"] for value in self.search_coverage.values()):
                    gaps.append("存在未完整取回的关键词检索，已保留部分结果与失败位置，见 reading.search_coverage。")
                return gaps
            for item in decision["queries"]:
                query = item["query"]
                self.searches.append(item)
                try:
                    rows = search(query)
                    if hasattr(rows, "coverage"):
                        self.search_coverage[query] = rows.coverage
                    self.queries[query] = [work_id(r) for r in rows]
                    self.hits.update((work_id(r), r) for r in rows)
                except (OSError, ValueError, KeyError) as err:
                    self.queries[query] = {"error": str(err)}
                    self.failures.append({"query": query, "error": str(err)})
                self.save()
            for item in decision["reads"]:
                self.read(item["id"])
