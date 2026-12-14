"""Build a task-specific search plan; keep supplementary notes separate from the live citation graph."""

import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

from autoidea.evidence import write_json

LIBRARY = Path(__file__).resolve().parents[1] / "framework" / "reading"
GENERAL = [
    {"id": "target", "name": "任务结果", "question": "哪些结果真正改变使用者的判断？"},
    {"id": "mechanism", "name": "机制与反例", "question": "哪条通常合理的假设会失效？有没有相反证据？"},
    {"id": "measurement", "name": "测量与识别", "question": "相同观察可能来自哪些不同过程？原指标能区分吗？"},
    {"id": "transfer", "name": "相邻领域", "question": "其他领域如何处理相同的取舍？哪些条件不同？"},
]


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def _url(value):
    return nonempty(value) and urlsplit(value).scheme == "https" and bool(urlsplit(value).hostname)


def load_map(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not nonempty(data.get("name")):
        raise ValueError("研究地图缺少名称")
    if not isinstance(data.get("mechanism_first", False), bool):
        raise ValueError("mechanism_first 必须是布尔值")
    for field, keys in [("fronts", ("id", "name", "question")),
                        ("papers", ("id", "front", "title", "url", "publication", "quote", "finding", "limit"))]:
        items = data.get(field)
        if not isinstance(items, list) or any(not isinstance(r, dict) or
                not all(nonempty(r.get(k)) for k in keys) for r in items):
            raise ValueError(f"研究地图中的 {field} 缺少必填内容")
        if len({x["id"] for x in items}) != len(items):
            raise ValueError(f"研究地图中 {field} 的编号重复")
    fronts = {row["id"] for row in data["fronts"]}
    if len(fronts) < 2 or "other" in fronts:
        raise ValueError("需要至少两个研究视角，other 为保留编号")
    titles, links = set(), set()
    for p in data["papers"]:
        title = " ".join(p["title"].casefold().split())
        if title in titles or p["url"] in links:
            raise ValueError(f"补充文献重复：{p['title']}")
        titles.add(title)
        links.add(p["url"])
        if (p["front"] not in fronts or not re.fullmatch(r"L[0-9]+", p["id"]) or not _url(p["url"])
                or len(p["quote"].split()) > 25):
            raise ValueError(f"补充文献编号、来源、短引或视角无效：{p['id']}")
        if any(k in p for k in ("page", "pdf", "sha256")):
            if (type(p.get("page")) is not int or p["page"] < 1 or not _url(p.get("pdf"))
                    or not re.fullmatch("[0-9a-f]{64}", str(p.get("sha256", "")))):
                raise ValueError(f"正文记录须同时有 PDF 来源、文件摘要和页码：{p['id']}")
    return data


def choose_map(option, seeds):
    if option == "none":
        return None
    if option and option != "auto":
        return load_map(option)
    if not seeds:
        return None
    ids = {s.strip().rstrip("/").split("/")[-1].upper() for s in seeds}
    for path in sorted(LIBRARY.glob("*.json")):
        data = load_map(path)
        if any(ids == set(group) for group in data.get("seed_sets", [])):
            return data
    return None


def fronts_for(workflow):
    library = getattr(workflow, "research_map", None)
    return library["fronts"] if library else GENERAL


def valid_transfer(transfer, library):
    """An analogy can be conjectural. A cited comparison must exist in the loaded map."""
    return (isinstance(transfer, dict)
            and all(nonempty(transfer.get(k)) for k in ("field", "principle", "broken_condition"))
            and "paper" in transfer
            and (transfer["paper"] is None or
                 any(p["id"] == transfer["paper"] for p in (library or {}).get("papers", []))))


def briefing(library):
    """These references can challenge novelty but cannot silently replace a verified W card."""
    if not library:
        return {}
    return {"name": library["name"], "fronts": library["fronts"], "literature": {
        p["id"]: {"title": p["title"], "front": p["front"], "publication": p["publication"],
                  "finding": p["finding"], "limit": p["limit"], "quote": p["quote"],
                  "source": f"{p['pdf']}#page={p['page']}" if "page" in p else p["url"],
                  "scope": "passage" if "page" in p else "abstract"}
        for p in library["papers"]}}


def valid_plan(plan, text, fronts):
    seeds = plan["seeds"]
    if not isinstance(seeds, list) or len(seeds) > 3 or not all(nonempty(s) and s in text for s in seeds):
        return False
    if len(set(seeds)) != len(seeds):
        return False
    if not nonempty(plan["target"]) or not isinstance(plan["givens"], list) or not all(map(nonempty, plan["givens"])):
        return False
    routes = plan["routes"]
    if not isinstance(routes, list) or not 2 <= len(routes) <= 4:
        return False
    allowed = {f["id"] for f in fronts}
    if not all(isinstance(r, dict) and r.get("front") in allowed and nonempty(r.get("question"))
               and nonempty(r.get("query")) and len(r["query"]) <= 180
               and not re.search(r"\bOR\b", r["query"]) for r in routes):
        return False
    for key in ("question", "query"):
        if len({" ".join(r[key].casefold().split()) for r in routes}) != len(routes):
            return False
    return len({r["front"] for r in routes}) >= min(3, len(routes), len(allowed))


def verify_passages(library, directory):
    """Offline check of a local copy. Never download files or upgrade an abstract."""
    from pypdf import PdfReader
    checked = []
    for p in library["papers"]:
        if "page" not in p:
            continue
        path = Path(directory) / (p["id"] + ".pdf")
        if hashlib.sha256(path.read_bytes()).hexdigest() != p["sha256"]:
            raise ValueError(f"{p['id']} 的文件与核对版本不同")
        with path.open("rb") as stream:
            reader = PdfReader(stream)
            if p["page"] > len(reader.pages):
                raise ValueError(f"{p['id']} 的页码超出文件范围")
            page = reader.pages[p["page"] - 1]
            if p["quote"] not in " ".join((page.extract_text() or "").split()):
                raise ValueError(f"{p['id']} 在指定页找不到该短引")
        checked.append(p["id"])
    return checked


def reading_notes(library, level=2):
    heading = "#" * level
    n = sum("page" in p for p in library["papers"])
    lines = [f"{heading} {library['name']}补充阅读",
             f"共 {len(library['papers'])} 篇，其中 {n} 篇核对了正文片段，页码按 PDF 文件计。"
             "仅有摘要时只作查新线索。每篇先列已有发现，再说明它对当前选题的限制。"]
    for front in library["fronts"]:
        lines.extend([f"{heading}# {front['name']}", front["question"]])
        for p in library["papers"]:
            if p["front"] == front["id"]:
                scope = f"[正文第 {p['page']} 页]({p['pdf']}#page={p['page']})" if "page" in p else "仅摘要"
                lines.extend([f"**{p['id']}** [{p['title']}]({p['url']}) · {p['publication']} · {scope}",
                              p["finding"], p["limit"]])
    return "\n\n".join(lines)


def write_initial_state(run, state, library):
    write_json(run / "initial-state.json", {"plan": state, "research_map": library})
    lines = ["# 构思前的研究问题", state["target"]]
    if state.get("selected_seeds"):
        lines.append("指定种子　" + "、".join(state["selected_seeds"]))
    if state.get("selected_references"):
        lines.append("指定参考　" + "、".join(state["selected_references"]))
    lines.append("## 所有方案都应做到的事")
    lines += ["- " + s for s in state["givens"]] or ["原任务未列明额外条件。"]
    lines.append("## 本轮独立检索计划")
    for r in state["routes"]:
        lines.append(f"- {r['front']} · {r['question']}\n  - {r['query']}")
    if library:
        lines.append(reading_notes(library))
    (run / "initial-state.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def valid_comparison(data, library):
    """A null comparator is allowed only with an explicit explanation."""
    if not library:
        return True
    if not isinstance(data, dict) or not nonempty(data.get("difference")) or "paper" not in data:
        return False
    return data["paper"] is None or (nonempty(data["paper"]) and data["paper"] in {p["id"] for p in library["papers"]})
