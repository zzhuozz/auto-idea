"""Prepare the same research input for a single proposal and a GEPA evaluation."""

import json
from pathlib import Path


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def research_input(brief, papers):
    if not isinstance(brief, str) or not brief.strip():
        raise ValueError("研究方向必须是非空字符串")
    if not papers:
        return brief
    sources = []
    for number, path in enumerate(papers, 1):
        if path.suffix.lower() not in {".md", ".markdown", ".txt"}:
            raise ValueError(f"请提供 UTF-8 Markdown 或纯文本论文材料：{path}")
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            raise ValueError(f"论文材料为空：{path}")
        sources.append({"id": f"P{number}", "file": path.name, "text": content})
    return json.dumps({"brief": brief, "papers": sources}, ensure_ascii=False, indent=2)


def load_briefs(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    splits = []
    seen = set()
    for split in ("train", "validation"):
        rows = data.get(split) if isinstance(data, dict) else None
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{split} 需要至少一个研究任务")
        examples = []
        for row in rows:
            brief = row.get("brief") if isinstance(row, dict) else row
            files = row.get("papers", []) if isinstance(row, dict) else []
            if not isinstance(files, list) or not all(isinstance(f, str) and f.strip() for f in files):
                raise ValueError(f"{split} 中的 papers 必须是文件路径列表")
            if not isinstance(brief, str) or not brief.strip():
                raise ValueError(f"{split} 中的 brief 必须是非空字符串")
            brief = brief.strip()
            if brief in seen:
                raise ValueError(f"任务重复：{brief}")
            seen.add(brief)
            material = research_input(brief, [path.parent / f for f in files])
            examples.append({"input": material, "additional_context": {}, "answer": ""})
        splits.append(examples)
    return splits
