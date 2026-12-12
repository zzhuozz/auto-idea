"""Read identifiable sections of scholarly articles for source-checked paper cards."""

import json
import re
from io import BytesIO
from urllib.parse import urlsplit

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from autoidea.citations import TEXT, lookup
from autoidea.literature import Literature, fetch_bytes, normalized

PDF_HOSTS = {"aclanthology.org", "arxiv.org", "ijcai.org", "papers.neurips.cc",
             "proceedings.neurips.cc", "proceedings.mlr.press", "openreview.net", "ojs.aaai.org", "cdn.aaai.org"}


def pdf_links(row, arxiv):
    for loc in row.get("locations") or []:
        landing = loc.get("landing_page_url") or ""
        pdf = loc.get("pdf_url")
        if pdf and urlsplit(pdf).scheme == "https" and (urlsplit(pdf).hostname or "").removeprefix("www.") in PDF_HOSTS:
            yield pdf
        if landing.startswith("https://aclanthology.org/"):
            yield landing.rstrip("/") + ".pdf"
    if arxiv:
        yield "https://arxiv.org/pdf/" + arxiv


def excerpts(sections, queries):
    terms = set(re.findall(r"[a-z0-9]{3,}", " ".join(queries).lower()))
    def rank(section, terms):
        return -len(terms.intersection(re.findall(r"[a-z0-9]+", section[1].lower())))
    chosen = list(sections[:2])
    for keywords in [terms, {"baseline","compared","dataset","split","metric","evaluation"},
                     {"theorem","proof","reproduce","github","implementation","code"}]:
        chosen += sorted(sections, key=lambda section: rank(section, keywords))[:6]
    return dict(chosen)


def pdf_sections(pdf):
    sections = []
    for number, page in enumerate(pdf.pages[:60], 1):
        raw = page.extract_text() or ""
        name = f"pdf-p{number}"
        if number == 1:
            introduction = re.search(r"(?im)^\s*(?:1[.\s]+)?introduction\s*$", raw)
            if introduction:
                raw = raw[introduction.start():]
            else:
                name = "pdf-front-p1"
        text = normalized(raw)
        for offset in range(0, len(text), 1800):
            sections.append((f"{name}-c{1 + offset // 1800}", text[offset:offset + 1800]))
    return sections


def supplied_excerpts(task, row, queries):
    """An explicit Source header distinguishes a supplied article from multi-paper notes."""
    try:
        brief = json.loads(task)
    except ValueError:
        return {}, {}
    papers = brief.get("papers", []) if isinstance(brief, dict) else []
    identifiers = {s.rstrip("/").casefold() for s in (row["id"], row.get("doi")) if s}
    passages, sources = {}, {}
    for paper in papers:
        header, _, body = paper["text"].strip().partition("\n")
        prefix, sep, value = header.partition(":")
        if not sep or prefix.casefold() != "source" or value.strip().rstrip("/").casefold() not in identifiers:
            continue
        body = normalized(body)
        sections = [(f"{paper['id']}-c{1+i//1800}", body[i:i+1800]) for i in range(0, len(body), 1800)]
        selected = excerpts(sections, queries)
        passages.update(selected)
        sources.update({loc: f"{paper['file']} · {header}" for loc in selected})
    return passages, sources


def paper_passages(wid, queries):
    row = lookup(wid, TEXT)
    words = row.get("abstract_inverted_index") or {}
    abstract = " ".join(word for _, word in sorted((i, w) for w, positions in words.items() for i in positions))
    urls = [loc.get("landing_page_url") or "" for loc in row.get("locations") or []]
    match = re.search(r"(?:arxiv\.org/(?:abs|html)/|10\.48550/arxiv\.)([\w.-]+(?:/\d+)?)",
                      " ".join(urls + [row.get("doi") or ""]), re.I)
    arxiv = match[1] if match else ""
    catalog = Literature()
    pid = catalog.register({"title": row["title"], "url": row["id"], "abstract": abstract, "arxiv": arxiv}, "OpenAlex")
    passages = catalog.passages(pid, queries)
    urls = {"abstract": row["id"]} if abstract else {}
    body = catalog.papers[pid].get("body_url")
    if body:
        sections = [(f"html-p{i}", p[:2200]) for i,p in enumerate(catalog.bodies[body], 1)]
        passages.update(excerpts(sections, queries))
        urls.update({k:body for k in passages if k != "abstract"})
    else:
        for url in dict.fromkeys(pdf_links(row, arxiv)):
            try:
                pdf = PdfReader(BytesIO(fetch_bytes(url, limit=16_000_000)))
                sections = pdf_sections(pdf)
                if not sections:
                    continue
                selected = excerpts(sections, queries)
                passages.update(selected)
                urls.update({key: f"{url.split('#', 1)[0]}#page={key.rsplit('-p', 1)[1].split('-', 1)[0]}"
                             for key in selected})
                break
            except (OSError, ValueError, PyPdfError):
                continue
    return passages, urls
