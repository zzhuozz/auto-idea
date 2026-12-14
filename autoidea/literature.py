"""Public scholarly indexes and attributable text for a claim-level literature check."""

import json
import os
import re
import unicodedata
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def normalized(text):
    return " ".join(text.split())


def fetch_bytes(url, params=None, limit=4_000_000):
    if params:
        url += "?" + urlencode(params)
    request = Request(url, headers={"User-Agent": "auto-idea/0.1 (academic literature search)"})
    with urlopen(request, timeout=15) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("响应超过大小上限")
    return data


def fetch(url, params=None, limit=4_000_000):
    return fetch_bytes(url, params, limit).decode("utf-8")


def semantic_scholar(query):
    data = json.loads(fetch("https://api.semanticscholar.org/graph/v1/paper/search", {
        "query": query, "limit": 5, "fields": "title,abstract,url,externalIds,year",
    }))
    for item in data["data"]:
        ids = item.get("externalIds") or {}
        yield {"title": item["title"], "abstract": item.get("abstract"), "year": item.get("year"),
               "doi": ids.get("DOI"), "arxiv": ids.get("ArXiv"), "url": item.get("url")}


def openalex(query):
    params = {
        "search": query, "per_page": 5,
        "select": "id,doi,title,publication_year,abstract_inverted_index,primary_location",
    }
    if key := os.getenv("OPENALEX_API_KEY"):
        params["api_key"] = key
    data = json.loads(fetch("https://api.openalex.org/works", params))
    for item in data["results"]:
        positions = item.get("abstract_inverted_index") or {}
        abstract = " ".join(word for _, word in sorted(
            (i, word) for word, indexes in positions.items() for i in indexes))
        doi = (item.get("doi") or "").removeprefix("https://doi.org/")
        landing = (item.get("primary_location") or {}).get("landing_page_url") or ""
        match = re.search(r"(?:arxiv\.org/abs/|10\.48550/arxiv\.)([\w./-]+)", landing + " " + doi, re.I)
        yield {"title": item["title"], "abstract": abstract, "year": item.get("publication_year"),
               "doi": doi, "arxiv": match[1] if match else None, "url": item["id"]}


class Paragraphs(HTMLParser):
    """arXiv HTML exposes numbered body paragraphs as p.ltx_p nodes."""

    def __init__(self):
        super().__init__()
        self.paragraphs = []
        self.parts = None
        self.abstract_tag = None
        self.abstract_depth = 0

    def handle_starttag(self, tag, attrs):
        if self.abstract_tag:
            if tag == self.abstract_tag:
                self.abstract_depth += 1
            return
        classes = dict(attrs).get("class", "").split()
        if "ltx_abstract" in classes:
            self.abstract_tag = tag
            self.abstract_depth = 1
        elif tag == "p" and "ltx_p" in classes:
            self.parts = []

    def handle_data(self, data):
        if self.parts is not None and not self.abstract_tag:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if self.abstract_tag:
            if tag == self.abstract_tag:
                self.abstract_depth -= 1
                if not self.abstract_depth:
                    self.abstract_tag = None
            return
        if tag == "p" and self.parts is not None:
            paragraph = normalized("".join(self.parts))
            if len(paragraph) >= 60:
                self.paragraphs.append(paragraph)
            self.parts = None


class ArxivMetadata(HTMLParser):
    def __init__(self):
        super().__init__()
        self.values = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "meta" and attrs.get("name"):
            self.values[attrs["name"]] = attrs.get("content", "")


def arxiv_record(identifier):
    url = "https://arxiv.org/abs/" + identifier
    page = ArxivMetadata()
    page.feed(fetch(url))
    title = page.values.get("citation_title")
    if not title:
        raise ValueError("arXiv 页面缺少可核验的论文题名")
    date = page.values.get("citation_date", "")
    return {"title": title, "url": url, "arxiv": identifier,
            "doi": page.values.get("citation_doi") or "10.48550/arXiv." + identifier,
            "abstract": page.values.get("citation_abstract"),
            "year": int(date[:4]) if date[:4].isdigit() else None}


class Literature:
    def __init__(self):
        self.papers = {}
        self.queries = {}
        self.identifiers = {}
        self.bodies = {}

    def register(self, item, source):
        title = normalized(item.get("title") or "")
        if not title or not item.get("url"):
            return None
        title_key = re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", title).casefold())
        keys = [key for key in (title_key, (item.get("doi") or "").lower(), item.get("arxiv")) if key]
        pid = next((self.identifiers[k] for k in keys if k in self.identifiers), None)
        if pid is None:
            pid = f"S{len(self.papers) + 1}"
            self.papers[pid] = {"id": pid, "sources": []}
        paper = self.papers[pid]
        if item.get("abstract") and not paper.get("abstract"):
            paper["abstract_url"] = item["url"]
        for key, value in item.items():
            if value and not paper.get(key):
                paper[key] = normalized(value) if isinstance(value, str) else value
        if source not in paper["sources"]:
            paper["sources"].append(source)
        for key in keys:
            self.identifiers[key] = pid
        return pid

    def search(self, query, retry_failed=False):
        key = normalized(query).casefold()
        record = self.queries.setdefault(key, {"query": query, "hits": {}, "errors": {}})
        # A known paper identifier/name is a source lookup, not a long keyword query.
        direct = []
        for pid, paper in self.papers.items():
            names = paper.get("lookup_names", [])
            if any(re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", query, re.I) for name in names):
                direct.append(pid)
        identifiers = list(dict.fromkeys(re.findall(r"\b\d{4}\.\d{4,5}(?:v\d+)?\b", query)))
        for identifier in identifiers:
            pid = self.identifiers.get(identifier)
            if pid:
                direct.append(pid)
                continue
            try:
                direct.append(self.register(arxiv_record(identifier), "arXivDirect"))
            except (OSError, ValueError, KeyError) as exc:
                record["errors"]["arXivDirect:" + identifier] = str(exc)
        if direct:
            record["hits"]["KnownSource"] = list(dict.fromkeys(pid for pid in direct if pid))
            return record
        for source, search in [("Semantic Scholar", semantic_scholar), ("OpenAlex", openalex)]:
            if source in record["hits"] or (source in record["errors"] and not retry_failed):
                continue
            try:
                ids = [self.register(item, source) for item in search(query)]
                record["hits"][source] = list(dict.fromkeys(pid for pid in ids if pid))
                record["errors"].pop(source, None)
            except (HTTPError, URLError, OSError, ValueError, KeyError) as exc:
                record["errors"][source] = str(exc)
        return record

    def passages(self, pid, queries):
        paper = self.papers[pid]
        result = {}
        if paper.get("abstract"):
            result["abstract"] = paper["abstract"]
        if paper.get("provided_passages"):
            result.update({location: normalized(text) for location, text in paper["provided_passages"].items()})
            return result
        arxiv = paper.get("arxiv") or ""
        if arxiv and re.fullmatch(r"(?:[\w.-]+/)?\d+(?:\.\d+)?(?:v\d+)?", arxiv):
            url = f"https://arxiv.org/html/{arxiv}"
            if url not in self.bodies:
                try:
                    parser = Paragraphs()
                    parser.feed(fetch(url))
                    self.bodies[url] = parser.paragraphs
                    if not parser.paragraphs:
                        paper["body_note"] = "HTML 无可辨识的正文段落"
                except (OSError, ValueError) as exc:
                    paper["body_note"] = str(exc)
                    self.bodies[url] = []
            terms = set(re.findall(r"[a-z0-9]{3,}", " ".join(queries).lower()))
            paragraphs = enumerate(self.bodies[url], start=1)
            ranked = sorted(paragraphs, key=lambda p: -len(terms.intersection(re.findall(r"\w+", p[1].lower()))))
            for index, passage in ranked[:5]:
                result[f"html-p{index}"] = passage[:1800]
            if ranked:
                paper["body_url"] = url
        return result
