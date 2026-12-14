"""Collect each seed's direct references and citing works from OpenAlex."""

import json
import os
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from urllib.error import HTTPError
from urllib.parse import quote

from autoidea.literature import fetch, normalized

API = "https://api.openalex.org/works"
FIELDS = "id,title,doi,publication_year,cited_by_count,referenced_works_count,abstract_inverted_index"
DETAIL = FIELDS + ",referenced_works"
TEXT = FIELDS + ",locations"


def request(path="", **params):
    key = os.getenv("OPENALEX_API_KEY")
    if key:
        params["api_key"] = key
    for attempt in range(3):
        try:
            return json.loads(fetch(API + path, params, limit=16_000_000))
        except HTTPError as err:
            if err.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise OSError(f"OpenAlex HTTP {err.code}: {err.reason}") from None
        except OSError:
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)


def work_id(row):
    value = row["id"].rsplit("/", 1)[-1]
    if not re.fullmatch(r"W\d+", value):
        raise ValueError("OpenAlex 返回了无效的 work ID")
    return value


def lookup(seed, select=DETAIL):
    value = re.sub(r"^https?://(?:www\.)?(?:openalex\.org/|doi\.org/)", "", seed.strip(), flags=re.I)
    arxiv = re.fullmatch(r"(?:arxiv:|https?://arxiv.org/(?:abs|html)/)([\w./-]+?)(?:v\d+)?", value, re.I)
    if arxiv:
        value = "10.48550/arXiv." + arxiv[1]
    if value.lower().startswith("doi:"):
        value = value[4:]
    if value.startswith("10."):
        value = "https://doi.org/" + value
    elif not re.fullmatch(r"W\d+", value):
        # Resolve one known identity; this is not the paginated literature search.
        hits = request(search=value, per_page=100, select=FIELDS)["results"]
        same = [w for w in hits if normalized(w["title"]).casefold() == normalized(value).casefold()]
        if len(same) != 1:
            raise ValueError("题名无法唯一匹配，请提供 DOI 或 OpenAlex ID")
        value = work_id(same[0])
    return request("/" + quote(value, safe="/:"), select=select)


class SearchResults(list):
    """List-compatible results with explicit pagination coverage."""
    def __init__(self, rows, coverage):
        super().__init__(rows)
        self.coverage = coverage


def search(query):
    rows, pages, expected, failure = {}, 0, None, None
    params = {"search": query, "per_page": 100, "page": 1, "select": FIELDS}
    cursors = set()
    try:
        while True:
            data = request(**params)
            pages += 1
            if expected is None:
                expected = data["meta"]["count"]
            if data["meta"]["count"] != expected:
                raise ValueError("检索分页过程中索引总数发生变化，覆盖待核")
            if pages == 1 and expected > 10000 and os.getenv("OPENALEX_API_KEY"):
                params.pop("page")
                params["cursor"] = "*"
                cursors.add("*")
                continue
            before = len(rows)
            rows.update((work_id(row), row) for row in data["results"])
            if len(rows) == expected:
                break
            if len(rows) == before or len(rows) > expected:
                raise ValueError("检索分页返回重复、提前结束或超过索引总数")
            if "cursor" in params:
                cursor = data["meta"].get("next_cursor")
                if not cursor or cursor in cursors:
                    raise ValueError("检索游标提前终止或重复")
                cursors.add(cursor)
                params["cursor"] = cursor
            elif params["page"] >= 100:
                raise ValueError("检索超过基本分页窗口，需要 OPENALEX_API_KEY；已保留部分结果")
            else:
                params["page"] += 1
    except (OSError, ValueError, KeyError, TypeError) as err:
        failure = str(err)
    coverage = {"query": query, "expected": expected, "returned": len(rows), "pages": pages,
                "complete": failure is None and expected is not None and len(rows) == expected}
    if failure:
        coverage["error"] = failure
    return SearchResults(list(rows.values()), coverage)


def batches(values, size):
    values = sorted(set(values))
    for i in range(0, len(values), size):
        yield values[i:i + size]


class CitationGraph:
    def __init__(self):
        self.nodes = {}
        self.aliases = {}
        self.refs = {}
        self.citing = defaultdict(set)
        self.seeds = {}
        self.edges = set()
        self.layers = {}
        self.gaps = []
        self.metadata_gaps = []
        self.requests = []
        self.checked_at = datetime.now(timezone.utc).isoformat()

    def add(self, row, references=False):
        wid = work_id(row)
        self.nodes[wid] = {k: row.get(k) for k in FIELDS.split(",")}
        if references:
            refs = {work_id({"id": ref}) for ref in row["referenced_works"]}
            expected = row.get("referenced_works_count")
            if expected is not None and len(refs) != expected:
                gap = {"operation": "references", "ids": [wid], "expected": expected, "returned": len(refs)}
                if gap not in self.gaps:
                    self.gaps.append(gap)
            self.refs[wid] = refs
        return wid

    def metadata(self, ids):
        for group in batches(ids, 50):
            try:
                rows = request(filter="openalex_id:" + "|".join(group), select=FIELDS, per_page=len(group))["results"]
                got = {self.add(row) for row in rows}
            except (OSError, ValueError, KeyError, TypeError) as err:
                self.metadata_gaps.append({"operation": "metadata", "ids": group, "error": str(err)})
                continue
            # The works list can omit IDs that the single-work endpoint still resolves.
            for missing in sorted(set(group) - got):
                try:
                    canonical = self.add(lookup(missing, FIELDS))
                    if canonical != missing:
                        self.aliases[missing] = canonical
                except (OSError, ValueError, KeyError, TypeError) as err:
                    self.metadata_gaps.append({"operation": "metadata", "ids": [missing], "error": str(err)})

    def reference_ids(self, wid):
        return {self.aliases.get(ref, ref) for ref in self.refs.get(wid, ())}

    def incoming(self, group):
        # Basic numbered pages work without a key. Split large unions to avoid the 10k window.
        # A single highly cited paper can use deep cursor pagination with a configured key.
        params = {"filter": "cites:" + "|".join(group), "select": DETAIL, "per_page": 100, "page": 1}
        cursor = False
        seen, cursors = set(), set()
        pages = 0
        expected = None
        try:
            while True:
                data = request(**params)
                pages += 1
                if expected is None:
                    expected = data["meta"]["count"]
                    if expected > 10000:
                        if len(group) > 1:
                            mid = len(group) // 2
                            self.incoming(group[:mid])
                            self.incoming(group[mid:])
                            return
                        if os.getenv("OPENALEX_API_KEY"):
                            params.pop("page")
                            params["cursor"] = "*"
                            cursor = True
                            continue
                count_before = len(seen)
                for row in data["results"]:
                    wid = self.add(row)
                    refs = {self.aliases.get(ref, ref) for ref in (work_id({"id": r}) for r in row["referenced_works"])}
                    targets = refs.intersection(group)
                    if not targets:
                        raise ValueError("被引查询与返回的参考文献字段不一致")
                    for cited in targets:
                        self.citing[cited].add(wid)
                    seen.add(wid)
                if len(seen) == expected:
                    break
                if len(seen) == count_before or len(seen) > expected:
                    raise ValueError("分页记录与索引报告总数不一致")
                if cursor:
                    nxt = data["meta"].get("next_cursor")
                    if not nxt or nxt in cursors:
                        raise ValueError("游标提前终止或重复")
                    cursors.add(nxt)
                    params["cursor"] = nxt
                else:
                    if params["page"] >= 100:
                        raise ValueError("单篇被引超过基本分页窗口，需要 OPENALEX_API_KEY 继续")
                    params["page"] += 1
        except (OSError, ValueError, KeyError, TypeError) as err:
            self.gaps.append({"operation": "citing", "ids": group, "error": str(err)})
        finally:
            self.requests.append({"cites": group, "pages": pages, "expected": expected, "unique_returned": len(seen)})

    def build(self, seeds):
        for seed in dict.fromkeys(seeds):
            try:
                canonical = self.add(lookup(seed), references=True)
                self.seeds[seed] = canonical
                old_id = seed.removeprefix("https://openalex.org/")
                if re.fullmatch(r"W\d+", old_id) and old_id != canonical:
                    self.aliases[old_id] = canonical
            except (OSError, ValueError, KeyError, TypeError) as err:
                self.gaps.append({"operation": "seed", "seed": seed, "error": str(err)})
        roots = set(self.seeds.values())
        for group in batches(roots, 12):
            self.incoming(group)
        references = {referenced for root in roots for referenced in self.reference_ids(root)}
        self.metadata(references - self.nodes.keys())
        for root in sorted(roots):
            outgoing = self.reference_ids(root)
            incoming = self.citing[root]
            self.edges.update((root, referenced) for referenced in outgoing)
            self.edges.update((citing, root) for citing in incoming)
            self.layers[root] = {"references_1": sorted(outgoing), "citing_1": sorted(incoming)}
        return self

    def snapshot(self):
        missing_metadata = sorted({node for edge in self.edges for node in edge} - self.nodes.keys())
        return {"source": API, "checked_at": self.checked_at, "complete": bool(self.seeds) and not self.gaps,
                "seeds": self.seeds, "layers": self.layers, "nodes": self.nodes, "aliases": self.aliases,
                "edges_citing_to_cited": sorted(self.edges), "incoming_queries": self.requests, "gaps": self.gaps,
                "missing_node_metadata": missing_metadata, "metadata_gaps": self.metadata_gaps}
