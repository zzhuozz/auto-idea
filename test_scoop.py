"""Exercise claim retrieval, citation validation and the real GEPA selection path."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import auto_idea as app
from autoidea.literature import Literature
from autoidea.research import DIMENSIONS
from autoidea.scoop import AXES, COMPARE, PLAN, RANK, ScoopCheck
from autoidea.topics import DECIDE
from test_workflow import scored_reply


def article(title, idx):
    return {"title": title, "url": f"https://example.org/article/{idx}", "doi": f"10.1234/{idx}",
            "abstract": f"We evaluate method {idx} under controlled feedback.", "year": 2020}


class ScoopTest(unittest.TestCase):
    def test_explicit_sources_are_all_reviewed_without_relevance_reranking(self):
        models = Mock(generator="writer", reviewer="reviewer")
        models.complete.return_value = json.dumps({"matches": []})
        checker = ScoopCheck(models)
        for name in ["SourceAlpha", "SourceBeta", "SourceGamma", "SourceDelta"]:
            checker.literature.register({"title": name, "url": "https://example.org/"+name,
                "lookup_names": [name], "provided_passages": {"pdf-p2": "A verified methods section."}}, "ProvidedPDF")
        with patch("autoidea.literature.fetch") as network:
            record = checker.check_claim({"claim": "diagnostic claim", "queries": ["SourceAlpha SourceBeta SourceGamma SourceDelta methods"]})
        network.assert_not_called()
        self.assertEqual(record["required_sources"], ["S1", "S2", "S3", "S4"])
        self.assertEqual(models.complete.call_count, 1)
        self.assertEqual(models.complete.call_args.args[1][0]["content"], COMPARE)

    def test_known_sources_bypass_keyword_rate_limits_and_keep_pdf_locations(self):
        catalog = Literature()
        pid = catalog.register({"title": "AWARE-US", "arxiv": "2601.02643", "url": "https://arxiv.org/abs/2601.02643",
            "lookup_names": ["AWARE-US"], "provided_passages": {"pdf-p19": "Oracle agreement is measured on comparable instances."},
            "passage_urls": {"pdf-p19": "https://arxiv.org/pdf/2601.02643#page=19"}}, "ProvidedPDF")
        with patch("autoidea.literature.fetch") as network:
            result = catalog.search("AWARE-US 2601.02643 Appendix A.2 A.3 A.4")
            self.assertEqual(result["hits"]["KnownSource"], [pid])
            self.assertEqual(catalog.passages(pid, ["metrics"])["pdf-p19"], "Oracle agreement is measured on comparable instances.")
            network.assert_not_called()

    def test_arxiv_identifier_resolves_directly_without_keyword_search(self):
        html = '<meta name="citation_title" content="Known Paper"><meta name="citation_abstract" content="Verified abstract."><meta name="citation_date" content="2026/01/01">'
        with patch("autoidea.literature.fetch", return_value=html) as network:
            catalog = Literature()
            result = catalog.search("Read arXiv:2601.02643 appendix evaluation")
            self.assertEqual(result["hits"]["KnownSource"], ["S1"])
            catalog.search("2601.02643 methods")
            network.assert_called_once_with("https://arxiv.org/abs/2601.02643")
            self.assertEqual(catalog.papers["S1"]["title"], "Known Paper")

    def test_indexes_merge_and_body_retains_provenance(self):
        def fetch(url, params=None):
            if "semanticscholar" in url:
                return json.dumps({"data": [{"title": "Prior Art", "url": "https://s.org/1",
                                             "externalIds": {"DOI": "10.1234/X", "ArXiv": "2401.11111"}}]})
            if "openalex" in url:
                return json.dumps({"results": [{"title": "Prior art", "doi": "https://doi.org/10.1234/x",
                                                "id": "https://openalex.org/W1",
                                                "abstract_inverted_index": {"works": [1], "It": [0]}}]})
            self.assertEqual(url, "https://arxiv.org/html/2401.11111")
            return '<p class="ltx_p">We test the same feedback policy across two independent collections of search tasks.</p>'

        with patch("autoidea.literature.fetch", side_effect=fetch) as network:
            catalog = Literature()
            a = catalog.search("feedback policy")
            self.assertEqual(a, catalog.search("Feedback   Policy"))
            self.assertEqual(list(catalog.papers), ["S1"])
            paper = catalog.papers["S1"]
            self.assertEqual(paper["abstract_url"], "https://openalex.org/W1")
            passages = catalog.passages("S1", ["feedback"])
            self.assertEqual(passages["abstract"], "It works")
            self.assertIn("same feedback policy", passages["html-p1"])
            catalog.passages("S1", ["search"])
            self.assertEqual(network.call_count, 3)

    def run_cli(self, complete):
        with tempfile.TemporaryDirectory() as tmp, patch.object(app, "Models") as factory, \
             patch("autoidea.refinement.prepare_position", return_value={"status": "located"}):
            root = Path(tmp)
            seed = root / "idea.md"
            seed.write_text("首创反馈询问", encoding="utf-8")
            models = factory.return_value
            models.generator, models.reviewer = "writer", "reviewer"
            def respond(model, messages):
                if messages[0]["content"] != DECIDE:
                    return complete(model, messages)
                data = json.loads(messages[1]["content"])
                keep = any(c["matches"] for c in data["active_check"]["claims"])
                claim = next((c["claim"] for c in data["active_check"]["claims"] if c["matches"]), data["draft"])
                return json.dumps({"action": "keep" if keep else "investigate", "claim": claim,
                                   "reason": "核对前作", "next_step": "检验公平反馈条件",
                                   "basis": None, "queries": [] if keep else ["matched feedback comparison"]})

            models.complete.side_effect = respond
            with patch.object(sys, "argv", ["auto-idea", "refine", str(seed), "--scoop-check",
                                            "--rounds", "1", "--out", tmp]), redirect_stdout(io.StringIO()):
                app.main()
            result, = root.glob("refine-*/result.json")
            winner = result.with_name(json.loads(result.read_text())["draft_file"])
            self.assertEqual(seed.read_text(), "首创反馈询问")
            return (winner.read_text(), json.loads(winner.with_name("scoop-check.json").read_text()),
                    json.loads(winner.with_name("result.json").read_text()))

    def test_new_evidence_reaches_writer_and_both_final_reviews(self):
        revised = "仅检验公平反馈预算。已有询问方法 [Prior](https://doi.org/10.1234/1)"
        reviews = []

        def search(query):
            newer = "budget" in query
            return [article("Matched budget" if newer else "Prior", 2 if newer else 1)]

        def complete(model, messages):
            system = messages[0]["content"]
            data = json.loads(messages[1]["content"])
            if system == PLAN:
                original = data["draft"] != revised
                term = "asking" if original else "budget"
                return json.dumps({"claims": [{"claim": "首创反馈询问" if original else "仅检验公平反馈预算",
                                               "queries": [term + q for q in (" method", " problem", " field")]}]})
            if system == RANK:
                return json.dumps({"ids": [p["id"] for p in data["papers"]]})
            if system == COMPARE:
                pid, paper = next(iter(data["papers"].items()))
                return json.dumps({"matches": [{"id": pid, "axes": dict.fromkeys(AXES, "已有对应实验"),
                                  "delta": "仍需等成本对照", "overlap": "partial", "location": "abstract",
                                  "quote": paper["passages"]["abstract"]}]})
            if model == "writer":
                match = data["context"]["claim_checks"][0]["claims"][0]["matches"][0]
                self.assertEqual(match["title"], "Prior")
                self.assertEqual(match["url"], "https://doi.org/10.1234/1")
                return revised
            checks = data["brief"]["claim_checks"]
            reviews.append((data["proposal"], [c["check_id"] for c in checks]))
            return scored_reply(dict.fromkeys(DIMENSIONS, 5 if data["proposal"] == revised else 1),
                                "请把前作中的询问机制设为基线。")

        with patch("autoidea.literature.semantic_scholar", side_effect=search), \
             patch("autoidea.literature.openalex", side_effect=HTTPError("", 429, "rate limit", {}, None)):
            winner, audit, report = self.run_cli(complete)
        self.assertEqual(winner, revised)
        self.assertEqual(reviews, [("首创反馈询问", [1]), ("首创反馈询问", [1, 2]), (revised, [1, 2])])
        self.assertTrue(report["revisions"][0]["accepted"])
        self.assertEqual(len(audit["queries"]), 6)
        self.assertIn("OpenAlex", audit["queries"][0]["errors"])
        self.assertEqual(set(audit["papers"]), {"S1", "S2"})
        self.assertEqual(audit["checks"][1]["claims"][0]["matches"][0]["title"], "Matched budget")

    def test_service_failure_preserves_original_and_records_coverage(self):
        def complete(model, messages):
            self.assertEqual(messages[0]["content"], PLAN)
            return json.dumps({"claims": [{"claim": "首创反馈询问", "queries": ["feedback", "asking", "policy"]}]})

        with patch("autoidea.literature.semantic_scholar", side_effect=TimeoutError("timeout")), \
             patch("autoidea.literature.openalex", return_value=[]):
            winner, audit, report = self.run_cli(complete)
        self.assertEqual(winner, "首创反馈询问")
        self.assertEqual(report["status"], "insufficient_evidence")
        self.assertEqual(report["pending_topic"], "T1")
        self.assertIsNone(report["selected_topic"])
        self.assertEqual(report["switches"], [])
        self.assertEqual([c["coverage"] for c in audit["checks"]], ["bounded_search", "targeted_followup"])
        self.assertEqual(audit["checks"][0]["claims"][0]["matches"], [])
        self.assertTrue(all(q["errors"] and "OpenAlex" in q["hits"] for q in audit["queries"]))

    def test_targeted_retry_reuses_successes_and_preserves_first_failure(self):
        models = Mock()
        models.complete.side_effect = [json.dumps({"ids": ["S1"]}), json.dumps({"matches": []})]
        checker = ScoopCheck(models)
        claim = {"claim": "数据划分", "queries": ["feedback"]}
        with patch("autoidea.literature.semantic_scholar", side_effect=[TimeoutError("timeout"), [article("A", 1)]]) as s2, \
             patch("autoidea.literature.openalex", return_value=[]) as oa:
            audit = checker.record("数据划分", [checker.check_claim(claim)], "bounded_search")
            updated = checker.supplement("数据划分", audit, claim)
        self.assertIn("Semantic Scholar", audit["claims"][0]["failed_sources"][0])
        self.assertEqual(updated["claims"][-1]["retrieved"], 1)
        self.assertEqual((s2.call_count, oa.call_count), (2, 1))

    def test_citation_formatting_does_not_change_a_supported_idea_score(self):
        evidence = {"check_id": 1, "claims": [{"claim": "首创反馈询问", "matches": [{"url": "https://doi.org/10.1234/1",
                                                             "evidence_url": "https://example.org/1"}]}]}
        for linked in (True, False):
            revised = "补上等预算基线。" + ("[前作](https://doi.org/10.1234/1)" if linked else "")

            def complete(model, messages):
                if model == "writer":
                    return revised
                return scored_reply(dict.fromkeys(DIMENSIONS, 5), "设计充分。")

            with self.subTest(linked=linked), patch.object(ScoopCheck, "check", return_value=evidence):
                winner, _, report = self.run_cli(complete)
                self.assertEqual(winner, "首创反馈询问")
                self.assertEqual(report["status"], "perfect_review")
                self.assertEqual(report["revisions"], [])

    def test_unsupported_quote_or_source_cannot_enter_evidence(self):
        for pid, quote in [("S9", "We evaluate"), ("S1", "A fabricated result")]:
            with self.subTest(pid=pid), patch("autoidea.literature.semantic_scholar", return_value=[article("Prior", 1)]), \
                 patch("autoidea.literature.openalex", return_value=[]):
                models = Mock()
                comparison = {"matches": [{"id": pid, "overlap": "high", "axes": dict.fromkeys(AXES, "重合"),
                                           "quote": quote, "location": "abstract", "delta": "test"}]}
                models.complete.side_effect = [json.dumps({"ids": ["S1"]}), json.dumps(comparison), json.dumps(comparison)]
                with self.assertRaisesRegex(ValueError, "无法核验"):
                    ScoopCheck(models).check_claim({"claim": "创新", "queries": ["a", "b", "c"]})
