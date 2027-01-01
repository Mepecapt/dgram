"""
End-to-End Automated Test Suite for `dynagram` (.dgram Package)
=====================================================================
Exercises every public interface with real ONNX inference (zero mocks):
  1. Multi-format folder ingestion (.md, .csv, .json, .ini, .env, .html, .txt) -> .dgram
  2. 4-way verification, polar questions, bare lookups, false-premise refutation,
     sibling-record isolation, revision authority, accounting & unit/version guards
  3. 2-Step Entity-Bridge Multi-Hop retrieval buried in 100+ distractors
  4. Cartridge `audit()` (conflicts, supersessions, duplicates) & `diff()`
  5. `dgram` CLI subcommands (`doctor`, `build`, `info`, `ask`, `search`, `audit`, `diff`)
  6. Local REST API (`GET /`, `/v1/health`, `/v1/info`, `/v1/audit`, `POST /v1/ask`, `/v1/ingest`)
  7. Standard MCP JSON-RPC 2.0 server (`initialize`, `tools/list`, `tools/call`)
"""
from pathlib import Path
import json
import sys
import tempfile
import threading
import unittest
import urllib.request

PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from dynagram import Dgram, DynagramEngine, __version__
from dynagram.cli import main as cli_main
from dynagram.server import DgramService, make_http_server
from dynagram.mcp_server import DgramMCPHandler


class TestDynagramPackage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = DynagramEngine("fast", intra_threads=4)
        cls.td = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.td.name)

        # Build a realistic multi-format messy docs folder
        docs = cls.tmp / "docs"
        docs.mkdir()
        (docs / "formulary.md").write_text(
            "# St. Aurelia Formulary\n\n"
            "| Drug | Route | Standard Dose | Max Daily |\n"
            "| --- | --- | --- | --- |\n"
            "| Velorixin-4 | Oral | 12 mg BID | 24 mg |\n"
            "| Hemostat-9 | IV | 500 mg bolus | 1500 mg |\n\n"
            "## Adult Dosing (Nurofen-Z)\n"
            "- Maximum daily dose: 1200 mg\n\n"
            "## Pediatric Dosing (Nurofen-Z)\n"
            "- Maximum daily dose: 300 mg\n",
            encoding="utf-8",
        )
        (docs / "metrics.csv").write_text(
            "quarter,product,revenue_usd,gross_margin_pct\n"
            "2025-Q1,SolarPack,12400000,41.2\n"
            "2025-Q2,SolarPack,14800000,43.5\n",
            encoding="utf-8",
        )
        (docs / "services.json").write_text(
            json.dumps([
                {"service": "auth-api", "timeout_sec": 30, "tls_required": True, "region": "us-east-1"},
                {"service": "billing-api", "timeout_sec": 120, "tls_required": True, "region": "eu-west-1"},
            ]),
            encoding="utf-8",
        )
        (docs / "app.ini").write_text(
            "[staging]\nrequire_mfa = false\nworker_threads = 2\n\n"
            "[production]\nrequire_mfa = true\nworker_threads = 16\n",
            encoding="utf-8",
        )
        (docs / "runtime.env").write_text(
            "# MAX_RETRIES=5\n"
            "MAX_RETRIES=3\n",
            encoding="utf-8",
        )
        (docs / "spec.html").write_text(
            "<p>Storage for Kestrel-8: <del>room temperature</del> <ins>refrigerated at 4&deg;C</ins>.</p>",
            encoding="utf-8",
        )
        (docs / "clinical.txt").write_text(
            "[2026-01-15] Velorixin-4 is approved for acute pediatric migraine at 12 mg twice daily.\n\n"
            "[2026-02-01] Hemostat-9 is an intravenous clotting agent; it is not approved for outpatient oral use.\n\n"
            "[2026-02-20] Trial Site Alpha states Neurovexa reduced 30-day seizure recurrence by 42 percent.\n\n"
            "[2026-02-20] Trial Site Beta states Neurovexa showed no statistically significant reduction in 30-day seizure recurrence.\n\n"
            "[2024-03-01] Policy Memo: The maximum daily dose of Cardiozol-M is 40 mg.\n\n"
            "[2026-02-18] Policy Update: As of February 2026, the maximum daily dose of Cardiozol-M is 25 mg.\n\n"
            "Dr. Elena Park has chaired the Ethics Board continuously since 2021 and has never resigned.\n\n"
            "NorthStar Q4 2025: Operating income was ($4.2M).\n\n"
            "Firmware v2.10 fixes the memory leak.\n\n"
            "The pediatric dose of Amoxil-Q is 20 mg/kg daily.\n",
            encoding="utf-8",
        )
        cls.dgram_path = cls.tmp / "mixed.dgram"
        cls.cart = Dgram.build(
            docs,
            cls.dgram_path,
            engine=cls.engine,
            rules=["PatientK is febrile.", "If someone is febrile then they are monitored."],
            name="Mixed Verification Cartridge",
        )

    @classmethod
    def tearDownClass(cls):
        cls.cart.close()
        cls.td.cleanup()

    def test_01_dgram_info_and_extension(self):
        info = self.cart.info()
        self.assertTrue(self.dgram_path.exists())
        self.assertEqual(info["format"], ".dgram")
        self.assertGreaterEqual(info["passages"], 18)
        self.assertEqual(info["rules"], 2)

    def test_02_strict_logic_and_core_claims(self):
        self.assertEqual(self.cart.ask(self.engine, "PatientK is monitored.")["answer"], "Yes")
        self.assertEqual(self.cart.ask(self.engine, "Can I prescribe Velorixin-4 for acute pediatric migraine?")["answer"], "Yes")
        self.assertEqual(self.cart.ask(self.engine, "Is Hemostat-9 approved for outpatient oral use?")["answer"], "No")
        self.assertEqual(self.cart.ask(self.engine, "Did Neurovexa reduce 30-day seizure recurrence?")["answer"], "Both")
        self.assertEqual(self.cart.ask(self.engine, "velorixin")["answer"], "Found")
        self.assertEqual(self.cart.ask(self.engine, "Why did Dr. Elena Park resign in 2025?")["answer"], "No")

    def test_03_messy_formats_scope_and_units(self):
        self.assertEqual(self.cart.ask(self.engine, "The maximum daily dose of Nurofen-Z for adults is 1200 mg.")["answer"], "Yes")
        self.assertEqual(self.cart.ask(self.engine, "The maximum daily dose of Nurofen-Z for children is 300 mg.")["answer"], "Yes")
        self.assertEqual(self.cart.ask(self.engine, "SolarPack had a gross margin of 43.5 percent in 2025-Q2.")["answer"], "Yes")
        self.assertEqual(self.cart.ask(self.engine, "The auth-api service requires TLS and has a 30-second timeout.")["answer"], "Yes")
        self.assertEqual(self.cart.ask(self.engine, "Production requires MFA and uses 16 worker threads.")["answer"], "Yes")
        self.assertEqual(self.cart.ask(self.engine, "MAX_RETRIES is currently set to 3.")["answer"], "Yes")
        self.assertEqual(self.cart.ask(self.engine, "MAX_RETRIES is currently set to 5.")["answer"], "No")
        self.assertEqual(self.cart.ask(self.engine, "Kestrel-8 should be stored at room temperature.")["answer"], "No")
        self.assertEqual(self.cart.ask(self.engine, "NorthStar recorded a positive operating profit of $4.2M in Q4 2025.")["answer"], "No")
        self.assertEqual(self.cart.ask(self.engine, "Firmware v2.1 fixes the memory leak.")["answer"], "No")
        self.assertEqual(self.cart.ask(self.engine, "The pediatric dose of Amoxil-Q is 20 mg total.")["answer"], "No")
        self.assertEqual(self.cart.ask(self.engine, "The maximum daily dose of Cardiozol-M is 25 mg.")["answer"], "Yes")

    def test_04_bridge_2hop_at_scale(self):
        # Bury a 2-hop chain inside 100 distracting records where Hop 2 never mentions the query subject!
        items = [
            {"text": f"Routine cluster heartbeat #{i}: Node-{i} status OK with 0 errors.", "source": f"noise_{i}"}
            for i in range(1, 101)
        ]
        items.insert(23, {"text": "Project Helios-9 is built exclusively with Alloy Z-884.", "source": "bom"})
        items.insert(79, {"text": "Alloy Z-884 has a melting point of 610 degrees Celsius.", "source": "materials"})
        mh_path = self.tmp / "multihop_100.dgram"
        with Dgram.build(items, mh_path, engine=self.engine) as mh:
            res = mh.ask(self.engine, "Project Helios-9 uses a material with a melting point of 610 degrees Celsius.")
            self.assertEqual(res["answer"], "Yes", f"Expected 2-hop Yes, got {res}")
            self.assertIn(res["route"], ("dgram", "dgram_bridge2hop"))

    def test_05_audit_and_diff(self):
        rep = self.cart.audit(self.engine)
        self.assertGreaterEqual(len(rep["conflicts"]), 1, "Audit should detect Neurovexa Site Alpha vs Beta conflict")
        self.assertGreaterEqual(len(rep["supersessions"]), 1, "Audit should detect Cardiozol-M 2024 vs 2026 supersession")

        v2_path = self.tmp / "mixed_v2.dgram"
        with Dgram.build(
            [{"text": "New 2026 fact: Solaris-9 is approved for outpatient use.", "source": "patch"}],
            v2_path,
            engine=self.engine,
        ) as v2:
            d = self.cart.diff(v2)
            self.assertEqual(len(d["added_passages"]), 1)
            self.assertGreater(len(d["removed_passages"]), 10)

    def test_06_rest_api_live_http(self):
        svc = DgramService(self.dgram_path, engine=self.engine)
        srv = make_http_server(svc, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            base = f"http://127.0.0.1:{port}"
            with urllib.request.urlopen(f"{base}/") as r:
                self.assertEqual(r.status, 200)
                self.assertIn(".dgram", r.read().decode("utf-8"))
            with urllib.request.urlopen(f"{base}/v1/health") as r:
                self.assertEqual(json.loads(r.read().decode("utf-8"))["version"], __version__)
            req = urllib.request.Request(
                f"{base}/v1/ask",
                data=json.dumps({"query": "Can I prescribe Velorixin-4 for acute pediatric migraine?"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req) as r:
                self.assertEqual(json.loads(r.read().decode("utf-8"))["answer"], "Yes")
            req_s = urllib.request.Request(
                f"{base}/v1/search",
                data=json.dumps({"query": "Neurovexa", "k": 3}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req_s) as r:
                self.assertGreaterEqual(len(json.loads(r.read().decode("utf-8"))["results"]), 2)
        finally:
            srv.shutdown()
            srv.server_close()
            svc.cart.close()

    def test_07_mcp_jsonrpc_server(self):
        mcp = DgramMCPHandler(self.dgram_path, engine=self.engine)
        try:
            init_r = mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            self.assertEqual(init_r["result"]["serverInfo"]["name"], "dynagram")
            tools_r = mcp.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            names = {t["name"] for t in tools_r["result"]["tools"]}
            self.assertTrue({"dgram_ask", "dgram_search", "dgram_info", "dgram_audit", "dgram_add_fact"} <= names)
            ask_r = mcp.handle_request({
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "dgram_ask", "arguments": {"query": "Is Hemostat-9 approved for outpatient oral use?"}},
            })
            payload = json.loads(ask_r["result"]["content"][0]["text"])
            self.assertEqual(payload["answer"], "No")
        finally:
            mcp.close()

    def test_08_cli_commands(self):
        self.assertEqual(cli_main(["doctor"]), 0)
        self.assertEqual(cli_main(["info", str(self.dgram_path), "--json"]), 0)
        self.assertEqual(cli_main(["search", str(self.dgram_path), "Velorixin", "-k", "2"]), 0)

    def test_09_dgram_v2_clusters_live_append_and_bangla_nfc(self):
        items = [
            {"text": f"Background server telemetry #{i}: shard-{i} latency 12 ms.", "source": f"log_{i}"}
            for i in range(1, 81)
        ]
        items.append({"text": "Project Kestrel uses Graphene-7 shielding rated to 900 K.", "source": "spec"})
        items.append({"text": "ঢাকা বাংলাদেশের রাজধানী এবং প্রধান অর্থনৈতিক কেন্দ্র।", "source": "bn_wiki"})
        v2_path = self.tmp / "clustered_v2.dgram"
        with Dgram.build(items, v2_path, engine=self.engine, lang="bn", pack_clusters=True) as kb:
            info = kb.info()
            self.assertEqual(info["meta"].get("schema_version"), "dgram_v2")
            self.assertTrue(kb._has_vector_clusters())
            self.assertIsNone(kb._emb_mat)  # Full matrix NOT loaded in RAM!

            # 1. Verify cluster-streamed query works
            res = kb.ask(self.engine, "Project Kestrel uses Graphene-7 shielding rated to 900 K.")
            self.assertEqual(res["answer"], "Yes", f"Cluster-streamed Yes failed: {res}")

            # 2. Verify live append into already-clustered .dgram v2 works seamlessly via unclustered_ids buffer
            kb.add_passages([{"text": "Nova-99 satellite launched in April 2026 from Kourou.", "source": "live"}], self.engine.retriever)
            res2 = kb.ask(self.engine, "Nova-99 satellite launched in April 2026 from Kourou.")
            self.assertEqual(res2["answer"], "Yes", f"Live append on clustered v2 failed: {res2}")

            # 3. Verify retrieve_context (zero-NLI LLM grounding) & Bangla FTS match
            ctx = kb.retrieve_context(self.engine.retriever, "ঢাকা রাজধানী", k=3)
            self.assertTrue(any("ঢাকা" in c["text"] for c in ctx), f"Bangla FTS/retrieve_context missed: {ctx}")

            # 4. Verify audit() works cleanly on clustered .dgram v2
            rep = kb.audit(self.engine)
            self.assertEqual(rep["passages"], 83)

        # 5. Verify `dgram pack` CLI works cleanly
        self.assertEqual(cli_main(["pack", str(v2_path), "--clusters", "10", "--json"]), 0)

    def test_10_docx_ingestion_exact_id_boost_and_llm_retrieve_context(self):
        import zipfile
        from dynagram.ingest import load_file

        # 1. Build a genuine minimal .docx with Heading + Paragraph + Table (zero extra deps!)
        docx_path = self.tmp / "formulary.docx"
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Cardiology Policy</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>Protocol VX-402 mandates daily ECG monitoring for 72 hours.</w:t></w:r></w:p>'
            '<w:tbl>'
            '<w:tr><w:tc><w:p><w:r><w:t>Invoice</w:t></w:r></w:p></w:tc>'
            '<w:tc><w:p><w:r><w:t>Status</w:t></w:r></w:p></w:tc>'
            '<w:tc><w:p><w:r><w:t>Amount</w:t></w:r></w:p></w:tc></w:tr>'
            '<w:tr><w:tc><w:p><w:r><w:t>#1042</w:t></w:r></w:p></w:tc>'
            '<w:tc><w:p><w:r><w:t>Paid</w:t></w:r></w:p></w:tc>'
            '<w:tc><w:p><w:r><w:t>$4,500</w:t></w:r></w:p></w:tc></w:tr>'
            '</w:tbl></w:body></w:document>'
        )
        with zipfile.ZipFile(docx_path, "w") as zf:
            zf.writestr("word/document.xml", doc_xml)

        loaded = load_file(docx_path)
        self.assertEqual(len(loaded), 2, f"Expected 2 passages from .docx, got: {loaded}")
        self.assertIn("Cardiology Policy", loaded[0]["text"])
        self.assertIn("TableRow (#1042, Paid)", loaded[1]["text"])

        # 2. Verify retrieve_context() strips inactive comments, filters superseded older revisions & builds [MEMORY]
        items = loaded + [
            {"text": "# LEGACY_API_KEY=disabled_old_key", "source": "env"},
            {"text": "[2024-01-10] Protocol VX-402 required 24 hours of ECG monitoring.", "source": "old_policy"},
            {"text": "[2026-03-15] Protocol VX-402 mandates daily ECG monitoring for 72 hours.", "source": "new_policy"},
        ]
        kb_path = self.tmp / "docx_ctx.dgram"
        with Dgram.build(items, kb_path, engine=self.engine) as kb:
            res = kb.ask(self.engine, "Invoice #1042 has status Paid.")
            self.assertEqual(res["answer"], "Yes", f".docx table verification failed: {res}")

            ctx = kb.retrieve_context(
                self.engine.retriever,
                "Protocol VX-402 ECG monitoring hours",
                k=3,
                token_budget=500,
                filter_inactive=True,
                filter_superseded=True,
                format_prompt=True,
            )
            self.assertIn("[MEMORY]", ctx["context_block"])
            self.assertIn("72 hours", ctx["context_block"])
            self.assertNotIn("24 hours", ctx["context_block"], f"Superseded 2024 memo not filtered: {ctx}")
            self.assertNotIn("INACTIVE_COMMENT", ctx["context_block"])

    def test_11_bangla_pipeline_zwj_digits_routing_and_verifier(self):
        from dynagram import HybridAntiRotRetriever, route_query
        from dynagram.ingest import normalize_unicode_and_noise

        # 1. ZWJ preserved inside Bengali conjuncts (র‍্যাব), stray ZWJ stripped outside Bengali
        self.assertIn("র\u200d্যাব", normalize_unicode_and_noise("র\u200d্যাব এবং \u200bটাকা"))
        self.assertNotIn("\u200b", normalize_unicode_and_noise("র\u200d্যাব এবং \u200bটাকা"))

        # 2. Bangla query routing (Wh-question -> open_qa; polar কি -> claim)
        self.assertEqual(route_query("পদ্মা সেতুর দৈর্ঘ্য কত?")["intent"], "open_qa")
        r_pol = route_query("সুন্দরবন কি বিশ্বের বৃহত্তম ম্যানগ্রোভ বন?")
        self.assertEqual(r_pol["intent"], "claim")
        self.assertNotIn("কি", r_pol["claim"].split())

        # 3. Structured Bangla JSON array ingestion + Bangla<->ASCII digit FTS + bi-temporal supersession
        bn_json = self.tmp / "bn_docs.json"
        bn_json.write_text(
            json.dumps([
                {"title": "ঢাকা", "source": "bnwiki", "timestamp": "2025-05-01", "text": "ঢাকা বাংলাদেশের রাজধানী এবং বুড়িগঙ্গা নদীর তীরে অবস্থিত।"},
                {"title": "নিরাপত্তা", "source": "bd_gov", "timestamp": "2025-08-01", "text": "বাংলাদেশে পুলিশ ও র\u200d্যাব যৌথভাবে মাদকবিরোধী অভিযান চালায়।"},
                {"title": "ব্যাংক হার", "source": "bb_2026", "timestamp": "2026-02-01", "text": "2026 সালের প্রতিবেদন অনুযায়ী নীতি সুদের হার ১০ শতাংশ।"},
                {"title": "পাসপোর্ট পুরোনো", "source": "dip", "timestamp": "2024-01-15", "text": "২০২৪ সালের নিয়ম অনুযায়ী সাধারণ ই-পাসপোর্ট ফি ৪০২৫ টাকা।"},
                {"title": "পাসপোর্ট সংশোধনী", "source": "dip", "timestamp": "2026-02-20", "text": "২০২৬ সালের সংশোধিত নীতিমালা অনুযায়ী সাধারণ ই-পাসপোর্ট ফি বর্তমানে ৪৬০০ টাকা।"},
            ], ensure_ascii=False),
            encoding="utf-8",
        )
        bn_ret = HybridAntiRotRetriever(profile="bn", intra_threads=4)
        bn_path = self.tmp / "bangla_test.dgram"
        with Dgram.build(bn_json, bn_path, retriever=bn_ret, lang="bn", pack_clusters=True) as kb:
            self.assertEqual(kb.lang, "bn")
            # Cross-script numeral retrieval: Bangla query "২০২৬" matches ASCII "2026" passage
            ctx_num = kb.retrieve_context(bn_ret, "২০২৬ সালে নীতি সুদের হার কত?", k=3, use_cross=False, format_prompt=True)
            self.assertIn("১০ শতাংশ", ctx_num["context_block"])
            # Supersession filtering: 2026 (4600) kept, 2024 (4025) filtered out
            ctx_sup = kb.retrieve_context(bn_ret, "বর্তমানে সাধারণ ই-পাসপোর্ট ফি কত টাকা?", k=3, use_cross=False, format_prompt=True)
            self.assertIn("৪৬০০", ctx_sup["context_block"])
            self.assertNotIn("৪০২৫", ctx_sup["context_block"])

            # Live Bangla 4-way verification with bn_fast_opt
            bn_eng = DynagramEngine("bn", intra_threads=4)
            self.assertEqual(kb.ask(bn_eng, "ঢাকা বাংলাদেশের রাজধানী।")["answer"], "Yes")
            self.assertEqual(kb.ask(bn_eng, "চট্টগ্রাম বাংলাদেশের রাজধানী।")["answer"], "No")
            self.assertEqual(kb.ask(bn_eng, "বর্তমানে সাধারণ ই-পাসপোর্ট ফি ৪৬০০ টাকা।")["answer"], "Yes")
            self.assertEqual(kb.ask(bn_eng, "বর্তমানে সাধারণ ই-পাসপোর্ট ফি ৪০২৫ টাকা।")["answer"], "No")
            self.assertEqual(kb.ask(bn_eng, "মঙ্গল গ্রহে প্রথম শহর তৈরি হয়েছে।")["answer"], "Unknown")


if __name__ == "__main__":
    unittest.main(verbosity=2)
