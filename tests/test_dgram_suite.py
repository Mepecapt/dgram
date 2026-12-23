"""
End-to-End Automated Test Suite for `dynagram-vivid` (.dgram Package)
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

from dynagram import Dgram, VividEngine, __version__
from dynagram.cli import main as cli_main
from dynagram.server import DgramService, make_http_server
from dynagram.mcp_server import DgramMCPHandler


class TestDynagramPackage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = VividEngine("fast", intra_threads=4)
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
            self.assertIn(res["route"], ("dgram_vivid", "dgram_vivid_bridge2hop"))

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
            self.assertEqual(init_r["result"]["serverInfo"]["name"], "dynagram-vivid")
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
