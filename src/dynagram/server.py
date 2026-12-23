"""
Dynagram Vivid — Local REST API & Interactive `.dgram` Web Console
==================================================================
Endpoints:
  GET  /            Interactive browser console for testing claims, auditing & hot-swapping
  GET  /v1/health   Server health & loaded engine arm
  GET  /v1/info     Active cartridge stats + available .dgram cartridges
  POST /v1/ask      Verify a claim or answer a question (`{"query": "..."}`)
  POST /v1/search   Fast hybrid retrieval (`{"query": "...", "k": 5}`)
  POST /v1/ingest   Live-add passage(s) or rule(s) (`{"text": "...", "source": "...", "is_rule": false}`)
  POST /v1/swap     Hot-swap active cartridge (`{"cartridge": "name.dgram"}`)
  GET  /v1/audit    Run contradiction/supersession/duplicate audit on active cartridge
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import threading
import time

from . import __version__
from .dgram import Dgram
from .engine import VividEngine

WEB_UI_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Dynagram Vivid (.dgram) Console</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background: #0d1117; color: #e6edf3; max-width: 960px; margin: 24px auto; padding: 0 16px; }
  h1 { margin: 0 0 6px; font-size: 1.5rem; } .sub { color: #8b949e; margin-bottom: 18px; font-size: 0.92rem; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; margin-bottom: 14px; }
  .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  input, textarea, select { background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 8px 10px; font-size: 0.95rem; }
  input[type=text] { flex: 1; min-width: 240px; }
  button { background: #238636; color: #fff; border: none; border-radius: 6px; padding: 8px 14px; cursor: pointer; font-weight: 600; }
  button.sec { background: #1f6feb; } button:hover { opacity: 0.9; }
  .badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 0.85rem; }
  .Yes, .Found { background: #1f6f3d; } .No { background: #9e2a2b; } .Both, .Conflict { background: #b5651d; } .Unknown { background: #484f58; }
  pre { background: #0d1117; border: 1px solid #30363d; padding: 10px; border-radius: 6px; overflow-x: auto; font-size: 0.85rem; white-space: pre-wrap; }
  .cite { border-left: 3px solid #2ea043; padding-left: 10px; margin: 6px 0; font-size: 0.9rem; }
  .cite.opp { border-left-color: #f85149; }
</style></head><body>
  <h1>Dynagram Vivid &mdash; <code>.dgram</code> Cartridge Console</h1>
  <div class="sub">Local CPU verification &bull; Zero context rot &bull; Hot-swappable <code>.dgram</code> cartridges</div>
  <div class="card row">
    <label>Active Cartridge:</label>
    <select id="cartSel"></select>
    <button class="sec" onclick="swapCart()">Hot-Swap</button>
    <button class="sec" onclick="runAudit()">Audit Cartridge</button>
    <span id="stats" style="color:#8b949e;margin-left:auto"></span>
  </div>
  <div class="card">
    <div class="row">
      <input id="q" type="text" placeholder="Ask a question or verify any claim..." onkeydown="if(event.key==='Enter')ask()">
      <button onclick="ask()">Verify</button>
    </div>
    <div id="ans" style="margin-top:14px"></div>
  </div>
  <div class="card">
    <div style="font-weight:600;margin-bottom:8px">Live Ingest into Active <code>.dgram</code></div>
    <textarea id="factText" rows="2" style="width:100%;box-sizing:border-box" placeholder="Paste any passage, table, JSON, config, or update..."></textarea>
    <div class="row" style="margin-top:8px">
      <input id="factSrc" type="text" placeholder="source (optional)" style="max-width:220px">
      <label><input id="isRule" type="checkbox"> Formal Rule</label>
      <button onclick="addFact()">Ingest Live</button>
      <span id="addMsg" style="color:#8b949e"></span>
    </div>
  </div>
<script>
async function refresh(){
  const r = await (await fetch('/v1/info')).json();
  const sel = document.getElementById('cartSel');
  sel.innerHTML = r.cartridges.map(c => `<option value="${c}" ${c===r.active?'selected':''}>${c}</option>`).join('');
  document.getElementById('stats').textContent = `${r.info.passages} passages · ${r.info.rules} rules · ${r.info.size_mb} MB · ${r.arm}`;
}
async function swapCart(){
  const c = document.getElementById('cartSel').value;
  await fetch('/v1/swap', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({cartridge: c})});
  refresh();
}
async function ask(){
  const q = document.getElementById('q').value.trim(); if(!q) return;
  document.getElementById('ans').innerHTML = 'Verifying...';
  const r = await (await fetch('/v1/ask', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({query: q})})).json();
  let html = `<div><span class="badge ${r.answer}">${r.answer}</span> <span style="color:#8b949e">${r.route} &bull; ${r.reason} &bull; ${r.total_ms} ms</span></div>`;
  for(const c of (r.support_citations||[])) html += `<div class="cite"><b>SUPPORT</b> [${c.timestamp||c.source||''}] ${c.text}</div>`;
  for(const c of (r.oppose_citations||[])) html += `<div class="cite opp"><b>REFUTE</b> [${c.timestamp||c.source||''}] ${c.text}</div>`;
  document.getElementById('ans').innerHTML = html;
}
async function runAudit(){
  document.getElementById('ans').innerHTML = 'Auditing cartridge...';
  const r = await (await fetch('/v1/audit')).json();
  document.getElementById('ans').innerHTML = `<pre>${JSON.stringify(r, null, 2)}</pre>`;
}
async function addFact(){
  const text = document.getElementById('factText').value.trim(); if(!text) return;
  const source = document.getElementById('factSrc').value.trim() || 'web_console';
  const is_rule = document.getElementById('isRule').checked;
  const r = await (await fetch('/v1/ingest', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({text, source, is_rule})})).json();
  document.getElementById('addMsg').textContent = `Ingested (${r.info.passages} passages, ${r.info.rules} rules)`;
  document.getElementById('factText').value = '';
  refresh();
}
refresh();
</script></body></html>
"""


class DgramService:
    def __init__(self, target: str | Path, arm: str = "fast", threads: int = 4, model_dir: str | None = None, engine: VividEngine | None = None):
        self.lock = threading.Lock()
        self.target = Path(target).resolve()
        self.engine = engine if engine is not None else VividEngine(arm=arm, intra_threads=threads, model_dir=model_dir)
        self.cart: Dgram | None = None
        self.active_name = ""
        cands = self.discover()
        if not cands:
            raise FileNotFoundError(f"No .dgram cartridges found at {self.target}")
        first = self.target.name if self.target.is_file() else next(iter(cands))
        self.swap(first)

    def discover(self) -> dict[str, Path]:
        if self.target.is_file():
            return {self.target.name: self.target}
        found = {}
        for ext in ("*.dgram", "*.dynagram"):
            for p in sorted(self.target.glob(ext)):
                found[p.name] = p
        return found

    def swap(self, name: str) -> dict:
        cands = self.discover()
        if name not in cands:
            raise ValueError(f"Unknown cartridge: {name}")
        t0 = time.perf_counter()
        if self.cart is not None:
            self.cart.close()
        self.cart = Dgram(cands[name], read_only=False)
        self.cart._ensure_vectors()
        self.active_name = name
        info = self.cart.info()
        info["swap_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return info


def make_http_server(service: DgramService, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, WEB_UI_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/v1/health":
                self._send(200, json.dumps({"status": "ok", "version": __version__, "arm": service.engine.arm}).encode("utf-8"), "application/json")
            elif self.path == "/v1/info":
                with service.lock:
                    data = {"active": service.active_name, "arm": service.engine.arm, "cartridges": sorted(service.discover()), "info": service.cart.info()}
                self._send(200, json.dumps(data).encode("utf-8"), "application/json")
            elif self.path == "/v1/audit":
                with service.lock:
                    rep = service.cart.audit(service.engine)
                self._send(200, json.dumps(rep).encode("utf-8"), "application/json")
            else:
                self._send(404, b'{"error":"not found"}', "application/json")

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                if not isinstance(payload, dict):
                    self._send(400, b'{"error":"JSON body must be an object"}', "application/json")
                    return
            except Exception as e:
                self._send(400, json.dumps({"error": f"Invalid JSON: {e}"}).encode("utf-8"), "application/json")
                return
            try:
                if self.path == "/v1/ask":
                    q = (payload.get("query") or payload.get("claim") or "").strip()
                    with service.lock:
                        res = service.cart.ask(service.engine, q)
                    self._send(200, json.dumps(res).encode("utf-8"), "application/json")
                elif self.path == "/v1/search":
                    q = (payload.get("query") or "").strip()
                    k = int(payload.get("k", 5))
                    with service.lock:
                        res = service.cart.search(service.engine, q, k=k)
                    self._send(200, json.dumps({"results": res}).encode("utf-8"), "application/json")
                elif self.path == "/v1/ingest":
                    text = payload["text"].strip()
                    src = payload.get("source", "api_ingest")
                    with service.lock:
                        if payload.get("is_rule"):
                            service.cart.add_rules([text], source=src)
                        else:
                            service.cart.add_passages([{"text": text, "source": src, "timestamp": payload.get("timestamp", "")}], service.engine.retriever)
                        info = service.cart.info()
                    self._send(200, json.dumps({"ok": True, "info": info}).encode("utf-8"), "application/json")
                elif self.path == "/v1/swap":
                    with service.lock:
                        info = service.swap(payload["cartridge"])
                    self._send(200, json.dumps({"active": service.active_name, "info": info}).encode("utf-8"), "application/json")
                else:
                    self._send(404, b'{"error":"unknown endpoint"}', "application/json")
            except Exception as e:
                self._send(500, json.dumps({"error": str(e)}).encode("utf-8"), "application/json")

    return ThreadingHTTPServer((host, port), Handler)


def run_server(target: str | Path, host: str = "127.0.0.1", port: int = 8765, arm: str = "fast", threads: int = 4, model_dir: str | None = None):
    svc = DgramService(target, arm=arm, threads=threads, model_dir=model_dir)
    srv = make_http_server(svc, host=host, port=port)
    print(f"[dynagram] .dgram REST API & Console running at http://{host}:{port} (active: {svc.active_name})", flush=True)
    srv.serve_forever()
