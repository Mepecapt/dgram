"""
Dynagram Vivid — Zero-Dependency Standard MCP Server (JSON-RPC 2.0 over stdio)
==============================================================================
Lets any MCP-compatible host (Antigravity, Claude Desktop, Cursor, Windsurf)
mount a `.dgram` cartridge directly via:
    {
      "mcpServers": {
        "my-knowledge": {
          "command": "dgram",
          "args": ["mcp", "/path/to/knowledge.dgram"]
        }
      }
    }

Exposed MCP Tools:
  - dgram_ask      : Verify a claim (Yes/No/Both/Unknown) or answer a question with citations
  - dgram_search   : Fast hybrid FTS5 + dense + cross-encoder search
  - dgram_info     : Inspect cartridge metadata, passage/rule counts & sources
  - dgram_audit    : Detect internal contradictions, supersessions, and duplicates
  - dgram_add_fact : Live-append a passage or formal rule into the cartridge
"""
from pathlib import Path
import json
import sys

from . import __version__
from .dgram import Dgram
from .engine import VividEngine

MCP_TOOLS = [
    {
        "name": "dgram_ask",
        "description": "Verify a factual claim (returns Yes, No, Both [conflict], or Unknown) or answer an open question (Found / Conflict / Unknown) strictly grounded in the mounted .dgram cartridge with exact citations.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Declarative claim, polar question, or open question to verify against the .dgram cartridge."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "dgram_search",
        "description": "Run fast hybrid lexical + dense + cross-encoder retrieval against the .dgram cartridge without NLI.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "k": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "dgram_info",
        "description": "Return metadata, passage count, rule count, size, and sources of the mounted .dgram cartridge.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "dgram_audit",
        "description": "Audit the .dgram cartridge to surface internal contradictions, superseded revisions, and duplicates.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "max_pairs": {"type": "integer", "default": 50},
            },
        },
    },
    {
        "name": "dgram_add_fact",
        "description": "Live-ingest a new passage or formal rule into the mounted .dgram cartridge.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "source": {"type": "string", "default": "mcp_client"},
                "timestamp": {"type": "string", "default": ""},
                "is_rule": {"type": "boolean", "default": False},
            },
            "required": ["text"],
        },
    },
]


class DgramMCPHandler:
    """Testable JSON-RPC 2.0 MCP handler for a `.dgram` cartridge."""

    def __init__(self, cartridge_path: str | Path, engine: VividEngine | None = None, arm: str = "fast", threads: int = 4, model_dir: str | None = None):
        self.engine = engine if engine is not None else VividEngine(arm=arm, intra_threads=threads, model_dir=model_dir)
        self.cart = Dgram(cartridge_path, read_only=False)
        self.cart._ensure_vectors()

    def handle_request(self, req: dict) -> dict | None:
        method = req.get("method", "")
        rid = req.get("id")
        params = req.get("params") or {}

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "dynagram-vivid", "version": __version__},
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": rid, "result": {"tools": MCP_TOOLS}}

        if method == "tools/call":
            tname = params.get("name", "")
            args = params.get("arguments") or {}
            try:
                if tname == "dgram_ask":
                    out = self.cart.ask(self.engine, args["query"])
                elif tname == "dgram_search":
                    out = self.cart.search(self.engine, args["query"], k=int(args.get("k", 5)))
                elif tname == "dgram_info":
                    out = self.cart.info()
                elif tname == "dgram_audit":
                    out = self.cart.audit(self.engine, max_pairs=int(args.get("max_pairs", 50)))
                elif tname == "dgram_add_fact":
                    if args.get("is_rule"):
                        self.cart.add_rules([args["text"]], source=args.get("source", "mcp_client"))
                    else:
                        self.cart.add_passages(
                            [{"text": args["text"], "source": args.get("source", "mcp_client"), "timestamp": args.get("timestamp", "")}],
                            self.engine.retriever,
                        )
                    out = {"ok": True, "info": self.cart.info()}
                else:
                    return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Unknown tool: {tname}"}}
                return {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {"content": [{"type": "text", "text": json.dumps(out, indent=2, ensure_ascii=False)}]},
                }
            except Exception as e:
                return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": str(e)}}

        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def close(self):
        self.cart.close()


def run_mcp_stdio(cartridge_path: str | Path, arm: str = "fast", threads: int = 4, model_dir: str | None = None):
    handler = DgramMCPHandler(cartridge_path, arm=arm, threads=threads, model_dir=model_dir)
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                continue
            resp = handler.handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
    finally:
        handler.close()
