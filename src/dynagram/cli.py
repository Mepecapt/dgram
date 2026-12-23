"""
Dynagram Vivid — `dgram` / `dynagram` Command-Line Interface
============================================================
Subcommands:
  dgram build  <inputs...> -o <out.dgram>   Build a .dgram cartridge from files/folders
  dgram ask    <cart.dgram> "<query>"       Verify a claim or ask a question
  dgram search <cart.dgram> "<query>"       Fast hybrid retrieval without NLI
  dgram info   <cart.dgram>                 Inspect cartridge stats & sources
  dgram audit  <cart.dgram>                 Scan cartridge for conflicts, updates & dupes
  dgram diff   <v1.dgram> <v2.dgram>        Compare two .dgram cartridge versions
  dgram serve  <cart_or_dir> [--port 8765]  Start local REST API + interactive Web UI
  dgram mcp    <cart.dgram>                 Start JSON-RPC 2.0 MCP server over stdio
  dgram doctor                              Verify ONNX models & runtime health
"""
from pathlib import Path
import argparse
import json
import sys

from . import __version__
from .dgram import Dgram, ensure_dgram_path
from .engine import VividEngine
from .models import resolve_nli_model, resolve_retriever_models, default_cache_root
from .retriever import HybridAntiRotRetriever


def _print_json(obj):
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def cmd_build(args) -> int:
    out_p = ensure_dgram_path(args.output)
    ret = HybridAntiRotRetriever(intra_threads=args.threads, model_dir=args.model_dir)
    rules = []
    if args.rules:
        rules = [ln.strip() for ln in Path(args.rules).read_text("utf-8").splitlines() if ln.strip()]
    cart = Dgram.build(
        args.inputs,
        out_p,
        retriever=ret,
        rules=rules,
        name=args.name or out_p.stem,
        preprocess=not args.no_preprocess,
        overwrite=not args.append,
    )
    info = cart.info()
    cart.close()
    if args.json:
        _print_json(info)
    else:
        print(f"Built {info['path']} ({info['passages']} passages, {info['rules']} rules, {info['size_mb']} MB)")
    return 0


def cmd_ask(args) -> int:
    eng = VividEngine(arm=args.arm, intra_threads=args.threads, model_dir=args.model_dir)
    with Dgram.open(args.cartridge, read_only=True) as kb:
        res = kb.ask(eng, args.query, enable_bridge_hop=not args.no_bridge)
    if args.json:
        _print_json(res)
    else:
        print(f"VERDICT : {res['answer']}  ({res['route']} | {res['reason']} | {res['total_ms']} ms)")
        if res.get("normalized_claim") and res["normalized_claim"] != args.query:
            print(f"CLAIM   : {res['normalized_claim']}")
        if res.get("support_citations"):
            print("SUPPORT :")
            for c in res["support_citations"]:
                tag = f"[{c.get('timestamp') or c.get('source') or c.get('rule_id', '')}]"
                print(f"  + {tag} {c['text']}")
        if res.get("oppose_citations"):
            print("REFUTE  :")
            for c in res["oppose_citations"]:
                tag = f"[{c.get('timestamp') or c.get('source') or c.get('rule_id', '')}]"
                print(f"  - {tag} {c['text']}")
    return 0


def cmd_search(args) -> int:
    ret = HybridAntiRotRetriever(intra_threads=args.threads, model_dir=args.model_dir)
    with Dgram.open(args.cartridge, read_only=True) as kb:
        hits = kb.search(ret, args.query, k=args.top_k)
    if args.json:
        _print_json(hits)
    else:
        for i, h in enumerate(hits, 1):
            print(f"{i:2d}. [score={h['cross_score']:5.2f} | {h['source']}] {h['text']}")
    return 0


def cmd_info(args) -> int:
    with Dgram.open(args.cartridge, read_only=True) as kb:
        info = kb.info()
    if args.json:
        _print_json(info)
    else:
        print(f"Cartridge : {info['path']}")
        print(f"Format    : {info['format']} ({info['meta'].get('schema_version', 'legacy')})")
        print(f"Passages  : {info['passages']}")
        print(f"Rules     : {info['rules']}")
        print(f"Size      : {info['size_mb']} MB")
        if info["sample_sources"]:
            print(f"Sources   : {', '.join(info['sample_sources'][:10])}")
    return 0


def cmd_audit(args) -> int:
    eng = VividEngine(arm=args.arm, intra_threads=args.threads, model_dir=args.model_dir)
    with Dgram.open(args.cartridge, read_only=True) as kb:
        rep = kb.audit(eng, sim_threshold=args.sim, conflict_threshold=args.conflict_thr, max_pairs=args.max_pairs)
    if args.json:
        _print_json(rep)
    else:
        print(f"Audit of {args.cartridge} ({rep['passages']} passages, {rep['checked_pairs']} pairs checked in {rep['elapsed_ms']} ms)")
        print(f"  True conflicts : {len(rep['conflicts'])}")
        print(f"  Supersessions  : {len(rep['supersessions'])}")
        print(f"  Duplicates     : {len(rep['duplicates'])}")
        for c in rep["conflicts"]:
            print(f"  [CONFLICT c={c['contradiction_score']}] #{c['id_a']} ({c['source_a']}) vs #{c['id_b']} ({c['source_b']})")
            print(f"    A: {c['text_a'][:110]}")
            print(f"    B: {c['text_b'][:110]}")
        for s in rep["supersessions"]:
            print(f"  [SUPERSEDED {s['reason']}] winner=#{s['winner_id']} | #{s['id_a']} vs #{s['id_b']}")
    return 0


def cmd_diff(args) -> int:
    with Dgram.open(args.base, read_only=True) as kb:
        d = kb.diff(args.target)
    if args.json:
        _print_json(d)
    else:
        print(f"Diff: {d['base']} -> {d['target']}")
        print(f"  Unchanged passages : {d['unchanged_passages']}")
        print(f"  Added passages     : {len(d['added_passages'])}")
        print(f"  Removed passages   : {len(d['removed_passages'])}")
        for t in d["added_passages"][:10]:
            print(f"    + {t[:110]}")
        for t in d["removed_passages"][:10]:
            print(f"    - {t[:110]}")
    return 0


def cmd_serve(args) -> int:
    from .server import run_server
    run_server(args.target, host=args.host, port=args.port, arm=args.arm, threads=args.threads, model_dir=args.model_dir)
    return 0


def cmd_mcp(args) -> int:
    from .mcp_server import run_mcp_stdio
    run_mcp_stdio(args.cartridge, arm=args.arm, threads=args.threads, model_dir=args.model_dir)
    return 0


def cmd_doctor(args) -> int:
    info = {"version": __version__, "default_cache": str(default_cache_root())}
    try:
        ret = resolve_retriever_models(model_dir=args.model_dir)
        info["retriever"] = {k: str(v) for k, v in ret.items()}
        nli_fast = resolve_nli_model("vivid_fast", model_dir=args.model_dir)
        info["vivid_fast"] = str(nli_fast)
        info["status"] = "ok"
    except Exception as e:
        info["status"] = f"error: {e}"
    _print_json(info)
    return 0 if info["status"] == "ok" else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dgram", description="Dynagram Vivid — Local .dgram Knowledge Cartridge CLI")
    p.add_argument("--version", action="version", version=f"dynagram-vivid {__version__}")
    p.add_argument("--model-dir", default=None, help="Optional custom ONNX model cache directory")
    p.add_argument("--threads", type=int, default=4, help="CPU ONNX intra-op threads (default: 4)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Build a .dgram cartridge from files/folders")
    pb.add_argument("inputs", nargs="+", help="Input files or directories (.md, .txt, .csv, .json, .html, .ini, .env, .yaml, .pdf)")
    pb.add_argument("-o", "--output", required=True, help="Output .dgram file path")
    pb.add_argument("--rules", default=None, help="Optional newline-delimited formal rules file")
    pb.add_argument("--name", default="", help="Optional cartridge display name")
    pb.add_argument("--append", action="store_true", help="Append to existing .dgram instead of overwriting")
    pb.add_argument("--no-preprocess", action="store_true", help="Disable messy-data ingestion normalizer")
    pb.add_argument("--json", action="store_true")
    pb.set_defaults(func=cmd_build)

    pa = sub.add_parser("ask", help="Verify a claim or ask a question against a .dgram cartridge")
    pa.add_argument("cartridge", help="Path to .dgram file")
    pa.add_argument("query", help="Claim or question")
    pa.add_argument("--arm", default="fast", choices=["fast", "flagship", "dual", "vivid_fast", "vivid_flagship", "vivid_dual"])
    pa.add_argument("--no-bridge", action="store_true", help="Disable 2-step entity-bridge retrieval")
    pa.add_argument("--json", action="store_true")
    pa.set_defaults(func=cmd_ask)

    ps = sub.add_parser("search", help="Fast hybrid retrieval without NLI")
    ps.add_argument("cartridge", help="Path to .dgram file")
    ps.add_argument("query", help="Search query")
    ps.add_argument("-k", "--top-k", type=int, default=5)
    ps.add_argument("--json", action="store_true")
    ps.set_defaults(func=cmd_search)

    pi = sub.add_parser("info", help="Inspect a .dgram cartridge")
    pi.add_argument("cartridge", help="Path to .dgram file")
    pi.add_argument("--json", action="store_true")
    pi.set_defaults(func=cmd_info)

    pau = sub.add_parser("audit", help="Audit a .dgram cartridge for internal conflicts, supersessions, and duplicates")
    pau.add_argument("cartridge", help="Path to .dgram file")
    pau.add_argument("--arm", default="fast", choices=["fast", "flagship", "dual", "vivid_fast", "vivid_flagship", "vivid_dual"])
    pau.add_argument("--sim", type=float, default=0.62, help="Dense similarity cutoff for candidate pairs")
    pau.add_argument("--conflict-thr", type=float, default=0.70, help="NLI contradiction threshold")
    pau.add_argument("--max-pairs", type=int, default=80)
    pau.add_argument("--json", action="store_true")
    pau.set_defaults(func=cmd_audit)

    pd = sub.add_parser("diff", help="Diff two .dgram cartridge versions")
    pd.add_argument("base", help="Base .dgram file")
    pd.add_argument("target", help="Newer .dgram file")
    pd.add_argument("--json", action="store_true")
    pd.set_defaults(func=cmd_diff)

    psv = sub.add_parser("serve", help="Run local REST API + Web UI for .dgram cartridges")
    psv.add_argument("target", help="Path to a .dgram file OR directory of .dgram files")
    psv.add_argument("--host", default="127.0.0.1")
    psv.add_argument("--port", type=int, default=8765)
    psv.add_argument("--arm", default="fast", choices=["fast", "flagship", "dual", "vivid_fast", "vivid_flagship", "vivid_dual"])
    psv.set_defaults(func=cmd_serve)

    pm = sub.add_parser("mcp", help="Run standard MCP server over stdio for a .dgram cartridge")
    pm.add_argument("cartridge", help="Path to .dgram file")
    pm.add_argument("--arm", default="fast", choices=["fast", "flagship", "dual", "vivid_fast", "vivid_flagship", "vivid_dual"])
    pm.set_defaults(func=cmd_mcp)

    pdr = sub.add_parser("doctor", help="Verify local ONNX models & runtime health")
    pdr.set_defaults(func=cmd_doctor)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
