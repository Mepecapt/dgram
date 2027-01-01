"""
Dynagram — `dgram` / `dynagram` Command-Line Interface
======================================================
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
from .engine import DynagramEngine
from .models import resolve_nli_model, resolve_retriever_models, default_cache_root, NLI_REGISTRY
from .optimizer import optimize_nli_model, optimize_retriever_model
from .retriever import HybridAntiRotRetriever


def _print_json(obj):
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def cmd_build(args) -> int:
    out_p = ensure_dgram_path(args.output)
    ret = HybridAntiRotRetriever(
        intra_threads=args.threads,
        model_dir=args.model_dir,
        profile="bn" if args.lang == "bn" else "en",
    )
    rules = []
    if args.rules:
        rules = [ln.strip() for ln in Path(args.rules).read_text("utf-8").splitlines() if ln.strip()]
    cart = Dgram.build(
        args.inputs,
        out_p,
        retriever=ret,
        rules=rules,
        name=args.name or out_p.stem,
        lang=args.lang,
        preprocess=not args.no_preprocess,
        overwrite=not args.append,
        pack_clusters=args.pack,
    )
    info = cart.info()
    cart.close()
    if args.json:
        _print_json(info)
    else:
        print(f"Built {info['path']} ({info['passages']} passages, {info['rules']} rules, {info['size_mb']} MB)")
    return 0


def cmd_ask(args) -> int:
    eng = DynagramEngine(arm=args.arm, intra_threads=args.threads, model_dir=args.model_dir)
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
    with Dgram.open(args.cartridge, read_only=True) as kb:
        prof = args.lang if args.lang else ("bn" if kb.lang == "bn" else "en")
        ret = HybridAntiRotRetriever(intra_threads=args.threads, model_dir=args.model_dir, profile=prof)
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
    eng = DynagramEngine(arm=args.arm, intra_threads=args.threads, model_dir=args.model_dir)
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


def cmd_pack(args) -> int:
    with Dgram(args.cartridge, read_only=False) as kb:
        stats = kb.build_clusters(n_clusters=args.clusters)
    if args.json:
        _print_json(stats)
    else:
        print(f"Packed {args.cartridge} into {stats['clusters']} IVF vector_clusters ({stats['passages']} passages, {stats['centroid_ram_kb']} KB centroid RAM, {stats['elapsed_ms']} ms)")
    return 0


def cmd_optimize(args) -> int:
    targets = ["fast", "flagship"] if args.arm == "all" else [args.arm]
    out_root = Path(args.model_dir) if args.model_dir else default_cache_root()
    reports = []
    for arm in targets:
        src = resolve_nli_model(arm, model_dir=args.model_dir, prefer_optimized=False)
        dst_name = NLI_REGISTRY[arm]["opt_keys"][0]
        dst = out_root / dst_name
        ffn_bits = args.ffn_bits if args.ffn_bits else (4 if arm in ("fast", "bn_fast") else 8)
        emb_bits = args.emb_bits if args.emb_bits else (4 if arm in ("fast", "bn_fast") else 32)
        vocab = args.vocab if args.vocab else (44032 if args.lang == "bn" else 32768)
        rep = optimize_nli_model(src, dst, target_vocab=vocab, lang=args.lang, ffn_bits=ffn_bits, emb_bits=emb_bits)
        reports.append(rep)
        if not args.json:
            print(f"Optimized {arm} -> {rep['output']} ({rep['disk_mb']} MB disk, vocab={rep['vocab_size']}, FFN={rep['ffn_bits']}-bit, Attn FP32={rep['attn_nodes_fp32']} nodes)")
    if args.lang == "bn":
        ret_dir = out_root / "retriever_multi"
        resolve_retriever_models(model_dir=args.model_dir, profile="bn", include_cross=True)
        for prefix in ("dense_multi", "cross_multi"):
            so, st = ret_dir / f"{prefix}.onnx", ret_dir / f"{prefix}.json"
            do, dt = ret_dir / f"{prefix}_bn.onnx", ret_dir / f"{prefix}_bn.json"
            if so.exists() and st.exists():
                rrep = optimize_retriever_model(so, st, do, dt, target_vocab=args.vocab or 44032, lang="bn")
                reports.append({"retriever": prefix, **rrep})
                if not args.json:
                    print(f"Optimized retriever {prefix} -> {do.name} ({rrep['src_mb']} MB -> {rrep['dst_mb']} MB, vocab={rrep['vocab_size']})")
    if args.json:
        _print_json(reports)
    return 0


def cmd_doctor(args) -> int:
    info = {"version": __version__, "default_cache": str(default_cache_root())}
    try:
        ret = resolve_retriever_models(model_dir=args.model_dir)
        info["retriever"] = {k: str(v) for k, v in ret.items()}
        nli_fast = resolve_nli_model("fast", model_dir=args.model_dir)
        info["nli_fast"] = str(nli_fast)
        info["status"] = "ok"
    except Exception as e:
        info["status"] = f"error: {e}"
    _print_json(info)
    return 0 if info["status"] == "ok" else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dgram", description="Dynagram — Local .dgram Knowledge Cartridge CLI")
    p.add_argument("--version", action="version", version=f"dynagram {__version__}")
    p.add_argument("--model-dir", default=None, help="Optional custom ONNX model cache directory")
    p.add_argument("--threads", type=int, default=4, help="CPU ONNX intra-op threads (default: 4)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Build a .dgram cartridge from files/folders")
    pb.add_argument("inputs", nargs="+", help="Input files or directories (.md, .txt, .csv, .json, .html, .ini, .env, .yaml, .pdf)")
    pb.add_argument("-o", "--output", required=True, help="Output .dgram file path")
    pb.add_argument("--rules", default=None, help="Optional newline-delimited formal rules file")
    pb.add_argument("--name", default="", help="Optional cartridge display name")
    pb.add_argument("--lang", default="en", choices=["en", "bn"], help="Cartridge language & retriever profile (en/bn)")
    pb.add_argument("--pack", action="store_true", help="Compile .dgram v2 IVF vector_clusters immediately")
    pb.add_argument("--append", action="store_true", help="Append to existing .dgram instead of overwriting")
    pb.add_argument("--no-preprocess", action="store_true", help="Disable messy-data ingestion normalizer")
    pb.add_argument("--json", action="store_true")
    pb.set_defaults(func=cmd_build)

    pa = sub.add_parser("ask", help="Verify a claim or ask a question against a .dgram cartridge")
    pa.add_argument("cartridge", help="Path to .dgram file")
    pa.add_argument("query", help="Claim or question")
    pa.add_argument("--arm", default="fast", choices=["fast", "flagship", "dual", "bn_fast"])
    pa.add_argument("--no-bridge", action="store_true", help="Disable 2-step entity-bridge retrieval")
    pa.add_argument("--json", action="store_true")
    pa.set_defaults(func=cmd_ask)

    ps = sub.add_parser("search", help="Fast hybrid retrieval without NLI")
    ps.add_argument("cartridge", help="Path to .dgram file")
    ps.add_argument("query", help="Search query")
    ps.add_argument("-k", "--top-k", type=int, default=5)
    ps.add_argument("--lang", default=None, choices=["en", "bn"], help="Override retriever profile (auto-detected from cartridge)")
    ps.add_argument("--json", action="store_true")
    ps.set_defaults(func=cmd_search)

    pi = sub.add_parser("info", help="Inspect a .dgram cartridge")
    pi.add_argument("cartridge", help="Path to .dgram file")
    pi.add_argument("--json", action="store_true")
    pi.set_defaults(func=cmd_info)

    pau = sub.add_parser("audit", help="Audit a .dgram cartridge for internal conflicts, supersessions, and duplicates")
    pau.add_argument("cartridge", help="Path to .dgram file")
    pau.add_argument("--arm", default="fast", choices=["fast", "flagship", "dual", "bn_fast"])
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
    psv.add_argument("--arm", default="fast", choices=["fast", "flagship", "dual", "bn_fast"])
    psv.set_defaults(func=cmd_serve)

    pm = sub.add_parser("mcp", help="Run standard MCP server over stdio for a .dgram cartridge")
    pm.add_argument("cartridge", help="Path to .dgram file")
    pm.add_argument("--arm", default="fast", choices=["fast", "flagship", "dual", "bn_fast"])
    pm.set_defaults(func=cmd_mcp)

    pdr = sub.add_parser("doctor", help="Verify local ONNX models & runtime health")
    pdr.set_defaults(func=cmd_doctor)

    ppk = sub.add_parser("pack", help="Compile .dgram v2 IVF vector_clusters for low-RAM SSD streaming")
    ppk.add_argument("cartridge", help="Path to .dgram file")
    ppk.add_argument("--clusters", type=int, default=None, help="Number of k-means clusters (default: auto)")
    ppk.add_argument("--json", action="store_true")
    ppk.set_defaults(func=cmd_pack)

    pop = sub.add_parser("optimize", help="Build low-RAM vocab-pruned + FFN-quantized ONNX NLI models locally")
    pop.add_argument("--arm", default="fast", choices=["fast", "flagship", "bn_fast", "all"])
    pop.add_argument("--lang", default="en", choices=["en", "bn"])
    pop.add_argument("--vocab", type=int, default=0, help="Target vocabulary size (default: 32768 en / 44032 bn)")
    pop.add_argument("--ffn-bits", type=int, default=0, choices=[0, 4, 8])
    pop.add_argument("--emb-bits", type=int, default=0, choices=[0, 4, 32])
    pop.add_argument("--json", action="store_true")
    pop.set_defaults(func=cmd_optimize)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
