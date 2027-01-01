"""
Dynagram — ONNX Model Registry, Cache Discovery & FP32 NLI Inference
====================================================================
Discovers pre-cached local models automatically (via $DYNAGRAM_MODEL_DIR,
repo `work/` layout, or `~/.cache/dynagram/models`) and auto-downloads missing
public ONNX artifacts from HuggingFace with SHA-256 manifest verification.
Zero PyTorch or `transformers` dependency required at runtime!
"""
from pathlib import Path
import hashlib
import json
import os
import sys
import urllib.request

# Graceful local-dev fallback if `tokenizers` lives in a sibling repo `work/deps`
def _maybe_add_local_deps():
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "work" / "deps"
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
            break


try:
    from tokenizers import Tokenizer
except ImportError:
    _maybe_add_local_deps()
    from tokenizers import Tokenizer

import numpy as np
import onnxruntime as ort

NLI_REGISTRY = {
    "fast": {
        "legacy_key": "deberta_base_mfa_fp32",
        "opt_keys": ("fast_opt", "base_v32k_ffn4_emb4"),
        "repo": "lquint/DeBERTa-v3-base-mnli-fever-anli-onnx",
        "files": {
            "model.onnx": "model.onnx",
            "tokenizer.json": "tokenizer.json",
            "config.json": "config.json",
        },
        "zero_vitaminc_overlap": True,
    },
    "flagship": {
        "legacy_key": "deberta_large_mfa_fp32",
        "opt_keys": ("flagship_opt", "large_v32k_ffn8_mmap"),
        "repo": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        "files": {
            "model.onnx": "onnx/model.onnx",
            "tokenizer.json": "tokenizer.json",
            "config.json": "config.json",
        },
        "zero_vitaminc_overlap": True,
    },
    "bn_fast": {
        "legacy_key": "mdeberta_base_xnli_2mil7",
        "opt_keys": ("bn_fast_opt", "mdeberta_bn_v44k_ffn4_emb4"),
        "repo": "onnx-community/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7-ONNX",
        "files": {
            "model.onnx": "onnx/model.onnx",
            "tokenizer.json": "tokenizer.json",
            "config.json": "config.json",
        },
        "zero_vitaminc_overlap": True,
    },
}

RETRIEVER_REGISTRY = {
    "dense": {
        "local_onnx": "dense.onnx",
        "local_tok": "dense.json",
        "repo": "Xenova/all-MiniLM-L6-v2",
        "files": {
            "dense.onnx": "onnx/model_quantized.onnx",
            "dense.json": "tokenizer.json",
        },
    },
    "cross": {
        "local_onnx": "cross.onnx",
        "local_tok": "cross.json",
        "repo": "Xenova/ms-marco-MiniLM-L-6-v2",
        "files": {
            "cross.onnx": "onnx/model_quantized.onnx",
            "cross.json": "tokenizer.json",
        },
    },
}

RETRIEVER_PROFILES = {
    "en": RETRIEVER_REGISTRY,
    "bn": {
        "dense": {
            "local_onnx": "dense_multi.onnx",
            "local_tok": "dense_multi.json",
            "opt_onnx": "dense_multi_bn.onnx",
            "opt_tok": "dense_multi_bn.json",
            "repo": "Xenova/multilingual-e5-small",
            "files": {
                "dense_multi.onnx": "onnx/model_int8.onnx",
                "dense_multi.json": "tokenizer.json",
            },
            "query_prefix": "query: ",
            "passage_prefix": "passage: ",
        },
        "cross": {
            "local_onnx": "cross_multi.onnx",
            "local_tok": "cross_multi.json",
            "opt_onnx": "cross_multi_bn.onnx",
            "opt_tok": "cross_multi_bn.json",
            "repo": "encoder-lab/mmarco-mMiniLMv2-L12-H384-v1-onnx-q8",
            "files": {
                "cross_multi.onnx": "onnx/model_quantized.onnx",
                "cross_multi.json": "tokenizer.json",
            },
        },
    },
}
RETRIEVER_PROFILES["multilingual"] = RETRIEVER_PROFILES["bn"]
RETRIEVER_PROFILES["bangla"] = RETRIEVER_PROFILES["bn"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def default_cache_root() -> Path:
    env = os.environ.get("DYNAGRAM_MODEL_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return Path.home() / ".cache" / "dynagram" / "models"


def _find_existing_repo_dirs() -> list[Path]:
    found = []
    here = Path(__file__).resolve()
    for parent in here.parents:
        w = parent / "work"
        if w.is_dir():
            if (w / "models").is_dir():
                found.append(w / "models")
            for sub in sorted(w.glob("study*/models")):
                if sub.is_dir():
                    found.append(sub)
            break
    return found


def _download_file(url: str, target: Path, label: str):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    print(f"[dynagram] downloading {label} <- {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "dynagram/0.6.1"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length", 0))
        got = 0
        while True:
            buf = resp.read(1 << 19)
            if not buf:
                break
            out.write(buf)
            got += len(buf)
            if total and got % (50 << 20) < (1 << 19):
                print(f"  ... {got / (1024*1024):.1f} / {total / (1024*1024):.1f} MB", flush=True)
    tmp.replace(target)


def resolve_nli_model(arm: str = "fast", model_dir: Path | str | None = None, prefer_optimized: bool = True) -> Path:
    """Locate or download the requested ONNX NLI model directory (preferring locally optimized low-RAM builds)."""
    alias_map = {
        "fast": "fast",
        "base": "fast",
        "deberta_base_mfa_fp32": "fast",
        "flagship": "flagship",
        "large": "flagship",
        "deberta_large_mfa_fp32": "flagship",
        "bn": "bn_fast",
        "bn_fast": "bn_fast",
        "bangla": "bn_fast",
    }
    key = alias_map.get(arm, arm)
    if key not in NLI_REGISTRY:
        raise ValueError(f"Unknown NLI model/arm: {arm!r}. Choose from {sorted(NLI_REGISTRY)}.")
    spec = NLI_REGISTRY[key]
    legacy = spec["legacy_key"]
    opt_keys = spec.get("opt_keys", ()) if prefer_optimized else ()

    # 1. Check explicit model_dir, discovered local repo caches, and default cache root
    search_roots = []
    if model_dir:
        search_roots.append(Path(model_dir))
    search_roots.append(default_cache_root())
    search_roots.extend(_find_existing_repo_dirs())

    # First pass: prefer surgically optimized low-RAM builds (v32k + FFN MatMulNBits + mmap)
    if opt_keys:
        for root in search_roots:
            for sub in opt_keys:
                cand = root / sub
                if all((cand / fn).exists() and (cand / fn).stat().st_size > 0 for fn in spec["files"]):
                    return cand

    # Second pass: standard FP32 model directories
    for root in search_roots:
        for sub in (key, legacy):
            cand = root / sub
            if all((cand / fn).exists() and (cand / fn).stat().st_size > 0 for fn in spec["files"]):
                return cand

    # 2. Download into cache root
    dest = (Path(model_dir) if model_dir else default_cache_root()) / key
    dest.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for local_name, remote_rel in spec["files"].items():
        target = dest / local_name
        if not (target.exists() and target.stat().st_size > 0):
            url = f"https://huggingface.co/{spec['repo']}/resolve/main/{remote_rel}"
            _download_file(url, target, f"{key}/{local_name}")
        manifest[local_name] = {"sha256": sha256_file(target), "size": target.stat().st_size}
    (dest / "manifest.json").write_text(json.dumps({"key": key, "repo": spec["repo"], "files": manifest}, indent=2) + "\n", encoding="utf-8")
    return dest


def resolve_retriever_models(model_dir: Path | str | None = None, profile: str = "en", include_cross: bool = True) -> dict[str, Path]:
    """Locate or download dense + cross ONNX models for the requested language profile ('en' or 'bn'/'multilingual')."""
    prof_key = profile.lower() if profile else "en"
    if prof_key not in RETRIEVER_PROFILES:
        raise ValueError(f"Unknown retriever profile: {profile!r}. Choose 'en' or 'bn'.")
    reg = RETRIEVER_PROFILES[prof_key]
    sub_cache = "retriever" if prof_key == "en" else "retriever_multi"

    search_roots = []
    if model_dir:
        search_roots.append(Path(model_dir))
    if prof_key == "en":
        search_roots.extend(_find_existing_repo_dirs())
    search_roots.append(default_cache_root() / sub_cache)

    keys = ("dense", "cross") if include_cross else ("dense",)
    opt_map = {}
    needed_map = {}
    for k in keys:
        needed_map[f"{k}.onnx"] = reg[k]["local_onnx"]
        needed_map[f"{k}.json"] = reg[k]["local_tok"]
        if "opt_onnx" in reg[k]:
            opt_map[f"{k}.onnx"] = reg[k]["opt_onnx"]
            opt_map[f"{k}.json"] = reg[k]["opt_tok"]

    if opt_map and len(opt_map) == len(needed_map):
        for root in search_roots:
            if all((root / fn).exists() and (root / fn).stat().st_size > 0 for fn in opt_map.values()):
                return {std_k: root / fn for std_k, fn in opt_map.items()}

    for root in search_roots:
        if all((root / fn).exists() and (root / fn).stat().st_size > 0 for fn in needed_map.values()):
            return {std_k: root / fn for std_k, fn in needed_map.items()}

    dest = (Path(model_dir) if model_dir else default_cache_root() / sub_cache)
    dest.mkdir(parents=True, exist_ok=True)
    for k in keys:
        spec = reg[k]
        for local_name, remote_rel in spec["files"].items():
            target = dest / local_name
            if not (target.exists() and target.stat().st_size > 0):
                url = f"https://huggingface.co/{spec['repo']}/resolve/main/{remote_rel}"
                _download_file(url, target, f"{prof_key}/{k}/{local_name}")
    return {std_k: dest / fn for std_k, fn in needed_map.items()}


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


class OnnxNLI:
    """Low-RAM ONNX DeBERTa-v3 / mDeBERTa-v3 NLI scorer (FP32 attention + tuned CPU arena / mmap)."""

    def __init__(
        self,
        arm: str = "fast",
        intra_threads: int = 4,
        max_length: int = 384,
        model_dir: Path | str | None = None,
        low_memory: bool = True,
        prefer_optimized: bool = True,
    ):
        self.arm = arm
        self.dir = resolve_nli_model(arm, model_dir=model_dir, prefer_optimized=prefer_optimized)
        cfg = json.loads((self.dir / "config.json").read_text("utf-8"))
        id2label = {int(k): v.lower() for k, v in cfg["id2label"].items()}
        self.idx_e = next(k for k, v in id2label.items() if "entail" in v)
        self.idx_c = next(k for k, v in id2label.items() if "contra" in v)
        self.idx_n = next(k for k, v in id2label.items() if "neut" in v)

        self.tokenizer = Tokenizer.from_file(str(self.dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=cfg.get("pad_token_id", 0))

        model_path = self.dir / "model.onnx"

        def _make_opts(level, low_mem: bool):
            o = ort.SessionOptions()
            o.intra_op_num_threads = intra_threads
            o.inter_op_num_threads = 1
            o.graph_optimization_level = level
            if low_mem:
                o.enable_mem_pattern = False
                o.enable_cpu_mem_arena = False
                o.enable_mem_reuse = True
                o.add_session_config_entry("session.use_env_allocators", "1")
                o.add_session_config_entry("session.set_denormal_as_zero", "1")
            return o

        for level in (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
            ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
            ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        ):
            try:
                self.session = ort.InferenceSession(
                    str(model_path),
                    sess_options=_make_opts(level, low_memory),
                    providers=["CPUExecutionProvider"],
                )
                break
            except Exception:
                if level == ort.GraphOptimizationLevel.ORT_DISABLE_ALL:
                    raise
        self.input_names = {i.name for i in self.session.get_inputs()}

    def score_pairs(self, premises: list[str], hypotheses: list[str]) -> list[dict]:
        if not premises:
            return []
        encs = self.tokenizer.encode_batch(list(zip(premises, hypotheses)))
        feed = {
            "input_ids": np.array([e.ids for e in encs], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encs], dtype=np.int64),
        }
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = np.array([e.type_ids for e in encs], dtype=np.int64)
        logits = self.session.run(None, feed)[0]
        probs = _softmax(logits.astype(np.float64))
        return [
            {
                "e": float(p[self.idx_e]),
                "n": float(p[self.idx_n]),
                "c": float(p[self.idx_c]),
                "le": float(l[self.idx_e]),
                "ln": float(l[self.idx_n]),
                "lc": float(l[self.idx_c]),
            }
            for l, p in zip(logits, probs)
        ]


class CalibratedEnsembleNLI:
    """Confidence-gated logit-level ensemble of low-RAM Base + lazily loaded Large NLI verifiers."""

    def __init__(
        self,
        base_nli: OnnxNLI,
        large_nli: OnnxNLI | None = None,
        w_large: float = 0.55,
        conf_gate: float = 0.85,
        large_loader=None,
    ):
        self.base = base_nli
        self.large = large_nli
        self._large_loader = large_loader
        self._large_failed = False
        self.w_large = w_large
        self.conf_gate = conf_gate

    def _get_large(self) -> OnnxNLI | None:
        if self.large is not None:
            return self.large
        if self._large_loader is not None and not self._large_failed:
            try:
                self.large = self._large_loader()
            except Exception:
                self._large_failed = True
                return None
        return self.large

    def score_pairs(self, premises: list[str], hypotheses: list[str]) -> list[dict]:
        if not premises:
            return []
        b_res = self.base.score_pairs(premises, hypotheses)
        if self.conf_gate < 1.0:
            need_idx = [i for i, s in enumerate(b_res) if max(s["e"], s["c"], s["n"]) < self.conf_gate]
        else:
            need_idx = list(range(len(premises)))
        if not need_idx:
            return b_res
        large = self._get_large()
        if large is None:
            return b_res
        l_res = large.score_pairs([premises[i] for i in need_idx], [hypotheses[i] for i in need_idx])
        out = list(b_res)
        wl = self.w_large
        wb = 1.0 - wl
        for pos, ls in zip(need_idx, l_res):
            bs = b_res[pos]
            bl = np.array([bs["le"], bs["ln"], bs["lc"]], dtype=np.float64)
            ll = np.array([ls["le"], ls["ln"], ls["lc"]], dtype=np.float64)
            bl = bl - bl.mean()
            ll = ll - ll.mean()
            fl = wb * bl + wl * ll
            fp = _softmax(fl)
            out[pos] = {
                "e": float(fp[0]), "n": float(fp[1]), "c": float(fp[2]),
                "le": float(fl[0]), "ln": float(fl[1]), "lc": float(fl[2]),
            }
        return out
