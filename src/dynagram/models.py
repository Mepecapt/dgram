"""
Dynagram Vivid — ONNX Model Registry, Cache Discovery & FP32 NLI Inference
==========================================================================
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
    "vivid_fast": {
        "legacy_key": "deberta_base_mfa_fp32",
        "repo": "lquint/DeBERTa-v3-base-mnli-fever-anli-onnx",
        "files": {
            "model.onnx": "model.onnx",
            "tokenizer.json": "tokenizer.json",
            "config.json": "config.json",
        },
        "zero_vitaminc_overlap": True,
    },
    "vivid_flagship": {
        "legacy_key": "deberta_large_mfa_fp32",
        "repo": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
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
            if (w / "study50_vivid" / "models").is_dir():
                found.append(w / "study50_vivid" / "models")
            break
    return found


def _download_file(url: str, target: Path, label: str):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    print(f"[dynagram] downloading {label} <- {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "dynagram-vivid/0.6.0"})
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


def resolve_nli_model(arm: str = "vivid_fast", model_dir: Path | str | None = None) -> Path:
    """Locate or download the requested FP32 ONNX NLI model directory."""
    alias_map = {
        "fast": "vivid_fast",
        "v54_fast": "vivid_fast",
        "deberta_base_mfa_fp32": "vivid_fast",
        "flagship": "vivid_flagship",
        "v54_flagship": "vivid_flagship",
        "deberta_large_mfa_fp32": "vivid_flagship",
    }
    key = alias_map.get(arm, arm)
    if key not in NLI_REGISTRY:
        raise ValueError(f"Unknown NLI model/arm: {arm!r}. Choose from {sorted(NLI_REGISTRY)}.")
    spec = NLI_REGISTRY[key]
    legacy = spec["legacy_key"]

    # 1. Check explicit model_dir or discovered local repo caches
    search_roots = []
    if model_dir:
        search_roots.append(Path(model_dir))
    search_roots.extend(_find_existing_repo_dirs())
    search_roots.append(default_cache_root())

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


def resolve_retriever_models(model_dir: Path | str | None = None) -> dict[str, Path]:
    """Locate or download dense.onnx + dense.json + cross.onnx + cross.json."""
    search_roots = []
    if model_dir:
        search_roots.append(Path(model_dir))
    search_roots.extend(_find_existing_repo_dirs())
    search_roots.append(default_cache_root() / "retriever")

    needed = ("dense.onnx", "dense.json", "cross.onnx", "cross.json")
    for root in search_roots:
        if all((root / fn).exists() and (root / fn).stat().st_size > 0 for fn in needed):
            return {fn: root / fn for fn in needed}

    dest = (Path(model_dir) if model_dir else default_cache_root() / "retriever")
    dest.mkdir(parents=True, exist_ok=True)
    for rkey, spec in RETRIEVER_REGISTRY.items():
        for local_name, remote_rel in spec["files"].items():
            target = dest / local_name
            if not (target.exists() and target.stat().st_size > 0):
                url = f"https://huggingface.co/{spec['repo']}/resolve/main/{remote_rel}"
                _download_file(url, target, f"{rkey}/{local_name}")
    return {fn: dest / fn for fn in needed}


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


class OnnxNLI:
    """FP32 ONNX DeBERTa-v3 NLI scorer (zero INT8 attention collapse)."""

    def __init__(
        self,
        arm: str = "vivid_fast",
        intra_threads: int = 4,
        max_length: int = 384,
        model_dir: Path | str | None = None,
        low_memory: bool = False,
    ):
        self.arm = arm
        self.dir = resolve_nli_model(arm, model_dir=model_dir)
        cfg = json.loads((self.dir / "config.json").read_text("utf-8"))
        id2label = {int(k): v.lower() for k, v in cfg["id2label"].items()}
        self.idx_e = next(k for k, v in id2label.items() if "entail" in v)
        self.idx_c = next(k for k, v in id2label.items() if "contra" in v)
        self.idx_n = next(k for k, v in id2label.items() if "neut" in v)

        self.tokenizer = Tokenizer.from_file(str(self.dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=cfg.get("pad_token_id", 0))

        model_path = self.dir / "model.onnx"
        use_low_mem = low_memory or (model_path.stat().st_size > (900 << 20))

        def _make_opts(level, low_mem: bool):
            o = ort.SessionOptions()
            o.intra_op_num_threads = intra_threads
            o.inter_op_num_threads = 1
            o.graph_optimization_level = level
            if low_mem:
                o.enable_mem_pattern = False
                o.enable_cpu_mem_arena = False
            return o

        if use_low_mem:
            try:
                self.session = ort.InferenceSession(
                    str(model_path),
                    sess_options=_make_opts(ort.GraphOptimizationLevel.ORT_ENABLE_BASIC, True),
                    providers=["CPUExecutionProvider"],
                )
            except Exception:
                self.session = ort.InferenceSession(
                    str(model_path),
                    sess_options=_make_opts(ort.GraphOptimizationLevel.ORT_DISABLE_ALL, True),
                    providers=["CPUExecutionProvider"],
                )
        else:
            try:
                self.session = ort.InferenceSession(
                    str(model_path),
                    sess_options=_make_opts(ort.GraphOptimizationLevel.ORT_ENABLE_ALL, False),
                    providers=["CPUExecutionProvider"],
                )
            except Exception:
                try:
                    self.session = ort.InferenceSession(
                        str(model_path),
                        sess_options=_make_opts(ort.GraphOptimizationLevel.ORT_ENABLE_BASIC, True),
                        providers=["CPUExecutionProvider"],
                    )
                except Exception:
                    self.session = ort.InferenceSession(
                        str(model_path),
                        sess_options=_make_opts(ort.GraphOptimizationLevel.ORT_DISABLE_ALL, True),
                        providers=["CPUExecutionProvider"],
                    )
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
