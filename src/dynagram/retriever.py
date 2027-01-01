"""
Dynagram — Zero-Context-Rot Hybrid Retrieval Funnel
=========================================================
BM25 + dense.onnx (all-MiniLM-L6-v2) + RRF + cross.onnx (ms-marco-MiniLM-L-6-v2).
Position-invariant retrieval ensuring O(1) bounded evidence reaches NLI whether
a cartridge has 2 or 100,000+ passages.
"""
from collections import Counter
from pathlib import Path
import math
import re

import numpy as np
import onnxruntime as ort

from .models import Tokenizer, resolve_retriever_models, RETRIEVER_PROFILES

TOK_RE = re.compile(r"[a-z0-9\u0980-\u09FF]+(?:[.'-][a-z0-9\u0980-\u09FF]+)*")


def clean_line(s: str) -> str:
    s = s.strip()
    if s.startswith("[") and "] " in s:
        title, body = s[1:].split("] ", 1)
        return f"{title}: {body}"
    return s


def bm25_scores(claim: str, lines: list[str]) -> list[float]:
    n = len(lines)
    if n == 0:
        return []
    docs = [Counter(TOK_RE.findall(x.casefold())) for x in lines]
    df = Counter(w for d in docs for w in d)
    idf = {w: math.log(1.0 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
    lens = [sum(d.values()) for d in docs]
    avg = (sum(lens) / n) or 1.0
    q = set(TOK_RE.findall(claim.casefold()))
    out = []
    for d, dl in zip(docs, lens):
        k = 1.5 * (0.25 + 0.75 * dl / avg)
        out.append(sum(idf[w] * d[w] * 2.5 / (d[w] + k) for w in q if w in d))
    return out


class HybridAntiRotRetriever:
    def __init__(
        self,
        intra_threads: int = 4,
        model_dir: Path | str | None = None,
        low_memory: bool = True,
        lazy_cross: bool = True,
        profile: str = "en",
    ):
        self.profile = profile.lower() if profile else "en"
        self._model_dir = model_dir
        self._paths = resolve_retriever_models(model_dir=model_dir, profile=self.profile, include_cross=not lazy_cross)
        self._intra_threads = intra_threads
        self._low_memory = low_memory

        reg_dense = RETRIEVER_PROFILES[self.profile]["dense"]
        self.query_prefix = reg_dense.get("query_prefix", "")
        self.passage_prefix = reg_dense.get("passage_prefix", "")

        self.dense_tok = Tokenizer.from_file(str(self._paths["dense.json"]))
        self.dense_tok.enable_truncation(max_length=256)
        self.dense_tok.enable_padding(pad_id=self.dense_tok.token_to_id("<pad>") or self.dense_tok.token_to_id("[PAD]") or 0)
        self.dense_sess = ort.InferenceSession(
            str(self._paths["dense.onnx"]),
            sess_options=self._make_opts(),
            providers=["CPUExecutionProvider"],
        )
        self._dense_in = {i.name for i in self.dense_sess.get_inputs()}

        self.cross_tok = None
        self.cross_sess = None
        self._cross_in = set()
        if not lazy_cross:
            self._ensure_cross()

    def _make_opts(self) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self._intra_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if self._low_memory:
            opts.enable_mem_pattern = False
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_reuse = True
            opts.add_session_config_entry("session.use_env_allocators", "1")
            opts.add_session_config_entry("session.set_denormal_as_zero", "1")
        return opts

    def _ensure_cross(self):
        if self.cross_sess is not None:
            return
        if "cross.onnx" not in self._paths:
            self._paths.update(resolve_retriever_models(model_dir=self._model_dir, profile=self.profile, include_cross=True))
        self.cross_tok = Tokenizer.from_file(str(self._paths["cross.json"]))
        self.cross_tok.enable_truncation(max_length=256)
        self.cross_tok.enable_padding(pad_id=self.cross_tok.token_to_id("<pad>") or self.cross_tok.token_to_id("[PAD]") or 0)
        self.cross_sess = ort.InferenceSession(
            str(self._paths["cross.onnx"]),
            sess_options=self._make_opts(),
            providers=["CPUExecutionProvider"],
        )
        self._cross_in = {i.name for i in self.cross_sess.get_inputs()}

    def encode_dense(self, texts: list[str], batch_size: int = 32, is_query: bool = False) -> np.ndarray:
        prefix = self.query_prefix if is_query else self.passage_prefix
        if prefix:
            texts = [prefix + t if not t.startswith(prefix) else t for t in texts]
        vecs = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encs = self.dense_tok.encode_batch(batch)
            ids = np.array([e.ids for e in encs], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._dense_in:
                feed["token_type_ids"] = np.array([e.type_ids for e in encs], dtype=np.int64)
            out = self.dense_sess.run(None, feed)[0]
            m = mask[..., None].astype(np.float32)
            emb = (out * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
            norms = np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9, None)
            vecs.append(emb / norms)
        return np.vstack(vecs) if vecs else np.zeros((0, 384), dtype=np.float32)

    def score_cross(self, claim: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        self._ensure_cross()
        encs = self.cross_tok.encode_batch([(claim, t) for t in texts])
        feed = {
            "input_ids": np.array([e.ids for e in encs], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encs], dtype=np.int64),
        }
        if "token_type_ids" in self._cross_in:
            feed["token_type_ids"] = np.array([e.type_ids for e in encs], dtype=np.int64)
        return [float(x) for x in self.cross_sess.run(None, feed)[0].reshape(-1)]

    def retrieve(
        self,
        claim: str,
        lines: list[str],
        *,
        k_recall: int = 16,
        k_nli: int = 5,
        rr_floor_short: float = -7.5,
        rr_floor_multi: float = -4.0,
        rr_floor_long: float = -4.2,
        rr_band_long: float = 9.5,
        doc_embs: np.ndarray | None = None,
    ):
        n = len(lines)
        if n == 0:
            return [], {}, {"stage": "empty"}
        cleaned = [clean_line(x) for x in lines]

        if n <= 8:
            c_scores = self.score_cross(claim, cleaned)
            score_map = {i: c_scores[i] for i in range(n)}
            floor = rr_floor_short if n <= 2 else rr_floor_multi
            kept = [i for i in range(n) if c_scores[i] >= floor]
            if len(kept) > k_nli:
                kept = sorted(sorted(kept, key=lambda i: -c_scores[i])[:k_nli])
            return kept, score_map, {"stage": "direct_cross", "candidates": n}

        b_scores = bm25_scores(claim, cleaned)
        q_emb = self.encode_dense([claim], is_query=True)[0]
        if doc_embs is None:
            if n <= 36:
                d_scores = (self.encode_dense(cleaned, is_query=False) @ q_emb).tolist()
            else:
                top_b = sorted(range(n), key=lambda i: -b_scores[i])[:32]
                dense_pool = sorted(set(top_b))
                sub_d = (self.encode_dense([cleaned[i] for i in dense_pool], is_query=False) @ q_emb).tolist()
                d_scores = [-1.0] * n
                for idx, val in zip(dense_pool, sub_d):
                    d_scores[idx] = val
        else:
            d_scores = (doc_embs @ q_emb).tolist()

        b_rank = {i: r for r, i in enumerate(sorted(range(n), key=lambda i: -b_scores[i]), 1)}
        d_rank = {i: r for r, i in enumerate(sorted(range(n), key=lambda i: -d_scores[i]), 1)}
        rrf = {i: 1.0 / (40 + b_rank[i]) + 1.0 / (40 + d_rank[i]) for i in range(n)}
        cand_set = set(sorted(range(n), key=lambda i: -rrf[i])[:k_recall])
        cand_set.update(sorted(range(n), key=lambda i: -b_scores[i])[: min(8, n)])
        cand_set.update(sorted(range(n), key=lambda i: -d_scores[i])[: min(8, n)])
        cands = sorted(cand_set)

        c_vals = self.score_cross(claim, [cleaned[i] for i in cands])
        score_map = {i: s for i, s in zip(cands, c_vals)}
        best_rr = max(c_vals) if c_vals else -99.0
        adaptive_min = max(rr_floor_long, best_rr - rr_band_long)
        kept = [i for i in cands if score_map[i] >= adaptive_min]
        if len(kept) > k_nli:
            kept = sorted(sorted(kept, key=lambda i: -score_map[i])[:k_nli])

        return kept, score_map, {
            "stage": "hybrid_rrf_cross",
            "n_lines": n,
            "candidates": len(cands),
            "best_rr": round(best_rr, 2),
            "adaptive_min": round(adaptive_min, 2),
            "kept": len(kept),
        }
