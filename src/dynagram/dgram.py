"""
Dynagram — Persistent Hot-Swappable `.dgram` Knowledge Cartridge Engine
==============================================================================
A single self-contained SQLite + FTS5 + float16 dense-vector `.dgram` file:
  - Holds 10 to 100,000+ source-attributed, optionally dated passages + formal rules
  - Hot-swaps in milliseconds with zero model retraining
  - Answers 4-way claims (`Yes` / `No` / `Both` / `Unknown`) + open Q&A (`Found` / `Conflict`)
  - Includes **2-Step Entity-Bridge Multi-Hop Retrieval** (pulls Hop 2 at 10K+ scale
    when Hop 1 introduces a rare bridge entity absent from the query!)
  - Includes **Cartridge Audit (`audit()`)** and **Version Diff (`diff()`)**
"""
from pathlib import Path
import re
import sqlite3
import time
import unicodedata

import numpy as np

from .retriever import HybridAntiRotRetriever, clean_line
from .guards import (
    INACTIVE_TAG_RE,
    STOP_CAP,
    strict_logic_verdict,
    extract_rich_timestamp,
    authority_tier,
)
from .ingest import preprocess_batch, load_path
from .query import route_query

DGRAM_EXT = ".dgram"
FTS_WORD_RE = re.compile(r"[A-Za-z0-9\u0980-\u09FF]{2,}")
FTS_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "into", "about", "after", "before",
    "over", "under", "between", "through", "during", "been", "being", "their",
    "there", "which", "who", "what", "when", "where", "how", "why", "its",
    # Common Bangla functional stopwords (keep content words & negation-carrying stems)
    "এবং", "কিন্তু", "অথবা", "করে", "করা", "হয়", "হয়েছে", "থেকে", "জন্য",
    "একটি", "এই", "সেই", "তার", "তাদের", "হবে", "ছিল", "আছে", "হলো",
    "দিয়ে", "নিয়ে", "সঙ্গে", "সাথে", "উপর", "মধ্যে", "দ্বারা", "বলে", "বলেন",
    "আর", "কী", "কি", "কোন", "কেন", "কবে", "কোথায়", "কত", "যে", "যা",
}
_BN_TO_ASC_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_ASC_TO_BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
RARE_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-zA-Z0-9-]{3,}|[A-Z0-9]{2,}_[A-Z0-9_]+|[A-Z]{1,4}-\d+[A-Za-z]?|#[0-9]{2,})\b")
BRIDGE_PHRASE_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9]*-[A-Za-z0-9]+|"
    r"[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){1,3}|"
    r"[A-Z]{2,}[0-9]+)\b"
)
COMMON_CAP_STOP = STOP_CAP | {
    "User", "Patient", "Company", "System", "Policy", "Report", "Study", "Trial",
    "Standard", "Maximum", "Minimum", "Currently", "Total", "Active", "Daily",
    "Monthly", "Annual", "Official", "General", "Section", "Article", "Please",
    "Confirm", "Verify", "Check", "True", "False", "Does", "What", "When", "Where",
    "Date", "TableRow", "Row", "Note", "Memo", "Update", "Warning", "Error",
}


def ensure_dgram_path(path: str | Path) -> Path:
    p = Path(path)
    if p.suffix.lower() not in (".dgram", ".dynagram", ".sqlite", ".db"):
        p = p.with_suffix(DGRAM_EXT)
    return p


def _extract_rare_entities(query: str) -> set[str]:
    out = set()
    for m in RARE_ENTITY_RE.finditer(query):
        tok = m.group(0)
        if tok not in COMMON_CAP_STOP and len(tok) >= 4:
            out.add(tok.casefold())
    return out


def _extract_bridge_terms(hop1_texts: list[str], claim: str) -> list[str]:
    """Extract distinctive bridge entities/codes present in Hop 1 but absent from the claim."""
    c_low = claim.casefold()
    found = []
    seen = set()
    for txt in hop1_texts:
        for m in BRIDGE_PHRASE_RE.finditer(txt):
            term = m.group(0).strip()
            tl = term.casefold()
            if term in COMMON_CAP_STOP or tl in seen or tl in c_low:
                continue
            # Skip phrases whose words are all common stopwords
            words = term.split()
            if all(w in COMMON_CAP_STOP for w in words):
                continue
            seen.add(tl)
            found.append(term)
    return found[:6]


class Dgram:
    """Persistent, hot-swappable, source-backed `.dgram` knowledge cartridge."""

    def __init__(self, path: str | Path, read_only: bool = False, lang: str = "en"):
        self.path = Path(path)
        self.read_only = read_only
        self.lang = lang
        if read_only:
            self.conn = sqlite3.connect(
                f"file:{self.path.resolve().as_posix()}?mode=ro",
                uri=True,
                check_same_thread=False,
            )
            try:
                row = self.conn.execute("SELECT value FROM meta WHERE key='lang'").fetchone()
                if row and row[0]:
                    self.lang = row[0]
            except sqlite3.OperationalError:
                pass
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
            self._init_schema()
        self._row_ids = None
        self._emb_mat = None
        self._cluster_ids = None
        self._centroids = None
        self._has_clusters = None
        self._has_unclustered = None
        self._rules_cached = None
        self._n_total_cached = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    @classmethod
    def open(cls, path: str | Path, read_only: bool = True) -> "Dgram":
        return cls(path, read_only=read_only)

    @classmethod
    def build(
        cls,
        sources: str | Path | list[str | Path | dict],
        out_path: str | Path,
        *,
        engine=None,
        retriever: HybridAntiRotRetriever | None = None,
        rules: list[str] | None = None,
        name: str = "",
        lang: str = "en",
        preprocess: bool = True,
        overwrite: bool = True,
        pack_clusters: bool = False,
    ) -> "Dgram":
        """Build a `.dgram` cartridge from files, directories, raw text lines, or passage dicts."""
        dest = ensure_dgram_path(out_path)
        if overwrite and dest.exists():
            dest.unlink()
        if retriever is None:
            if engine is not None:
                retriever = engine.retriever
            else:
                retriever = HybridAntiRotRetriever(profile="bn" if lang == "bn" else "en")
        if lang == "en" and (getattr(retriever, "profile", "en") == "bn" or getattr(engine, "arm", "") == "bn_fast"):
            lang = "bn"

        items = []
        src_list = sources if isinstance(sources, list) else [sources]
        for s in src_list:
            if isinstance(s, dict):
                items.append(s)
            elif isinstance(s, (str, Path)) and Path(s).exists():
                items.extend(load_path(s))
            elif isinstance(s, str):
                items.append({"text": s, "source": "inline"})

        cart = cls(dest, read_only=False, lang=lang)
        if name:
            cart.set_meta("name", name)
        if items:
            cart.add_passages(items, retriever, preprocess=preprocess)
        if rules:
            cart.add_rules(rules, source="rules")
        if pack_clusters:
            cart.build_clusters()
        return cart

    def _init_schema(self):
        cur = self.conn.cursor()
        fts_tok = "unicode61" if self.lang != "en" else "porter unicode61"
        cur.executescript(f"""
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=NORMAL;
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS passages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL DEFAULT '',
                text TEXT NOT NULL,
                embedding BLOB NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(
                title, text, content='passages', content_rowid='id',
                tokenize='{fts_tok}'
            );
            CREATE TRIGGER IF NOT EXISTS passages_ai AFTER INSERT ON passages BEGIN
                INSERT INTO passages_fts(rowid, title, text) VALUES (new.id, new.title, new.text);
            END;
            CREATE TRIGGER IF NOT EXISTS passages_ad AFTER DELETE ON passages BEGIN
                INSERT INTO passages_fts(passages_fts, rowid, title, text) VALUES('delete', old.id, old.title, old.text);
            END;
            CREATE TABLE IF NOT EXISTS rules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL DEFAULT '',
                statement TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS vector_clusters (
                cluster_id INTEGER PRIMARY KEY,
                centroid BLOB NOT NULL,
                count INTEGER NOT NULL,
                ids BLOB NOT NULL,
                vecs BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS unclustered_ids (
                passage_id INTEGER PRIMARY KEY
            );
        """)
        cur.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('format', 'dgram')")
        cur.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', 'dgram_v1')")
        cur.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('lang', ?)", (self.lang,))
        cur.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('created_at', ?)", (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),))
        self.conn.commit()

    def set_meta(self, key: str, value: str):
        self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))
        self.conn.commit()

    def info(self) -> dict:
        cur = self.conn.cursor()
        meta = dict(cur.execute("SELECT key, value FROM meta").fetchall())
        n_pass = cur.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
        n_rules = cur.execute("SELECT COUNT(*) FROM rules").fetchone()[0]
        sources = [r[0] for r in cur.execute("SELECT DISTINCT source FROM passages WHERE source != '' LIMIT 25").fetchall()]
        size_mb = round(self.path.stat().st_size / (1024 * 1024), 3) if self.path.exists() else 0.0
        return {
            "path": str(self.path),
            "format": ".dgram",
            "passages": n_pass,
            "rules": n_rules,
            "size_mb": size_mb,
            "sample_sources": sources,
            "meta": meta,
        }

    def add_rules(self, statements: list[str], source: str = ""):
        cur = self.conn.cursor()
        cur.executemany("INSERT INTO rules(source, statement) VALUES (?, ?)", [(source, s.strip()) for s in statements if s.strip()])
        self.conn.commit()
        self._rules_cached = None

    def add_passages(self, items: list[dict], retriever: HybridAntiRotRetriever, batch_size: int = 64, preprocess: bool = True) -> int:
        if not items:
            return 0
        work_items = preprocess_batch(items) if preprocess else items
        formatted, rows_meta = [], []
        for it in work_items:
            raw_text = it["text"].strip()
            if not raw_text:
                continue
            title = it.get("title", "").strip()
            ts = it.get("timestamp", "").strip()
            src = it.get("source", "").strip()
            if not title and not ts and raw_text.startswith("[") and "] " in raw_text:
                tag, body = raw_text[1:].split("] ", 1)
                if re.fullmatch(r"\d{4}-\d{2}-\d{2}", tag):
                    ts, raw_text = tag, body.strip()
                elif tag != "INACTIVE_COMMENT":
                    title, raw_text = tag, body.strip()
            formatted.append(f"{title}: {raw_text}" if title else raw_text)
            rows_meta.append((src, title, ts, raw_text))

        if not rows_meta:
            return 0
        embs = retriever.encode_dense(formatted, batch_size=batch_size, is_query=False).astype(np.float16)
        cur = self.conn.cursor()
        prev_max_id = cur.execute("SELECT COALESCE(MAX(id), 0) FROM passages").fetchone()[0]
        cur.executemany(
            "INSERT INTO passages(source, title, timestamp, text, embedding) VALUES (?, ?, ?, ?, ?)",
            [(src, title, ts, unicodedata.normalize("NFC", txt), embs[i].tobytes()) for i, (src, title, ts, txt) in enumerate(rows_meta)],
        )
        # If .dgram v2 clusters exist, track newly appended rows in unclustered_ids so live appends stay searchable
        has_vc = cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='vector_clusters'").fetchone()
        if has_vc and cur.execute("SELECT COUNT(*) FROM vector_clusters").fetchone()[0] > 0:
            cur.execute("INSERT OR IGNORE INTO unclustered_ids(passage_id) SELECT id FROM passages WHERE id > ?", (prev_max_id,))
        self.conn.commit()
        self._row_ids = None
        self._emb_mat = None
        self._has_unclustered = None
        self._n_total_cached = None
        return len(rows_meta)

    def _has_vector_clusters(self) -> bool:
        if self._has_clusters is not None:
            return self._has_clusters
        row = self.conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='vector_clusters'").fetchone()
        if not row:
            self._has_clusters = False
            return False
        cnt = self.conn.execute("SELECT COUNT(*) FROM vector_clusters").fetchone()[0]
        self._has_clusters = cnt > 0
        return self._has_clusters

    def build_clusters(self, n_clusters: int | None = None, iters: int = 12, seed: int = 42) -> dict:
        """Compile `.dgram v2` MoE-style IVF `vector_clusters` for constant-RAM SSD streaming."""
        t0 = time.perf_counter()
        rows = self.conn.execute("SELECT id, embedding FROM passages ORDER BY id").fetchall()
        n = len(rows)
        if n == 0:
            return {"clusters": 0, "passages": 0, "centroid_ram_kb": 0.0, "elapsed_ms": 0.0}

        ids = np.array([r[0] for r in rows], dtype=np.int64)
        vecs_f16 = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float16).reshape(n, -1)
        dim = vecs_f16.shape[1]
        vecs = vecs_f16.astype(np.float32)

        if n_clusters is None:
            n_clusters = max(8, min(2048, int(round(np.sqrt(n) * 2.0))))
        k = min(n_clusters, n)

        rng = np.random.default_rng(seed)
        # K-means++ / random spherical mini-batch cosine clustering (zero sklearn dependency)
        init_idx = rng.choice(n, size=k, replace=False)
        centroids = vecs[init_idx].copy()
        norms = np.linalg.norm(centroids, axis=1, keepdims=True)
        centroids /= np.maximum(norms, 1e-8)

        batch_sz = min(n, max(4096, k * 8))
        for _ in range(iters):
            if batch_sz < n:
                b_idx = rng.choice(n, size=batch_sz, replace=False)
                vb = vecs[b_idx]
            else:
                vb = vecs
            assign = np.argmax(vb @ centroids.T, axis=1)
            new_c = np.zeros_like(centroids)
            counts = np.bincount(assign, minlength=k)
            np.add.at(new_c, assign, vb)
            alive = counts > 0
            norms = np.linalg.norm(new_c[alive], axis=1, keepdims=True)
            centroids[alive] = new_c[alive] / np.maximum(norms, 1e-8)

        # Final assignment in chunks so peak RAM stays tiny even for large builds
        labels = np.empty(n, dtype=np.int32)
        chunk = 16384
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            labels[start:end] = np.argmax(vecs[start:end] @ centroids.T, axis=1)

        cur = self.conn.cursor()
        cur.execute("CREATE TABLE IF NOT EXISTS vector_clusters (cluster_id INTEGER PRIMARY KEY, centroid BLOB NOT NULL, count INTEGER NOT NULL, ids BLOB NOT NULL, vecs BLOB NOT NULL)")
        cur.execute("CREATE TABLE IF NOT EXISTS unclustered_ids (passage_id INTEGER PRIMARY KEY)")
        cur.execute("DELETE FROM vector_clusters")
        cur.execute("DELETE FROM unclustered_ids")

        order = np.argsort(labels, kind="stable")
        sorted_labels = labels[order]
        split_pts = np.flatnonzero(np.diff(sorted_labels)) + 1
        groups = np.split(order, split_pts)
        inserted = 0
        for grp in groups:
            cid = int(labels[grp[0]])
            c_ids = np.ascontiguousarray(ids[grp], dtype=np.int64)
            c_vecs = np.ascontiguousarray(vecs_f16[grp], dtype=np.float16)
            c_cent = np.ascontiguousarray(centroids[cid], dtype=np.float32)
            cur.execute(
                "INSERT INTO vector_clusters(cluster_id, centroid, count, ids, vecs) VALUES (?, ?, ?, ?, ?)",
                (cid, c_cent.tobytes(), int(len(grp)), c_ids.tobytes(), c_vecs.tobytes()),
            )
            inserted += 1

        cur.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', 'dgram_v2')")
        cur.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('vector_clusters', ?)", (str(inserted),))
        self.conn.commit()

        # Drop full in-RAM matrix so cluster streaming takes over immediately!
        self._row_ids = None
        self._emb_mat = None
        self._cluster_ids = None
        self._centroids = None
        self._has_clusters = True
        self._has_unclustered = False
        self._n_total_cached = n
        return {
            "clusters": inserted,
            "passages": n,
            "dim": dim,
            "centroid_ram_kb": round((inserted * dim * 4) / 1024.0, 2),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def _ensure_centroids(self):
        if self._centroids is not None:
            return
        rows = self.conn.execute("SELECT cluster_id, centroid FROM vector_clusters ORDER BY cluster_id").fetchall()
        if not rows:
            self._cluster_ids = np.zeros((0,), dtype=np.int64)
            self._centroids = np.zeros((0, 384), dtype=np.float32)
            return
        self._cluster_ids = np.array([r[0] for r in rows], dtype=np.int64)
        self._centroids = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float32).reshape(len(rows), -1)

    def _ensure_vectors(self):
        if self._has_vector_clusters():
            self._ensure_centroids()
            if self._n_total_cached is None:
                self._n_total_cached = self.conn.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
            return
        if self._emb_mat is not None:
            return
        rows = self.conn.execute("SELECT id, embedding FROM passages ORDER BY id").fetchall()
        if not rows:
            self._row_ids = np.zeros((0,), dtype=np.int64)
            self._emb_mat = np.zeros((0, 384), dtype=np.float32)
            self._n_total_cached = 0
            return
        self._row_ids = np.array([r[0] for r in rows], dtype=np.int64)
        mat16 = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float16).reshape(len(rows), -1)
        # Keep float16 for >10K unclustered cartridges to halve RAM footprint
        self._emb_mat = mat16.astype(np.float32) if len(rows) <= 10000 else mat16
        self._n_total_cached = len(rows)

    def _total_passages(self) -> int:
        if self._n_total_cached is not None:
            return self._n_total_cached
        self._n_total_cached = self.conn.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
        return self._n_total_cached

    def _dense_topk(self, q_emb: np.ndarray, k: int = 32, nprobe: int = 16) -> list[int]:
        if self._has_vector_clusters():
            self._ensure_centroids()
            if len(self._cluster_ids) == 0:
                return []
            c_sims = self._centroids @ q_emb.astype(np.float32)
            np_use = min(nprobe, len(self._cluster_ids))
            top_c_pos = np.argpartition(-c_sims, np_use - 1)[:np_use]
            top_cids = [int(self._cluster_ids[p]) for p in top_c_pos]
            ph = ",".join("?" for _ in top_cids)
            c_rows = self.conn.execute(f"SELECT ids, vecs FROM vector_clusters WHERE cluster_id IN ({ph})", top_cids).fetchall()

            cand_ids_list, cand_sims_list = [], []
            qf = q_emb.astype(np.float32)
            dim = len(qf)
            for id_blob, vec_blob in c_rows:
                c_ids = np.frombuffer(id_blob, dtype=np.int64)
                c_vecs = np.frombuffer(vec_blob, dtype=np.float16).reshape(len(c_ids), dim).astype(np.float32)
                cand_ids_list.append(c_ids)
                cand_sims_list.append(c_vecs @ qf)

            # Include any live-appended unclustered passages seamlessly (cached existence check)
            if self._has_unclustered is None:
                has_u = self.conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='unclustered_ids'").fetchone()
                self._has_unclustered = bool(has_u and self.conn.execute("SELECT 1 FROM unclustered_ids LIMIT 1").fetchone())
            if self._has_unclustered:
                u_rows = self.conn.execute(
                    "SELECT p.id, p.embedding FROM passages p JOIN unclustered_ids u ON p.id = u.passage_id"
                ).fetchall()
                if u_rows:
                    u_ids = np.array([r[0] for r in u_rows], dtype=np.int64)
                    u_vecs = np.frombuffer(b"".join(r[1] for r in u_rows), dtype=np.float16).reshape(len(u_rows), dim).astype(np.float32)
                    cand_ids_list.append(u_ids)
                    cand_sims_list.append(u_vecs @ qf)

            if not cand_ids_list:
                return []
            all_ids = np.concatenate(cand_ids_list)
            all_sims = np.concatenate(cand_sims_list)
            k_d = min(k, len(all_ids))
            top_pos = np.argpartition(-all_sims, k_d - 1)[:k_d]
            top_pos = top_pos[np.argsort(-all_sims[top_pos])]
            return [int(all_ids[p]) for p in top_pos]

        self._ensure_vectors()
        n_total = len(self._row_ids)
        if n_total == 0:
            return []
        if self._emb_mat.dtype == np.float16:
            sims = self._emb_mat.astype(np.float32) @ q_emb.astype(np.float32)
        else:
            sims = self._emb_mat @ q_emb.astype(np.float32)
        k_d = min(k, n_total)
        top_d_pos = np.argpartition(-sims, k_d - 1)[:k_d]
        top_d_pos = top_d_pos[np.argsort(-sims[top_d_pos])]
        return [int(self._row_ids[p]) for p in top_d_pos]

    def _fts_candidates(self, query_text: str, limit: int = 32) -> list[int]:
        q_norm = unicodedata.normalize("NFC", query_text)
        # Priority exact-identifier recall boost (#1042, VX-402, v2.10, ERR_504)
        exact_ids: list[int] = []
        id_toks = re.findall(r"(?:#[0-9]{2,}|[A-Za-z]{1,6}[-_][0-9A-Za-z]{2,}|v\d+\.\d+(?:\.\d+)?)", q_norm)
        if id_toks:
            for raw_id in list(dict.fromkeys(id_toks))[:4]:
                clean_id = raw_id.lstrip("#").replace('"', "")
                if not clean_id:
                    continue
                try:
                    hits = [
                        r[0]
                        for r in self.conn.execute(
                            "SELECT rowid FROM passages_fts WHERE passages_fts MATCH ? ORDER BY bm25(passages_fts) LIMIT 8",
                            (f'"{clean_id}"',),
                        ).fetchall()
                    ]
                    exact_ids.extend(hits)
                except sqlite3.OperationalError:
                    pass

        toks = [w.lower() for w in FTS_WORD_RE.findall(q_norm) if w.lower() not in FTS_STOP]
        # Cross-script Bangla <-> ASCII numeral expansion so "২০২৬" matches "2026" and vice versa
        expanded: list[str] = []
        for t in toks:
            expanded.append(t)
            t_asc = t.translate(_BN_TO_ASC_DIGITS)
            if t_asc != t:
                expanded.append(t_asc)
            t_bn = t.translate(_ASC_TO_BN_DIGITS)
            if t_bn != t:
                expanded.append(t_bn)
        if not expanded:
            return list(dict.fromkeys(exact_ids))[:limit]
        seen = list(dict.fromkeys(expanded))
        q_str = " OR ".join(f'"{t}"' for t in seen[:24])
        try:
            bm25_ids = [
                r[0]
                for r in self.conn.execute(
                    "SELECT rowid FROM passages_fts WHERE passages_fts MATCH ? ORDER BY bm25(passages_fts) LIMIT ?",
                    (q_str, limit),
                ).fetchall()
            ]
        except sqlite3.OperationalError:
            bm25_ids = []
        return list(dict.fromkeys(exact_ids + bm25_ids))[:limit]

    def _hybrid_recall(self, retriever: HybridAntiRotRetriever, query_text: str, k_recall: int = 24) -> tuple[list[tuple], int]:
        n_total = self._total_passages()
        if n_total == 0:
            return [], 0
        fts_ids = self._fts_candidates(query_text, limit=32)
        q_emb = retriever.encode_dense([query_text], is_query=True)[0]
        dense_ids = self._dense_topk(q_emb, k=32)

        b_rank = {rid: r for r, rid in enumerate(fts_ids, 1)}
        d_rank = {rid: r for r, rid in enumerate(dense_ids, 1)}
        cand_ids = list(dict.fromkeys(fts_ids[:10] + dense_ids[:10] + fts_ids + dense_ids))
        rrf = {
            rid: (1.0 / (40 + b_rank[rid]) if rid in b_rank else 0.0)
            + (1.0 / (40 + d_rank[rid]) if rid in d_rank else 0.0)
            for rid in cand_ids
        }
        top_cands = sorted(cand_ids, key=lambda rid: -rrf[rid])[:k_recall]
        if not top_cands:
            return [], len(fts_ids)
        placeholders = ",".join("?" for _ in top_cands)
        fetched = self.conn.execute(
            f"SELECT id, source, title, timestamp, text FROM passages WHERE id IN ({placeholders})",
            top_cands,
        ).fetchall()
        row_by_id = {r[0]: r for r in fetched}
        return [row_by_id[rid] for rid in top_cands if rid in row_by_id], len(fts_ids)

    def retrieve_context(
        self,
        engine_or_retriever,
        query_text: str,
        k: int = 5,
        *,
        token_budget: int = 1200,
        filter_inactive: bool = True,
        deduplicate: bool = True,
        filter_superseded: bool = True,
        use_cross: bool = True,
        format_prompt: bool = False,
    ) -> list[dict] | dict:
        """
        Zero-VRAM LLM memory retrieval (<120 MiB CPU RAM, 0 MB GPU VRAM).
        Strips `[INACTIVE_COMMENT]` lines, deduplicates near-identical chunks,
        prunes superseded older revisions when a higher-authority or newer dated
        revision of the same source/topic is retrieved, and enforces `token_budget`.
        Set `format_prompt=True` to receive a ready-to-inject `[MEMORY]` block.
        """
        ret = engine_or_retriever.retriever if hasattr(engine_or_retriever, "retriever") else engine_or_retriever
        rows, _ = self._hybrid_recall(ret, query_text, k_recall=max(20, k * 3))
        if not rows:
            return {"passages": [], "context_block": "", "tokens_est": 0} if format_prompt else []

        if filter_inactive:
            rows = [r for r in rows if not INACTIVE_TAG_RE.match(r[4].strip())]
        if not rows:
            return {"passages": [], "context_block": "", "tokens_est": 0} if format_prompt else []

        lines = [self._format_for_reader(r) for r in rows]
        if use_cross:
            scores = ret.score_cross(query_text, [clean_line(x) for x in lines])
            order = sorted(range(len(rows)), key=lambda i: -scores[i])
        else:
            scores = [round(1.0 / (1 + i), 3) for i in range(len(rows))]
            order = list(range(len(rows)))

        # Optional deterministic supersession filtering (same source or high overlap + newer timestamp/authority)
        superseded_idx: set[int] = set()
        if filter_superseded and len(order) >= 2:
            top_pool = order[: max(k * 2, 8)]
            ts_map = {i: extract_rich_timestamp(lines[i]) for i in top_pool}
            tier_map = {i: authority_tier(lines[i]) for i in top_pool}
            tok_map = {i: set(FTS_WORD_RE.findall(rows[i][4].casefold())) - FTS_STOP for i in top_pool}
            for a_pos, ia in enumerate(top_pool):
                for ib in top_pool[a_pos + 1 :]:
                    wa, wb = tok_map[ia], tok_map[ib]
                    if not wa or not wb:
                        continue
                    ov = len(wa & wb) / max(1, min(len(wa), len(wb)))
                    if ov < 0.45:
                        continue
                    if tier_map[ia] > tier_map[ib]:
                        superseded_idx.add(ib)
                    elif tier_map[ib] > tier_map[ia]:
                        superseded_idx.add(ia)
                    elif ts_map[ia] and ts_map[ib] and ts_map[ia][:5] != ts_map[ib][:5]:
                        if ts_map[ia][:5] > ts_map[ib][:5]:
                            superseded_idx.add(ib)
                        else:
                            superseded_idx.add(ia)

        selected: list[dict] = []
        seen_sigs: set[str] = set()
        tokens_used = 0
        for i in order:
            if i in superseded_idx:
                continue
            pid, src, title, ts, txt = rows[i]
            if deduplicate:
                sig = re.sub(r"\s+", " ", txt.casefold()).strip()[:160]
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
            est_toks = max(1, int(len(txt.split()) * 1.35))
            if selected and tokens_used + est_toks > token_budget:
                continue
            selected.append(
                {
                    "passage_id": pid,
                    "source": src,
                    "title": title,
                    "timestamp": ts,
                    "text": txt,
                    "cross_score": round(float(scores[i]), 2),
                }
            )
            tokens_used += est_toks
            if len(selected) >= k:
                break

        if not format_prompt:
            return selected

        block_lines = ["[MEMORY]"]
        for idx, item in enumerate(selected, 1):
            meta_parts = [p for p in (item["source"], item["timestamp"], item["title"]) if p]
            tag = " | ".join(meta_parts) if meta_parts else f"passage#{item['passage_id']}"
            block_lines.append(f"[{idx}] ({tag}) {item['text']}")
        block_lines.append("[/MEMORY]")
        return {
            "passages": selected,
            "context_block": "\n".join(block_lines),
            "tokens_est": tokens_used,
            "superseded_filtered": len(superseded_idx),
        }

    def search(self, engine_or_retriever, query_text: str, k: int = 10) -> list[dict]:
        """Fast hybrid search (FTS5 + dense + cross-encoder) without running NLI."""
        ret = engine_or_retriever.retriever if hasattr(engine_or_retriever, "retriever") else engine_or_retriever
        rows, _ = self._hybrid_recall(ret, query_text, k_recall=max(24, k * 2))
        if not rows:
            return []
        lines = [self._format_for_reader(r) for r in rows]
        scores = ret.score_cross(query_text, [clean_line(x) for x in lines])
        order = sorted(range(len(rows)), key=lambda i: -scores[i])[:k]
        return [
            {
                "passage_id": rows[i][0], "source": rows[i][1], "title": rows[i][2],
                "timestamp": rows[i][3], "text": rows[i][4], "cross_score": round(scores[i], 2),
            }
            for i in order
        ]

    @staticmethod
    def _format_for_reader(row: tuple) -> str:
        _, _src, title, ts, text = row
        if ts:
            return f"[{ts}] {text}"
        if title:
            return f"[{title}] {text}"
        return text

    def ask(self, engine, raw_claim: str, k_recall: int = 24, k_nli: int = 5, enable_bridge_hop: bool = True) -> dict:
        """Verify a claim or answer a question against this `.dgram` cartridge."""
        t0 = time.perf_counter()
        qinfo = route_query(raw_claim)
        claim, intent = qinfo["claim"], qinfo["intent"]

        n_passages = self._total_passages()
        if self._rules_cached is None:
            self._rules_cached = self.conn.execute("SELECT id, source, statement FROM rules ORDER BY id").fetchall()
        rule_rows = self._rules_cached
        if rule_rows and intent == "claim":
            lv, refs = strict_logic_verdict(claim, [r[2] for r in rule_rows])
            if lv in ("Yes", "No", "Both") or (lv == "Unknown" and n_passages == 0):
                cites = [{"rule_id": rule_rows[i][0], "source": rule_rows[i][1], "text": rule_rows[i][2]} for i in refs]
                return {
                    "answer": lv, "route": "dgram_strict_logic", "reason": "strict_logic",
                    "normalized_claim": claim,
                    "support_citations": cites if lv in ("Yes", "Both") else [],
                    "oppose_citations": cites if lv in ("No", "Both") else [],
                    "retrieved_citations": cites,
                    "retrieved_count": len(cites),
                    "cartridge_passages": n_passages,
                    "retrieval_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "verify_ms": 0.0,
                    "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        ordered_rows, fts_hits = self._hybrid_recall(engine.retriever, claim, k_recall=k_recall)
        n_total = self._total_passages()
        if n_total == 0 or not ordered_rows:
            return {
                "answer": "Unknown", "route": "dgram_empty", "reason": "empty_cartridge",
                "normalized_claim": claim,
                "support_citations": [], "oppose_citations": [], "retrieved_citations": [],
                "retrieved_count": 0, "cartridge_passages": n_total,
                "retrieval_ms": 0.0, "verify_ms": 0.0, "total_ms": 0.0,
            }

        reader_lines = [self._format_for_reader(r) for r in ordered_rows]
        c_scores = engine.retriever.score_cross(claim, [clean_line(x) for x in reader_lines])
        best_rr = max(c_scores) if c_scores else -99.0
        cfg = engine.cfg
        floor = cfg["rr_floor_long"] if n_total > 8 else (-7.5 if n_total <= 2 else -4.0)
        adaptive_min = max(floor, best_rr - cfg["rr_band_long"]) if n_total > 8 else floor

        kept_local = [
            i for i, s in enumerate(c_scores)
            if s >= adaptive_min and not INACTIVE_TAG_RE.match(reader_lines[i].strip())
        ]
        if not kept_local and n_total <= 12:
            rare_ents = _extract_rare_entities(claim)
            if rare_ents:
                kept_local = [
                    i for i, s in enumerate(c_scores)
                    if s >= -7.5 and not INACTIVE_TAG_RE.match(reader_lines[i].strip())
                    and any(ent in reader_lines[i].casefold() for ent in rare_ents)
                ]
        if len(kept_local) > k_nli:
            kept_local = sorted(sorted(kept_local, key=lambda i: -c_scores[i])[:k_nli])
        retr_ms = (time.perf_counter() - t0) * 1000.0

        rr_map = {i: c_scores[i] for i in kept_local}
        ret_meta = {
            "cartridge_passages": n_total, "fts_hits": fts_hits,
            "candidates": len(ordered_rows), "kept": len(kept_local), "best_rr": round(best_rr, 2),
        }

        def make_cite(local_i, rows_ref=ordered_rows, scores_ref=c_scores):
            pid, src, title, ts, text = rows_ref[local_i]
            return {"passage_id": pid, "source": src, "title": title, "timestamp": ts, "text": text, "cross_score": round(scores_ref[local_i], 2)}

        if intent == "open_qa":
            if qinfo["presupposition"] and kept_local:
                cand_presups = [qinfo["presupposition"]]
                # Also check core event without an unmentioned year ('X did resign in 2025.' -> 'X did resign.')
                stripped_yr = re.sub(r"\s+in\s+(?:19|20)\d{2}\b", "", qinfo["presupposition"]).strip()
                if stripped_yr != qinfo["presupposition"]:
                    cand_presups.append(stripped_yr)
                for p_claim in cand_presups:
                    fp_out = engine.ask(p_claim, reader_lines, pre_selected=(kept_local, rr_map, ret_meta))
                    if fp_out["answer"] == "No" and fp_out["oppose"]:
                        return {
                            "answer": "No", "route": "dgram",
                            "reason": f"false_premise_refuted|{fp_out['reason']}",
                            "normalized_claim": p_claim,
                            "support_citations": [],
                            "oppose_citations": [make_cite(i) for i in fp_out["oppose"]],
                            "retrieved_citations": [make_cite(i) for i in fp_out["retrieved"]],
                            "retrieved_count": len(fp_out["retrieved"]),
                            "cartridge_passages": n_total,
                            "retrieval_ms": round(retr_ms, 2),
                            "verify_ms": fp_out["total_ms"],
                            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        }
            qa_floor = max(-3.5, best_rr - 7.0) if qinfo["query_note"] == "bare_fragment" else max(-1.5, best_rr - 7.0)
            qa_kept = [i for i in kept_local if c_scores[i] >= qa_floor]
            if not qa_kept and qinfo["query_note"] == "bare_fragment" and ordered_rows and best_rr >= -8.0:
                qa_kept = [int(np.argmax(c_scores))]
            qa_cites = [make_cite(i) for i in qa_kept]

            conflicts = []
            if len(qa_kept) >= 2:
                pairs_p, pairs_h, idx_pairs = [], [], []
                for a_pos in range(len(qa_kept)):
                    for b_pos in range(a_pos + 1, len(qa_kept)):
                        ia, ib = qa_kept[a_pos], qa_kept[b_pos]
                        ya = ordered_rows[ia][3][:4] if ordered_rows[ia][3] else ""
                        yb = ordered_rows[ib][3][:4] if ordered_rows[ib][3] else ""
                        if ya and yb and ya != yb:
                            continue
                        pairs_p.extend([reader_lines[ia], reader_lines[ib]])
                        pairs_h.extend([reader_lines[ib], reader_lines[ia]])
                        idx_pairs.append((ia, ib))
                if pairs_p:
                    psc = engine.nli.score_pairs(pairs_p, pairs_h)
                    for k, (ia, ib) in enumerate(idx_pairs):
                        mc = max(psc[2 * k]["c"], psc[2 * k + 1]["c"])
                        if mc >= 0.65:
                            conflicts.append([ordered_rows[ia][1], ordered_rows[ib][1], round(mc, 2)])
            ans_label = "Unknown" if not qa_cites else ("Conflict" if conflicts else "Found")
            return {
                "answer": ans_label, "route": "dgram_open_qa",
                "reason": f"open_qa:{qinfo['query_note']}:conflicts={len(conflicts)}" if conflicts else f"open_qa:{qinfo['query_note']}",
                "normalized_claim": claim,
                "support_citations": qa_cites, "oppose_citations": [], "retrieved_citations": qa_cites,
                "internal_conflicts": conflicts, "retrieved_count": len(qa_cites),
                "cartridge_passages": n_total,
                "retrieval_ms": round(retr_ms, 2),
                "verify_ms": round((time.perf_counter() - t0) * 1000.0 - retr_ms, 2),
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        out = engine.ask(claim, reader_lines, pre_selected=(kept_local, rr_map, ret_meta))

        # 2-Step Entity-Bridge Multi-Hop Retrieval (ONLY when Pass 1 returns Unknown & cartridge has >= 4 passages!)
        if enable_bridge_hop and out["answer"] == "Unknown" and kept_local and n_total >= 4:
            top_hop1_idx = sorted(kept_local, key=lambda i: -c_scores[i])[:2]
            bridge_terms = _extract_bridge_terms([reader_lines[i] for i in top_hop1_idx], claim)
            if bridge_terms:
                bridge_q = " ".join(bridge_terms) + " " + claim
                hop2_rows, _ = self._hybrid_recall(engine.retriever, bridge_q, k_recall=12)
                seen_pids = {ordered_rows[i][0] for i in top_hop1_idx}
                new_rows = [r for r in hop2_rows if r[0] not in seen_pids and not INACTIVE_TAG_RE.match(r[4].strip())]
                if new_rows:
                    new_lines = [self._format_for_reader(r) for r in new_rows]
                    # Score Hop-2 candidates against the bridge terms + claim
                    b_scores = engine.retriever.score_cross(bridge_q, [clean_line(x) for x in new_lines])
                    # Keep up to 2 best Hop-2 passages that actually contain a bridge term!
                    bt_low = [t.casefold() for t in bridge_terms]
                    hop2_kept = [
                        i for i in sorted(range(len(new_rows)), key=lambda i: -b_scores[i])
                        if b_scores[i] >= -2.5 and any(bt in new_lines[i].casefold() for bt in bt_low)
                    ][:2]
                    if hop2_kept:
                        merged_rows = [ordered_rows[i] for i in top_hop1_idx] + [new_rows[i] for i in hop2_kept]
                        merged_lines = [self._format_for_reader(r) for r in merged_rows]
                        merged_scores = [c_scores[i] for i in top_hop1_idx] + [b_scores[i] for i in hop2_kept]
                        m_idx = list(range(len(merged_rows)))
                        m_rrmap = {i: merged_scores[i] for i in m_idx}
                        out2 = engine.ask(claim, merged_lines, pre_selected=(m_idx, m_rrmap, ret_meta))
                        if out2["answer"] in ("Yes", "No"):
                            return {
                                "answer": out2["answer"],
                                "route": "dgram_bridge2hop",
                                "reason": f"bridge_hop({','.join(bridge_terms[:2])})|{out2['reason']}",
                                "normalized_claim": claim,
                                "support_citations": [make_cite(i, merged_rows, merged_scores) for i in out2["support"]],
                                "oppose_citations": [make_cite(i, merged_rows, merged_scores) for i in out2["oppose"]],
                                "retrieved_citations": [make_cite(i, merged_rows, merged_scores) for i in out2["retrieved"]],
                                "retrieved_count": len(out2["retrieved"]),
                                "cartridge_passages": n_total,
                                "retrieval_ms": round(retr_ms, 2),
                                "verify_ms": out2["total_ms"],
                                "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                            }

        return {
            "answer": out["answer"],
            "route": "dgram",
            "reason": f"{out['reason']}|{qinfo['query_note']}" if qinfo["query_note"] != "declarative" else out["reason"],
            "normalized_claim": claim,
            "support_citations": [make_cite(i) for i in out["support"]],
            "oppose_citations": [make_cite(i) for i in out["oppose"]],
            "retrieved_citations": [make_cite(i) for i in out["retrieved"]],
            "retrieved_count": len(out["retrieved"]),
            "cartridge_passages": n_total,
            "retrieval_ms": round(retr_ms, 2),
            "verify_ms": out["total_ms"],
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Alias for backward compatibility
    query = ask

    def audit(self, engine, sim_threshold: float = 0.62, conflict_threshold: float = 0.70, max_pairs: int = 80) -> dict:
        """
        Write-time / on-demand Cartridge Knowledge Hygiene Audit:
          Scans passages via dense vector cosine similarity to surface:
            - `conflicts`: high-similarity pairs that genuinely contradict each other
            - `supersessions`: dated/authority updates where a newer/higher-tier record overrides an older one
            - `duplicates`: near-identical redundant passages (cos >= 0.96)
        """
        t0 = time.perf_counter()
        raw_rows = self.conn.execute("SELECT id, source, title, timestamp, text, embedding FROM passages ORDER BY id").fetchall()
        n = len(raw_rows)
        if n < 2:
            return {"passages": n, "conflicts": [], "supersessions": [], "duplicates": [], "elapsed_ms": 0.0}

        emb_f32 = np.frombuffer(b"".join(r[5] for r in raw_rows), dtype=np.float16).reshape(n, -1).astype(np.float32)
        rows = [r[:5] for r in raw_rows]
        sim_mat = emb_f32 @ emb_f32.T
        np.fill_diagonal(sim_mat, -1.0)

        duplicates = []
        cand_pairs = []
        for i in range(n):
            if INACTIVE_TAG_RE.match(rows[i][4].strip()):
                continue
            for j in range(i + 1, n):
                if INACTIVE_TAG_RE.match(rows[j][4].strip()):
                    continue
                s = float(sim_mat[i, j])
                if s >= 0.96:
                    duplicates.append({"id_a": rows[i][0], "id_b": rows[j][0], "cos": round(s, 3), "text_a": rows[i][4][:120]})
                elif s >= sim_threshold:
                    cand_pairs.append((s, i, j))

        cand_pairs.sort(key=lambda x: -x[0])
        cand_pairs = cand_pairs[:max_pairs]

        conflicts, supersessions = [], []
        if cand_pairs:
            prems, hyps = [], []
            for _, i, j in cand_pairs:
                la, lb = self._format_for_reader(rows[i]), self._format_for_reader(rows[j])
                prems.extend([la, lb])
                hyps.extend([lb, la])
            sc = engine.nli.score_pairs(prems, hyps)
            for k, (cos_s, i, j) in enumerate(cand_pairs):
                mc = max(sc[2 * k]["c"], sc[2 * k + 1]["c"])
                if mc < conflict_threshold:
                    continue
                la, lb = self._format_for_reader(rows[i]), self._format_for_reader(rows[j])
                tsa, tsb = extract_rich_timestamp(la), extract_rich_timestamp(lb)
                ta, tb = authority_tier(la), authority_tier(lb)
                entry = {
                    "id_a": rows[i][0], "source_a": rows[i][1], "text_a": rows[i][4],
                    "id_b": rows[j][0], "source_b": rows[j][1], "text_b": rows[j][4],
                    "cos": round(cos_s, 3), "contradiction_score": round(mc, 3),
                }
                if ta != tb:
                    entry["winner_id"] = rows[i][0] if ta > tb else rows[j][0]
                    entry["reason"] = f"authority_tier:{max(ta,tb)}>{min(ta,tb)}"
                    supersessions.append(entry)
                elif tsa and tsb and tsa[:5] != tsb[:5]:
                    entry["winner_id"] = rows[i][0] if tsa[:5] > tsb[:5] else rows[j][0]
                    entry["reason"] = f"newer_timestamp"
                    supersessions.append(entry)
                else:
                    conflicts.append(entry)

        return {
            "passages": n,
            "checked_pairs": len(cand_pairs),
            "conflicts": conflicts,
            "supersessions": supersessions,
            "duplicates": duplicates,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def diff(self, other: "Dgram | str | Path") -> dict:
        """Compare this `.dgram` cartridge (base) against `other` (updated version)."""
        close_other = False
        if not isinstance(other, Dgram):
            other = Dgram.open(other, read_only=True)
            close_other = True
        try:
            a_texts = {r[0] for r in self.conn.execute("SELECT text FROM passages").fetchall()}
            b_texts = {r[0] for r in other.conn.execute("SELECT text FROM passages").fetchall()}
            a_rules = {r[0] for r in self.conn.execute("SELECT statement FROM rules").fetchall()}
            b_rules = {r[0] for r in other.conn.execute("SELECT statement FROM rules").fetchall()}
            return {
                "base": str(self.path),
                "target": str(other.path),
                "added_passages": sorted(b_texts - a_texts),
                "removed_passages": sorted(a_texts - b_texts),
                "unchanged_passages": len(a_texts & b_texts),
                "added_rules": sorted(b_rules - a_rules),
                "removed_rules": sorted(a_rules - b_rules),
            }
        finally:
            if close_other:
                other.close()

    def close(self):
        self.conn.close()
