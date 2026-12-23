"""
Dynagram Vivid — Persistent Hot-Swappable `.dgram` Knowledge Cartridge Engine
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
FTS_WORD_RE = re.compile(r"[A-Za-z0-9]{2,}")
FTS_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "into", "about", "after", "before",
    "over", "under", "between", "through", "during", "been", "being", "their",
    "there", "which", "who", "what", "when", "where", "how", "why", "its",
}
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

    def __init__(self, path: str | Path, read_only: bool = False):
        self.path = Path(path)
        self.read_only = read_only
        if read_only:
            self.conn = sqlite3.connect(
                f"file:{self.path.resolve().as_posix()}?mode=ro",
                uri=True,
                check_same_thread=False,
            )
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
            self._init_schema()
        self._row_ids = None
        self._emb_mat = None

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
        preprocess: bool = True,
        overwrite: bool = True,
    ) -> "Dgram":
        """Build a `.dgram` cartridge from files, directories, raw text lines, or passage dicts."""
        dest = ensure_dgram_path(out_path)
        if overwrite and dest.exists():
            dest.unlink()
        if retriever is None:
            retriever = engine.retriever if engine is not None else HybridAntiRotRetriever()

        items = []
        src_list = sources if isinstance(sources, list) else [sources]
        for s in src_list:
            if isinstance(s, dict):
                items.append(s)
            elif isinstance(s, (str, Path)) and Path(s).exists():
                items.extend(load_path(s))
            elif isinstance(s, str):
                items.append({"text": s, "source": "inline"})

        cart = cls(dest, read_only=False)
        if name:
            cart.set_meta("name", name)
        if items:
            cart.add_passages(items, retriever, preprocess=preprocess)
        if rules:
            cart.add_rules(rules, source="rules")
        return cart

    def _init_schema(self):
        cur = self.conn.cursor()
        cur.executescript("""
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
                tokenize='porter unicode61'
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
        """)
        cur.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('format', 'dgram')")
        cur.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', 'dgram_v1')")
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
        embs = retriever.encode_dense(formatted, batch_size=batch_size).astype(np.float16)
        cur = self.conn.cursor()
        cur.executemany(
            "INSERT INTO passages(source, title, timestamp, text, embedding) VALUES (?, ?, ?, ?, ?)",
            [(src, title, ts, txt, embs[i].tobytes()) for i, (src, title, ts, txt) in enumerate(rows_meta)],
        )
        self.conn.commit()
        self._row_ids = None
        self._emb_mat = None
        return len(rows_meta)

    def _ensure_vectors(self):
        if self._emb_mat is not None:
            return
        rows = self.conn.execute("SELECT id, embedding FROM passages ORDER BY id").fetchall()
        if not rows:
            self._row_ids = np.zeros((0,), dtype=np.int64)
            self._emb_mat = np.zeros((0, 384), dtype=np.float32)
            return
        self._row_ids = np.array([r[0] for r in rows], dtype=np.int64)
        self._emb_mat = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float16).reshape(len(rows), 384).astype(np.float32)

    def _fts_candidates(self, query_text: str, limit: int = 32) -> list[int]:
        toks = [w.lower() for w in FTS_WORD_RE.findall(query_text) if w.lower() not in FTS_STOP]
        if not toks:
            return []
        seen = list(dict.fromkeys(toks))
        q_str = " OR ".join(f'"{t}"' for t in seen[:18])
        try:
            return [r[0] for r in self.conn.execute("SELECT rowid FROM passages_fts WHERE passages_fts MATCH ? ORDER BY bm25(passages_fts) LIMIT ?", (q_str, limit)).fetchall()]
        except sqlite3.OperationalError:
            return []

    def _hybrid_recall(self, retriever: HybridAntiRotRetriever, query_text: str, k_recall: int = 24) -> tuple[list[tuple], int]:
        self._ensure_vectors()
        n_total = len(self._row_ids)
        if n_total == 0:
            return [], 0
        fts_ids = self._fts_candidates(query_text, limit=32)
        q_emb = retriever.encode_dense([query_text])[0]
        sims = self._emb_mat @ q_emb
        k_d = min(32, n_total)
        top_d_pos = np.argpartition(-sims, k_d - 1)[:k_d]
        top_d_pos = top_d_pos[np.argsort(-sims[top_d_pos])]
        dense_ids = [int(self._row_ids[p]) for p in top_d_pos]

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

        n_passages = self.conn.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
        rule_rows = self.conn.execute("SELECT id, source, statement FROM rules ORDER BY id").fetchall()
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
        n_total = len(self._row_ids) if self._row_ids is not None else 0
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
                            "answer": "No", "route": "dgram_vivid",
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
                                "route": "dgram_vivid_bridge2hop",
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
            "route": "dgram_vivid",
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
        self._ensure_vectors()
        n = len(self._row_ids)
        if n < 2:
            return {"passages": n, "conflicts": [], "supersessions": [], "duplicates": [], "elapsed_ms": 0.0}

        rows = self.conn.execute("SELECT id, source, title, timestamp, text FROM passages ORDER BY id").fetchall()
        sim_mat = self._emb_mat @ self._emb_mat.T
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
