# Changelog

## 0.6.1 — 4× Lower RAM (277 MiB `fast` / 744 MiB `dual`), `.dgram v2` Cluster Streaming & Native Bangla Support
- **Surgical Low-RAM ONNX Optimizer (`dynagram.optimizer` + `dgram optimize`):** Lossless SentencePiece Unigram vocabulary pruning (`128k → 32,768` English, `250k → 44,032` Bangla) + selective `MatMulNBits` quantization **strictly on FFN/MLP** and 4-bit `GatherBlockQuantized` embeddings (with automatic ORT validation & safe FP32-mmap fallback), keeping **all disentangled attention (`c2p`/`p2c`), relative position, and LayerNorm nodes in FP32**. Also includes bit-exact (`0.0` diff) `optimize_retriever_model()` pruning for 250k-vocab XLM-R multilingual retrievers.
  - Cuts English `fast` from **`704 MB` disk / `1,245 MiB` RSS → `119 MB` disk / `277–284 MiB` RSS (4.4× less RAM, 5.9× smaller)** while raising 6-panel external sealed accuracy (`G11–G16`, N=384) from `69.8%` → **`71.1%`**.
  - Default ONNX Runtime CPU arena tuning (`enable_cpu_mem_arena=False`, `enable_mem_reuse=True`, `session.use_env_allocators=1`) also slashes unoptimized FP32 RAM immediately with zero extra dependencies.
- **Native Bangla Pipeline (`--lang bn`, `--arm bn_fast`, `profile="bn"`):**
  - On-demand Bangla ONNX stack: `Xenova/multilingual-e5-small` (pruned `112.6 → 37.2 MB`, E5 `"query: "`/`"passage: "` prefixes), lazy `mmarco-mMiniLMv2` (pruned `113.2 → 37.8 MB`), and `mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (`bn_fast_opt`: `1,064.5 → 123.7 MB`, `44,032` Bangla+EN vocab, 120 Attn nodes FP32) — **`198.7 MB` total disk (6.5× smaller)**.
  - Verified on a 2,025-passage Bangla `.dgram v2` cartridge: **`146.3 MiB` Peak RSS / `7.4 ms` / `0 MB` GPU VRAM** for `retrieve_context(use_cross=False, format_prompt=True)` (`16/16` Recall@5, `3/3` bi-temporal supersession filtered) and **`384.5 MiB` Peak RSS** for standalone 4-way verification (`20/20`).
  - Preserves Bengali ZWJ (`\u200d`) inside conjuncts (`র‍্যাব`), NFC-normalizes nukta letters, expands `০–৯` ↔ `0–9` numerals in FTS5, adds Bangla stopwords, Bangla polar (`কি`/`নাকি`) & Wh (`কত`/`কোথায়`/`কী`) query routing, Bangla months/revision cues, and native `.json`/`.jsonl` structured passage unpacking.
- **Upgraded `dual` Arm (`CalibratedEnsembleNLI`):** Replaces answer-level escalation with **lazy-loaded** confidence-gated logit-level fusion (`conf_gate=0.85`, cutting `Large` calls by >2× and keeping `Large` out of RAM until an uncertain query needs it), reaching **`74.0%` (`284/384`)** across 6 external sealed panels (`G11–G16`) at **`~744–756 MiB` Peak RSS** (down from `3,117 MiB` — **4.1× less RAM**).
- **Retriever ORT Arena Tuning & Lazy Cross-Encoder (`retriever.py`):** Applies low-RAM ORT session tuning (`enable_cpu_mem_arena=False`, `use_env_allocators=1`) to dense and lazily loaded cross-encoder sessions, cutting English 10K retrieve-only RAM to **`128.8 MiB` (`16.3 ms`, `0 MB` GPU VRAM)**.
- **Zero-Dependency `.docx` Ingestion & Exact-ID FTS5 Boost (`ingest.py`, `dgram.py`):** Native Word `.docx` parser (headings, paragraphs, and header-bound tables via stdlib `zipfile`/`xml.etree`), exact-identifier FTS5 boost (`#1042`, `VX-402`, `v2.10`, `ERR_504`), and upgraded `Dgram.retrieve_context()` with inactive-comment stripping, near-duplicate deduplication, deterministic supersession pruning, `token_budget`, and `format_prompt=True` `[MEMORY]` output.
- **`.dgram v2` MoE-Style Cluster-Streamed Storage (`dgram pack` / `build_clusters()`):** Packs embeddings into SQLite `vector_clusters` using pure-NumPy spherical k-means (zero `scikit-learn` dependency) with an `unclustered_ids` delta buffer so live `add_passages()` appends work seamlessly without re-clustering, keeping active vector RAM at a tiny centroid table (`~1.6 MB` for 1M passages).
- **Temporal Inequality Bug Fix (`guards.py`):** Prevented `historical_scope` from filtering out evidence on inequality date claims (`before`, `after`, `prior to`, `by`, `until`, `since`), restoring valid `Both` verdicts on competing pre-/post-cutoff passages.

## 0.6.0 — Numeric Verifier, Selective Dual-Model Escalation & Citation Metadata
- Added deterministic **Numeric, Lab Reference-Range, Strict Boundary, 2-Hop Limit/SLA, and Month-Order Inequality Verifier** (`dynagram.numeric`), lifting `Torture-350` to **`308/350 (88.0%)`** and unseen `Torture-Holdout-60` to **`54/60 (90.0%)`** with **0 regressions** across all 512 prior benchmark cases (`B1`, `G11–G14`).
- Added **`dual`** (`--arm dual`) selective Base→Large escalation mode, reaching **`73.8%` pooled accuracy across 5 sealed panels (`G11–G15`, N=320)** vs `67.5%` raw DeBERTa-Large and `45.6%` legacy baseline.
- Opened sealed `G15` (64 cases): **`fast` = `78.1%` acc / `83.9%` Conflict F1** (beating raw DeBERTa-Large `73.4%` at half the RAM).
- Added **`CITATION.cff`** for native GitHub citation & Zenodo DOI attribution.

## 0.5.4 — Dynagram (`.dgram`) Initial Packaged Release
- Introduced portable **`.dgram`** cartridge format (SQLite + FTS5 + `float16` embeddings + formal symbolic rules).
- Self-contained PEP 621 Python package (`dynagram`) with zero PyTorch or `transformers` dependency — runs offline via ONNX Runtime + `tokenizers`.
- Consolidated all 6 V5.4 architectural root-cause upgrades (`Torture-350`: `64.6% → 86.6%`, unseen `Holdout-60`: `26.7% → 88.3%`, zero regression across `B1`, `G11–G14`, and 10K cartridge).
- Added universal file & folder ingestion (`.md`, `.csv`, `.tsv`, `.json`, `.jsonl`, `.html`, `.ini`, `.env`, `.yaml`, `.txt`, `.log`, optional `.pdf`).
- Added **2-step Entity-Bridge Multi-Hop Retrieval** for cross-passage chains buried in large cartridges.
- Added cartridge hygiene tools: `dgram audit` (contradictions, supersessions, duplicates) and `dgram diff`.
- Added full `dgram` / `dynagram` CLI, local REST API + Web Console (`dgram serve`), and zero-dependency standard JSON-RPC 2.0 **MCP Server** (`dgram mcp`).
