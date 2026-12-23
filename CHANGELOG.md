# Changelog

## 0.6.0 — V5.5 Vivid Numeric Verifier, Selective Dual-Model Escalation & Citation Metadata
- Added deterministic **Numeric, Lab Reference-Range, Strict Boundary, 2-Hop Limit/SLA, and Month-Order Inequality Verifier** (`dynagram.numeric`), lifting `Torture-350` to **`308/350 (88.0%)`** and unseen `Torture-Holdout-60` to **`54/60 (90.0%)`** with **0 regressions** across all 512 prior benchmark cases (`B1`, `G11–G14`).
- Added **`vivid_dual`** (`--arm dual`) selective Base→Large escalation mode, reaching **`73.8%` pooled accuracy across 5 sealed panels (`G11–G15`, N=320)** vs `67.5%` raw DeBERTa-Large and `45.6%` legacy `V4.29`.
- Opened sealed `G15` (64 cases): **`vivid_fast` = `78.1%` acc / `83.9%` Conflict F1** (beating raw DeBERTa-Large `73.4%` at half the RAM).
- Added **`CITATION.cff`** for native GitHub citation & Zenodo DOI attribution.

## 0.5.4 — Dynagram Vivid (`.dgram`) Initial Packaged Release
- Introduced portable **`.dgram`** cartridge format (SQLite + FTS5 + `float16` embeddings + formal symbolic rules).
- Self-contained PEP 621 Python package (`dynagram-vivid`) with zero PyTorch or `transformers` dependency — runs offline via ONNX Runtime + `tokenizers`.
- Consolidated all 6 V5.4 architectural root-cause upgrades (`Torture-350`: `64.6% → 86.6%`, unseen `Holdout-60`: `26.7% → 88.3%`, zero regression across `B1`, `G11–G14`, and 10K cartridge).
- Added universal file & folder ingestion (`.md`, `.csv`, `.tsv`, `.json`, `.jsonl`, `.html`, `.ini`, `.env`, `.yaml`, `.txt`, `.log`, optional `.pdf`).
- Added **2-step Entity-Bridge Multi-Hop Retrieval** for cross-passage chains buried in large cartridges.
- Added cartridge hygiene tools: `dgram audit` (contradictions, supersessions, duplicates) and `dgram diff`.
- Added full `dgram` / `dynagram` CLI, local REST API + Web Console (`dgram serve`), and zero-dependency standard JSON-RPC 2.0 **MCP Server** (`dgram mcp`).
