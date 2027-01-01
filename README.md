# Dynagram (`.dgram`)

**Local, zero-context-rot, hot-swappable `.dgram` knowledge cartridges with 4-way claim verification (`Yes` / `No` / `Both` / `Unknown`), conflict detection, bi-temporal resolution, and drop-in MCP / REST / CLI / Python SDK support — running 100% offline on CPU.**

[![PyPI version](https://img.shields.io/pypi/v/dynagram.svg)](https://pypi.org/project/dynagram/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25582616.svg)](https://doi.org/10.5281/zenodo.25582616)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](#installation)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![ONNX CPU](https://img.shields.io/badge/runtime-ONNX%20CPU-orange.svg)](#installation)

<p align="center">
  <img src="https://raw.githubusercontent.com/Mepecapt/dgram/main/assets/demo.gif" alt="Dynagram (.dgram) offline CPU demo" width="840"/>
</p>

---

## Why `.dgram` Cartridges?

Standard LLM prompting and naive vector RAG suffer from four structural failure modes on real-world knowledge:
1. **Context rot ("Lost in the Middle"):** Accuracy degrades as documents grow from 2 to 100+ passages.
2. **Silent conflict blending:** When two sources contradict each other, standard RAG averages or guesses one side instead of flagging **`Both` (Conflict)** with citations.
3. **Temporal & revision blindness:** Old memos, `# commented` config lines, `<del>` HTML tags, `ERRATUM:` targets, and superseded policies poison current answers.
4. **Sibling-record contamination:** Parallel invoices (`#1042` vs `#1043`), drug formulary rows, `[staging]` vs `[production]` configs, and `v2.1` vs `v2.10` versions trigger false alarms or dangerous slips.

**Dynagram** compiles any folder of messy documents (`.md`, `.csv`, `.json`, `.jsonl`, `.html`, `.ini`, `.env`, `.yaml`, `.docx`, `.txt`, `.pdf`) into a single portable **`.dgram`** file (SQLite + FTS5 + `float16` dense vectors — ~11 MB for 10,000 passages) that hot-swaps in milliseconds with **zero LLM retraining**. Supports **English** and **native Bangla (`--lang bn`)**.

---

## Architecture

```
Messy Docs (.md/.csv/.json/.ini/.env/.html/.pdf/.txt)
        │
        ▼
 [Ingestion Preprocessor & Context Binder]
   • Table/CSV header binding (`TableRow`)  • JSON/INI/Markdown/EHR scope binding
   • <del>/<ins>, git diff -/+, # comments  • ($4.2M) accounting losses, OCR/PDF/Unicode cleanup
        │
        ▼
   ┌───────────────────────────┐
   │  Portable `.dgram` File   │  (SQLite + FTS5 BM25 + float16 384-d vectors + formal rules)
   └───────────────────────────┘
        │
        ▼
 [Query Intent Router] ──► Wh-questions / bare lookups ──► Open-QA (Found / Conflict + False-Premise Guard)
        │ (Declarative + Polar Yes/No normalized)
        ▼
 [Zero-Context-Rot Hybrid Funnel] (FTS5 BM25 + Dense RRF + Cross-Encoder + 2-Step Entity-Bridge Hop)
        │
        ▼
 [Dynagram Verification Engine (FP32 ONNX DeBERTa-v3)]
   • Strict Symbolic Logic Core (deductive rules)
   • Sibling-Record & Cross-Scope Identity Isolation
   • Precision Unit/Version Guard (mg/kg, mg/mcg, °C/°F, v2.1 vs v2.10)
   • Triangular Cross-Evidence NLI + Diff Micro-Windows
   • Active-vs-Superseded Revision Authority & Bi-Temporal Resolver
   • Guarded Joint Multi-Passage NLI Fallback (multi-hop / split conjuncts)
        │
        ▼
 Verdict: Yes | No | Both (Conflict) | Unknown | Found | Conflict  + Exact Source Citations
```

---

## Installation

```bash
pip install dynagram

# Optional extras:
pip install "dynagram[pdf]"   # PDF ingestion via pypdf
pip install "dynagram[yaml]"  # YAML ingestion via PyYAML
```

On first run, ONNX models (~750 MB total for `fast`, zero PyTorch required) are automatically cached in `~/.cache/dynagram/models` (override with `DYNAGRAM_MODEL_DIR`).

---

## Quickstart

### 1. CLI (`dgram`)

```bash
# Check ONNX model cache & runtime health
dgram doctor

# Compile a messy folder of docs into a portable .dgram cartridge
dgram build ./docs -o medical.dgram --name "Hospital Formulary 2026"

# Verify claims, polar questions, or bare keyword lookups
dgram ask medical.dgram "Can I prescribe Velorixin-4 for acute pediatric migraine?"
dgram ask medical.dgram "Did Neurovexa reduce 30-day seizure recurrence?"
dgram ask medical.dgram "velorixin"

# Audit a cartridge for internal contradictions, superseded updates & duplicates
dgram audit medical.dgram

# Diff two cartridge versions
dgram diff medical_v1.dgram medical_v2.dgram

# Optimize local NLI models to low-RAM (32k vocab + FFN MatMulNBits, Attn FP32): ~280 MiB RSS!
pip install "dynagram[optimize]"
dgram optimize --arm fast              # 704 MB -> 119 MB disk, ~1,245 MiB -> ~280 MiB RAM

# Native Bangla (.dgram v2 + pruned multilingual-e5-small + mDeBERTa-v3 bn_fast_opt):
dgram optimize --arm bn_fast --lang bn # 1,290 MB -> 199 MB total Bangla stack
dgram build ./bn_docs -o bn.dgram --lang bn --pack
dgram ask bn.dgram "ঢাকা বাংলাদেশের রাজধানী।" --arm bn_fast

# Pack large cartridges into .dgram v2 IVF vector_clusters for SSD streaming
dgram pack knowledge.dgram

# Launch local REST API + interactive browser console
dgram serve medical.dgram --port 8765
```

### 2. Python SDK (3 lines) & Zero-VRAM LLM Memory Bridge

```python
from dynagram import Dgram, DynagramEngine

engine = DynagramEngine("fast")  # or "flagship" / "dual" / "bn_fast"
kb = Dgram.build("./docs", "company.dgram", engine=engine)
res = kb.ask(engine, "Production requires MFA and uses 16 worker threads.")
print(res["answer"], res["support_citations"])
```

Plug `.dgram v2` directly into any local LLM (English or Bangla) at **`~129–146 MiB` CPU RAM and `0 MB` GPU VRAM**:

```python
from dynagram import Dgram, HybridAntiRotRetriever

ret = HybridAntiRotRetriever(profile="bn")  # or profile="en"
kb = Dgram.open("bn_knowledge.dgram", read_only=True)
mem = kb.retrieve_context(ret, "বর্তমানে ই-পাসপোর্ট ফি কত টাকা?", k=5, use_cross=False, format_prompt=True)
prompt = f"{mem['context_block']}\n\nপ্রশ্ন: বর্তমানে ই-পাসপোর্ট ফি কত টাকা?\nউত্তর:"
```

### 3. Drop-In MCP Server (Antigravity / Claude Desktop / Cursor)

```json
{
  "mcpServers": {
    "company-knowledge": {
      "command": "dgram",
      "args": ["mcp", "/path/to/company.dgram"]
    }
  }
}
```

Exposed MCP tools: `dgram_ask`, `dgram_search`, `dgram_info`, `dgram_audit`, `dgram_add_fact`.

### 4. Local REST API (`dgram serve`)

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | `GET` | Interactive `.dgram` browser console |
| `/v1/health` | `GET` | Version & active engine arm |
| `/v1/info` | `GET` | Active cartridge stats + hot-swappable `.dgram` list |
| `/v1/ask` | `POST` | `{"query": "..."}` → 4-way verdict + exact citations |
| `/v1/search` | `POST` | `{"query": "...", "k": 5}` → fast hybrid retrieval |
| `/v1/ingest` | `POST` | `{"text": "...", "source": "...", "is_rule": false}` → live append |
| `/v1/swap` | `POST` | `{"cartridge": "other.dgram"}` → millisecond hot-swap |
| `/v1/audit` | `GET` | Contradiction, supersession & duplicate audit |

---

## Verified Benchmarks & Honest Limitations

All NLI models used have **zero VitaminC / SICK training overlap** (`lquint/DeBERTa-v3-base-mnli-fever-anli-onnx` and `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, FP32 ONNX).

### 1. External Sealed Benchmarks (`N = 384` Across 6 Sealed Panels `G11–G16` + `Long-G12`, CPU-only `i3-1215U`)

All 6 sealed panels (`G11–G16`, 64 balanced cases each) and `Long-G12` are sampled from external public **VitaminC** data (not author-written) and SHA-256 locked before evaluation.

| Benchmark | Legacy Baseline | Raw `DeBERTa-Large` | `v0.6.0 Fast` (1.25 GB) | **`v0.6.1 Fast` (~280 MiB)** | `v0.6.0 Flagship` (2.43 GB) | **`v0.6.1 Dual` (~750 MiB)** |
|---|---:|---:|---:|---:|---:|---:|
| **`B1`** (N=256) | 83.2% | 59.8% | 83.6% | — | **87.5%** (48/48 rules) | — |
| **Sealed `G11`** (N=64) | 56.3% | 71.9% | 68.8% | **73.4%** (F1 78.6%) | **76.6%** (F1 90.3%) | **76.6%** (F1 85.7%, **0% FA**) |
| **Sealed `G12`** (N=64) | 42.2% | 70.3% | 71.9% | 71.9% (F1 71.4%) | 75.0% (F1 80.0%) | **75.0%** (F1 82.8%, 2.1% FA) |
| **Sealed `G13`** (N=64) | 46.9% | 56.3% | 71.9% | 68.8% (0% FA) | 68.8% (F1 71.4%) | **73.4%** (F1 76.9%, **0% FA**) |
| **Sealed `G14`** (N=64) | 34.4% | 65.6% | 60.9% | 68.8% (F1 78.6%) | 65.6% (F1 80.0%) | **71.9%** (F1 82.8%, 2.1% FA) |
| **Sealed `G15`** (N=64) | 48.4% | 73.4% | **78.1%** | 76.6% (F1 86.7%) | 76.6% (F1 80.0%) | 76.6% (F1 81.3%) |
| **Sealed `G16`** (N=64) | — | — | 67.2% (1,001 MiB) | **67.2%** (**277 MiB**) | **71.9%** (2,014 MiB) | 70.3% (**744 MiB**) |
| **6-Panel External Avg (`G11–G16`, N=384)** | — | — | 69.8% (268/384) | **71.1%** (273/384) | 72.4% (278/384) | **74.0%** (284/384) |
| **Peak Process RSS (RAM)** | ~1,690 MiB | ~2,433 MiB | ~1,001–1,245 MiB | **~277–284 MiB** *(4× less!)* | ~2,014–2,433 MiB | **~744–756 MiB** *(4× less!)* |
| **Model Disk Footprint** | ~1,066 MB | 1,661 MB | 704 MB | **119 MB** *(5.9× smaller!)* | 1,661 MB | **759 MB** *(3.1× smaller!)* |
| **`Long-G12` (`N=2 → 25 → 100` middle-buried)** | BM25+Qwen: `42.2% → 31.3%` | Raw Base: `71.9% → 59.4%` | `71.9%` flat | — | **`75.0%` flat** | **0.0% context rot** |

### 2. Internal Author-Written Diagnostic & Scale Suites *(Not Blind External Benchmarks)*

> **Transparency note:** The suites below were authored internally to expose overlapping failure modes and verify regressions across messy formats and on-disk scale. Because same-author test sets carry author bias, treat these as **internal engineering diagnostics**, not blind third-party benchmarks. Blind external messy cases are welcome via GitHub Issues.

| Internal Diagnostic Suite | Pre-Fix / Baseline | **`Dynagram (.dgram)` v0.6.1** | Notes |
|---|---:|---:|---|
| **10,000-Passage On-Disk Cartridge (`.dgram v2`, EN)** | `v0.6.0`: 95.8% (`1,245 MiB`) | **`23 / 24 (95.8%)`** | **`328 MiB` Peak RSS** (`129 MiB` retrieve-only @ `16.3 ms`, `192 KB` centroid RAM) |
| **2,025-Passage Bangla Cartridge (`.dgram v2`, BN)** | Unpruned multi: `1,290 MB` disk | **Recall@5 `16/16` · Verify `20/20`** | **`146 MiB` Peak RSS** (`7.4 ms`, `0 MB` VRAM) retrieve-only; **`385 MiB`** full 4-way (`199 MB` disk) |
| **Natural-Prose Bi-Temporal (24 cases, zero ISO tags)** | Raw Large: `50.0%` | **`100.0%`** (0% FA) | Superseding vs concurrent conflict |
| **`Torture-350` (failure-discovery set, 35 domains)** | Pre-fix: `226/350 (64.6%)` | **`308 / 350 (88.0%)`** | False `Both` cut by **91.4%** |
| **`Torture-Holdout-60` (same-author fresh entities)** | Pre-fix: `16/60 (26.7%)` | **`54 / 60 (90.0%)`** | Zero regression across all 512 external cases |

### 3. Honest Known Ceilings (Where Dynagram Is *Not* Magic)
- **Out-of-the-box vs optimized RAM:** Default ONNX Runtime arena tuning cuts unoptimized FP32 `fast` from `~1,245 MiB` → `~617 MiB` automatically; running `pip install "dynagram[optimize]" && dgram optimize --arm fast` drops it further to **`~277–284 MiB` RSS / `119 MB` disk** with zero training.
- **Subtle single-passage `No` recall on clean Wikipedia splits:** `37.5%–68.8%` across `G11–G16` (small DeBERTa NLI models remain conservative on subtle entity/qualifier swaps without explicit negation).
- **Native Bangla support (`--lang bn` / `--arm bn_fast`):** Ships with pruned `Xenova/multilingual-e5-small` (`37.2 MB`), lazy `mmarco-mMiniLMv2` (`37.8 MB`), and `mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (`123.7 MB`, `44,032` Bangla+EN vocab), plus NFC + Bengali ZWJ (`র‍্যাব`) preservation, `০–৯` ↔ `0–9` cross-script FTS5 matching, Bangla polar/Wh query routing, and Bangla bi-temporal dates. Models download on demand only when `--lang bn` / `bn_fast` is requested. Note: standalone Bangla 4-way verification has been tested on our internal 2,025-passage suite (`20/20`), not yet on an external blind Bangla NLI benchmark.
- **Free-form arithmetic & numeric intervals:** Multi-step calculations (`60 kg × 10 mg/kg = 600 mg`), date arithmetic (`2023 + 2 years = 2025`), and open-world geography (`Ohio ∈ US states`) remain outside a 184M-param NLI encoder.

---

## Citation

If you use Dynagram or the `.dgram` cartridge format in research or software, please cite:

```bibtex
@software{rahinuzzaman_2026_dynagram,
  author  = {Sheikh Rahinuzzaman},
  title   = {Dynagram (.dgram): Local, Zero-Context-Rot, Hot-Swappable Knowledge Cartridges},
  version = {0.6.1},
  year    = {2026},
  doi     = {10.5281/zenodo.25582616},
  url     = {https://github.com/Mepecapt/dgram}
}
```

---

## License & Attribution

Copyright © 2026 **Sheikh Rahinuzzaman**.  
Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

Redistributions and derivative works must retain the copyright notice, [LICENSE](LICENSE), and [NOTICE](NOTICE) attribution file, and state significant modifications.
