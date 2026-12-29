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

**Dynagram** compiles any folder of messy documents (`.md`, `.csv`, `.json`, `.jsonl`, `.html`, `.ini`, `.env`, `.yaml`, `.txt`, `.pdf`) into a single portable **`.dgram`** file (SQLite + FTS5 + `float16` dense vectors — ~11 MB for 10,000 passages) that hot-swaps in milliseconds with **zero LLM retraining**.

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

# Launch local REST API + interactive browser console
dgram serve medical.dgram --port 8765
```

### 2. Python SDK (3 lines)

```python
from dynagram import Dgram, DynagramEngine

engine = DynagramEngine("fast")  # or "flagship" / "dual"
kb = Dgram.build("./docs", "company.dgram", engine=engine)
res = kb.ask(engine, "Production requires MFA and uses 16 worker threads.")
print(res["answer"], res["support_citations"])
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

### 1. External Sealed Benchmarks (`N = 320` Sealed Cases + `Long-G12`, CPU-only `i3-1215U`)

All 5 sealed panels (`G11–G15`, 64 balanced cases each) and `Long-G12` are sampled from external public **VitaminC** data (not author-written) and SHA-256 locked before evaluation.

| Benchmark | Legacy Baseline | Raw `DeBERTa-Large` | **`Fast` (1.2 GB)** | **`Flagship` (2.4 GB)** | **`Dual` (3.1 GB)** |
|---|---:|---:|---:|---:|---:|
| **`B1`** (N=256) | 83.2% | 59.8% | **83.6%** (F1 83.3%) | **87.5%** (48/48 rules) | — |
| **Sealed `G11`** (N=64) | 56.3% | 71.9% | 68.8% (F1 74.1%) | **76.6%** (**F1 90.3%**) | — |
| **Sealed `G12`** (N=64) | 42.2% | 70.3% | 71.9% (F1 75.9%) | **75.0%** (F1 80.0%) | — |
| **Sealed `G13`** (N=64) | 46.9% | 56.3% | **71.9%** (**F1 81.5%**, 0% FA) | 68.8% (F1 71.4%) | — |
| **Sealed `G14`** (N=64) | 34.4% | 65.6% | 60.9% (F1 75.9%) | **65.6%** (F1 80.0%) | — |
| **Sealed `G15`** (N=64) | 48.4% | 73.4% | **78.1%** (**F1 83.9%**) | 76.6% (F1 80.0%) | **78.1%** (**F1 83.9%**) |
| **5-Panel Sealed Avg (`G11–G15`, N=320)** | **45.6%** | **67.5%** | **70.3%** | **72.5%** | **73.8%** |
| **`Long-G12` (`N=2 → 25 → 100` middle-buried)** | BM25+Qwen: `42.2% → 31.3%` | Raw Base: `71.9% → 59.4%` | **`71.9% → 71.9% → 71.9%`** | **`75.0% → 75.0% → 75.0%`** | **0.0% context rot** |

### 2. Internal Author-Written Diagnostic & Scale Suites *(Not Blind External Benchmarks)*

> **Transparency note:** The suites below were authored internally to expose overlapping failure modes and verify regressions across messy formats and on-disk scale. Because same-author test sets carry author bias, treat these as **internal engineering diagnostics**, not blind third-party benchmarks. Blind external messy cases are welcome via GitHub Issues.

| Internal Diagnostic Suite | Pre-Fix / Baseline | **`Dynagram (.dgram)` v0.6.0** | Notes |
|---|---:|---:|---|
| **10,000-Passage On-Disk Cartridge** | — | **`23 / 24 (95.8%)`** | `11.2 MB` file, `<40 ms` cold open, `~2.7 ms` hot-swap |
| **Natural-Prose Bi-Temporal (24 cases, zero ISO tags)** | Raw Large: `50.0%` | **`100.0%`** (0% FA) | Superseding vs concurrent conflict |
| **`Torture-350` (failure-discovery set, 35 domains)** | Pre-fix: `226/350 (64.6%)` | **`308 / 350 (88.0%)`** | False `Both` cut by **91.4%** |
| **`Torture-Holdout-60` (same-author fresh entities)** | Pre-fix: `16/60 (26.7%)` | **`54 / 60 (90.0%)`** | Zero regression across all 512 external cases |

### 3. Honest Known Ceilings (Where Dynagram Is *Not* Magic)
- **Memory footprint (`~1.25 GB` RAM floor for `fast`):** FP32 ONNX DeBERTa-v3-base is required today because INT8 quantization collapses DeBERTa's disentangled attention. Selective FP16/FP32 mixed precision and 1-bit binary vector tables are targeted for `v0.7.0`.
- **Subtle single-passage `No` recall on clean Wikipedia splits:** `37.5%–62.5%` on `G11–G14` (small DeBERTa NLI models remain conservative on subtle entity/qualifier swaps without explicit negation).
- **English-only default retriever (`all-MiniLM-L6-v2`):** Cross-lingual retrieval (e.g. German/French/Bengali docs) requires swapping in a multilingual embedding ONNX model.
- **Free-form arithmetic & numeric intervals:** Multi-step calculations (`60 kg × 10 mg/kg = 600 mg`), date arithmetic (`2023 + 2 years = 2025`), and open-world geography (`Ohio ∈ US states`) remain outside a 184M-param NLI encoder.

---

## Citation

If you use Dynagram or the `.dgram` cartridge format in research or software, please cite:

```bibtex
@software{rahinuzzaman_2026_dynagram,
  author  = {Sheikh Rahinuzzaman},
  title   = {Dynagram (.dgram): Local, Zero-Context-Rot, Hot-Swappable Knowledge Cartridges},
  version = {0.6.0},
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
