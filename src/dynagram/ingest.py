"""
Dynagram — Universal Document Loader & Messy-Data Ingestion Preprocessor
===============================================================================
Loads real files and folders (.txt, .md, .csv, .json, .jsonl, .html, .ini,
.env, .yaml, .pdf) into clean, context-bound passages for `.dgram` cartridges:
  - Markdown heading-scoped sections & pipe tables (auto-bound to `TableRow`)
  - CSV files (auto-bound column headers onto every row)
  - JSON / JSONL objects (linearized with primary key scope isolation)
  - INI / .env configs (section-scoped, `#` comments marked `[INACTIVE_COMMENT]`)
  - Raw HTML (`<del>/<ins>` revision semantics preserved)
  - Git diffs (`- old` / `+ new` linearized cleanly)
  - Accounting losses (`($4.2M)`), OCR hyphens, PDF page breaks, Unicode NFKC,
    and clinical shorthand (`NKDA`, `PO BID/QD`, `Hx`, `r/o`).
"""
from pathlib import Path
import csv
import html as _html
import io
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

ZERO_WIDTH_RE = re.compile(r"[\u200b\ufeff\u00ad]|(?<![\u0980-\u09FF])[\u200c\u200d]|[\u200c\u200d](?![\u0980-\u09FF])")
FULLWIDTH_TRANS = str.maketrans({chr(c): chr(c - 0xFEE0) for c in range(0xFF01, 0xFF5F)})
OCR_HYPHEN_RE = re.compile(r"\b([A-Za-z]{2,})-\s+([a-z]{2,})\b")
PDF_BREAK_RE = re.compile(r"\s*\n\s*-{2,}\s*[^\n]{0,60}\bPAGE\b[^\n]{0,40}-{2,}\s*\n\s*", re.I)

HTML_TAG_CHECK_RE = re.compile(r"<(?:tr|td|th|p|div|span|strong|em|b|i|del|ins|s|li|ul|ol|br|h[1-6])\b", re.I)
HTML_DEL_INS_RE = re.compile(r"<(?:del|s)\b[^>]*>(.*?)</(?:del|s)>\s*<ins\b[^>]*>(.*?)</ins>", re.I | re.S)
HTML_DEL_ONLY_RE = re.compile(r"<(?:del|s)\b[^>]*>(.*?)</(?:del|s)>", re.I | re.S)
HTML_ANY_TAG_RE = re.compile(r"<[^>]+>")

ACCT_NEG_RE = re.compile(r"\(\s*\$([0-9][0-9,.]*\s*[KMBTkmbt]?)\s*\)")
COMMENT_KV_RE = re.compile(r"^\s*#\s*([A-Z][A-Z0-9_]{2,})\s*=\s*(.+)$")
ACTIVE_KV_RE = re.compile(r"^\s*([A-Z][A-Z0-9_]{2,})\s*=\s*(.+)$")
INI_BLOCK_RE = re.compile(r"^\s*\[([A-Za-z0-9_.-]+)\]\s*\n(.+)$", re.S)
MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+([^\n]+)\n(.+)$", re.S)
PAREN_ENTITY_RE = re.compile(r"\(([A-Z][A-Za-z0-9_-]{2,}(?:\s+[A-Z][A-Za-z0-9_-]+)?)\)")
PATIENT_HDR_RE = re.compile(r"^\s*(Patient\s+[A-Za-z0-9-]+)\b")
EHR_CHILD_RE = re.compile(r"^\s*(Family\s+Hx|Assessment(?:/Plan)?|Medications?|Labs?|Vitals?|Allergies|Plan|History)\s*:", re.I)
CLINICAL_CUE_RE = re.compile(r"\b(?:Patient|NKDA|PO\s+(?:BID|TID|QD)|Hx\s+of|r/o|HbA1c|mg|mcg|mEq/L|g/dL|Medications?:|Labs?:)\b")

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl", ".html", ".htm", ".ini", ".cfg", ".env", ".yaml", ".yml", ".pdf", ".docx", ".log"}


def normalize_unicode_and_noise(text: str) -> str:
    t = unicodedata.normalize("NFC", text)
    t = ZERO_WIDTH_RE.sub("", t)
    t = t.translate(FULLWIDTH_TRANS)
    t = PDF_BREAK_RE.sub(" ", t)
    t = OCR_HYPHEN_RE.sub(r"\1\2", t)
    return t


def normalize_html(text: str) -> str:
    if not HTML_TAG_CHECK_RE.search(text) and "&deg;" not in text and "&ge;" not in text and "&le;" not in text:
        return text
    t = HTML_DEL_INS_RE.sub(lambda m: f"{m.group(2).strip()} (updated; no longer {m.group(1).strip()})", text)
    t = HTML_DEL_ONLY_RE.sub(lambda m: f"(removed; no longer {m.group(1).strip()})", t)
    t = re.sub(r"</t[dh]>\s*<t[dh][^>]*>", " | ", t, flags=re.I)
    t = HTML_ANY_TAG_RE.sub(" ", t)
    t = t.replace("&deg;", " degrees ")
    t = _html.unescape(t)
    return re.sub(r"\s+", " ", t).strip()


def normalize_git_diff(text: str) -> str:
    if "\n- " not in text and not text.startswith("- ") and "diff --git" not in text:
        return text
    removed, added = [], []
    for ln in text.splitlines():
        if ln.startswith("- ") and not ln.startswith("---"):
            removed.append(ln[2:].strip())
        elif ln.startswith("+ ") and not ln.startswith("+++"):
            added.append(ln[2:].strip())
    if not (removed and added):
        return text
    rem_s, add_s = "; ".join(removed), "; ".join(added)
    return f"Active configuration after commit: {add_s}. (Removed old setting: {rem_s}; {rem_s} is no longer active.)"


def normalize_accounting(text: str) -> str:
    if "($" not in text and "( $" not in text:
        return text
    return ACCT_NEG_RE.sub(lambda m: f"-${m.group(1)} (negative loss of ${m.group(1)})", text)


def normalize_clinical_shorthand(text: str) -> str:
    if not CLINICAL_CUE_RE.search(text):
        return text
    t = text
    t = re.sub(r"\bNKDA\b", "No Known Drug Allergies (NKDA, no drug allergies)", t)
    t = re.sub(r"\bPO\s+BID\b", "by mouth orally twice daily (PO BID)", t)
    t = re.sub(r"\bPO\s+TID\b", "by mouth orally three times daily (PO TID)", t)
    t = re.sub(r"\bPO\s+QD\b", "by mouth orally once daily (PO QD)", t)
    t = re.sub(r"\b(\d+(?:\.\d+)?\s*(?:mg|mcg|g|mL))\s+PO\b", r"\1 by mouth orally (PO)", t)
    t = re.sub(r"\bHx\s+of\b", "history of", t)
    t = re.sub(r"\bType\s+2\s+DM\b", "Type 2 diabetes mellitus", t)
    t = re.sub(r"\br/o\b", "rule out (unconfirmed, not yet diagnosed)", t)
    return t


def _try_parse_json_line(text: str) -> str | None:
    s = text.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return None
    try:
        obj = json.loads(s)
    except Exception:
        return None
    if not isinstance(obj, dict) or not obj:
        return None
    lead_k = next((k for k in ("service", "name", "id", "product", "drug", "model", "host", "env", "key") if k in obj), None)
    parts = []
    for k, v in obj.items():
        if k == lead_k:
            continue
        vs = ("true (yes)" if v else "false (no)") if isinstance(v, bool) else str(v)
        parts.append(f"{k.replace('_', ' ')} is {vs}")
    if lead_k is not None:
        return f"For {obj[lead_k]} ({lead_k}={obj[lead_k]}): " + "; ".join(parts) + "."
    return "; ".join(parts) + "."


def _try_parse_ini_block(text: str) -> str | None:
    m = INI_BLOCK_RE.match(text)
    if not m:
        return None
    sec, body = m.group(1).strip(), m.group(2).strip()
    kv_lines = [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not kv_lines or not all("=" in ln or ":" in ln for ln in kv_lines):
        return None
    parts = []
    for ln in kv_lines:
        sep = "=" if "=" in ln else ":"
        k, v = [x.strip() for x in ln.split(sep, 1)]
        vl = v.lower()
        v_disp = "true (enabled / required)" if vl == "true" else ("false (disabled / not required)" if vl == "false" else v)
        parts.append(f"{k} is {v_disp}")
    return f"In [{sec}] environment ({sec}): " + "; ".join(parts) + "."


def _is_pipe_row(s: str) -> bool:
    st = s.strip()
    return st.startswith("|") and st.endswith("|") and st.count("|") >= 3


def _split_pipe_row(s: str) -> list[str]:
    return [c.strip() for c in s.strip().strip("|").split("|")]


def _is_md_separator(cells: list[str]) -> bool:
    return all(re.fullmatch(r"[:\-\s]+", c or "-") for c in cells)


def _try_expand_table_or_csv_batch(items: list[dict]) -> list[dict] | None:
    if len(items) < 2:
        return None
    texts = [it["text"].strip() for it in items]

    if all(_is_pipe_row(t) for t in texts):
        headers = _split_pipe_row(texts[0])
        out = []
        for idx, it in enumerate(items[1:], 1):
            cells = _split_pipe_row(texts[idx])
            if _is_md_separator(cells) or len(cells) != len(headers):
                continue
            lead = cells[0]
            attrs = [f"{headers[k]} is {cells[k]}" for k in range(1, len(headers))]
            new_it = dict(it)
            new_it["text"] = f"TableRow ({lead}): {headers[0]} is {lead}; " + "; ".join(attrs) + "."
            out.append(new_it)
        return out if out else None

    first = texts[0]
    if "," in first and " " not in first and all("," in t for t in texts[1:]):
        headers = [h.strip() for h in first.split(",")]
        if len(headers) >= 3 and all(re.fullmatch(r"[A-Za-z0-9_.-]+", h) for h in headers):
            if all(len(t.split(",")) == len(headers) for t in texts[1:]):
                out = []
                for idx, it in enumerate(items[1:], 1):
                    vals = [v.strip() for v in texts[idx].split(",")]
                    attrs = [f"{headers[k].replace('_', ' ')} is {vals[k]}" for k in range(len(headers))]
                    new_it = dict(it)
                    new_it["text"] = f"TableRow ({vals[0]}, {vals[1]}): " + "; ".join(attrs) + "."
                    out.append(new_it)
                return out if out else None
    return None


def preprocess_batch(items: list[dict]) -> list[dict]:
    """Batch-aware ingestion cleaner and context binder."""
    if not items:
        return []
    expanded = _try_expand_table_or_csv_batch(items)
    work = expanded if expanded is not None else [dict(it) for it in items]

    patient_id = None
    m_pat = PATIENT_HDR_RE.match(work[0]["text"])
    if m_pat and len(work) >= 2:
        patient_id = m_pat.group(1)

    md_entities = []
    for it in work:
        mh = MD_HEADING_RE.match(it["text"])
        if mh:
            me = PAREN_ENTITY_RE.search(mh.group(1))
            if me:
                md_entities.append(me.group(1))
    shared_md_entity = md_entities[0] if (len(md_entities) >= 1 and len(set(md_entities)) == 1) else None

    out = []
    for idx, it in enumerate(work):
        raw = it["text"].strip()
        if not raw:
            continue

        mc = COMMENT_KV_RE.match(raw)
        if mc:
            new_it = dict(it)
            new_it["text"] = f"[INACTIVE_COMMENT] Commented-out inactive line (NOT active): {mc.group(1)}={mc.group(2).strip()}"
            out.append(new_it)
            continue

        j_txt = _try_parse_json_line(raw)
        if j_txt is not None:
            new_it = dict(it)
            new_it["text"] = normalize_unicode_and_noise(j_txt)
            out.append(new_it)
            continue

        ini_txt = _try_parse_ini_block(raw)
        if ini_txt is not None:
            new_it = dict(it)
            new_it["text"] = normalize_unicode_and_noise(ini_txt)
            out.append(new_it)
            continue

        t = normalize_clinical_shorthand(normalize_accounting(normalize_git_diff(normalize_html(normalize_unicode_and_noise(raw)))))

        mh = MD_HEADING_RE.match(t)
        if mh:
            hdr = mh.group(1).strip()
            body = re.sub(r"^\s*[-*]\s*", "", mh.group(2).strip(), flags=re.M)
            body = "; ".join(ln.strip() for ln in body.splitlines() if ln.strip())
            if shared_md_entity and shared_md_entity.casefold() not in hdr.casefold() and shared_md_entity.casefold() not in body.casefold():
                hdr = f"{hdr} ({shared_md_entity})"
            t = f"{hdr}: {body}"

        if patient_id and idx > 0 and patient_id.casefold() not in t.casefold() and EHR_CHILD_RE.match(t):
            if re.match(r"^\s*Family\s+Hx\s*:", t, re.I):
                t = f"{patient_id} — Family history (relatives, NOT {patient_id} personally): " + t.split(":", 1)[1].strip()
            else:
                t = f"{patient_id} — {t}"

        new_it = dict(it)
        new_it["text"] = t
        out.append(new_it)

    return out


# =============================================================================
# Real File & Folder Loaders (.md, .txt, .csv, .json, .jsonl, .html, .ini, .env, .yaml, .pdf)
# =============================================================================
def _chunk_markdown(raw: str, source: str) -> list[dict]:
    """Split Markdown by headings and pipe tables while preserving section context."""
    items = []
    lines = raw.splitlines()
    buf = []
    cur_heading = ""
    i = 0
    while i < len(lines):
        ln = lines[i]
        # Pipe table block
        if _is_pipe_row(ln):
            if buf:
                body = "\n".join(buf).strip()
                if body:
                    items.append({"text": f"{cur_heading}\n{body}" if cur_heading else body, "source": source})
                buf = []
            tbl = []
            while i < len(lines) and _is_pipe_row(lines[i]):
                tbl.append({"text": lines[i], "source": source})
                i += 1
            expanded = _try_expand_table_or_csv_batch(tbl)
            items.extend(expanded if expanded else tbl)
            continue
        if re.match(r"^\s*#{1,6}\s+", ln):
            if buf:
                body = "\n".join(buf).strip()
                if body:
                    items.append({"text": f"{cur_heading}\n{body}" if cur_heading else body, "source": source})
                buf = []
            cur_heading = ln.strip()
        elif not ln.strip():
            if buf:
                body = "\n".join(buf).strip()
                if body:
                    items.append({"text": f"{cur_heading}\n{body}" if cur_heading else body, "source": source})
                buf = []
        else:
            buf.append(ln)
        i += 1
    if buf:
        body = "\n".join(buf).strip()
        if body:
            items.append({"text": f"{cur_heading}\n{body}" if cur_heading else body, "source": source})
    return items


def _load_csv_file(raw: str, source: str, delimiter: str = ",") -> list[dict]:
    reader = list(csv.reader(io.StringIO(raw), delimiter=delimiter))
    rows = [r for r in reader if any(c.strip() for c in r)]
    if len(rows) < 2:
        return [{"text": raw.strip(), "source": source}] if raw.strip() else []
    headers = [h.strip() for h in rows[0]]
    out = []
    for r in rows[1:]:
        if len(r) != len(headers):
            continue
        vals = [v.strip() for v in r]
        lead = f"{vals[0]}, {vals[1]}" if len(vals) >= 2 else vals[0]
        attrs = [f"{headers[k].replace('_', ' ')} is {vals[k]}" for k in range(len(headers))]
        out.append({"text": f"TableRow ({lead}): " + "; ".join(attrs) + ".", "source": source})
    return out


def _load_ini_file(raw: str, source: str) -> list[dict]:
    blocks = []
    cur = []
    for ln in raw.splitlines():
        if re.match(r"^\s*\[[^\]]+\]\s*$", ln):
            if cur:
                blocks.append("\n".join(cur))
            cur = [ln.strip()]
        elif ln.strip():
            cur.append(ln)
    if cur:
        blocks.append("\n".join(cur))
    return [{"text": b, "source": source} for b in blocks if b.strip()]


def _load_docx_file(path: Path, source: str) -> list[dict]:
    """Zero-dependency Word (.docx) loader supporting paragraphs, headings, and tables."""
    W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    items: list[dict] = []
    with zipfile.ZipFile(path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            return []
        root = ET.fromstring(zf.read("word/document.xml"))
    body = root.find(f"{W_NS}body")
    if body is None:
        return []

    def _text_of(elem) -> str:
        parts = []
        for node in elem.iter():
            if node.tag == f"{W_NS}t" and node.text:
                parts.append(node.text)
            elif node.tag in (f"{W_NS}tab", f"{W_NS}br"):
                parts.append(" ")
        return re.sub(r"\s+", " ", "".join(parts)).strip()

    cur_heading = ""
    for child in body:
        if child.tag == f"{W_NS}p":
            txt = _text_of(child)
            if not txt:
                continue
            pstyle = child.find(f"{W_NS}pPr/{W_NS}pStyle")
            style_val = pstyle.attrib.get(f"{W_NS}val", "") if pstyle is not None else ""
            if style_val.lower().startswith("heading"):
                cur_heading = txt
            else:
                items.append({"text": f"{cur_heading}: {txt}" if cur_heading else txt, "source": source})
        elif child.tag == f"{W_NS}tbl":
            rows = []
            for tr in child.findall(f"{W_NS}tr"):
                cells = [_text_of(tc) for tc in tr.findall(f"{W_NS}tc")]
                if any(cells):
                    rows.append(cells)
            if len(rows) >= 2 and len(rows[0]) >= 2:
                headers = rows[0]
                for r in rows[1:]:
                    if len(r) != len(headers):
                        continue
                    lead = f"{r[0]}, {r[1]}" if len(r) >= 2 else r[0]
                    attrs = [f"{headers[k]} is {r[k]}" for k in range(len(headers))]
                    items.append({"text": f"TableRow ({lead}): " + "; ".join(attrs) + ".", "source": source})
            else:
                for r in rows:
                    items.append({"text": " | ".join(c for c in r if c), "source": source})
    return items


def _unpack_structured_passage(obj, fallback_source: str) -> dict | None:
    """If a JSON/JSONL dict is already a passage object (`{"text": ..., "title": ...}`), preserve its metadata."""
    if not isinstance(obj, dict):
        return None
    txt = obj.get("text")
    if not isinstance(txt, str) or not txt.strip():
        return None
    meta_keys = {"text", "title", "source", "timestamp", "date", "id", "url", "domain", "lang"}
    if set(obj.keys()).issubset(meta_keys):
        return {
            "text": txt.strip(),
            "title": str(obj.get("title", "") or "").strip(),
            "source": str(obj.get("source", "") or fallback_source).strip(),
            "timestamp": str(obj.get("timestamp", obj.get("date", "")) or "").strip(),
        }
    return None


def load_file(path: Path | str) -> list[dict]:
    """Load a single file into passage dicts ready for `Dgram.add_passages`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {p}")
    ext = p.suffix.lower()
    src = p.name

    if ext == ".docx":
        return _load_docx_file(p, src)

    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise ImportError("PDF ingestion requires `pip install pypdf` (or `pip install dynagram[pdf]`).") from e
        reader = PdfReader(str(p))
        items = []
        for idx, page in enumerate(reader.pages, 1):
            txt = (page.extract_text() or "").strip()
            for para in re.split(r"\n\s*\n+", txt):
                if para.strip():
                    items.append({"text": para.strip(), "source": f"{src}#p{idx}"})
        return items

    raw = p.read_text(encoding="utf-8", errors="replace")
    if ext in (".csv", ".tsv"):
        return _load_csv_file(raw, src, delimiter="\t" if ext == ".tsv" else ",")
    if ext == ".jsonl":
        out = []
        for i, ln in enumerate(raw.splitlines(), 1):
            s = ln.strip()
            if not s:
                continue
            try:
                parsed = json.loads(s)
                unpacked = _unpack_structured_passage(parsed, f"{src}:L{i}")
                if unpacked is not None:
                    out.append(unpacked)
                    continue
            except Exception:
                pass
            out.append({"text": s, "source": f"{src}:L{i}"})
        return out
    if ext == ".json":
        obj = json.loads(raw)
        if isinstance(obj, list):
            out = []
            for i, el in enumerate(obj):
                unpacked = _unpack_structured_passage(el, f"{src}[{i}]")
                if unpacked is not None:
                    out.append(unpacked)
                else:
                    out.append({"text": json.dumps(el, ensure_ascii=False) if isinstance(el, dict) else str(el), "source": f"{src}[{i}]"})
            return out
        if isinstance(obj, dict):
            unpacked = _unpack_structured_passage(obj, src)
            if unpacked is not None:
                return [unpacked]
            return [{"text": json.dumps(obj, ensure_ascii=False), "source": src}]
        return [{"text": str(obj), "source": src}]
    if ext in (".ini", ".cfg"):
        return _load_ini_file(raw, src)
    if ext == ".env":
        return [{"text": ln.strip(), "source": f"{src}:L{i}"} for i, ln in enumerate(raw.splitlines(), 1) if ln.strip()]
    if ext in (".md", ".markdown"):
        return _chunk_markdown(raw, src)
    if ext in (".html", ".htm"):
        # Split by block-level HTML tags
        blocks = re.split(r"</(?:p|tr|div|li|h[1-6])>", raw, flags=re.I)
        return [{"text": b.strip(), "source": src} for b in blocks if HTML_ANY_TAG_RE.sub("", b).strip()]
    if ext in (".yaml", ".yml"):
        try:
            import yaml
            doc = yaml.safe_load(raw)
            if isinstance(doc, list):
                return [{"text": json.dumps(el, ensure_ascii=False) if isinstance(el, dict) else str(el), "source": f"{src}[{i}]"} for i, el in enumerate(doc)]
            if isinstance(doc, dict):
                return [{"text": json.dumps({k: v}, ensure_ascii=False), "source": f"{src}:{k}"} for k, v in doc.items()]
        except Exception:
            pass

    # Default (.txt, .log, fallback): split on blank lines (or non-empty lines if single block)
    paras = [b.strip() for b in re.split(r"\n\s*\n+", raw) if b.strip()]
    if len(paras) == 1 and "\n" in paras[0] and len(paras[0].splitlines()) <= 200:
        lines = [ln.strip() for ln in paras[0].splitlines() if ln.strip()]
        # Keep multi-line diffs intact; split line-oriented lists/logs cleanly
        if not any(ln.startswith(("diff --git", "- ", "+ ")) for ln in lines):
            return [{"text": ln, "source": f"{src}:L{i}"} for i, ln in enumerate(lines, 1)]
    return [{"text": para, "source": src} for para in paras]


def load_path(target: Path | str, recursive: bool = True) -> list[dict]:
    """Load a single file OR an entire directory of supported files."""
    p = Path(target)
    if p.is_file():
        return load_file(p)
    if not p.is_dir():
        raise FileNotFoundError(f"Path not found: {p}")
    it = p.rglob("*") if recursive else p.glob("*")
    out = []
    for fp in sorted(it):
        if fp.is_file() and fp.suffix.lower() in SUPPORTED_EXTENSIONS:
            out.extend(load_file(fp))
    return out
