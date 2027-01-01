"""
Dynagram — Unified Symbolic, Grounding, Scope, Revision & Precision Guards
=================================================================================
Self-contained verification guards:
  - Strict symbolic LogicCartridge (48/48 deductive rules)
  - Subject/person, alias, and record/scope identity isolation
  - Parametric-memory grounding guard (years, places, competing agent persons)
  - Diff-focused micro-window extractor & long-passage sentence windowing
  - Unified Active-vs-Superseded revision authority & bi-temporal resolver
  - Precision unit (mg/kg, mg/mcg, C/F) & dotted tuple-version (v2.1 vs v2.10) guard
"""
from difflib import SequenceMatcher
import re

from ._vendor.logic_core.logic import LogicCartridge
from ._vendor import reader422 as r422

# =============================================================================
# Core Constants & Shared Regexes
# =============================================================================
STOP_CAP = {
    "The", "A", "An", "In", "On", "At", "By", "For", "From", "To", "Of", "With",
    "After", "Before", "During", "Since", "Until", "Between", "Through", "Under",
    "Over", "Into", "About", "As", "It", "He", "She", "They", "We", "You", "This",
    "That", "These", "Those", "There", "Here", "When", "Where", "While", "Although",
    "Because", "However", "Also", "Both", "Each", "Every", "Some", "Many", "Most",
    "All", "No", "Not", "Only", "First", "Second", "Third", "New", "Old", "Great",
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December", "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday", "North", "South", "East", "West",
    "United", "States", "Kingdom", "American", "British", "Indian", "Chinese",
    "French", "German", "Japanese", "Russian", "European", "African", "Asian",
    "English", "Spanish", "Italian", "Latin", "Greek", "Roman", "Christian",
    "Catholic", "Jewish", "Islamic", "National", "International", "World", "War",
    "Series", "Season", "Episode", "Film", "Movie", "Album", "Song", "Book", "Game",
    "City", "County", "State", "Province", "Island", "River", "Mountain", "Mount",
    "Lake", "Sea", "Ocean", "Street", "Road", "Avenue", "Boulevard", "Park", "Square",
    "University", "College", "School", "Institute", "Academy", "Museum", "Theater",
    "Theatre", "Church", "Hospital", "Company", "Corporation", "Inc", "Ltd", "Group",
    "Band", "Team", "Club", "League", "Cup", "Award", "Awards", "Prize", "List",
    "Times", "Post", "News", "Journal", "Magazine", "Press", "Records", "Studios",
    "Virtual", "Console", "Super", "Final", "Grand", "Royal", "General", "President",
    "Prince", "Princess", "Emperor", "Duke", "Lord", "Lady", "Sir",
    "Saint", "Dr", "Mr", "Mrs", "Ms", "Prof", "Paperback", "Hardcover",
}
TITLE_PREFIXES = {"King", "Queen", "Prince", "Princess", "President", "Emperor", "Duke", "Lord", "Lady", "Sir", "Saint", "Dr", "Mr", "Mrs", "Ms", "Prof"}
UNIQUE_YEAR_EVENTS = {
    "born", "birth", "died", "death", "dead", "assassinated", "killed", "executed",
    "founded", "established", "created", "formed", "built", "opened", "launched",
    "released", "published", "premiered", "debuted", "debut", "married", "graduated",
    "elected", "inaugurated", "retired", "dissolved", "ended", "began", "started",
    "won", "awarded", "crowned", "invented", "discovered", "directed", "written",
    "produced", "composed", "recorded", "filmed", "aired", "broadcast", "signed",
    "completed", "finished", "closed", "demolished", "destroyed", "sank", "crashed",
}
IMMUTABLE_EVENTS = {
    "born", "birth", "died", "death", "assassinated", "executed", "founded",
    "established", "created", "built", "premiered", "debuted", "married",
    "invented", "discovered", "directed", "written", "composed", "sank",
}
CONTENT_STOP = {
    "the", "a", "an", "in", "on", "at", "of", "to", "for", "by", "with", "from",
    "and", "or", "as", "is", "was", "are", "were", "be", "been", "being", "it",
    "its", "he", "she", "they", "his", "her", "their", "this", "that", "these",
    "those", "has", "have", "had", "also", "very", "just", "then", "than", "into",
    "about", "over", "under", "through", "between", "during", "while", "where",
    "when", "which", "who", "whom", "whose", "there", "here", "such", "some",
    "many", "most", "more", "other", "another", "only", "own", "same", "so",
    "too", "can", "will", "would", "could", "should", "may", "might", "must",
}
MONTH_MAP = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "জানুয়ারি": 1, "জানুয়ারি": 1, "ফেব্রুয়ারি": 2, "ফেব্রুয়ারি": 2, "মার্চ": 3,
    "এপ্রিল": 4, "মে": 5, "জুন": 6, "জুলাই": 7, "আগস্ট": 8, "সেপ্টেম্বর": 9,
    "অক্টোবর": 10, "নভেম্বর": 11, "ডিসেম্বর": 12,
}
BN_DIGIT_TRANS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
SHORT_MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
NON_LOC_WORDS = STOP_CAP | {
    "English", "American", "British", "French", "German", "Spanish", "Italian",
    "Chinese", "Japanese", "Indian", "Russian", "Major", "Minor", "League",
    "Baseball", "Football", "Basketball", "Hockey", "World", "Cup", "Series",
    "Congressional", "Senate", "House", "Court", "Party", "Order", "Theory",
    "Practice", "History", "Science", "Music", "Film", "Television", "Radio",
    "Spring", "Summer", "Fall", "Winter",
}

WORD_RE = re.compile(r"[A-Za-z0-9]+")
YEAR_RE = re.compile(r"\b(1\d{3}|20\d{2})\b")
ISO_TAG_RE = re.compile(r"^\[(\d{4})-(\d{2})-(\d{2})\]\s+(.+)$")
INEQ_RE = re.compile(r"\b(?:before|after|prior|since|until|between|from|by|less|more|over|under|at\s+least|at\s+most)\b", re.I)
NAME_PAIR_RE = re.compile(r"\b([A-Z][a-z]{2,})\s+([A-Z][a-z]{2,})\b")
ALIAS_RE = re.compile(r"\b([A-Z][a-z]{2,}\s+[A-Z][a-z]{2,})\s*(?:,\s*)?(?:also\s+)?(?:known\s+as|called|nicknamed|alias)\s+([A-Z][A-Za-z0-9_-]{2,})\b")
SUBJECT_START_RE = re.compile(r"^\s*([A-Z][a-z]{2,})\s+([A-Z][a-z]{2,})\b")
EXPLICIT_NEG_RE = re.compile(r"\b(?:not|never|no|none|neither|nor|except|excluding|without|unlike|no\s+longer)\b", re.I)
MONTH_YEAR_RE = re.compile(r"\b(?:by|as\s+of)\s+(january|february|march|april|may|june|july|august|september|october|november|december)\s+(\d{4})\b", re.I)
OPEN_LIST_V51_RE = re.compile(r"\b(?:examples?\s+(?:of\s+[^.,;]{1,40}\s+)?include|for\s+example|e\.g\.)\b", re.I)
DURING_YEAR_RE = re.compile(r"^\s*during\s+(\d{4})\b", re.I)
YEAR_IN_RE = re.compile(r"\b(?:in|during)\s+(\d{4})\b", re.I)
DECADE_CENTURY_RE = re.compile(r"\b(?:\d{4}s|\d{1,2}(?:st|nd|rd|th)\s+century|nineteenth|twentieth|eighteenth|seventeenth|sixteenth)\b", re.I)
LEAD_ENTITY_RE = re.compile(r"^\s*(?:The\s+)?([A-Z][A-Za-z0-9'-]+(?:\s+(?:of|the|and|for|in)?\s*[A-Z][A-Za-z0-9'-]+){1,3})\b")
PRONOUN_START_RE = re.compile(r"^\s*(?:he|she|it|they|his|her|its|their|this|that|the\s+(?:film|movie|game|show|series|song|album|book|company|club|band|title))\b", re.I)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
LOC_PHRASE_RE = re.compile(r"\bin\s+([A-Z][a-z]{2,}(?:\s+[A-Z][a-z.]{1,})+|[A-Z][a-z]{3,})\b")
PERSON_ANY_RE = re.compile(r"\b([A-Z][a-z]{2,})\s+([A-Z][a-z]{2,})\b")
BY_PERSON_RE = re.compile(r"\b(?:by|from|with|named)\s+([A-Z][a-z]{2,})\s+([A-Z][a-z]{2,})\b")


def strip_title(line: str) -> tuple[str, str]:
    s = line.strip()
    if s.startswith("[") and "] " in s:
        t, b = s[1:].split("] ", 1)
        return t, b
    return "", s


def format_evidence_line(line: str) -> str:
    s = line.strip()
    if s.startswith("[") and "] " in s:
        title, body = s[1:].split("] ", 1)
        return f"{title}: {body}"
    return s


def strip_iso_for_nli(line: str) -> str:
    m = ISO_TAG_RE.match(line.strip())
    if m:
        return f"Date {m.group(1)}-{m.group(2)}-{m.group(3)}: {m.group(4)}"
    return format_evidence_line(line)


# =============================================================================
# 1. Strict Symbolic Logic & Deterministic Checks
# =============================================================================
def strict_logic_verdict(claim: str, lines: list[str]):
    cart = LogicCartridge("\n".join(lines))
    if not cart.missed and not cart.truncated:
        hit = cart.ask(claim)
        if hit.code in ("Y", "N", "U", "CONFLICT") and hit.quality == "strict":
            verdict = {"Y": "Yes", "N": "No", "U": "Unknown", "CONFLICT": "Both"}[hit.code]
            refs = [i - 1 for i in hit.refs] if hit.refs else list(range(len(lines)))
            return verdict, refs
    return None, None


def deterministic_line_stances(claim: str, lines: list[str]):
    q = r422.parse(claim)
    out = []
    for ln in lines:
        _, v = r422.interpret(q, ln)
        out.append((v["stance"], v["basis"]))
    return out


def deterministic_paired_conflict(claim: str, line_a: str, line_b: str):
    q = r422.parse(claim)
    da = r422.parse(line_a)
    db = r422.parse(line_b)
    return r422.paired(q, da, db, relaxed=False) or r422.paired(q, db, da, relaxed=False)


# =============================================================================
# 2. Person, Alias, Open-List, Cutoff & Alignment Signals
# =============================================================================
def extract_person_pairs(text: str):
    pairs = []
    for m in NAME_PAIR_RE.finditer(text):
        f, l = m.group(1), m.group(2)
        if f in STOP_CAP or f in TITLE_PREFIXES or l in STOP_CAP:
            continue
        pairs.append((f, l))
    return pairs


def extract_aliases(lines: list[str]) -> dict[str, set[str]]:
    aliases = {}
    for ln in lines:
        for m in ALIAS_RE.finditer(ln):
            aliases.setdefault(m.group(1).casefold(), set()).add(m.group(2).casefold())
    return aliases


def is_different_subject_person(claim: str, line: str, doc_aliases: dict[str, set[str]] | None = None) -> bool:
    m = SUBJECT_START_RE.match(claim)
    if not m:
        return False
    qf, ql = m.group(1), m.group(2)
    if qf in STOP_CAP or ql in STOP_CAP:
        return False
    q_full = f"{qf} {ql}".casefold()

    title, body = strip_title(line)
    full_line = f"{title} {body}" if title else body
    full_low = full_line.casefold()
    if qf.casefold() in full_low and ql.casefold() in full_low:
        return False

    if doc_aliases:
        for al in doc_aliases.get(q_full, ()):
            if re.search(rf"\b{re.escape(al)}\b", full_low):
                return False

    for lf, ll in extract_person_pairs(full_line):
        if ll.casefold() == ql.casefold() and lf.casefold() != qf.casefold():
            return True

    if doc_aliases:
        for other_person, als in doc_aliases.items():
            if other_person == q_full:
                continue
            for al in als:
                if re.search(rf"\b{re.escape(al)}\b", full_low):
                    return True

    lm = SUBJECT_START_RE.match(body)
    if lm and not title:
        lf, ll = lm.group(1), lm.group(2)
        if lf not in STOP_CAP and ll not in STOP_CAP:
            if lf.casefold() != qf.casefold() and ll.casefold() != ql.casefold():
                if qf.casefold() not in full_low and ql.casefold() not in full_low:
                    return True
    return False


def is_open_list(claim: str, line: str) -> bool:
    _, body = strip_title(line)
    if not OPEN_LIST_V51_RE.search(body):
        return False
    if EXPLICIT_NEG_RE.search(body) or EXPLICIT_NEG_RE.search(claim):
        return False
    return True


def is_disjoint_year(claim: str, line: str) -> bool:
    if INEQ_RE.search(claim) or INEQ_RE.search(line):
        return False
    m = DURING_YEAR_RE.match(claim)
    if not m:
        return False
    q_year = m.group(1)
    title, body = strip_title(line)
    if title:
        return False
    dm = YEAR_IN_RE.findall(body)
    if not dm or q_year in dm:
        return False
    words = set(re.findall(r"[a-z]+", (claim + " " + body).casefold()))
    if words & UNIQUE_YEAR_EVENTS:
        return False
    return True


def is_different_as_of_cutoff(claim: str, line: str) -> bool:
    if not INEQ_RE.search(claim):
        return False
    qm = MONTH_YEAR_RE.findall(claim)
    if not qm:
        return False
    _, body = strip_title(line)
    dm = MONTH_YEAR_RE.findall(body)
    if not dm:
        return False
    q_my = (qm[0][0].lower(), qm[0][1])
    d_my = {(m.lower(), y) for m, y in dm}
    return q_my not in d_my


def aligned_substitution_signal(claim: str, line_sup: str, line_other: str) -> dict:
    t_s, b_s = strip_title(line_sup)
    t_o, b_o = strip_title(line_other)
    if t_s and t_o and t_s.casefold() != t_o.casefold():
        return {"matched": False, "sim": 0.0, "span_len": 0}
    ws = WORD_RE.findall(b_s.casefold())
    wo = WORD_RE.findall(b_o.casefold())
    wq = set(WORD_RE.findall(claim.casefold())) - CONTENT_STOP
    if min(len(ws), len(wo)) < 4 or not wq:
        return {"matched": False, "sim": 0.0, "span_len": 0}
    m = SequenceMatcher(None, ws, wo, autojunk=False)
    sim = m.ratio()
    if sim < 0.48:
        return {"matched": False, "sim": round(sim, 3), "span_len": 0}
    for tag, i1, i2, j1, j2 in m.get_opcodes():
        if tag != "replace":
            continue
        left_all, right_all = set(ws[i1:i2]), set(wo[j1:j2])
        if left_all <= right_all:
            continue
        left_c = (left_all - right_all) - CONTENT_STOP
        right_c = (right_all - left_all) - CONTENT_STOP
        if left_c and right_c and (left_c & wq) and not (right_c <= wq):
            return {"matched": True, "sim": round(sim, 3), "span_len": max(i2 - i1, j2 - j1)}
    return {"matched": False, "sim": round(sim, 3), "span_len": 0}


def extract_diff_windows(claim: str, line_sup: str, line_other: str, radius: int = 8):
    t_s, b_s = strip_title(line_sup)
    t_o, b_o = strip_title(line_other)
    if t_s and t_o and t_s.casefold() != t_o.casefold():
        return None
    toks_s, toks_o = b_s.split(), b_o.split()
    low_s = [re.sub(r"[^a-z0-9]", "", w.casefold()) for w in toks_s]
    low_o = [re.sub(r"[^a-z0-9]", "", w.casefold()) for w in toks_o]
    if min(len(low_s), len(low_o)) < 5:
        return None
    m = SequenceMatcher(None, low_s, low_o, autojunk=False)
    sim = m.ratio()
    if sim < 0.45:
        return None
    wq = set(WORD_RE.findall(claim.casefold())) - CONTENT_STOP
    for tag, i1, i2, j1, j2 in m.get_opcodes():
        if tag != "replace":
            continue
        left_all = {w for w in low_s[i1:i2] if w}
        right_all = {w for w in low_o[j1:j2] if w}
        if not left_all or not right_all or left_all <= right_all:
            continue
        left_c = (left_all - right_all) - CONTENT_STOP
        right_c = (right_all - left_all) - CONTENT_STOP
        if not left_c or not right_c or not (left_c & wq) or (right_c <= wq):
            continue
        ws = " ".join(toks_s[max(0, i1 - radius) : min(len(toks_s), i2 + radius)])
        wo = " ".join(toks_o[max(0, j1 - radius) : min(len(toks_o), j2 + radius)])
        if t_s:
            ws, wo = f"{t_s}: {ws}", f"{t_o}: {wo}"
        return {"win_sup": ws, "win_other": wo, "sim": round(sim, 3), "span_len": max(i2 - i1, j2 - j1)}
    return None


def split_long_passage(line: str, min_words: int = 65, min_sents: int = 4) -> list[str]:
    title, body = strip_title(line)
    if len(body.split()) < min_words:
        return [line]
    sents = [s.strip() for s in SENT_SPLIT_RE.split(body) if len(s.strip()) >= 10]
    if len(sents) < min_sents:
        return [line]
    prefix = f"[{title}] " if title else ""
    return [prefix + sents[i] + " " + sents[i + 1] for i in range(len(sents) - 1)]


# =============================================================================
# 3. Parametric-Memory Grounding Guard
# =============================================================================
def is_ungrounded_entailment(claim: str, line: str) -> tuple[bool, str]:
    m_iso = ISO_TAG_RE.match(line.strip())
    if m_iso:
        title, body = "", m_iso.group(4)
    else:
        title, body = strip_title(line)
    full = f"{title} {body}" if title else body
    full_low = full.casefold()
    full_toks = set(WORD_RE.findall(full_low))

    if not INEQ_RE.search(claim):
        q_years = set(YEAR_RE.findall(claim))
        if q_years and not set(YEAR_RE.findall(full)) and not DECADE_CENTURY_RE.search(full):
            return True, "ungrounded_year"

    m_ent = LEAD_ENTITY_RE.match(claim)
    if m_ent:
        ent_tokens = [
            w.casefold() for w in WORD_RE.findall(m_ent.group(1))
            if w not in STOP_CAP and len(w) >= 3 and w.casefold() not in CONTENT_STOP
        ]
        if len(ent_tokens) >= 2:
            if sum(1 for t in ent_tokens if t in full_toks or t in full_low) == 0 and not PRONOUN_START_RE.match(body):
                return True, "ungrounded_entity"

    for m in BY_PERSON_RE.finditer(claim):
        f, l = m.group(1), m.group(2)
        if f in STOP_CAP or f in TITLE_PREFIXES or l in STOP_CAP:
            continue
        if f.casefold() not in full_low and l.casefold() not in full_low:
            return True, f"ungrounded_person:{f}_{l}"

    for m in LOC_PHRASE_RE.finditer(claim):
        phrase = m.group(1)
        words = [w for w in re.findall(r"[A-Za-z]+", phrase) if w not in NON_LOC_WORDS and len(w) >= 3]
        if len(words) >= 2 or ("D.C" in phrase or "D. C" in phrase):
            if words and sum(1 for w in words if w.casefold() in full_low) == 0:
                return True, f"ungrounded_place:{phrase}"

    return False, ""


def has_competing_agent_person(claim: str, line: str) -> bool:
    _, body = strip_title(line)
    body_low = body.casefold()
    for m in BY_PERSON_RE.finditer(claim):
        f, l = m.group(1), m.group(2)
        if f in STOP_CAP or f in TITLE_PREFIXES or l in STOP_CAP or l.casefold() in body_low:
            continue
        for lm in PERSON_ANY_RE.finditer(body):
            lf, ll = lm.group(1), lm.group(2)
            if lf in STOP_CAP or lf in TITLE_PREFIXES or ll in STOP_CAP:
                continue
            if lf.casefold() not in claim.casefold() and ll.casefold() not in claim.casefold():
                return True
            if lf[:5].casefold() == f[:5].casefold() and ll.casefold() != l.casefold():
                return True
    return False


# =============================================================================
# 4. Record / Scope Identity Isolation (V5.4 Root Cause #1)
# =============================================================================
RECORD_ID_RE = re.compile(r"#\s*(\d{2,})\b")
CODE_ENTITY_RE = re.compile(r"\b([A-Za-z]{2,}-[A-Za-z]?\d+[A-Za-z]?)\b")
SERVICE_CODE_RE = re.compile(r"\b([a-z]{3,}-(?:api|svc|service|db|worker))\b")
VERSION_TUPLE_RE = re.compile(r"\bv(\d+(?:\.\d+)+)\b", re.I)
INI_ENV_LINE_RE = re.compile(r"^In\s+\[([A-Za-z0-9_.-]+)\]\s+environment\b", re.I)
ENV_CLAIM_RE = re.compile(r"\b(production|prod|staging|dev|development)\b", re.I)
INITIAL_PERSON_RE = re.compile(r"\b(?:Dr|Mr|Ms|Mrs)\.?\s+([A-Z])\.?\s+([A-Z][a-z]{2,})\b")
DIR_BRANCH_RE = re.compile(
    r"\b((?:[A-Z][a-zA-Z.]+\s+){0,2}(?:Clinic|Warehouse|Hospital|Campus|Office|Branch|Wing|Center|Centre|Station|Terminal|Site|Division|Lab))\s+(North|South|East|West)\b"
)
QUARTER_TAG_RE = re.compile(r"\b((?:19|20)\d{2}-Q[1-4]|Q[1-4]\s*(?:FY\d{2,4}|(?:19|20)\d{2}))\b", re.I)
TABLE_ROW_LEAD_RE = re.compile(r"^TableRow\s*\(([^)]+)\)\s*:")
EHR_SEC_RE = re.compile(r"^Patient\s+[A-Za-z0-9-]+\s*[—-]\s*([A-Za-z/ ]+?)\s*:", re.I)
SCOPE_CONTRAST_GROUPS = [
    ({"adult", "adults", "healthy"}, {"pediatric", "children", "child", "renal"}),
    ({"free tier"}, {"pro tier", "enterprise tier"}),
    ({"starter plan"}, {"enterprise plan", "pro plan"}),
]
EXPLICIT_YEAR_SCOPE_RE = re.compile(r"\b(?:the\s+|in\s+|during\s+)?(19\d{2}|20\d{2})\b", re.I)


def _norm_env(e: str) -> str:
    el = e.lower()
    return "prod" if el in ("prod", "production") else ("dev" if el in ("dev", "development") else el)


def extract_scope_signatures(text: str) -> dict:
    t_low = text.casefold()
    sigs = {
        "record_ids": set(RECORD_ID_RE.findall(text)),
        "codes": {c.casefold() for c in CODE_ENTITY_RE.findall(text)} | {c.casefold() for c in SERVICE_CODE_RE.findall(t_low)},
        "versions": {tuple(int(x) for x in v.split(".")) for v in VERSION_TUPLE_RE.findall(text)},
        "quarters": {re.sub(r"\s+", " ", q).casefold() for q in QUARTER_TAG_RE.findall(text)},
        "ini_env": None,
        "table_lead": None,
        "ehr_sec": None,
        "claim_envs": {_norm_env(m.group(1)) for m in ENV_CLAIM_RE.finditer(text)},
        "initials": {(m.group(2).casefold(), m.group(1).upper()) for m in INITIAL_PERSON_RE.finditer(text)},
        "branches": {(m.group(1).strip().casefold(), m.group(2).casefold()) for m in DIR_BRANCH_RE.finditer(text)},
        "years": set(EXPLICIT_YEAR_SCOPE_RE.findall(text)),
    }
    m_ini = INI_ENV_LINE_RE.match(text.strip())
    if m_ini:
        sigs["ini_env"] = _norm_env(m_ini.group(1))
    m_tbl = TABLE_ROW_LEAD_RE.match(text.strip())
    if m_tbl:
        sigs["table_lead"] = m_tbl.group(1).strip().casefold()
    m_ehr = EHR_SEC_RE.match(text.strip())
    if m_ehr:
        sigs["ehr_sec"] = m_ehr.group(1).strip().casefold()
    return sigs


def is_complementary_pair(line_a: str, line_b: str) -> bool:
    _, ba = strip_title(line_a)
    _, bb = strip_title(line_b)
    wa = {w for w in WORD_RE.findall(ba.casefold()) if len(w) >= 3}
    wb = {w for w in WORD_RE.findall(bb.casefold()) if len(w) >= 3}
    if not wa or not wb:
        return False
    return (len(wa & wb) / max(1, len(wa | wb))) < 0.50


def is_hard_scope_mismatch(claim: str, line: str) -> bool:
    cs = extract_scope_signatures(claim)
    ls = extract_scope_signatures(line)

    if cs["initials"] and ls["initials"]:
        for sur, init in cs["initials"]:
            same_sur = {li for lsur, li in ls["initials"] if lsur == sur}
            if same_sur and init not in same_sur:
                return True

    if cs["branches"] and ls["branches"]:
        for base, cdir in cs["branches"]:
            base_last = base.split()[-1]
            same_base = {ldir for lbase, ldir in ls["branches"] if lbase == base or lbase.split()[-1] == base_last}
            if same_base and cdir not in same_base:
                return True

    if ls["ini_env"] and cs["claim_envs"] and len(cs["claim_envs"]) == 1:
        if ls["ini_env"] not in cs["claim_envs"]:
            return True

    if cs["record_ids"] and ls["record_ids"] and not (cs["record_ids"] & ls["record_ids"]):
        return True

    if ls["table_lead"] and len(cs["quarters"]) == 1 and ls["quarters"] and not (cs["quarters"] & ls["quarters"]):
        return True

    if ls["table_lead"]:
        lead_parts = [p.strip() for p in ls["table_lead"].split(",") if p.strip()]
        c_low = claim.casefold()
        non_q = [p for p in lead_parts if not QUARTER_TAG_RE.fullmatch(p)]
        if non_q and not any(p in c_low for p in non_q):
            return True

    return False


def is_sibling_record_conflict(claim: str, line_sup: str, line_other: str) -> bool:
    cs = extract_scope_signatures(claim)
    ss = extract_scope_signatures(line_sup)
    os_ = extract_scope_signatures(line_other)

    if cs["record_ids"] and (cs["record_ids"] & ss["record_ids"]):
        if os_["record_ids"] and not (cs["record_ids"] & os_["record_ids"]):
            return True
    if cs["codes"] and (cs["codes"] & ss["codes"]):
        if os_["codes"] and not (cs["codes"] & os_["codes"]):
            return True
    if ss["table_lead"] and os_["table_lead"] and ss["table_lead"] != os_["table_lead"]:
        return True
    if len(cs["quarters"]) == 1 and (cs["quarters"] & ss["quarters"]):
        if os_["quarters"] and not (cs["quarters"] & os_["quarters"]):
            return True
    if ss["ehr_sec"] and os_["ehr_sec"] and ss["ehr_sec"] != os_["ehr_sec"]:
        return True
    if cs["versions"] and (cs["versions"] & ss["versions"]):
        if os_["versions"] and not (cs["versions"] & os_["versions"]):
            return True
    if ss["ini_env"] and os_["ini_env"] and ss["ini_env"] != os_["ini_env"]:
        if cs["claim_envs"] and ss["ini_env"] in cs["claim_envs"] and os_["ini_env"] not in cs["claim_envs"]:
            return True

    c_low, s_low, o_low = claim.casefold(), line_sup.casefold(), line_other.casefold()
    for g_a, g_b in SCOPE_CONTRAST_GROUPS:
        c_in_a = any(re.search(rf"\b{re.escape(w)}\b", c_low) for w in g_a)
        c_in_b = any(re.search(rf"\b{re.escape(w)}\b", c_low) for w in g_b)
        if c_in_a and not c_in_b:
            if any(re.search(rf"\b{re.escape(w)}\b", s_low) for w in g_a) and any(re.search(rf"\b{re.escape(w)}\b", o_low) for w in g_b) and not any(re.search(rf"\b{re.escape(w)}\b", o_low) for w in g_a):
                return True
        if c_in_b and not c_in_a:
            if any(re.search(rf"\b{re.escape(w)}\b", s_low) for w in g_b) and any(re.search(rf"\b{re.escape(w)}\b", o_low) for w in g_a) and not any(re.search(rf"\b{re.escape(w)}\b", o_low) for w in g_b):
                return True

    if not (set(WORD_RE.findall(c_low)) & IMMUTABLE_EVENTS) and is_complementary_pair(line_sup, line_other):
        if len(cs["years"]) == 1 and (cs["years"] & ss["years"]):
            if os_["years"] and not (cs["years"] & os_["years"]):
                return True

    return False


# =============================================================================
# 5. Active-vs-Superseded Revision Authority & Bi-Temporal Resolver
# =============================================================================
INACTIVE_TAG_RE = re.compile(r"^\[INACTIVE_COMMENT\]")
HIGH_AUTHORITY_RE = re.compile(
    r"(?:^\s*(?:ERRATUM|CORRECTION|AMENDMENT|সংশোধনী|হালনাগাদ)\b|"
    r"\bERRATUM\b|\bAmendment\s+\d+\b|\bCorrection\s*[-—:]|"
    r"\bActually\s+sorry\b|\bsorry,?\s+correction\b|\bI\s+meant\b|"
    r"\bResolution\s*:|\bInvestigation\s*:|\bAgent\s*:\s*Confirmed\b|"
    r"\bactually\s+[A-Za-z]+\s+(?:extended|changed|moved|updated)\b|"
    r"\(edited\)|\bwas\s+misprinted\b|\bsupersedes\b|\brescheduled\s+to\b|"
    r"\bActive\s+configuration\s+after\s+commit\b|"
    r"সংশোধনী|নতুন\s+নীতি|হালনাগাদ\s+তথ্য)",
    re.I,
)
LOW_AUTHORITY_RE = re.compile(
    r"(?:^\s*(?:Reported\s+Issue|Original\s+Charter|Legacy\s+copy|Pilot\s+Study)\b|"
    r"Ticket\s+#\d+\s*[—-]\s*Reported\s+Issue|^\s*User\s*:\s*(?:Please|Book)\b)",
    re.I,
)

INLINE_MY_RE = re.compile(
    r"\b(?:as\s+of|starting\s+in|since|in|on|by|during|from|until|before|after|prior\s+to)\s+"
    r"(january|february|march|april|may|june|july|august|september|october|november|december)"
    r"(?:\s+\d{1,2}\s*,?)?\s+(\d{4})\b",
    re.I,
)
INLINE_YEAR_RE = re.compile(
    r"\b(?:as\s+of|starting\s+in|since|in|during|by|prior\s+to|before|after|until|reviewed\s+in)\s+(\d{4})\b"
    r"|\bthe\s+(\d{4})\s+(?:audit|investor|annual|report|brochure|filing|season|census)\b",
    re.I,
)
PAST_STATE_RE = re.compile(r"\b(?:was|were|served|operated|cost|charged|played|ran|did\s+not|formerly|previously|prior\s+to|used\s+to)\b", re.I)
PRESENT_CLAIM_RE = re.compile(r"\b(?:is|are|operates|serves|costs|holds|flies|plays|charges|provides|offers|has|have|does|do|sells|ships|maintains|employs)\b", re.I)
PAST_CLAIM_RE = re.compile(r"\b(?:was|were|had|did|founded|born|died|married|assassinated|released|directed|created|wrote|built|won|served|operated|cost|charged|played)\b", re.I)

EMAIL_DATE_RE = re.compile(
    r"Date:\s*(?:[A-Za-z]{3},\s*)?(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(\d{4})(?:\s+(\d{1,2}):(\d{2}))?",
    re.I,
)
SLASH_DATE_RE = re.compile(r"\b(20\d{2}|19\d{2})/(\d{1,2})/(\d{1,2})\b")
FY_QUARTER_RE = re.compile(r"\bQ([1-4])\s*FY\s*(\d{2,4})\b", re.I)
CAL_QUARTER_RE = re.compile(r"\b(?:Q([1-4])\s+(20\d{2}|19\d{2})|(20\d{2}|19\d{2})-Q([1-4]))\b", re.I)
FY_ONLY_RE = re.compile(r"\bFY\s*(\d{2,4})\b", re.I)
PAREN_MY_RE = re.compile(r"\(\s*(?:effective\s+)?(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+(\d{4})\s*\)", re.I)
PAREN_YEAR_RE = re.compile(r"(?:\(\s*(?:effective\s+)?(20\d{2}|19\d{2})(?:,\s*[^)]+)?\s*\)|^\s*(20\d{2}|19\d{2})\s+(?:Policy|Pricing|Update|Audit|Report|Lab|Release))", re.I)
SLACK_TIME_RE = re.compile(r"^\s*\[(\d{1,2}):(\d{2})\]")
EXTENDED_UPDATE_CUE_RE = re.compile(
    r"\b(?:as\s+of|starting\s+in|since|replaced|relocated|transferred|converted|"
    r"signed\s+with|formerly|previously|prior\s+to|used\s+to|now|currently|"
    r"updated|update|amendment|moved\s+from|canceled|cancelled|extended|increased|"
    r"reduced|effective|supersedes|refuted|multicenter\s+RCT|legacy\s+copy|original\s+charter|erratum)\b|"
    r"(?:বর্তমানে|এখন|পূর্বে|আগে|হালনাগাদ|সংশোধনী|পরিবর্তিত|নতুন\s+করে|বাতিল|বর্ধিত)",
    re.I,
)
BN_YEAR_RE = re.compile(r"(?:20\d{2}|19\d{2})\s*(?:সালে|সালের|থেকে|পর্যন্ত|হতে)?")
TRANSITION_NEW_VAL_RE = re.compile(
    r"(?:(?:from|misprinted\s+as)\s+\$?[0-9,.]+\s*(?:to|;[^.;]*\bis\b)\s*\$?([0-9,.]+)|"
    r"\b(?:increased|reduced|extended|changed|updated|pushed|moved|corrected)\s+(?:from\s+\$?[0-9,.]+\s+)?to\s+\$?([0-9,.]+)|"
    r"\bactually\s+(?:need\s+it\s+for|meant)\s+\$?([0-9,.]+))",
    re.I,
)


def extract_rich_timestamp(line: str):
    s = line.strip().translate(BN_DIGIT_TRANS)
    m = ISO_TAG_RE.match(s)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)), 0, 0, "iso")
    m_em = EMAIL_DATE_RE.search(s)
    if m_em:
        return (int(m_em.group(3)), SHORT_MONTH_MAP[m_em.group(2)[:3].lower()], int(m_em.group(1)), int(m_em.group(4) or 0), int(m_em.group(5) or 0), "email")
    m_sl = SLASH_DATE_RE.search(s)
    if m_sl:
        return (int(m_sl.group(1)), int(m_sl.group(2)), int(m_sl.group(3)), 0, 0, "slash")
    m_fq = FY_QUARTER_RE.search(s)
    if m_fq:
        yr = int(m_fq.group(2))
        return (yr + 2000 if yr < 100 else yr, int(m_fq.group(1)) * 3, 1, 0, 0, "quarter")
    m_cq = CAL_QUARTER_RE.search(s)
    if m_cq:
        return (int(m_cq.group(2) or m_cq.group(3)), int(m_cq.group(1) or m_cq.group(4)) * 3, 1, 0, 0, "quarter")
    m_fy = FY_ONLY_RE.search(s)
    if m_fy:
        yr = int(m_fy.group(1))
        return (yr + 2000 if yr < 100 else yr, 0, 0, 0, 0, "quarter")
    m_st = SLACK_TIME_RE.match(s)
    if m_st:
        return (0, 0, 0, int(m_st.group(1)), int(m_st.group(2)), "slack_hm")
    m_pm = PAREN_MY_RE.search(s)
    if m_pm:
        return (int(m_pm.group(2)), SHORT_MONTH_MAP[m_pm.group(1)[:3].lower()], 1, 0, 0, "inline_my")
    _, body = strip_title(s)
    m_my = INLINE_MY_RE.search(body)
    if m_my:
        return (int(m_my.group(2)), MONTH_MAP[m_my.group(1).lower()], 1, 0, 0, "inline_my")
    m_py = PAREN_YEAR_RE.search(s)
    if m_py:
        return (int(m_py.group(1) or m_py.group(2)), 0, 0, 0, 0, "inline_y")
    m_y = INLINE_YEAR_RE.search(body)
    if m_y:
        yr = int(m_y.group(1) or m_y.group(2))
        if 1900 <= yr <= 2099:
            return (yr, 0, 0, 0, 0, "inline_y")
    if re.search(r"[\u0980-\u09FF]", body):
        m_bny = re.search(r"\b(19\d{2}|20\d{2})\s*(?:সালে|সালের|থেকে|পর্যন্ত|হতে)\b", body)
        if m_bny:
            return (int(m_bny.group(1)), 0, 0, 0, 0, "inline_y")
    return None


def extract_claim_date(claim: str):
    m_my = INLINE_MY_RE.search(claim)
    if m_my:
        return (int(m_my.group(2)), MONTH_MAP[m_my.group(1).lower()])
    m_y = INLINE_YEAR_RE.search(claim)
    if m_y:
        yr = int(m_y.group(1) or m_y.group(2))
        if 1000 <= yr <= 2099:
            return (yr, 0)
    return None


def authority_tier(line: str) -> int:
    if INACTIVE_TAG_RE.match(line.strip()):
        return 0
    if HIGH_AUTHORITY_RE.search(line):
        return 3
    if LOW_AUTHORITY_RE.search(line):
        return 1
    return 2


def resolve_authority_and_temporal(claim: str, lines: list[str], rel: list[int], sup: set[int], opp: set[int]):
    if any(authority_tier(lines[i]) > 0 for i in rel):
        sup = {i for i in sup if authority_tier(lines[i]) > 0}
        opp = {i for i in opp if authority_tier(lines[i]) > 0}

    ts = {i: extract_rich_timestamp(lines[i]) for i in rel}
    dated = [i for i in rel if ts[i] is not None and ts[i][0] > 0]
    is_immutable = bool(set(WORD_RE.findall(claim.casefold())) & IMMUTABLE_EVENTS)
    claim_date = extract_claim_date(claim)

    distinct_years = {ts[i][0] for i in dated}
    if claim_date is not None and len(distinct_years) >= 2 and not is_immutable and not INEQ_RE.search(claim):
        cy, cm = claim_date
        if any(ts[i][0] >= cy for i in dated):
            new_sup = {i for i in sup if ts[i] is None or ts[i][0] == 0 or (ts[i][0] == cy and (cm == 0 or ts[i][1] <= cm))}
            new_opp = {i for i in opp if ts[i] is None or ts[i][0] == 0 or (ts[i][0] == cy and (cm == 0 or ts[i][1] <= cm))}
            if new_sup != sup or new_opp != opp:
                return new_sup, new_opp, f"historical_scope:{cy}"

    if sup and opp and claim_date is None and not is_immutable:
        active = list(sup | opp)
        tiers = {i: authority_tier(lines[i]) for i in active}
        max_tier, min_tier = max(tiers.values()), min(tiers.values())
        if max_tier > min_tier:
            new_sup = {i for i in sup if tiers[i] == max_tier}
            new_opp = {i for i in opp if tiers[i] == max_tier}
            if new_sup or new_opp:
                return new_sup, new_opp, f"authority_tier:{max_tier}>{min_tier}"

        if all(ts[i] is not None for i in active):
            exact_kinds = {"iso", "email", "slash", "quarter", "slack_hm"}
            if all(ts[i][5] in exact_kinds for i in active):
                max_t = max(ts[i][:5] for i in active)
                min_t = min(ts[i][:5] for i in active)
                if max_t > min_t:
                    return {i for i in sup if ts[i][:5] == max_t}, {i for i in opp if ts[i][:5] == max_t}, f"superseded_ts:{ts[active[0]][5]}"

            active_years = {ts[i][0] for i in active if ts[i][0] > 0}
            is_present = bool(PRESENT_CLAIM_RE.search(claim) or re.search(r"\b(?:currently|now|still|lives|uses|remains|requires|lasts|applies)\b", claim, re.I))
            if len(active_years) >= 2 and is_present and not PAST_CLAIM_RE.search(claim):
                max_y = max(active_years)
                newest = [lines[i] for i in active if ts[i][0] == max_y]
                older = [lines[i] for i in active if ts[i][0] < max_y]
                if any(EXTENDED_UPDATE_CUE_RE.search(ln) for ln in newest) or any(PAST_STATE_RE.search(ln) or EXTENDED_UPDATE_CUE_RE.search(ln) for ln in older):
                    return {i for i in sup if ts[i][0] == max_y}, {i for i in opp if ts[i][0] == max_y}, f"superseded_prose:{max_y}"

    return sup, opp, ""


# =============================================================================
# 6. Precision Unit, Tuple-Version & Deterministic Guard Tightening
# =============================================================================
MG_PER_KG_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*mg\s*/\s*kg\b", re.I)
MG_PLAIN_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*mg\b(?!\s*/\s*kg)", re.I)
MCG_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:mcg|µg|ug)\b", re.I)
TEMP_C_RE = re.compile(r"\b(-?\d+(?:\.\d+)?)\s*(?:°\s*C|degrees?\s+Celsius|\bC\b)", re.I)
TEMP_F_RE = re.compile(r"\b(-?\d+(?:\.\d+)?)\s*(?:°\s*F|degrees?\s+Fahrenheit|\bF\b)", re.I)
END_EVENT_VERBS = {"replaced", "resigned", "stepped", "left", "fired", "retired", "ended", "terminated", "removed", "quit"}
START_EVENT_VERBS = {"became", "appointed", "hired", "joined", "started", "named", "elected"}
CLOCK_TIME_RE = re.compile(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b", re.I)
END_TIME_WORDS = {"ends", "end", "closes", "close", "finishes", "finish", "stops", "stop"}
START_TIME_WORDS = {"starts", "start", "begins", "begin", "opens", "open"}


def check_unit_or_version_contradiction(claim: str, line: str) -> str | None:
    e_mgkg, q_mg, q_mgkg = set(MG_PER_KG_RE.findall(line)), set(MG_PLAIN_RE.findall(claim)), set(MG_PER_KG_RE.findall(claim))
    if e_mgkg and q_mg and not q_mgkg and (e_mgkg & q_mg):
        return "unit:mg_vs_mg_per_kg"
    if q_mgkg and not e_mgkg and (q_mgkg & set(MG_PLAIN_RE.findall(line))):
        return "unit:mg_per_kg_vs_mg"

    e_mcg, q_mcg, e_mg = set(MCG_RE.findall(line)), set(MCG_RE.findall(claim)), set(MG_PLAIN_RE.findall(line))
    if (e_mcg and q_mg and (e_mcg & q_mg)) or (e_mg and q_mcg and (e_mg & q_mcg)):
        return "unit:mg_vs_mcg"

    e_c, e_f, q_c, q_f = set(TEMP_C_RE.findall(line)), set(TEMP_F_RE.findall(line)), set(TEMP_C_RE.findall(claim)), set(TEMP_F_RE.findall(claim))
    if (e_f and q_c and not e_c and (e_f & q_c)) or (e_c and q_f and not e_f and (e_c & q_f)):
        return "unit:celsius_vs_fahrenheit"

    q_vers = [tuple(int(x) for x in v.split(".")) for v in VERSION_TUPLE_RE.findall(claim)]
    e_vers = [tuple(int(x) for x in v.split(".")) for v in VERSION_TUPLE_RE.findall(line)]
    if q_vers and e_vers:
        for qv in q_vers:
            if qv not in e_vers:
                for ev in e_vers:
                    if len(qv) == 2 and len(ev) == 2 and qv[0] == ev[0] and (ev[1] == qv[1] * 10 or qv[1] == ev[1] * 10):
                        return "version:tuple_mismatch"
            else:
                q_str = "v" + ".".join(str(x) for x in qv)
                if re.search(rf"{re.escape(q_str)}\s+(?:still|does\s+not|doesn't|fails|crashes)", line, re.I):
                    return "version:explicit_neg_contrast"
    return None


def allow_det_oppose(basis: str, claim: str, line: str) -> bool:
    c_words = set(WORD_RE.findall(claim.casefold()))
    l_words = set(WORD_RE.findall(line.casefold()))
    if basis == "year":
        if (c_words & END_EVENT_VERBS) and (l_words & START_EVENT_VERBS) and not (l_words & END_EVENT_VERBS):
            return False
        if (c_words & START_EVENT_VERBS) and (l_words & END_EVENT_VERBS) and not (l_words & START_EVENT_VERBS):
            return False
    if basis == "opposite" and DIR_BRANCH_RE.search(claim) and DIR_BRANCH_RE.search(line):
        return False
    if basis == "count":
        if CLOCK_TIME_RE.search(claim) and CLOCK_TIME_RE.search(line):
            if (c_words & END_TIME_WORDS) and (l_words & START_TIME_WORDS) and not (l_words & END_TIME_WORDS):
                return False
        for m in TRANSITION_NEW_VAL_RE.finditer(line):
            new_val = next((g for g in m.groups() if g), None)
            if new_val and re.search(rf"(?<!\d){re.escape(new_val)}(?!\d)", claim):
                return False
    return True
