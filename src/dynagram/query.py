"""
Dynagram — Query Intent Router, Polar Normalizer & False-Premise Detector
================================================================================
- Standard declarative claims pass through 100% UNCHANGED.
- Bare keywords / short verb-less fragments route to `open_qa` (Found/Conflict/Unknown).
- Polar Yes/No questions & verification imperatives ('Can I...?', 'Is...?',
  'Isn't...?', 'Does...?', 'Did...?', 'Tell me if...', 'Confirm whether...',
  'Check:', 'True or false:') deterministically rewrite to declarative claims.
- Wh-questions ('What/Who/Where/When/How/Why/Which...') route to `open_qa`, with
  automatic false-premise presupposition extraction for 'Why/When did/was...'.
"""
import re
import unicodedata

WORD_RE = re.compile(r"[A-Za-z0-9'-]+")
BN_CHAR_RE = re.compile(r"[\u0980-\u09FF]")
BN_WH_RE = re.compile(
    r"(?:^|\s)(?:কী|কে|কারা|কাকে|কোথায়|কোথায়|কখন|কত|কতগুলো|কেন|কীভাবে|কিভাবে|কোনটি|কোনগুলো|কোন\s+\S+|ব্যাখ্যা\s+কর|তালিকা\s+দাও|বলো|জানাও)(?=\s|[?।,!]|$)"
)
BN_POLAR_RE = re.compile(r"(?:^|\s)(?:সত্যি\s+কি|কি\s+সত্যি|নাকি|কি)(?=\s|[?।,!]|$)")
BN_VERB_RE = re.compile(
    r"(?:আছে|আছেন|নেই|নাই|হয়|হয়|হয়েছে|হয়েছে|হবে|ছিল|ছিলেন|করে|করেন|করেছে|করছে|হলো|হল|নয়|নয়|"
    r"পাওয়া|পাওয়া|যায়|যায়|দেয়|দেয়|থাকে|বলে|জানায়|জানায়|অনুমোদিত|নিষিদ্ধ|অবস্থিত|প্রযোজ্য|বাধ্যতামূলক)"
)

VERIFY_PREFIX_RE = re.compile(
    r"^\s*(?:please\s+|pls\s+)?(?:"
    r"tell\s+me\s+(?:if|whether)|"
    r"confirm\s+(?:if|whether|that)|"
    r"verify\s+(?:if|whether|that)|"
    r"check\s*(?:if|whether|:)|"
    r"true\s+or\s+false\s*:|"
    r"wait\s+so|so,?\s+is\s+it\s+true\s+that|is\s+it\s+true\s+that"
    r")\s+",
    re.I,
)
TRAILING_TAG_RE = re.compile(r"(?:,?\s*(?:right|correct|thx|thanks|please|pls))+\s*[?!.]*\s*$", re.I)

WH_START_RE = re.compile(
    r"^\s*(?:what|who|where|when|how|why|which|explain|describe|list|summarize|tell\s+me\s+about)\b",
    re.I,
)
FALSE_PREM_WH_RE = re.compile(r"^\s*(?:why|when)\s+(did|was|were|has|have)\s+(.+?)\??\s*$", re.I)

POLAR_AUX_RE = re.compile(
    r"^\s*(is|isn't|are|aren't|was|wasn't|were|weren't|can|can't|could|couldn't|"
    r"does|doesn't|do|don't|did|didn't|has|hasn't|have|haven't|will|won't|"
    r"would|wouldn't|should|shouldn't|may|must)\s+(.+?)\s*\??\s*$",
    re.I,
)

FINITE_VERB_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|has|have|had|can|could|may|might|must|shall|should|will|would|"
    r"do|does|did|works?|costs?|takes?|needs?|requires?|allows?|includes?|offers?|provides?|"
    r"contains?|causes?|shows?|gives?|uses?|exceeds?|reduces?|increases?|fixes?|applies?|"
    r"lives?|operates?|serves?|holds?|starts?|ends?|closes?|opens?|supports?|qualifies?|"
    r"approved|banned|capped|stored|located|scheduled|discontinued|replaced|canceled|paid|"
    r"overdue|voided|excluded|covered|required|permitted|prohibited|contraindicated|"
    r"founded|born|died|won|lost|wrote|directed|created|released|built|signed|merged|resigned)\b",
    re.I,
)

COPULA_PRED_RE = re.compile(
    r"\b(not|still|currently|strictly|officially|exclusively|generally|safely|only|already|also|"
    r"a|an|the|in|on|at|for|to|from|by|with|under|over|above|below|within|between|of|"
    r"safe|unsafe|approved|contraindicated|stored|refrigerated|covered|available|allowed|"
    r"permitted|required|prohibited|excluded|included|eligible|valid|invalid|active|inactive|"
    r"open|closed|free|paid|overdue|voided|cancelled|canceled|discontinued|deprecated|"
    r"supported|enabled|disabled|capped|limited|scheduled|located|headquartered|manufactured|"
    r"administered|given|taken|used|prescribed|recommended|made|frozen|backordered|"
    r"higher|lower|greater|less|equal|true|false|confirmed|proven|retracted|suspended|resigned|"
    r"able|liable|responsible|exempt|blocked|restored|pushed|moved|set|part)\b",
    re.I,
)

AUX_VERB_SPLIT_RE = re.compile(
    r"\b(need|require|include|contain|allow|permit|offer|provide|support|cost|charge|pay|"
    r"reduce|increase|cause|fix|prevent|cure|treat|work|operate|serve|hold|have|take|give|"
    r"use|come|go|make|get|receive|exceed|comply|qualify|apply|start|end|close|open|"
    r"prescribe|combine|store|administer|resign|retire|graduate|win|lose|play|run|fly|"
    r"ship|sell|stock|deliver|fail|crash|expire|last|stay|remain|show|predict|falsify|"
    r"be|still|currently|also|not)\b",
    re.I,
)


def _fix_all_caps(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    if len(letters) >= 12 and sum(c.isupper() for c in letters) / len(letters) > 0.85:
        def _norm_tok(m):
            tok = m.group(0)
            if "-" in tok:
                a, b = tok.split("-", 1)
                return a.capitalize() + "-" + b.upper()
            if tok in ("MG", "MCG", "ML", "KG", "USD", "EUR", "GBP", "EST", "PST", "UTC", "TLS", "MFA", "API", "CEO", "CFO", "FDA", "EMA", "IP", "IV", "PO", "ID", "SLA", "SSO"):
                return tok
            return tok.lower()
        t = re.sub(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)?", _norm_tok, text)
        return t[0].upper() + t[1:] if t else t
    return text


def _polar_to_declarative(aux: str, rest: str) -> str:
    aux_low = aux.lower()
    pos_aux_map = {
        "is": "is", "isn't": "is", "are": "are", "aren't": "are",
        "was": "was", "wasn't": "was", "were": "were", "weren't": "were",
        "can": "can", "can't": "can", "could": "could", "couldn't": "could",
        "does": "does", "doesn't": "does", "do": "do", "don't": "do",
        "did": "did", "didn't": "did", "has": "has", "hasn't": "has",
        "have": "have", "haven't": "have", "will": "will", "won't": "will",
        "would": "would", "wouldn't": "would", "should": "should", "shouldn't": "should",
        "may": "may", "must": "must",
    }
    p_aux = pos_aux_map.get(aux_low, aux_low)
    rest = rest.strip().rstrip("?!.").strip()

    if p_aux in ("is", "was", "are", "were") and re.match(r"^(?:it|there)\b", rest, re.I):
        m = re.match(r"^(it|there)\s+(.+)$", rest, re.I)
        if m:
            return f"{m.group(1).capitalize()} {p_aux} {m.group(2)}."

    m_can_i = re.match(r"^(?:I|we|you|one)\s+(prescribe|give|use|take|combine|store|apply|run|deploy|access)\s+(.+)$", rest, re.I)
    if p_aux in ("can", "may", "could", "should") and m_can_i:
        return f"One {p_aux} {m_can_i.group(1)} {m_can_i.group(2)}."

    split_re = COPULA_PRED_RE if p_aux in ("is", "are", "was", "were") else AUX_VERB_SPLIT_RE
    for m in split_re.finditer(rest):
        if m.start() >= 2:
            subj = rest[:m.start()].strip()
            pred = rest[m.start():].strip()
            if subj.lower() in ("the", "a", "an", "this", "that", "dr", "mr", "ms"):
                continue
            return f"{subj} {p_aux} {pred}."

    return f"{rest} ({p_aux})."


def _route_bangla_query(q: str) -> dict:
    """Route Bengali / Banglish queries to `claim` or `open_qa` cleanly."""
    q = unicodedata.normalize("NFC", q).strip()
    if BN_WH_RE.search(q):
        return {"intent": "open_qa", "claim": q, "presupposition": None, "query_note": "bn_wh_question"}

    if BN_POLAR_RE.search(q) or q.endswith("?"):
        decl = re.sub(r"^\s*(?:দয়া\s+করে\s+|দয়া\s+করে\s+)?(?:যাচাই\s+কর(?:ো|ুন)?\s*:?|সত্যি\s+কি\s+)", "", q)
        decl = re.sub(r"(?:^|\s)(?:কি|নাকি)(?=\s|[?।,!]|$)", " ", decl)
        decl = re.sub(r"\s+", " ", decl).strip().rstrip("?!।").strip()
        if decl:
            decl = decl + "।"
            return {"intent": "claim", "claim": decl, "presupposition": None, "query_note": "bn_polar"}

    toks = [t for t in re.split(r"[\s,।?!:;]+", q) if t]
    if 1 <= len(toks) <= 4 and not q.endswith("।") and not BN_VERB_RE.search(q) and not re.search(r"[=<>≥≤]", q):
        return {"intent": "open_qa", "claim": q.rstrip("?!।").strip(), "presupposition": None, "query_note": "bn_bare_fragment"}

    return {"intent": "claim", "claim": q, "presupposition": None, "query_note": "bn_declarative"}


def route_query(raw_query: str) -> dict:
    """Classify and normalize user queries cleanly while leaving standard claims untouched."""
    q = _fix_all_caps(raw_query.strip())
    if not q:
        return {"intent": "claim", "claim": q, "presupposition": None, "query_note": "empty"}

    if BN_CHAR_RE.search(q):
        return _route_bangla_query(q)

    m_vp = VERIFY_PREFIX_RE.match(q)
    if m_vp:
        inner = TRAILING_TAG_RE.sub("", q[m_vp.end():].strip()).strip()
        if inner and not inner.endswith("."):
            inner = inner.rstrip("?!") + "."
        mp = POLAR_AUX_RE.match(inner)
        if mp:
            inner = _polar_to_declarative(mp.group(1), mp.group(2))
        return {"intent": "claim", "claim": inner, "presupposition": None, "query_note": "verify_wrapper"}

    if WH_START_RE.match(q):
        presup = None
        m_fp = FALSE_PREM_WH_RE.match(q)
        if m_fp:
            presup = _polar_to_declarative(m_fp.group(1), m_fp.group(2))
        return {"intent": "open_qa", "claim": q, "presupposition": presup, "query_note": "wh_question"}

    m_pol = POLAR_AUX_RE.match(q)
    if m_pol and (
        q.endswith("?")
        or m_pol.group(1).lower() in (
            "is", "isn't", "are", "aren't", "can", "can't", "does", "doesn't",
            "did", "didn't", "was", "wasn't", "were", "weren't", "has", "have", "should", "will", "would",
        )
    ):
        decl = _polar_to_declarative(m_pol.group(1), m_pol.group(2))
        return {"intent": "claim", "claim": decl, "presupposition": None, "query_note": f"polar:{m_pol.group(1).lower()}"}

    is_ascii = all(ord(c) < 128 for c in q)
    toks = WORD_RE.findall(q)
    has_ed_verb = bool(re.search(r"\b[a-z]{3,}ed\b", q))
    has_s_verb = bool(len(toks) >= 3 and re.search(r"\b[a-z]{3,}(?:s|es)\b", " ".join(toks[1:-1])))
    if (
        is_ascii
        and not q.endswith(".")
        and 1 <= len(toks) <= 5
        and not FINITE_VERB_RE.search(q)
        and not has_ed_verb
        and not has_s_verb
        and not re.search(r"[=<>≥≤]", q)
    ):
        return {"intent": "open_qa", "claim": q.rstrip("?!").strip(), "presupposition": None, "query_note": "bare_fragment"}

    return {"intent": "claim", "claim": q, "presupposition": None, "query_note": "declarative"}
