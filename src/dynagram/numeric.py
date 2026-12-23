"""
Dynagram V5.5 (Vivid Line) — Deterministic Numeric, Range & Date-Month Inequality Verifier
===========================================================================================
Zero-model-cost symbolic checks for exact mathematical/calendar inequalities that
small 184M–435M NLI encoders reliably misjudge:
  1. Clinical / lab reference ranges: 'val (ref lo-hi)' vs 'within reference range'
  2. Strict boundary inequalities: 'under 12' vs '12-year-old', 'over $75' vs '$90',
     'minimum age is 16 in Country Y' vs '17-year-old in Country Y'
  3. 2-passage limit/budget/ceiling/SLA comparisons: budget $4.2M vs spending $5.1M,
     ceiling 4 GB vs measured 5.6 GB, SLA below 200 ms vs measured 340 ms
  4. Calendar month-order inequalities: 'after June' vs '24 June' / '24 July'
"""
import re

MONTH_NUM = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}

# 1. Lab reference range: 'HbA1c 6.8% (ref 4.0-5.6%)' or 'Potassium 4.1 mEq/L (ref 3.5-5.0 mEq/L)'
LAB_REF_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9]{2,}(?:\s+[A-Za-z]{3,})?)\s+(\d+(?:\.\d+)?)\s*(?:%|mEq/L|mg/dL|g/dL|U/L|mmol/L)?\s*"
    r"\(\s*ref\.?\s*(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)",
    re.I,
)
WITHIN_REF_CLAIM_RE = re.compile(r"\bwithin\s+(?:the\s+)?(?:normal\s+)?reference\s+range\b", re.I)

# 2A. Strict age bound: 'under 12 years of age' vs '12-year-old'
STRICT_AGE_UNDER_RE = re.compile(r"\b(?:strictly\s+)?(?:to\s+children\s+)?(?:under|below)\s+(\d{1,2})\s+years?\b", re.I)
AGE_INSTANCE_RE = re.compile(r"\b(\d{1,2})\s*-?\s*year\s*-?\s*old\b", re.I)

# 2B. Minimum age by named jurisdiction: 'is 18 in Country X and 16 in Country Y'
MIN_AGE_LOC_RE = re.compile(r"\b(\d{1,2})\s+in\s+([A-Z][A-Za-z0-9]+(?:\s+[A-Z][A-Za-z0-9]+)?)\b")

# 2C. Dollar threshold: 'only to domestic orders over $75' vs '$90 domestic order qualifies'
OVER_DOLLAR_RE = re.compile(r"\b(?:over|above|more\s+than)\s+\$([0-9][0-9,.]*)\b", re.I)
DOLLAR_VAL_RE = re.compile(r"\$([0-9][0-9,.]*)\b")

# 3. 2-passage budget / ceiling / SLA comparisons
LIMIT_VAL_RE = re.compile(
    r"\b(?:budget|ceiling|limit|cap|maximum)\b[^.;]{0,45}?\b(?:of|is|at)\s+\$?([0-9]+(?:\.[0-9]+)?)\s*(million|billion|thousand|GB|MB|KB|TB|ms|seconds?|mg|kg)?\b",
    re.I,
)
BELOW_SLA_RE = re.compile(
    r"\b(?:below|under|less\s+than)\s+([0-9]+(?:\.[0-9]+)?)\s*(ms|seconds?|s|GB|MB|%|mg)?\b",
    re.I,
)
ACTUAL_VAL_RE = re.compile(
    r"\b(?:spending|spent|reached|measured|peak\s+memory|response\s+time|latency|actual)\b[^.;]{0,45}?\b(?:at|is|was|reached|of)\s+\$?([0-9]+(?:\.[0-9]+)?)\s*(million|billion|thousand|GB|MB|KB|TB|ms|seconds?|mg|kg)?\b",
    re.I,
)

# 4. Month-order inequality: 'after June' / 'before June' vs '24 June 2019'
CLAIM_MONTH_INEQ_RE = re.compile(
    r"\b(after|before)\s+(january|february|march|april|may|june|july|august|september|october|november|december)\b(?!\s+\d{1,2})",
    re.I,
)
EVID_MONTH_RE = re.compile(
    r"\b(?:\d{1,2}\s+)?(january|february|march|april|may|june|july|august|september|october|november|december)(?:\s+\d{1,2})?(?:\s*,?\s*(?:19|20)\d{2})?\b",
    re.I,
)


def _to_float(s: str) -> float:
    return float(s.replace(",", ""))


def _norm_unit(u: str | None) -> str:
    if not u:
        return ""
    ul = u.lower().rstrip("s")
    return ul


def check_single_line_numeric_stance(claim: str, line: str) -> tuple[str | None, str]:
    """
    Check deterministic single-line numeric / range / month-inequality stances.
    Returns ('support' | 'oppose' | None, reason).
    """
    c_low = claim.casefold()
    l_low = line.casefold()

    # 1. Lab reference range ('HbA1c 6.8% (ref 4.0-5.6%)')
    if WITHIN_REF_CLAIM_RE.search(claim):
        for m in LAB_REF_RE.finditer(line):
            lab_name = m.group(1).strip().casefold()
            # Match at least one distinctive word of lab_name in claim
            lab_words = [w for w in lab_name.split() if len(w) >= 4 and w not in ("serum", "blood", "total")]
            if lab_words and any(w in c_low for w in lab_words):
                val, lo, hi = float(m.group(2)), float(m.group(3)), float(m.group(4))
                if lo <= val <= hi:
                    return "support", f"num:in_ref_range({val} in {lo}-{hi})"
                return "oppose", f"num:out_ref_range({val} not in {lo}-{hi})"

    # 2A. Strict age boundary ('under 12 years' vs '12-year-old')
    m_age_q = AGE_INSTANCE_RE.search(claim)
    if m_age_q:
        q_age = int(m_age_q.group(1))
        m_under = STRICT_AGE_UNDER_RE.search(line)
        if m_under and ("qualif" in c_low or "eligib" in c_low or "discount" in c_low):
            bound = int(m_under.group(1))
            if q_age >= bound:
                return "oppose", f"num:strict_under_age({q_age}>={bound})"
            return "support", f"num:strict_under_age({q_age}<{bound})"

        # 2B. Minimum age by location ('minimum driving age ... is 18 in Country X and 16 in Country Y')
        if "minimum" in l_low and "age" in l_low:
            for ml in MIN_AGE_LOC_RE.finditer(line):
                min_age = int(ml.group(1))
                loc = ml.group(2).strip()
                if loc.casefold() in c_low:
                    if q_age >= min_age:
                        return "support", f"num:meets_min_age({q_age}>={min_age} in {loc})"
                    return "oppose", f"num:below_min_age({q_age}<{min_age} in {loc})"

    # 2C. Over-dollar qualification ('domestic orders over $75' vs '$90 domestic order qualifies')
    if ("qualif" in c_low or "eligib" in c_low) and "$" in claim and "$" in line:
        m_ov = OVER_DOLLAR_RE.search(line)
        m_dv = DOLLAR_VAL_RE.search(claim)
        if m_ov and m_dv:
            # Respect domestic-only scope!
            if "domestic" in l_low and "international" in c_low:
                return "oppose", "num:scope_domestic_only"
            if ("domestic" not in l_low) or ("domestic" in c_low):
                q_val, bound = _to_float(m_dv.group(1)), _to_float(m_ov.group(1))
                if q_val > bound:
                    return "support", f"num:over_dollar({q_val}>{bound})"
                return "oppose", f"num:not_over_dollar({q_val}<={bound})"

    # 4. Month-order inequality ('commenced after June' vs 'Commencing 24 June 2019')
    m_ci = CLAIM_MONTH_INEQ_RE.search(claim)
    if m_ci:
        direction = m_ci.group(1).lower()
        q_mo = MONTH_NUM[m_ci.group(2).lower()]
        e_months = [MONTH_NUM[m.group(1).lower()] for m in EVID_MONTH_RE.finditer(line)]
        if len(set(e_months)) == 1:
            e_mo = e_months[0]
            # Only act if claim and line share substantial lexical overlap (same event!)
            c_toks = {w for w in re.findall(r"[a-z]{4,}", c_low) if w not in MONTH_NUM and w not in ("after", "before")}
            l_toks = set(re.findall(r"[a-z]{4,}", l_low))
            if len(c_toks & l_toks) >= 2:
                if direction == "after" and e_mo <= q_mo:
                    return "oppose", f"date:not_after_month({e_mo}<={q_mo})"
                if direction == "before" and e_mo >= q_mo:
                    return "oppose", f"date:not_before_month({e_mo}>={q_mo})"

    return None, ""


def check_multihop_numeric_stance(claim: str, lines: list[str], rel: list[int]) -> tuple[str | None, str]:
    """
    Compare a numeric limit/budget/ceiling/SLA in one retrieved passage against a
    measured/actual value in a second retrieved passage (2-hop numeric reasoning).
    """
    if len(rel) < 2:
        return None, ""
    c_low = claim.casefold()
    joined = " ".join(lines[i] for i in rel)

    # A. 'exceeded its budget/ceiling/limit'
    if re.search(r"\b(?:exceeded|over\s+budget|surpassed|broke)\b", c_low):
        m_lim = LIMIT_VAL_RE.search(joined)
        m_act = ACTUAL_VAL_RE.search(joined)
        if m_lim and m_act:
            lim_u, act_u = _norm_unit(m_lim.group(2)), _norm_unit(m_act.group(2))
            if lim_u == act_u:
                lim_v, act_v = _to_float(m_lim.group(1)), _to_float(m_act.group(1))
                if act_v > lim_v:
                    return "support", f"num2hop:exceeded({act_v}>{lim_v} {lim_u})"
                return "oppose", f"num2hop:not_exceeded({act_v}<={lim_v} {lim_u})"

    # B. 'complies with / meets the ... SLA' against 'requires ... below X' vs 'measured Y'
    if re.search(r"\b(?:complies?\s+with|meets?|satisfies?|within\s+the)\b", c_low) and "sla" in c_low:
        m_sla = BELOW_SLA_RE.search(joined)
        m_act = ACTUAL_VAL_RE.search(joined)
        if m_sla and m_act:
            sla_u, act_u = _norm_unit(m_sla.group(2)), _norm_unit(m_act.group(2))
            if sla_u == act_u:
                sla_v, act_v = _to_float(m_sla.group(1)), _to_float(m_act.group(1))
                if act_v >= sla_v:
                    return "oppose", f"num2hop:sla_violated({act_v}>={sla_v} {sla_u})"
                return "support", f"num2hop:sla_met({act_v}<{sla_v} {sla_u})"

    return None, ""
