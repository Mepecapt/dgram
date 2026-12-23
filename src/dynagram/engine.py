"""
Dynagram Vivid — Core 4-Way Claim Verification Engine (VividEngine)
====================================================================
Runs offline on CPU via ONNX Runtime:
  - `vivid_fast`     (default): DeBERTa-v3-base FP32 + MiniLM retriever (~1.2 GB RAM)
  - `vivid_flagship`          : DeBERTa-v3-large FP32 + MiniLM retriever (~2.4 GB RAM)
"""
from pathlib import Path
import time

from .models import OnnxNLI
from .retriever import HybridAntiRotRetriever, clean_line
from .guards import (
    INACTIVE_TAG_RE,
    strict_logic_verdict,
    extract_aliases,
    is_different_subject_person,
    is_different_as_of_cutoff,
    is_open_list,
    is_disjoint_year,
    deterministic_line_stances,
    deterministic_paired_conflict,
    aligned_substitution_signal,
    extract_diff_windows,
    split_long_passage,
    strip_iso_for_nli,
    is_ungrounded_entailment,
    has_competing_agent_person,
    extract_scope_signatures,
    is_hard_scope_mismatch,
    is_sibling_record_conflict,
    resolve_authority_and_temporal,
    check_unit_or_version_contradiction,
    allow_det_oppose,
    is_complementary_pair,
    authority_tier,
)
from .numeric import check_single_line_numeric_stance, check_multihop_numeric_stance

VIVID_CONFIGS = {
    "vivid_fast": {
        "model": "vivid_fast",
        "te": 0.50,
        "tc_multi": 0.50,
        "tc_single": 0.38,
        "c_over_n": 0.70,
        "rr_floor_long": -3.2,
        "rr_band_long": 9.0,
        "use_grounding": True,
        "use_tri": True,
        "tri_thr": 0.58,
        "oe_max": 0.28,
        "use_micro_win": True,
        "micro_thr": 0.78,
        "micro_c_min": 0.04,
        "use_sub": True,
        "sub_sim": 0.65,
        "sub_drop": 0.58,
        "sub_c_min": 0.12,
        "sub_tri_min": 0.48,
        "use_temporal": True,
        "use_joint_multihop": True,
        "joint_e_thr": 0.65,
        "joint_c_thr": 0.72,
    },
    "vivid_flagship": {
        "model": "vivid_flagship",
        "te": 0.50,
        "tc_multi": 0.50,
        "tc_single": 0.38,
        "c_over_n": 0.70,
        "rr_floor_long": -3.2,
        "rr_band_long": 9.0,
        "use_grounding": True,
        "use_tri": True,
        "tri_thr": 0.62,
        "oe_max": 0.25,
        "use_micro_win": True,
        "micro_thr": 0.78,
        "micro_c_min": 0.04,
        "use_sub": True,
        "sub_sim": 0.65,
        "sub_drop": 0.58,
        "sub_c_min": 0.12,
        "sub_tri_min": 0.48,
        "use_temporal": True,
        "use_joint_multihop": True,
        "joint_e_thr": 0.65,
        "joint_c_thr": 0.72,
    },
}

_ARM_ALIASES = {
    "fast": "vivid_fast", "v54_fast": "vivid_fast", "v55_fast": "vivid_fast",
    "flagship": "vivid_flagship", "v54_flagship": "vivid_flagship", "v55_flagship": "vivid_flagship",
    "dual": "vivid_dual", "v55_dual": "vivid_dual",
}


class VividEngine:
    """Offline CPU 4-way verification engine (Yes / No / Both / Unknown). Supports 'fast', 'flagship', and 'dual'."""

    def __init__(self, arm: str = "vivid_fast", intra_threads: int = 4, model_dir: Path | str | None = None):
        arm = _ARM_ALIASES.get(arm, arm)
        if arm == "vivid_dual":
            self.arm = "vivid_dual"
            self._intra_threads = intra_threads
            self._model_dir = model_dir
            self.retriever = HybridAntiRotRetriever(intra_threads=intra_threads, model_dir=model_dir)
            self.fast_eng = VividEngine.__new__(VividEngine)
            self.fast_eng.arm = "vivid_fast"
            self.fast_eng.cfg = VIVID_CONFIGS["vivid_fast"]
            self.fast_eng.nli = OnnxNLI("vivid_fast", intra_threads=intra_threads, model_dir=model_dir, low_memory=True)
            self.fast_eng.retriever = self.retriever
            self.large_eng = None
            self.nli = self.fast_eng.nli
            self.cfg = VIVID_CONFIGS["vivid_fast"]
            return

        if arm not in VIVID_CONFIGS:
            raise ValueError(f"Unknown Vivid arm: {arm!r}. Choose 'fast', 'flagship', or 'dual'.")
        self.arm = arm
        self.cfg = VIVID_CONFIGS[arm]
        # Load NLI first to avoid virtual memory fragmentation on Windows
        self.nli = OnnxNLI(self.cfg["model"], intra_threads=intra_threads, model_dir=model_dir)
        self.retriever = HybridAntiRotRetriever(intra_threads=intra_threads, model_dir=model_dir)

    def preindex(self, lines: list[str]):
        return self.retriever.encode_dense([clean_line(x) for x in lines])

    def _score_passage_with_windowing(self, claim: str, line: str):
        windows = split_long_passage(line)
        if len(windows) == 1:
            return self.nli.score_pairs([strip_iso_for_nli(line)], [claim])[0]
        w_scores = self.retriever.score_cross(claim, [strip_iso_for_nli(w) for w in windows])
        top_w = [windows[i] for i in sorted(range(len(windows)), key=lambda i: -w_scores[i])[:2]]
        cands = [strip_iso_for_nli(line)] + [strip_iso_for_nli(w) for w in top_w]
        res = self.nli.score_pairs(cands, [claim] * len(cands))
        return max(res, key=lambda s: max(s["e"], s["c"]))

    def _ensure_dual_fast(self):
        if self.fast_eng.nli is None:
            self.fast_eng.nli = OnnxNLI("vivid_fast", intra_threads=self._intra_threads, model_dir=self._model_dir, low_memory=True)
            self.nli = self.fast_eng.nli

    def _ensure_dual_large(self):
        if self.large_eng is not None and self.large_eng.nli is not None:
            return True
        le = VividEngine.__new__(VividEngine)
        le.arm = "vivid_flagship"
        le.cfg = VIVID_CONFIGS["vivid_flagship"]
        le.retriever = self.retriever
        try:
            le.nli = OnnxNLI("vivid_flagship", intra_threads=self._intra_threads, model_dir=self._model_dir, low_memory=True)
            self.large_eng = le
            return True
        except Exception:
            # Tight RAM (e.g., 8-16 GB Windows commit ceiling): unload fast temporarily so large fits under 2.4 GB!
            import gc
            self.fast_eng.nli = None
            self.nli = None
            gc.collect()
            try:
                le.nli = OnnxNLI("vivid_flagship", intra_threads=self._intra_threads, model_dir=self._model_dir, low_memory=True)
                self.large_eng = le
                return True
            except Exception:
                # Do not reload fast immediately; ask() already has fast_out ready to return!
                return False

    def ask(self, claim: str, lines: list[str], doc_embs=None, pre_selected=None) -> dict:
        if self.arm == "vivid_dual":
            t0 = time.perf_counter()
            self._ensure_dual_fast()
            fast_out = self.fast_eng.ask(claim, lines, doc_embs=doc_embs, pre_selected=pre_selected)
            if fast_out["answer"] == "Both" or fast_out["route"] == "strict_logic":
                fast_out["route"] = f"vivid_dual:fast({fast_out['route']})"
                return fast_out
            if not self._ensure_dual_large():
                fast_out["route"] = "vivid_dual:fast_low_ram_fallback"
                fast_out["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return fast_out
            large_out = self.large_eng.ask(claim, lines, doc_embs=doc_embs, pre_selected=pre_selected)
            large_out["route"] = "vivid_dual:escalated"
            large_out["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return large_out

        t0 = time.perf_counter()
        cfg = self.cfg

        if pre_selected is None and len(lines) <= 20:
            lv, refs = strict_logic_verdict(claim, lines)
            if lv is not None:
                return {
                    "answer": lv, "route": "strict_logic", "retrieved": refs,
                    "support": refs if lv in ("Yes", "Both") else [],
                    "oppose": refs if lv in ("No", "Both") else [],
                    "reason": "strict_logic", "tri_calls": 0, "micro_calls": 0,
                    "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        if pre_selected is not None:
            kept, rr_map, ret_meta = pre_selected
        else:
            kept, rr_map, ret_meta = self.retriever.retrieve(
                claim, lines,
                rr_floor_long=cfg["rr_floor_long"],
                rr_band_long=cfg["rr_band_long"],
                doc_embs=doc_embs,
            )

        if not kept:
            return {
                "answer": "Unknown", "route": "vivid_engine", "retrieved": [],
                "support": [], "oppose": [], "reason": "no_relevant_evidence",
                "tri_calls": 0, "micro_calls": 0, "retrieval": ret_meta,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        aliases = extract_aliases([lines[i] for i in kept])
        rel = [
            i for i in kept
            if not INACTIVE_TAG_RE.match(lines[i].strip())
            and not is_different_subject_person(claim, lines[i], aliases)
            and not is_disjoint_year(claim, lines[i])
            and not is_hard_scope_mismatch(claim, lines[i])
        ]
        if not rel:
            return {
                "answer": "Unknown", "route": "vivid_engine", "retrieved": [],
                "support": [], "oppose": [], "reason": "filtered_by_scope",
                "tri_calls": 0, "micro_calls": 0, "retrieval": ret_meta,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        sc_by_idx = {}
        short_idxs = [i for i in rel if len(split_long_passage(lines[i])) == 1]
        long_idxs = [i for i in rel if i not in short_idxs]
        if short_idxs:
            prems = [strip_iso_for_nli(lines[i]) for i in short_idxs]
            for i, s in zip(short_idxs, self.nli.score_pairs(prems, [claim] * len(prems))):
                sc_by_idx[i] = s
        for i in long_idxs:
            sc_by_idx[i] = self._score_passage_with_windowing(claim, lines[i])

        det_by_idx = {i: d for i, d in zip(rel, deterministic_line_stances(claim, [lines[i] for i in rel]))}
        open_list = {i: is_open_list(claim, lines[i]) for i in rel}
        cutoff = {i: is_different_as_of_cutoff(claim, lines[i]) for i in rel}

        sup, opp = set(), set()
        reason = "nli"
        tc_use = cfg["tc_single"] if len(rel) == 1 else cfg["tc_multi"]

        for i in rel:
            s = sc_by_idx[i]
            uv_why = check_unit_or_version_contradiction(claim, lines[i])
            if uv_why:
                opp.add(i)
                reason = uv_why
                continue

            num_st, num_why = check_single_line_numeric_stance(claim, lines[i])
            if num_st == "support":
                sup.add(i)
                reason = num_why
                continue
            if num_st == "oppose" and not cutoff[i]:
                opp.add(i)
                reason = num_why
                continue

            ungrounded, g_why = is_ungrounded_entailment(claim, lines[i]) if cfg["use_grounding"] else (False, "")
            if ungrounded and g_why.startswith("ungrounded_person:") and has_competing_agent_person(claim, lines[i]):
                opp.add(i)
                reason = f"competing_agent:{g_why}"
                continue

            if det_by_idx[i][0] == "support" and not ungrounded:
                sup.add(i)
            elif (
                det_by_idx[i][0] == "oppose"
                and not cutoff[i]
                and s["e"] < 0.80
                and allow_det_oppose(det_by_idx[i][1], claim, lines[i])
            ):
                opp.add(i)
                reason = f"det:{det_by_idx[i][1]}"
            else:
                if s["e"] >= cfg["te"] and s["e"] >= s["c"] and s["e"] >= s["n"] and not ungrounded:
                    sup.add(i)
                elif s["c"] >= tc_use and s["c"] >= s["e"] and s["c"] >= s["n"] * cfg["c_over_n"] and not open_list[i] and not cutoff[i]:
                    opp.add(i)
                elif ungrounded and s["e"] >= cfg["te"]:
                    reason = f"veto:{g_why}"

        if sup and opp:
            best_sup = max(sup, key=lambda i: sc_by_idx[i]["e"])
            filtered_opp = {j for j in opp if not is_sibling_record_conflict(claim, lines[best_sup], lines[j])}
            if filtered_opp != opp:
                opp = filtered_opp
                reason = f"{reason}|sibling_isolated"

        if sup and not opp and len(rel) >= 2:
            for i in sorted(sup):
                for j in rel:
                    if j == i or j in sup or open_list[j] or cutoff[j] or is_sibling_record_conflict(claim, lines[i], lines[j]):
                        continue
                    why = deterministic_paired_conflict(claim, lines[i], lines[j])
                    if why and allow_det_oppose(why, claim, lines[j]):
                        opp.add(j)
                        reason = f"det_pair:{why}"

        tri_map, tri_calls, micro_calls = {}, 0, 0
        if (cfg["use_tri"] or cfg["use_sub"] or cfg["use_micro_win"]) and sup and not opp and len(rel) >= 2:
            best_sup = max(sup, key=lambda i: sc_by_idx[i]["e"])
            sup_tier = authority_tier(lines[best_sup])
            others = [
                j for j in rel
                if j != best_sup and j not in sup and not open_list[j] and not cutoff[j]
                and not is_sibling_record_conflict(claim, lines[best_sup], lines[j])
                and authority_tier(lines[j]) >= sup_tier
            ]
            if others:
                la = strip_iso_for_nli(lines[best_sup])
                premises, hyps = [], []
                for j in others:
                    lb = strip_iso_for_nli(lines[j])
                    premises.extend([la, lb])
                    hyps.extend([lb, la])
                tsc = self.nli.score_pairs(premises, hyps)
                tri_calls = len(others) * 2
                for k, j in enumerate(others):
                    tri_map[(best_sup, j)] = max(tsc[2 * k]["c"], tsc[2 * k + 1]["c"])

        if cfg["use_tri"] and sup and not opp and tri_map:
            for (i, j), c_pair in tri_map.items():
                if i in sup and j in rel and j not in sup and not open_list[j] and not cutoff[j]:
                    wi, wj = set(lines[i].casefold().split()), set(lines[j].casefold().split())
                    if (len(wi & wj) / max(1, len(wi | wj))) < 0.16 and sc_by_idx[j]["c"] < 0.15:
                        continue
                    if c_pair >= cfg["tri_thr"] and sc_by_idx[j]["e"] <= cfg["oe_max"]:
                        opp.add(j)
                        reason = f"triangular:{c_pair:.2f}"

        if cfg["use_micro_win"] and sup and not opp and len(rel) >= 2:
            best_sup = max(sup, key=lambda i: sc_by_idx[i]["e"])
            sup_tier = authority_tier(lines[best_sup])
            for j in rel:
                if j == best_sup or j in sup or open_list[j] or cutoff[j]:
                    continue
                if is_sibling_record_conflict(claim, lines[best_sup], lines[j]) or authority_tier(lines[j]) < sup_tier:
                    continue
                if sc_by_idx[j]["e"] > 0.25 or (sc_by_idx[best_sup]["e"] - sc_by_idx[j]["e"]) < 0.58:
                    continue
                if sc_by_idx[j]["c"] < cfg["micro_c_min"] and tri_map.get((best_sup, j), 0.0) < 0.20:
                    continue
                dw = extract_diff_windows(claim, lines[best_sup], lines[j], radius=8)
                if not dw:
                    continue
                msc = self.nli.score_pairs([dw["win_sup"], dw["win_other"]], [dw["win_other"], dw["win_sup"]])
                micro_calls += 2
                mc = max(msc[0]["c"], msc[1]["c"])
                if mc >= cfg["micro_thr"]:
                    opp.add(j)
                    reason = f"micro_tri:{mc:.2f}"

        if cfg["use_sub"] and sup and not opp and len(rel) >= 2:
            for i in sorted(sup):
                sup_tier = authority_tier(lines[i])
                for j in rel:
                    if j == i or j in sup or open_list[j] or cutoff[j]:
                        continue
                    if is_sibling_record_conflict(claim, lines[i], lines[j]) or authority_tier(lines[j]) < sup_tier:
                        continue
                    sig = aligned_substitution_signal(claim, lines[i], lines[j])
                    if not sig["matched"] or sig["sim"] < cfg["sub_sim"]:
                        continue
                    if (sc_by_idx[i]["e"] - sc_by_idx[j]["e"]) < cfg["sub_drop"] or sc_by_idx[j]["e"] > 0.25:
                        continue
                    if sc_by_idx[j]["c"] >= cfg["sub_c_min"] or tri_map.get((i, j), 0.0) >= cfg["sub_tri_min"]:
                        opp.add(j)
                        reason = f"aligned_sub:sim={sig['sim']}"

        if cfg["use_temporal"] and (sup or opp):
            sup, opp, t_note = resolve_authority_and_temporal(claim, lines, rel, sup, opp)
            if t_note:
                reason = f"{reason}|{t_note}"

        if not sup and not opp and len(rel) >= 2:
            mh_st, mh_why = check_multihop_numeric_stance(claim, lines, rel)
            if mh_st == "support":
                sup.update(rel[:2])
                reason = mh_why
            elif mh_st == "oppose":
                opp.update(rel[:2])
                reason = mh_why

        if cfg["use_joint_multihop"] and not sup and not opp and len(rel) >= 2:
            ranked_raw = sorted(rel, key=lambda i: -rr_map.get(i, 0.0))[:3]
            seen_rids, ranked = set(), []
            for idx_r in ranked_raw:
                rids = extract_scope_signatures(lines[idx_r])["record_ids"]
                if rids and seen_rids and not (rids & seen_rids):
                    continue
                seen_rids |= rids
                ranked.append(idx_r)
            has_comp = len(ranked) >= 2 and any(
                is_complementary_pair(lines[ranked[a]], lines[ranked[b]])
                for a in range(len(ranked)) for b in range(a + 1, len(ranked))
            )
            if has_comp:
                joint_prem = " ".join(strip_iso_for_nli(lines[i]) for i in ranked)
                ungrounded_j, _ = is_ungrounded_entailment(claim, joint_prem) if cfg["use_grounding"] else (False, "")
                has_carveout = any("notwithstanding" in lines[i].casefold() or "shall not apply" in lines[i].casefold() for i in ranked)
                if not ungrounded_j:
                    js = self.nli.score_pairs([joint_prem], [claim])[0]
                    if js["e"] >= cfg["joint_e_thr"] and js["e"] >= js["c"] and js["e"] >= js["n"] and not has_carveout:
                        sup.update(ranked)
                        reason = f"joint_multihop:e={js['e']:.2f}"
                    elif js["c"] >= cfg["joint_c_thr"] and js["c"] >= js["e"] and js["c"] >= js["n"] and not all(open_list[i] for i in ranked):
                        opp.update(ranked)
                        reason = f"joint_multihop:c={js['c']:.2f}"

        ans = "Both" if (sup and opp) else "Yes" if sup else "No" if opp else "Unknown"
        return {
            "answer": ans,
            "route": "vivid_engine",
            "retrieved": rel,
            "support": sorted(sup),
            "oppose": sorted(opp),
            "reason": reason,
            "tri_calls": tri_calls,
            "micro_calls": micro_calls,
            "retrieval": ret_meta,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
