"""Tier 1 Deterministic Clinical Evaluator — Entity-Anchored 4-Tuple + Vi-CRIMSON + FICS v2.0.

Pure Python 3.10+ stdlib (zero external dependencies, < 5s / 540 samples on CPU).
"""

from __future__ import annotations

import argparse
import collections
import math
import random
import re
from pathlib import Path
from typing import Any

from .contracts import (
    ExtractedFinding,
    UnifiedRecord,
    default_config_dir,
    load_json,
    read_jsonl,
    save_json,
    write_jsonl,
)
from .vn_rad_normalizer import expand_shared_subject_plus, load_typo_map, normalize_text, split_and_stitch_bullets

ACTIVE_POLARITIES = ("positive", "uncertain", "differential")


def _safe_div(num: float, den: float, default: float = 0.0) -> float:
    return num / den if den > 0 else default


def _js_divergence(p_counts: collections.Counter[str], q_counts: collections.Counter[str]) -> float:
    keys = sorted(set(p_counts) | set(q_counts))
    if not keys:
        return 0.0
    p_tot = sum(p_counts.values())
    q_tot = sum(q_counts.values())
    if p_tot == 0 and q_tot == 0:
        return 0.0
    if p_tot == 0 or q_tot == 0:
        return 1.0
    js = 0.0
    for k in keys:
        p = p_counts[k] / p_tot
        q = q_counts[k] / q_tot
        m = 0.5 * (p + q)
        if p > 0:
            js += 0.5 * p * math.log2(p / m)
        if q > 0:
            js += 0.5 * q * math.log2(q / m)
    return round(js, 4)


def _bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 42) -> list[float]:
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        s = sum(values[rng.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * (n_boot - 1))]
    hi = means[int(0.975 * (n_boot - 1))]
    return [round(lo, 4), round(hi, 4)]


class Tier1Extractor:
    """Entity-anchored Vietnamese chest X-ray extractor & Vi-CRIMSON / FICS v2.0 scorer."""

    def __init__(
        self,
        schema_path: str | Path | None = None,
        typo_map_path: str | Path | None = None,
        fics_rules_path: str | Path | None = None,
    ) -> None:
        cfg_dir = default_config_dir()
        self.schema = load_json(schema_path or (cfg_dir / "vixray_clinical_schema.json"))
        self.typo_map = load_typo_map(typo_map_path)
        self.fics_rules = load_json(fics_rules_path or (cfg_dir / "fics_entailment_rules.json"))

        self.alpha = float(self.schema["penalties"]["attribute_error_alpha"])
        self.beta = float(self.schema["penalties"]["negation_flip_beta"])
        self.entity_meta: dict[str, dict[str, Any]] = {e["id"]: e for e in self.schema["entities"]}

        # Compile synonym table sorted longest-first to avoid substring collisions
        syn_pairs: list[tuple[str, str, re.Pattern[str]]] = []
        for ent in self.schema["entities"]:
            eid = ent["id"]
            for syn in ent["synonyms"]:
                syn_norm = normalize_text(syn, self.typo_map)
                if not syn_norm:
                    continue
                pat = re.compile(
                    r"(?<![a-zà-ỹ0-9])" + re.escape(syn_norm) + r"(?![a-zà-ỹ0-9])",
                    flags=re.IGNORECASE,
                )
                syn_pairs.append((syn_norm, eid, pat))
        syn_pairs.sort(key=lambda x: len(x[0]), reverse=True)
        self._syn_patterns = syn_pairs

        # Precompile negation/pseudo-negation regexes
        self._pseudo_neg = [normalize_text(p, self.typo_map) for p in self.schema.get("pseudo_negation_whitelist", [])]
        self._neg_cues = [normalize_text(p, self.typo_map) for p in self.schema.get("negation_cues", [])]
        self._deu_patterns = [re.compile(p, re.IGNORECASE) for p in self.schema.get("anatomical_normal_deu_patterns", [])]
        self._sharp_cpa_patterns = [re.compile(p, re.IGNORECASE) for p in self.schema.get("sharp_cpa_patterns", [])]
        self._unc_cues = [normalize_text(p, self.typo_map) for p in self.schema.get("uncertainty_cues", [])]
        self._pos_override = [normalize_text(p, self.typo_map) for p in self.schema.get("positive_override_cues", [])]
        self._diff_cues = [normalize_text(p, self.typo_map) for p in self.schema.get("differential_cues", [])]
        self._supine_cues = [normalize_text(p, self.typo_map) for p in self.schema.get("supine_pose_cues", [])]

    def _compute_weight(self, entity_id: str, age: int | None, supine_pose: bool) -> float:
        meta = self.entity_meta[entity_id]
        w = float(meta["base_weight"])
        for rule in meta.get("context_rules", []):
            cond = rule.get("condition", "")
            if cond == "age < 50" and age is not None and age < 50:
                w = float(rule["override_weight"])
            elif cond == "age >= 60" and age is not None and age >= 60:
                w = float(rule["override_weight"])
            elif cond == "supine_pose == true" and supine_pose:
                w = float(rule["override_weight"])
        return w

    def _detect_laterality(self, window_text: str) -> str:
        t = window_text.lower()
        lat_cfg = self.schema["laterality_cues"]
        for cue in lat_cfg["bilateral"]:
            if cue in t:
                return "bilateral"
        has_r = any(re.search(cue, t) if "[^" in cue else (cue in t) for cue in lat_cfg["right"])
        has_l = any(re.search(cue, t) if "[^" in cue else (cue in t) for cue in lat_cfg["left"])
        if has_r and has_l:
            return "bilateral"
        if has_r:
            return "right"
        if has_l:
            return "left"
        return "none"

    def _detect_polarity(self, entity_id: str, span_text: str, left_ctx: str, full_clause: str) -> str:
        if entity_id == "normal_exam":
            return "negative"

        # 1. Explicit differential clause
        if any(cue in full_clause for cue in self._diff_cues):
            return "differential"

        # 2. Mask pseudo-negation phrases BEFORE checking negation cues
        masked_span = span_text
        masked_left = left_ctx
        masked_clause = full_clause
        for pneg in self._pseudo_neg:
            token = " __PNEG__ "
            masked_span = masked_span.replace(pneg, token)
            masked_left = masked_left.replace(pneg, token)
            masked_clause = masked_clause.replace(pneg, token)

        # 3. Specific anatomical normal templates
        if entity_id == "cpa_blunting" and any(p.search(masked_clause) for p in self._sharp_cpa_patterns):
            return "negative"
        if entity_id == "diaphragm_elevation" and any(p.search(masked_clause) for p in self._deu_patterns):
            if "lên cao" not in masked_clause and "nâng cao" not in masked_clause:
                return "negative"
        if entity_id == "interstitial_lesion" and "sáng đều" in masked_clause:
            if not any(k in masked_clause for k in ("mờ kính", "tổn thương", "dày", "kém sáng", "rốn phổi tăng đậm")):
                return "negative"

        # 4. Internal negation inside the matched span (e.g., "bóng tim không to")
        if any(neg in masked_span for neg in ("không to", "không thấy", "chưa thấy", "không có", "bình thường")):
            return "negative"

        # 5. Preceding negation scope (only within local left window, NOT overriding positive override)
        local_left = masked_left[-36:]
        if any(neg in local_left for neg in self._neg_cues):
            return "negative"

        # 6. Vietnamese hospital convention: "nghĩ nhiều đến" == POSITIVE
        if any(pos in local_left for pos in self._pos_override):
            return "positive"

        # 7. Uncertainty scope (exclude "nghĩ nhiều đến")
        if any(unc in local_left for unc in self._unc_cues):
            return "uncertain"

        return "positive"

    def _is_laterality_mismatch(self, entity_id: str, ref_lat: str, pred_lat: str) -> bool:
        """Apply principled laterality matching based on entity laterality_scope.

        - 'none': never mismatches (e.g., normal_exam).
        - 'diffuse_or_midline': only mismatches on explicit contralateral conflict (left <-> right).
          Prevents penalizing diffuse entities (e.g., interstitial_lesion) when an Impression omits
          redundant 'hai phổi' while still catching true side reversals.
        - 'lateralized': strict match when ref_lat != 'none'.
        """
        scope = self.entity_meta[entity_id].get("laterality_scope", "lateralized")
        if scope == "none":
            return False
        if scope == "diffuse_or_midline":
            return {ref_lat, pred_lat} == {"left", "right"}
        return ref_lat != "none" and pred_lat != ref_lat

    def extract(
        self,
        raw_text: str,
        age: int | None = None,
        sex: str | None = None,
        view: str | None = None,
    ) -> list[ExtractedFinding]:
        """Extract normalized 4-tuple clinical findings from a Vietnamese radiology report."""
        del sex  # reserved for future sex-conditioned rules
        if not raw_text:
            return []

        norm_full = normalize_text(raw_text, self.typo_map)
        supine_pose = (str(view or "").strip().upper() == "AP") or any(c in norm_full for c in self._supine_cues)

        bullets = split_and_stitch_bullets(raw_text, self.typo_map)
        clauses: list[str] = []
        for b in bullets:
            for sent in re.split(r"[.;]+", b):
                sent = sent.strip()
                if not sent:
                    continue
                clauses.extend(expand_shared_subject_plus(sent))

        findings: list[ExtractedFinding] = []
        for c_idx, clause in enumerate(clauses):
            # Greedy non-overlapping longest-match entity anchoring
            occupied: list[tuple[int, int]] = []
            hits: list[tuple[int, int, str, str]] = []
            for syn_norm, eid, pat in self._syn_patterns:
                for m in pat.finditer(clause):
                    s, e = m.start(), m.end()
                    if any(not (e <= os or s >= oe) for os, oe in occupied):
                        continue
                    occupied.append((s, e))
                    hits.append((s, e, eid, m.group(0)))
            hits.sort(key=lambda x: x[0])

            for h_idx, (s, e, eid, span_txt) in enumerate(hits):
                prev_end = hits[h_idx - 1][1] if h_idx > 0 else 0
                next_start = hits[h_idx + 1][0] if h_idx + 1 < len(hits) else len(clause)
                left_ctx = clause[prev_end:s]
                right_ctx = clause[e:next_start]

                # Skip bare structural mention if purely normal template (e.g. "bờ vòm hoành hai bên đều")
                polarity = self._detect_polarity(eid, span_txt, left_ctx, f"{left_ctx}{span_txt}{right_ctx}")
                # Guard: bare "góc sườn hoành" without "tù"/"mờ"/"vuông" or "nhọn" is non-actionable
                if (
                    eid == "cpa_blunting"
                    and polarity == "positive"
                    and not any(k in span_txt or k in right_ctx[:20] for k in ("tù", "mờ", "vuông"))
                ):
                    continue
                if eid == "diaphragm_elevation" and polarity == "positive" and "cao" not in span_txt and "cao" not in right_ctx[:20]:
                    continue

                # Prefer right-hand local modifier for laterality; fall back to span, then left window
                lat = self._detect_laterality(right_ctx)
                if lat == "none":
                    lat = self._detect_laterality(span_txt)
                if lat == "none":
                    lat = self._detect_laterality(left_ctx)

                # Guard against false aortic_calcification when parenthetical supine/etc.
                w = self._compute_weight(eid, age, supine_pose)
                findings.append(
                    ExtractedFinding(
                        entity_id=eid,
                        polarity=polarity,
                        laterality=lat,
                        severity_tier=self.entity_meta[eid]["severity_tier"],
                        weight=w,
                        matched_span=span_txt,
                        supine_pose=supine_pose,
                        clause_idx=c_idx,
                    )
                )

        # Deduplicate keeping most specific / highest-priority finding per entity_id
        dedup: dict[str, ExtractedFinding] = {}
        prio = {"positive": 4, "differential": 3, "uncertain": 2, "negative": 1}
        for f in findings:
            cur = dedup.get(f.entity_id)
            if cur is None:
                dedup[f.entity_id] = f
            else:
                if prio[f.polarity] > prio[cur.polarity]:
                    dedup[f.entity_id] = f
                elif prio[f.polarity] == prio[cur.polarity] and cur.laterality == "none" and f.laterality != "none":
                    dedup[f.entity_id] = f

        result = list(dedup.values())
        # Keep normal_exam ONLY if no abnormal active finding exists
        has_abn = any(f.entity_id != "normal_exam" and f.polarity in ACTIVE_POLARITIES for f in result)
        if has_abn:
            result = [f for f in result if f.entity_id != "normal_exam"]
        return result

    def score_pair(
        self,
        ref_text: str,
        pred_text: str,
        age: int | None = None,
        sex: str | None = None,
        view: str | None = None,
    ) -> dict[str, Any]:
        """Compute Vi-CRIMSON and fine-grained error breakdown for a single Ref/Pred pair."""
        ref_all = self.extract(ref_text, age=age, sex=sex, view=view)
        pred_all = self.extract(pred_text, age=age, sex=sex, view=view)

        ref_map = {f.entity_id: f for f in ref_all if f.entity_id != "normal_exam"}
        pred_map = {f.entity_id: f for f in pred_all if f.entity_id != "normal_exam"}

        ref_abn = {k: v for k, v in ref_map.items() if v.polarity in ACTIVE_POLARITIES}
        pred_abn = {k: v for k, v in pred_map.items() if v.polarity in ACTIVE_POLARITIES}

        matched, attr_errors, neg_flips, missed, hallucinated, lat_errors = [], [], [], [], [], []
        unc_total, unc_match = 0, 0
        shared_neg_den = 0

        for eid, rf in ref_abn.items():
            pf = pred_map.get(eid)
            if pf is None:
                missed.append({"entity_id": eid, "weight": rf.weight, "tier": rf.severity_tier, "ref_lat": rf.laterality})
                continue
            shared_neg_den += 1
            if pf.polarity == "negative":
                neg_flips.append({"entity_id": eid, "weight": rf.weight, "ref_pol": rf.polarity, "pred_pol": pf.polarity})
                continue

            # Both active: check uncertainty & laterality
            unc_total += 1
            if rf.polarity == pf.polarity or (rf.polarity == "differential" and pf.polarity == "uncertain"):
                unc_match += 1

            lat_bad = False
            if self._is_laterality_mismatch(eid, rf.laterality, pf.laterality):
                lat_bad = True
                lat_errors.append({"entity_id": eid, "ref_lat": rf.laterality, "pred_lat": pf.laterality, "weight": rf.weight})

            if lat_bad:
                attr_errors.append({"entity_id": eid, "type": "laterality", "weight": rf.weight})
            else:
                matched.append({"entity_id": eid, "weight": rf.weight, "tier": rf.severity_tier})

        for eid, pf in pred_abn.items():
            rf = ref_map.get(eid)
            if rf is None:
                hallucinated.append({"entity_id": eid, "weight": pf.weight, "tier": pf.severity_tier, "pred_lat": pf.laterality})
            elif rf.polarity == "negative":
                shared_neg_den += 1
                neg_flips.append({"entity_id": eid, "weight": pf.weight, "ref_pol": rf.polarity, "pred_pol": pf.polarity})

        # Vi-CRIMSON in (-1, 1]
        if not ref_abn:
            if not hallucinated:
                vi_crimson = 1.0
            else:
                vi_crimson = -min(1.0, sum(h["weight"] for h in hallucinated) / 1.0)
        else:
            num = (
                sum(m["weight"] for m in matched)
                - self.alpha * sum(a["weight"] for a in attr_errors)
                - self.beta * sum(n["weight"] for n in neg_flips)
                - sum(h["weight"] for h in hallucinated)
            )
            den = sum(r.weight for r in ref_abn.values()) + sum(h["weight"] for h in hallucinated)
            vi_crimson = max(-1.0, min(1.0, _safe_div(num, den, 0.0)))

        return {
            "vi_crimson": round(vi_crimson, 4),
            "ref_entities": [f.to_dict() for f in ref_all],
            "pred_entities": [f.to_dict() for f in pred_all],
            "matched": matched,
            "attr_errors": attr_errors,
            "negation_flips": neg_flips,
            "laterality_errors": lat_errors,
            "missed": missed,
            "hallucinated": hallucinated,
            "shared_neg_den": shared_neg_den,
            "unc_total": unc_total,
            "unc_match": unc_match,
            "is_normal_ref": len(ref_abn) == 0,
            "normal_correct": (len(ref_abn) == 0 and len(hallucinated) == 0),
        }

    def score_fics(
        self,
        findings_text: str | None,
        impressions_text: str | None,
        age: int | None = None,
        view: str | None = None,
    ) -> dict[str, Any]:
        """Compute FICS v2.0 (Contradiction + Unsupported w/ Entailment Graph + Critical Synthesis Omission)."""
        if not findings_text or not impressions_text:
            return {"applicable": False}

        f_norm = normalize_text(findings_text, self.typo_map)
        t1_all = self.extract(findings_text, age=age, view=view)
        t2_all = self.extract(impressions_text, age=age, view=view)

        t1_map = {f.entity_id: f for f in t1_all if f.entity_id != "normal_exam"}
        t2_abn = {f.entity_id: f for f in t2_all if f.entity_id != "normal_exam" and f.polarity in ACTIVE_POLARITIES}
        t1_abn = {k: v for k, v in t1_map.items() if v.polarity in ACTIVE_POLARITIES}

        # Build entailed entities set from clinical deduction rules
        entailed: dict[str, set[str]] = collections.defaultdict(set)
        for rule in self.fics_rules.get("rules", []):
            hit_ent = [t1_abn[e] for e in rule.get("findings_any_entities", []) if e in t1_abn]
            hit_cue = any(cue in f_norm for cue in rule.get("findings_any_cues", []))
            if hit_ent or hit_cue:
                lats = {f.laterality for f in hit_ent} if hit_ent else {"any"}
                for imp_eid in rule.get("entails_impression", []):
                    if rule.get("preserve_laterality") and hit_ent:
                        entailed[imp_eid].update(lats)
                    else:
                        entailed[imp_eid].add("any")

        contra = 0
        unsupported = 0
        for eid, t2f in t2_abn.items():
            t1f = t1_map.get(eid)
            if t1f is not None:
                if t1f.polarity == "negative":
                    contra += 1
                elif (
                    t1f.laterality != "none"
                    and t2f.laterality != "none"
                    and self._is_laterality_mismatch(eid, t1f.laterality, t2f.laterality)
                ):
                    contra += 1
                continue
            # Not directly in Turn 1: check entailment graph
            if eid in entailed:
                allowed = entailed[eid]
                if "any" in allowed or "none" in allowed or t2f.laterality == "none" or t2f.laterality in allowed:
                    continue
                contra += 1
            else:
                unsupported += 1

        # Critical Synthesis Omission: Tier 1/2 active findings in Turn 1 missing from Turn 2
        crit_t1 = {k: v for k, v in t1_abn.items() if v.severity_tier in ("tier1_urgent", "tier2_actionable")}
        crit_omit = 0
        for eid, t1f in crit_t1.items():
            if eid in t2_abn:
                continue
            # Allow entailment equivalence (e.g., tù góc sườn hoành in T1 -> tràn dịch màng phổi in T2)
            covered_by_entail = False
            for rule in self.fics_rules.get("rules", []):
                if eid in rule.get("findings_any_entities", []):
                    if any(imp_e in t2_abn for imp_e in rule.get("entails_impression", [])):
                        covered_by_entail = True
                        break
            if not covered_by_entail:
                crit_omit += 1

        den = len(t2_abn) + crit_omit
        fics_v2 = 1.0 if den == 0 else max(0.0, 1.0 - (contra + unsupported + crit_omit) / den)
        return {
            "applicable": True,
            "fics_v2": round(fics_v2, 4),
            "n_t2_entities": len(t2_abn),
            "n_contra": contra,
            "n_unsupported": unsupported,
            "n_crit_omit": crit_omit,
            "n_crit_t1": len(crit_t1),
        }

    def evaluate_records(
        self,
        records: list[UnifiedRecord],
        field: str = "auto",
        rare_5pct: set[str] | None = None,
        rare_2pct: set[str] | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Evaluate an entire dataset split and return (aggregate_metrics, per_sample_rows)."""
        per_sample: list[dict[str, Any]] = []
        vc_scores: list[float] = []

        tp_ent: collections.Counter[str] = collections.Counter()
        fp_ent: collections.Counter[str] = collections.Counter()
        fn_ent: collections.Counter[str] = collections.Counter()
        tp_strict = fp_strict = fn_strict = 0

        ref_dist: collections.Counter[str] = collections.Counter()
        pred_dist: collections.Counter[str] = collections.Counter()
        pred_strings: collections.Counter[str] = collections.Counter()

        neg_flip_tot = shared_neg_tot = 0
        lat_err_tot = lat_den_tot = 0
        unc_match_tot = unc_tot = 0
        normal_ref_tot = explicit_normal_ref_tot = normal_ok_tot = 0

        # Auto-load Train-locked rare cutoffs when not explicitly overridden
        if rare_5pct is None:
            if any("is_rare_5pct" in e for e in self.schema["entities"]):
                rare_5pct = {e["id"] for e in self.schema["entities"] if e.get("is_rare_5pct")}
            else:
                rare_5pct = {
                    e["id"] for e in self.schema["entities"]
                    if e.get("frequency_bucket") == "rare" and e["id"] != "normal_exam"
                }
        if rare_2pct is None and any("is_rare_2pct" in e for e in self.schema["entities"]):
            rare_2pct = {e["id"] for e in self.schema["entities"] if e.get("is_rare_2pct")}

        fics_vals: list[float] = []
        fics_contra = fics_unsup = fics_t2 = fics_co = fics_ct1 = 0

        for rec in records:
            target = field
            if target == "auto":
                target = "impressions" if (rec.ref_impressions is not None and rec.gen_impressions is not None) else "findings"
            ref_txt = (rec.ref_impressions if target == "impressions" else rec.ref_findings) or ""
            pred_txt = (rec.gen_impressions if target == "impressions" else rec.gen_findings) or ""

            res = self.score_pair(ref_txt, pred_txt, age=rec.age, sex=rec.sex, view=rec.view)
            vc_scores.append(res["vi_crimson"])
            pred_strings[pred_txt.strip()] += 1

            ref_abn_map = {
                f["entity_id"]: f for f in res["ref_entities"] if f["entity_id"] != "normal_exam" and f["polarity"] in ACTIVE_POLARITIES
            }
            pred_abn_map = {
                f["entity_id"]: f for f in res["pred_entities"] if f["entity_id"] != "normal_exam" and f["polarity"] in ACTIVE_POLARITIES
            }
            has_explicit_normal_ref = any(f["entity_id"] == "normal_exam" for f in res["ref_entities"])

            for eid in ref_abn_map:
                ref_dist[eid] += 1
            for eid in pred_abn_map:
                pred_dist[eid] += 1

            for eid in set(ref_abn_map) | set(pred_abn_map):
                in_r, in_p = eid in ref_abn_map, eid in pred_abn_map
                if in_r and in_p:
                    tp_ent[eid] += 1
                    if not self._is_laterality_mismatch(eid, ref_abn_map[eid]["laterality"], pred_abn_map[eid]["laterality"]):
                        tp_strict += 1
                    else:
                        fp_strict += 1
                        fn_strict += 1
                elif in_p:
                    fp_ent[eid] += 1
                    fp_strict += 1
                else:
                    fn_ent[eid] += 1
                    fn_strict += 1

            neg_flip_tot += len(res["negation_flips"])
            shared_neg_tot += res["shared_neg_den"]
            for eid, rf in ref_abn_map.items():
                if eid in pred_abn_map:
                    pf = pred_abn_map[eid]
                    scope = self.entity_meta[eid].get("laterality_scope", "lateralized")
                    in_ler_den = (scope == "lateralized" and rf["laterality"] != "none") or (
                        scope == "diffuse_or_midline"
                        and rf["laterality"] in ("left", "right")
                        and pf["laterality"] in ("left", "right")
                    )
                    if in_ler_den:
                        lat_den_tot += 1
                        if self._is_laterality_mismatch(eid, rf["laterality"], pf["laterality"]):
                            lat_err_tot += 1

            unc_match_tot += res["unc_match"]
            unc_tot += res["unc_total"]
            if res["is_normal_ref"]:
                normal_ref_tot += 1
                if has_explicit_normal_ref:
                    explicit_normal_ref_tot += 1
                if res["normal_correct"]:
                    normal_ok_tot += 1

            fics = (
                self.score_fics(rec.gen_findings, rec.gen_impressions, age=rec.age, view=rec.view)
                if rec.stage == 3
                else {"applicable": False}
            )
            if fics["applicable"]:
                fics_vals.append(fics["fics_v2"])
                fics_contra += fics["n_contra"]
                fics_unsup += fics["n_unsupported"]
                fics_t2 += fics["n_t2_entities"]
                fics_co += fics["n_crit_omit"]
                fics_ct1 += fics["n_crit_t1"]

            per_sample.append(
                {
                    "sample_idx": rec.sample_idx,
                    "field": target,
                    "vi_crimson": res["vi_crimson"],
                    "matched": res["matched"],
                    "missed": res["missed"],
                    "hallucinated": res["hallucinated"],
                    "negation_flips": res["negation_flips"],
                    "laterality_errors": res["laterality_errors"],
                    "attr_errors": res["attr_errors"],
                    "fics_details": fics,
                    "ref_entities": res["ref_entities"],
                    "pred_entities": res["pred_entities"],
                }
            )

        # Micro/Macro Abnormal Entity F1
        tp_sum, fp_sum, fn_sum = sum(tp_ent.values()), sum(fp_ent.values()), sum(fn_ent.values())
        micro_p = _safe_div(tp_sum, tp_sum + fp_sum)
        micro_r = _safe_div(tp_sum, tp_sum + fn_sum)
        micro_f1 = _safe_div(2 * micro_p * micro_r, micro_p + micro_r)

        strict_p = _safe_div(tp_strict, tp_strict + fp_strict)
        strict_r = _safe_div(tp_strict, tp_strict + fn_strict)
        strict_f1 = _safe_div(2 * strict_p * strict_r, strict_p + strict_r)

        present_ents = sorted(set(ref_dist))
        ent_f1s, ent_recalls = [], []
        t1_tp = t1_fn = t2_tp = t2_fn = 0
        t1_recs, t2_recs, r5_recs, r2_recs = [], [], [], []
        for eid in present_ents:
            tp, fp, fn = tp_ent[eid], fp_ent[eid], fn_ent[eid]
            rec_e = _safe_div(tp, tp + fn)
            prec_e = _safe_div(tp, tp + fp)
            f1_e = _safe_div(2 * prec_e * rec_e, prec_e + rec_e)
            ent_f1s.append(f1_e)
            ent_recalls.append(rec_e)
            tier = self.entity_meta[eid]["severity_tier"]
            if tier == "tier1_urgent":
                t1_tp += tp
                t1_fn += fn
                t1_recs.append(rec_e)
            elif tier == "tier2_actionable":
                t2_tp += tp
                t2_fn += fn
                t2_recs.append(rec_e)
            if (rare_5pct and eid in rare_5pct) or (rare_5pct is None and self.entity_meta[eid].get("frequency_bucket") == "rare"):
                r5_recs.append(rec_e)
            if rare_2pct and eid in rare_2pct:
                r2_recs.append(rec_e)

        n = len(records)
        top_counts = pred_strings.most_common(3)
        top1 = top_counts[0][1] if top_counts else 0
        top3 = sum(c for _, c in top_counts)

        metrics: dict[str, Any] = {
            "num_samples": n,
            "vi_crimson_mean": round(_safe_div(sum(vc_scores), n), 4),
            "vi_crimson_ci95": _bootstrap_ci(vc_scores, n_boot=1000, seed=42),
            "tier1_emergent_recall_micro": round(_safe_div(t1_tp, t1_tp + t1_fn), 4),
            "tier1_emergent_recall_macro": round(_safe_div(sum(t1_recs), len(t1_recs)), 4),
            "tier2_actionable_recall_micro": round(_safe_div(t2_tp, t2_tp + t2_fn), 4),
            "tier2_actionable_recall_macro": round(_safe_div(sum(t2_recs), len(t2_recs)), 4),
            "rare_macro_recall_5pct": round(_safe_div(sum(r5_recs), len(r5_recs)), 4),
            "rare_macro_recall_2pct": round(_safe_div(sum(r2_recs), len(r2_recs)), 4) if r2_recs else None,
            "normal_specificity": round(_safe_div(normal_ok_tot, normal_ref_tot, 1.0), 4),
            "normal_ref_count": normal_ref_tot,
            "explicit_normal_ref_count": explicit_normal_ref_tot,
            "abn_precision_micro": round(micro_p, 4),
            "abn_recall_micro": round(micro_r, 4),
            "abn_f1_micro": round(micro_f1, 4),
            "abn_f1_macro": round(_safe_div(sum(ent_f1s), len(ent_f1s)), 4),
            "abn_f1_strict_lat_micro": round(strict_f1, 4),
            "ner": round(_safe_div(neg_flip_tot, shared_neg_tot), 4),
            "ler": round(_safe_div(lat_err_tot, lat_den_tot), 4),
            "ler_denom": lat_den_tot,
            "uncertainty_alignment": round(_safe_div(unc_match_tot, unc_tot, 1.0), 4),
            "pcr": round(_safe_div(len(set(pred_dist) & set(ref_dist)), len(ref_dist)), 4),
            "unique_count": len(pred_strings),
            "unique_ratio": round(_safe_div(len(pred_strings), n), 4),
            "top1_freq": round(_safe_div(top1, n), 4),
            "top3_freq": round(_safe_div(top3, n), 4),
            "jsd": _js_divergence(ref_dist, pred_dist),
            "gt_unique_entities": len(ref_dist),
            "pred_unique_entities": len(pred_dist),
        }
        if fics_vals:
            metrics.update(
                {
                    "fics_v2": round(_safe_div(sum(fics_vals), len(fics_vals)), 4),
                    "fics_contradiction_rate": round(_safe_div(fics_contra, fics_t2), 4),
                    "fics_unsupported_rate": round(_safe_div(fics_unsup, fics_t2), 4),
                    "fics_critical_omission_rate": round(_safe_div(fics_co, fics_ct1), 4),
                }
            )
        return metrics, per_sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 1 Vi-Clinical-Eval v2.0 (Vi-CRIMSON + FICS v2.0)")
    parser.add_argument("--input", required=True, help="Path to unified_prediction.jsonl")
    parser.add_argument("--output-dir", required=True, help="Directory to write tier1_metrics.json & tier1_per_sample.jsonl")
    parser.add_argument("--field", default="auto", choices=["auto", "findings", "impressions"])
    parser.add_argument("--schema", default=None)
    parser.add_argument("--typo-map", default=None)
    parser.add_argument("--fics-rules", default=None)
    args = parser.parse_args()

    records = [UnifiedRecord.from_dict(d) for d in read_jsonl(args.input)]
    extractor = Tier1Extractor(schema_path=args.schema, typo_map_path=args.typo_map, fics_rules_path=args.fics_rules)
    metrics, per_sample = extractor.evaluate_records(records, field=args.field)

    out_dir = Path(args.output_dir)
    save_json(metrics, out_dir / "tier1_metrics.json")
    write_jsonl(per_sample, out_dir / "tier1_per_sample.jsonl")
    print(
        f"[tier1] n={metrics['num_samples']} | Vi-CRIMSON={metrics['vi_crimson_mean']:.4f} "
        f"CI95={metrics['vi_crimson_ci95']} | T1_Rec={metrics['tier1_emergent_recall_micro']:.4f} "
        f"| AbnF1={metrics['abn_f1_micro']:.4f} | NER={metrics['ner']:.4f} | LER={metrics['ler']:.4f} "
        f"| PCR={metrics['pcr']:.4f} | JSD={metrics['jsd']:.4f}"
    )


if __name__ == "__main__":
    main()
