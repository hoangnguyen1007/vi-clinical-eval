---
name: vi-crimson-eval
description: >-
  Domain playbook for Vi-Clinical-Eval v2.0 Tier 1 normalization, 26-entity ViX-Ray
  ontology (VinDr-CXR/CheXpert/RadLex), 4-tier Vi-CRIMSON severity weighting, FICS v2.0
  clinical entailment graph, and Vi-RadJudge adversarial validation gate. Use whenever
  editing config/*.json, vn_rad_normalizer.py, tier1_extractor.py, vocab_profiler.py,
  or viradjudge_builder.py.
---

# `vi-crimson-eval` — Tier 1 Normalization, Ontology & `Vi-CRIMSON` Playbook

## 1. Vietnamese Radiology Text Integrity (6 Real ViX-Ray Val Traps)

Every normalization change in `src/vi_clinical_eval/vn_rad_normalizer.py` and `config/vixray_typo_map.json` **must** preserve all 6 fixes verified on Val:

1. **Open-syllable-only tone unification:** Apply `oá→óa`, `oà→òa`, `uỳ→ùy`, etc. **ONLY** with negative lookahead `(?![a-zà-ỹ])` so closed syllables (`hoành`, `hoàng`, `toàn`, `xoắn`) are NEVER corrupted into `hòanh`/`hòang`.
2. **Glued words & hospital typos:** Repair `hoànhhai → hoành hai`, `thưỡng → thương`, `đmc → động mạch chủ`, `vồng+ → vồng +`, while **keeping fractions like `1/3` intact** (do NOT blindly insert spaces around `/` inside `\d/\d`!).
3. **Orphan bullet stitching (`orphan_bullet_stitcher`):** Merge continuation lines like `- VI.`, `- VII và cung sau xương sườn IV.`, `- V phải.`, `- 8.`, `- 9 bên phải.` back onto the parent bullet so `laterality` stays attached to `acute_fracture`.
4. **Shared-subject `+` / `/` expansion:** Expand `quai động mạch chủ vồng + vôi hóa` → `quai động mạch chủ vồng ; quai động mạch chủ vôi hóa` (prevents `vôi hóa` from mapping to `fibrosis_tb_sequelae`), and `tràn dịch + dày dính màng phổi phải` → both pleural findings with `right` laterality.
5. **Entity-anchored span segmentation:** Longest-match non-overlapping entity spans first; attach `laterality` & `polarity` inside the inter-entity local window (handles unpunctuated run-ons like `đám mờ... phổi phải dày tổ chức kẽ... hai phổi`).
6. **Pseudo-negation whitelist:** Mask `không đều`, `không đồng nhất`, `không rõ ranh giới`, `không sắc nét` BEFORE checking negation cues. `"đều"` only triggers `negative` in anatomical normal templates (`vòm hoành.*đều`, `sáng đều`, `thông khí đều`).

## 2. 26-Entity Ontology & Context-Aware `Vi-CRIMSON`

- **Source of truth:** `config/vixray_clinical_schema.json` (mapped to `VinDr-CXR`, `CheXpert`, `RadLex`).
- **4 Severity Tiers:**
  - `tier1_urgent` (`1.00`): `pneumothorax`, `atelectasis`, `subcutaneous_emphysema`, `malpositioned_device`, `consolidation_pneumonia`, `pleural_effusion`, `acute_fracture`, `mediastinal_widening`.
  - `tier2_actionable` (`0.50`): `pulmonary_nodule_mass` *(MUST stay separate from consolidation!)*, `cardiomegaly`, `pulmonary_artery_enlargement`, `interstitial_lesion`, `emphysema`, `bronchial_thickening_ectasia`, `cpa_blunting`, `fibrosis_tb_sequelae`, `linear_band_opacity`, `diaphragm_elevation`.
  - `tier3_non_actionable` (`0.25`): `aortic_calcification`, `aortic_unfolding`, `pleural_thickening`, `spine_degeneration`, `scoliosis_thoracic_asymmetry`, `healed_fracture`, `normal_hardware`.
  - `tier4_normal` (`0.00`): `normal_exam` *(excluded from abnormal F1; scored separately as Normal Specificity)*.
- **Context Rules:** `aortic_calcification` & `aortic_unfolding` → `0.25` (age ≥ 60 / unknown) vs `0.50` (age < 50); `cardiomegaly` → `0.50` vs `0.25` when `supine_pose` (`tư thế nằm`, `chụp nằm`, `(AP)`).
- **Penalties:** `attribute_error_alpha = 0.5`, `negation_flip_beta = 1.5`. Range: `(-1, 1]`. Normal-only case: `+1.0` if no hallucinations, `-min(1.0, sum(w_halluc))` otherwise.
- **Epidemiology Guard:** On ViX-Ray, `normal_exam` is only `0.55%` of Val impressions (`3/540`), whereas `interstitial_lesion` is `65.4%` (`353/540`) and `aortic_calcification` is `>20%`. **Never classify `aortic_calcification` as rare!** Recompute Head (`>10%`) / Medium (`2–10%`) / Rare (`<5%`, `<2%`) from full Train (4,320) via `vocab_profiler.py`.

## 3. `FICS v2.0` & `Vi-RadJudge` Gate 1

- **Entailment Graph (`config/fics_entailment_rules.json`):** `E01`–`E12` prevent penalizing valid clinical synthesis (e.g., `mờ kính + rốn phổi tăng đậm ⇒ interstitial_lesion`, `tù góc sườn hoành ⇒ pleural_effusion`).
- **3 Error Dimensions:** `Contradiction Rate`, `Unsupported Impression Rate`, and **`Critical Synthesis Omission Rate`** (Tier 1/2 findings present in Turn 1 omitted in Turn 2).
- **Mandatory Gate 1 PASS (`viradjudge_builder.py score-tier1`):**
  - `overall_accuracy >= 0.90`
  - `min_category_accuracy >= 0.84`
  - `severity_monotonicity == 1.00` (20/20 / 10/10 pairs)
  - `paraphrase_invariance >= 0.95`
- **Quick Polish Backlog (for `feat/quoc-tier1`):** Preserve `\d/\d` fractions (no spaces around `/`) and add exact synonyms `mờ không đồng nhất`, `mờ không rõ ranh giới`, `mờ không sắc nét` to lift `Vi-RadJudge` from `95.63%` → `100%`.
