# Task Handoff: `nguoi1_task1` — Clinical Core, Ontology, Tier 1 Engine & Related Work Branch 1

- **Owner / Branch:** `Người 1` · `main` (linear history per team decision)
- **Date / Status:** `2026-12-26` · `DONE_QWEN35_VAL (awaiting InternVL2.5 paths + SyncGate for Test)`

## 1. Scope Boundaries
- **Completed (Done):**
  - Profiled full non-image text columns of **ViX-Ray Train (`4,320`, 28 shards) + Val (`540`, 4 shards)** = `4,860` reports from `MilitaryHospital175/VNMedical_bv175` (ZERO Test Leakage).
  - Locked empirical Train-4,320 prevalence (`train_doc_count`, `train_prevalence_pct`, `frequency_bucket`, `is_rare_5pct`, `is_rare_2pct`) into [vixray_clinical_schema.json](../../config/vixray_clinical_schema.json) (`v2.0.0-rc1`) — keeping all **26 locked `entity_id`s** backward-compatible.
  - Hardened [vixray_typo_map.json](../../config/vixray_typo_map.json), [fics_entailment_rules.json](../../config/fics_entailment_rules.json) (`E01`–`E13`), [vn_rad_normalizer.py](../../src/vi_clinical_eval/vn_rad_normalizer.py), [loader.py](../../src/vi_clinical_eval/loader.py), [vocab_profiler.py](../../src/vi_clinical_eval/vocab_profiler.py), and [tier1_extractor.py](../../src/vi_clinical_eval/tier1_extractor.py).
  - Fixed **4 critical measurement issues** discovered empirically:
    1. `\d/\d` fraction preservation (`1/3` no longer broken to `1 / 3`) + HTML `&gt;` decoding.
    2. Principled `laterality_scope` (`diffuse_or_midline` vs `lateralized`) removing artificial `LER = 0.8750` inflation on diffuse `interstitial_lesion` → honest **`LER = 0.0000` (`ler_denom = 3`)** on S2 Val.
    3. View-aware `supine_pose` activation (`view="AP"` covers **17.01% Train / 17.41% Val**).
    4. Auto-loaded Train-locked `rare_5pct` & `rare_2pct` cutoffs (`rare_macro_recall_2pct` no longer `null`).
  - Added pure-stdlib batch CPU runner [tier1_batch.py](../../src/vi_clinical_eval/tier1_batch.py) + HPC 1-command script [run_tier1_all_cpu.sh](../../jobs/clinical_eval/run_tier1_all_cpu.sh) (LF line endings, built-in Zero Test Leakage guard).
  - Achieved **`Vi-RadJudge = 160/160 (100.00%)`** with `viradjudge_builder.py` untouched, **`0` unmatched docs** on Val Impressions & Findings (`540/540`), and **`GT_FICS = 0.9446` (Train) / `0.9453` (Val)**.
  - Produced [nguoi1_train_val_profile.md](../reports/nguoi1_train_val_profile.md), [nguoi1_clinical_cases_val.md](../reports/nguoi1_clinical_cases_val.md), [related_work_branch1.md](../related_work/related_work_branch1.md), and DOI-verified [references_branch1.bib](../related_work/references_branch1.bib) (`8/8` valid, `0` errors, `0` warnings).
  - Ran full Tier 1 CPU batch on UIT HPC (`GIT_SHA=a52cc9d`, `val_metadata_540.jsonl` active) for all 4 **`Qwen3.5-4B` Val runs** (`S1_fnd`, `S2_imp`, `S3_fnd`, `S3_imp` — `S2_imp` matched local bit-for-bit `0.4542`).
  - Simplified HPC directory/logging spec in [HPC_OUTPUT_AND_LOGGING_SPEC.md](../specs/HPC_OUTPUT_AND_LOGGING_SPEC.md) (4 base zones only, flexible on-demand subfolders, `logs/%x_%j.{out,err}`).
- **Explicitly NOT Done (Blocked on Missing Paths / Sync Gate):**
  - **`InternVL2.5-1B` Val `predictions.jsonl`** returned `[MISSING]` at default workspace paths on HPC — pass `INTERNVL_S{1,2,3}_PATH` once located.
  - **`best_test` (`540`) evaluation** intentionally locked until Sync Gate (40-case human audit × 3 members + Người 2 Judge Gate 1) tags **`v2.0-frozen`**.
  - Track 2 (`Vi-RadRM` distillation & PyPI packaging) deferred until after `v2.0-frozen` / `Vi-ReXVal`.

## 2. Locked Invariants Checked
- [x] Zero Test Leakage respected (`test-*.parquet` & `best_test` NEVER touched).
- [x] Pure-stdlib CPU core preserved (`huggingface_hub`/`pyarrow` lazy-imported only in `vocab_profiler.py --from-hf-parquet`).
- [x] `viradjudge_builder.py` untouched (no circular tuning).
- [x] No hospital raw data, images, weights, or per-sample `.jsonl` committed to Git (cached strictly in off-Git scratch dir).
- [x] `LF` line endings enforced on `*.sh`, `*.py`, `*.json`, `*.md`.

## 3. Modified & Created Files
| File | Change Summary | Contract / Schema Impact |
| :--- | :--- | :--- |
| `config/vixray_typo_map.json` | `v2.0.0-rc1`, `\d/\d` fix, `&gt;`, `td`, `2 bên/phổi`, Train/Val typos | Backward-compatible |
| `config/vixray_clinical_schema.json` | `v2.0.0-rc1`, `laterality_scope`, Train-4,320 prevalence, verified synonyms | Exact 26 `entity_id`s preserved; additive metadata fields |
| `config/fics_entailment_rules.json` | `v2.0.0-rc1`, expanded `E01–E08` + new `E13` | Backward-compatible |
| `src/vi_clinical_eval/vn_rad_normalizer.py` | Rib orphan bullet stitch, hydropneumothorax & subq emphysema continuation | Backward-compatible |
| `src/vi_clinical_eval/loader.py` | Support capitalized `Ages`, float age strings, and fixed `view=None` fallback so `metadata` `AP` merges properly (`94/540` Val AP!) | Backward-compatible |
| `src/vi_clinical_eval/tier1_extractor.py` | `view` param, `cpa_blunting` guard, `_is_laterality_mismatch`, Train-locked rare sets, `ler_denom`, `explicit_normal_ref_count`, `ref_entities`/`pred_entities` in per-sample | Additive fields aligned with `DATA_CONTRACTS.md` |
| `src/vi_clinical_eval/vocab_profiler.py` | Clause-level unmatched, F/I/Union, GT FICS audit, `--from-text-jsonl`, `--from-hf-parquet` | Backward-compatible |
| `src/vi_clinical_eval/tier1_batch.py` | New multi-model batch CPU runner + automatic `S2 vs S3` & `S1 vs S3` deltas | New CLI |
| `jobs/clinical_eval/run_tier1_all_cpu.sh` | New 1-command HPC CPU batch script with Zero Test Leakage guard | New script |
| `tests/test_normalizer_and_tier1.py` | Expanded with 8 new targeted tests + strict `1.0` `Vi-RadJudge` assertions | Tests expanded |
| `docs/reports/nguoi1_train_val_profile.md` | Full Train 4,320 / Val 540 empirical profile & `rc1` bias-fix table | New doc |
| `docs/reports/nguoi1_clinical_cases_val.md` | 8 verified Val clinical failure & FICS showcase cases | New doc |
| `docs/related_work/related_work_branch1.md` | 7 paper summaries, ontology table, 3 slide/paper arguments | New doc |
| `docs/related_work/references_branch1.bib` | 8 DOI-verified BibTeX entries (`0` errors, `0` warnings) | New bib |
| `docs/related_work/RELATED_WORK_TRACKER.md` | Marked all 7 Branch-1 papers `[x]` with links | Updated |

## 4. Off-Git Local Artifacts (Scratch Only — Do NOT Commit)
- `vixray_train_text_4320.jsonl`, `vixray_val_text_540.jsonl`, `val_metadata_540.jsonl` (cached text-only metadata from Hugging Face Parquet, verified `540/540` aligned with `S2 best_val`).
- `profile_train_{imp,fnd}_final.json`, `profile_val_{imp,fnd}_final.json`, `s2_val_v2rc1_fixed/`.

## 5. Directly Observed Verification Telemetry
- `Vi-RadJudge` (160 cases): `PASS=True | overall=1.0000 | min_cat=1.0000 | mono=1.0000 | para=1.0000`
- `vocab_profiler` (Train 4,320 Imp): `unmatched_docs=36 | explicit_normal=12 | zero_abn=48 | GT_FICS=0.9446 (contra=16, unsup=87, omit=478)`
- `vocab_profiler` (Val 540 Imp): `unmatched_docs=0 | explicit_normal=4 | zero_abn=4 | GT_FICS=0.9453 (contra=1, unsup=11, omit=65)`
- `Qwen3.5-4B` **HPC Val 4-run summary** (`n=540`, `val_metadata_540.jsonl` active, `GIT_SHA=a52cc9d`):
  - `qwen35_s1_fnd`: `Vi-CRIMSON=0.5020 [0.4536, 0.5493] | T1_Rec=0.2308 | Rare5=0.1988 | Rare2=0.1729 | AbnF1=0.7459 (macro=0.3234) | NER=0.1089 | LER=0.2791 (den=43) | PCR=0.8000 | JSD=0.0157`
  - `qwen35_s3_fnd`: `Vi-CRIMSON=0.4193 [0.3670, 0.4682] | T1_Rec=0.1538 | Rare5=0.0875 | Rare2=0.0604 | AbnF1=0.7176 (macro=0.2097) | NER=0.1327 | LER=0.2414 (den=29) | PCR=0.7200 | JSD=0.0340 | FICS=0.9640`
  - `qwen35_s2_imp`: `Vi-CRIMSON=0.4542 [0.4059, 0.4980] | T1_Rec=0.0000 | Rare5=0.0136 | Rare2=0.0170 | AbnF1=0.6454 (macro=0.1057) | NER=0.0000 | LER=0.0000 (den=3) | PCR=0.2000 | JSD=0.1101`
  - `qwen35_s3_imp`: `Vi-CRIMSON=0.4794 [0.4304, 0.5228] | T1_Rec=0.1667 | Rare5=0.0827 | Rare2=0.0528 | AbnF1=0.7083 (macro=0.2077) | NER=0.0000 | LER=0.2500 (den=24) | PCR=0.6400 | JSD=0.0435 | FICS=0.9640`
- `validate_citations.py --check-dois`: `8/8 valid | 0 errors | 0 warnings | 0 duplicates`
- *(Full `py_compile`, `unittest`, `git diff --check` outputs verified right before push.)*

## 6. Actionable Next Steps
1. **User / HPC (CPU only, `< 30s`):** On UIT HPC run `git pull origin main`, `bash jobs/clinical_eval/init_hpc_dirs.sh --export-val-meta`, then `bash jobs/clinical_eval/run_tier1_all_cpu.sh val` to evaluate all 6 Val models (`Qwen3.5-4B` & `InternVL2.5-1B` S1/S2/S3). Outputs & logs follow [HPC_OUTPUT_AND_LOGGING_SPEC.md](../specs/HPC_OUTPUT_AND_LOGGING_SPEC.md) under `/datastore/khanhnd/vixray/results_clinical_eval/`.
2. **Người 2 (GPU Slots 1–2):** Proceed with `Mistral-Small-24B-AWQ` + `MedGemma-27B 4-bit` smoke & Gate 1 on `val_viradjudge_160.jsonl` and `val_human_audit_60.csv`.
3. **Người 3 (GPU Slot 3):** Run `viradjudge_builder.py build` + 3 Diagnostic Probes on Val; collect 3×40-case human audits (`shared_30`) to compute `α`, `blocked τ_b`, and tag **`v2.0-frozen`** before running `run_tier1_all_cpu.sh test <meta> --allow-frozen-test`.
