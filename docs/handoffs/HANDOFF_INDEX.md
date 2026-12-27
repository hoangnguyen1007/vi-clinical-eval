# Master Handoff Index (`HANDOFF_INDEX.md`)

Central registry of completed milestones, active tasks, dependencies, and off-Git HPC artifacts for **`vi-clinical-eval` (`Vi-Clinical-Eval v2.0` → `Vi-RadEval`)**.

## 1. Task & Milestone Status

| Task ID | Track / Owner | Branch | Status | Depends On | Key Deliverable / Handoff Doc | Verified Telemetry |
| :--- | :--- | :--- | :-: | :--- | :--- | :--- |
| **`M0-Bootstrap`** | Setup (All) | `main` | **DONE** | — | Commits `5d0c932` / `173fe43` (33 files) + `AGENTS.md` + 19 skills | `14/14 py_compile`, `13/13 unittest`, Val S2 draft: `Vi-RadJudge=95.63%` PASS |
| **`T1-Nguoi1`** | Core Tier 1 (Người 1) | `main` | **DONE (`Qwen3.5` Val)** | `M0-Bootstrap` | [nguoi1_task1_handoff.md](nguoi1_task1_handoff.md), [nguoi1_train_val_profile.md](../reports/nguoi1_train_val_profile.md), [nguoi1_clinical_cases_val.md](../reports/nguoi1_clinical_cases_val.md), [related_work_branch1.md](../related_work/related_work_branch1.md), [references_branch1.bib](../related_work/references_branch1.bib) | `Vi-RadJudge=100%`, HPC Val (`a52cc9d`): `S1_fnd=0.5020` (`T1_Rec=23.1%`, `PCR=0.80`), `S3_fnd=0.4193`, `S2_imp=0.4542` (`T1_Rec=0%`, `PCR=0.20`), `S3_imp=0.4794` (`FICS=0.964`, `LER=25%`) *(awaiting InternVL paths + SyncGate)* |
| **`T2-Nguoi2`** | Tier 2 Judge (Người 2) | `main` | `PENDING` | `M0-Bootstrap`, `val_viradjudge_160.jsonl` | Smoke & run **Slot 1 (`Mistral-Small-24B-AWQ`)** + **Slot 2 (`MedGemma-27B 4-bit`)** on `Vi-RadJudge` + `audit_60` | Target: JSON valid `>= 98%`, Gate 1 PASS `>= 90%` |
| **`T3-Nguoi3`** | Probes & Stats (Người 3) | `main` | `PENDING` | `M0-Bootstrap` | Build `val_viradjudge_160.jsonl` + `val_human_audit_60.csv`; run **Slot 3** 3 Probes on Val (`Δ_vis`, `S1→S3-Turn2`, `Oracle`) | Target: 3 probe JSONs + `meta_eval_stats.json` *(⚠️ verify S3 checkpoint & Slurm spacing rule first — see §3)* |
| **`SyncGate-48h`** | Freeze (All 3) | `main` | `PENDING` | `T1`, `T2`, `T3` | 40 ca/person human audit (30 shared → `α`, `blocked τ_b`); tag **`v2.0-frozen`** | Unlocks `split="test"` (`540`) |
| **`TestRun-Frozen`** | Final Eval (All 3) | `main` | `PENDING` | `SyncGate-48h` | Tier 1 (6 stages), 2 Judges + `Qwen3.5-27B` control (`Δ_self`), 3 Probes on Test; 4 × 300-DPI figs + slides | `results_clinical_eval/summary_all_models.csv` |
| **`Track2-ViReXVal`** | Hoang Lead | `feat/hoang-tier2` | `PLANNED` | `TestRun-Frozen` | 100–150 cases × 2–3 BV175 radiologists + `Translate-to-EN` (`MedGemma-CRIMSON-4B`/`GREEN`/`RaTEScore`) | Gold `blocked τ_b` |
| **`Track2-ViRadRM`** | Quoc Lead | `feat/quoc-tier1` | `PLANNED` | `Track2-ViReXVal` | Distilled `ViHealthBERT` / `MedGemma-4B-LoRA` reward model + PyPI `vi-clinical-eval` | `<5s/540` anti-typo RM |
| **`Track2-ViRadR1`** | Thanh Lead | `feat/thanh-probes` | `PLANNED` | `Track2-ViRadRM` | Severity-GRPO / Clinical-DPO initialized from **`S3 epoch 5` (`val_loss=0.1641`)** | Breaks Mode Collapse |
| **`Plan-Codex-2`** | V3 study design and paired Val analysis | `main` | `READY_FOR_REVIEW` | `T1-Nguoi1` | [V3](../planning/VI_CLINICAL_EVAL_PLAN_V3.md) · [Evidence](../reports/codex_doi_chieu_v3.md) · [Handoff](codex_task2_handoff.md) | 540 paired cases. Weighting resolved 28 ties in rc1. T2 handoff reports 522152 below thresholds. 522160 and T3 live status unverified. No Test access. |

## 2. Canonical Off-Git HPC Artifact Registry (Read-Only Baselines)

| Artifact | Canonical HPC Path | Key Provenance |
| :--- | :--- | :--- |
| **`Qwen3.5-4B S1` (`Findings`)** | `/datastore/khanhnd/vixray/workspaces/QuocNguyen/` | Job `395872`, best ep `5/8`, `val_loss=0.1823`, Test `RL=82.82 / BLEU=75.19` *(⚠️ ran w/ `--no_resume_checkpoint`, see §3)* |
| **`Qwen3.5-4B S2` (`Impressions`)** | `/datastore/khanhnd/vixray/workspaces/HoangNguyen/` | Job `402977`, best ep `4/7`, `val_loss=0.4695`, Test `RL=67.96 / BLEU=56.32` *(⚠️ ran w/ `--no_resume_checkpoint`, see §3)* |
| **`Qwen3.5-4B S3` (`Multi-turn`)** | `/datastore/khanhnd/vixray/workspaces/ThanhNguyen/` | Job `407262`, best ep `5/8`, `val_loss=0.1641`, Test Imp `RL=72.34 / BLEU=60.49` *(⚠️ ran w/ `--no_resume_checkpoint`, see §3)* |
| **`InternVL2.5-1B` (`paper_clean` Val)** | Local: 2/3 files *(HPC TBD)* | Local only has `findings/paper_clean/best_val/predictions.jsonl` & `impressions/paper_clean/best_val/predictions.jsonl`; missing `multi/paper_clean/best_val/predictions.jsonl` *(see §3)* |
| **Shared Python Env** | `/datastore/khanhnd/miniconda3/envs/qwen35_env` | Dedicated Qwen3.5/Judge env (NEVER use `ribmapx` env or touch `vixray_env`) |
| **Eval Repo Root (HPC)** | `/datastore/khanhnd/vixray/vi_clinical_eval` | Clone of this Git repository (code/docs/configs ONLY) |
| **Unified Output & Log Root** | `/datastore/khanhnd/vixray/results_clinical_eval` | Off-Git `{logs,metadata,val,test}/` (flexible subfolders on demand) per [HPC_OUTPUT_AND_LOGGING_SPEC.md](../specs/HPC_OUTPUT_AND_LOGGING_SPEC.md) |
| **V3 planning and Val feasibility** | [Plan PDF](../planning/VI_CLINICAL_EVAL_PLAN_V3.pdf) · [Paired analysis](../reports/codex_doi_chieu_v3.md) | [Checksums of the two local Val rc1 inputs](codex_task2_handoff.md). No new HPC output or freeze tag. |

> **Remember:** Add a new row whenever a task writes a `docs/handoffs/*_handoff.md` file or registers new HPC/HF artifacts (record SHA-256 checksums, never commit raw weights or hospital data).

## 3. Operational Warnings & Pending HPC Verification (from `vixray`)

> Three factual findings from the legacy `vixray` repository flagged here without altering existing docs/architecture:

1. **⚠️ Checkpoint Warning for `run_diagnostic_probes.sh` (Slot 3):**
   All three `Qwen3.5-4B` training jobs (`395872`, `402977`, `407262`) ran with `--no_resume_checkpoint` and saved temporary `checkpoint-best` inside `$NODE_TMP` (auto-deleted on `EXIT`). **Before submitting Slot 3**, inspect `/datastore` to verify which LoRA weights still exist. If `S3` weights are no longer present, run Probes only on models that still have saved checkpoints, or retrain the LoRA adapter.
2. **⚠️ `InternVL2.5-1B` (`paper_clean`) Val Predictions (2/3 Local Files):**
   On the local machine, only 2 of 3 Val files exist:
   - Present: `findings/paper_clean/best_val/predictions.jsonl` and `impressions/paper_clean/best_val/predictions.jsonl`.
   - Missing: `multi/paper_clean/best_val/predictions.jsonl` (only `multi/paper_clean/best_test` and `multi/paper/best_val` are present locally).
   Check on HPC whether `multi/paper_clean/best_val/predictions.jsonl` exists before running full Tier 1 Val evaluation for `InternVL2.5-1B`.
3. **⚠️ Slurm Submit Spacing Rule Conflict (`UNVERIFIED`):**
   This repo currently states `NO 1-hour sbatch spacing rule`, whereas the original `docs/hpc_guide.txt` in `vixray` states `"giãn cách giữa 2 lần submit là 1h"`. **Verify actual cluster policy/behavior on HPC** before submitting 3 GPU jobs back-to-back.
