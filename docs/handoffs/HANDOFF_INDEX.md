# Master Handoff Index (`HANDOFF_INDEX.md`)

Central registry of completed milestones, active tasks, dependencies, and off-Git HPC artifacts for **`vi-clinical-eval` (`Vi-Clinical-Eval v2.0` → `Vi-RadEval`)**.

## 1. Task & Milestone Status

| Task ID | Track / Owner | Branch | Status | Depends On | Key Deliverable / Handoff Doc | Verified Telemetry |
| :--- | :--- | :--- | :-: | :--- | :--- | :--- |
| **`M0-Bootstrap`** | Setup (All) | `main` | **DONE** | — | Commits `5d0c932` / `173fe43` (33 files) + `AGENTS.md` + 19 skills | `14/14 py_compile`, `13/13 unittest`, Val S2 draft: `Vi-RadJudge=95.63%` PASS |
| **`T1-Nguoi1`** | Core Tier 1 (Người 1) | `main` | **DONE (`Qwen3.5` Val)** | `M0-Bootstrap` | [nguoi1_task1_handoff.md](nguoi1_task1_handoff.md), [nguoi1_train_val_profile.md](../reports/nguoi1_train_val_profile.md), [nguoi1_clinical_cases_val.md](../reports/nguoi1_clinical_cases_val.md), [related_work_branch1.md](../related_work/related_work_branch1.md), [references_branch1.bib](../related_work/references_branch1.bib) | `Vi-RadJudge=100%`, HPC Val (`a52cc9d`): `S1_fnd=0.5020` (`T1_Rec=23.1%`, `PCR=0.80`), `S3_fnd=0.4193`, `S2_imp=0.4542` (`T1_Rec=0%`, `PCR=0.20`), `S3_imp=0.4794` (`FICS=0.964`, `LER=25%`) *(awaiting InternVL paths + SyncGate)* |
| **`T2-Nguoi2`** | Tier 2 Judge (Người 2) | `main` | `PENDING` | `M0-Bootstrap`, `val_viradjudge_160.jsonl` | Smoke & run **Slot 1 (`Mistral-Small-24B-AWQ`)** + **Slot 2 (`MedGemma-27B 4-bit`)** on `Vi-RadJudge` + `audit_60` | Target: JSON valid `>= 98%`, Gate 1 PASS `>= 90%` |
| **`T3-Nguoi3`** | Probes & Stats (Người 3) | `main` | `PENDING` | `M0-Bootstrap` | Build `val_viradjudge_160.jsonl` + `val_human_audit_60.csv`; run **Slot 3** 3 Probes on Val (`Δ_vis`, `S1→S3-Turn2`, `Oracle`) | Target: 3 probe JSONs + `meta_eval_stats.json` |
| **`SyncGate-48h`** | Freeze (All 3) | `main` | `PENDING` | `T1`, `T2`, `T3` | 40 ca/person human audit (30 shared → `α`, `blocked τ_b`); tag **`v2.0-frozen`** | Unlocks `split="test"` (`540`) |
| **`TestRun-Frozen`** | Final Eval (All 3) | `main` | `PENDING` | `SyncGate-48h` | Tier 1 (6 stages), 2 Judges + `Qwen3.5-27B` control (`Δ_self`), 3 Probes on Test; 4 × 300-DPI figs + slides | `results_clinical_eval/summary_all_models.csv` |
| **`Track2-ViReXVal`** | Hoang Lead | `feat/hoang-tier2` | `PLANNED` | `TestRun-Frozen` | 100–150 cases × 2–3 BV175 radiologists + `Translate-to-EN` (`MedGemma-CRIMSON-4B`/`GREEN`/`RaTEScore`) | Gold `blocked τ_b` |
| **`Track2-ViRadRM`** | Quoc Lead | `feat/quoc-tier1` | `PLANNED` | `Track2-ViReXVal` | Distilled `ViHealthBERT` / `MedGemma-4B-LoRA` reward model + PyPI `vi-clinical-eval` | `<5s/540` anti-typo RM |
| **`Track2-ViRadR1`** | Thanh Lead | `feat/thanh-probes` | `PLANNED` | `Track2-ViRadRM` | Severity-GRPO / Clinical-DPO initialized from **`S3 epoch 5` (`val_loss=0.1641`)** | Breaks Mode Collapse |

## 2. Canonical Off-Git HPC Artifact Registry (Read-Only Baselines)

| Artifact | Canonical HPC Path | Key Provenance |
| :--- | :--- | :--- |
| **`Qwen3.5-4B S1` (`Findings`)** | `/datastore/khanhnd/vixray/workspaces/QuocNguyen/` | Job `395872`, best ep `5/8`, `val_loss=0.1823`, Test `RL=82.82 / BLEU=75.19` |
| **`Qwen3.5-4B S2` (`Impressions`)** | `/datastore/khanhnd/vixray/workspaces/HoangNguyen/` | Job `402977`, best ep `4/7`, `val_loss=0.4695`, Test `RL=67.96 / BLEU=56.32` |
| **`Qwen3.5-4B S3` (`Multi-turn`)** | `/datastore/khanhnd/vixray/workspaces/ThanhNguyen/` | Job `407262`, best ep `5/8`, `val_loss=0.1641`, Test Imp `RL=72.34 / BLEU=60.49` |
| **Shared Python Env** | `/datastore/khanhnd/miniconda3/envs/qwen35_env` | Dedicated Qwen3.5/Judge env (NEVER use `ribmapx` env or touch `vixray_env`) |
| **Eval Repo Root (HPC)** | `/datastore/khanhnd/vixray/vi_clinical_eval` | Clone of this Git repository (code/docs/configs ONLY) |
| **Unified Output & Log Root** | `/datastore/khanhnd/vixray/results_clinical_eval` | Off-Git `{logs,metadata,val,test}/` (flexible subfolders on demand) per [HPC_OUTPUT_AND_LOGGING_SPEC.md](../specs/HPC_OUTPUT_AND_LOGGING_SPEC.md) |

> **Remember:** Add a new row whenever a task writes a `docs/handoffs/*_handoff.md` file or registers new HPC/HF artifacts (record SHA-256 checksums, never commit raw weights or hospital data).
