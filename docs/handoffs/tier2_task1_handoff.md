# Task Handoff: `tier2_task1` — Tier 2 Cross-Family Clinical Judge Panel, Related Work Branch 2 & Master Summary Aggregator

- **Owner / Branch:** `Người 2 (Tier 2 Judge)` · `feat/tier2-llm-judge` (PR #2 merged at `ea43e85`; follow-up PR pending for `5edbc8e` + aggregator)
- **Date / Commit:** `2026-12-26` · `5edbc8e` *(working draft — awaiting `Job 522160` & `MedGemma-27B` Gate 1)*
- **Status:** `IN_PROGRESS (Mistral v2 = 93.13%, v3 Job 522160 queued; MedGemma-27B pending HF login)`

## 1. Scope Boundaries
- **Completed (Done):**
  - Hardened [tier2_judge.py](../../src/vi_clinical_eval/tier2_judge.py) (pure-stdlib top-level; lazy `torch`/`transformers` import): `_detect_supine_pose()`, `<think>`-safe `extract_json_object()` with `raw_decode` fallback, `--load-in-4bit` (NF4 `BitsAndBytesConfig`), pre-quantized `config.json` detection, `fix_mistral_regex=True` + `dtype` fallback, scalar `pad_token_id`, `--resume` with per-row `flush()`, VRAM/JSON telemetry, P/R clamped `<= 1.0`, and `score_tier2_on_radjudge()` Gate 1 evaluator.
  - Aligned [tier2_judge_prompt.txt](../../config/tier2_judge_prompt.txt) with `v2.0.0-rc1` (25 abnormal entities, `age < 50`, `{supine_pose_json}`, laterality scope, semantic polarity reversal `nhọn ↔ tù`, ETT mainstem malposition = `tier1_urgent`, array consistency `abnormal_pred_facts ↔ false_findings`, Vietnamese synonyms/entailments).
  - Updated all 3 Slurm scripts (`run_judge_mistral24b.sh`, `run_judge_medgemma27b.sh`, `run_judge_qwen27b_control.sh`): switched Mistral default to **`unsloth/Mistral-Small-24B-Instruct-2501-bnb-4bit`** (runs natively on `bitsandbytes 0.50.2`, no `gptqmodel` install needed), fixed `SLURM_CPUS_PER_TASK`, added `LIMIT`/`RESUME`/`PROMPT_PATH`, auto-ran Gate 1 on `TARGET=radjudge`, and preserved `HF_TOKEN_PATH` before overriding `HF_HOME`.
  - Verified Slurm cluster behavior empirically: **no technical 1-hour submit block** (`522133` → `522134` ran 10 min apart); hard concurrency cap is **`AssocGrpJobsLimit` = 3 running GPU jobs** on `khanhnd`.
  - Completed **Related Work Branch 2**: [related_work_branch2.md](../related_work/related_work_branch2.md) + [references_branch2.bib](../related_work/references_branch2.bib) (`7/7` entries, `6/6` DOIs live `OK` via CrossRef/`doi.org`, PMLR URL for `huang2024fineradscore`) and marked all 7 entries `[x]` in [RELATED_WORK_TRACKER.md](../related_work/RELATED_WORK_TRACKER.md).
  - Added pure-stdlib master aggregator [summary_aggregator.py](../../src/vi_clinical_eval/summary_aggregator.py) (`summary_all_models.csv` + Markdown table, Zero Test Leakage guard) and dedicated unit tests ([test_tier2_judge.py](../../tests/test_tier2_judge.py), [test_summary_aggregator.py](../../tests/test_summary_aggregator.py)).
  - Recorded 3 legacy `vixray` operational warnings in [HANDOFF_INDEX.md](HANDOFF_INDEX.md) §3 (`--no_resume_checkpoint`, `InternVL2.5-1B` 2/3 Val local, Slurm spacing conflict).
- **Explicitly NOT Done (Pending HPC / Gate / Collaborators):**
  - `Job 522160` (`Mistral-24B` full 160 ca on prompt v3 `ea43e85`) — queued `PD (Priority)`, estimated start `2026-12-27T01:23:35`.
  - `MedGemma-27B 4-bit` (Slot 2) smoke & Gate 1 — pending `hf auth login` (Read-only token) + free GPU slot.
  - `val_human_audit_60.csv` & `unified/*.jsonl` scoring (Val) and Test runs (`ALLOW_FROZEN_TEST=1` locked until `v2.0-frozen`).
  - `Control Judge C` (`Qwen3.5-27B`) Test run & `bias_delta_report.json` (`Δ_self`).
  - Track 2 (`Vi-ReXVal` + `translate_baseline.py`).

## 2. Locked Invariants Checked
- [x] Zero Test Leakage respected (`split="test"` NOT opened; guarded in scripts & `summary_aggregator.py`).
- [x] Cross-Family Judge / `Δ_self` architecture preserved (Google MedGemma + Mistral primary; Qwen3.5-27B strictly Control C).
- [x] Pure-stdlib CPU core preserved (`tier2_judge.py` top-level & `summary_aggregator.py`).
- [x] No hospital raw data, images, weights, tokens, or large `.jsonl` committed to Git (`.local/` gitignored).
- [x] `LF` line endings enforced on `*.sh` (unit-tested in `test_tier2_judge.py` & `test_summary_aggregator.py`).

## 3. Modified & Created Files
| File | Change Summary | Contract / Schema Impact |
| :--- | :--- | :--- |
| `config/tier2_judge_prompt.txt` | Aligned with `v2.0.0-rc1`, `{supine_pose_json}`, `nhọn↔tù`, ETT malposition, array consistency | JSON schema matches `DATA_CONTRACTS.md` |
| `src/vi_clinical_eval/tier2_judge.py` | NF4 4-bit, prequantized detection, `fix_mistral_regex`, `dtype`, `--resume`, VRAM/JSON log, `P/R<=1.0`, `score_tier2_on_radjudge` | Backward-compatible + additive CLI flags |
| `src/vi_clinical_eval/summary_aggregator.py` | Pure-stdlib aggregator → `summary_all_models.csv` + Markdown table | New CLI |
| `jobs/clinical_eval/run_judge_{mistral24b,medgemma27b,qwen27b_control}.sh` | `bnb-4bit` default (Mistral), `LOAD_IN_4BIT=1` (MedGemma), `HF_TOKEN_PATH` preserved, `SLURM_CPUS_PER_TASK`, `LIMIT`/`RESUME`, Gate 1 hook | Same Slurm resource contract |
| `tests/test_tier2_judge.py`, `tests/test_summary_aggregator.py` | Pure-stdlib tests for Tier 2, aggregator & `.sh` LF hygiene | New test files (0 conflict) |
| `docs/related_work/{related_work_branch2.md,references_branch2.bib,RELATED_WORK_TRACKER.md}` | 7 papers synthesized, `6/6` DOIs live-verified | New RW docs |

## 4. Off-Git Artifacts (HPC Paths)
| Artifact | HPC Path | Notes |
| :--- | :--- | :--- |
| `val_viradjudge_160.jsonl` | `/datastore/khanhnd/vixray/results_clinical_eval/val/radjudge/val_viradjudge_160.jsonl` | Built on HPC (`160` cases) |
| `Mistral v1` smoke (10 ca) | `/datastore/khanhnd/vixray/results_clinical_eval/val/tier2_mistral24b/radjudge_smoke10_v1.jsonl` | `Job 522134` backup |
| `Mistral v2` full (160 ca) | `/datastore/khanhnd/vixray/results_clinical_eval/val/tier2_mistral24b/radjudge_v2_93pct.jsonl` | `Job 522152` backup (`93.13%`) |
| `Mistral v3` full (160 ca) | `/datastore/khanhnd/vixray/results_clinical_eval/val/tier2_mistral24b/radjudge.jsonl` | *Pending `Job 522160`* |

## 5. Directly Observed Verification Telemetry
```text
# qwen35_env (UIT HPC login01):
#   torch 2.6.0+cu124 | transformers 5.25.1 | accelerate 1.16.0 | bitsandbytes 0.50.2 | huggingface_hub 2.5.0
#   gptqmodel: MISSING | autoawq: MISSING | awq: MISSING | vllm: MISSING
#
# Job 522133 (Mistral AWQ, LIMIT=10): FAILED -> ImportError: requires gptqmodel (fixed via bnb-4bit)
# Job 522134 (Mistral bnb-4bit, LIMIT=10, cf4ad22): 10/10 = 100.00% JSON valid | elapsed=269.0s | peak_vram=14.15GB
#   neg=8/10 (rj_002, rj_003 nhọn↔tù missed -> fixed in b617e36)
# Job 522152 (Mistral bnb-4bit, FULL 160 ca, 0663c28):
#   json_valid=160/160 (100.00%) | elapsed=2729.2s (17.1s/ca) | peak_vram=14.22GB
#   overall=0.9313 | neg=1.00 | pseudo_neg=1.00 | lat=1.00 | boilerplate=0.95 | hall=0.90 | fics=0.90
#   mono=0.90 (sm_05 ETT malposition) | para=0.80 (rj_104/110/112/114)
# Job 522160 (Mistral bnb-4bit, FULL 160 ca, ea43e85): QUEUED PD (Priority), est. start 2026-12-27T01:23:35
```

## 6. Actionable Next Steps
1. Check `Job 522160` (`vce_mistral24b_522160.out` & `radjudge_gate1_report.json`) once completed and update §5 above.
2. Run `hf auth login` (Read-only token) on HPC, merge `feat/tier2-llm-judge`, then run `MedGemma-27B 4-bit` (`LIMIT=10` → full 160 ca Gate 1).
3. Remember to run `hf auth logout` on shared account `khanhnd` once downloads/runs complete.
4. After `v2.0-frozen`, run Test evaluations + Control Judge C (`Δ_self`) and merge everything via `python3 -m vi_clinical_eval.summary_aggregator --split test --allow-frozen-test ...`.
