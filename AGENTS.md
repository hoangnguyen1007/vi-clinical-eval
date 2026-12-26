# AGENTS.md — `vi-clinical-eval` (`Vi-Clinical-Eval v2.0` → `Vi-RadEval`)

Authoritative engineering and scientific contract for **all AI agents** (Antigravity, Claude Code, Codex, Cursor, Gemini CLI, Orca) and contributors working on **`vi-clinical-eval`** (Vietnamese chest X-ray clinical evaluation & post-training suite for **ViX-Ray**, LREC 2026).

---

## 1. Project Mission & Verified Baseline Context

`vi-clinical-eval` replaces brittle lexical metrics (`ROUGE`/`BLEU`) with a **severity-weighted, context-aware, zero-API clinical evaluation framework** tailored to Vietnamese PA chest X-ray reporting (`MilitaryHospital175/VNMedical_bv175`, Train `4,320` / Val `540` / Test `540`).

### Verified `Qwen3.5-4B` Baseline Results (Aggregate Report — Raw Test Texts Remain Locked)

| Split (540, 0 gen err) | Output | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-4 | Unique | Top-1 Freq |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **Test** | **S1** `Findings` (`Job 395872`, ep `5/8`, `val_loss=0.1823`) | **84.24** | **78.06** | **82.82** | **75.19** | 24.63% (`133`) | 11.11% |
| **Test** | **S3** `Findings` (`Job 407262`, ep `5/8`, `val_loss=0.1641`) | 82.44 | 75.33 | 80.69 | 72.07 | **26.30%** (`142`) | **10.00%** |
| **Test** | **S2** `Impressions` (`Job 402977`, ep `4/7`, `val_loss=0.4695`) | 68.45 | 62.04 | 67.96 | 56.32 | 1.85% (`10`) | 41.30% |
| **Test** | **S3** `Impressions` (`Job 407262`) | **73.09** | **65.22** | **72.34** | **60.49** | **17.59%** (`95`) | **30.74%** (`166/540`) |
| **Val** | **S2** `Impressions` (Tier 1 v2.0 smoke verified in `1.91s`) | 70.70 | 64.49 | 70.08 | 57.28 | 1.67% (`9`) | 43.15% |

### Critical Empirical Truths (Do NOT Contradict)
- **The 70-ROUGE Clinical Blindness Paradox (`Qwen3.5-4B S2 Val`, `v2.0-rc1` w/ real `Ages`/`sex`/`view`):** Despite `ROUGE-L = 70.08`, Tier 1 `v2.0-rc1` reveals **`Tier-1 Emergent Recall = 0.00%`**, **`Rare-Tail Recall (<5% / <2%) = 1.36% / 1.70%`**, **`Normal Specificity = 0.00%` (`n=4` explicit normal)**, **`PCR = 0.20` (`5/25` entities)**, **`Abn Macro F1 = 0.1057`**, **`LER = 0.0000` (`ler_denom = 3` — fixed diffuse `interstitial_lesion` inflation!)**, and **`Vi-CRIMSON = 0.4542` CI95 `[0.4059, 0.4980]`**.
- **Abnormal-Head Collapse Correction:** The `166/540` (`30.74%`) repeated Impression in `S3` is **NOT** caused by normal exams — explicit normal impressions are only **`12/4,320` (`0.28%`) on Train** and **`4/540` (`0.74%`) on Val**! The true driver is the Head class **`interstitial_lesion` (`3,504/4,320 = 81.11%` Train, `424/540 = 78.52%` Val)**. Always pair repetition counts with `JSD(P_GT || P_Pred)` and `PCR`.
- **Early Overfitting Ceiling:** All 3 SFT stages hit minimum `val_loss` at epochs `4–5`. Track 2 `ViRad-R1` (Severity-GRPO / Clinical-DPO) **must initialize from `S3 epoch 5` (`val_loss = 0.1641`)**, not train more SFT epochs.
- **Canonical Docs:** [docs/README.md](docs/README.md) *(folder map)* · [VI_CLINICAL_EVAL_PLAN_V2.md](docs/planning/VI_CLINICAL_EVAL_PLAN_V2.md) · [DATA_CONTRACTS.md](docs/specs/DATA_CONTRACTS.md) · [HPC_OUTPUT_AND_LOGGING_SPEC.md](docs/specs/HPC_OUTPUT_AND_LOGGING_SPEC.md) · [GIT_AND_HPC_WORKFLOW.md](docs/specs/GIT_AND_HPC_WORKFLOW.md) · [HUMAN_AUDIT_GUIDE.md](docs/specs/HUMAN_AUDIT_GUIDE.md) · [RELATED_WORK_TRACKER.md](docs/related_work/RELATED_WORK_TRACKER.md).

---

## 2. Eight Non-Negotiable Scientific & Engineering Invariants

1. **Zero Test Leakage:** **NEVER** inspect, profile, tune schemas/typos/prompts, or build stress tests using `split="test"` (`540` locked samples) before `v2.0-frozen` is tagged. Always call `assert_no_test_split()` in profiling/validation code.
2. **Anti-Self-Preference Bias:** **NEVER** compare `Qwen3.5-4B` vs `InternVL2.5-1B` using only a Qwen judge. Always evaluate with the Cross-Family Panel (`MedGemma-27B` + `Mistral-Small-24B`) and use `Qwen3.5-27B-AWQ` strictly as Control Judge C to quantify `Δ_self`.
3. **Clinical Severity Weighting & Normal-Boilerplate Exclusion:** Score pathology with 4-tier `Vi-CRIMSON ∈ (-1, 1]` (`1.0 / 0.5 / 0.25 / 0.0`, `α = 0.5`, `β = 1.5`, age `< 50` and `supine_pose` rules). Strip routine normal boilerplate from Tier 2 abnormal fact lists. Always compute Tier 2 metrics **deterministically in Python** (never trust LLM arithmetic).
4. **Vietnamese Radiology Text Integrity:** Preserve all 6 verified fixes: open-syllable-only tone unification (`(?![a-zà-ỹ])`), glued-word/typo fixes (`hoànhhai`, `thưỡng`, `đmc`), orphan bullet stitching (`- VI.`, `- 8.`, `- 9 bên phải.`), shared-subject `+` expansion (`quai động mạch chủ vồng+ vôi hóa`), entity-anchored span segmentation, and pseudo-negation masking (`không đều`, `không đồng nhất` are **POSITIVE**).
5. **UIT HPC 3-Slot Parallel, Env & Flexible Output Root:** Follow [docs/specs/HPC_OUTPUT_AND_LOGGING_SPEC.md](docs/specs/HPC_OUTPUT_AND_LOGGING_SPEC.md). Use `--account=uit --partition=normal --gres=gpu:2g.35gb:1 --cpus-per-task=8 --mem=48G` and `/datastore/khanhnd/miniconda3/envs/qwen35_env` (**never use `ribmapx` env, never touch `vixray_env`**). Store **all** logs & results strictly under **`/datastore/khanhnd/vixray/results_clinical_eval/{logs,metadata,val,test}/`** (outside the Git repo; each script creates its own clear subfolder on demand — do NOT pre-create empty unused subfolders; Slurm GPU defaults to `logs/%x_%j.{out,err}`). Keep **all** HF weights/datasets/caches inside `$NODE_TMP` with `trap cleanup EXIT`. Respect max **3 concurrent GPU jobs** on `khanhnd` (**NO 1-hour `sbatch` spacing rule**). Enforce **`LF`** line endings on all `*.sh` scripts (configured in `.gitattributes`).
6. **Hospital Data Privacy (IRB) & Git Cleanliness:** **NEVER** commit raw medical images, hospital `predictions.jsonl`, `data/`, `workspaces/`, model weights (`*.safetensors`, `*.pt`, `*.bin`, `*.gguf`), or logs (`*.out`, `*.err`, `*.log`). Commit only code, configs, tests, docs, and small aggregate JSON/CSV summaries.
7. **Pure-Stdlib Core CPU Engine:** Keep `contracts.py`, `loader.py`, `vn_rad_normalizer.py`, `vocab_profiler.py`, `tier1_extractor.py`, `viradjudge_builder.py`, and `stats_meta_eval.py` **Python 3.10+ stdlib only** (zero required external dependencies). Lazy-import GPU/plot libraries (`torch`, `transformers`, `datasets`, `PIL`, `matplotlib`) inside execution functions only.
8. **Statistical Rigor & Reproducibility:** Lock `seed = 42`. Report Bootstrap 95% CI (`N = 1000`), `Krippendorff's α` / `Fleiss' κ` on the 30 shared audit cases, and `tie-aware blocked Kendall's τ_b` (RadEval EMNLP 2025). Never report `oracle-cascade` Turn 2 results as standalone `S3` performance.

---

## 3. Three-Member Ownership Map & Conflict-Free Branch Strategy

| Branch | Owner | Owned Files (0 Git Conflict) | HPC GPU Slot | Related Work & Track 2 Lead |
| :--- | :--- | :--- | :--- | :--- |
| `feat/quoc-tier1` | **Quốc Nguyên** | `config/{vixray_clinical_schema,vixray_typo_map,fics_entailment_rules}.json`, `src/vi_clinical_eval/{vocab_profiler,vn_rad_normalizer,tier1_extractor}.py`, `tests/test_normalizer_and_tier1.py` | CPU-first (yields Slots 1–2) | Branch 1 Ontology/VN CXR · Lead `Vi-RadRM` |
| `feat/hoang-tier2` | **Hoàng Nguyên** | `config/tier2_judge_prompt.txt`, `src/vi_clinical_eval/{tier2_judge,translate_baseline}.py`, `jobs/clinical_eval/run_judge_*.sh` | **Slots 1 & 2** (2 Judges parallel) | Branch 2 Judge/CRIMSON/Bias · Lead `Vi-ReXVal` |
| `feat/thanh-probes` | **Thành Nguyên** | `src/vi_clinical_eval/{loader,viradjudge_builder,diagnostic_probes,stats_meta_eval,plot_report}.py`, `jobs/clinical_eval/run_diagnostic_probes.sh`, `tests/test_stats_and_contracts.py` | **Slot 3** (3 Probes parallel) | Branch 3 Meta-Eval/RLVR · Lead `ViRad-R1` |

*Do not edit another member's owned files without explicit coordination or a PR to `main`.*

---

## 4. Skills Routing Table (`.agents/skills/`)

Activate the matching skill **before** performing multi-step work in its domain (3 bespoke project skills + 16 curated research/engineering skills):

| Task / Domain | Skill Path | Key Focus |
| :--- | :--- | :--- |
| **Tier 1 / Ontology / `Vi-CRIMSON` / `FICS v2.0`** *(bespoke)* | `.agents/skills/vi-crimson-eval/SKILL.md` | 6 Val traps, 26 entities, severity weights, `Vi-RadJudge` |
| **UIT HPC Slurm & 3-Slot Parallel GPU** *(bespoke)* | `.agents/skills/uit-hpc-3slot/SKILL.md` | `2g.35gb:1`, `qwen35_env`, `$NODE_TMP`, LF endings |
| **Cross-Family Judge, 3 Probes & `ViRad-R1`** *(bespoke)* | `.agents/skills/clinical-judge-and-probes/SKILL.md` | `Δ_self`, Short CoT JSON, `Δ_vis`, `S1→S3`, anti-hacking |
| **HF Transformers / 4-bit LLM Loading** | `.agents/skills/transformers/SKILL.md` | `AutoModel`, quantization, greedy decoding, chat templates |
| **GPU VRAM & Inference Optimization** | `.agents/skills/optimize-for-gpu/SKILL.md` | Memory budgeting on 35 GB MIG, throughput profiling |
| **Clinical Report Safety & Structure** | `.agents/skills/clinical-reports/SKILL.md` | De-identified/aggregate clinical reporting guardrails |
| **Dataset Profiling & Leakage Audit** | `.agents/skills/exploratory-data-analysis/SKILL.md` | Split verification, missingness, long-tail distributions |
| **Statistical Tests & Confidence Intervals** | `.agents/skills/statistical-analysis/SKILL.md` | Non-parametric tests, effect sizes, CI reporting |
| **Publication Figures & Audit** | `.agents/skills/scientific-visualization/SKILL.md` | Accessible multi-panel 300-DPI layouts, uncertainty bars |
| **Fine-Grained Matplotlib Plots** | `.agents/skills/matplotlib/SKILL.md` | Custom bar/scatter/cascade plots, PDF/PNG/SVG export |
| **Slide Decks & Defense Talks** | `.agents/skills/scientific-slides/SKILL.md` | Concise 6–8 slide decks & visual hierarchy |
| **Systematic Literature Review** | `.agents/skills/literature-review/SKILL.md` | Reproducible search, screening, synthesis (3 RW branches) |
| **Scholarly Paper Discovery** | `.agents/skills/paper-lookup/SKILL.md` | arXiv / PubMed / Semantic Scholar lookup with provenance |
| **Citations & BibTeX Management** | `.agents/skills/citation-management/SKILL.md` | Verified DOIs, metadata validation, clean BibTeX |
| **Manuscript Drafting & Provenance** | `.agents/skills/scientific-writing/SKILL.md` | EMNLP / ACL / MICCAI claims backed by exact evidence |
| **Adversarial Self-Review** | `.agents/skills/peer-review/SKILL.md` | Area-Chair style critique before submission |
| **Bias & Experimental Validity Audits** | `.agents/skills/scientific-critical-thinking/SKILL.md` | Confounders, circular validation, GRADE checks |
| **Conference LaTeX Templates** | `.agents/skills/venue-templates/SKILL.md` | Official EMNLP/ACL/NeurIPS/MICCAI/Nature formatting |
| **Architecture & Workflow Diagrams** | `.agents/skills/markdown-mermaid-writing/SKILL.md` | Valid Mermaid flowcharts/sequences & scientific docs |

---

## 5. Mandatory Verification & Pre-Merge Gate

Before committing or opening a PR to `main`, run and report directly observed outputs:

```powershell
# PowerShell (Windows local)
$env:PYTHONPATH = "src"
$env:PYTHONDONTWRITEBYTECODE = "1"
python -m py_compile (Get-ChildItem src,tests -Recurse -Filter "*.py" | Select-Object -ExpandProperty FullName)
python -m unittest discover -s tests -v
git diff --check
git status --short
```

---

## 6. Mandatory Multi-Agent Context & Task Handoff Protocol

Every AI agent and teammate **MUST** follow this closed-loop handoff workflow:

1. **On Session Start — Automatic Context Bootstrap (READ FIRST):**
   Before planning or editing any file, read in order:
   1. `AGENTS.md` (this file).
   2. [docs/README.md](docs/README.md) — **mandatory `docs/` subfolder map** (never place loose files at `docs/` root!).
   3. [docs/handoffs/HANDOFF_INDEX.md](docs/handoffs/HANDOFF_INDEX.md) — master status registry, dependencies, off-Git HPC artifact paths, and verified baseline telemetry.
   4. [docs/specs/HPC_OUTPUT_AND_LOGGING_SPEC.md](docs/specs/HPC_OUTPUT_AND_LOGGING_SPEC.md) — **single canonical HPC env (`qwen35_env`) and `results_clinical_eval/{logs,metadata,val,test}/` layout** (mandatory before writing/running any `.sh` or CLI output path).
   5. [docs/specs/DATA_CONTRACTS.md](docs/specs/DATA_CONTRACTS.md) — locked JSONL/CSV schemas.
   6. All relevant upstream `docs/handoffs/*_handoff*.md` files.
   * **Zero-Guesswork Rule:** Never invent entity IDs, severity weights, Slurm flags, split sizes, or baseline metrics already locked in upstream handoffs.

2. **On Task Completion — Mandatory Handoff & Docs Organization:**
   1. Put every new doc in its matching subfolder (`docs/handoffs/`, `docs/reports/`, `docs/related_work/`, `docs/specs/`, or `docs/planning/`) — **zero loose files at `docs/` root**.
   2. Create or update `docs/handoffs/<nguoi>_task<N>_handoff.md` (e.g., `nguoi1_task1_handoff.md`, `nguoi2_task1_handoff.md`, `nguoi3_task1_handoff.md`) using [docs/handoffs/HANDOFF_TEMPLATE.md](docs/handoffs/HANDOFF_TEMPLATE.md).
   3. Fill honestly with scope done vs NOT done, locked invariants, modified files + API/schema contracts, off-Git HPC paths/URIs + SHA-256s, directly observed test/GPU telemetry, and concrete next steps for the next teammate's AI.
   4. Update the status row and artifact table in [docs/handoffs/HANDOFF_INDEX.md](docs/handoffs/HANDOFF_INDEX.md).
   5. Keep Git clean (`LF` endings, zero raw data/weights/logs, `unittest` green).
