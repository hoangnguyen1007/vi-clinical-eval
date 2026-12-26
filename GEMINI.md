<!-- Single Source of Truth: See AGENTS.md -->
# GEMINI.md

Refer to [AGENTS.md](AGENTS.md) as the single source of truth for invariants, 3-member ownership, skills routing (`.agents/skills/`), verification commands, and UIT HPC 3-slot parallel rules for **`vi-clinical-eval`**.

## Mandatory Multi-Agent Protocol
1. **Session Start (Auto-Read):** Read [AGENTS.md](AGENTS.md), [docs/README.md](docs/README.md), [docs/handoffs/HANDOFF_INDEX.md](docs/handoffs/HANDOFF_INDEX.md), [docs/specs/HPC_OUTPUT_AND_LOGGING_SPEC.md](docs/specs/HPC_OUTPUT_AND_LOGGING_SPEC.md), [docs/specs/DATA_CONTRACTS.md](docs/specs/DATA_CONTRACTS.md), and any relevant `docs/handoffs/*_handoff*.md` before planning or editing.
2. **Non-Negotiables:** Enforce **Zero Test Leakage** (`split="test"` locked until `v2.0-frozen`), **Anti-Self-Preference Bias** (Cross-Family Judge Panel + `Δ_self`), **Pure-Stdlib Core CPU**, **IRB/Git hygiene**, **structured `docs/` subfolders** (no loose files at `docs/` root), **single env `qwen35_env`**, **single off-Git output root `/datastore/khanhnd/vixray/results_clinical_eval/{logs,metadata,val,test}/`** (subfolders created on demand per task, Slurm logs `logs/%x_%j.{out,err}`), and **UIT HPC `$NODE_TMP` + `trap cleanup EXIT`** (max 3 concurrent GPUs, NO 1-hour spacing rule, `LF` endings on `*.sh`).
3. **Task Completion (Auto-Handoff):** Before pushing to `main`, write `docs/handoffs/<nguoi>_task<N>_handoff.md` from [docs/handoffs/HANDOFF_TEMPLATE.md](docs/handoffs/HANDOFF_TEMPLATE.md), update [docs/handoffs/HANDOFF_INDEX.md](docs/handoffs/HANDOFF_INDEX.md), place any new reports in `docs/reports/` and related work in `docs/related_work/`, and confirm `py_compile` + `python -m unittest discover -s tests -v` + `git diff --check` pass.
