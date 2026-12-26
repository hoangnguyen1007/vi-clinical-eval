# Task Handoff: `<track>_task<N>` — `<Short Title>`

- **Owner / Branch:** `<Quốc | Hoàng | Thành>` · `feat/<branch>`
- **Date / Commit:** `<YYYY-MM-DD>` · `<short-sha>`
- **Status:** `READY_FOR_REVIEW | BLOCKED | MERGED`

## 1. Scope Boundaries
- **Completed (Done):**
  - ...
- **Explicitly NOT Done (Out of Scope / Deferred):**
  - ...

## 2. Locked Invariants Checked
- [ ] Zero Test Leakage respected (`split="test"` NOT opened before `v2.0-frozen`).
- [ ] Cross-Family Judge / `Δ_self` rule respected (if Tier 2 touched).
- [ ] Pure-stdlib CPU core preserved (no unexpected third-party deps in core modules).
- [ ] No hospital raw data, images, weights, or large `.jsonl` committed to Git.
- [ ] `LF` line endings enforced on `*.sh`, `*.py`, `*.json`, `*.md`.

## 3. Modified Files & Public API / Data Contract Changes
| File | Change Summary | Contract / Schema Impact |
| :--- | :--- | :--- |
| `...` | ... | `None | Updated DATA_CONTRACTS.md` |

## 4. Off-Git Artifacts (HPC Paths / SHA-256 Checksums)
| Artifact | HPC Path / URI | Size | SHA-256 |
| :--- | :--- | :--- | :--- |
| `...` | `/datastore/khanhnd/vixray/...` | ... | `...` |

## 5. Directly Observed Verification Telemetry
```text
# Paste exact outputs of:
#   - python -m unittest discover -s tests -v
#   - viradjudge_builder score-tier1 (if applicable)
#   - Slurm job ID, peak VRAM (nvidia-smi), runtime, JSON valid rate (if GPU job)
```

## 6. Actionable Next Steps for Teammate / Next Agent
1. ...
2. ...
