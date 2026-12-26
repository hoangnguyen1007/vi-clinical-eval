---
name: clinical-judge-and-probes
description: >-
  Scientific playbook for Tier 2 Cross-Family Clinical Judge Panel (eliminating
  Self-Preference Bias Δ_self), Structured Short CoT JSON scoring, the 3 Diagnostic
  Probes (Blind-Image Δ_vis, S1->S3 Hybrid Cascade, Oracle Cascade), Translate-to-English
  SOTA comparison, and anti-reward-hacking design for ViRad-R1.
---

# `clinical-judge-and-probes` — Cross-Family Judges, Probes & `ViRad-R1` Playbook

## 1. Anti-Self-Preference Bias Rule (MANDATORY)

- **Never** evaluate `Qwen3.5-4B` against `InternVL2.5-1B` using only a Qwen judge (`Qwen3.5-27B` / `Qwen3-14B`). Same-family preference leakage inflates own-family rankings even when model names are blinded (Panickssery et al., NeurIPS 2024).
- **Primary Cross-Family Panel:**
  - **Judge A (Medical Specialist, Google Gemma):** `google/medgemma-27b-text-it` (4-bit) — instruct English/bilingual `clinical_reasoning` citing exact Vietnamese spans.
  - **Judge B (Vietnamese & Strict JSON, Mistral):** `Mistral-Small-24B-Instruct-2501` (4-bit AWQ) — Tekken 131k tokenizer.
  - **Control Judge C (Qwen):** `Qwen3.5-27B-AWQ` — **strictly** to measure:
    `Δ_self = (Qwen(Qwen3.5) - Qwen(InternVL)) - (CrossFam(Qwen3.5) - CrossFam(InternVL))`
    via `python -m vi_clinical_eval.tier2_judge --compute-bias-delta ...`.

## 2. Structured Short CoT JSON & Deterministic Scoring

- **Prompt:** `config/tier2_judge_prompt.txt` (`temperature=0.0`, `do_sample=False`, `max_new_tokens=768`).
- **Reasoning FIRST:** Emit 3–4 concise sentences in `"clinical_reasoning"` before filling error arrays (no unbounded `<think>` traces).
- **Normal-Boilerplate Exclusion:** Strip routine normal statements from `abnormal_ref_facts` & `abnormal_pred_facts` (fixes ViX-Ray LREC 2026 Table 13 inflation).
- **Python Arithmetic ONLY:** Never ask the LLM to compute `Vi-CRIMSON` or F1. Always parse JSON via `extract_json_object()` and score deterministically via `compute_judge_metrics_from_json()`.
- Always track **JSON valid rate** (target ≥ 98%) and retry malformed rows separately if needed.

## 3. Three Diagnostic Probes (`src/vi_clinical_eval/diagnostic_probes.py`)

1. **`blind-image` (`Δ_vis`):** Replace X-ray with `blank` (all-black) or `shuffled` (deterministic derangement, `seed=42`, `img_idx != text_idx`) while keeping patient age/sex/view prompt identical. Compute `Δ_vis = Metric(Real) - Metric(Shuffled/Blank)` on both ROUGE-L and `Vi-CRIMSON` / `Tier-1 Recall`.
2. **`s1-to-s3-hybrid`:** Feed best `S1` generated Findings (`Job 395872`, `82.82 ROUGE-L`, `+3.12 BLEU-4` vs `S3 Findings`) into `S3` Turn 2 (`Job 407262`, `epoch 5`, `val_loss=0.1641`) to test zero-training hybrid decoupling (`probe_s1_to_s3_hybrid.json`).
3. **`oracle-cascade`:** Feed Oracle GT Findings into `S3` Turn 2 (`probe_stage3_cascade.json`). **Diagnostic ablation ONLY** — never report Oracle Turn 2 as standalone S3 performance! Compare `Oracle - SelfGen` (Turn 1 perception error propagation) and `1.0 - Oracle` (Turn 2 synthesis error) to audit the LREC 2026 Table 5 jump (`71.11 → 94.68`).

## 4. Translate-to-English Baseline (`translate_baseline.py`)

Compare Native Vietnamese `Vi-Clinical-Eval v2.0` against `Translate(Vi→En)` + **`MedGemma-CRIMSON-4B`**, **`GREEN-7B`**, **`RaTEScore`** using `blocked_kendall_tau_b` against human/`Vi-ReXVal` annotations. Explicitly audit translation errors on negations, `"đám mờ không đều"`, `"nghĩ nhiều đến"` vs `"nghi ngờ"`, and local idioms (`"quai ĐMC vồng"`, `"tù góc sườn hoành"`).

## 5. Track 2 `ViRad-R1` Anti-Reward-Hacking Checklist

- **Optimal Init Checkpoint:** `S3 epoch 5` (`Job 407262`, `val_loss=0.1641`) because SFT hits early overfitting ceiling at epochs 4–5 across all 3 stages.
- **Never plug raw Tier-1 regex Recall into GRPO directly** (causes *Diagnostic Inflation / "Mention-All"*, *Regex/Template Gaming*, and *FICS Shortcut*).
- Use distilled **`Vi-RadRM`** inside composite reward: `R = λ1*Vi-RadRM + λ2*FICS_v2 - λ3*I[Neg/Lat Flip] - λ4*CollapsePenalty(y, G) - β*KL(π || π_SFT)`.
