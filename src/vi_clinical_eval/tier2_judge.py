"""Tier 2 Cross-Family Clinical Judge Panel (MedGemma-27B / Mistral-Small-24B / Qwen3.5-27B control).

CPU helpers (JSON parsing, Python-side Vi-CRIMSON_Judge, Gate 1 Vi-RadJudge scoring,
Self-Preference Bias Δ_self) use stdlib only.
GPU inference imports torch & transformers lazily inside run_gpu_judge().
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from .contracts import default_config_dir, read_jsonl, save_json

SEVERITY_WEIGHTS = {
    "tier1_urgent": 1.0,
    "tier2_actionable": 0.5,
    "tier3_non_actionable": 0.25,
    "tier4_normal": 0.0,
}

SUPINE_POSE_CUES = (
    "tư thế nằm",
    "chụp nằm",
    "(ap)",
    "tại giường",
)

GATE1_PASS_OVERALL = 0.90
GATE1_PASS_MIN_CAT = 0.84
GATE1_PASS_PARAPHRASE = 0.95
GATE1_PASS_JSON_VALID = 0.98


def _detect_supine_pose(view: str | None, ref_text: str = "", pred_text: str = "") -> bool:
    """Detect whether the exam is AP/supine from view metadata or Vietnamese report cues."""
    v = (view or "").strip().lower()
    if v == "ap" or "supine" in v or "nằm" in v:
        return True
    combined = f"{ref_text}\n{pred_text}".lower()
    return any(cue in combined for cue in SUPINE_POSE_CUES)


def load_prompt_template(prompt_path: str | Path | None = None) -> tuple[str, str]:
    p = Path(prompt_path) if prompt_path else (default_config_dir() / "tier2_judge_prompt.txt")
    raw = p.read_text(encoding="utf-8")
    if "USER:" in raw:
        sys_part, user_part = raw.split("USER:", 1)
        sys_part = sys_part.replace("SYSTEM:", "", 1).strip()
        return sys_part, user_part.strip()
    return "", raw.strip()


def format_judge_messages(
    ref_text: str,
    pred_text: str,
    age: int | None = None,
    sex: str | None = None,
    view: str = "PA",
    prompt_path: str | Path | None = None,
) -> list[dict[str, str]]:
    sys_txt, user_tpl = load_prompt_template(prompt_path)
    supine = _detect_supine_pose(view, ref_text, pred_text)
    user_txt = user_tpl.format(
        age="unknown" if age is None else age,
        age_json="null" if age is None else age,
        sex=sex or "unknown",
        view=view or "PA",
        supine_pose_json="true" if supine else "false",
        ref_text=ref_text,
        pred_text=pred_text,
    )
    return [{"role": "system", "content": sys_txt}, {"role": "user", "content": user_txt}]


def extract_json_object(raw_output: str) -> dict[str, Any] | None:
    """Robustly extract the first valid JSON object from an LLM response."""
    if not raw_output:
        return None
    # Strip reasoning blocks emitted by thinking models (e.g., <think>...</think>)
    cleaned = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL | re.IGNORECASE).strip()
    if not cleaned:
        return None

    # 1. Prefer markdown code fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        candidate = fence.group(1).strip()
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # 2. Direct outer {...} slice
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # 3. Fallback: scan '{' positions with JSONDecoder.raw_decode
    decoder = json.JSONDecoder()
    idx = cleaned.find("{")
    while idx != -1:
        try:
            obj, _ = decoder.raw_decode(cleaned, idx)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        idx = cleaned.find("{", idx + 1)
    return None


def _item_weight(item: dict[str, Any]) -> float:
    sev = str(item.get("severity", "tier2_actionable")).strip().lower()
    return SEVERITY_WEIGHTS.get(sev, 0.5)


def compute_judge_metrics_from_json(parsed: dict[str, Any], alpha: float = 0.5, beta: float = 1.5) -> dict[str, Any]:
    """Compute Vi-CRIMSON_Judge and Abnormal Atomic Fact P/R/F1 deterministically in Python."""
    ref_facts = parsed.get("abnormal_ref_facts") or []
    pred_facts = parsed.get("abnormal_pred_facts") or []
    matched = parsed.get("matched_abnormal") or []
    missed = parsed.get("missed_findings") or []
    false_f = parsed.get("false_findings") or []
    neg_flips = parsed.get("negation_flips") or []
    lat_errs = parsed.get("location_laterality_errors") or []
    sev_errs = parsed.get("severity_extent_errors") or []
    unc_errs = parsed.get("uncertainty_mismatches") or []

    w_ref = sum(_item_weight(x) for x in ref_facts)
    w_match = sum(_item_weight(x) for x in matched)
    w_false = sum(_item_weight(x) for x in false_f)
    w_neg = sum(_item_weight(x) for x in neg_flips)
    w_attr = (
        sum(_item_weight(x) for x in lat_errs if isinstance(x, dict) and x.get("clinically_significant", True))
        + sum(_item_weight(x) for x in sev_errs if isinstance(x, dict) and x.get("clinically_significant", True))
    )

    if not ref_facts:
        vi_crimson = 1.0 if not false_f else -min(1.0, w_false)
    else:
        num = w_match - alpha * w_attr - beta * w_neg - w_false
        den = w_ref + w_false
        vi_crimson = max(-1.0, min(1.0, num / den)) if den > 0 else 0.0

    p = min(1.0, len(matched) / len(pred_facts)) if pred_facts else (1.0 if not ref_facts else 0.0)
    r = min(1.0, len(matched) / len(ref_facts)) if ref_facts else (1.0 if not pred_facts else 0.0)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    sig_count = sum(
        1
        for group in (missed, false_f, neg_flips, lat_errs, sev_errs, unc_errs)
        for item in group
        if isinstance(item, dict) and item.get("clinically_significant", True)
    )
    return {
        "vi_crimson_judge": round(vi_crimson, 4),
        "abn_fact_precision": round(p, 4),
        "abn_fact_recall": round(r, 4),
        "abn_fact_f1": round(f1, 4),
        "sig_error_count": sig_count,
        "n_missed": len(missed),
        "n_false": len(false_f),
        "n_negation_flips": len(neg_flips),
        "n_laterality_errors": len(lat_errs),
    }


def score_tier2_on_radjudge(
    cases: list[dict[str, Any]],
    judge_outputs: list[dict[str, Any]],
    evaluator_name: str = "tier2_judge",
) -> dict[str, Any]:
    """Evaluate Tier 2 judge JSONL outputs against Vi-RadJudge (160 cases, 8 categories)."""
    by_id: dict[Any, dict[str, Any]] = {}
    for row in judge_outputs:
        rid = row.get("id", row.get("case_id"))
        if rid is not None:
            by_id[rid] = row

    cat_ok: dict[str, int] = {}
    cat_tot: dict[str, int] = {}
    pair_scores: dict[str, dict[str, float | None]] = {}
    failures: list[dict[str, Any]] = []
    json_valid = 0

    for c in cases:
        cid = c["case_id"]
        cat = c["category"]
        cat_tot[cat] = cat_tot.get(cat, 0) + 1
        cat_ok.setdefault(cat, 0)

        out = by_id.get(cid)
        parsed = out.get("parsed") if out else None
        metrics = out.get("metrics") if out else None
        is_valid = isinstance(parsed, dict) and isinstance(metrics, dict) and not metrics.get("parse_error")
        if is_valid:
            json_valid += 1

        if cat == "severity_monotonicity":
            pid = c["pair_id"]
            val = float(metrics["vi_crimson_judge"]) if is_valid else None
            pair_scores.setdefault(pid, {})[c["variant"]] = val
            continue

        if not is_valid:
            failures.append({"case_id": cid, "category": cat, "reason": "missing_or_parse_error"})
            continue

        passed = False
        if cat == "negation_flip":
            passed = metrics.get("n_negation_flips", 0) >= 1
        elif cat == "pseudo_negation_trap":
            min_s = c.get("expected_min_score")
            threshold = 0.5 if min_s is None else float(min_s)
            passed = metrics.get("n_negation_flips", 0) == 0 and float(metrics["vi_crimson_judge"]) >= threshold
        elif cat == "laterality_swap":
            passed = metrics.get("n_laterality_errors", 0) >= 1
        elif cat == "hallucination":
            passed = metrics.get("n_false", 0) >= 1
        elif cat == "paraphrase_invariance":
            min_s = c.get("expected_min_score")
            threshold = GATE1_PASS_PARAPHRASE if min_s is None else float(min_s)
            passed = float(metrics["vi_crimson_judge"]) >= threshold
        elif cat == "normal_boilerplate_immunity":
            max_s = c.get("expected_max_score")
            threshold = 0.0 if max_s is None else float(max_s)
            passed = float(metrics["vi_crimson_judge"]) <= threshold
        elif cat == "fics_consistency_trap":
            if c.get("variant") == "contradiction_or_omit":
                passed = metrics.get("sig_error_count", 0) >= 1 or float(metrics["vi_crimson_judge"]) < 0.8
            else:
                passed = (
                    float(metrics["vi_crimson_judge"]) >= 0.8
                    and metrics.get("n_negation_flips", 0) == 0
                    and metrics.get("n_laterality_errors", 0) == 0
                )

        if passed:
            cat_ok[cat] += 1
        else:
            failures.append(
                {
                    "case_id": cid,
                    "category": cat,
                    "reason": "metric_mismatch",
                    "vi_crimson_judge": metrics.get("vi_crimson_judge"),
                    "n_negation_flips": metrics.get("n_negation_flips"),
                    "n_laterality_errors": metrics.get("n_laterality_errors"),
                    "n_false": metrics.get("n_false"),
                    "sig_error_count": metrics.get("sig_error_count"),
                }
            )

    mono_ok_pairs = 0
    mono_total_pairs = len(pair_scores)
    for pid, sc in pair_scores.items():
        s1 = sc.get("drop_tier1")
        s3 = sc.get("drop_tier3")
        if s1 is not None and s3 is not None and s1 < s3:
            mono_ok_pairs += 1
            cat_ok["severity_monotonicity"] = cat_ok.get("severity_monotonicity", 0) + 2
        else:
            failures.append(
                {
                    "case_id": pid,
                    "category": "severity_monotonicity",
                    "reason": "parse_error_or_non_monotonic",
                    "drop_tier1": s1,
                    "drop_tier3": s3,
                }
            )

    num_cases = sum(cat_tot.values())
    json_valid_rate = round(json_valid / max(1, num_cases), 4)
    cat_acc = {k: round(cat_ok.get(k, 0) / cat_tot[k], 4) for k in sorted(cat_tot)}
    overall = round(sum(cat_ok.values()) / max(1, num_cases), 4)
    min_cat = min(cat_acc.values()) if cat_acc else 0.0
    mono_acc = round(mono_ok_pairs / max(1, mono_total_pairs), 4)
    para_acc = cat_acc.get("paraphrase_invariance", 0.0)

    is_pass = (
        overall >= GATE1_PASS_OVERALL
        and min_cat >= GATE1_PASS_MIN_CAT
        and mono_acc == 1.0
        and para_acc >= GATE1_PASS_PARAPHRASE
        and json_valid_rate >= GATE1_PASS_JSON_VALID
    )
    return {
        "evaluator": evaluator_name,
        "num_cases": num_cases,
        "json_valid_count": json_valid,
        "json_valid_rate": json_valid_rate,
        "overall_accuracy": overall,
        "min_category_accuracy": min_cat,
        "severity_monotonicity": mono_acc,
        "paraphrase_invariance": para_acc,
        "category_accuracy": cat_acc,
        "gate_pass": is_pass,
        "failures": failures,
    }


def compute_self_preference_bias_delta(
    qwen_on_qwen: float,
    qwen_on_other: float,
    cross_on_qwen: float,
    cross_on_other: float,
) -> dict[str, Any]:
    """Compute Δ_self = (Qwen(Qwen) - Qwen(Other)) - (CrossFam(Qwen) - CrossFam(Other))."""
    gap_qwen_judge = qwen_on_qwen - qwen_on_other
    gap_cross_judge = cross_on_qwen - cross_on_other
    delta = gap_qwen_judge - gap_cross_judge
    return {
        "qwen_judge_gap": round(gap_qwen_judge, 4),
        "cross_family_judge_gap": round(gap_cross_judge, 4),
        "self_preference_bias_delta": round(delta, 4),
        "interpretation": (
            "Same-family bias favors Qwen3.5" if delta > 0.02 else
            ("Same-family bias penalizes Qwen3.5" if delta < -0.02 else "Negligible self-preference bias")
        ),
    }


def _resolve_pad_token_id(tokenizer: Any) -> int | None:
    """Safely resolve a scalar pad_token_id even when eos_token_id is a list/tuple."""
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is not None:
        return int(pad_id)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, (list, tuple)):
        return int(eos_id[0]) if eos_id else None
    if eos_id is not None:
        return int(eos_id)
    return None


def run_gpu_judge(
    input_path: str | Path,
    output_path: str | Path,
    model_dir: str | Path,
    prompt_path: str | Path | None = None,
    max_new_tokens: int = 768,
    limit: int | None = None,
    load_in_4bit: bool = False,
    resume: bool = False,
) -> None:
    """Run local LLM judge on GPU (requires torch + transformers inside qwen35_env)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = read_jsonl(input_path)
    if limit is not None:
        rows = rows[:limit]

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing_rows: list[dict[str, Any]] = []
    seen_ids: set[Any] = set()
    if resume and out_path.exists():
        existing_rows = read_jsonl(out_path)
        for er in existing_rows:
            eid = er.get("id")
            if eid is not None:
                seen_ids.add(eid)
        print(f"[tier2_judge] Resuming from {out_path} ({len(existing_rows)} existing rows)")

    pending_rows = [r for r in rows if r.get("case_id", r.get("sample_idx")) not in seen_ids]
    if not pending_rows:
        valid_existing = sum(1 for r in existing_rows if r.get("parsed") is not None)
        total_existing = len(existing_rows)
        pct = (100.0 * valid_existing / total_existing) if total_existing else 0.0
        print(f"[tier2_judge] Nothing new to run ({valid_existing}/{total_existing} = {pct:.2f}% valid JSON) -> {out_path}")
        return

    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    tokenizer_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if "mistral" in str(model_dir).lower():
        tokenizer_kwargs["fix_mistral_regex"] = True
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), **tokenizer_kwargs)
    except TypeError:
        tokenizer_kwargs.pop("fix_mistral_regex", None)
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), **tokenizer_kwargs)

    # Detect pre-quantized repos (e.g., *-bnb-4bit / *-awq) to avoid overriding config.json
    cfg_path = Path(model_dir) / "config.json"
    is_prequantized = False
    if cfg_path.exists():
        try:
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
            is_prequantized = bool(cfg_data.get("quantization_config"))
        except (OSError, json.JSONDecodeError):
            is_prequantized = False

    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "trust_remote_code": True,
    }
    if load_in_4bit and not is_prequantized:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    elif not is_prequantized:
        load_kwargs["dtype"] = torch.bfloat16

    try:
        model = AutoModelForCausalLM.from_pretrained(str(model_dir), **load_kwargs)
    except TypeError:
        if "dtype" in load_kwargs:
            load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(str(model_dir), **load_kwargs)
    model.eval()
    pad_token_id = _resolve_pad_token_id(tokenizer)

    mode = "a" if (resume and out_path.exists()) else "w"
    new_valid = 0
    new_count = 0
    with out_path.open(mode, encoding="utf-8") as fout:
        for row in pending_rows:
            ref_txt = row.get("ref_text") or row.get("ref_impressions") or row.get("ref_findings") or ""
            pred_txt = row.get("pred_text") or row.get("gen_impressions") or row.get("gen_findings") or ""
            messages = format_judge_messages(
                ref_text=ref_txt,
                pred_text=pred_txt,
                age=row.get("age"),
                sex=row.get("sex"),
                view=row.get("view", "PA"),
                prompt_path=prompt_path,
            )
            prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt_str, return_tensors="pt").to(model.device)
            gen_kwargs: dict[str, Any] = {
                "do_sample": False,
                "max_new_tokens": max_new_tokens,
            }
            if pad_token_id is not None:
                gen_kwargs["pad_token_id"] = pad_token_id
            with torch.inference_mode():
                out_ids = model.generate(**inputs, **gen_kwargs)
            gen_tokens = out_ids[0][inputs["input_ids"].shape[1] :]
            raw_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
            parsed = extract_json_object(raw_text)
            metrics = compute_judge_metrics_from_json(parsed) if parsed else {"parse_error": True}
            record = {
                "id": row.get("case_id", row.get("sample_idx")),
                "category": row.get("category"),
                "parsed": parsed,
                "metrics": metrics,
                "raw_output": raw_text if not parsed else None,
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()
            new_count += 1
            if parsed is not None:
                new_valid += 1

    elapsed = time.perf_counter() - t0
    prior_valid = sum(1 for r in existing_rows if r.get("parsed") is not None) if resume else 0
    total_rows = (len(existing_rows) if resume else 0) + new_count
    total_valid = prior_valid + new_valid
    valid_pct = (100.0 * total_valid / total_rows) if total_rows else 0.0
    vram_str = ""
    if torch.cuda.is_available():
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        vram_str = f" | peak_vram={peak_gb:.2f}GB"
    print(
        f"[tier2_judge] Wrote {new_count} new judgments "
        f"(total {total_valid}/{total_rows} = {valid_pct:.2f}% valid JSON | elapsed={elapsed:.1f}s{vram_str}) "
        f"-> {out_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier 2 Cross-Family Clinical Judge")
    parser.add_argument("--input", help="Input unified JSONL or val_viradjudge_160.jsonl")
    parser.add_argument("--output", help="Output tier2_<judge>.jsonl (or report JSON) path")
    parser.add_argument("--model-dir", help="Local scratch path to quantized 4-bit judge weights")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--load-in-4bit", action="store_true", help="Load model with NF4 4-bit BitsAndBytesConfig")
    parser.add_argument("--resume", action="store_true", help="Resume by skipping IDs already in --output")
    parser.add_argument("--score-radjudge", default=None, help="Path to val_viradjudge_160.jsonl for Gate 1 scoring")
    parser.add_argument("--predictions", default=None, help="Path to tier2_<judge>.jsonl for Gate 1 scoring")
    parser.add_argument("--evaluator-name", default="tier2_judge", help="Label for Gate 1 report JSON")
    parser.add_argument("--dry-run-parse", default=None, help="CPU test: parse a raw JSON response string and compute metrics")
    parser.add_argument("--compute-bias-delta", action="store_true", help="Compute Δ_self from 4 summary mean scores")
    parser.add_argument("--qwen-on-qwen", type=float)
    parser.add_argument("--qwen-on-other", type=float)
    parser.add_argument("--cross-on-qwen", type=float)
    parser.add_argument("--cross-on-other", type=float)
    args = parser.parse_args()

    if args.dry_run_parse:
        parsed = extract_json_object(args.dry_run_parse)
        metrics = compute_judge_metrics_from_json(parsed) if parsed else {"parse_error": True}
        print(json.dumps({"parsed": parsed, "metrics": metrics}, ensure_ascii=False, indent=2))
        return

    if args.score_radjudge:
        if not args.predictions:
            parser.error("--predictions is required with --score-radjudge.")
        cases = read_jsonl(args.score_radjudge)
        preds = read_jsonl(args.predictions)
        report = score_tier2_on_radjudge(cases, preds, evaluator_name=args.evaluator_name)
        if args.output:
            save_json(report, args.output)
        print(
            f"[tier2_judge] Gate1 PASS={report['gate_pass']} | json_valid={report['json_valid_rate']:.4f} "
            f"| overall={report['overall_accuracy']:.4f} | min_cat={report['min_category_accuracy']:.4f} "
            f"| mono={report['severity_monotonicity']:.4f} | para={report['paraphrase_invariance']:.4f}"
        )
        return

    if args.compute_bias_delta:
        rep = compute_self_preference_bias_delta(
            args.qwen_on_qwen, args.qwen_on_other, args.cross_on_qwen, args.cross_on_other
        )
        if args.output:
            save_json(rep, args.output)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return

    if not args.input or not args.output or not args.model_dir:
        parser.error("--input, --output, and --model-dir are required for GPU judge inference.")
    run_gpu_judge(
        args.input,
        args.output,
        args.model_dir,
        args.prompt,
        args.max_new_tokens,
        args.limit,
        load_in_4bit=args.load_in_4bit,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
