"""Tier 2 Cross-Family Clinical Judge Panel (MedGemma-27B / Mistral-Small-24B / Qwen3.5-27B control).

CPU helpers (JSON parsing, Python-side Vi-CRIMSON_Judge, Self-Preference Bias Δ_self) use stdlib only.
GPU inference imports torch & transformers lazily inside run_gpu_judge().
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from .contracts import default_config_dir, read_jsonl, save_json, write_jsonl

SEVERITY_WEIGHTS = {
    "tier1_urgent": 1.0,
    "tier2_actionable": 0.5,
    "tier3_non_actionable": 0.25,
    "tier4_normal": 0.0,
}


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
    user_txt = user_tpl.format(
        age="unknown" if age is None else age,
        age_json="null" if age is None else age,
        sex=sex or "unknown",
        view=view or "PA",
        ref_text=ref_text,
        pred_text=pred_text,
    )
    return [{"role": "system", "content": sys_txt}, {"role": "user", "content": user_txt}]


def extract_json_object(raw_output: str) -> dict[str, Any] | None:
    """Robustly extract the first valid JSON object from an LLM response."""
    if not raw_output:
        return None
    s = raw_output.strip()
    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, flags=re.DOTALL)
    if fence:
        s = fence.group(1).strip()
    else:
        start = s.find("{")
        end = s.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        s = s[start : end + 1]
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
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
    w_attr = sum(_item_weight(x) for x in lat_errs) + sum(_item_weight(x) for x in sev_errs)

    if not ref_facts:
        vi_crimson = 1.0 if not false_f else -min(1.0, w_false)
    else:
        num = w_match - alpha * w_attr - beta * w_neg - w_false
        den = w_ref + w_false
        vi_crimson = max(-1.0, min(1.0, num / den)) if den > 0 else 0.0

    p = len(matched) / len(pred_facts) if pred_facts else (1.0 if not ref_facts else 0.0)
    r = len(matched) / len(ref_facts) if ref_facts else (1.0 if not pred_facts else 0.0)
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


def run_gpu_judge(
    input_path: str | Path,
    output_path: str | Path,
    model_dir: str | Path,
    prompt_path: str | Path | None = None,
    max_new_tokens: int = 768,
    limit: int | None = None,
) -> None:
    """Run local 4-bit LLM judge on GPU (requires torch + transformers inside qwen35_env)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = read_jsonl(input_path)
    if limit is not None:
        rows = rows[:limit]

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    results: list[dict[str, Any]] = []
    for row in rows:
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
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                do_sample=False,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_tokens = out_ids[0][inputs["input_ids"].shape[1] :]
        raw_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        parsed = extract_json_object(raw_text)
        metrics = compute_judge_metrics_from_json(parsed) if parsed else {"parse_error": True}
        results.append(
            {
                "id": row.get("case_id", row.get("sample_idx")),
                "category": row.get("category"),
                "parsed": parsed,
                "metrics": metrics,
                "raw_output": raw_text if not parsed else None,
            }
        )

    n = write_jsonl(results, output_path)
    valid = sum(1 for r in results if r["parsed"] is not None)
    print(f"[tier2_judge] Wrote {n} judgments ({valid}/{n} valid JSON) -> {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier 2 Cross-Family Clinical Judge")
    parser.add_argument("--input", help="Input unified JSONL or val_viradjudge_160.jsonl")
    parser.add_argument("--output", help="Output tier2_<judge>.jsonl path")
    parser.add_argument("--model-dir", help="Local scratch path to quantized 4-bit judge weights")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--limit", type=int, default=None)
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
    run_gpu_judge(args.input, args.output, args.model_dir, args.prompt, args.max_new_tokens, args.limit)


if __name__ == "__main__":
    main()
