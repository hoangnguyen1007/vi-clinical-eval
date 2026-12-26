"""Translate-to-English SOTA Baseline Harness (Track 2 / optional Day 2).

Compares Native Vietnamese Vi-Clinical-Eval v2.0 against Translate(Vi->En) +
English SOTA metrics (MedGemma-CRIMSON-4B, GREEN-7B, RaTEScore).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .contracts import read_jsonl, write_jsonl

TRANSLATION_SYSTEM_PROMPT = (
    "Translate the Vietnamese chest X-ray radiology report into precise clinical English. "
    "PRESERVE every negation ('không to' -> 'not enlarged', 'không thấy' -> 'no evidence of'), "
    "every laterality ('phải' -> 'right', 'trái' -> 'left', 'hai bên' -> 'bilateral'), "
    "and certainty nuance ('nghĩ nhiều đến' -> 'most suggestive of', 'nghi ngờ/theo dõi' -> 'suspected', "
    "'chưa loại trừ' -> 'cannot rule out'). Do NOT treat 'đám mờ không đều' as negation; "
    "translate it as 'patchy/inhomogeneous opacity'. Output English text only."
)


def translate_jsonl_local(
    input_path: str | Path,
    output_path: str | Path,
    model_dir: str | Path,
    limit: int | None = None,
) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = read_jsonl(input_path)
    if limit is not None:
        rows = rows[:limit]

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.eval()

    def translate_one(vi_text: str) -> str:
        if not vi_text.strip():
            return ""
        msgs = [{"role": "system", "content": TRANSLATION_SYSTEM_PROMPT}, {"role": "user", "content": vi_text}]
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, do_sample=False, max_new_tokens=384, pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    translated: list[dict[str, Any]] = []
    for row in rows:
        ref_vi = row.get("ref_text") or row.get("ref_impressions") or row.get("ref_findings") or ""
        pred_vi = row.get("pred_text") or row.get("gen_impressions") or row.get("gen_findings") or ""
        translated.append(
            {
                "id": row.get("case_id", row.get("sample_idx")),
                "ref_vi": ref_vi,
                "pred_vi": pred_vi,
                "ref_en": translate_one(ref_vi),
                "pred_en": translate_one(pred_vi),
            }
        )
    n = write_jsonl(translated, output_path)
    print(f"[translate_baseline] Translated {n} pairs -> {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate Vi->En for English SOTA baseline comparison")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    translate_jsonl_local(args.input, args.output, args.model_dir, args.limit)


if __name__ == "__main__":
    main()
