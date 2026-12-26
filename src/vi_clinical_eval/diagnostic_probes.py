"""Three Diagnostic Probes for ViX-Ray VLMs (Slot 3 on UIT HPC, zero training required):

  1. blind-image:       Blank (all-black) & shuffled cross-patient image -> Δ_vis
  2. s1-to-s3-hybrid:   Feed S1 generated Findings into S3 Turn 2 (Impressions)
  3. oracle-cascade:    Feed Oracle GT Findings into S3 Turn 2 (error cascade upper bound)
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

from .contracts import UnifiedRecord, read_jsonl, save_json, write_jsonl
from .tier1_extractor import Tier1Extractor

SYSTEM_PROMPT = "Bạn là trợ lý bác sĩ"


def _make_derangement(n: int, seed: int = 42) -> list[int]:
    """Return a deterministic index permutation where perm[i] != i for all i."""
    if n <= 1:
        return list(range(n))
    rng = random.Random(seed)
    idx = list(range(n))
    while True:
        rng.shuffle(idx)
        if all(idx[i] != i for i in range(n)):
            return idx


def _load_vlm(model_dir: str, min_pixels: int = 200704, max_pixels: int = 401408):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_dir, min_pixels=min_pixels, max_pixels=max_pixels)
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    return model, processor


def _generate_one(model, processor, messages: list[dict[str, Any]], images: list[Any], max_new_tokens: int = 256) -> str:
    import torch

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = processor(text=[text], images=images, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(
            **inputs, do_sample=False, repetition_penalty=1.0, no_repeat_ngram_size=0, max_new_tokens=max_new_tokens
        )
    gen_ids = out[0][inputs["input_ids"].shape[1] :]
    return processor.decode(gen_ids, skip_special_tokens=True).strip()


def run_blind_image_probe(args: argparse.Namespace) -> None:
    import datasets
    from PIL import Image

    ds = datasets.load_dataset(args.dataset_id, split=args.split, cache_dir=args.cache_dir)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))

    model, processor = _load_vlm(args.model_dir, args.min_pixels, args.max_pixels)
    n = len(ds)
    perm = _make_derangement(n, seed=args.seed)
    records_out: list[UnifiedRecord] = []

    for i in range(n):
        row = ds[i]
        real_img = row["image"].convert("RGB")
        if args.perturb == "blank":
            img = Image.new("RGB", real_img.size, color=(0, 0, 0))
        else:
            img = ds[perm[i]]["image"].convert("RGB")

        age = row.get("age", "")
        sex = row.get("gender", row.get("sex", ""))
        user_txt = f"Ảnh chụp X-ray PA (Chụp Xquang tim phổi thẳng) bệnh nhân {sex}, {age} tuổi. Cho biết bệnh nhân bị gì?"
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_txt}]},
        ]
        pred = _generate_one(model, processor, messages, [img], max_new_tokens=args.max_new_tokens)
        records_out.append(
            UnifiedRecord(
                sample_idx=i,
                model=f"{args.model_tag}_{args.perturb}",
                stage=args.stage,
                split=args.split,
                age=int(age) if str(age).isdigit() else None,
                sex=str(sex) if sex else None,
                ref_findings=row.get("findings") if args.stage == 1 else None,
                gen_findings=pred if args.stage == 1 else None,
                ref_impressions=row.get("impressions") if args.stage != 1 else None,
                gen_impressions=pred if args.stage != 1 else None,
            )
        )

    out_dir = Path(args.output_dir)
    write_jsonl((r.to_dict() for r in records_out), out_dir / f"blind_{args.perturb}_preds.jsonl")
    ext = Tier1Extractor()
    metrics, _ = ext.evaluate_records(records_out)
    payload: dict[str, Any] = {"probe": "blind_image", "perturb": args.perturb, "metrics": metrics}
    if args.real_metrics_json and Path(args.real_metrics_json).exists():
        import json

        real_m = json.loads(Path(args.real_metrics_json).read_text(encoding="utf-8"))
        payload["delta_vis"] = {
            "vi_crimson": round(real_m["vi_crimson_mean"] - metrics["vi_crimson_mean"], 4),
            "tier1_emergent_recall": round(
                real_m["tier1_emergent_recall_micro"] - metrics["tier1_emergent_recall_micro"], 4
            ),
            "abn_f1_micro": round(real_m["abn_f1_micro"] - metrics["abn_f1_micro"], 4),
        }
    save_json(payload, out_dir / f"probe_blind_image_{args.perturb}.json")
    print(f"[probe:blind-image] perturb={args.perturb} | Vi-CRIMSON={metrics['vi_crimson_mean']:.4f}")


def run_s3_turn2_cascade(args: argparse.Namespace, mode: str) -> None:
    """Run Stage 3 Turn 2 conditioned on either S1 generated Findings or Oracle GT Findings."""
    import datasets

    ds = datasets.load_dataset(args.dataset_id, split=args.split, cache_dir=args.cache_dir)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))

    s1_map: dict[int, str] = {}
    if mode == "s1_hybrid":
        for rec in read_jsonl(args.s1_unified):
            s1_map[int(rec["sample_idx"])] = rec.get("gen_findings") or ""

    model, processor = _load_vlm(args.model_dir, args.min_pixels, args.max_pixels)
    records_out: list[UnifiedRecord] = []
    for i in range(len(ds)):
        row = ds[i]
        img = row["image"].convert("RGB")
        age = row.get("age", "")
        sex = row.get("gender", row.get("sex", ""))
        turn1_findings = s1_map.get(i, "") if mode == "s1_hybrid" else (row.get("findings") or "")
        user_t1 = f"Ảnh chụp X-ray PA (Chụp Xquang tim phổi thẳng) bệnh nhân {sex}, {age} tuổi. Cho biết bệnh nhân bị gì?"
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_t1}]},
            {"role": "assistant", "content": turn1_findings},
            {"role": "user", "content": "Kết luận bệnh nhân bị gì?"},
        ]
        pred_imp = _generate_one(model, processor, messages, [img], max_new_tokens=args.max_new_tokens)
        records_out.append(
            UnifiedRecord(
                sample_idx=i,
                model=f"qwen35_s3_{mode}",
                stage=3,
                split=args.split,
                age=int(age) if str(age).isdigit() else None,
                sex=str(sex) if sex else None,
                ref_findings=row.get("findings"),
                gen_findings=turn1_findings,
                ref_impressions=row.get("impressions"),
                gen_impressions=pred_imp,
            )
        )

    out_dir = Path(args.output_dir)
    fname = "probe_s1_to_s3_hybrid.json" if mode == "s1_hybrid" else "probe_stage3_cascade.json"
    write_jsonl((r.to_dict() for r in records_out), out_dir / f"{mode}_preds.jsonl")
    ext = Tier1Extractor()
    metrics, _ = ext.evaluate_records(records_out, field="impressions")
    save_json({"probe": mode, "metrics": metrics}, out_dir / fname)
    print(f"[probe:{mode}] Vi-CRIMSON={metrics['vi_crimson_mean']:.4f} | FICS_v2={metrics.get('fics_v2')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnostic Probes for ViX-Ray VLMs")
    sub = parser.add_subparsers(dest="probe", required=True)

    for name in ("blind-image", "s1-to-s3-hybrid", "oracle-cascade"):
        p = sub.add_parser(name)
        p.add_argument("--model-dir", required=True)
        p.add_argument("--dataset-id", default="MilitaryHospital175/VNMedical_bv175")
        p.add_argument("--cache-dir", required=True)
        p.add_argument("--split", default="val", choices=["val", "test"])
        p.add_argument("--output-dir", required=True)
        p.add_argument("--min-pixels", type=int, default=200704)
        p.add_argument("--max-pixels", type=int, default=401408)
        p.add_argument("--max-new-tokens", type=int, default=256)
        p.add_argument("--limit", type=int, default=None)
        if name == "blind-image":
            p.add_argument("--model-tag", default="qwen35_4b")
            p.add_argument("--stage", type=int, default=2, choices=[1, 2, 3])
            p.add_argument("--perturb", default="shuffled", choices=["blank", "shuffled"])
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--real-metrics-json", default=None)
        elif name == "s1-to-s3-hybrid":
            p.add_argument("--s1-unified", required=True, help="S1 unified_prediction.jsonl containing gen_findings")

    args = parser.parse_args()
    if args.probe == "blind-image":
        run_blind_image_probe(args)
    elif args.probe == "s1-to-s3-hybrid":
        run_s3_turn2_cascade(args, mode="s1_hybrid")
    else:
        run_s3_turn2_cascade(args, mode="oracle_cascade")


if __name__ == "__main__":
    main()
