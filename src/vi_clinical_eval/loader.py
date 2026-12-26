"""Universal loader converting ViX-Ray model predictions.jsonl into unified_prediction.jsonl."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .contracts import UnifiedRecord, read_jsonl, write_jsonl


def _extract_meta(row: dict[str, Any], meta_map: dict[int, dict[str, Any]] | None) -> tuple[int | None, str | None, str]:
    idx = int(row.get("sample_idx", row.get("index", 0)))
    age = row.get("age")
    sex = row.get("sex", row.get("gender"))
    view = row.get("view")
    if meta_map and idx in meta_map:
        m = meta_map[idx]
        if age in (None, ""):
            age = m.get("age", m.get("Ages"))
        if sex in (None, ""):
            sex = m.get("sex", m.get("gender"))
        if view in (None, ""):
            view = m.get("view")
    age_int: int | None = None
    if age not in (None, ""):
        try:
            age_int = int(float(str(age).strip()))
        except ValueError:
            age_int = None
    sex_str = str(sex).strip().lower() if sex not in (None, "") else None
    view_str = str(view).strip() if view not in (None, "") else "PA"
    return age_int, sex_str, view_str


def convert_predictions(
    input_path: str | Path,
    model: str,
    stage: int,
    split: str,
    metadata_path: str | Path | None = None,
) -> list[UnifiedRecord]:
    raw_rows = read_jsonl(input_path)
    meta_map: dict[int, dict[str, Any]] | None = None
    if metadata_path:
        meta_map = {}
        for m in read_jsonl(metadata_path):
            mid = int(m.get("sample_idx", m.get("index", len(meta_map))))
            meta_map[mid] = m

    records: list[UnifiedRecord] = []
    for i, row in enumerate(raw_rows):
        sample_idx = int(row.get("sample_idx", row.get("index", i)))
        refs = row.get("references") or {}
        gens = row.get("generated") or {}
        task = str(row.get("task", "")).lower()

        ref_f = refs.get("findings") or row.get("ref_findings")
        gen_f = gens.get("findings") or row.get("gen_findings")
        ref_i = refs.get("impressions") or row.get("ref_impressions")
        gen_i = gens.get("impressions") or row.get("gen_impressions")

        # Handle flat legacy InternVL format if present
        if ref_f is None and ref_i is None and "reference" in row:
            if stage == 1 or "finding" in task:
                ref_f = row.get("reference")
                gen_f = row.get("prediction", row.get("generated"))
            else:
                ref_i = row.get("reference")
                gen_i = row.get("prediction", row.get("generated"))

        age, sex, view = _extract_meta(row, meta_map)
        records.append(
            UnifiedRecord(
                sample_idx=sample_idx,
                model=model,
                stage=stage,
                split=split,
                age=age,
                sex=sex,
                view=view,
                ref_findings=ref_f if isinstance(ref_f, str) else None,
                gen_findings=gen_f if isinstance(gen_f, str) else None,
                ref_impressions=ref_i if isinstance(ref_i, str) else None,
                gen_impressions=gen_i if isinstance(gen_i, str) else None,
                status=str(row.get("status", "ok")),
            )
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert predictions.jsonl to unified_prediction.jsonl")
    parser.add_argument("--input", required=True, help="Path to predictions.jsonl or detailed_predictions.jsonl")
    parser.add_argument("--model", required=True, help="Model tag, e.g. qwen35_4b or internvl25_1b")
    parser.add_argument("--stage", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--split", required=True, choices=["train", "val", "test"])
    parser.add_argument("--metadata", default=None, help="Optional metadata JSONL with age/sex/view")
    parser.add_argument("--output", required=True, help="Output unified_prediction.jsonl path")
    args = parser.parse_args()

    records = convert_predictions(
        input_path=args.input,
        model=args.model,
        stage=args.stage,
        split=args.split,
        metadata_path=args.metadata,
    )
    n = write_jsonl((r.to_dict() for r in records), args.output)
    print(f"[loader] Wrote {n} unified records -> {args.output}")


if __name__ == "__main__":
    main()
