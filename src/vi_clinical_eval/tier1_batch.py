"""Batch CPU runner for Tier 1 Vi-Clinical-Eval v2.0 across multiple models/stages.

Pure Python 3.10+ stdlib. Enforces Zero Test Leakage unless `--allow-frozen-test` is passed.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from .contracts import assert_no_test_split, load_json, save_json, write_jsonl
from .loader import convert_predictions
from .tier1_extractor import Tier1Extractor

SUMMARY_COLUMNS = [
    "run_name",
    "model",
    "stage",
    "split",
    "field",
    "num_samples",
    "vi_crimson_mean",
    "vi_crimson_ci95_lo",
    "vi_crimson_ci95_hi",
    "tier1_emergent_recall_micro",
    "tier1_emergent_recall_macro",
    "tier2_actionable_recall_micro",
    "tier2_actionable_recall_macro",
    "rare_macro_recall_5pct",
    "rare_macro_recall_2pct",
    "normal_specificity",
    "normal_ref_count",
    "explicit_normal_ref_count",
    "abn_precision_micro",
    "abn_recall_micro",
    "abn_f1_micro",
    "abn_f1_macro",
    "abn_f1_strict_lat_micro",
    "ner",
    "ler",
    "ler_denom",
    "uncertainty_alignment",
    "pcr",
    "unique_count",
    "unique_ratio",
    "top1_freq",
    "top3_freq",
    "jsd",
    "gt_unique_entities",
    "pred_unique_entities",
    "fics_v2",
    "fics_contradiction_rate",
    "fics_unsupported_rate",
    "fics_critical_omission_rate",
]


def _parse_run_spec(spec: str) -> dict[str, Any]:
    """Parse '<name>=<path>:<model>:<stage>:<field>' (handles Windows drive letters like D:\\...)."""
    if "=" not in spec:
        raise ValueError(f"Invalid --run spec (expected name=path:model:stage:field): {spec}")
    name, rhs = spec.split("=", 1)
    parts = rhs.rsplit(":", 3)
    if len(parts) != 4:
        raise ValueError(f"Invalid --run RHS (expected path:model:stage:field): {rhs}")
    path_str, model, stage_str, field = parts
    if field not in ("auto", "findings", "impressions"):
        raise ValueError(f"Invalid field '{field}' in --run {spec}")
    return {
        "name": name.strip(),
        "path": path_str.strip(),
        "model": model.strip(),
        "stage": int(stage_str.strip()),
        "field": field.strip(),
    }


def _flatten_row(spec: dict[str, Any], split: str, metrics: dict[str, Any]) -> dict[str, Any]:
    ci = metrics.get("vi_crimson_ci95") or [None, None]
    row: dict[str, Any] = {
        "run_name": spec["name"],
        "model": spec["model"],
        "stage": spec["stage"],
        "split": split,
        "field": spec["field"],
        "vi_crimson_ci95_lo": ci[0],
        "vi_crimson_ci95_hi": ci[1],
    }
    for col in SUMMARY_COLUMNS:
        if col not in row:
            row[col] = metrics.get(col)
    return row


def run_batch(
    runs: list[dict[str, Any]],
    split: str,
    output_dir: str | Path,
    metadata_path: str | Path | None = None,
    schema_path: str | Path | None = None,
    typo_map_path: str | Path | None = None,
    fics_rules_path: str | Path | None = None,
    allow_frozen_test: bool = False,
) -> dict[str, Any]:
    if not allow_frozen_test:
        assert_no_test_split(split, context="tier1_batch (pass --allow-frozen-test after v2.0-frozen)")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    extractor = Tier1Extractor(
        schema_path=schema_path,
        typo_map_path=typo_map_path,
        fics_rules_path=fics_rules_path,
    )

    summary_rows: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}

    for spec in runs:
        p = Path(spec["path"])
        if not p.exists():
            print(f"[tier1_batch] SKIP missing file for {spec['name']}: {p}")
            continue
        records = convert_predictions(
            input_path=p,
            model=spec["model"],
            stage=spec["stage"],
            split=split,
            metadata_path=metadata_path,
        )
        metrics, per_sample = extractor.evaluate_records(records, field=spec["field"])
        run_dir = out_dir / spec["name"]
        save_json(metrics, run_dir / "tier1_metrics.json")
        write_jsonl(per_sample, run_dir / "tier1_per_sample.jsonl")

        flat = _flatten_row(spec, split, metrics)
        summary_rows.append(flat)
        by_name[spec["name"]] = flat
        print(
            f"[tier1_batch] {spec['name']}: n={metrics['num_samples']} | "
            f"Vi-CRIMSON={metrics['vi_crimson_mean']:.4f} {metrics['vi_crimson_ci95']} | "
            f"T1_Rec={metrics['tier1_emergent_recall_micro']:.4f} | "
            f"Rare5={metrics['rare_macro_recall_5pct']:.4f} | "
            f"AbnF1={metrics['abn_f1_micro']:.4f} (macro={metrics['abn_f1_macro']:.4f}) | "
            f"NER={metrics['ner']:.4f} | LER={metrics['ler']:.4f} (den={metrics['ler_denom']}) | "
            f"PCR={metrics['pcr']:.4f} | JSD={metrics['jsd']:.4f}"
        )

    csv_path = out_dir / "tier1_summary_all.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(summary_rows)

    comparisons: dict[str, Any] = {}
    for model_tag in sorted({r["model"] for r in summary_rows}):
        imp_s2 = next((r for r in summary_rows if r["model"] == model_tag and r["stage"] == 2 and r["field"] in ("impressions", "auto")), None)
        imp_s3 = next((r for r in summary_rows if r["model"] == model_tag and r["stage"] == 3 and r["field"] in ("impressions", "auto")), None)
        if imp_s2 and imp_s3:
            comparisons[f"{model_tag}_S3_minus_S2_impressions"] = {
                "delta_vi_crimson": round(imp_s3["vi_crimson_mean"] - imp_s2["vi_crimson_mean"], 4),
                "delta_pcr": round(imp_s3["pcr"] - imp_s2["pcr"], 4),
                "delta_jsd": round(imp_s3["jsd"] - imp_s2["jsd"], 4),
                "delta_unique_count": imp_s3["unique_count"] - imp_s2["unique_count"],
                "s2_top1_freq": imp_s2["top1_freq"],
                "s3_top1_freq": imp_s3["top1_freq"],
            }
        fnd_s1 = next((r for r in summary_rows if r["model"] == model_tag and r["stage"] == 1 and r["field"] in ("findings", "auto")), None)
        fnd_s3 = next((r for r in summary_rows if r["model"] == model_tag and r["stage"] == 3 and r["field"] == "findings"), None)
        if fnd_s1 and fnd_s3:
            comparisons[f"{model_tag}_S3_minus_S1_findings"] = {
                "delta_vi_crimson": round(fnd_s3["vi_crimson_mean"] - fnd_s1["vi_crimson_mean"], 4),
                "delta_t1_recall_micro": round(fnd_s3["tier1_emergent_recall_micro"] - fnd_s1["tier1_emergent_recall_micro"], 4),
                "delta_abn_f1_macro": round(fnd_s3["abn_f1_macro"] - fnd_s1["abn_f1_macro"], 4),
                "delta_unique_count": fnd_s3["unique_count"] - fnd_s1["unique_count"],
            }

    payload = {
        "split": split,
        "allow_frozen_test": allow_frozen_test,
        "num_runs_completed": len(summary_rows),
        "runs": summary_rows,
        "comparisons": comparisons,
    }
    save_json(payload, out_dir / "tier1_summary_all.json")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch Tier 1 CPU runner across ViX-Ray models & stages")
    parser.add_argument("--manifest", default=None, help="JSON file listing run objects {name, path, model, stage, field}")
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        help="Repeatable run spec: <name>=<path>:<model>:<stage>:<field>",
    )
    parser.add_argument("--split", required=True, choices=["val", "test"])
    parser.add_argument("--allow-frozen-test", action="store_true", help="Required only after v2.0-frozen tag")
    parser.add_argument("--metadata", default=None, help="Optional metadata JSONL (age, sex, view)")
    parser.add_argument("--schema", default=None)
    parser.add_argument("--typo-map", default=None)
    parser.add_argument("--fics-rules", default=None)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    runs: list[dict[str, Any]] = []
    if args.manifest:
        data = load_json(args.manifest)
        runs.extend(data if isinstance(data, list) else data.get("runs", []))
    for spec in args.run:
        runs.append(_parse_run_spec(spec))
    if not runs:
        raise ValueError("Provide at least one --run or --manifest entry.")

    run_batch(
        runs=runs,
        split=args.split,
        output_dir=args.output_dir,
        metadata_path=args.metadata,
        schema_path=args.schema,
        typo_map_path=args.typo_map,
        fics_rules_path=args.fics_rules,
        allow_frozen_test=args.allow_frozen_test,
    )


if __name__ == "__main__":
    main()
