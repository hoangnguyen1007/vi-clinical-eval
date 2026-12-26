"""Aggregate Tier 1, Tier 2 Cross-Family Judges, lexical baselines & Δ_self into summary_all_models.csv.

Pure Python 3.10+ stdlib. Enforces Zero Test Leakage unless `--allow-frozen-test` is passed.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from .contracts import assert_no_test_split, load_json, read_jsonl

MASTER_COLUMNS = [
    "run_name",
    "model",
    "stage",
    "split",
    "field",
    "num_samples",
    "rouge_1",
    "rouge_2",
    "rouge_l",
    "bleu_4",
    "vi_crimson_mean",
    "vi_crimson_ci95_lo",
    "vi_crimson_ci95_hi",
    "tier1_emergent_recall_micro",
    "rare_macro_recall_5pct",
    "rare_macro_recall_2pct",
    "normal_specificity",
    "abn_f1_micro",
    "abn_f1_macro",
    "ner",
    "ler",
    "ler_denom",
    "pcr",
    "top1_freq",
    "jsd",
    "fics_v2",
    "mistral_vi_crimson_judge",
    "mistral_abn_fact_f1",
    "mistral_sig_error_mean",
    "mistral_json_valid_rate",
    "medgemma_vi_crimson_judge",
    "medgemma_abn_fact_f1",
    "medgemma_sig_error_mean",
    "medgemma_json_valid_rate",
    "qwen_ctrl_vi_crimson_judge",
    "qwen_ctrl_json_valid_rate",
    "self_preference_bias_delta",
]


def summarize_tier2_jsonl(path: str | Path) -> dict[str, Any]:
    """Compute deterministic mean summary stats from a tier2_<judge>.jsonl file."""
    rows = read_jsonl(path)
    total = len(rows)
    if total == 0:
        return {
            "num_rows": 0,
            "json_valid_rate": 0.0,
            "vi_crimson_judge_mean": None,
            "abn_fact_f1_mean": None,
            "sig_error_mean": None,
        }

    valid_metrics: list[dict[str, Any]] = []
    for row in rows:
        parsed = row.get("parsed")
        metrics = row.get("metrics")
        if isinstance(parsed, dict) and isinstance(metrics, dict) and not metrics.get("parse_error"):
            valid_metrics.append(metrics)

    n_valid = len(valid_metrics)
    if n_valid == 0:
        return {
            "num_rows": total,
            "json_valid_rate": 0.0,
            "vi_crimson_judge_mean": None,
            "abn_fact_f1_mean": None,
            "sig_error_mean": None,
        }

    return {
        "num_rows": total,
        "json_valid_rate": round(n_valid / total, 4),
        "vi_crimson_judge_mean": round(sum(float(m["vi_crimson_judge"]) for m in valid_metrics) / n_valid, 4),
        "abn_fact_f1_mean": round(sum(float(m["abn_fact_f1"]) for m in valid_metrics) / n_valid, 4),
        "sig_error_mean": round(sum(float(m["sig_error_count"]) for m in valid_metrics) / n_valid, 4),
    }


def _parse_kv_path(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Expected '<run_name>=<path>', got: {spec}")
    name, p = spec.split("=", 1)
    return name.strip(), Path(p.strip())


def build_master_rows(
    split: str,
    tier1_summary_json: str | Path | None = None,
    tier1_runs: list[tuple[str, Path]] | None = None,
    mistral_runs: list[tuple[str, Path]] | None = None,
    medgemma_runs: list[tuple[str, Path]] | None = None,
    qwen_ctrl_runs: list[tuple[str, Path]] | None = None,
    lexical_json: str | Path | None = None,
    bias_delta_json: str | Path | None = None,
    allow_frozen_test: bool = False,
) -> list[dict[str, Any]]:
    if not allow_frozen_test:
        assert_no_test_split(split, context="summary_aggregator (pass --allow-frozen-test after v2.0-frozen)")

    rows_by_name: dict[str, dict[str, Any]] = {}

    def ensure_row(run_name: str) -> dict[str, Any]:
        if run_name not in rows_by_name:
            base = {col: None for col in MASTER_COLUMNS}
            base["run_name"] = run_name
            base["split"] = split
            rows_by_name[run_name] = base
        return rows_by_name[run_name]

    if tier1_summary_json and Path(tier1_summary_json).exists():
        data = load_json(tier1_summary_json)
        for r in data.get("runs", []):
            name = r["run_name"]
            dst = ensure_row(name)
            for col in MASTER_COLUMNS:
                if col in r and r[col] is not None:
                    dst[col] = r[col]

    for name, path in (tier1_runs or []):
        if not path.exists():
            continue
        m = load_json(path)
        dst = ensure_row(name)
        ci = m.get("vi_crimson_ci95") or [None, None]
        dst["vi_crimson_ci95_lo"] = ci[0]
        dst["vi_crimson_ci95_hi"] = ci[1]
        for col in MASTER_COLUMNS:
            if col in m and m[col] is not None:
                dst[col] = m[col]

    if lexical_json and Path(lexical_json).exists():
        lex = load_json(lexical_json)
        for name, scores in lex.items():
            dst = ensure_row(name)
            for k in ("rouge_1", "rouge_2", "rouge_l", "bleu_4"):
                if k in scores:
                    dst[k] = scores[k]

    for name, path in (mistral_runs or []):
        if not path.exists():
            continue
        s = summarize_tier2_jsonl(path)
        dst = ensure_row(name)
        dst["mistral_vi_crimson_judge"] = s["vi_crimson_judge_mean"]
        dst["mistral_abn_fact_f1"] = s["abn_fact_f1_mean"]
        dst["mistral_sig_error_mean"] = s["sig_error_mean"]
        dst["mistral_json_valid_rate"] = s["json_valid_rate"]

    for name, path in (medgemma_runs or []):
        if not path.exists():
            continue
        s = summarize_tier2_jsonl(path)
        dst = ensure_row(name)
        dst["medgemma_vi_crimson_judge"] = s["vi_crimson_judge_mean"]
        dst["medgemma_abn_fact_f1"] = s["abn_fact_f1_mean"]
        dst["medgemma_sig_error_mean"] = s["sig_error_mean"]
        dst["medgemma_json_valid_rate"] = s["json_valid_rate"]

    for name, path in (qwen_ctrl_runs or []):
        if not path.exists():
            continue
        s = summarize_tier2_jsonl(path)
        dst = ensure_row(name)
        dst["qwen_ctrl_vi_crimson_judge"] = s["vi_crimson_judge_mean"]
        dst["qwen_ctrl_json_valid_rate"] = s["json_valid_rate"]

    if bias_delta_json and Path(bias_delta_json).exists():
        bias = load_json(bias_delta_json)
        delta_val = bias.get("self_preference_bias_delta")
        for dst in rows_by_name.values():
            dst["self_preference_bias_delta"] = delta_val

    return [rows_by_name[k] for k in sorted(rows_by_name)]


def write_master_csv(rows: list[dict[str, Any]], output_csv: str | Path) -> Path:
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MASTER_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def _fmt(val: Any) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val)


def render_markdown_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        "Run",
        "ROUGE-L",
        "BLEU-4",
        "Vi-CRIMSON",
        "T1_Rec",
        "NER",
        "LER",
        "FICS",
        "Mistral_J",
        "MedGemma_J",
        "QwenCtrl_J",
        "Δ_self",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| :--- | " + " | ".join([":-:"] * (len(headers) - 1)) + " |",
    ]
    for r in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(r["run_name"]),
                    _fmt(r["rouge_l"]),
                    _fmt(r["bleu_4"]),
                    _fmt(r["vi_crimson_mean"]),
                    _fmt(r["tier1_emergent_recall_micro"]),
                    _fmt(r["ner"]),
                    _fmt(r["ler"]),
                    _fmt(r["fics_v2"]),
                    _fmt(r["mistral_vi_crimson_judge"]),
                    _fmt(r["medgemma_vi_crimson_judge"]),
                    _fmt(r["qwen_ctrl_vi_crimson_judge"]),
                    _fmt(r["self_preference_bias_delta"]),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Tier 1, Tier 2 Judges, ROUGE/BLEU & Δ_self into summary_all_models.csv")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--allow-frozen-test", action="store_true", help="Required only after v2.0-frozen tag")
    parser.add_argument("--tier1-summary-json", default=None, help="Path to tier1_summary_all.json from tier1_batch")
    parser.add_argument("--tier1-run", action="append", default=[], help="Repeatable: <run_name>=<tier1_metrics.json>")
    parser.add_argument("--mistral", action="append", default=[], help="Repeatable: <run_name>=<tier2_mistral.jsonl>")
    parser.add_argument("--medgemma", action="append", default=[], help="Repeatable: <run_name>=<tier2_medgemma.jsonl>")
    parser.add_argument("--qwen-ctrl", action="append", default=[], help="Repeatable: <run_name>=<tier2_qwen_ctrl.jsonl>")
    parser.add_argument("--lexical-json", default=None, help="Optional JSON mapping run_name -> {rouge_1,rouge_2,rouge_l,bleu_4}")
    parser.add_argument("--bias-delta-json", default=None, help="Optional bias_delta_report.json from --compute-bias-delta")
    parser.add_argument("--output-csv", required=True, help="Output summary_all_models.csv path")
    args = parser.parse_args()

    rows = build_master_rows(
        split=args.split,
        tier1_summary_json=args.tier1_summary_json,
        tier1_runs=[_parse_kv_path(s) for s in args.tier1_run],
        mistral_runs=[_parse_kv_path(s) for s in args.mistral],
        medgemma_runs=[_parse_kv_path(s) for s in args.medgemma],
        qwen_ctrl_runs=[_parse_kv_path(s) for s in args.qwen_ctrl],
        lexical_json=args.lexical_json,
        bias_delta_json=args.bias_delta_json,
        allow_frozen_test=args.allow_frozen_test,
    )
    out = write_master_csv(rows, args.output_csv)
    print(f"[summary_aggregator] Wrote {len(rows)} rows -> {out}")
    print(render_markdown_table(rows))


if __name__ == "__main__":
    main()
