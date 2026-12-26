"""Generate 4 publication-grade 300 DPI figures for Vi-Clinical-Eval v2.0 report & slides.

Requires optional dependency: matplotlib>=3.8
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _read_summary_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def plot_all(summary_csv: str | Path, output_dir: str | Path, bias_json: str | Path | None = None) -> None:
    import matplotlib.pyplot as plt

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = _read_summary_csv(summary_csv)
    labels = [r["model_stage"] for r in rows]

    # Fig 1: ROUGE-L vs Vi-CRIMSON
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=300)
    x = list(range(len(labels)))
    rouge = [float(r.get("rougeL", 0)) for r in rows]
    vc = [float(r.get("vi_crimson_mean", 0)) * 100.0 for r in rows]
    w = 0.36
    ax.bar([i - w / 2 for i in x], rouge, width=w, color="#94A3B8", label="ROUGE-L (0–100)")
    ax.bar([i + w / 2 for i in x], vc, width=w, color="#0F766E", label="Vi-CRIMSON × 100 (−100 to 100)")
    ax.axhline(0, color="#334155", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("Score")
    ax.set_title("The 70-ROUGE Clinical Blindness Paradox: ROUGE-L vs Vi-CRIMSON", fontweight="bold")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig1_rouge_vs_vicrimson.png", dpi=300)
    plt.close(fig)

    # Fig 2: Mode Collapse (Unique Ratio) & Tier-1 Emergent Recall
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=300)
    uniq = [float(r.get("unique_ratio", 0)) * 100.0 for r in rows]
    t1 = [float(r.get("tier1_emergent_recall_micro", 0)) * 100.0 for r in rows]
    ax.bar([i - w / 2 for i in x], uniq, width=w, color="#0284C7", label="Unique Output Ratio (%)")
    ax.bar([i + w / 2 for i in x], t1, width=w, color="#DC2626", label="Tier-1 Emergent Recall (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Mode Collapse vs Tier-1 Urgent Pathology Recall", fontweight="bold")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig2_mode_collapse_and_t1_recall.png", dpi=300)
    plt.close(fig)

    # Fig 3: Optional Bias Delta summary chart
    if bias_json and Path(bias_json).exists():
        b = json.loads(Path(bias_json).read_text(encoding="utf-8"))
        fig, ax = plt.subplots(figsize=(5.6, 3.8), dpi=300)
        cats = ["Qwen Judge Gap", "Cross-Family Gap", "Δ_self (Bias)"]
        vals = [b["qwen_judge_gap"], b["cross_family_judge_gap"], b["self_preference_bias_delta"]]
        colors = ["#64748B", "#0F766E", "#D97706"]
        ax.bar(cats, vals, color=colors, width=0.52)
        ax.axhline(0, color="#334155", linewidth=0.9)
        ax.set_title("Self-Preference Bias Audit (Δ_self)", fontweight="bold")
        fig.tight_layout()
        fig.savefig(out / "fig4_bias_delta.png", dpi=300)
        plt.close(fig)

    print(f"[plot_report] Saved figures -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 300 DPI report figures")
    parser.add_argument("--summary-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bias-json", default=None)
    args = parser.parse_args()
    plot_all(args.summary_csv, args.output_dir, args.bias_json)


if __name__ == "__main__":
    main()
