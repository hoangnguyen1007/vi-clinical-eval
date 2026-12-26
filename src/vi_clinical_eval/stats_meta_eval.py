"""Pure-stdlib Meta-Evaluation Statistics (RadEval EMNLP 2025 compliant).

Implements:
  - krippendorff_alpha (nominal / ordinal / interval)
  - fleiss_kappa
  - kendall_tau_b (tie-aware)
  - blocked_kendall_tau_b (study-block bootstrap 95% CI)
  - pearson_r
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path
from typing import Any

from .contracts import save_json


def pearson_r(x: list[float], y: list[float]) -> float:
    n = len(x)
    if n < 2 or n != len(y):
        return 0.0
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    return round(num / (dx * dy), 4) if (dx > 0 and dy > 0) else 0.0


def kendall_tau_b(x: list[float], y: list[float]) -> float:
    """Tie-aware Kendall's tau-b between two numeric vectors."""
    n = len(x)
    if n < 2 or n != len(y):
        return 0.0
    concordant = discordant = ties_x = ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            elif dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif dx * dy > 0:
                concordant += 1
            else:
                discordant += 1
    den = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return round((concordant - discordant) / den, 4) if den > 0 else 0.0


def blocked_kendall_tau_b(
    blocks: list[tuple[list[float], list[float]]],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute pooled tie-aware Kendall's tau-b with block-bootstrap 95% CI."""
    all_x = [v for bx, _ in blocks for v in bx]
    all_y = [v for _, by in blocks for v in by]
    point = kendall_tau_b(all_x, all_y)
    if len(blocks) < 2:
        return {"tau_b": point, "ci95": [point, point]}

    rng = random.Random(seed)
    boot_vals: list[float] = []
    m = len(blocks)
    for _ in range(n_bootstrap):
        sampled = [blocks[rng.randrange(m)] for _ in range(m)]
        sx = [v for bx, _ in sampled for v in bx]
        sy = [v for _, by in sampled for v in by]
        boot_vals.append(kendall_tau_b(sx, sy))
    boot_vals.sort()
    lo = boot_vals[int(0.025 * (n_bootstrap - 1))]
    hi = boot_vals[int(0.975 * (n_bootstrap - 1))]
    return {"tau_b": point, "ci95": [round(lo, 4), round(hi, 4)]}


def fleiss_kappa(counts_matrix: list[list[int]]) -> float:
    """Fleiss' kappa for N subjects, k categories (each row sums to n raters)."""
    if not counts_matrix:
        return 0.0
    n_subj = len(counts_matrix)
    n_cat = len(counts_matrix[0])
    n_raters = sum(counts_matrix[0])
    if n_raters < 2 or n_subj < 1:
        return 0.0

    p_j = [sum(row[j] for row in counts_matrix) / (n_subj * n_raters) for j in range(n_cat)]
    p_e = sum(p * p for p in p_j)
    p_i_sum = 0.0
    for row in counts_matrix:
        p_i_sum += (sum(c * c for c in row) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = p_i_sum / n_subj
    if abs(1.0 - p_e) < 1e-12:
        return 1.0
    return round((p_bar - p_e) / (1.0 - p_e), 4)


def krippendorff_alpha(ratings: list[list[float | None]], level: str = "interval") -> float:
    """Krippendorff's alpha; ratings is list of items, each item is list of rater values (or None)."""
    def diff_sq(a: float, b: float) -> float:
        if level == "nominal":
            return 0.0 if a == b else 1.0
        return (a - b) ** 2

    units: list[list[float]] = []
    all_vals: list[float] = []
    for row in ratings:
        valid = [float(v) for v in row if v is not None]
        if len(valid) >= 2:
            units.append(valid)
            all_vals.extend(valid)
    if not units or len(all_vals) < 2:
        return 0.0

    do_num = 0.0
    do_den = 0.0
    for u in units:
        m = len(u)
        pair_sum = sum(diff_sq(u[i], u[j]) for i in range(m) for j in range(m) if i != j)
        do_num += pair_sum / (m - 1)
        do_den += m
    d_o = do_num / do_den if do_den > 0 else 0.0

    n_tot = len(all_vals)
    de_num = sum(diff_sq(all_vals[i], all_vals[j]) for i in range(n_tot) for j in range(n_tot) if i != j)
    d_e = de_num / (n_tot * (n_tot - 1))
    if d_e == 0.0:
        return 1.0 if d_o == 0.0 else 0.0
    return round(1.0 - d_o / d_e, 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute IAA (alpha, kappa) from completed audit CSVs")
    parser.add_argument("--audit-csvs", nargs="+", required=True, help="3 completed CSVs from Quốc, Hoàng, Thành")
    parser.add_argument("--column", default="quality_1to5", help="Rating column to compute alpha/kappa")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    by_id: dict[str, list[float | None]] = {}
    for csv_path in args.audit_csvs:
        with Path(csv_path).open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row.get("subset") != "shared_30":
                    continue
                aid = row["audit_id"]
                val_raw = str(row.get(args.column, "")).strip()
                val = float(val_raw) if val_raw != "" else None
                by_id.setdefault(aid, []).append(val)

    matrix = [vals for _, vals in sorted(by_id.items()) if sum(v is not None for v in vals) >= 2]
    alpha = krippendorff_alpha(matrix, level="interval")
    res = {"column": args.column, "n_shared_items": len(matrix), "krippendorff_alpha_interval": alpha}
    save_json(res, args.output)
    print(f"[stats_meta_eval] n_shared={len(matrix)} | alpha({args.column})={alpha:.4f} -> {args.output}")


if __name__ == "__main__":
    main()
