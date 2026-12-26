"""Vocabulary & artifact profiler for ViX-Ray Train/Val (enforces Zero Test Leakage).

Core logic is pure Python 3.10+ stdlib. Optional `--from-hf-parquet` lazy-imports
`huggingface_hub` and `pyarrow.parquet` to stream non-image columns only.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import re
from pathlib import Path
from typing import Any

from .contracts import UnifiedRecord, assert_no_test_split, default_config_dir, read_jsonl, save_json
from .tier1_extractor import ACTIVE_POLARITIES, Tier1Extractor
from .vn_rad_normalizer import expand_shared_subject_plus, is_orphan_bullet, split_and_stitch_bullets

HF_DATASET_REPO = "MilitaryHospital175/VNMedical_bv175"
NON_IMAGE_COLUMNS = ["findings", "impressions", "Ages", "view", "Ghi chú", "Kỹ thuật", "sex"]
METADATA_COLUMNS = ["Ages", "sex", "view", "Ghi chú", "Kỹ thuật"]


def _parse_age(raw: Any) -> int | None:
    if raw in (None, ""):
        return None
    try:
        return int(float(str(raw).strip()))
    except ValueError:
        return None


def _split_clauses(raw_text: str, typo_map: dict[str, Any]) -> list[str]:
    bullets = split_and_stitch_bullets(raw_text, typo_map)
    clauses: list[str] = []
    for b in bullets:
        for sent in re.split(r"[.;]+", b):
            sent = sent.strip()
            if sent:
                clauses.extend(expand_shared_subject_plus(sent))
    return clauses


def load_text_jsonl_as_records(path: str | Path, split: str) -> list[UnifiedRecord]:
    assert_no_test_split(split, context="vocab_profiler.load_text_jsonl")
    records: list[UnifiedRecord] = []
    for i, r in enumerate(read_jsonl(path)):
        records.append(
            UnifiedRecord(
                sample_idx=int(r.get("sample_idx", i)),
                model="gt_corpus",
                stage=0,
                split=split,
                age=_parse_age(r.get("Ages", r.get("age"))),
                sex=str(r.get("sex") or "").strip() or None,
                view=str(r.get("view") or "PA").strip(),
                ref_findings=(r.get("findings") or r.get("ref_findings") or "").strip() or None,
                ref_impressions=(r.get("impressions") or r.get("ref_impressions") or "").strip() or None,
            )
        )
    return records


def export_hf_metadata_jsonl(
    split: str,
    output_path: str | Path,
    repo_id: str = HF_DATASET_REPO,
    max_workers: int = 8,
    allow_frozen_test: bool = False,
) -> int:
    """Export non-image metadata JSONL (Ages/sex/view/Ghi chú/Kỹ thuật) from HF Parquet.

    Enforces Zero Test Leakage: split='test' raises ValueError unless allow_frozen_test=True.
    """
    if not allow_frozen_test:
        assert_no_test_split(split, context="export_metadata (pass --allow-frozen-test after v2.0-frozen)")

    import json  # lazy stdlib import
    from huggingface_hub import HfFileSystem  # lazy import
    import pyarrow.parquet as pq  # lazy import

    fs = HfFileSystem()
    pattern = f"datasets/{repo_id}/data/{split}-*.parquet"
    shards = sorted(fs.glob(pattern))
    if not shards:
        raise FileNotFoundError(f"No Parquet shards matched {pattern}")
    if not allow_frozen_test:
        for s in shards:
            if "/test-" in s:
                raise ValueError(f"ZERO TEST LEAKAGE VIOLATION: refused to read {s}")

    def _read_shard(shard_path: str) -> list[dict[str, Any]]:
        with fs.open(shard_path, "rb") as fh:
            return pq.ParquetFile(fh).read(columns=METADATA_COLUMNS).to_pylist()

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        raw_rows = [row for sub in ex.map(_read_shard, shards) for row in sub]

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8", newline="\n") as f:
        for i, r in enumerate(raw_rows):
            rec = {
                "sample_idx": i,
                "age": _parse_age(r.get("Ages")),
                "sex": (r.get("sex") or "").strip(),
                "view": (r.get("view") or "PA").strip(),
                "ghi_chu": (r.get("Ghi chú") or "").strip(),
                "ky_thuat": (r.get("Kỹ thuật") or "").strip(),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(raw_rows)


def load_hf_parquet_text_records(
    split: str,
    repo_id: str = HF_DATASET_REPO,
    max_workers: int = 8,
) -> list[UnifiedRecord]:
    """Stream ONLY non-image Parquet columns from Hugging Face (strictly forbids test split)."""
    assert_no_test_split(split, context="vocab_profiler.from_hf_parquet")
    from huggingface_hub import HfFileSystem  # lazy import
    import pyarrow.parquet as pq  # lazy import

    fs = HfFileSystem()
    pattern = f"datasets/{repo_id}/data/{split}-*.parquet"
    shards = sorted(fs.glob(pattern))
    if not shards:
        raise FileNotFoundError(f"No Parquet shards matched {pattern}")
    for s in shards:
        if "/test-" in s:
            raise ValueError(f"ZERO TEST LEAKAGE VIOLATION: refused to read {s}")

    def _read_shard(shard_path: str) -> list[dict[str, Any]]:
        with fs.open(shard_path, "rb") as fh:
            return pq.ParquetFile(fh).read(columns=NON_IMAGE_COLUMNS).to_pylist()

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        raw_rows = [row for sub in ex.map(_read_shard, shards) for row in sub]

    records: list[UnifiedRecord] = []
    for i, r in enumerate(raw_rows):
        records.append(
            UnifiedRecord(
                sample_idx=i,
                model="gt_corpus",
                stage=0,
                split=split,
                age=_parse_age(r.get("Ages")),
                sex=(r.get("sex") or "").strip() or None,
                view=(r.get("view") or "PA").strip(),
                ref_findings=(r.get("findings") or "").strip() or None,
                ref_impressions=(r.get("impressions") or "").strip() or None,
            )
        )
    return records


def export_hf_metadata_jsonl(
    split: str,
    output_path: str | Path,
    repo_id: str = HF_DATASET_REPO,
    max_workers: int = 8,
    allow_frozen_test: bool = False,
) -> int:
    """Export non-image metadata JSONL (Ages/sex/view/Ghi chú/Kỹ thuật) from HF Parquet.

    Enforces Zero Test Leakage: split='test' raises ValueError unless allow_frozen_test=True.
    """
    if not allow_frozen_test:
        assert_no_test_split(split, context="export_metadata (pass --allow-frozen-test after v2.0-frozen)")

    import json  # lazy stdlib import
    from huggingface_hub import HfFileSystem  # lazy import
    import pyarrow.parquet as pq  # lazy import

    fs = HfFileSystem()
    pattern = f"datasets/{repo_id}/data/{split}-*.parquet"
    shards = sorted(fs.glob(pattern))
    if not shards:
        raise FileNotFoundError(f"No Parquet shards matched {pattern}")
    if not allow_frozen_test:
        for s in shards:
            if "/test-" in s:
                raise ValueError(f"ZERO TEST LEAKAGE VIOLATION: refused to read {s}")

    def _read_shard(shard_path: str) -> list[dict[str, Any]]:
        with fs.open(shard_path, "rb") as fh:
            return pq.ParquetFile(fh).read(columns=METADATA_COLUMNS).to_pylist()

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        raw_rows = [row for sub in ex.map(_read_shard, shards) for row in sub]

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8", newline="\n") as f:
        for i, r in enumerate(raw_rows):
            rec = {
                "sample_idx": i,
                "age": _parse_age(r.get("Ages")),
                "sex": (r.get("sex") or "").strip(),
                "view": (r.get("view") or "PA").strip(),
                "ghi_chu": (r.get("Ghi chú") or "").strip(),
                "ky_thuat": (r.get("Kỹ thuật") or "").strip(),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(raw_rows)


def profile_corpus(
    records: list[UnifiedRecord],
    field: str = "impressions",
    schema_path: str | Path | None = None,
    typo_map_path: str | Path | None = None,
    fics_rules_path: str | Path | None = None,
) -> dict[str, Any]:
    for r in records:
        assert_no_test_split(r.split, context="vocab_profiler")

    extractor = Tier1Extractor(
        schema_path=schema_path,
        typo_map_path=typo_map_path,
        fics_rules_path=fics_rules_path,
    )
    total = len(records)
    ent_doc_counts: collections.Counter[str] = collections.Counter()
    ent_fnd_counts: collections.Counter[str] = collections.Counter()
    ent_union_counts: collections.Counter[str] = collections.Counter()
    ent_unc_counts: collections.Counter[str] = collections.Counter()
    bullet_counts: collections.Counter[str] = collections.Counter()
    unique_reports: set[str] = set()
    orphan_count = 0
    plus_count = 0
    unmatched_docs = 0
    explicit_normal_docs = 0
    zero_abn_docs = 0
    unmatched_clauses: collections.Counter[str] = collections.Counter()

    age_buckets: collections.Counter[str] = collections.Counter()
    sex_counts: collections.Counter[str] = collections.Counter()
    view_counts: collections.Counter[str] = collections.Counter()
    supine_count = 0

    fics_vals: list[float] = []
    fics_contra_docs = 0
    fics_unsup_docs = 0
    fics_omit_docs = 0

    for rec in records:
        if rec.age is None:
            age_buckets["missing"] += 1
        elif rec.age < 18:
            age_buckets["<18"] += 1
        elif rec.age < 50:
            age_buckets["18-49"] += 1
        elif rec.age < 60:
            age_buckets["50-59"] += 1
        else:
            age_buckets[">=60"] += 1
        sex_counts[rec.sex or "missing"] += 1
        view_counts[rec.view or "missing"] += 1
        if str(rec.view or "").strip().upper() == "AP":
            supine_count += 1

        text = rec.ref_impressions if field == "impressions" else rec.ref_findings
        if text:
            unique_reports.add(text.strip())
            for raw_ln in text.splitlines():
                s = raw_ln.strip().lstrip("-").strip()
                if not s:
                    continue
                bullet_counts[s] += 1
                if is_orphan_bullet(s):
                    orphan_count += 1
                if "+" in s:
                    plus_count += 1

        prim_findings = extractor.extract(text or "", age=rec.age, sex=rec.sex, view=rec.view)
        if not prim_findings and (text or "").strip():
            unmatched_docs += 1
        if any(f.entity_id == "normal_exam" for f in prim_findings):
            explicit_normal_docs += 1

        prim_abn = {
            f.entity_id: f
            for f in prim_findings
            if f.entity_id != "normal_exam" and f.polarity in ACTIVE_POLARITIES
        }
        if not prim_abn:
            zero_abn_docs += 1
        for eid, f in prim_abn.items():
            ent_doc_counts[eid] += 1
            if f.polarity in ("uncertain", "differential"):
                ent_unc_counts[eid] += 1

        for cl in _split_clauses(text or "", extractor.typo_map):
            if not extractor.extract(cl, age=rec.age, sex=rec.sex, view=rec.view):
                unmatched_clauses[cl] += 1

        # Cross-section stats & GT FICS v2.0 sanity check when both sections exist
        fnd_abn: set[str] = set()
        if rec.ref_findings and rec.ref_impressions:
            f_ext = extractor.extract(rec.ref_findings, age=rec.age, sex=rec.sex, view=rec.view)
            fnd_abn = {
                f.entity_id for f in f_ext if f.entity_id != "normal_exam" and f.polarity in ACTIVE_POLARITIES
            }
            for eid in fnd_abn:
                ent_fnd_counts[eid] += 1
            for eid in (set(prim_abn) | fnd_abn if field == "impressions" else set(prim_abn)):
                ent_union_counts[eid] += 1

            fics = extractor.score_fics(rec.ref_findings, rec.ref_impressions, age=rec.age, view=rec.view)
            if fics["applicable"]:
                fics_vals.append(fics["fics_v2"])
                if fics["n_contra"] > 0:
                    fics_contra_docs += 1
                if fics["n_unsupported"] > 0:
                    fics_unsup_docs += 1
                if fics["n_crit_omit"] > 0:
                    fics_omit_docs += 1

    freq_rows = []
    head, medium, rare_5, rare_2 = [], [], [], []
    for ent in extractor.schema["entities"]:
        eid = ent["id"]
        cnt = ent_doc_counts[eid]
        pct = (100.0 * cnt / total) if total else 0.0
        bucket = "head" if pct > 10.0 else ("medium" if pct >= 2.0 else "rare")
        if eid != "normal_exam":
            if pct > 10.0:
                head.append(eid)
            elif pct >= 2.0:
                medium.append(eid)
            if pct < 5.0:
                rare_5.append(eid)
            if pct < 2.0:
                rare_2.append(eid)
        freq_rows.append(
            {
                "entity_id": eid,
                "doc_count": cnt,
                "doc_pct": round(pct, 2),
                "uncertain_count": ent_unc_counts[eid],
                "findings_count": ent_fnd_counts[eid],
                "union_count": ent_union_counts[eid],
                "bucket": bucket,
                "is_rare_5pct": bool(pct < 5.0 and eid != "normal_exam"),
                "is_rare_2pct": bool(pct < 2.0 and eid != "normal_exam"),
            }
        )

    freq_rows.sort(key=lambda x: x["doc_count"], reverse=True)
    report: dict[str, Any] = {
        "field": field,
        "num_samples": total,
        "unique_reports": len(unique_reports),
        "unique_bullets": len(bullet_counts),
        "orphan_bullet_lines": orphan_count,
        "plus_joined_lines": plus_count,
        "explicit_normal_docs": explicit_normal_docs,
        "zero_abnormal_docs": zero_abn_docs,
        "unmatched_docs": unmatched_docs,
        "demographics": {
            "age_buckets": dict(age_buckets),
            "sex_counts": dict(sex_counts),
            "view_counts": dict(view_counts),
            "supine_ap_count": supine_count,
        },
        "head_gt_10pct": head,
        "medium_2_to_10pct": medium,
        "rare_lt_5pct": rare_5,
        "ultra_rare_lt_2pct": rare_2,
        "entity_frequencies": freq_rows,
        "top_25_bullets": bullet_counts.most_common(25),
        "top_40_unmatched_clauses": unmatched_clauses.most_common(40),
    }
    if fics_vals:
        report["gt_fics_audit"] = {
            "num_pairs": len(fics_vals),
            "gt_fics_mean": round(sum(fics_vals) / len(fics_vals), 4),
            "gt_contra_docs": fics_contra_docs,
            "gt_contra_pct": round(100.0 * fics_contra_docs / len(fics_vals), 2),
            "gt_unsup_docs": fics_unsup_docs,
            "gt_unsup_pct": round(100.0 * fics_unsup_docs / len(fics_vals), 2),
            "gt_crit_omit_docs": fics_omit_docs,
            "gt_crit_omit_pct": round(100.0 * fics_omit_docs / len(fics_vals), 2),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile ViX-Ray Train/Val vocabulary (Zero Test Leakage)")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="Path to unified_prediction.jsonl (train or val)")
    src.add_argument("--from-text-jsonl", help="Path to raw non-image text JSONL (train or val)")
    src.add_argument("--from-hf-parquet", action="store_true", help="Stream non-image Parquet columns from HF")
    src.add_argument("--export-metadata", action="store_true", help="Export metadata-only JSONL (Ages/sex/view) from HF")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"], help="Split for text-jsonl / HF mode")
    parser.add_argument("--allow-frozen-test", action="store_true", help="Required for --export-metadata --split test after v2.0-frozen")
    parser.add_argument("--field", default="impressions", choices=["findings", "impressions"])
    parser.add_argument("--schema", default=str(default_config_dir() / "vixray_clinical_schema.json"))
    parser.add_argument("--typo-map", default=None)
    parser.add_argument("--fics-rules", default=None)
    parser.add_argument("--output", required=True, help="Output JSON/JSONL report path")
    args = parser.parse_args()

    if args.export_metadata:
        n = export_hf_metadata_jsonl(
            split=args.split,
            output_path=args.output,
            allow_frozen_test=args.allow_frozen_test,
        )
        print(f"[vocab_profiler] Exported {n} metadata rows (split={args.split}) -> {args.output}")
        return

    if args.from_hf_parquet:
        records = load_hf_parquet_text_records(split=args.split)
    elif args.from_text_jsonl:
        records = load_text_jsonl_as_records(args.from_text_jsonl, split=args.split)
    else:
        records = [UnifiedRecord.from_dict(d) for d in read_jsonl(args.input)]

    report = profile_corpus(
        records,
        field=args.field,
        schema_path=args.schema,
        typo_map_path=args.typo_map,
        fics_rules_path=args.fics_rules,
    )
    save_json(report, args.output)
    fics_str = ""
    if "gt_fics_audit" in report:
        gf = report["gt_fics_audit"]
        fics_str = f" | GT_FICS={gf['gt_fics_mean']:.4f} (contra={gf['gt_contra_docs']}, unsup={gf['gt_unsup_docs']}, omit={gf['gt_crit_omit_docs']})"
    print(
        f"[vocab_profiler] field={args.field} n={report['num_samples']} | "
        f"unmatched_docs={report['unmatched_docs']} | explicit_normal={report['explicit_normal_docs']} | "
        f"zero_abn={report['zero_abnormal_docs']} | Orphans={report['orphan_bullet_lines']} | "
        f"Plus={report['plus_joined_lines']} | Head={len(report['head_gt_10pct'])} | "
        f"Rare<5%={len(report['rare_lt_5pct'])} | Rare<2%={len(report['ultra_rare_lt_2pct'])}{fics_str} -> {args.output}"
    )


if __name__ == "__main__":
    main()
