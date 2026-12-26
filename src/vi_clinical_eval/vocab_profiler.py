"""Vocabulary & artifact profiler for ViX-Ray Train/Val (enforces Zero Test Leakage)."""

from __future__ import annotations

import argparse
import collections
from pathlib import Path
from typing import Any

from .contracts import UnifiedRecord, assert_no_test_split, default_config_dir, load_json, read_jsonl, save_json
from .tier1_extractor import Tier1Extractor
from .vn_rad_normalizer import is_orphan_bullet


def profile_corpus(
    records: list[UnifiedRecord],
    field: str = "impressions",
    schema_path: str | Path | None = None,
) -> dict[str, Any]:
    for r in records:
        assert_no_test_split(r.split, context="vocab_profiler")

    extractor = Tier1Extractor(schema_path=schema_path)
    total = len(records)
    entity_doc_counts: collections.Counter[str] = collections.Counter()
    bullet_counts: collections.Counter[str] = collections.Counter()
    orphan_count = 0
    plus_count = 0
    unmatched_bullets: collections.Counter[str] = collections.Counter()

    for rec in records:
        text = rec.ref_impressions if field == "impressions" else rec.ref_findings
        if not text:
            continue
        for raw_ln in text.splitlines():
            s = raw_ln.strip().lstrip("-").strip()
            if not s:
                continue
            bullet_counts[s] += 1
            if is_orphan_bullet(s):
                orphan_count += 1
            if "+" in s:
                plus_count += 1
        findings = extractor.extract(text, age=rec.age, sex=rec.sex)
        seen_ents = {f.entity_id for f in findings if f.polarity in ("positive", "uncertain", "differential")}
        for eid in seen_ents:
            entity_doc_counts[eid] += 1
        if not findings:
            for raw_ln in text.splitlines():
                s = raw_ln.strip().lstrip("-").strip()
                if s:
                    unmatched_bullets[s] += 1

    freq_rows = []
    head, medium, rare_5, rare_2 = [], [], [], []
    for ent in extractor.schema["entities"]:
        eid = ent["id"]
        cnt = entity_doc_counts[eid]
        pct = (100.0 * cnt / total) if total else 0.0
        bucket = "head" if pct > 10.0 else ("medium" if pct >= 2.0 else "rare")
        if pct > 10.0:
            head.append(eid)
        elif pct >= 2.0:
            medium.append(eid)
        if pct < 5.0 and eid != "normal_exam":
            rare_5.append(eid)
        if pct < 2.0 and eid != "normal_exam":
            rare_2.append(eid)
        freq_rows.append({"entity_id": eid, "doc_count": cnt, "doc_pct": round(pct, 2), "bucket": bucket})

    freq_rows.sort(key=lambda x: x["doc_count"], reverse=True)
    return {
        "field": field,
        "num_samples": total,
        "unique_bullets": len(bullet_counts),
        "orphan_bullet_lines": orphan_count,
        "plus_joined_lines": plus_count,
        "head_gt_10pct": head,
        "medium_2_to_10pct": medium,
        "rare_lt_5pct": rare_5,
        "ultra_rare_lt_2pct": rare_2,
        "entity_frequencies": freq_rows,
        "top_25_bullets": bullet_counts.most_common(25),
        "top_20_unmatched_bullets": unmatched_bullets.most_common(20),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile ViX-Ray Train/Val vocabulary (Zero Test Leakage)")
    parser.add_argument("--input", required=True, help="Path to unified_prediction.jsonl (train or val)")
    parser.add_argument("--field", default="impressions", choices=["findings", "impressions"])
    parser.add_argument("--schema", default=str(default_config_dir() / "vixray_clinical_schema.json"))
    parser.add_argument("--output", required=True, help="Output JSON report path")
    args = parser.parse_args()

    records = [UnifiedRecord.from_dict(d) for d in read_jsonl(args.input)]
    report = profile_corpus(records, field=args.field, schema_path=args.schema)
    save_json(report, args.output)
    print(
        f"[vocab_profiler] Samples={report['num_samples']} | Orphans={report['orphan_bullet_lines']} "
        f"| Plus={report['plus_joined_lines']} | Head={len(report['head_gt_10pct'])} "
        f"| Rare<5%={len(report['rare_lt_5pct'])} -> {args.output}"
    )


if __name__ == "__main__":
    main()
