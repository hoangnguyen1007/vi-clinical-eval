"""Data contracts, JSONL I/O helpers, and Zero Test Leakage guards."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator


@dataclass
class UnifiedRecord:
    sample_idx: int
    model: str
    stage: int
    split: str
    age: int | None = None
    sex: str | None = None
    view: str = "PA"
    ref_findings: str | None = None
    gen_findings: str | None = None
    ref_impressions: str | None = None
    gen_impressions: str | None = None
    status: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UnifiedRecord":
        return cls(
            sample_idx=int(data["sample_idx"]),
            model=str(data.get("model", "unknown")),
            stage=int(data.get("stage", 0)),
            split=str(data.get("split", "val")),
            age=int(data["age"]) if data.get("age") not in (None, "") else None,
            sex=str(data["sex"]) if data.get("sex") not in (None, "") else None,
            view=str(data.get("view", "PA")),
            ref_findings=data.get("ref_findings"),
            gen_findings=data.get("gen_findings"),
            ref_impressions=data.get("ref_impressions"),
            gen_impressions=data.get("gen_impressions"),
            status=str(data.get("status", "ok")),
        )


@dataclass
class ExtractedFinding:
    entity_id: str
    polarity: str  # positive | negative | uncertain | differential
    laterality: str  # left | right | bilateral | none
    severity_tier: str
    weight: float
    matched_span: str
    supine_pose: bool = False
    clause_idx: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ViRadJudgeCase:
    case_id: str
    category: str
    pair_id: str | None
    variant: str | None
    age: int | None
    sex: str | None
    ref_text: str
    pred_text: str
    expected_error: str
    expected_min_score: float | None = None
    expected_max_score: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if not d["extra"]:
            d.pop("extra", None)
        return d


def default_config_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "config"


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                items.append(json.loads(s))
    return items


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                yield json.loads(s)


def write_jsonl(records: Iterable[dict[str, Any]], path: str | Path) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with p.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def assert_no_test_split(split: str | None, context: str = "design/validation") -> None:
    """Enforce Zero Test Leakage during vocabulary profiling, schema design, and Gate 1/2A."""
    if split is not None and str(split).strip().lower() == "test":
        raise ValueError(
            f"ZERO TEST LEAKAGE VIOLATION: split='test' is forbidden during {context}. "
            "Use Train/Val only until v2.0-frozen is tagged."
        )
