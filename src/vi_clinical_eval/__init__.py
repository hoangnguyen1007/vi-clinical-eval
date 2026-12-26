"""Vi-Clinical-Eval v2.0 — Severity- and context-aware clinical evaluation for ViX-Ray."""

__version__ = "2.0.0-dev"

from .contracts import ExtractedFinding, UnifiedRecord, ViRadJudgeCase, assert_no_test_split
from .vn_rad_normalizer import normalize_report, split_and_stitch_bullets

__all__ = [
    "__version__",
    "ExtractedFinding",
    "UnifiedRecord",
    "ViRadJudgeCase",
    "assert_no_test_split",
    "normalize_report",
    "split_and_stitch_bullets",
]
