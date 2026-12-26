"""Unit tests for statistics, Tier 2 JSON parsing, Δ_self bias delta & Zero Test Leakage guard."""

import unittest

from vi_clinical_eval.contracts import assert_no_test_split
from vi_clinical_eval.stats_meta_eval import (
    blocked_kendall_tau_b,
    fleiss_kappa,
    kendall_tau_b,
    krippendorff_alpha,
    pearson_r,
)
from vi_clinical_eval.tier2_judge import (
    compute_judge_metrics_from_json,
    compute_self_preference_bias_delta,
    extract_json_object,
)


class TestStatsAndContracts(unittest.TestCase):
    def test_zero_test_leakage_guard(self) -> None:
        assert_no_test_split("train")
        assert_no_test_split("val")
        with self.assertRaises(ValueError):
            assert_no_test_split("test")
        with self.assertRaises(ValueError):
            assert_no_test_split("TEST")

    def test_meta_eval_statistics(self) -> None:
        self.assertEqual(kendall_tau_b([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertEqual(kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertAlmostEqual(pearson_r([1, 2, 3], [2, 4, 6]), 1.0)

        blk = blocked_kendall_tau_b([([1, 2, 3], [1, 2, 3]), ([4, 5, 6], [4, 5, 6])], n_bootstrap=200, seed=42)
        self.assertEqual(blk["tau_b"], 1.0)

        perfect_ratings = [[5, 5, 5], [3, 3, 3], [1, 1, 1], [4, 4, 4]]
        self.assertEqual(krippendorff_alpha(perfect_ratings, level="interval"), 1.0)
        self.assertEqual(fleiss_kappa([[3, 0, 0], [0, 3, 0], [0, 0, 3]]), 1.0)

    def test_tier2_json_parsing_and_python_scoring(self) -> None:
        raw = """```json
        {
          "clinical_reasoning": "Ref has urgent pneumothorax. Pred omits it and adds cardiomegaly.",
          "abnormal_ref_facts": [{"fact_vi": "tràn khí màng phổi phải", "severity": "tier1_urgent"}],
          "abnormal_pred_facts": [{"fact_vi": "bóng tim to", "severity": "tier2_actionable"}],
          "matched_abnormal": [],
          "missed_findings": [{"fact_vi": "tràn khí màng phổi phải", "severity": "tier1_urgent", "clinically_significant": true}],
          "false_findings": [{"fact_vi": "bóng tim to", "severity": "tier2_actionable", "clinically_significant": true}],
          "negation_flips": [],
          "location_laterality_errors": [],
          "severity_extent_errors": [],
          "uncertainty_mismatches": []
        }
        ```"""
        parsed = extract_json_object(raw)
        self.assertIsNotNone(parsed)
        metrics = compute_judge_metrics_from_json(parsed)
        self.assertEqual(metrics["sig_error_count"], 2)
        self.assertLess(metrics["vi_crimson_judge"], 0.0)
        self.assertEqual(metrics["abn_fact_f1"], 0.0)

    def test_bias_delta(self) -> None:
        rep = compute_self_preference_bias_delta(
            qwen_on_qwen=0.60, qwen_on_other=0.35, cross_on_qwen=0.45, cross_on_other=0.35
        )
        self.assertAlmostEqual(rep["self_preference_bias_delta"], 0.15)
        self.assertIn("favors", rep["interpretation"])


if __name__ == "__main__":
    unittest.main()
