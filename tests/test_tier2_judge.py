"""Unit tests for Người 2 Tier 2 judge prompt, robust JSON parsing, Gate 1 scorer & Slurm hygiene."""

from pathlib import Path
import unittest

from vi_clinical_eval.tier2_judge import (
    compute_judge_metrics_from_json,
    extract_json_object,
    format_judge_messages,
    score_tier2_on_radjudge,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestTier2Judge(unittest.TestCase):
    def test_format_judge_messages_supine_pose_and_rules(self) -> None:
        msgs_pa = format_judge_messages("Bóng tim to.", "Bóng mờ tim to.", age=70, sex="male", view="PA")
        self.assertEqual(msgs_pa[0]["role"], "system")
        self.assertIn('"supine_pose": false', msgs_pa[1]["content"])
        # Verify v2.0.0-rc1 clinical rules are present
        sys_prompt = msgs_pa[0]["content"]
        for phrase in (
            "đám mờ không đều",
            "mờ không đồng nhất",
            "nghĩ nhiều đến",
            "chưa loại trừ",
            "age < 50",
            "tier1_urgent",
            "Laterality scope",
            "quai động mạch chủ vồng+ vôi hóa",
            "góc sườn hoành ... nhọn",
        ):
            self.assertIn(phrase, sys_prompt)

        msgs_ap = format_judge_messages("Bóng tim to.", "Bóng tim to.", age=45, sex="female", view="AP")
        self.assertIn('"supine_pose": true', msgs_ap[1]["content"])

        msgs_cue = format_judge_messages("Bóng tim to (tư thế nằm).", "Bóng tim to.", age=60, sex="male", view="PA")
        self.assertIn('"supine_pose": true', msgs_cue[1]["content"])

    def test_extract_json_object_variants(self) -> None:
        # <think>...</think> prefix + fenced JSON
        raw_think = (
            '<think>Analyzing {"ignore": true} inside thought block.</think>\n'
            'Here is the evaluation:\n'
            '```json\n{"clinical_reasoning": "ok", "abnormal_ref_facts": []}\n```'
        )
        obj = extract_json_object(raw_think)
        self.assertIsNotNone(obj)
        self.assertEqual(obj["clinical_reasoning"], "ok")

        # Raw JSON embedded inside prose without fences
        raw_prose = 'Result follows: {"clinical_reasoning": "plain", "abnormal_ref_facts": []} Done.'
        obj2 = extract_json_object(raw_prose)
        self.assertIsNotNone(obj2)
        self.assertEqual(obj2["clinical_reasoning"], "plain")

        # Malformed trailing brace fallback via raw_decode
        raw_trailing = 'Output {"clinical_reasoning": "first"} note {not json}'
        obj3 = extract_json_object(raw_trailing)
        self.assertIsNotNone(obj3)
        self.assertEqual(obj3["clinical_reasoning"], "first")

        # Empty / invalid
        self.assertIsNone(extract_json_object(""))
        self.assertIsNone(extract_json_object("<think>only thoughts</think>"))
        self.assertIsNone(extract_json_object("no json object here"))

    def test_compute_judge_metrics_edge_cases(self) -> None:
        # Empty ref + empty false -> perfect 1.0
        m_clean = compute_judge_metrics_from_json(
            {"abnormal_ref_facts": [], "abnormal_pred_facts": [], "matched_abnormal": [], "false_findings": []}
        )
        self.assertEqual(m_clean["vi_crimson_judge"], 1.0)
        self.assertEqual(m_clean["abn_fact_f1"], 1.0)

        # Empty ref + tier1 false finding -> -1.0
        m_hall = compute_judge_metrics_from_json(
            {
                "abnormal_ref_facts": [],
                "abnormal_pred_facts": [{"fact_vi": "tràn khí", "severity": "tier1_urgent"}],
                "matched_abnormal": [],
                "false_findings": [{"fact_vi": "tràn khí", "severity": "tier1_urgent", "clinically_significant": True}],
            }
        )
        self.assertEqual(m_hall["vi_crimson_judge"], -1.0)
        self.assertEqual(m_hall["sig_error_count"], 1)

        # Negation flip (beta=1.5) & laterality error (alpha=0.5)
        m_pen = compute_judge_metrics_from_json(
            {
                "abnormal_ref_facts": [
                    {"fact_vi": "a", "severity": "tier1_urgent"},
                    {"fact_vi": "b", "severity": "tier2_actionable"},
                ],
                "abnormal_pred_facts": [
                    {"fact_vi": "a", "severity": "tier1_urgent"},
                    {"fact_vi": "b", "severity": "tier2_actionable"},
                ],
                "matched_abnormal": [{"ref_fact_vi": "b", "pred_fact_vi": "b", "severity": "tier2_actionable"}],
                "negation_flips": [{"fact_vi": "a", "severity": "tier1_urgent", "clinically_significant": True}],
                "location_laterality_errors": [{"fact_vi": "b", "severity": "tier2_actionable", "clinically_significant": True}],
            }
        )
        # num = 0.5 - 0.5*0.5 - 1.5*1.0 = -1.25; den = 1.5 -> clamped to -0.8333
        self.assertAlmostEqual(m_pen["vi_crimson_judge"], -0.8333, places=4)
        self.assertEqual(m_pen["n_negation_flips"], 1)
        self.assertEqual(m_pen["n_laterality_errors"], 1)
        self.assertEqual(m_pen["sig_error_count"], 2)

        # Grouped pred fact (e.g., ribs 7,8,9) with 3 matched entries must clamp P/R/F1 <= 1.0
        m_grp = compute_judge_metrics_from_json(
            {
                "abnormal_ref_facts": [
                    {"fact_vi": "rib 7", "severity": "tier1_urgent"},
                    {"fact_vi": "rib 8", "severity": "tier1_urgent"},
                    {"fact_vi": "rib 9", "severity": "tier1_urgent"},
                ],
                "abnormal_pred_facts": [{"fact_vi": "ribs 7, 8, 9", "severity": "tier1_urgent"}],
                "matched_abnormal": [
                    {"ref_fact_vi": "rib 7", "pred_fact_vi": "ribs 7, 8, 9", "severity": "tier1_urgent"},
                    {"ref_fact_vi": "rib 8", "pred_fact_vi": "ribs 7, 8, 9", "severity": "tier1_urgent"},
                    {"ref_fact_vi": "rib 9", "pred_fact_vi": "ribs 7, 8, 9", "severity": "tier1_urgent"},
                ],
            }
        )
        self.assertLessEqual(m_grp["abn_fact_precision"], 1.0)
        self.assertLessEqual(m_grp["abn_fact_recall"], 1.0)
        self.assertLessEqual(m_grp["abn_fact_f1"], 1.0)

        # Insignificant severity/extent discrepancy must not penalize Vi-CRIMSON_Judge
        m_insig = compute_judge_metrics_from_json(
            {
                "abnormal_ref_facts": [{"fact_vi": "tù góc sườn hoành phải", "severity": "tier2_actionable"}],
                "abnormal_pred_facts": [{"fact_vi": "tràn dịch màng phổi phải", "severity": "tier1_urgent"}],
                "matched_abnormal": [{"ref_fact_vi": "tù góc sườn hoành phải", "pred_fact_vi": "tràn dịch màng phổi phải", "severity": "tier2_actionable"}],
                "severity_extent_errors": [{"fact_vi": "tràn dịch màng phổi phải", "ref_sev": "tier2_actionable", "pred_sev": "tier1_urgent", "clinically_significant": False}],
            }
        )
        self.assertEqual(m_insig["vi_crimson_judge"], 1.0)
        self.assertEqual(m_insig["sig_error_count"], 0)

    def test_score_tier2_on_radjudge_pass_and_failures(self) -> None:
        cases = [
            {"case_id": "c1", "category": "negation_flip"},
            {"case_id": "c2", "category": "pseudo_negation_trap", "expected_min_score": 0.5},
            {"case_id": "c3", "category": "laterality_swap"},
            {"case_id": "c4a", "category": "severity_monotonicity", "pair_id": "p1", "variant": "drop_tier1"},
            {"case_id": "c4b", "category": "severity_monotonicity", "pair_id": "p1", "variant": "drop_tier3"},
            {"case_id": "c5", "category": "hallucination"},
            {"case_id": "c6", "category": "paraphrase_invariance", "expected_min_score": 0.95},
            {"case_id": "c7", "category": "normal_boilerplate_immunity", "expected_max_score": 0.0},
            {"case_id": "c8", "category": "fics_consistency_trap", "variant": "contradiction_or_omit"},
            {"case_id": "c9", "category": "fics_consistency_trap", "variant": "valid_entailment"},
        ]

        def ok_row(cid: str, **metrics: object) -> dict[str, object]:
            base = {
                "vi_crimson_judge": 1.0,
                "n_negation_flips": 0,
                "n_laterality_errors": 0,
                "n_false": 0,
                "sig_error_count": 0,
            }
            base.update(metrics)
            return {"id": cid, "parsed": {"clinical_reasoning": "ok"}, "metrics": base}

        good_preds = [
            ok_row("c1", vi_crimson_judge=-0.5, n_negation_flips=1),
            ok_row("c2", vi_crimson_judge=0.9),
            ok_row("c3", vi_crimson_judge=0.4, n_laterality_errors=1),
            ok_row("c4a", vi_crimson_judge=0.1),
            ok_row("c4b", vi_crimson_judge=0.7),
            ok_row("c5", vi_crimson_judge=-0.2, n_false=1),
            ok_row("c6", vi_crimson_judge=1.0),
            ok_row("c7", vi_crimson_judge=0.0),
            ok_row("c8", vi_crimson_judge=-0.5, sig_error_count=1),
            ok_row("c9", vi_crimson_judge=1.0),
        ]
        rep = score_tier2_on_radjudge(cases, good_preds, evaluator_name="synthetic_ok")
        self.assertTrue(rep["gate_pass"])
        self.assertEqual(rep["overall_accuracy"], 1.0)
        self.assertEqual(rep["severity_monotonicity"], 1.0)
        self.assertEqual(rep["json_valid_rate"], 1.0)
        self.assertEqual(rep["failures"], [])

        # Break monotonicity + inject parse error
        bad_preds = list(good_preds)
        bad_preds[3] = ok_row("c4a", vi_crimson_judge=0.8)  # drop_tier1 > drop_tier3
        bad_preds[6] = {"id": "c6", "parsed": None, "metrics": {"parse_error": True}}
        rep_bad = score_tier2_on_radjudge(cases, bad_preds, evaluator_name="synthetic_bad")
        self.assertFalse(rep_bad["gate_pass"])
        self.assertEqual(rep_bad["severity_monotonicity"], 0.0)
        self.assertLess(rep_bad["json_valid_rate"], 0.98)
        self.assertEqual(len(rep_bad["failures"]), 2)

    def test_judge_slurm_scripts_hygiene(self) -> None:
        scripts = [
            "jobs/clinical_eval/run_judge_mistral24b.sh",
            "jobs/clinical_eval/run_judge_medgemma27b.sh",
            "jobs/clinical_eval/run_judge_qwen27b_control.sh",
        ]
        for rel in scripts:
            raw = (REPO_ROOT / rel).read_bytes()
            self.assertNotIn(b"\r", raw, f"CRLF found in {rel}")
            text = raw.decode("utf-8")
            self.assertIn("SLURM_CPUS_PER_TASK", text, f"Missing SLURM_CPUS_PER_TASK in {rel}")
            self.assertNotIn("SLURM_CPUS_TASK", text, f"Typo SLURM_CPUS_TASK still present in {rel}")
            self.assertIn("--limit", text, f"Missing --limit support in {rel}")
            self.assertIn("--resume", text, f"Missing --resume support in {rel}")
            self.assertIn("--score-radjudge", text, f"Missing Gate 1 hook in {rel}")

        medgemma_text = (REPO_ROOT / "jobs/clinical_eval/run_judge_medgemma27b.sh").read_text(encoding="utf-8")
        self.assertIn("--load-in-4bit", medgemma_text)
        self.assertIn("HF_TOKEN", medgemma_text)


if __name__ == "__main__":
    unittest.main()
