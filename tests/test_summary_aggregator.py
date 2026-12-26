"""Unit tests for pure-stdlib summary_aggregator.py and Qwen27B control script hygiene."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from vi_clinical_eval.summary_aggregator import (
    MASTER_COLUMNS,
    build_master_rows,
    render_markdown_table,
    summarize_tier2_jsonl,
    write_master_csv,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestSummaryAggregator(unittest.TestCase):
    def test_zero_test_leakage_guard(self) -> None:
        with self.assertRaises(ValueError):
            build_master_rows(split="test", allow_frozen_test=False)
        rows = build_master_rows(split="test", allow_frozen_test=True)
        self.assertEqual(rows, [])

    def test_summarize_and_merge_all_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            t1_summary = td / "tier1_summary_all.json"
            t1_summary.write_text(
                json.dumps(
                    {
                        "runs": [
                            {
                                "run_name": "qwen35_s3_imp",
                                "model": "qwen35_4b",
                                "stage": 3,
                                "field": "impressions",
                                "num_samples": 540,
                                "vi_crimson_mean": 0.4794,
                                "vi_crimson_ci95_lo": 0.4304,
                                "vi_crimson_ci95_hi": 0.5228,
                                "tier1_emergent_recall_micro": 0.1667,
                                "ner": 0.0,
                                "ler": 0.25,
                                "ler_denom": 24,
                                "fics_v2": 0.964,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            mistral_jsonl = td / "mistral.jsonl"
            mistral_jsonl.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "id": 0,
                                "parsed": {"clinical_reasoning": "ok"},
                                "metrics": {
                                    "vi_crimson_judge": 0.8,
                                    "abn_fact_f1": 0.9,
                                    "sig_error_count": 0,
                                },
                            }
                        ),
                        json.dumps(
                            {
                                "id": 1,
                                "parsed": {"clinical_reasoning": "miss"},
                                "metrics": {
                                    "vi_crimson_judge": 0.2,
                                    "abn_fact_f1": 0.5,
                                    "sig_error_count": 2,
                                },
                            }
                        ),
                        json.dumps({"id": 2, "parsed": None, "metrics": {"parse_error": True}}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            medgemma_jsonl = td / "medgemma.jsonl"
            medgemma_jsonl.write_text(
                json.dumps(
                    {
                        "id": 0,
                        "parsed": {"clinical_reasoning": "ok"},
                        "metrics": {"vi_crimson_judge": 0.6, "abn_fact_f1": 0.75, "sig_error_count": 1},
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            lex_json = td / "lex.json"
            lex_json.write_text(
                json.dumps({"qwen35_s3_imp": {"rouge_l": 71.59, "bleu_4": 60.34}}),
                encoding="utf-8",
            )

            bias_json = td / "bias.json"
            bias_json.write_text(json.dumps({"self_preference_bias_delta": 0.12}), encoding="utf-8")

            s2 = summarize_tier2_jsonl(mistral_jsonl)
            self.assertAlmostEqual(s2["json_valid_rate"], 0.6667, places=4)
            self.assertAlmostEqual(s2["vi_crimson_judge_mean"], 0.5, places=4)
            self.assertAlmostEqual(s2["abn_fact_f1_mean"], 0.7, places=4)
            self.assertAlmostEqual(s2["sig_error_mean"], 1.0, places=4)

            rows = build_master_rows(
                split="val",
                tier1_summary_json=t1_summary,
                mistral_runs=[("qwen35_s3_imp", mistral_jsonl)],
                medgemma_runs=[("qwen35_s3_imp", medgemma_jsonl)],
                lexical_json=lex_json,
                bias_delta_json=bias_json,
            )
            self.assertEqual(len(rows), 1)
            r = rows[0]
            self.assertEqual(r["rouge_l"], 71.59)
            self.assertEqual(r["mistral_vi_crimson_judge"], 0.5)
            self.assertEqual(r["medgemma_vi_crimson_judge"], 0.6)
            self.assertEqual(r["self_preference_bias_delta"], 0.12)

            out_csv = td / "summary_all_models.csv"
            write_master_csv(rows, out_csv)
            with out_csv.open("r", encoding="utf-8-sig", newline="") as f:
                parsed_rows = list(csv.DictReader(f))
            self.assertEqual(len(parsed_rows), 1)
            self.assertEqual(list(parsed_rows[0].keys()), MASTER_COLUMNS)

            md = render_markdown_table(rows)
            self.assertIn("qwen35_s3_imp", md)
            self.assertIn("0.5000", md)

    def test_qwen_ctrl_script_hygiene(self) -> None:
        raw = (REPO_ROOT / "jobs/clinical_eval/run_judge_qwen27b_control.sh").read_bytes()
        self.assertNotIn(b"\r", raw)
        text = raw.decode("utf-8")
        self.assertIn("HF_TOKEN_PATH", text)
        self.assertIn("--load-in-4bit", text)
        self.assertIn("gptqmodel", text)


if __name__ == "__main__":
    unittest.main()
