"""Unit tests verifying all 6 real ViX-Ray Val bugs, Vi-CRIMSON, FICS v2.0 & Vi-RadJudge gate."""

import unittest

from vi_clinical_eval.tier1_extractor import Tier1Extractor
from vi_clinical_eval.viradjudge_builder import _build_fixed_adversarial_bank, score_tier1_on_radjudge
from vi_clinical_eval.vn_rad_normalizer import expand_shared_subject_plus, normalize_text, split_and_stitch_bullets


class TestNormalizerAndTier1(unittest.TestCase):
    def setUp(self) -> None:
        self.ext = Tier1Extractor()

    def test_bug1_tone_typo_and_glued_words(self) -> None:
        self.assertEqual(normalize_text("Vôi hoá thành quai ĐMC."), "vôi hóa thành quai động mạch chủ.")
        self.assertIn("hoành hai bên", normalize_text("Tù nhẹ góc sườn hoànhhai bên."))
        self.assertIn("tổn thương kẽ", normalize_text("tổn thưỡng kẽ hai phổi."))

    def test_bug2_orphan_bullet_stitching(self) -> None:
        raw = "- Hình ảnh gãy cung trước xương sườn 7.\n- 8.\n- 9 bên phải."
        bullets = split_and_stitch_bullets(raw)
        self.assertEqual(len(bullets), 1)
        self.assertIn("bên phải", bullets[0])
        findings = self.ext.extract(raw)
        frac = [f for f in findings if f.entity_id == "acute_fracture"]
        self.assertEqual(len(frac), 1)
        self.assertEqual(frac[0].laterality, "right")

    def test_bug3_shared_subject_plus(self) -> None:
        clauses = expand_shared_subject_plus("quai động mạch chủ vồng + vôi hóa.")
        self.assertEqual(clauses, ["quai động mạch chủ vồng", "quai động mạch chủ vôi hóa"])
        findings = self.ext.extract("- Quai động mạch chủ vồng+ vôi hóa.")
        ids = {f.entity_id for f in findings}
        self.assertIn("aortic_unfolding", ids)
        self.assertIn("aortic_calcification", ids)
        self.assertNotIn("fibrosis_tb_sequelae", ids)

    def test_bug4_pseudo_negation_khong_deu_and_dich_mang_phoi(self) -> None:
        txt = "- Hình ảnh mờ không đều thùy dưới phổi phải.\n- Dịch màng phổi phải."
        findings = {f.entity_id: f for f in self.ext.extract(txt)}
        self.assertIn("consolidation_pneumonia", findings)
        self.assertEqual(findings["consolidation_pneumonia"].polarity, "positive")
        self.assertIn("pleural_effusion", findings)
        self.assertEqual(findings["pleural_effusion"].laterality, "right")

    def test_bug5_unpunctuated_runon_laterality_attachment(self) -> None:
        txt = "- Hình ảnh đám mờ vị trí 1/3 trên trường phổi phải dày tổ chức kẽ rải rác hai phổi."
        findings = {f.entity_id: f for f in self.ext.extract(txt)}
        self.assertIn("interstitial_lesion", findings)
        self.assertEqual(findings["interstitial_lesion"].laterality, "bilateral")

    def test_bug6_real_sample39_emergent_miss(self) -> None:
        ref = (
            "- Hình ảnh xẹp phổi phải do tràn khí màng phổi.\n"
            "- Tràn khí dưới da phần mềm nền cổ và thành ngực phải.\n"
            "- Gãy cung bên xương sườn III.\n- VI.\n- VII và cung sau xương sườn IV.\n- V phải."
        )
        pred = "- Hình ảnh bóng tim to."
        res = self.ext.score_pair(ref, pred, age=55)
        missed_ids = {m["entity_id"] for m in res["missed"]}
        self.assertIn("pneumothorax", missed_ids)
        self.assertIn("atelectasis", missed_ids)
        self.assertIn("subcutaneous_emphysema", missed_ids)
        self.assertIn("acute_fracture", missed_ids)
        self.assertLess(res["vi_crimson"], 0.0)

    def test_context_rules_age_and_supine(self) -> None:
        ao_old = self.ext.extract("Vôi hóa thành quai động mạch chủ.", age=76)[0]
        ao_young = self.ext.extract("Vôi hóa thành quai động mạch chủ.", age=38)[0]
        self.assertEqual(ao_old.weight, 0.25)
        self.assertEqual(ao_young.weight, 0.5)

        cm_upright = self.ext.extract("Bóng mờ tim to.")[0]
        cm_supine = self.ext.extract("Bóng mờ tim to (tư thế nằm).")[0]
        self.assertEqual(cm_upright.weight, 0.5)
        self.assertEqual(cm_supine.weight, 0.25)

    def test_fics_v2_entailment_and_critical_omission(self) -> None:
        ok = self.ext.score_fics(
            "Phổi hai bên kém sáng mờ kính rải rác rốn phổi tăng đậm nhẹ.",
            "Hình ảnh nghĩ nhiều đến tổn thương phổi kẽ.",
        )
        self.assertEqual(ok["fics_v2"], 1.0)
        self.assertEqual(ok["n_unsupported"], 0)

        bad = self.ext.score_fics(
            "Tràn khí màng phổi phải. Bóng tim không to.",
            "Bóng tim to.",
        )
        self.assertEqual(bad["n_contra"], 1)
        self.assertEqual(bad["n_crit_omit"], 1)
        self.assertLess(bad["fics_v2"], 0.5)

    def test_viradjudge_160_gate_passes(self) -> None:
        cases = [c.to_dict() for c in _build_fixed_adversarial_bank()]
        self.assertEqual(len(cases), 160)
        report = score_tier1_on_radjudge(cases, extractor=self.ext)
        self.assertTrue(report["gate_pass"], msg=f"Vi-RadJudge failures: {report['failures'][:5]}")
        self.assertEqual(report["overall_accuracy"], 1.0, msg=f"Vi-RadJudge failures: {report['failures']}")
        self.assertEqual(report["min_category_accuracy"], 1.0)
        self.assertEqual(report["severity_monotonicity"], 1.0)
        self.assertEqual(report["paraphrase_invariance"], 1.0)

    def test_fraction_1_3_and_html_gt_preserved(self) -> None:
        self.assertIn("1/3 giữa xương đòn phải", normalize_text("Gãy 1/3 giữa xương đòn phải."))
        self.assertIn("iii đến vi", normalize_text("Gãy cung xương sườn III-&gt;VI bên phải."))
        f_frac = self.ext.extract("Gãy 1/3 giữa xương đòn phải.")
        self.assertTrue(any(f.entity_id == "acute_fracture" and f.laterality == "right" for f in f_frac))

    def test_digit_two_bilateral_without_breaking_rib_numbers(self) -> None:
        self.assertIn("hai bên", normalize_text("Tổn thương vùng đỉnh phổi 2 bên."))
        self.assertIn("hai phổi", normalize_text("Mờ nốt đám rải rác 2 phổi."))
        rib = normalize_text("Gãy cung sau xương sườn 1, 2 bên trái.")
        self.assertIn("1, 2 bên trái", rib)
        self.assertNotIn("1, hai bên", rib)

    def test_hydropneumothorax_and_rib_orphan_stitching(self) -> None:
        val502 = (
            "- Hình ảnh mờ không đều phổi phải.\n"
            "- Tràn khí.\n- tràn dịch màng phổi phải.\n"
            "- Gãy xương sườn từ II- V bên phải."
        )
        f502 = {f.entity_id: f for f in self.ext.extract(val502)}
        self.assertIn("pneumothorax", f502)
        self.assertEqual(f502["pneumothorax"].laterality, "right")
        self.assertIn("pleural_effusion", f502)
        self.assertEqual(f502["pleural_effusion"].laterality, "right")

        val303 = (
            "- Gãy cũ xương sườn từ 3 - 9 bên phải.\n"
            "- xương sườn 6.\n- 7.\n- 9 bên trái."
        )
        f303 = {f.entity_id: f for f in self.ext.extract(val303)}
        self.assertIn("healed_fracture", f303)
        self.assertEqual(f303["healed_fracture"].laterality, "bilateral")

    def test_view_ap_activates_supine_weight_rule(self) -> None:
        cm_pa = self.ext.extract("Bóng mờ tim to.", view="PA")[0]
        cm_ap = self.ext.extract("Bóng mờ tim to.", view="AP")[0]
        self.assertEqual(cm_pa.weight, 0.5)
        self.assertEqual(cm_ap.weight, 0.25)
        self.assertTrue(cm_ap.supine_pose)

        mw_pa = self.ext.extract("Rộng cung tĩnh mạch chủ.", view="PA")[0]
        mw_ap = self.ext.extract("Rộng cung tĩnh mạch chủ.", view="AP")[0]
        self.assertEqual(mw_pa.weight, 1.0)
        self.assertEqual(mw_ap.weight, 0.5)

    def test_diffuse_vs_lateralized_ler_unbiased(self) -> None:
        # Diffuse entity: omitting 'hai phổi' in Impression MUST NOT trigger LER
        res_diff = self.ext.score_pair("Tổn thương phổi kẽ hai phổi.", "Tổn thương phổi kẽ.")
        self.assertEqual(res_diff["laterality_errors"], [])
        self.assertEqual(res_diff["vi_crimson"], 1.0)

        # Focal lateralized entity: right vs left MUST trigger LER
        res_focal = self.ext.score_pair("Tràn dịch màng phổi phải.", "Tràn dịch màng phổi trái.")
        self.assertEqual(len(res_focal["laterality_errors"]), 1)
        self.assertEqual(res_focal["laterality_errors"][0]["entity_id"], "pleural_effusion")

    def test_heart_failure_and_emphysema_fics_entailment(self) -> None:
        fics_hf = self.ext.score_fics(
            "Phổi hai bên kém sáng mờ kính rải rác rốn phổi hai bên tăng đậm rộng. Bóng mờ tim to các cung tim rộng.",
            "Hình ảnh nghĩ nhiều đến suy tim. Tổn thương phổi kẽ.",
        )
        self.assertEqual(fics_hf["n_contra"], 0)
        self.assertEqual(fics_hf["n_unsupported"], 0)
        self.assertEqual(fics_hf["fics_v2"], 1.0)

        fics_emp = self.ext.score_fics(
            "Phổi hai bên quá sáng hai đáy, mờ kính rải rác, mờ dạng dải đáy phổi phải. Bờ vòm hoành hai bên thấp, hai góc sườn hoành nhọn.",
            "Hình ảnh nghĩ nhiều đến khí phế thũng. mờ dạng dải đáy phổi phải.",
        )
        self.assertEqual(fics_emp["n_contra"], 0)
        self.assertEqual(fics_emp["n_unsupported"], 0)

    def test_rare_cutoffs_and_per_sample_contract(self) -> None:
        from vi_clinical_eval.contracts import UnifiedRecord

        recs = [
            UnifiedRecord(
                sample_idx=0, model="m", stage=2, split="val", view="PA",
                ref_impressions="Tràn khí màng phổi phải.",
                gen_impressions="Bóng mờ tim to.",
            ),
            UnifiedRecord(
                sample_idx=1, model="m", stage=2, split="val", view="AP",
                ref_impressions="Tổn thương phổi kẽ.",
                gen_impressions="Tổn thương phổi kẽ.",
            ),
        ]
        metrics, per_s = self.ext.evaluate_records(recs, field="impressions")
        self.assertIsNotNone(metrics["rare_macro_recall_2pct"])
        self.assertIn("ler_denom", metrics)
        self.assertIn("explicit_normal_ref_count", metrics)
        self.assertIn("ref_entities", per_s[0])
        self.assertIn("pred_entities", per_s[0])

    def test_loader_accepts_capitalized_ages_metadata(self) -> None:
        import json, tempfile
        from pathlib import Path
        from vi_clinical_eval.loader import convert_predictions

        with tempfile.TemporaryDirectory() as td:
            p_pred = Path(td) / "pred.jsonl"
            p_meta = Path(td) / "meta.jsonl"
            p_pred.write_text(
                json.dumps({"sample_idx": 0, "references": {"impressions": "Bóng tim to."}, "generated": {"impressions": "Bóng tim to."}}) + "\n",
                encoding="utf-8",
            )
            p_meta.write_text(
                json.dumps({"sample_idx": 0, "Ages": "74", "sex": "Nam", "view": "AP"}) + "\n",
                encoding="utf-8",
            )
            recs = convert_predictions(p_pred, model="qwen35_4b", stage=2, split="val", metadata_path=p_meta)
            self.assertEqual(recs[0].age, 74)
            self.assertEqual(recs[0].view, "AP")
            self.assertEqual(recs[0].sex, "nam")

    def test_export_metadata_blocks_test_split(self) -> None:
        from vi_clinical_eval.vocab_profiler import export_hf_metadata_jsonl

        with self.assertRaises(ValueError):
            export_hf_metadata_jsonl("test", "unused_test_meta.jsonl", allow_frozen_test=False)


if __name__ == "__main__":
    unittest.main()
