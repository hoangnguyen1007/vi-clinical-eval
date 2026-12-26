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
        self.assertEqual(report["severity_monotonicity"], 1.0)
        self.assertGreaterEqual(report["paraphrase_invariance"], 0.95)


if __name__ == "__main__":
    unittest.main()
