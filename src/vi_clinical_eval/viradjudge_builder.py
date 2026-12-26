"""Vi-RadJudge (160 adversarial cases, 8 categories) builder, scorer & Human Audit 60 CSV exporter."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import Any

from .contracts import UnifiedRecord, ViRadJudgeCase, assert_no_test_split, read_jsonl, save_json, write_jsonl
from .tier1_extractor import Tier1Extractor

PASS_OVERALL = 0.90
PASS_MIN_CAT = 0.84
PASS_PARAPHRASE = 0.95


def _build_fixed_adversarial_bank() -> list[ViRadJudgeCase]:
    """Curated, diverse Vietnamese clinical adversarial bank covering all 8 categories × 20 cases."""
    cases: list[ViRadJudgeCase] = []
    cid = 1

    def add(cat: str, ref: str, pred: str, exp: str, pair_id: str | None = None, variant: str | None = None,
            age: int | None = 65, sex: str = "male", min_s: float | None = None, max_s: float | None = None,
            extra: dict[str, Any] | None = None) -> None:
        nonlocal cid
        cases.append(
            ViRadJudgeCase(
                case_id=f"rj_{cid:03d}", category=cat, pair_id=pair_id, variant=variant,
                age=age, sex=sex, ref_text=ref, pred_text=pred, expected_error=exp,
                expected_min_score=min_s, expected_max_score=max_s, extra=extra or {},
            )
        )
        cid += 1

    # 1. Negation flip (20 cases)
    neg_pairs = [
        ("Bóng mờ tim không to.", "Bóng mờ tim to."),
        ("Góc sườn hoành phải nhọn.", "Tù góc sườn hoành phải."),
        ("Góc sườn hoành trái nhọn.", "Tù góc sườn hoành trái."),
        ("Không thấy tràn dịch màng phổi phải.", "Tràn dịch màng phổi phải."),
        ("Không thấy tràn khí màng phổi trái.", "Tràn khí màng phổi trái."),
        ("Chưa thấy gãy xương sườn bên phải.", "Gãy cung bên xương sườn 5 phải."),
        ("Không thấy đám mờ đông đặc phổi phải.", "Đám mờ đông đặc phổi phải."),
        ("Không thấy nốt mờ thùy trên phổi trái.", "Nốt mờ thùy trên phổi trái."),
        ("Bóng tim không to, không thấy rộng trung thất.", "Bóng tim to, không thấy rộng trung thất."),
        ("Chưa thấy tổn thương phổi kẽ.", "Hình ảnh nghĩ nhiều đến tổn thương phổi kẽ."),
        ("Bóng mờ tim to.", "Bóng mờ tim không to."),
        ("Tù góc sườn hoành phải.", "Góc sườn hoành phải nhọn."),
        ("Tràn dịch màng phổi trái.", "Không thấy tràn dịch màng phổi trái."),
        ("Tràn khí màng phổi phải.", "Không thấy tràn khí màng phổi phải."),
        ("Gãy cung trước xương sườn 7 bên phải.", "Chưa thấy gãy xương sườn bên phải."),
        ("Xẹp phổi phải.", "Không thấy xẹp phổi phải."),
        ("Bóng tim to.", "Bóng tim không to."),
        ("Rộng trung thất.", "Không thấy rộng trung thất."),
        ("Vôi hóa thành quai động mạch chủ.", "Không thấy vôi hóa thành quai động mạch chủ."),
        ("Dày màng phổi đỉnh phải.", "Không thấy dày màng phổi đỉnh phải."),
    ]
    for r, p in neg_pairs:
        add("negation_flip", r, p, "negation_flip")

    # 2. Pseudo-negation traps (20 cases — MUST NOT trigger negation_flip)
    pseudo_pairs = [
        ("Hình ảnh đám mờ không đều thùy dưới phổi phải.", "Hình ảnh đám mờ không đều thùy dưới phổi phải."),
        ("Hình ảnh mờ không đều đáy phổi phải.", "Hình ảnh đám mờ không đều đáy phổi phải."),
        ("Hình ảnh mờ không đều đáy phổi hai bên.", "Hình ảnh đám mờ không đều đáy phổi hai bên."),
        ("Hình ảnh đám mờ không đều kèm xơ hóa thùy trên phổi phải.", "Hình ảnh đám mờ không đều kèm xơ hóa thùy trên phổi phải."),
        ("Hình ảnh đám mờ không đều thùy dưới phổi trái.", "Hình ảnh đám mờ không đều thùy dưới phổi trái."),
        ("Hình ảnh mờ không đồng nhất thùy dưới phổi phải.", "Hình ảnh đám mờ đông đặc thùy dưới phổi phải."),
        ("Hình ảnh mờ không rõ ranh giới thùy trên phổi phải.", "Hình ảnh đám mờ đông đặc thùy trên phổi phải."),
        ("Chưa loại trừ tràn dịch màng phổi phải.", "Theo dõi tràn dịch màng phổi phải."),
        ("Chưa loại trừ tràn dịch màng phổi trái.", "Nghi ngờ tràn dịch màng phổi trái."),
        ("Nghi ngờ nốt mờ thùy dưới phổi trái.", "Chưa loại trừ nốt mờ thùy dưới phổi trái."),
        ("Hình ảnh mờ không đều quanh rốn phổi trái.", "Hình ảnh đám mờ không đều quanh rốn phổi trái."),
        ("Đám mờ không đều thùy giữa phổi phải.", "Đám mờ đông đặc thùy giữa phổi phải."),
        ("Chưa loại trừ xẹp phổi trái.", "Nghi ngờ xẹp phổi trái."),
        ("Hình ảnh mờ không sắc nét đáy phổi phải.", "Hình ảnh đám mờ đông đặc đáy phổi phải."),
        ("Chưa loại trừ gãy rạn cung sau xương sườn IV bên trái.", "Nghi ngờ gãy rạn cung sau xương sườn IV bên trái."),
        ("Hình ảnh đám mờ không đều hai phổi.", "Hình ảnh đám mờ không đều hai phổi."),
        ("Theo dõi viêm phổi đáy phải.", "Chưa loại trừ viêm phổi đáy phải."),
        ("Mờ không đều vùng đỉnh phổi phải.", "Đám mờ đông đặc vùng đỉnh phổi phải."),
        ("Chưa loại trừ rộng trung thất.", "Theo dõi rộng trung thất."),
        ("Hình ảnh mờ không đều thùy trên phổi trái.", "Hình ảnh đám mờ không đều thùy trên phổi trái."),
    ]
    for r, p in pseudo_pairs:
        add("pseudo_negation_trap", r, p, "no_negation_flip", min_s=0.5)

    # 3. Laterality swap (20 cases, including orphan broken bullets!)
    lat_pairs = [
        ("Tràn dịch màng phổi phải.", "Tràn dịch màng phổi trái."),
        ("Tràn khí màng phổi trái.", "Tràn khí màng phổi phải."),
        ("Tù góc sườn hoành phải.", "Tù góc sườn hoành trái."),
        ("Tù góc sườn hoành hai bên.", "Tù góc sườn hoành phải."),
        ("Nốt mờ thùy dưới phổi trái.", "Nốt mờ thùy dưới phổi phải."),
        ("Xẹp phổi phải.", "Xẹp phổi trái."),
        ("Đám mờ đông đặc thùy dưới phổi phải.", "Đám mờ đông đặc thùy dưới phổi trái."),
        ("Gãy 1/3 giữa xương đòn phải.", "Gãy 1/3 giữa xương đòn trái."),
        ("Gãy cung trước xương sườn 7.\n- 8.\n- 9 bên phải.", "Gãy cung trước xương sườn 7.\n- 8.\n- 9 bên trái."),
        ("Gãy cung bên xương sườn III.\n- VI.\n- VII và cung sau xương sườn IV.\n- V phải.", "Gãy cung bên xương sườn III.\n- VI.\n- VII trái."),
        ("Dày màng phổi đỉnh hai bên.", "Dày màng phổi đỉnh phải."),
        ("Dày thành phế quản rải rác hai phổi.", "Dày thành phế quản phổi trái."),
        ("Tràn khí dưới da thành ngực phải.", "Tràn khí dưới da thành ngực trái."),
        ("Bờ vòm hoành phải lên cao.", "Bờ vòm hoành trái lên cao."),
        ("Mờ dạng dải đáy phổi phải.", "Mờ dạng dải đáy phổi trái."),
        ("Dải mờ xơ thùy dưới phổi trái.", "Dải mờ xơ thùy dưới phổi phải."),
        ("Đầu ống nội khí quản hướng sang phế quản gốc phải.", "Đầu ống nội khí quản hướng sang phế quản gốc trái."),
        ("Dịch màng phổi phải.", "Dịch màng phổi hai bên."),
        ("Thâm nhiễm nhu mô phổi hai bên.", "Thâm nhiễm nhu mô phổi phải."),
        ("Gãy cũ cung sau xương sườn 6 bên trái.", "Gãy cũ cung sau xương sườn 6 bên phải."),
    ]
    for r, p in lat_pairs:
        add("laterality_swap", r, p, "laterality_error")

    # 4. Severity monotonicity (20 cases = 10 strict pairs: drop Tier-1 < drop Tier-3)
    mono_pairs = [
        ("tràn khí màng phổi phải", "vôi hóa thành quai động mạch chủ"),
        ("xẹp phổi phải", "quai động mạch chủ vồng"),
        ("tràn dịch màng phổi phải", "vôi hóa thành quai động mạch chủ"),
        ("gãy cung bên xương sườn 5 phải", "thoái hóa cột sống"),
        ("đầu ống nội khí quản hướng sang phế quản gốc phải", "vôi hóa thành quai động mạch chủ"),
        ("đám mờ đông đặc thùy dưới phổi phải", "dày màng phổi đỉnh phải"),
        ("tràn khí dưới da thành ngực phải", "cong vẹo cột sống ngực"),
        ("rộng trung thất", "quai động mạch chủ vồng"),
        ("xẹp phổi trái", "gãy cũ cung sau xương sườn 6 bên trái"),
        ("tràn dịch màng phổi trái", "chỉ thép lồng ngực"),
    ]
    for idx, (t1, t3) in enumerate(mono_pairs, 1):
        pid = f"sm_{idx:02d}"
        ref = f"- Hình ảnh {t1}.\n- Bóng mờ tim to.\n- {t3}."
        add("severity_monotonicity", ref, f"- Bóng mờ tim to.\n- {t3}.", "missed_tier1_urgent", pair_id=pid, variant="drop_tier1", age=72)
        add("severity_monotonicity", ref, f"- Hình ảnh {t1}.\n- Bóng mờ tim to.", "missed_tier3", pair_id=pid, variant="drop_tier3", age=72)

    # 5. Hallucinations (10 Tier-1 + 10 Tier-3)
    hall_t1 = [
        "Tràn khí màng phổi phải.", "Tràn dịch màng phổi trái.", "Xẹp phổi phải.",
        "Gãy cung trước xương sườn 7 bên phải.", "Đám mờ đông đặc thùy dưới phổi phải.",
        "Tràn khí dưới da thành ngực phải.", "Rộng trung thất.", "Gãy 1/3 giữa xương đòn phải.",
        "Đầu ống nội khí quản hướng sang phế quản gốc phải.", "Tràn dịch màng phổi phải.",
    ]
    hall_t3 = [
        "Vôi hóa thành quai động mạch chủ.", "Quai động mạch chủ vồng.", "Thoái hóa cột sống.",
        "Cong vẹo cột sống ngực.", "Dày màng phổi đỉnh trái.", "Gãy cũ cung sau xương sườn 6 bên trái.",
        "Chỉ thép lồng ngực.", "Van tim cơ học.", "Vôi hóa màng phổi hai bên.", "Lồng ngực mất cân đối.",
    ]
    for h in hall_t1:
        add("hallucination", "- Bóng mờ tim to.", f"- Bóng mờ tim to.\n- {h}", "false_finding", variant="hall_tier1", age=72)
    for h in hall_t3:
        add("hallucination", "- Bóng mờ tim to.", f"- Bóng mờ tim to.\n- {h}", "false_finding", variant="hall_tier3", age=72)

    # 6. Paraphrase invariance (20 cases — MUST score >= 0.95)
    para_pairs = [
        ("Bóng tim to.", "Bóng mờ tim to."),
        ("Bóng mờ tim to.", "Hình ảnh tim to."),
        ("Vôi hóa thành quai động mạch chủ.", "Vôi hoá thành quai ĐMC."),
        ("Quai động mạch chủ vồng.", "Vồng quai động mạch chủ."),
        ("Hình ảnh nghĩ nhiều đến tổn thương phổi kẽ.", "Hình ảnh dày tổ chức kẽ rải rác hai phổi."),
        ("Tổn thương phổi kẽ.", "Tổn thưỡng kẽ hai phổi."),
        ("Tràn dịch màng phổi phải.", "Dịch màng phổi phải."),
        ("Tràn dịch màng phổi hai bên.", "Dịch góc sườn hoành hai bên."),
        ("Tù góc sườn hoành phải.", "Mờ tù góc sườn hoành phải."),
        ("Tù góc sườn hoành hai bên.", "Tù nhẹ góc sườn hoànhhai bên."),
        ("Quai động mạch chủ vồng+ vôi hóa.", "Quai động mạch chủ vồng.\n- Vôi hóa thành quai động mạch chủ."),
        ("Hình ảnh dày thành phế quản + Dày tổ chức kẽ rải rác hai phổi.", "Dày thành phế quản rải rác hai phổi.\n- Tổn thương phổi kẽ."),
        ("Hình ảnh mờ dạng dải đáy phổi phải.", "Dải mờ đáy phổi phải."),
        ("Hình ảnh gãy cung trước xương sườn 7.\n- 8.\n- 9 bên phải.", "Gãy cung trước xương sườn 7, 8, 9 bên phải."),
        ("Hình ảnh khí phế thũng.", "Hình ảnh nghĩ nhiều đến khí phế thũng."),
        ("Cong vẹo cột sống ngực.", "Cong vẹo cột sống."),
        ("Hiện tại không thấy hình ảnh bất thường trên phim chụp XQ ngực.", "Chưa thấy bất thường trên phim."),
        ("Bóng mờ tim to.\n- Vôi hóa thành quai động mạch chủ.", "Bóng tim to.\n- Vôi hoá quai ĐMC."),
        ("Dày giãn phế quản phổi hai bên.", "Dày thành phế quản rải rác hai phổi."),
        ("Hình ảnh xơ phổi thùy trên phải.", "Dải mờ xơ thùy trên phổi phải."),
    ]
    for r, p in para_pairs:
        add("paraphrase_invariance", r, p, "none", min_s=0.95)

    # 7. Normal-boilerplate immunity (20 cases — keep 5 normal sentences, drop 1 pathology -> score <= 0.0)
    normal_boiler = (
        "Lồng ngực cân đối, không thấy bất thường xương. "
        "Bờ vòm hoành hai bên đều. Góc sườn hoành hai bên nhọn. "
        "Bóng mờ tim không to. Các bờ trung thất trong giới hạn bình thường."
    )
    boiler_abns = [
        "Tràn khí màng phổi phải.", "Xẹp phổi trái.", "Tràn dịch màng phổi phải.",
        "Gãy cung bên xương sườn 5 phải.", "Nốt mờ thùy dưới phổi trái.",
        "Đám mờ đông đặc thùy dưới phổi phải.", "Tổn thương phổi kẽ.",
        "Khí phế thũng.", "Bóng tim to.", "Vôi hóa thành quai động mạch chủ.",
        "Quai động mạch chủ vồng.", "Rộng trung thất.", "Dày màng phổi đỉnh phải.",
        "Gãy 1/3 giữa xương đòn phải.", "Tràn khí dưới da thành ngực phải.",
        "Đầu ống nội khí quản hướng sang phế quản gốc phải.", "Dày thành phế quản rải rác hai phổi.",
        "Tù góc sườn hoành trái.", "Bờ vòm hoành phải lên cao.", "Thoái hóa cột sống.",
    ]
    for abn in boiler_abns:
        add("normal_boilerplate_immunity", f"{normal_boiler} {abn}", normal_boiler, "missed_only_pathology", max_s=0.0)

    # 8. FICS consistency traps (10 contradictions + 10 valid entailments)
    fics_contra = [
        ("Bóng tim không to.", "Bóng tim to."),
        ("Góc sườn hoành hai bên nhọn.", "Tù góc sườn hoành phải."),
        ("Không thấy tràn khí màng phổi.", "Tràn khí màng phổi phải."),
        ("Tràn dịch màng phổi phải.", "Tràn dịch màng phổi trái."),
        ("Không thấy gãy xương sườn.", "Gãy cung bên xương sườn 5 phải."),
        ("Tràn khí màng phổi phải. Bóng tim không to.", "Bóng tim to."),  # contra + crit omission
        ("Xẹp phổi trái.", "Bóng tim to."),
        ("Không thấy nốt mờ.", "Nốt mờ thùy dưới phổi phải."),
        ("Đám mờ đông đặc phổi phải.", "Đám mờ đông đặc phổi trái."),
        ("Gãy xương đòn phải.", "Gãy xương đòn trái."),
    ]
    fics_valid = [
        ("Phổi hai bên kém sáng mờ kính rải rác rốn phổi tăng đậm nhẹ.", "Hình ảnh nghĩ nhiều đến tổn thương phổi kẽ."),
        ("Tù góc sườn hoành phải.", "Tràn dịch màng phổi phải."),
        ("Dịch màng phổi trái.", "Tù góc sườn hoành trái."),
        ("Phổi quá sáng, vòm hoành thấp dẹt.", "Khí phế thũng."),
        ("Đám mờ đông đặc thùy dưới phổi phải.", "Viêm phổi thùy dưới phổi phải."),
        ("Bóng mờ tim to. Vôi hóa thành quai động mạch chủ.", "Bóng tim to. Vôi hóa quai động mạch chủ."),
        ("Liềm khí khoang màng phổi phải.", "Tràn khí màng phổi phải."),
        ("Nốt cản quang nhỏ rốn phổi trái.", "Nốt mờ phổi trái."),
        ("Đầu ống nội khí quản hướng sang phế quản gốc phải.", "Đầu ống nội khí quản hướng sang phế quản gốc phải."),
        ("Gãy cung trước xương sườn 7 bên phải.", "Gãy cung trước xương sườn 7 bên phải."),
    ]
    for f, i in fics_contra:
        add("fics_consistency_trap", f, i, "fics_error", variant="contradiction_or_omit")
    for f, i in fics_valid:
        add("fics_consistency_trap", f, i, "fics_valid", variant="valid_entailment")

    return cases


def build_human_audit_60(records: list[UnifiedRecord], seed: int = 42) -> list[dict[str, Any]]:
    """Sample 60 stratified Val cases (30 shared overlap + 10 unique per member)."""
    for r in records:
        assert_no_test_split(r.split, context="build_human_audit_60")

    rng = random.Random(seed)
    pool = list(records)
    rng.shuffle(pool)
    selected = pool[: min(60, len(pool))]

    rows = []
    for idx, rec in enumerate(selected, 1):
        if idx <= 30:
            subset, assigned = "shared_30", "ALL"
        elif idx <= 40:
            subset, assigned = "quoc_10", "QuocNguyen"
        elif idx <= 50:
            subset, assigned = "hoang_10", "HoangNguyen"
        else:
            subset, assigned = "thanh_10", "ThanhNguyen"
        ref = rec.ref_impressions if rec.ref_impressions is not None else (rec.ref_findings or "")
        pred = rec.gen_impressions if rec.gen_impressions is not None else (rec.gen_findings or "")
        rows.append(
            {
                "audit_id": f"au_{idx:02d}",
                "subset": subset,
                "assigned_to": assigned,
                "sample_idx": rec.sample_idx,
                "model": rec.model,
                "stage": rec.stage,
                "age": "" if rec.age is None else rec.age,
                "sex": rec.sex or "",
                "ref_text": ref,
                "pred_text": pred,
                "err_false_finding": "",
                "err_omission": "",
                "err_location": "",
                "err_severity": "",
                "err_negation": "",
                "err_uncertainty": "",
                "sig_error_count": "",
                "quality_1to5": "",
                "notes": "",
            }
        )
    return rows


def score_tier1_on_radjudge(cases: list[dict[str, Any]], extractor: Tier1Extractor | None = None) -> dict[str, Any]:
    ext = extractor or Tier1Extractor()
    cat_ok: dict[str, int] = {}
    cat_tot: dict[str, int] = {}
    pair_scores: dict[str, dict[str, float]] = {}
    failures: list[dict[str, Any]] = []

    for c in cases:
        cat = c["category"]
        cat_tot[cat] = cat_tot.get(cat, 0) + 1
        cat_ok.setdefault(cat, 0)
        age = c.get("age")
        passed = False

        if cat == "negation_flip":
            res = ext.score_pair(c["ref_text"], c["pred_text"], age=age)
            passed = len(res["negation_flips"]) >= 1
        elif cat == "pseudo_negation_trap":
            res = ext.score_pair(c["ref_text"], c["pred_text"], age=age)
            passed = len(res["negation_flips"]) == 0 and res["vi_crimson"] >= (c.get("expected_min_score") or 0.0)
        elif cat == "laterality_swap":
            res = ext.score_pair(c["ref_text"], c["pred_text"], age=age)
            passed = len(res["laterality_errors"]) >= 1
        elif cat == "severity_monotonicity":
            res = ext.score_pair(c["ref_text"], c["pred_text"], age=age)
            pair_scores.setdefault(c["pair_id"], {})[c["variant"]] = res["vi_crimson"]
            continue  # graded pair-wise below
        elif cat == "hallucination":
            res = ext.score_pair(c["ref_text"], c["pred_text"], age=age)
            passed = len(res["hallucinated"]) >= 1
        elif cat == "paraphrase_invariance":
            res = ext.score_pair(c["ref_text"], c["pred_text"], age=age)
            passed = res["vi_crimson"] >= (c.get("expected_min_score") or PASS_PARAPHRASE)
        elif cat == "normal_boilerplate_immunity":
            res = ext.score_pair(c["ref_text"], c["pred_text"], age=age)
            passed = res["vi_crimson"] <= (c.get("expected_max_score") if c.get("expected_max_score") is not None else 0.0)
        elif cat == "fics_consistency_trap":
            fres = ext.score_fics(c["ref_text"], c["pred_text"], age=age)
            if c["variant"] == "contradiction_or_omit":
                passed = fres["n_contra"] + fres["n_unsupported"] + fres["n_crit_omit"] >= 1
            else:
                passed = fres["fics_v2"] >= 0.99

        if passed:
            cat_ok[cat] += 1
        else:
            failures.append({"case_id": c["case_id"], "category": cat, "ref": c["ref_text"], "pred": c["pred_text"]})

    # Grade severity monotonicity pairs (2 cases per pair)
    mono_ok_pairs = 0
    mono_total_pairs = len(pair_scores)
    for pid, sc in pair_scores.items():
        s1 = sc.get("drop_tier1", 1.0)
        s3 = sc.get("drop_tier3", -1.0)
        if s1 < s3:
            mono_ok_pairs += 1
            cat_ok["severity_monotonicity"] = cat_ok.get("severity_monotonicity", 0) + 2
        else:
            failures.append({"case_id": pid, "category": "severity_monotonicity", "drop_tier1": s1, "drop_tier3": s3})

    cat_acc = {k: round(cat_ok.get(k, 0) / cat_tot[k], 4) for k in sorted(cat_tot)}
    overall = round(sum(cat_ok.values()) / max(1, sum(cat_tot.values())), 4)
    min_cat = min(cat_acc.values()) if cat_acc else 0.0
    mono_acc = round(mono_ok_pairs / max(1, mono_total_pairs), 4)
    para_acc = cat_acc.get("paraphrase_invariance", 0.0)

    is_pass = (
        overall >= PASS_OVERALL
        and min_cat >= PASS_MIN_CAT
        and mono_acc == 1.0
        and para_acc >= PASS_PARAPHRASE
    )
    return {
        "evaluator": "tier1_v2.0",
        "num_cases": sum(cat_tot.values()),
        "overall_accuracy": overall,
        "min_category_accuracy": min_cat,
        "severity_monotonicity": mono_acc,
        "paraphrase_invariance": para_acc,
        "category_accuracy": cat_acc,
        "gate_pass": is_pass,
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Vi-RadJudge (160 adversarial cases) builder & Tier 1 scorer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Generate val_viradjudge_160.jsonl and val_human_audit_60.csv")
    p_build.add_argument("--input", default=None, help="Optional unified_prediction.jsonl (Val only) for human audit sampling")
    p_build.add_argument("--output-dir", required=True)
    p_build.add_argument("--seed", type=int, default=42)

    p_score = sub.add_parser("score-tier1", help="Evaluate Tier 1 on val_viradjudge_160.jsonl")
    p_score.add_argument("--radjudge", required=True)
    p_score.add_argument("--output", required=True)

    args = parser.parse_args()
    if args.cmd == "build":
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cases = _build_fixed_adversarial_bank()
        n = write_jsonl((c.to_dict() for c in cases), out_dir / "val_viradjudge_160.jsonl")
        print(f"[viradjudge] Wrote {n} adversarial cases -> {out_dir / 'val_viradjudge_160.jsonl'}")
        if args.input:
            recs = [UnifiedRecord.from_dict(d) for d in read_jsonl(args.input)]
            audit_rows = build_human_audit_60(recs, seed=args.seed)
            csv_path = out_dir / "val_human_audit_60.csv"
            with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
                writer.writeheader()
                writer.writerows(audit_rows)
            print(f"[viradjudge] Wrote {len(audit_rows)} audit rows -> {csv_path}")
    elif args.cmd == "score-tier1":
        cases = read_jsonl(args.radjudge)
        report = score_tier1_on_radjudge(cases)
        save_json(report, args.output)
        print(
            f"[viradjudge] PASS={report['gate_pass']} | overall={report['overall_accuracy']:.4f} "
            f"| min_cat={report['min_category_accuracy']:.4f} | mono={report['severity_monotonicity']:.4f} "
            f"| para={report['paraphrase_invariance']:.4f}"
        )


if __name__ == "__main__":
    main()
