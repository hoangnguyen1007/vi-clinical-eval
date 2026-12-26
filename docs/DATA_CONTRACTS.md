# Giao Ước Dữ Liệu Chung (`DATA_CONTRACTS.md`)

Toàn bộ 3 thành viên (`feat/quoc-tier1`, `feat/hoang-tier2`, `feat/thanh-probes`) **khóa cứng** các định dạng dưới đây để làm việc song song 0 xung đột.

## 1. `unified_prediction.jsonl` (Đầu ra của `loader.py`)

Mỗi dòng là một JSON object đại diện cho đúng 1 mẫu dự đoán:

```json
{
  "sample_idx": 0,
  "model": "qwen35_4b",
  "stage": 3,
  "split": "val",
  "age": 72,
  "sex": "male",
  "view": "PA",
  "ref_findings": "Phổi hai bên kém sáng...",
  "gen_findings": "Phổi hai bên kém sáng...",
  "ref_impressions": "- Bóng tim to.\n- Vôi hóa thành quai động mạch chủ.",
  "gen_impressions": "- Bóng mờ tim to.\n- Quai động mạch chủ vồng.",
  "status": "ok"
}
```

- Với `stage=1`, `ref_impressions` / `gen_impressions` là `null`.
- Với `stage=2`, `ref_findings` / `gen_findings` là `null`.
- Khi thiếu metadata (`age`, `sex`), giá trị là `null` và hệ đo dùng trọng số `base_weight`.

## 2. `val_viradjudge_160.jsonl` (Đầu ra của `viradjudge_builder.py build`)

```json
{
  "case_id": "rj_001",
  "category": "severity_monotonicity",
  "pair_id": "sm_001",
  "variant": "drop_tier1",
  "age": 68,
  "sex": "male",
  "ref_text": "- Hình ảnh tràn khí màng phổi phải.\n- Vôi hóa thành quai động mạch chủ.",
  "pred_text": "- Vôi hóa thành quai động mạch chủ.",
  "expected_error": "missed_tier1_urgent",
  "expected_min_score": null,
  "expected_max_score": null
}
```

8 giá trị `category` chuẩn:
1. `negation_flip` (20 ca)
2. `pseudo_negation_trap` (20 ca)
3. `laterality_swap` (20 ca)
4. `severity_monotonicity` (20 ca / 10 cặp đối chứng A vs B)
5. `hallucination` (20 ca)
6. `paraphrase_invariance` (20 ca)
7. `normal_boilerplate_immunity` (20 ca)
8. `fics_consistency_trap` (20 ca: 10 mâu thuẫn + 10 suy luận hợp lệ)

## 3. `tier1_per_sample.jsonl` & `tier1_metrics.json`

- `tier1_per_sample.jsonl`: lưu `sample_idx`, `vi_crimson`, `matched`, `missed`, `hallucinated`, `negation_flips`, `laterality_errors`, `attr_errors`, `fics_details`, `ref_entities`, `pred_entities`.
- `tier1_metrics.json`: lưu điểm tổng hợp (`vi_crimson_mean`, `vi_crimson_ci95`), `tier1_emergent_recall`, `tier2_actionable_recall`, `rare_macro_recall_5pct`, `rare_macro_recall_2pct`, `normal_specificity`, `abn_f1_micro`, `abn_f1_macro`, `abn_f1_strict_lat_micro`, `ner`, `ler`, `uncertainty_alignment`, `fics_v2`, `fics_contradiction_rate`, `fics_unsupported_rate`, `fics_critical_omission_rate`, `pcr`, `unique_count`, `unique_ratio`, `top1_freq`, `top3_freq`, `jsd`.

## 4. `tier2_<judge>.jsonl` (Đầu ra của `tier2_judge.py`)

Mỗi dòng chứa output raw + JSON đã parse + các chỉ số được Python tự tính lại (không để LLM tự cộng trừ):
- `clinical_reasoning` (3–4 câu ngắn, sinh ĐẦU TIÊN)
- `abnormal_ref_facts`, `abnormal_pred_facts` (loại hoàn toàn normal boilerplate)
- `matched_abnormal`, `missed_findings`, `false_findings`
- `negation_flips`, `location_laterality_errors`, `severity_extent_errors`, `uncertainty_mismatches`
- `vi_crimson_judge`, `abn_fact_precision`, `abn_fact_recall`, `abn_fact_f1`, `sig_error_count`

## 5. `val_human_audit_60.csv`

Mở trực tiếp bằng Excel / Google Sheets (UTF-8 BOM):
`audit_id,subset,assigned_to,sample_idx,model,stage,age,sex,ref_text,pred_text,err_false_finding,err_omission,err_location,err_severity,err_negation,err_uncertainty,sig_error_count,quality_1to5,notes`

- `subset = shared_30`: cả 3 thành viên cùng chấm độc lập (để tính `Krippendorff's α`, `Fleiss' κ`).
- `subset = quoc_10 / hoang_10 / thanh_10`: mỗi người chấm thêm 10 ca riêng (tổng 40 ca/người).
