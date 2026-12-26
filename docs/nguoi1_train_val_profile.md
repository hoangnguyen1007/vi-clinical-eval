# Hồ Sơ Thực Nghiệm ViX-Ray Train (4.320) & Val (540) — Người 1 (`v2.0-rc1`)

> **Cam kết Zero Test Leakage:** Toàn bộ thống kê dưới đây **chỉ** đọc các cột văn bản phi hình ảnh (`findings`, `impressions`, `Ages`, `view`, `Ghi chú`, `Kỹ thuật`, `sex`) từ 28 shard `train-*` (`4.320`) và 4 shard `val-*` (`540`) của `MilitaryHospital175/VNMedical_bv175`. **Tuyệt đối không chạm `test-*.parquet` hay `best_test/predictions.jsonl`.**

---

## 1. Nhân Khẩu Học & Cấu Trúc Báo Cáo (`4.860` mẫu Train + Val)

| Hạng mục | Train (`n = 4.320`) | Val (`n = 540`) | Hệ quả cho `Vi-Clinical-Eval v2.0` |
| :--- | :-: | :-: | :--- |
| Tuổi `>= 60` | `3.320` (`76.85%`) | `419` (`77.59%`) | `aortic_calcification` / `aortic_unfolding` giữ `w = 0.25` |
| Tuổi `50–59` | `670` (`15.51%`) | `77` (`14.26%`) | Giữ `w = 0.25` |
| Tuổi `18–49` | `281` (`6.50%`) | `38` (`7.04%`) | **Nâng `w = 0.50`** cho vôi hóa / vồng quai ĐMC sớm |
| Tuổi `< 18` | `49` (`1.13%`) | `6` (`1.11%`) | **Nâng `w = 0.50`** cho vôi hóa / vồng quai ĐMC sớm |
| Giới tính `Nam / Nữ` | `2.543 / 1.777` | `316 / 224` | Cân đối, không mất mẫu metadata |
| Góc chụp `PA` (đứng) | `3.420` (`79.17%`) | `423` (`78.33%`) | Giữ trọng số chuẩn `cardiomegaly = 0.50`, `mediastinal_widening = 1.00` |
| Góc chụp `AP` (tư thế nằm ngửa) | **`735` (`17.01%`)** | **`94` (`17.41%`)** | **Kích hoạt `supine_pose == true`** → hạ `cardiomegaly` `0.50 → 0.25` & `mediastinal_widening` `1.00 → 0.50` |
| Góc chụp `LATERAL` (nghiêng) | `165` (`3.82%`) | `23` (`4.26%`) | Phân tích riêng khi cần |
| Báo cáo Impressions duy nhất | `1.138` (`26.34%`) | `201` (`37.22%`) | So với S2 Val chỉ còn **`9` (`1.67%`)** → Mode Collapse rõ rệt |
| Dòng bullet gãy (`orphan`) trong Imp | `49` | `8` | Đã vá tự động bằng `orphan_bullet_stitcher` |
| Dòng ghép dấu `+` (`Imp / Fnd`) | `26 / 48` | `6 / 10` | Đã vá bằng `expand_shared_subject_plus` |
| Độ phủ trích xuất (`unmatched_docs`) | Imp: `36` (`0.83%`) · Fnd: `1` (`0.02%`) | **Imp: `0` (`0.00%`) · Fnd: `0` (`0.00%`)** | `100%` độ phủ trên tập Val |
| Ca bình thường tường minh (`normal_exam`) | **Imp: `12` (`0.28%`)** · Fnd: `38` (`0.88%`) | **Imp: `4` (`0.74%`)** · Fnd: `3` (`0.56%`) | Bác bỏ giả thuyết *"lặp 166/540 do ảnh bình thường"* |
| Ca `0` bất thường (`zero_abnormal_docs`) | Imp: `48` (`12` normal + `36` unmatched) · Fnd: `44` | **Imp: `4` · Fnd: `3`** *(khớp tuyệt đối)* | Zero false-normal trên tập Val |

---

## 2. Phân Bố Toàn Bộ 26 Thực Thể & Khóa Ngưỡng Từ Tập Train (`n = 4.320`)

> **Quy tắc khóa không rò rỉ:** Các trường `train_doc_count`, `train_prevalence_pct`, `frequency_bucket` (`head`: `>10%`, `medium`: `2–10%`, `rare`: `<2%`), `is_rare_5pct` (`<5%`), `is_rare_2pct` (`<2%`) trong `config/vixray_clinical_schema.json` được ghi **100% từ Train Impressions (`n = 4.320`)**.

| # | `entity_id` | Bậc `w` / `laterality_scope` | Train Imp (`n=4.320`) | Train Fnd | Train Union | Bucket (Train) | `<5%` / `<2%` | Val Imp (`n=540`) |
| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `interstitial_lesion` | `T2 (0.50)` / `diffuse` | **`3.504` (`81.11%`)** | `3.775` | `3.779` | **HEAD** | `False / False` | `424` (`78.52%`) |
| 2 | `cardiomegaly` | `T2 (0.50)` / `diffuse` | **`1.160` (`26.85%`)** | `1.210` | `1.212` | **HEAD** | `False / False` | `151` (`27.96%`) |
| 3 | `aortic_calcification` | `T3 (0.25)` / `diffuse` | **`999` (`23.12%`)** | `995` | `1.011` | **HEAD** | `False / False` | `113` (`20.93%`) |
| 4 | `aortic_unfolding` | `T3 (0.25)` / `diffuse` | **`647` (`14.98%`)** | `648` | `654` | **HEAD** | `False / False` | `81` (`15.00%`) |
| 5 | `consolidation_pneumonia` | `T1 (1.00)` / `lateralized` | `291` (`6.74%`) | `279` | `305` | MEDIUM | `False / False` | `35` (`6.48%`) |
| 6 | `cpa_blunting` | `T2 (0.50)` / `lateralized` | `156` (`3.61%`) | `200` | `201` | MEDIUM | `True / False` | `20` (`3.70%`) |
| 7 | `fibrosis_tb_sequelae` | `T2 (0.50)` / `lateralized` | `139` (`3.22%`) | `148` | `152` | MEDIUM | `True / False` | `17` (`3.15%`) |
| 8 | `pulmonary_nodule_mass` | `T2 (0.50)` / `lateralized` | `132` (`3.06%`) | `142` | `143` | MEDIUM | `True / False` | `19` (`3.52%`) |
| 9 | `pleural_effusion` | `T1 (1.00)` / `lateralized` | `103` (`2.38%`) | `49` | `103` | MEDIUM | `True / False` | `14` (`2.59%`) |
| 10 | `bronchial_thickening_ectasia` | `T2 (0.50)` / `lateralized` | `70` (`1.62%`) | `76` | `76` | RARE | `True / True` | `11` (`2.04%`) |
| 11 | `acute_fracture` | `T1 (1.00)` / `lateralized` | `69` (`1.60%`) | `68` | `72` | RARE | `True / True` | `10` (`1.85%`) |
| 12 | `pleural_thickening` | `T3 (0.25)` / `lateralized` | `60` (`1.39%`) | `72` | `76` | RARE | `True / True` | `16` (`2.96%`) |
| 13 | `emphysema` | `T2 (0.50)` / `diffuse` | `44` (`1.02%`) | `135` | `142` | RARE | `True / True` | `8` (`1.48%`) |
| 14 | `healed_fracture` | `T3 (0.25)` / `lateralized` | `36` (`0.83%`) | `45` | `48` | RARE | `True / True` | `3` (`0.56%`) |
| 15 | `diaphragm_elevation` | `T2 (0.50)` / `lateralized` | `34` (`0.79%`) | `47` | `48` | RARE | `True / True` | `4` (`0.74%`) |
| 16 | `linear_band_opacity` | `T2 (0.50)` / `lateralized` | `28` (`0.65%`) | `31` | `33` | RARE | `True / True` | `3` (`0.56%`) |
| 17 | `scoliosis_thoracic_asymmetry` | `T3 (0.25)` / `diffuse` | `25` (`0.58%`) | `40` | `41` | RARE | `True / True` | `8` (`1.48%`) |
| 18 | `normal_hardware` | `T3 (0.25)` / `diffuse` | `24` (`0.56%`) | `31` | `32` | RARE | `True / True` | `8` (`1.48%`) |
| 19 | `atelectasis` | `T1 (1.00)` / `lateralized` | `15` (`0.35%`) | `23` | `27` | RARE | `True / True` | `3` (`0.56%`) |
| 20 | `pneumothorax` | `T1 (1.00)` / `lateralized` | `12` (`0.28%`) | `14` | `15` | RARE | `True / True` | `3` (`0.56%`) |
| 21 | `mediastinal_widening` | `T1 (1.00)` / `diffuse` | `12` (`0.28%`) | `10` | `14` | RARE | `True / True` | `2` (`0.37%`) |
| 22 | `subcutaneous_emphysema` | `T1 (1.00)` / `lateralized` | `8` (`0.19%`) | `8` | `8` | RARE | `True / True` | `4` (`0.74%`) |
| 23 | `malpositioned_device` | `T1 (1.00)` / `lateralized` | `1` (`0.02%`) | `1` | `1` | RARE | `True / True` | `1` (`0.19%`) |
| 24 | `spine_degeneration` | `T3 (0.25)` / `diffuse` | `1` (`0.02%`) | `1` | `1` | RARE | `True / True` | `1` (`0.19%`) |
| 25 | `pulmonary_artery_enlargement` | `T2 (0.50)` / `diffuse` | `0` (`0.00%`) | `0` | `0` | RARE | `True / True` | `1` (`0.19%`) |
| 26 | `normal_exam` *(T4)* | `T4 (0.00)` / `none` | *(12 tường minh = `0.28%`)* | *(38 = `0.88%`)* | — | — | `False / False` | *(4 tường minh = `0.74%`)* |

- **Tổng hợp nhóm (Train 4.320):** **Head (`>10%`) = 4** · **Medium (`2–10%`) = 5** · **Rare (`<5%`) = 20** · **Ultra-Rare (`<2%`) = 16**.
- **Xác nhận quan trọng:** `aortic_calcification` chiếm **`23.12%`** Train (`20.93%` Val) → **chắc chắn là Head, không phải Rare**. `interstitial_lesion` chiếm **`81.11%`** Train (`78.52%` Val) → khẳng định bản chất **Abnormal-Head Collapse** tại BV175.

---

## 3. Kiểm Định `FICS v2.0` Trên Cặp Bác Sĩ Thật (`GT Findings ↔ GT Impressions`)

| Tập dữ liệu | Số cặp GT | `GT FICS v2.0` trung bình | `Contradiction` (`CR`) | `Unsupported` (`UIR`) | `Crit. Omission` (`CSOR`) |
| :--- | :-: | :-: | :-: | :-: | :-: |
| **Train** | `4.320` | **`0.9446`** | `16` docs (`0.37%`) | `87` docs (`2.01%`) | `478` docs (`11.06%`) |
| **Val** | `540` | **`0.9453`** | **`1` doc (`0.19%`)** | `11` docs (`2.04%`) | `65` docs (`12.04%`) |

> **Ý nghĩa chống bias:** Bác sĩ thật đạt `FICS v2.0 ≈ 0.945` với tỷ lệ mâu thuẫn gần bằng `0` (`0.19%` Val / `0.37%` Train) và `unsupported ≈ 2%` — chứng minh 13 luật `fics_entailment_rules.json` không phạt oan suy luận hợp lệ của bác sĩ.

---

## 4. Kết Quả Kiểm Định Trước vs Sau Khi Vá Bias (`v2.0.0-draft` → `v2.0.0-rc1`)

### 4.1. `Vi-RadJudge` (160 ca đối kháng, giữ nguyên `viradjudge_builder.py`)
| Chỉ số Gate 1 | `v2.0.0-draft` | **`v2.0.0-rc1`** | Ngưỡng PASS |
| :--- | :-: | :-: | :-: |
| `overall_accuracy` | `95.63%` (`153/160`) | **`100.00%` (`160/160`)** | `≥ 90%` |
| `min_category_accuracy` | `85.00%` | **`100.00%`** | `≥ 84%` |
| `severity_monotonicity` | `100.00%` | **`100.00%`** | `= 100%` |
| `paraphrase_invariance` | `95.00%` | **`100.00%`** | `≥ 95%` |

### 4.2. **`Qwen3.5-4B S2 best_val` (`n = 540`, `ROUGE-L = 70.08`, kèm metadata `Ages`/`sex`/`view` thật)**
| Chỉ số Tầng 1 | `v2.0.0-draft` *(không meta, lỗi LER)* | **`v2.0.0-rc1` *(meta thật, đã vá bias)*** | Ghi chú khoa học |
| :--- | :-: | :-: | :--- |
| **`Vi-CRIMSON` [95% CI]** | `0.4133 [0.3603, 0.4625]` | **`0.4542 [0.4059, 0.4980]`** | Tăng nhẹ do bỏ phạt oan `diffuse` LER & áp `view=AP` |
| `Tier-1 Emergent Recall` (micro / macro) | `0.0000 / 0.0000` | **`0.0000 / 0.0000`** | **Mù hoàn toàn bệnh cấp cứu (`0%`)!** |
| `Tier-2 Actionable Recall` (micro / macro) | `0.7680 / 0.1784` | `0.7523 / 0.1774` | Cao giả tạo nhờ Head `interstitial_lesion` |
| `Rare Macro Recall (<5% / <2%)` | `0.0000 / null` | **`0.0136 / 0.0170`** | Đọc trực tiếp ngưỡng khóa Train-4.320 (không còn `null`) |
| `Normal Specificity` | `0.0000` (`n=14` lẫn unmatched) | **`0.0000` (`n=4` chuẩn xác!)** | Cả 4 ca bình thường thật đều bị ảo giác bệnh |
| `Abn F1` (micro / macro / strict-lat) | `0.6534 / 0.1058 / 0.6294` | `0.6454 / 0.1057 / 0.6454` | Macro cực thấp (`0.1057`) do collapse 5/25 bệnh |
| `NER` (Negation Error Rate) | `0.0000` | `0.0000` | Không xuất câu phủ định ở 9 template collapse |
| **`LER` (Laterality Error Rate)** | `0.8750` *(lạm phát do phạt `diffuse`!)* | **`0.0000` (`ler_denom = 3`)** | **Sửa thiên vị đo lường quan trọng nhất của `rc1`!** |
| `PCR` (`pred_unique / gt_unique`) | `0.2000` (`5 / 25`) | **`0.2000` (`5 / 25`)** | Mất `80%` phổ bệnh lý |
| `Unique / Top-1 / Top-3 / JSD` | `9 (1.67%) / 43.15% / 82.22% / 0.0980` | `9 (1.67%) / 43.15% / 82.22% / 0.1101` | Mode collapse nặng |

> **Phát hiện phương pháp luận lớn (`LER` Bias Fix):** Trong `v2.0.0-draft`, `LER = 0.8750` (`21/24`) phát sinh **100% từ `interstitial_lesion`** (`bilateral → none` 20 lần, `left → none` 1 lần) khi `S2` viết ngắn *"Tổn thương phổi kẽ."* mà không lặp *"hai phổi"*. Sau khi gắn `laterality_scope = "diffuse_or_midline"`, `LER` phản ánh trung thực bản chất (`0.0000`, nhưng `ler_denom` chỉ còn `3` vì `S2` hầu như không còn xuất bất kỳ bệnh khu trú có bên trái/phải nào!).

---

## 5. Kết Quả Thực Nghiệm 4 Mốc `Qwen3.5-4B` Tập `Val` (Chạy Trực Tiếp Trên UIT HPC, `GIT_SHA=a52cc9d`)

> **Nguồn:** `/datastore/khanhnd/vixray/results_clinical_eval/val/tier1/tier1_summary_all.json` (`n = 540`, `val_metadata_540.jsonl` đã kích hoạt). *(3 mốc `InternVL2.5-1B` báo `[MISSING]` tại đường dẫn mặc định — sẽ bổ sung khi truyền `INTERNVL_S{1,2,3}_PATH`.)*

| Mốc (`n=540`, Val) | `Vi-CRIMSON` [95% CI] | `T1 Recall` (micro / macro) | `Rare@5%` / `Rare@2%` | `Normal Spec` | `Abn F1` (micro / macro) | `NER` | `LER` (`denom`) | `PCR` (`pred/25`) | `Unique` (`%`) / `Top-1` / `JSD` | `FICS v2.0` (`CR` / `UIR` / `CSOR`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`S1 Findings`** | **`0.5020` `[0.4536, 0.5493]`** | **`23.08%` / `13.10%`** | **`19.88%` / `17.29%`** | `0.00%` (`n=3`) | **`0.7459` / `0.3234`** | `10.89%` | `27.91%` (`43`) | **`0.80` (`20/25`)** | `132` (`24.44%`) / `12.22%` / **`0.0157`** | — |
| **`S3 Findings`** | `0.4193` `[0.3670, 0.4682]` | `15.38%` / `5.78%` | `8.75%` / `6.04%` | `0.00%` (`n=3`) | `0.7176` / `0.2097` | `13.27%` | `24.14%` (`29`) | `0.72` (`18/25`) | **`145` (`26.85%`)** / **`9.63%`** / `0.0340` | `0.9640` (`0.0%` / `0.32%` / `5.69%`) |
| **`S2 Impressions`** | `0.4542` `[0.4059, 0.4980]` | **`0.00%` / `0.00%`** | `1.36%` / `1.70%` | `0.00%` (`n=4`) | `0.6454` / `0.1057` | `0.00%` | `0.00%` (`3`) | `0.20` (`5/25`) | `9` (`1.67%`) / `43.15%` / `0.1101` | — |
| **`S3 Impressions`** | **`0.4794` `[0.4304, 0.5228]`** | `16.67%` / `6.25%` | `8.27%` / `5.28%` | `0.00%` (`n=4`) | `0.7083` / `0.2077` | `0.00%` | **`25.00%` (`24`)** | `0.64` (`16/25`) | `87` (`16.11%`) / `30.74%` / `0.0435` | **`0.9640` (`0.0%` / `0.32%` / `5.69%`)** |

### Hai phát hiện đột phá cho Slide & Paper
1. **Giải mã dứt điểm nghịch lý `S1 vs S3 Findings` (`S3 − S1`):** Dù `S3` có nhiều chuỗi duy nhất hơn (`145` vs `132`, `+13`), `S3 Findings` **thua toàn diện về chất lượng lâm sàng**: `Vi-CRIMSON −0.0827`, `T1 Recall −7.70%`, `Abn F1 Macro −0.1137`, `Rare@5% −11.13%`, `JSD` xấu hơn **`2.17×`** (`0.0340` vs `0.0157`). Đây là bằng chứng cực mạnh ủng hộ **Probe 2 (`S1-Findings → S3-Turn2` Hybrid Cascade)**!
2. **`S2 vs S3 Impressions` (`S3 − S2`):** `S3` phá vỡ Mode Collapse của `S2` (`Unique: 9 → 87`, `PCR: 0.20 → 0.64`, `JSD: 0.1101 → 0.0435`, `T1 Recall: 0% → 16.67%`, `Vi-CRIMSON: +0.0252`) với **`FICS v2.0 = 0.9640`** (`0%` mâu thuẫn, `0.32%` unsupported, `5.69%` bỏ sót khi tóm tắt). Tuy nhiên `S3 Impressions` vẫn **mù `83.33%` bệnh cấp cứu**, **sai bên `25.00%` (`6/24`)**, **`0%` Normal Specificity**, và lặp Top-1 `30.74%` (`166/540` Test).
