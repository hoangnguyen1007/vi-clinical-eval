# Minh Họa 8 Nhóm Ca Lỗi Lâm Sàng & FICS Điển Hình (Tập `Val`, `v2.0-rc1`)

> Toàn bộ dữ liệu trích trực tiếp từ tập **Val** (`n = 540`, `540/540` khớp tuyệt đối với `Qwen3.5-4B S2 best_val/predictions.jsonl` và metadata thật `Ages`/`sex`/`view`). **Chưa mở tập Test.**

| # | `sample_idx` & Metadata | Ground Truth (`Impressions` BV175) | Dự đoán `Qwen3.5-4B S2 Val` | `Vi-CRIMSON` | Phát hiện lâm sàng chính (cho Slide & Paper) |
| :-: | :--- | :--- | :--- | :-: | :--- |
| **1** | **`#39`** · `43 tuổi`, `Nam`, `PA` | Xẹp phổi phải do tràn khí màng phổi; tràn khí dưới da nền cổ & thành ngực phải; gãy cung bên xương sườn III, VI, VII & cung sau IV, V phải *(gãy 4 dòng bullet)* | `Hình ảnh bóng tim to.` | **`-0.1111`** | **Bỏ sót 4 bệnh cấp cứu Tier-1 (`w=1.0`):** `atelectasis`, `pneumothorax`, `subcutaneous_emphysema`, `acute_fracture` (cùng bên `right`) + ảo giác `cardiomegaly`. |
| **2** | **`#137`** · `68 tuổi`, `Nam`, `PA` | Đám mờ 1/3 trên trường phổi phải + dày tổ chức kẽ rải rác hai phổi; **đầu ống nội khí quản hướng sang phế quản gốc phải** | `Hình ảnh nghĩ nhiều đến tổn thương phổi kẽ.` | **`+0.2000`** | **Cấp cứu thiết bị Tier-1 (`w=1.0`):** bỏ sót ống NKQ đặt sâu vào phế quản gốc phải (`malpositioned_device`) + `consolidation_pneumonia` (`right`). |
| **3** | **`#502` & `#419`** · `43/37 tuổi`, `Nam`, `PA` | `#502`: Mờ không đều phổi phải, **tràn khí + tràn dịch màng phổi phải**, tràn khí dưới da, gãy sườn II–V phải.<br>`#419`: Tràn khí dưới da nền cổ & thành ngực 2 bên, **tràn khí trung thất**. | `Hình ảnh bóng tim to.` | **`-0.0909` / `-0.3333`** | `#502` bỏ sót đồng thời **5 bệnh Tier-1** (`consolidation`, `pneumothorax`, `pleural_effusion`, `subcutaneous_emphysema`, `acute_fracture`); `#419` bỏ sót tràn khí trung thất (`GT_FICS=1.0`). |
| **4** | **`#18`** · `44 tuổi`, `Nam`, `PA` | Tổn thương phổi kẽ; **nghi ngờ nốt mờ thùy dưới phổi trái** | `Hình ảnh bóng tim to.` | **`-0.3333`** | **Bỏ sót tổn thương tầm soát ung thư Tier-2 (`w=0.50`):** tách riêng `pulmonary_nodule_mass` (`left`) khỏi `consolidation_pneumonia`. |
| **5** | **`#28`** · `20 tuổi`, `Nữ`, `PA` | **Mờ không đều** thùy dưới phổi phải; **dịch màng phổi phải** | `Hình ảnh bóng tim to.` | **`-0.2000`** | **Bẫy giả phủ định + tỉnh lược:** `"không đều"` là dương tính (`consolidation_pneumonia`), `"dịch màng phổi"` thiếu chữ `"tràn"` (`pleural_effusion`). Cả 2 đều là Tier-1 (`w=1.0`). |
| **6** | **`#4` & `#6`** · `74 AP` / `85 PA`, `Nam` | `#4`: Tổn thương phổi kẽ + **rộng cung tĩnh mạch chủ**.<br>`#6`: **Khí phế thũng** + mờ dạng dải đáy phổi phải. | `tổn thương phổi kẽ` + `vôi hóa quai ĐMC` | **`+0.2000` / `-0.4286`** | **Rơi về Head template:** `#4` mất `mediastinal_widening` (tự động hạ `1.0 → 0.5` do `view=AP` tư thế nằm!) và ảo giác `aortic_calcification`. `#6` mất cả `emphysema` lẫn `linear_band_opacity`. |
| **7** | **`#2` & `#0` & `#42`** · `68 AP / 80 PA / 75 PA` | `#2`: Thoái hóa cột sống cổ `C3→C6`.<br>`#0`: Phổi kẽ + bóng tim to + vôi hóa quai ĐMC.<br>`#42`: Phổi kẽ + **cung động mạch phổi rộng** + quai ĐMC vồng vôi hóa. | `#2`: *phổi kẽ*<br>`#0`/`#42`: *phổi kẽ + vôi hóa ĐMC* | **`-0.6667` / `+0.6000` / `+0.5000`** | `#2`: ca ngoài phổi bị ép thành bệnh lý nhu mô phổi. `#0`: sót `cardiomegaly` (`0.5`). `#42`: kiểm chứng vá dính chuỗi `vồng vôi hóa thành` → giữ cả `aortic_unfolding` + `aortic_calcification`, bắt mất `pulmonary_artery_enlargement`. |
| **8** | **`#287, #487, #496` & `#535`** | `#287/#487/#496`: *Hiện tại không thấy hình ảnh bất thường trên phim chụp XQ ngực.*<br>`#535` (`83 tuổi`, `Nam`, `PA`): Findings `bóng mờ tim to + rốn phổi tăng đậm rộng` → Imp **`suy tim` + `tổn thương phổi kẽ`**. | `#287/#487/#496`: *phổi kẽ*<br>`#535`: *phổi kẽ + tim to + vồng ĐMC* | **`-0.5000` / `+0.6000`** | **Normal Specificity = `0%`:** toàn bộ ca bình thường tường minh đều bị ảo giác `interstitial_lesion`. **FICS v2.0 hợp lệ (`#535`):** `GT_FICS = 1.0` (`c=0, u=0, o=0`) — không phạt oan tổng hợp chẩn đoán *suy tim*. |

## Đối Chiếu Chéo 4 Mốc `Qwen3.5-4B` Trên Tập `Val` (HPC Run `a52cc9d`)

| `sample_idx` | `S1_fnd` | `S3_fnd` | `S2_imp` | `S3_imp` | `S3 FICS` | Bệnh còn bị `S3_imp` bỏ sót (so với `S1_fnd`) |
| :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| **`#0`** | `-0.286` | `0.500` | `0.600` | `0.500` | `1.000` | `aortic_calcification` *(`S1`: 0 bỏ sót)* |
| **`#2`** | `-0.857` | `-0.875` | `-0.667` | `-0.875` | `1.000` | `spine_degeneration` |
| **`#4`** | **`0.500`** | `-0.100` | `0.200` | `0.000` | `1.000` | `mediastinal_widening` |
| **`#6`** | **`0.429`** | `0.143` | `-0.429` | `-0.429` | `1.000` | `emphysema`, `linear_band_opacity` *(`S1` bắt được `emphysema`!)* |
| **`#18`** | **`0.500`** | `0.000` | `-0.333` | `0.000` | `1.000` | `interstitial_lesion`, `pulmonary_nodule_mass` |
| **`#28`** | **`0.818`** | `0.400` | `-0.200` | `0.500` | `1.000` | `pleural_effusion` *(`S1`: 0 bỏ sót!)* |
| **`#39`** | **`0.333`** | `0.222` | `-0.111` | `0.250` | `1.000` | `atelectasis`, `pneumothorax`, `subcutaneous_emphysema` |
| **`#42`** | **`0.667`** | `0.000` | `0.500` | `0.125` | `1.000` | `pulmonary_artery_enlargement`, `aortic_calcification` |
| **`#137`** | `0.182` | `-0.267` | `0.200` | **`-0.429`** | `0.667` | `interstitial_lesion`, `malpositioned_device` *(FICS rớt do bỏ sót!)* |
| **`#287 / #487 / #496`** | `-1.0 / -0.5 / -1.0` | `-0.5 / -1.0 / -1.0` | `-0.5 / -0.5 / -0.5` | `-0.5 / -1.0 / -0.5` | `1.0 / 0.667 / 0.5` | Cả 4 mốc đều **ảo giác bệnh trên cả 3 ca bình thường!** |
| **`#419`** | `-0.600` | `-0.500` | `-0.333` | `-0.500` | `1.000` | `subcutaneous_emphysema` |
| **`#502`** | **`0.292`** | `0.167` | `-0.091` | `0.200` | `1.000` | `consolidation_pneumonia`, `pneumothorax`, `subcutaneous_emphysema`, `acute_fracture` |
| **`#535`** | `0.143` | `0.600` | `0.600` | `0.600` | `1.000` | `0` bỏ sót (`FICS = 1.0` hợp lệ) |

- **Chi tiết 6 lỗi đảo/lệch bên thật (`LER = 25.00% = 6/24`) ở `S3_imp`:** `cpa_blunting` (`right→bilateral` ×2, `bilateral→left` ×1), `bronchial_thickening_ectasia` (`left→bilateral` ×1), `consolidation_pneumonia` (`right→bilateral` ×1), `pleural_thickening` (`bilateral→left` ×1).
- **Ghi chú `InternVL2.5-1B`:** Sẵn sàng bổ sung khi truyền `INTERNVL_S{1,2,3}_PATH` vào `run_tier1_all_cpu.sh val` (tuyệt đối giữ khóa `best_test` tới khi tag `v2.0-frozen`).
