# Báo cáo Tiến độ & Kiểm chứng Tuần 6 của TV3 (Validation-Only: Giai đoạn A, B, C)

Tài liệu này tổng hợp bằng chứng hoàn tất **Giai đoạn A (Ô 1–3, tái tạo validation `15/15 PASS`)**, **Giai đoạn B (đồng bộ PR #48 sau merge)**, và **Giai đoạn C (đánh giá robustness trên tập validation `cluster_split.jsonl`, 1.791 mẫu cho `E5, E6, E7, E8, E12` × 3 seeds)**. Tuyệt đối chưa chạy hay chạm tập test (`T1, T2, T3`) và chưa đọc `labeling/gold_final.csv`.

---

## 1. Bảng Trạng thái Tổng hợp Tuần 6 (TV3)

| Hạng mục | Trạng thái | Bằng chứng xác minh thực tế | Ghi chú / Bước tiếp theo |
| :--- | :---: | :--- | :--- |
| **Giai đoạn A — Ô 1–3 (`15/15` Checkpoint & Validation Reproducibility)** | **PASS (`15/15`)** | [week6_tv3_val_repro_manifest.json](file:///c:/Users/ASUS/financial-sentiment-dl/results/week6_tv3_val_repro_manifest.json) (`SHA-256: 453159f002f22282273f3c51c1877f3e36fe49fe19b8f5da43ed980b9ccfa972`, `Tesla T4`): `15/15` đạt `max_prob_diff <= 1e-3` (`1.00e-06`–`5.00e-06`) và `same_class_share = 1.0`. | Tham chiếu chéo cả với [week6_tv3_checkpoint_audit.json](file:///c:/Users/ASUS/financial-sentiment-dl/results/week6_tv3_checkpoint_audit.json). |
| **Giai đoạn B — Theo dõi & Đồng bộ PR #48 (`Kaorichan/week6` $\to$ `main`)** | **MERGED (`76ab250`)** | PR #48 đã merge (`2026-12-13T04:26:29Z`) và merge sạch vào `tv3/week6` tại `162ee07`. | Đã giữ nguyên toàn bộ kết quả/code của TV2 (`E1–E4, E13`). |
| **Giai đoạn C — Robustness Validation (`E5, E6, E7, E8, E12`, 3 seeds)** | **COMPLETE (`15/15` runs, `75/75` JSONL)** | Tích hợp từ `robustness_tv3.zip` (`SHA-256: 6f669f2c...`, chạy trên `Tesla T4` tại commit sạch `ca5b9a7`): `results/robustness/E{5,6,7,8,12}_validation.json`, `75` file `preds_*.jsonl` theo ID, và `compare_{E5_E2,E8_E5}.json`. | Mục `E11` (Qwen2.5-7B P2, tùy chọn trong hướng dẫn nếu kịp) chưa chạy. |
| **Giai đoạn A Tập Test (Ô 4–5 / `45` file `T1, T2, T3`)** | **COMPLETE (`45/45` file gửi TV1; chờ TV1 chấm)** | Đóng gói và kiểm chứng độc lập [tv3_test_preds.zip](file:///C:/Users/ASUS/Downloads/tv3_test_preds.zip) (`1.066.248` bytes, `SHA-256: 879958e04c68600d689d971fcad46eb1719dcd89391f81a002c62e07a3f7b227`, chạy ngày `2026-12-13` trên `Tesla T4` tại commit sạch `a9df9f30df`, `resumed: false`, `group_freeze: "nhóm chốt 13/12, TV1 đồng ý chấm"`): `45/45` `.jsonl` (gitignored) + `16/16` `provenance.json` + [TV3_SHA256SUMS](file:///c:/Users/ASUS/financial-sentiment-dl/results/test/TV3_SHA256SUMS). | Tuyệt đối chưa đọc nhãn test, chưa chấm điểm test; chờ TV1 chạy `python -m evaluate.run_test --final-run` (Giai đoạn B). |

---

## 2. Giai đoạn A — Tái tạo `preds_validation.jsonl` cho 15 Checkpoint (Ô 1–3)

- **Nguồn thực thi:** `notebooks/week6_tv3_checkpoint_check.ipynb` chạy `scripts/verify_tv3_checkpoints_val.py --mode run-inference --device cuda` trên **Google Colab `Tesla T4`** (`batch_size = 64`, `split = validation`, `n = 1.791`).
- **Tiêu chí nghiệm thu (`docs/guides/TV3-tuan6-test.md`, Ô 3):** `id_set_match == True`, `id_order_match == True`, `max_prob_diff <= 1e-3`, `same_class_share == 1.0`, khớp `val_macro_f1` và `preds_sha256` (`c99ba937`).

| Experiment | Seed | Checkpoint SHA-256 (12 ký tự đầu) | Kích thước | `max_prob_diff` | `mean_prob_diff` | `same_class_share` | Val Macro-F1 (Repro / Stored) | Kết quả |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `E5` | 1 | `d2f37df52d92` | `255.45 MiB` | `3.00e-06` | `7.28e-08` | `1.0000` | `0.7968` / `0.7968` | **PASS** |
| `E5` | 2 | `5c09c4ba0d0c` | `255.45 MiB` | `4.00e-06` | `7.85e-08` | `1.0000` | `0.8053` / `0.8053` | **PASS** |
| `E5` | 3 | `18fb2c9b2d58` | `255.45 MiB` | `4.00e-06` | `7.78e-08` | `1.0000` | `0.8068` / `0.8068` | **PASS** |
| `E6` | 1 | `6899fd55d82a` | `255.45 MiB` | `4.00e-06` | `8.34e-08` | `1.0000` | `0.8072` / `0.8072` | **PASS** |
| `E6` | 2 | `fb78968c6cfc` | `255.45 MiB` | `5.00e-06` | `7.56e-08` | `1.0000` | `0.8098` / `0.8098` | **PASS** |
| `E6` | 3 | `53b4779c3351` | `255.45 MiB` | `4.00e-06` | `8.47e-08` | `1.0000` | `0.7983` / `0.7983` | **PASS** |
| `E7` | 1 | `3b5609e25df1` | `255.45 MiB` | `1.00e-06` | `4.86e-08` | `1.0000` | `0.5939` / `0.5939` | **PASS** |
| `E7` | 2 | `c8349eec987a` | `255.45 MiB` | `1.00e-06` | `5.34e-08` | `1.0000` | `0.5898` / `0.5898` | **PASS** |
| `E7` | 3 | `a430e3eb2198` | `255.45 MiB` | `1.00e-06` | `4.32e-08` | `1.0000` | `0.5901` / `0.5901` | **PASS** |
| `E8` | 1 | `b4ae45da03b2` | `417.72 MiB` | `4.00e-06` | `6.20e-08` | `1.0000` | `0.8359` / `0.8359` | **PASS** |
| `E8` | 2 | `6cba0e7ece85` | `417.72 MiB` | `4.00e-06` | `6.20e-08` | `1.0000` | `0.8323` / `0.8323` | **PASS** |
| `E8` | 3 | `3795a1cb71ed` | `417.72 MiB` | `4.00e-06` | `6.05e-08` | `1.0000` | `0.8375` / `0.8375` | **PASS** |
| `E12` | 1 | `08c6ff004899` | `255.45 MiB` | `5.00e-06` | `8.26e-08` | `1.0000` | `0.8026` / `0.8026` | **PASS** |
| `E12` | 2 | `955ede13b258` | `255.45 MiB` | `4.00e-06` | `8.19e-08` | `1.0000` | `0.8178` / `0.8178` | **PASS** |
| `E12` | 3 | `1cc82d288fac` | `255.45 MiB` | `3.00e-06` | `8.04e-08` | `1.0000` | `0.8062` / `0.8062` | **PASS** |

---

## 3. Giai đoạn C — Kết quả Kiểm toán & Đánh giá Robustness trên Validation (`E5, E6, E7, E8, E12`)

### 3.1. Xác minh Toàn vẹn Artifact & Giải thích Trường `seed` vs `provenance.seed`
- **Validator chính thức (`python -m scripts.run_transformer_robustness --mode validate`):** **`PASS`** (`verified_runs = 15`, `verified_jsonl_files = 75`, không rò rỉ text/URL/headline).
- **Khớp văn bản biến đổi với TV2 ([E2_validation.json](file:///c:/Users/ASUS/financial-sentiment-dl/results/robustness/E2_validation.json)):** `share_text_changed` trùng khớp tuyệt đối trên mọi run: `typo = 0.6538`, `ticker = 0.148`, `upper = 0.9961`, `lower = 0.9983`.
- **Khớp checkpoint & clean validation:** `15/15` trường `provenance.checkpoint_sha256` khớp `100%` với manifest Phase A; `preds_clean.jsonl` tái tạo khớp `results/<E>/seed<k>/preds_validation.jsonl` (`max_prob_diff` $\in [1.00\times 10^{-6},\, 5.00\times 10^{-6}]$, `same_class_share = 1.0000`, thứ tự 1.791 ID trùng khớp trên cả `75/75` file JSONL).
- **Giải thích trường `seed == 1` trong `seeds[k].seed`:** Đây là **cấu hình có chủ đích của `evaluate/robustness.py`**, **không phải lỗi metadata**. Hàm `robustness_report(..., seed=1)` ghi tham số RNG dùng cho **biến đổi văn bản và paired bootstrap** vào khóa `report["seed"] = 1` ([robustness.py](file:///c:/Users/ASUS/financial-sentiment-dl/evaluate/robustness.py#L171)), trong khi `seeds[k]["provenance"]["seed"]` ghi training seed `{1, 2, 3}` (giống hệt cấu trúc [E2_validation.json](file:///c:/Users/ASUS/financial-sentiment-dl/results/robustness/E2_validation.json) của TV2).

### 3.2. Tổng hợp Mức sụt Trung bình 3 Seed ($\Delta\text{Macro-F1} = \text{Perturbed} - \text{Clean}$, `n = 1.791`)
*(Ký hiệu `*` khi **cả 3 seed** đều có 95% bootstrap CI không chứa 0 theo đúng quy tắc nhóm).*

| Mô hình | `typo` (`share=0.6538`) | `ticker` (`share=0.148`) | `upper` (`share=0.9961`) | `lower` (`share=0.9983`) |
| :--- | :---: | :---: | :---: | :---: |
| `E5` *(DistilBERT fine-tune)* | **`-0.0355`** `*` *(3/3 seeds)* | `-0.0020` *(0/3 seeds)* | `0.0000` | `0.0000` |
| `E6` *(Soft P2 distillation)* | **`-0.0283`** `*` *(3/3 seeds)* | `-0.0018` *(0/3 seeds)* | `0.0000` | `0.0000` |
| `E7` *(Frozen DistilBERT)* | `-0.0161` *(2/3 seeds: s1 chứa 0)* | `-0.0009` *(0/3 seeds)* | `0.0000` | `0.0000` |
| `E8` *(FinBERT)* | **`-0.0352`** `*` *(3/3 seeds)* | `-0.0000` *(0/3 seeds)* | `0.0000` | `0.0000` |
| `E12` *(Hard P2 student)* | **`-0.0328`** `*` *(3/3 seeds)* | `-0.0005` *(0/3 seeds)* | `0.0000` | `0.0000` |

### 3.3. Chi tiết Từng Seed (`typo` và `ticker`; `upper`/`lower` = `0.0000` cho mọi seed vì uncased)

| Mô hình | Seed | Clean F1 | `typo` Drop (95% CI) | `typo` Flip | `ticker` Drop (95% CI) | `ticker` Flip |
| :--- | :---: | :---: | :--- | :---: | :--- | :---: |
| `E5` | 1 | `0.7968` | `-0.0364` `[-0.0519, -0.0235]` | `0.0664` | `-0.0018` `[-0.0074, +0.0033]` | `0.0078` |
| `E5` | 2 | `0.8053` | `-0.0354` `[-0.0496, -0.0222]` | `0.0609` | `-0.0018` `[-0.0063, +0.0024]` | `0.0067` |
| `E5` | 3 | `0.8068` | `-0.0346` `[-0.0483, -0.0209]` | `0.0631` | `-0.0023` `[-0.0073, +0.0025]` | `0.0073` |
| `E6` | 1 | `0.8072` | `-0.0349` `[-0.0483, -0.0218]` | `0.0620` | `-0.0034` `[-0.0082, +0.0008]` | `0.0061` |
| `E6` | 2 | `0.8098` | `-0.0270` `[-0.0410, -0.0122]` | `0.0642` | `-0.0003` `[-0.0035, +0.0030]` | `0.0045` |
| `E6` | 3 | `0.7983` | `-0.0229` `[-0.0347, -0.0099]` | `0.0558` | `-0.0017` `[-0.0066, +0.0034]` | `0.0095` |
| `E7` | 1 | `0.5939` | `-0.0117` `[-0.0281, +0.0049]` | `0.0776` | `+0.0036` `[-0.0007, +0.0080]` | `0.0073` |
| `E7` | 2 | `0.5898` | `-0.0182` `[-0.0329, -0.0034]` | `0.0798` | `-0.0026` `[-0.0071, +0.0017]` | `0.0078` |
| `E7` | 3 | `0.5901` | `-0.0184` `[-0.0344, -0.0028]` | `0.0865` | `-0.0035` `[-0.0089, +0.0012]` | `0.0084` |
| `E8` | 1 | `0.8359` | `-0.0330` `[-0.0456, -0.0202]` | `0.0503` | `-0.0015` `[-0.0068, +0.0036]` | `0.0056` |
| `E8` | 2 | `0.8323` | `-0.0385` `[-0.0517, -0.0255]` | `0.0508` | `-0.0008` `[-0.0045, +0.0024]` | `0.0034` |
| `E8` | 3 | `0.8375` | `-0.0340` `[-0.0466, -0.0199]` | `0.0553` | `+0.0023` `[-0.0021, +0.0066]` | `0.0067` |
| `E12` | 1 | `0.8026` | `-0.0314` `[-0.0445, -0.0177]` | `0.0659` | `+0.0018` `[-0.0026, +0.0064]` | `0.0073` |
| `E12` | 2 | `0.8178` | `-0.0383` `[-0.0526, -0.0240]` | `0.0664` | `-0.0009` `[-0.0052, +0.0032]` | `0.0056` |
| `E12` | 3 | `0.8062` | `-0.0287` `[-0.0423, -0.0144]` | `0.0659` | `-0.0023` `[-0.0058, +0.0004]` | `0.0028` |

### 3.4. So sánh Ghép cặp Định trước (`context/decisions.md` ngày `2026-12-10`)
- File kết quả: [compare_E5_E2.json](file:///c:/Users/ASUS/financial-sentiment-dl/results/robustness/compare_E5_E2.json) và [compare_E8_E5.json](file:///c:/Users/ASUS/financial-sentiment-dl/results/robustness/compare_E8_E5.json) (paired bootstrap `1.000` lần, `seed = 1`; $\Delta D = D(B, k) - D(A, k)$).

| So sánh (`B - A`) | Biến đổi | Seed 1: $\Delta D$ (95% CI) | Seed 2: $\Delta D$ (95% CI) | Seed 3: $\Delta D$ (95% CI) | `all_seeds_exclude_zero` | Kết luận theo quy tắc nhóm |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **`E5 - E2`** | `typo` | `+0.0042` `[-0.0171, +0.0236]` | `+0.0039` `[-0.0138, +0.0214]` | `-0.0034` `[-0.0202, +0.0148]` | **`false`** | **Không đủ cơ sở kết luận khác nhau** (3/3 CI chứa 0). |
| **`E5 - E2`** | `ticker` | `-0.0018` `[-0.0074, +0.0033]` | `-0.0018` `[-0.0063, +0.0024]` | `-0.0023` `[-0.0073, +0.0025]` | **`false`** | **Không đủ cơ sở kết luận khác nhau** (dù E5 đổi lớp `0.67–0.78%` còn E2 giữ nguyên `0.0000%` nhờ `<ticker>`, 3/3 CI chứa 0). |
| **`E8 - E5`** | `typo` | `+0.0034` `[-0.0116, +0.0191]` | `-0.0031` `[-0.0183, +0.0126]` | `+0.0006` `[-0.0148, +0.0154]` | **`false`** | **Không đủ cơ sở kết luận khác nhau** (3/3 CI chứa 0). |
| `E11 - E5` | `typo`, `upper` | *Chưa chạy* | — | — | — | Cần chạy thêm `E11` (tùy chọn trong `docs/guides/TV3-tuan6.md`) nếu kịp. |

---

## 4. Giai đoạn A Tập Test — Bàn giao `45` File Dự đoán (`E5–E8, E12` + `E11`)

- **Nguồn thực thi:** `notebooks/week6_tv3_test_predictions.ipynb` (`scripts/predict_test_tv3.py`) trên **Google Colab `Tesla T4`** từ commit sạch `a9df9f30df65e97baf89771435bda83bac2ed011`, với xác nhận nhóm `group_freeze: "nhóm chốt 13/12, TV1 đồng ý chấm"`, chạy liền mạch không đứt phiên (`resumed: false`).
- **Kiểm tra Ô 3 ngay trước Ô 4:** `15/15` checkpoint đều đạt `max_prob_diff` $\in [1.00\times 10^{-6},\, 5.00\times 10^{-6}] \le 10^{-3}$ và `same_class_share = 1.0`.
- **Ma trận `45` file dự đoán đã kiểm chứng qua `verify-zip` (`PASS`) và kiểm khớp `45/45` SHA-256 trên đĩa:**
  - `E5, E6, E7, E12` $\times$ `seed{1,2,3}` $\times$ `{T1 (1.791), T2 (300), T3 (2.264)}` = **`36` file** (`12` `provenance.json`).
  - `E8` (`ProsusAI/finbert`) $\times$ `seed{1,2,3}` $\times$ `{T1 (1.791), T2 (300)}` = **`6` file** (`3` `provenance.json`; xác nhận không tạo `preds_T3.jsonl`).
  - `E11` (`Qwen/Qwen2.5-7B-Instruct`, `P2`, `NF4 4-bit`) $\times$ `seed1` $\times$ `{T1, T2, T3}` = **`3` file** (`1` `provenance.json`, hoàn tất `2026-12-13T11:31:57Z`).
- **Bàn giao & Bảo mật:**
  - Gói ZIP gửi TV1: [tv3_test_preds.zip](file:///C:/Users/ASUS/Downloads/tv3_test_preds.zip) (bản sao trùng khớp tại `G:\My Drive\fsdl_test_preds\tv3_test_preds.zip`; `1.066.248` bytes; `SHA-256: 879958e04c68600d689d971fcad46eb1719dcd89391f81a002c62e07a3f7b227`).
  - Trên Git (`tv3/week6`) chỉ commit `16` file `results/test/<E>/seed<k>/provenance.json` + [TV3_SHA256SUMS](file:///c:/Users/ASUS/financial-sentiment-dl/results/test/TV3_SHA256SUMS); toàn bộ `45` file `.jsonl` bị `.gitignore` chặn.
  - **Cam kết toàn vẹn thực nghiệm:** Không mở/đọc `labeling/gold_final.csv`, không in văn bản/nhãn test, không dùng nhãn test để tinh chỉnh mô hình hay tính điểm; TV1 chạy chấm một lần (`python -m evaluate.run_test --final-run`).
