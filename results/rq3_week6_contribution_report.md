# Báo cáo Tiến độ & Kiểm chứng Tuần 6 của TV3 (Giai đoạn A — Ô 1–3 Validation-Only)

Tài liệu này tổng hợp bằng chứng hoàn tất **Giai đoạn A (Ô 1–3, chỉ sử dụng tập validation `cluster_split.jsonl`, 1.791 mẫu)** cho toàn bộ 15 checkpoint của TV3 trên Google Drive (`G:\My Drive\fsdl_checkpoints`), đồng thời ghi rõ trạng thái chờ PR #48 cho Giai đoạn B/C (robustness) và tuân thủ giới hạn tuyệt đối không chạm tập test trước khi nhóm chốt.

---

## 1. Bảng Trạng thái Tổng hợp Tuần 6 (TV3)

| Hạng mục | Trạng thái | Bằng chứng xác minh thực tế | Ghi chú / Bước tiếp theo |
| :--- | :---: | :--- | :--- |
| **Giai đoạn A — Ô 1–3 (`15/15` Checkpoint trên Drive & Validation Reproducibility)** | **PASS (`15/15`)** | [week6_tv3_val_repro_manifest.json](file:///c:/Users/ASUS/financial-sentiment-dl/results/week6_tv3_val_repro_manifest.json) (`SHA-256: 453159f002f22282273f3c51c1877f3e36fe49fe19b8f5da43ed980b9ccfa972`, chạy trên `Tesla T4`, `2026-12-12T17:03:29Z` $\to$ `17:06:37Z`): `15/15` đạt `max_prob_diff <= 1e-3` (thực tế `1.00e-06`–`5.00e-06`) và `same_class_share = 1.0` (`0` sai khác nhãn trên `26.865` lượt dự đoán). | Không có file stdout `.log` thô tải kèm riêng từ Colab; toàn bộ log thời gian, thiết bị, SHA-256 từng checkpoint và sai số được lưu trong manifest JSON này và [week6_tv3_checkpoint_audit.json](file:///c:/Users/ASUS/financial-sentiment-dl/results/week6_tv3_checkpoint_audit.json). |
| **Giai đoạn B — Theo dõi PR #48 (`Kaorichan/week6` $\to$ `main`)** | **Chờ duyệt (`OPEN`)** | PR #48 vẫn đang `OPEN` (`merged: false`, `338af8a3` $\to$ `main`). | Không tự merge PR #48; chờ nhóm trưởng review/merge trước khi chạy robustness. |
| **Giai đoạn C — Robustness Validation (`E5, E6, E7, E8, E12`, tùy chọn `E11`)** | **BLOCKED (Chờ PR #48)** | `evaluate/robustness.py` và `docs/guides/TV3-tuan6.md` nằm trong PR #48 chưa vào `main`. | Ngay sau khi PR #48 merge: cập nhật `tv3/week6` từ `main`, chạy `tests.test_robustness`, rồi chạy Colab T4 theo `docs/guides/TV3-tuan6.md` và xuất `preds_{clean,typo,ticker,upper,lower}.jsonl` theo ID. |
| **Giới hạn Tập Test (Ô 4–5 / `T1, T2, T3`)** | **Chưa chạy (Đóng băng)** | Không chạy Ô 4–5, không đọc test labels, không sinh `preds_T{1,2,3}.jsonl`. | Chỉ thực hiện khi nhóm trưởng thông báo **"chốt"** và TV1 sẵn sàng chấm (`RUN_ONCE`). |

---

## 2. Kết quả Tái tạo `preds_validation.jsonl` cho 15 Checkpoint (Ô 1–3)

- **Nguồn thực thi:** `notebooks/week6_tv3_checkpoint_check.ipynb` chạy `scripts/verify_tv3_checkpoints_val.py --mode run-inference --device cuda` trên **Google Colab `Tesla T4`** (`batch_size = 64`, `split = validation`, `n = 1.791`).
- **Tiêu chí nghiệm thu (theo `docs/guides/TV3-tuan6-test.md`, Ô 3):**
  - `id_set_match == True` và `id_order_match == True`
  - `max_prob_diff <= 1e-3`
  - `same_class_share == 1.0`
  - Khớp `reproduced_val_macro_f1 == stored_val_macro_f1` và khớp SHA-256 của `results/<E>/seed<k>/preds_validation.jsonl` (công bố từ commit sạch `c99ba937`).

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

**Kết luận Giai đoạn A:** Cả **`15/15` checkpoint** đều vượt qua điều kiện tái tạo validation với độ lệch xác suất tối đa `5.00e-06` (nhỏ hơn ngưỡng `1.00e-03` 200 lần), `0` sai khác nhãn dự đoán (`same_class_share = 1.0`), và khớp `100%` thứ tự ID cũng như Macro-F1 với bộ kết quả validation sạch (`c99ba937`). Toàn bộ `15` checkpoint trên Drive đủ điều kiện sử dụng khi nhóm mở khóa Giai đoạn Robustness và Test.

---

## 3. Kế hoạch Ngay sau khi PR #48 Được Merge (Giai đoạn C — Robustness)

1. Kéo `origin/main` vào `tv3/week6` an toàn (không force-push, không reset).
2. Chạy `python -m unittest tests.test_robustness` để xác nhận bộ kiểm thử mới pass (`20 tests`).
3. Trên Colab `Tesla T4`, chạy `robustness_report(..., seed=1)` cho `E5, E6, E7, E8, E12` (3 seeds mỗi thí nghiệm; cân nhắc `E11` P2 nếu kịp ngân sách phiên) từ đúng 15 checkpoint vừa PASS ở Giai đoạn A.
4. Giải nén `results/robustness/<E>_validation.json` và toàn bộ predictions theo ID tại `results/robustness/<E>/seed<k>/preds_{clean,typo,ticker,upper,lower}.jsonl`, kiểm tra `share_text_changed` khớp TV2 (`E1–E4, E13`), không chứa text tiêu đề, rồi chạy `--compare` cho 3 cặp định trước (`E5 - E2`, `E8 - E5`, `E11 - E5`).
5. Cập nhật `PLAN.md`, `MAP.md`, báo cáo này và mở PR `tv3/week6 -> main`.
