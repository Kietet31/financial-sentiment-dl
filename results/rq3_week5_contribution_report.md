# Báo cáo Trạng thái Tuần 5 của TV3 (Đối chiếu `docs/guides/TV3-tuan5.md`, 04/12/2026)

Tài liệu này cập nhật trung thực hiện trạng Tuần 5 của TV3 theo **hướng dẫn mới nhất ngày 04/12/2026** ([TV3-tuan5.md](file:///c:/Users/ASUS/financial-sentiment-dl/docs/guides/TV3-tuan5.md)) trên nhánh `tv3/week5`.

> [!WARNING]
> Máy cục bộ (Windows CPU) **không có GPU CUDA, không gắn được Google Drive (`MyDrive/fsdl_checkpoints/`), và không cài PyTorch/W&B**. Vì vậy mọi bước sửa repo, gộp `main`, archive bản dirty cũ, vá `setuptools` cho W&B và chuẩn bị notebook Colab đã hoàn tất cục bộ; **phần chạy GPU thực tế từ commit sạch, lưu 15 checkpoint lên Drive, log W&B `online` và cập nhật số liệu mới vào `results/final_configs.md` đang ở trạng thái Blocked (chờ người dùng chạy Colab)**.

---

## 1. Khác biệt chính giữa Báo cáo Cũ (`02/12`) và Hướng dẫn Mới (`04/12`)

1. **Bắt buộc chạy sạch đồng bộ trên một loại GPU:** Các kết quả cũ `E5`/`E7` (`a53d388`, T4, `working_tree_dirty: true`) và các kết quả Colab L4 ngày `02/12` (`0f4f290`, L4, `working_tree_dirty: true`) không được dùng làm kết quả chính thức hay đưa vào `results/final_configs.md`. Hướng dẫn `04/12` yêu cầu:
   - Lưu trữ bản cũ vào `results/archive/` (không xóa);
   - Chạy lại **cùng một commit sạch (`working_tree_dirty: false`) và cùng một loại GPU** (`T4` hoặc `L4`; nếu chọn `L4` phải chạy lại cả `E6` và `E12` trên `L4`);
   - Lưu đủ **15 checkpoint** (`{E5, E6, E7, E8, E12}/seed{1,2,3}/best.pt`) vào Google Drive (`MyDrive/fsdl_checkpoints/`);
   - Bật W&B `online` kèm bản vá `import setuptools` cho Python 3.13 trên Colab.

---

## 2. Trạng thái Từng Hạng mục (`docs/guides/TV3-tuan5.md` & `docs/WEEK5.md`)

| Hạng mục | Trạng thái | Bằng chứng & File liên quan | Phần còn thiếu (cần Colab / Drive) |
| :--- | :---: | :--- | :--- |
| **3.18 & Bước 1: Gộp `main` (`5c4588b`) vào `tv3/week5`** | **Complete** *(riêng câu hỏi nhân sự PR #24 để tác giả tự trả lời)* | PR #24 đã gộp vào `main` (`fe10e0e`). Merge commit `306ec34` đưa đủ `labeling/gold_final.csv`, `results/E10/manifests/leakage_{5,10,20}.json`, `results/final_configs.md`, `docs/guides/TV3-tuan5.md`, `train/wandb_log.py` vào `tv3/week5`. | Câu hỏi riêng về ai đã gán 51 dòng `double100_tv2.csv` và khi nào: chưa có bằng chứng trong repo, không suy đoán. |
| **Bước 2: Archive bản dirty cũ** | **Complete** | Commit `0ffe885`: chuyển nguyên vẹn sang [results/archive/](file:///c:/Users/ASUS/financial-sentiment-dl/results/archive/E5_dirty_a53d388/seed1/run.json) (`E5_dirty_a53d388`, `E7_dirty_a53d388`, `E8_dirty_0f4f290_L4`, `E9_E5_dirty_0f4f290_L4`, `E10_E5_{05,10,20}_dirty_0f4f290_L4`), ghi dòng quyết định trong `context/decisions.md`. | — |
| **Bước 3–5 & 3.19 / 3.20: Chạy sạch `E5`, `E7`, `E8`, `E9_E5`, `E10_E5_{05,10,20}` + `E6`/`E12` & lưu Drive** | **Blocked (chờ Colab GPU + Drive)** | Code, config, test và notebook [week5_e8_e9_e10_and_onnx.ipynb](file:///c:/Users/ASUS/financial-sentiment-dl/notebooks/week5_e8_e9_e10_and_onnx.ipynb) sẵn sàng chạy từ commit sạch, ghi ra `/content/week5_clean_results` để giữ `working_tree_dirty: false`. | Người dùng cần chạy Ô 1–6 trên Colab GPU (ước lượng ~35–50 phút tùy T4/L4), xác minh 15 file `best.pt` (~4.6 GB) trên Drive và tích hợp ZIP mới về repo. |
| **Bước 6 & 3.21: W&B (`setuptools` + `WANDB_MODE=online`)** | **Partially complete (Code xong; run W&B sạch chờ Colab)** | Commit `c421354`: `TransformerWandbLogger` đã import `setuptools` trước `wandb`, bật qua `WANDB_MODE=online|offline` và `--wandb`, gắn `tags`, log `grad_norm/total` + từng tầng mỗi bước, histogram mỗi 50 bước, pass unit test giả lập. | Chạy `online` thực tế trên Colab với Secret `WANDB_API_KEY` cho các lần chạy sạch mới. |
| **3.22: ONNX Export & CPU Latency Benchmark** | **Partially complete (Script xong; INT8 parity fail ở bản benchmark L4 cũ)** | [scripts/export_onnx.py](file:///c:/Users/ASUS/financial-sentiment-dl/scripts/export_onnx.py), [tests/test_export_onnx.py](file:///c:/Users/ASUS/financial-sentiment-dl/tests/test_export_onnx.py), [results/onnx/E5_seed1_benchmark.json](file:///c:/Users/ASUS/financial-sentiment-dl/results/onnx/E5_seed1_benchmark.json): `ONNX FP32` (`33.92 ms`, `passed: true`); `ONNX INT8` (`13.69 ms`, **`passed: false`**, `argmax_agreement = 0.948632 < 0.98`). | Tùy chọn chạy lại benchmark trên checkpoint `E5/seed1/best.pt` sạch mới ở Ô 6 (không chặn khóa test Tuần 6). |
| **Bước 7: Cập nhật `results/final_configs.md` & PR #30** | **Partially complete (PR #30 sẽ cập nhật ngay; `final_configs.md` chờ kết quả sạch)** | Branch `tv3/week5` chuẩn bị đẩy commit sạch; không điền số dirty cũ vào `results/final_configs.md`. | Chỉ điền cột "Lần chạy validation" của `E5, E7, E8, E9_E5, E10_E5_*` (và `E6, E12` nếu chạy lại) vào `results/final_configs.md` sau khi tích hợp ZIP sạch. |

---

## 3. Kiểm chứng Trạng thái Checkpoint (`E5`, `E6`, `E7`, `E8`, `E12`)

- **Máy cục bộ Windows hiện tại:** Thư mục `checkpoints/` **không tồn tại** (`NO LOCAL checkpoints/ DIR`).
- **`E5`, `E7`:** Bắt buộc **chạy lại từ commit sạch** và lưu `seed{1,2,3}/best.pt` lên Google Drive (`/content/drive/MyDrive/fsdl_checkpoints/`).
- **`E8`:** Chưa có checkpoint trên Drive; chạy sạch 3 seeds và lưu lên Drive.
- **`E6`, `E12`:** Lần chạy Tuần 4 trước (`1606687`, Tesla T4, `working_tree_dirty: false`) được lưu tạm trong phiên Colab VM, **không thể xác minh tồn tại hay khả năng đọc lại từ máy cục bộ**. Ô 4 trong notebook tự kiểm tra Drive: nếu không còn đủ `6` file `best.pt` trên Drive (hoặc nếu chọn chạy **NVIDIA L4**), notebook sẽ kiểm tra SHA-256 kho `data/raw/headlines_2026/headlines.jsonl` (`28bd2f3d...`) và tự động chạy lại `E12` + `E6` cùng GPU/commit để lưu lên Drive (không dò lưới lại).
