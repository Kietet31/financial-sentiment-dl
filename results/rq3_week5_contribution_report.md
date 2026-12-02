# Báo cáo Đóng góp Tuần 5 (TV3 — Transformer, Rò rỉ E9/E10, W&B & ONNX)

Tài liệu này báo cáo trung thực hiện trạng thực hiện **5 nhiệm vụ chính thức Tuần 5 của TV3** theo `docs/WEEK5.md` (`CP7a` thứ Năm 03/12 & `CP7` thứ Sáu 04/12), tuân thủ `AGENTS.md`, `SPEC.md` và `MAP.md` trên nhánh `tv3/week5`.

> [!IMPORTANT]
> Máy cục bộ chạy Windows CPU không cài PyTorch GPU (`torch`, `transformers`, `onnxruntime`), do đó phần mã nguồn, cấu hình, bộ kiểm thử đơn vị và notebook Colab T4 đã hoàn tất và xác minh cục bộ, còn các lượt chạy huấn luyện trên GPU (`E8`, `E9_E5`, `E10_E5_*`) và xuất/đo ONNX trên checkpoint thực tế **đang ở trạng thái chờ chạy trên Google Colab T4** (không tạo giả hay điền khống số liệu GPU).

---

## 1. Bảng Trạng thái 5 Nhiệm vụ Tuần 5 (`docs/WEEK5.md`)

| Mã việc | Nhiệm vụ chính thức | Phần đã hoàn thành & xác minh cục bộ | Phần còn chờ (GPU Colab / phụ thuộc CP7a) | Trạng thái chung |
| :---: | :--- | :--- | :--- | :---: |
| **3.18** | **Sửa PR #24 (`tv3/week4 -> main`)** | Đã gỡ `labeling/double100_tv2.csv` và unit test liên quan (`c93d71a`), ghi chú rõ *selection optimism* của `E6 seed 1` + tách riêng `seed 2–3 = 0.8041 ± 0.0081`, gộp sạch `origin/main` (`a338df3`) giữ đủ cả hai phía trong `context/decisions.md` và `MAP.md` (`3c205a2`), push `origin/tv3/week4` và cập nhật mô tả PR #24. | Chờ thành viên phụ trách trả lời riêng câu hỏi trong review PR #24 (ai gán 51 dòng `double100_tv2.csv` và khi nào) và chờ trưởng nhóm gộp PR #24. | **FIXED / OPEN FOR REVIEW** |
| **3.19** | **`E8` — FinBERT (`ProsusAI/finbert`), 3 seeds** | Đã tạo `configs/E8.yaml` (copy `E5.yaml`, chỉ đổi `experiment: E8` và `pretrained_name: ProsusAI/finbert`, kèm ghi chú **tuyệt đối không đánh giá FinBERT trên Financial PhraseBank** theo `SPEC.md`), cố định ánh xạ nhãn chuẩn `ID2LABEL`/`LABEL2ID` (`{0: bearish, 1: neutral, 2: bullish}`) trong `models/transformer.py`, viết test `test_e8_finbert_config_differs_only_by_pretrained_name`. | Chạy huấn luyện 3 seeds trên Google Colab T4 qua `notebooks/week5_e8_e9_e10_and_onnx.ipynb` để sinh `results/E8/seed{1,2,3}/`. | **CODE READY — PENDING COLAB T4** |
| **3.20** | **`E9_E5` & `E10_E5_{05,10,20}` (3 seeds mỗi cấu hình)** | Đã tạo `configs/E9_E5.yaml` (`random_split.jsonl`, `SHA-256: 1d598f73...`) và `configs/E10_E5_{05,10,20}.yaml` (tham chiếu manifest Phương án A `results/E10/manifests/leakage_{5,10,20}.json` với SHA-256 đã chốt của TV1); bổ sung `load_leak_manifest`, `apply_leak_manifest`, `evaluate_e10_groups` (chấm `all`, `exposed`, `clean`, `exact`, `near_only` + `evaluate.stats.compare`) trong `models/transformer.py` (không sửa `train/data.py` của TV2); viết đầy đủ unit test. | Chờ CP7a: (i) gộp PR #25 (cung cấp `results/E10/manifests/leakage_*.json`) & loader `2.21` nếu cần đồng bộ, (ii) chốt phương án thiết kế `E9` (a/b) từ TV1, và (iii) chạy GPU 3 seeds × 4 cấu hình trên Colab T4. | **CODE READY — PENDING CP7a & COLAB T4** |
| **3.21** | **Ghi log W&B cho Transformer (`epochs` + gradient theo tầng)** | Đã thêm `group_transformer_layer_name`, `compute_layer_grad_norms`, `TransformerWandbLogger` vào `models/transformer.py` + flag `--wandb` / `--wandb-project`: **tắt mặc định**, log `train/loss`, `val/loss`, `val/macro_f1` mỗi epoch, log chuẩn L2 gradient theo tầng mỗi bước và `Histogram` mỗi 50 bước, chặn tuyệt đối mọi khóa chứa văn bản; viết test giả lập `wandb` đầy đủ. | (Tùy chọn) chạy thực tế `--wandb` trên Colab khi người dùng cung cấp `WANDB_API_KEY`. | **COMPLETED (CODE & TESTS)** |
| **3.22** | **Xuất ONNX + đo latency CPU (viết sẵn)** | Đã tạo `scripts/export_onnx.py` và `tests/test_export_onnx.py`: xuất PyTorch FP32 $\to$ ONNX FP32 $\to$ dynamic ONNX INT8 vào thư mục gitignore `checkpoints/onnx/`, kiểm tra parity logit/prob chỉ trên `validation` (`validate_split_name` chặn `test`/`train`), đo latency CPU (batch=1, luồng cố định, 20 warmup, median/p95 trên 200 câu), xuất báo cáo JSON không chứa văn bản vào `results/onnx/`. | Chạy `python -m scripts.export_onnx` trên checkpoint `best.pt` thực tế sau khi chạy/tải `checkpoints/E5/seed1/best.pt` trên Colab. | **COMPLETED (SCRIPT & TESTS — BENCHMARK PENDING CHECKPOINT)** |

---

## 2. Xác minh Bộ Kiểm thử Tự động (Cục bộ)

Toàn bộ `14` module kiểm thử không phụ thuộc PyTorch đã chạy sau khi hoàn tất code & docs Tuần 5:

```powershell
python -m unittest tests.test_metrics tests.test_transformer tests.test_export_onnx tests.test_llm_soft_labels tests.test_train_data tests.test_stats tests.test_pick300 tests.test_simulate_power tests.test_audit_leakage_capacity tests.test_make_leakage tests.test_make_leakage_cli tests.test_gold_labels tests.test_gold_coverage tests.test_gold_agreement -v
```

- **Kết quả:** **`Ran 52 tests — OK (skipped=1)`** (`51` passed, `1` skipped dự kiến ở `test_gold_covers_300_once` do PR #25 chưa gộp vào `main`, `0` failed, `0` errors):
  - `tests.test_transformer`: **15/15 passed** (`E5/E7/E8/E9_E5/E10_E5_*/E12/E6` validation & 1-change rule, manifest loader/evaluator `evaluate_e10_groups`, opt-in W&B logger với per-layer grad norms & histogram mỗi 50 bước, artifact checks).
  - `tests.test_export_onnx`: **4/4 passed** (validation-only guard, parity logits/probs, warmup + measured CPU latency helper, đường dẫn `.onnx` nằm trong `checkpoints/onnx/` đã gitignore).
  - Các module dùng chung (`test_metrics`, `test_llm_soft_labels`, `test_train_data`, `test_stats`, `test_pick300`, `test_simulate_power`, `test_audit_leakage_capacity`, `test_make_leakage`, `test_make_leakage_cli`, `test_gold_labels`, `test_gold_coverage`, `test_gold_agreement`): **32 passed, 1 expected skip**.
- **Kiểm tra Notebook ([week5_e8_e9_e10_and_onnx.ipynb](file:///c:/Users/ASUS/financial-sentiment-dl/notebooks/week5_e8_e9_e10_and_onnx.ipynb)):** Toàn bộ `15` cell JSON hợp lệ, tất cả code cell đã qua `ast.parse` và giữ sạch `"outputs": []`, `"execution_count": null`.

---

## 3. Hướng dẫn Chạy Colab T4 Sau CP7a

1. Đợi trưởng nhóm gộp **PR #24** (`tv3/week4`) và **PR #25** (`week4_tv1`, chứa `results/E10/manifests/leakage_{5,10,20}.json`), đồng thời xác nhận phương án thiết kế `E9` (`a/b`) tại CP7a.
2. Mở [notebooks/week5_e8_e9_e10_and_onnx.ipynb](file:///c:/Users/ASUS/financial-sentiment-dl/notebooks/week5_e8_e9_e10_and_onnx.ipynb) trên Google Colab (GPU Tesla T4), chạy tuần tự các cell từ đầu đến cuối để sinh kết quả thật cho `E8`, `E9_E5`, `E10_E5_{05,10,20}` và benchmark `ONNX FP32/INT8`.
3. Tải `week5_tv3_results.zip` (chỉ chứa file kết quả JSON/JSONL/Markdown dưới `results/`, không chứa checkpoint hay `.onnx`), kiểm tra và tích hợp kết quả thực nghiệm vào nhánh trước CP7/Week 6.
