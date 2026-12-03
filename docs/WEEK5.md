# Tuần 5 (giai đoạn S3 của lịch bù) — việc chi tiết và checkpoint

Theo **lịch bù** trong `PLAN.md`: S3 kéo dài **Thứ Bảy 28/11 – Thứ Sáu 04/12**. Kế hoạch này viết ngày **Thứ Tư 02/12**,
nên chỉ còn **3 ngày** đến mốc ◆.
Mốc ◆ S3: **nhãn test 2026 khóa (300/300, có SHA-256); mọi lựa chọn mô hình và cấu hình đã chốt.**
Sau mốc này không ai được sửa nhãn test, cấu hình hay mã đánh giá trước khi chạy test ở tuần 6 (S4, 05–07/12).
TV1 = dữ liệu & thống kê · TV2 = RNN/CNN · TV3 = Transformer & demo.
Nhánh: mỗi người một nhánh cho tuần này (`<ten>/week5`), một PR.

Quy tắc nhắc lại: vẫn chỉ chấm **validation**. Chạy từ commit sạch (commit config trước, rồi mới chạy).
Không viết code tự động chạy test (quy tắc 1). Không ai mở `labeling/llm_annotations/`.

## Tình trạng đầu tuần (02/12)

| Việc | Trạng thái |
| --- | --- |
| Nhãn gold | 300/300 đã gán tay: 68 + 120 của TV2 trên `main` (PR #20, #27); 112 nhãn nhóm nằm trong PR #25 (chưa gộp) |
| Đồng ý TV2 – nhóm | 112 ID: 69,6%, **kappa 0,51** (< 0,6); **34 ID bất đồng chưa phân xử** |
| PR #25 (TV1) | chờ bỏ cột `url` trong `labeling/test300_ids.csv` |
| PR #24 (TV3) | chờ bỏ `labeling/double100_tv2.csv` và gộp `main` |
| RQ2 | E1–E4, E13 xong (validation) |
| RQ3 | E5, E7, E12, E6 có kết quả (E12, E6 trong PR #24); E8 chưa |
| RQ1 | manifest E10 xong (PR #25); loader chưa đọc được; E9 chưa có split ngẫu nhiên |

## Lịch checkpoint

| CP | Thời điểm | Phải có |
| --- | --- | --- |
| CP7a | **Thứ Năm 03/12**, tối, 45 phút (gọi video, cả 3 người) | PR #24, #25 đã sửa và gộp; **phân xử 34 ID** xong ngay trong buổi họp; file split ngẫu nhiên E9 + SHA-256 trên `main`; loader E10 trên `main` |
| CP7 ◆ | **Thứ Sáu 04/12**, tối | **Gold khóa** (`labeling/gold_final.csv` + SHA-256 trong `context/decisions.md`); E9, E10 cho E2 và E5; E8; danh sách cấu hình chốt cho tuần 6 |

## Việc chung (hạn CP7a)

1. **Sửa và gộp PR cũ.** TV1: chỉ giữ cột `id` trong `labeling/test300_ids.csv` (PR #25). TV3: bỏ
   `labeling/double100_tv2.csv` và test kiểm tra nó, gộp `main` vào nhánh (PR #24). TV2 duyệt lại và gộp ngay.
2. **Phân xử 34 ID bất đồng (buổi họp CP7a).** TV1 chuẩn bị gói đọc **chỉ có tiêu đề + hai nhãn** (không lý do,
   không tên người gán), cả nhóm đọc lại `labeling/GUIDE.md` mục bearish/neutral trước. Với từng ID: cả nhóm
   thống nhất một nhãn cuối, ghi một câu lý do bằng lời của mình. Không ai dùng AI.
   Đầu ra: `labeling/adjudication.csv` (`id,final_label,reason`). **Không sửa** nhãn ban đầu; báo cáo ghi kappa
   **trước** phân xử (0,51).
3. **Khóa gold (hạn CP7).** `labeling/gold_final.csv` (`id,label`, 300 dòng) = nhãn gold đã quyết định 02/12, thay
   bằng nhãn phân xử ở 34 ID. Ghi SHA-256 vào `context/decisions.md`. Sau đó file chỉ được đọc.

## TV1 — dữ liệu & thống kê

| # | Việc | Đầu ra | Xong khi | CP |
| --- | --- | --- | --- | --- |
| 1.21 | Sửa PR #25 | `labeling/test300_ids.csv` chỉ cột `id` | PR gộp vào `main` | CP7a |
| 1.22 | Split ngẫu nhiên cho E9 | `data/splits/random_split.jsonl` (chỉ `id,split`) + SHA-256 | 70/15/15 ngẫu nhiên có seed trên **cùng 11.931 ID**, không xét cụm, theo thiết kế chốt ở CP7a (xem ghi chú); ghi số cặp gần trùng nằm hai phía train–validation; ghi dòng `context/decisions.md` "split chỉ cho thí nghiệm E9, không thay split cụm" | CP7a |
| 1.23 | Gói phân xử + biên bản | `labeling/adjudication.csv` | 34 dòng, mỗi dòng có nhãn cuối và lý do | CP7a |
| 1.24 | Khóa gold | `labeling/gold_final.csv` + SHA-256 + test kiểm tra 300 ID, đủ nhãn, khớp phân xử | Ghi trong `context/decisions.md` | CP7 |
| 1.25 | Script chạy test tuần 6 (chưa chạy) — hướng dẫn: `docs/guides/TV1-tuan5.md` | `evaluate/test_sets.py`, `evaluate/run_test.py` + test **chỉ với dữ liệu giả** | Nhận danh sách file dự đoán và SHA-256 gold đã khóa; chấm ba tập test; bootstrap + McNemar; **chỉ chạy khi gọi tay** | CP7 |
| 1.26 | Cập nhật chương 3 | `report/ch3_data.md` | Phần gán nhãn theo quyết định 02/12, kappa 0,51, phân xử, giới hạn file nhóm không có lý do | CP7 |

> **Ghi chú 1.22 — chọn một trong hai thiết kế E9, chốt ở CP7a:**
> **(a)** split ngẫu nhiên hoàn toàn mới, đánh giá trên validation ngẫu nhiên của chính nó (giống cách nhiều bài báo làm);
> **(b)** giữ nguyên validation của split cụm, chỉ xáo ngẫu nhiên train — không đo được rò rỉ vì validation vẫn sạch.
> Đề xuất **(a)**: E9 hỏi "nếu chia ngẫu nhiên như thường thấy thì điểm trông cao bao nhiêu", nên phải đánh giá trên
> validation ngẫu nhiên. Ghi rõ trong báo cáo: điểm E9 và E2 đo trên hai validation khác nhau.

## TV2 — RNN/CNN

| # | Việc | Đầu ra | Xong khi | CP |
| --- | --- | --- | --- | --- |
| 2.21 | Loader đọc manifest E10 | `train/data.py` (`data.leak_manifest`) + test | Giữ train gốc, thêm donor validation vào train; chấm đủ 1.791 ID validation; kiểm tra SHA-256 manifest; dùng chung cho E5 (TV3) | ✅ 02/12 (`apply_leak_manifest`; TV3 gọi sau `load_split_data`) |
| 2.22 | E10 cho E2: 5/10/20%, 3 seed | `configs/E10_E2_{05,10,20}.yaml`, `results/E10_E2_*` | Copy E2, chỉ thêm manifest; báo Macro-F1 toàn validation, nhóm lộ, nhóm sạch; so ghép cặp với E2 | ✅ 04/12 (Colab T4, `results/rq1_validation.md`) |
| 2.23 | E9 cho E2, 3 seed | `configs/E9_E2.yaml`, `results/gpu/E9_E2` | Copy E2, chỉ đổi `split_file` + SHA; chạy trên Colab GPU cùng E2 mốc chạy lại trên GPU (`notebooks/week5_rnn_e2_e9_e10_colab.ipynb`). `random_split.jsonl` đã có từ 14/11 (TV1) | ✅ 04/12 (Colab T4; `results/rq1_validation.md`) |
| 2.24 | Bảng RQ1 tạm (validation) | `results/rq1_validation.md` | E2 sạch, E10 5/10/20%, E9; CI ghép cặp | ✅ 04/12 (phần BiLSTM; E5 chờ TV3) |
| 2.25 | Danh sách cấu hình chốt cho tuần 6 | `results/final_configs.md` | Mỗi thí nghiệm: config, commit, SHA split; mô hình nào chạy trên tập test nào | ✅ 04/12 |
| 2.26 | Ghi log W&B (thầy yêu cầu), có gradient | `train/wandb_log.py` + test với W&B giả | Mỗi epoch: loss, Macro-F1; mỗi bước: chuẩn gradient theo tầng; histogram mỗi 50 bước; chỉ số và ID, không văn bản; tắt mặc định | ✅ 02/12 (chờ khóa W&B của trưởng nhóm để chạy online) |
| 2.27 | Bộ robustness (viết sẵn, chạy trên validation) | `evaluate/robustness.py` + test | Biến đổi có seed: lỗi chính tả, đổi mã cổ phiếu, viết hoa; chỉ trên validation tuần này | S5 |

## TV3 — Transformer & demo

| # | Việc | Đầu ra | Xong khi | CP |
| --- | --- | --- | --- | --- |
| 3.18 | Sửa PR #24 | bỏ `labeling/double100_tv2.csv`, gộp `main` | PR gộp vào `main`; trả lời ai đã gán file đó | CP7a |
| 3.19 | E8 FinBERT, 3 seed | `configs/E8.yaml`, `results/E8` | Copy E5, chỉ đổi `pretrained_name` (ví dụ `ProsusAI/finbert`); **không** đánh giá FinBERT trên PhraseBank (SPEC) | CP7 |
| 3.20 | E9, E10 cho E5 | `configs/E9_E5.yaml`, `configs/E10_E5_*.yaml`, `results/...` | Dùng loader của 2.21 và split của 1.22; 3 seed mỗi cấu hình | CP7 |
| 3.21 | Ghi log W&B cho Transformer | dùng chung `train/wandb_log.py` | Như 2.26 | CP7 |
| 3.22 | Xuất ONNX + đo latency CPU (viết sẵn) | `scripts/export_onnx.py` + test | Đầu ra ONNX khớp PyTorch trên validation (sai số nhỏ); đo ms/câu trên CPU | S5 |

## Phụ thuộc

- 2.21 (loader) → 2.22 và 3.20 (E10). 1.22 (split ngẫu nhiên) → 2.23 và 3.20 (E9).
- PR #25 gộp → có file nhóm → khóa gold (1.24).
- Phân xử (CP7a) → khóa gold → tuần 6 chạy test **một lần**.

## Biên bản checkpoint

### CP7a — Thứ Năm 03/12
- [ ] PR #24, #25 đã sửa và gộp
- [x] Phân xử 34 ID xong, `labeling/adjudication.csv` (04/12, cả ba thành viên trên cuộc gọi)
- [ ] Thiết kế E9 chốt (a/b); `random_split.jsonl` + SHA-256
- [ ] Loader E10 trên `main`

### CP7 ◆ — Thứ Sáu 04/12
- [x] Gold khóa: `labeling/gold_final.csv` + SHA-256 `637c9827…` (04/12)
- [ ] E9, E10 cho E2 và E5; E8
- [x] `results/final_configs.md` (mọi lựa chọn đã chốt, 04/12; còn E5/E7 chạy lại sạch, E8, E10)
- [ ] PLAN.md tuần 5 đã đánh dấu `[x]`
