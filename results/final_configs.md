# Danh sách cấu hình chốt cho lần chạy test duy nhất (tuần 6)

Chốt ngày **04/12/2026** (mốc ◆ S3, việc 2.25). Sau ngày này **không đổi** cấu hình, siêu tham số, epoch, prompt,
ngưỡng hay mã đánh giá; nếu buộc phải đổi, ghi một dòng mới trong `context/decisions.md` **trước** khi chạy test.
Test chỉ chạy **một lần**, ở S4 (05–07/12), bằng script chạy tay của TV1 (việc 1.25), không có code tự động chạy test.

## Ba tập test

| Tập | Nguồn | Cỡ | Khóa |
| --- | --- | --- | --- |
| **T1 — FNS trong miền** | phần `test` của `data/splits/cluster_split.jsonl` | 1.791 | split SHA-256 `8c2c35ea…` |
| **T2 — tiêu đề 2026** | `labeling/gold_final.csv` | 300 | gold SHA-256 `637c9827…` (khóa 04/12) |
| **T3 — PhraseBank AllAgree** | `data/raw/phrasebank/allagree.jsonl` | ~2.300 | SHA-256 trong `results/downloads/phrasebank.json` |

## Mô hình nào chạy trên tập nào

Mỗi thí nghiệm có 3 seed thì chạy **cả 3 checkpoint** (epoch tốt nhất theo validation), báo cáo trung bình ± độ lệch
chuẩn và CI theo từng seed. ✔ = chạy; — = không chạy.

| ID | Config | Lần chạy validation (commit, thiết bị) | Macro-F1 val | T1 | T2 | T3 | RQ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | `configs/E0.yaml` | `865ac25`, CPU, sạch | 0,7096 | ✔ | ✔ | ✔ | tham chiếu |
| E1 | `configs/E1.yaml` | `af1fd64`, CPU, sạch | 0,7546 ± 0,0047 | ✔ | ✔ | ✔ | RQ2 |
| E2 | `configs/E2.yaml` | `af1fd64`, CPU, sạch | 0,7584 ± 0,0103 | ✔ | ✔ | ✔ | RQ2, RQ3 |
| E3 | `configs/E3.yaml` | `277fc66`, CPU, sạch | 0,7570 ± 0,0072 | ✔ | — | — | RQ2 |
| E4 | `configs/E4.yaml` | `277fc66`, CPU, sạch | 0,7061 ± 0,0107 | ✔ | — | — | RQ2 |
| E13 | `configs/E13.yaml` | `07d1606`, CPU, sạch | 0,7538 ± 0,0088 | ✔ | — | — | RQ2 |
| E5 | `configs/E5.yaml` | `a53d388`, T4, **dirty** → chạy lại sạch (xem dưới) | 0,8030 ± 0,0054 | ✔ | ✔ | ✔ | RQ3 (mốc) |
| E6 | `configs/E6.yaml` (α = 0,7; T = 2) | `1606687`, T4, sạch | 0,8051 ± 0,0060 | ✔ | ✔ | ✔ | RQ3 |
| E7 | `configs/E7.yaml` | `a53d388`, T4, **dirty** → chạy lại sạch | 0,5913 ± 0,0023 | ✔ | ✔ | ✔ | RQ3 |
| E8 | `configs/E8.yaml` (PR #30, chưa trên `main`) | chưa chạy | — | ✔ | ✔ | **—** (FinBERT đã học PhraseBank, SPEC) | RQ3 |
| E11 | `configs/llm_prompts.yaml`, prompt **P2** | không huấn luyện | 0,7934 | ✔ | ✔ | ✔ | tham chiếu |
| E12 | `configs/E12.yaml` | `1606687`, T4, sạch | 0,8089 ± 0,0080 | ✔ | ✔ | ✔ | RQ3 |
| E9_E2 | `configs/E9_E2.yaml` | `dc275f7`, T4, sạch | 0,7740 ± 0,0012 | — | — | — | RQ1 (chỉ validation) |
| E9_E5 | `configs/E9_E5.yaml` (PR #30) | chưa chạy | — | — | — | — | RQ1 (chỉ validation) |
| E10_E2_{05,10,20} | `configs/E10_E2_*.yaml` | chưa chạy (Colab) | — | — | — | — | RQ1 (chỉ validation) |
| E10_E5_{05,10,20} | `configs/E10_E5_*.yaml` (PR #30) | chưa chạy | — | — | — | — | RQ1 (chỉ validation) |

**RQ1 không dùng tập test.** Theo quyết định 23/11, E10 đo trên validation; E9 đo trên validation của split ngẫu nhiên.
Như vậy RQ1 hoàn tất mà không chạm tập test nào.

## So sánh chính (định trước, không thêm sau khi xem test)

Mọi so sánh: paired bootstrap 1.000 lần (seed 1) + McNemar chính xác, theo **từng seed** (seed k với seed k),
bằng `evaluate/stats.py`. Một khác biệt được coi là có khi **CI 95% của cả ba seed** không chứa 0.

| RQ | So sánh | Tập |
| --- | --- | --- |
| RQ2 | E1 − E2, E3 − E2, E4 − E2, E13 − E2 (F1 lớp bearish cho E13) | T1 |
| RQ3 suy giảm | Macro-F1 của E2, E5 trên T1 so với T2 (hai tập khác nhau: CI bootstrap độc lập của từng tập và của hiệu) | T1, T2 |
| RQ3 nhãn LLM | E12 − E5, E6 − E5, **E6 − E12** | T2 (và T1) |
| RQ3 phụ | E7 − E5, E8 − E5 | T1, T2 |
| Tham chiếu | E0, E11 trên cả ba tập (E11: một lần chạy, không seed) | T1–T3 |

Báo cáo thêm, không dùng để kết luận: số mẫu, phân bố nhãn mỗi tập, mức chênh nhỏ nhất phát hiện được
(`results/power/`, ~0,006 với n = 1.791; ~0,024 với n = 300).

## Checkpoint — phải sẵn sàng trước khi chạy test

Dự đoán test lấy từ **checkpoint epoch tốt nhất của chính lần chạy validation** ở bảng trên.

| Thí nghiệm | Checkpoint | Trạng thái 04/12 | Ai |
| --- | --- | --- | --- |
| E1, E2, E3, E4, E13 | `checkpoints/<E>/seed{1,2,3}/best.pt` trên máy TV2 (git bỏ qua) | ✔ có đủ 15 file | TV2 |
| E5, E7 | lần chạy cũ **dirty** | ✘ **chạy lại từ commit sạch** trên T4, lưu checkpoint vào Google Drive; kết quả validation mới thay bảng trên | TV3 |
| E6, E12 | checkpoint trong phiên Colab của TV3 | ? TV3 xác nhận còn hay không; nếu mất, chạy lại cùng config/seed/commit và **ghi rõ là chạy lại** | TV3 |
| E8 | chưa có | chạy E8 (PR #30), lưu checkpoint vào Drive | TV3 |
| E0 | không cần (fit lại TF-IDF + LR trên train, có tính tất định) | ✔ | TV1 |
| E11 | không cần (Qwen2.5-7B 4-bit, prompt P2 đã chốt) | ✔ | TV3 |

Nếu một checkpoint phải chạy lại: cùng config, seed, commit và loại thiết bị; ghi Macro-F1 validation mới bên cạnh số
cũ, và dùng **checkpoint mới** cho test. Không chọn giữa hai lần chạy dựa trên điểm.

## Việc còn lại trước khi chạy test

1. TV3: chạy lại E5, E7 sạch; chạy E8, E9_E5, E10_E5; gộp PR #30; lưu checkpoint Transformer vào Drive.
2. TV2: chạy E10_E2 trên Colab (notebook `week5_rnn_e2_e9_e10_colab.ipynb`, phiên mới).
3. TV1: script chạy test (1.25) — kiểm tra SHA-256 split, gold và PhraseBank,
   đọc dự đoán ở `results/test/<E>/seed<k>/preds_T{1,2,3}.jsonl` (định dạng trong `docs/guides/TV1-tuan5.md`), rồi chấm và so sánh theo bảng "So sánh chính".
