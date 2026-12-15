# PLAN — các bước thực hiện

Đánh dấu `[x]` khi xong, kèm commit hoặc kết quả. Mốc ◆ phải đạt mới sang tuần sau.
TV1 = dữ liệu & thống kê · TV2 = RNN/CNN · TV3 = Transformer & demo.

## Lịch bù (ĐỀ XUẤT 10/11/2026, chờ cả nhóm duyệt) — giữ nguyên phạm vi, làm dày hơn

Việc tuần 1 bàn giao muộn (01/11) và tuần 2 chưa xong, nên các ngày ghi ở từng tuần bên dưới không còn
đúng. **Không cắt phạm vi**: E0–E13, robustness, ONNX, Gradio, FastAPI + Docker vẫn giữ. Bù bằng cách
làm dày hơn: ~10–12 giờ/tuần mỗi người (chưa kể gán nhãn), chạy GPU qua đêm trên Colab/Kaggle, viết code
trước khi có split/nhãn, viết các chương báo cáo song song với thí nghiệm. Nộp **mục tiêu Thứ Bảy 19/12**,
hạn cứng 20/12 (dự phòng cuối còn 2 ngày thay vì 4).

| Giai đoạn | Ngày | Việc (tương ứng tuần trong PLAN) | Mốc ◆ |
| --- | --- | --- | --- |
| S0 | Thứ Ba 10/11 – Thứ Sáu 13/11 | Xong tuần 2: gộp PR, **chốt split + SHA-256**, E0, khung đánh giá, prompt A/B/C, gán thử 30 + kappa + sửa GUIDE (ngoài split, phần còn lại xong trước Chủ Nhật 15/11). TV2 viết sẵn TextCNN và BiLSTM-Attention | Thứ Sáu 13/11 tối: split chốt trên `main` |
| S1 | Thứ Bảy 14/11 – Thứ Sáu 20/11 | Tuần 3 và đầu tuần 4: E1, E2 (TV2); E5, E7 và bắt đầu nhãn mềm LLM chạy qua đêm (TV3); bootstrap, McNemar, mô phỏng mức chênh, dữ liệu rò rỉ 5/10/20% (TV1); gán nhãn đợt 1 (~70/người) | Thứ Sáu 20/11: E1, E2, E5, E7 trên validation; nhãn đợt 1 xong |
| S2 | Thứ Bảy 21/11 – Thứ Sáu 27/11 | Cuối tuần 4: E3, E4 (TV2); nhãn mềm xong, E6, E12 (TV3); gán nhãn đợt 2 (~65/người) | Thứ Sáu 27/11: ablation, E6, E12 trên validation; nhãn đợt 2 xong |
| S3 | Thứ Bảy 28/11 – Thứ Sáu 04/12 | Tuần 5: kappa, phân xử, **chốt nhãn test 2026** (TV1); E9, E10 cho BiLSTM và E13 (TV2); E9, E10 cho DistilBERT, E8, E11 (TV3). Viết sẵn code robustness, ONNX, Gradio, FastAPI trên validation | **Thứ Sáu 04/12: mọi lựa chọn đã chốt, nhãn test đã khóa** |
| S4 | Thứ Bảy 05/12 – Thứ Hai 07/12 | Tuần 6: **chạy ba tập test đúng một lần**, bảng kết quả, CI 95%, McNemar (TV1) | Thứ Hai 07/12: kết quả test cố định |
| S5 | Thứ Ba 08/12 – Chủ Nhật 13/12 | Tuần 6 còn lại và tuần 7: robustness (TV2, TV3); phân tích lỗi (TV1); trực quan attention, FastAPI + Dockerfile (TV2); ONNX, đo latency CPU, demo Gradio (TV3) | Chủ Nhật 13/12: mọi bảng, hình, demo đã xong |
| S6 | Thứ Hai 14/12 – Thứ Năm 17/12 | Tuần 8: hoàn thiện báo cáo 5 chương (phần phương pháp viết sẵn từ S2), kết quả RQ1–RQ3, slide | Thứ Năm 17/12: báo cáo và slide bản đầy đủ |
| Dự phòng | Thứ Sáu 18/12 – Thứ Bảy 19/12 | TV2 chạy lại từ README trên máy sạch; TV3 rà soát slide và demo; TV1 nộp bài trên Google Classroom | **Nộp Thứ Bảy 19/12** (hạn cứng 20/12) |

Phần của con người không nén được: gán nhãn (~135/người) theo hai đợt 20/11 và 27/11, kappa và phân xử
trước 04/12. Nếu trượt mốc ◆ quá 2 ngày thì họp ngay và áp dụng thứ tự cắt đã có trong `SPEC.md`
(E13 → E12 → FastAPI/Docker); chưa cắt gì từ bây giờ.

## Tuần 1 (22–28/10) ◆ RQ và ma trận chốt trước mọi lần huấn luyện

Chi tiết từng việc và checkpoint CP0–CP2: [docs/WEEK1.md](docs/WEEK1.md).

- [x] TV1: tải Twitter FNS, PhraseBank, GloVe; kiểm tra giấy phép; EDA — [kết quả 01/11](results/TV1_WEEK1.md), hash và hình trong `results/`
- [ ] TV1: chốt hướng dẫn gán nhãn (`labeling/GUIDE.md`) — đã bổ sung quy tắc, 9 ví dụ FNS và ca khó ngày 01/11; chờ cả 3 người duyệt CP2
- [x] TV2: xuất tiêu đề 2026 từ pipeline; đóng gói script khử trùng lặp — `scripts/export_headlines.py` (`348825e`), `scripts/dedup.py`
- [x] TV2: tokenizer, nạp GloVe — `models/tokenizer.py` (`3fa1716`), `models/embeddings.py`
- [x] TV3: chạy thử DistilBERT nhỏ và Qwen 4-bit trên Colab — `notebooks/colab_setup.ipynb`, log và ngân sách GPU trong `results/smoke/` (`bc36845`)
- [ ] Cả nhóm: kiểm tra khả thi — tỷ lệ trùng thực tế trong Twitter FNS (quyết định mức rò rỉ E10) — TV1 đã đo: 12,72% trong cụm trùng, trần thô 50,28%; thực tế đã giải quyết bằng Phương án A E10 (23/11), chờ nhóm tick
- [ ] Cả nhóm: nộp proposal — đã rà nội dung; còn placeholder thông tin nhóm/MSSV và chưa có xác nhận nộp

## Tuần 2 (29/10–4/11) ◆ split chốt kèm hash; gán thử 30 tiêu đề

Chi tiết, hợp đồng chung và checkpoint CP2 (bù)–CP4: [docs/WEEK2.md](docs/WEEK2.md) (đề xuất dời mốc ◆ sang 07/11).

- [x] TV1: phân cụm, kiểm tra 100 cặp, split + SHA-256; baseline E0 — `data/splits/SHA256SUMS` (`60d193c`), `results/E0/seed1/`
- [x] TV2: vòng huấn luyện chung (seed, config, log, early stopping) — `train/loop.py`, `train/run.py` (`d072a03`)
- [x] TV3: prompt A/B/C, kiểm tra top-10 logits; khung đánh giá chung — `evaluate/metrics.py`, `tests/test_metrics.py`, `configs/llm_prompts.yaml`, `notebooks/llm_prompts.ipynb`, `results/E11/{P1,P2,P3}/preds_validation.jsonl`, `results/llm_prompts/top10_check.json` (chốt `P2` với validation `macro_f1 = 0.7934`)
- [ ] Cả nhóm: gán thử 30 tiêu đề, sửa hướng dẫn — **thay thế** bởi quyết định gold 02/12; bỏ đánh dấu 23/11: nhãn gán thử do LLM tạo, chuyển sang `labeling/llm_annotations/`

- [x] TV1: selected 30 trial IDs (seed 2026); see `labeling/trial30_ids.csv`.
- [x] TV1: share the IDs and exclude them when selecting the final 2026 test set — checked 14/12: 0 of 30 trial IDs in `labeling/test300_ids.csv`.

## Tuần 3 (5–11/11)

Chi tiết theo lịch bù (S1, đến 20/11): [docs/WEEK3.md](docs/WEEK3.md).

- [x] TV1: bootstrap, McNemar, mô phỏng mức chênh phát hiện được — `evaluate/stats.py` (`db48dc9`), `scripts/simulate_power.py`, `results/power/`
- [x] TV2: TextCNN (E1), BiLSTM-Attention (E2) trên validation — Macro-F1 validation E1 0,755 ± 0,005, E2 0,758 ± 0,010 (3 seed; `results/rq2_validation.md`)
- [x] TV3: DistilBERT (E5), đóng băng (E7) — `results/E5/`, `results/E7/` (chạy lại sạch trên T4, PR #46)
- [ ] Cả nhóm: gán nhãn đợt 1 (~70 nhãn/người) — **thay thế** bởi quyết định gold 02/12 (TV2 300 + nhãn nhóm). 23/11: nhãn của TV1, TV3 do LLM tạo, không dùng; TV2 gán tay toàn bộ 300 tiêu đề vào `labeling/gold/`

## Tuần 4 (12–18/11)

Chi tiết theo lịch bù (S2, đến 27/11), kèm thiết kế lại E10 và kế hoạch gán nhãn gold: [docs/WEEK4.md](docs/WEEK4.md).

- [x] TV1: tạo dữ liệu rò rỉ 5/10/20% vào validation theo Phương án A — manifest, hash và hướng dẫn tại `results/E10/`; loader huấn luyện chưa tích hợp overlay.
- [x] TV2: ablation E3, E4 (3 seed) — validation E3 0,757 ± 0,007, E4 0,706 ± 0,011 (E2 0,758); `results/rq2_validation.md`, commit chạy `277fc66`
- [x] TV3: LLM nhãn mềm; E6, E12 — `results/llm_soft_labels/` (1.409 tiêu đề đủ điều kiện, không phải ~3k), `results/E6/`, `results/E12/` (PR #46)
- [ ] Cả nhóm: gán nhãn đợt 2 (~65 nhãn/người) — **thay thế** bởi quyết định gold 02/12

## Tuần 5 (19–25/11) ◆ kappa xong, nhãn test 2026 chốt

Chi tiết theo lịch bù (S3, đến Thứ Sáu 04/12): phân xử, khóa gold, E8, E9, E10 và chốt cấu hình: [docs/WEEK5.md](docs/WEEK5.md).

- [x] TV1: kappa, phân xử, chốt nhãn; tổng hợp RQ1 — kappa TV2–nhóm 0,51, phân xử 34 ID, khóa gold `labeling/gold_final.csv` (PR #36, `1fdc172`); RQ1 PR #44, `results/rq1_validation.md`
- [x] TV2: E9, E10 cho BiLSTM; E13 — E9 0,774 ± 0,001 (PR #35), E10 5/10/20% (PR #42), `results/gpu/E9_E2`, `results/gpu/E10_E2_*`; E13 xong 23/11: validation 0,754 ± 0,009 (E2 0,758), `results/rq2_validation.md`
- [x] TV3: E9, E10 cho DistilBERT; E8; E11 — `results/E9_E5/`, `results/E10_E5_{05,10,20}/`, `results/E8/`, `results/E11/` (PR #30, #46)

## Tuần 6 (26/11–2/12) ◆ chạy test một lần, kết quả cố định

- [x] TV1: chạy ba tập test; bảng kết quả, CI, McNemar — chấm 15/12 từ commit sạch `dc2623e` (PR #53, `results/test/{RUN_ONCE.json,test_scores.json,test_results.md}`); SHA-256 của 75 tệp dự đoán khớp
- [x] TV2: tạo bộ robustness — `evaluate/robustness.py` + `tests/test_robustness.py` (20 test, chỉ validation); lưu dự đoán theo ID và so sánh mức sụt ghép cặp (`--compare`, kế hoạch `context/decisions.md` 10/12)
- [ ] Cả nhóm: TV1/TV3 xác nhận kế hoạch so sánh robustness (10/12) trước khi TV3 chạy — TV3 đã chạy 13/12 (PR #49); repo chưa ghi xác nhận
- [x] TV2: robustness E1–E4, E13 trên validation, 3 seed, `results/robustness/E{1,2,3,4,13}_validation.json` (10/12; Macro-F1 sạch khớp lần chạy validation đã lưu). Lỗi chính tả: trung bình −0,032…−0,039, CI không chứa 0 ở cả 3 seed cho cả 5 mô hình; đổi mã cổ phiếu = 0 đúng như thiết kế; HOA/thường ≈ 0 (|Δ| ≤ 0,0012). Chưa kết luận khác biệt giữa các mô hình (chưa so ghép cặp)
- [x] TV2: giai đoạn A tập test — 27 tệp dự đoán E1–E4, E13 (12/12, commit chạy `b8b6854`, cây sạch); `--check-validation` khớp 15/15 (sai khác 0); chỉ ghi theo `MATRIX` (E1, E2: T1–T3; E3, E4, E13: T1); không đọc nhãn, không tính điểm. Commit `provenance.json` + `results/test/TV2_SHA256SUMS`; tệp dự đoán gửi TV1 qua zip
- [x] TV3: robustness Transformer (`E5, E6, E7, E8, E12`, 3 seed; `E11` tùy chọn chưa chạy) & giai đoạn A tập test — 45 tệp dự đoán `E5–E8, E12` + `E11` (`2026-12-13`, commit `a9df9f3`, `Tesla T4`, cây sạch; Ô 3 khớp `15/15`, không đứt phiên); commit `16` `provenance.json` + `results/test/TV3_SHA256SUMS`; `tv3_test_preds.zip` gửi TV1 (`SHA-256: 879958e0...`).

## Tuần 7 (3–9/12)

- [ ] ~~TV1: phân tích lỗi theo nhóm~~ — **cắt 14/12** (`context/decisions.md`)
- [ ] ~~TV2: trực quan attention; FastAPI + Dockerfile~~ — **cắt 14/12** (`context/decisions.md`)
- [ ] TV3: xuất ONNX, đo latency CPU — **bắt buộc nộp.** Đã có `results/onnx/E5_seed1_benchmark.json` nhưng chạy khi cây có thay đổi → chạy lại từ commit sạch
- [x] TV2 (nhận từ TV3 15/12): demo Gradio — `app/demo.py`, `inference/predict.py`; đã chạy thử với E1, E2 thật; E5, E8 chờ checkpoint của TV3

## Tuần 8 (10–16/12)

- [ ] TV1: chương 3, kết quả RQ1; ghép báo cáo
- [ ] TV2: chương 2 (RNN/CNN/attention), kết quả RQ2
- [ ] TV3: chương 2 (Transformer, chưng cất), kết quả RQ3, demo
- [ ] Cả nhóm: slide

## Dự phòng (17–20/12) ◆ nộp trước 20/12

- [ ] TV2: chạy lại toàn bộ từ README trên máy sạch
- [ ] TV3: rà soát slide và demo
- [ ] TV1: nộp bài trên Google Classroom

## Nộp giữa kỳ (ĐỀ XUẤT 05/12, chờ nhóm duyệt)

Thiết kế gói nộp, trạng thái từng yêu cầu và thứ tự làm: [docs/MIDTERM.md](docs/MIDTERM.md).

- [ ] Cả nhóm: trả lời câu hỏi mở (hạn nộp, số nhóm, tên đề tài, MSSV nhóm trưởng, % đóng góp)
- [x] PR #30, #44, #45 gộp vào `main` 05/12 (#44 đã đổi base sang `main` và gỡ xung đột)
- [x] TV3: chạy lại sạch E5–E10 trên Tesla T4, commit `c99ba93`, 27 lần chạy (PR #46); 15/15 checkpoint Transformer trên Drive của TV3
- [ ] TV3: gộp PR #46; cấp link Drive công khai cho giảng viên
- [ ] TV2: tải 15 checkpoint E1–E4, E13 lên Drive/HF
- [x] TV2: `scripts/plot_curves.py` và hình `results/figures/` (chưa commit)
- [ ] TV2: `inference/predict.py`
- [x] TV2: README mục tái lập và ghi nhận AI (chưa commit)
- [x] Bản nháp báo cáo ch1, ch4, ch5, phụ lục và slide 15 trang (chưa commit; `scripts/build_report.py` ghép ra PDF)
- [x] Cập nhật số E5–E10 sạch của TV3 vào ch4, ch5, slide, poster (05/12)
- [ ] Cả nhóm: điền `submission/*` (MSSV, vai trò, % đóng góp, link tải)
- [ ] TV1: dựng zip bằng `scripts/make_submission.py` và nộp

### Tiến độ TV1 S1/S2 (22/11)

- E0 validation: lần 22/11 Macro-F1 0,7096, cây làm việc có thay đổi; chạy lại 26/11 từ commit sạch `865ac25` cho cùng Macro-F1 và file dự đoán, metadata tại `results/E0/seed1/`.
- Bootstrap paired và McNemar exact đã có code và test; chưa đánh giá test.
- Đã chọn 300 ID RSS seed 2026 và phân công hai đợt; chờ gửi nhóm và từng người tự gán nhãn.
- E10: Phương án A đã chốt ngày 23/11, giữ test nguyên vẹn; 90/180/359 ID validation bị lộ trong các manifest lồng nhau tại `results/E10/manifests/`. Trần k−1 gần trùng của thiết kế cũ được lưu tại `results/feasibility/E10_frozen_split.md`.
- Gold tuần 4 đạt 180/300 ID theo phương án bộ nhãn chung đã được nhóm duyệt: giữ 68 ID gold hiện có và nhập 112 ID mới tại `labeling/gold/group_approved_week4.csv`. Chưa khóa gold hoặc xác minh được các cặp gán độc lập để tính kappa; xem `docs/WEEK4.md`.

- Đính chính theo quyết định 23/11: nhãn đợt 1 TV1 do LLM tạo, không phải gold; ghi chép cũ về 69 + 65 tiêu đề và 23 ghi chú không chứng minh gán tay. Trạng thái đợt 2 và các trường hợp cần xem xét chờ TV1/nhóm xác nhận.
