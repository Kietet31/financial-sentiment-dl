# Chương 1. Mở đầu

> **Bản cuối kỳ (cập nhật 14/12/2026) — CHỜ KẾT QUẢ TEST.** Số liệu hiện có là kết quả trên **validation**. Ba tập test
> chạy đúng một lần; kết quả sẽ điền vào mục 4.8 và chương 5 (các chỗ ghi **[CHỜ]**).

## 1.1 Bài toán

Cho một tiêu đề hoặc câu tin tài chính tiếng Anh, mô hình dự đoán một trong ba nhãn: `bearish` (tin xấu cho giá),
`neutral` (trung tính) hoặc `bullish` (tin tốt cho giá), kèm xác suất từng nhãn. Đây là bài toán phân loại văn bản ngắn
ba lớp. Metric chính là **Macro-F1** (trung bình F1 ba lớp), vì lớp `neutral` chiếm khoảng 65% dữ liệu và accuracy sẽ che
mất kết quả kém ở hai lớp còn lại.

Toàn bộ mô hình được cài đặt, huấn luyện hoặc tinh chỉnh bằng PyTorch. Riêng E0 (TF-IDF + hồi quy logistic) dùng
scikit-learn làm mốc tham chiếu, và E11 (Qwen2.5-7B zero-shot) chỉ suy luận, không huấn luyện.

## 1.2 Động lực: đo đúng quan trọng hơn điểm cao

Các bộ dữ liệu tweet tài chính chứa nhiều bản gần trùng (cùng một tin được đăng lại với vài chữ khác). Nếu chia train/test
ngẫu nhiên, bản gần trùng của một mẫu test nằm sẵn trong train, và điểm test cao hơn khả năng thật của mô hình. Dự án
vì vậy tập trung vào ba việc:

1. chia tập theo **cụm gần trùng** để giảm rò rỉ giữa train, validation và test;
2. kiểm định **ngoài phân phối** trên tiêu đề báo chí năm 2026 do nhóm tự gán nhãn tay;
3. kết luận bằng **khoảng tin cậy 95% của chênh lệch** (paired bootstrap, 1.000 lần) kèm McNemar, không chỉ so điểm trung bình.

## 1.3 Câu hỏi nghiên cứu

| RQ | Câu hỏi | Giả thuyết | Bác bỏ khi | Thí nghiệm |
| --- | --- | --- | --- | --- |
| RQ1 | Rò rỉ dữ liệu làm Macro-F1 cao giả tạo bao nhiêu; BiLSTM hay DistilBERT nhạy hơn? | Macro-F1 tăng đơn điệu theo tỷ lệ ID validation bị lộ vào train | Đường phẳng, hoặc CI của chênh 0% → 20% chứa 0 | E9, E10 |
| RQ2 | Attention, GloVe, focal loss đóng góp bao nhiêu cho BiLSTM? | Bỏ attention hoặc GloVe làm giảm Macro-F1; focal loss tăng F1 lớp thiểu số | CI của chênh so với E2 chứa 0 | E1–E4, E13 |
| RQ3 | Mô hình học trên tweet giảm bao nhiêu trên tiêu đề báo 2026; chưng cất nhãn mềm từ LLM có giúp hơn nhãn cứng không? | Giảm trên 2026; E6 (nhãn mềm) hơn E12 (nhãn cứng) | CI suy giảm chứa 0, hoặc E6 không hơn E12 | E5–E8, E11, E12 |

RQ3 đo độ lệch **kết hợp** giữa nguồn/văn phong và thời gian; báo cáo không kết luận riêng về thời gian.

## 1.4 Đóng góp

- Một quy trình chia dữ liệu theo cụm gần trùng, có kiểm tra tay 100 cặp, lưu ID và SHA-256 để mọi thí nghiệm dùng cùng một split.
- Bộ nhãn vàng 300 tiêu đề báo 2026, gán tay (không dùng AI), có phân xử và khóa bằng SHA-256 trước khi chạy test.
- Ma trận thí nghiệm E0–E13, mỗi thí nghiệm chỉ đổi một yếu tố so với mốc, 3 seed, ghi commit/seed/thư viện/GPU vào `results/`.
- Thí nghiệm rò rỉ có kiểm soát (E10): cố ý đưa 5/10/20% ID validation vào train và đo mức tăng điểm, tách riêng nhóm bị lộ và nhóm sạch.
- Chưng cất nhãn mềm từ LLM (E6) so với nhãn cứng (E12) cho DistilBERT.

## 1.5 Phạm vi báo cáo

Báo cáo này trình bày những gì đã hoàn tất đến 14/12/2026 và nói rõ phần chưa làm hoặc đã cắt:

| Đã có | Chưa có | Đã cắt (14/12) |
| --- | --- | --- |
| Split, nhãn vàng 300 ID đã khóa, E0–E13 trên validation (Transformer chạy sạch trên Tesla T4) | **Kết quả ba tập test [CHỜ]** — dự đoán đã nộp, chưa chấm | FastAPI + Docker |
| E9, E10 cho BiLSTM và DistilBERT; robustness cho E1–E8, E12, E13 | Đo lại ONNX từ commit sạch (INT8 chưa đạt kiểm tra khớp) | Trực quan attention |
| Bootstrap, McNemar, mô phỏng mức chênh phát hiện được; nhật ký huấn luyện 67 lần chạy | Demo Gradio **[CHỜ — TV3]** | Phân tích lỗi theo nhóm |
| Mã huấn luyện, đánh giá, dự đoán test; dự đoán test giai đoạn A (72 tệp) | | |

Thứ tự cắt khi thiếu thời gian đã ghi trong `SPEC.md`: E13 → E12 → FastAPI/Docker. E13 và E12 đã chạy xong; ngày 14/12 nhóm cắt
FastAPI/Docker, trực quan attention và phân tích lỗi theo nhóm (`context/decisions.md`). Luôn giữ E0–E4, E9, E10 và test 2026.

## 1.6 Bố cục

Chương 2 trình bày mô hình (RNN/CNN/attention; Transformer và chưng cất). Chương 3 trình bày dữ liệu, chia tập và nhãn.
Chương 4 trình bày thiết lập, kết quả trên validation, các ablation, độ bền trước nhiễu và kết quả test. Chương 5 nêu kết luận tạm, hạn chế và việc còn lại.
Phụ lục ghi công cụ AI, nguồn dữ liệu, mô hình tiền huấn luyện và cách tái lập.
