# Chương 5. Kết luận, hạn chế và hướng mở rộng

> **Bản cuối kỳ (cập nhật 14/12/2026) — CHỜ KẾT QUẢ TEST.** Các kết luận dưới đây dựa trên validation và là **tạm thời**;
> cột "Trên test" sẽ điền sau khi chạy ba tập test đúng một lần (mục 4.8). Kết luận chính thức của RQ2, RQ3 dựa trên test.

## 5.1 Trả lời tạm cho từng câu hỏi nghiên cứu

| RQ | Kết quả trên validation | Trạng thái giả thuyết (validation) | Trên test |
| --- | --- | --- | --- |
| **RQ1** rò rỉ | BiLSTM: điểm tổng 0,7655 (0%) → 0,8005 (20%); trên ID bị lộ +0,12 đến +0,18, trên ID sạch gần 0; mức 5% thấp hơn 0%. DistilBERT: 0,8030 → 0,8050 → 0,8122 → 0,8179 (đơn điệu); trên ID bị lộ +0,05 đến +0,12, ID sạch gần 0. Ở cả hai mô hình, CI của chênh 0% → 20% trên điểm tổng chứa 0 ở một seed | **Xác nhận một phần:** rò rỉ làm phồng điểm đúng ở những tin bị lộ (CI cả ba seed > 0, cả hai mô hình); chưa xác nhận trên điểm tổng theo tiêu chí ba seed. **BiLSTM nhạy hơn** (+0,157 so với +0,104 trên tin bị lộ ở mức 20%) | Không áp dụng (RQ1 chỉ đo trên validation, quyết định 23/11) |
| **RQ2** kiến trúc | Bỏ GloVe giảm ~0,05 (CI cả ba seed < 0). Bỏ attention (−0,001) và focal loss (−0,005) không khác E2 một cách đáng tin | **Xác nhận cho GloVe; không xác nhận cho attention và focal loss** | **[CHỜ]** E1/E3/E4/E13 − E2 trên T1 |
| **RQ3** ngoài phân phối | DistilBERT tinh chỉnh hơn BiLSTM ~0,04; FinBERT (E8, 0,8352) hơn E5 ~0,03 (CI cả ba seed > 0); nhãn LLM (E12, E6) hơn mốc E5 dưới 0,006; E6 không hơn E12 trên validation | **Chưa trả lời:** cần T2 (300 tiêu đề 2026) để đo suy giảm và so E6 với E12 | **[CHỜ]** suy giảm T1 → T2 của E2, E5; E6 − E12 trên T2 |

**Độ bền trước nhiễu (validation, mục 4.7):** lỗi chính tả làm mọi mô hình huấn luyện đầy đủ sụt 0,03–0,04 Macro-F1 (CI cả ba
seed < 0); ba so sánh định trước (E5 − E2 trên `typo`, `ticker`; E8 − E5 trên `typo`) đều không cho thấy mô hình nào bền hơn.

Theo nguyên tắc báo cáo trung thực của dự án, các kết quả "không xác nhận" ở RQ2, điểm 5% ở RQ1 và kết quả robustness không
khác biệt được giữ nguyên, không bỏ đi.

## 5.2 Hạn chế

1. **[CHỜ]** Kết quả test; số validation đã dùng để chọn epoch và $(T, \alpha)$ nên hơi lạc quan.
2. ONNX INT8 chưa đạt kiểm tra khớp (0,9486 < 0,98) và mới đo một lần trên một seed. FastAPI/Docker, trực quan attention và
   phân tích lỗi theo nhóm đã cắt ngày 14/12 vì thiếu thời gian.
3. Chỉ ba seed; dao động giữa seed (đặc biệt E2 trên GPU, 0,017) lớn hơn nhiều khác biệt cần phát hiện.
4. Nhãn vàng 2026 có kappa 0,51 trước phân xử (dưới mục tiêu 0,6). Một phần nhãn vàng đến từ bộ nhãn chung do nhóm duyệt mà
   repo chỉ lưu `id,label`, nên repo không tự chứng minh được nhãn đó do người gán; 34 ID bất đồng đã được cả nhóm phân xử mù. Chi tiết ở chương 3 và `context/decisions.md`.
5. Tập 2026 chỉ 300 tiêu đề; mức chênh Macro-F1 nhỏ nhất phát hiện được trong mô phỏng khoảng 0,024 (n = 300), so với ~0,006 (n = 1.791). Mô phỏng này lạc quan, không phải bảo đảm cho test thật.
6. E10 dùng bản sao chính xác là phần lớn rò rỉ, mạnh hơn rò rỉ gần trùng tự nhiên.
7. Kho tiêu đề không nhãn nhỏ hơn dự kiến (1.409 so với ~3.000), do GDELT chỉ có tiêu đề dựng từ URL.

## 5.3 Việc còn lại trước khi nộp (19/12)

| Việc | Ai |
| --- | --- |
| Chấm ba tập test đúng một lần (`evaluate/run_test.py`) từ 72 tệp dự đoán đã nộp; điền mục 4.8, cột "Trên test" ở 5.1 | TV1 |
| Đo lại ONNX từ commit sạch; demo Gradio | TV3 |
| Cấp link checkpoint (Drive/HF) cho giảng viên | TV2, TV3 |
| Chạy lại từ README trên máy sạch | TV2 |
| Điền bảng thành viên, slide, dựng gói nộp | Cả nhóm, TV1 |

## 5.4 Hướng mở rộng

Mở rộng tập 2026 và gán độc lập 100 ID bởi hai người để có kappa đạt mục tiêu; thử nhiều nguồn nhãn LLM (không chỉ một prompt);
đo rò rỉ gần trùng tự nhiên thay vì bản sao chính xác; thêm seed để thu hẹp CI.
