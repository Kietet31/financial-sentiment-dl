# Chương 5. Kết luận, hạn chế và hướng mở rộng

> **Bản cuối kỳ (cập nhật 15/12/2026).** Kết luận của RQ2 và RQ3 dựa trên ba tập test (mục 4.8); RQ1 chỉ đo trên validation theo
> thiết kế. Khi test và validation khác nhau, báo cáo nêu cả hai và kết luận theo test.

## 5.1 Trả lời từng câu hỏi nghiên cứu

| RQ | Kết quả trên validation | Trạng thái giả thuyết (validation) | Trên test |
| --- | --- | --- | --- |
| **RQ1** rò rỉ | BiLSTM: điểm tổng 0,7655 (0%) → 0,8005 (20%); trên ID bị lộ +0,12 đến +0,18, trên ID sạch gần 0; mức 5% thấp hơn 0%. DistilBERT: 0,8030 → 0,8050 → 0,8122 → 0,8179 (đơn điệu); trên ID bị lộ +0,05 đến +0,12, ID sạch gần 0. Ở cả hai mô hình, CI của chênh 0% → 20% trên điểm tổng chứa 0 ở một seed | **Xác nhận một phần:** rò rỉ làm phồng điểm đúng ở những tin bị lộ (CI cả ba seed > 0, cả hai mô hình); chưa xác nhận trên điểm tổng theo tiêu chí ba seed. Mức tăng trung bình của BiLSTM lớn hơn (+0,157 so với +0,104 trên tin bị lộ ở mức 20%), nhưng chưa kiểm định trực tiếp và đảo chiều ở một seed, nên **chưa kết luận được mô hình nào nhạy hơn** | Không áp dụng (RQ1 chỉ đo trên validation, quyết định 23/11) |
| **RQ2** kiến trúc | Bỏ GloVe giảm ~0,05 (CI cả ba seed < 0). Bỏ attention (−0,001) và focal loss (−0,005) không khác E2 một cách đáng tin | **Xác nhận cho GloVe; không xác nhận cho attention và focal loss** | **Không yếu tố nào đạt tiêu chí ba seed trên T1.** Bỏ GloVe giảm trung bình 0,038, CI dưới 0 ở 2/3 seed; attention 0/3; focal loss 1/3 trên Macro-F1 (giả thuyết về F1 `bearish` chưa được kiểm định bằng CI) |
| **RQ3** ngoài phân phối | DistilBERT tinh chỉnh hơn BiLSTM ~0,04; FinBERT (E8, 0,8352) hơn E5 ~0,03 (CI cả ba seed > 0); nhãn LLM (E12, E6) hơn mốc E5 dưới 0,006; E6 không hơn E12 trên validation | Không trả lời được bằng validation | **Suy giảm: xác nhận** (E2 −0,18, E5 −0,19 từ T1 sang T2, 3/3 seed). **Nhãn mềm hơn nhãn cứng: bác bỏ** (E6 − E12 trên T2 đổi dấu theo seed). FinBERT không hơn DistilBERT (0/3) |

**Hai kết quả validation không lặp lại trên test:** ảnh hưởng của GloVe (3/3 seed xuống 2/3) và lợi thế của FinBERT so với DistilBERT
(3/3 xuống 0/3). Đây là lý do nhóm chốt cấu hình và so sánh trước, rồi mới chấm test.

**Độ bền trước nhiễu (validation, mục 4.7):** lỗi chính tả làm mọi mô hình huấn luyện đầy đủ sụt 0,03–0,04 Macro-F1 (CI cả ba
seed < 0); ba so sánh định trước (E5 − E2 trên `typo`, `ticker`; E8 − E5 trên `typo`) đều không cho thấy mô hình nào bền hơn.

Theo nguyên tắc báo cáo trung thực của dự án, các kết quả "không xác nhận" ở RQ2, điểm 5% ở RQ1 và kết quả robustness không
khác biệt được giữ nguyên, không bỏ đi.

## 5.2 Hạn chế

1. Số validation đã dùng để chọn epoch và $(T, \alpha)$ nên có thể lạc quan; kết luận RQ2, RQ3 lấy theo test.
2. ONNX INT8 chưa đạt kiểm tra khớp (0,9492 < 0,98); độ trễ mới đo một lần trên một seed và một CPU. FastAPI/Docker, trực quan attention và
   phân tích lỗi theo nhóm đã cắt ngày 14/12 vì thiếu thời gian.
3. Chỉ ba seed; dao động giữa seed (đặc biệt E2 trên GPU, 0,017) lớn hơn nhiều khác biệt cần phát hiện.
4. Nhãn vàng 2026 có kappa 0,51 trước phân xử (dưới mục tiêu 0,6). Một phần nhãn vàng đến từ bộ nhãn chung do nhóm duyệt mà
   repo chỉ lưu `id,label`, nên repo không tự chứng minh được nhãn đó do người gán; 34 ID bất đồng đã được cả nhóm phân xử mù. Chi tiết ở chương 3 và `context/decisions.md`.
5. Tập 2026 chỉ 300 tiêu đề; mức chênh Macro-F1 nhỏ nhất phát hiện được trong mô phỏng khoảng 0,024 (n = 300), so với ~0,006 (n = 1.791). Mô phỏng này lạc quan, không phải bảo đảm cho test thật.
6. E10 dùng bản sao chính xác là phần lớn rò rỉ (81,3% ở mức 20%), mạnh hơn rò rỉ gần trùng tự nhiên; tập train và từ điển cũng lớn dần theo mức rò rỉ. Split theo cụm chỉ không có rò rỉ theo các cạnh đã phát hiện: 5 trong 71 cặp kiểm tay là gần trùng vẫn nằm ở hai tập khác nhau. Giả thuyết focal loss (và danh sách so sánh đã khóa) nhắm vào F1 lớp `bearish`, nhưng quy trình chấm chỉ tính CI cho Macro-F1, nên chưa đủ bằng chứng thống kê cho giả thuyết này.
7. Kho tiêu đề không nhãn nhỏ hơn dự kiến (1.409 so với ~3.000), do GDELT chỉ có tiêu đề dựng từ URL.

Các hạn chế trên được phân loại theo bốn nhóm tính hợp lệ (nội tại, ngoại tại, cấu trúc, kết luận thống kê) kèm biện pháp đã làm và rủi ro còn lại ở mục 4.11.

## 5.3 Hướng mở rộng

Mở rộng tập 2026 và gán độc lập 100 ID bởi hai người để có kappa đạt mục tiêu; thử nhiều nguồn nhãn LLM (không chỉ một prompt);
đo rò rỉ gần trùng tự nhiên thay vì bản sao chính xác; thêm seed để thu hẹp CI.
