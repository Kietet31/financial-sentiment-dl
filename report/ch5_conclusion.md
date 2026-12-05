# Chương 5. Kết luận tạm, hạn chế và việc còn lại

> **Bản nháp giữa kỳ (05/12/2026).** Các kết luận dưới đây dựa trên validation và là **tạm thời**; kết luận chính thức của mỗi
> RQ chỉ rút ra sau khi chạy ba tập test đúng một lần.

## 5.1 Trả lời tạm cho từng câu hỏi nghiên cứu

| RQ | Kết quả trên validation | Trạng thái giả thuyết | Còn thiếu |
| --- | --- | --- | --- |
| **RQ1** rò rỉ | BiLSTM: điểm tổng 0,7655 (0%) → 0,8005 (20%); trên ID bị lộ +0,12 đến +0,18, trên ID sạch gần 0; mức 5% thấp hơn 0%. DistilBERT: 0,8030 → 0,8050 → 0,8122 → 0,8179 (đơn điệu); trên ID bị lộ +0,05 đến +0,12, ID sạch gần 0. Ở cả hai mô hình, CI của chênh 0% → 20% trên điểm tổng chứa 0 ở một seed | **Xác nhận một phần:** rò rỉ làm phồng điểm đúng ở những tin bị lộ (CI cả ba seed > 0, cả hai mô hình); chưa xác nhận trên điểm tổng theo tiêu chí ba seed. **BiLSTM nhạy hơn** (+0,157 so với +0,104 trên tin bị lộ ở mức 20%) | Test không dùng cho RQ1; có thể thêm seed |
| **RQ2** kiến trúc | Bỏ GloVe giảm ~0,05 (CI cả ba seed < 0). Bỏ attention (−0,001) và focal loss (−0,005) không khác E2 một cách đáng tin | **Xác nhận cho GloVe; không xác nhận cho attention và focal loss** | Kiểm định ghép cặp E1 − E2; chạy trên T1 (test) |
| **RQ3** ngoài phân phối | DistilBERT tinh chỉnh hơn BiLSTM ~0,04; FinBERT (E8, 0,8352) hơn E5 ~0,03 (CI cả ba seed > 0); nhãn LLM (E12, E6) hơn mốc E5 dưới 0,006; E6 không hơn E12 trên validation | **Chưa trả lời:** cần T2 (300 tiêu đề 2026) để đo suy giảm và so E6 với E12 | Chạy test T1/T2/T3 |

Theo nguyên tắc báo cáo trung thực của dự án, các kết quả "không xác nhận" ở RQ2 và điểm 5% ở RQ1 được giữ nguyên, không
bỏ đi.

## 5.2 Hạn chế

1. Chưa có kết quả test; số validation đã dùng để chọn epoch và $(T, \alpha)$ nên hơi lạc quan.
2. ONNX INT8 chưa đạt kiểm tra khớp (0,9486 < 0,98) và mới đo một lần trên một seed; chưa có demo Gradio hay FastAPI.
3. Chỉ ba seed; dao động giữa seed (đặc biệt E2 trên GPU, 0,017) lớn hơn nhiều khác biệt cần phát hiện.
4. Nhãn vàng 2026 có kappa 0,51 trước phân xử (dưới mục tiêu 0,6). Một phần nhãn vàng đến từ bộ nhãn chung do nhóm duyệt mà
   repo chỉ lưu `id,label`, nên repo không tự chứng minh được nhãn đó do người gán; 34 ID bất đồng đã được cả nhóm phân xử mù. Chi tiết ở chương 3 và `context/decisions.md`.
5. Tập 2026 chỉ 300 tiêu đề; mức chênh Macro-F1 nhỏ nhất phát hiện được trong mô phỏng khoảng 0,024 (n = 300), so với ~0,006 (n = 1.791). Mô phỏng này lạc quan, không phải bảo đảm cho test thật.
6. E10 dùng bản sao chính xác là phần lớn rò rỉ, mạnh hơn rò rỉ gần trùng tự nhiên.
7. Kho tiêu đề không nhãn nhỏ hơn dự kiến (1.409 so với ~3.000), do GDELT chỉ có tiêu đề dựng từ URL.

## 5.3 Việc còn lại đến hạn cuối kỳ

| Việc | Ai |
| --- | --- |
| Chia sẻ link checkpoint (đã lưu 15/15 file trên Google Drive của TV3, cần cấp quyền cho giảng viên) | TV3 |
| Chạy ba tập test đúng một lần (`evaluate/run_test.py`, `scripts/predict_test_rnn.py`); bảng kết quả, CI 95%, McNemar | TV1, TV2, TV3 |
| Robustness (nhiễu chính tả, đổi ticker, ...) cho BiLSTM và Transformer | TV2, TV3 |
| Phân tích lỗi theo nhóm; trực quan attention | TV1, TV2 |
| ONNX, đo latency CPU, demo Gradio; FastAPI + Docker nếu kịp | TV3, TV2 |
| Hoàn thiện báo cáo và slide; chạy lại toàn bộ từ README trên máy sạch | Cả nhóm |

## 5.4 Hướng mở rộng

Mở rộng tập 2026 và gán độc lập 100 ID bởi hai người để có kappa đạt mục tiêu; thử nhiều nguồn nhãn LLM (không chỉ một prompt);
đo rò rỉ gần trùng tự nhiên thay vì bản sao chính xác; thêm seed để thu hẹp CI.
