# Tóm tắt

Mô hình phân tích cảm xúc tài chính có thể đạt điểm cao một cách giả tạo khi tập đánh giá chứa bản gần trùng của dữ liệu huấn luyện. Đồ án này phân loại tiêu đề tin tài chính tiếng Anh thành ba lớp (bearish, neutral, bullish) và đặt trọng tâm vào việc đo đúng. Nhóm chia 11.931 tweet theo cụm gần trùng, tự gán nhãn 300 tiêu đề báo năm 2026 để kiểm tra ngoài phân phối, và chốt mọi cấu hình cùng phép so sánh trước khi chấm ba tập test.

Các mô hình gồm TF-IDF với hồi quy logistic, TextCNN, BiLSTM-Attention, DistilBERT, FinBERT và Qwen2.5-7B zero-shot. Hầu hết thí nghiệm chạy với ba seed. Một khác biệt chỉ được chấp nhận khi khoảng tin cậy 95% loại trừ 0 ở cả ba seed.

Kết quả chính:

- **Rò rỉ dữ liệu** làm phồng điểm ở đúng những tin bị lộ. Khi 20% ID validation bị lộ, Macro-F1 trên các tin này tăng 0,157 với BiLSTM và 0,104 với DistilBERT, còn tin sạch gần như không đổi. Mức tăng trên điểm tổng chưa đạt tiêu chí ở cả ba seed.
- **Kiến trúc BiLSTM:** trên test, chưa thành phần nào trong ba thành phần GloVe, attention và focal loss đạt tiêu chí ba seed. GloVe gần đạt nhất (hai trên ba seed).
- **Ngoài phân phối:** Macro-F1 của DistilBERT giảm từ 0,819 trên tweet xuống 0,626 trên tiêu đề báo 2026. Nhãn mềm từ mô hình ngôn ngữ lớn không cho kết quả tốt hơn nhãn cứng.

Hai lợi thế thấy trên validation, của GloVe và của FinBERT so với DistilBERT, không lặp lại trên test. Điều này cho thấy điểm validation cao chưa đủ để kết luận một mô hình tốt hơn.

**Từ khóa:** phân tích cảm xúc tài chính, rò rỉ dữ liệu, dữ liệu gần trùng, đánh giá ngoài phân phối, BiLSTM, DistilBERT, chưng cất tri thức.
