# Bảng thông tin thành viên

**Nhóm:** 3 · **Đề tài:** Phân tích cảm xúc tiêu đề tin tài chính có kiểm soát rò rỉ dữ liệu
· **Repo:** `thienandinh29/financial-sentiment-dl` (private; giảng viên đã được thêm: `[ ]`)

| Họ tên | MSSV | GitHub | Vai trò | Công việc đã thực hiện | Đóng góp (%) |
| --- | --- | --- | --- | --- | --- |
| Hồ Gia Bảo | 3123580003 | sbltsora11 | TV1: dữ liệu, chống rò rỉ, thống kê; RQ1 | Tải và EDA dữ liệu; cụm gần trùng và split cố định (SHA-256); E0; bootstrap, McNemar, mô phỏng mức chênh; E10 manifest; hướng dẫn gán nhãn, kappa, phân xử, khóa gold; công cụ chấm test; chương 3 | 33,33% |
| Đinh Vũ Thiên Ân (nhóm trưởng) | 3123580002 | ThienAnDinh29 | TV2: RNN/CNN, vòng huấn luyện chung; RQ2 | Tokenizer, GloVe; vòng huấn luyện chung (`train/`); E1–E4, E13; E9, E10 cho BiLSTM trên Colab T4; gán tay 300 tiêu đề test 2026 (188 nhãn vàng + 112 nhãn người thứ hai để tính kappa); script dự đoán test; demo Gradio so sánh bốn mô hình; chương 2 (RNN/CNN) | 33,33% |
| Nguyễn Quốc Kiệt | 3123580019 | kietet31 | TV3: Transformer, LLM; RQ3 | Colab smoke test; prompt P1–P3, E11; E5, E7, E12, E6 (chưng cất); nhãn mềm Qwen; E8, E9_E5, E10_E5; robustness trên validation cho E5–E8, E12 (3 seed) và so sánh ghép cặp E5–E2, E8–E5; kiểm chứng 15 checkpoint và tạo 45 tệp dự đoán giai đoạn A tập test (E5–E8, E12, E11); xuất ONNX và đo latency CPU từ commit sạch; lưu checkpoint Transformer; chương 2 (Transformer) | 33,33% |
| **Tổng** | | | | | **100%** |

Ghi chú:

- Tỷ lệ đóng góp do cả nhóm thống nhất: mỗi người 33,33% (làm tròn, tổng 100%).
- Nhóm trưởng: Đinh Vũ Thiên Ân (tên và MSSV dùng cho tên file nộp).
- Tên GitHub lấy từ tác giả các pull request trong repo; bằng chứng công việc: lịch sử commit và PR, `PLAN.md`, `context/decisions.md`.
- Nhãn vàng test 2026 là nhãn gán tay, không dùng AI (`labeling/gold/`, quyết định 02/12 và 04/12 trong `context/decisions.md`);
  nhãn do LLM tạo không tính là gán tay.
