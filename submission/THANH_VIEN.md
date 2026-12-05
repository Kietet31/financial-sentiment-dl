# Bảng thông tin thành viên

**Nhóm:** `[số nhóm]` · **Đề tài:** Phân tích cảm xúc tiêu đề tin tài chính có kiểm soát rò rỉ dữ liệu
· **Repo:** `thienandinh29/financial-sentiment-dl` (private; giảng viên đã được thêm: `[ ]`)

| Họ tên | MSSV | GitHub | Vai trò | Công việc đã thực hiện | Đóng góp (%) |
| --- | --- | --- | --- | --- | --- |
| `[Họ tên 1]` (nhóm trưởng) | `[MSSV]` | `[username]` | TV1: dữ liệu, chống rò rỉ, thống kê; RQ1 | Tải và EDA dữ liệu; cụm gần trùng và split cố định (SHA-256); E0; bootstrap, McNemar, mô phỏng mức chênh; E10 manifest; hướng dẫn gán nhãn, kappa, phân xử, khóa gold; công cụ chấm test; chương 3 | `[ ]` |
| `[Họ tên 2]` | `[MSSV]` | `[username]` | TV2: RNN/CNN, vòng huấn luyện chung; RQ2 | Tokenizer, GloVe; vòng huấn luyện chung (`train/`); E1–E4, E13; E9, E10 cho BiLSTM trên Colab T4; gán tay 300 nhãn gold; script dự đoán test; chương 2 (RNN/CNN) | `[ ]` |
| `[Họ tên 3]` | `[MSSV]` | `[username]` | TV3: Transformer, LLM, demo; RQ3 | Colab smoke test; prompt P1–P3, E11; E5, E7, E12, E6 (chưng cất); nhãn mềm Qwen; E8, ONNX, demo (nếu xong); chương 2 (Transformer) | `[ ]` |
| **Tổng** | | | | | **100%** |

Ghi chú cách điền:

- Cột "Công việc" kiểm lại với `git log --author` và các PR trước khi nộp; mỗi dòng chỉ ghi việc có bằng chứng trong repo.
- Tỷ lệ % do **cả nhóm thỏa thuận**; tổng phải bằng 100%. Số commit không phải căn cứ chính (commit nhỏ hay lớn khác nhau).
- Việc gán nhãn tay 300 tiêu đề gold: ghi đúng người đã gán theo `labeling/gold/` và quyết định 02/12 trong
  `context/decisions.md`; nhãn do LLM tạo không tính là gán tay.
