# Chương 1. Mở đầu

> **Bản cuối kỳ (cập nhật 15/12/2026).** Kết quả ba tập test ở mục 4.8; kết luận ở chương 5. Các số ở mục 4.2–4.7 là kết quả
> trên **validation**.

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

## 1.3 Công trình liên quan

**Phân tích cảm xúc tài chính.** Ngôn ngữ tài chính có nghĩa riêng: Loughran và McDonald (2011) cho thấy gần ba phần tư số từ mà từ điển Harvard xếp là tiêu cực thường không mang nghĩa tiêu cực trong báo cáo 10-K. Malo và cộng sự (2014) công bố Financial PhraseBank, tập câu tin tài chính có nhãn cảm xúc mà đồ án dùng làm tập test T3. Araci (2019) đưa BERT vào lĩnh vực này với FinBERT và báo cáo kết quả tốt nhất tại thời điểm đó trên PhraseBank. Đồ án dùng lại các hướng này nhưng không nhằm đạt điểm cao hơn.

**Rò rỉ và dữ liệu trùng lặp.** Kapoor và Narayanan (2023) tổng hợp các khảo sát trước và thấy rò rỉ dữ liệu ảnh hưởng đến ít nhất 294 bài báo trong 17 lĩnh vực. Trong xử lý ngôn ngữ tự nhiên, Elangovan và cộng sự (2021) chỉ ra rằng khi tập huấn luyện và tập test trùng lặp, mô hình ghi nhớ có thể trông tốt hơn khả năng thật. Lee và cộng sự (2022) tìm thấy phần trùng với tập huấn luyện ở hơn 4% tập validation của các bộ dữ liệu chuẩn. Đồ án đi tiếp bằng cách chủ động tạo rò rỉ ở các mức 5%, 10% và 20%, rồi đo riêng tin bị lộ và tin sạch.

**Đánh giá ngoài phân phối.** Hendrycks và cộng sự (2020) thấy Transformer tiền huấn luyện giảm điểm ít hơn nhiều so với LSTM và CNN khi phân phối dữ liệu thay đổi. Đồ án kiểm tra tình huống gần với ứng dụng: học trên tweet, đánh giá trên tiêu đề báo năm 2026. Ở đây DistilBERT đạt điểm cao hơn BiLSTM trên cả hai tập, nhưng mức giảm của hai mô hình gần bằng nhau (mục 4.8). So sánh mức giảm giữa hai mô hình không nằm trong các phép so sánh định trước, nên chỉ là nhận xét mô tả.

**So sánh mô hình đáng tin cậy.** Reimers và Gurevych (2017) cho thấy chỉ riêng seed ngẫu nhiên cũng có thể làm thay đổi thứ hạng của các hệ thống, và đề nghị báo cáo phân phối điểm qua nhiều lần chạy. Dror và cộng sự (2018) khảo sát các bài báo ACL và TACL năm 2017 và thấy kiểm định thống kê thường bị bỏ qua hoặc dùng sai. Vì vậy đồ án chạy ba seed, chốt trước các phép so sánh và báo cáo CI 95% cho từng seed.

**Khoảng trống mà đồ án hướng tới.** Các công trình trên thường xét riêng từng vấn đề. Đồ án đặt rò rỉ có kiểm soát, đánh giá ngoài phân phối và so sánh định trước vào cùng một quy trình cho bài toán cảm xúc tài chính. Phần khảo sát này ngắn và không nhằm bao quát toàn bộ lĩnh vực.

## 1.4 Câu hỏi nghiên cứu

| RQ | Câu hỏi | Giả thuyết | Bác bỏ khi | Thí nghiệm |
| --- | --- | --- | --- | --- |
| RQ1 | Rò rỉ dữ liệu làm Macro-F1 cao giả tạo bao nhiêu; BiLSTM hay DistilBERT nhạy hơn? | Macro-F1 tăng đơn điệu theo tỷ lệ ID validation bị lộ vào train | Đường phẳng, hoặc CI của chênh 0% → 20% chứa 0 | E9, E10 |
| RQ2 | Attention, GloVe, focal loss đóng góp bao nhiêu cho BiLSTM? | Bỏ attention hoặc GloVe làm giảm Macro-F1; focal loss tăng F1 lớp thiểu số | CI của chênh so với E2 chứa 0 | E1–E4, E13 |
| RQ3 | Mô hình học trên tweet giảm bao nhiêu trên tiêu đề báo 2026; chưng cất nhãn mềm từ LLM có giúp hơn nhãn cứng không? | Giảm trên 2026; E6 (nhãn mềm) hơn E12 (nhãn cứng) | CI suy giảm chứa 0, hoặc E6 không hơn E12 | E5–E8, E11, E12 |

RQ3 đo độ lệch **kết hợp** giữa nguồn/văn phong và thời gian; báo cáo không kết luận riêng về thời gian.

## 1.5 Đóng góp

- Một quy trình chia dữ liệu theo cụm gần trùng, có kiểm tra tay 100 cặp, lưu ID và SHA-256 để mọi thí nghiệm dùng cùng một split.
- Bộ nhãn vàng 300 tiêu đề báo 2026, gán tay (không dùng AI), có phân xử và khóa bằng SHA-256 trước khi chạy test.
- Ma trận thí nghiệm E0–E13, mỗi thí nghiệm chỉ đổi một yếu tố so với mốc, 3 seed, ghi commit/seed/thư viện/GPU vào `results/`.
- Thí nghiệm rò rỉ có kiểm soát (E10): cố ý đưa 5/10/20% ID validation vào train và đo mức tăng điểm, tách riêng nhóm bị lộ và nhóm sạch.
- Chưng cất nhãn mềm từ LLM (E6) so với nhãn cứng (E12) cho DistilBERT.

## 1.6 Kiến trúc dự án

Dự án có hai lớp kiến trúc: **quy trình nghiên cứu** (làm gì trước, làm gì sau) và **kiến trúc mã nguồn** (phần nào phụ trách việc gì).

![Quy trình nghiên cứu](figures/pipeline.png)

*Hình 1.1. Quy trình nghiên cứu. Ô màu cam là các điểm khóa: split, cấu hình và các phép so sánh được chốt trước khi chấm test. Qwen zero-shot (E11) không huấn luyện nên không vẽ riêng; nó được chấm trên cùng ba tập test.*

Quy trình đi theo một chiều. Tập test chỉ được dùng sau khi mọi lựa chọn đã chốt trên validation, và không có mũi tên nào quay từ kết quả test về bước huấn luyện. Nhánh RQ1 tách riêng vì rò rỉ chỉ được tạo và đo trên validation.

![Kiến trúc mã nguồn](figures/code.png)

*Hình 1.2. Kiến trúc mã nguồn. Mũi tên chỉ hướng dữ liệu đi giữa các thư mục.*

| Thành phần | Nhiệm vụ | File chính |
| --- | --- | --- |
| `data/` | Tải dữ liệu công khai theo phiên bản cố định; lưu split dưới dạng ID | `download.py`, `splits/` |
| `configs/` | Mỗi thí nghiệm một file; file mới chỉ đổi một yếu tố so với mốc | `E0.yaml` … `E13.yaml` |
| `models/` | Tách từ, embedding và các mô hình | `textcnn.py`, `bilstm_attention.py`, `transformer.py`, `llm_soft_labels.py` |
| `train/` | Kiểm SHA-256, nạp dữ liệu, huấn luyện, early stopping, ghi nhật ký | `data.py`, `loop.py`, `run.py`, `runlog.py` |
| `evaluate/` | Macro-F1, bootstrap, McNemar, robustness, chấm test | `metrics.py`, `stats.py`, `robustness.py`, `run_test.py` |
| `results/` | Cấu hình, commit, seed, đường cong và dự đoán của từng lần chạy | `<E>/seed<k>/run.json` |
| `inference/`, `app/` | Dự đoán một tiêu đề; demo so sánh các mô hình | `predict.py`, `demo.py` |

Transformer có vòng huấn luyện riêng trong `models/transformer.py`, nhưng dùng chung phần nạp dữ liệu, hàm mất mát, nhật ký và độ đo với RNN/CNN.

Ba nguyên tắc giữ cho các so sánh công bằng:

1. **Một nguồn dữ liệu duy nhất.** Mọi mô hình đọc cùng một split và chương trình dừng nếu SHA-256 không khớp.
2. **Một thay đổi mỗi thí nghiệm.** Khác biệt giữa hai mô hình nằm trong file cấu hình, không nằm rải rác trong mã.
3. **Truy vết được.** Mỗi kết quả gắn với commit, seed, phiên bản thư viện và mã SHA-256 của checkpoint đã dùng.

Kiến trúc chi tiết của từng mô hình ở chương 2 (Hình 2.1 đến 2.4).

## 1.7 Phạm vi báo cáo

Báo cáo này trình bày những gì đã hoàn tất đến 16/12/2026 và nói rõ phần chưa làm hoặc đã cắt:

| Đã có | Chưa có | Đã cắt (14/12) |
| --- | --- | --- |
| Split, nhãn vàng 300 ID đã khóa, E0–E13 trên validation (Transformer chạy sạch trên Tesla T4) | | FastAPI + Docker |
| E9, E10 cho BiLSTM và DistilBERT; robustness cho E1–E8, E12, E13; ONNX đo lại từ commit sạch (FP32 đạt, INT8 chưa đạt kiểm tra khớp) | | Trực quan attention |
| Bootstrap, McNemar, mô phỏng mức chênh phát hiện được; nhật ký huấn luyện 67 lần chạy | | Phân tích lỗi theo nhóm |
| Mã huấn luyện, đánh giá, dự đoán test; kết quả ba tập test (75 kết quả, 48 phép so sánh theo seed); demo Gradio | | |

Thứ tự cắt khi thiếu thời gian đã ghi trong `SPEC.md`: E13 → E12 → FastAPI/Docker. E13 và E12 đã chạy xong; ngày 14/12 nhóm cắt
FastAPI/Docker, trực quan attention và phân tích lỗi theo nhóm (`context/decisions.md`). Luôn giữ E0–E4, E9, E10 và test 2026.

## 1.8 Bố cục

Chương 2 trình bày các mô hình: RNN/CNN và attention (mục 2.1–2.7), Transformer và chưng cất (mục 2.8–2.11). Chương 3 trình bày dữ liệu, chia tập và nhãn.
Chương 4 trình bày thiết lập, kết quả trên validation, các ablation, độ bền trước nhiễu và kết quả test. Chương 5 nêu kết luận, hạn chế và việc còn lại.
Phụ lục ghi công cụ AI, nguồn dữ liệu, mô hình tiền huấn luyện và cách tái lập.
