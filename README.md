# Phân tích cảm xúc tiêu đề tin tài chính có kiểm soát rò rỉ dữ liệu

> **Personal Repository Notice:** This is an independently maintained personal copy of the collaborative academic group project at [thienandinh29/financial-sentiment-dl](https://github.com/thienandinh29/financial-sentiment-dl) (Group 3, Deep Learning final project: End-to-end Financial Sentiment Analysis with data-leakage control, RNN/CNN, Transformer models, LLM Knowledge Distillation, Robustness Evaluation, and ONNX CPU Optimization). All original Git commit history, code, results, and contributor authorship are preserved. No open-source license has been assigned by the original group yet; keep private until grading and group permissions are finalized.

Đồ án cuối kỳ môn Học sâu. Phân loại tiêu đề tin tài chính tiếng Anh thành
bearish / neutral / bullish bằng PyTorch, tập trung vào **đo đúng**: chia tập theo
cụm tin gần trùng, kiểm định ngoài phân phối trên tin 2026 do nhóm gán nhãn, và kết
luận bằng khoảng tin cậy của chênh lệch.

- Proposal (5 trang): [docs/Proposal.pdf](docs/Proposal.pdf)
- Kế hoạch chi tiết: [docs/KeHoachChiTiet.pdf](docs/KeHoachChiTiet.pdf)
- Hạn nộp: 20/12/2026
- Làm việc hằng ngày: [SPEC.md](SPEC.md) (thiết kế), [PLAN.md](PLAN.md) (việc từng tuần),
  [MAP.md](MAP.md) (tìm gì ở đâu), [context/decisions.md](context/decisions.md) (quyết định đã chốt),
  [AGENTS.md](AGENTS.md) (quy tắc cho trợ lý AI)

## Câu hỏi nghiên cứu

| RQ | Câu hỏi | Thí nghiệm |
| --- | --- | --- |
| RQ1 | Bản tin gần trùng giữa train và test làm Macro-F1 cao giả tạo bao nhiêu; BiLSTM hay DistilBERT nhạy hơn? | E9, E10 |
| RQ2 | Attention, GloVe và focal loss đóng góp bao nhiêu cho BiLSTM? | E1–E4, E13 |
| RQ3 | Mô hình học trên tweet giảm bao nhiêu trên tiêu đề báo 2026; chưng cất từ LLM có giúp không? | E5–E8, E11, E12 |

## Cấu trúc

```
configs/     # mỗi thí nghiệm E0–E13 một file YAML
data/        # script tải dữ liệu; data/splits/ chứa file split + SHA-256
labeling/    # hướng dẫn gán nhãn, tính kappa
models/      # TextCNN, BiLSTM-Attention, Transformer, chưng cất
train/       # vòng huấn luyện chung (seed, early stopping, logging)
evaluate/    # metric, paired bootstrap, McNemar, robustness
inference/   # dự đoán một tiêu đề từ checkpoint (predict.py)
app/         # demo Gradio (app/demo.py)
scripts/     # EDA, công cụ dữ liệu
results/     # bảng kết quả, log, hình (không chứa checkpoint)
docs/        # proposal, kế hoạch
```

## Cài đặt

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; Linux/macOS: source .venv/bin/activate
pip install -r requirements.lock
```

`requirements.lock` ghim chính xác mọi phiên bản (Python 3.11) và được dùng cho mọi lần
chạy; `requirements.txt` chỉ ghi thư viện trực tiếp. Thêm thư viện: sửa `requirements.txt`,
cài lại vào venv sạch rồi tạo lại lock. `torch` trên PyPI là bản CPU trên Windows và bản
CUDA trên Linux (Colab/Kaggle). Huấn luyện chạy trên GPU T4 của Colab/Kaggle; xem phần tái
lập bên dưới khi đã có lệnh.

## Tái lập

Mỗi thí nghiệm chạy bằng một lệnh:

```bash
python data/download.py                                   # tải dữ liệu công khai (revision ghim ở data/sources.json)
python -m train.run --config configs/E2.yaml --seed 1     # RNN/CNN: E1–E4, E9, E10, E13
python -m unittest discover -s tests                      # kiểm tra nhanh toàn repo
python scripts/plot_curves.py results/E1 results/gpu/E2 --out results/figures
```

Mỗi lần chạy ghi lại commit Git, file cấu hình, seed, phiên bản thư viện, GPU và
thời gian vào `results/<E>/seed<k>/run.json`. Ba tập test (trong miền, 2026, PhraseBank) chỉ chạy **một lần** ở tuần 6.

Bảng nào do lệnh nào sinh ra:

| Kết quả | Lệnh / nơi tạo | File |
| --- | --- | --- |
| RNN/CNN E1–E4, E13 (CPU) | `python -m train.run --config configs/<E>.yaml --seed <k>` | `results/<E>/seed<k>/` |
| E2, E9, E10 trên GPU | notebook `notebooks/week5_rnn_e2_e9_e10_colab.ipynb` (Colab T4) | `results/gpu/` |
| Transformer E5–E7, E12 và nhãn mềm | notebook `notebooks/week3_*.ipynb`, `week4_*.ipynb` (Colab T4) | `results/E5…E12/`, `results/llm_soft_labels/` |
| Bootstrap, McNemar | `evaluate/stats.py` | `results/rq*_validation.md` |
| Đường cong huấn luyện | `scripts/plot_curves.py` | `results/figures/` |

Tiêu đề 2026 cần pipeline thu thập riêng (không thuộc repo), nên các bảng trên tập 2026 chỉ tái lập được từ ID và nhãn đã lưu.
Checkpoint không nằm trong repo; link tải ở `submission/LIEN_KET_VA_NGUON.md`.

## Demo

```bash
python -m app.demo --checkpoints checkpoints              # mở http://127.0.0.1:7860
python -m inference.predict "Apple beats earnings estimates" --model E2
```

Chạy trên CPU. Cần ít nhất một checkpoint đã tải (link ở `submission/LIEN_KET_VA_NGUON.md`), đặt tại
`checkpoints/<E>/seed1/best.pt` với `<E>` là E1, E2, E5 hoặc E8; demo so sánh cạnh nhau mọi mô hình có file và từ chối file
không khớp SHA-256 của mô hình đã chấm test. E5 và E8 cần mạng ở lần chạy đầu để tải tokenizer và file cấu hình (dưới 1 MB mỗi mô hình).

## Trạng thái (17/12/2026)

Đã có: E0–E13 trên validation, kết quả ba tập test (`results/test/test_results.md`), robustness (`results/robustness/`), ONNX FP32/INT8 từ commit sạch (`results/onnx/E5_seed1_benchmark.json`: FP32 đạt kiểm tra khớp, INT8 chưa đạt ngưỡng đồng thuận 0,98 nên khuyến nghị `onnx_fp32`), báo cáo (`report/`), demo Gradio (`app/demo.py`).

## Dữ liệu

| Dữ liệu | Vai trò | Giấy phép |
| --- | --- | --- |
| [Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) | Train / validation / test trong miền | MIT |
| Tiêu đề 2026 do nhóm gán nhãn | Test ngoài phân phối (RQ3) | Chỉ nhãn và URL, không kèm văn bản |
| [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) (AllAgree) | Test ngoài miền | CC BY-NC-SA 3.0 |
| [GloVe 6B 100d](https://nlp.stanford.edu/projects/glove/) | Embedding pretrained | PDDL |

Văn bản tiêu đề 2026 thuộc các nhà xuất bản và **không được commit** vào repo.

## Nhóm & Ghi nhận đóng góp (Contributors & Attribution)

Dự án gốc: [https://github.com/thienandinh29/financial-sentiment-dl](https://github.com/thienandinh29/financial-sentiment-dl) (đóng góp nhóm thống nhất: 33,33% mỗi thành viên; chi tiết tại [submission/THANH_VIEN.md](submission/THANH_VIEN.md)).

| Thành viên | GitHub | Vai trò | Đóng góp chính |
| --- | --- | --- | --- |
| Hồ Gia Bảo (3123580003) | `sbltsora11` | TV1: dữ liệu, chống rò rỉ, thống kê; RQ1 | Tải và EDA dữ liệu; cụm gần trùng và split cố định (SHA-256); E0; bootstrap, McNemar, mô phỏng mức chênh; E10 manifest; hướng dẫn gán nhãn, kappa, phân xử, khóa gold; công cụ chấm test; chương 3 |
| Đinh Vũ Thiên Ân (3123580002), nhóm trưởng | `ThienAnDinh29` | TV2: RNN/CNN, vòng huấn luyện chung; RQ2 | Tokenizer, GloVe; vòng huấn luyện chung (`train/`); E1–E4, E13; E9, E10 cho BiLSTM trên Colab T4; gán tay 300 tiêu đề test 2026 (188 nhãn vàng + 112 nhãn người thứ hai để tính kappa); script dự đoán test; demo Gradio so sánh bốn mô hình; chương 2 (RNN/CNN) |
| Nguyễn Quốc Kiệt (3123580019) | `kietet31` | TV3: Transformer, LLM; RQ3 | Colab smoke test; prompt P1–P3, E11; E5, E7, E12, E6 (chưng cất); nhãn mềm Qwen; E8, E9_E5, E10_E5; robustness trên validation cho E5–E8, E12 (3 seed) và so sánh ghép cặp E5–E2, E8–E5; kiểm chứng 15 checkpoint và tạo 45 tệp dự đoán giai đoạn A tập test (E5–E8, E12, E11); xuất ONNX và đo latency CPU từ commit sạch; lưu checkpoint Transformer; chương 2 (Transformer) |

Giấy phép mã nguồn: chưa gán giấy phép mã nguồn mở (bảo lưu quyền tác giả của ba thành viên nhóm gốc).

## Quy tắc làm việc

- Mỗi thay đổi qua một nhánh và pull request, có ít nhất một người khác xem.
- Không dùng tập test để chọn epoch, siêu tham số hay biến thể.
- Không commit dữ liệu thô, checkpoint hay file `.env`.

## Ghi nhận hỗ trợ AI

Nhóm sử dụng trợ lý AI (Claude, qua Claude Code) để viết và sửa mã, viết test, soạn tài liệu
kế hoạch và bản nháp báo cáo; thành viên xem lại, chạy và chịu trách nhiệm. Nhãn vàng của tập test
2026 do thành viên gán tay, không dùng AI. Nhãn do LLM (Qwen2.5-7B) tạo chỉ dùng để huấn luyện,
không dùng để đánh giá. Chi tiết: [report/phu_luc.md](report/phu_luc.md) và
[submission/LIEN_KET_VA_NGUON.md](submission/LIEN_KET_VA_NGUON.md).
