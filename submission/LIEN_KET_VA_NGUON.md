# Liên kết tải về, nguồn và công cụ AI

Mỗi link checkpoint đã được kiểm ngày 18/12/2026: mở được khi chưa đăng nhập Google và thấy đủ 15 file `best.pt`.

## 1. Link tài nguyên lớn

| Tài nguyên | Nội dung | Link | Quyền truy cập | Ai | Đã kiểm |
| --- | --- | --- | --- | --- | --- |
| Checkpoint RNN/CNN | `checkpoints/{E1,E2,E3,E4,E13}/seed{1,2,3}/best.pt` (15 file), khớp SHA-256 với `results/test/tv2_predictions_run.json`; kèm `SHA256SUMS.txt` | [Google Drive](https://drive.google.com/drive/folders/1xRYp_1yiiwHU-roKiH1QvpRzfWrQu4pc?usp=sharing) | Ai có link xem được | TV2 | ✔ 18/12 |
| Checkpoint Transformer | E5, E6, E7, E8, E12 (3 seed mỗi mô hình, 15 file `best.pt`), bản chạy sạch commit `c99ba93`; đã lưu trong thư mục `fsdl_checkpoints` trên Google Drive của TV3 (E5/E6/E7/E12: 255,45 MiB mỗi file; E8: 417,72 MiB mỗi file) | [Google Drive](https://drive.google.com/drive/folders/1HDvTYgG9J-3Z_j-6KmBRI0hGN0YtJdum) | Ai có link xem được | TV3 | ✔ 18/12 |
| Dự đoán test (lần chấm duy nhất) | `results/test/<E>/seed<k>/preds_T{1,2,3}.jsonl`: 72/75 tệp (ID + xác suất, không văn bản), khớp SHA-256 trong `results/test/RUN_ONCE.json`; 3 tệp E0 (TF-IDF) do TV1 giữ, chưa đưa vào repo, SHA-256 có trong `RUN_ONCE.json` | trong repo | — | TV1 | ✔ 72/75 |
| Nhãn mềm LLM | `results/llm_soft_labels/p2_soft_labels.jsonl` đã có trong repo (số, không văn bản) | trong repo | — | — | ✔ |
| Dữ liệu công khai | Tải lại bằng `python data/download.py` (revision ghim ở `data/sources.json`) | trong repo | — | TV1 | `[ ]` |
| Demo | Chạy cục bộ bằng `python -m app.demo` (xem README); không nộp video | trong repo | — | TV2 | ✔ |

Dữ liệu **không nộp**: văn bản tiêu đề 2026 (thuộc nhà xuất bản). Repo chỉ có ID và nhãn (`labeling/gold_final.csv`,
SHA-256 `637c9827…`). Muốn tái lập bước xuất tiêu đề phải có pipeline thu thập riêng (Paper 1) — không thuộc bài này.

## 2. Nguồn dữ liệu và mô hình pretrained

| Thành phần | Nguồn | Giấy phép (theo `data/README.md`, xác minh 01/11) | Dùng cho |
| --- | --- | --- | --- |
| Twitter Financial News Sentiment | `zeroshot/twitter-financial-news-sentiment` (HF) | MIT (thẻ HF) | train/val/test trong miền |
| Financial PhraseBank AllAgree | `takala/financial_phrasebank` (HF) | CC BY-NC-SA 3.0 | test ngoài miền (T3) |
| GloVe 6B 100d | Stanford NLP | PDDL | embedding E1–E4, E13 |
| DistilBERT | `distilbert/distilbert-base-uncased` | Apache-2.0 | E5–E7, E12 |
| FinBERT | `ProsusAI/finbert` | CC BY-NC-SA 4.0 | E8 |
| `all-MiniLM-L6-v2` | `sentence-transformers/all-MiniLM-L6-v2` | Apache-2.0 | cụm gần trùng |
| Qwen2.5-7B-Instruct (4-bit nf4) | `Qwen/Qwen2.5-7B-Instruct` | Apache-2.0 | E11, nhãn mềm P2 cho E6/E12 |

Giấy phép mô hình lấy từ thẻ model trên Hugging Face (kiểm 18/12/2026).

## 3. Công cụ AI đã dùng (yêu cầu mục 5)

| Công cụ | Dùng để | Không dùng để |
| --- | --- | --- |
| Claude (Claude Code) | Viết và sửa mã, test, tài liệu kế hoạch, bản nháp báo cáo; thành viên xem lại và chạy | Gán nhãn test; kết luận số liệu thay nhóm |
| Qwen2.5-7B (LLM) | Nhãn mềm/cứng cho kho 2026 không nhãn (**chỉ để huấn luyện**), E11 zero-shot | Nhãn gold của tập test 2026 |
| Nhãn LLM của TV1, TV3 (trial 30, đợt 1) | Lưu ở `labeling/llm_annotations/` để minh bạch | Không phải gold, không dùng đánh giá (quyết định 23/11) |

Nhãn gold 300 tiêu đề do thành viên **gán tay, không dùng AI** (xem `labeling/gold/`, `labeling/gold_final.csv`).

## 4. Mã nguồn tham khảo

| Mã/ý tưởng | Nguồn | Phần đã tự làm |
| --- | --- | --- |
| TextCNN | Kim (2014) | `models/textcnn.py` tự cài trên PyTorch |
| BiLSTM + attention | Hochreiter và Schmidhuber (1997); Graves và Schmidhuber (2005); attention theo Bahdanau và cộng sự (2015), Yang và cộng sự (2016) | `models/bilstm_attention.py` |
| Chưng cất nhãn mềm | Hinton và cộng sự (2015) | `models/transformer.py` (`distillation_kl_loss`) |
