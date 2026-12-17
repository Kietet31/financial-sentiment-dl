# Phụ lục

## A. Công cụ AI đã sử dụng

Theo yêu cầu của học phần, nhóm ghi rõ các công cụ AI đã dùng và phạm vi của từng công cụ.

| Công cụ | Dùng để | Không dùng để |
| --- | --- | --- |
| Claude (Anthropic), qua Claude Code | Viết và sửa mã Python, viết test, soạn tài liệu kế hoạch (`SPEC.md`, `PLAN.md`, `docs/`), soạn bản nháp báo cáo và slide, kiểm tra định dạng file nhãn (không kiểm nội dung nhãn). Mã và văn bản do thành viên xem lại, chạy và chịu trách nhiệm | Gán nhãn hay gợi ý nhãn cho tập test 2026; quyết định chốt cấu hình, ngưỡng, hay kết luận số liệu |
| Qwen2.5-7B-Instruct (4-bit), mô hình ngôn ngữ lớn | Tạo nhãn mềm và nhãn cứng cho 1.409 tiêu đề 2026 không nhãn (**chỉ để huấn luyện** E6 và E12); chạy zero-shot E11 làm mốc tham chiếu | Nhãn vàng của tập test 2026 |

**Nhãn vàng của 300 tiêu đề test 2026 do thành viên gán tay, không dùng AI**, và 34 ID bất đồng được ba thành viên phân xử
mù (xem chương 3 và `context/decisions.md`, quyết định ngày 02/12 và 04/12). Một số nhãn gán thử do LLM tạo được phát hiện
ngày 23/11; chúng được lưu tách riêng ở `labeling/llm_annotations/` để minh bạch và không phải nhãn vàng.

Các quyết định thiết kế, siêu tham số và kết luận do nhóm quyết định; trợ lý AI chỉ triển khai và tóm tắt. Lịch sử chỉnh sửa
(commit, pull request, `context/decisions.md`) ghi lại quá trình này.

## B. Nguồn dữ liệu và mô hình tiền huấn luyện

| Thành phần | Nguồn | Dùng cho |
| --- | --- | --- |
| Twitter Financial News Sentiment | `zeroshot/twitter-financial-news-sentiment` (Hugging Face), MIT theo thẻ dữ liệu | train, validation, test trong miền |
| Financial PhraseBank AllAgree | Malo và cộng sự (2014); `takala/financial_phrasebank`, CC BY-NC-SA 3.0 | test ngoài miền (T3) |
| GloVe 6B 100d | Pennington và cộng sự (2014), Stanford NLP, PDDL | embedding của E1–E4, E13 |
| `distilbert/distilbert-base-uncased` | Sanh và cộng sự (2019) | E5, E6, E7, E12 |
| `ProsusAI/finbert` (FinBERT) | Araci (2019) | E8 |
| `Qwen/Qwen2.5-7B-Instruct` | Qwen Team (2024) | E11, nhãn mềm/cứng |
| `all-MiniLM-L6-v2` | sentence-transformers | tạo cụm gần trùng |
| Tiêu đề 2026 | Nhà xuất bản gốc (RSS), GDELT | Văn bản **không** được phân phối lại; repo chỉ lưu ID và nhãn |

Giấy phép chi tiết và cách ghi nguồn: `data/README.md`. Danh sách tải về, checkpoint: `submission/LIEN_KET_VA_NGUON.md`.

## C. Tái lập

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.lock
python data/download.py            # tải dữ liệu công khai theo revision ghim
python -m unittest discover -s tests  # hơn 200 test nhỏ
python -m train.run --config configs/E2.yaml --seed 1
python scripts/plot_curves.py results/E1 results/gpu/E2 --out results/figures
```

Nhật ký huấn luyện (67 lần chạy, 493 dòng theo epoch) dựng lại bằng `python scripts/build_training_log_xlsx.py` →
`results/training_log.xlsx` (mở một lần bằng Excel để công thức được tính).

Huấn luyện GPU chạy trên Colab/Kaggle T4 (xem `notebooks/`). Tiêu đề 2026 cần pipeline thu thập riêng nên không tái lập
được từ repo; các bảng trên FNS tái lập được. Mỗi thí nghiệm ghi `results/<E>/seed<k>/run.json` (commit, config, seed, thư viện, GPU).

## D. Bảng thành viên và đóng góp

Nhóm trưởng: Đinh Vũ Thiên Ân. Cùng nội dung với `submission/THANH_VIEN.md`.

| Họ tên | MSSV | Vai trò | Công việc đã thực hiện | Đóng góp |
| --- | --- | --- | --- | ---: |
| Hồ Gia Bảo | 3123580003 | TV1: dữ liệu, chống rò rỉ, thống kê; RQ1 | Tải và EDA dữ liệu; cụm gần trùng và split cố định (SHA-256); E0; bootstrap, McNemar, mô phỏng mức chênh; E10 manifest; hướng dẫn gán nhãn, kappa, phân xử, khóa gold; công cụ chấm test; chương 3 | 33,33% |
| Đinh Vũ Thiên Ân (nhóm trưởng) | 3123580002 | TV2: RNN/CNN, vòng huấn luyện chung; RQ2 | Tokenizer, GloVe; vòng huấn luyện chung (`train/`); E1–E4, E13; E9, E10 cho BiLSTM trên Colab T4; gán tay 300 tiêu đề test 2026 (188 nhãn vàng + 112 nhãn người thứ hai để tính kappa); script dự đoán test; demo Gradio so sánh bốn mô hình; chương 2 (RNN/CNN) | 33,33% |
| Nguyễn Quốc Kiệt | 3123580019 | TV3: Transformer, LLM; RQ3 | Colab smoke test; prompt P1–P3, E11; E5, E7, E12, E6 (chưng cất); nhãn mềm Qwen; E8, E9_E5, E10_E5; robustness trên validation cho E5–E8, E12 (3 seed) và so sánh ghép cặp E5–E2, E8–E5; kiểm chứng 15 checkpoint và tạo 45 tệp dự đoán giai đoạn A tập test (E5–E8, E12, E11); xuất ONNX và đo latency CPU từ commit sạch; lưu checkpoint Transformer; chương 2 (Transformer) | 33,33% |
| **Tổng** |  |  |  | **100%** |

Tỷ lệ đóng góp do cả nhóm thống nhất: mỗi người 33,33% (làm tròn, tổng 100%). GitHub: sbltsora11 (TV1), ThienAnDinh29 (TV2), kietet31 (TV3).
