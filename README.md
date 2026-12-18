# Phân tích cảm xúc tiêu đề tin tài chính có kiểm soát rò rỉ dữ liệu

> **Personal Repository Notice:** Đây là bản sao cá nhân (được duy trì độc lập) từ đồ án nhóm 3 môn Học sâu tại [thienandinh29/financial-sentiment-dl](https://github.com/thienandinh29/financial-sentiment-dl). Toàn bộ lịch sử commit, mã nguồn, kết quả thực nghiệm và quyền tác giả của ba thành viên gốc được giữ nguyên. Repo gốc chưa gán giấy phép mã nguồn mở; giữ chế độ **private** cho đến khi hoàn tất chấm điểm và thống nhất giấy phép với cả nhóm.

Hệ thống phân loại cảm xúc tiêu đề tin tài chính tiếng Anh theo ba lớp **`bearish` / `neutral` / `bullish`** bằng PyTorch, tập trung vào **đo lường trung thực**:

- Chia tập train/validation/test theo cụm gần trùng (Jaccard shingle + cosine `all-MiniLM-L6-v2`) và khóa split bằng SHA-256.
- Định lượng tác động của rò rỉ dữ liệu (`E9`, `E10`) trên validation cho cả BiLSTM-Attention và DistilBERT.
- So sánh có kiểm soát các mô hình CNN/RNN (`TextCNN`, `BiLSTM-Attention`, `focal loss`) và Transformer (`DistilBERT`, `FinBERT`, chưng cất tri thức nhãn mềm/cứng từ `Qwen2.5-7B-Instruct` 4-bit).
- Đánh giá ngoài phân phối trên hai tập test độc lập (tiêu đề báo chí 2026 do nhóm gán tay và Financial PhraseBank AllAgree), kiểm tra độ bền trước nhiễu văn bản, xuất ONNX FP32/INT8 trên CPU và demo tương tác với Gradio.

Tài liệu thiết kế & kế hoạch: [docs/Proposal.pdf](docs/Proposal.pdf) · [docs/KeHoachChiTiet.pdf](docs/KeHoachChiTiet.pdf) · [SPEC.md](SPEC.md) · [PLAN.md](PLAN.md) · [MAP.md](MAP.md) · [context/decisions.md](context/decisions.md)

---

## Câu hỏi nghiên cứu

| RQ | Câu hỏi | Thí nghiệm | Kết luận chính |
| --- | --- | --- | --- |
| **RQ1 — Rò rỉ** | Bản tin gần trùng giữa train và test làm Macro-F1 cao giả tạo bao nhiêu; BiLSTM hay DistilBERT nhạy hơn? | `E9`, `E10` | **Xác nhận một phần** (validation): điểm tăng mạnh ở chính các tin bị lộ (`BiLSTM +0,157`, `DistilBERT +0,104` ở mức 20%, 3/3 seed), nhóm sạch gần như không đổi; BiLSTM nhạy hơn |
| **RQ2 — Kiến trúc** | Attention, GloVe và focal loss đóng góp bao nhiêu cho BiLSTM? | `E1`–`E4`, `E13` | **Chưa đạt tiêu chí 3/3 seed trên test T1**: bỏ GloVe giảm `−0,038` (2/3 seed loại 0; trên validation đạt 3/3); attention (`0/3`) và focal loss (`1/3`) không tạo khác biệt đáng tin |
| **RQ3 — Ngoài phân phối** | Mô hình học trên tweet giảm bao nhiêu trên tiêu đề báo 2026; chưng cất từ LLM có giúp không? | `E5`–`E8`, `E11`, `E12` | **Suy giảm được xác nhận** (`E2 −0,183`, `E5 −0,194` từ T1 → T2, 3/3 seed). **Nhãn mềm hơn nhãn cứng bị bác bỏ** (`E6 − E12` đổi dấu theo seed trên T2) |

---

## Kết quả chính (Test & ONNX)

Kết quả Macro-F1 trên ba tập test khóa sẵn (`T1` Twitter FNS `1.791`, `T2` Tiêu đề 2026 `300`, `T3` PhraseBank AllAgree `2.264`; trung bình ± độ lệch chuẩn mẫu 3 seed, trừ `E0` và `E11` chạy 1 lần; nguồn [results/test/test_results.md](results/test/test_results.md)):

| Thí nghiệm | Mô tả | T1 FNS (`1.791`) | T2 2026 (`300`) | T3 PhraseBank (`2.264`) |
| --- | --- | :---: | :---: | :---: |
| `E0` | TF-IDF + Logistic Regression | `0,7065` | `0,5713` | `0,6757` |
| `E1` | TextCNN (GloVe 100d) | `0,7464 ± 0,0079` | `0,5518 ± 0,0202` | `0,6647 ± 0,0106` |
| `E2` | BiLSTM-Attention (mốc RQ2) | `0,7444 ± 0,0044` | `0,5614 ± 0,0311` | `0,6984 ± 0,0303` |
| `E3` | BiLSTM max-pooling (bỏ attention) | `0,7459 ± 0,0106` | — | — |
| `E4` | BiLSTM embedding ngẫu nhiên (bỏ GloVe) | `0,7060 ± 0,0184` | — | — |
| `E13` | BiLSTM focal loss ($\gamma = 2$) | `0,7530 ± 0,0145` | — | — |
| `E5` | DistilBERT fine-tune toàn bộ (mốc RQ3) | `0,8194 ± 0,0049` | `0,6256 ± 0,0083` | `0,8355 ± 0,0069` |
| `E7` | DistilBERT đóng băng encoder | `0,5903 ± 0,0040` | `0,5287 ± 0,0164` | `0,6429 ± 0,0167` |
| `E8` | FinBERT (`ProsusAI/finbert`) | `0,8155 ± 0,0009` | `0,6225 ± 0,0052` | — *(đã học PhraseBank)* |
| `E11` | Qwen2.5-7B-Instruct 4-bit zero-shot (`P2`) | `0,7753` | `0,6021` | `0,8942` |
| `E12` | `E5` + `1.409` nhãn cứng `P2` | `0,8191 ± 0,0044` | `0,6229 ± 0,0330` | `0,8416 ± 0,0088` |
| `E6` | `E5` + `1.409` nhãn mềm `P2` ($T=2,\ \alpha=0,7$) | `0,8181 ± 0,0042` | `0,6225 ± 0,0207` | `0,8470 ± 0,0031` |

- **Độ bền trước nhiễu (validation, [results/robustness/](results/robustness/)):** lỗi chính tả (`typo`) làm mọi mô hình huấn luyện đầy đủ giảm `0,03–0,04` Macro-F1 (3/3 seed); đổi mã cổ phiếu và đổi chữ hoa/thường gần như không ảnh hưởng; cả 3 so sánh định trước (`E5 − E2` trên `typo`, `ticker`; `E8 − E5` trên `typo`) đều có CI chứa 0.
- **Xuất ONNX & latency CPU (`E5` seed 1, commit sạch, `Intel(R) Core(TM) i3-7020U @ 2.30GHz`, `num_threads=1`, [results/onnx/E5_seed1_benchmark.json](results/onnx/E5_seed1_benchmark.json)):** `onnx_fp32` (`255,48 MiB`) đạt kiểm tra khớp hoàn toàn (`val_macro_f1 = 0,7968`, `argmax_agreement = 1,0`) với median `86,94 ms` so với PyTorch `157,58 ms` (~1,81× nhanh hơn); `onnx_int8` (`64,11 MiB`) nhanh hơn (`71,39 ms`) nhưng `argmax_agreement = 0,94919 < 0,98` nên không đạt ngưỡng — giữ **`onnx_fp32`** làm định dạng triển khai khuyến nghị.

---

## Cấu trúc thư mục

```text
app/          # Demo Gradio so sánh 4 mô hình E1, E2, E5, E8 (app/demo.py)
configs/      # File cấu hình YAML cho từng thí nghiệm E0–E13
context/      # Nhật ký các quyết định kỹ thuật đã chốt (decisions.md)
data/         # Script tải dữ liệu công khai và split ID khóa SHA-256 (data/splits/)
docs/         # Proposal, kế hoạch chi tiết và hướng dẫn từng tuần
evaluate/     # Metric, paired bootstrap, exact McNemar, kiểm tra robustness, script chấm test
inference/    # Dự đoán một tiêu đề trên CPU kèm kiểm tra SHA-256 checkpoint (predict.py)
labeling/     # Hướng dẫn gán nhãn 2026, nhãn vàng khóa SHA-256, phân xử và kappa
models/       # TextCNN, BiLSTM-Attention, Transformer (E5–E8, E12), sinh nhãn mềm LLM (Qwen2.5-7B)
notebooks/    # Các notebook chạy GPU Colab T4 theo từng tuần
plan/         # Checklist chi tiết theo tuần của TV1
report/       # Báo cáo cuối kỳ (5 chương + phụ lục + tài liệu tham khảo) và hình minh họa
results/      # Kết quả validation, test, robustness, ONNX, log và biểu đồ (không chứa checkpoint)
scripts/      # EDA, khử trùng lặp, dựng split, vẽ biểu đồ, xuất ONNX, dựng báo cáo PDF
submission/   # Bảng thành viên và danh sách nguồn dữ liệu / liên kết tải checkpoint
tests/        # Bộ unit test kiểm chứng toàn bộ pipeline (python -m unittest)
train/        # Vòng huấn luyện chung cho RNN/CNN (seed, early stopping, W&B opt-in, logging)
```

---

## Cài đặt

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; Linux/macOS: source .venv/bin/activate
pip install -r requirements.lock
```

`requirements.lock` ghim phiên bản dùng cho các lần chạy chính thức; `requirements.txt` ghi danh sách thư viện trực tiếp. `torch` trên PyPI là bản CPU trên Windows và bản CUDA trên Linux (Colab/Kaggle). Transformer huấn luyện trên GPU T4; các mô hình RNN/CNN chạy được trên CPU.

Để chạy lại bước xuất và đo ONNX: cài thêm `pip install onnx==1.23.2 onnxscript` (bộ lock có `onnxruntime==1.31.0`; lần đo chuẩn trong `results/onnx/` dùng `onnxruntime 1.32.0`).

---

## Tái lập thực nghiệm & Chạy Demo

```bash
python data/download.py                                   # tải FNS, PhraseBank, GloVe (~820 MB) theo revision ghim ở data/sources.json
python -m train.run --config configs/E2.yaml --seed 1     # huấn luyện RNN/CNN (E1–E4, E9, E10, E13)
python -m unittest discover -s tests                      # chạy kiểm thử toàn repo
python scripts/plot_curves.py results/E1 results/gpu/E2 --out results/figures
```

| Hạng mục | Lệnh / Nơi thực thi | Đầu ra chính |
| --- | --- | --- |
| RNN/CNN `E1–E4, E13` (CPU) | `python -m train.run --config configs/<E>.yaml --seed <k>` | `results/<E>/seed<k>/` |
| `E2, E9_E2, E10_E2` (GPU T4) | `notebooks/week5_rnn_e2_e9_e10_colab.ipynb` | `results/gpu/` |
| Transformer `E5–E8, E12` & nhãn mềm | `notebooks/week3_*.ipynb`, `week4_*.ipynb`, `week5_*.ipynb` | `results/E5…E12/`, `results/llm_soft_labels/` |
| Kiểm định ghép cặp | `evaluate/stats.py` | `results/rq*_validation.md`, `results/test/` |
| Đường cong & ma trận nhầm lẫn | `scripts/plot_curves.py`, `scripts/plot_confusion.py` | `results/figures/`, `report/figures/` |
| ONNX `E5` seed 1 (CPU) | `python -m scripts.export_onnx --config configs/E5.yaml --checkpoint <best.pt> --seed 1` | `results/onnx/` |

### Demo Gradio & CLI

```bash
python -m app.demo --checkpoints checkpoints              # mở giao diện web tại http://127.0.0.1:7860
python -m inference.predict "Apple beats earnings estimates" --model E2
```

Chạy trên CPU. Đặt checkpoint đã tải (link ở [submission/LIEN_KET_VA_NGUON.md](submission/LIEN_KET_VA_NGUON.md)) tại `checkpoints/<E>/seed1/best.pt` với `<E>` thuộc `{E1, E2, E5, E8}`; pipeline tự kiểm tra SHA-256 khớp với model đã chấm test trước khi suy luận.

---

## Dữ liệu & Quy tắc phân phối lại

| Dữ liệu | Vai trò | Giấy phép |
| --- | --- | --- |
| [Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) | Train / validation / test trong miền | MIT |
| Tiêu đề 2026 do nhóm gán nhãn | Test ngoài phân phối (`T2`) | Chỉ lưu ID và nhãn vàng (`labeling/gold_final.csv`), không kèm văn bản hay URL |
| [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) (AllAgree) | Test ngoài miền (`T3`) | CC BY-NC-SA 3.0 |
| [GloVe 6B 100d](https://nlp.stanford.edu/projects/glove/) | Embedding pretrained cho RNN/CNN | PDDL |

Văn bản tiêu đề báo chí năm 2026 thuộc quyền sở hữu của các nhà xuất bản nên **không được commit** vào repo. File trọng số `.pt`, `.onnx` và `.env` được loại trừ qua `.gitignore`.

---

## Nhóm & Ghi nhận đóng góp (Contributors & Attribution)

Dự án gốc: [https://github.com/thienandinh29/financial-sentiment-dl](https://github.com/thienandinh29/financial-sentiment-dl) (tỷ lệ đóng góp nhóm thống nhất: 33,33% mỗi thành viên; chi tiết tại [submission/THANH_VIEN.md](submission/THANH_VIEN.md) và [report/phu_luc.md](report/phu_luc.md)).

| Thành viên | GitHub | Vai trò | Đóng góp chính |
| --- | --- | --- | --- |
| Hồ Gia Bảo (3123580003) | `sbltsora11` | TV1: dữ liệu, chống rò rỉ, thống kê; RQ1 | Tải và EDA dữ liệu; cụm gần trùng và split cố định (SHA-256); E0; bootstrap, McNemar, mô phỏng mức chênh; E10 manifest; hướng dẫn gán nhãn, kappa, phân xử, khóa gold; công cụ chấm test; chương 3 |
| Đinh Vũ Thiên Ân (3123580002), nhóm trưởng | `ThienAnDinh29` | TV2: RNN/CNN, vòng huấn luyện chung, demo; RQ2 | Tokenizer, GloVe; vòng huấn luyện chung (`train/`); E1–E4, E13; E9, E10 cho BiLSTM trên Colab T4; gán tay 300 tiêu đề test 2026; script dự đoán test; demo Gradio so sánh bốn mô hình; chương 2 (RNN/CNN) |
| Nguyễn Quốc Kiệt (3123580019) | `kietet31` | TV3: Transformer, LLM, ONNX; RQ3 | Colab smoke test; prompt P1–P3, E11; E5, E7, E12, E6 (chưng cất); nhãn mềm Qwen; E8, E9_E5, E10_E5; robustness cho E5–E8, E12; kiểm chứng 15 checkpoint và tạo 45 tệp dự đoán giai đoạn A tập test; xuất ONNX và đo latency CPU từ commit sạch; lưu checkpoint Transformer; chương 2 (Transformer) |

---

## Ghi nhận công cụ hỗ trợ

Trong quá trình thực hiện đồ án học phần, nhóm có sử dụng công cụ lập trình hỗ trợ để rà soát mã nguồn, viết kiểm thử và biên tập bản nháp tài liệu; mọi quyết định thiết kế, thực thi thực nghiệm và nghiệm thu kết quả đều do các thành viên trực tiếp kiểm tra và chịu trách nhiệm. Nhãn vàng tập test 2026 (`300` câu) do thành viên gán tay hoàn toàn; nhãn sinh từ `Qwen2.5-7B-Instruct` chỉ dùng trong nhánh huấn luyện (`E6`, `E12`) và tham chiếu (`E11`). Chi tiết đầy đủ về nguồn dữ liệu và công cụ nằm tại [report/phu_luc.md](report/phu_luc.md) và [submission/LIEN_KET_VA_NGUON.md](submission/LIEN_KET_VA_NGUON.md).
