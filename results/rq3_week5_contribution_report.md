# Báo cáo Hoàn tất & Kiểm chứng Tuần 5 của TV3 (Sau Rerun Sạch trên `Tesla T4` @ `c99ba93`)

Tài liệu này tổng hợp toàn bộ kết quả thực nghiệm sạch **chỉ trên tập validation (`1,791` mẫu; tuyệt đối chưa chạy hay chạm tập test)** từ gói [week5_tv3_clean_results.zip](file:///C:/Users/ASUS/Downloads/week5_tv3_clean_results.zip), đối chiếu kiểm chứng `15/15` checkpoint trên Google Drive (`G:\My Drive\fsdl_checkpoints`), cập nhật `results/final_configs.md`, và ghi rõ các hạng mục còn ngoại lệ (`ONNX INT8` parity fail và W&B dashboard URL).

---

## 1. Bảng Trạng thái Tổng hợp Theo `docs/guides/TV3-tuan5.md` & `docs/WEEK5.md`

| Hạng mục | Trạng thái | Bằng chứng xác minh thực tế | Ghi chú / Phần còn thiếu |
| :--- | :---: | :--- | :--- |
| **Gộp `main`, archive dirty cũ (`E5/E7`, L4 `02/12`), chạy lại sạch 1 GPU/1 commit (`c99ba93`, `Tesla T4`, `dirty=False`)** | **Complete** | Tất cả **27/27 runs** (`E5, E6, E7, E8, E9_E5, E10_E5_{05,10,20}` × `3` seeds) đều ghi `commit: c99ba937b1...`, `working_tree_dirty: false`, `gpu: Tesla T4`; tự tính lại từ `preds_validation.jsonl` bằng `evaluate.metrics.score` khớp `100%` `run.json`. Bản cũ giữ nguyên ở `results/archive/*`. | — |
| **Lưu & đọc lại 15 checkpoint `best.pt` trên Drive** | **Complete** | Kiểm tra trực tiếp trên `G:\My Drive\fsdl_checkpoints\{E5,E6,E7,E8,E12}\seed{1,2,3}\best.pt`: **`15/15` file tồn tại và mở đọc được** (`header = b'PK\x03\x04'`; `255.45 MiB` với `E5/E6/E7/E12`, `417.72 MiB` với `E8`). | — |
| **Task 3.18 (`PR #24`)** | **Complete** *(câu hỏi nhân sự để tác giả trả lời nếu hỏi lại)* | PR #24 đã gộp vào `main` (`fe10e0e`). | Câu hỏi riêng về nguồn gốc 51 dòng `double100_tv2.csv` không có bằng chứng trong repo. |
| **Task 3.19 (`E8` FinBERT, 3 seeds)** | **Complete** | `results/E8/seed{1,2,3}/`: **`0.8352 ± 0.0027`** (`0.8359 / 0.8323 / 0.8375`); `E8 - E5` thắng cả 3 seeds (`+0.0390 / +0.0270 / +0.0307`, `p_McNemar <= 0.0058`). Không đánh giá trên PhraseBank. | — |
| **Task 3.20 (`E9_E5`, `E10_E5_{05,10,20}`)** | **Complete** | `E9_E5`: **`0.8313 ± 0.0062`**; `E10_E5_{05,10,20}`: **`0.8050 / 0.8122 / 0.8179`**; `subgroup_summary.json` khớp 100% `E5` sạch. | — |
| **Task 3.21 (W&B logger + `setuptools`)** | **Partially complete (Code + mock tests pass; Colab online URL chưa xác minh cục bộ)** | `TransformerWandbLogger` import `setuptools`, bật qua `WANDB_MODE=online|offline` và `--wandb`, pass unit test giả lập; chưa có export/link W&B `online` của lượt chạy `c99ba93` lưu trong máy local. | Người dùng kiểm tra/đính kèm link W&B project `financial-sentiment-dl` trực tiếp vào PR follow-up nếu TV2 yêu cầu. |
| **Task 3.22 (ONNX FP32/INT8 & CPU Latency)** | **Partially complete (Script + test xong; artifact cũ L4/CPU & INT8 fail parity)** | [E5_seed1_benchmark.json](file:///c:/Users/ASUS/financial-sentiment-dl/results/onnx/E5_seed1_benchmark.json): `ONNX FP32` (`33.9219 ms`, `passed: true`); `ONNX INT8` (`13.6939 ms`, **`passed: false`**, `argmax_agreement = 0.948632 < 0.98`). | Chưa chạy lại ONNX benchmark riêng trên checkpoint T4 sạch `c99ba93`; triển khai chỉ khuyến nghị `onnx_fp32`. |
| **Cập nhật `results/final_configs.md`** | **Complete** | Đã điền commit `c99ba93`, T4 sạch, Macro-F1 validation mới và trạng thái 15 checkpoint Drive cho mọi thí nghiệm TV3. | Chờ TV2 duyệt gộp PR follow-up (do PR #30 đã được gộp sớm tại `58cda7d` trước khi tích hợp ZIP này). |

---

## 2. Kết quả Sạch Thống nhất trên `Tesla T4` (`commit = c99ba93`, `working_tree_dirty: false`, Validation `1,791` mẫu)

### 2.1. Tổng hợp `E5`, `E6`, `E7`, `E8`, `E12`, `E9_E5`, `E10_E5_{05,10,20}`

| Thí nghiệm | Split / Mục tiêu | Seed 1 | Seed 2 | Seed 3 | Mean ± SD | Bearish F1 | Neutral F1 | Bullish F1 | Lệch so với bản archive cũ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`E5`** *(mốc RQ3)* | `cluster_split` | `0.7968` | `0.8053` | `0.8068` | **`0.8030 ± 0.0054`** | `0.7324` | `0.8915` | `0.7851` | Khớp `0.8030 ± 0.0054` (`a53d388` T4) |
| **`E7`** *(Frozen)* | `cluster_split` (`592,899` trainable) | `0.5939` | `0.5898` | `0.5901` | **`0.5913 ± 0.0023`** | `0.4402` | `0.8022` | `0.5315` | Khớp `0.5913 ± 0.0023` (`a53d388` T4) |
| **`E12`** *(Hard P2)* | `cluster_split` + `1,409` hard P2 | `0.8026` | `0.8178` | `0.8062` | **`0.8089 ± 0.0080`** | `0.7391` | `0.8932` | `0.7943` | Khớp `0.8089 ± 0.0080` (`1606687` T4) |
| **`E6`** *(Soft P2)* | `cluster_split` + soft P2 ($T=2,\alpha=0.7$) | `0.8072` | `0.8098` | `0.7983` | **`0.8051 ± 0.0060`** *(seed 2–3: `0.8041 ± 0.0081`)* | `0.7286` | `0.8904` | `0.7964` | Khớp `0.8051 ± 0.0060` (`1606687` T4) |
| **`E8`** *(FinBERT)* | `cluster_split` (`ProsusAI/finbert`) | `0.8359` | `0.8323` | `0.8375` | **`0.8352 ± 0.0027`** | `0.7861` | `0.9080` | `0.8116` | L4 dirty `0f4f290`: `0.8308 ± 0.0036` (`+0.44 pp`) |
| **`E9_E5`** *(RQ1)* | `random_split` (rò rỉ tự nhiên) | `0.8309` | `0.8253` | `0.8376` | **`0.8313 ± 0.0062`** | `0.7603` | `0.9166` | `0.8169` | L4 dirty `0f4f290`: `0.8260 ± 0.0061` (`+0.53 pp`) |
| **`E10_E5_05`** | `cluster_split` + `39` donors (`90` lộ) | `0.8029` | `0.8076` | `0.8043` | **`0.8050 ± 0.0024`** | `0.7378` | `0.8910` | `0.7860` | L4 dirty `0f4f290`: `0.8042 ± 0.0034` |
| **`E10_E5_10`** | `cluster_split` + `113` donors (`180` lộ) | `0.8103` | `0.8124` | `0.8138` | **`0.8122 ± 0.0018`** | `0.7481` | `0.8958` | `0.7926` | L4 dirty `0f4f290`: `0.8095 ± 0.0058` |
| **`E10_E5_20`** | `cluster_split` + `292` donors (`359` lộ) | `0.8185` | `0.8241` | `0.8110` | **`0.8179 ± 0.0066`** | `0.7595` | `0.8952` | `0.7989` | L4 dirty `0f4f290`: `0.8121 ± 0.0034` |

### 2.2. Đối chiếu Phân nhóm `E10_E5_{05,10,20}` so với `E5` Sạch trên `Tesla T4` (`subgroup_summary.json`)

| Cấu hình | Toàn validation (`n=1,791`) | Nhóm lộ (`exposed`, `n=90/180/359`) | Bản sao chính xác (`exact`, `n=39/113/292`) | Gần trùng (`near_only`, `n=51/67/67`) | Nhóm sạch (`clean`, `n=1,701/1,611/1,432`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`E10_E5_05`** | `0.8030` $\to$ `0.8049` (`+0.0020`) | `0.8283` $\to$ `0.9042` (**`+0.0760`**) | `0.8376` $\to$ `0.9456` (**`+0.1080`**) | `0.8191` $\to$ `0.8696` (`+0.0505`) | `0.8015` $\to$ `0.7993` (`-0.0022`) |
| **`E10_E5_10`** | `0.8030` $\to$ `0.8122` (`+0.0092`) | `0.8076` $\to$ `0.9093` (**`+0.1018`**) | `0.8196` $\to$ `0.9375` (**`+0.1178`**) | `0.7888` $\to$ `0.8661` (`+0.0773`) | `0.8025` $\to$ `0.8018` (`-0.0007`) |
| **`E10_E5_20`** | `0.8030` $\to$ `0.8179` (`+0.0149`) | `0.8338` $\to$ `0.9376` (**`+0.1038`**) | `0.8439` $\to$ `0.9519` (**`+0.1080`**) | `0.7888` $\to$ `0.8788` (`+0.0901`) | `0.7951` $\to$ `0.7883` (`-0.0068`) |

### 2.3. Kiểm định Ghép cặp `E8 - E5` (Clean T4, `evaluate.stats.compare`, `1,000` bootstrap)

- Seed 1: `+0.0390` (`95% CI: [0.0208, 0.0566]`, Exact McNemar `p = 2.286e-05`)
- Seed 2: `+0.0270` (`95% CI: [0.0104, 0.0440]`, Exact McNemar `p = 0.005793`)
- Seed 3: `+0.0307` (`95% CI: [0.0151, 0.0492]`, Exact McNemar `p = 0.0008247`)
