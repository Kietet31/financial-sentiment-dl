# Hướng dẫn TV1 — script chạy test một lần (việc 1.25)

Viết ngày 04/12/2026. Gold đã khóa (`labeling/gold_final.csv`, SHA-256 `637c9827…`), danh sách cấu hình đã chốt
(`results/final_configs.md`). Việc của bạn: viết **script chấm test** và **test cho script đó bằng dữ liệu giả**.
Script được viết và kiểm tra bây giờ, nhưng **chỉ chạy thật một lần, bằng tay**, ở S4.

**Hạn:** script + test gộp vào `Kaorichan/week5` **tối Thứ Bảy 05/12**. Chạy thật: **Thứ Hai 07/12**, khi đủ checkpoint
(TV3 xong Chủ Nhật 06/12). Nhánh nguồn `tv1/week5` bàn giao qua một PR vào `Kaorichan/week5`.

## Quy tắc không được phá

1. **Không có code tự động chạy test** (AGENTS.md quy tắc 1). Script chỉ chạy khi gõ lệnh, với cờ xác nhận
   `--final-run`. Không gọi nó từ test, notebook hay script khác.
2. **Test của bạn chỉ dùng dữ liệu giả** (thư mục tạm, ID tự đặt). Không bao giờ đọc file test thật trong
   `tests/`.
3. **Kiểm tra SHA-256** của split, gold và PhraseBank trước khi đọc nhãn. Sai hash → dừng.
4. **Chạy một lần:** lần chạy thật ghi `results/test/RUN_ONCE.json` (thời gian, commit, hash). Nếu file đó đã có,
   script **từ chối chạy lại**.
5. Chỉ chấm các so sánh **đã định trước** trong `results/final_configs.md`. Không thêm so sánh sau khi xem điểm.

## Thiết kế: hai giai đoạn

**Giai đoạn A — dự đoán (mỗi người cho mô hình của mình, Thứ Hai 07/12):** nạp checkpoint, dự đoán trên tập test,
ghi file. TV2: E1–E4, E13 (BiLSTM/CNN). TV3: E5–E8, E11, E12. TV1: E0 (fit lại TF-IDF + LR trên train).
Định dạng file, **bắt buộc giống nhau**:

```
results/test/<E>/seed<k>/preds_T1.jsonl     # FNS test trong miền
results/test/<E>/seed<k>/preds_T2.jsonl     # tiêu đề 2026
results/test/<E>/seed<k>/preds_T3.jsonl     # PhraseBank (không có cho E8)
```

Mỗi dòng: `{"id": "...", "probs": [p_bearish, p_neutral, p_bullish]}` — giống `preds_validation.jsonl`.
E0 và E11 dùng `seed1`.

**Giai đoạn B — chấm (script của bạn, chạy sau khi đủ file):** đọc nhãn gold đã kiểm hash, chấm từng file,
chạy các so sánh định trước, ghi bảng kết quả.

## Việc cụ thể

### 1. `evaluate/test_sets.py` — đọc ba tập test (có kiểm hash)

```python
def load_test_set(name, root="."):
    """Return {id: (text, label_index)} for T1, T2 or T3 after checking SHA-256; raise on any mismatch."""
```

| Tập | Nguồn ID / nhãn | Nguồn văn bản | Hash phải khớp |
| --- | --- | --- | --- |
| T1 | ID có `split == "test"` trong `data/splits/cluster_split.jsonl`; nhãn từ `data/raw/fns/{train,validation}.jsonl` | cùng file raw | split `8c2c35ea…` (+ hai file raw: `52158609…`, `a8cb54b8…`) |
| T2 | `labeling/gold_final.csv` (`id,label`) | `data/raw/headlines_2026/headlines.jsonl`, cột `title` | gold `637c9827…`, headlines `28bd2f3d…` |
| T3 | `data/raw/phrasebank/allagree.jsonl` | cùng file | `6eaede7a…` (trong `results/downloads/phrasebank.json`) |

- Không dùng `train.data.load_split_data` (hàm đó cố ý từ chối `test`). Viết hàm riêng ở đây.
- Kiểm tra số dòng: T1 = 1.791, T2 = 300.
- TV2 và TV3 sẽ gọi hàm này ở giai đoạn A để lấy văn bản test, nên giữ đúng chữ ký trên.

### 2. `evaluate/run_test.py` — chấm và so sánh (chạy tay một lần)

```
python -m evaluate.run_test --final-run
```

Script phải:
1. Từ chối nếu thiếu `--final-run`, hoặc nếu `results/test/RUN_ONCE.json` đã tồn tại.
2. Gọi `load_test_set` cho T1, T2, T3 (kiểm hash).
3. Với mỗi file `results/test/<E>/seed<k>/preds_T*.jsonl` mà `results/final_configs.md` yêu cầu: kiểm tra **đủ và
   đúng ID** (dùng `evaluate.metrics.score`, hàm này báo lỗi khi thiếu/thừa ID); ghi Macro-F1, F1 từng lớp,
   ma trận nhầm lẫn. Thiếu file → dừng và liệt kê, **không chấm một phần**.
4. So sánh ghép cặp (cùng tập, theo **từng seed**: seed k với seed k) bằng `evaluate.stats.compare`
   (bootstrap 1.000 lần, seed 1 + McNemar):
   - RQ2 trên T1: E1 − E2, E3 − E2, E4 − E2, E13 − E2 (thêm F1 lớp bearish cho E13).
   - RQ3 trên T2 (và T1): E12 − E5, E6 − E5, **E6 − E12**, E7 − E5, E8 − E5.
5. So sánh **không ghép cặp** (hai tập khác nhau) cho suy giảm RQ3: E2 và E5, Macro-F1 trên T1 so với T2. Viết
   `unpaired_difference(preds_a, gold_a, preds_b, gold_b, repetitions=1000, seed=1)` — bootstrap **độc lập** từng tập,
   trả hiệu và CI 95%.
6. Ghi `results/test/test_scores.json` (mọi con số) và `results/test/test_results.md` (bảng tiếng Việt: Macro-F1
   trung bình ± độ lệch chuẩn qua 3 seed; với mỗi so sánh: hiệu và CI theo từng seed; kết luận "có khác biệt"
   chỉ khi CI của **cả ba seed** không chứa 0).
7. Cuối cùng ghi `results/test/RUN_ONCE.json`: thời điểm UTC, commit, `working_tree_dirty`, hash các tập test,
   danh sách file dự đoán đã chấm kèm SHA-256 của từng file.

### 3. `tests/test_run_test.py` — chỉ dữ liệu giả

Dựng thư mục tạm có split giả, gold giả, raw giả, và vài file dự đoán giả. Kiểm tra:
- `load_test_set` từ chối khi hash sai, khi thiếu dòng;
- `run_test` từ chối khi thiếu `--final-run` và khi `RUN_ONCE.json` đã có;
- thiếu một file dự đoán → dừng, không ghi kết quả;
- `unpaired_difference` cho đúng kết quả trên một ví dụ tính tay;
- một lần chạy đầy đủ trên dữ liệu giả ghi đủ `test_scores.json`, `test_results.md`, `RUN_ONCE.json`.

Để test được, cho các hàm nhận `root` (thư mục gốc) và danh sách hash mong đợi làm tham số; giá trị mặc định là
hash thật ở bảng trên.

### 4. Tài liệu

- `MAP.md`: thêm ba file mới.
- `docs/WEEK5.md`: đánh dấu 1.25.
- `context/decisions.md`: một dòng mô tả quy trình chạy test (hai giai đoạn, khóa chạy một lần).

## Kiểm tra cuối (trước khi mở PR)

- [ ] `python -m unittest discover -s tests` chạy qua; test mới **không đọc file thật nào** trong `data/` hay `labeling/`
- [ ] Không có lệnh nào chạy `run_test` ngoài lệnh gõ tay `--final-run`
- [ ] Chưa từng chạy `--final-run` (thư mục `results/test/` chưa có `RUN_ONCE.json`)
- [ ] Không có văn bản tiêu đề 2026 trong repo
- [ ] PR base là `Kaorichan/week5`
