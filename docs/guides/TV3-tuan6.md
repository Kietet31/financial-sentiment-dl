# Hướng dẫn TV3 — robustness cho Transformer và LLM (tuần 6)

Viết ngày 10/12/2026. TV2 đã có bộ robustness (`evaluate/robustness.py`, PR #48) và kết quả cho E1–E4, E13 trên validation
(`results/robustness/E{1,2,3,4,13}_validation.json`). Việc của bạn: chạy **cùng bộ biến đổi, cùng seed** trên các mô hình
Transformer (E5, E6, E7, E8, E12) và, nếu kịp, LLM (E11), để hai nhóm mô hình so được với nhau.

**Chỉ dùng validation** (AGENTS.md quy tắc 1). Không đọc tập test nào. Hàm `load_split_data` đã từ chối split `test`.
**Hạn đề xuất: Chủ Nhật 13/12** (mốc S5: mọi bảng, hình đã xong).

## Việc của bạn (theo thứ tự)

| # | Việc | Đầu ra |
| --- | --- | --- |
| 1 | Tạo nhánh `tv3/week6` từ `main` (sau khi PR #48 đã gộp) | nhánh có `evaluate/robustness.py` |
| 2 | Chạy robustness E5, E6, E7, E8, E12 trên Colab T4, 3 seed, checkpoint từ Drive | `results/robustness/<E>_validation.json` |
| 3 | (Nếu kịp) E11 Qwen P2, một lần chạy | `results/robustness/E11_validation.json` |
| 4 | Kiểm tra số, cập nhật PLAN/MAP, mở PR | PR `tv3/week6` → `main` |

---

## Bộ biến đổi làm gì (đọc trước khi chạy)

| Loại | Thay đổi | Ghi chú |
| --- | --- | --- |
| `typo` | Mỗi từ thường ≥ 4 chữ cái, xác suất 15%: đổi chỗ hai chữ, bỏ một chữ, hoặc lặp một chữ (giữ chữ đầu và cuối) | Không đụng URL, `$ticker`, từ viết HOA toàn bộ |
| `ticker` | Đổi mỗi mã cổ phiếu (`$AAPL` hoặc mã lớn viết trần) sang mã khác | Tiêu đề không có mã thì giữ nguyên (~85% validation) |
| `upper` | Cả tiêu đề viết HOA | |
| `lower` | Cả tiêu đề viết thường | |

Mỗi thay đổi chỉ phụ thuộc vào `(seed, loại, id)`. Dùng **`seed=1`** (mặc định) thì văn bản bị biến đổi **giống hệt** văn bản TV2
đã dùng cho E1–E13, nên so sánh giữa RNN và Transformer là công bằng. **Không đổi seed, không đổi tỷ lệ lỗi chính tả.**

Kết quả mỗi loại: `share_text_changed` (tỷ lệ tiêu đề bị đổi), `share_prediction_changed` (tỷ lệ dự đoán đổi lớp),
`stats.difference_b_minus_a` (Macro-F1 sau biến đổi − Macro-F1 sạch; âm = tệ hơn), `stats.bootstrap.ci95_percentile`
(CI 95% ghép cặp, 1.000 lần) và `stats.mcnemar_exact`.

**Dự đoán trước (ghi để đối chiếu, không phải kết luận):** DistilBERT và FinBERT là mô hình *uncased* (tự viết thường), nên
`upper`/`lower` gần như không đổi gì. Khác với RNN (tokenizer TV2 đổi mọi mã thành `<ticker>`, nên `ticker` = 0 tuyệt đối),
Transformer nhìn thấy chính ký hiệu mã, nên `ticker` **có thể** khác 0. Qwen phân biệt HOA/thường, nên E11 có thể phản ứng với
`upper`/`lower`. Dù kết quả ra sao cũng ghi lại hết (AGENTS.md quy tắc 6).

---

## 1. Tạo nhánh (trên máy bạn)

```powershell
git switch main
git pull
git switch -c tv3/week6
python -m unittest tests.test_robustness
git push -u origin tv3/week6
```

Phải thấy `OK` (20 test). Nếu `evaluate/robustness.py` chưa có, PR #48 chưa gộp: nhắn TV2 trước khi làm tiếp.

## 2. Chạy E5, E6, E7, E8, E12 trên Colab (T4)

Dùng lại **Ô 1** của notebook tuần 5 (`notebooks/week5_e8_e9_e10_and_onnx.ipynb`): GPU, gắn Drive, clone repo ở nhánh
`tv3/week6`, tải dữ liệu FNS, kiểm tra SHA-256 split. Sau đó thêm hai ô dưới đây. **Không sửa file nào trong repo trên Colab**;
kết quả ghi ra thư mục ngoài repo (`/content/robustness_out`) để cây làm việc luôn sạch.

### Ô 2 — hàm chạy robustness cho một thí nghiệm

```python
import hashlib, json, subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch, yaml
from transformers import AutoTokenizer

from evaluate.robustness import robustness_report
from models.transformer import build_transformer_model, evaluate_transformer, make_transformer_loader
from train.data import DEFAULT_RAW, load_split_data

DRIVE = Path("/content/drive/MyDrive/fsdl_checkpoints")
OUT = Path("/content/robustness_out")
OUT.mkdir(exist_ok=True)
DEVICE = torch.device("cuda")

COMMIT = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
assert not subprocess.check_output(["git", "status", "--porcelain"], text=True).strip(), "Cây làm việc bị sửa: dừng lại"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_predict_fn(model, tokenizer, max_len):
    """{id: text} -> {id: [p_bearish, p_neutral, p_bullish]}; nhãn giả 0, không đọc nhãn thật."""
    def predict(texts):
        examples = [(i, t, 0) for i, t in texts.items()]
        loader = make_transformer_loader(examples, tokenizer, max_len, batch_size=64, shuffle=False, seed=0)
        ids, probs, _, _ = evaluate_transformer(model, loader, DEVICE)
        return {i: [float(x) for x in p] for i, p in zip(ids, probs)}
    return predict


def run_transformer_robustness(exp, seeds=(1, 2, 3)):
    cfg = yaml.safe_load(Path(f"configs/{exp}.yaml").read_text(encoding="utf-8"))
    d = cfg["data"]
    val = load_split_data(Path(d["split_file"]), d["split_sha256"],
                          [Path(p) for p in d.get("raw_files", DEFAULT_RAW)], splits=("validation",))["validation"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["pretrained_name"])
    out = {"experiment": exp, "split": "validation", "commit": COMMIT, "gpu": torch.cuda.get_device_name(0),
           "started_at_utc": datetime.now(timezone.utc).isoformat(), "seeds": {}}
    for seed in seeds:
        ckpt = DRIVE / exp / f"seed{seed}" / "best.pt"
        model, _ = build_transformer_model(cfg["model"])
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        model.to(DEVICE).eval()
        report = robustness_report(make_predict_fn(model, tokenizer, d["max_len"]), val,   # seed=1 mặc định
                                   preds_dir=OUT / exp / f"seed{seed}")                     # dự đoán theo ID
        run = json.loads(Path(f"results/{exp}/seed{seed}/run.json").read_text(encoding="utf-8"))
        stored = round(run["val_macro_f1"], 4)
        print(f"{exp} seed{seed}: clean {report['clean_macro_f1']} vs stored {stored}")
        assert abs(report["clean_macro_f1"] - stored) <= 0.002, "Checkpoint không khớp lần chạy validation: dừng lại"
        out["seeds"][str(seed)] = {
            "provenance": {"experiment": exp, "seed": seed, "checkpoint_sha256": sha256(ckpt),
                           "validation_run_commit": run.get("commit"),
                           "validation_run_dirty": run.get("working_tree_dirty"),
                           "val_macro_f1": run["val_macro_f1"]},
            **report,
        }
        del model
        torch.cuda.empty_cache()
    out["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    path = OUT / f"{exp}_validation.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("wrote", path)
```

### Ô 3 — chạy cả năm thí nghiệm

```python
for exp in ["E5", "E6", "E7", "E8", "E12"]:
    run_transformer_robustness(exp)
```

Mỗi seed chạy 5 lượt dự đoán trên 1.791 tiêu đề (1 sạch + 4 biến đổi); trên T4 mất khoảng vài phút một thí nghiệm.

**Nếu `assert` báo checkpoint không khớp** (lệch > 0,002 so với `val_macro_f1` đã lưu): dừng lại, không chạy tiếp thí nghiệm
đó, ghi lại số và báo nhóm. Không đổi ngưỡng để cho qua.

### Ô 4 — tải kết quả về

```python
import shutil
shutil.make_archive("/content/robustness_tv3", "zip", OUT)
from google.colab import files
files.download("/content/robustness_tv3.zip")
```

Giải nén vào `results/robustness/` trên máy bạn (cạnh các file của TV2). Ngoài `<E>_validation.json`, mỗi seed có thư mục
`<E>/seed<k>/` với 5 file `preds_{clean,typo,ticker,upper,lower}.jsonl` (chỉ ID và xác suất). So sánh ghép cặp cần các file
này; thiếu thì phải chạy lại.

## 3. (Nếu kịp) E11 — Qwen2.5-7B, prompt P2

E11 chỉ có một lần chạy (không có seed huấn luyện). Mỗi lượt là 1.791 prompt, tổng 5 lượt (~9.000 prompt). Trên T4 4-bit
tốn thời gian hơn nhiều so với DistilBERT. Hãy chạy **sau** mục 2, trong một phiên riêng.

```python
from models.llm_soft_labels import build_qwen_scorer, load_p2_prompt_template

template, llm_cfg = load_p2_prompt_template()
score_prompt = build_qwen_scorer(llm_cfg["model"])     # Qwen/Qwen2.5-7B-Instruct, nf4 4-bit
LABELS = ("bearish", "neutral", "bullish")

def qwen_predict(texts):
    out = {}
    for i, t in texts.items():
        probs, _mass, _top10, _logp = score_prompt(template.format(text=t))
        out[i] = [probs[label] for label in LABELS]
    return out

cfg = yaml.safe_load(Path("configs/E5.yaml").read_text(encoding="utf-8"))["data"]   # cùng split, cùng SHA-256
val = load_split_data(Path(cfg["split_file"]), cfg["split_sha256"],
                      [Path(p) for p in cfg.get("raw_files", DEFAULT_RAW)], splits=("validation",))["validation"]
report = robustness_report(qwen_predict, val, preds_dir=OUT / "E11" / "seed1")
print("clean", report["clean_macro_f1"], "vs stored 0.7934")
```

Macro-F1 sạch phải khớp 0,7934 (`results/E11/P2/preds_validation.jsonl`, lệch ≤ 0,002). Lưu như mục 2, với `"seeds": {"1": ...}`
và `provenance` ghi tên model, prompt `P2`, commit. Nếu phiên Colab có thể hết giờ, chạy từng loại một
(`robustness_report(qwen_predict, val, kinds=("typo",))`…) và lưu sau mỗi loại.

## 4. Kiểm tra, ghi lại, mở PR

Trước khi commit, kiểm tra mỗi file:

- `split` = `"validation"`, `n` = 1791, có đủ 4 loại.
- `clean_macro_f1` mỗi seed khớp `val_macro_f1` trong `results/<E>/seed<k>/run.json`.
- `share_text_changed` **giống hệt** file của TV2 (typo ≈ 0,654; ticker ≈ 0,148; upper ≈ 0,996; lower ≈ 0,998). Nếu khác
  là văn bản biến đổi không giống nhau: kiểm tra lại seed.
- File chỉ có số và ID, **không có văn bản tiêu đề**.

Sau đó:

```powershell
git add results/robustness
git commit -m "results(tv3): robustness of E5-E8, E12 on validation"
```

Cập nhật trong cùng PR:

- `PLAN.md`, tuần 6: đánh dấu `[x] TV3: robustness Transformer, LLM` kèm số chính (thay đổi Macro-F1 trung bình 3 seed mỗi loại,
  CI có chứa 0 hay không).
- `MAP.md`: thêm tên file mới vào dòng `results/robustness/`.
- Mở PR `tv3/week6` → **`main`** (kiểm tra base trước khi gộp), nhờ một người khác duyệt.

## Bảng cho báo cáo (TV1/TV2 sẽ ghép)

Một bảng chung, mỗi ô là thay đổi Macro-F1 trung bình 3 seed (đánh dấu * khi CI 95% không chứa 0 ở cả 3 seed):

| Mô hình | typo | ticker | upper | lower |
| --- | --- | --- | --- | --- |
| E1–E4, E13 | (TV2 đã có) | | | |
| E5, E6, E7, E8, E12 | (bạn) | | | |
| E11 | (bạn, nếu kịp) | | | |

Không so "mô hình nào bền hơn" bằng mắt. Danh sách so sánh ghép cặp đã định trước nằm trong `context/decisions.md`
(dòng 10/12: E5 − E2 trên `typo`, `ticker`; E8 − E5 trên `typo`; E11 − E5 trên `typo`, `upper`). Không thêm so sánh sau khi
xem số. Sau khi có file của bạn, chạy so sánh (TV2 hoặc bạn), ví dụ:

```powershell
python -m evaluate.robustness --compare E2 E5 --kinds typo ticker --out results/robustness/compare_E5_E2.json
python -m evaluate.robustness --compare E5 E8 --kinds typo --out results/robustness/compare_E8_E5.json
python -m evaluate.robustness --compare E5 E11 --kinds typo upper --out results/robustness/compare_E11_E5.json
```

Kết quả: `difference_b_minus_a` = mức sụt của B − mức sụt của A (âm: B sụt nhiều hơn), CI theo từng cặp seed và
`all_seeds_exclude_zero`. Chỉ khi giá trị này là `true` mới được viết "khác".
