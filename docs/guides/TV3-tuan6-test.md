# Hướng dẫn TV3 — dự đoán tập test cho Transformer và LLM (tuần 6, giai đoạn A)

Viết ngày 12/12/2026. Lần chạy test gồm hai giai đoạn (`docs/guides/TV1-tuan5.md`, quyết định 05/12):
**A — mỗi người ghi file dự đoán cho mô hình của mình**, **B — TV1 chấm một lần** bằng
`python -m evaluate.run_test --final-run`. TV1 (E0) và TV2 (E1–E4, E13) đã có script cho giai đoạn A; **Transformer và
LLM chưa có**. Hướng dẫn này là phần của bạn: E5, E6, E7, E8, E12 (3 seed) và E11 (một lần chạy).

## Quy tắc không được phá

1. **Không bao giờ đọc nhãn test.** `load_test_set` trả về `(văn bản, nhãn)`; bỏ nhãn ngay khi đọc, không in, không tính
   điểm, không mở `labeling/gold_final.csv`. Không có ô nào trong notebook tính Macro-F1 trên test.
2. **Mỗi file chỉ ghi một lần.** Hàm ghi từ chối khi file đã có. Không chạy lại để "thử" và không chọn giữa hai lần chạy.
3. **Đúng checkpoint của lần chạy validation** (`results/final_configs.md`): `G:\My Drive\fsdl_checkpoints\<E>\seed<k>\best.pt`
   từ commit sạch `c99ba93`. Trước khi chạm tập test, phải chứng minh mỗi checkpoint tái tạo đúng `preds_validation.jsonl`.
4. **E8 (FinBERT) không chạy T3** (PhraseBank), vì FinBERT đã học PhraseBank (SPEC.md).
5. **Không lưu văn bản tiêu đề** vào file kết quả, log hay output của notebook. Không commit file `.jsonl` dự đoán test.
6. **Chỉ chạy phần test (Ô 4, Ô 5) khi cả nhóm đã nói "chốt"** và TV1 xác nhận sẵn sàng chấm. Ô 1–3 chạy được bất cứ lúc nào.

## Ma trận phải ghi (giống hệt `evaluate/run_test.py` → `MATRIX`)

| Thí nghiệm | Seed | T1 FNS (1.791) | T2 2026 (300) | T3 PhraseBank (2.264) |
| --- | --- | --- | --- | --- |
| E5, E6, E7, E12 | 1, 2, 3 | ✔ | ✔ | ✔ |
| E8 | 1, 2, 3 | ✔ | ✔ | **—** |
| E11 (Qwen P2) | chỉ `seed1` | ✔ | ✔ | ✔ |

Tổng: 15 checkpoint × (3 hoặc 2 tập) = 42 file Transformer + 3 file E11. Đường dẫn:
`results/test/<E>/seed<k>/preds_T{1,2,3}.jsonl`, mỗi dòng `{"id": "...", "probs": [p_bearish, p_neutral, p_bullish]}`.
Nếu thiếu một file trong ma trận, script chấm của TV1 sẽ từ chối chạy.

## Việc của bạn (theo thứ tự)

| # | Việc | Khi nào |
| --- | --- | --- |
| 1 | Chuẩn bị Colab: dữ liệu T1, T2, T3 có kiểm SHA-256 | bất cứ lúc nào |
| 2 | Kiểm tra 15 checkpoint tái tạo đúng validation | bất cứ lúc nào (chỉ validation) |
| 3 | Ghi dự đoán test E5–E8, E12 | **chỉ sau khi nhóm chốt** |
| 4 | Ghi dự đoán test E11 | **chỉ sau khi nhóm chốt** |
| 5 | Kiểm tra file, gửi cho TV1, commit provenance | ngay sau 3–4 |

---

## Ô 1 — Colab: GPU, Drive, repo, dữ liệu

Dùng lại **Ô 1** của notebook tuần 5 (`notebooks/week5_e8_e9_e10_and_onnx.ipynb`): T4, gắn Drive, clone repo ở `main`
(phải có `evaluate/test_sets.py` và `evaluate/run_test.py`), tải FNS. Thêm:

```python
import subprocess, shutil
from pathlib import Path

# T3: PhraseBank AllAgree (data/download.py ghim revision).
subprocess.run(["python", "data/download.py", "--only", "phrasebank"], check=True)

# T2: tiêu đề 2026 (chỉ nằm ở máy/Drive của nhóm, không có trên git). Chép từ Drive, đúng file đã dùng cho nhãn mềm.
src = Path("/content/drive/MyDrive/financial_sentiment_dl_week3/headlines.jsonl")   # thư mục Drive của notebook tuần 3
dst = Path("data/raw/headlines_2026/headlines.jsonl")
dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copy(src, dst)

# Kiểm tra cả ba tập: hash + số dòng. Chỉ in số lượng, không in văn bản hay nhãn.
from evaluate.test_sets import load_test_set
for name in ("T1", "T2", "T3"):
    print(name, len(load_test_set(name)), "rows, SHA-256 OK")
```

Phải in `T1 1791`, `T2 300`, `T3 2264`. Sai hash thì dừng và báo nhóm. **Không sửa** `EXPECTED_HASHES`.

## Ô 2 — các hàm dùng chung

```python
import hashlib, json, platform
from datetime import datetime, timezone

import numpy as np, torch, transformers, yaml
from transformers import AutoTokenizer

from evaluate.metrics import read_preds
from evaluate.run_test import MATRIX
from models.transformer import build_transformer_model, evaluate_transformer, make_transformer_loader
from train.data import DEFAULT_RAW, load_split_data

DEVICE = torch.device("cuda")
CKPT = Path("/content/drive/MyDrive/fsdl_checkpoints")
# Ghi thẳng vào Drive: mất phiên Colab không mất file, và lệnh "từ chối ghi đè" có hiệu lực qua các phiên.
OUT = Path("/content/drive/MyDrive/fsdl_test_preds/results/test")
TV3_EXPS = ("E5", "E6", "E7", "E8", "E12")

COMMIT = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
DIRTY = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
assert not DIRTY, "Cây làm việc bị sửa: dừng lại"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_transformer(exp, seed):
    """Dựng lại mô hình từ config và nạp best.pt. Trả về (model, tokenizer, cfg, ckpt_path)."""
    cfg = yaml.safe_load(Path(f"configs/{exp}.yaml").read_text(encoding="utf-8"))
    ckpt = CKPT / exp / f"seed{seed}" / "best.pt"
    model, _ = build_transformer_model(cfg["model"])
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.to(DEVICE).eval()
    return model, AutoTokenizer.from_pretrained(cfg["model"]["pretrained_name"]), cfg, ckpt


def predict(model, tokenizer, cfg, texts):
    """{id: text} -> {id: [3 xác suất]}. Nhãn giả 0: không cần, không đọc nhãn thật."""
    examples = [(i, t, 0) for i, t in texts.items()]
    loader = make_transformer_loader(examples, tokenizer, cfg["data"]["max_len"], batch_size=64, shuffle=False, seed=0)
    ids, probs, _, _ = evaluate_transformer(model, loader, DEVICE)
    return {i: [round(float(x), 6) for x in p] for i, p in zip(ids, probs)}


def write_preds_once(path, preds):
    """Ghi {"id","probs"}; từ chối nếu file đã có (test chỉ ghi một lần)."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} đã có; dự đoán test chỉ ghi một lần")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for i, p in preds.items():
            f.write(json.dumps({"id": i, "probs": p}) + "\n")


def check_validation(exp, seed):
    """Dự đoán lại VALIDATION từ checkpoint, so với preds_validation.jsonl đã lưu. Không đụng test."""
    model, tok, cfg, ckpt = load_transformer(exp, seed)
    d = cfg["data"]
    val = load_split_data(Path(d["split_file"]), d["split_sha256"],
                          [Path(p) for p in d.get("raw_files", DEFAULT_RAW)], splits=("validation",))["validation"]
    new = predict(model, tok, cfg, {i: t for i, t, _ in val})
    stored = read_preds(f"results/{exp}/seed{seed}/preds_validation.jsonl")
    assert set(new) == set(stored), f"{exp} seed{seed}: ID validation khác"
    max_diff = max(abs(a - b) for i in new for a, b in zip(new[i], stored[i]))
    same_class = np.mean([np.argmax(new[i]) == np.argmax(stored[i]) for i in new])
    del model
    torch.cuda.empty_cache()
    return {"max_prob_diff": max_diff, "same_class_share": float(same_class), "checkpoint_sha256": sha256(ckpt)}
```

## Ô 3 — kiểm tra 15 checkpoint trên validation (chưa đụng test)

```python
CHECKS = {}
for exp in TV3_EXPS:
    for seed in (1, 2, 3):
        CHECKS[exp, seed] = c = check_validation(exp, seed)
        print(exp, seed, f"max diff {c['max_prob_diff']:.2e}", f"same class {c['same_class_share']:.4f}")
bad = [k for k, c in CHECKS.items() if c["max_prob_diff"] > 1e-3 or c["same_class_share"] < 1.0]
assert not bad, f"Checkpoint không tái tạo validation: {bad}. Dừng lại, báo nhóm."
```

Mọi dòng phải có `same class 1.0000` và chênh xác suất ≤ 0,001. Nếu một checkpoint trượt: **không** chạy test cho nó, ghi
lại số liệu và báo nhóm. Không nới ngưỡng để cho qua.

## Ô 4 — ghi dự đoán test E5–E8, E12 (chỉ sau khi nhóm chốt)

```python
GROUP_FREEZE = ""   # gõ tay, ví dụ "nhóm chốt 13/12, TV1 đồng ý chấm"; để trống thì ô này dừng
assert GROUP_FREEZE, "Chưa có xác nhận chốt của nhóm"
assert CHECKS and all(c["same_class_share"] == 1.0 for c in CHECKS.values()), "Chạy Ô 3 trước"

# Đọc văn bản test, BỎ NHÃN NGAY. Không in gì ngoài số lượng.
TEXTS = {name: {i: text for i, (text, _label) in load_test_set(name).items()} for name in ("T1", "T2", "T3")}
print({name: len(t) for name, t in TEXTS.items()})

records = []
for exp in TV3_EXPS:
    for seed in (1, 2, 3):
        model, tok, cfg, ckpt = load_transformer(exp, seed)
        out_dir = OUT / exp / f"seed{seed}"
        for name in MATRIX[exp]:                      # E8: chỉ T1, T2
            write_preds_once(out_dir / f"preds_{name}.jsonl", predict(model, tok, cfg, TEXTS[name]))
        run = json.loads(Path(f"results/{exp}/seed{seed}/run.json").read_text(encoding="utf-8"))
        prov = {"experiment": exp, "seed": seed, "checkpoint_sha256": sha256(ckpt),
                "validation_run_commit": run.get("commit"), "validation_run_dirty": run.get("working_tree_dirty"),
                "val_macro_f1": run.get("val_macro_f1"), "validation_check": CHECKS[exp, seed],
                "test_sets": {name: len(TEXTS[name]) for name in MATRIX[exp]},
                "prediction_commit": COMMIT, "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__, "transformers": transformers.__version__,
                "written_at_utc": datetime.now(timezone.utc).isoformat(), "group_freeze": GROUP_FREEZE}
        (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
        records.append(prov)
        print("done", exp, seed)
        del model
        torch.cuda.empty_cache()
```

**Nếu phiên Colab đứt giữa chừng:** chạy lại Ô 1–3, rồi chạy Ô 4 với vòng lặp chỉ cho các `(exp, seed)` chưa có đủ file.
File đã ghi được giữ nguyên (lệnh ghi từ chối ghi đè). Ghi lại việc này trong `provenance.json` của lần chạy sau
(`"resumed": true`). Kết quả không đổi, vì checkpoint và văn bản như nhau và không có nhãn nào được đọc.

## Ô 5 — ghi dự đoán test E11 (Qwen2.5-7B, P2; chỉ sau khi nhóm chốt)

Chạy trong phiên riêng nếu cần (khoảng 4.400 prompt). Prompt và cách lấy xác suất **giống hệt** lần chạy validation
(`models/llm_soft_labels.py`), không sửa gì.

```python
assert GROUP_FREEZE, "Chưa có xác nhận chốt của nhóm"
from models.llm_soft_labels import build_qwen_scorer, load_p2_prompt_template

template, llm_cfg = load_p2_prompt_template()
score_prompt = build_qwen_scorer(llm_cfg["model"])
LABELS = ("bearish", "neutral", "bullish")

def qwen_predict(texts):
    out = {}
    for i, t in texts.items():
        probs, _mass, _top10, _logp = score_prompt(template.format(text=t))
        out[i] = [round(float(probs[label]), 6) for label in LABELS]
    return out

e11_dir = OUT / "E11" / "seed1"
for name in MATRIX["E11"]:
    path = e11_dir / f"preds_{name}.jsonl"
    if path.exists():                      # tiếp tục sau khi đứt phiên: bỏ qua tập đã xong
        continue
    write_preds_once(path, qwen_predict(TEXTS[name]))
    print("done E11", name)
(e11_dir / "provenance.json").write_text(json.dumps({
    "experiment": "E11", "seed": 1, "model": llm_cfg["model"]["name"], "quantization": llm_cfg["model"]["quantization"],
    "prompt": "P2", "prompt_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
    "validation_macro_f1": 0.7934, "test_sets": {n: len(TEXTS[n]) for n in MATRIX["E11"]},
    "prediction_commit": COMMIT, "gpu": torch.cuda.get_device_name(0), "transformers": transformers.__version__,
    "written_at_utc": datetime.now(timezone.utc).isoformat(), "group_freeze": GROUP_FREEZE}, indent=2) + "\n",
    encoding="utf-8")
```

Không lưu `top10` hay chuỗi prompt: chúng chứa văn bản tiêu đề.

## Ô 6 — kiểm tra đủ file, lập danh sách SHA-256, đóng gói

```python
expected = [(exp, seed, name) for exp in TV3_EXPS for seed in (1, 2, 3) for name in MATRIX[exp]]
expected += [("E11", 1, name) for name in MATRIX["E11"]]
lines = []
for exp, seed, name in expected:
    path = OUT / exp / f"seed{seed}" / f"preds_{name}.jsonl"
    preds = read_preds(path)                                   # kiểm tra 3 xác suất, tổng ≈ 1, không trùng ID
    assert set(preds) == set(TEXTS[name]), f"{path}: ID không khớp tập {name}"
    lines.append(f"{sha256(path)}  {path.relative_to(OUT.parent.parent).as_posix()}")
assert not (OUT / "E8" / "seed1" / "preds_T3.jsonl").exists(), "E8 không được có T3"
(OUT / "TV3_SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(len(lines), "files OK")                                  # phải là 45

shutil.make_archive("/content/tv3_test_preds", "zip", OUT.parent.parent)   # chứa results/test/...
```

Ô này chỉ kiểm tra **hình thức** (đủ file, đúng ID, xác suất hợp lệ). Không so với nhãn.

## Bàn giao cho TV1

1. Chia sẻ `tv3_test_preds.zip` (hoặc thư mục `fsdl_test_preds` trên Drive) cho TV1. TV1 giải nén vào gốc repo
   (ra `results/test/<E>/seed<k>/...`) và đối chiếu `TV3_SHA256SUMS` trước khi chấm.
2. File `.jsonl` bị `.gitignore` chặn: **không commit**. Chỉ commit bằng chứng, trên nhánh `tv3/week6`:
   `results/test/<E>/seed<k>/provenance.json` và `results/test/TV3_SHA256SUMS`, rồi mở PR vào `main`.
3. Thêm một dòng vào `context/decisions.md`: ngày ghi dự đoán, commit, GPU, kết quả Ô 3 (15/15 checkpoint khớp validation),
   số file (45), và có lần nào tiếp tục sau khi đứt phiên hay không.
4. Báo TV1: "đủ 45 file TV3". TV1 chạy `python -m evaluate.run_test --final-run` khi có đủ cả file của TV1 (E0) và TV2
   (E1–E4, E13).

## Câu hỏi thường gặp

- **Có xem được điểm test sau khi ghi xong không?** Không. Chỉ TV1 chấm, một lần, cho mọi mô hình cùng lúc.
- **Một checkpoint trên Drive bị hỏng hoặc mất?** Không chạy test cho nó. Theo `results/final_configs.md`: chạy lại cùng config,
  seed, commit và loại GPU, ghi Macro-F1 validation mới bên cạnh số cũ, dùng checkpoint mới. Không chọn giữa hai lần chạy
  theo điểm. Báo nhóm trước khi làm.
- **Phải ghi T3 cho E3, E4, E13 hay E8 không?** Không. Script chấm chỉ đọc đúng các file trong `MATRIX`, nên file thừa bị bỏ
  qua; riêng E8 tuyệt đối không ghi T3.
