# Hướng dẫn TV3 — việc phải xong trước khi chạy test (tuần 5 → 6)

Viết ngày 04/12/2026. Gold đã **khóa** (PR #36) và danh sách cấu hình đã chốt (`results/final_configs.md`, PR #37).
Tuần 6 chạy test **một lần**, nên mọi checkpoint Transformer phải sẵn sàng và sạch trước đó.
**Hạn: Chủ Nhật 06/12, tối.** Ai cũng chỉ dùng validation; **không ai chạy test** cho tới khi cả nhóm bắt đầu S4.

## Việc của bạn (theo thứ tự)

| # | Việc | Vì sao |
| --- | --- | --- |
| 1 | Cập nhật nhánh `tv3/week5` với `main` | `main` có gold khóa, manifest E10, logger W&B mới |
| 2 | Chuyển lần chạy E5, E7 cũ (dirty) sang thư mục lưu trữ | giữ lịch sử trung thực, không xóa |
| 3 | **Chạy lại E5, E7 từ commit sạch**, lưu checkpoint vào Google Drive | E5 là mốc RQ3; lần cũ `working_tree_dirty: true` |
| 4 | Kiểm tra checkpoint E6, E12; nếu mất thì chạy lại | test cần đúng trọng số của lần chạy validation |
| 5 | Chạy E8, E9_E5, E10_E5 (5/10/20%) | còn thiếu trong `results/final_configs.md` |
| 6 | Bật W&B (thầy yêu cầu), có gradient | log bên thứ ba cho mọi lần chạy |
| 7 | Đưa kết quả lên git, cập nhật PR #30 | để TV2 duyệt và gộp |

---

## 1. Cập nhật nhánh với `main` (trên máy bạn)

```powershell
git switch tv3/week5
git pull
git fetch origin
git merge origin/main
```

Nếu có xung đột (thường chỉ `MAP.md` hoặc `context/decisions.md`): **giữ cả hai bên**, chạy test, rồi commit.

```powershell
python -m unittest discover -s tests
git push
```

Phải có đủ trên nhánh: `labeling/gold_final.csv`, `results/E10/manifests/`, `train/wandb_log.py`.

## 2. Lưu trữ lần chạy E5, E7 cũ (không xóa)

```powershell
git mv results/E5 results/archive/E5_dirty_a53d388
git mv results/E7 results/archive/E7_dirty_a53d388
git commit -m "chore(tv3): archive dirty E5/E7 runs before clean rerun"
git push
```

Thêm một dòng vào `context/decisions.md`: *"04/12: chạy lại E5, E7 từ commit sạch vì lần chạy a53d388 bị dirty;
lần cũ giữ ở `results/archive/`; lần mới thay thế cho test."* (Commit + push trước khi chạy ở bước 3.)

## 3–5. Chạy trên Colab (một notebook, cùng một commit sạch)

**Trước khi chạy:** mọi thay đổi đã commit và push. Trên Colab **không sửa file nào** trong repo.

### Ô 1 — GPU, Drive, clone, dữ liệu, kiểm tra sạch

Colab Secrets: `GH_TOKEN` (token đọc repo, Contents: Read-only), `WANDB_API_KEY` (khóa W&B), bật Notebook access.

```python
import base64, os, subprocess, sys
from pathlib import Path
import torch
from google.colab import drive, userdata

assert torch.cuda.is_available(), "Runtime -> Change runtime type -> T4 GPU"
drive.mount("/content/drive")
CKPT = Path("/content/drive/MyDrive/fsdl_checkpoints")      # checkpoint lưu lâu dài
CKPT.mkdir(parents=True, exist_ok=True)

REPO, BRANCH = Path("/content/financial-sentiment-dl"), "tv3/week5"
if not REPO.exists():
    auth = base64.b64encode(f"x-access-token:{userdata.get('GH_TOKEN').strip()}".encode()).decode()
    env = {**os.environ, "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
           "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {auth}"}
    subprocess.run(["git", "clone", "-q", "-b", BRANCH, "https://github.com/thienandinh29/financial-sentiment-dl.git",
                    str(REPO)], env=env, check=True)
os.chdir(REPO); sys.path.insert(0, str(REPO))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.lock"], check=False)
subprocess.run([sys.executable, "data/download.py", "--only", "fns"], check=True)
subprocess.run(["git", "checkout", "--", "results/downloads"], check=True)
assert subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                      capture_output=True, text=True).stdout == "", "Cây làm việc không sạch"
COMMIT = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print("Commit sạch:", COMMIT)

try:
    os.environ["WANDB_API_KEY"] = userdata.get("WANDB_API_KEY").strip()
    os.environ["WANDB_MODE"] = "online"
except Exception:
    os.environ["WANDB_MODE"] = "disabled"
print("W&B:", os.environ["WANDB_MODE"])
```

### Ô 2 — hàm chạy (checkpoint vào Drive)

```python
import setuptools  # noqa: F401  Python 3.13 trên Colab không có distutils; wandb cần nó
import json, statistics, yaml
from models.transformer import run_transformer_experiment

def run(cfg_path):
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    run_transformer_experiment(cfg, results_dir="results", checkpoint_dir=str(CKPT))
    f1 = []
    for s in cfg["seeds"]:
        meta = json.loads(Path(f"results/{cfg['experiment']}/seed{s}/run.json").read_text(encoding="utf-8"))
        assert meta["working_tree_dirty"] is False and meta["commit"] == COMMIT
        assert (CKPT / cfg["experiment"] / f"seed{s}" / "best.pt").is_file()
        f1.append(meta["val_macro_f1"])
    print(cfg["experiment"], [round(x, 4) for x in f1], f"{statistics.mean(f1):.4f} ± {statistics.stdev(f1):.4f}")
```

> Nếu logger Transformer của bạn chỉ bật bằng cờ `--wandb`, sửa để nó **cũng bật khi `WANDB_MODE=online|offline`**
> (như `train/wandb_log.py`), và thêm `import setuptools` trước `import wandb`. Commit + push việc này **trước** khi chạy.

### Ô 3 — chạy lại E5, E7 sạch (bước 3)

```python
run("configs/E5.yaml")
run("configs/E7.yaml")
```

So với số cũ (E5 0,8030 ± 0,0054; E7 0,5913 ± 0,0023): ghi cả hai vào `context/decisions.md`. Số mới hơi khác là
bình thường; **dùng lần chạy mới cho test**, không chọn lần nào có điểm cao hơn.

### Ô 4 — E6, E12 (bước 4)

Nếu Drive **đã có** `fsdl_checkpoints/E6/seed{1,2,3}/best.pt` và `E12/...` **từ đúng lần chạy commit `1606687`**: bỏ qua ô này.
Nếu không còn (thường là vậy, vì lần trước lưu trong phiên Colab):

```python
run("configs/E12.yaml")
run("configs/E6.yaml")      # α = 0,7, T = 2 đã chốt trong config; KHÔNG dò lưới lại
```

Ghi vào `context/decisions.md`: "E6, E12 chạy lại để có checkpoint; số validation cũ/mới: …".

### Ô 5 — E8, E9_E5, E10_E5 (bước 5)

```python
run("configs/E8.yaml")
run("configs/E9_E5.yaml")
for level in ("05", "10", "20"):
    run(f"configs/E10_E5_{level}.yaml")   # tự kiểm tra SHA-256 của manifest
```

Sau đó chạy ô so sánh E10 với E5 (nhóm toàn bộ / lộ / sạch) đã có trong notebook tuần 5 của bạn.

### Ô 6 — đóng gói kết quả (không kèm checkpoint)

```python
import zipfile
from google.colab import files
exps = ["E5", "E7", "E6", "E12", "E8", "E9_E5", "E10_E5_05", "E10_E5_10", "E10_E5_20"]
zp = Path("/content/week5_tv3_results.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for e in exps:
        for p in sorted(Path("results", e).rglob("*")):
            if p.is_file() and p.suffix in (".json", ".jsonl", ".md"):
                z.write(p, arcname=str(p))
print(zp, "commit", COMMIT); files.download(str(zp))
```

## 7. Đưa kết quả lên git (trên máy bạn)

```powershell
git switch tv3/week5
git pull
# giải nén week5_tv3_results.zip vào thư mục gốc repo (ghi đè results/E5, E7, ...)
python -m unittest discover -s tests
git add results/E5 results/E7 results/E6 results/E12 results/E8 results/E9_E5 results/E10_E5_05 results/E10_E5_10 results/E10_E5_20 context/decisions.md
git commit -m "results(tv3): clean E5/E7 reruns, E8, E9_E5, E10_E5 on T4"
git push
```

Trên GitHub, mở PR #30: kiểm tra **base là `main`**, cập nhật mô tả (bảng Macro-F1, commit chạy, link W&B), rồi
báo TV2 duyệt. Cập nhật `results/final_configs.md` cột "Lần chạy validation" cho các thí nghiệm vừa chạy.

## Kiểm tra cuối (trước khi báo xong)

- [ ] Mọi `run.json` mới: `working_tree_dirty: false`, cùng một commit đã push, GPU Tesla T4
- [ ] Drive có `fsdl_checkpoints/{E5,E6,E7,E8,E12}/seed{1,2,3}/best.pt` (15 file)
- [ ] W&B project `financial-sentiment-dl` có các lần chạy mới, kèm biểu đồ gradient
- [ ] Không commit `checkpoints/`, `.onnx`, `data/raw/`, hay văn bản tiêu đề 2026
- [ ] Không chạy, không đọc tập test; không mở `labeling/gold_final.csv` (đã khóa)
- [ ] `python -m unittest discover -s tests` chạy qua
