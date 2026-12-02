# Báo cáo Đóng góp Tuần 5 (TV3 — Transformer, E8 FinBERT, E9/E10 Leakage, W&B & ONNX)

Tài liệu này báo cáo trung thực hiện trạng và kết quả thực nghiệm (toàn bộ chỉ trên **tập validation `1,791` mẫu**, **tuyệt đối chưa chạy hay chạm tập test**) cho **5 nhiệm vụ Tuần 5 của TV3** theo `docs/WEEK5.md` trên nhánh `tv3/week5`.

> [!WARNING]
> 1. **INT8 Parity Fail (`E5_seed1_benchmark.json`):** `ONNX INT8` đạt latency `13.6939 ms` nhưng **`passed: false`** do `argmax_agreement = 0.948632 < 0.98` và `max_abs_logit_diff = 2.96965891 > 0.25`. Vì vậy **`onnx_fp32`** (`33.9219 ms`, `passed: true`) mới là định dạng đạt chuẩn triển khai.
> 2. **Provenance Colab (`working_tree_dirty: true`):** Các artifact GPU từ Colab (`NVIDIA L4`, commit `0f4f290ac7`) ghi nhận `working_tree_dirty: true` vì `data/download.py` chạm `results/downloads/fns.json`, notebook Colab lấy tạm manifest từ `origin/week4_tv1` và tự vá tạm `_LogitsWrapper` trong `scripts/export_onnx.py`. Tất cả bản vá cần thiết đã được đưa chuẩn vào repo và sửa notebook để các lần chạy sau luôn giữ `working_tree_dirty: false`.

---

## 1. Bảng Trạng thái 5 Nhiệm vụ Tuần 5 (`docs/WEEK5.md`)

| Mã việc | Nhiệm vụ | Bằng chứng đã xác minh | Ghi chú / Hạng mục còn lại | Trạng thái |
| :---: | :--- | :--- | :--- | :---: |
| **3.18** | **Sửa PR #24 (`tv3/week4 -> main`)** | PR #24 **đã được trưởng nhóm gộp vào `main`** (`fe10e0e`); `tv3/week5` đã gộp lại `origin/main` (`dc275f7`) và giữ đủ hai bên trong `MAP.md`. | Câu hỏi riêng về provenance 51 dòng `double100_tv2.csv` (ai gán, gán khi nào) do con người trả lời trực tiếp nếu cần, không suy đoán. | **Complete (PR #24 merged; human question left to author)** |
| **3.19** | **`E8` FinBERT (`ProsusAI/finbert`), 3 seeds** | `configs/E8.yaml` (copy `E5.yaml`, chỉ đổi `pretrained_name`), `ID2LABEL`/`LABEL2ID` chuẩn, `results/E8/seed{1,2,3}/{run.json,preds_validation.jsonl}`: **`0.8308 ± 0.0036`** (validation `1,791` mẫu; không chấm trên PhraseBank). | `working_tree_dirty: true` trên Colab L4 (`fns.json` thay đổi sau `data/download.py`). | **Complete (validation artifacts verified; dirty-flag caveat noted)** |
| **3.20** | **`E9_E5` & `E10_E5_{05,10,20}`, 3 seeds mỗi cấu hình** | `configs/E9_E5.yaml` (`random_split.jsonl`, `SHA-256: 1d598f73...`) $\to$ **`0.8260 ± 0.0061`**; `configs/E10_E5_{05,10,20}.yaml` + `results/E10_E5_{05,10,20}/seed{1,2,3}/` (`0.8042 / 0.8095 / 0.8121`) + `subgroup_summary.json` đã tính lại khớp `results/E5/` gốc (`0.7968 / 0.8053 / 0.8068`). | Cần lưu ý `working_tree_dirty: true` do lấy tạm manifest TV1 (`origin/week4_tv1`); PR #25 vẫn chưa gộp lên `main`. | **Complete (validation + subgroup tables verified against committed E5)** |
| **3.21** | **Opt-in W&B Logger cho Transformer** | `models/transformer.py` (`TransformerWandbLogger`, hỗ trợ cả `WANDB_MODE=online|offline` theo review PR #30 và `--wandb`, log `grad_norm/total` + từng tầng mỗi bước, histogram mỗi 50 bước, `reinit="finish_previous"`, chặn khóa văn bản) + unit test giả lập W&B. | Output Colab W&B offline `ch0l6ui2` chứng minh `wandb.init`, history sparklines (`epoch`, `grad_norm/embeddings`, `grad_norm/head`, `grad_norm/layer_0..5`) và summary cuối, nhưng file nhị phân `.wandb` không được đính kèm nên chưa kiểm tra trực tiếp `grad_hist/*` 50-step từ file offline (chỉ kiểm chứng qua mock unit test + code). | **Complete (code & mock tests; offline `.wandb` binary partial evidence)** |
| **3.22** | **Xuất ONNX & benchmark CPU latency** | `scripts/export_onnx.py` (đã vá `_LogitsWrapper`, thêm `onnx_artifact_size_mb` cộng `.onnx.data`, `recommend_deployment_format`, `--preprocess-int8`, `--int8-op-types`), `tests/test_export_onnx.py`, `results/onnx/E5_seed1_benchmark.json`: PyTorch `61.4212 ms`, ONNX FP32 `33.9219 ms` (`passed: true`), ONNX INT8 `13.6939 ms` (**`passed: false`**, `argmax_agreement = 0.948632`). | Cần báo rõ INT8 **chưa đạt ngưỡng parity (`0.98`)**; triển khai chỉ dùng `onnx_fp32` trừ khi chạy thử `--preprocess-int8 --int8-op-types MatMul` đạt parity sau này. | **Partially complete (benchmark & pipeline verified; INT8 fails parity gate)** |

---

## 2. Kết quả Thực nghiệm Tuần 5 trên Tập Validation (`1,791` mẫu)

### 2.1. Tổng hợp `E5` (Tuần 3 baseline) vs `E8`, `E9_E5`, `E10_E5_{05,10,20}`

| Thí nghiệm | Split / Thiết lập | Seed 1 | Seed 2 | Seed 3 | Mean ± SD (Val Macro-F1) | Bearish F1 | Neutral F1 | Bullish F1 | Mean Time (s) / Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E5`** *(mốc Tuần 3)* | `cluster_split` (sạch) | `0.7968` | `0.8053` | `0.8068` | **`0.8030 ± 0.0054`** | `0.7324` | `0.8915` | `0.7851` | `84.3 s` / `1.64 GB` |
| **`E8`** *(FinBERT)* | `cluster_split` (`ProsusAI/finbert`) | `0.8328` | `0.8330` | `0.8267` | **`0.8308 ± 0.0036`** | `0.7786` | `0.9073` | `0.8066` | `118.7 s` / `2.86 GB` |
| **`E9_E5`** *(Random Split)* | `random_split` (rò rỉ cận trùng tự nhiên) | `0.8253` | `0.8203` | `0.8323` | **`0.8260 ± 0.0061`** | `0.7632` | `0.9119` | `0.8028` | `69.0 s` / `1.65 GB` |
| **`E10_E5_05`** | `cluster_split` + 5% rò rỉ (`39` donors $\to$ `90` exposed) | `0.8060` | `0.8063` | `0.8003` | **`0.8042 ± 0.0034`** | `0.7452` | `0.8888` | `0.7785` | `64.5 s` / `1.65 GB` |
| **`E10_E5_10`** | `cluster_split` + 10% rò rỉ (`113` donors $\to$ `180` exposed) | `0.8132` | `0.8028` | `0.8125` | **`0.8095 ± 0.0058`** | `0.7457` | `0.8934` | `0.7895` | `66.4 s` / `1.65 GB` |
| **`E10_E5_20`** | `cluster_split` + 20% rò rỉ (`292` donors $\to$ `359` exposed) | `0.8136` | `0.8083` | `0.8145` | **`0.8121 ± 0.0034`** | `0.7453` | `0.8920` | `0.7991` | `66.3 s` / `1.65 GB` |

- **Đối chiếu ghép cặp `E8 - E5` (`evaluate.stats.compare`, `1,000` bootstrap trên `1,791` mẫu validation):**
  - Seed 1: `+0.0360` (`95% CI: [0.0174, 0.0517]`, Exact McNemar `p = 9.174e-05`)
  - Seed 2: `+0.0277` (`95% CI: [0.0094, 0.0448]`, Exact McNemar `p = 0.002518`)
  - Seed 3: `+0.0199` (`95% CI: [0.0040, 0.0398]`, Exact McNemar `p = 0.04498`)
  - $\to$ `ProsusAI/finbert` cải thiện có ý nghĩa thống kê trên validation FNS (`+2.78 pp` trung bình), đặc biệt ở `bearish` (`0.7324` $\to$ `0.7786`). *(Nhắc lại quy tắc `SPEC.md`: không đánh giá `E8` trên PhraseBank).*
- **`E9_E5` (`random_split`) vs `E5` (`cluster_split`):** Khác tập con đánh giá (`1,791` mẫu ngẫu nhiên vs `1,791` mẫu phân cụm), `E9_E5` đạt `0.8260 ± 0.0061` (cao hơn `E5` `+2.30 pp`), phù hợp với hiện tượng rò rỉ cận trùng tự nhiên train–validation (`138` cặp trong `data/splits/summary.json`).

### 2.2. Phân tích Phân nhóm `E10_E5_{05,10,20}` (Đã tính lại chuẩn theo `results/E5/` chính thức)

| Cấu hình | Toàn validation (`n=1,791`)<br>Leaked (`Δ vs E5`) | Nhóm lộ (`exposed`, `n=90/180/359`)<br>Base $\to$ Leaked (`Δ`) | Bản sao chính xác (`exact`, `n=39/113/292`)<br>Base $\to$ Leaked (`Δ`) | Gần trùng (`near_only`, `n=51/67/67`)<br>Base $\to$ Leaked (`Δ`) | Nhóm sạch (`clean`, `n=1,701/1,611/1,432`)<br>Base $\to$ Leaked (`Δ`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`E10_E5_05`** | `0.8042` (`+0.0012`) | `0.8283` $\to$ `0.9091` (**`+0.0808`**) | `0.8376` $\to$ `0.9482` (**`+0.1106`**) | `0.8191` $\to$ `0.8773` (`+0.0582`) | `0.8015` $\to$ `0.7982` (`-0.0034`) |
| **`E10_E5_10`** | `0.8095` (`+0.0065`) | `0.8076` $\to$ `0.8817` (**`+0.0741`**) | `0.8196` $\to$ `0.9235` (**`+0.1038`**) | `0.7888` $\to$ `0.8182` (`+0.0294`) | `0.8025` $\to$ `0.8016` (`-0.0008`) |
| **`E10_E5_20`** | `0.8121` (`+0.0092`) | `0.8338` $\to$ `0.9245` (**`+0.0907`**) | `0.8439` $\to$ `0.9441` (**`+0.1003`**) | `0.7888` $\to$ `0.8434` (`+0.0547`) | `0.7951` $\to$ `0.7844` (`-0.0107`) |

- **Kết luận khoa học rõ rệt:** Độ thổi phồng Macro-F1 khi rò rỉ validation tập trung hoàn toàn ở nhóm `exposed` (`+7.41` đến `+9.07 pp`), mạnh nhất ở `exact` (`+10.03` đến `+11.06 pp`, `p_McNemar = 0.0` cả 3 seeds ở mức 20%), trong khi nhóm `clean` không những không cải thiện mà giảm nhẹ ở mức 20% (`-1.07 pp`).
- *(Ghi chú đính chính dữ liệu:* Trong lúc chạy Colab, cell W&B demo trước đó đã ghi đè `results/E5/seed1/` tạm thời thành `0.7975` trước khi tính `subgroup_summary.json`. Trong repo này, `subgroup_summary.json` cả 3 mức đã được tính lại hoàn toàn bằng code đối chiếu với `results/E5/seed{1,2,3}/preds_validation.jsonl` gốc đã khóa = `0.7968 / 0.8053 / 0.8068`).*

---

## 3. Kết quả ONNX Export & Benchmark CPU (`results/onnx/E5_seed1_benchmark.json`)

Benchmark chạy trên `1,791` mẫu validation (parity) và batch-1 CPU latency (`num_threads = 1`, `warmup = 20`, `num_samples = 200`):

| Biến thể | Val Macro-F1 | Median CPU Latency | P95 Latency | Max \|Δ logit\| | Argmax Agreement | Parity Threshold (`passed`) | Ghi chú kích thước |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **PyTorch FP32 (CPU)** | `0.7975` | `61.4212 ms` | `77.0750 ms` | — | — | Baseline | Checkpoint trên Colab L4 run (`seed1` mới) |
| **ONNX FP32 (CPU)** | `0.7975` | `33.9219 ms` (**`1.81x`**) | `58.1331 ms` | `2.289e-05` | `1.000000` | **`true`** | `onnx_fp32_size_mb: 0.06` *(lỗi ghi nhận của PyTorch 2.x khi lưu weight ra sidecar `.onnx.data` ngoài; đã sửa bằng `onnx_artifact_size_mb` cho các lần sau)* |
| **ONNX INT8 (dynamic QInt8)** | `0.7957` | `13.6939 ms` (**`4.49x`**) | `24.3658 ms` | **`2.969659`** | **`0.948632`** | **`false`** | `64.112 MB`; `5.14%` mẫu validation bị lật nhãn dù Macro-F1 tổng chỉ giảm `0.18 pp` $\to$ **không đạt cổng parity** (`>= 0.98`) |

- Vì `argmax_agreement = 0.948632 < 0.98` và `max_abs_prob_diff = 0.769910`, `scripts/export_onnx.py` đã bổ sung `recommend_deployment_format()` luôn chọn **`onnx_fp32`** thay vì `onnx_int8` khi INT8 không qua parity, đồng thời bổ sung tùy chọn `--preprocess-int8 --int8-op-types MatMul` để thử giảm sai số lượng tử hóa nếu muốn dùng INT8 trong Sprint sau.
