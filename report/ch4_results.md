# Chương 4. Thiết lập thực nghiệm và kết quả

> **Bản cuối kỳ, cập nhật 15/12/2026.** Kết quả ba tập test ở mục 4.8 (chấm 15/12). Mục 4.2–4.7 là kết quả **validation**, giữ nguyên như trước khi có test.
> **Mọi số ngoài mục 4.8 là Macro-F1 trên validation** (1.791 tweet của
> `data/splits/cluster_split.jsonl`, SHA-256 `8c2c35ea…`), không phải test. Nguồn từng con số: `results/rq1_validation.md`,
> `results/rq2_validation.md`, `results/rq3_week4_contribution_report.md` và `results/*/run.json`.
> Các lần chạy Transformer (E5–E8, E9_E5, E10_E5) là lần chạy **sạch** trên Tesla T4, commit `c99ba93` (cập nhật 05/12);
> số E5, E7, E6, E12 khớp với lần chạy đầu. Số liệu E5–E10 lấy từ `results/E5` … `results/E10_E5_*` và
> `results/rq3_week5_contribution_report.md`.

## 4.1 Thiết lập

| Mục | Giá trị |
| --- | --- |
| Dữ liệu huấn luyện | Twitter Financial News Sentiment, chia theo cụm: 8.349 train, 1.791 validation, 1.791 test (chỉ dùng ở mục 4.8) |
| Tập test (chấm 15/12, mục 4.8) | T1 FNS trong miền (1.791); T2 tiêu đề 2026, 300 nhãn vàng khóa 04/12 (SHA-256 `637c9827…`); T3 Financial PhraseBank AllAgree |
| Độ đo | Macro-F1; F1 từng lớp; so sánh bằng paired bootstrap 1.000 lần (seed 1) và McNemar chính xác (`evaluate/stats.py`) |
| Seed | 1, 2, 3 cho mọi thí nghiệm (E0 và E11: một lần chạy) |
| Quy tắc | Một thay đổi mỗi thí nghiệm; từ điển, TF-IDF, ngưỡng chỉ fit trên train/validation; test chỉ chạy một lần |
| Môi trường | RNN/CNN (E1–E4, E13) chạy trên CPU; E2/E9/E10 chạy lại trên Colab T4 để so cùng phần cứng; Transformer trên Colab T4; `requirements.lock` ghim thư viện cho Python 3.11, phiên bản thực tế của từng lần chạy ghi trong `run.json` (mục 4.10) |
| Lưu vết | `run.json` mỗi lần chạy: commit, cây làm việc sạch hay không, config, seed, phiên bản thư viện, GPU, thời gian, đường cong theo epoch |

Các kết luận ở mục 4.2–4.7 là **tạm**, kết luận chính thức của RQ2 và RQ3 ở mục 4.8: validation đã được dùng để chọn epoch (early stopping) và $(T, \alpha)$ của E6,
nên điểm validation hơi lạc quan so với test.

## 4.2 RQ2 — kiến trúc BiLSTM (ablation)

Mỗi thí nghiệm copy cấu hình E2 và đổi đúng một yếu tố (`results/rq2_validation.md`).

| Thí nghiệm | Thay đổi so với E2 | Seed 1 | Seed 2 | Seed 3 | Trung bình ± độ lệch chuẩn |
| --- | --- | --- | --- | --- | --- |
| E0 | TF-IDF + hồi quy logistic (tham chiếu) | 0,7096 | — | — | 0,7096 |
| E1 | TextCNN thay BiLSTM-Attention | 0,7597 | 0,7535 | 0,7505 | 0,7546 ± 0,0047 |
| **E2** | — (BiLSTM-Attention, GloVe, weighted CE) | 0,7629 | 0,7658 | 0,7466 | **0,7584 ± 0,0103** |
| E3 | attention → max-pooling | 0,7512 | 0,7651 | 0,7547 | 0,7570 ± 0,0072 |
| E4 | GloVe → embedding ngẫu nhiên | 0,7161 | 0,6948 | 0,7075 | 0,7061 ± 0,0107 |
| E13 | weighted CE → focal loss (γ = 2) | 0,7571 | 0,7604 | 0,7438 | 0,7538 ± 0,0088 |

Chênh lệch ghép cặp theo seed so với E2 (CI 95% bootstrap):

| So sánh | Seed 1 | Seed 2 | Seed 3 | CI cả ba seed loại trừ 0? |
| --- | --- | --- | --- | --- |
| E3 − E2 | −0,0117 [−0,0268; 0,0044] | −0,0006 [−0,0119; 0,0121] | +0,0080 [−0,0047; 0,0204] | Không |
| E4 − E2 | −0,0468 [−0,0670; −0,0255] | −0,0710 [−0,0947; −0,0490] | −0,0392 [−0,0607; −0,0182] | **Có (âm)** |
| E13 − E2 | −0,0058 [−0,0209; 0,0092] | −0,0054 [−0,0184; 0,0085] | −0,0028 [−0,0162; 0,0114] | Không |

**Kết quả tạm:**

- **GloVe là yếu tố quan trọng nhất.** Bỏ GloVe giảm khoảng 0,05 Macro-F1, CI của cả ba seed nằm dưới 0; không có GloVe, BiLSTM-Attention (E4, 0,7061) chỉ ngang TF-IDF + hồi quy logistic (E0, 0,7096).
- **Attention chưa cho thấy lợi ích** trên câu ngắn như tweet: E3 gần bằng E2, dấu chênh đổi theo seed. McNemar có p < 0,05 ở seed 1 và 3 nhưng ngược chiều nhau: hai mô hình sai ở các tweet khác nhau.
- **Focal loss không giúp**, kể cả lớp thiểu số `bearish` (F1 trung bình 0,657 so với 0,675 của E2).
- **E1 − E2 chưa có kiểm định ghép cặp.** Hiệu trung bình 0,004 nhỏ hơn độ lệch chuẩn của E2 (0,010), nên chưa thể nói CNN hay BiLSTM tốt hơn.
- Giả thuyết RQ2 được xác nhận cho GloVe, **không** được xác nhận cho attention và focal loss ở mức validation. **Trên test, kết quả GloVe không còn đạt tiêu chí ba seed (mục 4.8).**

Lưu ý E2 seed 1 đạt tốt nhất ở epoch 18 trong giới hạn `max_epochs: 20`, nên giới hạn này có thể đã cắt sớm; nếu tăng, phải đổi cho mọi thí nghiệm RQ2 cùng lúc và ghi vào `context/decisions.md`.

## 4.3 RQ1 — rò rỉ dữ liệu (BiLSTM-Attention)

Các lần chạy này trên **Colab T4**, commit `dc275f7` và `60f0369` (cây sạch). E2 chạy lại trên GPU làm mốc vì điểm GPU và CPU
lệch khoảng 0,007 (E2 CPU 0,7584 ± 0,0103, GPU 0,7655 ± 0,0170); mọi so sánh RQ1 dùng cùng GPU.

**E9: split ngẫu nhiên so với split theo cụm.** "Lộ" ở E9 = ID validation có ít nhất một cạnh gần trùng trực tiếp đã lưu (Jaccard ≥ 0,75 **hoặc** cosine ≥ 0,92) tới một ID trong train. E10 dùng định nghĩa hẹp hơn (bản sao chính xác hoặc cạnh cosine ≥ 0,92, mục 3.3), nên số ID lộ của hai thí nghiệm không so trực tiếp được.

| | Split | ID validation lộ | Seed 1 | Seed 2 | Seed 3 | Trung bình ± độ lệch chuẩn |
| --- | --- | --- | --- | --- | --- | --- |
| E2 (GPU) | theo cụm | 0 / 1.791 | 0,7499 | 0,7836 | 0,7629 | 0,7655 ± 0,0170 |
| E9_E2 | ngẫu nhiên | 91 / 1.791 (5,1%) | 0,7748 | 0,7746 | 0,7726 | 0,7740 ± 0,0012 |

Split theo cụm đạt mục đích **theo các cạnh đã phát hiện** (0 ID lộ; split ngẫu nhiên lộ 5,1%). Điều này không có nghĩa là không còn tin gần trùng giữa các tập: trong mẫu kiểm tay, 5 trong 71 cặp được đánh dấu gần trùng nằm ở hai tập khác nhau (cosine 0,86–0,91, dưới ngưỡng 0,92; mục 3.2). E9 cao hơn E2 khoảng 0,009, **nhỏ hơn dao động giữa các seed của E2**, nên chưa thể nói rò rỉ ở mức 5% làm phồng điểm tổng. Trong chính E9, nhóm lộ (91 ID) có Macro-F1 0,80–0,88, cao hơn nhóm sạch (0,77) ở cả ba seed; đây là tương quan, vì nhóm lộ có thể vốn dễ hơn.

**E10: rò rỉ có kiểm soát** (thêm ID validation vào train, cùng validation với E2, so ghép cặp theo seed).

| Mức | ID validation lộ | Seed 1 | Seed 2 | Seed 3 | Trung bình ± độ lệch chuẩn |
| --- | --- | --- | --- | --- | --- |
| 0% (E2) | 0 | 0,7499 | 0,7836 | 0,7629 | 0,7655 ± 0,0170 |
| 5% | 90 | 0,7544 | 0,7629 | 0,7653 | 0,7608 ± 0,0057 |
| 10% | 180 | 0,7682 | 0,7874 | 0,7875 | 0,7810 ± 0,0111 |
| 20% | 359 | 0,8053 | 0,7974 | 0,7989 | 0,8005 ± 0,0042 |

Chênh E10 20% − E2 trên toàn validation: +0,0554 [+0,0385; +0,0738], +0,0139 [−0,0037; +0,0330], +0,0360 [+0,0165; +0,0542] (seed 1, 2, 3).
Trên **nhóm ID bị lộ** ở mức 20% chênh là +0,12 đến +0,18 và CI của cả ba seed đều trên 0; trên **nhóm sạch** chênh gần 0 và đổi dấu theo seed.

**Kết quả tạm RQ1 (BiLSTM):**

- Rò rỉ làm phồng điểm đúng ở những tin bị lộ (bản sao chính xác mạnh nhất: +0,13 đến +0,20 ở mức 20%), không giúp mô hình học tốt hơn nói chung.
- Điểm tổng tăng theo mức rò rỉ (0,7655 → 0,7608 → 0,7810 → 0,8005), **nhưng chưa đơn điệu** (5% thấp hơn 0%) và CI của chênh 0% → 20% chứa 0 ở seed 2. Theo tiêu chí đã định (CI của cả ba seed), giả thuyết RQ1 **chưa được xác nhận hoàn toàn** trên điểm tổng.
- Mức 5% (90 ID lộ) quá nhỏ để cho kết quả ổn định giữa các seed.
### RQ1 với DistilBERT (E9_E5, E10_E5)

Cùng quy trình với BiLSTM; Colab T4, commit sạch `c99ba93`, 3 seed. Mốc là E5 (DistilBERT, split theo cụm, 0% lộ).

| Mức | ID validation lộ | Seed 1 | Seed 2 | Seed 3 | Trung bình ± độ lệch chuẩn |
| --- | --- | --- | --- | --- | --- |
| 0% (E5) | 0 | 0,7968 | 0,8053 | 0,8068 | 0,8030 ± 0,0054 |
| 5% | 90 | 0,8029 | 0,8076 | 0,8043 | 0,8050 ± 0,0024 |
| 10% | 180 | 0,8103 | 0,8124 | 0,8138 | 0,8122 ± 0,0018 |
| 20% | 359 | 0,8185 | 0,8241 | 0,8110 | 0,8179 ± 0,0066 |
| E9_E5 (split ngẫu nhiên) | 91 | 0,8309 | 0,8253 | 0,8376 | 0,8313 ± 0,0062 |

Chênh Macro-F1 (E10_E5 − E5), ghép cặp theo seed, CI 95% bootstrap:

| Mức | Nhóm | Seed 1 | Seed 2 | Seed 3 |
| --- | --- | --- | --- | --- |
| 5% | toàn bộ | +0,0061 [−0,0062; +0,0169] | +0,0023 [−0,0100; +0,0145] | −0,0025 [−0,0135; +0,0094] |
| 5% | lộ (90) | +0,0520 [+0,0003; +0,1181] | +0,0938 [+0,0285; +0,1751] | +0,0822 [+0,0113; +0,1712] |
| 10% | toàn bộ | +0,0135 [+0,0011; +0,0256] | +0,0071 [−0,0044; +0,0199] | +0,0070 [−0,0064; +0,0203] |
| 10% | lộ (180) | +0,0872 [+0,0421; +0,1437] | +0,1000 [+0,0463; +0,1612] | +0,1181 [+0,0633; +0,1817] |
| 20% | toàn bộ | +0,0216 [+0,0095; +0,0338] | +0,0188 [+0,0050; +0,0329] | +0,0042 [−0,0086; +0,0171] |
| 20% | lộ (359) | +0,1047 [+0,0651; +0,1452] | +0,1100 [+0,0721; +0,1516] | +0,0966 [+0,0609; +0,1350] |
| 20% | sạch (1.432) | +0,0012 [−0,0103; +0,0139] | −0,0033 [−0,0173; +0,0113] | −0,0182 [−0,0308; −0,0055] |

**Kết quả tạm RQ1 (DistilBERT):**

- **Điểm tổng tăng đơn điệu theo mức rò rỉ** (0,8030 → 0,8050 → 0,8122 → 0,8179), nhưng mức tăng nhỏ (+0,015 ở 20%) và CI của chênh 0% → 20% chứa 0 ở seed 3. Theo tiêu chí ba seed, giả thuyết RQ1 **chưa được xác nhận hoàn toàn** trên điểm tổng, như với BiLSTM.
- **Trên tin bị lộ, hiệu ứng rõ ở cả ba mức:** +0,05 đến +0,12, CI của cả ba seed trên 0 (kể cả mức 5%). Tin sạch gần như không đổi (seed 3 ở 20% giảm 0,018, CI dưới 0).
- **Mức tăng trung bình của BiLSTM lớn hơn DistilBERT:** ở mức 20%, điểm tổng tăng +0,035 so với +0,015, và trên tin bị lộ +0,157 so với +0,104. Nhóm **chưa kiểm định trực tiếp** hiệu của hai mức tăng; theo từng seed, hiệu này là +0,034, −0,005 và +0,032, tức seed 2 đảo chiều. Hai mốc cũng khác nhau (E2 0,7655, E5 0,8030) và E2 dao động giữa seed nhiều hơn. Vì vậy chỉ nói được "BiLSTM tăng nhiều hơn trung bình trong thiết lập này", chưa kết luận được mô hình nào nhạy hơn.
- **E9_E5 (0,8313) cao hơn E5 khoảng 0,028**, lớn hơn mức E9_E2 hơn E2 (0,009). Nhưng hai lần chạy chấm trên **hai validation khác nhau** (split ngẫu nhiên và split theo cụm), và rò rỉ 5% cố ý ở E10_E5 chỉ tăng +0,002, nên chưa thể quy mức chênh E9 cho rò rỉ.

## 4.4 RQ3 — Transformer và chưng cất nhãn LLM

| Thí nghiệm | Mô tả | Tham số huấn luyện | Macro-F1 validation (3 seed) | Bearish F1 | Neutral F1 | Bullish F1 |
| --- | --- | --- | --- | --- | --- | --- |
| E0 | TF-IDF + LR | — | 0,7096 (1 seed) | — | — | — |
| E11 (P2) | Qwen2.5-7B 4-bit zero-shot (1 lần) | 0 | 0,7934 | 0,7535 | 0,8696 | 0,7572 |
| E7 | DistilBERT đóng băng encoder | 592.899 (0,89%) | 0,5913 ± 0,0023 | 0,4402 | 0,8022 | 0,5315 |
| **E5** | DistilBERT tinh chỉnh toàn bộ (mốc) | 66.955.779 | **0,8030 ± 0,0054** | 0,7324 | 0,8915 | 0,7851 |
| E12 | E5 + 1.409 nhãn cứng `argmax(P2)` | 66.955.779 | 0,8089 ± 0,0080 | 0,7391 | 0,8932 | 0,7943 |
| E6 | E5 + nhãn mềm P2 (T* = 2, α* = 0,7) | 66.955.779 | 0,8051 ± 0,0060 | 0,7286 | 0,8904 | 0,7964 |
| **E8** | FinBERT tinh chỉnh toàn bộ (thay DistilBERT) | 109.484.547 | **0,8352 ± 0,0027** | 0,7861 | 0,9080 | 0,8116 |

Tất cả chạy từ commit sạch `c99ba93` trên Tesla T4 (`working_tree_dirty: false`); E5, E7, E6, E12 chạy lại và khớp lần chạy đầu
(bản `a53d388` có cây làm việc thay đổi nay nằm ở `results/archive/`). $(T^*, \alpha^*)$ chọn bằng lưới 9 tổ hợp trên seed 1; điểm seed 1 của E6 (0,8072) lạc quan vì chọn mẫu, trung bình hai seed còn lại là 0,8041 ± 0,0081.

**E8 − E5** (ghép cặp theo seed, CI 95%): +0,0390 [+0,0208; +0,0566], +0,0270 [+0,0104; +0,0440], +0,0307 [+0,0151; +0,0492]. CI của cả ba seed đều trên 0.

**Kết quả tạm (validation, trong miền):**

- **Tinh chỉnh toàn bộ là thiết yếu:** đóng băng encoder (E7) làm Macro-F1 giảm 0,21, thấp hơn cả E0.
- **FinBERT (E8) là mô hình tốt nhất trên validation, nhưng lợi thế này không lặp lại trên test (mục 4.8)** (0,8352), hơn E5 khoảng 0,03 với CI cả ba seed trên 0; hơn nhiều nhất ở lớp `bearish` (0,7324 → 0,7861). FinBERT đã được tiền huấn luyện trên văn bản tài chính, nên (theo `SPEC.md`) E8 không được đánh giá trên PhraseBank (T3) vì có thể đã gặp dữ liệu này.
- **DistilBERT tinh chỉnh hơn BiLSTM khoảng 0,04** (E5 0,8030 so với E2 0,7584 trên CPU; 0,7655 trên GPU) với chi phí tính toán lớn hơn nhiều (xem 4.6).
- **E12, E6 chỉ hơn E5 dưới 0,006**, trong phạm vi dao động giữa seed; CI ghép cặp hầu hết chứa 0 (chỉ E12 seed 2 vượt E5 seed 2, CI [+0,00002; +0,0241]). Trên validation, nhãn mềm (E6) **không** hơn nhãn cứng (E12): 0,8051 so với 0,8089.
- Phần "suy giảm trên tiêu đề 2026" và "E6 hơn E12 trên 2026" không trả lời được bằng validation; xem mục 4.8.
- E11 (LLM zero-shot, 0,7934) cao hơn BiLSTM và gần DistilBERT, mà không huấn luyện.

## 4.5 Đường cong huấn luyện

Hình sinh bằng `python scripts/plot_curves.py ...` từ trường `history` trong `run.json`; đường nét đứt đánh dấu epoch tốt nhất mỗi seed.

| Thí nghiệm | Hình |
| --- | --- |
| E1 TextCNN | ![E1](../results/figures/curves_E1.png) |
| E2 BiLSTM-Attention (GPU) | ![E2](../results/figures/curves_E2.png) |
| E4 embedding ngẫu nhiên | ![E4](../results/figures/curves_E4.png) |
| E5 DistilBERT | ![E5](../results/figures/curves_E5.png) |
| E6 chưng cất nhãn mềm | ![E6](../results/figures/curves_E6.png) |
| E8 FinBERT | ![E8](../results/figures/curves_E8.png) |
| E10_E5 mức 20% | ![E10_E5_20](../results/figures/curves_E10_E5_20.png) |

Quan sát: loss validation của BiLSTM (E2) đạt cực tiểu quanh epoch 4–5 rồi tăng trong khi loss train tiếp tục giảm, dấu hiệu quá khớp; Macro-F1 validation vẫn dao động và đạt đỉnh muộn hơn, nên early stopping theo Macro-F1 (không theo loss) chọn epoch muộn hơn cực tiểu loss. DistilBERT hội tụ chỉ sau 3–4 epoch. Các hình còn lại (E3, E7, E9, E10, E12, E13) trong `results/figures/`. Nhật ký huấn luyện đầy đủ (67 lần chạy, 493 dòng theo epoch:
loss train, loss validation, Macro-F1, thời gian) ở `results/training_log.xlsx` và `results/training_log.md`, sinh từ các `run.json`.

## 4.6 Chi phí tính toán

| Mô hình | Thiết bị | Thời gian trung bình mỗi seed | Ghi chú |
| --- | --- | --- | --- |
| E1 TextCNN | CPU (laptop) | ~65 giây | |
| E2 BiLSTM-Attention | CPU / Colab T4 | ~410 giây / ~54 giây | Cùng mô hình, cùng seed |
| E3, E13 | CPU | ~435–445 giây | |
| E4 | CPU | ~214 giây | |
| E5 DistilBERT | Colab T4 | ~92 giây (3–4 epoch) | 66,96 triệu tham số |
| E7 (đóng băng) | Colab T4 | ~39 giây | 0,59 triệu tham số huấn luyện |
| E6, E12 | Colab T4 | ~101–106 giây | Thêm 1.409 tiêu đề |
| E8 FinBERT | Colab T4 | ~168 giây | 109,48 triệu tham số |
| E11 + nhãn mềm | Colab T4 | ~10,5 phút để chấm 1.409 tiêu đề | Qwen2.5-7B 4-bit |

**ONNX (E5, seed 1, đo lại ngày 16/12 từ commit sạch `090b0e7`, `results/onnx/E5_seed1_benchmark.json`):** đo trên CPU laptop
Intel Core i3-7020U, 1 luồng, batch 1, 20 lần khởi động và 200 tiêu đề validation. Bản FP32 qua kiểm tra khớp với PyTorch
(độ đồng thuận argmax 1,0; sai lệch logit tối đa 1,8·10⁻⁵; Macro-F1 validation 0,7968, bằng PyTorch), trung vị 86,94 ms so với 157,58 ms của PyTorch
(nhanh gấp ~1,81 lần). Bản INT8 nhỏ hơn (64 MB so với 255 MB) và nhanh hơn (71,39 ms) nhưng độ đồng thuận argmax chỉ 0,9492, dưới ngưỡng 0,98,
nên **không đạt**; định dạng khuyến nghị vẫn là ONNX FP32. Độ trễ dao động lớn trên máy này (p95 gần gấp đôi trung vị), nên chỉ so sánh tương đối
giữa ba định dạng trong cùng lần đo; số ms tuyệt đối phụ thuộc CPU. Lần đo cũ ngày 02/12 (cây làm việc có thay đổi) đã được thay thế.
Demo Gradio (`app/demo.py`) chạy trên CPU, nhận một tiêu đề tiếng Anh và so sánh cạnh nhau xác suất ba lớp từ checkpoint seed 1 của TextCNN, BiLSTM-Attention,
DistilBERT và FinBERT; chỉ nạp checkpoint khớp SHA-256 với mô hình đã chấm test. FastAPI + Docker: **đã cắt** ngày 14/12 (`context/decisions.md`).

## 4.7 Độ bền trước nhiễu (robustness, validation)

Mỗi checkpoint đã chốt được chấm lại trên 1.791 tweet validation sau một phép biến đổi văn bản (`evaluate/robustness.py`, seed
biến đổi 1): `typo` (mỗi từ thường từ 4 chữ cái bị viết sai với xác suất 0,15, giữ URL và mã; 65% tiêu đề bị đổi), `ticker` (thay mỗi mã cổ phiếu bằng một mã khác; 15% tiêu đề có mã),
`upper` / `lower` (đổi toàn bộ chữ hoa/thường). Mức sụt $D(m,k)$ = Macro-F1(biến đổi) − Macro-F1(sạch); CI 95% bằng paired bootstrap
1.000 lần. Kế hoạch so sánh viết trước ngày 10/12, trước khi có số Transformer (`context/decisions.md`). RNN/CNN chấm trên CPU từ
checkpoint của các lần chạy CPU (`af1fd64`, `277fc66`, `07d1606`); Transformer chấm trên Tesla T4, commit `ca5b9a7`. Nguồn:
`results/robustness/<E>_validation.json`.

| Mô hình | Macro-F1 sạch | `typo` | `ticker` | `upper` | `lower` |
| --- | --- | --- | --- | --- | --- |
| E1 TextCNN | 0,7546 | −0,0363 (3/3) | 0,0000 | −0,0012 | +0,0005 |
| E2 BiLSTM-Attention | 0,7584 | −0,0370 (3/3) | 0,0000 | −0,0006 | +0,0002 |
| E3 max-pooling | 0,7570 | −0,0323 (3/3) | 0,0000 | −0,0005 | +0,0006 |
| E4 embedding ngẫu nhiên | 0,7061 | −0,0388 (3/3) | 0,0000 | −0,0009 | −0,0012 |
| E13 focal loss | 0,7538 | −0,0376 (3/3) | 0,0000 | 0,0000 | 0,0000 |
| E5 DistilBERT | 0,8030 | −0,0355 (3/3) | −0,0020 | 0,0000 | 0,0000 |
| E6 nhãn mềm | 0,8051 | −0,0283 (3/3) | −0,0018 | 0,0000 | 0,0000 |
| E7 đóng băng | 0,5913 | −0,0161 (2/3) | −0,0009 | 0,0000 | 0,0000 |
| E8 FinBERT | 0,8352 | −0,0352 (3/3) | 0,0000 | 0,0000 | 0,0000 |
| E12 nhãn cứng | 0,8089 | −0,0328 (3/3) | −0,0005 | 0,0000 | 0,0000 |

Mỗi ô là mức sụt trung bình 3 seed; trong ngoặc là số seed có CI 95% không chứa 0 (ô không ghi: 0/3).

**So sánh chính (định trước), mức sụt ghép cặp theo seed** (`results/robustness/compare_*.json`):

| So sánh | Biến đổi | Seed 1 | Seed 2 | Seed 3 | Khác biệt (CI cả ba seed loại trừ 0)? |
| --- | --- | --- | --- | --- | --- |
| E5 − E2 | `typo` | +0,0042 [−0,0171; +0,0236] | +0,0039 [−0,0138; +0,0214] | −0,0034 [−0,0202; +0,0148] | Không |
| E5 − E2 | `ticker` | −0,0018 [−0,0074; +0,0033] | −0,0018 [−0,0063; +0,0024] | −0,0023 [−0,0073; +0,0025] | Không |
| E8 − E5 | `typo` | +0,0034 [−0,0116; +0,0191] | −0,0031 [−0,0183; +0,0126] | +0,0006 [−0,0148; +0,0154] | Không |

So sánh E11 − E5 chỉ làm nếu chạy E11 trên dữ liệu biến đổi; E11 không được chạy, nên không có so sánh này.

**Kết quả (validation):**

- **Lỗi chính tả làm mọi mô hình huấn luyện đầy đủ sụt khoảng 0,03–0,04 Macro-F1**, CI loại trừ 0 ở cả ba seed. E7 (encoder đóng băng) sụt ít hơn (−0,016) nhưng điểm sạch của nó đã thấp.
- **Không mô hình nào bền hơn mô hình nào một cách đáng tin:** cả ba so sánh định trước đều có CI chứa 0. Tokenizer từ con của DistilBERT không giúp chống lỗi chính tả so với BiLSTM + GloVe, và tiền huấn luyện miền tài chính (E8) cũng không.
- **Đổi mã cổ phiếu gần như không ảnh hưởng:** bằng 0 với RNN/CNN theo thiết kế (mọi mã thành `<ticker>`), dưới 0,002 với Transformer.
- **Chữ hoa/thường:** bằng 0 với Transformer (mô hình `uncased`), |Δ| ≤ 0,0012 với RNN/CNN.
- Các so sánh E1/E3/E4/E13 − E2 trên `typo` được viết **sau khi** đã thấy mức sụt RNN, nên chỉ mô tả (bảng trên), không dùng làm kết luận.

## 4.8 Kết quả trên ba tập test

Chấm ngày 15/12/2026 bằng `evaluate/run_test.py` từ commit sạch `dc2623e` (bản ghi `results/test/RUN_ONCE.json`). Mô hình, tập test và
so sánh đã chốt trước trong `results/final_configs.md`; SHA-256 của 75 tệp dự đoán, split và nhãn vàng khớp bản đã khóa. Nguồn số
liệu: `results/test/test_scores.json`.

| Thí nghiệm | T1 FNS (1.791) | T2 tiêu đề 2026 (300) | T3 PhraseBank AllAgree (2.264) |
| --- | --- | --- | --- |
| E0 TF-IDF + LR (1 lần) | 0,7065 | 0,5713 | 0,6757 |
| E1 TextCNN | 0,7464 ± 0,0079 | 0,5518 ± 0,0202 | 0,6647 ± 0,0106 |
| E2 BiLSTM-Attention | 0,7444 ± 0,0044 | 0,5614 ± 0,0311 | 0,6984 ± 0,0303 |
| E3 max-pooling | 0,7459 ± 0,0106 | — | — |
| E4 embedding ngẫu nhiên | 0,7060 ± 0,0184 | — | — |
| E13 focal loss | 0,7530 ± 0,0145 | — | — |
| E5 DistilBERT | 0,8194 ± 0,0049 | 0,6256 ± 0,0083 | 0,8355 ± 0,0069 |
| E6 nhãn mềm | 0,8181 ± 0,0042 | 0,6225 ± 0,0207 | 0,8470 ± 0,0031 |
| E7 đóng băng | 0,5903 ± 0,0040 | 0,5287 ± 0,0164 | 0,6429 ± 0,0167 |
| E8 FinBERT | 0,8155 ± 0,0009 | 0,6225 ± 0,0052 | — (đã học PhraseBank) |
| E11 Qwen zero-shot (1 lần) | 0,7753 | 0,6021 | 0,8942 |
| E12 nhãn cứng | 0,8191 ± 0,0044 | 0,6229 ± 0,0330 | 0,8416 ± 0,0088 |

Macro-F1 trung bình ± độ lệch chuẩn 3 seed; "—" = không chạy theo `final_configs.md`. Phân bố nhãn (bearish/neutral/bullish): T1 269/1.162/360,
T2 71/143/86, T3 303/1.391/570.

**So sánh định trước:** hiệu Macro-F1 và CI 95% (bootstrap 1.000 lần; ghép cặp trong cùng tập, độc lập cho T1 − T2). Chỉ coi là khác khi CI
của cả ba seed loại trừ 0. McNemar từng seed ở `results/test/test_results.md`.

| So sánh | Seed 1 | Seed 2 | Seed 3 | CI cả ba seed loại trừ 0? |
| --- | --- | --- | --- | --- |
| E1 − E2 (T1) | +0,0079 [−0,0105; +0,0261] | +0,0031 [−0,0124; +0,0180] | −0,0051 [−0,0237; +0,0124] | Không (0/3) |
| E3 − E2 (T1) | −0,0067 [−0,0217; +0,0086] | +0,0061 [−0,0049; +0,0170] | +0,0051 [−0,0086; +0,0179] | Không (0/3) |
| E4 − E2 (T1) | −0,0146 [−0,0353; +0,0059] | −0,0579 [−0,0810; −0,0347] | −0,0426 [−0,0662; −0,0201] | Không (2/3) |
| E13 − E2 (T1) | +0,0020 [−0,0149; +0,0175] | +0,0203 [+0,0080; +0,0336] | +0,0036 [−0,0125; +0,0202] | Không (1/3) |
| E12 − E5 (T1) | −0,0108 [−0,0235; +0,0023] | +0,0073 [−0,0062; +0,0191] | +0,0025 [−0,0088; +0,0138] | Không (0/3) |
| E6 − E5 (T1) | −0,0114 [−0,0239; +0,0019] | +0,0063 [−0,0069; +0,0190] | +0,0014 [−0,0095; +0,0122] | Không (0/3) |
| E6 − E12 (T1) | −0,0006 [−0,0105; +0,0092] | −0,0010 [−0,0118; +0,0090] | −0,0011 [−0,0111; +0,0086] | Không (0/3) |
| E7 − E5 (T1) | −0,2371 [−0,2651; −0,2081] | −0,2272 [−0,2543; −0,1997] | −0,2230 [−0,2494; −0,1956] | **Có** |
| E8 − E5 (T1) | −0,0084 [−0,0261; +0,0086] | −0,0001 [−0,0194; +0,0195] | −0,0033 [−0,0214; +0,0144] | Không (0/3) |
| E12 − E5 (T2) | +0,0278 [−0,0040; +0,0599] | −0,0237 [−0,0619; +0,0144] | −0,0120 [−0,0447; +0,0194] | Không (0/3) |
| E6 − E5 (T2) | −0,0106 [−0,0455; +0,0243] | −0,0126 [−0,0584; +0,0301] | +0,0138 [−0,0250; +0,0549] | Không (0/3) |
| E6 − E12 (T2) | −0,0384 [−0,0701; −0,0099] | +0,0111 [−0,0253; +0,0494] | +0,0258 [−0,0014; +0,0560] | Không (1/3) |
| E7 − E5 (T2) | −0,0850 [−0,1531; −0,0126] | −0,0872 [−0,1591; −0,0162] | −0,1184 [−0,1792; −0,0486] | **Có** |
| E8 − E5 (T2) | −0,0021 [−0,0491; +0,0429] | +0,0016 [−0,0421; +0,0493] | −0,0087 [−0,0574; +0,0386] | Không (0/3) |
| E2 (T1 − T2) | +0,2134 [+0,1462; +0,2819] | +0,1824 [+0,1125; +0,2517] | +0,1533 [+0,0882; +0,2220] | **Có** |
| E5 (T1 − T2) | +0,1949 [+0,1352; +0,2620] | +0,1993 [+0,1352; +0,2693] | +0,1872 [+0,1278; +0,2578] | **Có** |

![Chênh lệch Macro-F1 và CI 95%](figures/test_ci.png)

*Hình 4.1. Mười sáu so sánh định trước trên test, mỗi vạch là CI 95% của một seed. Hiệu T1 − T2 trong bảng được vẽ ngược dấu (T2 − T1) để mức giảm nằm bên trái. Hai khung dùng hai thang đo khác nhau.*

**RQ2 — kiến trúc (T1):**

- **GloVe: không đạt tiêu chí ba seed.** Bỏ GloVe (E4) vẫn giảm trung bình 0,038 và CI dưới 0 ở seed 2 và 3, nhưng CI của seed 1 chứa 0. Trên validation cả ba seed đều đạt; kết luận chính thức theo test là **chưa xác nhận**, dù chiều giảm giống nhau ở cả ba seed.
- **Attention: không có khác biệt đáng tin.** E3 − E2 đổi dấu theo seed, CI đều chứa 0.
- **Focal loss: chưa đủ bằng chứng.** Giả thuyết ban đầu của E13 là cải thiện F1 lớp `bearish`, và danh sách so sánh đã khóa (`results/final_configs.md`, 05/12) ghi "E13 − E2 (F1 lớp bearish cho E13)". Tuy nhiên, quy trình chấm đã triển khai (`evaluate/run_test.py`) chỉ tính CI cho chênh lệch Macro-F1 (chỉ seed 2 có CI trên 0). Chênh F1 `bearish` (+0,0205; +0,0282; −0,0232 theo seed 1, 2, 3) chỉ được báo cáo ở mức mô tả và không nhất quán. Do đó nghiên cứu **chưa đủ bằng chứng thống kê** để xác nhận giả thuyết cải thiện F1 lớp `bearish`; nhóm không định nghĩa lại giao thức đã khóa sau khi xem kết quả.
- **TextCNN và BiLSTM-Attention:** không có khác biệt đáng tin.

**RQ3 — ngoài phân phối:**

- **Suy giảm trên tiêu đề 2026 được xác nhận.** Từ T1 sang T2, E2 giảm 0,15–0,21 và E5 giảm 0,19–0,20 Macro-F1, CI của cả ba seed trên 0. Mức giảm gồm cả khác biệt nguồn/văn phong, thời gian, cách gán nhãn và phân bố nhãn; không tách riêng được từng phần.
- **Nhãn mềm không hơn nhãn cứng.** E6 − E12 trên T2 đổi dấu theo seed (seed 1 còn thấp hơn, CI dưới 0); trên T1 gần bằng 0. E6 và E12 cũng không hơn E5. Theo tiêu chí đã định, vế chưng cất của giả thuyết RQ3 **bị bác bỏ**.
- **FinBERT không hơn DistilBERT trên test:** CI của E8 − E5 chứa 0 ở cả ba seed trên T1 và T2, trái với validation (+0,03).
- **Đóng băng encoder (E7) kém hơn E5** trên cả T1 và T2.

Các nhận xét sau chỉ mô tả, không thuộc so sánh định trước: DistilBERT có điểm trung bình cao hơn BiLSTM trên cả ba tập; E11 đạt điểm cao nhất
trên T3 (0,8942), nhưng không loại trừ được khả năng Qwen đã gặp PhraseBank khi tiền huấn luyện.

## 4.9 Phân tích lỗi

**Ma trận nhầm lẫn của DistilBERT (E5).** Bảng dưới và Hình 4.2 gộp ba seed của E5 trên tweet (T1) và trên tiêu đề báo 2026 (T2).

| E5 (3 seed) | Tweet T1 | Tiêu đề T2 |
| --- | ---: | ---: |
| Recall `bearish` | 79,31% | 47,42% |
| Recall `neutral` | 87,84% | 92,31% |
| Recall `bullish` | 83,80% | 42,64% |
| Tiêu đề `bearish` hoặc `bullish` bị dự đoán `neutral` | 13,35% | **47,13%** |

Tỷ lệ bỏ sót tín hiệu có hướng trên T2 gấp khoảng 3,5 lần trên T1. Đây là mô tả từ kết quả của lần chấm test duy nhất: không thêm giả thuyết kiểm định và không dùng để chọn mô hình hay cấu hình.

<p style="text-align:center"><img src="figures/confusion_E5.png" alt="Ma trận nhầm lẫn của E5 trên T1 và T2" style="width:80%"></p>

*Hình 4.2. Ma trận nhầm lẫn gộp ba seed của E5; mỗi ô ghi tỷ lệ trong hàng (nhãn thật) và số lượt dự đoán. Trên T2, 49,3% tiêu đề `bearish` và 45,3% tiêu đề `bullish` bị dự đoán là `neutral`; nhầm trực tiếp giữa `bearish` và `bullish` hiếm. Vẽ bằng `python scripts/plot_confusion.py` từ `results/test/test_scores.json`.*

- **Lớp `bearish` khó nhất ở mọi mô hình:** trên T1, F1 bearish là 0,44–0,76, so với 0,81–0,91 ở `neutral`; E5, E6, E12 đều khoảng 0,74–0,75.
- **Cải thiện theo lớp trên validation không lặp lại trên test:** trên validation, E12 và E6 hơn E5 chủ yếu ở lớp `bullish` (F1 0,7851 → 0,7943 và 0,7964), còn FinBERT (E8) hơn nhiều nhất ở `bearish` (0,7861). Trên T1 (trung bình 3 seed), F1 bullish của E5, E12, E6 lần lượt là 0,8109, 0,8152 và 0,8073: E6 thấp hơn E5 dù cao hơn trên validation; F1 bearish của E8 (0,7326) cũng thấp hơn E5 (0,7468). Đây là thêm một ví dụ cho thấy chênh lệch nhỏ trên validation không giữ được trên test.
- **Trên tiêu đề 2026 (T2), hầu hết mô hình nghiêng về `neutral`:** với DistilBERT (E5) là 47,13% so với 13,35% trên T1 (Hình 4.2). Tỷ lệ tiêu đề có hướng bị xếp vào `neutral` là 47–58% ở 8 trong 9 cấu hình đã chấm T2 (E0 48,4%, E1 57,5%, E2 52,2%, E6 48,6%, E8 49,9%, E12 47,8%, E11 58,0%). Ngoại lệ là E7 (đóng băng encoder) với 32,5%: recall `neutral` của E7 chỉ 68,3%, nhưng Macro-F1 trên T2 cũng thấp nhất (0,5287), nên ít dự đoán `neutral` hơn không có nghĩa là phân loại tốt hơn. Trong lỗi của E5 trên T2, nhầm giữa `bearish` và `bullish` hiếm (2–13 lượt mỗi seed) so với xếp tiêu đề có hướng vào `neutral` (33–39 lượt mỗi lớp mỗi seed). Nhóm chưa phân rã mức giảm Macro-F1 theo loại lỗi, nên đây là mô tả cách mô hình sai, chưa phải định lượng nguyên nhân của mức giảm. Nguyên nhân cụ thể (văn phong báo chí, nhãn mơ hồ hay phân bố lớp khác) cần phân tích định tính thêm; số liệu tính từ ma trận nhầm lẫn của lần chấm test duy nhất (`results/test/test_scores.json`), không dùng để chọn mô hình.
- **Bất đồng khi gán nhãn cũng tập trung ở ranh giới `bearish`/`neutral`:** trên 112 ID hai người gán độc lập, đồng ý 69,6% và kappa Cohen 0,51; bất đồng lớn nhất là một người ghi `bearish` còn nhóm ghi `neutral` (16 ID). Điều này gợi ý một phần "lỗi" của mô hình ở lớp này phản ánh nhãn mơ hồ.
- **Phân tích lỗi theo nhóm (độ dài, nguồn, cụm) và trực quan attention: đã cắt** ngày 14/12 do thiếu thời gian (`context/decisions.md`); không trình bày như đã làm.

## 4.10 Hạn chế của kết quả

1. **T2 chỉ có 300 tiêu đề**, CI rộng: mức chênh nhỏ giữa E5, E6, E8, E12 có thể không phát hiện được. "Chưa thấy khác biệt" không có nghĩa là bằng nhau.
2. **ONNX INT8 chưa đạt kiểm tra khớp (0,9492 < 0,98)**; độ trễ là một lần đo, một seed, trên một CPU laptop.
3. **Điểm GPU và CPU lệch ~0,007**, cùng cỡ với một số hiệu ứng đang xét; chỉ so sánh trong cùng loại thiết bị.
4. **Ba seed** là ít; độ lệch chuẩn của E2 trên GPU (0,017) lớn hơn nhiều khác biệt giữa E1, E2, E3, E13.
5. **Kappa nhãn 2026 là 0,51**, dưới mục tiêu 0,6. 188/300 tiêu đề chỉ có nhãn của một thành viên (TV2); kappa được tính trên 112 tiêu đề còn lại, nơi có cả nhãn nhóm và lượt gán độc lập của TV2. Xem chương 3 về nguồn gốc nhãn vàng và cách phân xử.
6. **E10 chưa cô lập hoàn toàn tác động của rò rỉ:** bản sao chính xác chiếm phần lớn ID lộ (292/359 = 81,3% ở mức 20%), nên mạnh hơn rò rỉ gần trùng tự nhiên; tập train cũng lớn dần (8.349 → 8.388 / 8.462 / 8.641) và từ điển BiLSTM đổi theo (13.289 → 13.325 / 13.394 / 13.565). Phần so sánh nhóm sạch (gần như không đổi) giảm bớt nhưng không loại hẳn các yếu tố này; validation cũng vừa dùng để chọn epoch vừa để đo rò rỉ.
7. **Robustness chỉ đo trên validation, một seed biến đổi**, bốn loại nhiễu nhân tạo; không đại diện cho mọi nhiễu thực tế.
8. **Bootstrap lấy mẫu lại theo từng tiêu đề**, trong khi các tiêu đề cùng cụm trong một tập có thể tương quan; CI vì vậy có thể hẹp hơn thực tế.
9. **Phiên bản môi trường không hoàn toàn giống nhau:** RNN/CNN trên CPU dùng Python 3.11.5 và PyTorch 2.14.1 như `requirements.lock`; các lần chạy Colab dùng Python 3.13 và PyTorch 2.14.1+cu130; E0 và lần chấm test của TV1 dùng Python 3.11.9 và PyTorch 2.15.0; ONNX đo với Python 3.12.1. Phiên bản chính xác ghi trong từng `run.json`.

## 4.11 Các mối đe dọa đến tính hợp lệ

Mục này nhóm lại các hạn chế ở 4.10 theo bốn loại tính hợp lệ. Mỗi dòng nêu nguy cơ ảnh hưởng đến kết quả, biện pháp nhóm đã làm và rủi ro còn lại sau đó. Không có biện pháp nào trong bảng thay đổi kết quả đã chấm hay giao thức đã khóa.

| Loại | Mối đe dọa và ảnh hưởng | Biện pháp đã làm | Rủi ro còn lại |
| --- | --- | --- | --- |
| **Nội tại** | E10 thêm mẫu vào train nên kích thước train và từ điển BiLSTM cùng tăng; mức tăng Macro-F1 có thể không chỉ do rò rỉ | Tách nhóm bị lộ và nhóm sạch (nhóm sạch gần như không đổi); báo cáo riêng bản sao chính xác; ba seed | Không tách hết các yếu tố; 81,3% ID lộ ở mức 20% là bản sao chính xác |
| | Epoch và $(T, \alpha)$ của E6 chọn trên validation, nên điểm validation có thể lạc quan | Cấu hình chốt trước; kết luận RQ2, RQ3 lấy theo test chấm một lần | Các bảng validation vẫn lạc quan; E10 dùng validation vừa chọn epoch vừa đo rò rỉ |
| | CPU và GPU lệch khoảng 0,007, cùng cỡ một số hiệu ứng | Chỉ so sánh trong cùng loại thiết bị; E2, E9, E10 chạy lại trên Colab T4 | Phiên bản Python, PyTorch khác nhau giữa các nhóm lần chạy (4.10, mục 9) |
| **Ngoại tại** | T2 chỉ có 300 tiêu đề, một nguồn RSS và một khoảng thời gian | Báo cáo CI rộng; mô phỏng mức chênh phát hiện được (khoảng 0,024); "chưa thấy khác biệt" không có nghĩa là bằng nhau | Không khái quát được sang báo khác hay giai đoạn khác; mô phỏng lạc quan |
| | T1 (tweet) và T2 (tiêu đề báo) khác nhau cùng lúc về nguồn, văn phong, thời gian, nhãn và phân bố lớp | Nói rõ chỉ ước lượng mức suy giảm tổng hợp | Không tách được nguyên nhân của mức suy giảm |
| | T3 (PhraseBank) có thể đã gặp ở tiền huấn luyện | Loại E8 khỏi T3 vì FinBERT đã học PhraseBank; ghi chú cho E11 | Không loại trừ được việc Qwen đã gặp PhraseBank |
| **Cấu trúc** | Kappa nhãn 2026 là 0,51; 188/300 nhãn chỉ do một người gán; bất đồng tập trung ở ranh giới `bearish`/`neutral` | Công bố kappa; phân xử mù 34 ID bất đồng; giữ nhãn ban đầu | Một phần "lỗi" của mô hình có thể là nhãn mơ hồ |
| | "Rò rỉ" được đo bằng cạnh Jaccard và cosine đã lưu; 5 trong 71 cặp kiểm tay là gần trùng nhưng nằm ở hai tập khác nhau | Kiểm tay 100 cặp, chốt ngưỡng cosine 0,92; viết "0 ID lộ theo các cạnh đã phát hiện" | Mức bỏ sót dưới cosine 0,85 chưa xác định; gần trùng nội dung GDELT và RSS chưa kiểm tra đầy đủ |
| | Nhãn mô tả cảm xúc của văn bản, không phải phản ứng của giá | Đồ án không kết luận về giá hay giao dịch; demo ghi "không phải lời khuyên đầu tư" | Điểm Macro-F1 cao không có nghĩa là dự báo được thị trường |
| **Kết luận thống kê** | Chỉ ba seed; độ lệch chuẩn của E2 trên GPU (0,017) lớn hơn nhiều khác biệt giữa E1, E2, E3, E13 | Tiêu chí chốt trước: CI của cả ba seed đều loại trừ 0 | Tiêu chí bảo thủ nên có thể bỏ sót hiệu ứng nhỏ |
| | Bootstrap lấy mẫu lại theo từng tiêu đề, trong khi tiêu đề cùng cụm có thể tương quan | Ghép cặp theo ID và theo seed | CI có thể hẹp hơn thực tế; chưa bootstrap theo cụm |
| | Giả thuyết focal loss nhắm vào F1 `bearish` nhưng CI chỉ tính cho Macro-F1; độ nhạy BiLSTM và DistilBERT chưa kiểm định trực tiếp | Nêu rõ sai khác với danh sách so sánh đã khóa; hạ câu kết luận về độ nhạy | Cả hai giả thuyết chưa có bằng chứng thống kê |
| | Một số phân tích viết sau khi đã thấy kết quả (so sánh typo của E1, E3, E4, E13; mục 4.9) | Gắn nhãn là mô tả, không dùng để chọn mô hình hay cấu hình | Không thể coi là kiểm định định trước |
