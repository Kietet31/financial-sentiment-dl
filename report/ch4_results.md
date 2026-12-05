# Chương 4. Thiết lập thực nghiệm và kết quả

> **Bản nháp giữa kỳ (05/12/2026). Mọi số trong chương là Macro-F1 trên validation** (1.791 tweet của
> `data/splits/cluster_split.jsonl`, SHA-256 `8c2c35ea…`), không phải test. Nguồn từng con số: `results/rq1_validation.md`,
> `results/rq2_validation.md`, `results/rq3_week4_contribution_report.md` và `results/*/run.json`.
> Mục có đánh dấu **[CẬP NHẬT]** sẽ đổi khi TV3 chạy lại E5, E7 từ commit sạch và chạy E8, E9_E5, E10_E5.

## 4.1 Thiết lập

| Mục | Giá trị |
| --- | --- |
| Dữ liệu huấn luyện | Twitter Financial News Sentiment, chia theo cụm: 8.349 train, 1.791 validation, 1.791 test (test chưa dùng) |
| Tập test (chưa chạy) | T1 FNS trong miền (1.791); T2 tiêu đề 2026, 300 nhãn vàng khóa 04/12 (SHA-256 `637c9827…`); T3 Financial PhraseBank AllAgree |
| Độ đo | Macro-F1; F1 từng lớp; so sánh bằng paired bootstrap 1.000 lần (seed 1) và McNemar chính xác (`evaluate/stats.py`) |
| Seed | 1, 2, 3 cho mọi thí nghiệm (E0 và E11: một lần chạy) |
| Quy tắc | Một thay đổi mỗi thí nghiệm; từ điển, TF-IDF, ngưỡng chỉ fit trên train/validation; test chỉ chạy một lần |
| Môi trường | RNN/CNN (E1–E4, E13) chạy trên CPU; E2/E9/E10 chạy lại trên Colab T4 để so cùng phần cứng; Transformer trên Colab T4; Python 3.11, thư viện ghim trong `requirements.lock` |
| Lưu vết | `run.json` mỗi lần chạy: commit, cây làm việc sạch hay không, config, seed, phiên bản thư viện, GPU, thời gian, đường cong theo epoch |

Khi chưa có test, mọi kết luận ở đây là **tạm**: validation đã được dùng để chọn epoch (early stopping) và $(T, \alpha)$ của E6,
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
- Giả thuyết RQ2 được xác nhận cho GloVe, **không** được xác nhận cho attention và focal loss ở mức validation.

Lưu ý E2 seed 1 đạt tốt nhất ở epoch 18 trong giới hạn `max_epochs: 20`, nên giới hạn này có thể đã cắt sớm; nếu tăng, phải đổi cho mọi thí nghiệm RQ2 cùng lúc và ghi vào `context/decisions.md`.

## 4.3 RQ1 — rò rỉ dữ liệu (BiLSTM-Attention)

Các lần chạy này trên **Colab T4**, commit `dc275f7` và `60f0369` (cây sạch). E2 chạy lại trên GPU làm mốc vì điểm GPU và CPU
lệch khoảng 0,007 (E2 CPU 0,7584 ± 0,0103, GPU 0,7655 ± 0,0170); mọi so sánh RQ1 dùng cùng GPU.

**E9: split ngẫu nhiên so với split theo cụm.** "Lộ" = ID validation có bản gần trùng trực tiếp (cosine ≥ 0,92) nằm trong train.

| | Split | ID validation lộ | Seed 1 | Seed 2 | Seed 3 | Trung bình ± độ lệch chuẩn |
| --- | --- | --- | --- | --- | --- | --- |
| E2 (GPU) | theo cụm | 0 / 1.791 | 0,7499 | 0,7836 | 0,7629 | 0,7655 ± 0,0170 |
| E9_E2 | ngẫu nhiên | 91 / 1.791 (5,1%) | 0,7748 | 0,7746 | 0,7726 | 0,7740 ± 0,0012 |

Split theo cụm đạt mục đích (0 ID lộ; split ngẫu nhiên lộ 5,1%). E9 cao hơn E2 khoảng 0,009, **nhỏ hơn dao động giữa các seed của E2**, nên chưa thể nói rò rỉ ở mức 5% làm phồng điểm tổng. Trong chính E9, nhóm lộ (91 ID) có Macro-F1 0,80–0,88, cao hơn nhóm sạch (0,77) ở cả ba seed; đây là tương quan, vì nhóm lộ có thể vốn dễ hơn.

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
- **[CẬP NHẬT]** So sánh BiLSTM với DistilBERT (E9_E5, E10_E5) chưa có số sạch; các lần chạy hiện có trong PR #30 là bản chạy cây làm việc có thay đổi, chưa dùng.

## 4.4 RQ3 — Transformer và chưng cất nhãn LLM

| Thí nghiệm | Mô tả | Tham số huấn luyện | Macro-F1 validation (3 seed) | Bearish F1 | Neutral F1 | Bullish F1 |
| --- | --- | --- | --- | --- | --- | --- |
| E0 | TF-IDF + LR | — | 0,7096 (1 seed) | — | — | — |
| E11 (P2) | Qwen2.5-7B 4-bit zero-shot (1 lần) | 0 | 0,7934 | 0,7535 | 0,8696 | 0,7572 |
| E7 | DistilBERT đóng băng encoder **[CẬP NHẬT]** | 592.899 (0,89%) | 0,5913 ± 0,0023 | 0,4402 | 0,8022 | 0,5315 |
| **E5** | DistilBERT tinh chỉnh toàn bộ (mốc) **[CẬP NHẬT]** | 66.955.779 | **0,8030 ± 0,0054** | 0,7324 | 0,8915 | 0,7851 |
| E12 | E5 + 1.409 nhãn cứng `argmax(P2)` | 66.955.779 | 0,8089 ± 0,0080 | 0,7391 | 0,8932 | 0,7943 |
| E6 | E5 + nhãn mềm P2 (T* = 2, α* = 0,7) | 66.955.779 | 0,8051 ± 0,0060 | 0,7286 | 0,8904 | 0,7964 |

E5 và E7 chạy từ commit `a53d388` với cây làm việc có thay đổi (Colab); E6 và E12 từ commit sạch `1606687`. $(T^*, \alpha^*)$ chọn bằng lưới 9 tổ hợp trên seed 1; điểm seed 1 của E6 (0,8072) lạc quan vì chọn mẫu, trung bình hai seed còn lại là 0,8041 ± 0,0081.

**Kết quả tạm (validation, trong miền):**

- **Tinh chỉnh toàn bộ là thiết yếu:** đóng băng encoder (E7) làm Macro-F1 giảm 0,21, thấp hơn cả E0.
- **DistilBERT tinh chỉnh hơn BiLSTM khoảng 0,04** (E5 0,8030 so với E2 0,7584 trên CPU; 0,7655 trên GPU) với chi phí tính toán lớn hơn nhiều (xem 4.6).
- **E12, E6 chỉ hơn E5 dưới 0,006**, trong phạm vi dao động giữa seed; CI ghép cặp hầu hết chứa 0 (chỉ E12 seed 2 vượt E5 seed 2, CI [+0,00002; +0,0241]). Trên validation, nhãn mềm (E6) **không** hơn nhãn cứng (E12): 0,8051 so với 0,8089.
- **Chưa trả lời được** phần "suy giảm trên tiêu đề 2026" và "E6 hơn E12 trên 2026": cả hai cần T2 (300 tiêu đề 2026), chưa chạy. Validation trong miền không đủ để kết luận về tổng quát hóa ngoài phân phối.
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

Quan sát: loss validation của BiLSTM (E2) đạt cực tiểu quanh epoch 4–5 rồi tăng trong khi loss train tiếp tục giảm, dấu hiệu quá khớp; Macro-F1 validation vẫn dao động và đạt đỉnh muộn hơn, nên early stopping theo Macro-F1 (không theo loss) chọn epoch muộn hơn cực tiểu loss. DistilBERT hội tụ chỉ sau 3–4 epoch. Các hình còn lại (E3, E7, E9, E10, E12, E13) trong `results/figures/`.

## 4.6 Chi phí tính toán

| Mô hình | Thiết bị | Thời gian trung bình mỗi seed | Ghi chú |
| --- | --- | --- | --- |
| E1 TextCNN | CPU (laptop) | ~65 giây | |
| E2 BiLSTM-Attention | CPU / Colab T4 | ~410 giây / ~54 giây | Cùng mô hình, cùng seed |
| E3, E13 | CPU | ~435–445 giây | |
| E4 | CPU | ~214 giây | |
| E5 DistilBERT | Colab T4 | ~84 giây (3–4 epoch) | 66,96 triệu tham số |
| E7 (đóng băng) | Colab T4 | ~32 giây | 0,59 triệu tham số huấn luyện |
| E6, E12 | Colab T4 | ~103–106 giây | Thêm 1.409 tiêu đề |
| E11 + nhãn mềm | Colab T4 | ~10,5 phút để chấm 1.409 tiêu đề | Qwen2.5-7B 4-bit |

ONNX và đo latency suy luận trên CPU chưa thực hiện (kế hoạch tuần 7).

## 4.7 Phân tích lỗi (tạm)

- **Lớp `bearish` khó nhất ở mọi mô hình:** F1 bearish 0,44–0,74 so với 0,80–0,89 ở `neutral`; E5, E12, E6 đều khoảng 0,73–0,74. Cải thiện của E12 và E6 so với E5 đến chủ yếu từ lớp `bullish` (0,7851 → 0,7943 và 0,7964).
- **Bất đồng khi gán nhãn cũng tập trung ở ranh giới `bearish`/`neutral`:** trên 112 ID hai người gán độc lập, đồng ý 69,6% và kappa Cohen 0,51; bất đồng lớn nhất là một người ghi `bearish` còn nhóm ghi `neutral` (16 ID). Điều này gợi ý một phần "lỗi" của mô hình ở lớp này phản ánh nhãn mơ hồ.
- **Ma trận nhầm lẫn, lỗi theo nhóm (độ dài, nguồn, cụm) và trực quan attention: chưa thực hiện** (kế hoạch tuần 7: TV1 phân tích lỗi, TV2 trực quan attention).

## 4.8 Hạn chế của kết quả hiện tại

1. **Chưa có test.** Mọi kết luận là trên validation; kết quả cuối thay đổi thế nào chưa biết.
2. **E5, E7 là lần chạy cây làm việc có thay đổi**; sẽ chạy lại từ commit sạch và thay số **[CẬP NHẬT]**.
3. **Điểm GPU và CPU lệch ~0,007**, cùng cỡ với một số hiệu ứng đang xét; chỉ so sánh trong cùng loại thiết bị.
4. **Ba seed** là ít; độ lệch chuẩn của E2 trên GPU (0,017) lớn hơn nhiều khác biệt giữa E1, E2, E3, E13.
5. **Kappa nhãn 2026 là 0,51**, dưới mục tiêu 0,6; xem chương 3 về nguồn gốc nhãn vàng và cách phân xử.
6. **E10 dùng bản sao chính xác của ID validation** làm phần lớn rò rỉ, nên mạnh hơn rò rỉ gần trùng tự nhiên.
