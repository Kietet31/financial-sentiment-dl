# RQ1 — kết quả tạm trên validation (tuần 5)

**Chỉ là validation.** Tập test chưa chạy và chỉ chạy một lần ở tuần 6 (AGENTS.md quy tắc 1).

Chạy ngày 04/12/2026 trên **Google Colab, Tesla T4**, commit `dc275f7` (cây làm việc sạch), notebook
`notebooks/week5_rnn_e2_e9_e10_colab.ipynb`; log W&B (kể cả gradient) trong project `financial-sentiment-dl`.
**E2 được chạy lại trên GPU** làm mốc, vì cùng mô hình và seed, GPU và CPU cho số hơi khác nhau (E2 trên CPU:
0,7584 ± 0,0103; trên GPU: 0,7655 ± 0,0170). Chi tiết từng lần chạy: `results/gpu/<E>/seed<k>/run.json`.

## E9 — split ngẫu nhiên so với split theo cụm (BiLSTM-Attention)

"Lộ" = ID validation có bản gần trùng trực tiếp (cặp cosine ≥ 0,92 trong
`results/feasibility/fns-cosine092/pairs.csv`) nằm trong train của chính split đó.

| | Split | ID validation lộ | Seed 1 | Seed 2 | Seed 3 | Trung bình ± độ lệch chuẩn |
| --- | --- | --- | --- | --- | --- | --- |
| E2 (GPU) | theo cụm (`cluster_split.jsonl`) | 0 / 1.791 (0%) | 0,7499 | 0,7836 | 0,7629 | **0,7655 ± 0,0170** |
| E9_E2 | ngẫu nhiên (`random_split.jsonl`) | 91 / 1.791 (5,1%) | 0,7748 | 0,7746 | 0,7726 | **0,7740 ± 0,0012** |

Trong E9, tách theo nhóm (Macro-F1):

| Seed | Nhóm lộ (91 ID) | Nhóm sạch (1.700 ID) |
| --- | --- | --- |
| 1 | 0,8004 | 0,7735 |
| 2 | 0,8149 | 0,7724 |
| 3 | 0,8837 | 0,7663 |

CI 95% bootstrap (1.000 lần, seed 1) của Macro-F1 từng lần chạy rộng khoảng ±0,02–0,025 (ví dụ E9 seed 1:
[0,7512; 0,7982], E2 seed 1: [0,7240; 0,7728]).

## Nhận xét tạm

- **Split theo cụm làm đúng việc của nó:** không ID validation nào có bản gần trùng trong train (0/1.791), còn
  split ngẫu nhiên để lộ 5,1%.
- **Trên toàn validation, E9 chỉ cao hơn E2 khoảng 0,009**, nhỏ hơn độ dao động giữa các seed của E2 (0,017),
  và CI các lần chạy chồng lên nhau. Chưa thể nói split ngẫu nhiên làm phồng điểm tổng một cách rõ ràng.
- **Nhưng trong chính E9, nhóm lộ cao hơn rõ nhóm sạch** (0,80–0,88 so với 0,77 ở cả ba seed). Rò rỉ có tác
  động trên những tin bị lộ, chỉ là 5% quá nhỏ để kéo điểm tổng lên nhiều. Lưu ý: nhóm lộ chỉ 91 ID và có thể vốn
  "dễ" hơn (tin lặp lại thường có câu chữ quen thuộc), nên đây là tương quan, chưa phải nhân quả.
- **E10 sẽ kiểm tra nhân quả:** cố ý đưa 5/10/20% vào train trên **cùng** validation với E2, so ghép cặp theo seed.
  Kết quả E10 ở mục dưới.
- E9 và E2 chấm trên **hai validation khác nhau**, nên chỉ so trung bình, không so ghép cặp.
- Phần cứng ảnh hưởng điểm cỡ 0,007 (E2 CPU vs GPU), cùng cỡ với hiệu ứng E9 → mọi so sánh RQ1 dùng cùng GPU.

## E10 — rò rỉ có kiểm soát 5 / 10 / 20% (BiLSTM-Attention, cùng validation với E2)

Chạy ngày 04/12 trên Colab T4, commit `60f0369` (sạch), 3 seed mỗi mức; donor từ manifest của TV1
(`results/E10/manifests/`, Phương án A, quyết định 23/11). Kết quả: `results/gpu/E10_E2_{05,10,20}/`. So ghép cặp với
E2 trên GPU theo seed (bootstrap 1.000 lần, seed 1; McNemar chính xác).

| Mức | Donor thêm vào train | ID validation lộ | Seed 1 | Seed 2 | Seed 3 | Trung bình ± độ lệch chuẩn |
| --- | --- | --- | --- | --- | --- | --- |
| E2 (0%) | — | 0 / 1.791 | 0,7499 | 0,7836 | 0,7629 | **0,7655 ± 0,0170** |
| E10 5% | 39 | 90 / 1.791 | 0,7544 | 0,7629 | 0,7653 | **0,7608 ± 0,0057** |
| E10 10% | 113 | 180 / 1.791 | 0,7682 | 0,7874 | 0,7875 | **0,7810 ± 0,0111** |
| E10 20% | 292 | 359 / 1.791 | 0,8053 | 0,7974 | 0,7989 | **0,8005 ± 0,0042** |

Chênh Macro-F1 (E10 − E2) theo seed, CI 95%, theo nhóm ID:

| Mức | Nhóm | n | Seed 1 | Seed 2 | Seed 3 |
| --- | --- | --- | --- | --- | --- |
| 5% | toàn bộ | 1791 | +0,0044 [−0,0092; +0,0170] | −0,0207 [−0,0412; −0,0012] | +0,0024 [−0,0150; +0,0209] |
| 5% | lộ | 90 | +0,0357 [−0,0021; +0,0860] | +0,0394 [−0,0266; +0,1083] | +0,2919 [+0,2005; +0,3999] |
| 5% | sạch | 1701 | +0,0029 [−0,0114; +0,0164] | −0,0248 [−0,0453; −0,0040] | −0,0149 [−0,0325; +0,0028] |
| 5% | lộ — bản sao chính xác | 39 | +0,0768 [−0,0067; +0,1751] | +0,0793 [−0,0350; +0,2024] | +0,2539 [+0,1337; +0,4340] |
| 5% | lộ — chỉ gần trùng | 51 | −0,0013 [−0,0059; +0,0000] | +0,0084 [−0,0822; +0,1047] | +0,3120 [+0,1981; +0,4669] |
| 10% | toàn bộ | 1791 | +0,0183 [+0,0035; +0,0324] | +0,0038 [−0,0140; +0,0212] | +0,0246 [+0,0080; +0,0408] |
| 10% | lộ | 180 | +0,1256 [+0,0633; +0,1907] | +0,1162 [+0,0472; +0,1877] | +0,1521 [+0,0814; +0,2203] |
| 10% | sạch | 1611 | +0,0063 [−0,0088; +0,0206] | −0,0093 [−0,0268; +0,0089] | +0,0103 [−0,0059; +0,0257] |
| 10% | lộ — bản sao chính xác | 113 | +0,1632 [+0,0878; +0,2467] | +0,1465 [+0,0552; +0,2431] | +0,1724 [+0,0861; +0,2718] |
| 10% | lộ — chỉ gần trùng | 67 | +0,0821 [−0,0099; +0,1957] | +0,0785 [−0,0203; +0,2062] | +0,1243 [+0,0241; +0,2470] |
| 20% | toàn bộ | 1791 | +0,0554 [+0,0385; +0,0738] | +0,0139 [−0,0037; +0,0330] | +0,0360 [+0,0165; +0,0542] |
| 20% | lộ | 359 | +0,1773 [+0,1319; +0,2238] | +0,1193 [+0,0745; +0,1666] | +0,1735 [+0,1286; +0,2236] |
| 20% | sạch | 1432 | +0,0242 [+0,0061; +0,0441] | −0,0152 [−0,0339; +0,0023] | +0,0015 [−0,0161; +0,0192] |
| 20% | lộ — bản sao chính xác | 292 | +0,1975 [+0,1403; +0,2559] | +0,1310 [+0,0750; +0,1976] | +0,1872 [+0,1326; +0,2478] |
| 20% | lộ — chỉ gần trùng | 67 | +0,1299 [+0,0274; +0,2541] | +0,0920 [+0,0025; +0,2048] | +0,1445 [+0,0394; +0,2727] |

## Nhận xét E10 (validation)

- **Điểm tổng tăng theo mức rò rỉ, trừ 5%:** 0,7655 → 0,7609 → 0,7810 → 0,8005. Ở 20%, Macro-F1 cao hơn E2 khoảng
  0,035 (bằng một nửa khoảng cách giữa BiLSTM và DistilBERT). CI của chênh 0% → 20% loại được 0 ở seed 1 và 3,
  **chưa loại được ở seed 2** — theo tiêu chí đã định (CI của cả ba seed), giả thuyết RQ1 trên điểm tổng **chưa được
  xác nhận hoàn toàn**; 5% thấp hơn E2 nên đường không hoàn toàn đơn điệu.
- **Trên chính các ID bị lộ, hiệu ứng rõ và nhất quán:** ở 10% và 20%, CI của cả ba seed đều trên 0 (+0,12 đến +0,18).
  Bản sao chính xác tăng mạnh nhất (+0,13 đến +0,20); chỉ gần trùng tăng ít hơn (+0,08 đến +0,14, CI rộng vì n = 67).
- **Nhóm sạch gần như không đổi** (dấu đổi theo seed): rò rỉ làm phồng điểm đúng ở những tin bị lộ, không giúp mô
  hình học tốt hơn nói chung.
- Ở 5% (90 ID lộ), kết quả chưa ổn định giữa các seed (seed 3 tăng mạnh trên nhóm lộ, seed 2 giảm trên nhóm sạch).
- Kết hợp E9: chia ngẫu nhiên làm lộ 5,1% validation; E10 cho thấy chính mức lộ cỡ đó chưa đủ làm phồng điểm tổng
  một cách tin cậy, nhưng từ 10–20% thì có. Chỉ là validation; RQ1 theo quyết định 23/11 không dùng test.
