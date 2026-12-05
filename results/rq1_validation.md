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
- **E10 kiểm tra tác động của rò rỉ có kiểm soát:** cố ý đưa 5/10/20% vào train trên **cùng** validation với E2, so ghép cặp theo seed.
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

Mỗi ô ghi Macro-F1 E2 → E10, hiệu E10 − E2 và CI 95% theo seed.

| Mức | Nhóm | n | Seed 1 | Seed 2 | Seed 3 |
| --- | --- | --- | --- | --- | --- |
| 5% | toàn bộ | 1791 | 0.7499 → 0.7544, +0.0044 [-0.0092, +0.0170] | 0.7836 → 0.7629, -0.0207 [-0.0412, -0.0012] | 0.7629 → 0.7653, +0.0024 [-0.0150, +0.0209] |
| 5% | lộ | 90 | 0.6723 → 0.7080, +0.0357 [-0.0021, +0.0860] | 0.7192 → 0.7587, +0.0394 [-0.0266, +0.1083] | 0.6615 → 0.9534, +0.2919 [+0.2005, +0.3999] |
| 5% | sạch | 1701 | 0.7539 → 0.7568, +0.0029 [-0.0114, +0.0164] | 0.7874 → 0.7626, -0.0248 [-0.0453, -0.0040] | 0.7685 → 0.7536, -0.0149 [-0.0325, +0.0028] |
| 5% | lộ — bản sao chính xác | 39 | 0.7000 → 0.7769, +0.0768 [-0.0067, +0.1751] | 0.7831 → 0.8624, +0.0793 [-0.0350, +0.2024] | 0.7225 → 0.9764, +0.2539 [+0.1337, +0.4340] |
| 5% | lộ — chỉ gần trùng | 51 | 0.6640 → 0.6627, -0.0013 [-0.0059, +0.0000] | 0.6751 → 0.6835, +0.0084 [-0.0822, +0.1047] | 0.6222 → 0.9342, +0.3120 [+0.1981, +0.4669] |
| 10% | toàn bộ | 1791 | 0.7499 → 0.7682, +0.0183 [+0.0035, +0.0324] | 0.7836 → 0.7874, +0.0038 [-0.0140, +0.0212] | 0.7629 → 0.7875, +0.0246 [+0.0080, +0.0408] |
| 10% | lộ | 180 | 0.6851 → 0.8107, +0.1256 [+0.0633, +0.1907] | 0.7440 → 0.8602, +0.1162 [+0.0472, +0.1877] | 0.6988 → 0.8509, +0.1521 [+0.0814, +0.2203] |
| 10% | sạch | 1611 | 0.7574 → 0.7636, +0.0063 [-0.0088, +0.0206] | 0.7886 → 0.7792, -0.0093 [-0.0268, +0.0089] | 0.7703 → 0.7805, +0.0103 [-0.0059, +0.0257] |
| 10% | lộ — bản sao chính xác | 113 | 0.6997 → 0.8629, +0.1632 [+0.0878, +0.2467] | 0.7783 → 0.9248, +0.1465 [+0.0552, +0.2431] | 0.7350 → 0.9073, +0.1724 [+0.0861, +0.2718] |
| 10% | lộ — chỉ gần trùng | 67 | 0.6582 → 0.7403, +0.0821 [-0.0099, +0.1957] | 0.6894 → 0.7679, +0.0785 [-0.0203, +0.2062] | 0.6436 → 0.7679, +0.1243 [+0.0241, +0.2470] |
| 20% | toàn bộ | 1791 | 0.7499 → 0.8053, +0.0554 [+0.0385, +0.0738] | 0.7836 → 0.7974, +0.0139 [-0.0037, +0.0330] | 0.7629 → 0.7989, +0.0360 [+0.0165, +0.0542] |
| 20% | lộ | 359 | 0.7499 → 0.9272, +0.1773 [+0.1319, +0.2238] | 0.7787 → 0.8980, +0.1193 [+0.0745, +0.1666] | 0.7600 → 0.9336, +0.1735 [+0.1286, +0.2236] |
| 20% | sạch | 1432 | 0.7493 → 0.7735, +0.0242 [+0.0061, +0.0441] | 0.7842 → 0.7690, -0.0152 [-0.0339, +0.0023] | 0.7630 → 0.7644, +0.0015 [-0.0161, +0.0192] |
| 20% | lộ — bản sao chính xác | 292 | 0.7703 → 0.9677, +0.1975 [+0.1403, +0.2559] | 0.8007 → 0.9317, +0.1310 [+0.0750, +0.1976] | 0.7887 → 0.9759, +0.1872 [+0.1326, +0.2478] |
| 20% | lộ — chỉ gần trùng | 67 | 0.6582 → 0.7881, +0.1299 [+0.0274, +0.2541] | 0.6894 → 0.7814, +0.0920 [+0.0025, +0.2048] | 0.6436 → 0.7881, +0.1445 [+0.0394, +0.2727] |

## Nhận xét E10 (validation)

- **Điểm tổng tăng theo mức rò rỉ, trừ 5%:** 0,7655 → 0,7608 → 0,7810 → 0,8005. Ở 20%, Macro-F1 cao hơn E2 khoảng
  0,035 (bằng một nửa khoảng cách giữa BiLSTM và DistilBERT). CI của chênh 0% → 20% loại được 0 ở seed 1 và 3,
  **chưa loại được ở seed 2** — theo tiêu chí đã định (CI của cả ba seed), giả thuyết RQ1 trên điểm tổng **chưa được
  xác nhận hoàn toàn**; 5% thấp hơn E2 nên đường không hoàn toàn đơn điệu.
- **Trên chính các ID bị lộ, hiệu ứng rõ và nhất quán:** ở 10% và 20%, CI của cả ba seed đều trên 0 (+0,12 đến +0,18).
  Bản sao chính xác tăng mạnh nhất (+0,13 đến +0,20); chỉ gần trùng tăng ít hơn (+0,08 đến +0,14, CI rộng vì n = 67).
- **Nhóm sạch gần như không đổi** (dấu đổi theo seed): rò rỉ làm phồng điểm đúng ở những tin bị lộ, không giúp mô
  hình học tốt hơn nói chung.
- Ở 5% (90 ID lộ), kết quả chưa ổn định giữa các seed (seed 3 tăng mạnh trên nhóm lộ, seed 2 giảm trên nhóm sạch).
- Kết hợp E9: chia ngẫu nhiên làm lộ 5,1% validation; E10 cho thấy chính mức lộ cỡ đó chưa đủ làm phồng điểm tổng
  một cách tin cậy. Ở 10–20%, cả ba CI trên nhóm lộ đều dương, còn CI điểm tổng vẫn chứa 0 ở ít nhất một seed.

## DistilBERT — E9 và E10 trên validation

Nguồn TV3 tại PR #30, snapshot `bf1f5c5`. E9/E10 chạy trên NVIDIA L4 tại `0f4f290` với cây làm việc có thay đổi.
Mốc E5 dùng split theo cụm với 0/1.791 ID lộ, chạy trên T4 tại `a53d388` với cây làm việc cũng có thay đổi.
Khác biệt thiết bị và lần chạy giới hạn cách diễn giải chênh lệch.

### E9_E5

E9_E5 có 91/1.791 ID lộ (5,1%, từ 138 cặp gần trùng train–validation). E5 và E9_E5 dùng hai validation
khác nhau. Chênh lệch trung bình khoảng +0,023 là so sánh mô tả.

| Seed | E5 toàn tập | E9_E5 toàn tập | E9_E5 nhóm lộ | E9_E5 nhóm sạch |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.7968 | 0.8253 | 0.8006 | 0.8265 |
| 2 | 0.8053 | 0.8203 | 0.8033 | 0.8212 |
| 3 | 0.8068 | 0.8323 | 0.8332 | 0.8323 |

### E10_E5

So ghép cặp theo seed với E5 trên cùng ID validation. Mỗi ô ghi Macro-F1 của E5 → E10_E5, hiệu và CI 95%
bootstrap ghép cặp (1.000 lần, seed 1). Loại rò rỉ lấy từ manifest E10.

| Mức | Nhóm | n | Seed 1 | Seed 2 | Seed 3 |
| --- | --- | ---: | --- | --- | --- |
| 5% | toàn bộ | 1791 | 0.7499 → 0.7544, +0.0044 [-0.0092, +0.0170] | 0.7836 → 0.7629, -0.0207 [-0.0412, -0.0012] | 0.7629 → 0.7653, +0.0024 [-0.0150, +0.0209] |
| 5% | lộ | 90 | 0.6723 → 0.7080, +0.0357 [-0.0021, +0.0860] | 0.7192 → 0.7587, +0.0394 [-0.0266, +0.1083] | 0.6615 → 0.9534, +0.2919 [+0.2005, +0.3999] |
| 5% | sạch | 1701 | 0.7539 → 0.7568, +0.0029 [-0.0114, +0.0164] | 0.7874 → 0.7626, -0.0248 [-0.0453, -0.0040] | 0.7685 → 0.7536, -0.0149 [-0.0325, +0.0028] |
| 5% | bản sao chính xác | 39 | 0.8300 → 0.9208, +0.0908 [+0.0000, +0.2242] | 0.8527 → 0.9700, +0.1173 [+0.0211, +0.2558] | 0.8300 → 0.9538, +0.1238 [+0.0213, +0.2600] |
| 5% | chỉ gần trùng | 51 | 0.8144 → 0.8362, +0.0218 [-0.0413, +0.0926] | 0.8332 → 0.8844, +0.0513 [-0.0287, +0.1593] | 0.8096 → 0.9112, +0.1016 [+0.0205, +0.2233] |
| 10% | toàn bộ | 1791 | 0.7499 → 0.7682, +0.0183 [+0.0035, +0.0324] | 0.7836 → 0.7874, +0.0038 [-0.0140, +0.0212] | 0.7629 → 0.7875, +0.0246 [+0.0080, +0.0408] |
| 10% | lộ | 180 | 0.6851 → 0.8107, +0.1256 [+0.0633, +0.1907] | 0.7440 → 0.8602, +0.1162 [+0.0472, +0.1877] | 0.6988 → 0.8509, +0.1521 [+0.0814, +0.2203] |
| 10% | sạch | 1611 | 0.7574 → 0.7636, +0.0063 [-0.0088, +0.0206] | 0.7886 → 0.7792, -0.0093 [-0.0268, +0.0089] | 0.7703 → 0.7805, +0.0103 [-0.0059, +0.0257] |
| 10% | bản sao chính xác | 113 | 0.8107 → 0.9109, +0.1002 [+0.0393, +0.1737] | 0.8294 → 0.9192, +0.0899 [+0.0335, +0.1653] | 0.8188 → 0.9403, +0.1214 [+0.0555, +0.2028] |
| 10% | chỉ gần trùng | 67 | 0.7733 → 0.8186, +0.0453 [+0.0000, +0.1202] | 0.8101 → 0.8258, +0.0157 [+0.0000, +0.0539] | 0.7829 → 0.8101, +0.0271 [-0.0493, +0.1189] |
| 20% | toàn bộ | 1791 | 0.7499 → 0.8053, +0.0554 [+0.0385, +0.0738] | 0.7836 → 0.7974, +0.0139 [-0.0037, +0.0330] | 0.7629 → 0.7989, +0.0360 [+0.0165, +0.0542] |
| 20% | lộ | 359 | 0.7499 → 0.9272, +0.1773 [+0.1319, +0.2238] | 0.7787 → 0.8980, +0.1193 [+0.0745, +0.1666] | 0.7600 → 0.9336, +0.1735 [+0.1286, +0.2236] |
| 20% | sạch | 1432 | 0.7493 → 0.7735, +0.0242 [+0.0061, +0.0441] | 0.7842 → 0.7690, -0.0152 [-0.0339, +0.0023] | 0.7630 → 0.7644, +0.0015 [-0.0161, +0.0192] |
| 20% | bản sao chính xác | 292 | 0.8359 → 0.9346, +0.0988 [+0.0552, +0.1496] | 0.8413 → 0.9414, +0.1001 [+0.0627, +0.1453] | 0.8544 → 0.9564, +0.1020 [+0.0643, +0.1424] |
| 20% | chỉ gần trùng | 67 | 0.7733 → 0.8619, +0.0887 [+0.0204, +0.1764] | 0.8101 → 0.8527, +0.0426 [-0.0436, +0.1339] | 0.7829 → 0.8156, +0.0327 [-0.0509, +0.1290] |

Macro-F1 toàn tập theo mức 0%, 5%, 10%, 20% lần lượt là 0,8030, 0,8042, 0,8095 và 0,8121.
Mỗi mức vẫn có ít nhất một seed với CI của hiệu toàn tập chứa 0. Trên nhóm lộ, cả ba CI đều dương ở từng mức.
Nhóm chỉ gần trùng tăng trung bình ít hơn nhóm bản sao chính xác. Seed 3 ở mức 5% và seed 2 ở mức 10%
giảm điểm toàn tập. Điểm trung bình nhóm sạch giảm ở cả ba mức, rõ nhất ở 20%.
