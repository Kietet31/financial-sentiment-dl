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
  Manifest đã có trên `main` (PR #34); chạy lại notebook để có E10.
- E9 và E2 chấm trên **hai validation khác nhau**, nên chỉ so trung bình, không so ghép cặp.
- Phần cứng ảnh hưởng điểm cỡ 0,007 (E2 CPU vs GPU), cùng cỡ với hiệu ứng E9 → mọi so sánh RQ1 dùng cùng GPU.
