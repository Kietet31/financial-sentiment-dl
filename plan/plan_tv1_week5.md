# Kế hoạch tuần 5 — Thành viên 1

TV1 phụ trách dữ liệu và thống kê. Giai đoạn S3 theo lịch bù là **28/11–04/12/2026**, với CP7a ngày **03/12** và CP7 ngày **04/12**. Mục 1.25 có hạn bàn giao cập nhật là **tối 05/12**. Checklist cập nhật theo đầu ra có trong repo ngày 05/12. [Kế hoạch chung](../PLAN.md) · [Chi tiết tuần 5](../docs/WEEK5.md) · [Hướng dẫn 1.25](../docs/guides/TV1-tuan5.md)

## CP7a — Chuẩn bị dữ liệu và phân xử

- [x] **1.21 — Sửa PR #25.** PR #25 đã gộp. Bản sửa bỏ URL đã gộp qua PR #34, để `labeling/test300_ids.csv` chỉ có cột `id`.
- [x] **1.22 — Xác minh split E9 đã có.** Dùng `data/splits/random_split.jsonl` với 11.931 ID, tỷ lệ 70/15/15. SHA-256 khớp `data/splits/SHA256SUMS` và `configs/E9_E2.yaml`. Bản tổng hợp ghi **138 cặp gần trùng** qua train–validation. [Tóm tắt split](../data/splits/summary.json)
- [x] **1.22 — Ghi rõ phạm vi E9** trong `context/decisions.md`. E9 dùng validation của split ngẫu nhiên đã có. Split theo cụm vẫn là split chính. Giữ nguyên cả hai file và kiểm tra SHA-256 trước khi dùng.
- [x] **1.23 — Ghi nhận mức đồng ý trước phân xử.** TV2 và nhóm đồng ý **69,6%** trên **112 ID**, Cohen kappa **0,51** (dưới mốc 0,6). Rà ranh giới `bearish`/`neutral` và giữ nguyên nhãn ban đầu. [Quyết định ngày 02/12](../context/decisions.md)
- [x] **1.23 — Phân xử 34 ID.** Cả ba thành viên đọc gói mù và quyết định nhãn bằng tay trong cuộc gọi ngày **04/12**. Biên bản có `id,final_label,reason`. [Biên bản phân xử](../labeling/adjudication.csv)

## CP7 — Khóa gold và tổng hợp kết quả

- [x] **1.24 — Khóa 300 nhãn gold ngày 04/12.** Ghép 68 + 120 nhãn TV2 và 112 nhãn nhóm, áp dụng kết quả phân xử cho 34 ID. SHA-256 đã ghi trong quyết định và khớp file hiện tại. Có kiểm tra tự động về hash, độ phủ ID và việc áp dụng phân xử. Từ mốc khóa, chỉ đọc file gold. [Quyết định khóa gold](../context/decisions.md) · [Kiểm tra gold](../tests/test_gold_final.py)
- [x] **1.26 — Cập nhật chương 3.** Thay số liệu cũ bằng nguồn gốc 300 nhãn, kappa trước phân xử, cách xử lý 34 ID và phân bố cuối (71 bearish, 143 neutral, 86 bullish). Ghi giới hạn kiểm chứng nguồn gốc bộ nhãn nhóm vì file trong repo chỉ chứa `id,label`, còn lý do được lưu cục bộ. [Chương 3](../report/ch3_data.md)
- [x] **Tổng hợp RQ1 trên validation.** Dùng bảng E2/E9/E10 của TV2 và bổ sung E5 khi TV3 bàn giao. Với E9, nêu rõ hai validation khác nhau, thống kê ID bị lộ và so sánh mô tả. Với E10, so ghép cặp theo seed trên cùng validation với mốc sạch, báo Macro-F1 và CI 95% cho toàn tập, nhóm lộ và nhóm sạch. Tách bản sao chính xác và cặp gần trùng, giữ cả kết quả đi ngược giả thuyết. [Bảng RQ1 hiện tại](../results/rq1_validation.md)

## 1.25 — Bàn giao công cụ chấm test tối 05/12

- [x] **Viết `evaluate/test_sets.py`.** Cung cấp `load_test_set(name, root=".")` cho T1 FNS, T2 gold 2026 và T3 PhraseBank AllAgree. Kiểm tra SHA-256 nguồn trước khi đọc nhãn, kiểm tra số mẫu T1 = 1.791 và T2 = 300. Thống nhất với TV2/TV3 cách lấy đầu vào cho bước dự đoán.
- [x] **Viết `evaluate/run_test.py`.** Chỉ cho phép gọi tay với `--final-run`, từ chối nếu đã có `RUN_ONCE.json`. Kiểm tra đủ file và đúng ID theo bảng cấu hình đã chốt trước khi chấm. Dùng chung `evaluate.metrics.score` và `evaluate.stats.compare` cho Macro-F1, F1 từng lớp, ma trận nhầm lẫn, bootstrap ghép cặp và McNemar. Với suy giảm T1–T2 của E2 và E5, dùng bootstrap độc lập. Chỉ thực hiện các so sánh đã chốt. [Cấu hình và so sánh đã chốt](../results/final_configs.md)
- [x] **Ghi kết quả và thông tin lần chạy.** Sinh `results/test/test_scores.json`, `test_results.md` và `RUN_ONCE.json` theo hướng dẫn. Bảng tiếng Việt ghi trung bình ± độ lệch chuẩn qua các seed và CI theo từng seed. Ghi thời điểm UTC, commit, trạng thái cây làm việc và SHA-256 của đầu vào.
- [x] **Thêm `tests/test_run_test.py` với dữ liệu giả.** Kiểm tra hash hoặc số mẫu sai, thiếu cờ xác nhận, đã có dấu chạy, thiếu file dự đoán, CI bootstrap độc lập trên ví dụ nhỏ và một lượt chấm giả đủ ba đầu ra. Chạy bộ unit test theo hướng dẫn 1.25.
- [ ] **Bàn giao qua PR lấy `Kaorichan/week5` làm base.** Đã mở [PR #44](https://github.com/thienandinh29/financial-sentiment-dl/pull/44) từ `tv1/week5`, cập nhật `MAP.md`, `docs/WEEK5.md`, `context/decisions.md` và rà staged diff. PR chờ thành viên khác review trước khi gộp.

## Điều kiện chuyển sang tuần 6

- [ ] Xác nhận đủ checkpoint và file dự đoán theo cấu hình đã chốt trước khi chấm. TV1 phụ trách E0 (`seed1`) trên T1–T3 trong S4, fit lại TF-IDF và Logistic Regression chỉ trên train. Lần chấm thật dự kiến **07/12**, gọi tay đúng một lần sau khi nhóm bàn giao đủ đầu vào. Trong tuần 5 chỉ dùng validation cho thực nghiệm và dữ liệu giả để kiểm tra công cụ chấm.

Ảnh chụp kết quả E5 từ PR #30 đã được tổng hợp cho RQ1. Trạng thái bàn giao checkpoint và dự đoán tuần 6 được kiểm tra riêng.

Đã chuẩn bị PhraseBank AllAgree cục bộ từ revision cố định. Cả sáu file nguồn T1–T3 đều khớp SHA-256. Kiểm tra này chỉ đọc hash. [Thông tin lần tải](../results/downloads/phrasebank.json)

Đã chuẩn bị lệnh giai đoạn A cho E0 ở S4: `python -m models.tfidf_lr --predict-test`. Lệnh fit trên train và ghi ba file dự đoán cùng SHA-256 vào `results/test/E0/seed1/`. Kiểm tra trên dữ liệu giả đã qua. Lần tái lập E0 trên validation cho Macro-F1 0,7095521992 và file dự đoán trùng từng byte với bản đã khóa.
