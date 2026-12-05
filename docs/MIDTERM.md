# Nộp giữa kỳ — thiết kế gói nộp theo tiến độ hiện tại

**ĐỀ XUẤT (05/12/2026), chờ cả nhóm duyệt.** Căn cứ: quy định nộp giữa kỳ môn Học sâu (mục 1–5) và trạng thái
`main` ngày 05/12 (commit `5c4588b`, PR #43). Ngày hạn nộp giữa kỳ **chưa biết** (xem "Câu hỏi mở").

Nguyên tắc: nộp **đúng những gì đã có**, ghi rõ cái chưa có. Không điền số test khi test chưa chạy
(AGENTS.md quy tắc 1, 6). Mốc test duy nhất: 05–07/12 (`results/final_configs.md`).

## 1. Hiện trạng so với yêu cầu

✔ có đủ · ◐ có một phần · ✘ chưa có.

### Mục 1 — Sản phẩm nộp

| Yêu cầu | | Hiện có | Còn thiếu | Ai (đề xuất) |
| --- | --- | --- | --- | --- |
| Báo cáo: bài toán, RQ, kiến trúc, huấn luyện, thiết lập | ◐ | `report/ch2_rnn_cnn.md`, `ch2_transformer.md`, `ch3_data.md` (bản nháp) | Chương 1 (mở đầu, RQ, liên quan); chương 4 (kết quả, ablation, phân tích); chương 5 (kết luận, hạn chế). `ch3_data.md` đoạn cuối còn nói "68 nhãn gold" — gold đã khóa 300 ngày 04/12, phải sửa | TV1 ch1, ch3, ch5; TV2 ch2 + ch4 (RQ2); TV3 ch2 + ch4 (RQ3) |
| Slide thuyết trình | ◐ | Bản nháp 15 trang (`submission/build/Slides_giuaky.pptx`, không commit) | Điền tên nhóm; cập nhật số E5/E7/E8 sau khi TV3 chạy lại; sửa theo ý nhóm | Cả nhóm |
| Poster | ✘ | — | 1 poster, khổ theo yêu cầu giảng viên (hỏi) | TV3 |
| Mã PyTorch: tiền xử lý, huấn luyện, đánh giá, suy luận, config | ◐ | `data/`, `models/`, `train/`, `evaluate/`, `configs/`, 138+ test | **`inference/` rỗng** (chỉ `__init__.py`): chưa có script suy luận; ONNX nằm ở PR #30 chưa gộp | TV2 `inference/predict.py` (CLI, CPU); TV3 ONNX |
| Dataset hoặc đường dẫn + cách tổ chức | ✔ | `data/download.py`, `data/sources.json`, `data/splits/` (chỉ ID + SHA-256), `data/README.md` | Văn bản tiêu đề 2026 **không** nộp được (quyền nhà xuất bản); ghi rõ trong `submission/LIEN_KET_VA_NGUON.md`, hỏi giảng viên có cần xem riêng không | TV1 |
| Kết quả: bảng so sánh, ablation | ✔ validation | `results/rq1_validation.md`, `rq2_validation.md`, `final_configs.md`, `results/E*/` | Bảng **test** (T1–T3) sau khi chạy test; bảng tổng hợp RQ3 trên validation | TV1 (test), TV3 |
| Kết quả: biểu đồ loss/metric | ◐ | `run.json` có `history` từng epoch cho mọi lần chạy; W&B | Chưa có hình. Đã thêm `scripts/plot_curves.py` → `results/figures/curves_<E>.png` | TV2 (xong phần code) |
| Kết quả: hình minh họa, phân tích lỗi | ✘ | Hình EDA ở `results/eda/` | Ma trận nhầm lẫn, phân tích lỗi theo nhóm (TV1 tuần 7), trực quan attention (TV2 tuần 7) | TV1, TV2 |
| Checkpoint hoặc link tải + hướng dẫn tái lập | ✘ | Không có trên GitHub (`.gitignore` đúng) | E1–E4, E13: 15 file `best.pt` trên máy TV2 → tải lên Drive/HF. E5, E7 phải chạy lại sạch; E6, E12 còn hay không (TV3 xác nhận). Link phải mở được cho giảng viên | TV2 (RNN/CNN), TV3 (Transformer) |
| README.md | ◐ | Có khung, RQ, cài đặt | Placeholder tên/MSSV; mục "Tái lập" còn chữ "sẽ có từ tuần 2–3" — thay bằng lệnh thật + bảng "bảng nào do lệnh nào sinh ra" | TV2 chạy thử, TV1 duyệt |
| requirements / environment | ✔ | `requirements.txt`, `requirements.lock` | — | — |
| Tài liệu tham khảo | ✘ | Rải trong `data/README.md` và các chương | Một danh sách trích dẫn chung cho báo cáo | TV1 |
| Video demo, Streamlit/Gradio (nếu có) | ✘ | `app/` rỗng | Không bắt buộc. Gradio là việc TV3 tuần 7; **không đưa vào giữa kỳ nếu chưa xong** | TV3 |
| Bảng thành viên: họ tên, MSSV, vai trò, việc, % (tổng 100%) | ✘ | Khung ở `submission/THANH_VIEN.md` | Điền tên, MSSV, % (nhóm tự thỏa thuận) | Cả nhóm |

### Mục 2 — Hình thức nộp

| Yêu cầu | Việc |
| --- | --- |
| File `Nhom??_TenDeTai_HoTen_MaSV.zip`, HoTen_MaSV là nhóm trưởng | `python scripts/make_submission.py ...` dựng zip từ file **đã track trong git** (không thể lọt `.env`, `data/raw`, `.pt`, `.onnx`). Tên đúng mẫu, bỏ dấu |
| Chỉ nhóm trưởng nộp | TV1 (nhóm trưởng theo README) nộp |
| Dataset/checkpoint lớn → link, giảng viên có quyền | Điền `submission/LIEN_KET_VA_NGUON.md`; **mở link bằng tài khoản khác** trước khi nộp |
| Bản in 01 cuốn báo cáo, slide, poster | Chốt khổ giấy và nơi in; in sau khi PDF cuối đã duyệt |

### Mục 3–4 — GitHub và tiến độ

| Yêu cầu | | Ghi chú |
| --- | --- | --- |
| Mỗi sinh viên có GitHub cá nhân, chia sẻ giảng viên | ? | Repo **private**: thêm giảng viên làm collaborator; mỗi người gửi username cho giảng viên |
| Một repo chính, có lịch sử commit | ✔ | 153 commit, 4 tên tác giả. **63 commit mang tên tác giả `unknown`** (cấu hình `git config user.name` sai); đổi tên cho các commit sau (`git config user.name "<tên thật>"`), commit cũ giữ nguyên (không viết lại lịch sử `main`) |
| Cấu trúc data / models / train / evaluate / inference / experiments / demo | ◐ | Có `data`, `models`, `train`, `evaluate`, `inference`; "experiments" = `configs/` + `results/`; "demo" = `app/` (rỗng). Ghi ánh xạ này trong README |
| Không dồn commit sát hạn | ✔ | Commit đều từ 22/10 |
| Issues/Projects phân công | ✘ | `gh issue list` rỗng. Không bắt buộc ("khuyến khích"); nếu làm, tạo ~10 issue từ bảng mục 3 |
| PR/branch | ✔ | PR #1–#43 |
| Lưu cấu hình + kết quả baseline, cải tiến, ablation | ✔ | `configs/E*.yaml` + `results/E*/run.json` (commit, seed, GPU, thư viện) |
| Log huấn luyện | ✔ | W&B tùy chọn (`train/wandb_log.py`) + `history` trong `run.json` |

### Mục 5 — Tái lập và trung thực

| Yêu cầu | | Ghi chú |
| --- | --- | --- |
| Mọi mô hình bằng PyTorch | ✔ | (E0 là scikit-learn làm tham chiếu; E11 là Qwen suy luận, không huấn luyện — nói rõ trong báo cáo) |
| Mỗi RQ có thực nghiệm | ◐ | RQ1: E9, E10 (BiLSTM xong; **DistilBERT chưa**, PR #30). RQ2: E1–E4, E13 xong trên validation. RQ3: E5–E7, E11, E12 trên validation; **E8 chưa chạy** |
| Ablation bắt buộc | ✔ | E3 (attention), E4 (GloVe), E13 (focal), E7 (đóng băng) — validation |
| Baseline, so sánh công bằng, ghi split/tham số/metric/môi trường/seed | ✔ | `run.json`, `SPEC.md`, `final_configs.md` |
| Ghi nguồn dataset, pretrained, mã tham khảo, **công cụ AI** | ◐ | README chỉ nói "Claude" một câu. Viết đầy đủ ở `submission/LIEN_KET_VA_NGUON.md` (Claude, Qwen2.5-7B tạo nhãn mềm, MiniLM) và đưa vào báo cáo |
| Hiểu và giải thích được mô hình pretrained | — | Chuẩn bị bộ câu hỏi họp "hiểu bài" (`docs/meetings/`) |

## 2. Rủi ro cần xử lý trước khi nộp

1. **PR #44 (TV1) có base là `Kaorichan/week5`, không phải `main`.** Gộp vào đó thì công cụ chấm test không lên `main`
   (đã xảy ra với #12, #25). Đổi base sang `main` trước khi gộp.
2. **PR #30 (TV3) chưa gộp:** E8, E9_E5, E10_E5, ONNX, `models/transformer.py` mới đều nằm ở đó. Không có nó thì RQ1 và RQ3
   chỉ có nửa số liệu.
3. **E5, E7 chạy "dirty"** (`a53d388`): số validation hiện tại chưa sạch; `final_configs.md` yêu cầu chạy lại. Nếu nộp trước khi
   chạy lại, ghi rõ "chạy cây làm việc có thay đổi" kèm số.
4. **Checkpoint chưa ở đâu cả** ngoài máy TV2 và phiên Colab. Làm sớm nhất, vì mất là mất.
5. **Test chưa chạy.** Chỉ nộp validation, hoặc đợi chạy test (xem kịch bản).
6. Văn bản 2026 không được vào zip, ngay cả trong notebook output hay `results/`: chạy `scripts/make_submission.py --dry-run`
   và `git grep` vài tiêu đề mẫu trước khi nộp.

## 3. Hai kịch bản nộp

| | A. Nộp trước khi chạy test | B. Nộp sau 07/12 |
| --- | --- | --- |
| Kết quả | Chỉ validation, ghi rõ "test chưa chạy theo kế hoạch tuần 6" | Thêm bảng T1–T3, CI 95%, McNemar |
| Ưu | Không phụ thuộc E8/checkpoint chạy lại | Đủ RQ3 suy giảm (T1 → T2) |
| Nhược | RQ3 "suy giảm trên 2026" chưa có số | Phải xong checkpoint trước; test chỉ chạy một lần |
| Chọn khi | Hạn giữa kỳ ≤ 07/12 | Hạn giữa kỳ sau 07/12 |

Không chạy test sớm để "có số nộp": test chạy một lần, sau khi mọi lựa chọn đã chốt (đã chốt 04/12).

## 4. Khung báo cáo giữa kỳ (tiếng Việt) và slide

| Chương | Nội dung | Nguồn có sẵn | Trạng thái |
| --- | --- | --- | --- |
| 1 Mở đầu | Bài toán, động lực, RQ1–RQ3, đóng góp, bố cục | `SPEC.md`, `docs/Proposal.pdf` | ✘ |
| 2 Mô hình | 2.1–2.7 RNN/CNN/attention; Transformer, chưng cất | `report/ch2_*.md` | ✔ nháp |
| 3 Dữ liệu và thiết lập | Nguồn, cụm gần trùng, split, nhãn 2026, kappa, E10 | `report/ch3_data.md` | ◐ cập nhật gold 300, kappa 0,51 |
| 4 Kết quả | Bảng so sánh, ablation, đường cong huấn luyện, RQ1–RQ3, phân tích lỗi | `results/rq*_validation.md`, `results/figures/` | ◐ |
| 5 Kết luận | Trả lời RQ, hạn chế, hướng tiếp | — | ✘ |
| Phụ lục | Bảng thành viên, công cụ AI, tái lập, tài liệu tham khảo | `submission/` | ◐ |

Slide (~14 trang, 10–12 phút): 1 tiêu đề · 2 bài toán · 3 RQ · 4 dữ liệu và split theo cụm · 5 vì sao rò rỉ (E9/E10) ·
6 mô hình RNN/CNN · 7 mô hình Transformer + chưng cất · 8 RQ1 · 9 RQ2 ablation · 10 RQ3 · 11 đường cong huấn luyện ·
12 phân tích lỗi · 13 hạn chế · 14 phân công và đóng góp. Mỗi người nói phần của mình (cô/thầy hỏi theo vai trò).

## 5. Thứ tự làm (D = ngày nộp giữa kỳ; chưa biết D)

| Khi | Việc | Ai |
| --- | --- | --- |
| Ngay | Đổi base PR #44 sang `main`, gộp #30 và #44 sau khi người khác xem | TV1, TV3 |
| Ngay | Tải 15 checkpoint E1–E4, E13 lên Drive; chạy lại E5, E7 sạch; lưu checkpoint | TV2, TV3 |
| D−10 | Chạy `scripts/plot_curves.py` cho mọi thí nghiệm; điền README tái lập; sửa `ch3_data.md` | TV2, TV1 |
| D−8 | `inference/predict.py` (CPU, E2); chương 4 phần RQ2/RQ3 | TV2, TV3 |
| D−7 | Khóa mã nguồn (không đổi hành vi sau mốc này); điền `submission/*` | Cả nhóm |
| D−5 | Báo cáo bản đầy đủ; slide; poster | Cả nhóm |
| D−3 | TV2 chạy lại từ README trên máy sạch; mở link bằng tài khoản khác | TV2 |
| D−2 | `make_submission.py --dry-run`, rồi dựng zip; in báo cáo | TV1 |
| D | TV1 nộp. Sau đó mở zip và chạy `python -m unittest` từ thư mục giải nén | TV1 |

## 6. Câu hỏi mở (nhóm quyết)

1. Hạn nộp giữa kỳ là ngày nào? (quyết kịch bản A hay B)
2. Số nhóm, tên đề tài chính thức, họ tên và MSSV nhóm trưởng (dùng cho tên zip).
3. Tỷ lệ đóng góp %: nhóm tự thỏa thuận; không lấy từ số commit.
4. Khổ poster, có cần video demo không (hỏi giảng viên).
5. Giảng viên có cần xem văn bản tiêu đề 2026 không? Nếu có, chỉ cho xem riêng, không đưa vào zip.
6. Github username của giảng viên để thêm làm collaborator.

## 7. Công cụ trong repo cho gói nộp

```powershell
python scripts/plot_curves.py results/gpu/E2 results/E1 results/E5 --out results/figures
python scripts/make_submission.py --group <N> --title "<TenDeTai>" --leader "<Họ tên>" --student-id <MSSV> --extra <thư mục PDF, slide, poster> --dry-run
```

Bỏ `--dry-run` để ghi zip. Script thoát với mã 1 nếu có file bị từ chối hoặc file > 25 MB.
