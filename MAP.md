# MAP — tìm gì ở đâu

Cập nhật file này trong cùng commit mỗi khi tạo hoặc di chuyển file/thư mục.

## File gốc

| File | Nội dung |
| --- | --- |
| `README.md` | Giới thiệu dự án, cài đặt, tái lập (cho người đọc) |
| `AGENTS.md` | Quy tắc chung cho mọi trợ lý AI |
| `CLAUDE.md` | Quy tắc riêng cho Claude Code (nhập AGENTS.md) |
| `CLAUDE.local.md` | Sở thích cá nhân, không commit |
| `SPEC.md` | RQ, dữ liệu, ma trận thí nghiệm E0–E13, tiêu chí hoàn thành |
| `PLAN.md` | Việc từng tuần theo thành viên, có checkbox |
| `MAP.md` | File này |
| `.env.example` | Mẫu biến môi trường; secrets thật nằm trong `.env` (không commit) |
| `.gitattributes` | Giữ xuống dòng cố định cho các file split và dữ liệu nguồn có SHA-256 |
| `.worktreeinclude` | File bị gitignore được sao chép vào mỗi worktree song song (`.env`) |
| `requirements.txt` | Thư viện trực tiếp (sửa file này khi thêm thư viện) |
| `requirements.lock` | Phiên bản ghim chính xác cho mọi lần chạy (`pip install -r requirements.lock`) |

## Đầu ra TV1 tuần 1

| File/đường dẫn | Nội dung |
| --- | --- |
| `data/download.py` | Tải nguồn ghim revision, chuyển JSONL có ID ổn định; chỉ giải nén GloVe 100d |
| `data/sources.json` | Repo, revision bất biến và tên file của ba nguồn dữ liệu |
| `scripts/run_metadata.py` | SHA-256 và provenance Git/config/seed/thư viện/CPU/thời gian |
| `scripts/eda.py` | EDA FNS và đếm PhraseBank; dùng tokenizer TV2, có chế độ whitespace tạm |
| `scripts/feasibility.py` | Chạy script dedup TV2 từ checkout riêng; ghim MiniLM, tính trần rò rỉ thô |
| `tests/test_week1_data.py` | Fixture tổng hợp kiểm tra tải/chuyển đổi, EDA, trần rò rỉ; không đánh giá tập test |
| `results/downloads/{fns,phrasebank,glove}.json` | Lịch sử tải, SHA-256 nguồn/đầu ra và môi trường |
| `results/eda/team/` | `summary.json`, `class_distribution.png`, `length_distribution.png` |
| `results/feasibility/` | `run.json`; `fns/` và `fns-lexical/` chứa `pairs.csv`, `clusters.csv`, `summary.json` (ID/điểm, không văn bản) |
| `results/TV1_WEEK1.md` | Báo cáo kết quả, lệnh tái lập và bàn giao các việc cần nhóm xác nhận |
| `data/cache/tv2-{glove,dedup}/` | Worktree dependency TV2 ở commit cố định, không commit nội dung vào nhánh TV1 |

## Thư mục

| Thư mục | Nội dung | Phụ trách |
| --- | --- | --- |
| `plan/` | Checklist TV1: `plan_tv1_week2.md`, `plan_tv1_week3.md`, `plan_tv1_week4.md` và `plan_tv1_week5.md` | TV1 |
| `context/` | Quyết định đã chốt và lý do (`decisions.md`) | Cả nhóm |
| `configs/` | Mỗi thí nghiệm một YAML; `E2.yaml` là mẫu; `E1.yaml` (TextCNN); `E3.yaml` (BiLSTM max-pooling), `E4.yaml` (embedding ngẫu nhiên), `E13.yaml` (focal loss), `E9_E2.yaml` (E2 trên `random_split.jsonl`), `E10_E2_{05,10,20}.yaml` (E10 rò rỉ trên E2, đọc manifest của TV1); `E5.yaml` (DistilBERT fine-tune); `E6.yaml` (DistilBERT + chưng cất nhãn mềm LLM); `E7.yaml` (DistilBERT đóng băng encoder); `E8.yaml` (FinBERT); `E9_E5.yaml` (DistilBERT trên `random_split.jsonl`); `E10_E5_{05,10,20}.yaml` (DistilBERT rò rỉ validation Option-A); `E12.yaml` (DistilBERT + nhãn cứng LLM) | Theo RQ |
| `data/` | Script tải dữ liệu, `splits/` (split + SHA-256); quy tắc trong `data/README.md` | TV1 |
| `labeling/` | Hướng dẫn gán nhãn, nhãn test 2026 (không kèm văn bản), kappa | TV1 |
| `models/` | TextCNN, BiLSTM-Attention, Transformer (`transformer.py` cho E5, E6, E7, E8, E9_E5, E10_E5_*, E12, hỗ trợ manifest E10 & opt-in W&B), nhãn mềm LLM (`llm_soft_labels.py`), chưng cất; `tokenizer.py` tách từ, `embeddings.py` từ điển + GloVe cho RNN/CNN; `registry.py` tên mô hình → hàm dựng; `textcnn.py` (E1); `bilstm_attention.py` (E2, E3) | TV2, TV3 |
| `train/` | Vòng huấn luyện chung: `data.py` đọc split (kiểm SHA-256), `losses.py`, `loop.py`, `runlog.py`, `run.py` (`python -m train.run --config ...`) | TV2 |
| `evaluate/` | Metric (`metrics.py`), bootstrap, McNemar, robustness | TV1, TV3 |
| `inference/` | `predict.py`: dự đoán một tiêu đề bằng checkpoint E1, E2, E5, E8 (kiểm SHA-256) | TV2 |
| `app/` | `demo.py`: demo Gradio (test: `tests/test_demo.py`) | TV2 (nhận từ TV3 15/12) |
| `notebooks/` | Notebook thiết lập Colab (`notebooks/colab_setup.ipynb`), đánh giá prompt P1/P2/P3 (`notebooks/llm_prompts.ipynb`), chạy E5/E7 + nhãn mềm P2 (`notebooks/week3_transformer_and_soft_labels.ipynb`), chạy E12/E6 (`notebooks/week4_e12_and_e6_distillation.ipynb`), và chạy E8/E9/E10 + ONNX Tuần 5 (`notebooks/week5_e8_e9_e10_and_onnx.ipynb`) | TV3 |
| `scripts/` | EDA, tiện ích dữ liệu; `review_pairs.py`, `dedup.py`, `export_headlines.py` (TV1/TV2); `export_onnx.py` xuất ONNX FP32/INT8 & đo latency CPU (TV3) | TV1, TV3 |
| `tests/` | Test nhỏ cho từng thay đổi hành vi (`python -m unittest`) | Cả nhóm |
| `report/` | Các chương báo cáo (tiếng Việt); `figures/`: sơ đồ kiến trúc, vẽ bằng `scripts/draw_architecture.py` | Theo chương |
| `results/` | Bảng kết quả, log, hình (không checkpoint); `results/smoke/` (`env.json`, `distilbert.json`, `qwen.json`, `gpu_budget.md`, `contribution_report.md`); `results/E1`–`E4/seed{1,2,3}/` (`run.json`, `preds_validation.jsonl`, `vocab.json`), `results/rq2_validation.md` (bảng RQ2 tạm + so ghép cặp E3/E4 với E2); `results/E5/seed{1,2,3}/`, `results/E6/seed{1,2,3}/` (kèm `grid.md`, `grid.json`, `grid/T*_alpha*/seed1/`), `results/E7/seed{1,2,3}/`, và `results/E12/seed{1,2,3}/` (`run.json`, `preds_validation.jsonl`); `results/llm_soft_labels/` (`p2_soft_labels.jsonl`, `run.json`) | Cả nhóm |
| `docs/` | Proposal, kế hoạch chi tiết (PDF); `WEEK1.md`–`WEEK5.md` việc chi tiết + checkpoint từng tuần; `guides/` hướng dẫn từng bước cho từng thành viên; `meetings/` chương trình + bộ câu hỏi họp "hiểu bài"; `WEEK1.md`, `WEEK2.md` việc chi tiết + checkpoint từng tuần | Cả nhóm |
| `.claude/` | Cấu hình Claude Code dùng chung (`settings.json`) | Cả nhóm |

## Week 2 TV1 files

- `scripts/sample_pairs.py`: seeded manual-review sample.
- `scripts/pick30.py` and `tests/test_pick30.py`: seeded trial-ID selection and checks.
- `scripts/summarize_manual_check.py` and `tests/test_manual_check.py`: validate and summarize completed human reviews.
- `scripts/trial_agreement.py` and `tests/test_trial_agreement.py`: pairwise agreement and kappa for three complete trial annotation files.
- `results/feasibility/fns/` and `results/feasibility/run.json`: TV1 week 1 cluster and pair artifacts with provenance; `manual_check_100.csv` holds the seeded review sample.
- `scripts/make_splits.py` and `tests/test_make_splits.py`: split generation and checks.
- `scripts/recluster_092.py` and `tests/test_recluster_092.py`: derive clusters at the approved cosine threshold from the preserved pair artifact; outputs are in `results/feasibility/fns-cosine092/`.
- `data/splits/cluster_split.jsonl`, `random_split.jsonl`, `SHA256SUMS`, `summary.json`: proposed splits, checksums and generation metadata, pending group review.
- `tests/test_review_gate.py`: checks that split generation requires the completed sampled review.
- `configs/E0.yaml`, `models/tfidf_lr.py`, `tests/test_tfidf_lr.py`: E0 baseline and checks.

- `labeling/trial30_ids.csv`: 30 trial IDs (ID only; URLs removed 02/12 because their slugs repeat the 2026 headline text) sampled from the 2026 candidate pool; exclude these IDs when selecting the final test set.
- `data/raw/headlines_2026/trial30_to_read.txt`, `trial30_blank.csv`: local-only reading copy and blank annotation template for the 30 trial IDs.
- `labeling/llm_annotations/`: LLM-made labels kept for the record, **not gold** (see its `README.md`): `trial/tv1.csv`, `tv2.csv`, `tv3.csv` (trial 30), `trial_agreement.json` and `trial_adjudication.csv` (computed from those files), `round1/tv3.csv` (68 test headlines). Not to be opened while hand-labeling or compared with gold before week 6.
- `labeling/gold/`: human gold labels (`id,label,reason`), hand-labeled without AI. `tv2_round1.csv` (68) and `tv2_missing120.csv` (120 IDs no other gold file covers) are TV2's; `group_approved_week4.csv` holds the 112 group-approved additions as `id,label` (PR #25; source reasons stored locally by TV1).
- `labeling/second/tv2_on_group112.csv`: TV2's hand labels on the 112 IDs the group-approved file covers; second-annotator data for agreement, not gold (decision 02/12).
- `scripts/gold_agreement.py`, `tests/test_gold_agreement.py`: agreement, Cohen kappa and confusion counts between two label files; `results/labeling/agreement_tv2_vs_group.json` (TV2 vs group, 112 IDs).
- `notebooks/week5_rnn_e2_e9_e10_colab.ipynb`: Colab T4 runner for TV2 — reruns E2 on GPU as the baseline, then E9_E2 and E10_E2 (5/10/20%, skipped until the manifests are on `main`); checks data SHA-256 and a clean tree, logs to W&B when the `WANDB_API_KEY` secret is set, writes to `results/gpu/` and zips them for download.
- `configs/E9_E2.yaml`: E2 on `data/splits/random_split.jsonl` (RQ1).
- `results/gpu/{E2,E9_E2}/seed{1,2,3}/` (commit `dc275f7`) and `results/gpu/E10_E2_{05,10,20}/seed{1,2,3}/` (commit `60f0369`): Colab T4 runs, clean; `results/rq1_validation.md`: RQ1 table on validation (E9 vs E2 on GPU, exposed vs clean IDs).
- `train/wandb_log.py` and `tests/test_wandb_log.py`: optional Weights & Biases logging (teacher's request), off unless `WANDB_MODE=online|offline`; per-step gradient norm by module, weight/gradient histograms every 50 steps, per-epoch loss and Macro-F1, final provenance; numbers and IDs only. Key goes in `.env` as `WANDB_API_KEY`.
- `train/data.py` `apply_leak_manifest` and `tests/test_leak_manifest.py`: E10 overlay — adds validation donors from an ID-only manifest (SHA-256 checked) to train, keeps full validation; used when a config sets `data.leak_manifest`; `run.json` records a `leak` summary.
- `scripts/predict_test_rnn.py`, `tests/test_predict_test_rnn.py`: stage A of the test run for TV2's models (E1–E4, E13): `--check-validation` re-predicts validation from each checkpoint (no test data; all 15 match exactly on 05/12), `--final-run` (week 6, by hand) writes `results/test/<E>/seed<k>/preds_T{1,2,3}.jsonl` + provenance via TV1's `load_test_set`, never reads test labels, refuses to overwrite. Ran 12/12: `results/test/E{1,2,3,4,13}/seed<k>/provenance.json` (checkpoint/vocab SHA-256, counts), `results/test/tv2_predictions_run.json` (run metadata) and `results/test/TV2_SHA256SUMS` (SHA-256 of the 27 prediction files, which stay out of git and go to TV1 by zip).
- `results/final_configs.md`: frozen list for the single week-6 test run — which config/commit/checkpoint runs on which test set (T1 FNS, T2 2026 gold, T3 PhraseBank), the pre-registered comparisons, and the checkpoints still missing.
- `labeling/gold_final.csv` (**khóa 04/12**, SHA-256 `637c9827…`) and `labeling/adjudication.csv`: the 300 final test gold labels and the 34 team adjudications (`id,final_label,reason`, no headline text); `tests/test_gold_final.py` fails if the locked file changes.
- `tests/test_gold_coverage.py`: checks TV2's gold and second-annotator files cover the 300 test IDs exactly once.
- `tests/test_gold_labels.py`: checks every `labeling/gold/<annotator>_round<k>.csv` (and TV1's `tv1_double100.csv`, if present) against `assignment.csv`, and the group-approved additions.

- `evaluate/robustness.py`, `tests/test_robustness.py` (week 6, TV2): four seeded text perturbations (`typo`, `ticker`, `upper`, `lower`), `robustness_report(predict_fn, examples)` (Macro-F1 drop with paired bootstrap CI, share of changed predictions) and a CLI for E1–E4, E13 on **validation only** (`python -m evaluate.robustness --experiment E2 --out results/robustness/E2_validation.json`). TV3 reuses `robustness_report` with their own predict function. `results/robustness/E{1,2,3,4,13}_validation.json`: 3 seeds each (clean Macro-F1 equals the stored validation run exactly); `results/robustness/<E>/seed<k>/preds_{clean,typo,ticker,upper,lower}.jsonl`: per-ID predictions (ID + probs, no text). `--compare A B --kinds ...` runs the pre-registered drop comparisons (`compare_drops`, paired bootstrap; plan in `context/decisions.md` 10/12). `docs/guides/TV3-tuan6.md`: step-by-step guide for TV3 to run the same set on E5–E8, E12 (and E11) on Colab. `docs/guides/TV3-tuan6-test.md`: TV3 stage A of the test run — write `results/test/<E>/seed<k>/preds_T*.jsonl` for E5–E8, E12, E11 (45 files) after a validation check of all 15 checkpoints; never reads test labels.

## Midterm submission files

- `docs/MIDTERM.md`: proposed plan for the midterm package — requirement-by-requirement status, risks, two submission scenarios, report/slide outline, order of work, open questions.
- `submission/THANH_VIEN.md`, `submission/LIEN_KET_VA_NGUON.md`: templates for the member/contribution table and for download links, data/model sources and AI tools used (fill in before submitting).
- `scripts/make_submission.py`, `tests/test_make_submission.py`: build `Nhom??_TenDeTai_HoTen_MaSV.zip` from git-tracked files only; refuses `.env`, `data/raw`, checkpoints, ONNX.
- `report/ch1_intro.md`, `ch4_results.md`, `ch5_conclusion.md`, `phu_luc.md`: midterm draft chapters (validation results only; places marked **[CẬP NHẬT]** change after TV3's clean reruns). `phu_luc.md` holds the AI-tool disclosure, sources and reproduction steps.
- `report/tom_tat.md`, `report/tai_lieu_tham_khao.md`: abstract, and the one reference list for all chapters (a test checks that every entry is cited and every citation is listed).
- `scripts/plot_ci.py`, `tests/test_plot_ci.py`: 95% CI chart of the 16 test comparisons from `results/test/test_scores.json` (`report/figures/test_ci.png`; `--slide` draws seven of them).
- `scripts/plot_confusion.py`, `tests/test_plot_confusion.py`, `report/figures/confusion_E5.png`: pooled 3-seed confusion matrices of E5 on T1 and T2 with row percentages and counts (report Figure 4.2, slide 13), read from `results/test/test_scores.json`; nothing is rescored (`python scripts/plot_confusion.py --experiment E5`).
- `scripts/draw_architecture.py`: draws the six architecture diagrams in `report/figures/` (pipeline, code, TextCNN, BiLSTM-Attention, DistilBERT, distillation).
- `scripts/build_report.py`, `tests/test_build_report.py`: merge all `report/*.md` into `submission/build/BaoCao_cuoiky.html` and `.pdf` (`--stage midterm` gives `BaoCao_giuaky`; `--note` adds a status line to the cover) (Edge/Chrome headless; MathJax from CDN, needs internet). `submission/build/` is gitignored; pass it to `make_submission.py --extra`.
- `scripts/plot_curves.py`, `tests/test_plot_curves.py`: loss and validation Macro-F1 per epoch from `run.json` history; figures in `results/figures/curves_<E>.png`.
- `scripts/summarize_runs.py`, `tests/test_summarize_runs.py`: one training-log table from every `run.json` (run, seed, commit, clean tree, device, start time, minutes, epochs, best epoch, validation Macro-F1; skips archive/feasibility/power/test); output `results/training_log.md` for the teacher.
- `scripts/build_training_log_xlsx.py`, `tests/test_build_training_log_xlsx.py`: Excel version `results/training_log.xlsx` — Summary (per-experiment mean/std validation Macro-F1 as formulas over Runs, bar chart; E6 grid rows last, not charted), Runs (one row per run), Epochs (per-epoch loss/Macro-F1), About. Validation only.

## Week 2 TV3 files

- `evaluate/metrics.py` and `tests/test_metrics.py`: shared evaluation module (`read_preds`, `score`, `validation_gold`) and hand-computed unit tests.
- `notebooks/colab_setup.ipynb`: updated to read ID-only splits via `train.data.load_split_data` and prepare FNS raw data via `data/download.py --only fns`.
- `configs/llm_prompts.yaml` and `notebooks/llm_prompts.ipynb`: P1/P2/P3 prompt templates and Colab T4 validation evaluation + top-10 logits diagnostic notebook.
- `results/E11/{P1,P2,P3}/preds_validation.jsonl`: validation predictions (1,791 rows each) for `Qwen/Qwen2.5-7B-Instruct` (`nf4-4bit`).
- `results/llm_prompts/top10_check.json` and `results/llm_prompts/contribution_report_week2.md`: validation metrics, ABC token probability mass diagnostics (selecting `P2` with `macro_f1 = 0.7934`), and TV3 Week 2 contribution report.

## Week 3 TV3 files

- `configs/E5.yaml` and `configs/E7.yaml`: DistilBERT fine-tune (`freeze_encoder: false`) and frozen-encoder (`freeze_encoder: true`) experiment configs on `cluster_split.jsonl` (`8c2c35ea...`).
- `models/transformer.py` and `tests/test_transformer.py`: Transformer training/evaluation runner (weighted CE, AdamW `lr=2e-5`, linear warmup 10%, weight decay 0.01, FP16 AMP, early stopping on `val_macro_f1`) and unit tests.
- `results/E5/seed{1,2,3}/{run.json,preds_validation.jsonl}` and `results/E7/seed{1,2,3}/{run.json,preds_validation.jsonl}`: Three-seed Tesla T4 validation outputs (1,791 records per file) for full fine-tuning (`E5`: `0.8030 ± 0.0054` Macro-F1) and frozen-encoder training (`E7`: `0.5913 ± 0.0023` Macro-F1).
- `models/llm_soft_labels.py` and `tests/test_llm_soft_labels.py`: resumable P2 soft-label generator for the 2026 `train_unlabeled` pool (`1,409` eligible GDELT headlines from `data/raw/headlines_2026/headlines.jsonl`, `SHA-256: 28bd2f3d...`) with strict SHA-256 verification, `trial30_ids.csv` (`30` IDs), `test300_ids.csv`, and `assignment.csv` (`300` IDs) exclusion guards (`330` excluded IDs total), and text-free output validation.
- `results/llm_soft_labels/{p2_soft_labels.jsonl,run.json}`: Completed Colab T4 `Qwen/Qwen2.5-7B-Instruct` (`nf4-4bit`, prompt `P2`) soft-label predictions (`1,409` text-free records with `probs`, `letter_logp`, `abc_mass`, `top1_is_letter`; `min_abc_mass = 0.989`, `mean_abc_mass = 0.9998`, `share_top1_is_letter = 1.0`).
- `notebooks/week3_transformer_and_soft_labels.ipynb`: Colab T4 execution notebook for Tasks 3.9 (`E5`), 3.10 (`E7`), and 3.11 (`P2` soft labels with SHA-256 check, resumable execution, integrity verification, and zip export).
- `results/rq3_week3_contribution_report.md`: TV3 Week 3 implementation, E5/E7 3-seed validation results, completed Task 3.11 P2 soft-label validation, completed Task 3.12 Round 1 human labeling audit, and AI transparency report.

## Week 3 TV1 files

- `evaluate/stats.py`, `tests/test_stats.py`: paired bootstrap and exact McNemar on aligned validation predictions.
- `scripts/simulate_power.py`, `tests/test_simulate_power.py`, `results/power/`: synthetic detection simulation, assumptions, table and provenance.
- `results/E0/seed1/`: E0 validation predictions and run provenance.
- `scripts/pick300.py`, `tests/test_pick300.py`: seeded selection and balanced two-round human assignment of 300 RSS IDs (input remains local).
- `scripts/audit_leakage_capacity.py`, `tests/test_audit_leakage_capacity.py`, `results/feasibility/E10_frozen_split.md`: ID-only feasibility audit of frozen-split clusters.
- `labeling/test300_ids.csv`, `labeling/assignment.csv`, `labeling/test300_selection.json`: selected RSS IDs (ID only; URLs removed because their slugs repeat headline text), two-round assignments, and selection provenance (no headline text).
- `data/raw/headlines_2026/labeling_packets/`: local-only reading copies and blank label templates for each annotator and round; headline text remains local and must not be staged.
- `data/raw/headlines_2026/labeling_packets/double100_group_labels.csv`: local 100-ID group annotation file with normalized labels.
- `data/raw/headlines_2026/labeling_packets/group_pending_ids.txt`: local list of selected IDs missing from both known annotation sources, in selection order.
- `data/raw/headlines_2026/labeling_packets/group_next45_{read,blank}.csv`: local reading packet and blank annotation form for the first 45 missing IDs.
- `data/raw/headlines_2026/labeling_packets/group145_labels.csv`: local combined 100 + 45 ID and label file. Original annotation files retain the reasons and issue notes.
- `data/raw/headlines_2026/labeling_packets/group_review_rows.txt`: local review list with source file paths, row numbers and flags for the two group annotation packets.
- `data/raw/headlines_2026/labeling_packets/group_conflicting_ids.txt`: local list of IDs whose recorded label differs between group annotations and repository gold.
- `scripts/make_leakage.py`, `tests/test_make_leakage.py`, `tests/test_make_leakage_cli.py`: seeded validation-only ID overlays, hash checks and synthetic tests; used in training through `train.data.apply_leak_manifest` (E2) and `models/transformer.py` (E5).

## Week 4 TV1 files

- `results/E10/README.md`, `results/E10/manifests/`: hướng dẫn E10, overlay ID và SHA-256.
- `report/ch3_data.md`: bản nháp chương dữ liệu và giới hạn thực nghiệm.
- `results/E0/seed1/run_previous_20261122.json`: metadata lần chạy E0 trước, giữ lại để đối chiếu.

## Week 4 TV3 files

- `configs/E12.yaml` and `configs/E6.yaml`: DistilBERT + P2 hard pseudo-labels (`pseudo_mode: hard`) and DistilBERT + P2 soft-label knowledge distillation (`pseudo_mode: soft`, `distill_alpha: 0.7`, `distill_temperature: 2.0`) configs.
- `models/transformer.py` and `tests/test_transformer.py`: extended with `load_pseudo_labeled_examples` (hard argmax and temperature-scaled soft targets `softmax(letter_logp / T)`, strict SHA-256 check and 330 trial/test + FNS split exclusion guards), `distillation_kl_loss` ($\alpha \cdot T^2 \cdot \mathrm{KL}$), FNS-train-only class weights preservation, and 9-point validation grid search runner `run_e6_grid_search`.
- `results/E12/seed{1,2,3}/{run.json,preds_validation.jsonl}`: Three-seed Tesla T4 validation outputs (`working_tree_dirty: false`) for hard pseudo-label student `E12` (`Macro-F1 = 0.8089 ± 0.0080`).
- `results/E6/grid.md`, `results/E6/grid.json`, `results/E6/grid/T*_alpha*/seed1/{run.json,preds_validation.jsonl}`, and `results/E6/seed{1,2,3}/{run.json,preds_validation.jsonl}`: 9-point $(T \in \{1,2,4\} \times \alpha \in \{0.3,0.5,0.7\})$ validation grid search on seed 1 (selecting $T^*=2.0, \alpha^*=0.7$ with `val_macro_f1 = 0.8072`) and three-seed Tesla T4 validation outputs (`working_tree_dirty: false`) for soft-label distillation student `E6` (`Macro-F1 = 0.8051 ± 0.0060`).
- `notebooks/week4_e12_and_e6_distillation.ipynb`: Colab T4 runner notebook for Tasks 3.13 (`E12` 3 seeds) and 3.14 (`E6` 9-point validation grid + 3 seeds) enforcing `working_tree_dirty: false`.
- `report/ch2_transformer.md`: Chapter 2 draft (Vietnamese) covering Transformer & self-attention, DistilBERT (`E5` vs. `E7`), LLM `P2` logit extraction, and hard/soft distillation (`E12` vs. `E6`) with verified validation metrics.
- `results/rq3_week4_contribution_report.md`: TV3 Week 4 (Sprint S2) completion, validation, and empirical evaluation report.

## Week 5 TV1 files

- `evaluate/test_sets.py` verifies locked T1–T3 sources by SHA-256. Stage A loads IDs and text via `load_test_texts`. The manual scorer loads labels via `load_test_set`.
- `evaluate/run_test.py` is the manual week 6 scorer. It publishes `results/test/test_scores.json`, `test_results.md` and `RUN_ONCE.json` after validating the prediction matrix.
- `results/test/<E>/seed<k>/preds_T{1,2,3}.jsonl`: the 75 prediction files of that single scoring run (ID + probs, no text), committed 18/12 (E0 pending from TV1) so the bootstrap and McNemar can be recomputed; each matches `RUN_ONCE.json` `prediction_sha256`, kept LF by `.gitattributes`.
- `results/test/E0/seed1/provenance.json` records E0's Stage A run and SHA-256 checksums
  for its three test predictions.
- `tests/test_run_test.py` exercises the loader and scorer with synthetic inputs.
- `models/tfidf_lr.py --predict-test` is the manual week 6 prediction entry point for E0 seed 1. `tests/test_tfidf_lr.py` checks its output contract with synthetic inputs.

## Week 5 TV3 files

- `configs/E8.yaml`: FinBERT (`ProsusAI/finbert`) config copied from `E5.yaml` (changes only `experiment` and `pretrained_name`; must never evaluate on PhraseBank per `SPEC.md`).
- `configs/E9_E5.yaml`: `E5` DistilBERT on frozen `data/splits/random_split.jsonl` (`SHA-256: 1d598f73...`) for natural near-duplicate leakage (`RQ1`).
- `configs/E10_E5_05.yaml`, `configs/E10_E5_10.yaml`, `configs/E10_E5_20.yaml`: `E5` DistilBERT Option-A validation leakage configs pointing to `results/E10/manifests/leakage_{5,10,20}.json` with pinned SHA-256 hashes.
- `models/transformer.py` & `tests/test_transformer.py`: extended with canonical `ID2LABEL`/`LABEL2ID`, `load_leak_manifest`, `apply_leak_manifest`, `evaluate_e10_groups` (subgroups `all`/`exposed`/`clean`/`exact`/`near_only` + `evaluate.stats.compare`), `TransformerWandbLogger` (off by default, supports `WANDB_MODE=online|offline` and `--wandb`, imports `setuptools` for Colab Python 3.13, logs `tags`, `grad_norm/total` + per-layer L2 norms every step and histograms every 50 steps), and integration artifact tests covering `results/archive/` and clean reruns.
- `scripts/export_onnx.py` & `tests/test_export_onnx.py`: ONNX FP32 + dynamic INT8 export (`checkpoints/onnx/...`, gitignored), PyTorch 2.x `_LogitsWrapper`, external `.onnx.data` sizing (`onnx_artifact_size_mb`), validation-only parity check (`check_parity`), deployment format gating (`recommend_deployment_format`), and batch-1 CPU latency benchmarking (`benchmark_cpu_latency`) with unit + artifact tests.
- `results/archive/{E5_dirty_a53d388,E7_dirty_a53d388,E8_dirty_0f4f290_L4,E9_E5_dirty_0f4f290_L4,E10_E5_{05,10,20}_dirty_0f4f290_L4}/`: Archived prior dirty runs preserved untouched for historical audit per `docs/guides/TV3-tuan5.md`.
- `results/{E5,E7,E6,E12,E8,E9_E5,E10_E5_{05,10,20}}/seed{1,2,3}/{run.json,preds_validation.jsonl}` (plus `results/E10_E5_{05,10,20}/subgroup_summary.json`): Verified clean `Tesla T4` validation runs from clean commit `c99ba93` (`working_tree_dirty: false`), matching the `15` readable `best.pt` checkpoints stored at `G:\My Drive\fsdl_checkpoints\{E5,E6,E7,E8,E12}\seed{1,2,3}\best.pt`.
- `results/onnx/E5_seed1_benchmark.json`: `E5` seed-1 ONNX validation parity + CPU latency benchmark (clean rerun 16/12 from `090b0e7` on an i3-7020U CPU: `FP32 passed: true` at `86.94 ms`, `INT8 passed: false` with `argmax_agreement = 0.94919` at `71.39 ms` vs PyTorch `157.58 ms`).
- `notebooks/week5_e8_e9_e10_and_onnx.ipynb`: Colab clean-rerun notebook following `docs/guides/TV3-tuan5.md` (`E5, E7, E6/E12, E8, E9_E5, E10_E5_{05,10,20}` from one clean commit & one GPU type, saving verified `best.pt` checkpoints to Google Drive, W&B online/offline support, isolated output directory so `working_tree_dirty == False`).
- `results/rq3_week5_contribution_report.md`: TV3 Week 5 completion report with verified T4 validation tables, `15/15` Drive checkpoint verification, ONNX INT8 fail audit, and `final_configs.md` update.

## Week 6 TV3 files

- `scripts/verify_tv3_checkpoints_val.py`, `tests/test_verify_tv3_checkpoints_val.py`, `notebooks/week6_tv3_checkpoint_check.ipynb`: Validation-only Phase A (`O 1-3`) checkpoint integrity & reproducibility harness checking `15` Drive `best.pt` archives (`E5, E6, E7, E8, E12 x seed 1..3`) against `preds_validation.jsonl` (`max_prob_diff <= 1e-3`, `same_class_share == 1.0`) without accessing test splits or test labels.
- `results/week6_tv3_checkpoint_audit.json`: Local audit manifest confirming `15/15` Drive `best.pt` ZIP readability/integrity and `15/15` stored validation `preds_validation.jsonl` SHA-256 + Macro-F1 matches (`inference_reproducibility_status: PENDING_COLAB_T4` awaiting GPU execution).
- `results/week6_tv3_val_repro_manifest.json` and `results/rq3_week6_contribution_report.md`: Integrated Colab `Tesla T4` Phase A (Ô 1–3, validation-only) verification manifest (`SHA-256: 453159f0...`) and Week 6 TV3 report confirming `15/15 PASS` (`max_prob_diff <= 5.00e-06 <= 1e-3`, `same_class_share = 1.0`).
- `scripts/run_transformer_robustness.py`, `tests/test_transformer_robustness.py`, and `notebooks/week6_tv3_robustness.ipynb`: Validation-only Phase C robustness runner/validator and Colab T4 notebook implementing `docs/guides/TV3-tuan6.md` (`E5, E6, E7, E8, E12 × seeds 1..3`, optional `E11`, per-ID `preds_{clean,typo,ticker,upper,lower}.jsonl`, strict `share_text_changed` and `clean_macro_f1` parity checks).
- `results/robustness/E{5,6,7,8,12}_validation.json`, `results/robustness/E{5,6,7,8,12}/seed{1,2,3}/preds_{clean,typo,ticker,upper,lower}.jsonl`, and `results/robustness/compare_{E5_E2,E8_E5}.json`: Verified `Tesla T4` (`ca5b9a7`) validation robustness reports (`15` runs, `75` per-ID JSONL files, `seed=1` perturbation/bootstrap RNG, `provenance.seed` in `{1,2,3}`) and official pre-registered paired comparisons (`context/decisions.md` `2026-12-10`).
- `scripts/predict_test_tv3.py`, `tests/test_predict_test_tv3.py`, and `notebooks/week6_tv3_test_predictions.ipynb`: Stage A test-prediction runner, Colab T4 notebook, and local `tv3_test_preds.zip` + `TV3_SHA256SUMS` verifier (`docs/guides/TV3-tuan6-test.md` Cells 1–6; RUN_ONCE guards, never reads test labels).
- `results/test/{E5,E6,E7,E8,E12}/seed{1,2,3}/provenance.json`, `results/test/E11/seed1/provenance.json`, and `results/test/TV3_SHA256SUMS`: Committed Stage A test-handoff evidence (`45` predictions verified in `tv3_test_preds.zip`, `SHA-256: 879958e0...`, commit `a9df9f3`, `Tesla T4`, `group_freeze: "nhóm chốt 13/12, TV1 đồng ý chấm"`, `resumed: false`); all `45` `preds_T{1,2,3}.jsonl` files stay out of Git and go to TV1 via ZIP.
