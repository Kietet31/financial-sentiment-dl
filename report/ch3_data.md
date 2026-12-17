# Chương 3. Dữ liệu và phương pháp xử lý

## 3.1 Nguồn và phân chia

Đồ án dùng ba nhãn theo thứ tự `bearish`, `neutral`, `bullish`. Twitter Financial News Sentiment (FNS) cung cấp 11.931 tweet tài chính, chia theo cụm thành 8.349 mẫu train, 1.791 mẫu validation và 1.791 mẫu test. Khi nhập FNS, mã nhãn gốc `0=bearish, 1=bullish, 2=neutral` được chuyển về thứ tự chung. Revision của FNS và PhraseBank được ghim trong [danh mục nguồn dữ liệu](../data/sources.json).

| Tập test | Nguồn và vai trò | Số mẫu | Bearish | Neutral | Bullish |
| --- | --- | ---: | ---: | ---: | ---: |
| T1 | Tweet FNS trong miền, thuộc split theo cụm | 1.791 | 269 | 1.162 | 360 |
| T2 | Tiêu đề báo chí qua RSS năm 2026, có nhãn vàng do nhóm khóa | 300 | 71 | 143 | 86 |
| T3 | Financial PhraseBank AllAgree, đánh giá trên nguồn ngoài FNS | 2.264 | 303 | 1.391 | 570 |

Trong validation FNS, ba lớp lần lượt chiếm 15,02%, 64,88% và 20,10%. Chênh lệch tỷ lệ nhãn lớn nhất giữa một phần chia và toàn bộ FNS là 0,027 điểm phần trăm. Macro-F1 lấy trung bình F1 của ba lớp với trọng số bằng nhau để lớp `neutral` chiếm đa số không lấn át kết quả của hai lớp còn lại. PhraseBank chỉ dùng để đánh giá, và FinBERT (E8) được loại khỏi T3 vì mô hình đã học PhraseBank. [Thống kê split](../data/splits/summary.json) · [Ma trận đánh giá](../results/final_configs.md) · [Nguồn và giấy phép](../data/README.md)

T2 được lấy mẫu từ 759 tiêu đề RSS, giữ bản mới nhất của mỗi bài. Sau khi loại 30 ID gán thử, nhóm chọn 300 ID với seed 2026. Mức chênh lệch giữa T1 và T2 phản ánh đồng thời khác biệt về nguồn, văn phong, thời gian, cách gán nhãn và phân bố lớp. Thiết kế này chỉ ước lượng mức suy giảm tổng hợp. [Bản ghi chọn mẫu](../labeling/test300_selection.json) · [Mục 4.8](ch4_results.md#48-kết-quả-trên-ba-tập-test)

## 3.2 Gần trùng và split cố định

Nhóm dùng MinHash/LSH (Broder, 1997) để lấy ứng viên gần trùng từ vựng trên unigram và bigram sau khi viết thường và bỏ dấu câu. Cặp từ vựng được nối cạnh nếu Jaccard chính xác ≥ 0,75. Cặp ngữ nghĩa được nối cạnh nếu cosine giữa hai embedding MiniLM (Wang và cộng sự, 2020) ≥ 0,92. Mỗi thành phần liên thông được đặt trọn vào một phần của split để giữ các cặp đã phát hiện cùng nhau. Split lưu ID và được xác minh theo [bảng SHA-256](../data/splits/SHA256SUMS) trước khi dùng.

Trong mẫu kiểm tay, 41/50 cặp ứng viên từ vựng và 30/50 cặp ứng viên chỉ ngữ nghĩa được đánh dấu gần trùng ở các ngưỡng ban đầu. Với ngưỡng cosine 0,92 chốt ngày 14/11, nhóm giữ 10 cặp được đánh dấu trùng và 2 cặp được đánh dấu không trùng, đồng thời bỏ sót 20 cặp được đánh dấu trùng trong mẫu ngữ nghĩa. Mẫu chỉ bao phủ các ứng viên ngữ nghĩa có cosine từ 0,85 trở lên, nên mức bỏ sót trên toàn bộ FNS vẫn chưa xác định. Đối chiếu với split đã khóa, 5 trong 71 cặp được đánh dấu gần trùng trong mẫu (cosine 0,86–0,91) nằm ở hai tập khác nhau; vì vậy split theo cụm chỉ không có rò rỉ **theo các cạnh đã phát hiện**, không phải sạch tuyệt đối. [Kiểm tra cặp](../plan/plan_tv1_week2.md) · [Quyết định về ngưỡng](../context/decisions.md)

Split ngẫu nhiên dùng cùng tỷ lệ 70/15/15 cho đối chứng E9 của RQ1. Trong các cạnh gần trùng đã lưu, split này có 138 cạnh qua train–validation và 178 cạnh qua train–test. Các số đếm mô tả khả năng rò rỉ theo tập cặp ứng viên. E9 đo tác động lên điểm dự đoán trên validation. [Thống kê split](../data/splits/summary.json) · [Kết quả RQ1](../results/rq1_validation.md)

## 3.3 Thí nghiệm E10

Phương án A chốt ngày 23/11 giữ toàn bộ 1.791 ID validation để đánh giá và bổ sung một số mẫu validation vào train gốc. Một ID được tính là bị lộ nếu chính mẫu đó được thêm vào train hoặc có cạnh cosine trực tiếp ≥ 0,92 với một mẫu trong train. Các mẫu bổ sung được chọn theo seed, ưu tiên cụm có nhiều ID validation. Ba mức lồng nhau 5%, 10% và 20% làm lộ lần lượt 90, 180 và 359 ID.

Macro-F1 được đo trên toàn validation và trên từng nhóm gồm bản sao chính xác, chỉ gần trùng và sạch. Mỗi phép so sánh với E2 hoặc E5 sạch ghép cùng ID và seed. Bản sao chính xác tạo rò rỉ mạnh hơn cặp gần trùng, nên kết quả gộp phụ thuộc vào tỷ trọng hai nhóm. Việc thêm mẫu cũng làm tập train lớn dần (8.349 → 8.388 / 8.462 / 8.641) và đổi từ điển BiLSTM, nên E10 không cô lập hoàn toàn tác động của rò rỉ (mục 4.10). E9 và E10 đều dùng validation cho RQ1. [Manifest E10](../results/E10/README.md) · [Kết quả RQ1](../results/rq1_validation.md)

## 3.4 Gán và khóa nhãn T2

Nhóm khóa 300 nhãn gold ngày 04/12/2026. Trước phân xử, bộ nhãn gồm 68 nhãn đợt đầu và 120 nhãn bổ sung do TV2 gán tay, cùng 112 nhãn do nhóm duyệt. Trên 112 ID có thêm lượt gán độc lập của TV2, tỷ lệ đồng ý trước phân xử là 69,6% và Cohen kappa (Cohen, 1960) là 0,51, dưới mốc 0,6. Bất đồng thường gặp nhất là TV2 chọn bearish còn nhóm chọn neutral (16 ID). Repo chỉ lưu `id,label` cho 112 nhãn nhóm. Lý do gán được giữ cục bộ, nên chỉ từ repo không thể xác minh độc lập nguồn gốc của bộ nhãn này.

Ba thành viên phân xử 34 ID bất đồng ngày 04/12. Gói đọc mù hiển thị hai nhãn theo thứ tự ngẫu nhiên và ẩn tên cùng lý do gán. Mỗi người tự ghi nhãn trước khi công bố, sau đó lấy quyết định theo đa số. Có 15 ID theo nhãn nhóm, 18 ID theo nhãn TV2 và 1 ID nhận nhãn thứ ba. Nhãn ban đầu được lưu để giữ nguyên căn cứ tính kappa. Bản gold cuối gồm 71 bearish, 143 neutral và 86 bullish. [Biên bản phân xử](../labeling/adjudication.csv) · [Quyết định khóa gold](../context/decisions.md)

Ba bộ nhãn thử và nhãn đợt đầu của TV1/TV3 do LLM tạo được lưu riêng và bị loại khỏi quy trình tạo nhãn vàng. [Hồ sơ nhãn thử](../labeling/llm_annotations/README.md)

## 3.5 Tiền xử lý đầu vào và kho GDELT

E0 fit TF-IDF trên train FNS. RNN/CNN viết thường và chuẩn hóa URL, mã chứng khoán hợp lệ và số thành `<url>`, `<ticker>` và `<num>`. Từ điển của RNN/CNN được dựng trên train FNS và dùng lại khi mã hóa validation và test. Transformer dùng tokenizer có sẵn của mô hình. Cách biểu diễn chi tiết nằm ở [mục 2.1](ch2_rnn_cnn.md#21-biểu-diễn-văn-bản) và [mục 2.8](ch2_transformer.md#28-kiến-trúc-transformer-self-attention-và-distilbert).

Kho GDELT dùng tiêu đề dựng từ phần mô tả trong URL. Bộ lọc giữ 1.409 trong 2.350 bản ghi, yêu cầu ít nhất 5 từ, ít nhất 60% từ gồm chữ cái và loại URL chứa mã định danh. E6 và E12 lần lượt dùng nhãn mềm và nhãn cứng từ cùng dự đoán Qwen trên 1.409 mẫu này. Kiểm tra trước huấn luyện xác nhận kho GDELT không có ID nào trùng với 30 ID gán thử và 300 ID test RSS. Mức độ gần trùng về nội dung giữa hai nguồn vẫn chưa được xác nhận bằng kiểm tra này. [Quyết định về kho dữ liệu](../context/decisions.md) · [Bản ghi sinh nhãn](../results/llm_soft_labels/run.json)

## 3.6 Quy trình đánh giá cuối kỳ

Nhóm dùng validation để chọn epoch và cấu hình trước khi khóa ma trận đánh giá. Ngày 15/12/2026, ba tập test được chấm trong một lần từ commit sạch `dc2623e`, sau khi đối chiếu SHA-256 của đầu vào đã khóa và 75 tệp dự đoán. [Cấu hình đã chốt](../results/final_configs.md) · [Bản ghi chấm test](../results/test/RUN_ONCE.json)

Các so sánh định trước dùng 1.000 lần bootstrap cho khoảng tin cậy 95% của chênh lệch Macro-F1. Hai mô hình trên cùng tập được ghép theo ID và theo seed. Khi so sánh T1 với T2, hai tập được lấy mẫu lại độc lập. Tiêu chí kết luận yêu cầu khoảng tin cậy của cả ba seed đều loại trừ 0. Hình 4.1 vẽ T2 − T1 để mức suy giảm nằm bên trái mốc 0, còn bảng ghi T1 − T2. [Mục 4.8 và Hình 4.1](ch4_results.md#48-kết-quả-trên-ba-tập-test)
