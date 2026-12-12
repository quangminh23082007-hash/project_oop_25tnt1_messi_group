# Evaluation và benchmark

Tài liệu này mô tả bộ Evaluation mở rộng: Recall@K, NDCG@K, Precision@K, AUC, phân tích nhóm người dùng và báo cáo có provenance. Các lệnh chạy từ **thư mục gốc repo**; các ví dụ terminal sử dụng PowerShell và môi trường CPython 3.10 của dự án.

Tài liệu hướng dẫn cách tạo kết quả thực nghiệm. Không có số liệu đánh giá toàn bộ dữ liệu nào được điền sẵn trong tài liệu này.

## 1. Chọn đúng tác vụ

| Tác vụ | Entry point | Kết quả |
| --- | --- | --- |
| Benchmark mở rộng | `benchmarks.run_extended` | Chấm lại ranking, Precision, AUC và cohort trên dữ liệu đã xác minh; xuất 8 file |
| Benchmark legacy tương thích | `benchmarks.run_pretrained --mode benchmark` | Luồng cũ với cấu hình `configs/benchmark.json` và 4 file báo cáo |
| Kiểm tra đề xuất pretrained | `benchmarks.run_pretrained --mode recommend` | Đề xuất mẫu, kiểm tra inference và đọc reference đã ghi từ lần train |
| Xuất top-K cho mọi user trong mapping | `benchmarks.export_all_users` | Danh sách đề xuất chia thành các phần; đây là tác vụ inference |
| Kiểm thử tự động | `unittest discover` | Kiểm tra công thức, hợp đồng và pipeline bằng fixture nhỏ |

Xuất top-10 cho mọi user không tự tính Recall/NDCG/AUC. Benchmark cần ground truth của split đang chấm và lịch sử dùng để loại ứng viên. Không cần xuất trước toàn bộ top-K mới có thể chạy benchmark.

Phần UI/Service phục vụ đề xuất và có thể trình bày báo cáo đã lưu khi có tích hợp tương ứng. Benchmark ở đây được chạy bằng CLI/API riêng.

## 2. Phạm vi hỗ trợ và điều kiện tích hợp

| Đường chạy | Khả năng của bộ Evaluation này | Điều kiện |
| --- | --- | --- |
| Legacy BPR/TextBPR pretrained | Nạp artifact format 3 compact/full; chấm bằng mapping và prepared data gốc | Đủ prepared data và checkpoint khớp nhau; có public loader Model |
| CornacMostPop | Fit Cornac MostPop từ positive train và chấm cùng cohort/candidates | Cài Cornac thật |
| Native train | Nạp DatasetBundle và gọi Model registry để build/fit provider | Data/Model cung cấp các public API ở mục 12 |
| TextBPR quality/cap variants | Điều phối selection, feature build/load và kiểm tra provenance | Native bundle có review train; các API owner ở mục 13 đã được triển khai |
| LightGCN | Có thể đi qua giao diện native chung | Model phải đăng ký đúng ID, capabilities, fit/scoring và dependency của LightGCN |
| Native pretrained/checkpoint dependency audit | Chưa được provider factory hiện tại hỗ trợ | Cần public loader và kiểm tra dependency bổ sung trước khi bật |
| Cornac BPR hoặc thuật toán khác | Không có sẵn chỉ vì được nhắc trong hợp đồng | Cần triển khai và đăng ký adapter/registry riêng |

Cấu hình baseline đi kèm chạy legacy BPR, TextBPR và CornacMostPop. Nó không tự thêm LightGCN hoặc áp dụng quality/cap mới lên checkpoint TextBPR cũ.

Runner chỉ yêu cầu danh sách model/variant không rỗng, cùng các kiểm tra tương thích. Việc một thí nghiệm phải có những baseline nào do thiết kế thực nghiệm của nhóm quyết định; không mặc định coi mọi cấu hình hợp lệ đều đã đủ để viết phần đối chuẩn của báo cáo.

## 3. Chuẩn bị môi trường

Nếu chưa có môi trường, tạo tại gốc repo:

~~~powershell
py -3.10 -m venv .venv
~~~

Sau đó:

~~~powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements-evaluation.txt
.\.venv\Scripts\python.exe -m pip check
~~~

Các dependency Evaluation được ghim trong file requirements:

~~~text
numpy==2.2.6
scipy==1.15.3
cornac==3.0.1
~~~

Gọi trực tiếp Python của `.venv` để tránh dùng nhầm môi trường. Không cần activate PowerShell để chạy các lệnh trên. Nếu không có launcher `py`, dùng đường dẫn executable CPython 3.10 đã cài để tạo venv.

Legacy compact inference dùng CPU/NumPy và các item factors đã lưu; không cần chạy lại encoder. Native training, LightGCN và encoder có thể cần dependency riêng do Model công bố; file requirements Evaluation không tự cung cấp mọi dependency cho những thuật toán đó.

Cornac thiếu hoặc lỗi là lỗi của production benchmark có yêu cầu Cornac. Runner không âm thầm thay MostPop bằng bộ đếm tự viết hoặc bỏ baseline đó.

## 4. Chuẩn bị legacy prepared data và checkpoint

Cấu trúc mặc định:

~~~text
artifacts/
    prepared_original/
        dataset.npz
        mappings.json
        report.json
        catalog.json
    models/
        bpr/
            cpu/
                model_info.json
                weights.npz
        text_bpr/
            cpu/
                model_info.json
                weights.npz
~~~

Bốn file prepared phải đến từ đúng quá trình chuẩn bị dữ liệu đã tạo ra checkpoint đang dùng.

| Mảng trong dataset.npz | Ý nghĩa |
| --- | --- |
| `train` | Cặp user–item tích cực trong train |
| `train_seen` | Mọi cặp đã quan sát trong train, gồm tích cực và tiêu cực |
| `validation` | Positive validation làm ground truth |
| `validation_seen` | Hợp của lịch sử train và mọi observation validation |
| `test` | Positive test làm ground truth |

Các mảng là chỉ số nguyên hai cột user/item. `mappings.json` giữ thứ tự raw IDs; thứ tự này phải khớp các hàng trong checkpoint. `report.json` giữ identity/config của prepared format; catalog cung cấp metadata game.

Legacy loader kiểm tra fingerprint, bounds, cặp trùng, quan hệ positive/history và target/history. Khi nạp checkpoint còn kiểm tra model type, format, checksum, thứ tự mapping và train history. Trùng dimensions hoặc dùng cùng seed/tỷ lệ chia không chứng minh hai bộ dữ liệu là cùng một nguồn.

Nếu đã tải các archive release đúng tên và có manifest checksum tương ứng trong repo, có thể cài model bằng:

~~~powershell
.\.venv\Scripts\python.exe -B scripts/install_model.py --archive "$env:USERPROFILE\Downloads\bpr-cpu-legacy-v1.zip" --model bpr
.\.venv\Scripts\python.exe -B scripts/install_model.py --archive "$env:USERPROFILE\Downloads\text-bpr-cpu-legacy-v1.zip" --model text-bpr
~~~

Installer nhận archive, không yêu cầu giải nén model ZIP trước. Prepared ZIP cần được giải nén/đặt đúng cấu trúc bốn file ở trên; tránh lồng thêm một tầng `prepared_original/prepared_original/`.

Nếu archive không có trong release manifest, installer yêu cầu checksum tin cậy qua `--sha256`. Đọc thêm hướng dẫn artifact trong README của repo.

Source code trên Git không tự chứa mọi dữ liệu và weights lớn. Không chia lại dữ liệu rồi gắn fingerprint của lần train cũ vào để chạy pretrained benchmark.

## 5. Chạy benchmark mở rộng

Cấu hình mặc định là `configs/benchmark_extended.json`. Đây là cấu hình schema 2.0 cho ba baseline legacy.

### 5.1. Kiểm tra trước khi chạy

~~~powershell
.\.venv\Scripts\python.exe -B -m benchmarks.run_extended --config configs/benchmark_extended.json --check-only
~~~

Check-only đọc/xác minh nguồn, checksum và cấu hình/capabilities của mọi variant. Với checkpoint legacy, public loader Model còn kiểm tra array bắt buộc, dimensions, giá trị finite và toàn bộ history train khớp prepared; checkpoint được nạp tạm rồi giải phóng từng model. Với native registry, nó có thể dựng đối tượng model chưa fit để kiểm tra giao diện.

Check-only không fit model, chấm điểm hay xuất bộ kết quả. Nó vẫn tốn I/O và có thể kiểm tra toàn bộ payload; không phải thao tác chỉ đọc vài dòng config. Với feature artifact đã chỉ định, preflight có thể nạp/xác minh selection và feature đó. Với feature cần build mới, preflight không chọn review, load encoder hoặc ghi feature mới.

### 5.2. Chạy thử một tập user nhỏ

~~~powershell
.\.venv\Scripts\python.exe -B -m benchmarks.run_extended --config configs/benchmark_extended.json --split validation --max-users 2000 --output-root results/benchmark_extended_smoke
~~~

Override `--split validation` chuyển history hiệu lực thành `train_only`. Config gốc vẫn phải hợp lệ với split ghi trong chính config; override không sửa hộ một config sai protocol.

Lượt chạy thử giúp kiểm tra vận hành. Không dùng kết quả mẫu nhỏ thay cho kết quả toàn bộ cohort mà báo cáo đã tuyên bố.

### 5.3. Chấm toàn bộ danh sách target-user

~~~powershell
.\.venv\Scripts\python.exe -B -m benchmarks.run_extended --config configs/benchmark_extended.json --split test --max-users 0
~~~

`max_users=0` không giới hạn danh sách user có positive target thuộc mapping mà nguồn chọn. Sau đó Evaluator vẫn có thể bỏ qua user không đủ điều kiện, chẳng hạn không có positive train hoặc không có candidate. Vì vậy số user được chấm có thể nhỏ hơn số được chọn và nhỏ hơn số user trong toàn bộ mapping.

Giá trị dương lấy mẫu user không hoàn lại một lần bằng `evaluation.user_selection_seed`, rồi giữ cùng danh sách cho mọi model. Không lấy mẫu lại train, catalog hoặc negative candidates theo từng model.

### 5.4. Các CLI option

| Option | Ý nghĩa |
| --- | --- |
| `--config` | File JSON schema 2.0 hoặc 2.1 |
| `--split validation` hoặc `--split test` | Override split; đồng thời chọn history tương ứng |
| `--max-users N` | 0: không giới hạn; số dương: giới hạn user được chọn |
| `--output-root PATH` | Thư mục cha để tạo run mới |
| `--producer-revision SHA` | Revision đầy đủ của source, cần khi chạy từ source archive thiếu Git metadata |
| `--check-only` | Chỉ xác minh đầu vào và khả năng chạy |

Runner mới không nhận `--mode`, `--user` hoặc `--output-dir`. Các option đó thuộc luồng legacy/inference tương ứng.

Đường dẫn tương đối được lấy từ gốc repo chứa `benchmarks/`, không lấy từ thư mục chứa config.

### 5.5. Revision của mã nguồn

Trong Git checkout, runner tự đọc HEAD và ghi trạng thái working tree. Nếu truyền `--producer-revision`, giá trị phải trùng HEAD.

Khi chạy source ZIP không có Git, truyền revision gốc đầy đủ gồm 40 hoặc 64 ký tự hex thường. Lấy revision từ commit đã bàn giao; không điền `main`, tag, short SHA hoặc một chuỗi giả để vượt kiểm tra.

Ví dụ cú pháp, cần thay giá trị:

~~~powershell
.\.venv\Scripts\python.exe -B -m benchmarks.run_extended --config configs/benchmark_extended.json --producer-revision "THAY_BANG_FULL_COMMIT_SHA"
~~~

Runner còn ghi checksum các file triển khai và kiểm tra lại chúng trước khi xuất kết quả. Working tree dirty được ghi nhận; để tái lập tốt, nên dùng một commit đã chốt và giữ code/artifact ổn định trong suốt run.

## 6. Cấu hình baseline schema 2.0

Nội dung tương ứng file cấu hình mặc định:

~~~json
{
  "schema_version": "benchmark_config/2.0",
  "run_name": "game_recommender_extended",
  "data": {
    "kind": "legacy_prepared",
    "path": "artifacts/prepared_original"
  },
  "models": [
    {
      "model_id": "bpr",
      "display_name": "BPR",
      "config_version": "1",
      "mode": "pretrained",
      "parameters": {},
      "artifact_path": "artifacts/models/bpr/cpu"
    },
    {
      "model_id": "text_bpr",
      "display_name": "TextBPR",
      "config_version": "1",
      "mode": "pretrained",
      "parameters": {},
      "artifact_path": "artifacts/models/text_bpr/cpu"
    },
    {
      "model_id": "cornac_most_pop",
      "display_name": "CornacMostPop",
      "config_version": "1",
      "mode": "train",
      "parameters": {
        "random_seed": 42
      },
      "artifact_path": null
    }
  ],
  "protocol": {
    "ks": [5, 10],
    "ranking_metrics": ["recall", "ndcg", "precision"],
    "score_metrics": ["auc"],
    "positive_threshold": 1.0,
    "exclude_seen": true,
    "history_policy": "train_validation",
    "candidate_policy": "full_train_catalog_minus_history",
    "auc_negative_policy": "catalog_complement",
    "empty_ground_truth_policy": "skip",
    "cold_start_policy": "skip"
  },
  "evaluation": {
    "split": "test",
    "max_users": 0,
    "user_selection_seed": 42,
    "cohort_boundaries": [5, 20]
  },
  "output_root": "results/benchmark_extended"
}
~~~

`display_name` phải duy nhất trong một run. Model pretrained dùng `parameters={}` để giữ cấu hình trong artifact; không dùng trường này để đổi factors/epochs của weights đã train.

`ranking_metrics` nhận `recall`, `ndcg`, `precision`; `score_metrics` nhận `auc` hoặc danh sách rỗng. AUC không được viết thành `auc_at_10`. K phải là số nguyên dương, không trùng. Seed chọn user nằm trong khoảng 0 đến 2**32-1.

Đặt `cohort_boundaries=null` hoặc bỏ trường này để tắt phân tích cohort. Không thay đổi boundaries sau khi đã xem test để tìm cách trình bày có lợi.

## 7. Protocol và điều kiện so sánh

Với mỗi user u:

- I là toàn bộ item trong mapping train đã đóng băng.
- H(u) là lịch sử đã biết của user.
- P(u) là positive ground truth của split đang chấm.
- C(u) = I trừ H(u), là toàn bộ tập ứng viên đánh giá.
- TopK(u) là tối đa K item có score cao nhất trong C(u).

| Thành phần | Validation | Test |
| --- | --- | --- |
| Ground truth | Positive validation | Positive test |
| History | Mọi observation train | Mọi observation train và validation |
| Profile warm-start | Có ít nhất một positive train | Có ít nhất một positive train |
| Catalog | Toàn bộ mapping train | Cùng mapping train |

History bao gồm cả feedback tiêu cực. Positive target đang chấm không được đưa vào history. Nếu target chồng history hoặc identity không hợp lệ, đó là lỗi dữ liệu; runner không tự xóa đáp án để tiếp tục.

Không negative sampling trong tập ứng viên benchmark này. Mỗi model phải dùng cùng users, history, ground truth, catalog và định nghĩa metric.

Ranking sắp score giảm dần; hòa điểm xếp internal item index tăng dần. Không làm tròn score trước khi xếp. Predicted score không phải xác suất và không bị ép vào [0,1].

Khi bật AUC, ranking và AUC được tạo từ cùng một score vector đầy đủ cho mỗi user. Khi không yêu cầu score metric, API Evaluator trực tiếp vẫn có thể nhận provider chỉ có `rank_items`. Native provider factory hiện yêu cầu `can_score_items` ngay cả khi tắt AUC; không suy ra rằng mọi đường registry đều nhận rank-only model.

Strict runner bỏ qua cold/empty users; không bật Popularity fallback để bổ sung user cho riêng một model. Fallback khi phục vụ UI là một chính sách khác.

## 8. Các metric

### 8.1. Recall@K

~~~text
Recall@K(u) = số positive xuất hiện trong TopK(u) / |P(u)|
~~~

Metric đo mức bao phủ đáp án thật. Với 4 positive và tìm được 2 trong top-10, Recall@10 bằng 0.5.

### 8.2. Precision@K

~~~text
Precision@K(u) = số positive xuất hiện trong TopK(u) / K
~~~

Mẫu số luôn là K được yêu cầu. Nếu chỉ còn 2 candidate, cả hai relevant và K=5, Precision@5 bằng 0.4. Không chia lại cho số item thực trả về.

### 8.3. NDCG@K

~~~text
DCG@K(u) = tổng [relevant(item tại rank r) / log2(r + 1)]
           với r từ 1 đến min(K, số item được trả về)

IDCG@K(u) = tổng [1 / log2(r + 1)]
            với r từ 1 đến min(K, |P(u)|)

NDCG@K(u) = DCG@K(u) / IDCG@K(u)
~~~

Relevance là nhị phân. Item relevant ở đầu danh sách được trọng số lớn hơn. IDCG dựa trên K và toàn bộ ground truth, không dựa riêng số kết quả thực trả về.

Recall/NDCG/Precision tổng hợp bằng trung bình không trọng số theo user được chấm, không tính một user nhiều lần vì user đó có nhiều review.

### 8.4. AUC

Đặt N(u) = C(u) trừ P(u). Với mỗi cặp positive p và candidate negative n:

- Score(p) > Score(n): tính 1.
- Score(p) = Score(n): tính 0.5.
- Score(p) < Score(n): tính 0.

~~~text
AUC(u) = tổng điểm của mọi cặp (p,n) / (|P(u)| * |N(u)|)
~~~

AUC không phụ thuộc K và không được tính chỉ từ top-10. Candidate negative ở đây là phần bù của held-out positives trong catalog sau lọc lịch sử; nó bao gồm item chưa quan sát. Đây không phải khẳng định rằng user thực sự không thích mọi item trong N(u).

Tie dùng so sánh score chính xác, không epsilon. Bộ metric giữ thứ tự số nguyên lớn và các kiểu score được hỗ trợ; không ép mọi score sang float64 rồi vô tình tạo tie.

AUC tổng hợp là **macro mean trên user có AUC xác định**, không phải mean có trọng số theo số cặp positive–negative.

### 8.5. AUC không xác định và user bị bỏ qua

Các trường hợp dưới đây phân biệt kết quả của metric với chính sách Evaluator. Strict runner chọn positive-target users và dùng empty-ground-truth policy skip; user ground truth rỗng không được tạo score row `no_positive` trong đường chạy đó.

| Trường hợp | Biểu diễn |
| --- | --- |
| Không có positive | AUC undefined, reason `no_positive` |
| Có positive nhưng không có negative | AUC undefined, reason `no_negative` |
| Không còn candidate | Bỏ qua toàn bộ user với reason `no_candidates`; không tạo score row |
| Không có positive train | Bỏ qua user với reason `no_positive_train` |
| Ground truth rỗng theo policy skip | Bỏ qua user với reason `empty_ground_truth` |

Reason `no_positive` xuất hiện khi gọi AUC trực tiếp hoặc dùng custom policy cho phép chấm user có ground truth rỗng. Reason `no_negative` chỉ làm AUC undefined: user vẫn được giữ trong ranking và cohort nếu thỏa các điều kiện còn lại.

Undefined dùng `None/null` trong JSON và ô trống trong cột value của CSV, có status/reason kèm theo. AUC bằng 0 là giá trị hợp lệ và phải giữ status `ok`.

Không có user AUC defined thì summary AUC có value null/trống, status `no_defined_users`. Nếu mọi user đều bị skip, ranking metrics rỗng; không tạo các số 0 giả cho một benchmark chưa chấm được ai.

API trực tiếp của ranking metric có thể trả 0 cho input rỗng. Chính sách đưa user vào aggregate do Evaluator quyết định; không diễn giải phép gọi metric đơn lẻ thành bằng chứng một user đủ điều kiện.

## 9. Cohort theo mức hoạt động train

Cohort sử dụng **số item positive train phân biệt của user**, không dùng tổng review, số observation train, số review còn lại sau quality/cap, hoặc tương tác validation/test.

Với boundaries [5,20]:

| Khoảng | Nhóm |
| --- | --- |
| [1,5) | 1–4 positive train |
| [5,20) | 5–19 positive train |
| [20,+∞) | Từ 20 positive train |

User không có positive train bị skip, không đưa vào cohort 1–4. Nhóm không có user vẫn có dòng metric với coverage bằng 0 và value null/trống.

Mỗi cohort báo cả ranking metrics lẫn score metrics được yêu cầu. AUC vẫn có denominator/coverage riêng theo số user defined trong nhóm. Không lấy mean không trọng số của ba cohort để thay overall mean.

## 10. Tiến độ và thời gian

Trong phase đánh giá từng model, terminal hiển thị:

~~~text
ModelName | 42.3% | 300,000/709,645 users | elapsed 0:20:10 | ETA 0:27:30
~~~

Dòng trên chỉ minh họa định dạng, không phải số đo hiệu năng.

Callback nhận tiến độ theo số user đã xử lý, gồm cả user bị skip. Runner in đầu/cuối và giới hạn các dòng trung gian theo khoảng tối thiểu 10 giây; không in cố định sau mỗi 1% hoặc một số user cố định.

Đây không phải timer chạy độc lập: nếu xử lý một user mất lâu, phải đợi callback tiếp theo mới có dòng mới. Phase load/fit/build feature có thông báo phase riêng và không tự có phần trăm của vòng đánh giá user.

Phần trăm chưa hoàn tất được làm tròn xuống để tránh in 100% quá sớm. ETA tính riêng từ tiến độ và thời gian của model hiện tại, không bao gồm các model tiếp theo hay mọi phase chuẩn bị/xuất báo cáo.

| Trường thời gian | Phạm vi |
| --- | --- |
| `source_preparation_seconds` | Nạp/xác minh nguồn và tạo context chọn user |
| `prepare_seconds` của model | Provider preparation: kiểm tra/nạp/fit trong factory |
| `fit_seconds` | Thời gian fit; null khi model pretrained không được fit |
| `feature_preparation.feature_build_seconds` | Chuẩn bị hoặc nạp/xác minh feature, khi có |
| `evaluate_seconds` | Phạm vi Evaluator khai báo trong `timing_scope` |
| `evaluate_wall_seconds` | Thời gian wall quanh lời gọi report Evaluator |

Với pretrained, `run_config.json -> models -> tên model -> fit_seconds` là null và fit_performed là false. Để giữ schema ranking cũ, cột fit_seconds trong summary.csv có thể là 0.0. Giá trị tương thích này không có nghĩa checkpoint đã được train miễn phí trong run hiện tại.

Không cộng các trường chồng lấn để tạo tổng thời gian. Những số này không phải latency của một request UI, và benchmark full-catalog còn phụ thuộc CPU, RAM, thư viện số, số user và catalog.

100% của một model chưa chứng minh cả run đã xuất thành công. Chỉ coi run hoàn tất sau khi có bộ file cuối và `result_manifest.json` mang status `completed`.

## 11. Đọc bộ báo cáo mở rộng

Mỗi run nằm trong thư mục mới dưới output_root, tên chứa run_name, split, timestamp và ID riêng.

| File | Nội dung chính |
| --- | --- |
| `summary.csv` | Recall/NDCG/Precision theo model, số user được chấm/bỏ qua và thời gian |
| `per_user.csv` | Ranking tối đa K lớn nhất cần lưu, ground truth, candidate count và ranking metrics từng user |
| `skipped_users.csv` | Model, user và lý do bỏ qua |
| `run_config.json` | Cấu hình requested/effective, nguồn, revision, checksums, capabilities, coverage và provenance |
| `score_summary.csv` | AUC/score metrics tổng hợp với defined/undefined coverage riêng |
| `score_per_user.csv` | Score metric từng user, status/reason và số positive/negative |
| `cohorts.csv` | Metric và coverage theo khoảng positive train |
| `result_manifest.json` | Trạng thái hoàn tất, tên, kích thước và SHA256 của 7 payload còn lại |

Schema CSV ranking cũ được giữ tương thích. AUC không được nhét vào `summary.csv` hoặc `UserEvaluation.metrics`; đọc sidecar score tương ứng.

Ngay cả khi tắt AUC hoặc cohort, file sidecar tương ứng vẫn được tạo với header và không có data row. Đừng diễn giải file rỗng là metric bằng 0.

Các field cần xem khi đối chiếu:

- `selected_user_count`: số user được chọn trước các quy tắc bỏ qua.
- `num_evaluated_users`, `num_skipped_users`: số thực tế sau xử lý.
- `selected_user_fingerprint`: identity danh sách đã chọn.
- `cohort_fingerprint`: identity tập user thực được chấm.
- `defined_user_fingerprints`: identity tập user defined riêng cho từng score metric/model.
- `candidate_context_fingerprint`: ràng buộc users/history/ground truth trong context.
- `comparison_key`: scope so sánh overall metrics.
- `cohort_comparison_key`: thêm boundaries và số positive train cho so sánh từng nhóm.
- `metric_definitions`: family, K, version, normalization và quy tắc aggregate.
- `producer_revision`, `producer_source_files`, `data_identity`, `artifact_checksums`: provenance.
- `models`, `variants`, `variant_models`: nối tên kết quả với cấu hình/model/variant.

`models` dùng display_name làm khóa, cùng tên model_name trong CSV. Nếu bắt đầu từ variant_id, đọc `name = run_config["variant_models"][variant_id]` rồi `entry = run_config["models"][name]`. Với Text TRAIN có feature dependency, `entry["feature_artifact_id"]` là ID đã xác minh; entry cũng giữ variant_id và variant_spec. Không dùng trực tiếp variant_id làm khóa của models.

Comparison key overall không bao gồm tên model hoặc hyperparameters. Chia cùng một tập user thành cohort khác không tự làm thay đổi overall scope; việc so sánh từng cohort còn phải dùng đúng cohort key.

Exporter kiểm tra thêm user, candidate count, ground truth và skip reasons thực tế giữa các report; không chỉ tin một chuỗi comparison key do caller cung cấp.

Bảy payload được ghi trong thư mục tạm cùng parent, xác minh rồi ghi manifest và publish cả thư mục bằng rename độc quyền. Không ghi đè một run đã có. Khi lỗi, run không được công bố như bộ kết quả hoàn chỉnh.

Manifest không tự chứa checksum của chính nó. Checksum phát hiện bytes không khớp; không tự chứng minh mọi khai báo khoa học về dữ liệu là đúng.

Runner hiện không có checkpoint/resume benchmark. Dừng bằng Ctrl+C rồi chạy lại sẽ bắt đầu lượt mới. Không ghép các file từ hai run khác nhau thành một run completed.

## 12. Native DatasetBundle và Model registry

Native source dùng `data.kind="native_bundle"`; `data.path` trỏ file manifest do Data tạo. Provider yêu cầu:

~~~text
# src.data.artifacts
load_dataset_bundle(manifest_path) -> DatasetBundle
validate_dataset_bundle(bundle) -> None

# src.models.registry
get_model_capabilities(model_id, *, mode="train", boundary="native_benchmark")
# trả shared ModelCapabilities
build_model(model_spec)
# trả shared BaseRecommender chưa fit
~~~

Data chịu trách nhiệm nạp/xác minh payload, mapping, split và manifest. Không tự chuyển identity legacy thành native bằng cách đổi tên hoặc băm lại chỉ để làm hai checkpoint có vẻ cùng nguồn.

Registry phải trả model giữ đúng display_name, dimensions và fingerprint sau fit; model hỗ trợ public `score_items(user_id, item_ids)`. Provider bổ sung ranking từ score theo cùng tie policy.

Native train fit trên `context.splits.train`. Factory hiện dùng epoch budget của Model và không tự cài validation callback/early stopping. Nếu cần lựa chọn cấu hình/checkpoint bằng validation, nhóm phải triển khai và ghi rõ cơ chế đó; test không được tham gia lựa chọn.

Với LightGCN, Model cần cung cấp ID chính xác và bộ parameters được registry chấp nhận. Không đoán tên tham số hoặc nhét checkpoint LightGCN vào legacy format 3 của BPR/TextBPR.

## 13. TextBPR quality/cap và feature artifacts

### 13.1. Trình tự và trách nhiệm

~~~text
Native TRAIN reviews + evidence
    -> Data: quality selection
    -> persisted ReviewSelection
    -> Model: cap/selection trên mỗi item
    -> frozen encoder + aggregation
    -> persisted ItemFeatureBundle
    -> provider fit TextBPR trên TRAIN interactions
    -> Evaluation với target/history/candidates chung
~~~

Quality lọc text train; cap áp dụng sau quality. Không xóa interaction, user, item mapping hoặc ground truth chỉ vì một review bị loại.

Data quyết định rule độ dài/spam/playtime và policy thiếu evidence. Model quyết định cap, selection policy, encoding/aggregation và matrix. Evaluation kiểm tra nguồn, cấu hình, checksum và sự tương thích; không tự viết bộ lọc spam hoặc thay thuật toán feature của Model.

| Cấu hình | Ý nghĩa |
| --- | --- |
| `min_text_chars` | Ngưỡng text do Data áp dụng; null để tắt rule |
| `spam_rule_id/revision/parameters` | Rule spam đã đăng ký và dependency versioned |
| `min_playtime_minutes` | Ngưỡng phút có chứng cứ; null để tắt |
| `missing_playtime_policy` | `keep`, `drop` hoặc `error` theo hợp đồng |
| `max_reviews_per_item` | Số review tối đa mỗi item sau quality; null = không giới hạn |
| `selection_policy/random_seed` | Policy/seed cap do Model hỗ trợ |
| `encoder_name/revision/options` | Encoder đã đăng ký, revision bất biến và options |
| `aggregation` | Version định nghĩa aggregate feature |

Cap bằng 0 không được dùng để biểu thị “all”; dùng null nếu không giới hạn.

Missing playtime khác playtime bằng 0. Không tự lấy thời gian chơi ở snapshot tương lai rồi coi đó là dữ liệu đã có tại thời điểm review. Với temporal source, feature layer đòi availability đã được xác minh theo contract.

### 13.2. API owner bắt buộc

BUILD mới cần các callable công khai:

~~~text
src.data.artifacts
    validate_dataset_bundle

src.data.review_quality
    select_train_reviews
    save_review_selection
    load_review_selection
    validate_review_quality_config

src.models.text_features
    build_selected_item_features
    validate_item_feature_bundle
    save_item_feature_bundle
    load_item_feature_bundle
    validate_feature_encoder_spec
    load_frozen_feature_encoder
~~~

Các hook tích hợp bổ sung có chữ ký sau (mô tả interface, không phải implementation):

~~~text
validate_review_quality_config(
    train, quality, *, evidence, dataset_manifest
) -> None

validate_feature_encoder_spec(feature_build_spec) -> None

load_frozen_feature_encoder(feature_build_spec)
# -> (encode_batch, info)
~~~

Hai validator đầu chỉ kiểm tra cấu hình/dependency: không chọn dữ liệu, fit detector hoặc load/download encoder. Loader encoder trả callable inference cùng info chứa đúng encoder_name, encoder_revision, encoder_options; nếu có resolved_revision thì phải khớp. Callable có close() sẽ được đóng sau build, kể cả khi lỗi.

Data có thể cung cấp `load_train_review_evidence(context)`. Nếu không có, evidence thực sự vắng mặt và policy thiếu dữ liệu vẫn phải được áp dụng; không bịa evidence hoặc phút chơi bằng 0. Lời gọi trực tiếp feature API có thể truyền `evidence=...` rõ ràng.

Những tên API này là điều kiện tích hợp. Việc module Evaluation import được hoặc test dùng mock chạy đạt không chứng minh các owner đã triển khai chúng.

### 13.3. Artifact và cache

~~~text
artifact_store_root/
    review_selections/
        <selection_fingerprint>/
            selection_manifest.json
            selection.jsonl
            evidence.jsonl
            decisions.jsonl
    item_features/
        <feature_artifact_id>/
            feature_manifest.json
            features.npy
            selected_reviews.jsonl
~~~

Selection giữ quality config/evidence identity và toàn bộ quyết định cho review train gốc. Feature giữ quality selection identity, post-cap review fingerprint, build spec, mapping/train/source-review identity và refs.

Quality/cap thay đổi tạo derived artifact, không ghi đè nguồn `train.review_fingerprint`. Cap thay đổi có thể giữ quality selection identity nhưng phải đổi feature identity khi build spec khác. Đổi tên variant đơn thuần không tự đổi feature identity.

Payload JSONL canonical UTF-8/LF theo (item_id,user_id). Matrix sử dụng NPY v1.0, C order, little-endian float64, không object/pickle. Bản nạp lại phải khớp checksum, header, shape, ordered item mapping, selection và expected build spec.

Ref selection ở feature manifest được resolve từ artifact_store_root; ref matrix/reviews được resolve từ thư mục feature manifest. Không đưa absolute machine path vào content identity.

Đối với Text TRAIN:

- `feature_build` luôn chứa expected spec.
- `feature_artifact_path=null`: yêu cầu BUILD. Không có cam kết tự tìm cache để bỏ qua encoder.
- Có `feature_artifact_path`: LOAD/xác minh đúng artifact đó theo expected spec; không gọi selector hoặc encoder để tạo lại.

Thiếu review sau quality gây lỗi, không fallback về text chưa lọc. Checkpoint pretrained không được áp cap/quality mới ở thời điểm chấm. Luồng explicit pretrained feature audit hiện bị từ chối cho đến khi có verified loader tương ứng.

### 13.4. Mẫu cấu trúc schema 2.1

Đây là mẫu cấu trúc cho native Text TRAIN, **chưa phải config có thể chạy nguyên vẹn**. Cần bundle thật, registry/owner API và thay hai chuỗi REPLACE bằng encoder/revision thực đã được xác minh.

~~~json
{
  "schema_version": "benchmark_config/2.1",
  "run_name": "text_quality_cap_experiment",
  "data": {
    "kind": "native_bundle",
    "path": "artifacts/native_bundle/manifest.json"
  },
  "artifact_store_root": "artifacts/derived",
  "variants": [
    {
      "variant_id": "text_quality_cap20",
      "model": {
        "model_id": "text_bpr",
        "display_name": "TextBPR_quality_cap20",
        "config_version": "1",
        "mode": "train",
        "parameters": {},
        "artifact_path": null
      },
      "feature_build": {
        "quality": {
          "min_text_chars": 50,
          "spam_rule_id": null,
          "spam_rule_revision": null,
          "spam_parameters": {},
          "min_playtime_minutes": null,
          "missing_playtime_policy": "keep"
        },
        "cap": {
          "max_reviews_per_item": 20,
          "selection_policy": "canonical_pair_order_v1",
          "random_seed": 42
        },
        "encoder_name": "REPLACE_WITH_REGISTERED_ENCODER",
        "encoder_revision": "REPLACE_WITH_IMMUTABLE_REVISION",
        "encoder_options": {
          "batch_size": 32
        },
        "aggregation": "mean_normalized_reviews_then_l2/1"
      },
      "feature_artifact_path": null
    }
  ],
  "protocol": {
    "ks": [5, 10],
    "ranking_metrics": ["recall", "ndcg", "precision"],
    "score_metrics": ["auc"],
    "positive_threshold": 1.0,
    "exclude_seen": true,
    "history_policy": "train_validation",
    "candidate_policy": "full_train_catalog_minus_history",
    "auc_negative_policy": "catalog_complement",
    "empty_ground_truth_policy": "skip",
    "cold_start_policy": "skip"
  },
  "evaluation": {
    "split": "test",
    "max_users": 0,
    "user_selection_seed": 42,
    "cohort_boundaries": [5, 20]
  },
  "output_root": "results/text_variants"
}
~~~

Schema 2.0 dùng `models`; schema 2.1 dùng `variants`. Không đặt đồng thời hai field. variant_id và display_name phải duy nhất; feature_artifact_path phải nằm trong store được cấu hình.

Non-text variant như BPR/LightGCN không nhận text feature_build hoặc feature_artifact_path qua feature route này.

### 13.5. Thiết kế thí nghiệm tách quality và cap

Giữ cùng native interaction bundle, split, mapping, user selection, history, catalog, metric definitions, encoder và cấu hình training cần kiểm soát.

| Biến thể minh họa | Quality | Cap |
| --- | --- | --- |
| A | Tắt các rule đang khảo sát | 20 |
| B | Bật quality đã chốt | 20 |
| C | Tắt các rule đang khảo sát | 50 |
| D | Bật quality đã chốt | 50 |

20/50 chỉ là ví dụ thiết kế, không phải giá trị tối ưu đã tìm được. Chọn ngưỡng và hyperparameters bằng validation; chốt trước khi đọc test. Ghi rõ seed/budget training và mọi khác biệt còn lại.

So A–B để xem tác động quality ở cap cố định; A–C hoặc B–D để xem cap ở quality cố định. Không đổi đồng thời split, catalog và số review rồi quy toàn bộ thay đổi metric cho một bộ lọc.

Không cam kết quality, cap lớn hơn hoặc LightGCN sẽ làm metric tăng. Kết luận phải dựa trên kết quả đo cùng điều kiện.

## 14. API Evaluation và tương thích

`Evaluator.evaluate(...)` và `evaluate_rankings(...)` vẫn trả shared EvaluationResult cho luồng ranking cũ.

`evaluate_report(...)` và `evaluate_rankings_report(...)` trả EvaluationReport, chứa:

- `ranking_result`: EvaluationResult tương thích cũ.
- `metric_definitions`: định nghĩa các metric được yêu cầu.
- `score_values/score_summaries`: score metrics từng user và aggregate.
- `cohort_members/cohort_summaries`: membership và aggregate theo nhóm.
- `metadata`: context, identity, coverage, timings và comparison keys.

Ví dụ chấm một provider đã được xác minh:

~~~python
from src.evaluation import (
    AUC, CohortSpec, EvaluationProtocol, Evaluator,
    NDCGAtK, PrecisionAtK, RecallAtK,
)

evaluator = Evaluator(
    EvaluationProtocol(ks=(5, 10)),
    metrics=tuple(
        metric(k)
        for k in (5, 10)
        for metric in (RecallAtK, NDCGAtK, PrecisionAtK)
    ),
)
report = evaluator.evaluate_rankings_report(
    provider,
    verified_context,
    score_metrics=(AUC(),),
    cohort_spec=CohortSpec((5, 20)),
    progress=lambda processed, total: None,
)
~~~

`provider` và `verified_context` trong ví dụ phải do source/provider layer cung cấp, không phải các object có fingerprint tự đặt. Evaluator không fit model.

Default metric của Evaluator vẫn là Recall/NDCG. Muốn Precision qua API phải truyền metric rõ ràng như ví dụ. AUC truyền qua score_metrics của report API, không truyền vào danh sách ranking metrics hoặc thêm field không tồn tại vào EvaluationProtocol.

Direct `AUC.compute` nhận ground_truth là frozenset, candidate IDs và score là các sequence có thứ tự, cùng chiều dài. Evaluator có thể materialize score iterable trước khi gọi metric. Score phải finite, không bool; ID không âm và không trùng; positive phải thuộc candidates.

Với context chỉ do callback cung cấp, report dùng history_policy `provided_context` và profile custom. Chỉ source-specific runner đã xác minh history mới nâng thành strict benchmark profile; không tự đổi nhãn trong report bằng tay.

`save_evaluation_reports` cần resolved provenance đầy đủ, không chỉ CLI JSON thô. Dùng runner để tạo bộ báo cáo bàn giao, hoặc cung cấp đầy đủ ModelSpec, capabilities, checksums, data identity và producer revision như hợp đồng exporter.

## 15. Cornac và cách đối chuẩn

CornacMostPopAdapter của dự án bao `cornac.models.MostPop` nguyên bản, không sửa package Cornac.

Cornac được fit chỉ từ positive TRAIN. Negative observation vẫn dùng trong history để loại ứng viên, nhưng không đưa vào MostPop như positive observation để tăng độ phổ biến.

Legacy SavedModelRanker dùng public `src.models._array.service.load_bundle` để nạp core của Model, rồi cung cấp internal-ID score/ranking. Nó không đi qua serving fallback, không gọi fit và không thay effective item factors của TextBPR checkpoint.

Global preflight nạp/xác minh tạm từng legacy checkpoint trước fit đầu tiên, rồi giải phóng. Prepare nạp và xác minh lại checkpoint ngay trước scoring; không tái sử dụng một core đã kiểm tra từ trước nếu artifact có thể đã thay đổi. Vì vậy check-only và prepare có chi phí đọc weights; không suy ra chỉ có một lần đọc artifact cho cả run.

So sánh BPR/TextBPR với CornacMostPop là so sánh chất lượng trên một baseline phổ biến. Đây không phải phép kiểm tra hai bản cài đặt BPR phải cho kết quả bằng nhau. Nếu muốn đối chuẩn cùng họ BPR, cần triển khai Cornac BPR riêng và kiểm soát cấu hình/training protocol.

Native Model và Cornac phải cùng train/source khi so sánh. Không trộn native model train từ bundle mới với legacy weights chỉ vì số user/item bằng nhau.

## 16. Giữ các đường chạy legacy

### 16.1. Benchmark cũ

~~~powershell
.\.venv\Scripts\python.exe -B -m benchmarks.run_pretrained --mode benchmark --config configs/benchmark.json --split test --max-users 0
~~~

Luồng này giữ config cũ và bốn báo cáo ranking. Nó không tự trở thành kết quả Precision/AUC/cohort của runner mở rộng. `--output-dir` là option của runner cũ; không thay bằng `--output-root` trong lệnh này.

### 16.2. Inference và reference đã ghi từ lần train

~~~powershell
.\.venv\Scripts\python.exe -B -m benchmarks.run_pretrained --mode recommend --config configs/evaluation_pretrained.json
~~~

Mode mặc định của run_pretrained vẫn là recommend. Có thể dùng `--user` lặp lại và `--output-dir` theo CLI cũ.

Đầu ra gồm recommendations.csv, inference_checks.json, original_validation.csv và run_config.json. Original validation là số lưu từ trước, không phải metric mới vừa tính trên test. Inference checks kiểm tra vận hành, không thay benchmark với ground truth.

Inference có thể dùng Popularity fallback khi chủ động cấu hình. Benchmark strict không dùng chính sách này để thay đổi cohort riêng từng model.

### 16.3. Xuất top-K toàn bộ mapping

~~~powershell
.\.venv\Scripts\python.exe -B -m benchmarks.export_all_users --model-dir artifacts/models/bpr/cpu --output-dir results/bpr_all_users_top10 --top-k 10 --users-per-part 10000
~~~

10000 ở đây là số user mỗi phần xuất, không phải mặc định chỉ có 10000 user trong dữ liệu. Các file .csv.gz là gzip, cần đọc bằng công cụ có giải nén; không mở trực tiếp như text CSV thường. Xem thêm [hướng dẫn xuất toàn bộ user](export_all_users.md).

Output này có thể lớn và không phải đầu vào bắt buộc của run_extended. Cơ chế tiếp tục tác vụ export nếu có không đồng nghĩa benchmark mở rộng hỗ trợ resume.

## 17. Kiểm thử

Chạy toàn bộ test Evaluation sau khi đã chép đủ các file thay thế/thêm mới và giữ conftest.py:

~~~powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/evaluation -p "test_*.py" -v
~~~

Có thể chạy từng file:

~~~powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/evaluation -p "test_metrics.py" -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/evaluation -p "test_evaluator.py" -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/evaluation -p "test_score_metrics.py" -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/evaluation -p "test_reporting.py" -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/evaluation -p "test_extended_benchmark.py" -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/evaluation -p "test_text_variants.py" -v
~~~

| File | Mục đích |
| --- | --- |
| test_metrics.py | Công thức ranking, input validation, protocol/result tương thích |
| test_evaluator.py | Lọc lịch sử, cohort, score snapshot chung, coverage và report API |
| test_score_metrics.py | AUC, tie, undefined, precision số học, oracle cặp độc lập |
| test_reporting.py | CSV/JSON, provenance, nhiều model, checksum và publish khi lỗi |
| test_extended_benchmark.py | Config/CLI/progress và tích hợp tiny legacy checkpoint + Cornac thật |
| test_text_variants.py | Điều phối quality/cap/feature qua public API giả lập của Data/Model |

Các test tích hợp benchmark sử dụng dữ liệu/checkpoint nhỏ tự tạo. Test dùng Cornac báo skip rõ nếu thiếu package; test symlink có thể skip khi Windows không cấp khả năng tạo link. Không tính skip thành integration pass.

Test text variants hiện dùng fake owner để xác minh hợp đồng, identity, file bytes và chống dùng nhầm nguồn. Nó chưa kiểm chứng chất lượng bộ lọc spam, thuật toán cap hoặc encoder thật của Data/Model. Sau khi ghép owner API, cần thêm/chạy kiểm tra tích hợp với implementation thật.

Các test cũ khác, gồm pretrained/export/Cornac/native model integration, vẫn cần được giữ. Một số test native có thể fit trên fixture nhỏ; không dùng chúng làm số đo hiệu năng mô hình.

Không đưa metric của fixture vào bảng kết quả Steam thật trong report/slides. Việc unit test đạt không thay cho một lượt benchmark hoàn chỉnh trên artifact thực.

## 18. Lỗi thường gặp

| Hiện tượng | Kiểm tra/xử lý |
| --- | --- |
| Không tìm thấy requirements/config/file | Kiểm tra tên file, phần mở rộng và thư mục gốc; không chép số thứ tự đầu dòng vào lệnh |
| Thiếu dataset.npz/mappings.json | Đặt đúng prepared gốc, không dùng mapping.json của nguồn khác thay thế |
| Fingerprint hoặc ordered IDs không khớp | Dừng và lấy đúng cặp source/checkpoint; không sửa checksum/identity để ép chạy |
| Thiếu Cornac | Cài đúng requirements bằng Python của venv; production không dùng baseline thay thế |
| Thiếu public Data/Model API | Hoàn thiện owner module và dependency được báo trong lỗi; không dùng fixture/mocks cho run thực |
| Native pretrained không được hỗ trợ | Dùng đúng legacy pretrained với prepared tương ứng, hoặc hoàn thiện verified native loader trước |
| Chỉ có file top-K nhưng không có Recall/AUC | Đó là inference export; chạy benchmark với ground truth |
| Không thấy AUC trong summary.csv | Đọc score_summary.csv và score_per_user.csv |
| AUC value trống | Xem status, undefined_reason và coverage trước khi kết luận |
| Phần trăm chưa thay đổi sau 10 giây | Callback không phải timer; có thể đang load/fit hoặc xử lý một user |
| Run bị ngắt | Không coi partial files là completed; run_extended chưa hỗ trợ resume |
| Kết quả chậm | Chạy smoke đo tốc độ, xem RAM/CPU/phase; không ước thời gian toàn run chỉ từ một dòng terminal |
| File .csv.gz không mở như text | Đọc gzip hoặc giải nén bản sao phù hợp; giữ artifact gốc nếu cần kiểm tra |
| Windows báo không tìm thấy file dù parent có vẻ đúng | Kiểm tra tổng độ dài path; dùng output_root ngắn, giữ nguyên tên/hash artifact |

## 19. Đọc kết quả, giới hạn và bàn giao

Một kết quả dùng cho báo cáo cần chỉ rõ source/checkpoint/revision, split, số selected/evaluated/skipped users, K, full-catalog candidate policy, history, seed, AUC coverage và cấu hình model/feature.

Không so trực tiếp hai metric chỉ vì tên giống nhau. Kiểm tra comparison scope, definitions và defined-user coverage. Nếu một model AUC defined trên tập user khác, cần giải thích hoặc tạo phép so sánh trên tập chung trước khi kết luận.

Các giới hạn cần ghi nhận theo dữ liệu thực:

- AUC catalog-complement dùng unobserved item làm negative ứng viên, không có nghĩa là negative preference đã xác minh.
- Warm-start benchmark chưa đánh giá chất lượng cold-start fallback.
- Random split không tự chứng minh chất lượng dự đoán tương lai; temporal cần timestamp và availability phù hợp.
- Nếu raw user ID là display name chưa xác thực, trùng tên có thể ảnh hưởng identity và personalized metrics.
- Một split/seed chưa mô tả độ ổn định qua nhiều lần chạy; không tự tuyên bố ý nghĩa thống kê từ một bảng mean.
- Full-catalog AUC tốn thêm scoring/sort cho mọi candidate; thời gian fit, feature build và evaluation là các phase khác nhau.
- Mở rộng quality/cap chỉ được kết luận sau khi owner thật hoạt động và thí nghiệm cùng điều kiện đã chạy; không lấy kết quả mock để khẳng định cải thiện.

Quy trình bàn giao:

1. Chốt source, contracts và artifact tương thích; chạy test và check-only.
2. Smoke trên validation; hoàn tất lựa chọn cấu hình bằng validation.
3. Chạy test benchmark của cấu hình đã chốt, giữ nguyên nguồn/code trong lúc chạy.
4. Xác nhận manifest completed, đủ 8 file, coverage hợp lý và comparison scope đúng.
5. Điền kết quả thực vào report/slides, kèm hạn chế và điều kiện tái lập.
6. Lưu code/config/tests/docs trong repo; cung cấp dữ liệu/model lớn theo cơ chế artifact đã thống nhất.

Giữ bộ kết quả thực cuối cùng và provenance đi kèm. Không bắt buộc đưa mọi export thử, weights hoặc per-user CSV lớn vào Git. Nếu chỉ nộp summary/config để tiện xem, vẫn cần lưu bản đầy đủ ở nơi bàn giao để đối chiếu.

## 20. Các module liên quan

| Module | Trách nhiệm |
| --- | --- |
| src/contracts/extensions.py | DTO mở rộng, identity và validation dùng chung |
| src/contracts/interfaces.py | BaseMetric/BaseScoreMetric và interfaces chung |
| src/evaluation/metrics.py | RecallAtK, NDCGAtK, PrecisionAtK |
| src/evaluation/score_metrics.py | AUC |
| src/evaluation/protocol.py | Protocol và provider context |
| src/evaluation/evaluator.py | Ranking/report evaluation và cohort aggregation |
| src/evaluation/reporting.py | Xuất 8 file có kiểm tra provenance và publish hoàn chỉnh |
| src/evaluation/result.py | Serializer/summary ranking tương thích cũ |
| benchmarks/legacy_adapter.py | Prepared legacy và saved-model score/ranking |
| benchmarks/cornac_adapter.py | Cornac MostPop adapter |
| benchmarks/providers.py | Source loader, preflight và provider factory |
| benchmarks/feature_artifacts.py | Điều phối/kiểm tra selection và feature của Text TRAIN |
| benchmarks/run_extended.py | Runner schema 2.0/2.1, matched evaluation và progress |
| configs/benchmark_extended.json | Baseline extended configuration |

Hướng dẫn này không thay thế public contract của từng owner. Khi Data/Model bổ sung API hoặc artifact format mới, phải cập nhật implementation, test tích hợp và tài liệu cùng nhau.
