# So sánh đề xuất và đọc kết quả đánh giá

Service và UI dùng [Contracts Extension v2.1, mục 14](CONTRACTS_EXTENSION.md),
[DTO chung](../src/contracts/extensions.py) và [protocol chung](../src/contracts/interfaces.py).
Bản dùng để tích hợp là `59d1e96` của Evaluation. API một model vẫn giữ nguyên.

## Gọi Service từ Python

Ví dụ dùng hai bundle CPU format 3 đã cài trong thư mục dự án. Mỗi slot có
key duy nhất và có thể đặt tên hiển thị riêng. Loader chỉ dùng model đã train.

```python
from src.contracts import ComparisonServiceConfig, ServingModelSpec, ModelSpec
from src.service import load_comparison_service

config = ComparisonServiceConfig(models=(
    ServingModelSpec("baseline", ModelSpec(
        "bpr", "BPR", "1", {}, "pretrained", "artifacts/models/bpr/cpu",
    ), allow_cold_start_fallback=True),
    ServingModelSpec("text", ModelSpec(
        "text_bpr", "TextBPR", "1", {}, "pretrained", "artifacts/models/text_bpr/cpu",
    ), allow_cold_start_fallback=False),
))
service = load_comparison_service(config)
for info in service.list_models():
    print(info.key, info.status, info.load_seconds, info.error)

comparison = service.recommend_models(
    "new-user", model_keys=["text", "baseline"], top_k=5, extra_seen=("570",),
)
print(comparison.comparison_scope, comparison.comparison_note)
for outcome in comparison.outcomes:
    if outcome.error:
        print(outcome.model.key, outcome.error.phase, outcome.error.code)
    else:
        print(outcome.model.display_name, outcome.fallback_used, outcome.recommendations)
```

`load_serving_model` hỗ trợ các ID đã đăng ký trong [catalog](../src/pretrained_catalog.py).
Bundle format 3 dùng config version `"1"` và parameters rỗng. Model ID lạ, format
sai, file thiếu hoặc metadata hỏng tạo lỗi `load` của slot đó. Config chung sai
hoặc yêu cầu chạy song song bị từ chối trước khi nạp.

## Quy tắc xử lý

- `list_models()` liệt kê cả slot lỗi. `is_ready` của facade so sánh cho biết ít nhất
  một slot sẵn sàng. Dù tất cả lỗi, yêu cầu hợp lệ vẫn trả đủ các outcome.
- `model_keys=None` chọn theo thứ tự cấu hình. Key trùng, lạ, danh sách rỗng,
  user ID trống, K hoặc bộ lọc sai đều là lỗi chung. Một lần gọi dùng một bản
  lịch sử phiên bất biến. Mỗi provider tự ánh xạ raw ID.
- Model không hỗ trợ bộ lọc, thiếu hồ sơ khi tắt fallback, trả rank sai, điểm
  không hữu hạn hay game bị loại sẽ báo lỗi trong cột tương ứng. Mỗi output
  được kiểm tra trước khi ghép. Danh sách rỗng có thể là thành công.
- Header lấy từ `display_name`. Khi dùng fallback, dòng kết quả giữ
  `model_name="Popularity"` và `is_fallback=True`. Với phản hồi rỗng chưa biết
  nguồn, `fallback_used=None`. Benchmark offline giữ chính sách warm-start riêng.
- Chỉ tính phạm vi trên các outcome thành công. Dưới hai kết quả là `unknown`.
  Khác biệt đã xác minh về nguồn, mapping, train, lịch sử, tập ứng viên hoặc
  catalog cho `independent`. Thiếu bằng chứng cho `unknown`. Chỉ dùng `matched`
  khi đủ căn cứ khớp toàn bộ. Điểm dự đoán chỉ dùng để xếp hạng trong từng cột.
- `RecommendationService` dùng registry các model đã fit trên cùng train. Model
  đó phải khớp dataset của chính registry. Các bundle pretrained độc lập có thể
  có mapping khác nhau. Không dùng chỉ số nội bộ của bundle A với bundle B.
- `available_models` và `compare_recommendations(..., model_names=...)` dành cho
  code cũ. Hàm cũ chuyển từ `RecommendationComparison` thành `ComparisonResult`.
  Tính năng mới nên dùng `recommend_models` để có scope, thời gian và phase lỗi.

## Cấu hình ứng dụng

- Mặc định các slot pretrained chạy tuần tự và tắt fallback trong phần so sánh.
  Đặt `RECSYS_COMPARISON_FALLBACK_MODELS=BPR,TextBPR` trước khi khởi động để
  cho phép fallback riêng hai slot đó. Toggle của tab Đối chuẩn chỉ thay đổi
  service một model trong phiên pretrained. Chế độ Demo dùng cờ của registry demo.
- `RECSYS_COMPARISON_DATA_FINGERPRINT` có thể khóa nguồn mong đợi. Một bundle
  khác nguồn đã khóa sẽ lỗi khi nạp. Không tự chọn bundle đầu tiên làm chuẩn.
- Giá lấy từ `artifacts/catalog/game_prices.json` theo ID gốc và USD.
  Thể loại lấy từ `genres` của từng catalog. Giá tối đa 0 chỉ chọn game miễn phí.
- Chọn lại mô hình, thay đổi lịch sử, bộ lọc hoặc nguồn sẽ xóa kết quả cũ.
  Khi gọi `register_model(..., replace=True)`, `swap_model()`, `train()` hoặc thay
  fallback qua Service, revision thay đổi để UI bỏ kết quả đã lưu, kể cả giữ tên model.
  Sau khi thay file bundle trên đĩa, khởi động lại ứng dụng.

## Đọc benchmark

```python
from src.service import BenchmarkReportReader

reader = BenchmarkReportReader("results/benchmark")
for info in reader.list_runs():
    view = reader.load_run(info.run_id)
    print(info.schema_version, info.comparison_key, view.score_rows)
```

Reader chỉ đọc báo cáo đã lưu. Với `evaluation_report/2.0`, manifest phải
`completed`, có cùng run ID và xác minh tên, kích thước, SHA-256 của cả bảy
payload. Reader tính lại khóa so sánh từ protocol, cohort, lịch sử, tập ứng viên
và định nghĩa chỉ số. Với AUC, reader đối chiếu ID người dùng, số mẫu và lý do
không tính được với các bảng tổng hợp và cấu hình. Bảng xếp hạng phải khớp
danh sách người dùng và trung bình từng chỉ số. Các dòng cohort phải khớp
metadata và tổng hợp của lần chạy. Báo cáo không có người đủ điều kiện và
báo cáo chỉ có chỉ số xếp hạng vẫn được đọc.
Bản lỗi được liệt kê trong `reader.errors`. Báo cáo đã xác minh được
ưu tiên trước legacy, theo thời điểm tạo ghi trong config. Có thể chọn một lần
chạy bằng `RECSYS_BENCHMARK_SUMMARY` trỏ tới `summary.csv`.

Bảng xếp hạng dùng K. AUC có số người dùng tính được, số không tính được và lý do.
AUC bằng 0 vẫn hiển thị 0. UI tách điều kiện so sánh offline khỏi việc khớp các
checkpoint đang cài. Model được train trong lần chạy như Cornac không mặc nhiên
có checkpoint trên máy. Reader không suy diễn độ phủ AUC cho báo cáo cũ.

`save_results()` mặc định giữ nguyên cấu hình truyền vào. Riêng runner
`benchmarks.run_pretrained` dùng `bind_summary=True` để gắn SHA-256 của
`summary.csv` vào bản xuất legacy. Writer Phase 2 dùng manifest của Evaluation.

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q tests/service tests/ui tests/evaluation
```

Trên Windows, khi Python 3.10 nhận đường dẫn `TEMP` dạng rút gọn như
`TRUNGH~1`, test của Evaluation có thể so sánh đường dẫn này với tên đầy đủ
do writer trả về. Lệnh dưới chuẩn hóa thư mục tạm riêng cho tiến trình test,
giữ nguyên cấu hình hệ thống và các assertion.

```powershell
@'
import os, pathlib, subprocess, sys
env = os.environ.copy()
for key in ("TEMP", "TMP", "TMPDIR"):
    if env.get(key):
        env[key] = str(pathlib.Path(env[key]).resolve())
args = [sys.executable, "-B", "-m", "pytest", "-q", "tests/service", "tests/ui", "tests/evaluation"]
sys.exit(subprocess.call(args, env=env))
'@ | .\.venv\Scripts\python.exe -B -
```

Bộ test dùng bundle nhỏ và Streamlit AppTest. Chạy lại trên bản ghép Evaluation
để kiểm tra cả writer 2.0. Việc hỗ trợ LightGCN compact của Service không tự
đăng ký LightGCN với registry đánh giá native.

## Session state and interaction storage

`get_service()` keeps each UI adapter in Streamlit session state. The process cache
holds a private pretrained template; `create_real_service()` returns a new session
facade and a lightweight native inference wrapper. Weights, mappings and training
history are reused without copying the large arrays. Changing fallback or recording
an interaction in one session does not change another session or the comparison
backend. Comparison combines the fixed bundle history with one immutable runtime
snapshot from the selected UI session/account. Every model receives the same raw-ID
snapshot; new interactions cannot affect only the later models in that request.

Runtime interactions are an exclusion overlay, not retraining: a positive click does
not turn a user without a trained profile into a personalized user. The default
history lasts only for the session; the original bundle history survives restart.

Applications requiring durable history can explicitly supply a SQLite store:

```python
from src.service.history import SQLiteInteractionStore
from src.service.pretrained import PretrainedServiceFacade

store = SQLiteInteractionStore("runtime/history.sqlite3", namespace="catalog-v1")
service = PretrainedServiceFacade.load(bundle_path, allow_cold_start_fallback=True)
service = service.new_session(history_store=store, account_id=authenticated_account_id)
service.record_user_interaction(raw_user_id, raw_game_id, rating=1.0)
```

Reuse the same database path, namespace and authenticated account after restart.
The caller supplies the authenticated account; selecting a raw dataset user ID in
this demo is not login. Namespace identifies the source ID space, so unrelated
catalogs must use different namespaces. Records are scoped by namespace, account,
and raw user ID. Reads refresh from storage, so explicitly shared account history
is visible across instances. SQLite writes are transactional and failures propagate;
there is no silent fallback to volatile memory. The UI does not automatically enable
account persistence because it has no authentication flow.

The single recommendation view uses an explicit price-filter checkbox. Disabled
means `None`. Enabled with zero means free games only. The UI enables the two filters
independently based on the metadata available for the current mode.

## Comparison deadlines

The installed legacy bundle adapters give each comparison model 60 seconds by
default, including any wait for an active request on that model. They use the
loaded weights in the current process. When a request times out, comparison
returns `ModelTimeoutError` and continues with the remaining models. Python cannot
interrupt the underlying computation in this mode. The timed-out model keeps its
execution slot until the operation ends, so later requests cannot accumulate
extra workers for it.

Set `RECSYS_COMPARISON_TIMEOUT_SECONDS` to a positive finite number before starting
the app to choose a hard deadline. This mode executes each model in a disposable
Python process, includes its checkpoint reload in the deadline, and terminates
and reaps the process when it expires. It adds startup, disk and RAM costs per
request. Set the variable to `off` to run without a deadline. Restart after
changing timeout or source settings. Parent-side loading and verification remain
startup operations outside the per-model deadline.

Custom adapters can supply their own cancellations through
`recommend_with_timeout(user, timeout=..., ...)` when a hard deadline is requested.
