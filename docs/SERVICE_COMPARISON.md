# Service: so sánh đề xuất của nhiều model

Đây là API mở rộng cho Phase 2, bổ sung trên contract `BaseRecommender` và
`RecommendationService` hiện có. Các chữ ký `fit`, `score_items`, `recommend`,
`recommend_games`, `train`, `evaluate_model` và DTO `RecommendationResult` được giữ nguyên.
DTO mới chỉ định nghĩa tại `src/contracts/dto.py` và được export từ `src.contracts`.

## Điều kiện tích hợp Model

- Model kế thừa `src.contracts.BaseRecommender`, đã fit hoặc nạp sẵn.
- Dimensions, `mapping_fingerprint`, `train_fingerprint` khớp dataset train của Service.
- `score_items(user_id, item_ids)` nhận chỉ số nội bộ, giữ nguyên thứ tự candidate,
  trả vector điểm hữu hạn có đúng độ dài. Dùng helper `BaseRecommender.recommend`
  để giữ quy tắc lọc lịch sử và hòa điểm theo internal item ID tăng dần.
- Cùng dataset/mapping không bắt buộc là cùng Python object; so sánh fingerprints.
- Service không triển khai LightGCN, không tự train các model trong registry.

## Gọi API

Ví dụ dưới đây giả sử `bpr_model`, `popularity_model`, `lightgcn_model` đã được
train/nạp đúng `train_dataset`. BPR/Popularity có implementation trong repo;
LightGCN do team Model cung cấp.

```python
from dataclasses import asdict
from src.service import RecommendationService

service = RecommendationService(
    model=bpr_model,
    train_dataset=train_dataset,
    model_registry={
        "BPR": bpr_model,
        "Popularity": popularity_model,
        "LightGCN": lightgcn_model,
    },
)

comparison = service.compare_recommendations(
    raw_user_id="u123",
    model_names=["BPR", "Popularity", "LightGCN"],
    top_k=5,
    exclude_played=True,
    genre_filter=None,
    max_price=None,
    extra_seen=("game-reviewed-after-training",),
)
payload = asdict(comparison)  # có thể json.dumps(payload)
for name, outcome in comparison.results.items():
    if outcome.status == "success":
        print(name, outcome.actual_model_name, outcome.recommendations)
    else:
        print(name, outcome.error_code, outcome.error_message)
```

Model chính chỉ phục vụ API `recommend_games()`; registry chỉ chứa model được
đăng ký tường minh để so sánh. Ví dụ trên cố ý đăng ký cả BPR vào registry.

```python
service.available_models                      # tuple tên theo thứ tự đăng ký
service.register_model("LightGCN", lightgcn_model)
service.register_model("LightGCN", replacement, replace=True)
```

Đăng ký không train và chưa khẳng định model sẵn sàng. Kiểm tra readiness/mapping
diễn ra trong từng lần so sánh để model lỗi không làm mất kết quả model khác.
Tên trùng với object khác bị từ chối, trừ khi đặt `replace=True`.
`swap_model()` chỉ đổi model chính dùng cho API một model; registry giữ nguyên
để tên thuật toán không bị đổi nghĩa. Dùng `register_model(..., replace=True)`
khi muốn cập nhật riêng model gắn với một tên trong registry.
`train()` vẫn train model chính/fallback; các model khác cần được chuẩn bị riêng.

## Kết quả và lỗi

`ComparisonResult.user_id` là ID gốc đã chuẩn hóa khoảng trắng.
`results` là dict giữ đúng thứ tự `model_names`, với mỗi entry là `ModelComparisonResult`:

| Trường | Ý nghĩa |
| --- | --- |
| `model_name` | Tên đăng ký được yêu cầu |
| `status` | `success` hoặc `error` |
| `recommendations` | Tuple các `RecommendationResult`; rỗng khi lỗi hoặc hết candidate hợp lệ |
| `actual_model_name` | Tên thuật toán thật của object; có thể khác tên đăng ký |
| `is_fallback` | Luôn là `False` ở API so sánh; giữ trường để DTO có thể mở rộng |
| `error_code`, `error_message` | Thông tin lỗi riêng của entry; `None` nếu thành công |

Trong `RecommendationResult` của API so sánh, `model_name` là tên registry để
khớp tiêu đề cột UI; tên thuật toán bên trong model ở `actual_model_name`.

- User ID rỗng, K/bộ lọc sai, danh sách model rỗng/sai kiểu/trùng tên: raise
  `InvalidParameterError` cho toàn yêu cầu, trước khi chạy model.
- Service chưa gắn dataset: raise `ModelNotFittedError` cho toàn yêu cầu.
- User ngoài mapping raise `UnknownUserError`; user không có positive train raise
  `ColdStartError` cho toàn yêu cầu, kể cả khi API một model cho phép fallback.
- Model chưa đăng ký: entry lỗi `ConfigurationError`.
- Model chưa fitted: entry lỗi `ModelNotFittedError`.
- Model fitted nhưng dimensions/mapping/train khác: entry lỗi `DataValidationError`.
- Exception nghiệp vụ khi chạy model: entry dùng tên exception chung.
- Exception bất ngờ: entry `ModelExecutionError`, chi tiết traceback ghi vào Python logging.

Không đủ K hoặc không còn game phù hợp vẫn là `success`. Lọc mọi lịch sử positive
và negative khi `exclude_played=True`; giá chưa rõ bị loại nếu có lọc giá.
Hai API một model và nhiều model dùng cùng hàm xếp hạng/lọc/ánh xạ DTO.
Không khởi tạo lại Service hoặc kiểm tra toàn bộ dataset cho mỗi model mỗi request.

API so sánh không chấm fallback vì như vậy các cột có thể giống nhau dù gắn tên
những thuật toán khác nhau. `recommend_games()` vẫn giữ fallback toàn cục hiện có
cho một model, kể cả khi so sánh từ chối user đó. Không dùng user 0 thay cho user lạ.

## UI và luồng pretrained v1.1

UI có tab **So sánh model**, thông qua capability tùy chọn `UIComparisonService`.
`UIRecommendationService` cũ giữ nguyên. `UIServiceAdapter` chuyển tiếp API mới
khi backend hỗ trợ; backend cũ báo không hỗ trợ và không hiện nút chạy so sánh.

Demo explicitly registers its two illustrative models and supports user/model/K/filter selection. The BPR, TextBPR, and LightGCN flow uses a separate `PretrainedComparisonService` that verifies each bundle's declared data fingerprint, ordered user/item mappings, and interaction history.
The selected mode's bundle is loaded at startup for single-model tabs. If that bundle is missing or invalid, the UI still opens; single-model actions report that mode as unavailable, while the comparison tab can still use other installed bundles. A successfully loaded selected model is reused for comparison.
Comparison loads the remaining bundles lazily and reports load and metadata failures per model.
Without an explicit source, selections with mutually incompatible fingerprints, mappings
or train history report a conflict for each incompatible bundle. The selection order
has no effect. Set `RECSYS_COMPARISON_DATA_FINGERPRINT` to the expected fingerprint
from the training manifest to reject a bundle from a different source while serving
bundles that match it. The mapping and history checks still apply. A compatible model
can run on its own when another model fails. Users must be mapped in the eligible
selection, and returned rows must carry the identity of their executing model.
Declared metadata establishes consistency between bundles. Establishing the original data source
also requires verifying the training manifest and artifacts. These bundles use the legacy pretrained interface.

Genre filtering uses the bundle catalog's explicit `genres` field. Price filtering uses the shared USD
catalog at `artifacts/catalog/game_prices.json`, keyed by original game ID. When filtering by genre,
a model with missing genre metadata returns its own error. The remaining models must agree on the
games matching the selected genres.

Điểm giữa các model không có chung thang đo. Màn hình này so sánh danh sách đề xuất;
benchmark Recall/NDCG/AUC trên cùng protocol thuộc luồng Evaluation riêng.

The compact dataset validator checks interaction order, bounds and user offsets in
chunks. It avoids materializing interaction objects and building per-user history
copies. Foreign datasets use a packed key/label array to compare their public
histories with the interaction rows. This still needs O(interactions) extra space.

## Kiểm chứng

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Test gồm lỗi riêng từng model, readiness/fingerprints, cold-start tách khỏi fallback,
lọc thiếu K/rỗng, candidate order, API một model, đăng ký/thay model, BPR/Popularity
thật trên fixture nhỏ, và thao tác UI bằng Streamlit AppTest.
Các test UI đồng bộ dùng idle event loop không mở socket; không kiểm tra network
server, JavaScript trong trình duyệt hoặc tác vụ async.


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

Tests use package imports and helper modules, with importlib mode configured in
`pyproject.toml`. Run the complete suite from the repository root using the command
above.


## Comparison runtime contract

Both comparison services accept keyword-only `extra_seen=()`. IDs must be nonempty
strings; they are normalized, deduplicated and frozen before running models. With
`exclude_played=True`, these IDs join the training exclusions before selecting the
final top K. With `exclude_played=False`, neither exclusion is applied. Runtime
interactions do not retrain a model or establish a trained user profile.

`UIServiceAdapter` defaults to the active session's `get_interaction_snapshot(user)`;
applications can supply an explicit snapshot. `ComparisonResult.history_policy` is
`train_plus_snapshot`, and `extra_seen` records the normalized snapshot actually
used. API callers wanting train-only comparison pass an empty snapshot explicitly.
The legacy model comparison adapter accepts `extra_seen`; a custom adapter must
support it to compare with runtime history. Failure is reported per model rather
than silently ignoring history.

Unknown registry names return `ConfigurationError` entries in requested order.
Shared invalid input and unknown users still reject the request. An empty result is
successful when every eligible candidate has been excluded.

The UI saves the result and its inputs in session state, including mode, model
selection, user, K, filters and history snapshot. Ordinary reruns preserve successes
and errors. Input/history changes or a failed new request discard the old result;
mode changes also clear the saved comparison.

## Benchmark provenance on the UI

The UI reads `run_config.json` beside the selected summary and shows run/source,
UTC timestamp, split, selected/evaluated/skipped users, cohort, history policy,
candidate policy, K and aggregation. Checkpoint matching requires the actual SHA256
of installed `weights.npz`, the SHA256 of `model_info.json`, and the data fingerprint.
Checksums are cached by file signature; changed files are not silently accepted.
Reports identify each row as matched, mismatched or unverified. Matching is evidence
of byte/config consistency, not proof that the original data or evaluation is valid.

New `save_results()` exports bind `summary.csv` to `run_config.json` through
`artifacts.summary_sha256`. Existing reports are never rewritten to invent this
proof. Reports without this digest or complete evaluation context remain visible as
historical/unverified, but are not charted as verified current-model metrics. A
current-model chart includes only matching checkpoint rows under a verified common
cohort, split, candidate policy and user count. Demo services have no installed
checkpoint identity and do not claim a historical report matches their demo models.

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
