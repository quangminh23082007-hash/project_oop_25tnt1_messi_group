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

Demo explicitly registers its two illustrative models and supports user/model/K/filter selection. The BPR/TextBPR flow uses a separate `PretrainedComparisonService` that verifies each bundle's declared data fingerprint, ordered user/item mappings, and interaction history.
The selected mode's bundle is loaded at startup for single-model tabs. If that bundle is missing or invalid, the UI still opens; single-model actions report that mode as unavailable, while the comparison tab can still use the other bundle. A successfully loaded selected model is reused for comparison.
Comparison loads the other bundle lazily and records load/metadata failures per model. It chooses the first bundle with valid metadata as its reference; incompatible bundles get their own error, and if no bundle can be verified then none is reported as a successful comparison. Unknown users are rejected against the verified mapping; comparison does not use fallback.
Declared metadata can establish consistency between bundles, but it cannot prove that a fingerprint itself truthfully describes the original source data. Genre/price filters remain disabled because legacy metadata is unverified. These bundles remain legacy models and are not converted into `BaseRecommender` objects or synthetic datasets.

Điểm giữa các model không có chung thang đo. Màn hình này so sánh danh sách đề xuất;
benchmark Recall/NDCG/AUC trên cùng protocol thuộc luồng Evaluation riêng.

Validate dataset gom history theo user trong một lượt quét interactions, rồi đối chiếu từng user. Độ phức tạp giảm từ O(users x interactions) xuống O(users + interactions); Với InteractionDataset, validator dùng mảng compact, kiểm cặp theo chunk 1 triệu dòng và đối chiếu history từng user; không tạo bản sao Python cho toàn bộ cặp. Dataset theo protocol khác dùng bản gom nhóm có bộ nhớ O(interactions).

## Kiểm chứng

```powershell
.\.venv\Scripts\python.exe -m pytest tests/service tests/ui -q
```

Test gồm lỗi riêng từng model, readiness/fingerprints, cold-start tách khỏi fallback,
lọc thiếu K/rỗng, candidate order, API một model, đăng ký/thay model, BPR/Popularity
thật trên fixture nhỏ, và thao tác UI bằng Streamlit AppTest.
Các test UI đồng bộ dùng idle event loop không mở socket; không kiểm tra network
server, JavaScript trong trình duyệt hoặc tác vụ async.
