# Contracts mở rộng v2.1 — Review Quality, TextBPR, LightGCN, Multi-model Service và Evaluation

**Ngày cập nhật:** 03/12/2026, múi giờ Asia/Bangkok.  
**Rà soát trước bàn giao:** 09/12/2026; main vẫn ở baseline dưới; đã bổ sung payload decisions/reviews cho persistence và thống nhất base path của artifact refs.  
**Repository:** `quangminh23082007-hash/project_oop_25tnt1_messi_group`.  
**Baseline đã đọc trực tiếp:** `main` tại `3c7438b64322a4f4b68348a4dcaf71b7bf2a2903`.  
**Trạng thái:** đã cập nhật phạm vi theo các quyết định của Data/Model/Service trong ảnh người dùng cung cấp; chi tiết API/schema bên dưới là bản đặc tả đề xuất để triển khai thống nhất, chưa phải code đã có trên `main`.  
**Sản phẩm của lần làm việc này:** tài liệu; không thay đổi mã nguồn, không commit/push.

**Thay thế bản tài liệu ngày 02/12/2026.** Main mới chỉ thêm link Kaggle vào README so với baseline hôm trước; source chưa có các mở rộng này. V2.1 là phiên bản tài liệu và các hợp đồng bổ sung; `evaluation_report/2.0` vẫn là schema báo cáo Precision/AUC đã định nghĩa, không phải version checkpoint.

## 1. Phạm vi chốt cho đợt mở rộng

Giữ bài toán **personalized top-K trên phản hồi nhị phân** và bổ sung theo cách tương thích với phiên bản đang chạy.

| Mức | Nội dung |
|---|---|
| A — Data đã chốt hướng | Lọc review text quá ngắn/spam; lọc theo thời gian chơi khi có evidence; xuất review selection và thống kê, giữ nguyên interaction dataset |
| A — Model đã chốt hướng | Điều chỉnh số review dùng cho mỗi game của TextBPR; thêm LightGCN; lưu feature/model artifacts có provenance |
| A — Service đã chốt hướng | Nhận nhiều model, UI hiện cạnh nhau; một model load/inference lỗi không làm mất kết quả các model còn lại |
| A — Evaluation của Duy Phát | Precision@K + AUC; hỗ trợ LightGCN và biến thể TextBPR; report/candidates/cohort chung; tests/config/runner |
| B — đề xuất Evaluation tiếp theo | Cornac BPR đối chuẩn; phân tích nhóm user theo số train positives; thí nghiệm tách tác động quality filter và review cap |
| C — hạ tầng bổ sung khi cần | DatasetBundle có manifest; registry/artifact adapters; Service/UI đọc báo cáo mở rộng |
| D — thực nghiệm tùy chọn | Chia theo thời gian chặt chẽ, nhiều seed, Cross Validation, tuning và ablation |
| Ngoài phạm vi bản chốt này | Rating 1–5, RMSE/MSE/MAE, next-item, next-basket, bundle recommendation, online learning |

Thuật toán mới đã được xác nhận là **LightGCN**, không phải một GCN tùy ý. ItemKNN đã không được chọn trong trao đổi; NMF cũng không nằm trong đợt này. Các ngưỡng lọc, detector spam, số review/game và hyperparameter LightGCN **chưa được nêu bằng giá trị cụ thể trong ảnh**: contracts quy định tên/kiểu/ràng buộc và yêu cầu config resolved, không bịa ra các giá trị đã được nhóm đồng ý.

Các ý “lọc text giúp TextBPR tốt hơn” và “LightGCN tốt hơn BPR” là giả thuyết cần benchmark, không phải kết quả đã được chứng minh. Nếu nhóm đổi sang bài toán ngoài phạm vi, cần phụ lục riêng; không đưa nhãn 1–5 vào Interaction.rating hiện tại.

## 2. Hiện trạng được xác nhận trên main

| Thành phần | Đã có | Khoảng trống cho phần mở rộng |
|---|---|---|
| Model | Popularity, BPR, TextBPR; `score_items` ở model native | LightGCN; cap review ở luồng public; manifest quality/cap; registry/scoring providers |
| Metrics | RecallAtK, NDCGAtK; mặc định K=5,10 | PrecisionAtK; score metric AUC |
| Evaluator | `evaluate`, `evaluate_rankings`; validation/test; lịch sử và fingerprint | API báo cáo có metric không định nghĩa ở một số user |
| Benchmark | Hai runner train/native và pretrained; CornacMostPop; progress ở runner pretrained | Cornac BPR; config mở rộng; báo cáo AUC và cohort |
| Results | `summary.csv`, `per_user.csv`, `skipped_users.csv`, `run_config.json` | Sidecar cho AUC, mẫu số riêng, manifest đánh dấu một run đã hoàn thành |
| Data | DatasetSplits; chia random/temporal theo user; mapping train; review riêng | Review quality selection, playtime evidence; gói frozen đầy đủ khi cần |
| UI | BPR/TextBPR dữ liệu thật, từng chế độ; fallback; benchmark cơ bản | Multi-model registry/outcomes, cô lập lỗi, columns độc lập; report viewer |

Các hạn chế kỹ thuật cần biết trước khi sửa:

1. `Evaluator.__init__` hiện yêu cầu mọi `BaseMetric` có K dương thuộc `protocol.ks`. Vì vậy AUC không thể chỉ được thêm vào danh sách metric cũ.
2. `EvaluationResult.metrics` và `UserEvaluation.metrics` hiện là float hữu hạn. Serializer yêu cầu cùng key ở mọi user và mean trên cùng số user. Không đặt `None`, `NaN`, hoặc một AUC giả bằng 0 vào các dict này.
3. Provider ở `benchmarks/legacy_adapter.py` tên `SavedModelRanker` hiện chủ yếu trả top-K qua `rank_items`. Top-K đó không đủ để tính AUC toàn danh mục.
4. Native `DatasetSplits` và legacy `prepared_original/dataset.npz` là hai định dạng. Không đổi tên fingerprint của định dạng này thành fingerprint của định dạng kia.
5. UI benchmark hiện đọc CSV trực tiếp và biểu đồ cố định NDCG@5. Có thể chuyển nó sang report reader sau khi schema mở rộng ổn định.

## 3. Phân công và ranh giới trách nhiệm

| Bên | Cung cấp | Không tự làm thay bên khác |
|---|---|---|
| Data | Dataset gốc đóng băng; review quality filter/evidence/selection/report | Không bỏ interaction vì text xấu, không tự cap review theo nhu cầu từng model |
| Model | Cap review; feature bundle; TextBPR mới; LightGCN graph/train/export; scoring | Không dùng test chọn cap/layers; không thay evaluation ground truth |
| Evaluation — Duy Phát | Precision/AUC; adapters; cùng users/candidates/history; thí nghiệm quality/cap/LightGCN; báo cáo | Không tự train thay model nhóm hoặc cam kết metric tăng |
| Service/UI | Nạp nhiều artifact; recommendation từng model; lỗi từng cột; kết quả saved benchmark | Không train lại trong UI, không tính metric từ danh sách đề xuất đơn lẻ |

Evaluation có thể cài adapter của model đối chuẩn Cornac. Đây là phần bao ngoài thư viện; không sửa mã nguồn Cornac. Model nhóm tự viết vẫn do người phụ trách Model cung cấp.

## 4. Những API/DTO cũ phải giữ nguyên

Giữ constructor, thứ tự field, kiểu và hành vi mặc định của:

- `InteractionRecord(user_id: str, item_id: str, rating: float, timestamp: int = 0)`.
- `Interaction(user_id: int, item_id: int, rating: float, timestamp: int = 0)`.
- `ReviewRecord`, `GameItem`, `ScoredItem`, `RecommendationResult`, `ModelConfig`, `ItemFeatures`.
- `DatasetSplits(train, validation, test, report=...)`.
- `UserEvaluation`, `SkippedUser`, `EvaluationResult`.
- `BaseMetric.compute(ground_truth, ranked_items, num_total_items) -> float`.
- `BaseRecommender.fit(train_dataset, *, validation_score=None, item_features=None, verbose=False)`.
- `BaseRecommender.score_items(user_id, item_ids)` và `config() -> dict`.
- `BaseEvaluator.evaluate(model, train_dataset, evaluation_dataset, *, additional_seen_dataset=None)`.
- Hai phương thức cũ của `Evaluator`: `evaluate(...) -> EvaluationResult` và `evaluate_rankings(...) -> EvaluationResult`.
- `save_results(...)`, config/CLI cũ và bốn loại file kết quả cũ.

Không thêm abstract method bắt buộc vào `BaseRecommender` hoặc `BaseEvaluator`. Code và checkpoint cũ tiếp tục dùng luồng cũ. Precision được chọn tường minh; mặc định cũ vẫn chỉ Recall/NDCG.

`ModelConfig` cũ là convenience config cho các model hiện có. Thuật toán mới có schema tham số riêng trong `ModelSpec.parameters`; không thêm mọi tham số của mọi thuật toán vào một dataclass chung.

## 5. Contracts Data → các phần còn lại

### 5.1. Quy tắc dữ liệu bắt buộc

- Raw user/game ID là chuỗi; internal ID là số nguyên trong mapping, không nhận bool.
- Label chỉ là số `0.0` hoặc `1.0`. Nhãn 0 là phản hồi tiêu cực quan sát được; không đồng nghĩa mọi ô trống đều là nhãn 0.
- `timestamp`: Unix milliseconds UTC; `0` biểu thị không có/không đáng tin. Không dùng mtime của file thay cho thời điểm tương tác.
- Mapping được fit trên train và đóng băng. Ba split sử dụng cùng thứ tự raw IDs, kích thước và mapping fingerprint.
- Sau preprocessing, mỗi cặp user–game thuộc tối đa một split và xuất hiện tối đa một lần trong split đó. Chính sách khử trùng và thứ tự đầu vào phải được ghi lại.
- `get_user_seen_items(u)` chứa **mọi phản hồi đã quan sát**, cả 0 và 1. `get_user_positive_items(u)` chỉ chứa label 1.
- Review không được ghép nhầm giữa các sự kiện trùng user–game. Text, label và thời gian phải có cùng nguồn sự kiện, hoặc có bằng chứng về thời điểm text đã tồn tại.
- Fit/tổng hợp các đặc trưng học từ dữ liệu chỉ sử dụng train của lần thực nghiệm. Encoder pretrained bên ngoài phải khai báo tên/revision; aggregation/IDF/vocabulary của dự án không dùng validation/test.
- User/item bị loại do thiếu mapping, thiếu profile, lọc core hoặc dữ liệu không hợp lệ phải có số đếm và lý do.

### 5.2. DatasetBundle bổ sung, không thay DatasetSplits

```python
@dataclass(frozen=True)
class DatasetBundle:
    splits: DatasetSplits
    manifest: DatasetManifest
```

`DatasetManifest` là schema chính xác trong Phụ lục A. Các nhóm field bắt buộc:

| Field | Ý nghĩa |
|---|---|
| schema_version | `dataset_bundle/2.0` |
| bundle_fingerprint | Hash của manifest canonical, bao gồm các checksum payload |
| producer_revision | Git revision của producer |
| source_artifacts | Nguồn, checksum, kích thước; đường dẫn chỉ để định vị |
| preprocessing_spec | Chuyển label/ID, dedup, timestamp, review alignment và lọc mapping |
| split_spec | Chiến lược, scope, tỷ lệ, seed, quy tắc làm tròn/kích thước tối thiểu |
| num_users, num_items | Kích thước không gian mapping |
| mapping_fingerprint | Fingerprint mapping thực sự của dataset |
| train_fingerprint | Bằng `split_fingerprints['train']` |
| split_fingerprints, review_fingerprints | Đúng ba key train/validation/test |
| split_counts | Mỗi split có interactions, positive, negative, active_users, reviews_with_text |
| timestamp_summary | Unit, sentinel, known/unknown count, min/max known timestamp |
| catalog_fingerprint | Danh mục, gồm metadata được cung cấp |
| artifact_refs | File tương đối trong bundle, loại file, sha256, size_bytes, số record |

Manifest này **không thay thuật toán fingerprint hiện tại của dataset**. Validator so sánh fingerprint hiện có với giá trị công bố. `bundle_fingerprint` là danh tính bổ sung cho toàn bộ gói gồm catalog, review và provenance.

Schema các map bắt buộc, không chỉ là các key tùy ý:

| Map | Các key và kiểu bắt buộc |
|---|---|
| preprocessing_spec | `label_policy: str`, `id_normalization: str`, `dedup_policy: str`, `input_order: str`, `timestamp_source: list[str]`, `timestamp_conversion: str`, `review_alignment: str`, `mapping_filter: str`, `native_fingerprint_abi: str` |
| split_spec | `strategy: str`, `scope: str`, `val_ratio: float`, `test_ratio: float`, `split_seed: int`, `min_interactions: int`, `split_size_rule: str`; `temporal` là object khi dùng TemporalSplitSpec, null khi random; fold metadata chỉ bắt buộc khi thực sự chạy folds |
| split_counts[split] | `interactions: int`, `positive: int`, `negative: int`, `active_users: int`, `reviews_with_text: int` |
| timestamp_summary[split] | `unit: str`, `unknown_sentinel: int`, `known_count: int`, `unknown_count: int`, `min_known_ms: int | null`, `max_known_ms: int | null` |

Các chuỗi policy phải chỉ rõ quy tắc đang thực hiện, không dùng “default” không có định nghĩa. `native_fingerprint_abi='numpy_i8_f8_little_endian_v1'` cho môi trường hiện tại: khôi phục đúng mapping order, row order, int64 IDs/timestamps và float64 labels rồi **tính lại** fingerprint bằng implementation native. Reader ABI khác phải từ chối hoặc có implementation xác minh tương đương được kiểm thử; không lấy digest công bố để gán thẳng vào cache dataset.

Validator yêu cầu đúng ba key train/validation/test ở các map split; cùng dimensions/mapping; train fingerprint bằng split train; pair duy nhất/disjoint; review khớp chính xác pair/label/timestamp. Counters là integer không bool, không âm; interactions=positive+negative, reviews_with_text<=interactions, known_count+unknown_count=interactions; known min/max phải >0 và theo đúng payload. Catalog keys phải khớp GameItem.item_id.

Quy tắc canonical của bundle mới: SHA256 trên JSON UTF-8 `sort_keys=True`, `separators=(',', ':')`, `ensure_ascii=False`, `allow_nan=False`, bỏ riêng field `bundle_fingerprint`. Tuple trở thành JSON array. Artifact/source refs được sắp theo logical_name duy nhất. Các field locator và producer_revision được giữ trong hash; chuyển locator hoặc sửa provenance tạo bundle ID mới, dù payload có thể giữ nguyên. Hash raw bytes của từng payload được kiểm tra trước khi publish.

API Data mới:

```python
class DataPipeline:
    def prepare_bundle(
        self,
        games_path: str,
        interactions_path: str,
        *,
        reviews_path: str | None = None,
        split_config: SplitConfig | None = None,
        temporal_spec: TemporalSplitSpec | None = None,
        output_dir: Path | None = None,
    ) -> DatasetBundle: ...

def validate_dataset_bundle(bundle: DatasetBundle) -> None: ...
def load_dataset_bundle(manifest_path: Path) -> DatasetBundle: ...
```

`prepare()` và `export_artifacts()` cũ giữ nguyên. Để định dạng tái nạp mới không còn mơ hồ, bundle mới chứa:

- `mapping.json`: user_ids và item_ids theo đúng index.
- `catalog.jsonl`: toàn bộ catalog native, kể cả game ngoài train mapping; đúng các field GameItem, không tạo giá/thể loại giả.
- `game_stats.jsonl`: mọi GameStats với `item_id`, `positive`, `negative`, `tags`; không coi Wilson rating dẫn xuất là label của interaction.
- `catalog_metadata.json`: `synthetic_item_ids` đã sắp, `snapshot_at_utc` (có thể null), `source_stats_scope`; giữ được provenance game synthetic khi tái nạp.
- `train.jsonl`, `validation.jsonl`, `test.jsonl`: tất cả Interaction, gồm cả dòng không có review và label 0.
- `train_reviews.jsonl`, `validation_reviews.jsonl`, `test_reviews.jsonl`: ReviewRecord có text thật; mỗi dòng phải khớp một interaction của split tương ứng.
- `dataset_report.json`: snapshot JSON-compatible đầy đủ của DatasetSplits.report, không chỉ các counters rút gọn trong manifest.
- `event_provenance.jsonl`: bắt buộc với strict temporal; mỗi retained pair có split, internal IDs, source logical_name + source event/row ID; review có text source event và thời gian text available_at_ms. Experiment không temporal có thể không cung cấp và phải khai báo chưa verify as-of provenance.
- `manifest.json` và các thống kê trong manifest.

JSONL dùng UTF-8, một JSON object/dòng, LF, không NaN/Infinity, không object Python tùy ý. Interaction và review được ghi theo `(user_id, item_id)` tăng dần; catalog và stats theo raw item_id tăng dần. Reader khôi phục đầy đủ catalog, stats, synthetic_ids và report; không fit lại mapping. Không sử dụng các file review-only hiện có để suy ra toàn bộ interactions vì chúng có thể thiếu dòng không có text.

`catalog_fingerprint` được định nghĩa mới là SHA256 canonical JSON của object có đúng `games` (list GameItem theo raw ID), `stats` (list GameStats theo raw ID), `synthetic_item_ids` (list đã sắp), `snapshot_at_utc`, `source_stats_scope`. Dùng cùng quy tắc JSON UTF-8 canonical ở trên. Các tuple genres/tags thành array và giữ thứ tự. Synthetic IDs phải thuộc games; stats key/item_id phải khớp và thuộc catalog. Catalog thống nhất cho ba split.

`artifact_refs` chứa mỗi payload bắt buộc đúng một lần, logical_name/path duy nhất; **không chứa manifest.json** để tránh hash tự tham chiếu. Relative paths được normalize, không absolute, không `..`, không thoát bundle bằng symlink. `output_dir=None` tạo bundle in-memory: checksum/size/records là kết quả stream chính bộ canonical bytes mà exporter sẽ ghi, chưa khẳng định file đã tồn tại. `validate_dataset_bundle` tính lại từ dữ liệu in-memory; `load_dataset_bundle` kiểm tra file thực tế trước khi dựng object.

Xuất vào thư mục staging mới, đóng file, kiểm tra tất cả payload, publish manifest cuối và đổi tên thư mục để công bố bundle hoàn chỉnh. Không trộn payload của hai lần xuất. Mapping metadata phải được sao chép/freeze; `frozen=True` không tự làm dict lồng bên trong bất biến.

### 5.3. Điều kiện riêng cho temporal/Cross Validation — tùy chọn

Hiện code temporal chỉ yêu cầu có ít nhất một timestamp hợp lệ và sắp theo từng user. Trước khi công bố một benchmark temporal chặt chẽ, Data phải bổ sung:

1. `temporal_scope`: `per_user` hoặc `global_cutoff`, không gọi hai kiểu là một.
2. `unknown_time_policy`: `error` hoặc `drop_and_report`; không âm thầm coi timestamp 0 là lịch sử cũ nhất.
3. `equal_time_policy`: giữ các sự kiện đồng thời trong cùng partition; không chia chúng sang hai phía để rồi tuyên bố thứ tự thời gian nghiêm ngặt. Tỷ lệ thực tế có thể lệch tỷ lệ mục tiêu và phải được báo cáo.
4. Kiểm chứng thứ tự thời gian sau dedup/lọc; user không đủ các nhóm thời gian được xử lý bằng quy tắc ghi rõ và thống kê.
5. Review phải được ghép theo cùng event hoặc kiểm chứng as-of. Loader hiện lấy text không rỗng đầu tiên theo cặp có thể mất provenance khi có nhiều sự kiện trùng; đây là việc cần xử lý trước temporal chặt chẽ, không phải kết luận rằng artifact benchmark cũ đã bị leakage.

`TemporalSplitSpec` ở Phụ lục A là cấu hình **bổ sung**, không đổi SplitConfig cũ. Chỉ truyền khi SplitConfig.strategy='temporal'. Scope global_cutoff yêu cầu train_end_ms và validation_end_ms >0, train_end_ms<validation_end_ms: train có t<=train_end_ms; validation có train_end_ms<t<=validation_end_ms; test có t>validation_end_ms. Scope per_user dùng nhóm timestamp nguyên vẹn và boundary_rule đã ghi; kiểm tra max(train_u)<min(validation_u) và max(validation_u)<min(test_u) khi các tập đó không rỗng. Nếu thiếu partition thì drop/report hoặc error theo policy đã công bố, không giả là đủ ba tập.

Boundary rule per_user của extension: giữa các cặp cut giữ ít nhất một timestamp group trong mỗi tập, chọn cặp có tổng độ lệch tuyệt đối nhỏ nhất so với target train/validation counts, hòa thì chọn cut train rồi cut validation sớm hơn. Target counts lấy từ split_size_rule đã công bố; ít hơn ba nhóm thời gian thì loại user và đếm `insufficient_time_groups`. Catalog/source stats tổng toàn nguồn không được dùng làm feature train-derived trong temporal nếu chưa tính lại trên train hoặc có bằng chứng available-as-of; title/genre/price snapshot cũng phải có availability phù hợp nếu đưa vào mô hình temporal.

Mỗi split seed/fold có một bundle riêng. Tách `split_seed`, `model_seed`, `evaluation_user_seed`. Train lại model và đặc trưng train-derived cho mỗi fold; không dùng model pretrained của fold khác. `fold_id`, `fold_count`, `parent_source_fingerprint` nằm trong split_spec khi sử dụng folds.

### 5.4. Review quality — phạm vi Data đã chốt

Luồng thống nhất:

```text
Frozen TRAIN interactions + original train reviews + optional source evidence
  -> Data: quality filter
  -> ReviewSelection (các source ReviewRecord được giữ)
  -> Model: cap/selection review theo mỗi item
  -> frozen encoder -> ItemFeatureBundle
  -> TextBPR mới, train lại trên cùng interaction TRAIN
```

Lọc ở đây là **lọc text dùng làm feature**, không xóa Interaction, user/item, history, graph edge hay validation/test target. Review xấu có thể bị bỏ khỏi text view trong khi phản hồi 0/1 của cặp đó vẫn ở nguyên train. Nếu Data muốn bỏ cả interaction, phải tạo dataset/experiment mới và train lại mọi model cần so sánh trên dataset ấy.

API thêm tại `src/data/review_quality.py`:

```python
def select_train_reviews(
    train_dataset: InteractionDataset,
    config: ReviewQualityConfig,
    *,
    evidence: Sequence[ReviewEvidence] = (),
    dataset_manifest: DatasetManifest | None = None,
) -> ReviewSelection: ...
```

Quy tắc:

- Chỉ xét `train_dataset.iter_reviews()`; selection không nhận validation/test làm nguồn và mỗi record phải bằng source record nguyên bản, kể cả text/label/timestamp.
- Độ dài là `len(review.text.strip())` theo Unicode code points. Ngưỡng min_text_chars là integer >0 không bool; None nghĩa là không bật ngưỡng. Không tự loại ngôn ngữ hoặc chuyển chữ hoa/thường nếu config chưa nói.
- Spam dùng rule đã đăng ký, có ID và revision bất biến, tham số được Data validate. Detector học từ dữ liệu dự án chỉ fit train. Rule ID thiếu/không hỗ trợ hoặc detector chạy lỗi thì báo lỗi; không tự coi toàn bộ review là sạch/spam.
- Quy tắc playtime so sánh phút đã chuẩn hóa >=min_playtime_minutes; ngưỡng là số hữu hạn >=0 không bool. None tắt quy tắc. Evidence chỉ được dùng khi gắn đúng source event; không ghép review này với playtime của event khác.
- `ReviewEvidence` giữ source artifact/event, tên cột, đơn vị nguồn, phút chuẩn hóa có thể None, basis (`at_review`/`snapshot`/`unknown`), available_at_ms. Giá trị 0.0 có chứng cứ khác với missing.
- Ingestion hiện có có thể biến missing/invalid playtime thành 0; loader text hiện không mang playtime. Vì vậy **không diễn giải số 0 legacy là playtime bằng 0 đã xác minh**. Không tự đoán phút hay giờ từ độ lớn con số.
- Bật playtime filter nhưng thiếu evidence hợp lệ: theo missing_playtime_policy do Data chọn (`error`, `keep`, `drop`). Keep vẫn tăng missing counter; drop gắn reason playtime_missing. Temporal chỉ nhận evidence available-as-of train, không lấy snapshot về sau làm chứng cứ quá khứ.
- “Thiếu” chỉ là không có giá trị/nguồn đã khai báo unknown. Evidence có key trùng, sai event/timestamp, checksum không khớp, số âm/NaN/bool hoặc conversion/unit không hợp lệ là DataValidationError kể cả missing policy keep; không hạ dữ liệu hỏng xuống thành missing để bỏ qua.
- Mỗi predicate được đánh giá; reject là hợp của reasons too_short/spam/low_playtime/playtime_missing. Reason counts có thể chồng nhau; input=selected+rejected, không yêu cầu tổng reason counts bằng rejected.
- Không yêu cầu selection có ít nhất một review: Data vẫn xuất selection rỗng có report đúng. Nếu TextBPR cần encode nhưng không còn review nào thì Model raise EmptyDatasetError; các model không dùng text vẫn sử dụng train bình thường.

Selection report phải có input_review_count, selected_review_count, rejected_review_count, reason_counts, missing_playtime_count, items_with_selected_reviews, items_without_selected_reviews. Đếm items trong train mapping; giữ cả các item không có text.

Persist selection như **derived artifact** tham chiếu source bundle, không sửa nguồn `train.review_fingerprint` hay `DatasetBundle`. `selection.jsonl` giữ records; `decisions.jsonl` giữ quyết định theo train pair, source text hash và các reasons; `selection_manifest.json` chứa policy/evidence hash, payload checksum và report. Tính lại selection_fingerprint từ canonical policies/evidence identity và records đã sắp theo (item_id,user_id); không chỉ dùng số lượng review để định danh.

`ReviewSelection.decisions` giữ một ReviewDecision cho **mỗi source review đầu vào**, kể cả review bị loại. Mỗi dòng gồm pair/timestamp, SHA256 của nguyên văn text UTF-8, kept, rejection_reasons và missing_playtime. Decisions theo (item_id,user_id), không trùng pair; source review hash/timestamp phải khớp train. Kept khi và chỉ khi rejection_reasons rỗng. Reasons duy nhất theo thứ tự chuẩn too_short, spam, low_playtime, playtime_missing; chỉ chứa các lý do thực sự làm reject. Với missing policy keep, missing_playtime có thể true nhưng không có rejection reason playtime_missing. Saver ghi trực tiếp decisions này, không dựng lại từng quyết định từ aggregate counters hoặc chỉ từ các review còn giữ.

Định dạng và API persistence của selection:

```python
def save_review_selection(
    selection: ReviewSelection,
    *,
    artifact_store_root: Path,
) -> Path: ...  # path tới selection_manifest.json

def load_review_selection(
    manifest_path: Path,
    train_dataset: InteractionDataset,
) -> ReviewSelection: ...

def validate_review_availability(
    train_dataset: InteractionDataset,
    evidence: Sequence[ReviewEvidence],
    dataset_manifest: DatasetManifest,
) -> Mapping[str, JSONValue]: ...
```

Artifact nằm ở `<artifact_store_root>/review_selections/<selection_fingerprint>/`. Manifest có chính xác nhóm key: schema_version=`review_selection/2.1`, identity_profile=`native_dataset_v1`, source_bundle_fingerprint (nullable), mapping_fingerprint, train_fingerprint, source_review_fingerprint, quality_config, quality_config_fingerprint, evidence_fingerprint, selection_fingerprint, availability_validation, report, payloads. Payloads là ArtifactRef với logical names `selection`, `evidence`, `decisions`: các file selection.jsonl/evidence.jsonl/decisions.jsonl; thêm dependency refs có kiểm chứng nếu spam detector cần weights riêng. Mỗi ref là path tương đối trong selection directory, không có manifest tự tham chiếu. File JSON/JSONL canonical UTF-8/LF, no NaN; metadata file checksum dùng bytes thực tế.

Không có DatasetBundle đầy đủ vẫn được dùng source identity trio từ InteractionDataset native v1 đã verify; source_bundle_fingerprint=null và profile ghi rõ. Không dùng legacy prepared không có source reviews/evidence để giả thành native source. Load selection verify mọi payload, config/counts/hash, source records với train; không chỉ tin digest do manifest khai báo.

Với cùng canonical JSON ở mục 5.2, hash payload được chốt:

- Quality config hash: object `{schema:'review_quality/1',config:...}` chứa đúng sáu field ReviewQualityConfig.
- Evidence hash: object `{schema:'review_evidence/1',mapping_fingerprint,train_fingerprint,source_review_fingerprint,records:[...]}`; records là đầy đủ field ReviewEvidence, sắp theo (item_id,user_id).
- Selection hash: object `{schema:'review_selection/2.1',source_bundle_fingerprint,mapping_fingerprint,train_fingerprint,source_review_fingerprint,quality_config_fingerprint,evidence_fingerprint,availability_validation,records:[...]}`; bundle fingerprint có thể null; records là đầy đủ field ReviewRecord được giữ, sắp theo (item_id,user_id).
- Không đưa locator/mtime/path hoặc ID của chính digest đó vào ba hash này. Rule/dependency revision/checksum thuộc quality_config hoặc dependency metadata đã bind vào spam_parameters; không dùng tên model mutable thay checkpoint hash.

Khi dataset_manifest được truyền, selector gọi validate_review_availability và lưu kết quả ở selection.availability_validation. Strict temporal runner bắt buộc truyền manifest. Hàm kiểm chứng dùng global train_end_ms hoặc per-user max retained train timestamp từ split có nguồn rõ, yêu cầu evidence/text available_at không vượt cutoff và không unknown. Manifest không temporal hoặc không được cung cấp thì availability_verified=false, không tự suy ra temporal từ thứ tự mảng. Đây là precondition bắt buộc trước khi ghi nhãn strict temporal experiment.

## 6. Contracts Model → Evaluation/Service

### 6.1. Interface cho mọi model top-K mới

Model native mới tiếp tục kế thừa `BaseRecommender` hiện tại. Interface quan trọng nhất:

```python
class BaseRecommender:
    def fit(
        self, train_dataset, *, validation_score=None,
        item_features=None, verbose=False,
    ): ...

    def score_items(
        self, user_id: int, item_ids: Sequence[int],
    ) -> Iterable[float]: ...

    def config(self) -> dict: ...
```

Quy tắc `score_items`:

- Trả đúng một score cho từng candidate theo **đúng thứ tự đầu vào**, kể cả khi IDs không tăng dần.
- Chấp nhận request rỗng và trả vector rỗng.
- Score là số thực hữu hạn; được âm; không bool, NaN, Infinity. Không ép score BPR thành xác suất chỉ để tính AUC.
- Không tự loại seen items, không tự lấy top-K và không tự thay candidate set trong hàm score.
- Không fit hoặc sửa trạng thái học khi đang score. Cùng artifact/input trả cùng score trong dung sai số học đã khai báo.
- Dữ liệu train, mapping, số user/item và ItemFeatures phải khớp identity đã fit. Không xác minh bằng kích thước đơn thuần.
- Không fit thành công nếu callback validation hoặc feature validation thất bại; model invalidated và raise lỗi phù hợp.

Model dùng text có thể yêu cầu ItemFeatures. Model không dùng text không bị buộc nhận feature matrix có nghĩa. ModelConfig cũ và các tên alias hiện có được giữ nguyên.

### 6.2. Provider pretrained chỉ biết ranking

Luồng cũ với `rank_items(...)` vẫn được hỗ trợ. Với yêu cầu AUC, provider phải bổ sung capability score công khai:

```python
class ScoringRankingProviderProtocol(RankingProviderProtocol, Protocol):
    def score_items(
        self, user_id: int, item_ids: Sequence[int]
    ) -> Iterable[float]: ...
```

`RankingProviderProtocol` hiện tại vẫn giữ `name`, `num_users`, `num_items`, `data_fingerprint`, `rank_items`. Protocol bổ sung đặt tại `src/evaluation/protocol.py`; không tạo dependency ngược từ src/contracts sang src/evaluation.

- Yêu cầu AUC mà provider không có `score_items` hợp lệ: raise `ConfigurationError` trước vòng lặp user.
- Không suy ra AUC từ top-K, không gán score 0 cho phần catalog không được trả về, không đọc private field của model ngoài adapter được chủ sở hữu công bố.
- Có score metric: lấy vector score full candidates một lần/user và dùng chính vector đó cho top-K lẫn AUC.
- Không có score metric: tiếp tục dùng đường `rank_items` tối ưu hiện tại.

### 6.3. Registry — triển khai cùng người phụ trách Model

`ModelSpec` có `model_id`, `display_name`, `config_version`, `parameters`, `mode`, `artifact_path`. Tất cả parameters phải JSON-serializable và được entry của model kiểm tra. `display_name` không rỗng và **duy nhất trong một run**; runner/adapter gán chính tên đó vào EvaluationResult.model_name và mọi sidecar để join không nhập nhằng hai cấu hình cùng model_id.

Registry chỉ là bảng đăng ký trong code, không import module tùy ý từ đường dẫn do config cung cấp. Model ID không phải enum đóng trong shared contracts; Model có thể đăng ký thuật toán mới mà Evaluation không phải biết tên class.

```python
def build_model(spec: ModelSpec) -> BaseRecommender: ...
def get_model_capabilities(
    model_id: str,
    *,
    mode: Literal['train', 'pretrained'],
    boundary: Literal['native_benchmark', 'legacy_benchmark', 'service'],
) -> ModelCapabilities: ...
```

`build_model` ở src/models/registry.py là factory **native train**, trả BaseRecommender chưa fit. Trained artifact loader cho Service là boundary riêng: nó trả service/serving object như hiện tại, không khẳng định raw-ID `recommend_games` là internal-ID scoring provider.

Adapter factory cho benchmark đặt ở `benchmarks/providers.py`, vì nó cần biết nguồn dữ liệu benchmark:

```python
def prepare_benchmark_provider(
    spec: ModelSpec,
    context: DatasetBundle | LegacyPrepared,
    *,
    feature_bundle: ItemFeatureBundle | None = None,
) -> tuple[RankingProviderProtocol, Mapping[str, JSONValue]]: ...
```

Factory này thuộc phase prepare/fit của runner. Native train: build_model → fit trên context.splits.train (với validation/features đúng nguồn) → adapter chuẩn. Legacy pretrained: dùng `SavedModelRanker.load(folder, prepared, name=...)` và score capability bổ sung, verify fingerprint + ordered IDs trước khi trả. Legacy train baseline: dispatch entry `fit_legacy(prepared)` được đăng ký, như MostPop/Cornac BPR; không truyền LegacyPrepared vào BaseRecommender.fit như thể nó là InteractionDataset. Metadata trả về chứa resolved config, capability theo boundary, fit_performed và fit_seconds/null. Provider sẵn sàng có name/dimensions/data_fingerprint/rank_items; yêu cầu AUC còn phải có score_items. Với native provider, data_fingerprint là bundle identity đã verify; với legacy giữ data_fingerprint nguyên gốc. Unknown mode/profile/algorithm combination thì ConfigurationError, không tự cast hoặc dùng loader Service thay adapter benchmark.

Text train variant phải resolve/load/build và validate ItemFeatureBundle theo BenchmarkVariantSpec trước khi gọi factory, rồi truyền keyword feature_bundle. Factory recheck matrix/train/mapping/dependency identity trước fit, truyền bundle.features và trả feature_artifact_id trong metadata để export. LightGCN/non-text hoặc pretrained mode không được dùng keyword này để thay features dưới weights đã load. Không dùng global variable hay thuộc tính ModelSpec chưa khai báo để truyền feature configuration.

`mode='train'`: artifact_path phải None, runner fit trên train của bundle hiện tại. `mode='pretrained'`: artifact_path bắt buộc, runner không gọi fit model đó. Các alias `text-bpr`/`text_bpr` hiện có vẫn được chuẩn hóa như trước.

ModelCapabilities công bố `can_fit`, `can_score_items`, `can_rank_items`, `can_score_global`, `requires_item_features`. Capability là khai báo có kiểm chứng, không thay thế việc kiểm tra callable, shapes, mapping và score thực tế.

### 6.4. Artifacts và khả năng nạp cũ

Release manifest, model bundle format và evaluation report là ba version độc lập.

- Giữ nguyên loader checkpoint `format_version=3`, checksum và thứ tự mapping của BPR/TextBPR hiện có.
- Manifest release không có schema mới được hiểu là legacy, không tự đổi tên hay băm lại để giả thành artifact mới.
- Artifact mới khai báo model_id, loader_id, artifact_format/version, config_version, resolved parameters, ordered mapping identity, train identity, dependency/feature refs và checksum của mọi file.
- Legacy chỉ có `data_fingerprint` thì giữ nguyên tên và thuật toán đó. Report có thể ghi thêm `derived_mapping_sha256`/`derived_train_view_sha256` với tên và thuật toán mới rõ ràng; không gọi chúng là fingerprint native do lần train cũ công bố.
- Loader validate xong trước khi kích hoạt instance. Nạp lỗi giữ instance đang hoạt động; không tự chuyển demo hoặc tự train.

### 6.5. LightGCN — thuật toán mới đã được chọn

Public class đề xuất: `LightGCNRecommender` trong `src/models/lightgcn.py`; `model_id='lightgcn'`, `config_version='lightgcn/1'`. Dùng nguyên fit/score_items/config như mục 6.1. Không cần một kiểu Interaction hoặc Evaluator riêng cho LightGCN.

Graph/scoring của bản này theo kiến trúc LightGCN trong [bài báo gốc](https://arxiv.org/abs/2002.02126v4):

```text
R[u,i] = 1 chỉ khi có cặp TRAIN tích cực (u,i) duy nhất.
A = [[0,R],[R.T,0]], node order: user 0..U-1, item U+i.
S = D^(-1/2) A D^(-1/2), inverse degree của node degree0 bằng 0.
E[l+1] = S E[l].
Efinal = mean(E[0],...,E[L]); score(u,i) = dot(Efinal[u],Efinal[U+i]).
```

- Không có self-loop, feature transform hay nonlinear activation trong graph propagation của profile lightgcn/1. Combination là uniform cả layer 0..L; bias=false; graph_dropout=0.
- Chỉ train positives tạo edges/degrees; adjacency sparse có 2×số cặp train tích cực directed entries. Không tạo graph dense kích thước (U+I)^2.
- Label 0 không là edge nhưng vẫn chặn sampled negatives và vẫn được loại ở history. Validation/test không vào edges, degree, propagation hoặc training sampler.
- Giữ mapped isolated nodes, công bố zero-degree counts; số hữu hạn ở mọi bước. Không xóa các node này để làm mất mapping row.
- Training negative pool của user là I trừ **toàn bộ train seen**, không dùng knowledge của validation/test. Đây là policy riêng của dự án cần công bố, không khẳng định giống tuyệt đối code tác giả.
- Không có negative hợp lệ thì skip/count positive training samples của user đó và kết thúc hữu hạn; edges của user ấy vẫn ở graph. Nếu không có training triple khả dụng trong cả train thì báo lỗi thay vì loop vô hạn.
- Model không dùng text; yêu cầu ItemFeatures phải được adapter xử lý rõ là unsupported, không âm thầm đưa text vào một model khác rồi vẫn gọi đó là LightGCN.

Tham số phải được Model chốt trong config resolved: `n_factors>0`, `n_layers>=0`, `n_epochs>0`, `batch_size>0`, `learning_rate>0`, `reg>=0`, `random_seed>=0`, `patience>0`, `negatives_per_positive>0`, `device`. Các integer không nhận bool; floats phải finite. n_layers=0 dành cho ablation factorization. Không xem bất kỳ giá trị số minh họa nào là cấu hình đã train hoặc đã tối ưu.

Profile loss đề xuất để tránh hai implementation hiểu khác nhau: `bpr_softplus_sampled_ego_l2/1`: với B sampled triples, mean softplus(score(u,j)-score(u,i)) + reg/(2B) × tổng squared norms của layer0 user/positive/negative embeddings trong batch. Optimizer Adam, weight_decay=0 để không regularize hai lần; initialization và dtype được config/manifest ghi rõ. Đây là quyết định triển khai đề xuất của nhóm; Model có thể đề nghị đổi version loss trước khi train.

Epoch của profile dự án là một lượt shuffle qua các cặp train positive dùng được, mỗi cặp lấy negatives_per_positive mẫu uniform có hoàn lại. Ghi triples thực tế, optimizer steps, graph propagations, epochs/best epoch, device/precision, peak memory và graph-build/fit time. Cùng số epoch không có nghĩa LightGCN và BPR dùng cùng compute.

Graph manifest ghi graph_spec_version, mapping/train identity, positive-edge hash, normalization, n_layers/combination, dtype, edge/node/zero-degree counts. Negative-pool cache còn phải bind full train-seen hash. Cache final embeddings bind graph hash + checkpoint/ego-weight hash + n_layers + aggregation + dtype; optimizer update/refit/restore checkpoint invalidates cache.

Model export một artifact serving sau khi restore checkpoint được chọn: final_user_embeddings (U,d) và final_item_embeddings (I,d), finite, đúng mapping, checksum và provenance. Serving/benchmark score bằng dot product từ matrices; không propagate toàn graph lại cho từng user. Train/resume checkpoint và serving artifact có thể khác representation và phải có format/version riêng. CPU loader cho matrices phục vụ inference mà không yêu cầu GPU/encoder; không ép artifact LightGCN vào legacy format-3 của BPR/TextBPR.

### 6.6. TextBPR: review cap và feature identity

Quy ước cap trong hợp đồng này là **số review tối đa trên mỗi game sau quality filtering**. ReviewCapSpec có max_reviews_per_item (integer>0 hoặc None=all), selection_policy và random_seed. Không dùng 0 để đồng thời biểu thị all và zero; không chọn cap theo test.

Hai policy versioned có thể hỗ trợ: canonical_pair_order_v1 (raw user ID tăng dần trong mỗi item) và seeded_hash_v1 (sắp SHA256 canonical JSON của seed/raw user/raw item/timestamp/source text hash; tie theo raw user ID). Policy không phụ thuộc cap/batch/order file để cap nhỏ là subset lồng của cap lớn. Policy không hỗ trợ thì ConfigurationError. Data không thực hiện cap thay Model.

API mới giữ builder cũ hoạt động:

```python
def build_selected_item_features(
    train_dataset: InteractionDataset,
    selection: ReviewSelection,
    encode_batch,
    *,
    cap_spec: ReviewCapSpec,
    artifact_store_root: Path,
    quality_selection_ref: ArtifactRef,
    encoder_name: str,
    encoder_revision: str,
    encoder_options: Mapping[str, JSONValue],
    batch_size: int = 32,
) -> ItemFeatureBundle: ...

def validate_item_feature_bundle(
    bundle: ItemFeatureBundle,
    train_dataset: InteractionDataset,
    selection: ReviewSelection,
    expected_spec: FeatureBuildSpec,
) -> None: ...
```

Feature builder xét cả positive và negative TRAIN reviews như hiện tại, chỉ khác quality/cap selection. Encoder revision pin bất biến; tokenizer/truncation/pooling options được resolved/persist; aggregation giữ `mean_normalized_reviews_then_l2/1`. Mỗi review embedding L2-normalized trước mean, vector item L2-normalized hoặc 0 khi thiếu/cancel text; row order đúng train item mapping. Items mất hết review vẫn giữ zero row. Toàn selection sau cap rỗng thì báo lỗi TextBPR path, không tự đổi sang model khác.

Data selection được publish/verify trước khi encode. quality_selection_ref trỏ selection_manifest.json, relative_path tính từ artifact_store_root đã khai báo (không từ feature directory); các payload refs bên trong selection manifest tính từ selection directory. Root được caller tin cậy cấu hình, ref không được thoát root hoặc qua symlink ra ngoài. Cách này tái sử dụng một quality selection giữa nhiều cap mà không copy toàn bộ review text cho mỗi biến thể.

**Giữ ABI:** `ItemFeatures.text_fingerprint` tiếp tục bằng source `train.review_fingerprint`, vì TextBPR hiện kiểm tra equality đó. Chất lượng/cap/selection không được giấu trong field này. Thêm ItemFeatureManifest: source review identity; quality selection identity; post-cap training-review identity; resolved FeatureBuildSpec; encoder/aggregation; matrix shape/dtype/hash; feature_artifact_id.

`feature_artifact_id` là SHA256 canonical JSON của các identity/spec/checksum trên, bỏ riêng field ID của chính nó. Matrix checksum tính trên contiguous little-endian float64 bytes theo row order; dtype/shape nằm trong manifest. Manifest giữ payload refs của post-cap selection và feature matrix, verify lại trước fit/export/load. Việc cùng dimensions và source-review hash chưa đủ xác định cùng features.

Feature persistence được chốt, không để consumer tự đoán:

```python
def save_item_feature_bundle(
    bundle: ItemFeatureBundle,
    *,
    artifact_store_root: Path,
) -> Path: ...  # path tới feature_manifest.json

def load_item_feature_bundle(
    manifest_path: Path,
    train_dataset: InteractionDataset,
    expected_spec: FeatureBuildSpec,
    *,
    artifact_store_root: Path,
) -> ItemFeatureBundle: ...
```

Thư mục `<artifact_store_root>/item_features/<feature_artifact_id>/` có feature_manifest.json, features.npy, selected_reviews.jsonl. NPY version1.0, C-order dtype `<f8`, shape(num_items,dimension), load bằng allow_pickle=False; raw matrix_sha256 là hash element bytes còn feature_matrix_ref.sha256 là hash toàn file NPY. Selected reviews JSONL lưu nguyên ReviewRecord sau cap, sorted (item_id,user_id). Hai payload refs này relative feature directory. Manifest thêm quality_selection_ref; loader verify/load selection từ ref chung, kiểm chứng với train và expected spec, rồi gọi validate_item_feature_bundle. ItemFeatureBundle in-memory chứa checksum canonical payload sẽ ghi, không giả file đã tồn tại trước save. Store immutable: nếu ID đã tồn tại thì chỉ reuse sau verify exact bytes, không overwrite nội dung khác. `feature_artifact_path` trong config trỏ feature_manifest.json, không trỏ file matrix trần.

`ItemFeatureBundle.selected_reviews` chứa chính các ReviewRecord sau cap để saver có payload ghi selected_reviews.jsonl. Builder trả đầy đủ field này; loader nạp lại từ file. Validator đối chiếu từng record với quality selection, kiểm tra đúng policy/cap/order, tính lại training_review_fingerprint và checksum/record count của selected_reviews_ref. Không thể khôi phục review text từ fingerprint hoặc từ feature matrix.

Để giữ API fit cũ, runner/Model training entrypoint bắt buộc validate bundle ngay trước `fit(..., item_features=bundle.features)` và lưu feature_artifact_id vào `model artifact.dependencies.item_features.feature_artifact_id` và `run_config.models[variant_id].feature_artifact_id`. Export/load của model bản mới phải kiểm tra dependency này; không dùng naked ItemFeatures để nhận diện một biến thể quality/cap mới. Legacy entrypoint/builder vẫn giữ profile v1 cũ; không gắn nhãn quality/cap-v2 nếu không có manifest.

Tách mục đích load: train/resume/audit feature artifacts cần resolve đầy đủ quality selection/evidence theo API trên. Serving artifact đã export final item representation có thể chỉ cần matrices + checksum/provenance manifests đã bind trong model; không bắt UI tải raw reviews, quality evidence hay chạy encoder để đề xuất. Serving phải verify file/mapping/representation/checkpoint dependency IDs và ghi rõ provenance asserted từ producer, không giả đã recompute feature pipeline khi không có nguồn.

Đổi quality config/evidence/selected text/cap/encoder/aggregation làm đổi feature artifact và yêu cầu rebuild features + train lại TextBPR tương ứng. BPR và LightGCN không dùng text có thể giữ model nếu interaction train và các dependency thực tế không đổi. Tuyệt đối không thay feature matrix dưới bộ TextBPR weights đã train rồi coi đó là cùng model.

## 7. Contracts Evaluation: cohort, candidates, lịch sử

Ký hiệu cho user u:

- I: toàn bộ item trong mapping train đã đóng băng.
- H(u): mọi item đã quan sát ở train, gồm label 0 và 1; khi test có thể cộng validation theo history_policy.
- C(u): I trừ H(u).
- P(u): các item label 1 ở split đang chấm.
- N(u): C(u) trừ P(u), dùng riêng cho AUC catalog-complement.

Profile benchmark v2 được chốt:

| Thuộc tính | Giá trị |
|---|---|
| task | personalized_topk_binary |
| candidate_policy | full_train_catalog_minus_history |
| positive_threshold | 1.0 |
| exclude_seen | true |
| warm-start | user có ít nhất một train positive |
| empty_ground_truth_policy mặc định | skip |
| cold_start_policy mặc định | skip |
| validation history | train only |
| test history mặc định của profile mới | train + validation, mọi label |
| ranking tie | score giảm dần, item index tăng dần |
| aggregation | macro mean theo user được định nghĩa cho metric đó |

Config cũ vẫn có thể dùng chính sách riêng; report phải công bố chính sách thực tế và không trộn với profile v2. Nếu profile chọn test history train+validation mà không có validation history đầy đủ thì báo lỗi, không âm thầm chỉ loại train.

**Ranh giới enforce:** `run_extended` preflight áp dụng profile chặt ở bảng trên và ghi `protocol_profile='topk_binary/2.0'`. Hai report methods mới vẫn dựa vào EvaluationProtocol và history thực tế được truyền, để có thể bọc luồng cũ; chúng luôn ghi resolved candidate/history policy và `protocol_profile='custom'` nếu không thỏa bảng. Report schema version 2.0 không tự đồng nghĩa protocol profile 2.0. Truyền exclude_seen=False phải được ghi rõ ở custom report; runner chuẩn từ chối. Validation không nhận additional_seen_dataset; test không có additional history chỉ là train_only/custom, không giả train_validation.

Điều kiện kiểm tra:

1. P phải là tập con của C. P giao history, ID ngoài mapping, duplicate pair hoặc fingerprint không khớp là lỗi dữ liệu; không tự lấy intersection để làm metric đẹp hơn.
2. Không dùng label của split held-out khác để sửa N hoặc candidates. Test positives không được dùng khi xây candidate pool cho validation.
3. Cohort/selected users do Evaluation chọn một lần, seed cố định, dùng lại mọi model. `max_users=0` là toàn bộ cohort được chọn theo protocol, không phải toàn bộ mọi user trong nguồn thô.
4. Fallback cold-start không được bật ngầm trong benchmark warm-start. Nếu muốn đánh giá fallback, tạo experiment/cohort riêng có tên rõ.
5. Thiếu capability hay score sai là model/config error; không biến thành user skip để model có mẫu số thuận lợi hơn.
6. Có thể đánh giá trên ít user để phát triển mà giữ train cố định. Đổi split/train hoặc mapping đòi hỏi model tương ứng, không chỉ đổi tham số số user.

`RankingEvaluationData` hiện có được thêm đúng một field ở cuối với default để tương thích constructor cũ:

```python
get_positive_train_count: Callable[[int], int] | None = None
```

Field này chỉ bắt buộc khi bật phân tích cohort. Không dùng số seen items gồm negatives để giả thành số train positives.

Callback count phải trả integer không bool, >=0, <=num_items và <=số train seen. `count>0` phải khớp has_positive_train. Native tính từ train positive pairs duy nhất; legacy từ prepared.train đã verify. Không lấy số đếm không xác minh từ metadata.

## 8. Metric definitions được chốt

### 8.1. Recall/NDCG/Precision

Giữ công thức Recall và NDCG nhị phân hiện tại. Thêm `PrecisionAtK(RankingMetric)` với inherited compute signature.

- `Recall@K = hits_in_topK / len(P)`.
- `Precision@K = hits_in_topK / K`; mẫu số cố định K, kể cả khi catalog còn ít hơn K candidates.
- NDCG dùng gain nhị phân, discount `1/log2(rank+1)`, IDCG của `min(K, len(P))` positives.
- Provider phải trả `min(max(Ks), len(C))` item; thiếu item dù vẫn có candidates là lỗi.
- IDs duy nhất, nằm trong C, score hữu hạn, đúng tie rule.
- `empty_ground_truth_policy='skip'`: bỏ user khỏi mọi metric của experiment.
- `empty_ground_truth_policy='zero'`: user đủ các điều kiện khác vẫn vào ranking result với metric ranking bằng 0; AUC có thể undefined như dưới.

### 8.2. AUC theo score, không có K

Tên cột: `AUC`. Định nghĩa version: `auc_catalog_complement/1`.

```text
AUC(u) = sum over p in P, n in N:
         [1 if score(p)>score(n), 0.5 if equal, 0 otherwise]
         / (len(P) * len(N))
```

- Negative policy của bản này cố định `catalog_complement`. N có thể gồm item chưa quan sát, không khẳng định đó là những game user thật sự ghét.
- Không lấy mẫu negatives trong core v2. Sampled AUC là experiment tương lai với tên/định nghĩa/candidate hash riêng.
- Score bằng nhau chính xác được 0.5; không dùng item ID hoặc epsilon để phân thắng thua AUC.
- Không cần score nằm trong [0,1], cũng không cần sigmoid. Kết quả AUC hợp lệ nằm trong [0,1].
- Không có positive: undefined_reason=`no_positive`.
- Không có negative: undefined_reason=`no_negative`.
- Toàn bộ scores bằng nhau và có cả hai nhóm: AUC=0.5.
- Tính exact bằng sort/rank/count, không tạo ma trận so sánh kích thước |P|×|N|.

Macro AUC chỉ lấy mean trên user có AUC defined. Ghi riêng `num_defined_users`, `num_undefined_users` và lý do. Không đổi undefined thành 0. Không có user defined thì aggregate là `None`/JSON null/ô CSV trống, không phải 0 hoặc NaN.

Ví dụ: AUC của hai user là `[0.75, undefined]` thì mean=0.75, defined=1, undefined=1. Hai user đó vẫn có thể đều được tính Recall/NDCG/Precision.

## 9. Shared DTO và API báo cáo bổ sung

Đặt DTO mới trong `src/contracts/extensions.py`, không khai báo bản sao Interaction/EvaluationResult ở các module khác. Phụ lục A là danh sách field chuẩn.

Thiết kế dùng **envelope**:

```text
EvaluationReport
  ranking_result: EvaluationResult cũ, chứa Recall/NDCG/Precision hữu hạn
  score_values: mỗi user × score metric có value hoặc undefined_reason
  score_summaries: macro mean và coverage riêng của score metrics
  cohort_summaries: tùy chọn
  metric_definitions: tên, family, K, normalization, aggregation, unit
  metadata: nguồn, fingerprints, provenance, cohort/candidate hashes
```

Không đưa AUC vào `ranking_result.metrics`. Nhờ vậy exporter cũ và Service cũ vẫn hiểu được bốn file cũ.

`BaseScoreMetric` là interface mới, độc lập với BaseMetric có K:

```python
class BaseScoreMetric(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def compute(
        self,
        ground_truth: frozenset[int],
        candidate_ids: Sequence[int],
        scores: Sequence[float],
    ) -> ScoreMetricObservation: ...
```

`ScoreMetricObservation` có hai field `value` và `undefined_reason`. Exactly một trong hai có giá trị: defined → float hữu hạn trong [0,1], reason None; undefined → value None, reason hợp lệ. Kiểu/scores sai phải raise, không trả undefined.

API mới thêm vào concrete `Evaluator`, không sửa abstract API cũ:

```python
def evaluate_report(
    self,
    model: RankingModel,
    train_dataset: InteractionDataset,
    evaluation_dataset: InteractionDataset,
    *,
    additional_seen_dataset: InteractionDataset | None = None,
    score_metrics: Iterable[BaseScoreMetric] = (),
    cohort_spec: CohortSpec | None = None,
) -> EvaluationReport: ...

def evaluate_rankings_report(
    self,
    model: RankingProviderProtocol,
    data: RankingEvaluationData,
    *,
    score_metrics: Iterable[BaseScoreMetric] = (),
    cohort_spec: CohortSpec | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> EvaluationReport: ...
```

Không được gọi score lại cho cùng C chỉ để tạo top-K rồi tính AUC. Refactor helper nội bộ để một vector đã kiểm tra phục vụ cả hai. Provider có `rank_items` nhưng không có full scoring chỉ được dùng khi không yêu cầu score metrics.

## 10. Nhóm user/cohort — mức B

Định nghĩa theo số **game train tích cực duy nhất**; tuyệt đối không theo độ dài test hay performance model.

`CohortSpec.boundaries=(5,20)` cho ba nhóm `[1,5)`, `[5,20)`, `[20,+inf)`. Đây là ngưỡng đề xuất, không phải số liệu đã chạy. Boundaries phải nguyên dương tăng nghiêm ngặt và >1.

- Mỗi user đã vào ranking_result thuộc đúng một nhóm.
- User không có positive train vẫn theo global cold_start policy, không được giấu trong nhóm đầu.
- Với mỗi nhóm và mỗi metric, lưu mean, số defined/undefined và reasons. AUC có mẫu số riêng ngay trong từng nhóm.
- Tổng số user các nhóm bằng số user ranking_result. Weighted mean theo số user defined của từng metric tái tạo mean toàn cục của metric đó.
- Bật cohort mà context không có positive train counts: ConfigurationError trước khi chấm.

Khi bật cohort, envelope giữ `cohort_members` với user_id và positive_train_count của **đúng toàn bộ ranking-eligible users**, không trùng/thiếu. Exporter dựng lại membership, hash và means từ các count đó cộng per-user metrics, không chỉ tin summary có sẵn. Persist danh sách count/membership vào `run_config.json` theo model; UI summary không cần load toàn bộ danh sách này để vẽ chart.

## 11. Cornac BPR và model mới — mức B

`CornacBPRAdapter` mới đặt tại `benchmarks/cornac_bpr_adapter.py`. Adapter chịu trách nhiệm:

1. Fit Cornac BPR từ đúng train, bằng raw IDs theo mapping và map output về index dự án.
2. Không train từ validation/test. Dùng validation để lựa chọn cấu hình hoặc early stopping nếu triển khai.
3. Cung cấp `score_items`; nếu có đường ranking tối ưu thì thứ tự/tie/candidates phải tương đương.
4. Công bố Cornac version, resolved hyperparameters, seed, bias, positive threshold, negative sampling và train view.
5. Chấm bằng Evaluator dự án; không lấy một bảng metric Cornac khác protocol rồi ghép ngang vào summary.

Đối chuẩn cùng tên BPR không có nghĩa hai implementation giống tuyệt đối. Phải khớp hoặc công bố các khác biệt về bias, optimizer, negative sampling và preprocessing. Lựa chọn hyperparameter trên validation với ngân sách so sánh được, sau đó chấm test. Không cam kết score/metric bằng nhau giữa hai thư viện.

Model mới của đợt này là LightGCN: đăng ký model_id/config qua registry, giữ hợp đồng scoring; Evaluation không cần evaluator dành riêng cho graph. ItemKNN/NMF không là yêu cầu nghiệm thu đợt này.

### 11.1. Phần Evaluation cần làm theo phạm vi nhóm vừa chốt

1. Precision/AUC/report core giữ nguyên mục 7–10; nhận LightGCN qua adapter scoring.
2. Thêm khả năng nhận `BenchmarkVariantSpec`: một variant ID duy nhất, ModelSpec, FeatureBuildSpec hoặc feature artifact đã build. Không hardcode evaluator cho từng thuật toán/cap.
3. Chạy BPR, TextBPR variant được chọn, LightGCN, CornacMostPop trên cùng source interaction dataset/mapping/split/history/candidates/users. Cornac BPR là đối chuẩn thêm nếu đã triển khai adapter, không tự coi là có sẵn.
4. Thiết kế validation experiment cho TextBPR: baseline chất lượng/cap hiện tại, đổi quality giữ cap cố định, đổi cap giữ quality cố định. So sánh LightGCN với các model còn lại là trục khác. Chỉ gắn nhãn causal/ablation khi các yếu tố còn lại và budget đã được giữ như mô tả.
5. Công bố actual review counts/items coverage, quality rejected/missing counts, selected cap/encoder, feature-build time; LightGCN công bố graph/fit/steps/memory. So sánh tốc độ không chỉ nhìn epoch hoặc inference của một user.
6. Chọn filter/cap/layers/hyperparameter trên validation theo mục tiêu đã khai báo, ví dụ NDCG@10; test dành cho các cấu hình cuối đã chọn. Grid/ngưỡng/budget không được điều chỉnh theo test rồi báo như kết quả độc lập.
7. Tập user chấm không được lọc theo “có review tốt” chỉ cho TextBPR. Items không có text vẫn là candidates và targets như cũ. TextBPR không build được features là model/variant failure, không xóa riêng user khó để làm tăng metric.

Hai identity phải tách rõ: **comparison key** dựa trên evaluation dataset/split/mapping/history/candidates/users/metric definitions; **training/feature identity** chứa quality/cap/encoder/graph/hyperparams. Quality/cap là yếu tố thực nghiệm hợp lệ nên các giá trị khác nhau của chúng không tự làm comparison key khác khi evaluation context vẫn giống nhau. Nếu filter làm mất interaction/đổi test/mapping thì đó là dataset khác và không trộn bảng matched như cũ.

Không thể kiểm chứng tác dụng của filter/cap bằng cách chấm lại nguyên TextBPR pretrained cũ: weights đó chưa học với feature artifact mới. BPR/LightGCN dùng cùng interactions có thể không cần train lại chỉ vì một text variant đổi.

## 12. File report và giao thức publish

API mới tại `src/evaluation/reporting.py`:

```python
def save_evaluation_reports(
    reports: Iterable[EvaluationReport],
    output_dir: str | Path,
    run_config: Mapping[str, object],
) -> dict[str, Path]: ...
```

Output_dir là run directory mới, chưa tồn tại. Không ghi đè hay nối tiếp một run cũ. Tạo staging sibling; kiểm tra mọi report/config; gọi logic exporter cũ cho phần ranking; ghi sidecar; checksum; publish manifest cuối; chỉ công bố thư mục hoàn chỉnh. Thất bại không để lại manifest completed và không xóa dữ liệu có trước.

| File | Nội dung và tương thích |
|---|---|
| summary.csv | Schema ranking cũ; metrics chỉ Recall/NDCG/Precision |
| per_user.csv | Schema ranking cũ; không có None trong ranking metrics |
| skipped_users.csv | Các whole-user skip theo protocol cũ |
| run_config.json | Config resolved, identities, definitions, coverage, timings và source |
| score_summary.csv | Mean/coverage riêng cho AUC và score metrics tương lai |
| score_per_user.csv | AUC từng user hoặc undefined + reason |
| cohorts.csv | Tổng hợp theo cohort; có header ngay cả khi feature không bật |
| result_manifest.json | schema_version=`evaluation_report/2.0`, run_id, status=`completed`, timestamp UTC, checksum/size của bảy file trên |

Không thêm chính checksum của result_manifest vào chính nó. File paths phải tương đối nằm trong run directory. Hashes/checksums dùng SHA256 lowercase hex. Reader từ chối file thiếu/sai checksum hoặc manifest chưa completed.

Schema CSV bổ sung:

```text
score_summary.csv:
model_name,split_name,metric_name,value,status,num_defined_users,num_undefined_users,
undefined_reasons,cohort_fingerprint,defined_user_fingerprint

score_per_user.csv:
model_name,split_name,user_id,metric_name,value,status,undefined_reason,
positive_count,negative_count

cohorts.csv:
model_name,split_name,cohort_id,positive_train_min,positive_train_max_exclusive,
metric_name,value,status,num_users,num_defined_users,num_undefined_users,
undefined_reasons
```

Status score per-user: `ok` hoặc `undefined`. Summary status: `ok` nếu có defined user, `no_defined_users` nếu không. Zero là một kết quả `ok`. Reasons là JSON object trong CSV summary. Undefined value viết ô trống trong CSV và null trong JSON; không ghi chuỗi `NaN`.

`run_config.json` bắt buộc có:

- schema_version, run_id, producer_revision, dependency versions, created_at_utc.
- task, split, history/candidate policies, K, metric definitions và tie rules.
- selected_user_count, selection seed/limit, selected_user_fingerprint, ranking-eligible cohort_fingerprint, defined-user fingerprint riêng cho mỗi score metric/model.
- candidate_context_fingerprint: hash của **IDs thực sự** (selected u, sorted history, sorted positives, catalog identity), không chỉ candidate_count. Dùng cùng quy tắc canonical và stream hash từng user để tránh lưu mọi candidate set.
- data identity profile: native_bundle hoặc legacy_prepared; fingerprints/checksums đúng nguồn, không đặt tên giả cho identity thiếu.
- ModelSpec và config resolved từng model, artifact checksum và capability; fit_performed.
- fit_seconds: thời gian fit ở run này hoặc null nếu không fit; evaluate_seconds: thời gian chấm thực tế. Nếu lưu training time gốc thì dùng original_training_seconds riêng.
- source_kind=`recomputed_benchmark`, recomputed=true cho run chấm mới. Báo cáo validation gốc nhập lại giữ recomputed=false và không giả là test mới chấm.
- Comparison key gồm dữ liệu/split, lịch sử, candidates, cohort và định nghĩa metric; không gồm model ID/hyperparameters. Khác key thì không xếp trong một bảng so sánh trực tiếp.

Vì ranking DTO cũ có `fit_seconds=0.0` mặc định, summary cũ của pretrained vẫn có thể giữ 0 theo schema cũ. Nguồn có thẩm quyền cho việc có fit hay không ở report v2 là `fit_performed=false`, `fit_seconds=null` trong metadata; UI hiển thị “không fit trong run này”, không diễn giải 0 là thời gian train gốc.

## 13. Config và CLI mở rộng

Thêm entrypoint riêng để giữ nguyên runner/config cũ:

```text
python -B -m benchmarks.run_extended --config configs/benchmark_extended.json
```

Đây là **lệnh mục tiêu sau khi triển khai**, hiện chưa có module để chạy.

Config mẫu dành cho legacy prepared đang có:

Mẫu `benchmark_config/2.0` dưới đây được giữ cho smoke/compatibility của source legacy. Thực nghiệm quality/cap/LightGCN mới dùng `benchmark_config/2.1` và cùng native bundle hoặc một migration/view được xác minh đầy đủ. Không trộn model train từ native bundle mới với weights legacy chỉ vì số user/item giống nhau.

```json
{
  "schema_version": "benchmark_config/2.0",
  "run_name": "extended_topk",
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
      "parameters": {"random_seed": 42},
      "artifact_path": null
    }
  ],
  "protocol": {
    "ks": [5, 10],
    "ranking_metrics": ["recall", "ndcg", "precision"],
    "score_metrics": ["auc"],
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
```

Với validation, history_policy phải `train_only`. Native bundle dùng data.kind=`native_bundle`, path trỏ `manifest.json`; adapter phải verify manifest. Config key/metric/model ID không hỗ trợ hoặc yêu cầu score không có capability phải fail preflight. `{}` parameters ở pretrained có nghĩa dùng config trong artifact, không lén thay hyperparameters.

Cornac BPR thêm vào models sau khi có adapter/registry: model_id=`cornac_bpr`, mode=`train`; schema tham số được adapter validate và ghi resolved config. File mẫu không ép hyperparameter chưa được chọn và không mặc định mọi máy đủ RAM để fit Cornac BPR trên toàn bộ train.

`benchmark_config/2.1` thay key `models` bằng `variants`; mỗi entry là BenchmarkVariantSpec ở Phụ lục A5. Các key data/protocol/evaluation/output_root giữ nghĩa trên. Không nhận đồng thời models và variants. Runner hỗ trợ 2.0 qua normalization entry thành variant ID theo thứ tự input, không thay semantics cũ.

Config 2.1 còn có `artifact_store_root` là path do runner tin cậy cấu hình, bắt buộc khi có text train variants cần selection/feature artifacts. Ref quality selection resolve bên trong root đó; root path tuyệt đối của máy không đi vào content hash. `feature_artifact_path` là path manifest thực tế, được kiểm tra cùng store root; không nhận path escape từ metadata.

- variant_id phải nonempty/unique, display_name cũng unique trong run; tên rõ như TextBPR_quality_cap_N do config thực tế quyết định.
- Text TRAIN bắt buộc feature_build làm expected spec: feature_artifact_path=None nghĩa build mới, path!=None nghĩa load/verify artifact theo chính spec đó. Không được chỉ có path mà thiếu expected spec.
- Pretrained mode không nhận feature_build để lén rebuild/thay features; dependency được verify từ model artifact. Nếu caller khai báo feature_artifact_path cho pretrained thì nó chỉ là file dependency phải khớp checkpoint, không phải yêu cầu áp dụng cap mới.
- Non-text variants, gồm LightGCN, yêu cầu cả feature_build=None và feature_artifact_path=None; graph spec thuộc parameters/model metadata.
- ReviewQualityConfig/ReviewCapSpec được ghi riêng, không đặt nhầm vào ModelConfig BPR cũ. Ngưỡng None là disabled, không phải giá trị đã được tối ưu.
- Service có config riêng `configs/service_models.json`; không dùng một benchmark config có mode train làm cấu hình boot UI.

Progress giữ callback `(processed_users, total_users)`. Runner in model name, processed/total, %, elapsed, ETA từ đồng hồ monotonic; throttle khoảng 10 giây giữa các dòng, in đầu và cuối. Update theo lúc hoàn thành user; không hứa heartbeat trong khi một user đang xử lý lâu. ETA là ước lượng, không cộng thời gian các model chưa đo. Preflight/prepare/fit phải có phase riêng để người dùng không nhầm là chương trình bị treo trước evaluation.

Không lưu vector score user×catalog xuống ổ đĩa. Giữ score theo một user/chunk; output chủ yếu là scalar/user và top-maxK. Chưa triển khai checkpoint/resume thì runner không được quảng cáo có thể nối tiếp một run bị dừng.

## 14. Contracts Service/UI: multi-model và đọc report

### 14.1. Multi-model recommendation — phạm vi Service đã chốt

Giữ single-model service hiện tại. Thêm facade `MultiModelRecommendationService` trong `src/service/model_comparison.py`, DTO/protocol ở shared contracts theo Phụ lục A5/A6.

```python
def load_comparison_service(
    config: ComparisonServiceConfig,
) -> MultiModelRecommendationService: ...
```

`ComparisonServiceConfig.models` là các ServingModelSpec, mỗi spec có key duy nhất, ModelSpec mode=pretrained và fallback flag tường minh. Chế độ cũ giữ default cũ. Một ModelSpec train không được kích hoạt fit ngầm khi boot UI. Facade có is_ready khi ít nhất một slot ready, list_models vẫn liệt kê các slot lỗi để UI giải thích.

Factory serving ở Service integration boundary được khai báo công khai để không phụ thuộc private registry/model:

```python
def load_serving_model(
    spec: ModelSpec,
    *,
    allow_cold_start_fallback: bool,
) -> ServingRecommendationProvider: ...
```

Factory dispatch registered loader và public serving adapter, kiểm tra identity/capabilities và trả raw-ID recommendation provider ở A6. Nó không trả internal-ID benchmark provider thay thế. Exception của factory được load_comparison_service bắt trong đúng slot.

```python
class MultiModelRecommendationService(Protocol):
    @property
    def is_ready(self) -> bool: ...

    def list_models(self) -> tuple[ServingModelInfo, ...]: ...

    def recommend_models(
        self,
        raw_user_id: str,
        *,
        model_keys: Sequence[str] | None = None,
        top_k: int = 10,
        exclude_played: bool = True,
        genre_filter: Any = None,
        max_price: float | None = None,
        extra_seen: Sequence[str] = (),
    ) -> RecommendationComparison: ...
```

Hợp đồng request/dispatch:

- Validate common request một lần: raw user ID không rỗng, top_k nguyên dương không bool, flags bool, giá finite>=0, genres hợp lệ, extra_seen là raw game IDs; model_keys không trùng, không rỗng, chỉ chứa key đã cấu hình. None chọn mọi slot theo thứ tự config.
- Freeze raw user/history/filters/flags trước khi gọi các model. Mỗi provider resolve cùng raw input qua mapping riêng; không dùng internal user index của model A cho model B.
- Mỗi selected key tạo đúng một outcome theo selection order, kể cả slot load lỗi. Nếu request hợp lệ nhưng mọi model lỗi thì trả danh sách tất cả model errors để UI hiện; không ném mất hết diagnostics vì is_ready=false.
- `recommendations=()` có thể là thành công không tìm thấy game phù hợp; không đổi thành error. `status='error'` phải không có recommendations, có ServiceFailure; `status='ok'` không có error.
- Fallback là inference thành công. Giữ RecommendationResult.model_name/is_fallback của model thật sự đã sinh đề xuất, không thay tên Popularity thành LightGCN để làm đẹp cột. Header dùng slot display_name. Với empty legacy response không biết fallback đã dùng hay chưa, fallback_used=None.
- Unsupported filter ở một model là lỗi của cột đó; không bỏ filter âm thầm rồi so với cột đã lọc. Adapter phải áp dụng cùng raw extra_seen khi exclude_played=true. Nếu backend không hỗ trợ public API tương ứng, adapter công bố unsupported và trả model error, không gọi private state.
- Source namespace, mapping identity, interaction train/history/candidate scope và catalog/filter context được verify để gắn comparison_scope=`matched`; khác scope là `independent`, thiếu bằng chứng là `unknown`. Chênh quality/cap/hyperparameters là đặc trưng variant, không tự làm evaluation scope khác nếu interactions/mapping giống nhau.
- comparison_scope áp dụng cho **các outcome thành công**, không bao gồm slot lỗi. Ít hơn hai successful outcomes thì unknown. Có ít nhất hai success: nếu có khác biệt context được verify thì independent; nếu không có khác biệt đã biết nhưng còn identity chưa verify thì unknown; chỉ matched khi tất cả successful contexts được verify bằng nhau. Failed slots vẫn hiện riêng và comparison_note nêu rõ phạm vi này, không giả cả ba model đã so sánh thành công.
- Raw scores khác model không cùng thang đo. UI hiển thị riêng, không cộng/trung bình predicted_score hay tuyên bố model thắng từ một user. Online user mới không có ground truth để UI tự tính Recall/NDCG/AUC.

Cô lập lỗi:

- Model A load/checksum/dependency lỗi: slot A lỗi; tiếp tục load B/C. Model A inference lỗi: outcome A lỗi; B/C vẫn có kết quả. Load failure có phase='load', runtime failure phase='recommend', code ổn định và message an toàn cho UI.
- Unknown model_id, unsupported artifact format, missing optional dependency hoặc config riêng của một slot cũng là slot load failure; không làm facade từ chối load các slot khác. Outer config malformed, empty/duplicate keys, execution_mode không hợp lệ và shared request sai vẫn là global error.
- Việc hydrate/validate RecommendationResult, ranks/IDs/score và metadata của từng model nằm **bên trong** error boundary của slot; output malformed của A không được làm crash bước assemble response và mất B.
- Bắt exception ở từng slot; không bắt KeyboardInterrupt/SystemExit/cancellation rồi tiếp tục. Config toàn cục sai, key trùng, shared history acquisition lỗi hoặc sự cố toàn process vẫn là request-level error. Cô lập exception trong cùng process không hứa chịu được process crash/hết RAM toàn hệ thống.
- Slot lỗi có thể retry/reload riêng theo action rõ ràng. Không tự thay bằng demo hoặc silently retrain; per-slot fallback chỉ áp dụng cold start theo cờ của chính slot.
- UI tạo các columns độc lập. Error handler của cột A không được `st.stop()` toàn view trước khi render B/C.

Execution mặc định **sequential**; “nhận nhiều model cùng lúc” nghĩa là facade quản lý nhiều instance, không hứa CPU/GPU thực thi đồng thời. Parallel là khả năng tùy chọn khi Service đã implement/test. Config yêu cầu execution_mode chưa hỗ trợ thì fail preflight.

Đo load_seconds riêng từng slot; elapsed_seconds là thời gian gọi recommend của slot bằng monotonic clock, không gộp load/UI render; unavailable slot có elapsed_seconds=None. total_elapsed_seconds là wall time của cả request có orchestration, execution_mode được ghi lại. Không gọi một timeout là đã xảy ra nếu Service chưa thực thi deadline thực sự; parallel không bảo đảm tổng thời gian bằng max model time hoặc nhanh hơn sequential.

**Khác benchmark:** UI giữ partial successes là yêu cầu đã chốt. Benchmark matched vẫn giữ strict preflight/candidates/cohort và đánh dấu model/run lỗi rõ ràng. Nếu một model bắt buộc thất bại thì không publish run như completed full comparison hoặc dùng bảng thiếu đó tuyên bố thắng mọi model. Có thể lưu partial diagnostic artifact có status riêng; không giả thành report completed ở mục 12.

### 14.2. Đọc report offline — bổ sung khi tích hợp UI

Giữ nguyên `UIRecommendationService` và các DTO recommendation hiện có. Thêm report reader riêng:

```python
class BenchmarkReportReader(Protocol):
    def list_runs(self) -> Sequence[BenchmarkRunInfo]: ...
    def load_run(self, run_id: str) -> BenchmarkRunView: ...
```

- Reader là read-only; không fit, score hoặc chạy evaluator.
- run_id là identifier được reader liệt kê; không cho phép path traversal hoặc arbitrary path từ UI.
- Ưu tiên run có manifest completed và checksum hợp lệ. Không coi file mới nhất theo mtime đương nhiên là run hoàn chỉnh.
- Reader load summary đủ cho UI; không bắt buộc nạp toàn bộ per_user.csv vào RAM khi chỉ vẽ biểu đồ.
- UI chọn run, metric và K; hiển thị split, nguồn, recomputed, protocol/comparison key và coverage.
- AUC undefined/không có user defined hiện “không xác định” cùng lý do; số 0 hiện đúng 0.
- Kết quả legacy không có sidecar: vẫn đọc được nhưng gắn schema legacy; metric counts không biết thì để unknown, không suy ra coverage AUC từ num_evaluated_users.
- Người dùng đổi model không trộn mapping, profile hoặc cache của model cũ. Loader lỗi không thay instance đang chạy.
- Fallback vẫn theo contract/cấu hình hiện có và gắn `is_fallback`. Benchmark warm-start không tự thừa hưởng toggle UI.
- Bật filter giá/thể loại khi có metadata thật đã verify; thiếu metadata thì giữ trạng thái không hỗ trợ hiện tại.

## 15. Quy tắc lỗi dùng chung

Không cần thêm exception mới để làm đợt mở rộng này. Dùng hierarchy hiện có:

| Lỗi | Exception |
|---|---|
| Metric/model ID/config không hỗ trợ; yêu cầu AUC ở rank-only provider | ConfigurationError |
| Fingerprint, mapping, score shape/type/finite, P ngoài C, checksum sai | DataValidationError |
| Chưa fit hoặc chưa load trạng thái hợp lệ | ModelNotFittedError |
| Tham số request không hợp lệ | InvalidParameterError |
| Không có train hợp lệ | EmptyDatasetError |
| Train/callback thất bại | TrainingError |
| Cold start khi policy error hoặc không cho fallback | ColdStartError/UnknownUserError theo API hiện có |
| Thiếu file/path hoặc output đã tồn tại | FileNotFoundError/FileExistsError/OSError như luồng cũ |

AUC thiếu P/N là undefined của phép đo, không phải exception dữ liệu. Một model crash/score sai không được ghi completed report rồi bỏ qua model đó. Có thể lưu log failure riêng; kết quả so sánh hoàn chỉnh phải liệt kê rõ các model đã thành công.

## 16. Danh sách file Evaluation cần thêm/sửa

### A. Bắt buộc cho Precision + AUC và report tương thích

| Thao tác | File tính từ root repo | Nội dung |
|---|---|---|
| Thêm | src/contracts/extensions.py | DTO mới trong Phụ lục A; không copy DTO cũ |
| Sửa bổ sung | src/contracts/interfaces.py | BaseScoreMetric; report-reader Protocol nếu triển khai mức C; giữ interface cũ |
| Sửa | src/contracts/__init__.py | Re-export DTO/interface mới |
| Sửa | src/evaluation/metrics.py | PrecisionAtK |
| Thêm | src/evaluation/score_metrics.py | AUC, validation, undefined reasons |
| Sửa | src/evaluation/protocol.py | ScoringRankingProviderProtocol; optional positive-count callback; validation profile |
| Sửa | src/evaluation/evaluator.py | evaluate_report/evaluate_rankings_report; score một lần/user; envelope |
| Thêm | src/evaluation/reporting.py | save_evaluation_reports, sidecar schemas, atomic publish |
| Sửa | src/evaluation/__init__.py | Export API bổ sung |
| Sửa | benchmarks/legacy_adapter.py | score_items công khai cho SavedModelRanker; callback positive train count |
| Sửa | benchmarks/cornac_adapter.py | Full scoring ở đường fit_legacy dùng cho AUC, giữ mapping gốc |
| Thêm | benchmarks/run_extended.py | Runner/config v2, capabilities, progress, không gọi train trong pretrained mode |
| Thêm | benchmarks/providers.py | Context-aware adapter factory cho native/legacy; tách loader Service |
| Thêm | configs/benchmark_extended.json | Config mới; không thay benchmark.json cũ |
| Thêm | benchmarks/feature_artifacts.py | Resolve/build/validate feature bundle của TextBPR variants; không thực hiện rule spam thay Data |
| Sửa | tests/evaluation/test_metrics.py | Precision và kiểm chứng Recall/NDCG không đổi |
| Sửa | tests/evaluation/test_evaluator.py | Dataset/native compatibility và API báo cáo |
| Thêm | tests/evaluation/test_score_metrics.py | AUC formula/ties/no P/no N/input lỗi |
| Thêm | tests/evaluation/test_reporting.py | Coverage, schemas, atomicity, không overwrite, compatibility |
| Thêm | tests/evaluation/test_extended_benchmark.py | Legacy/native adapters, selected users, no train ở pretrained, missing capability |
| Thêm | tests/evaluation/test_text_variants.py | Quality/cap provenance, cùng cohort/candidates, không chọn cấu hình bằng test |
| Sửa | docs/evaluation.md | Công thức và hướng dẫn luồng mới |
| Sửa | README.md | Cách chạy cấu hình mở rộng và xem outputs |

Giữ nguyên `src/evaluation/result.py` làm exporter cũ. `reporting.py` tận dụng API công khai cũ trong staging; không phụ thuộc private helper của serializer. Chưa cần sửa `src/contracts/dto.py`, `src/contracts/exceptions.py`, `benchmarks/export_all_users.py`, `benchmarks/pretrained_report.py`, các config benchmark/pretrained cũ hoặc các result đã chạy.

Không thêm requirements chỉ vì có metric mới: NumPy/SciPy/Cornac đã có. Nếu thuật toán mới cần dependency khác, người phụ trách model công bố và pin phiên bản phù hợp trước khi thêm.

### B. Thêm khi làm đối chuẩn/cohort/model registry

| Thao tác | File | Chủ trì |
|---|---|---|
| Thêm | benchmarks/cornac_bpr_adapter.py | Evaluation |
| Thêm | tests/evaluation/test_cornac_bpr_adapter.py | Evaluation |
| Thêm | src/evaluation/cohorts.py | Evaluation |
| Thêm | tests/evaluation/test_cohorts.py | Evaluation |
| Thêm | src/models/registry.py | Model + thống nhất input với Evaluation |
| Sửa | benchmarks/run_extended.py; configs/benchmark_extended.json | Evaluation tích hợp capabilities/registry |

### C. File Data/Model/Service theo phạm vi đã chốt trong ảnh

| Phần | File liên quan | Điều chỉnh |
|---|---|---|
| Data | src/data/review_quality.py — thêm | Rule registry, select_train_reviews và quality report |
| Data | src/data/review_evidence.py — thêm | Evidence playtime/source event, giữ missingness/đơn vị/provenance |
| Data | src/data/ingest.py; src/data/loader.py; src/data/pipeline.py | Xuất evidence/selection như artifact riêng, giữ interactions và iter_reviews gốc; không đổi label/mapping vì filter text |
| Data | src/data/artifacts.py — thêm khi triển khai gói frozen | Freeze/export/load bundle và derived refs; checksum/provenance |
| Model | src/models/lightgcn.py — thêm | LightGCNRecommender, graph normalization/training/scoring/cache |
| Model | src/models/lightgcn_artifact.py — thêm | Export/load final embeddings và train checkpoint metadata, version mới |
| Model | src/models/text_features.py; src/models/text_bpr.py | Builder selected features, cap/manifest validator và dependency compatibility |
| Model | src/models/registry.py — thêm; src/models/__init__.py | model_id lightgcn; factories/config/capabilities, exports |
| Model/Service | src/models/pretrained.py; scripts/install_model.py; configs/pretrained_models.json | Dispatch format LightGCN khi có; giữ loader BPR/TextBPR legacy |
| Model | pyproject.toml | Extra dependency train LightGCN nếu cần; pin/test backend do Model chọn, inference matrix CPU không cần graph training backend |
| Service | src/service/model_comparison.py — thêm | Multi-model facade, slot load/recommend isolation, timings/outcomes |
| Service | configs/service_models.json — thêm | ServingModelSpec keys/artifacts/fallback flags; không auto-train |
| Service | src/service/benchmark_results.py — thêm khi tích hợp report | Read-only reader chuẩn hóa legacy/v2 |
| Service | src/integration.py; src/ui/bootstrap.py; src/ui/service_protocol.py | Factory/facade wiring, protocol mới đặt cạnh single-model cũ |
| UI | src/ui/views/recommend_view.py; src/ui/service_adapter.py | Model selection/columns; lỗi từng cột, successes giữ nguyên; raw history request chung |
| UI | src/ui/views/benchmark_view.py; src/ui/components/metric_table.py | Run/metric selector, coverage/undefined/source |
| Tests Data | tests/test_review_quality.py — thêm; src/data/test_data_layer.py | Quality/evidence/threshold/reason counts và không mất interactions |
| Tests Model | tests/test_lightgcn.py; tests/test_selected_text_features.py — thêm | Toy graph, cache/artifact roundtrip, cap/quality feature identities |
| Tests Model cũ | tests/test_team_models.py; tests/test_numerical_core.py; tests/test_pretrained.py | Contract model và regression |
| Tests Service/UI | tests/service/test_model_comparison.py; tests/ui/test_model_comparison.py — thêm | Load/runtime isolation, fallback, filter/history chung, matched/independent scope |

Các file thuộc Data/Model/Service do người phụ trách phần đó triển khai; Evaluation chỉ tích hợp theo contracts. Tên file/class mới là đề xuất nhất quán trong tài liệu; Model đã chốt tên thuật toán LightGCN, không còn placeholder ItemKNN/NMF.

## 17. Kiểm thử nghiệm thu bắt buộc

| Case | Kết quả phải có |
|---|---|
| C=[1,2,3], P={2}, scores=[0.5,0.5,0.1] | AUC=0.75; top1 là ID1 nên Precision@1=0 |
| C=P={1,2}, K=5 | Precision@5=0.4, Recall=1, NDCG=1; AUC undefined no_negative; giữ user trong ranking |
| P rỗng, policy zero | Ranking=0, AUC undefined no_positive |
| P rỗng, policy skip | Whole-user skip, không có score row cho user đã skip |
| AUC per-user [0.75, undefined] | Mean 0.75; defined=1; undefined=1 |
| Tất cả score bằng nhau, có P và N | AUC=0.5 |
| Provider chỉ rank_items + yêu cầu AUC | ConfigurationError trước vòng chấm |
| Không yêu cầu score metrics | Đường ranking tối ưu cũ và outputs cũ không đổi |
| Score NaN, bool, sai độ dài/thứ tự | DataValidationError; không giả zero hay skip user |
| Mapping cùng size nhưng đổi thứ tự | Bị từ chối |
| P giao history hoặc P ngoài C | Bị từ chối, không âm thầm lọc P |
| Candidate IDs khác nhưng candidate_count giống | Hash context khác; không ghép so sánh |
| Pretrained mode | Không gọi fit trên model pretrained; Cornac baseline mode train vẫn được fit |
| Dataset/feature từ split khác | Bị từ chối hoặc artifact thuộc experiment riêng |
| Export lỗi giữa chừng/output đã tồn tại | Không publish completed manifest; không đụng run cũ |
| UI mở/đổi metric | Không gọi fit/evaluate/score; chỉ đọc report |
| Legacy validation import | recomputed=false và nguồn được giữ |
| Cohort bật | Tổng user các nhóm đúng global cohort, mean theo coverage khớp global |
| Quality filter bỏ review text | Interaction, label, mapping, history, target và LightGCN positive edges không đổi |
| Min text/playtime đúng bằng threshold | Được giữ nếu không vi phạm rule khác; missing không giả thành zero |
| Spam detector lỗi hoặc chưa đăng ký | Fail quality operation; không báo mọi review sạch |
| Quality filter bỏ hết text | Selection rỗng có report; TextBPR feature build lỗi, BPR/LightGCN vẫn có source train |
| Đổi cap/quality/encoder, cùng source review hash | feature_artifact_id khác; không nạp TextBPR checkpoint với dependency không khớp |
| Cap N và M>N, input/batch order thay đổi | Selected N là subset của M, cùng policy/seed; không lấy review held-out |
| Graph positives (0,0),(1,0), negative (0,1) | Bốn directed edges, weight 1/sqrt(2), không diagonal, isolated item1 vẫn finite |
| LightGCN layer0 với ego weights cố định | Score là dot-product MF; layer1 khớp normalized propagation + mean0,1 |
| Sửa validation/test edges | Không đổi graph/negative sampling tại cùng train; validation có thể đổi checkpoint được chọn |
| Sửa train negative, positives giữ nguyên | Graph có thể giữ nguyên, negative-pool/cache identity phải phản ánh thay đổi |
| Restore checkpoint/refit | Invalidate propagated cache; export/reload final scores khớp dung sai đã công bố |
| Một Service slot load/inference lỗi | Các slot khác vẫn có outcome và UI vẫn render; mỗi key đúng một cột |
| Một model trả [] hoặc fallback | Thành công; phân biệt empty/fallback với model error |
| Config/key request chung sai | Request-level error trước dispatch; không giả ba model cùng lỗi |
| Hai mapping khác nhau | Map cùng raw IDs riêng; independent/unknown scope, không chuyển internal index giữa model |
| UI lỗi một cột | Không st.stop toàn view; không dùng partial UI như full benchmark completed |
| Save/load ReviewSelection | Có đủ decisions cho cả kept/rejected; từng decision và thống kê khớp source reviews |
| Save/load ItemFeatureBundle | Selected review payload sau cap roundtrip đúng records/hash; không suy payload từ digest |
| Ref quality selection dùng chung | Resolve từ trusted artifact_store_root; matrix/post-cap payload vẫn bị giới hạn trong feature directory |

Test toy có ý nghĩa để kiểm chứng công thức/protocol vẫn cần trong source dù report đồ án tập trung dữ liệu thật. Sau tests, chạy smoke trên dữ liệu thật với số user nhỏ và cùng train/mapping. Chỉ chạy full benchmark sau khi preflight, capability, manifest và cohort đã khớp.

Không thể tái tính AUC chính xác từ các file top-10 đã xuất. Cần chạy scoring lại bằng model đã train, không nhất thiết train lại nếu vẫn đúng split/mapping/artifact.

## 18. Trình tự chốt và tích hợp

1. Chia sẻ bản 2.1 này: phạm vi review quality, review cap, LightGCN, multi-model Service đã có trong trao đổi. Nhóm chốt tiếp các chi tiết chưa nêu: thresholds/rule IDs, cap candidates, LightGCN hyperparameters/budget, artifact locations. API/schema ở Phụ lục A là đề xuất triển khai chung.
2. Tạo nhánh contracts mở rộng từ main; chỉ thêm DTO/interface và compatibility tests. Merge shared contracts trước các consumer phụ thuộc.
3. Data làm ReviewSelection/evidence; Model làm feature cap + LightGCN; Service làm independent slots/outcomes; Evaluation làm Precision/AUC/report/variant adapters song song. Giữ tests regression của phiên bản cũ.
4. Data/Model/Service triển khai phần sở hữu theo bảng; model mới không cần hoàn thành trước khi bắt đầu Evaluation.
5. Tích hợp trên nhánh integration; test native và legacy prepared thật; so sánh một tập user cố định, mọi model cùng comparison key.
6. Chọn cấu hình qua validation; chấm test cuối; lưu result manifest/config/summary; cập nhật report/slides theo kết quả thật.

Việc accept tài liệu không có nghĩa code đã hoàn thành hoặc mọi model chạy được. Tiêu chí hoàn thành là toàn bộ interface cần dùng có implementation và các case nghiệm thu tương ứng đạt.

## Phụ lục A. Các khai báo Python công khai bổ sung

Đây là **khai báo contracts**, không phải implementation đầy đủ. Các phần về validation, persistence, model factories và metric computation phải được cài theo những quy tắc phía trên. Dùng Python 3.10 như môi trường hiện tại.

### A1. src/contracts/extensions.py — file mới

```python
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping, Sequence, TypeAlias

from .dto import DatasetSplits, EvaluationResult

JSONValue: TypeAlias = (
    str | int | float | bool | None
    | Sequence['JSONValue'] | Mapping[str, 'JSONValue']
)


@dataclass(frozen=True)
class SourceArtifact:
    logical_name: str
    role: str
    sha256: str
    size_bytes: int
    locator: str | None = None


@dataclass(frozen=True)
class ArtifactRef:
    logical_name: str
    role: str
    relative_path: str
    sha256: str
    size_bytes: int
    records: int | None = None


@dataclass(frozen=True)
class DatasetManifest:
    schema_version: str
    bundle_fingerprint: str
    producer_revision: str
    source_artifacts: tuple[SourceArtifact, ...]
    preprocessing_spec: Mapping[str, JSONValue]
    split_spec: Mapping[str, JSONValue]
    num_users: int
    num_items: int
    mapping_fingerprint: str
    train_fingerprint: str
    split_fingerprints: Mapping[str, str]
    review_fingerprints: Mapping[str, str]
    split_counts: Mapping[str, Mapping[str, int]]
    timestamp_summary: Mapping[str, Mapping[str, JSONValue]]
    catalog_fingerprint: str
    artifact_refs: tuple[ArtifactRef, ...]


@dataclass(frozen=True)
class DatasetBundle:
    splits: DatasetSplits
    manifest: DatasetManifest


@dataclass(frozen=True)
class TemporalSplitSpec:
    scope: Literal['per_user', 'global_cutoff']
    unknown_time_policy: Literal['error', 'drop_and_report'] = 'error'
    equal_time_policy: Literal['keep_group'] = 'keep_group'
    train_end_ms: int | None = None
    validation_end_ms: int | None = None
    boundary_rule: str = 'closest_target_counts_earlier_cuts'


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    display_name: str
    config_version: str
    parameters: Mapping[str, JSONValue]
    mode: Literal['train', 'pretrained']
    artifact_path: str | None = None


@dataclass(frozen=True)
class ModelCapabilities:
    can_fit: bool
    can_score_items: bool
    can_rank_items: bool
    can_score_global: bool = False
    requires_item_features: bool = False


@dataclass(frozen=True)
class MetricDefinition:
    name: str
    definition_version: str
    family: Literal['ranking', 'score']
    k: int | None
    higher_is_better: bool
    unit: str
    aggregation: str
    normalization: str


@dataclass(frozen=True)
class ScoreMetricObservation:
    value: float | None
    undefined_reason: Literal['no_positive', 'no_negative'] | None = None


@dataclass(frozen=True)
class ScoreMetricValue:
    user_id: int
    metric_name: str
    value: float | None
    undefined_reason: Literal['no_positive', 'no_negative'] | None
    positive_count: int
    negative_count: int


@dataclass(frozen=True)
class MetricSummary:
    metric_name: str
    value: float | None
    num_defined_users: int
    num_undefined_users: int
    undefined_reasons: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class CohortSpec:
    boundaries: tuple[int, ...] = (5, 20)


@dataclass(frozen=True)
class CohortMember:
    user_id: int
    positive_train_count: int


@dataclass(frozen=True)
class CohortSummary:
    cohort_id: str
    positive_train_min: int
    positive_train_max_exclusive: int | None
    num_users: int
    metrics: tuple[MetricSummary, ...]


@dataclass(frozen=True)
class EvaluationReport:
    ranking_result: EvaluationResult
    metric_definitions: tuple[MetricDefinition, ...]
    score_values: tuple[ScoreMetricValue, ...] = ()
    score_summaries: tuple[MetricSummary, ...] = ()
    cohort_summaries: tuple[CohortSummary, ...] = ()
    cohort_members: tuple[CohortMember, ...] = ()
    metadata: Mapping[str, JSONValue] = field(default_factory=dict)
    schema_version: str = 'evaluation_report/2.0'


@dataclass(frozen=True)
class BenchmarkRunInfo:
    run_id: str
    schema_version: str
    status: str
    split_name: str
    model_names: tuple[str, ...]
    created_at_utc: str | None
    comparison_key: str | None
    recomputed: bool | None


@dataclass(frozen=True)
class BenchmarkRunView:
    info: BenchmarkRunInfo
    metric_definitions: tuple[MetricDefinition, ...]
    ranking_rows: tuple[Mapping[str, JSONValue], ...]
    score_rows: tuple[Mapping[str, JSONValue], ...]
    cohort_rows: tuple[Mapping[str, JSONValue], ...]
    run_config: Mapping[str, JSONValue]
```

Validators được đặt ở module sở hữu hoặc `__post_init__`, nhưng không được bỏ kiểm tra vì type hints. JSONValue loại NaN/Infinity, bytes, set, ndarray và object tùy ý khi serialize. Mapping/Sequence phải được snapshot/freeze để caller không thể thay thông tin đã validate. Legacy run có thể thiếu created_at/comparison_key/recomputed: giữ None thay vì dựng dữ liệu.

Metadata timestamp mỗi split có các key chính xác: `unit='unix_ms_utc'`, `unknown_sentinel=0`, `known_count`, `unknown_count`, `min_known_ms`, `max_known_ms`; min/max None khi không có known time. Counts phải cộng đúng interactions.

Một EvaluationReport có đúng một ranking_result. Tên metric duy nhất giữa ranking và score. Metric definitions phải khớp toàn bộ metric được yêu cầu; tên score metric không được xuất hiện trong ranking metrics. Với mỗi score metric có đúng một score row cho mỗi user trong ranking_result, kể cả undefined. MetricSummary có defined+undefined bằng số user đó, reasons cộng bằng undefined, và value bằng mean các defined value trong dung sai số học. Không có user defined thì value None.

Score row user IDs phải đúng tập ranking_result.per_user; positive_count bằng len(relevant_items), negative_count bằng candidate_count-positive_count của user tương ứng; counts là integer không bool và không âm. Mỗi score definition có đúng một summary. Với AUC, defined khi và chỉ khi cả hai counts >0; no_positive khi positive_count=0, no_negative khi positive_count>0 và negative_count=0. Direct compute với cả P và C rỗng ưu tiên reason no_positive; trong evaluator C rỗng đã whole-user skip. Cohort members chỉ có khi bật cohort, count>=1 và khớp dữ liệu train/summary.

### A2. src/contracts/interfaces.py — chỉ thêm ở cuối

```python
from abc import ABC, abstractmethod
from typing import Protocol, Sequence

from .extensions import (
    BenchmarkRunInfo, BenchmarkRunView, ScoreMetricObservation,
)


class BaseScoreMetric(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def compute(
        self,
        ground_truth: frozenset[int],
        candidate_ids: Sequence[int],
        scores: Sequence[float],
    ) -> ScoreMetricObservation: ...


class BenchmarkReportReader(Protocol):
    def list_runs(self) -> Sequence[BenchmarkRunInfo]: ...

    def load_run(self, run_id: str) -> BenchmarkRunView: ...
```

Thêm các tên mới vào `__all__` của module; `src/contracts/__init__.py` re-export rõ ràng DTO mới và hai interface. Không bỏ tên cũ khỏi `__all__`. extensions chỉ import dto, không import interfaces để tránh vòng dependency.

### A3. src/evaluation/protocol.py — bổ sung protocol tùy chọn

```python
class ScoringRankingProviderProtocol(RankingProviderProtocol, Protocol):
    def score_items(
        self,
        user_id: int,
        item_ids: Sequence[int],
    ) -> Iterable[float]: ...
```

Thêm field `get_positive_train_count` có default None ở cuối `RankingEvaluationData` như mục 7. Giữ signature của `RankingProviderProtocol.rank_items` cũ.

### A4. Public names phía Evaluation

```python
# src/evaluation/metrics.py
class PrecisionAtK(RankingMetric):
    # __init__/compute theo RankingMetric hiện có.
    # name = f'Precision@{self.k}', hits / self.k.
    ...

# src/evaluation/score_metrics.py
class AUC(BaseScoreMetric):
    # name = 'AUC'; compute signature như BaseScoreMetric.
    ...

# src/evaluation/reporting.py
def save_evaluation_reports(
    reports: Iterable[EvaluationReport],
    output_dir: str | Path,
    run_config: Mapping[str, object],
) -> dict[str, Path]: ...
```

Hai method `evaluate_report` và `evaluate_rankings_report` dùng đúng signatures ở mục 9. Registry metric nằm trong runner/Evaluation, chỉ nhận tên đã đăng ký; AUC không giả kế thừa BaseMetric với K=1 hoặc K=max_k.

### A5. DTO bổ sung vào src/contracts/extensions.py cho phạm vi ngày 03/12

Các khai báo dưới nối tiếp A1, dùng cùng JSONValue/ArtifactRef/ModelSpec; không tạo bản sao DTO cũ.

```python
from .dto import ItemFeatures, RecommendationResult, ReviewRecord


@dataclass(frozen=True)
class ReviewQualityConfig:
    min_text_chars: int | None
    spam_rule_id: str | None
    spam_rule_revision: str | None
    spam_parameters: Mapping[str, JSONValue]
    min_playtime_minutes: float | None
    missing_playtime_policy: Literal['error', 'keep', 'drop']


@dataclass(frozen=True)
class ReviewEvidence:
    user_id: int
    item_id: int
    source_event_id: str
    source_artifact_sha256: str
    review_timestamp_ms: int
    playtime_minutes: float | None
    playtime_source_field: str | None
    playtime_source_unit: str | None
    playtime_basis: Literal['at_review', 'snapshot', 'unknown']
    playtime_available_at_ms: int


@dataclass(frozen=True)
class ReviewQualityReport:
    input_review_count: int
    selected_review_count: int
    rejected_review_count: int
    reason_counts: Mapping[str, int]
    missing_playtime_count: int
    items_with_selected_reviews: int
    items_without_selected_reviews: int


@dataclass(frozen=True)
class ReviewDecision:
    user_id: int
    item_id: int
    timestamp: int
    source_text_sha256: str
    kept: bool
    rejection_reasons: tuple[str, ...]
    missing_playtime: bool


@dataclass(frozen=True)
class ReviewSelection:
    records: tuple[ReviewRecord, ...]
    mapping_fingerprint: str
    train_fingerprint: str
    source_review_fingerprint: str
    quality_config: ReviewQualityConfig
    quality_config_fingerprint: str
    evidence_fingerprint: str
    selection_fingerprint: str
    report: ReviewQualityReport
    decisions: tuple[ReviewDecision, ...]
    evidence: tuple[ReviewEvidence, ...] = ()
    source_bundle_fingerprint: str | None = None
    availability_validation: Mapping[str, JSONValue] = field(default_factory=dict)


@dataclass(frozen=True)
class ReviewCapSpec:
    max_reviews_per_item: int | None
    selection_policy: Literal[
        'canonical_pair_order_v1', 'seeded_hash_v1'
    ] = 'canonical_pair_order_v1'
    random_seed: int = 42


@dataclass(frozen=True)
class FeatureBuildSpec:
    quality: ReviewQualityConfig
    cap: ReviewCapSpec
    encoder_name: str
    encoder_revision: str
    encoder_options: Mapping[str, JSONValue]
    aggregation: str = 'mean_normalized_reviews_then_l2/1'


@dataclass(frozen=True)
class ItemFeatureManifest:
    feature_artifact_id: str
    mapping_fingerprint: str
    train_fingerprint: str
    source_review_fingerprint: str
    quality_selection_fingerprint: str
    training_review_fingerprint: str
    build_spec: FeatureBuildSpec
    num_items: int
    dimension: int
    matrix_dtype: str
    matrix_sha256: str
    quality_selection_ref: ArtifactRef
    feature_matrix_ref: ArtifactRef
    selected_reviews_ref: ArtifactRef
    schema_version: str = 'item_features/2.1'


@dataclass(frozen=True)
class ItemFeatureBundle:
    features: ItemFeatures
    manifest: ItemFeatureManifest
    selected_reviews: tuple[ReviewRecord, ...]


@dataclass(frozen=True)
class BenchmarkVariantSpec:
    variant_id: str
    model: ModelSpec
    feature_build: FeatureBuildSpec | None = None
    feature_artifact_path: str | None = None


@dataclass(frozen=True)
class ServingModelSpec:
    key: str
    model: ModelSpec
    allow_cold_start_fallback: bool


@dataclass(frozen=True)
class ServiceFailure:
    phase: Literal['load', 'recommend']
    code: str
    message: str


@dataclass(frozen=True)
class ServingModelInfo:
    key: str
    model_id: str
    display_name: str
    status: Literal['ready', 'error']
    supports_catalog_filters: bool
    provenance: Mapping[str, JSONValue]
    load_seconds: float | None
    error: ServiceFailure | None = None


@dataclass(frozen=True)
class ModelRecommendationOutcome:
    model: ServingModelInfo
    status: Literal['ok', 'error']
    recommendations: tuple[RecommendationResult, ...]
    fallback_used: bool | None
    elapsed_seconds: float | None
    error: ServiceFailure | None = None


@dataclass(frozen=True)
class RecommendationComparison:
    request_id: str
    outcomes: tuple[ModelRecommendationOutcome, ...]
    comparison_scope: Literal['matched', 'independent', 'unknown']
    comparison_note: str
    execution_mode: Literal['sequential', 'parallel']
    total_elapsed_seconds: float


@dataclass(frozen=True)
class ComparisonServiceConfig:
    models: tuple[ServingModelSpec, ...]
    execution_mode: Literal['sequential', 'parallel'] = 'sequential'
```

Validation bổ sung:

- ReviewQualityConfig không có spam rule thì revision phải None và parameters rỗng. Có rule thì cả ID/revision không rỗng; rule registry validate các tham số. Playtime threshold None không kích hoạt quyết định missing-playtime, nhưng report vẫn có thể thống kê evidence thiếu.
- Evidence key unique theo retained train pair; source_event_id/artifact hash hợp lệ, review_timestamp_ms khớp source Interaction/ReviewRecord, unit/basis được kiểm chứng. Playtime available_at_ms=0 nghĩa unknown; không thay bằng current time. Evidence sai event/timestamp/hash/unit/type là lỗi dữ liệu, không phải missing cho phép keep.
- Selection records là source records duy nhất, đúng train mapping/content/source review hash. Decisions phủ đúng một lần toàn bộ source review input; các kept decision khớp chính records được giữ, report counts/reasons/missingness tính lại từ decisions. Timestamps/hash text phải khớp source; mọi integer count không bool, không âm.
- Selection giữ evidence nguyên bản đã validate để save/load có thể tính lại evidence_fingerprint. source_bundle_fingerprint nullable như identity_profile; availability_validation phải ghi availability_verified, scope/cutoff identity khi có verify; strict temporal không chấp nhận false/unknown.
- Feature selection fingerprints dùng canonical JSON UTF-8 đã định nghĩa: records sắp theo (item_id,user_id), giữ nguyên text; training_review_fingerprint hash post-cap records; evidence_fingerprint hash normalized evidence và source identity. Không hash chỉ counts hay địa chỉ object Python.
- ItemFeatureManifest phải khớp ItemFeatures mapping/train/ordered rows/source text ABI; verify matrix bytes, dimension, normalization và build_spec. feature_matrix_ref/selected_reviews_ref resolve và bị giới hạn trong feature artifact directory; riêng quality_selection_ref resolve và bị giới hạn trong trusted artifact_store_root như mục 6.6, để dùng chung selection giữa variants. Không ref nào được path traversal/symlink escape khỏi root tương ứng. Manifest không tự chứa checksum của chính mình. Build spec quality phải khớp ReviewSelection.quality_config; selected_reviews phải khớp quality selection và post-cap hash/count.
- ModelSpec giữ nguyên các field ở A1; feature_build thuộc BenchmarkVariantSpec, **không có thuộc tính ModelSpec.feature ngầm định**. Artifact checkpoint phải chứa explicit feature dependency reference như mục 6.6. variant_id và display_name đều unique trong benchmark run.
- ServingModelSpec.key unique; serving mode phải pretrained, artifact_path bắt buộc; fallback flag boolean tường minh. Outer config/key/execution structure không hợp lệ thì ConfigurationError toàn facade. Model-specific validation, mode/artifact/dependency/config lỗi nhưng đã nhận diện được slot key thì slot load error; không tự train. Parser giữ error boundary theo entry để một config riêng của A không chặn B/C.
- Ready slot có error=None; error slot có ServiceFailure phase load. Outcome error có empty recommendations/error; runtime failure của ready slot có phase recommend. Outcome ok không có error; nonempty recommendations phải có ranks/unique raw IDs/finite scores đúng như contract recommendation hiện tại.
- Outcome fallback metadata phải khớp item flags/model names khi có kết quả. Không suy ra fallback false từ list rỗng. Timings finite>=0 hoặc None theo phase không chạy.
- `matched` phải verify comparison context; provenance chứa namespace, actual mapping/train/data identities, actual history/filter context và feature/graph provenance riêng. Cap/filter feature khác nhau không được tự dùng làm lý do đổi evaluation context; interaction filters khác nhau thì phải phân biệt.

### A6. Interface multi-model bổ sung vào src/contracts/interfaces.py

```python
from typing import Any, Mapping, Protocol, Sequence
from .dto import RecommendationResult
from .extensions import (
    JSONValue, RecommendationComparison, ServingModelInfo,
)


class ServingRecommendationProvider(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def is_ready(self) -> bool: ...

    @property
    def supports_catalog_filters(self) -> bool: ...

    @property
    def provenance(self) -> Mapping[str, JSONValue]: ...

    def recommend_games(
        self,
        raw_user_id: str,
        top_k: int = 10,
        exclude_played: bool = True,
        genre_filter: Any = None,
        max_price: float | None = None,
        *,
        extra_seen: Sequence[str] = (),
    ) -> Sequence[RecommendationResult]: ...


class MultiModelRecommendationService(Protocol):
    @property
    def is_ready(self) -> bool: ...

    def list_models(self) -> tuple[ServingModelInfo, ...]: ...

    def recommend_models(
        self,
        raw_user_id: str,
        *,
        model_keys: Sequence[str] | None = None,
        top_k: int = 10,
        exclude_played: bool = True,
        genre_filter: Any = None,
        max_price: float | None = None,
        extra_seen: Sequence[str] = (),
    ) -> RecommendationComparison: ...
```

Thêm toàn bộ tên DTO/interface mới vào exports. Protocol UI mới đặt cạnh UIRecommendationService cũ; không ép caller cũ phải đổi từ list RecommendationResult sang RecommendationComparison. Facade gọi các adapter được đăng ký, không ép `PretrainedRecommender.recommend_games` trở thành scoring provider benchmark.

### A7. Các field còn cần người phụ trách điền trước thực nghiệm

| Người | Giá trị chưa có trong ảnh, không được tự ghi thành “đã chốt” |
|---|---|
| Data | min_text_chars; spam rule/revision/parameters; min_playtime_minutes; source unit/basis/missing policy |
| Model — TextBPR | Cap values sẽ thử; selection policy/seed; encoder revision/options; feature artifact paths |
| Model — LightGCN | Dimensions/layers/epochs/batch/lr/reg/seed/patience/device; budget; initialization/precision; artifact format/checksums |
| Service | Model keys/artifact paths; fallback flag mỗi slot; sequential hay implementation parallel đã test |
| Evaluation | Validation metric mục tiêu/budget; variant IDs; số user smoke/full; optional Cornac BPR/cohorts |

Các giá trị cấu hình cần người sở hữu quyết định không làm đổi các ranh giới đã xác định: review filtering là text-only, LightGCN graph train-only, scoring candidates đầy đủ, per-model UI error isolation và benchmark matched protocol.

## Phụ lục B. Nguồn đối chiếu

Các quy tắc “phải” trong tài liệu là quyết định thiết kế đề xuất của nhóm, không phải mọi quy tắc đều do Cornac áp đặt.

- [Main baseline](https://github.com/quangminh23082007-hash/project_oop_25tnt1_messi_group/tree/3c7438b64322a4f4b68348a4dcaf71b7bf2a2903).
- [Shared DTO hiện tại](https://github.com/quangminh23082007-hash/project_oop_25tnt1_messi_group/blob/3c7438b64322a4f4b68348a4dcaf71b7bf2a2903/src/contracts/dto.py).
- [Shared interfaces hiện tại](https://github.com/quangminh23082007-hash/project_oop_25tnt1_messi_group/blob/3c7438b64322a4f4b68348a4dcaf71b7bf2a2903/src/contracts/interfaces.py).
- [Evaluator hiện tại](https://github.com/quangminh23082007-hash/project_oop_25tnt1_messi_group/blob/3c7438b64322a4f4b68348a4dcaf71b7bf2a2903/src/evaluation/evaluator.py).
- [Serializer hiện tại](https://github.com/quangminh23082007-hash/project_oop_25tnt1_messi_group/blob/3c7438b64322a4f4b68348a4dcaf71b7bf2a2903/src/evaluation/result.py).
- [Legacy prepared và SavedModelRanker](https://github.com/quangminh23082007-hash/project_oop_25tnt1_messi_group/blob/3c7438b64322a4f4b68348a4dcaf71b7bf2a2903/benchmarks/legacy_adapter.py).
- [Data pipeline hiện tại](https://github.com/quangminh23082007-hash/project_oop_25tnt1_messi_group/blob/3c7438b64322a4f4b68348a4dcaf71b7bf2a2903/src/data/pipeline.py).
- [Data loader hiện tại](https://github.com/quangminh23082007-hash/project_oop_25tnt1_messi_group/blob/3c7438b64322a4f4b68348a4dcaf71b7bf2a2903/src/data/loader.py).
- [Cornac 3.0.1 ranking metrics — nguồn chính thức](https://cornac.readthedocs.io/en/v3.0.1/_modules/cornac/metrics/ranking.html).
- [Cornac 3.0.1 models — nguồn chính thức](https://cornac.readthedocs.io/en/v3.0.1/api_ref/models.html).
- [LightGCN — bài báo của tác giả](https://arxiv.org/abs/2002.02126v4).
- [LightGCN — repository tác giả, có dẫn bản PyTorch](https://github.com/kuandeng/LightGCN).
- [Triển khai PyTorch được repository tác giả dẫn](https://github.com/gusye1234/LightGCN-PyTorch/blob/master/code/model.py).
- Bốn ảnh trao đổi do người dùng cung cấp ngày 03/12/2026 xác nhận phạm vi Data/Model/Service. Những ngưỡng và hyperparameters chưa hiện trong ảnh được giữ ở trạng thái cần điền, không coi là dữ kiện đã xác minh.
