# Steam Game Recommender

Đồ án xây dựng hệ thống đề xuất game với các tầng Data, Model, Service và Evaluation. Mọi tầng dùng chung DTO, giao diện và ngoại lệ trong `src/contracts/`.

Fresh full retraining: [processed-gamedata, minimum three positive TRAIN interactions, all models and two-GPU workflow](docs/MODEL_HANDOFF_FULL_RETRAIN.md). This creates new preparation files and CPU exports without requiring old model bundles.

Local model extension: [review improvements and BPR/content hybrid](docs/REVIEW_HYBRID.md). The existing dataset and BPR weights are reused; new quality metrics require running the supplied Kaggle notebook on the original prepared artifacts.

Local model extension: [LightGCN training and CPU serving](docs/LIGHTGCN.md) reuses the saved dataset split and trains a separate graph model without Qwen or review-text recovery.

## Mã nguồn và tài liệu

| Phần | Vị trí |
| --- | --- |
| Data | [`src/data/`](src/data/) |
| Model | [`src/models/`](src/models/), [hướng dẫn bàn giao](docs/MODEL_HANDOFF.md) |
| Service | [`src/service/`](src/service/), [So sánh model và đọc báo cáo Phase 2](docs/SERVICE_COMPARISON.md) |
| Evaluation | [`src/evaluation/`](src/evaluation/), [`benchmarks/`](benchmarks/), [giao thức benchmark](docs/evaluation.md) |
| Hợp đồng | [`src/contracts/`](src/contracts/), [Contracts Extension v2.1](docs/CONTRACTS_EXTENSION.md), [Contracts v1.1 cho model đã train](docs/Contracts_v1_1_Pretrained_2026-11-06.html) |

## Môi trường

Chạy các lệnh từ thư mục gốc của repo. Trên Windows, dùng CPython 3.10 trở lên.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-evaluation.txt
```

Trên Linux hoặc macOS, dùng trình thông dịch `.venv/bin/python` tương ứng. Để chạy Data với Parquet, cài thêm nhóm phụ thuộc `data` của [`pyproject.toml`](pyproject.toml). Cấu hình đóng gói bao gồm toàn bộ các tầng trong `src`. Các lệnh benchmark bên dưới chạy từ mã nguồn trong repo.

## Dữ liệu (Kaggle)

Do dung lượng lớn, bộ dữ liệu không được lưu trực tiếp trong repo mà được cung cấp qua Kaggle:

- **Dataset gốc (`data/raw/`)**: [synnix/gamedataset](https://www.kaggle.com/datasets/synnix/gamedataset)
- **Dataset sau khi xử lý (`data/processed/`)**: [synnix/processed-gamedata](https://www.kaggle.com/datasets/synnix/processed-gamedata)

Sau khi tải về và đặt vào thư mục tương ứng, có thể chạy tầng Data bằng lệnh:

```powershell
.\.venv\Scripts\python.exe -m src.data.data_layer --data-dir ./data/processed
```

Hoặc tái tạo lại dữ liệu đã xử lý từ nguồn gốc:

```powershell
.\.venv\Scripts\python.exe -m src.data.data_layer --raw-dir ./data/raw --output-dir ./data/processed --rebuild
```

## Chạy giao diện

Cài nhóm phụ thuộc UI rồi khởi động Streamlit:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[ui]"
.\.venv\Scripts\python.exe -m streamlit run src/ui/app.py
```

Trong thanh bên, chọn **Demo**, **BPR**, **TextBPR**, **LightGCN**, **Hybrid BPR** hoặc **Best theo validation**. Hybrid/Best dùng bộ retrain riêng tại `artifacts/full_retrain_v1/models/`; ba checkpoint cũ trong `artifacts/models/` tiếp tục phục vụ tab **So sánh model**. Xem [cài artifact và nghiệm thu bản tích hợp PR #22](docs/PR22_INTEGRATION.md). Tab **So sánh model** hiển thị kết quả và lỗi riêng từng model. Tab **Đối chuẩn** đọc báo cáo cũ và báo cáo `evaluation_report/2.0` có manifest hợp lệ. Xem [cấu hình fallback, timeout và nguồn báo cáo](docs/SERVICE_COMPARISON.md).
Chế độ BPR/TextBPR chỉ xuất hiện sau khi giao diện mở nhưng cần bundle tương ứng tại
`artifacts/models/bpr/cpu` hoặc `artifacts/models/text_bpr/cpu`. Khi thiếu bundle,
giao diện sẽ báo chính xác file cần cài. Có thể đặt chế độ mặc định trước khi chạy:

```powershell
$env:RECSYS_MODE="bpr"
```

## Dùng BPR và TextBPR đã train

Hai bundle CPU được phát hành riêng với mã nguồn. Tải [BPR và TextBPR từ release `pretrained-legacy-v1`](https://github.com/quangminh23082007-hash/project_oop_25tnt1_messi_group/releases/tag/pretrained-legacy-v1) bằng tài khoản có quyền đọc repo. Script cài đặt kiểm tra checksum của gói tải về và trọng số. Xem [hướng dẫn đầy đủ](docs/PRETRAINED_MODELS.md) và [metadata lần train gốc](docs/TRAINED_RUN_REFERENCE.json).

```powershell
.\.venv\Scripts\python.exe -B scripts/install_model.py --archive "$env:USERPROFILE\Downloads\bpr-cpu-legacy-v1.zip" --model bpr
.\.venv\Scripts\python.exe -B scripts/install_model.py --archive "$env:USERPROFILE\Downloads\text-bpr-cpu-legacy-v1.zip" --model text-bpr
.\.venv\Scripts\python.exe -B scripts/recommend.py --model bpr --user "!" --k 10
```

`!` là một ID nguồn trong benchmark Kaggle, không được xác minh là tài khoản Steam. Các bundle giữ nguyên mapping và lịch sử của thí nghiệm; phép chia ngẫu nhiên dùng cho benchmark khám phá, không mô phỏng dự đoán tương lai. Người dùng chưa có hồ sơ nhận đề xuất theo độ phổ biến mặc định. Dùng `--no-fallback` khi cần kiểm tra hành vi báo lỗi. Khi tích hợp ứng dụng, nạp `PretrainedRecommender` một lần lúc khởi động và chuyển lịch sử của ứng dụng qua `extra_seen`. Dùng ID ứng dụng riêng và giữ ánh xạ của bundle cho người dùng nguồn.

Các checkpoint được train từ benchmark Kaggle đã chuẩn bị, không phải dữ liệu tài khoản Steam live. Báo cáo nguồn đánh dấu user identity chưa xác minh và phép chia interaction ngẫu nhiên; vì vậy kết quả không đại diện cho dự đoán theo thời gian. Metadata TextBPR hiện ghi nhận feature text được tạo, trong khi report prepared hiện có ghi không có review text; cần đối chiếu provenance feature trước khi khẳng định nguồn review cụ thể.

## Chạy benchmark

Benchmark nạp BPR và TextBPR đã train, fit `cornac.models.MostPop` trên các cặp tích cực của tập train gốc và chấm cả ba mô hình trên cùng người dùng, lịch sử và tập ứng viên. Các độ đo là Recall@5, Recall@10, NDCG@5 và NDCG@10.

Cài hai bundle BPR và TextBPR theo mục **Dùng BPR và TextBPR đã train** ở trên.

Tải [`prepared_original.zip`](https://github.com/quangminh23082007-hash/project_oop_25tnt1_messi_group/releases/download/pretrained-legacy-v1/prepared_original.zip) từ GitHub Release bằng tài khoản có quyền đọc repo. Lưu ZIP vào `Downloads`, rồi chạy lệnh sau từ thư mục gốc của repo:

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\prepared_original.zip" -DestinationPath .\artifacts
```

ZIP đã chứa thư mục `prepared_original`. Sau khi giải nén, kiểm tra `dataset.npz`, `mappings.json`, `report.json` và `catalog.json` nằm trực tiếp trong `artifacts/prepared_original/`.

Benchmark kiểm tra dấu vân tay dữ liệu và thứ tự ID để bảo đảm bộ dữ liệu khớp với hai checkpoint. Với cấu trúc trên, có thể dùng trực tiếp `configs/benchmark.json`.
Chạy thử 100 người dùng của tập test.

```powershell
.\.venv\Scripts\python.exe -B -m benchmarks.run_pretrained --mode benchmark --config configs/benchmark.json --split test --max-users 100
```

Để chấm toàn bộ nhóm người dùng đủ điều kiện trong tập test, đổi `--max-users 100` thành `--max-users 0`. Terminal hiện phần trăm và thời gian theo từng mô hình. Báo cáo trong `results/benchmark/` gồm `summary.csv`, `per_user.csv`, `skipped_users.csv` và `run_config.json`. Chi tiết cách đọc kết quả nằm trong [tài liệu Evaluation](docs/evaluation.md).

## Kiểm tra Model và Evaluation

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_team_models.py -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_numerical_core.py -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/evaluation -v
```

Kết quả benchmark đầy đủ được lưu riêng cùng cấu hình lần chạy để dùng cho báo cáo. Mã nguồn trên GitHub tham chiếu tới dữ liệu gốc và release model khi tái lập thực nghiệm.

## Filtered retraining and BPR/TextBPR handoff

The current full retrain recipe imports `synnix/processed-gamedata` with its supplied split labels, uses `min_user=3`, `min_item=2` and `coverage_policy=positive_core`, preserves the relative order of retained IDs in a new mapping, and exports separate verified CPU bundles and matching evaluation data. See [the current upload and handoff instructions](docs/MODEL_HANDOFF_FULL_RETRAIN.md). Old weights remain a separate experiment.

The threshold counts positive TRAIN interactions and reduces memory demand; it is not a guarantee against GPU out-of-memory errors or exact reproduction of legacy metrics. Check full-data capacity with one epoch per model before a long run. Existing legacy release weights and their matching prepared dataset remain unchanged.
