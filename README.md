# Steam Game Recommender

Đồ án xây dựng hệ thống đề xuất game với các tầng Data, Model, Service và Evaluation. Mọi tầng dùng chung DTO, giao diện và ngoại lệ trong `src/contracts/`.

## Mã nguồn và tài liệu

| Phần | Vị trí |
| --- | --- |
| Data | [`src/data/`](src/data/) |
| Model | [`src/models/`](src/models/), [hướng dẫn bàn giao](docs/MODEL_HANDOFF.md) |
| Service | [`src/service/`](src/service/) |
| Evaluation | [`src/evaluation/`](src/evaluation/), [`benchmarks/`](benchmarks/), [giao thức benchmark](docs/evaluation.md) |
| Hợp đồng | [`src/contracts/`](src/contracts/), [Contracts v1.1 cho model đã train](docs/Contracts_v1_1_Pretrained_2026-11-06.html) |

## Evaluation và benchmark

Phần Evaluation của dự án đánh giá hệ thống đề xuất game trên dữ liệu và artifact đã được xác minh. Luồng mở rộng hỗ trợ **Recall@K, NDCG@K, Precision@K, AUC**, phân tích cohort theo mức hoạt động train và bộ báo cáo có checksum/provenance.

Baseline đi kèm nạp **BPR/TextBPR pretrained** của nhóm, fit **CornacMostPop** trên positive train gốc, rồi chấm các model trên cùng users, ground truth, history và catalog.

Đọc hướng dẫn đầy đủ tại **[docs/evaluation.md](docs/evaluation.md)**. UI/Service có vòng chạy riêng; các mục dưới đây hướng dẫn CLI Evaluation và các tác vụ inference liên quan.

## 1. Các đường chạy

| Tác vụ | Entry point | Đầu ra |
| --- | --- | --- |
| Benchmark mở rộng | `benchmarks.run_extended` | Ranking metrics, AUC, cohort và 8 file báo cáo |
| Benchmark legacy | `benchmarks.run_pretrained --mode benchmark` | Luồng cũ với 4 file báo cáo ranking |
| Kiểm tra inference pretrained | `benchmarks.run_pretrained --mode recommend` | Đề xuất mẫu, inference checks và reference validation cũ |
| Xuất top-K toàn bộ mapping | `benchmarks.export_all_users` | Các phần dữ liệu đề xuất .csv.gz |
| Kiểm thử tự động | `unittest discover` | Kiểm tra công thức, hợp đồng và luồng chạy trên fixture nhỏ |

Xuất top-10 không tự tạo Recall/NDCG/AUC. Benchmark cần ground truth của split đang chấm; không cần xuất trước top-K cho mọi user.

## 2. Môi trường

Chạy các lệnh tại **gốc repo**, nơi có thư mục benchmarks và file requirements-evaluation.txt. Đường chạy của dự án được kiểm tra với CPython 3.10.

Nếu chưa có môi trường:

~~~powershell
py -3.10 -m venv .venv
~~~

Cài dependency và kiểm tra:

~~~powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements-evaluation.txt
.\.venv\Scripts\python.exe -m pip check
~~~

Nếu máy không có launcher py, dùng đường dẫn executable CPython 3.10 đã cài để tạo venv. Gọi Python trực tiếp như trên không cần activate PowerShell.

Trên Linux hoặc macOS, thay executable bằng `.venv/bin/python`. Khi dùng Data với Parquet, cài thêm nhóm phụ thuộc `data`:

~~~powershell
.\.venv\Scripts\python.exe -m pip install -e ".[data]"
~~~

Nhóm phụ thuộc và cấu hình đóng gói nằm trong [pyproject.toml](pyproject.toml). Cấu hình đóng gói hiện bao gồm Model và contracts; các lệnh Data/Evaluation bên dưới chạy từ mã nguồn tại gốc repo.

Dependency Evaluation được ghim:

~~~text
numpy==2.2.6
scipy==1.15.3
cornac==3.0.1
~~~

Cần đủ source Model và bộ contracts thống nhất, gồm các public loader và phần `src/models/_array/` dùng cho legacy artifact. Chỉ chép một file pretrained.py hoặc adapter sẽ không đủ.

Legacy compact inference dùng CPU/NumPy và không tải/chạy lại encoder. Native training, LightGCN và feature build có thể cần dependency riêng do người phụ trách Model công bố.

## 3. Chuẩn bị dữ liệu và checkpoint

Git clone hoặc ZIP Source code không tự chứa mọi dữ liệu và weights lớn. Benchmark legacy cần **cả checkpoint và prepared data của đúng lần train đó**.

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

Prepared data giữ train positives, train history, validation positives, history train+validation và test positives. Mapping phải giữ đúng thứ tự raw user/item IDs tương ứng với checkpoint.

Prepared data mới, cùng seed/tỷ lệ chia hoặc cùng dimensions chưa chứng minh tương thích với weights cũ. Loader kiểm tra fingerprint, mapping, history và checksum; không sửa identity để ép hai nguồn khớp nhau.

### Cài model từ archive đã tải

Tải hai bundle CPU từ [release pretrained-legacy-v1](https://github.com/quangminh23082007-hash/project_oop_25tnt1_messi_group/releases/tag/pretrained-legacy-v1) bằng tài khoản có quyền đọc repo. Tên asset và checksum được ghi trong **[configs/pretrained_models.json](configs/pretrained_models.json)**. Xem thêm [hướng dẫn model pretrained](docs/PRETRAINED_MODELS.md) và [metadata lần train gốc](docs/TRAINED_RUN_REFERENCE.json).

~~~powershell
.\.venv\Scripts\python.exe -B scripts/install_model.py --archive "$env:USERPROFILE\Downloads\bpr-cpu-legacy-v1.zip" --model bpr
.\.venv\Scripts\python.exe -B scripts/install_model.py --archive "$env:USERPROFILE\Downloads\text-bpr-cpu-legacy-v1.zip" --model text-bpr
~~~

Installer nhận model ZIP trực tiếp. Nếu dùng archive khác với manifest, cần checksum tin cậy qua --sha256. Thư mục đích phải đáp ứng các kiểm tra của installer; không chép đè metadata/weights từ hai lần train khác nhau.

Có thể dùng chế độ download nếu đã cài GitHub CLI, đăng nhập và có quyền tải release được khai báo trong manifest:

~~~powershell
.\.venv\Scripts\python.exe -B scripts/install_model.py --download --model bpr
.\.venv\Scripts\python.exe -B scripts/install_model.py --download --model text-bpr
~~~

Prepared ZIP được cung cấp theo kênh artifact của nhóm cần giải nén thành đúng bốn file tại artifacts/prepared_original. Tránh lồng thêm một thư mục cùng tên. Installer model ở trên không tự cài prepared data.

### Đề xuất bằng Model CLI và tích hợp ứng dụng

Sau khi cài bundle, có thể chạy inference trực tiếp qua Model CLI:

~~~powershell
.\.venv\Scripts\python.exe -B scripts/recommend.py --model bpr --user "!" --k 10
~~~

`!` là một raw user ID trong dữ liệu huấn luyện. Model CLI dùng đề xuất theo độ phổ biến mặc định khi người dùng chưa có hồ sơ; thêm `--no-fallback` để kiểm tra hành vi báo lỗi. Khi tích hợp ứng dụng, nạp `PretrainedRecommender` một lần lúc khởi động, truyền lịch sử bổ sung qua `extra_seen`, dùng ID ứng dụng riêng và giữ nguyên mapping của bundle cho người dùng nguồn.

Hành vi fallback của inference không thay đổi cohort benchmark warm-start; benchmark bên dưới giữ cùng users và protocol cho mọi model.

## 4. Chạy benchmark mở rộng

Cấu hình mặc định: **[configs/benchmark_extended.json](configs/benchmark_extended.json)**.

Nó dùng schema benchmark_config/2.0:

- Nguồn legacy_prepared tại artifacts/prepared_original.
- BPR và TextBPR ở mode pretrained, giữ parameters rỗng để dùng cấu hình đã lưu.
- CornacMostPop ở mode train trên positive train gốc.
- K = 5 và 10; Recall, NDCG, Precision và AUC.
- Split test, history train_validation, cohort boundaries [5,20].

### Bước 1 — Chạy kiểm thử

~~~powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/evaluation -p "test_*.py" -v
~~~

### Bước 2 — Kiểm tra đầu vào thật

~~~powershell
.\.venv\Scripts\python.exe -B -m benchmarks.run_extended --config configs/benchmark_extended.json --check-only
~~~

Check-only đọc/xác minh source, artifact và capabilities của mọi variant. Với legacy checkpoint, bước này nạp tạm từng model bằng public loader để kiểm tra cả dimensions, array bắt buộc, giá trị finite và history train, rồi giải phóng. Nó không fit, chấm điểm hoặc xuất báo cáo, nhưng vẫn có chi phí đọc/hash/nạp weights.

### Bước 3 — Smoke trên validation

~~~powershell
.\.venv\Scripts\python.exe -B -m benchmarks.run_extended --config configs/benchmark_extended.json --split validation --max-users 2000 --output-root results/benchmark_extended_smoke
~~~

Override split chuyển history hiệu lực về train_only cho validation. Dùng validation để kiểm tra/lựa chọn cấu hình trước khi chốt thí nghiệm test.

### Bước 4 — Chấm toàn bộ danh sách test được nguồn chọn

~~~powershell
.\.venv\Scripts\python.exe -B -m benchmarks.run_extended --config configs/benchmark_extended.json --split test --max-users 0
~~~

`max_users=0` nghĩa là không giới hạn danh sách positive-target users thuộc mapping do nguồn chọn. Sau bước này, Evaluator vẫn có thể skip user không đủ điều kiện. Vì vậy không đồng nhất số user được chấm với tổng số user trong mapping.

Giá trị dương lấy mẫu một lần bằng user_selection_seed và dùng cùng danh sách cho mọi model. Nó không lấy mẫu lại train hoặc negative candidates.

Runner mới nhận --config, --split, --max-users, --output-root, --producer-revision và --check-only. Không dùng --mode, --user hoặc --output-dir với run_extended.

Mọi đường dẫn tương đối của runner lấy từ gốc repo, không lấy từ thư mục chứa config.

### Revision và nguồn mã

Trong Git checkout, runner tự ghi HEAD và working-tree status. Nếu truyền --producer-revision thì phải khớp HEAD. Khi chạy source ZIP thiếu Git metadata, cần truyền full commit gốc gồm 40 hoặc 64 ký tự hex thường.

Ví dụ cú pháp, phải thay placeholder bằng revision thật của source:

~~~powershell
.\.venv\Scripts\python.exe -B -m benchmarks.run_extended --config configs/benchmark_extended.json --producer-revision "THAY_BANG_FULL_COMMIT_SHA"
~~~

Giữ source và artifact ổn định trong lúc chạy. Runner kiểm tra lại checksum nguồn và các file triển khai trước khi xuất bộ kết quả.

## 5. Protocol và ý nghĩa kết quả

- **Validation:** positive validation làm ground truth; loại mọi observation train khỏi candidates.
- **Test:** positive test làm ground truth; loại mọi observation train và validation.
- **Candidates:** toàn bộ catalog train trừ lịch sử đã biết, không negative sampling.
- **Warm-start:** có ít nhất một positive train; không dùng fallback để mở rộng cohort riêng cho một model.
- **Ranking:** score giảm dần; tie theo internal item index tăng dần.

| Metric | Ý nghĩa |
| --- | --- |
| Recall@K | Số positive trong top-K chia tổng positive ground truth |
| Precision@K | Số positive trong top-K chia K được yêu cầu, kể cả khi trả ít hơn K item |
| NDCG@K | Đánh giá vị trí positive, dùng log2 discount và ideal ranking của ground truth |
| AUC | So sánh score của mọi cặp positive–candidate negative; hòa điểm tính 0.5 |

AUC không phụ thuộc K và không được tính từ riêng danh sách top-10. Candidate negatives là phần bù của held-out positives trong catalog sau lọc history, gồm cả item chưa quan sát.

Ranking metrics dùng macro mean theo user được chấm. AUC dùng macro mean trên user có AUC xác định; không lấy tổng số cặp làm trọng số user.

Undefined AUC có value null/trống cùng lý do; AUC bằng 0 vẫn là giá trị hợp lệ. User không có negative vẫn có thể được chấm ranking và giữ trong cohort.

Cohort [5,20] chia user thành 1–4, 5–19 và từ 20 **item positive train phân biệt**. Quality/cap không được đổi count này bằng cách xóa interaction hoặc dùng số review còn giữ.

Xem công thức, chính sách skip, timing và điều kiện so sánh tại **[docs/evaluation.md](docs/evaluation.md)**.

## 6. Bộ báo cáo mở rộng

Mỗi run tạo thư mục mới dưới output_root:

| File | Nội dung |
| --- | --- |
| summary.csv | Ranking metrics, số user và thời gian theo model |
| per_user.csv | Ranking/ground truth/candidate count và metric từng user |
| skipped_users.csv | User bị skip và lý do |
| run_config.json | Requested/effective config, model/variant, source, revision, checksums và coverage |
| score_summary.csv | AUC/score metrics aggregate với defined/undefined coverage |
| score_per_user.csv | Score metric từng user, status/reason và positive/negative counts |
| cohorts.csv | Metric/coverage theo nhóm positive train |
| result_manifest.json | Status completed và checksum/kích thước của 7 payload còn lại |

**AUC nằm trong score_summary.csv**, không nằm trong summary.csv. Các sidecar vẫn có header khi chức năng tương ứng tắt.

run_config.models dùng display_name làm khóa, giống model_name trong CSV. Khi tra bằng variant_id, lấy display_name qua run_config.variant_models[variant_id], rồi đọc entry tương ứng trong models; entry giữ variant_id, variant_spec và feature_artifact_id khi có dependency feature.

Một model in 100% chưa chứng minh cả run đã xuất thành công. Xác nhận result_manifest.json mang status completed và đủ 8 file trước khi dùng số liệu.

Run được ghi vào thư mục tạm, kiểm tra rồi publish cả thư mục; không ghi đè run cũ. run_extended hiện chưa có checkpoint/resume. Nếu bị ngắt hoặc lỗi, chạy lại thành lượt mới và không ghép partial files từ nhiều run.

Terminal hiển thị % user đã xử lý, elapsed và ETA cho từng model. Dòng trung gian được giới hạn theo khoảng tối thiểu 10 giây, khi có callback user; không phải timer độc lập hoặc mỗi 1% cố định. ETA không tính toàn bộ model/phase còn lại.

Thời gian load, fit, feature preparation và evaluation có scope khác nhau. Xem metadata thay vì diễn giải tất cả thành latency của request UI.

## 7. Native, LightGCN và TextBPR quality/cap

Schema 2.0 dùng models. Schema 2.1 dùng variants; không trộn cả hai field. Baseline JSON mặc định hiện vẫn dùng legacy data.

| Hướng mở rộng | Điều kiện trước khi chạy |
| --- | --- |
| Native DatasetBundle | Data cung cấp load_dataset_bundle và validate_dataset_bundle có xác minh manifest/payload |
| Native model training | Model registry có build_model/get_model_capabilities, trả đúng shared contracts |
| LightGCN | Model đăng ký ID, parameters, dependency, fit và score_items đúng mapping/train identity |
| TextBPR quality/cap | Native train reviews/evidence cùng các public API selection, encoder và feature persistence |
| Native pretrained | Chưa được provider factory hiện tại hỗ trợ; cần verified loader bổ sung |

Luồng Text TRAIN là: Data quality selection → Model cap → frozen encoder/aggregation → ItemFeatureBundle → fit TextBPR → chấm cùng target/history/catalog.

Quality/cap chỉ tạo derived text/feature artifact. Không thay interaction splits, mapping hoặc ground truth để làm variant có vẻ tốt hơn.

Các hook bổ sung như validate_review_quality_config, validate_feature_encoder_spec và load_frozen_feature_encoder phải do owner triển khai. Import được module Evaluation hoặc mock tests đạt không chứng minh bộ lọc/encoder thật đã có.

Khi feature_artifact_path không có, route yêu cầu BUILD; không cam kết tự tra cache để bỏ encoder. Khi chỉ định feature manifest, route LOAD xác minh đúng expected spec và không encode lại.

Không áp cap/quality mới vào checkpoint pretrained rồi giữ nguyên weights. Explicit pretrained feature audit cũng đang bị từ chối cho đến khi có loader phù hợp.

Mẫu config 2.1, signatures và thiết kế thí nghiệm tách quality/cap nằm trong **[tài liệu Evaluation](docs/evaluation.md)**. Mẫu native có placeholder và điều kiện owner API; cần hoàn thiện các phần đó trước khi chạy thực.

## 8. Các lệnh legacy và inference vẫn giữ

### Benchmark legacy với cấu hình cũ

~~~powershell
.\.venv\Scripts\python.exe -B -m benchmarks.run_pretrained --mode benchmark --config configs/benchmark.json --split test --max-users 0
~~~

Luồng này giữ bốn file báo cáo ranking cũ. Dùng runner mở rộng nếu cần bộ kết quả Precision/AUC/cohort mới.

### Đề xuất và kiểm tra inference pretrained

~~~powershell
.\.venv\Scripts\python.exe -B -m benchmarks.run_pretrained --mode recommend --config configs/evaluation_pretrained.json
.\.venv\Scripts\python.exe -B -m benchmarks.run_pretrained --mode recommend --config configs/evaluation_pretrained.json --user "!"
~~~

Mode mặc định của run_pretrained vẫn là recommend. User "!" là raw ID ví dụ trong bundle; có thể thay bằng user nguồn thật trong mapping.

Mode này dùng bundle và [TRAINED_RUN_REFERENCE.json](docs/TRAINED_RUN_REFERENCE.json), xuất recommendations.csv, inference_checks.json, original_validation.csv và run_config.json. Original validation là reference đã ghi từ trước, không phải metric test vừa tính lại.

### Xuất top-K cho toàn bộ mapping

~~~powershell
.\.venv\Scripts\python.exe -B -m benchmarks.export_all_users --model-dir artifacts/models/bpr/cpu --output-dir results/bpr_all_users_top10 --top-k 10 --users-per-part 10000
~~~

10000 là số user mỗi phần xuất. Các file .csv.gz là dữ liệu nén gzip. Xem **[docs/export_all_users.md](docs/export_all_users.md)**.

## 9. Kiểm thử và phạm vi xác nhận

Sau khi ghép source Model và Evaluation, chạy các nhóm test Model cùng bộ Evaluation:

~~~powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_team_models.py" -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_numerical_core.py" -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_pretrained.py" -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/evaluation -p "test_*.py" -v
~~~

Giữ conftest.py và các bộ test tương thích cũ. Sáu file kiểm tra phần mở rộng:

| File trong tests/evaluation | Nội dung |
| --- | --- |
| test_metrics.py | Recall/NDCG/Precision, input validation và tương thích protocol/result |
| test_evaluator.py | Native/provider report API, history, coverage, cohort và provenance |
| test_score_metrics.py | AUC, ties, undefined và precision số học |
| test_reporting.py | CSV/JSON, checksum, comparison context và publish |
| test_extended_benchmark.py | Config/CLI/progress và tiny legacy/Cornac integration |
| test_text_variants.py | Feature orchestration, quality/cap identity và kiểm tra nguồn |

Chạy riêng một file khi cần:

~~~powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/evaluation -p "test_extended_benchmark.py" -v
~~~

Các test sử dụng fixture nhỏ tự tạo, không cần tải bộ Steam đầy đủ. Integration test gọi loader Model/Cornac thật khi điều kiện có sẵn. Nếu thiếu Cornac hoặc khả năng tạo symlink, test tương ứng có thể báo skip rõ; không tính skip thành integration pass.

Test text variants dùng API Data/Model giả lập để kiểm tra phần điều phối. Cần kiểm thử tích hợp owner thật sau khi ghép implementation; không dùng kết quả fixture để kết luận chất lượng bộ lọc, encoder hoặc recommender.

Unit tests đạt và check-only đạt chưa thay thế một run thực trên artifacts gốc. Report/slides phải dùng số liệu từ lượt benchmark đã hoàn tất, kèm split, cohort, K, definitions và coverage.

## 10. Cấu trúc phần Evaluation

~~~text
benchmarks/
    run_extended.py
    providers.py
    feature_artifacts.py
    legacy_adapter.py
    cornac_adapter.py
    run_pretrained.py
    pretrained_report.py
    export_all_users.py
configs/
    benchmark_extended.json
    benchmark.json
    evaluation_pretrained.json
    pretrained_models.json
docs/
    evaluation.md
    export_all_users.md
src/
    contracts/
        __init__.py
        dto.py
        exceptions.py
        interfaces.py
        extensions.py
    evaluation/
        __init__.py
        metrics.py
        score_metrics.py
        protocol.py
        evaluator.py
        reporting.py
        result.py
tests/evaluation/
    conftest.py
    test_metrics.py
    test_evaluator.py
    test_score_metrics.py
    test_reporting.py
    test_extended_benchmark.py
    test_text_variants.py
~~~

Danh sách trên tập trung vào Evaluation; giữ source Model/Service và các test khác đang có. Các module native Data/Model cần bổ sung phải tuân public contracts tương ứng.

## 11. Tái lập và bàn giao

1. Chốt source/contracts và đúng cặp data–checkpoint.
2. Chạy test, check-only và smoke validation.
3. Chốt cấu hình bằng validation; chạy test benchmark của thí nghiệm đã chốt.
4. Kiểm tra manifest, coverage, comparison keys và số user.
5. Đưa kết quả thực vào report/slides, ghi hạn chế và điều kiện tái lập.
6. Bàn giao code/config/docs/tests cùng hướng dẫn lấy artifact; giữ bộ kết quả cuối và provenance để đối chiếu.

.gitignore hiện loại artifacts/, results/, môi trường ảo và ZIP khỏi Git. Không dùng force-add để đưa toàn bộ weights, dữ liệu hoặc export thử lớn lên repo. Nhóm cần thống nhất nơi lưu artifact và kết quả cuối; không xóa bản cần để tái lập chỉ vì chúng không nằm trong Git.

Các giới hạn cần trình bày theo dữ liệu thực gồm: user identity chưa xác thực nếu dùng display name, warm-start scope, negative ứng viên chứa item chưa quan sát, random/temporal split, tính ổn định qua seed và chi phí full-catalog evaluation.

**[docs/evaluation.md](docs/evaluation.md)** là tài liệu chi tiết cho protocol, API, cấu hình 2.1, thời gian, lỗi thường gặp và điều kiện tích hợp.
