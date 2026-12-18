# Giao việc tích hợp PR #22 cho nhóm Model

**Ngày 13/12/2026 · Phạm vi triển khai đợt đầu**

Giữ luồng Service/UI của `ui/task-a` và tích hợp **Hybrid BPR** cùng **Best theo validation** từ PR #22 vào tab **Đề xuất** và CLI. Dùng bộ CPU `full_retrain_v1` đã tải. Giữ tab **So sánh model** với các checkpoint BPR, TextBPR và LightGCN đang phục vụ. Hai chế độ mới không phụ thuộc vào việc benchmark lại hoặc mở rộng tab So sánh. [PR #22](https://github.com/quangminh23082007-hash/project_oop_25tnt1_messi_group/pull/22) · [CPU export](https://drive.google.com/drive/folders/1gtFUxioaRYDMDV7nUxFanfQLdXrMpMIf)

**Đề nghị nhóm Model phụ trách bản ghép từ đầu đến cuối**, gồm tạo nhánh tích hợp, sửa code ở cả Model và các điểm gọi Service/UI/CLI, xử lý toàn bộ xung đột Git, chạy nghiệm thu và mở PR chứa bản ghép. Nhóm Service/UI bàn giao code nền, cung cấp ngữ cảnh khi cần và review bản ghép.

## 0. Chốt đầu vào và nhánh bàn giao

| Đầu vào | Bản dùng để tích hợp |
| --- | --- |
| Service/UI | Dùng **ref và SHA do phía Service/UI bàn giao**, có các sửa đổi local Phase 2 về contracts v2.1, so sánh theo từng model, reader báo cáo và các test đi kèm. SHA bàn giao chưa được chốt trong tài liệu này. `9259848` là mốc đã dùng để đếm xung đột. |
| Model | Dùng đầu PR #22 đã đối chiếu tại `2a7d652dd318a16a1317bc4b12e85a1aeaf14a6f`. Nếu #22 cập nhật, ghi SHA mới vào PR tích hợp và chạy lại phép merge ba chiều. |
| Artifact | Dùng bộ CPU `full_retrain_v1` cho Hybrid và Best. Dùng checkpoint hiện tại trong `artifacts/models/` cho BPR, TextBPR và LightGCN đang phục vụ. |

1. Phía Service/UI gom code và test cần tích hợp vào một commit trên nhánh mà phía Model có thể lấy được, rồi gửi tên ref và SHA.
2. Phía Model tạo nhánh `integrate/pr22-model-service` từ SHA Service/UI đã bàn giao trong checkout sạch. Merge đầu #22 vào nhánh này và xử lý theo mục 4. Kiểm tra cả các file Git tự ghép có liên quan đến API, trạng thái UI và báo cáo benchmark.
3. Mở PR từ nhánh tích hợp vào nhánh Service/UI đã bàn giao. Ghi rõ hai SHA đầu vào và commit bản ghép. Khi nhóm đưa bản ghép lên `integration`, giữ cả phần Service/UI nền và phần tích hợp Model.

## 1. Bundle và cách nạp

Cài bộ retrain bên cạnh `artifacts/models/` để chế độ cũ tiếp tục dùng đúng checkpoint. Giữ cấu trúc xuất gốc của bộ retrain để các đường dẫn trong manifest còn hiệu lực. Toàn bộ `artifacts/**` tiếp tục nằm ngoài Git.

```text
artifacts/full_retrain_v1/models/
├── best_model.json
├── bpr/cpu/
│   ├── model_info.json
│   └── weights.npz
├── lightgcn/cpu/
│   ├── model_info.json
│   └── weights.npz
├── content/
│   ├── content_info.json
│   └── content.npz
└── hybrids/
    └── bpr.json
```

| Chế độ | Cách nạp | Cách hiển thị |
| --- | --- | --- |
| `hybrid` | Dùng `bpr/cpu/`, `content/` và `hybrids/bpr.json` từ cùng bộ export. Đọc trọng số trộn từ báo cáo validation và giữ các kiểm tra của `load_selected_weight`. | Ghi chế độ **Hybrid BPR**. Mỗi kết quả hiển thị nguồn điểm thực tế theo model trả về. |
| `best` | Truyền thư mục `models/` của bộ retrain cho `load_best_model`. Để manifest xác định bundle và kiểm tra loại model, fingerprint, checksum. | Ghi **Best theo validation** kèm model thực tế và nguồn checkpoint. Bộ hiện tại hiển thị **LightGCN · full_retrain_v1**. |
| `bpr`, `text-bpr`, `lightgcn` | Tiếp tục dùng registry và bundle tại `artifacts/models/`. | Giữ tên chế độ và khả năng so sánh hiện tại. |

Trên bộ đã tải, cả ba tệp `.npz` khớp SHA-256 trong manifest tương ứng. Fingerprint của BPR, content và cấu hình Hybrid khớp nhau. Thứ tự ID game của BPR và content trùng nhau. Hybrid BPR dùng trọng số content **0,10**. Best chọn LightGCN có **NDCG@10 = 0,07628** trên **2.000** user được đánh giá ở validation của lần retrain. Số này dùng để mô tả quyết định chọn checkpoint trong lần chạy đó. [Manifest Best](https://drive.google.com/file/d/1nFNXU-Mey3qC-YhqP32TrFyoz5dWPes8/view) · [Cấu hình Hybrid BPR](https://drive.google.com/file/d/1QZKJy89aKNDKvYU4PP2Vu8ecsZHC7dA2/view)

## 2. Hành vi Service/UI cần giữ

| Nội dung | Quyết định triển khai |
| --- | --- |
| **Registry và chế độ chạy** | Giữ registry bundle format 3 cho BPR, TextBPR và LightGCN. Đăng ký Hybrid và Best ở luồng đề xuất một model vì cả hai cần nạp theo cấu trúc riêng. Dùng cùng quy tắc chọn đường dẫn và xác minh bundle ở UI và CLI. Giữ các tùy chọn CLI của #22, kể cả `--favorite-games` khi model được nạp thực sự là Hybrid. |
| **Lịch sử và cold-start** | Giữ service theo phiên Streamlit. Dữ liệu ghi nhận trong phiên đi qua `extra_seen` để loại game đã chơi khi người dùng bật tùy chọn đó. Chỉ nhận game yêu thích từ đầu vào tường minh. Giữ hành vi #22 khi Hybrid trả nguồn `Hybrid` hoặc model gốc cho hồ sơ đã train. Hồ sơ yêu thích hợp lệ có thể cho kết quả `Content` với `is_fallback=True`. Cờ fallback của đề xuất một model điều khiển việc dùng `Popularity` khi thiếu hồ sơ dùng được. UI giữ đúng tên nguồn điểm và cờ từ kết quả. |
| **Giá** | Giữ đường truyền `game_prices` và bảng giá USD hiện tại cho các bundle cũ, kể cả worker cách ly. Catalog BPR và LightGCN của `full_retrain_v1` hiện thiếu giá và đơn vị tiền tệ, nên để bộ lọc giá tắt cho Hybrid và Best trong đợt đầu. Khi có catalog xác nhận cùng nguồn ID và đơn vị, mới bật lọc giá cho bộ retrain. Giá `0` là miễn phí. Giá chưa biết hiển thị `N/A` và bị loại khi áp bộ lọc giá. |
| **Thể loại** | Dùng trường `genres` đã xuất trong catalog. Chỉ bật lọc khi có dữ liệu dùng được. Giữ `categories` và `tags` ở vai trò metadata riêng. |
| **Thiếu hoặc sai bundle** | Báo lỗi ở chế độ đã chọn, nêu tệp thiếu hoặc lỗi xác minh. Người dùng có thể chuyển sang mode khác và tiếp tục dùng các model khả dụng trong tab So sánh. Best chỉ dùng đích do manifest chọn. |
| **So sánh** | Giữ poster, trạng thái theo phiên, API so sánh và cơ chế cô lập lỗi từng model của Service/UI. Giữ đường chạy trong tiến trình và worker có hard timeout. Khi cân nhắc đưa bundle retrain vào So sánh, kiểm tra nguồn ID, mapping, lịch sử train, tập ứng viên và catalog trước khi gắn nhãn `matched`. Dùng `independent` khi xác minh có khác biệt và `unknown` khi thiếu bằng chứng. Best là chế độ chọn checkpoint, nên tránh hiện hai cột cho cùng checkpoint nếu sau này mở rộng. |

Việc ghép cần giữ kiểm tra format, loại model, checksum, shape và mapping của loader. Kết hợp phần hỗ trợ LightGCN, hồ sơ cá nhân hóa và metadata catalog của #22 với đường truyền giá hiện tại. Thêm loader Hybrid/Best ở điểm tạo service hiện có để giữ adapter và phiên của UI. Với benchmark, giữ `configs/benchmark_lightgcn.json` hiện có cho **test** trên `prepared_original` với TextBPR. Nếu cần tái chạy lựa chọn model trên bộ retrain, tạo config **validation** riêng và dùng đúng bộ prepared có fingerprint tương ứng. [Luồng so sánh](SERVICE_COMPARISON.md) · [Hợp đồng phục vụ](SERVICE_SERVING_CONTRACTS.md)

## 3. Trách nhiệm và đầu ra bàn giao

| Người phụ trách | Việc cần làm |
| --- | --- |
| **Model — triển khai và bàn giao** | Thực hiện toàn bộ sửa code ở mục 4, gồm loader, Service, UI, CLI và benchmark. Xác nhận đường dẫn của `full_retrain_v1` theo export. Bàn giao ít nhất ba ca gồm user đã train, cold-start và Hybrid có game yêu thích qua CLI. Mỗi ca ghi raw user ID, mode, cờ fallback, ID game yêu thích nếu có, Top-5 theo thứ tự, nguồn điểm và `is_fallback`. Giữ manifest và checksum đi cùng bundle. |
| **Service/UI — cung cấp code nền và review** | Bàn giao ref và SHA theo mục 0. Review việc giữ hành vi của tab So sánh, lọc giá và trạng thái theo phiên. Đối chiếu kết quả trên bản ghép với các ca nghiệm thu của Model. |
| **Model và Evaluation** | Nếu cần báo cáo chất lượng retrain, xác nhận bộ prepared, fingerprint, split, K, tập ứng viên và cohort trước khi chạy. Giữ số liệu validation dùng chọn checkpoint riêng với số liệu test. Khi ghép Evaluation, kiểm tra riêng provider cho LightGCN format 3 compact. [Tình trạng kiểm tra Phase 1](PHASE1_VERIFICATION.md) |
| **Model hoặc Data** | Nếu cần bật lọc giá cho bộ retrain, bàn giao catalog ghép được theo raw game ID, có nguồn giá, thời điểm, đơn vị tiền tệ và cách biểu diễn giá chưa biết. Phần này có thể làm sau khi hai chế độ đã chạy. [Yêu cầu catalog bàn giao](MODEL_BUNDLE_HANDOFF_REQUIREMENTS.md#3-catalog-phục-vụ-lọc-giá-và-thể-loại) |

## 4. Các thay đổi nhóm Model cần thực hiện

Phép merge giữa `9259848` và `2a7d652` phát hiện 10 xung đột nội dung và 1 xung đột do cùng thêm file. Danh sách dưới đây là mốc đối chiếu. Phía Model xử lý cả các xung đột phát sinh khi dùng SHA Service/UI thực tế.

| File | Hành vi cần có sau khi ghép |
| --- | --- |
| `src/models/pretrained.py` | `PretrainedRecommender.load(..., game_prices=None)` tiếp tục nhận bảng giá ngoài cho bundle cũ và chấp nhận `None` khi worker gọi. Ghép phần nhận diện hồ sơ và metadata catalog của #22. Giữ giá `0` và trạng thái giá chưa biết theo mục 2. |
| `src/models/_array/service.py` | Ghép loader và xử lý lịch sử của #22 với khả năng nạp bundle hiện tại. Giữ xác minh format, loại model, checksum, shape, mapping và lịch sử dùng khi chấm điểm, gồm LightGCN format 3 compact. |
| `src/integration.py` | Nối Hybrid và Best vào factory hiện tại theo thư mục ở mục 1. Giữ registry và API so sánh, truyền `game_prices`, `extra_seen` và cờ fallback qua các đường gọi hiện có. Kiểm tra cả đường gọi trực tiếp và `src/service/comparison_worker.py`, vì worker luôn truyền `game_prices` kể cả khi là `None`. |
| `scripts/recommend.py` | Nạp cùng nguồn artifact và kiểm tra cùng quy tắc với UI. Giữ tùy chọn `--favorite-games` khi model thực tế là Hybrid và hiển thị nguồn điểm thực tế. |
| `src/ui/bootstrap.py` | Thêm hai mode vào điểm tạo service. Giữ khả năng chọn BPR, TextBPR và LightGCN khi Hybrid hoặc Best thiếu artifact. |
| `src/ui/app.py` | Thêm nhãn Hybrid và Best vào bộ chọn. Giữ tab So sánh và cách tách trạng thái giữa các phiên. |
| `src/ui/views/recommend_view.py` | Giữ poster và bộ lọc theo khả năng của model. Hiển thị tên mode, nguồn điểm và cờ fallback đúng kết quả. Tắt lọc giá cho Hybrid và Best trên bộ retrain hiện tại. |
| `tests/ui/test_ui_contracts.py` | Giữ các test UI hiện tại và ghép các ca bật hai mode mới, hiển thị lỗi nạp riêng và giữ khả năng So sánh. |
| `benchmarks/run_pretrained.py` | Giữ đường benchmark kiểm tra bundle LightGCN compact và hợp đồng xuất báo cáo từ bản Service/UI bàn giao. |
| `configs/benchmark_lightgcn.json` | Giữ cùng đường dẫn cho lượt `test` trên `prepared_original` có TextBPR. Đặt cấu hình chọn checkpoint của #22 ở `configs/benchmark_lightgcn_validation.json` và chỉ chạy khi đã xác minh bộ prepared và checkpoint tương ứng. |
| `.gitignore` | Hợp nhất các quy tắc của hai bên và giữ `artifacts/**` ngoài Git. |

## 5. Điều kiện nghiệm thu và nội dung PR bàn giao

- [ ] Chạy phép merge ba chiều với đúng hai SHA ghi trong PR bàn giao. Xử lý 11 file đã liệt kê và mọi xung đột phát sinh. Trước khi commit, `git diff --name-only --diff-filter=U` trả về rỗng. Sau khi commit, `git diff --check <SHA_SERVICE_UI> HEAD` đạt và `git merge-base --is-ancestor <SHA> HEAD` trả về mã 0 với từng SHA đầu vào.
- [ ] Nạp bộ retrain thật trên CPU qua cả UI và CLI. Kiểm tra Hybrid dùng trọng số **0,10** và Best nạp LightGCN đúng manifest. Đối chiếu Top-5, tên nguồn điểm và cờ fallback với ca bàn giao.
- [ ] Dùng fixture để kiểm tra thiếu hoặc sai manifest, sai checksum, sai mapping và thiếu content. Xác nhận người dùng vẫn truy cập được các mode và kết quả so sánh còn khả dụng khi chế độ đã chọn lỗi.
- [ ] Kiểm tra user đã train, user cold-start bật và tắt fallback, và user có trong mapping nhưng thiếu lịch sử train dương trên fixture hỗ trợ trường hợp đó. Kiểm tra Hybrid có game yêu thích qua CLI và hành vi loại game theo `extra_seen`. Hai phiên UI phải giữ lịch sử và cờ riêng.
- [ ] Kiểm tra loader nhận cả `game_prices=None` và bảng giá hợp lệ qua Service lẫn worker. Kiểm tra lọc giá trên bundle cũ với ngưỡng `0`, giá chưa biết và lọc thể loại. Chạy So sánh với timeout mặc định và hard timeout bật. Xác nhận một model lỗi thì các cột khác vẫn có kết quả. Kiểm tra hai mode retrain chỉ hiển thị bộ lọc có dữ liệu.
- [ ] Chạy `python -m pytest -q tests/service tests/ui tests/test_hybrid_integration.py tests/test_best_runtime.py tests/test_lightgcn_integration.py` trên checkout tích hợp.

Trong PR bàn giao, ghi hai SHA đầu vào, commit chứa bản ghép, các thay đổi chính theo mục 4, kết quả pytest và kết quả các ca CPU trên bundle thật. Ghi rõ ca nào đã chạy và ca nào còn thiếu điều kiện chạy. Bản ghép sẵn sàng nghiệm thu khi các mục bắt buộc ở trên đều đạt.
