# Yêu cầu bàn giao model BPR và TextBPR

Gói bàn giao phải đủ để hệ thống nạp hai model, đề xuất game, so sánh kết quả trên cùng dữ liệu và chạy lại benchmark. Catalog giá và thể loại là yêu cầu bổ sung để bật bộ lọc trên app.

## 1. Định dạng bundle và khả năng chạy inference

- Bàn giao **hai bundle CPU riêng biệt**, một cho BPR và một cho TextBPR. Sử dụng exporter hiện tại của repo với `format_version: 3`, ưu tiên `representation: "compact"`.
- Mỗi bundle phải có đủ `model_info.json` và `weights.npz` từ **cùng một lần export**. `model_type` phải xác định đúng model và `weights_sha256` phải khớp với file trọng số.
- Kiểm tra bằng cách nạp lại bundle đã export và chạy ít nhất một lượt đề xuất trên CPU cho mỗi model. Đích cài đặt tương ứng là `artifacts/models/bpr/cpu/` và `artifacts/models/text_bpr/cpu/`.

## 2. Tính tương thích giữa hai model

- Huấn luyện BPR và TextBPR từ **cùng một bộ dữ liệu đã prepare**, với cùng các tập train, validation và test.
- Hai bundle phải có cùng `data_fingerprint`, cùng `user_ids` và `item_ids` **theo đúng thứ tự**, và cùng nội dung `train_seen`.
- `train_seen` phải chứa các cặp user–game đã tương tác trong tập train, gồm cả positive và negative nếu có. Chỉ số trong các cặp phải khớp với mapping đi kèm bundle.
- Riêng TextBPR, ghi rõ nguồn review, quy tắc ghép review với tương tác, cách giới hạn review vào tập train, cấu hình encoder và checksum của artifact đặc trưng nếu có.

## 3. Catalog phục vụ lọc giá và thể loại

Bàn giao **một catalog dùng chung cho cả hai model**, có thể là `games.parquet` hoặc một file catalog riêng. Catalog phải nối được với **ID game gốc trong `item_ids`** và có tối đa một bản ghi cho mỗi game.

| Trường | Yêu cầu |
|---|---|
| `game_id` | ID game gốc, khớp với ID trong bundle. |
| `name` | Tên game dùng để hiển thị trên app. |
| `price` | Giá dạng số. Dùng `0` cho game được xác nhận miễn phí và `null` khi chưa biết giá. |
| `currency` | Đơn vị tiền tệ của giá. Có thể khai báo ở cấp file nếu toàn bộ catalog dùng chung một đơn vị. Nếu có nhiều đơn vị, ghi theo từng game hoặc ghi rõ quy tắc quy đổi. |
| `genres` | Danh sách thể loại từ nguồn catalog. Dùng danh sách rỗng khi chưa có dữ liệu. Giữ `categories` và `tags` ở trường riêng. Nếu nguồn chỉ có `categories`, cần ghi rõ để nhóm thống nhất cách ánh xạ trước khi bật bộ lọc thể loại. |

Kèm theo **nguồn catalog, thời điểm ghi nhận giá và số game trong `item_ids` còn thiếu bản ghi, giá hoặc thể loại**. Nếu bàn giao catalog rời, xác định rõ catalog thuộc bộ mapping nào. Sau khi nhận, Service/UI sẽ tích hợp catalog và áp dụng cùng quy tắc lọc cho hai model.

## 4. Dữ liệu benchmark và ca nghiệm thu

- Nếu dùng lại đúng bộ `prepared_original`, ghi rõ tên bộ prepared và fingerprint tương ứng. Nếu thay đổi nguồn dữ liệu, mapping hoặc cách chia tập, bàn giao **bộ prepared tương ứng** gồm `dataset.npz`, `mappings.json`, `report.json` và `catalog.json`.
- Cung cấp **2–3 user ID gốc** có lịch sử train, xuất hiện trong cả hai bundle và còn ít nhất 5 game chưa tương tác. Kèm lịch sử train và kết quả Top‑5 khi chạy trực tiếp từng bundle cho ít nhất một user để đối chiếu với app.
- Nếu đã chạy benchmark cho model mới, bàn giao báo cáo kèm tập đánh giá, metric và giá trị `K` đã sử dụng.
