# Kiểm tra lại giai đoạn 1

Ngày kiểm tra 13/12/2026. Checkout `ui/task-a`, nền `9259848`.
Đối chiếu feedback trong `CONTRACT_REVIEW.md` và mục 14 của
[Contracts Extension](CONTRACTS_EXTENSION.md). Shared DTO và protocol giữ nguyên
nội dung của Evaluation `59d1e9635c21afce92cb350a97841ce25d7d2b8c`.

Lượt rà lại phát hiện thêm lỗi trong phần đã sửa và đã bổ sung test hồi quy.

| Phát hiện | Cách xử lý |
| --- | --- |
| Báo cáo có thể đúng checksum nhưng sai số liệu giữa các payload | Đối chiếu trung bình từng metric, ID và số lượng người dùng, fingerprint cohort, người bị bỏ qua và các bảng cohort với cấu hình. |
| Thay model hoặc fallback cùng tên vẫn hiện kết quả cũ | Revision của registry thay đổi qua các API sửa model và được đưa vào provenance dùng để kiểm tra cache UI. |
| `top_k` rất lớn làm tràn giới hạn `islice` và bị gán nhầm thành lỗi model | Giới hạn bộ đọc output theo giới hạn của Python, tiếp tục chấp nhận yêu cầu nguyên dương. |
| Reader phụ thuộc tên metric chứa `@`, và có thể từ chối báo cáo không có người đủ điều kiện | Dùng MetricDefinition để đọc cột và chọn K. Chấp nhận các sidecar rỗng hợp lệ của writer. |
| AppTest có thể vượt 3 giây khi khởi động lạnh | Đặt thời gian chờ giao diện 15 giây trong nhóm test comparison. Các deadline inference của ứng dụng giữ cấu hình riêng. |

| Phạm vi chạy cuối | Kết quả |
| --- | --- |
| Python 3.14.0, toàn bộ test local | 338 đạt, 3 bỏ qua, 163 subtest đạt |
| Python 3.14.0, bản ghép thử, Evaluation + Service + UI | 482 đạt, 1 lỗi, 1 bỏ qua, 738 subtest đạt |
| Python 3.10.11, bản ghép thử, toàn bộ test | 521 đạt, 1 lỗi, 1 bỏ qua |
| Python 3.10.11, kiểm tra bổ sung reader, factory comparison và producer sau chỉnh sửa cuối | 40 đạt, 1 bỏ qua |

Ba test bị bỏ qua trên checkout local cần writer Phase 2 chưa được đưa vào checkout.
Chúng chạy đạt trên bản ghép có writer. Lượt kiểm tra bổ sung Python 3.10 dùng bộ
thư viện tối thiểu nên bỏ qua riêng fixture cần Cornac. Lượt toàn bộ trên 3.10 có
Cornac đã chạy fixture đó. Test symlink trong bản ghép bị bỏ qua do quyền Windows.

Bản ghép thử là bản sao tạm của code local, được ghi thêm đúng 21 file Python
và JSON từ Evaluation ở commit nêu trên. Đây là phép thử tích hợp có chọn lọc.
Chưa ghép #17 hoặc #22.

Test [producer integration](../tests/service/test_report_producer_integration.py)
chạy producer thật trên fixture nhỏ, đọc đủ tám file qua reader và đối chiếu
coverage AUC, checkpoint và cohort. Kiểm tra thêm report chỉ có ranking và
report toàn bộ người dùng bị bỏ qua. Dữ liệu fixture dùng để kiểm tra tính đúng
của tích hợp, không đại diện chất lượng các trọng số thật.

Lỗi còn lại là
`BenchmarkIntegrationTests.test_compact_lightgcn_scores_on_the_same_test_cohort`.
`benchmarks/legacy_adapter.py` của Evaluation `59d1e96` chưa nhận
LightGCN format 3 compact và báo
`Unsupported saved legacy model format/type.`
Service phục vụ LightGCN và loader benchmark là hai luồng riêng.
Cần giải quyết loader với phần Model/Evaluation ở giai đoạn 2 trước khi kết luận
bản ghép sẵn sàng merge. Test lỗi vẫn được giữ và chạy.

Python 3.10 được chạy trong runtime tạm, không cài vào hệ thống. Đường dẫn TEMP
viết tắt của Windows được chuẩn hóa riêng cho tiến trình kiểm thử theo
[hướng dẫn](SERVICE_COMPARISON.md). Các bản sao và runtime tạm được dọn sau khi chạy.
Thay đổi hiện nằm trong working tree, chưa commit, push hoặc merge.
