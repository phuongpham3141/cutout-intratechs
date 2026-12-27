# tach-vat-fp32.onnx — bản 2 (bản tạm, 2026-12-28)

Model tách vật chính khỏi nền, thay cho `subject_finder.onnx` (`u2netp`). Đây là **bản tạm**: việc huấn luyện còn tiếp (lượt 3 đang chạy), bản sau sẽ thay bản này.

## Cách dùng (giống hệt `u2netp`, không phải sửa app)

- Một đầu vào float32 `[1,3,320,320]`, RGB, tên `input`. Chuẩn hoá như app đang làm: điểm ảnh chia cho giá trị lớn nhất của cả ảnh, trừ `[0.485, 0.456, 0.406]`, chia `[0.229, 0.224, 0.225]`.
- Đầu ra số 0, tên `mask`: float32 `[1,1,320,320]`, xác suất sau sigmoid. Ngưỡng 0,5.
- ONNX opset 17, chỉ toán tử chuẩn (Conv, Relu, MaxPool, Concat, Resize, Slice, Shape, Add, Sigmoid). Đã chạy với ONNX Runtime 1.32 CPU.
- Cỡ tệp 4,59 MB (`u2netp` 4,57 MB). Tốc độ CPU 4 luồng trên M5 Pro: 50,2 ms so với 50,5 ms của `u2netp`.
- Kiểm tệp sau khi chép: `shasum -a 256 -c sha256.txt`.

## Nguồn gốc

- Kiến trúc U²-Net bản nhỏ (viết lại theo mã gốc, Apache 2.0), **khởi tạo ngẫu nhiên**, không dùng trọng số có sẵn, không dùng model khác làm thầy.
- Dữ liệu huấn luyện: ảnh thật Open Images V7 và COCO 2017 (nhãn CC BY 4.0; chỉ giữ ảnh mà Flickr hiện ghi CC BY 2.0, CC BY 4.0 hoặc CC0, kiểm từng ảnh), ảnh ghép 3D từ tài nguyên CC0 của Poly Haven, và ảnh vật nền trong suốt do AI vẽ qua Kho Ảnh (gpt-image-2.5) ghép lên nền CC0. Không có DUTS, ImageNet hay bộ nào cấm thương mại.
- `ghi-cong-anh.csv` liệt kê ảnh CC BY phải ghi công. Tệp này đã gồm cả khoảng 6.900 ảnh mới thêm cho lượt 3; bản 2 chỉ học trên phần còn lại (33.127 cặp), nên danh sách rộng hơn mức cần.
- Huấn luyện: 50 epoch × 30.000 mẫu, lô 32, lr 1e-3 → 1e-5, 8% ảnh ghép 3D, 15% ảnh AI ghép, 4% ảnh không có vật, 30% bản kéo tương phản, hạt giống 20261226, PyTorch 2.16 (MPS). Xuất từ trọng số epoch cuối.

## Số đo so với `u2netp` gốc

Tập A: 4.292 ảnh không dùng để huấn luyện (3.255 ảnh thật, 173 ảnh ghép 3D, 764 ảnh AI ghép, 100 ảnh không có vật). Đủ số trong `so-do.json`.

| Chỉ số | `u2netp` | Bản 2 |
|---|---|---|
| IoU chung | 85,48 | 87,38 |
| IoU chung, nhìn hai lần như app | 85,15 | 87,88 |
| Điểm viền (dải 3 px) | 78,68 | 78,16 |
| Điểm viền, nhìn hai lần | 78,52 | 79,28 |
| MAE | 5,68 | 5,00 |
| Có vật mà báo không có | 0,12% | 0,14% |
| Không có vật mà báo có | 22% | 5% |
| IoU vật nhỏ dưới 10% ảnh | 84,01 | 79,92 |
| IoU vật trùng màu nền | 81,81 | 84,46 |
| IoU người / sản phẩm / món ăn / thú cưng | 83,5 / 84,5 / 81,7 / 83,8 | 85,7 / 88,1 / 88,0 / 83,9 |

Hơn `u2netp` ở 48 trên 69 chỉ số, kém ở 21.

## Ví dụ

Thư mục `examples/` có tám ảnh, mỗi ảnh gồm ba ô: ảnh gốc (`Original`), kết quả của `u2netp`, kết quả của bản này (`v2-preview`). Màu xanh lá là phần model bỏ đi; xanh nhạt là chỗ còn nửa trong suốt.

- `better-…` (2 ảnh): bản này giữ trọn vật, `u2netp` để thủng hoặc trong suốt (chậu hoa, lọ tinh dầu).
- `same-…` (3 ảnh): hai model gần như nhau (người, giày, tô phở).
- `worse-…` (3 ảnh): bản này lấy thừa đồ bên cạnh (tay áo, khăn, khay).

Tám ảnh gốc là ảnh thử của app ViCap, do model tạo ảnh vẽ, không dùng để huấn luyện. Hai model đều chạy trong ViCap nên viền đã qua bước làm sạch của app, hai bên như nhau.

![Chậu hoa: u2netp mất vành chậu, bản này giữ trọn](examples/better-1-flower-bowl.jpg)

![Túi thảo dược: bản này lấy thừa khăn và khay](examples/worse-2-herbal-pouch.jpg)

## Chỗ còn kém và điều cần biết trước khi dùng

- **Vật nhỏ (dưới 10% diện tích ảnh)**: IoU kém `u2netp` khoảng 4 điểm, bỏ sót 1,07% so với 0,36%.
- **Viền khi nhìn một lần**: kém 0,2–3 điểm ở người, thú cưng, xe và ảnh ghép 3D.
- **Chưa đo trên ảnh kiểu ViCap**: tập B chưa có, nên hai mức đạt của bản yêu cầu (không kém quá 2 điểm IoU, 3 điểm viền trên tập B) chưa kết luận được.
- Tập A lấy cùng nguồn với dữ liệu huấn luyện, nên có lợi cho model mới hơn là cho `u2netp`.
- Cách đo «nhìn hai lần» và «kéo tương phản» là phỏng theo mô tả trong bản yêu cầu, chưa đối chiếu với mã của app.
- Giới hạn chung như `u2netp`: chỉ tách một vật hoặc một cụm vật chính; viền tóc, lông, vật trong suốt, khói, vải mỏng còn thô; mặt nạ ở cỡ 320×320, độ mịn của viền ảnh lớn là do bước xử lý sau của app.
