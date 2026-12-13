# Phát hiện và căn chỉnh khuôn mặt

Chạy lệnh tại thư mục gốc của repo, trong môi trường Python đã kích hoạt.
Cấu hình mặc định vẫn dùng `stub`. Để thử SCRFD với MobileFaceNet trên CPU, dùng B2.

```powershell
python -m pip install -e ".[models]"
python -m faceguard.models.recognition.download_weights --preset b2 --out weights
python run.py --config faceguard/models/recognition/configs/b2_scrfd25g_mbf.yaml --source video.mp4 --no-server
```

Chọn `--preset b1` và `b1_yunet_mbf.yaml` để chạy YuNet. Xem [hướng dẫn đăng ký và đánh giá](../recognition/README.md)
để tạo gallery. Khi gallery trống, pipeline có thể phát hiện mặt nhưng không xác nhận được danh tính.
Bốn cấu hình thử nghiệm vẫn dùng liveness giả lập.

## Chọn detector

- `scrfd` chạy ONNX Runtime. Đặt `weights` trỏ tới SCRFD 500M, 2.5G hoặc 10G có 5 điểm mốc.
  Mô hình cần 9 hoặc 15 đầu ra chia thành ba nhóm theo thứ tự điểm tin cậy, khoảng cách tới biên
  và độ lệch điểm mốc. Chọn `input_size` theo thứ tự rộng, cao, là bội số của 32 hoặc 128 tương ứng.
  Ảnh giữ tỉ lệ và được đệm đen bên phải, phía dưới. `providers` chọn bộ thực thi ONNX Runtime.
- `yunet` dùng OpenCV FaceDetectorYN. B1 dùng bản 2023mar với đầu vào cố định 320×320.
  Khi đặt `input_size`, ảnh lớn được thu nhỏ giữ tỉ lệ rồi đệm cho đủ kích thước.
  Bỏ tham số này nếu dùng mô hình hỗ trợ kích thước ảnh gốc.
- `score_thresh` loại dự đoán có độ tin cậy thấp. `nms_thresh` điều khiển mức chồng lấp IoU khi loại
  khung trùng. `max_faces` giới hạn số mặt SCRFD trả về (0 là không giới hạn). `top_k` là giới hạn
  ứng viên của YuNet.

Cả hai nhận ảnh BGR uint8 và trả khung cùng năm điểm mốc float32 theo tọa độ ảnh gốc.
Thứ tự điểm mốc tính từ phía người xem là mắt trái, mắt phải, mũi, khóe miệng trái, khóe miệng phải.
Phiên bản mô hình gồm tên tệp và tám ký tự đầu của SHA-256.

## Lọc chất lượng và cắt ảnh

`quality.name: basic` kiểm tra cạnh ngắn nhất của mặt (`min_face`), vị trí trong ảnh, độ sáng
(`min_brightness`, `max_brightness`) và phương sai Laplacian (`min_blur`). `blur_norm_size` quy định
kích thước chuẩn trước khi tính độ nét. Dùng `null` để đo trên vùng ảnh gốc.

| Tham số | Lý do bị loại | Cách đo |
| --- | --- | --- |
| `min_score` | `low_det_score` | Độ tin cậy của detector |
| `max_roll_deg` | `head_roll` | Độ nghiêng đường nối hai mắt |
| `max_yaw_ratio` | `head_yaw` | Độ lệch ngang của mũi chia khoảng cách hai mắt |
| `min_pitch_ratio`, `max_pitch_ratio` | `head_pitch` | Vị trí mũi dọc theo trục từ mắt đến miệng |

Điểm mốc suy biến gây lỗi `bad_landmarks`. Yaw và pitch là tỉ lệ hình học, không có đơn vị độ.
Có thể đọc số đo tại `QualityResult.metrics` để điều chỉnh ngưỡng trên tập validation.

`crop_rec` dùng phép biến đổi đồng dạng Umeyama để đưa năm điểm về mẫu ArcFace 112×112.
`crop_fas` lấy vùng vuông rộng hơn theo `fas_scale`, đệm đen ngoài ảnh và đưa về kích thước
`fas_size`. Cả hai giữ thứ tự BGR.
