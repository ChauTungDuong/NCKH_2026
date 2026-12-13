# Nhận diện và đánh giá 1:N

Chạy từ thư mục gốc. Cài thêm ONNX Runtime trong môi trường Python của dự án.

```powershell
python -m pip install -e ".[models]"
python -m faceguard.models.recognition.download_weights --preset b2 --out weights
```

| Preset | Tệp trong `faceguard/models/recognition/configs/` | Phát hiện | Nhận diện |
| --- | --- | --- | --- |
| B1 | `b1_yunet_mbf.yaml` | YuNet | MobileFaceNet |
| B2 | `b2_scrfd25g_mbf.yaml` | SCRFD-2.5G | MobileFaceNet |
| B3 | `b3_scrfd25g_r50.yaml` | SCRFD-2.5G | ArcFace ResNet-50 |
| B4 | `b4_scrfd25g_adaface.yaml` | SCRFD-2.5G | AdaFace IR-50 |

## Trọng số

`--preset b1`, `b2`, `b3` tải các tệp tương ứng. `all` lấy cả ba và SCRFD-500M.
Công cụ kiểm tra SHA-256 của gói mới tải trước khi ghi, chỉ giải nén đúng tên tệp cần thiết,
in dung lượng và SHA-256 từng tệp. Tệp sẵn có được giữ nguyên, dùng `--force` để tải lại.
Nếu đổi `--out`, cập nhật các đường dẫn trong bản sao YAML.

- [InsightFace Model Zoo](https://github.com/deepinsight/insightface/releases/tag/model-zoo)
  cung cấp `buffalo_s` (MBF, SCRFD-500M), `buffalo_m` (SCRFD-2.5G) và `buffalo_l` (ResNet-50).
  Xem [điều kiện sử dụng trọng số](https://github.com/deepinsight/insightface/tree/master/model_zoo).
- [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
  cung cấp YuNet 2023mar.
- B4 cần detector từ B2 hoặc B3. Tải checkpoint IR-50 WebFace4M từ
  [AdaFace](https://github.com/mk-minchul/AdaFace) trong môi trường riêng của dự án đó.
  Nạp backbone theo ví dụ inference, chuyển sang `eval()`, bọc mô hình để trả riêng embedding
  từ đầu ra đầu tiên. Dùng `torch.onnx.export` với tensor float32 `(1,3,112,112)`, batch động
  hoặc cố định bằng 1. Lưu thành `weights/adaface_ir50_webface4m.onnx`. Kiểm tra đầu ra
  `(N,512)` và độ tương đồng với bản gốc trên cùng đầu vào trước khi đo.

B1–B3 đổi BGR sang RGB. B4 giữ BGR. Cả bốn chuẩn hóa từng kênh theo `(x - mean) / std`.
Nếu bản ONNX đã tích hợp chuẩn hóa, chỉnh `mean`, `std` trong YAML theo đầu vào thực tế.
`arcface_onnx` trả vector float32 512 chiều chuẩn L2. `embed_batch` chạy tuần tự khi mô hình
cố định batch bằng 1.

## Đăng ký

```powershell
$cfg = "faceguard/models/recognition/configs/b2_scrfd25g_mbf.yaml"
python scripts/enroll.py --config $cfg --user-id u001 --images ./portraits --check-quality --duplicate-thresh 0.55
python run.py --config $cfg --source video.mp4 --no-server
```

Mỗi ảnh dùng mặt lớn nhất. Cả hai tùy chọn đều mặc định tắt. `--check-quality` bỏ qua ảnh lỗi
và in lý do. `--duplicate-thresh` chỉ cảnh báo khi có ID khác đạt ngưỡng cosine, vẫn lưu mẫu.
Giá trị 0.55 chỉ là ví dụ. Gallery được lưu riêng theo preset. Khi thay trọng số, tạo lại
gallery để tránh so sánh vector từ hai mô hình khác nhau. `gallery.agg` chọn `max` (mẫu có
điểm cao nhất mỗi người) hoặc `mean` (trung bình các mẫu rồi chuẩn hóa L2).

## Đánh giá trên ảnh hoặc video

Tạo hai CSV có cột `path,identity` hoặc `path,label,identity`. Khi có nhãn, chỉ hàng
`label=1` được dùng. Mỗi hàng là một mẫu. Ví dụ với Celeb-DF, dùng một video thật của mỗi
người để đăng ký, các video khác để truy vấn. Dành riêng một số người chỉ có trong truy vấn.
Tách video nguồn giữa các tập, kể cả khi đã trích thành ảnh.

```powershell
python -m faceguard.models.recognition.download_weights --preset all
Get-ChildItem faceguard/models/recognition/configs/b*.yaml | ForEach-Object {
    python -m faceguard.models.recognition.eval_id --config $_.FullName --enroll-csv enroll.csv --query-csv validation.csv --root ./media --target-far 0.001 --bench-frames 100 --author Chien --results runs/validation.csv
}
```

Chuẩn bị AdaFace trước khi chạy cả bốn preset. Mặc định `--results` là `eval/results/results.csv`.
Mỗi lần chạy thêm một dòng theo định dạng chung của repo. Gallery được dựng mới trong RAM.
Mỗi video dùng tối đa `pipeline.n_frames` khung đạt chất lượng đầu tiên, tối thiểu
`pipeline.min_frames`. Trung bình các embedding được chuẩn hóa L2 lại trước khi tìm kiếm.
Ảnh chỉ cần một khung đạt chất lượng. Kiểm tra số mẫu bị bỏ qua (`skipped`) hoặc bị loại do
nhãn (`excluded`) ở cả hai tập khi so sánh mô hình.

- Rank-1/5 tính trên truy vấn có ID đã đăng ký thành công. Người lạ cung cấp điểm top-1 âm.
  EER, AUC và TAR so sánh điểm của các truy vấn đúng top-1 với điểm người lạ.
  DIR@FAR chia số lần nhận đúng ID và đạt ngưỡng cho **tất cả** truy vấn đã đăng ký,
  kể cả các lần nhầm ID. Xem thêm `n_wrong_id`.
- `tau_id` được đề xuất theo FAR mục tiêu. `delta_id` là nửa khoảng cách tuyệt đối giữa
  phân vị 5% của điểm đúng và 99% của điểm người lạ. Thiếu một nhóm thì các chỉ số
  cần nhóm đó không được tính. Với ít hơn 1.000 mẫu người lạ, một lần chấp nhận nhầm
  đã vượt FAR 0,001.
- Chọn ngưỡng trên validation, ghi vào bản sao YAML rồi giữ cố định khi kiểm thử độc lập.
  Pipeline chuyển sang REVIEW trong vùng xám và chỉ cho qua bước nhận diện khi điểm
  đạt `tau_id + delta_id`. Công cụ đánh giá tự tính lại đề xuất trên từng CSV.
- `--bench-frames` giới hạn số khung truy vấn được đo. Đọc trung bình, p95 và số mẫu
  theo từng bước. Phép đo 5 ảnh lặp lại cùng một crop. FPS ước tính chỉ tính detector.
  Độ trễ ước tính cộng năm lần phát hiện, kiểm tra, cắt ảnh với một batch 5 ảnh và tìm kiếm.
  Pipeline hiện gọi từng ảnh riêng. Cần đo lại trên thiết bị đích với chống giả mạo thật.

Các preset dùng liveness giả lập và ngưỡng ban đầu để nghiên cứu. Không dùng kết quả đó
để xác nhận hiệu năng kiểm soát ra vào thực tế.
