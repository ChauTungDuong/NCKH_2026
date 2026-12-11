# Chống giả mạo (liveness): hướng dẫn dùng (Huy)

Cho pipeline một điểm `s_L ∈ [0, 1]` (1 = người thật) từ N crop `crop_fas`. Tài liệu liên quan:
[RESEARCH.md](RESEARCH.md) (cơ sở khoa học), [PLAN.md](PLAN.md) (kế hoạch và trạng thái),
[train/README.md](train/README.md) (huấn luyện và đánh giá).

## Các mô hình trong `REGISTRY`

| Tên | Lớp | Dùng khi |
|---|---|---|
| `stub` | `StubLiveness` | Chạy thử khung, không có mô hình |
| `onnx_fas` | `OnnxFas` | **Mọi mô hình tự huấn luyện** (B, C1, C2, bản INT8): chỉ cần file `.onnx` |
| `minifasnet` | `MiniFasNet` | MiniFASNet của Silent-Face đã xuất ONNX (baseline triển khai) |

Thêm mô hình mới không cần code mới nếu mạng nhận `(N, 3, S, S)` và trả logit "thật" mỗi khung.

## Dùng trong pipeline

```yaml
# configs/default.yaml hoặc bản sao riêng
cropper: {name: default, fas_scale: 2.0, fas_size: 224}
liveness: {name: onnx_fas, weights: weights/fas_b_rgb.onnx, input_size: 224, agg: mean_logit}
```

| Tham số | Ý nghĩa |
|---|---|
| `weights` | Đường dẫn `.onnx` (không commit) |
| `input_size` | Cạnh ảnh vào của mạng; `crop_fas` được resize về cỡ này |
| `mean`, `std`, `channel_order`, `pixel_scale` | **Phải khớp lúc huấn luyện.** Mặc định: ImageNet, RGB, chia 255 |
| `output` | `logit` (mặc định), `prob`, `class_logits` (+ `live_index`) |
| `agg` | Gộp N khung: `mean_logit` (mặc định), `median_logit`, `mean_prob`, `median_prob` |

`version` của mô hình là `<tên file>-<8 ký tự đầu sha256>` và được ghi vào `Event.model_versions`.

**MiniFASNet:** mặc định theo dự án gốc (80×80, BGR, giá trị 0..255 không chuẩn hoá, 3 lớp, lớp 1 là
thật). Các mặc định này viết theo trí nhớ: **so điểm với chương trình gốc trên ~20 ảnh trước khi tin**
(PLAN.md, PR3). Mô hình gốc cắt mặt ở tỉ lệ 2.7 (V2) hoặc 4.0 (V1SE): đặt `cropper.fas_scale`
tương ứng.

## Bất biến cần giữ

- Một hàm `preprocess` duy nhất ([preprocess.py](preprocess.py)) cho huấn luyện **và** suy luận.
  Test `tests/test_liveness_train.py` kiểm tra điểm của torch và của runtime khớp nhau.
- Code runtime không import `torch`; `onnxruntime` chỉ import khi tạo mô hình (CI không có).
- Không hard-code ngưỡng/đường dẫn: đọc từ config.

## Kết quả kiểm tra xuất mô hình (PR2, máy CPU, mô hình chưa huấn luyện)

Chạy `python -m faceguard.models.liveness.train.tools.check_export --model <tên>`:

| Mô hình | Sai khác ONNX so với torch | Toán tử ONNX ngoài Conv/Mul/Sigmoid/Add/… |
|---|---|---|
| `effb0_rgb` | ~1e-10 | `ReduceMean`, `GlobalAveragePool`, `Gemm` |
| `effb0_freq_early` | ~1e-10 | như trên (+ `Concat`, `Resize` nếu dùng Haar) |
| `effb0_freq_late` | ~1e-9 | như trên (+ `AveragePool`, `BatchNormalization`, `Relu`) |

Với SRM đệm 0 (mặc định), đồ thị **không còn** `Pad/Slice/Cast/ConstantOfShape` (các toán tử này
xuất hiện khi dùng `ReplicationPad2d`). Điều chưa biết: TensorRT và Hailo có biên dịch được đồ thị
này không, và INT8 làm tụt bao nhiêu. **Chưa đo được**: cần thiết bị đích và mô hình đã huấn luyện
(mô hình ngẫu nhiên cho logit gần 0 nên chênh lệch INT8 vô nghĩa).
