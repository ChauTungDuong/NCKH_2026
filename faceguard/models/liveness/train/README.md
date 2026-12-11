# Huấn luyện mô hình chống giả mạo (Huy)

Code huấn luyện và đánh giá offline của mô hình liveness. **Không được import từ code chạy**
(`faceguard/models/liveness/*.py` ngoài thư mục này), vì CI không có `torch`.
Kế hoạch: [../PLAN.md](../PLAN.md). Cơ sở khoa học: [../RESEARCH.md](../RESEARCH.md).

Quy ước: không commit dữ liệu, ảnh mặt người thật, trọng số (`*.pt`, `*.onnx` đã bị `.gitignore`
chặn). Ghi kết quả vào `eval/results/results.csv`.

## Cài đặt

```bash
pip install -e ".[dev,server]"
pip install -r faceguard/models/liveness/train/requirements.txt
```

## Quy trình (mỗi bước là một lệnh)

```bash
M=faceguard.models.liveness.train

# 1. Manifest + chia tập theo danh tính (không ai nằm ở hai tập)
python -m $M.make_manifest celeba --root /data/CelebA_Spoof --per-class 15000 --out manifest_celeba.csv
python -m $M.make_manifest self   --root data/raw/self_collected --capture-device <camera> --out manifest_self.csv

# 2. Cắt mặt bằng đúng Cropper của pipeline -> cache PNG + manifest_crops.csv
python -m $M.prepare --manifest manifest_celeba.csv --data-root /data/CelebA_Spoof --out cache/celeba --bbox-source dataset
python -m $M.prepare --manifest manifest_self.csv   --data-root data/raw/self_collected --out cache/self --bbox-source detector

# 3. Huấn luyện (B: b_rgb, C1: c1_early, C2: c2_late; chạy 3 seed 0,1,2)
python -m $M.train --config faceguard/models/liveness/train/configs/b_rgb.yaml --data cache/celeba --out runs/b_rgb_s0 --seed 0

# 4. Xuất ONNX (dùng config.yaml do train.py đã lưu) rồi đánh giá
python -m $M.export_onnx --config runs/b_rgb_s0/config.yaml --ckpt runs/b_rgb_s0/best.pt --out weights/fas_b_rgb.onnx
python -m $M.evaluate --data cache/celeba --weights weights/fas_b_rgb.onnx --protocol P1 --author Huy --train-data celeba_spoof
python -m $M.evaluate --data cache/celeba --test-data cache/self --weights weights/fas_b_rgb.onnx --protocol P2 --author Huy --fuse 5
```

`--bbox-source`: `dataset` (CelebA-Spoof có sẵn `_BB.txt`), `detector` (detector trong config, dùng
khi Chiến có SCRFD), `opencv` (Haar, **chỉ tạm thời**, tạo lại cache bằng `detector` trước khi báo
số liệu cuối).

## Giao thức

| Mã | Lệnh | Ý nghĩa |
|---|---|---|
| P1 | `evaluate --data cache/celeba` | Trong miền: kiểm tra cài đặt đúng |
| P2 | `evaluate --data cache/celeba --test-data cache/self` | **Kết luận chính**: đổi bộ dữ liệu và camera. Ngưỡng chọn trên `val` của CelebA-Spoof |
| P4 | `quantize` rồi `evaluate` lần nữa trên bản INT8 | FP32 so với INT8; chạy lại trên thiết bị biên |

`--fuse N` gộp N khung liên tiếp của cùng (bộ dữ liệu, loại tấn công, danh tính) thành một lượt,
giống một lần vào cửa. Khoảng tin cậy 95% là bootstrap **theo danh tính**.

**Chú ý về ngưỡng:** ngưỡng chọn trên tập val rất bất ổn nếu val ít mẫu thật (ngưỡng bằng chính điểm
thấp nhất của vài mẫu đó). Cần val có ít nhất vài trăm mẫu thật, và nhìn khoảng tin cậy trước khi
tin con số.

## Công cụ

| Lệnh | Việc |
|---|---|
| `tools.check_export --model effb0_freq_late` | Thử xuất ONNX/INT8 (PR2). Dùng `--ckpt` mới có ý nghĩa với INT8 |
| `tools.quantize --model m.onnx --calib-data cache/self --out m.int8.onnx` | INT8 tĩnh, hiệu chỉnh bằng crop thật |
| `tools.bench --weights m.onnx --frames 5 --threads 4` | Độ trễ mỗi lượt; chạy trên thiết bị đích |

## Mô hình

| Config | Mô hình | Ghi chú |
|---|---|---|
| `b_rgb.yaml` | B: EfficientNet-B0, chỉ RGB | Đối chứng |
| `c1_early.yaml` | C1: thêm 9 kênh SRM vào đầu vào | Ghép sớm |
| `c2_late.yaml` | C2: nhánh tần số (SRM + Haar) ghép muộn | Mô hình đề xuất |

Ba file config giống hệt nhau trừ `model`/`model_args` để so sánh công bằng. SRM và Haar là
`Conv2d` có trọng số cố định (không FFT, không toán tử tuỳ biến) nên đồ thị ONNX chỉ có toán tử
chuẩn. `SRMConv` mặc định đệm bằng 0 (xuất gọn nhất); `pad="replicate"` cho ảnh phẳng ra đúng 0
nhưng sinh thêm toán tử Pad/Slice/Cast mà một số trình biên dịch NPU không nhận.

## Kaggle (GPU)

Dùng [kaggle/fas_kaggle.ipynb](kaggle/fas_kaggle.ipynb), xem [kaggle/README.md](kaggle/README.md).

## Test

`pytest -q tests/test_liveness_*.py`. Test cần torch/onnxruntime tự bỏ qua khi thiếu thư viện (CI).
