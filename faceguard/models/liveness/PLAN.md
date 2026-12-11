# Kế hoạch thực hiện mảng chống giả mạo (Huy)

Kế hoạch thi công dựa trên [RESEARCH.md](RESEARCH.md) (lý do, cơ sở khoa học, giao thức đánh giá).
Mỗi mục dưới đây là **một nhánh + một PR**, có danh sách file, các bước, tiêu chí hoàn thành và
lệnh kiểm tra. Làm theo thứ tự; mục nào phụ thuộc mục trước thì ghi rõ.

Lịch tính từ buổi họp thứ 7, 12/12/2026. Tuần 1 = 14–20/12.

---

## Trạng thái thực hiện (cập nhật 11/12/2026)

Ký hiệu: **Xong** = code + test chạy qua trên CPU; **Code, chưa chạy thật** = code đã viết và test
bằng dữ liệu giả, nhưng chưa có dữ liệu, GPU hoặc thiết bị thật để cho ra số liệu.

| # | Trạng thái | Còn thiếu |
|---|---|---|
| T0 | Chưa làm | Cần webcam, ảnh in, điện thoại: làm ở máy của Huy |
| PR1 | **Xong** | — |
| PR2 | **Xong** phần xuất ONNX FP32 (khớp torch ~1e-9, đồ thị chỉ toán tử chuẩn) | INT8 chưa có số liệu có nghĩa (cần mô hình đã huấn luyện); chưa thử TensorRT/Hailo |
| PR3 | Lớp `MiniFasNet` **xong**; **chưa** có script xuất `.pth` → ONNX | Cần repo gốc + trọng số Silent-Face + kết quả T0; mặc định tiền xử lý viết theo trí nhớ, phải đối chiếu |
| PR4 | Code **xong**, chạy được trên bộ CelebA-Spoof giả | Chưa chạy trên dữ liệu thật. Cấu trúc thư mục và chỉ số nhãn CelebA-Spoof là **giả định từ trí nhớ**, bộ chuyển nhãn tự báo lỗi nếu sai. Chưa có detector thật (Chiến) |
| PR5 | Code **xong** (train, EMA, sampler cân bằng, export, kiểm tra torch↔ONNX) | Chưa huấn luyện thật (cần GPU Kaggle). Notebook [train/kaggle/fas_kaggle.ipynb](train/kaggle/fas_kaggle.ipynb) chưa chạy trên Kaggle |
| PR6 | `evaluate.py` **xong** (ngưỡng trên val, gộp N khung, bootstrap theo danh tính) | Chưa có số liệu: cần mô hình và bộ tự thu |
| PR7 | Mô hình C1, C2 **xong** (huấn luyện thử, xuất ONNX, khớp runtime) | Nhãn phụ FFT (RQ2) **chưa cài**; chưa huấn luyện thật |
| PR8 | Chưa làm | Cần kết quả PR5–PR7 và GPU |
| PR9 | `quantize.py`, `bench.py` **xong** | Chưa đo trên thiết bị biên |
| PR10 | Chưa làm | Cần PR8; augment tấn công giả lập (`synth_p`) đã có |

Toàn bộ code nằm trên nhánh `feat/liveness-pipeline` (chưa commit), thay vì 10 nhánh riêng như kế
hoạch ban đầu; có thể tách thành nhiều PR khi commit.

---

## 0. Nguyên tắc chung (áp dụng cho mọi PR)

**Ràng buộc từ repo**
- Chỉ sửa trong `faceguard/models/liveness/`, `tests/test_liveness_*.py`, mục `liveness` trong
  `configs/default.yaml`. Không sửa `core/`, `eval/`, `pyproject.toml` khi chưa hỏi Dương.
- CI chỉ cài `.[dev,server]`: **không có `onnxruntime`, `torch`**. Do đó:
  - Module runtime import `onnxruntime` **bên trong `__init__`** của lớp, không ở đầu file, để
    `import faceguard.models.liveness` vẫn chạy trên CI.
  - Test cần thư viện nặng dùng `pytest.importorskip("onnxruntime")` / `("torch")`.
  - Logic thuần numpy (tiền xử lý, gộp khung, metric) tách riêng để test chạy được trên CI.
- Code huấn luyện (`torch`) chỉ nằm trong `train/`, không bao giờ được import từ code runtime.
  Thư viện cho huấn luyện ghi trong `train/requirements.txt` (không đụng `pyproject.toml`).
- Không commit dữ liệu, ảnh mặt người thật, trọng số (`*.onnx`, `*.pt` đã bị `.gitignore` chặn).
  Trọng số để trên Drive chung, ghi đường dẫn trong config.
- Không hard-code ngưỡng, đường dẫn, kích thước: đọc từ config hoặc tham số dòng lệnh.

**Quy trình mỗi PR**
```bash
git checkout main && git pull
git checkout -b feat/liveness-<mô-tả>
# ... làm việc ...
ruff check . && ruff format --check . && pytest -q
git commit -m "feat(liveness): <mô tả tiếng Anh>"
git push -u origin feat/liveness-<mô-tả>   # mở PR theo mẫu, 1 người duyệt
```

**Định nghĩa "xong"** (theo plan nhóm): đã merge vào `main`, có test chạy qua, có vài dòng hướng
dẫn trong README của phần đó, số liệu (nếu có) đã ghi vào `eval/results/results.csv`.

---

## Tổng quan các PR

| # | Nhánh | Nội dung | Cần dữ liệu/GPU | Phụ thuộc | Tuần |
|---|---|---|---|---|---|
| T0 | — | Chạy thử MiniFASNet, viết nhận xét | Webcam | — | trước 12/12 |
| PR1 | `feat/liveness-onnx-runtime` | Tiền xử lý dùng chung, gộp khung, lớp `OnnxFas` | Không | — | 1 |
| PR2 | `feat/liveness-freq-export` | Lớp tần số cố định (SRM, Haar) + kiểm tra ONNX/INT8 | Không | — | 1 |
| PR3 | `feat/liveness-minifasnet` | MiniFASNet chạy trong pipeline | Trọng số gốc | PR1 | 1 |
| PR4 | `feat/liveness-data-prep` | Manifest, chia tập, cắt mặt, cache crop | CelebA-Spoof (tập con) | PR1 | 1–2 |
| PR5 | `feat/liveness-effnet-baseline` | Huấn luyện EfficientNet-B0 RGB, xuất ONNX | GPU | PR4 | 2 |
| PR6 | `exp/liveness-baseline` | Đánh giá P1, P2, khoảng tin cậy, đề xuất `tau_L` | Bộ tự thu mini | PR3, PR5 | 3 |
| PR7 | `feat/liveness-freq-model` | Mô hình C1, C2 (RGB + tần số) | GPU | PR2, PR5 | 4–5 |
| PR8 | `exp/liveness-cross-domain` | RQ1–RQ3, 3 seed, vùng xám `delta_L` | GPU, EULA nếu có | PR6, PR7 | 5–6 |
| PR9 | `feat/liveness-int8` | Lượng tử hoá INT8, đo độ trễ, đo trên thiết bị | Thiết bị biên | PR7 | 7+ |
| PR10 | `exp/liveness-ablation` | Số khung, `fas_scale`, loại tấn công, (H2) | GPU | PR8 | 7+ |

PR1, PR2 không cần dữ liệu hay GPU nên làm ngay; song song đó chuẩn bị dữ liệu cho PR4.

---

## T0. Chạy thử MiniFASNet (trước 12/12, không vào repo)

1. Clone Silent-Face-Anti-Spoofing (minivision-ai) ra **ngoài** repo, cài theo README của họ.
2. Chạy với webcam. Mỗi tình huống thử ≥ 20 lần, 2 điều kiện sáng: người thật; ảnh in A4; ảnh trên
   điện thoại; video phát lại trên điện thoại; video trên laptop.
3. Ghi bảng: tình huống × (số lần thử, số lần bị nhận là thật). Ghi lại tiền xử lý họ dùng (kích
   thước đầu vào, tỉ lệ cắt, thứ tự kênh, có chuẩn hoá không) để dùng ở PR3.
4. Mang đến họp: bảng trên + 1 trang nhận xét + kế hoạch GPU.

---

## PR1. `feat/liveness-onnx-runtime`: tiền xử lý, gộp khung, lớp ONNX chung

**Mục tiêu:** một lớp `OnnxFas` dùng cho mọi mô hình tự huấn luyện (B, C), và **một hàm tiền xử lý
duy nhất** dùng chung cho huấn luyện và suy luận (tránh lệch tiền xử lý).

**File**
| File | Nội dung |
|---|---|
| `faceguard/models/liveness/preprocess.py` | `preprocess(crops, size, mean, std, channel_order) -> float32 (N,3,H,W)`; thuần numpy + cv2 |
| `faceguard/models/liveness/aggregate.py` | `aggregate(logits, method) -> float`: `mean_logit`, `median_logit`, `mean_prob`; trả xác suất trong [0, 1] |
| `faceguard/models/liveness/onnx_fas.py` | Lớp `OnnxFas` |
| `faceguard/models/liveness/__init__.py` | Thêm `"onnx_fas": OnnxFas` vào `REGISTRY` |
| `tests/test_liveness_runtime.py` | Test (mục dưới) |
| `faceguard/models/liveness/README.md` | Cách dùng, ví dụ config |

**Giao diện `OnnxFas`**
```python
class OnnxFas:
    def __init__(self, weights: str, input_size: int = 224,
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
                 channel_order: str = "rgb", agg: str = "mean_logit",
                 output: str = "logit", providers: list[str] | None = None) -> None:
        import onnxruntime as ort   # import muộn: CI không có onnxruntime
        ...
        self.version = f"{Path(weights).stem}-{sha256(weights)[:8]}"

    def score(self, crops: list[np.ndarray]) -> float:
        # [] -> ValueError rõ ràng; N crop -> 1 batch -> N logit -> aggregate -> float [0, 1]
```
- `output: logit | prob`: mô hình xuất logit hay xác suất (MiniFASNet xuất softmax nhiều lớp, xử lý
  ở PR3).
- Quy ước đầu ra mô hình: **logit lớp "người thật"** (cao = thật), khớp `s_L`.

**Ví dụ config** (chưa đổi mặc định `stub` cho tới khi có trọng số):
```yaml
liveness: {name: onnx_fas, weights: weights/fas_effb0_rgb.onnx, input_size: 224, agg: mean_logit}
```

**Test**
- `preprocess`: shape `(N,3,size,size)`, dtype float32, BGR→RGB đúng (ảnh chỉ có kênh B khác 0).
- `aggregate`: mỗi phương pháp cho giá trị trong [0, 1]; một phần tử bằng sigmoid của nó; trung vị
  bền với một giá trị ngoại lai.
- `OnnxFas` (`importorskip("onnxruntime")`, `importorskip("onnx")`): tạo một mô hình ONNX tí hon
  ngay trong test (vd. GlobalAveragePool + MatMul) vào `tmp_path`, kiểm tra `isinstance(m,
  LivenessModel)`, `score` trả `float` trong [0, 1] với 1 và 5 crop, `score([])` báo lỗi.

**Xong khi:** CI xanh (các test cần onnxruntime được bỏ qua trên CI, chạy được ở máy có cài);
`python run.py --source synthetic --no-server` vẫn chạy với `stub`.

**Ước lượng:** 1–1,5 ngày.

---

## PR2. `feat/liveness-freq-export`: lớp tần số cố định + kiểm tra xuất ONNX/INT8

**Mục tiêu:** chứng minh sớm (rủi ro Cao) rằng nhánh tần số xuất được ONNX và lượng tử hoá được,
trước khi tốn công huấn luyện.

**File** (đều trong `train/`, dùng `torch`)
| File | Nội dung |
|---|---|
| `train/requirements.txt` | `torch`, `torchvision`, `timm`, `onnx`, `onnxruntime`, `pandas`, `scikit-learn`, `tqdm`… ghi phiên bản |
| `train/models/freq.py` | `SRMConv` (3 bộ lọc 5×5 cố định, `requires_grad=False`), `HaarDWT` (conv 2×2 bước 2, trả LH, HL, HH), `FreqStem` |
| `train/tools/check_export.py` | Dựng mô hình nhỏ (FreqStem + vài conv + FC) → `torch.onnx.export` (opset 17, batch động) → so khớp onnxruntime với torch → `onnxruntime.quantization.quantize_static` INT8 → so khớp lại, in chênh lệch |
| `tests/test_liveness_freq.py` | `importorskip("torch")`: Haar của ảnh hằng số có dải cao = 0; SRM của ảnh hằng số = 0; shape đúng |

**Các bước**
1. Viết `SRMConv`, `HaarDWT` bằng `nn.Conv2d` với trọng số gán cố định (không dùng FFT, không dùng
   toán tử tuỳ biến).
2. `check_export.py` in ra: danh sách toán tử ONNX dùng; sai khác tối đa FP32 (mong đợi < 1e-4);
   sai khác sau INT8; cảnh báo nếu phần dư SRM bị lượng tử hoá về 0 phần lớn.
3. Ghi kết luận vào mục "Kết quả kiểm tra xuất mô hình" trong `README.md` của liveness.
4. (Khi có thiết bị) chạy lại file ONNX đó qua TensorRT/Hailo compiler; ghi kết quả.

**Xong khi:** ONNX FP32 khớp torch; có số liệu INT8; có kết luận "dùng được / cần FP16 cho nhánh
tần số / cần đổi thiết kế".

**Ước lượng:** 1 ngày.

---

## PR3. `feat/liveness-minifasnet`: MiniFASNet trong pipeline

**Phụ thuộc:** PR1 (dùng `aggregate`), kết quả T0.

**File**
| File | Nội dung |
|---|---|
| `train/tools/export_minifasnet.py` | Nạp trọng số gốc `.pth` của Silent-Face (cần mã mô hình của họ, chỉ định đường dẫn repo ngoài bằng tham số) → xuất ONNX → so khớp |
| `faceguard/models/liveness/minifasnet.py` | Lớp `MiniFasNet`: tiền xử lý đúng như gốc (theo ghi chép T0), lấy xác suất lớp "thật" từ softmax, gộp bằng `aggregate` |
| `__init__.py` | `"minifasnet": MiniFasNet` |
| `tests/test_liveness_minifasnet.py` | `importorskip`; mô hình ONNX giả có đầu ra cùng shape với MiniFASNet |

**Lưu ý**
- MiniFASNet cắt mặt theo tỉ lệ riêng (vd. 2.7). `crop_fas` của repo cắt vuông theo `fas_scale` rồi
  resize về `fas_size`; đặt `cropper.fas_scale` bằng tỉ lệ của mô hình trong config riêng
  `configs/minifasnet.yaml` và resize về kích thước đầu vào của nó trong `MiniFasNet`. **Kiểm
  chứng** bằng cách so điểm của lớp này với chương trình gốc trên cùng 20 ảnh: chênh lệch nhỏ mới
  được coi là đúng.
- Giấy phép trọng số: kiểm tra license của repo gốc, ghi vào README.

**Xong khi:** `python run.py --source 0 --display --config configs/minifasnet.yaml` chạy được với
webcam; điểm khớp chương trình gốc.

**Ước lượng:** 1–2 ngày.

---

## PR4. `feat/liveness-data-prep`: dữ liệu cho huấn luyện và đánh giá

**Phụ thuộc:** PR1 (dùng chung tiền xử lý), detector (xem dưới).

**File** (trong `train/`)
| File | Nội dung |
|---|---|
| `train/data/manifest.py` | Lược đồ manifest (RESEARCH.md mục 4.1), đọc/ghi, kiểm tra cột |
| `train/data/celeba_spoof.py` | Chuyển nhãn CelebA-Spoof → manifest (nhãn thật/giả, loại tấn công, danh tính, bbox gốc). Đọc chỉ số nhãn từ README của bộ dữ liệu, **không đoán** |
| `train/data/self_collected.py` | `live/ print/ replay/<identity>/` → manifest |
| `train/data/splits.py` | Chia theo **danh sách danh tính chung** cho mọi thư mục; seed cố định; ghi `splits/<dataset>_{train,val,test}.txt` |
| `train/prepare.py` | manifest → detector → `Cropper.crop_fas` (đọc `cropper` từ config) → PNG trong `data/cache/<tên>/` + `manifest_crops.csv` (ghi số ảnh không thấy mặt) |
| `train/data/dataset.py` | `torch` Dataset đọc cache, gọi `preprocess` của PR1, augment |
| `tests/test_liveness_data.py` | Không cần torch: chuyển nhãn trên thư mục giả tạo trong `tmp_path`; chia tập không có danh tính nào nằm ở hai tập; mọi ảnh của một danh tính cùng tập |

**Detector:** dùng `detection.REGISTRY` theo config. Khi Chiến chưa có detector thật, tạm dùng bbox
đi kèm CelebA-Spoof (có chế độ `--bbox-source dataset|detector`) và ghi rõ trong notes; khi có
detector thật thì tạo lại cache bằng `--bbox-source detector` để khớp runtime.

**Dữ liệu bắt đầu:** tập con CelebA-Spoof khoảng 50–100k ảnh, cân bằng thật/giả, giữ đủ loại tấn
công; chỉ dùng loại trong phạm vi (in, phát lại). Mặt nạ 3D tách riêng, không trộn vào huấn luyện
(chốt với nhóm).

**Xong khi:** từ một lệnh `python faceguard/models/liveness/train/prepare.py --manifest ... --out
...` sinh được cache + CSV; CSV đọc được bằng `eval.common.read_rows`; `splits/*.txt` được commit.

**Ước lượng:** 2–3 ngày (phần lớn là thời gian tải và xử lý dữ liệu).

---

## PR5. `feat/liveness-effnet-baseline`: mô hình B (EfficientNet-B0, RGB)

**Phụ thuộc:** PR4, GPU.

**File**
| File | Nội dung |
|---|---|
| `train/models/build.py` | `build_model(cfg)`: `effb0_rgb` (timm, pretrained ImageNet, 1 logit); sau thêm C1, C2 |
| `train/train.py` | Vòng huấn luyện: AdamW, cosine, AMP, EMA, sampler cân bằng, seed; mỗi epoch tính AUC/HTER trên val nguồn; lưu checkpoint tốt nhất theo **AUC val**; ghi log CSV |
| `train/configs/b_rgb.yaml` | Mọi siêu tham số (lr, epoch, batch, augment, ema_decay, seed, đường dẫn cache) |
| `train/export_onnx.py` | Checkpoint EMA → ONNX (opset 17, batch động, đầu ra logit) → so khớp onnxruntime (< 1e-4) → in `sha256` |
| `train/README.md` | Cập nhật: cài đặt, lệnh huấn luyện, xuất mô hình |

**Bước**
1. Chạy thử 1 epoch trên 2k ảnh (kiểm tra vòng lặp, loss giảm, không rò rỉ split).
2. Huấn luyện đầy đủ trên tập con; lưu trọng số lên Drive, **không commit**.
3. Xuất ONNX, chạy `python run.py --source 0 --display` với `liveness: {name: onnx_fas, ...}`.
4. Kiểm tra "cùng ảnh, cùng điểm": điểm từ `train` (torch) và `OnnxFas` (runtime) trên 50 crop
   phải khớp. Đây là phép thử lệch tiền xử lý.

**Xong khi:** có ONNX chạy trong pipeline; điểm khớp giữa torch và runtime; P1 cho AUC hợp lý.

**Ước lượng:** 2 ngày công + thời gian GPU.

---

## PR6. `exp/liveness-baseline`: đánh giá baseline, đề xuất `tau_L`

**Phụ thuộc:** PR3, PR5, bộ tự thu mini (cả nhóm quay ở tuần 1).

**File**
| File | Nội dung |
|---|---|
| `train/evaluate.py` | Đánh giá trên **crop đã cache** (bỏ qua detector): theo khung và theo lượt (gộp N khung cùng video/người); chọn ngưỡng trên val nguồn bằng `eval.metrics.choose_threshold`; tính `eval.metrics.pad_metrics`; bootstrap theo `identity` (1000 lần) cho khoảng tin cậy 95%; ghi một dòng vào `results.csv` bằng `eval.common.append_result`; lưu điểm từng mẫu ra `runs/scores_*.csv` để phân tích sau |
| `train/analysis/plot_scores.py` | Histogram `s_L` thật vs từng loại tấn công; đường DET |

Dùng lại `eval/metrics.py`, `eval/common.py` (chỉ import, không sửa). Nếu cần thêm tính năng vào
`eval/`, đề xuất với Dương bằng PR riêng.

**Thí nghiệm**
| Mô hình | P1 (CelebA-Spoof → CelebA-Spoof) | P2 (CelebA-Spoof → tự thu) |
|---|---|---|
| A: MiniFASNet | ✓ (chỉ test) | ✓ |
| B: EffB0 RGB | ✓ | ✓ |

**Xong khi:** 4 dòng trong `results.csv` (`--protocol P1/P2`, `--author Huy`); bảng baseline và
`tau_L` đề xuất (BPCER mục tiêu 5%) gửi Dương; ghi nhận xét mô hình lọt loại tấn công nào.

**Ước lượng:** 1–2 ngày.

---

## PR7. `feat/liveness-freq-model`: mô hình C1, C2

**Phụ thuộc:** PR2 (kết luận xuất mô hình), PR5.

**Nội dung**
- `build_model`: thêm `effb0_freq_early` (C1: nối kênh SRM + Haar dải cao vào đầu vào, sửa conv đầu
  của backbone) và `effb0_freq_late` (C2: nhánh tần số CNN nhẹ, ghép đặc trưng trước FC).
- Tuỳ chọn nhãn phụ phổ FFT lúc huấn luyện (`aux_fft: true`), không nằm trong đồ thị suy luận.
- Tuỳ chọn augment tấn công giả lập (`synthetic_attacks: true`): moiré, halftone, gamma, phản xạ,
  JPEG kép; trong `train/data/augment.py`.
- `train/configs/c1_early.yaml`, `c2_late.yaml`: **giống hệt `b_rgb.yaml`** trừ mô hình (so sánh
  công bằng).
- Test: forward pass đúng shape; xuất ONNX khớp (`importorskip("torch")`).

**Xong khi:** C1, C2 huấn luyện được, xuất ONNX được, chạy trong pipeline bằng `onnx_fas`.

**Ước lượng:** 2–3 ngày công + GPU.

---

## PR8. `exp/liveness-cross-domain`: trả lời RQ1–RQ3, vùng xám

**Phụ thuộc:** PR6, PR7.

| Thí nghiệm | So sánh | Giao thức | Seed |
|---|---|---|---|
| RQ1 | B vs C1 vs C2 | P2 (+ P3 nếu có EULA) | 3 |
| RQ2 | C2 với SRM / Haar / cả hai / + nhãn phụ FFT | P2 | 3 |
| RQ3 | B, C2 có / không augment giả lập | P2 | 3 |
| Vùng xám | Phân bố `s_L` của C2 tốt nhất | val bộ tự thu | — |

- Báo trung bình ± độ lệch chuẩn qua 3 seed và khoảng tin cậy bootstrap; so hai mô hình bằng
  bootstrap cặp theo danh tính.
- `delta_L` đề xuất: khoảng quanh `tau_L` chứa phần chồng lấn của hai phân bố trên val (vd. sao cho
  ngoài vùng xám BPCER ≤ 1% và APCER_max ≤ 1%); gửi Dương kèm biểu đồ.

**Xong khi:** bảng RQ1–RQ3 trong `results.csv` và trong báo cáo; `tau_L`, `delta_L` đề xuất.

**Ước lượng:** 1 tuần (phần lớn là GPU).

---

## PR9. `feat/liveness-int8`: lượng tử hoá và đo trên thiết bị (H4)

**Phụ thuộc:** PR7, có thiết bị biên (Jetson / Pi 5 + AI HAT+ / Pi CPU).

- `train/tools/quantize.py`: `onnxruntime.quantization.quantize_static`, hiệu chỉnh bằng 200–500
  crop **người thật từ camera hệ thống** (val bộ tự thu); tuỳ chọn giữ nhánh tần số FP16.
- `train/tools/bench.py`: đo ms/lượt (N khung) với warm-up, trung vị và p95; ghi CPU/RAM.
- Đánh giá P4: cùng tập test, FP32 vs INT8, server vs thiết bị; báo chênh lệch AUC, APCER_max,
  BPCER, ACER (dùng `evaluate.py`, `--notes "int8 on <device>"`).
- Phối hợp Dương: độ trễ liveness trong ngân sách ≤ 1 s/lượt toàn hệ thống.

**Ước lượng:** 3–5 ngày (phụ thuộc thiết bị).

---

## PR10. `exp/liveness-ablation` (và H2 nếu chốt làm)

- Số khung gộp N ∈ {1, 3, 5, 10}; phương pháp gộp (mean logit, median).
- `fas_scale` ∈ {1.5, 2.0, 2.7, 3.5} (cần tạo lại cache).
- Kết quả theo từng loại tấn công S2–S6, theo thiết bị tấn công, theo điều kiện sáng.
- (H2) S8: video deepfake phát lại; thử ghép điểm của mô hình deepfake sẵn có.
- Grad-CAM để xem mô hình nhìn vào đâu (phát hiện học đường tắt).

**Ước lượng:** 1–2 tuần.

---

## Lịch theo tuần

| Tuần | Ngày | Việc | Kết quả mang đến họp tuần |
|---|---|---|---|
| 0 | đến 12/12 | T0; nhờ giảng viên ký EULA | Bảng chặn/lọt MiniFASNet |
| 1 | 14–20/12 | PR1, PR2, PR3; bắt đầu PR4; cả nhóm quay bộ tự thu mini | `run.py` chạy với MiniFASNet; kết luận xuất ONNX tần số |
| 2 | 21–27/12 | PR4 xong; PR5 | EffB0 RGB chạy trong pipeline |
| 3 | 28/12–3/1 | PR6 | Bảng baseline P1/P2, `tau_L` đề xuất |
| 4–5 | 4–17/1 | PR7; bắt đầu PR8 | C1, C2 huấn luyện xong |
| 6 | 18–24/1 | PR8 xong | Bảng RQ1–RQ3, `delta_L` |
| 7+ | từ 25/1 | PR9, PR10, viết báo cáo | Bảng INT8/thiết bị, ablation |

---

## Cần người khác hỗ trợ

| Việc | Ai | Khi nào cần |
|---|---|---|
| Detector thật (SCRFD) để tạo lại cache khớp runtime | Chiến | trước PR6 |
| Chia tập bộ tự thu theo danh tính chung cho `live/print/replay` | Thịnh (hoặc Huy trong PR4) | PR4 |
| Quay bộ tự thu mini | Cả nhóm | tuần 1 |
| Ký EULA (Replay-Attack, OULU-NPU, SiW, MSU) | Giảng viên, Thịnh soạn hồ sơ | gửi ngay sau 12/12 |
| GPU huấn luyện | PC Khoa / Colab | PR5 |
| Thiết bị biên | Dương/nhóm | PR9 |
| Đưa `tau_L`, `delta_L` vào config chung | Dương | sau PR6, PR8 |

## Câu hỏi cần chốt ở họp 12/12

- [ ] Giao thức kết luận chính là P2 (CelebA-Spoof → bộ tự thu)?
- [ ] Mặt nạ 3D của CelebA-Spoof: loại khỏi huấn luyện hay giữ?
- [ ] Huy tự viết chia tập bộ tự thu trong PR4 hay Thịnh sửa `data/make_splits.py`?
- [ ] Có làm H2 (PR10, S8) không?
- [ ] GPU nào, ai cấp quyền?
