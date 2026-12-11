# Mảng chống giả mạo (Huy): phân tích việc, thiết kế pipeline và cơ sở khoa học

Tài liệu nền cho mảng `models/liveness`: cần làm gì, làm theo thứ tự nào, dựa trên cơ sở khoa học
nào và kiểm chứng bằng thí nghiệm nào. Viết trước khi code để nhóm phản biện.

> Tài liệu tham khảo ở mục 9 được liệt kê theo trí nhớ, **cần kiểm tra lại** (tác giả, năm, hội
> nghị) trước khi đưa vào báo cáo hoặc bài báo.

---

## 1. Bài toán

**Định nghĩa.** Chống giả mạo khuôn mặt (Face Anti-Spoofing, FAS), theo ISO/IEC 30107 gọi là
*Presentation Attack Detection* (PAD): phân biệt khuôn mặt thật (*bona fide*) với một vật thể
trình diện trước camera để giả danh người khác (*presentation attack instrument*, PAI).

**Trong hệ thống FaceGuard:**

| | |
|---|---|
| Đầu vào | N ảnh `crop_fas` (BGR `uint8`, vuông, cạnh `fas_size`, rộng gấp `fas_scale` lần khung mặt) của cùng một lượt vào cửa |
| Đầu ra | `s_L ∈ [0, 1]`, 1 = người thật, đã gộp N khung (`LivenessModel.score`) |
| Vị trí | Chạy **trước** nhận diện; `s_L < tau_L − delta_L` thì từ chối ngay, không so khớp |
| Phạm vi tấn công | 2D: ảnh in (A4, giấy ảnh, uốn cong, cắt lỗ mắt), ảnh/video phát lại trên điện thoại, tablet, laptop. Tuỳ chọn: video deepfake phát lại (H2) |
| Ngoài phạm vi | Mặt nạ 3D, tấn công tiêm qua camera ảo |
| Ràng buộc | Chỉ camera RGB; chạy trên thiết bị biên (ngân sách cả hệ thống ≥ 15 FPS, quyết định ≤ 1 s); xuất ONNX; tham số trong `configs/default.yaml` |

**Câu hỏi nghiên cứu chính (theo plan):** *mô hình FAS nhẹ có thêm đặc trưng tần số có tổng
quát hoá tốt hơn RGB thuần khi đổi bộ dữ liệu và đổi camera không, và giữ được bao nhiêu khi chạy
INT8 trên thiết bị biên?*

---

## 2. Phân rã công việc

| ID | Việc | Đầu ra | Phụ thuộc | Mốc |
|---|---|---|---|---|
| L0 | Chạy thử MiniFASNet (Silent-Face) với webcam, ảnh in, điện thoại | Bảng chặn/lọt theo loại tấn công, 1 trang nhận xét | — | trước 12/12 |
| L1 | Pipeline dữ liệu: manifest hợp nhất + cắt mặt + cache crop | `train/prepare.py`, `manifest_*.csv`, `splits/` | CSV của Thịnh, detector của Chiến (có phương án tạm) | M1 |
| L2 | Mô-đun suy luận ONNX + đăng ký `REGISTRY` + test | `minifasnet.py`, `onnx_fas.py`, test | — | M1 |
| L3 | Baseline EfficientNet-B0 RGB trên CelebA-Spoof | `train/train.py`, trọng số, ONNX | L1, GPU | M1 |
| L4 | Giao thức đánh giá P1, P2 (mục 6) | Dòng trong `results.csv`, ngưỡng `tau_L` | L1, L2, bộ tự thu mini | M1 |
| L5 | Kiểm tra khả năng xuất ONNX/INT8 của nhánh tần số (trước khi huấn luyện) | Ghi chú: toán tử nào chuyển được | — | M1 |
| L6 | Mô hình đề xuất RGB + tần số | Mô hình C, so với B | L3, L5 | M2 |
| L7 | Đánh giá chéo bộ dữ liệu (P2, P3 nếu có EULA) | Bảng cross-dataset | EULA | M2 |
| L8 | Phân bố `s_L`, đề xuất vùng xám `delta_L` | Biểu đồ + giá trị gửi Dương | L4 | M2 |
| L9 | Lượng tử hoá INT8, đo trên thiết bị (P4) | Bảng FP32 vs INT8, server vs biên | L6, thiết bị | M3 |
| L10 | Ablation: số khung, `fas_scale`, loại tấn công, biểu diễn tần số | Bảng ablation | L6 | M3 |
| L11 | (tuỳ chọn, H2) Kịch bản S8: deepfake phát lại | Kết quả S8 | L6, dữ liệu deepfake | M3 |
| L12 | Viết phần FAS cho báo cáo / bài báo | Chương phương pháp + thí nghiệm | tất cả | M3 |

**Đường găng:** L1 → L3 → L4 → L6 → L7. Dữ liệu và giao thức đánh giá là nút thắt, không phải
mô hình.

**Phụ thuộc người khác và phương án tạm:**
- *Detector (Chiến):* chưa có thì dùng tạm SCRFD của InsightFace trong script chuẩn bị dữ liệu,
  **đúng mô hình mà Chiến sẽ dùng lúc chạy**, để crop lúc huấn luyện khớp crop lúc suy luận.
- *CSV nhãn (Thịnh):* Huy tự viết bộ chuyển cho CelebA-Spoof nếu cần (thuộc `train/`), giữ đúng
  định dạng `path,label[,attack_type][,identity]`.
- *Chia tập:* `data/make_splits.py` hiện chỉ chia một thư mục (`live/`). Bộ tự thu có
  `live/ print/ replay/` theo danh tính, nên phải chia **danh sách danh tính chung** rồi áp cho cả
  ba thư mục (nhờ Thịnh bổ sung hoặc làm trong `prepare.py`).

---

## 3. Cơ sở khoa học

### 3.1 Tấn công để lại dấu vết gì

Một ảnh giả là kết quả của **hai lần thu nhận**: khuôn mặt được chụp lần một, in hoặc hiển thị
lên vật mang (giấy, màn hình), rồi camera hệ thống chụp lại lần hai. Mỗi khâu để lại dấu vết.

| Tấn công | Dấu vết vật lý | Miền thể hiện |
|---|---|---|
| Ảnh in | Chấm bán sắc (halftone) của máy in; mất kết cấu da; dải màu hẹp hơn (gamut máy in); phản xạ khuếch tán của giấy; mép giấy, nếp uốn | Tần số cao (halftone), màu sắc, hình học |
| Phát lại trên màn hình | **Vân moiré** do lưới điểm ảnh màn hình và lưới cảm biến camera giao thoa (aliasing); phản xạ gương; viền màn hình; gamma và độ sáng khác; nén video hai lần | Tần số cao, đỉnh phổ đặc trưng; màu sắc |
| Video deepfake phát lại | Dấu vết replay ở trên + dấu vết tổng hợp (ranh giới trộn, bất nhất thời gian) | Như replay + dấu vết deepfake |

Wen, Han và Jain (2015) gom các biến dạng này thành phân tích biến dạng ảnh (IDA): phản xạ gương,
độ mờ, mômen màu, độ đa dạng màu. Patel, Han và Jain (2015) dùng riêng vân moiré để phát hiện
video phát lại. **Hệ quả cho thiết kế:** nhiều dấu vết nằm ở **tần số cao** và **màu sắc**, đúng
những thứ mạng CNN huấn luyện trên RGB dễ bỏ qua khi tối ưu cho bộ dữ liệu nguồn.

### 3.2 Tiến hoá phương pháp

1. **Đặc trưng thủ công:** LBP trên kết cấu; phân tích kết cấu màu trong HSV/YCbCr (Boulkenafet
   và cộng sự, 2016); IDA (Wen và cộng sự, 2015). Nhẹ, dễ giải thích, nhưng kém khi đổi điều kiện.
2. **CNN phân loại nhị phân:** chính xác cao trong cùng bộ dữ liệu, nhưng học **đường tắt**
   (nền, ánh sáng, đặc điểm thiết bị thu) nên tụt mạnh khi đổi bộ dữ liệu.
3. **Giám sát phụ trợ dạng điểm ảnh:** bản đồ độ sâu + rPPG (Liu, Jourabloo, Liu, 2018); nhị phân
   theo từng điểm ảnh, DeepPixBiS (George và Marcel, 2019). Ý tưởng: buộc mô hình nhìn mọi vùng
   chứ không chỉ một manh mối.
4. **Toán tử tích chập vi sai trung tâm (CDC, Yu và cộng sự, 2020):** kết hợp tích chập thường với
   gradient cục bộ để bắt chi tiết kết cấu mảnh:
   `y(p0) = θ · Σ w(pn)·(x(p0+pn) − x(p0)) + (1 − θ) · Σ w(pn)·x(p0+pn)`.
   Hiệu quả nhưng toán tử tuỳ biến, khó tối ưu trên thiết bị biên.
5. **MiniFASNet (Silent-Face, minivision):** mạng rất nhẹ, đầu vào nhỏ (80×80), dùng nhiều tỉ lệ
   cắt mặt, có giám sát phụ trợ bằng phổ Fourier. Là mã nguồn mở, không phải bài báo có bình duyệt,
   nên dùng làm **baseline triển khai**, không dùng làm đối chứng học thuật chính.
6. **Tổng quát hoá miền (domain generalization):** MADDG (Shao và cộng sự, 2019) đưa ra giao thức
   O&C&I&M (huấn luyện 3 bộ, thử bộ thứ 4). SSDG (Jia và cộng sự, 2020): gom đặc trưng người thật
   của mọi miền lại gần nhau, để đặc trưng tấn công phân tán. SSAN (Wang và cộng sự, 2022): tách
   nội dung và phong cách.
7. **Mô hình nền tảng:** FLIP (Srivatsan và cộng sự, 2023) dùng CLIP, tổng quát hoá tốt nhưng
   nặng; chỉ chạy đối chứng trên máy chủ.
8. **Hợp nhất tấn công vật lý và số:** Fang và cộng sự (2024), bộ UniAttackData; là cơ sở cho H2.

**Vị trí của đề tài:** nằm giữa (2) và (6): giữ backbone nhẹ của (2) để chạy trên biên, thêm
thiên lệch quy nạp về tần số (gần (4), (5)) để cải thiện tổng quát hoá như (6), nhưng không thêm
chi phí suy luận đáng kể.

### 3.3 Vì sao đặc trưng tần số có thể giúp tổng quát hoá (và khi nào không)

**Giả thuyết:** CNN trên RGB học nhiều thông tin tần số thấp (ngữ nghĩa, ánh sáng, nền), vốn thay
đổi mạnh giữa các bộ dữ liệu. Dấu vết in/phát lại (halftone, moiré, nhiễu tái chụp) nằm ở tần số
cao và **phụ thuộc vào cơ chế vật lý** hơn là vào bộ dữ liệu, nên một nhánh nhìn thẳng vào tần số
cao có thể ổn định hơn khi đổi miền.

**Phản giả thuyết, cũng phải kiểm chứng:** tần số cao bị phá bởi nén JPEG/H.264, mờ chuyển động,
độ phân giải thấp và bộ lọc khử nhiễu của từng camera. Khi đổi camera, nhánh tần số có thể **kém
ổn định hơn** RGB. Đây chính là điều câu hỏi nghiên cứu cần trả lời; kết quả âm tính cũng có giá
trị nếu được phân tích kỹ.

**Các biểu diễn tần số ứng viên:**

| Biểu diễn | Cách tính | Ưu | Lưu ý |
|---|---|---|---|
| SRM (Fridrich và Kodovsky, 2012) | 3 bộ lọc thông cao cố định 5×5, lấy phần dư nhiễu | Đã chứng minh trong pháp y ảnh (Zhou và cộng sự, 2018) và trong bài deepfake của nhóm | Biên độ phần dư nhỏ, nhạy với lượng tử hoá |
| DWT Haar | Tách LL, LH, HL, HH; giữ dải cao | Moiré và halftone hiện rõ ở dải cao; rẻ | Mỗi mức giảm độ phân giải một nửa |
| Phổ FFT | Biên độ phổ log | Moiré tạo đỉnh phổ rõ; MiniFASNet dùng làm giám sát phụ trợ | FFT khó chạy trên NPU; nên dùng làm **nhãn phụ lúc huấn luyện**, không đưa vào suy luận |

**Quyết định kỹ thuật quan trọng:** cài SRM và DWT Haar dưới dạng **`Conv2d` có trọng số cố
định** (Haar = tích chập 2×2 bước 2). Như vậy mô hình chỉ gồm toán tử chuẩn, xuất được ONNX,
TensorRT, Hailo. Đây là việc L5, phải kiểm tra trước khi đầu tư huấn luyện.

### 3.4 Kỹ thuật huấn luyện mang từ bài deepfake sang

- **Tăng cường tổng hợp tấn công (tương tự SBI, Shiohara và Yamasaki, 2022):** SBI tạo ảnh giả từ
  ảnh thật bằng cách tự trộn. Với FAS, tạo *tấn công giả lập* từ ảnh thật: chồng lưới sin tạo
  moiré, mô phỏng halftone, đổi gamma và dải màu, thêm vệt phản xạ, nén lại JPEG. Tăng đa dạng tấn
  công mà không cần thêm dữ liệu. **Rủi ro:** mô hình học thuộc dấu vết giả lập; luôn đánh giá
  trên tấn công thật.
- **EMA trọng số** (trung bình động của trọng số, như mean teacher của Tarvainen và Valpola, 2017):
  ổn định huấn luyện, thường cải thiện tổng quát hoá; chi phí gần như bằng không.
- **Đánh giá chéo bộ dữ liệu** như quy trình đã làm với deepfake.

### 3.5 Gộp nhiều khung

Gộp N khung (trung bình logit rồi sigmoid, hoặc trung vị) giảm phương sai của điểm. Các khung liên
tiếp tương quan mạnh nên lợi ích thấp hơn N mẫu độc lập; trung vị bền hơn khi vài khung bị mờ.
Phương pháp theo thời gian (nháy mắt, rPPG, H3) **yếu trước video phát lại** vì video vẫn có chuyển
động và có thể có cả tín hiệu rPPG; chỉ dùng như lớp bổ sung.

### 3.6 Chỉ số và thống kê

- **APCER** tính riêng từng loại PAI, báo **APCER_max** (loại tệ nhất); **BPCER**; **ACER** =
  (APCER_max + BPCER)/2 như `eval/metrics.py`. ACER phổ biến trong benchmark (OULU-NPU), nhưng nên
  báo kèm APCER và BPCER riêng vì tiêu chuẩn ISO ưu tiên báo tách (cần kiểm tra lại bản ISO/IEC
  30107-3 hiện hành).
- **HTER, AUC** cho đánh giá chéo. HTER phải dùng **ngưỡng chọn trên tập val của miền nguồn**;
  chọn ngưỡng trên tập test là rò rỉ.
- **Điểm vận hành:** BPCER khi APCER = 1%, 5% (hoặc ngược lại) có ý nghĩa thực tế hơn một con số
  ACER.
- **Cỡ mẫu và khoảng tin cậy:** 0 lỗi trên n lần thử độc lập cho cận trên 95% ≈ 3/n (quy tắc số 3).
  Muốn khẳng định APCER ≤ 5% cần ít nhất ~60 lần tấn công **độc lập** mỗi loại. Các lần thử của
  cùng một người, cùng một thiết bị tấn công tương quan với nhau, nên dùng **bootstrap theo người**
  để tính khoảng tin cậy, và **bootstrap cặp** khi so hai mô hình.

### 3.7 Triển khai trên thiết bị biên

- **Lượng tử hoá sau huấn luyện (PTQ) INT8**, hiệu chỉnh bằng vài trăm ảnh thật **từ camera của hệ
  thống**. Đặc trưng tần số cao có biên độ nhỏ nên dễ bị lượng tử hoá xoá mất; nếu tụt nhiều, thử
  giữ nhánh SRM/DWT ở FP16 hoặc huấn luyện có lượng tử hoá (QAT).
- **Toán tử:** depthwise conv, SiLU (EfficientNet), hard-swish (MobileNetV3) nhìn chung được
  TensorRT và Hailo hỗ trợ, nhưng phải thử thật (rủi ro Cao trong plan).
- **Tiền xử lý thống nhất:** cùng detector, cùng `Cropper.crop_fas`, cùng thứ tự kênh và chuẩn hoá
  ở mọi nơi. Đây là lỗi nhóm đã gặp khi đưa mô hình deepfake lên Pi 4.

---

## 4. Thiết kế pipeline

### 4.1 Pipeline dữ liệu (offline, trong `train/`)

```mermaid
flowchart LR
    RAW[Dữ liệu gốc<br/>CelebA-Spoof, tự thu,<br/>Replay/OULU/MSU] --> CONV[Bộ chuyển nhãn<br/>từng bộ dữ liệu]
    CONV --> MAN[manifest.csv hợp nhất]
    MAN --> SPLIT[Chia theo danh tính<br/>splits/*.txt]
    SPLIT --> DET[Detector giống lúc chạy<br/>SCRFD]
    DET --> CROP[Cropper.crop_fas<br/>fas_scale, fas_size]
    CROP --> CACHE[(Cache crop PNG<br/>+ manifest_crops.csv)]
```

**Lược đồ manifest hợp nhất:**

| Cột | Ý nghĩa |
|---|---|
| `path` | Đường dẫn ảnh/khung hình gốc (tương đối so với gốc dữ liệu) |
| `label` | 1 = thật, 0 = tấn công (giống `eval/`) |
| `attack_type` | `live`, `print`, `replay`, `mask`, `deepfake_replay`, … |
| `identity` | Mã danh tính, để chia tập theo người |
| `dataset` | `celeba_spoof`, `self`, `replay_attack`, … |
| `capture_device` | Camera thu (để phân tích theo thiết bị) |
| `pai_device` | Thiết bị tấn công (máy in, điện thoại, laptop) nếu có |
| `split` | `train` / `val` / `test` |

**Quy tắc:**
- Bộ video: lấy k khung đều theo thời gian (ví dụ 10/video), không lấy mọi khung để tránh dữ liệu
  trùng lặp.
- Lưu crop dạng PNG (không nén mất mát) để không thêm dấu vết JPEG lạ vào dữ liệu.
- Ảnh không tìm thấy mặt thì ghi lại (`n_skipped`), không âm thầm bỏ.
- Loại khỏi tập huấn luyện các tấn công ngoài phạm vi (mặt nạ 3D trong CelebA-Spoof) hoặc giữ
  nhưng báo cáo tách riêng; chốt một cách và ghi vào báo cáo.

### 4.2 Mô hình

```mermaid
flowchart LR
    X[crop_fas<br/>RGB 224×224] --> RGB[EfficientNet-B0<br/>nhánh RGB]
    X --> HF[Conv cố định<br/>SRM 3 kênh + Haar dải cao]
    HF --> FB[CNN nhẹ<br/>nhánh tần số]
    RGB --> F[Ghép đặc trưng]
    FB --> F
    F --> H[FC → logit]
    H --> P[sigmoid → p_live]
```

| Mô hình | Mô tả | Vai trò |
|---|---|---|
| A | MiniFASNet có sẵn, chỉ suy luận | Baseline triển khai |
| B | EfficientNet-B0, chỉ RGB, BCE | Baseline học thuật, đối chứng trực tiếp cho câu hỏi nghiên cứu |
| C1 | B + nhánh tần số, **ghép sớm** (nối kênh tần số vào đầu vào) | Rẻ nhất |
| C2 | B + nhánh tần số riêng, **ghép muộn** (như sơ đồ) | Mô hình đề xuất chính |
| D | CDCN, FLIP (nếu có thời gian) | Đối chứng nặng trên máy chủ |

**Huấn luyện (giống nhau cho B và C để so sánh công bằng):** khởi tạo ImageNet; AdamW,
lr 1e-4 đến 3e-4, cosine; 10–20 epoch; EMA; lấy mẫu cân bằng thật/giả; augment thực tế (màu, mờ,
nhiễu, nén JPEG, lệch tỉ lệ cắt) cộng augment tấn công giả lập (mục 3.4, chỉ ở thí nghiệm ablation
riêng). Mỗi cấu hình chạy **3 seed**, báo trung bình ± độ lệch chuẩn. Chọn checkpoint theo AUC
trên val của miền nguồn, không theo test.

### 4.3 Mô-đun suy luận (runtime, trong `faceguard/models/liveness/`)

```mermaid
flowchart LR
    C[N crop BGR uint8] --> PRE[resize · BGR→RGB<br/>· chuẩn hoá]
    PRE --> B[Batch N]
    B --> ORT[ONNX Runtime]
    ORT --> L[N logit]
    L --> AGG[Gộp: mean logit<br/>hoặc trung vị]
    AGG --> S[sigmoid → s_L]
```

- Một lớp chung `OnnxFas` (tham số: `weights`, `input_size`, `mean`, `std`, `channel_order`,
  `agg`) dùng cho cả B, C; MiniFASNet có thể cần lớp riêng vì tiền xử lý khác.
- Thuộc tính `version` ghi tên mô hình và mã băm trọng số, được ghi vào `Event.model_versions`.
- Mọi tham số nằm trong mục `liveness` của config; `fas_scale` nằm ở mục `cropper`.
- Test: đầu ra là `float` trong [0, 1]; một khung và N khung đều chạy; ảnh đen/trắng không làm sập.

### 4.4 Pipeline đánh giá

Dùng `eval/run_fas_eval.py` có sẵn (chọn ngưỡng theo BPCER trên val, ghi `results.csv`). Bổ sung
dần, không sửa hành vi cũ khi chưa hỏi Dương:
- Đầu vào là crop đã cache (bỏ qua detector) để đánh giá nhanh và tách biệt khỏi detector.
- Khoảng tin cậy bootstrap theo `identity`.
- Đánh giá theo lượt (N khung gộp) bên cạnh theo khung.

---

## 5. Câu hỏi nghiên cứu và giả thuyết

| RQ | Câu hỏi | Giả thuyết | So sánh |
|---|---|---|---|
| RQ1 | Nhánh tần số có cải thiện tổng quát hoá chéo miền? | C2 có HTER thấp hơn B trên P2 và P3, chênh lệch vượt khoảng tin cậy | B vs C1 vs C2 |
| RQ2 | Biểu diễn tần số nào tốt nhất? | SRM + Haar tốt hơn từng loại riêng; FFT chỉ có ích ở dạng nhãn phụ | C2 với SRM, Haar, cả hai, + nhãn phụ FFT |
| RQ3 | Tăng cường tấn công giả lập có giúp? | Giảm APCER replay khi đổi miền, không tăng BPCER | B, C2 có/không augment giả lập |
| RQ4 | INT8 làm mất bao nhiêu? | Nhánh tần số tụt nhiều hơn nhánh RGB khi INT8 | FP32 vs INT8 cho B và C2, server vs biên |
| RQ5 (H2) | Có chặn được deepfake phát lại? | Như replay thường; mô hình deepfake của nhóm thêm được ít | S8 với C2, có/không ghép mô hình deepfake |

---

## 6. Giao thức đánh giá

| Mã | Huấn luyện | Kiểm thử | Mục đích | Điều kiện |
|---|---|---|---|---|
| P1 | CelebA-Spoof train | CelebA-Spoof test | Kiểm tra cài đặt đúng (trong miền) | Có ngay |
| P2 | CelebA-Spoof | **Bộ tự thu** (camera của hệ thống) | **Kết luận chính**: chéo bộ dữ liệu + chéo camera | Quay bộ tự thu |
| P3 | O&C&I&M bỏ một (hoặc tập con có được) | Bộ còn lại | So được với các bài đã công bố | EULA |
| P4 | Mô hình P2 | Như P2, FP32 vs INT8, server vs biên | H4 | Thiết bị biên |

Bộ tự thu: chia theo **người**; phần thật của một số người dùng làm val/hiệu chỉnh (ngưỡng, INT8),
phần còn lại làm test. Không bao giờ chọn ngưỡng trên dữ liệu test.

---

## 7. Lộ trình

| Thời gian | Việc | Kết quả kiểm tra được |
|---|---|---|
| đến 12/12 | L0; hỏi giảng viên ký EULA | 1 trang nhận xét MiniFASNet |
| Tuần 1 | L1 (manifest + crop CelebA-Spoof tập con), L2, L5; cả nhóm quay bộ tự thu mini | `run.py` chạy với MiniFASNet thật; ghi chú xuất ONNX của SRM/Haar |
| Tuần 2 | L3 (EfficientNet-B0), L4 với P1, P2 | 2–3 dòng trong `results.csv` |
| Tuần 3 | Báo cáo baseline, đề xuất `tau_L`; xuất ONNX | Bảng baseline gửi nhóm |
| Tuần 4–6 (M2) | L6, L7, L8; RQ1–RQ3 | Bảng B vs C, 3 seed, có khoảng tin cậy |
| Tuần 7+ (M3) | L9, L10, (L11), L12 | Bảng INT8/biên, ablation, bản thảo |

---

## 8. Rủi ro riêng của mảng

| Rủi ro | Dấu hiệu sớm | Xử lý |
|---|---|---|
| Học đường tắt (nền, thiết bị) | P1 rất cao, P2 rất thấp | Thử `fas_scale` nhỏ hơn; Grad-CAM để xem mô hình nhìn đâu; augment nền |
| Lệch tiền xử lý train/runtime | Điểm trên cùng ảnh khác nhau giữa script train và `run.py` | Dùng chung `Cropper`, một hàm tiền xử lý, test so khớp |
| Nhánh tần số không thắng | RQ1 âm tính | Vẫn báo cáo; phân tích theo loại tấn công và camera; chuyển trọng tâm sang RQ3/RQ4 |
| Không có EULA kịp | Chưa có phản hồi sau 3 tuần | P2 làm chính, ghi rõ giới hạn; thêm bộ tự thu đa camera |
| Thiếu GPU | Một epoch > vài giờ | Tập con CelebA-Spoof; crop nhỏ hơn; GPU PC Khoa hoặc Colab |
| Replay màn hình đẹp lọt | APCER replay cao trên S5, S6 | Ghi rõ giới hạn; đề xuất NoIR như phần mở rộng, báo RGB riêng |
| Bộ tự thu quá nhỏ | Khoảng tin cậy rộng | Tăng số lượt độc lập mỗi người, nhiều thiết bị tấn công |

---

## 9. Tài liệu tham khảo (cần kiểm tra lại)

- Z. Yu và cộng sự, *Deep Learning for Face Anti-Spoofing: A Survey*, IEEE TPAMI 2022 (arXiv 2106.14948).
- ISO/IEC 30107-3, *Biometric presentation attack detection — Part 3: Testing and reporting*.
- D. Wen, H. Han, A. K. Jain, *Face Spoof Detection with Image Distortion Analysis*, IEEE TIFS 2015 (MSU-MFSD).
- K. Patel, H. Han, A. K. Jain, *Live face video vs. spoof face video: Use of moiré patterns to detect replay video attacks*, ICB 2015.
- Z. Boulkenafet, J. Komulainen, A. Hadid, *Face Spoofing Detection Using Colour Texture Analysis*, IEEE TIFS 2016.
- Y. Liu, A. Jourabloo, X. Liu, *Learning Deep Models for Face Anti-Spoofing: Binary or Auxiliary Supervision*, CVPR 2018 (SiW).
- A. George, S. Marcel, *Deep Pixel-wise Binary Supervision for Face Presentation Attack Detection*, ICB 2019.
- R. Shao và cộng sự, *Multi-adversarial Discriminative Deep Domain Generalization for Face Presentation Attack Detection*, CVPR 2019 (giao thức O&C&I&M).
- Z. Yu và cộng sự, *Searching Central Difference Convolutional Networks for Face Anti-Spoofing*, CVPR 2020 (CDCN).
- Y. Jia và cộng sự, *Single-Side Domain Generalization for Face Anti-Spoofing*, CVPR 2020 (SSDG).
- Y. Zhang và cộng sự, *CelebA-Spoof: Large-Scale Face Anti-Spoofing Dataset with Rich Annotations*, ECCV 2020.
- Z. Wang và cộng sự, *Domain Generalization via Shuffled Style Assembly for Face Anti-Spoofing*, CVPR 2022 (SSAN).
- K. Srivatsan, M. Naseer, K. Nandakumar, *FLIP: Cross-domain Face Anti-spoofing with Language Guidance*, ICCV 2023.
- H. Fang và cộng sự, *Unified Physical-Digital Face Attack Detection*, IJCAI 2024.
- J. Fridrich, J. Kodovsky, *Rich Models for Steganalysis of Digital Images*, IEEE TIFS 2012 (SRM).
- P. Zhou và cộng sự, *Learning Rich Features for Image Manipulation Detection*, CVPR 2018.
- Y. Qian và cộng sự, *Thinking in Frequency: Face Forgery Detection by Mining Frequency-aware Clues*, ECCV 2020 (F3-Net).
- K. Shiohara, T. Yamasaki, *Detecting Deepfakes with Self-Blended Images*, CVPR 2022 (SBI).
- A. Tarvainen, H. Valpola, *Mean teachers are better role models*, NeurIPS 2017 (EMA).
- M. Tan, Q. Le, *EfficientNet*, ICML 2019; A. Howard và cộng sự, *Searching for MobileNetV3*, ICCV 2019.
- Silent-Face-Anti-Spoofing (MiniFASNet), minivision-ai, GitHub (mã nguồn mở, không có bài báo).

---

## 10. Cần chốt với nhóm

- [ ] RQ1 là câu hỏi chính; RQ5 (H2) có làm không.
- [ ] P2 (CelebA-Spoof → bộ tự thu) là giao thức kết luận chính.
- [ ] Detector dùng trong chuẩn bị dữ liệu (cùng mô hình với Chiến).
- [ ] `fas_size` và `fas_scale` mặc định cho mô hình B, C (224, 2.0?) và cho MiniFASNet.
- [ ] Số người, số lượt và thiết bị tấn công của bộ tự thu (đủ cho khoảng tin cậy, mục 3.6).
- [ ] GPU dùng để huấn luyện.
