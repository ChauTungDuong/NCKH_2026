# FaceGuard

Hệ thống nhận diện khuôn mặt kiểm soát vào ra **có chống giả mạo (face anti-spoofing)** — đề tài
nghiên cứu khoa học của nhóm 5 người.

Repo là **khung dự án**: chạy được từ đầu đến cuối ngay bằng các thành phần giả (stub), trên CPU,
không cần GPU, không cần tải dữ liệu hay trọng số. Mỗi thành viên thay dần stub của phần mình bằng
mô hình thật mà không phải sửa phần của người khác.

## Pipeline

```mermaid
flowchart LR
    CAM[Khung hình] --> DET[Phát hiện mặt]
    DET --> Q[Lọc chất lượng]
    Q --> FAS[Chống giả mạo<br/>s_L]
    Q --> REC[Nhận diện<br/>embedding 512-d]
    REC --> M[So khớp 1:N<br/>s_ID]
    FAS --> D{Ra quyết định}
    M --> D
    D --> EV[Event]
    EV --> S[(Máy chủ FastAPI)]
    S --> W[Web quản trị]
```

Thiết bị tại cửa chạy toàn bộ pipeline rồi gửi `Event` lên máy chủ; web quản trị đọc từ máy chủ.
Chi tiết: [docs/architecture.md](docs/architecture.md).

## Cài đặt

Cần Python ≥ 3.10.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,server]"
```

```powershell
git config core.hooksPath .githooks   # chặn dòng Co-Authored-By của AI agent (xem CONTRIBUTING.md)
```

(Linux/macOS: `make setup` làm cả hai bước.)

## Lệnh chạy

```powershell
python run.py --source synthetic --max-frames 300 --no-server   # chạy với khung hình nhân tạo
python run.py --source 0 --display                              # webcam (cần: pip install opencv-python)
python run.py --source video.mp4                                # file video / thư mục ảnh
python scripts/enroll.py --user-id u001 --images thu_muc_anh    # đăng ký người dùng vào gallery
uvicorn server.app:app --reload                                 # máy chủ, http://127.0.0.1:8000/docs
python -m pytest -q                                             # test
python -m ruff check . ; python -m ruff format --check .        # lint
python -m eval.run_fas_eval --csv test.csv --model stub         # đánh giá FAS, ghi results.csv
python -m eval.run_recog_eval --csv test.csv --model stub       # đánh giá nhận diện
```

Gõ `make` cũng được nếu có: `make setup | lint | format | test | run | server`.

Bỏ `--no-server` thì thiết bị gửi sự kiện tới `api_url` trong config; nếu máy chủ tắt, sự kiện được
ghi vào `runs/outbox.jsonl` và được gửi lại tự động ở lần `run.py` kế tiếp (hoặc chạy tay
`python scripts/replay_outbox.py`). Sự kiện bị server từ chối (HTTP 4xx) nằm ở
`runs/outbox.jsonl.rejected`. Config được kiểm tra khi nạp, sai sẽ báo lỗi rõ ràng.

## Cấu trúc thư mục

```
faceguard/
  core/         interfaces, pipeline, decision, events, registry, timing   (Dương)
  models/
    detection/    StubDetector, quality.py, crop.py                          (Chiến)
    recognition/  StubRecognizer, InMemoryGallery                            (Chiến)
    liveness/     StubLiveness, train/                                       (Huy)
  sources.py    nguồn khung hình: webcam, video, thư mục ảnh, synthetic      (Dương)
server/         FastAPI + SQLAlchemy                                         (Duy)
web/            Vite + React + TypeScript                                    (Thịnh)
data/           script dữ liệu (không chứa dữ liệu)                          (Thịnh)
eval/           metrics.py, run_fas_eval.py, run_recog_eval.py, results/     (Dương)
configs/        default.yaml — mọi tham số
scripts/        enroll.py
tests/          pytest
docs/           architecture.md
run.py          chạy pipeline                                                (Dương)
```

## Ai phụ trách phần nào

| Thành viên | Phần phụ trách |
|---|---|
| Dương (trưởng nhóm) | `core/` (interfaces, pipeline, decision, events), `eval/`, `run.py` |
| Chiến | `models/detection`, `models/recognition` |
| Huy | `models/liveness` |
| Duy | `server/` |
| Thịnh | `web/`, `data/` |

Username GitHub xem [.github/CODEOWNERS](.github/CODEOWNERS) (đang là placeholder, cần thay).

## Hợp đồng dữ liệu

Định nghĩa trong [faceguard/core/interfaces.py](faceguard/core/interfaces.py), mọi thành phần phải
tuân theo:

- Ảnh: `np.ndarray` uint8, BGR, shape `(H, W, 3)`.
- `Face`: `bbox` float32 `(4,)` `[x1,y1,x2,y2]` theo pixel khung gốc; `kps` float32 `(5,2)` thứ tự
  InsightFace (mắt trái, mắt phải, mũi, khóe miệng trái, khóe miệng phải); `score`; `track_id`.
- `Cropper.crop_rec` → 112×112 BGR đã căn chỉnh; `crop_fas` → vùng cắt rộng hơn (tỉ lệ trong config).
- `LivenessModel.score(crops) -> float` trong [0, 1] (1 = người thật, đã gộp nhiều khung).
- `Recognizer.embed(aligned) -> float32 (512,)` chuẩn hoá L2.
- `Gallery.search(embedding) -> Match(user_id, score cosine, top_k)`.
- `Decision`: `GRANTED`, `DENIED_SPOOF`, `DENIED_UNKNOWN`, `REVIEW`.

## Cách thay stub bằng mô hình thật

Ví dụ: Huy thêm mô hình chống giả mạo.

1. **Viết lớp** tuân theo Protocol trong `faceguard/models/liveness/my_model.py`:

   ```python
   import numpy as np


   class MyFasModel:
       version = "my-fas-0.1"  # được ghi vào Event.model_versions

       def __init__(self, weights: str = "weights/my_fas.onnx"):
           self.weights = weights  # nạp trọng số ở đây (không commit trọng số)

       def score(self, crops: list[np.ndarray]) -> float:
           # chạy mô hình trên các crop, gộp nhiều khung thành một số trong [0, 1]
           raise NotImplementedError  # 1 = người thật
   ```

2. **Đăng ký**: thêm một dòng vào `REGISTRY` trong `faceguard/models/liveness/__init__.py`:

   ```python
   REGISTRY = {"stub": StubLiveness, "my_fas": MyFasModel}
   ```

3. **Chọn trong config** (`configs/default.yaml`, hoặc bản sao config riêng):

   ```yaml
   liveness: {name: my_fas, weights: weights/my_fas.onnx}
   ```

4. **Kiểm tra**: thêm test shape/kiểu đầu ra như trong `tests/test_interfaces.py`; chạy
   `python run.py --source synthetic --no-server` và
   `python -m eval.run_fas_eval --csv ... --model my_fas`; ghi kết quả vào `eval/results/results.csv`
   (script tự ghi một dòng).
5. Mở PR theo [CONTRIBUTING.md](CONTRIBUTING.md). **Không sửa `core/`** — nếu cần đổi hợp đồng, nhờ
   Dương duyệt.

Detector, quality, cropper, recognizer, gallery làm tương tự với `REGISTRY` của package tương ứng
(`detection.REGISTRY`, `detection.QUALITY_REGISTRY`, `detection.CROPPER_REGISTRY`,
`recognition.REGISTRY`, `recognition.GALLERY_REGISTRY`). Tham số của mô hình đặt cùng mục trong
config; `core/registry.py` truyền chúng vào `__init__` (và truyền `seed` nếu `__init__` nhận `seed`).

## Việc cần làm (TODO theo người)

- **Dương**: sau khi nhóm có mô hình thật, chỉnh ngưỡng `tau_*`, `delta_*` bằng
  `eval.metrics.choose_threshold` trên tập validation.

Danh sách việc chi tiết theo mốc: [docs/tasks.md](docs/tasks.md).
- **Chiến**: detector thật (`models/detection/__init__.py`), bộ lọc chất lượng tốt hơn,
  recognizer thật (`models/recognition/__init__.py`), gallery lớn/ANN nếu cần.
- **Huy**: mô hình liveness thật (`models/liveness/__init__.py`), code huấn luyện trong `train/`.
- **Duy**: `POST /users/{id}/faces` (đang trả 501), migration (Alembic), PostgreSQL + pgvector
  (`docker-compose.yml`), kiểm tra lại các sự kiện `REVIEW` trên máy chủ.
- **Thịnh**: web (lọc, phân trang, hàng đợi `needs_review`), script chuẩn bị dữ liệu và nhãn CSV
  trong `data/`.

Tìm nhanh: `grep -rn "TODO(" --include=*.py --include=*.md --include=*.tsx .`

## Ghi chú

- Không commit dữ liệu, ảnh mặt người thật, trọng số (`.gitignore` đã chặn `data/raw`, `weights/`,
  `*.onnx`, `*.pt`, `*.npz`). Ảnh dùng trong test được sinh bằng numpy.
- Stub `StubRecognizer` cho mọi khuôn mặt cùng một vector gốc (+ nhiễu), nên người đã `enroll` sẽ
  được `GRANTED` khi chạy với stub — để thử toàn bộ luồng.
