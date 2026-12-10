# Kiến trúc FaceGuard

## Tổng quan: thiết bị biên + máy chủ

```mermaid
flowchart LR
    subgraph Edge["Thiết bị tại cửa (run.py)"]
        SRC[sources.py<br/>webcam / video / ảnh / synthetic] --> PIPE[Pipeline]
        PIPE --> SINKS[Sinks: Console, Jsonl, Http]
    end
    SINKS -- "POST /events (idempotent theo event_id)" --> API
    SINKS -. "lỗi mạng" .-> OUTBOX[(runs/outbox.jsonl)]
    subgraph Server["Máy chủ (server/)"]
        API[FastAPI] --> DB[(SQLite / PostgreSQL)]
    end
    WEB[Web quản trị] -- "GET /events, /users" --> API
```

- Thiết bị chạy **toàn bộ** pipeline cục bộ (độ trễ thấp, hoạt động khi mất mạng).
- `Event` (pydantic, `faceguard/core/events.py`) là hợp đồng duy nhất giữa thiết bị và máy chủ;
  máy chủ import lại đúng lớp này, không định nghĩa lại.
- Nhiều sink chạy cùng lúc (cấu hình `sinks` trong config). `HttpSink` có timeout ngắn; lỗi thì ghi
  vào `runs/outbox.jsonl`; `HttpSink.flush_outbox()` (gọi lúc `run.py` khởi động hoặc qua
`scripts/replay_outbox.py`) gửi lại. HTTP 4xx là lỗi vĩnh viễn nên chuyển sang `.rejected`. Máy chủ nhận trùng `event_id` thì trả lại bản
  ghi cũ, không tạo bản thứ hai nên gửi lại là an toàn.
- Cơ sở dữ liệu: SQLite mặc định; đặt `DATABASE_URL` để dùng PostgreSQL (`docker-compose.yml` có
  sẵn `pgvector/pgvector`). Bảng: `users`, `face_templates`, `access_events`.

## Các thành phần của pipeline

| Khâu | Protocol | Stub | Người phụ trách |
|---|---|---|---|
| Phát hiện mặt | `Detector.detect` | `StubDetector` | Chiến |
| Lọc chất lượng | `QualityChecker.check` | `BasicQuality` (thật, đơn giản) | Chiến |
| Cắt ảnh | `Cropper.crop_rec / crop_fas` | `Cropper` (thật) | Chiến |
| Chống giả mạo | `LivenessModel.score` | `StubLiveness` | Huy |
| Nhận diện | `Recognizer.embed` | `StubRecognizer` | Chiến |
| So khớp 1:N | `Gallery.add / search` | `InMemoryGallery` (thật) | Chiến |

Các thành phần được tạo theo tên trong config qua `core/registry.py`; thêm mô hình thật = thêm một
mục vào `REGISTRY` của package đó.

## Máy trạng thái một lượt vào cửa

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> COLLECTING: thấy mặt
    COLLECTING --> DECIDED: đủ N khung đạt chất lượng\nhoặc hết timeout (có ≥ min_frames)
    COLLECTING --> IDLE: hết timeout, không đủ khung (không có Event)
    DECIDED --> COOLDOWN: khung kế tiếp
    COOLDOWN --> IDLE: sau cooldown_s giây
```

- **IDLE**: không có mặt. **COLLECTING**: bám mặt lớn nhất (hoặc `track_id` đang theo), mỗi khung
  chạy lọc chất lượng; khung đạt thì cắt `crop_rec` và `crop_fas` và giữ lại.
- **DECIDED**: khung vừa ra quyết định và phát `Event`.
- **COOLDOWN**: bỏ qua mọi khung trong `cooldown_s` giây để một lượt không sinh nhiều sự kiện.
- Thời gian `t` do nơi gọi truyền vào (không đọc đồng hồ trong pipeline) nên test nhanh và lặp lại
  được. N, timeout, cooldown lấy từ mục `pipeline` của config.
- Khi gom đủ khung: `s_L = LivenessModel.score(các crop_fas)`; vector = trung bình các embedding
  `crop_rec` rồi chuẩn hoá L2 lại; `Gallery.search` cho `s_ID`. Thời gian từng khâu (detect,
  quality, liveness, embed, match; trung bình mỗi lần gọi) nằm trong `Event.latency_ms`.

## Luồng quyết định

`core/decision.py` là hàm thuần (không đồng hồ, không I/O).

```mermaid
flowchart TD
    A[s_L] --> B{s_L < tau_L - delta_L ?}
    B -- có --> SPOOF[DENIED_SPOOF]
    B -- không --> C{s_L < tau_L + delta_L ?}
    C -- có, vùng xám --> REVIEW1[REVIEW<br/>needs_review = true]
    C -- không --> D[tính s_ID]
    D --> E{s_ID < tau_ID - delta_ID ?}
    E -- có --> UNK[DENIED_UNKNOWN]
    E -- không --> F{s_ID < tau_ID + delta_ID ?}
    F -- có, vùng xám --> REVIEW2[REVIEW<br/>needs_review = true]
    F -- không --> OK[GRANTED]
```

- Nếu `s_L` thấp rõ rệt (`DENIED_SPOOF`) thì **bỏ qua** nhận diện: `s_identity = null`, `user_id = null`.
- v0 chưa có máy chủ kiểm tra lại: `REVIEW` được xử lý như từ chối nhưng gắn `needs_review = true`
  (TODO Duy: hàng đợi kiểm tra lại trên máy chủ).
- Ngưỡng `tau_*`, `delta_*` đặt trong config; chọn trên tập validation bằng
  `eval.metrics.choose_threshold` (theo BPCER hoặc FAR mục tiêu).
