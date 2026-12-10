# Danh sách việc (task)

Quy ước: mỗi việc = một nhánh `feat/<phần>-<mô tả>` + một PR (xem [CONTRIBUTING.md](../CONTRIBUTING.md)).
Mỗi thành viên chỉ sửa thư mục của mình; muốn đổi hợp đồng (`core/interfaces.py`) hoặc API thì báo Dương.
Có thể chép từng mục sang GitHub Issue (mẫu `task`).

Mốc gợi ý: **M1** mô hình đơn lẻ chạy được và có số liệu · **M2** ghép vào pipeline · **M3** thí nghiệm và viết báo cáo.

## Dương — core, eval, run.py (đã dựng xong khung)

- [x] `interfaces`, `pipeline` (máy trạng thái), `decision`, `events` + 3 sink, `registry`, `timing`
- [x] `run.py`, `sources.py` (webcam, video, thư mục ảnh, synthetic), `scripts/enroll.py`
- [x] `eval/metrics.py`, `run_fas_eval.py`, `run_recog_eval.py`, `results.csv`
- [x] Gửi lại sự kiện trong `outbox.jsonl` (`HttpSink.flush_outbox`, `scripts/replay_outbox.py`, tự chạy khi `run.py` khởi động)
- [x] Kiểm tra config lúc nạp (`validate_config`)
- [ ] **M2** Nối model thật: sau khi Chiến/Huy có `REGISTRY` mới, chạy thử `run.py` với video thật, đo độ trễ từng khâu trên thiết bị đích.
- [ ] **M2** Chọn ngưỡng `tau_L`, `tau_ID`, `delta_*` trên tập validation bằng `choose_threshold` (BPCER/FAR mục tiêu); ghi vào config.
- [ ] **M3** Giao thức đánh giá chung (CSV mẫu, tập test cố định) và bảng tổng hợp kết quả từ `results.csv`.
- [ ] **M3** Thí nghiệm hệ thống: đo end-to-end FAR/FRR/APCER khi ghép liveness + recognition; ảnh hưởng của `n_frames`.

## Chiến — `models/detection`, `models/recognition`

- [ ] **M1** Detector thật (SCRFD/RetinaFace ONNX) trả `Face` đúng hợp đồng (bbox float32 `(4,)`, kps float32 `(5,2)` thứ tự InsightFace). Thêm vào `detection.REGISTRY`; test shape/kiểu như `tests/test_interfaces.py`.
- [ ] **M1** Recognizer thật (ArcFace ONNX): `embed(112x112 BGR) -> float32 (512,)` chuẩn hoá L2. Thêm vào `recognition.REGISTRY`.
- [ ] **M1** Đánh giá nhận diện: `python -m eval.run_recog_eval ...` trên tập test, ghi EER, TAR@FAR=1e-2/1e-3 vào `results.csv`.
- [ ] **M2** `BasicQuality`: thêm kiểm tra góc quay đầu (từ landmark), che mặt; chỉnh ngưỡng trong config; kiểm chứng quality lọc đúng trên video thật.
- [ ] **M2** Tối ưu `InMemoryGallery` khi nhiều người (ma trận gộp / ANN) — không đổi hợp đồng.
- [ ] **M3** So sánh ≥ 2 mô hình nhận diện (độ chính xác vs độ trễ CPU).

Điều kiện hoàn thành chung: `pytest` qua, không commit trọng số, mô hình nạp từ đường dẫn trong config.

## Huy — `models/liveness`

- [ ] **M1** Baseline liveness (ví dụ MobileNetV3/ResNet nhỏ) huấn luyện trong `models/liveness/train/`, xuất ONNX; lớp `score(crops) -> float [0,1]` (1 = thật), gộp nhiều khung. Đăng ký vào `liveness.REGISTRY`.
- [ ] **M1** Đánh giá: `python -m eval.run_fas_eval ... --val-csv ... --target-bpcer 0.05`; ghi APCER từng loại tấn công, APCER_max, BPCER, ACER, AUC.
- [ ] **M2** Đánh giá chéo bộ dữ liệu (train CelebA-Spoof → test dữ liệu tự thu) để đo khả năng tổng quát hoá.
- [ ] **M2** Ước lượng vùng xám: phân bố `s_L` của người thật/tấn công để gợi ý `delta_L` cho Dương.
- [ ] **M3** Ablation: số khung gộp, tỉ lệ `fas_scale`, loại tấn công (in, replay, deepfake).

## Duy — `server/`

- [ ] **M1** `POST /users/{id}/faces`: nhận vector 512-d + `model_version`, lưu `face_templates` (float32 bytes), trả id; kiểm tra độ dài, 404 nếu chưa có user. Bỏ 501.
- [ ] **M1** Alembic thay `create_all`; chạy được trên SQLite và PostgreSQL (`docker-compose.yml`, cần `psycopg[binary]`).
- [ ] **M2** Xác thực thiết bị (API key theo `device_id` qua biến môi trường) cho `POST /events`.
- [ ] **M2** Hàng đợi `REVIEW`: `GET /events?needs_review=true`, `POST /events/{id}/review` (duyệt/từ chối, ghi người duyệt). **Báo Dương trước khi đổi API/schema.**
- [ ] **M3** Tìm kiếm 1:N bằng pgvector phía máy chủ (tuỳ chọn); thống kê `GET /stats` (số sự kiện theo quyết định theo ngày).

Mọi đổi API cần Dương duyệt; giữ `Event` import từ `faceguard.core.events`.

## Thịnh — `web/`, `data/`

- [ ] **M1** `npm install` và build thử khung web (`web/`), sửa lỗi nếu có; thêm lọc theo thời gian/quyết định, phân trang (`total`, `limit`, `offset`).
- [ ] **M1** Script chuyển nhãn từng bộ dữ liệu (CelebA-Spoof, Celeb-DF, FF++, tự thu) sang CSV `path,label[,attack_type][,identity]` (label 1 = thật) trong `data/`.
- [ ] **M1** Chia tập bằng `data/make_splits.py` trên danh sách danh tính chung; commit `splits/*.txt` (không commit ảnh).
- [ ] **M2** Trang người dùng (`GET/POST /users`) và màn hình duyệt `needs_review`.
- [ ] **M2** Kế hoạch và quy trình thu dữ liệu tự thu (`live/print/replay`), có chấp thuận của người tham gia; ghi vào `data/README.md`.
- [ ] **M3** Bảng điều khiển: biểu đồ số sự kiện theo ngày/quyết định.
