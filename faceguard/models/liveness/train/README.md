# Huấn luyện mô hình chống giả mạo (Huy)

Thư mục này để trống có chủ đích. Đặt code huấn luyện/đánh giá offline của mô hình liveness ở đây
(dataset, train loop, export ONNX). Quy ước:

- Không commit dữ liệu, trọng số (`*.pt`, `*.onnx`) — xem `.gitignore`.
- Dữ liệu lấy từ Drive chung, cấu trúc xem `data/README.md`.
- Mô hình xuất ra phải khớp hợp đồng `LivenessModel.score(crops) -> float [0, 1]` (1 = người thật).
- Ghi kết quả vào `eval/results/results.csv` bằng `python -m eval.run_fas_eval`.
