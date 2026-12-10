## Mô tả

<!-- Làm gì, vì sao. Liên kết issue nếu có. -->

## Checklist

- [ ] Tuân thủ hợp đồng dữ liệu (`faceguard/core/interfaces.py`: kiểu, shape, BGR, L2-norm…)
- [ ] Không hard-code ngưỡng/đường dẫn/tên mô hình (đã đưa vào `configs/`)
- [ ] `ruff check`, `ruff format --check`, `pytest` đều qua
- [ ] Không commit dữ liệu, ảnh mặt người thật, hay trọng số mô hình
- [ ] Đã cập nhật README/tài liệu phần của mình (nếu có thay đổi)
- [ ] Đã ghi kết quả vào `eval/results/results.csv` (nếu có thí nghiệm)
- [ ] Nếu sửa `core/interfaces.py` hoặc API máy chủ: đã gán trưởng nhóm duyệt
