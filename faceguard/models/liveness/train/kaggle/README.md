# Huấn luyện trên Kaggle

Notebook: [fas_kaggle.ipynb](fas_kaggle.ipynb). Vào Kaggle → *New Notebook* → *File → Import
Notebook* và tải file này lên.

## Chuẩn bị (một lần)

1. **Accelerator**: GPU (T4 hoặc P100). **Internet: On**. Kaggle có hạn mức GPU theo tuần và giới
   hạn thời gian mỗi phiên: xem trang Kaggle hiện hành, đừng dựa vào con số cũ.
2. **Dữ liệu**: *Add Input* → tìm CelebA-Spoof trong Kaggle Datasets, hoặc tự upload thành Dataset
   private. Bộ dữ liệu rất lớn, nên dùng tập con (`--per-class` trong ô 4).
3. **Cấu trúc thư mục phải khớp** giả định trong
   [../data/celeba_spoof.py](../data/celeba_spoof.py) (`Data/`, `metas/intra_test/*_label.json`,
   `*_BB.txt`). Ô 3 kiểm tra việc này. Nếu khác, **dừng** và sửa bộ chuyển nhãn, đừng đoán.
   Bộ chuyển nhãn tự báo lỗi nếu chỉ số nhãn sai (nhãn "loại tấn công" và nhãn "thật/giả" mâu thuẫn).
4. **Mã nguồn**: ô 1 clone repo. Nếu repo private, lưu `GITHUB_TOKEN` trong *Add-ons → Secrets*
   (không dán token vào notebook). Nhánh `feat/liveness-pipeline` phải đã được push.

## Trình tự

| Ô | Việc | Ghi chú |
|---|---|---|
| 1–2 | Clone, cài thư viện | torch đã có sẵn |
| 3 | Kiểm tra đường dẫn dữ liệu | Sửa `DATA_ROOT` |
| 4–5 | Manifest và cắt mặt | `/kaggle/working` có giới hạn dung lượng: giữ `PER_CLASS` vừa phải |
| 6 | Smoke test 30 bước | Luôn chạy trước khi huấn luyện thật |
| 7 | Huấn luyện | Đổi `CONFIG` (`b_rgb`, `c1_early`, `c2_late`) và `SEED` (0, 1, 2) |
| 8–9 | Xuất ONNX, đánh giá P1 | Kết quả ghi vào `results.csv` |
| 10 | Đóng gói | Tải `fas_outputs.zip` ở tab *Output* |

Mỗi cấu hình × mỗi seed là một lần chạy riêng (đổi `CONFIG`, `SEED`, chạy lại ô 7–10). Phiên bị
ngắt thì mất `/kaggle/working` chưa lưu: sau mỗi lần chạy hãy tải kết quả về hoặc dùng *Save
Version*.

## Sau khi tải về

- Chép dòng mới từ `results.csv` vào `eval/results/results.csv` trong repo (một dòng một thí nghiệm).
- Để `weights/*.onnx` trên Drive chung, **không commit**.
- P2 (đánh giá trên bộ tự thu) làm ở máy local: bộ tự thu chứa ảnh mặt thật, không đưa lên Kaggle
  nếu phiếu đồng ý của người tham gia không cho phép.
