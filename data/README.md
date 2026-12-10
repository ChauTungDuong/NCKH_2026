# Dữ liệu (Thịnh)

Repo này **không chứa dữ liệu**. Dữ liệu nằm trên Drive chung, tải về `data/raw/` (đã có trong
`.gitignore`). Không commit ảnh/video khuôn mặt người thật.

## Cấu trúc thư mục trên Drive chung

```
celeba_spoof/        # CelebA-Spoof: live + nhiều loại tấn công (chống giả mạo)
celebdf_v2/          # Celeb-DF v2 (deepfake video)
ffpp_c23/            # FaceForensics++ (nén c23)
self_collected/
  live/              # người thật, thu bằng thiết bị của nhóm: live/<identity>/*.jpg
  print/             # tấn công ảnh in:        print/<identity>/*.jpg
  replay/            # tấn công phát lại màn hình: replay/<identity>/*.jpg
```

Quy ước: mỗi thư mục con cấp 1 trong `live/`, `print/`, `replay/` là một danh tính.

## Script

| Script | Việc làm |
|---|---|
| `extract_frames.py` | Video → ảnh theo fps cho trước: `python data/extract_frames.py --video a.mp4 --out frames/a --fps 5` |
| `make_splits.py` | Chia train/val/test **theo danh tính** (có seed), ghi `splits/train.txt`, `val.txt`, `test.txt`: `python data/make_splits.py --root data/raw/self_collected/live --out data/splits --seed 0` |

Chia theo danh tính để một người không xuất hiện ở cả train và test (tránh rò rỉ dữ liệu).
Dùng cùng seed và chạy một lần trên danh sách danh tính chung; commit file `splits/*.txt`
(chỉ là danh sách đường dẫn) để cả nhóm dùng cùng một cách chia.

## TODO (Thịnh)
- Script chuyển nhãn các bộ dữ liệu về CSV `path,label[,attack_type][,identity]` cho `eval/run_*_eval.py`
  (label 1 = người thật).
