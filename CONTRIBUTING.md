# Hướng dẫn đóng góp

## Quy ước code

- Code, tên biến, tên hàm, commit message: **tiếng Anh**. README, CONTRIBUTING, docs: tiếng Việt.
- Python ≥ 3.10, có type hint ở hàm công khai. Giữ code ngắn gọn, dễ đọc; tránh trừu tượng thừa.
- Format và lint bằng ruff (dòng tối đa 100 ký tự):
  `python -m ruff check . ; python -m ruff format .`
- **Tuân theo hợp đồng dữ liệu** trong `faceguard/core/interfaces.py` (kiểu, shape, thứ tự kênh BGR).
- **Không hard-code** ngưỡng, đường dẫn, tên mô hình… — đặt trong `configs/default.yaml`.
- Mỗi thay đổi hành vi cần test (pytest, chạy dưới 30 giây trên CPU, không cần mạng).
- **Không commit** dữ liệu, ảnh mặt người thật, trọng số mô hình (`*.onnx`, `*.pt`, `*.npz`).

## Nhánh

Tạo nhánh từ `main`, đặt tên `feat/<phần>-<mô tả>`:

```
feat/liveness-mobilenet
fix/server-event-timestamp
docs/readme-install
```

`<phần>` là một trong: `core`, `detection`, `recognition`, `liveness`, `server`, `web`, `data`, `eval`.

## Commit — Conventional Commits

`<loại>(<phần>): <mô tả ngắn, tiếng Anh, thì hiện tại>`

| Loại | Dùng khi |
|---|---|
| `feat` | thêm tính năng / mô hình |
| `fix` | sửa lỗi |
| `docs` | chỉ đổi tài liệu |
| `exp` | thí nghiệm, kết quả đánh giá (vd. cập nhật `results.csv`) |
| `refactor` | đổi cấu trúc code, không đổi hành vi |

Ví dụ: `feat(liveness): add MobileNetV3 FAS model`, `exp(eval): log baseline EER on LFW`.

### Dùng AI agent (Claude Code, Codex, Copilot…)

Được dùng, nhưng commit và PR chỉ mang tên **người dùng GitHub** chạy agent: không thêm dòng
`Co-Authored-By: <agent>` hay "Generated with …". Bạn chịu trách nhiệm về code đã commit.
Quy tắc cho agent nằm ở [AGENTS.md](AGENTS.md) (`CLAUDE.md` trỏ tới đó). Hook `.githooks/commit-msg`
chặn các dòng này; bật một lần sau khi clone: `git config core.hooksPath .githooks`
(`make setup` làm giúp).

## Pull request

1. Chạy `ruff check`, `ruff format --check`, `pytest` ở máy mình trước khi mở PR.
2. Điền checklist trong mẫu PR.
3. Cần **1 người duyệt** (CODEOWNERS tự gán).
4. PR sửa `faceguard/core/interfaces.py` hoặc **API của máy chủ** (`server/app.py`, schema `Event`)
   cần **trưởng nhóm (Dương)** duyệt, vì ảnh hưởng đến phần của mọi người. Báo trước cả nhóm khi đổi
   hợp đồng.
5. Kết quả thí nghiệm: ghi vào `eval/results/results.csv` (do `python -m eval.run_*_eval` tự thêm
   một dòng; điền `--author`, `--train-data`, `--test-data`, `--notes`).
