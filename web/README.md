# Web quản trị (Thịnh)

Khung Vite + React + TypeScript tối giản: một trang bảng sự kiện, gọi `GET /events`.

```powershell
cd web
npm install
npm run dev        # http://localhost:5173
```

Máy chủ chạy ở `http://127.0.0.1:8000` (xem README gốc). Đổi địa chỉ bằng biến môi trường
`VITE_API_URL` (ví dụ file `web/.env.local`: `VITE_API_URL=http://127.0.0.1:8000`).

Việc của Thịnh (TODO):
- Lọc theo thời gian / quyết định (API đã hỗ trợ `since`, `until`, `decision`).
- Phân trang (`limit`, `offset`; `total` có trong phản hồi).
- Trang quản lý người dùng (`GET/POST /users`), hàng đợi `needs_review`.

Lưu ý: khung này chưa được cài đặt/biên dịch thử trong repo gốc (chưa chạy `npm install`).
Không commit `node_modules/`.
