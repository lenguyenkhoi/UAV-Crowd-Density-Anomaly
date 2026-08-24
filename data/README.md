# Data

Thư mục này chứa dataset thô (`raw/`) và dataset đã tiền xử lý (`processed/`). **Dữ liệu thật
KHÔNG được commit vào git** — xem `.gitignore` ở thư mục gốc. Chỉ các file `.gitkeep` được giữ
lại để git track được cấu trúc thư mục rỗng.

## Nguồn dataset

### VisDrone-DET

- Repo chính thức: https://github.com/VisDrone/VisDrone-Dataset
- 8.629 ảnh (6.471 train / 548 val / 1.610 test-dev), 10 class, ~457.000 bounding box.
- Object thường rất nhỏ và dày đặc — đặc thù của ảnh chụp từ drone ở độ cao lớn.

### DroneCrowd

- Repo chính thức: https://github.com/VisDrone/DroneCrowd
- 112 video clip, 33.600 frame (1920×1080), ~4,8 triệu điểm đầu người được gán nhãn.
- Có bản "challenge subset" nhỏ (~1GB, 82 sequence train / 30 sequence test) — nên tải bản này
  trước để dev/smoke-test. Bản đầy đủ lớn hơn nhiều.

## Giấy phép sử dụng

Cả hai dataset trên do nhóm nghiên cứu VisDrone (AISKYEYE, Thiên Tân) công bố cho mục đích
nghiên cứu học thuật. **Người dùng phải tự kiểm tra license/điều khoản sử dụng hiện tại trên
trang chính thức trước khi dùng ngoài mục đích học tập/nghiên cứu cá nhân.** Dự án này không
đại diện hay xác nhận điều khoản license — chỉ trỏ tới nguồn chính thức.

## Cách tải

Dùng các script trong `scripts/`:

```bash
python scripts/download_visdrone.py --dry-run
python scripts/download_dronecrowd.py --dry-run
```

Các script này KHÔNG tự động tải dữ liệu — chỉ in thông tin nguồn, dung lượng ước tính, và
hướng dẫn tải thủ công (vì nhiều link yêu cầu đăng ký / xác nhận thủ công, và dataset có thể
vài GB).
