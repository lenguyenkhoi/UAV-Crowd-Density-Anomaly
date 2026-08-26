# UAV-Crowd-Density-Anomaly

Dự án **học tập / nghiên cứu cá nhân** (KHÔNG phải sản phẩm thương mại) về thị giác máy tính
trên ảnh/video chụp từ UAV (drone), gồm 3 thành phần:

1. **Object Detection** (per-frame) — dataset [VisDrone-DET](https://github.com/VisDrone/VisDrone-Dataset)
   (ảnh rời rạc, 10 class: `pedestrian, people, bicycle, car, van, truck, tricycle,
   awning-tricycle, bus, motor`; 8.629 ảnh — 6.471 train / 548 val / 1.610 test-dev;
   ~457.000 bounding box; object thường rất nhỏ và dày đặc).
2. **Crowd Density Estimation** (per-frame) — dataset [DroneCrowd](https://github.com/VisDrone/DroneCrowd)
   (112 video clip, 33.600 frame độ phân giải 1920×1080, ~4,8 triệu điểm đầu người được gán nhãn;
   có bản challenge subset nhỏ ~1GB (82 sequence train / 30 sequence test) và bản đầy đủ lớn hơn nhiều).
3. **Tracking + Anomaly Heuristics** (xử lý video thật sự) — dùng model detection đã train ở
   bước 1, chạy multi-object tracking (ByteTrack/BoT-SORT, tích hợp sẵn trong `ultralytics`)
   trên video để gán ID xuyên suốt frame, sinh time-series số lượng/tốc độ di chuyển. Kết hợp
   với time-series mật độ từ bước 2, áp 1 lớp rule-based heuristic đơn giản để gắn cờ bất thường
   (mật độ tăng đột biến, tốc độ phân tán bất thường...).

**Lưu ý quan trọng về kiến trúc:** detection và density model ở bước 1-2 chỉ train trên
ảnh/frame tĩnh (transfer learning từ checkpoint pretrained) — **không có một network nào nhận
nguyên video làm input**. "Video" chỉ xuất hiện ở tầng *inference*: chạy detector/density model
đã train liên tiếp qua từng frame, rồi tracking nối kết quả qua các frame + tính time-series +
heuristic. Đây là cách tiếp cận thực tế vì hầu hết hệ thống video thực tế cũng hoạt động theo
cách này thay vì train 1 mạng nhận nguyên video.

```
video input → detect từng frame (YOLO)
            → track xuyên frame (ByteTrack/BoT-SORT)
            → density từng frame (CSRNet)
            → time-series (count theo thời gian, density theo thời gian)
            → anomaly heuristic
            → video output có overlay box/ID/heatmap + log cảnh báo
```

> Toàn bộ số liệu benchmark (mAP, MAE, ...) trong `reports/benchmark_results.md` chỉ được điền
> sau khi chạy training/eval thật — không có số liệu bịa trong repo này. Ngưỡng trong
> `configs/anomaly_heuristics.yaml` là **placeholder cần calibrate lại bằng dữ liệu thật**,
> không phải số đã kiểm chứng.

## Cấu trúc thư mục

```
UAV-Crowd-Density-Anomaly/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── visdrone_detect.yaml
│   ├── visdrone_detect_kaggle.yaml      # ban chay tren Kaggle Notebook (khong co GPU local)
│   ├── dronecrowd_density.yaml
│   ├── dronecrowd_density_kaggle.yaml   # ban chay tren Kaggle Notebook
│   ├── tracking.yaml
│   └── anomaly_heuristics.yaml
├── data/
│   ├── raw/
│   │   ├── visdrone/
│   │   └── dronecrowd/
│   ├── processed/
│   │   ├── visdrone_yolo/
│   │   └── dronecrowd_density/
│   ├── sample_videos/
│   └── README.md
├── scripts/
│   ├── download_visdrone.py
│   ├── download_dronecrowd.py
│   ├── convert_visdrone_to_yolo.py
│   ├── generate_density_maps.py
│   ├── extract_frames_from_video.py
│   └── make_smoke_test_data.py
├── notebooks/
│   ├── 01_eda_visdrone.ipynb
│   ├── 02_eda_dronecrowd.ipynb
│   └── 03_training_kaggle.ipynb   # khung train tren Kaggle (GPU) - chua chay thu, xem muc 4b
├── src/
│   ├── detection/       # train.py, evaluate.py, infer.py (YOLO / ultralytics)
│   ├── density/          # model.py (CSRNet), dataset.py, train.py, evaluate.py, infer.py, infer_video.py
│   ├── tracking/          # track_video.py (ByteTrack/BoT-SORT qua ultralytics)
│   ├── anomaly/           # heuristics.py (rule-based, xem lưu ý ở configs/anomaly_heuristics.yaml)
│   └── utils/             # viz.py, metrics.py, video_io.py
├── experiments/           # checkpoint + log training (không commit)
├── reports/
│   └── benchmark_results.md
└── tests/
    ├── test_convert_visdrone.py
    ├── test_density_map_generation.py
    └── test_anomaly_heuristics.py
```

## Setup môi trường

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quy trình chạy (theo thứ tự)

### 1. Smoke test (khuyến nghị chạy đầu tiên — không cần dataset thật, không cần GPU)

```bash
python scripts/make_smoke_test_data.py
pytest -q
```

Việc này sinh dữ liệu giả tối thiểu (ảnh + bounding box giả, ảnh + density map giả, và **1
video giả ngắn ~5 giây** do OpenCV tự vẽ vài chấm tròn di chuyển ngẫu nhiên mô phỏng người) rồi
chạy toàn bộ pipeline (load data → forward → backward → save checkpoint) để xác nhận code
không lỗi trước khi đụng tới dataset thật hay máy GPU.

### 2. Tải dataset thật (thủ công, khi đã sẵn sàng)

```bash
python scripts/download_visdrone.py --dry-run
python scripts/download_dronecrowd.py --dry-run
```

Chạy `--dry-run` trước để xem nguồn tải + dung lượng ước tính. Bỏ `--dry-run` để xem hướng dẫn
tải thật (dataset lớn, không tự động tải trong scaffold này).

### 3. Tiền xử lý

```bash
python scripts/convert_visdrone_to_yolo.py --src data/raw/visdrone --dst data/processed/visdrone_yolo
python scripts/generate_density_maps.py --src data/raw/dronecrowd --dst data/processed/dronecrowd_density
```

### 4. Train

```bash
python -m src.detection.train --config configs/visdrone_detect.yaml
python -m src.density.train --config configs/dronecrowd_density.yaml
```

### 4b. Train trên Kaggle (nếu máy local không có GPU)

`configs/visdrone_detect.yaml` / `configs/dronecrowd_density.yaml` chạy được trên CPU nhưng
rất chậm với `imgsz: 1280` / `epochs: 100`. Nếu không có GPU local, dùng
[notebooks/03_training_kaggle.ipynb](notebooks/03_training_kaggle.ipynb) (khung code, **chưa
chạy thử** vì cần môi trường Kaggle thật) cùng 2 config dành riêng cho Kaggle:
`configs/visdrone_detect_kaggle.yaml`, `configs/dronecrowd_density_kaggle.yaml` — khác bản
local ở đường dẫn (`/kaggle/input/...` cho data đọc, `/kaggle/working/...` cho checkpoint
ghi ra). Notebook có hướng dẫn chi tiết cách đóng gói code + data thành Kaggle Dataset, attach
vào notebook, bật GPU, rồi chạy training thật trên Kaggle. Sau khi train xong, tải checkpoint
`.pt`/`.pth` về, copy vào `experiments/` local để dùng tiếp cho bước Evaluate/tracking/video.

### 5. Evaluate

```bash
python -m src.detection.evaluate --config configs/visdrone_detect.yaml
python -m src.density.evaluate --config configs/dronecrowd_density.yaml
```

Điền kết quả thật vào `reports/benchmark_results.md` sau khi eval xong.

### 6. Chạy pipeline video (tracking + density time-series + anomaly heuristic)

Chạy trên video giả (từ bước smoke test) hoặc video thật:

```bash
python -m src.tracking.track_video --config configs/tracking.yaml
python -m src.density.infer_video --weights experiments/density/dronecrowd_csrnet/epoch_100.pth \
    --video data/sample_videos/smoke_test_video.mp4 \
    --video-out data/inference_output/density_video.mp4 \
    --csv-out data/inference_output/density_timeseries.csv
python -m src.anomaly.heuristics --config configs/anomaly_heuristics.yaml
```

`track_video.py` mặc định dùng `yolo11n.pt` pretrained (chưa fine-tune trên VisDrone) nên có
thể chạy thử ngay cả khi chưa train detection — sửa `weights` trong `configs/tracking.yaml`
trỏ tới checkpoint đã train để có kết quả tốt hơn. `infer_video.py` cần checkpoint CSRNet đã
train (bước 4) vì model density chưa có pretrained sẵn.

## Ghi chú

- Đây là project học tập cá nhân, ưu tiên code sạch, dễ hiểu; không dùng cho mục đích thương mại.
- Không có số liệu benchmark nào được hardcode trước khi có kết quả training thật.
- Code tự detect CUDA và chạy được (chậm) trên CPU để phục vụ smoke test trên máy không có GPU.
  Training thật nên chạy trên máy có GPU (vd. Colab).
