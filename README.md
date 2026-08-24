# UAV-Crowd-Density-Anomaly

Dự án **học tập / nghiên cứu cá nhân** (KHÔNG phải sản phẩm thương mại) về thị giác máy tính
trên ảnh/video chụp từ UAV (drone). Dự án gồm 2 bài toán độc lập, mỗi bài toán train một model riêng:

1. **Object Detection** — dataset [VisDrone-DET](https://github.com/VisDrone/VisDrone-Dataset)
   (ảnh rời rạc, 10 class: `pedestrian, people, bicycle, car, van, truck, tricycle,
   awning-tricycle, bus, motor`; 8.629 ảnh — 6.471 train / 548 val / 1.610 test-dev;
   ~457.000 bounding box; object thường rất nhỏ và dày đặc).
2. **Crowd Density Estimation** — dataset [DroneCrowd](https://github.com/VisDrone/DroneCrowd)
   (112 video clip, 33.600 frame độ phân giải 1920×1080, ~4,8 triệu điểm đầu người được gán nhãn;
   có bản challenge subset nhỏ ~1GB (82 sequence train / 30 sequence test) và bản đầy đủ lớn hơn nhiều).

> Toàn bộ số liệu benchmark (mAP, MAE, ...) trong `reports/benchmark_results.md` chỉ được điền
> sau khi chạy training/eval thật — không có số liệu bịa trong repo này.

## Cấu trúc thư mục

```
UAV-Crowd-Density-Anomaly/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── visdrone_detect.yaml
│   └── dronecrowd_density.yaml
├── data/
│   ├── raw/
│   │   ├── visdrone/
│   │   └── dronecrowd/
│   ├── processed/
│   │   ├── visdrone_yolo/
│   │   └── dronecrowd_density/
│   └── README.md
├── scripts/
│   ├── download_visdrone.py
│   ├── download_dronecrowd.py
│   ├── convert_visdrone_to_yolo.py
│   ├── generate_density_maps.py
│   └── make_smoke_test_data.py
├── notebooks/
│   ├── 01_eda_visdrone.ipynb
│   └── 02_eda_dronecrowd.ipynb
├── src/
│   ├── detection/       # train.py, evaluate.py, infer.py (YOLO / ultralytics)
│   ├── density/          # model.py (CSRNet), dataset.py, train.py, evaluate.py, infer.py
│   └── utils/            # viz.py, metrics.py
├── experiments/           # checkpoint + log training (không commit)
├── reports/
│   └── benchmark_results.md
└── tests/
    ├── test_convert_visdrone.py
    └── test_density_map_generation.py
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

Việc này sinh dữ liệu giả tối thiểu và chạy toàn bộ pipeline (load data → forward → backward →
save checkpoint) để xác nhận code không lỗi trước khi đụng tới dataset thật hay máy GPU.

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

### 5. Evaluate

```bash
python -m src.detection.evaluate --config configs/visdrone_detect.yaml
python -m src.density.evaluate --config configs/dronecrowd_density.yaml
```

Điền kết quả thật vào `reports/benchmark_results.md` sau khi eval xong.

## Ghi chú

- Đây là project học tập cá nhân, ưu tiên code sạch, dễ hiểu; không dùng cho mục đích thương mại.
- Không có số liệu benchmark nào được hardcode trước khi có kết quả training thật.
- Code tự detect CUDA và chạy được (chậm) trên CPU để phục vụ smoke test trên máy không có GPU.
  Training thật nên chạy trên máy có GPU (vd. Colab).
