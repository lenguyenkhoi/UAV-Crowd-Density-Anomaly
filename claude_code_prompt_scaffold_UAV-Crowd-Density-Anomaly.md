# Prompt cho Claude Code — Scaffold dự án UAV-Crowd-Density-Anomaly

> Copy toàn bộ nội dung dưới đây và dán vào Claude Code (chạy trong thư mục trống bạn muốn đặt project). Đây là prompt độc lập — Claude Code sẽ không có context của cuộc trò chuyện này nên mọi thông tin cần thiết đã được đưa vào đây.

---

## PROMPT — bắt đầu copy từ đây

Bạn là một kỹ sư ML setup dự án. Hãy tạo cấu trúc thư mục và các file khởi tạo (scaffold) cho một dự án học tập/nghiên cứu tên **`UAV-Crowd-Density-Anomaly`**, mục tiêu là train 2 model thị giác máy tính riêng biệt trên ảnh/video chụp từ UAV (drone):

1. **Object Detection** trên dataset **VisDrone-DET** (ảnh rời rạc, 10 class: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor; 8.629 ảnh — 6.471 train / 548 val / 1.610 test-dev; ~457.000 bounding box; object thường rất nhỏ và dày đặc).
2. **Crowd Density Estimation** trên dataset **DroneCrowd** (112 video clip, 33.600 frame độ phân giải 1920×1080, ~4,8 triệu điểm đầu người được gán nhãn; có bản challenge subset nhỏ ~1GB (82 sequence train / 30 sequence test) và bản đầy đủ lớn hơn nhiều).

Đây KHÔNG phải là repo production — đây là project học tập, ưu tiên: code sạch, dễ hiểu, có docstring/TODO rõ ràng, không hardcode số liệu chưa verify, không tự bịa kết quả benchmark. Chỉ scaffold cấu trúc + code khung (skeleton) — KHÔNG tự động tải dataset dung lượng lớn, KHÔNG tự chạy training thật khi chưa được yêu cầu rõ.

### Ràng buộc quan trọng

- Không hardcode bất kỳ số liệu accuracy/mAP/MAE nào — mọi kết quả benchmark phải lấy từ log training thật, không tự nghĩ ra số.
- Script tải dataset (`download_*.py`) phải in rõ URL nguồn chính thức và dung lượng ước tính, có flag `--dry-run` để chỉ in thông tin chứ không tải, vì dataset có thể vài GB.
- Toàn bộ đường dẫn, hyperparameter phải nằm trong file YAML config, không hardcode trong code.
- Code phải tự detect CUDA (`torch.cuda.is_available()`) và chạy được trên CPU (dù chậm) để không bị lỗi ở máy không có GPU — vì bước scaffold/smoke-test có thể chạy trên máy không có GPU, còn training thật sẽ chạy trên Colab/máy có GPU riêng.
- Có sẵn cơ chế "smoke test" bằng dữ liệu giả (dummy/synthetic) kích thước nhỏ để verify toàn bộ pipeline (load data → forward pass → backward pass → save checkpoint) chạy được mà không cần tải dataset thật.

### Cấu trúc thư mục cần tạo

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
│   │   ├── visdrone/.gitkeep
│   │   └── dronecrowd/.gitkeep
│   ├── processed/
│   │   ├── visdrone_yolo/.gitkeep
│   │   └── dronecrowd_density/.gitkeep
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
│   ├── __init__.py
│   ├── detection/
│   │   ├── __init__.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── infer.py
│   ├── density/
│   │   ├── __init__.py
│   │   ├── model.py
│   │   ├── dataset.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── infer.py
│   └── utils/
│       ├── __init__.py
│       ├── viz.py
│       └── metrics.py
├── experiments/
│   └── .gitkeep
├── reports/
│   └── benchmark_results.md
└── tests/
    ├── test_convert_visdrone.py
    └── test_density_map_generation.py
```

### Chi tiết từng file cần tạo

**`README.md`** — Giới thiệu project (mục tiêu, 2 bài toán, dataset dùng, cách setup env, cách chạy từng bước theo thứ tự: download → preprocess → smoke-test → train → evaluate), sơ đồ cây thư mục, ghi rõ đây là project học tập cá nhân, không phải sản phẩm thương mại.

**`requirements.txt`** — Liệt kê: `torch`, `torchvision`, `ultralytics` (cho YOLO/VisDrone), `opencv-python`, `numpy`, `pandas`, `matplotlib`, `pyyaml`, `tqdm`, `scipy` (cho Gaussian kernel khi sinh density map), `pytest`, `requests`. Ghi chú version tối thiểu hợp lý, không cần pin cứng version cụ thể trừ khi có lý do.

**`.gitignore`** — Ignore `data/raw/**`, `data/processed/**` (trừ `.gitkeep`), `experiments/**` (trừ `.gitkeep`), `__pycache__/`, `*.pt`, `*.pth`, `.ipynb_checkpoints/`, file env ảo.

**`configs/visdrone_detect.yaml`** — Config cho training YOLO: đường dẫn data (`train`, `val`, `test`), danh sách 10 class tên chính xác như trên, `imgsz: 1280` (khuyến nghị chính thức từ Ultralytics do object nhỏ), `batch`, `epochs`, `model` (ví dụ `yolo11n.pt` làm pretrained checkpoint khởi điểm — transfer learning, không train from scratch), `device: auto`.

**`configs/dronecrowd_density.yaml`** — Config cho training density model: đường dẫn data, `sigma` cho Gaussian kernel sinh density map từ điểm đầu người, kích thước crop/patch khi train (density map thường train trên patch nhỏ cắt từ ảnh gốc do ảnh 1920×1080 quá lớn để đưa nguyên vào GPU), `batch`, `epochs`, `lr`, `device: auto`.

**`scripts/download_visdrone.py`** — Script CLI (argparse) in rõ nguồn tải chính thức (repo GitHub `VisDrone/VisDrone-Dataset`), hướng dẫn các bước tải thủ công nếu link yêu cầu đăng ký, có `--dry-run` để chỉ hiển thị thông tin. Không tự embed link tải trực tiếp nếu không chắc chắn link còn hoạt động — thay vào đó ghi rõ trong docstring/README là cần người dùng tự xác nhận link hiện tại trước khi chạy thật.

**`scripts/download_dronecrowd.py`** — Tương tự, trỏ tới repo GitHub `VisDrone/DroneCrowd`, phân biệt rõ "challenge subset (~1GB)" và "full version (lớn hơn nhiều)", mặc định gợi ý tải challenge subset trước để làm smoke test/dev.

**`scripts/convert_visdrone_to_yolo.py`** — Convert annotation format gốc của VisDrone (txt: `<bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>`) sang format YOLO (`class x_center y_center width height`, normalized 0–1). Có unit test tương ứng ở `tests/test_convert_visdrone.py`.

**`scripts/generate_density_maps.py`** — Từ annotation điểm đầu người (head point) của DroneCrowd, sinh ground-truth density map bằng Gaussian kernel (dùng `scipy.ndimage`), lưu dưới dạng `.npy` hoặc `.h5` song song với ảnh gốc. Có unit test ở `tests/test_density_map_generation.py` kiểm tra tổng density map ≈ số điểm gán nhãn (sai số nhỏ do kernel).

**`scripts/make_smoke_test_data.py`** — Sinh dữ liệu giả tối thiểu (vài ảnh random + vài bounding box giả cho detection; vài ảnh random + vài điểm giả cho density) để chạy toàn bộ pipeline train/eval mà không cần tải dataset thật — mục đích verify code không lỗi trước khi chuyển sang máy có GPU chạy thật.

**`src/detection/train.py`** — Script train YOLO dùng thư viện `ultralytics`, đọc config từ `configs/visdrone_detect.yaml`, load pretrained checkpoint, fine-tune, lưu kết quả/checkpoint vào `experiments/`.

**`src/detection/evaluate.py`** — Chạy evaluation trên val/test split, in ra mAP@0.5, mAP@0.5:0.95, precision/recall theo từng class (đặc biệt chú ý class `pedestrian`/`people` vì đây là class liên quan trực tiếp đến bài toán crowd).

**`src/detection/infer.py`** — Chạy inference trên 1 ảnh/thư mục ảnh, vẽ bounding box, lưu ảnh kết quả.

**`src/density/model.py`** — Định nghĩa kiến trúc CSRNet (VGG16 frontend, dilated convolution backend) bằng PyTorch — đây là kiến trúc kinh điển, dễ implement, phù hợp làm baseline học tập cho density map regression.

**`src/density/dataset.py`** — PyTorch `Dataset` load ảnh + density map đã tiền xử lý, có augmentation cơ bản (random crop, flip).

**`src/density/train.py`** — Training loop (loss MSE giữa predicted density map và ground-truth), lưu checkpoint, log loss theo epoch.

**`src/density/evaluate.py`** — Tính MAE và MSE giữa tổng predicted count và ground-truth count trên tập test — đúng metric chuẩn trong crowd counting literature.

**`src/density/infer.py`** — Chạy inference 1 ảnh, xuất ra density heatmap overlay + tổng số người ước lượng.

**`src/utils/viz.py`** — Hàm tiện ích vẽ bounding box, vẽ heatmap overlay lên ảnh gốc.

**`src/utils/metrics.py`** — Hàm tính mAP (hoặc wrapper quanh hàm có sẵn của `ultralytics`), hàm tính MAE/MSE cho density.

**`notebooks/01_eda_visdrone.ipynb`** — Notebook khung (chưa cần chạy) với các cell: load vài ảnh mẫu, phân bố số lượng object theo class, phân bố kích thước bounding box (để minh họa vấn đề "object nhỏ" nêu trong config), phân bố độ dày đối tượng/ảnh.

**`notebooks/02_eda_dronecrowd.ipynb`** — Notebook khung: load vài frame mẫu, visualize điểm đầu người, phân bố số người/frame, ví dụ density map sinh ra từ `generate_density_maps.py`.

**`reports/benchmark_results.md`** — Template bảng trống (chưa điền số) để điền kết quả mAP/MAE thật sau khi train xong, có cột "Ngày chạy", "Config dùng", "Dataset split", "Kết quả", "Ghi chú" — không điền số mẫu/giả vào đây.

**`data/README.md`** — Ghi rõ nguồn 2 dataset (link GitHub chính thức), giấy phép sử dụng cần người dùng tự kiểm tra trước khi dùng ngoài mục đích học tập/nghiên cứu, và nhắc rằng dữ liệu thật không được commit vào git.

**`tests/`** — Unit test cơ bản (pytest) cho 2 script convert quan trọng nhất, dùng dữ liệu giả nhỏ, không phụ thuộc dataset thật.

### Sau khi scaffold xong

1. Chạy thử `scripts/make_smoke_test_data.py` rồi chạy `pytest` để xác nhận toàn bộ pipeline (convert, generate density map, train 1 vài step) không lỗi cú pháp/logic.
2. In ra cây thư mục cuối cùng và tóm tắt ngắn gọn các bước tiếp theo người dùng cần làm thủ công (tải dataset thật, chọn máy có GPU để train).
3. KHÔNG tự ý tải dataset thật hoặc bắt đầu training thật nếu chưa được yêu cầu rõ ràng ở bước tiếp theo.

## PROMPT — kết thúc tại đây
