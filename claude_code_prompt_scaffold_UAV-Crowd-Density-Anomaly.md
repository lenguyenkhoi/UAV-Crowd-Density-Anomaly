# Prompt cho Claude Code — Scaffold dự án UAV-Crowd-Density-Anomaly (v2 — có video/tracking)

> Copy toàn bộ nội dung trong khối "PROMPT" bên dưới và dán vào Claude Code (chạy trong thư mục trống bạn muốn đặt project). Đây là prompt độc lập — Claude Code sẽ không có context của cuộc trò chuyện này nên mọi thông tin cần thiết đã được đưa vào đây.
>
> **Khác gì bản v1:** bản trước chỉ scaffold detection (ảnh tĩnh, VisDrone) + density (per-frame, DroneCrowd). Bản này thêm module **tracking** (nối kết quả detection qua các frame liên tiếp trong video bằng ByteTrack/BoT-SORT) và **anomaly heuristics** (phát hiện bất thường theo thời gian từ chuỗi mật độ/quỹ đạo) — để pipeline thực sự xử lý **video** (input video → output video có track ID + time-series mật độ + cảnh báo bất thường), thay vì chỉ nhận diện từng ảnh rời rạc.

---

## PROMPT — bắt đầu copy từ đây

Bạn là một kỹ sư ML setup dự án. Hãy tạo cấu trúc thư mục và các file khởi tạo (scaffold) cho một dự án học tập/nghiên cứu tên **`UAV-Crowd-Density-Anomaly`**, mục tiêu là xây một pipeline thị giác máy tính xử lý **video** quay từ UAV (drone) để giám sát đám đông, gồm 3 thành phần:

1. **Object Detection** (per-frame) — train trên dataset **VisDrone-DET** (ảnh rời rạc, 10 class: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor; 8.629 ảnh — 6.471 train / 548 val / 1.610 test-dev; ~457.000 bounding box; object thường rất nhỏ và dày đặc). Model detection bản thân vẫn học trên ảnh tĩnh (transfer learning từ checkpoint pretrained) — đây là cách tiếp cận thực tế, vì hầu hết hệ thống video thực tế cũng chạy detector per-frame rồi mới nối kết quả qua tracker, chứ không train một mạng nhận nguyên video làm input.
2. **Crowd Density Estimation** (per-frame) — train trên dataset **DroneCrowd** (112 video clip, 33.600 frame độ phân giải 1920×1080, ~4,8 triệu điểm đầu người được gán nhãn; có bản challenge subset nhỏ ~1GB (82 sequence train / 30 sequence test) và bản đầy đủ lớn hơn nhiều). Ghi chú: bản thân DroneCrowd là dataset video và có model baseline chính thức của tác giả (kiến trúc space-time attention, nhận nhiều frame liên tiếp làm input) — nhưng việc tự implement kiến trúc đó từ đầu quá phức tạp cho scope học tập này. Ta chọn cách đơn giản, thực tế hơn: train density model theo từng frame độc lập (CSRNet), sau đó tạo "tính video" ở bước inference bằng cách chạy model này liên tiếp qua các frame của video và theo dõi biến thiên mật độ theo thời gian (time series).
3. **Tracking + Anomaly Heuristics** (xử lý video thật sự) — dùng model detection đã train ở bước 1, chạy multi-object tracking (ByteTrack hoặc BoT-SORT, đã tích hợp sẵn trong thư viện `ultralytics`, không cần cài thêm) trên video đầu vào để gán ID xuyên suốt các frame cho từng người/vật thể → sinh ra quỹ đạo (trajectory) và time-series số lượng theo thời gian. Từ 2 time-series này (mật độ theo thời gian từ bước 2, và số lượng/tốc độ di chuyển theo thời gian từ tracking), áp một lớp rule-based heuristic đơn giản để gắn cờ các dấu hiệu bất thường (mật độ tăng đột biến, tốc độ phân tán bất thường...). Đây là hướng thực tế vì **không có dataset public đủ lớn/chuẩn hóa cho "phát hiện bất thường đám đông từ góc nhìn drone"** như VisDrone/DroneCrowd cho 2 bài toán trên — nên phần này phải là heuristic tường minh, có thể calibrate lại, KHÔNG phải model đã train và verify.

Đây KHÔNG phải là repo production — đây là project học tập, ưu tiên: code sạch, dễ hiểu, có docstring/TODO rõ ràng, không hardcode số liệu chưa verify, không tự bịa kết quả benchmark. Chỉ scaffold cấu trúc + code khung (skeleton) — KHÔNG tự động tải dataset dung lượng lớn, KHÔNG tự chạy training thật khi chưa được yêu cầu rõ.

### Ràng buộc quan trọng

- Không hardcode bất kỳ số liệu accuracy/mAP/MAE nào — mọi kết quả benchmark phải lấy từ log training thật, không tự nghĩ ra số.
- Ngưỡng trong `anomaly_heuristics.yaml` phải được ghi chú rõ là **placeholder cần calibrate lại bằng dữ liệu thật**, không phải số đã kiểm chứng.
- Script tải dataset (`download_*.py`) phải in rõ URL nguồn chính thức và dung lượng ước tính, có flag `--dry-run` để chỉ in thông tin chứ không tải, vì dataset có thể vài GB.
- Toàn bộ đường dẫn, hyperparameter, ngưỡng heuristic phải nằm trong file YAML config, không hardcode trong code.
- Code phải tự detect CUDA (`torch.cuda.is_available()`) và chạy được trên CPU (dù chậm) để không bị lỗi ở máy không có GPU.
- Xử lý video phải đọc/ghi theo frame generator (`cv2.VideoCapture` / `cv2.VideoWriter`), KHÔNG load toàn bộ video vào RAM cùng lúc — video DroneCrowd có thể dài và nặng.
- Có sẵn cơ chế "smoke test" bằng dữ liệu giả (ảnh giả + **video giả ngắn vài giây do OpenCV tự sinh, vẽ vài chấm tròn di chuyển ngẫu nhiên mô phỏng người**) để verify toàn bộ pipeline (detect → track → tính density time-series → chạy heuristic → xuất video annotate) chạy được mà không cần tải dataset thật.

### Cấu trúc thư mục cần tạo

```
UAV-Crowd-Density-Anomaly/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── visdrone_detect.yaml
│   ├── dronecrowd_density.yaml
│   ├── tracking.yaml
│   └── anomaly_heuristics.yaml
├── data/
│   ├── raw/
│   │   ├── visdrone_det/.gitkeep
│   │   └── dronecrowd/.gitkeep
│   ├── processed/
│   │   ├── visdrone_yolo/.gitkeep
│   │   └── dronecrowd_density/.gitkeep
│   ├── sample_videos/.gitkeep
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
│   │   ├── infer.py
│   │   └── infer_video.py
│   ├── tracking/
│   │   ├── __init__.py
│   │   └── track_video.py
│   ├── anomaly/
│   │   ├── __init__.py
│   │   └── heuristics.py
│   └── utils/
│       ├── __init__.py
│       ├── viz.py
│       ├── video_io.py
│       └── metrics.py
├── experiments/
│   └── .gitkeep
├── reports/
│   └── benchmark_results.md
└── tests/
    ├── test_convert_visdrone.py
    ├── test_density_map_generation.py
    └── test_anomaly_heuristics.py
```

### Chi tiết từng file cần tạo

**`README.md`** — Giới thiệu project: mục tiêu, 3 thành phần (detection / density / tracking+anomaly), giải thích rõ ràng detection và density model học trên ảnh/frame tĩnh còn "video" thể hiện ở tầng inference (tracking nối các frame + time-series + heuristic) — không gây hiểu nhầm là có một network nhận nguyên video làm input. Có sơ đồ pipeline dạng text: `video input → detect từng frame (YOLO) → track xuyên frame (ByteTrack/BoT-SORT) → density từng frame (CSRNet) → time-series (count theo thời gian, density theo thời gian) → anomaly heuristic → video output có overlay box/ID/heatmap + log cảnh báo`. Có hướng dẫn cách chạy theo thứ tự: setup env → download → preprocess → smoke-test → train detection → train density → chạy `track_video.py` + `infer_video.py` trên 1 video mẫu → chạy `heuristics.py` trên time-series thu được.

**`requirements.txt`** — `torch`, `torchvision`, `ultralytics` (YOLO + tracking ByteTrack/BoT-SORT tích hợp sẵn), `opencv-python`, `numpy`, `pandas`, `matplotlib`, `pyyaml`, `tqdm`, `scipy`, `pytest`, `requests`.

**`.gitignore`** — Ignore `data/raw/**`, `data/processed/**`, `data/sample_videos/**` (trừ `.gitkeep`), `experiments/**` (trừ `.gitkeep`), `__pycache__/`, `*.pt`, `*.pth`, `*.mp4`, `.ipynb_checkpoints/`, file env ảo.

**`configs/visdrone_detect.yaml`** — Như bản v1: đường dẫn data, 10 class, `imgsz: 1280`, `batch`, `epochs`, `model: yolo11n.pt` (pretrained, transfer learning), `device: auto`.

**`configs/dronecrowd_density.yaml`** — Như bản v1: đường dẫn data, `sigma` cho Gaussian kernel, kích thước crop/patch, `batch`, `epochs`, `lr`, `device: auto`.

**`configs/tracking.yaml`** — `tracker: bytetrack.yaml` (hoặc `botsort.yaml`, cả hai đều có sẵn trong `ultralytics`), `confidence_threshold`, `iou_threshold`, `persist: true`, đường dẫn video input mẫu, đường dẫn output (video annotate + file trajectory `.csv`/`.json` gồm các cột `track_id, frame_idx, timestamp, x_center, y_center, bbox`).

**`configs/anomaly_heuristics.yaml`** — Các ngưỡng: `density_spike_ratio` (tỷ lệ tăng mật độ trong `window_seconds` giây coi là bất thường), `dispersal_speed_threshold` (tốc độ di chuyển trung bình vượt ngưỡng), `window_seconds` (cửa sổ trượt tính trend). Ghi chú rõ trong comment YAML: "Các giá trị này là placeholder ban đầu, PHẢI được calibrate lại bằng dữ liệu/video thật trước khi dùng cho bất kỳ kết luận nào — không dùng làm claim accuracy."

**`scripts/download_visdrone.py`** — Như v1: in nguồn tải chính thức (`VisDrone/VisDrone-Dataset` trên GitHub), có `--dry-run`.

**`scripts/download_dronecrowd.py`** — Như v1: trỏ tới `VisDrone/DroneCrowd`, phân biệt challenge subset (~1GB) vs full version, có `--dry-run`.

**`scripts/convert_visdrone_to_yolo.py`** — Như v1: convert annotation VisDrone gốc sang format YOLO, có unit test.

**`scripts/generate_density_maps.py`** — Như v1: sinh density map từ head-point annotation bằng Gaussian kernel, có unit test.

**`scripts/extract_frames_from_video.py`** — (mới) CLI tool: input là 1 video hoặc thư mục video, output là thư mục frame ảnh, có tùy chọn `--fps` để sample frame theo tần suất mong muốn (không nhất thiết lấy hết mọi frame gốc) — dùng khi cần trích frame từ video DroneCrowd/VisDrone-VID để tiền xử lý hoặc để test.

**`scripts/make_smoke_test_data.py`** — (cập nhật so với v1) Ngoài sinh ảnh + bounding box giả cho detection và ảnh + điểm giả cho density, thêm phần sinh **1 video giả ngắn (~5 giây, dùng `cv2.VideoWriter`)** có vài chấm tròn di chuyển ngẫu nhiên mô phỏng người đi lại, để test toàn bộ chuỗi track → time-series → heuristic mà không cần dataset/video thật.

**`src/detection/train.py`**, **`evaluate.py`**, **`infer.py`** — Như v1: train/eval/infer YOLO trên ảnh tĩnh dùng thư viện `ultralytics`.

**`src/density/model.py`**, **`dataset.py`**, **`train.py`**, **`evaluate.py`**, **`infer.py`** — Như v1: kiến trúc CSRNet (VGG16 frontend + dilated conv backend), training loop MSE loss, evaluate bằng MAE/MSE giữa predicted count và ground-truth count, infer 1 ảnh ra heatmap overlay.

**`src/density/infer_video.py`** — (mới) Đọc video theo frame generator, chạy density model đã train trên từng frame (có thể skip frame theo config để đỡ nặng), output: (1) video có heatmap overlay, (2) file time-series `.csv` (cột: `frame_idx, timestamp, estimated_count`) — file này là input cho `anomaly/heuristics.py`.

**`src/tracking/track_video.py`** — (mới) Dùng model detection đã train, gọi API tracking có sẵn của `ultralytics` (`model.track(source=video_path, tracker=..., persist=True)`), lưu: video annotate có track ID hiển thị trên từng box, và file trajectory log (`track_id, frame_idx, timestamp, x_center, y_center, bbox`) dạng `.csv`/`.json` — dùng để tính số người duy nhất đi qua 1 vùng, tốc độ di chuyển trung bình, hướng di chuyển.

**`src/anomaly/heuristics.py`** — (mới) Nhận 2 time-series đầu vào (từ `infer_video.py` và/hoặc `track_video.py`), đọc ngưỡng từ `anomaly_heuristics.yaml`, tính rate-of-change trong cửa sổ trượt, so với ngưỡng, sinh ra event log (`timestamp, loại_bất_thường_nghi_ngờ, giá_trị_đo_được`). Docstring đầu file phải ghi rõ: đây là rule-based heuristic đơn giản để demo/học tập, KHÔNG phải model đã huấn luyện và validate trên dataset gán nhãn thật, vì hiện chưa có dataset public đủ chuẩn cho bài toán này.

**`src/utils/video_io.py`** — (mới) Hàm tiện ích đọc video theo frame generator, ghi video output, lấy FPS/resolution gốc — dùng chung cho `infer_video.py` và `track_video.py`.

**`src/utils/viz.py`**, **`metrics.py`** — Như v1: vẽ bounding box/heatmap, tính mAP/MAE/MSE.

**`notebooks/01_eda_visdrone.ipynb`**, **`02_eda_dronecrowd.ipynb`** — Như v1.

**`reports/benchmark_results.md`** — Như v1, thêm 1 bảng trống riêng cho phần tracking+anomaly (cột: "Video test dùng", "Ngưỡng heuristic dùng", "Số event phát hiện", "Nhận xét thủ công đúng/sai" — vì không có ground-truth tự động để tính accuracy chuẩn cho phần này, phải đánh giá thủ công).

**`data/README.md`** — Như v1: nguồn 2 dataset, giấy phép cần tự kiểm tra, không commit dữ liệu thật vào git.

**`tests/`** — `test_convert_visdrone.py`, `test_density_map_generation.py` như v1; thêm **`test_anomaly_heuristics.py`** (mới): test hàm heuristic bằng time-series giả (chuỗi hằng số → không cảnh báo; chuỗi có spike đột ngột → phải phát hiện đúng) để verify logic không phụ thuộc dataset thật.

### Sau khi scaffold xong

1. Chạy `scripts/make_smoke_test_data.py` (bao gồm sinh video giả) rồi chạy `pytest` để xác nhận toàn bộ pipeline (convert, generate density map, 1 vài step train, track video giả, chạy heuristic) không lỗi cú pháp/logic.
2. Thử chạy end-to-end trên video giả: `track_video.py` → `infer_video.py` → `heuristics.py`, in ra kết quả để xác nhận luồng dữ liệu giữa các module khớp nhau (cùng định dạng timestamp/frame_idx).
3. In ra cây thư mục cuối cùng và tóm tắt ngắn gọn các bước tiếp theo người dùng cần làm thủ công (tải dataset thật, chọn máy có GPU để train, chuẩn bị video thật để test tracking/anomaly).
4. KHÔNG tự ý tải dataset thật hoặc bắt đầu training thật nếu chưa được yêu cầu rõ ràng ở bước tiếp theo.

## PROMPT — kết thúc tại đây
