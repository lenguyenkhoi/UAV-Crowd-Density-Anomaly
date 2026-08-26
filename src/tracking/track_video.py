"""Chay multi-object tracking (ByteTrack/BoT-SORT, tich hop san trong ultralytics) tren 1
video, dung model detection da train o buoc 1 (hoac pretrained goc neu chua tu train). Sinh:
  1. Video annotate co track ID hien thi tren tung box.
  2. File trajectory .csv (track_id, frame_idx, timestamp, x_center, y_center, x1, y1, x2, y2)
     - dung lam input cho src/anomaly/heuristics.py va de tinh toc do di chuyen.

Cach dung:
    python -m src.tracking.track_video --config configs/tracking.yaml
"""

import argparse
import csv
from pathlib import Path

import yaml

from src.utils.video_io import get_video_properties, open_video_writer


def load_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_device(device_cfg: str) -> str:
    """'auto' -> '0' neu co CUDA, nguoc lai 'cpu'. Gia tri khac duoc giu nguyen."""
    import torch

    if device_cfg != "auto":
        return device_cfg
    return "0" if torch.cuda.is_available() else "cpu"


def track_video(cfg: dict) -> None:
    from ultralytics import YOLO

    video_path = Path(cfg["video_input"])
    if not video_path.exists():
        raise FileNotFoundError(
            f"Khong tim thay video input: {video_path}. "
            "Chay scripts/make_smoke_test_data.py de sinh video gia truoc, hoac tro "
            "video_input trong config toi 1 video that."
        )

    device = resolve_device(cfg.get("device", "auto"))
    props = get_video_properties(video_path)

    model = YOLO(cfg["weights"])

    video_out_path = Path(cfg["video_output"])
    writer = open_video_writer(video_out_path, props["fps"], props["width"], props["height"])

    trajectory_path = Path(cfg["trajectory_output"])
    trajectory_path.parent.mkdir(parents=True, exist_ok=True)

    n_rows = 0
    with open(trajectory_path, "w", newline="", encoding="utf-8") as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow(
            ["track_id", "frame_idx", "timestamp", "x_center", "y_center", "x1", "y1", "x2", "y2"]
        )

        results = model.track(
            source=str(video_path),
            tracker=cfg.get("tracker", "bytetrack.yaml"),
            conf=cfg.get("confidence_threshold", 0.25),
            iou=cfg.get("iou_threshold", 0.5),
            persist=cfg.get("persist", True),
            device=device,
            stream=True,
            verbose=False,
        )

        for frame_idx, result in enumerate(results):
            timestamp = frame_idx / props["fps"]
            annotated = result.plot()
            writer.write(annotated)

            if result.boxes is None or result.boxes.id is None:
                continue

            track_ids = result.boxes.id.int().cpu().tolist()
            xyxy = result.boxes.xyxy.cpu().tolist()
            for track_id, (x1, y1, x2, y2) in zip(track_ids, xyxy):
                xc, yc = (x1 + x2) / 2, (y1 + y2) / 2
                writer_csv.writerow(
                    [
                        track_id,
                        frame_idx,
                        f"{timestamp:.3f}",
                        f"{xc:.2f}",
                        f"{yc:.2f}",
                        f"{x1:.2f}",
                        f"{y1:.2f}",
                        f"{x2:.2f}",
                        f"{y2:.2f}",
                    ]
                )
                n_rows += 1

    writer.release()
    print(f"[OK] Video annotate: {video_out_path}")
    print(f"[OK] Trajectory ({n_rows} dong): {trajectory_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tracking (ByteTrack/BoT-SORT) tren video")
    parser.add_argument("--config", type=Path, required=True, help="Duong dan file config YAML")
    args = parser.parse_args()

    cfg = load_config(args.config)
    track_video(cfg)


if __name__ == "__main__":
    main()
