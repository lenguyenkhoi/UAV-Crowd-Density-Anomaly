"""Chay inference CSRNet tren video theo frame generator (khong load toan bo video vao
RAM), sinh:
  1. Video co heatmap overlay density tung frame da xu ly.
  2. File time-series .csv (frame_idx, timestamp, estimated_count) - dung lam input cho
     src/anomaly/heuristics.py.

Cach dung:
    python -m src.density.infer_video --weights experiments/density/dronecrowd_csrnet/epoch_100.pth \
        --video data/sample_videos/smoke_test_video.mp4 \
        --video-out data/inference_output/density_video.mp4 \
        --csv-out data/inference_output/density_timeseries.csv
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from src.density.model import CSRNet
from src.density.train import resolve_device
from src.utils.video_io import get_video_properties, iter_video_frames, open_video_writer
from src.utils.viz import overlay_heatmap


def infer_video(
    weights_path: Path,
    video_path: Path,
    video_out_path: Path,
    csv_out_path: Path,
    frame_stride: int = 1,
    device_cfg: str = "auto",
) -> None:
    device = resolve_device(device_cfg)

    model = CSRNet(pretrained_backbone=False).to(device)
    checkpoint = torch.load(weights_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    props = get_video_properties(video_path)
    # Neu frame_stride > 1, video output van ghi voi FPS goc -> phat nhanh hon thuc te.
    # Chap nhan duoc cho scope hoc tap; muc dich chinh la time-series CSV, khong phai video muot.
    writer = open_video_writer(video_out_path, props["fps"], props["width"], props["height"])

    csv_out_path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = 0
    with open(csv_out_path, "w", newline="", encoding="utf-8") as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow(["frame_idx", "timestamp", "estimated_count"])

        for frame_idx, timestamp, frame_bgr in iter_video_frames(video_path, frame_stride=frame_stride):
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_t = torch.from_numpy(frame_rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            frame_t = frame_t.to(device)

            with torch.no_grad():
                density_map = model(frame_t).squeeze().cpu().numpy()

            estimated_count = float(density_map.sum())
            overlay = overlay_heatmap(frame_bgr, density_map.astype(np.float32))
            writer.write(overlay)

            writer_csv.writerow([frame_idx, f"{timestamp:.3f}", f"{estimated_count:.2f}"])
            n_frames += 1

    writer.release()
    print(f"[OK] Video heatmap overlay ({n_frames} frame da xu ly): {video_out_path}")
    print(f"[OK] Time-series mat do: {csv_out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference CSRNet tren video (frame-by-frame)")
    parser.add_argument("--weights", type=Path, required=True, help="Duong dan checkpoint (.pth)")
    parser.add_argument("--video", type=Path, required=True, help="Duong dan video dau vao")
    parser.add_argument("--video-out", type=Path, required=True, help="Duong dan video overlay ket qua")
    parser.add_argument("--csv-out", type=Path, required=True, help="Duong dan file time-series .csv ket qua")
    parser.add_argument(
        "--frame-stride", type=int, default=1, help="Chi xu ly 1/N frame de giam tai (mac dinh: 1 = moi frame)"
    )
    parser.add_argument("--device", type=str, default="auto", help="'auto' | 'cpu' | 'cuda'")
    args = parser.parse_args()

    infer_video(args.weights, args.video, args.video_out, args.csv_out, args.frame_stride, args.device)


if __name__ == "__main__":
    main()
