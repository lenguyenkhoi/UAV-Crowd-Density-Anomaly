"""Chay inference CSRNet tren 1 anh, xuat density heatmap overlay + tong so nguoi uoc luong.

Cach dung:
    python -m src.density.infer --weights experiments/density/dronecrowd_csrnet/epoch_100.pth \
        --image path/to/frame.jpg --out data/inference_output/frame_density.jpg
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from src.density.model import CSRNet
from src.density.train import resolve_device
from src.utils.viz import overlay_heatmap


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference CSRNet tren 1 anh")
    parser.add_argument("--weights", type=Path, required=True, help="Duong dan checkpoint (.pth)")
    parser.add_argument("--image", type=Path, required=True, help="Duong dan anh dau vao")
    parser.add_argument("--out", type=Path, required=True, help="Duong dan luu anh overlay ket qua")
    parser.add_argument("--device", type=str, default="auto", help="'auto' | 'cpu' | 'cuda'")
    args = parser.parse_args()

    device = resolve_device(args.device)

    model = CSRNet(pretrained_backbone=False).to(device)
    checkpoint = torch.load(args.weights, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    image_bgr = cv2.imread(str(args.image))
    if image_bgr is None:
        raise FileNotFoundError(f"Khong doc duoc anh: {args.image}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    image_t = torch.from_numpy(image_rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    image_t = image_t.to(device)

    with torch.no_grad():
        density_map = model(image_t).squeeze().cpu().numpy()

    estimated_count = float(density_map.sum())
    print(f"[RESULT] {args.image.name}: uoc luong so nguoi = {estimated_count:.1f}")

    overlay = overlay_heatmap(image_bgr, density_map.astype(np.float32))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), overlay)
    print(f"[OK] Da luu overlay: {args.out}")


if __name__ == "__main__":
    main()
