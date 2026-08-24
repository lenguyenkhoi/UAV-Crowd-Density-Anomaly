"""Evaluate CSRNet da train: tinh MAE va MSE giua tong predicted count va ground-truth
count tren tap test - dung metric chuan trong crowd counting literature.

Cach dung:
    python -m src.density.evaluate --config configs/dronecrowd_density.yaml --weights experiments/density/dronecrowd_csrnet/epoch_100.pth
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.density.dataset import DensityMapDataset
from src.density.model import CSRNet
from src.density.train import resolve_device
from src.utils.metrics import compute_mae_mse


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CSRNet tren DroneCrowd")
    parser.add_argument("--config", type=Path, required=True, help="Duong dan file config YAML")
    parser.add_argument("--weights", type=Path, required=True, help="Duong dan checkpoint (.pth) da train")
    parser.add_argument("--split", type=str, default="test", help="Split de danh gia (mac dinh: test)")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        import yaml

        cfg = yaml.safe_load(f)

    device = resolve_device(cfg.get("device", "auto"))

    dataset = DensityMapDataset(cfg["data_root"], split=args.split, crop_size=cfg["crop_size"], augment=False)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    model = CSRNet(pretrained_backbone=False).to(device)
    checkpoint = torch.load(args.weights, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    pred_counts, gt_counts = [], []
    with torch.no_grad():
        for image, target in loader:
            image, target = image.to(device), target.to(device)
            output = model(image)

            pred_counts.append(output.sum().item())
            gt_counts.append(target.sum().item())

    metrics = compute_mae_mse(pred_counts, gt_counts)
    print(f"[RESULT] split={args.split} n_samples={len(pred_counts)}")
    print(f"  MAE: {metrics['mae']:.4f}")
    print(f"  MSE: {metrics['mse']:.4f}")


if __name__ == "__main__":
    main()
