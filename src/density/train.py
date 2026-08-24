"""Training loop cho CSRNet tren DroneCrowd (density map regression).

Doc toan bo hyperparameter/duong dan tu file config YAML (configs/dronecrowd_density.yaml).
Tu detect CUDA, fallback CPU neu khong co GPU. Loss = MSE giua predicted density map va
ground-truth (sau khi align kich thuoc - xem ghi chu trong `_downsample_target`).

Cach dung:
    python -m src.density.train --config configs/dronecrowd_density.yaml
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.density.dataset import DensityMapDataset
from src.density.model import CSRNet


def load_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_device(device_cfg: str) -> torch.device:
    """'auto' -> cuda neu co, nguoc lai cpu."""
    if device_cfg != "auto":
        return torch.device(device_cfg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _downsample_target(target: torch.Tensor, output_shape) -> torch.Tensor:
    """CSRNet co 3 lop maxpool o frontend -> output density map bi downsample x8 so voi
    anh dau vao. Ground-truth density map (full-res) can duoc downsample ve cung kich
    thuoc voi output truoc khi tinh loss.

    Downsample bang interpolate 'area' (trung binh cong) roi nhan lai voi ty le dien
    tich, de tong gia tri (= so nguoi uoc luong) duoc bao toan xap xi.
    """
    in_h, in_w = target.shape[-2:]
    out_h, out_w = output_shape[-2:]
    area_ratio = (in_h * in_w) / (out_h * out_w)

    down = F.interpolate(target, size=(out_h, out_w), mode="area")
    return down * area_ratio


def train_one_epoch(model, loader, optimizer, device) -> float:
    model.train()
    total_loss = 0.0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        targets_ds = _downsample_target(targets, outputs.shape)

        loss = F.mse_loss(outputs, targets_ds)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CSRNet tren DroneCrowd")
    parser.add_argument("--config", type=Path, required=True, help="Duong dan file config YAML")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg.get("device", "auto"))
    print(f"[INFO] Device: {device} (CUDA available: {torch.cuda.is_available()})")

    torch.manual_seed(cfg.get("seed", 0))

    train_ds = DensityMapDataset(cfg["data_root"], split=cfg.get("train_split", "train"), crop_size=cfg["crop_size"])
    train_loader = DataLoader(train_ds, batch_size=cfg["batch"], shuffle=True, num_workers=0)

    model = CSRNet(pretrained_backbone=cfg.get("pretrained_backbone", True)).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg.get("weight_decay", 5e-4))
    )

    out_dir = Path(cfg["project"]) / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_every = cfg.get("checkpoint_every", 5)

    for epoch in range(1, cfg["epochs"] + 1):
        avg_loss = train_one_epoch(model, train_loader, optimizer, device)
        print(f"[Epoch {epoch}/{cfg['epochs']}] loss={avg_loss:.6f}")

        if epoch % checkpoint_every == 0 or epoch == cfg["epochs"]:
            ckpt_path = out_dir / f"epoch_{epoch}.pth"
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict()}, ckpt_path)
            print(f"[OK] Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
