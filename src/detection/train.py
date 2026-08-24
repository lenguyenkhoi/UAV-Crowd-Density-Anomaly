"""Train YOLO (ultralytics) tren VisDrone-DET.

Doc toan bo hyperparameter/duong dan tu file config YAML (configs/visdrone_detect.yaml) -
khong hardcode trong code. Tu detect CUDA, fallback CPU neu khong co GPU.

Cach dung:
    python -m src.detection.train --config configs/visdrone_detect.yaml
"""

import argparse
from pathlib import Path

import torch
import yaml


def load_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_device(device_cfg: str) -> str:
    """'auto' -> '0' neu co CUDA, nguoc lai 'cpu'. Gia tri khac duoc giu nguyen."""
    if device_cfg != "auto":
        return device_cfg
    return "0" if torch.cuda.is_available() else "cpu"


def build_yolo_data_yaml(cfg: dict, out_path: Path) -> Path:
    """Ultralytics YOLO can 1 file data-yaml rieng (path/train/val/names) - sinh tu config chung."""
    data_yaml = {
        "path": str(Path(cfg["data_root"]).resolve()),
        "train": cfg["train"],
        "val": cfg["val"],
        "test": cfg.get("test"),
        "names": cfg["names"],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, allow_unicode=True, sort_keys=False)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO tren VisDrone-DET")
    parser.add_argument("--config", type=Path, required=True, help="Duong dan file config YAML")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg.get("device", "auto"))
    print(f"[INFO] Device: {device} (CUDA available: {torch.cuda.is_available()})")

    from ultralytics import YOLO

    data_yaml_path = Path(cfg["project"]) / "data.yaml"
    build_yolo_data_yaml(cfg, data_yaml_path)

    model = YOLO(cfg["model"])
    model.train(
        data=str(data_yaml_path),
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        epochs=cfg["epochs"],
        lr0=cfg.get("lr0", 0.01),
        patience=cfg.get("patience", 20),
        optimizer=cfg.get("optimizer", "auto"),
        workers=cfg.get("workers", 4),
        seed=cfg.get("seed", 0),
        device=device,
        project=cfg["project"],
        name=cfg["run_name"],
    )


if __name__ == "__main__":
    main()
