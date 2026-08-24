"""Evaluate model YOLO da train tren val/test split cua VisDrone-DET.

In ra mAP@0.5, mAP@0.5:0.95, precision/recall theo tung class - dac biet chu y class
'pedestrian'/'people' vi day la class lien quan truc tiep den bai toan crowd.

Cach dung:
    python -m src.detection.evaluate --config configs/visdrone_detect.yaml --weights experiments/detection/visdrone_yolo11n/weights/best.pt
"""

import argparse
from pathlib import Path

import yaml

from src.detection.train import build_yolo_data_yaml, load_config, resolve_device
from src.utils.metrics import compute_detection_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO tren VisDrone-DET")
    parser.add_argument("--config", type=Path, required=True, help="Duong dan file config YAML")
    parser.add_argument("--weights", type=Path, required=True, help="Duong dan checkpoint (.pt) da train")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Split de danh gia")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg.get("device", "auto"))

    from ultralytics import YOLO

    data_yaml_path = Path(cfg["project"]) / "data.yaml"
    build_yolo_data_yaml(cfg, data_yaml_path)

    model = YOLO(str(args.weights))
    results = model.val(data=str(data_yaml_path), split=args.split, device=device)

    summary = compute_detection_map(results)
    print(f"[RESULT] split={args.split}")
    print(f"  mAP@0.5      : {summary['map50']:.4f}")
    print(f"  mAP@0.5:0.95 : {summary['map50_95']:.4f}")
    print(f"  Precision    : {summary['precision']:.4f}")
    print(f"  Recall       : {summary['recall']:.4f}")

    # Chi tiet theo tung class (dac biet chu y 'pedestrian'/'people')
    names = cfg["names"]
    print("\nPer-class AP@0.5:0.95:")
    for idx, ap in enumerate(results.box.maps):
        cls_name = names.get(idx, str(idx))
        print(f"  {cls_name:20s}: {ap:.4f}")


if __name__ == "__main__":
    main()
