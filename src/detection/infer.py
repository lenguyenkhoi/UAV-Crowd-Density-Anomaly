"""Chay inference YOLO tren 1 anh hoac 1 thu muc anh, ve bounding box, luu anh ket qua.

Cach dung:
    python -m src.detection.infer --weights experiments/detection/visdrone_yolo11n/weights/best.pt \
        --source path/to/image_or_dir --out data/inference_output
"""

import argparse
from pathlib import Path

import cv2

from src.detection.train import resolve_device
from src.utils.viz import draw_bounding_boxes

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _iter_images(source: Path):
    if source.is_file():
        yield source
    else:
        for p in sorted(source.iterdir()):
            if p.suffix.lower() in IMAGE_EXTS:
                yield p


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference YOLO tren anh/thu muc anh")
    parser.add_argument("--weights", type=Path, required=True, help="Duong dan checkpoint (.pt)")
    parser.add_argument("--source", type=Path, required=True, help="1 anh hoac 1 thu muc anh")
    parser.add_argument("--out", type=Path, default=Path("data/inference_output"), help="Thu muc luu ket qua")
    parser.add_argument("--conf", type=float, default=0.25, help="Nguong confidence")
    parser.add_argument("--device", type=str, default="auto", help="'auto' | 'cpu' | '0' ...")
    args = parser.parse_args()

    from ultralytics import YOLO

    device = resolve_device(args.device)
    model = YOLO(str(args.weights))
    args.out.mkdir(parents=True, exist_ok=True)

    for img_path in _iter_images(args.source):
        results = model.predict(source=str(img_path), conf=args.conf, device=device, verbose=False)
        result = results[0]

        image = cv2.imread(str(img_path))
        boxes = result.boxes.xyxy.cpu().numpy().tolist()
        cls_ids = result.boxes.cls.cpu().numpy().astype(int).tolist()
        names = [result.names[c] for c in cls_ids]

        annotated = draw_bounding_boxes(image, boxes, labels=names)
        out_path = args.out / img_path.name
        cv2.imwrite(str(out_path), annotated)
        print(f"[OK] {img_path.name}: {len(boxes)} detections -> {out_path}")


if __name__ == "__main__":
    main()
