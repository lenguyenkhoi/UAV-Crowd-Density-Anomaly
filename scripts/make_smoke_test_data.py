"""Sinh du lieu gia (dummy/synthetic) toi thieu de smoke-test toan bo pipeline.

Muc dich: verify code khong loi (load data -> forward pass -> backward pass -> save
checkpoint) MA KHONG CAN tai dataset that. Du lieu sinh ra o day hoan toan gia (random),
KHONG dai dien cho phan bo du lieu that, chi dung de test pipeline.

Sinh 2 bo du lieu gia:
  1. Detection (kieu VisDrone): vai anh random + vai bounding box gia, dung format YOLO,
     ghi vao data/processed/visdrone_yolo/{images,labels}/{train,val}.
  2. Density (kieu DroneCrowd): vai anh random + vai diem gia + density map tuong ung,
     ghi vao data/processed/dronecrowd_density/{train,val}/{images,density_maps}.

Cach dung:
    python scripts/make_smoke_test_data.py
    python scripts/make_smoke_test_data.py --n-images 4 --img-size 128
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.generate_density_maps import points_to_density_map  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _save_random_image(path: Path, size: int, seed: int) -> None:
    import cv2

    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, size=(size, size, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def make_detection_smoke_data(dst: Path, n_images: int, img_size: int, n_classes: int = 10) -> None:
    """Sinh du lieu detection gia dang YOLO format (kieu VisDrone da convert)."""
    for split, count in [("train", n_images), ("val", max(1, n_images // 2))]:
        images_dir = dst / "images" / split
        labels_dir = dst / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        for i in range(count):
            rng = random.Random(f"{split}-{i}")
            img_path = images_dir / f"fake_{i:03d}.jpg"
            _save_random_image(img_path, img_size, seed=i)

            n_boxes = rng.randint(1, 5)
            lines = []
            for _ in range(n_boxes):
                cls = rng.randint(0, n_classes - 1)
                xc, yc = rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9)
                w, h = rng.uniform(0.02, 0.15), rng.uniform(0.02, 0.15)
                lines.append(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

            label_path = labels_dir / f"fake_{i:03d}.txt"
            label_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"[OK] Da sinh detection smoke-test data tai: {dst}")


def make_density_smoke_data(dst: Path, n_images: int, img_size: int, sigma: float = 4.0) -> None:
    """Sinh du lieu density gia (anh + diem dau nguoi + density map tuong ung)."""
    for split, count in [("train", n_images), ("val", max(1, n_images // 2))]:
        images_dir = dst / split / "images"
        density_dir = dst / split / "density_maps"
        images_dir.mkdir(parents=True, exist_ok=True)
        density_dir.mkdir(parents=True, exist_ok=True)

        for i in range(count):
            rng = np.random.default_rng(i)
            img_path = images_dir / f"fake_{i:03d}.jpg"
            _save_random_image(img_path, img_size, seed=i)

            n_points = int(rng.integers(3, 15))
            points = [
                (float(rng.uniform(0, img_size)), float(rng.uniform(0, img_size)))
                for _ in range(n_points)
            ]
            density_map = points_to_density_map(points, img_h=img_size, img_w=img_size, sigma=sigma)

            density_path = density_dir / f"fake_{i:03d}.npy"
            np.save(density_path, density_map)

    print(f"[OK] Da sinh density smoke-test data tai: {dst}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sinh du lieu gia de smoke-test pipeline")
    parser.add_argument("--n-images", type=int, default=6, help="So anh 'train' gia moi bai toan (mac dinh: 6)")
    parser.add_argument("--img-size", type=int, default=64, help="Kich thuoc anh gia, pixel (mac dinh: 64)")
    parser.add_argument(
        "--detection-dst",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "visdrone_yolo",
        help="Thu muc dich cho du lieu detection gia",
    )
    parser.add_argument(
        "--density-dst",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "dronecrowd_density",
        help="Thu muc dich cho du lieu density gia",
    )
    args = parser.parse_args()

    print("Dang sinh du lieu GIA (khong phai du lieu that) de smoke-test pipeline...")
    make_detection_smoke_data(args.detection_dst, args.n_images, args.img_size)
    make_density_smoke_data(args.density_dst, args.n_images, args.img_size)
    print("Hoan tat. Co the chay 'pytest' de kiem tra cac script convert/generate.")


if __name__ == "__main__":
    main()
