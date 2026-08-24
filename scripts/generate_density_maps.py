"""Sinh ground-truth density map cho DroneCrowd tu annotation diem dau nguoi.

Moi diem dau nguoi (x, y) duoc "trai" thanh mot Gaussian blob 2D tren mot density map co
cung kich thuoc anh goc. Tong gia tri toan bo density map xap xi bang so diem gan nhan
(sai so nho do hieu ung Gaussian bi cat o vien anh).

TODO(nguoi dung): sau khi tai DroneCrowd that (scripts/download_dronecrowd.py), kiem tra
dung format annotation that (thuong la file .txt/.mat chua toa do diem dau nguoi moi
frame) truoc khi chay quy mo lon - annotation loader trong file nay chi la khung, co the
can chinh sua theo format that cua dataset.

Cach dung:
    python scripts/generate_density_maps.py --src data/raw/dronecrowd --dst data/processed/dronecrowd_density --sigma 8
"""

import argparse
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter


def points_to_density_map(
    points: Iterable[Tuple[float, float]], img_h: int, img_w: int, sigma: float = 8.0
) -> np.ndarray:
    """Sinh density map tu danh sach diem dau nguoi bang Gaussian kernel.

    points: iterable cac tuple (x, y) toa do diem dau nguoi trong he toa do anh
            (x: cot/ngang trong [0, img_w), y: hang/doc trong [0, img_h)).
    Tra ve: np.ndarray shape (img_h, img_w), dtype float32.
             sum(density_map) xap xi = so diem hop le (nam trong anh).
    """
    density_map = np.zeros((img_h, img_w), dtype=np.float32)

    for x, y in points:
        xi = int(round(x))
        yi = int(round(y))
        if 0 <= xi < img_w and 0 <= yi < img_h:
            density_map[yi, xi] += 1.0

    if density_map.sum() == 0:
        return density_map

    return gaussian_filter(density_map, sigma=sigma, mode="constant")


def load_points_from_annotation(annotation_path: Path) -> list:
    """Doc danh sach diem dau nguoi tu 1 file annotation DroneCrowd.

    KHUNG (skeleton) - can dieu chinh theo format that cua file annotation sau khi tai
    dataset that. Gia dinh tam thoi: moi dong file .txt la "x,y" hoac "x y".
    """
    points = []
    with open(annotation_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sep = "," if "," in line else None
            parts = line.split(sep)
            if len(parts) < 2:
                continue
            x, y = float(parts[0]), float(parts[1])
            points.append((x, y))
    return points


def main() -> None:
    parser = argparse.ArgumentParser(description="Sinh ground-truth density map cho DroneCrowd")
    parser.add_argument("--src", type=Path, required=True, help="Thu muc goc chua du lieu DroneCrowd raw")
    parser.add_argument("--dst", type=Path, required=True, help="Thu muc dich luu density map (.npy)")
    parser.add_argument("--sigma", type=float, default=8.0, help="Sigma cho Gaussian kernel (mac dinh: 8)")
    args = parser.parse_args()

    if not args.src.exists():
        print(f"[WARN] Khong tim thay thu muc nguon: {args.src}. Chua co du lieu de xu ly.")
        return

    args.dst.mkdir(parents=True, exist_ok=True)

    annotation_files = sorted(args.src.rglob("*.txt"))
    if not annotation_files:
        print(f"[WARN] Khong tim thay file annotation (.txt) nao trong {args.src}")
        return

    for ann_path in annotation_files:
        points = load_points_from_annotation(ann_path)
        # TODO(nguoi dung): thay 1080/1920 bang kich thuoc anh that (doc tu anh tuong ung)
        density_map = points_to_density_map(points, img_h=1080, img_w=1920, sigma=args.sigma)

        out_path = args.dst / f"{ann_path.stem}.npy"
        np.save(out_path, density_map)
        print(f"[OK] {ann_path.name}: {len(points)} diem -> {out_path} (sum={density_map.sum():.1f})")


if __name__ == "__main__":
    main()
