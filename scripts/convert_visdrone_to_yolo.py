"""Convert annotation VisDrone-DET (format .txt goc) sang format YOLO.

Format goc VisDrone (moi dong trong file .txt annotation):
    <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>

Format YOLO (moi dong, normalized 0-1, class index 0-based):
    <class> <x_center> <y_center> <width> <height>

VisDrone dung object_category 0 = "ignored regions" va 11 = "others" - hai category nay
KHONG thuoc 10 class chinh thuc nen se bi bo qua khi convert. object_category 1..10 map
sang class index 0..9 (tru di 1).

TODO(nguoi dung): sau khi tai VisDrone that (scripts/download_visdrone.py), thu muc anh/annotation
goc thuong co dang:
    VisDrone2019-DET-train/images/*.jpg
    VisDrone2019-DET-train/annotations/*.txt
Hay kiem tra dung cau truc that truoc khi chay convert quy mo lon.

Cach dung:
    python scripts/convert_visdrone_to_yolo.py --src data/raw/visdrone --dst data/processed/visdrone_yolo
"""

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

# object_category trong VisDrone khong thuoc 10 class chinh thuc, phai bo qua khi convert
IGNORED_CATEGORIES = {0, 11}


def convert_line(line: str, img_w: int, img_h: int) -> Optional[Tuple[int, float, float, float, float]]:
    """Convert 1 dong annotation VisDrone sang 1 dong YOLO (normalized).

    Tra ve None neu dong nay thuoc category bi bo qua (ignored regions / others)
    hoac dong rong / khong parse duoc.
    """
    line = line.strip()
    if not line:
        return None

    parts = line.split(",")
    if len(parts) < 6:
        return None

    bbox_left, bbox_top, bbox_w, bbox_h = (float(p) for p in parts[:4])
    object_category = int(parts[5])

    if object_category in IGNORED_CATEGORIES:
        return None

    # VisDrone category 1..10 -> YOLO class index 0..9
    cls = object_category - 1
    if not (0 <= cls <= 9):
        return None

    x_center = (bbox_left + bbox_w / 2) / img_w
    y_center = (bbox_top + bbox_h / 2) / img_h
    w_norm = bbox_w / img_w
    h_norm = bbox_h / img_h

    return cls, x_center, y_center, w_norm, h_norm


def convert_annotation_file(src_txt: Path, img_w: int, img_h: int) -> List[str]:
    """Convert toan bo 1 file annotation VisDrone sang list cac dong YOLO (string)."""
    yolo_lines = []
    with open(src_txt, "r", encoding="utf-8") as f:
        for line in f:
            result = convert_line(line, img_w, img_h)
            if result is None:
                continue
            cls, xc, yc, w, h = result
            yolo_lines.append(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    return yolo_lines


def _image_size(img_path: Path) -> Tuple[int, int]:
    """Doc kich thuoc anh (width, height). Tach rieng de de mock trong test."""
    import cv2  # import cuc bo de script khong bat buoc cv2 khi chi goi ham convert_line/convert_annotation_file

    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Khong doc duoc anh: {img_path}")
    h, w = img.shape[:2]
    return w, h


def convert_split(src_dir: Path, dst_dir: Path, split_name: str) -> None:
    """Convert 1 split (train/val/test) tu cau truc VisDrone sang cau truc YOLO.

    Ky vong cau truc dau vao:
        src_dir/images/*.jpg
        src_dir/annotations/*.txt
    Ket qua ghi ra:
        dst_dir/images/<split_name>/*.jpg (copy hoac symlink)
        dst_dir/labels/<split_name>/*.txt
    """
    images_src = src_dir / "images"
    annotations_src = src_dir / "annotations"

    images_dst = dst_dir / "images" / split_name
    labels_dst = dst_dir / "labels" / split_name
    images_dst.mkdir(parents=True, exist_ok=True)
    labels_dst.mkdir(parents=True, exist_ok=True)

    if not annotations_src.exists():
        print(f"[WARN] Khong tim thay thu muc annotation: {annotations_src}")
        return

    for txt_path in sorted(annotations_src.glob("*.txt")):
        img_path = images_src / f"{txt_path.stem}.jpg"
        if not img_path.exists():
            print(f"[WARN] Bo qua {txt_path.name}: khong tim thay anh tuong ung {img_path}")
            continue

        img_w, img_h = _image_size(img_path)
        yolo_lines = convert_annotation_file(txt_path, img_w, img_h)

        out_txt = labels_dst / txt_path.name
        out_txt.write_text("\n".join(yolo_lines), encoding="utf-8")

        out_img = images_dst / img_path.name
        if not out_img.exists():
            out_img.write_bytes(img_path.read_bytes())

    print(f"[OK] Da convert split '{split_name}': {annotations_src} -> {labels_dst}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert VisDrone-DET annotation sang format YOLO")
    parser.add_argument("--src", type=Path, required=True, help="Thu muc goc chua du lieu VisDrone raw")
    parser.add_argument("--dst", type=Path, required=True, help="Thu muc dich (format YOLO)")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["VisDrone2019-DET-train", "VisDrone2019-DET-val"],
        help="Danh sach ten thu muc split can convert (mac dinh: train + val)",
    )
    args = parser.parse_args()

    split_name_map = {"VisDrone2019-DET-train": "train", "VisDrone2019-DET-val": "val", "VisDrone2019-DET-test-dev": "test"}

    for split_dir_name in args.splits:
        split_src = args.src / split_dir_name
        if not split_src.exists():
            print(f"[WARN] Khong tim thay thu muc split: {split_src} (bo qua)")
            continue
        split_name = split_name_map.get(split_dir_name, split_dir_name)
        convert_split(split_src, args.dst, split_name)


if __name__ == "__main__":
    main()
