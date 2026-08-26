"""Trich xuat frame tu 1 video hoac 1 thu muc video ra anh, co the sample theo FPS mong
muon (khong nhat thiet lay het moi frame goc). Dung khi can trich frame tu video
DroneCrowd/VisDrone-VID de tien xu ly hoac de test.

Cach dung:
    python scripts/extract_frames_from_video.py --src path/to/video.mp4 --dst data/processed/frames
    python scripts/extract_frames_from_video.py --src path/to/video_dir --dst data/processed/frames --fps 2
"""

import argparse
from pathlib import Path

import cv2

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def extract_frames(video_path: Path, dst_dir: Path, target_fps: float = None) -> int:
    """Trich frame tu 1 video, ghi anh .jpg vao dst_dir/<ten_video>/frame_000000.jpg.

    target_fps: neu None, lay het moi frame goc. Neu duoc set, chi lay 1 frame moi
    round(video_fps / target_fps) frame goc de dat xap xi target_fps mong muon.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Khong mo duoc video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, round(video_fps / target_fps)) if target_fps else 1

    out_dir = dst_dir / video_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_idx, n_saved = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % stride == 0:
            out_path = out_dir / f"frame_{frame_idx:06d}.jpg"
            cv2.imwrite(str(out_path), frame)
            n_saved += 1
        frame_idx += 1

    cap.release()
    return n_saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Trich xuat frame tu video ra anh")
    parser.add_argument("--src", type=Path, required=True, help="1 video hoac 1 thu muc chua video")
    parser.add_argument("--dst", type=Path, required=True, help="Thu muc dich luu frame")
    parser.add_argument(
        "--fps", type=float, default=None, help="Sample toi FPS mong muon (mac dinh: lay het moi frame goc)"
    )
    args = parser.parse_args()

    video_paths = (
        [args.src] if args.src.is_file() else sorted(p for p in args.src.rglob("*") if p.suffix.lower() in VIDEO_EXTS)
    )
    if not video_paths:
        print(f"[WARN] Khong tim thay video nao trong: {args.src}")
        return

    for video_path in video_paths:
        n_saved = extract_frames(video_path, args.dst, target_fps=args.fps)
        print(f"[OK] {video_path.name}: da luu {n_saved} frame -> {args.dst / video_path.stem}")


if __name__ == "__main__":
    main()
