"""Ham tien ich doc/ghi video theo frame generator, dung chung cho infer_video.py va
track_video.py. Khong load toan bo video vao RAM cung luc - dung cv2.VideoCapture doc
tung frame va cv2.VideoWriter ghi tung frame.
"""

from pathlib import Path
from typing import Iterator, Tuple

import cv2
import numpy as np


def get_video_properties(video_path: Path) -> dict:
    """Lay FPS, kich thuoc, tong so frame cua 1 video (khong doc noi dung frame)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Khong mo duoc video: {video_path}")
    props = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return props


def iter_video_frames(video_path: Path, frame_stride: int = 1) -> Iterator[Tuple[int, float, np.ndarray]]:
    """Sinh tung frame cua video theo generator (khong load toan bo video vao RAM).

    Yield: (frame_idx, timestamp_sec, frame_bgr) - frame_idx la index frame GOC trong
    video (khong bi anh huong boi frame_stride), timestamp_sec tinh tu fps goc.
    frame_stride > 1: bo qua bot frame (vd. stride=5 -> chi xu ly 1/5 so frame) de giam tai.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Khong mo duoc video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % frame_stride == 0:
                yield frame_idx, frame_idx / fps, frame
            frame_idx += 1
    finally:
        cap.release()


def open_video_writer(out_path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    """Mo 1 VideoWriter de ghi video output theo frame (dung chung fourcc mp4v)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise IOError(f"Khong mo duoc VideoWriter cho: {out_path}")
    return writer
