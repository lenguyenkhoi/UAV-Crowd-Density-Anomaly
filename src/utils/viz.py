"""Ham tien ich truc quan hoa: ve bounding box, ve heatmap overlay."""

from typing import Sequence, Tuple

import cv2
import numpy as np


def draw_bounding_boxes(
    image: np.ndarray,
    boxes: Sequence[Tuple[int, int, int, int]],
    labels: Sequence[str] = None,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    """Ve danh sach bounding box (x1, y1, x2, y2) pixel-space len anh (copy, khong sua anh goc).

    labels: ten class tuong ung tung box (optional, cung do dai voi boxes).
    """
    out = image.copy()
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
        if labels is not None:
            cv2.putText(
                out, str(labels[i]), (int(x1), max(0, int(y1) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
            )
    return out


def overlay_heatmap(image: np.ndarray, density_map: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Chong (overlay) 1 density map len anh goc de truc quan hoa, tra ve anh moi (BGR uint8).

    density_map se duoc resize ve kich thuoc anh goc va normalize [0, 1] truoc khi to mau.
    """
    if density_map.shape[:2] != image.shape[:2]:
        density_map = cv2.resize(density_map, (image.shape[1], image.shape[0]))

    dm = density_map.astype(np.float32)
    dm_max = dm.max()
    if dm_max > 0:
        dm = dm / dm_max

    heatmap = cv2.applyColorMap((dm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
