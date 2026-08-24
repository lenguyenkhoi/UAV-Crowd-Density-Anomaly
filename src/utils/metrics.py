"""Ham tinh metric dung chung cho ca 2 bai toan (detection + density)."""

from typing import Sequence

import numpy as np


def compute_mae_mse(pred_counts: Sequence[float], gt_counts: Sequence[float]) -> dict:
    """Tinh MAE va MSE giua tong so nguoi du doan va ground-truth - metric chuan trong
    crowd counting literature.

    pred_counts, gt_counts: danh sach so luong (1 gia tri / anh hoac frame).
    Tra ve dict {"mae": float, "mse": float}.
    """
    if len(pred_counts) != len(gt_counts):
        raise ValueError("pred_counts va gt_counts phai cung do dai")
    if len(pred_counts) == 0:
        raise ValueError("Danh sach rong, khong the tinh MAE/MSE")

    pred = np.asarray(pred_counts, dtype=np.float64)
    gt = np.asarray(gt_counts, dtype=np.float64)

    mae = float(np.mean(np.abs(pred - gt)))
    mse = float(np.mean((pred - gt) ** 2))
    return {"mae": mae, "mse": mse}


def compute_detection_map(model_results) -> dict:
    """Wrapper quanh metric mAP tra ve boi ultralytics sau khi validate.

    `model_results` la doi tuong tra ve tu `YOLO(...).val(...)` cua ultralytics. Ham nay
    chi trich xuat cac truong quan trong ra dict de tien log/luu, KHONG tu tinh lai mAP -
    moi so lieu deu lay tu ket qua that cua ultralytics.
    """
    box = getattr(model_results, "box", None)
    if box is None:
        raise ValueError("model_results khong co thuoc tinh 'box' - kiem tra lai output cua YOLO.val()")

    return {
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
    }
