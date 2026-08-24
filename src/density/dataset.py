"""PyTorch Dataset cho crowd density estimation (DroneCrowd da tien xu ly).

Ky vong cau truc thu muc (sinh boi scripts/generate_density_maps.py hoac
scripts/make_smoke_test_data.py):
    <root>/<split>/images/*.jpg
    <root>/<split>/density_maps/*.npy   (cung ten file, khac duoi)
"""

import random
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class DensityMapDataset(Dataset):
    def __init__(self, root: str, split: str = "train", crop_size: int = 256, augment: bool = True):
        self.images_dir = Path(root) / split / "images"
        self.density_dir = Path(root) / split / "density_maps"
        self.crop_size = crop_size
        self.augment = augment and split == "train"

        if not self.images_dir.exists():
            raise FileNotFoundError(f"Khong tim thay thu muc anh: {self.images_dir}")

        self.image_paths = sorted(self.images_dir.glob("*.jpg"))
        if len(self.image_paths) == 0:
            raise RuntimeError(f"Khong co anh nao trong {self.images_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def _random_crop(self, image: np.ndarray, density_map: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h, w = image.shape[:2]
        crop = self.crop_size
        if h <= crop or w <= crop:
            # Anh nho hon crop_size (vd smoke-test data) -> resize thay vi crop
            image = cv2.resize(image, (crop, crop))
            density_map = cv2.resize(density_map, (crop, crop))
            return image, density_map

        top = random.randint(0, h - crop)
        left = random.randint(0, w - crop)
        return image[top : top + crop, left : left + crop], density_map[top : top + crop, left : left + crop]

    def __getitem__(self, idx: int):
        img_path = self.image_paths[idx]
        density_path = self.density_dir / f"{img_path.stem}.npy"

        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        density_map = np.load(density_path)

        image, density_map = self._random_crop(image, density_map)

        if self.augment and random.random() < 0.5:
            image = np.ascontiguousarray(np.fliplr(image))
            density_map = np.ascontiguousarray(np.fliplr(density_map))

        image_t = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        density_t = torch.from_numpy(density_map).unsqueeze(0).float()

        return image_t, density_t
