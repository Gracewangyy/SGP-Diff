"""Mask-only dataset for Stage 0 VAE pretraining."""

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset

from .common import package_path, starts

ImageFile.LOAD_TRUNCATED_IMAGES = True
MASK_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy")


def load_mask(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        array = np.load(path)
    else:
        with Image.open(path) as image:
            array = np.asarray(image.convert("L"))
    if array.ndim == 3:
        array = array[..., 0]
    threshold = 127.0 if float(array.max()) > 1.5 else 0.5
    return (array > threshold).astype(np.float32)[None]


def crop_pad(mask, y, x, height, width):
    crop = mask[..., y : min(y + height, mask.shape[-2]), x : min(x + width, mask.shape[-1])]
    pad_h, pad_w = height - crop.shape[-2], width - crop.shape[-1]
    if pad_h > 0 or pad_w > 0:
        crop = np.pad(crop, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant")
    return crop


class MaskDataset(Dataset):
    def __init__(
        self,
        data_dir,
        split="train",
        image_size=512,
        random_crops=True,
        augment=False,
        min_foreground_pixels=32,
        resize_to_image_size=False,
        sliding_windows=False,
        stride=512,
        crop_mask_before_threshold=False,
    ):
        split_root = Path(data_dir) / split
        self.mask_root = package_path(split_root / 'lab')
        if not self.mask_root.is_dir():
            self.mask_root = package_path(split_root / 'Ground truth')
        self.image_size = int(image_size)
        self.random_crops = bool(random_crops)
        self.augment = bool(augment)
        self.min_foreground_pixels = int(min_foreground_pixels)
        self.resize_to_image_size = bool(resize_to_image_size)
        self.sliding_windows = bool(sliding_windows)
        self.stride = max(1, int(stride))
        self.crop_mask_before_threshold = crop_mask_before_threshold
        if self.sliding_windows and self.resize_to_image_size:
            raise ValueError("sliding_windows and resize_to_image_size are exclusive")
        if not self.mask_root.is_dir():
            raise FileNotFoundError(f"Missing mask directory: {self.mask_root}")
        self.cases = sorted(path.name for path in self.mask_root.iterdir() if path.suffix.lower() in MASK_EXTENSIONS)
        if not self.cases:
            raise ValueError(f"No masks found under {self.mask_root}")
        self.samples = []
        self.first_sample = {}
        for name in self.cases:
            self.first_sample[name] = len(self.samples)
            path = package_path(self.mask_root / name)
            if self.sliding_windows:
                if path.suffix.lower() == '.npy':
                    height, width = np.load(path, mmap_mode='r').shape[:2]
                else:
                    with Image.open(path) as image:
                        width, height = image.size
                self.samples.extend((name, y, x) for y in self._starts(height) for x in self._starts(width))
            else:
                self.samples.append((name, None, None))

    def __len__(self):
        return len(self.samples)

    def _starts(self, length):
        return starts(length, self.image_size, self.stride)

    def _random_origin(self, mask):
        max_y = max(0, mask.shape[-2] - self.image_size)
        max_x = max(0, mask.shape[-1] - self.image_size)
        y = x = 0
        for _ in range(12):
            y = random.randint(0, max_y) if max_y else 0
            x = random.randint(0, max_x) if max_x else 0
            if crop_pad(mask, y, x, self.image_size, self.image_size).sum() >= self.min_foreground_pixels:
                break
        return y, x

    def __getitem__(self, index):
        name, fixed_y, fixed_x = self.samples[index]
        path = self.mask_root / name
        if self.crop_mask_before_threshold and fixed_y is not None:
            with Image.open(path) as image:
                mask = np.asarray(image.convert('L').crop((fixed_x, fixed_y, fixed_x + self.image_size,
                                                         fixed_y + self.image_size)))
            threshold = 127.0 if float(mask.max()) > 1.5 else .5
            return {'mask': torch.from_numpy((mask > threshold).astype(np.float32))[None]}
        mask = load_mask(path)
        if self.resize_to_image_size:
            mask = torch.from_numpy(mask).unsqueeze(0)
            mask = torch.nn.functional.interpolate(mask, size=(self.image_size, self.image_size), mode="nearest")[0].numpy()
        elif fixed_y is not None:
            mask = crop_pad(mask, int(fixed_y), int(fixed_x), self.image_size, self.image_size)
        else:
            y, x = self._random_origin(mask)
            mask = crop_pad(mask, y, x, self.image_size, self.image_size)
        if self.augment:
            if random.random() < 0.5:
                mask = mask[..., ::-1].copy()
            if random.random() < 0.5:
                mask = mask[..., ::-1, :].copy()
            if random.random() < 0.5:
                mask = np.rot90(mask, random.randint(1, 3), axes=(-2, -1)).copy()
        return {"mask": torch.from_numpy(mask.copy()).float()}


def build_loader(batch_size=1, shuffle=False, num_workers=0, **dataset_kwargs):
    return DataLoader(
        MaskDataset(**dataset_kwargs),
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
    )
