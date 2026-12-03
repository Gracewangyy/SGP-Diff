"""Paths and atomic training records shared by the pretraining stages."""

import hashlib
import json
from pathlib import Path

from config import PACKAGE, confined as package_path


def training_output(path):
    path = package_path(path)
    if path == PACKAGE or any(path.is_relative_to(PACKAGE / name) for name in ('weights', 'data')):
        raise ValueError(f'Expected a run output outside packaged data and weights: {path}')
    path.mkdir(parents=True, exist_ok=True)
    return path


def split_paths(data, split):
    for image_dir, mask_dir in (('img', 'lab'), ('Original', 'Ground truth')):
        images = data / split / image_dir
        masks = data / split / mask_dir
        if images.is_dir() and masks.is_dir():
            return package_path(images), package_path(masks)
    raise FileNotFoundError(f'No matching image and mask directories in {data / split}')


def starts(length, window, stride):
    final = max(0, length - window)
    positions = list(range(0, final + 1, stride))
    if positions[-1] != final:
        positions.append(final)
    return positions


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def append_json(path, value):
    with path.open('a') as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + '\n')


def sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()
