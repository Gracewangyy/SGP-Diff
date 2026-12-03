"""Convert img/lab binary masks into a train/valid COCO dataset for LoRA."""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from scipy import ndimage


EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy")


def matching_mask(root, name):
    for suffix in EXTENSIONS:
        path = root / f"{Path(name).stem}{suffix}"
        if path.is_file():
            return path
    raise FileNotFoundError(f"No label for {name} under {root}")


def mask_array(path):
    array = np.load(path) if path.suffix.lower() == ".npy" else np.asarray(Image.open(path).convert("L"))
    return (array > (127 if array.max() > 1 else 0)).astype(np.uint8)


def dimensions(path):
    if path.suffix.lower() == ".npy":
        array = np.load(path)
        return int(array.shape[0]), int(array.shape[1])
    with Image.open(path) as image:
        return image.height, image.width


def encode_components(mask, semantic_union):
    if semantic_union:
        binary = np.asfortranarray(mask)
        if binary.any():
            ys, xs = np.nonzero(binary)
            x, y = int(xs.min()), int(ys.min())
            width, height = int(xs.max()) - x + 1, int(ys.max()) - y + 1
            yield mask_utils.encode(binary), [x, y, width, height], len(xs)
        return

    labels, _ = ndimage.label(mask)
    binary = np.zeros(mask.shape, dtype=np.uint8, order="F")
    for component, region in enumerate(ndimage.find_objects(labels), 1):
        component_mask = labels[region] == component
        binary[region] = component_mask
        rows, cols = region
        bbox = [cols.start, rows.start, cols.stop - cols.start, rows.stop - rows.start]
        yield mask_utils.encode(binary), bbox, int(component_mask.sum())
        binary[region] = 0


def write_split(
    output_root, split, files, label_root, category_name, semantic_union=False
):
    directory = output_root / split
    directory.mkdir(parents=True, exist_ok=True)
    images, annotations, annotation_id = [], [], 1
    for image_id, image_path in enumerate(files, 1):
        height, width = dimensions(image_path)
        destination = directory / image_path.name
        if not destination.exists():
            os.symlink(os.path.relpath(image_path.resolve(), directory), destination)
        images.append({"id": image_id, "file_name": image_path.name, "height": height, "width": width})
        mask = mask_array(matching_mask(label_root, image_path.name))
        for rle, bbox, area in encode_components(mask, semantic_union):
            rle["counts"] = rle["counts"].decode("ascii")
            annotations.append({"id": annotation_id, "image_id": image_id, "category_id": 1,
                                "segmentation": rle, "area": area, "bbox": bbox, "iscrowd": 0})
            annotation_id += 1
    payload = {
        "images": images,
        "annotations": annotations,
        "categories": [{
            "id": 1,
            "name": str(category_name),
            "supercategory": "segmentation_target",
        }],
    }
    with (directory / "_annotations.coco.json").open("w") as handle:
        json.dump(payload, handle)
