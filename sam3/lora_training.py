"""SAM3 COCO training samples, model construction, and shared matching loss."""

from collections import defaultdict
from dataclasses import fields, is_dataclass
from pathlib import Path
import json

import numpy as np
from PIL import Image as PILImage
import pycocotools.mask as mask_utils
import torch
from torch.optim import AdamW
from torch.utils.data import Dataset
from torchvision.transforms import v2

from sam3.lora_layers import LoRAConfig, apply_lora_to_model, count_parameters
from sam3.model_builder import build_sam3_image_model
from sam3.model.model_misc import SAM3Output
from sam3.train.data.collator import collate_fn_api
from sam3.train.data.sam3_image_dataset import Datapoint, Image, Object, FindQueryLoaded, InferenceMetadata
from sam3.train.loss.loss_fns import IABCEMdetr, Boxes, Masks, CORE_LOSS_KEY
from sam3.train.loss.sam3_loss import Sam3LossWrapper
from sam3.train.matcher import BinaryHungarianMatcherV2, BinaryOneToManyMatcher


class COCOSegmentDataset(Dataset):
    """Dataset class for COCO format segmentation data"""
    def __init__(self, data_dir, split="train", random_crop_size=0, crop_attempts=12,
                 *, mask_interpolation="nearest", lowercase_prompt=True, decode_before_crop=False):
        """
        Args:
            data_dir: Root directory containing train/valid/test folders
            split: One of 'train', 'valid', 'test'
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.split_dir = self.data_dir / split
        self.random_crop_size = int(random_crop_size or 0)
        self.crop_attempts = int(crop_attempts)
        self.mask_interpolation = mask_interpolation
        self.lowercase_prompt = lowercase_prompt
        self.decode_before_crop = decode_before_crop

        # Load COCO annotations
        ann_file = self.split_dir / "_annotations.coco.json"
        if not ann_file.exists():
            raise FileNotFoundError(f"COCO annotation file not found: {ann_file}")

        with open(ann_file, 'r') as f:
            self.coco_data = json.load(f)

        # Build index: image_id -> image info
        self.images = {img['id']: img for img in self.coco_data['images']}
        self.image_ids = sorted(list(self.images.keys()))

        # Build index: image_id -> list of annotations
        self.img_to_anns = {}
        for ann in self.coco_data['annotations']:
            img_id = ann['image_id']
            if img_id not in self.img_to_anns:
                self.img_to_anns[img_id] = []
            self.img_to_anns[img_id].append(ann)

        # Load categories
        self.categories = {cat['id']: cat['name'] for cat in self.coco_data['categories']}
        print(f"Loaded COCO dataset: {split} split")
        print(f"  Images: {len(self.image_ids)}")
        print(f"  Annotations: {len(self.coco_data['annotations'])}")
        print(f"  Categories: {self.categories}")
        if self.random_crop_size > 0:
            print(f"  Random crop: {self.random_crop_size}x{self.random_crop_size}")

        self.resolution = 1008
        self.transform = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    def __len__(self):
        return len(self.image_ids)

    def _mask_rle(self, ann, height, width):
        segmentation = ann.get("segmentation", None)
        if not segmentation:
            return None
        if isinstance(segmentation, dict):
            return segmentation
        if isinstance(segmentation, list):
            return mask_utils.merge(mask_utils.frPyObjects(segmentation, height, width))
        print(f"Warning: Unknown segmentation format: {type(segmentation)}")
        return None

    def _sample_crop_box(self, rles, width, height):
        crop = self.random_crop_size
        if crop <= 0 or (width <= crop and height <= crop):
            return 0, 0, width, height

        max_x = max(0, width - crop)
        max_y = max(0, height - crop)
        union = None
        if rles:
            valid_rles = [rle for rle in rles if rle is not None]
            if valid_rles:
                union = mask_utils.decode(mask_utils.merge(valid_rles)).astype(bool)
            else:
                union = np.zeros((height, width), dtype=bool)

        best = (0, 0, min(crop, width), min(crop, height))
        for _ in range(max(1, self.crop_attempts)):
            if union is not None and union.any() and np.random.random() < 0.75:
                ys, xs = np.where(union)
                index = np.random.randint(0, len(xs))
                center_x, center_y = int(xs[index]), int(ys[index])
                x0 = min(max(0, center_x - crop // 2), max_x)
                y0 = min(max(0, center_y - crop // 2), max_y)
            else:
                x0 = np.random.randint(0, max_x + 1) if max_x else 0
                y0 = np.random.randint(0, max_y + 1) if max_y else 0
            x1, y1 = min(width, x0 + crop), min(height, y0 + crop)
            best = (x0, y0, x1, y1)
            if union is None or union[y0:y1, x0:x1].any():
                break
        return best

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_info = self.images[img_id]

        # Load image
        img_path = self.split_dir / img_info['file_name']
        pil_image = PILImage.open(img_path).convert("RGB")
        orig_w, orig_h = pil_image.size

        # Get annotations for this image
        annotations = self.img_to_anns.get(img_id, [])
        rles = []
        for ann in annotations:
            try:
                rle = self._mask_rle(ann, orig_h, orig_w)
                rles.append(mask_utils.decode(rle) if rle is not None and self.decode_before_crop else rle)
            except Exception as e:
                print(f"Warning: Error reading mask for image {img_id}: {e}")
                rles.append(None)

        crop_box = self._sample_crop_box(rles, orig_w, orig_h)
        crop_x0, crop_y0, crop_x1, crop_y1 = crop_box
        if crop_box != (0, 0, orig_w, orig_h):
            pil_image = pil_image.crop(crop_box)
        crop_w, crop_h = pil_image.size

        # Resize image crop/full image to model resolution.
        pil_image = pil_image.resize((self.resolution, self.resolution), PILImage.BILINEAR)

        # Transform to tensor
        image_tensor = self.transform(pil_image)

        objects = []
        object_class_names = []

        # Scale factors
        scale_w = self.resolution / crop_w
        scale_h = self.resolution / crop_h

        for i, ann in enumerate(annotations):
            # Get bbox - format is [x, y, width, height] in COCO format
            bbox_coco = ann.get("bbox", None)
            if bbox_coco is None:
                continue

            # Get class name from category_id
            category_id = ann.get("category_id", 0)
            class_name = self.categories.get(category_id, "object")

            segment = None
            mask_np = None
            if self.decode_before_crop:
                mask_np = rles[i]
            elif rles[i] is not None:
                try:
                    x, y, w, h = mask_utils.toBbox(rles[i])
                    if x >= crop_x1 or y >= crop_y1 or x + w <= crop_x0 or y + h <= crop_y0:
                        continue
                    mask_np = mask_utils.decode(rles[i])
                except Exception as e:
                    print(f"Warning: Error decoding mask for image {img_id}: {e}")
            if mask_np is not None:
                mask_np = mask_np[crop_y0:crop_y1, crop_x0:crop_x1].astype(bool)
                if not mask_np.any():
                    continue
                ys, xs = np.where(mask_np)
                x, y = float(xs.min()), float(ys.min())
                w, h = float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)
                mask_t = torch.from_numpy(mask_np.astype(np.float32)).unsqueeze(0).unsqueeze(0)
                mask_t = torch.nn.functional.interpolate(
                    mask_t,
                    size=(self.resolution, self.resolution),
                    mode=self.mask_interpolation,
                )
                segment = mask_t.squeeze() > 0.5
            else:
                x, y, w, h = bbox_coco
                x = max(0.0, x - crop_x0)
                y = max(0.0, y - crop_y0)

            cx = x + w / 2.0
            cy = y + h / 2.0
            box_tensor = torch.tensor([
                cx * scale_w / self.resolution,
                cy * scale_h / self.resolution,
                w * scale_w / self.resolution,
                h * scale_h / self.resolution,
            ], dtype=torch.float32)

            obj = Object(
                bbox=box_tensor,
                area=(box_tensor[2] * box_tensor[3]).item(),
                object_id=i,
                segment=segment
            )
            objects.append(obj)
            object_class_names.append(class_name)

        image_obj = Image(
            data=image_tensor,
            objects=objects,
            size=(self.resolution, self.resolution)
        )

        # Construct Queries - one per unique category
        # Each query maps to only the objects of that category
        from collections import defaultdict

        # Group object IDs by their class name
        class_to_object_ids = defaultdict(list)
        for obj, class_name in zip(objects, object_class_names):
            prompt = class_name.lower() if self.lowercase_prompt else class_name
            class_to_object_ids[prompt].append(obj.object_id)

        # Create one query per category
        queries = []
        if len(class_to_object_ids) > 0:
            for query_text, obj_ids in class_to_object_ids.items():
                query = FindQueryLoaded(
                    query_text=query_text,
                    image_id=0,
                    object_ids_output=obj_ids,
                    is_exhaustive=True,
                    query_processing_order=0,
                    inference_metadata=InferenceMetadata(
                        coco_image_id=img_id,
                        original_image_id=img_id,
                        original_category_id=0,
                        original_size=(crop_h, crop_w),
                        object_id=-1,
                        frame_index=-1
                    )
                )
                queries.append(query)
        else:
            # No annotations in this crop: keep the dataset category as the text prompt.
            default_prompt = next(iter(self.categories.values()), "object").lower()
            query = FindQueryLoaded(
                query_text=default_prompt,
                image_id=0,
                object_ids_output=[],
                is_exhaustive=True,
                query_processing_order=0,
                inference_metadata=InferenceMetadata(
                    coco_image_id=img_id,
                    original_image_id=img_id,
                    original_category_id=0,
                    original_size=(crop_h, crop_w),
                    object_id=-1,
                    frame_index=-1
                )
            )
            queries.append(query)

        return Datapoint(
            find_queries=queries,
            images=[image_obj],
            raw_images=[pil_image]
        )


class SAM3Trainer:
    def __init__(self, config, device):
        self.config = config
        self.device = device
        # Build Model
        print("Building SAM3 model...")
        self.model = build_sam3_image_model(
            checkpoint_path=self.config.get("model", {}).get("checkpoint_path"),
            device=self.device.type,
            compile=False,
            load_from_HF=False,
            eval_mode=False
        )

        # Apply LoRA
        print("Applying LoRA...")
        lora_cfg = self.config["lora"]
        lora_config = LoRAConfig(
            rank=lora_cfg["rank"],
            alpha=lora_cfg["alpha"],
            dropout=lora_cfg["dropout"],
            target_modules=lora_cfg["target_modules"],
            apply_to_vision_encoder=lora_cfg["apply_to_vision_encoder"],
            apply_to_text_encoder=lora_cfg["apply_to_text_encoder"],
            apply_to_geometry_encoder=lora_cfg["apply_to_geometry_encoder"],
            apply_to_detr_encoder=lora_cfg["apply_to_detr_encoder"],
            apply_to_detr_decoder=lora_cfg["apply_to_detr_decoder"],
            apply_to_mask_decoder=lora_cfg["apply_to_mask_decoder"],
        )
        self.model = apply_lora_to_model(self.model, lora_config)
        stats = count_parameters(self.model)
        print(f"Trainable params: {stats['trainable_parameters']:,}")
        self.model.to(self.device)

        # Optimizer
        self.optimizer = AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=float(self.config["training"]["learning_rate"]),
            weight_decay=self.config["training"]["weight_decay"]
        )
        
        # Matcher & Loss
        self.matcher = BinaryHungarianMatcherV2(
            cost_class=2.0, cost_bbox=5.0, cost_giou=2.0, focal=True
        )

        # Create loss functions with correct weights (from original SAM3 training config)
        # Note: These weights are for mask-based training
        loss_fns = [
            Boxes(weight_dict={
                "loss_bbox": 5.0,
                "loss_giou": 2.0
            }),
            IABCEMdetr(
                pos_weight=10.0,
                weight_dict={
                    "loss_ce": 20.0,
                    "presence_loss": 20.0
                },
                pos_focal=False,
                alpha=0.25,
                gamma=2,
                use_presence=True,
                pad_n_queries=200,
            ),
            Masks(
                weight_dict={
                    "loss_mask": 200.0,  # Much higher weight for mask loss!
                    "loss_dice": 10.0
                },
                focal_alpha=0.25,
                focal_gamma=2.0,
                compute_aux=False
            )
        ]

        # Create one-to-many matcher for auxiliary outputs
        o2m_matcher = BinaryOneToManyMatcher(
            alpha=0.3,
            threshold=0.4,
            topk=4
        )

        # Use Sam3LossWrapper for proper loss computation
        self.loss_wrapper = Sam3LossWrapper(
            loss_fns_find=loss_fns,
            matcher=self.matcher,
            o2m_matcher=o2m_matcher,
            o2m_weight=2.0,
            use_o2m_matcher_on_o2m_aux=False,
            normalization="local",  # Use local normalization (no distributed training)
            normalize_by_valid_object_num=False,
        )

def move_to_device(obj, device, *, non_blocking=False):
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=non_blocking)
    if isinstance(obj, list):
        return [move_to_device(value, device, non_blocking=non_blocking) for value in obj]
    if isinstance(obj, tuple):
        return tuple(move_to_device(value, device, non_blocking=non_blocking) for value in obj)
    if isinstance(obj, dict):
        return {key: move_to_device(value, device, non_blocking=non_blocking) for key, value in obj.items()}
    if is_dataclass(obj):
        for field in fields(obj):
            setattr(obj, field.name, move_to_device(getattr(obj, field.name), device, non_blocking=non_blocking))
    return obj


def collate(examples):
    return collate_fn_api(examples, dict_key='input', with_seg_masks=True)


def matching_loss(trainer, batch):
    outputs = trainer.model(batch)
    targets = [trainer.model.back_convert(item) for item in batch.find_targets]
    with SAM3Output.iteration_mode(outputs, iter_mode=SAM3Output.IterMode.ALL_STEPS_PER_STAGE) as stages:
        for stage, target in zip(stages, targets):
            for output in stage:
                output['indices'] = trainer.matcher(output, target)
                for auxiliary in output.get('aux_outputs', []):
                    auxiliary['indices'] = trainer.matcher(auxiliary, target)
    return trainer.loss_wrapper(outputs, targets)[CORE_LOSS_KEY]
