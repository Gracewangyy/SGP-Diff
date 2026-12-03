#!/usr/bin/env python3
"""Text-only SAM3 inference with LoRA adapters loaded."""

import os
from collections.abc import Mapping
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image as PILImage
from torchvision.ops import nms

from sam3.lora_layers import LoRAConfig, apply_lora_to_model, load_lora_weights
from sam3.model_builder import build_sam3_image_model
from sam3.model.utils.misc import copy_data_to_device
from sam3.train.data.collator import collate_fn_api
from sam3.train.data.sam3_image_dataset import (
    Datapoint,
    FindQueryLoaded,
    Image as SAMImage,
    InferenceMetadata,
)
from sam3.train.transforms.basic_for_api import (
    ComposeAPI,
    NormalizeAPI,
    RandomResizeAPI,
    ToTensorAPI,
)


class SAM3LoRATextInference:
    """SAM3 image model with LoRA adapters for text-only inference."""

    def __init__(
        self,
        lora_config_path: str | os.PathLike | Mapping,
        lora_weights_path: str,
        sam3_checkpoint_path: Optional[str] = None,
        resolution: int = 1008,
        detection_threshold: float = 0.5,
        nms_iou_threshold: float = 0.5,
        device: str = "cuda",
    ):
        if isinstance(lora_config_path, Mapping):
            lora_cfg = lora_config_path.get('lora', lora_config_path)
        else:
            if not os.path.exists(lora_config_path):
                raise FileNotFoundError(f"LoRA config not found: {lora_config_path}")
            with open(lora_config_path, "r", encoding="utf-8") as f:
                lora_cfg = yaml.safe_load(f)["lora"]
        if not os.path.exists(lora_weights_path):
            raise FileNotFoundError(f"LoRA weights not found: {lora_weights_path}")
        if sam3_checkpoint_path is not None and not os.path.exists(sam3_checkpoint_path):
            raise FileNotFoundError(f"SAM3 checkpoint not found: {sam3_checkpoint_path}")

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.resolution = int(resolution)
        self.detection_threshold = float(detection_threshold)
        self.nms_iou_threshold = float(nms_iou_threshold)

        print("Initializing SAM3 LoRA text inference...")
        print(f"   Device: {self.device}")
        print(f"   Resolution: {self.resolution}x{self.resolution}")
        print(f"   Confidence threshold: {self.detection_threshold}")
        print(f"   NMS IoU threshold: {self.nms_iou_threshold}")
        if not isinstance(lora_config_path, Mapping):
            print(f"   LoRA config: {lora_config_path}")
        print(f"   LoRA weights: {lora_weights_path}")
        if sam3_checkpoint_path is not None:
            print(f"   SAM3 checkpoint: {sam3_checkpoint_path}")

        print("\nBuilding SAM3 base model...")
        self.model = build_sam3_image_model(
            checkpoint_path=sam3_checkpoint_path,
            device=self.device.type,
            compile=False,
            load_from_HF=sam3_checkpoint_path is None,
            eval_mode=True,
        )

        print("Applying LoRA adapters...")
        lora_config = LoRAConfig(
            rank=lora_cfg["rank"],
            alpha=lora_cfg["alpha"],
            dropout=0.0,
            target_modules=lora_cfg["target_modules"],
            apply_to_vision_encoder=lora_cfg["apply_to_vision_encoder"],
            apply_to_text_encoder=lora_cfg["apply_to_text_encoder"],
            apply_to_geometry_encoder=lora_cfg["apply_to_geometry_encoder"],
            apply_to_detr_encoder=lora_cfg["apply_to_detr_encoder"],
            apply_to_detr_decoder=lora_cfg["apply_to_detr_decoder"],
            apply_to_mask_decoder=lora_cfg["apply_to_mask_decoder"],
        )
        self.model = apply_lora_to_model(self.model, lora_config)
        load_lora_weights(self.model, lora_weights_path)

        self.model.to(self.device)
        self.model.eval()

        self.transform = ComposeAPI(
            transforms=[
                RandomResizeAPI(
                    sizes=self.resolution,
                    max_size=self.resolution,
                    square=True,
                    consistent_transform=False,
                ),
                ToTensorAPI(),
                NormalizeAPI(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

        print("SAM3 LoRA text inference ready.\n")

    def create_datapoint(self, pil_image: PILImage.Image, text_prompts: List[str]) -> Datapoint:
        width, height = pil_image.size
        sam_image = SAMImage(data=pil_image, objects=[], size=[height, width])

        queries = []
        for idx, text_query in enumerate(text_prompts):
            queries.append(
                FindQueryLoaded(
                    query_text=text_query,
                    image_id=0,
                    object_ids_output=[],
                    is_exhaustive=True,
                    query_processing_order=idx,
                    inference_metadata=InferenceMetadata(
                        coco_image_id=idx,
                        original_image_id=idx,
                        original_category_id=1,
                        original_size=[width, height],
                        object_id=0,
                        frame_index=0,
                    ),
                )
            )

        return Datapoint(find_queries=queries, images=[sam_image])

    def _extract_feature_pyramid(self, output: dict) -> tuple[torch.Tensor, ...]:
        """Return frozen SAM3 visual maps used by REPA teacher branches."""
        backbone_out = output.get("prev_encoder_out", {}).get("backbone_out", {})
        if "backbone_fpn" in backbone_out and backbone_out["backbone_fpn"]:
            return tuple(
                feature[0].detach().float().cpu()
                for feature in backbone_out["backbone_fpn"]
            )
        if "vision_features" in backbone_out:
            feature = backbone_out["vision_features"]
            if feature.ndim == 4:
                feature = feature[0]
            return (feature.detach().float().cpu(),)
        raise RuntimeError(
            "Could not extract SAM3 visual features from the LoRA model output. "
            "Expected backbone_fpn or vision_features under prev_encoder_out.backbone_out."
        )

    @torch.no_grad()
    def predict_pil_batch_with_features(
        self, images: List[PILImage.Image], prompt: str, return_text_decoder_feature: bool = False
    ) -> List[dict]:
        """Match the base-SAM3 interface used by the DiT training pipeline."""
        return [
            self._predict_one_with_features(image, prompt, return_text_decoder_feature)
            for image in images
        ]

    @torch.no_grad()
    def _predict_one_with_features(
        self, pil_image: PILImage.Image, prompt: str, return_text_decoder_feature: bool = False
    ) -> dict:
        pil_image = pil_image.convert("RGB")
        orig_w, orig_h = pil_image.size
        datapoint = self.create_datapoint(pil_image, [prompt])
        datapoint = self.transform(datapoint)
        batch = collate_fn_api([datapoint], dict_key="input")["input"]
        batch = copy_data_to_device(batch, self.device, non_blocking=True)

        captured = {}
        hook = None
        if return_text_decoder_feature:
            segmentation_head = getattr(self.model, "segmentation_head", None)
            pixel_decoder = getattr(segmentation_head, "pixel_decoder", None)
            if pixel_decoder is None:
                raise RuntimeError("SAM3 segmentation_head.pixel_decoder is unavailable for text feature extraction")

            def capture_pixel_decoder(_module, _inputs, output):
                if not isinstance(output, torch.Tensor):
                    raise RuntimeError("SAM3 pixel decoder did not return a tensor")
                captured["text_decoder_feature"] = output.detach()

            hook = pixel_decoder.register_forward_hook(capture_pixel_decoder)
        try:
            outputs = self.model(batch)
        finally:
            if hook is not None:
                hook.remove()
        text_decoder_feature = captured.get("text_decoder_feature")
        if return_text_decoder_feature:
            if text_decoder_feature is None:
                raise RuntimeError("SAM3 text-conditioned pixel decoder hook did not fire")
            if text_decoder_feature.ndim != 4 or text_decoder_feature.shape[0] != 1:
                raise RuntimeError(
                    "Expected SAM3 text-conditioned decoder feature [1,C,H,W], got "
                    f"{tuple(text_decoder_feature.shape)}"
                )
            text_decoder_feature = text_decoder_feature[0].float().cpu()
        last_output = outputs[-1]
        pred_logits = last_output["pred_logits"]
        pred_boxes = last_output["pred_boxes"]
        pred_masks = last_output.get("pred_masks")
        feature_pyramid = self._extract_feature_pyramid(last_output)
        feature = feature_pyramid[-1]

        scores = pred_logits.sigmoid()[0, :, :].max(dim=-1)[0]
        keep = scores > self.detection_threshold
        if keep.sum().item() == 0 or pred_masks is None:
            result = {
                "soft_mask": np.zeros((orig_h, orig_w), dtype=np.float32),
                "hard_mask": np.zeros((orig_h, orig_w), dtype=bool),
                "vision_features": feature,
                "vision_feature_pyramid": feature_pyramid,
            }
            if return_text_decoder_feature:
                result["text_decoder_feature"] = text_decoder_feature
            return result

        boxes_cxcywh = pred_boxes[0, keep]
        kept_scores = scores[keep]
        cx, cy, width, height = boxes_cxcywh.unbind(-1)
        boxes_xyxy = torch.stack(
            [
                (cx - width / 2) * orig_w,
                (cy - height / 2) * orig_h,
                (cx + width / 2) * orig_w,
                (cy + height / 2) * orig_h,
            ],
            dim=-1,
        )
        keep_nms = nms(boxes_xyxy, kept_scores, self.nms_iou_threshold)
        kept_scores = kept_scores[keep_nms]
        masks_small = pred_masks[0, keep][keep_nms].sigmoid()
        masks_resized = F.interpolate(
            masks_small.unsqueeze(0).float(),
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        soft_mask = (masks_resized * kept_scores[:, None, None]).max(dim=0).values
        soft_mask = soft_mask.clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
        result = {
            "soft_mask": soft_mask,
            "hard_mask": soft_mask >= 0.5,
            "vision_features": feature,
            "vision_feature_pyramid": feature_pyramid,
        }
        if return_text_decoder_feature:
            result["text_decoder_feature"] = text_decoder_feature
        return result

    @torch.no_grad()
    def predict_pil(
        self,
        pil_image: PILImage.Image,
        text_prompts: List[str],
        image_label: str = "<PIL>",
        verbose: bool = True,
    ) -> dict:
        pil_image = pil_image.convert("RGB")
        if verbose:
            print(f"Loaded image: {image_label}")
            print(f"   Size: {pil_image.size}")
            print(f"   Prompts: {text_prompts}")
            print("\nRunning SAM3 LoRA inference...")

        results = {}
        for query_idx, prompt in enumerate(text_prompts):
            datapoint = self.create_datapoint(pil_image, [prompt])
            datapoint = self.transform(datapoint)
            batch = collate_fn_api([datapoint], dict_key="input")["input"]
            batch = copy_data_to_device(batch, self.device, non_blocking=True)

            outputs = self.model(batch)
            last_output = outputs[-1]
            pred_logits = last_output["pred_logits"]
            pred_boxes = last_output["pred_boxes"]
            pred_masks = last_output.get("pred_masks", None)

            scores = pred_logits.sigmoid()[0, :, :].max(dim=-1)[0]
            keep = scores > self.detection_threshold
            num_keep = keep.sum().item()

            if num_keep == 0:
                results[query_idx] = {
                    "prompt": prompt,
                    "boxes": None,
                    "scores": None,
                    "masks": None,
                    "num_detections": 0,
                }
                if verbose:
                    print(f"   '{prompt}': 0 detections")
                continue

            boxes_cxcywh = pred_boxes[0, keep]
            kept_scores = scores[keep]
            cx, cy, w, h = boxes_cxcywh.unbind(-1)

            orig_w, orig_h = pil_image.size
            x1 = (cx - w / 2) * orig_w
            y1 = (cy - h / 2) * orig_h
            x2 = (cx + w / 2) * orig_w
            y2 = (cy + h / 2) * orig_h
            boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=-1)

            keep_nms = nms(boxes_xyxy, kept_scores, self.nms_iou_threshold)
            boxes_xyxy = boxes_xyxy[keep_nms]
            kept_scores = kept_scores[keep_nms]

            masks_np = None
            if pred_masks is not None:
                import torch.nn.functional as F

                masks_small = pred_masks[0, keep][keep_nms].sigmoid() > 0.5
                masks_resized = F.interpolate(
                    masks_small.unsqueeze(0).float(),
                    size=(orig_h, orig_w),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0) > 0.5
                masks_np = masks_resized.cpu().numpy()

            results[query_idx] = {
                "prompt": prompt,
                "boxes": boxes_xyxy.cpu().numpy(),
                "scores": kept_scores.cpu().numpy(),
                "masks": masks_np,
                "num_detections": len(keep_nms),
            }
            if verbose:
                print(
                    f"   '{prompt}': {len(keep_nms)} detections after NMS "
                    f"(max score: {kept_scores.max().item():.3f})"
                )

        results["_image"] = pil_image
        return results

    @torch.no_grad()
    def predict(self, image_path: str, text_prompts: List[str]) -> dict:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        pil_image = PILImage.open(image_path)
        return self.predict_pil(pil_image, text_prompts, image_label=image_path)
