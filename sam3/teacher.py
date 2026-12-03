"""Frozen LoRA-SAM3 proposal and visual-feature provider."""

from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image


def tensor_batch_to_pil(images):
    images = images.detach().float().cpu()
    if images.ndim != 4 or images.shape[1] not in (1, 3):
        raise ValueError(f"Expected [B,1|3,H,W] images, got {tuple(images.shape)}")
    arrays = ((images.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
    if images.shape[1] == 1:
        return [
            Image.fromarray(array[0].numpy(), mode="L").convert("RGB")
            for array in arrays
        ]
    return [
        Image.fromarray(array.permute(1, 2, 0).numpy(), mode="RGB")
        for array in arrays
    ]


def load_lora_inferencer(args, device):
    from .infer_sam3_lora_text import SAM3LoRATextInference

    checkpoint = Path(args.sam3_checkpoint).resolve(strict=True)
    lora_weights = Path(args.sam3_lora_weights).resolve(strict=True)
    return SAM3LoRATextInference(
        lora_config_path=args.sam3_lora_config,
        lora_weights_path=str(lora_weights),
        sam3_checkpoint_path=str(checkpoint),
        resolution=int(args.sam3_resolution),
        detection_threshold=float(args.sam3_threshold),
        nms_iou_threshold=float(args.sam3_nms_iou),
        device=str(device),
    )


class OnlineSam3Teacher:
    def __init__(self, args, device):
        self.inferencer = load_lora_inferencer(args, device)
        self.prompt = str(args.sam3_prompt)
        self.batch_size = max(1, int(args.online_teacher_batch_size))
        self.feature_level = int(getattr(args, "sam3_feature_level", -1))
        self.feature_size = int(getattr(args, "sam3_feature_size", 0) or 0)
        self.condition_size = int(getattr(args, "image_size", 0) or 0)
        self.full_image_condition = bool(
            getattr(args, "full_image_condition", False)
        )
        print(
            "SAM3 teacher feature: "
            f"pyramid_level={self.feature_level}; "
            f"spatial_size={self.feature_size or 'native'}"
        )

    def _select_feature(self, result):
        pyramid = result.get("vision_feature_pyramid")
        if pyramid is not None:
            try:
                feature = pyramid[self.feature_level]
            except IndexError as error:
                raise ValueError(
                    f"SAM3 feature pyramid has {len(pyramid)} levels; "
                    f"cannot select level {self.feature_level}"
                ) from error
        elif self.feature_level == -1:
            feature = result.get("vision_features")
        else:
            raise RuntimeError(
                "SAM3 did not return vision_feature_pyramid required for "
                f"feature level {self.feature_level}"
            )
        if feature is None:
            raise RuntimeError("SAM3 did not return vision features")
        if feature.ndim != 3:
            raise ValueError(
                f"Expected SAM3 feature [C,H,W], got {tuple(feature.shape)}"
            )
        if self.feature_size and feature.shape[-2:] != (
            self.feature_size,
            self.feature_size,
        ):
            source = feature.unsqueeze(0).float()
            if feature.shape[-2] >= self.feature_size and feature.shape[-1] >= self.feature_size:
                source = F.interpolate(
                    source,
                    size=(self.feature_size, self.feature_size),
                    mode="area",
                )
            else:
                source = F.interpolate(
                    source,
                    size=(self.feature_size, self.feature_size),
                    mode="bilinear",
                    align_corners=False,
                )
            feature = source[0]
        return feature.detach().float().cpu()

    @torch.no_grad()
    def __call__(self, image_batch):
        condition_size = int(getattr(self, "condition_size", 0) or 0)
        source = image_batch
        height, width = image_batch.shape[-2:]
        rects = None
        if self.full_image_condition:
            canvas_size = int(self.inferencer.resolution)
            scale = min(canvas_size / height, canvas_size / width)
            content_h, content_w = round(height * scale), round(width * scale)
            top, left = (canvas_size - content_h) // 2, (canvas_size - content_w) // 2
            resized = F.interpolate(image_batch.float(), size=(content_h, content_w), mode="bilinear", align_corners=False)
            source = image_batch.new_full((image_batch.shape[0], image_batch.shape[1], canvas_size, canvas_size), -1.0)
            source[:, :, top:top + content_h, left:left + content_w] = resized
            rects = (top, left, content_h, content_w)
        images = tensor_batch_to_pil(source)
        proposals, native_proposals, features, condition_images = [], [], [], []
        for start in range(0, len(images), self.batch_size):
            results = self.inferencer.predict_pil_batch_with_features(
                images[start : start + self.batch_size], self.prompt
            )
            for offset, result in enumerate(results):
                soft = torch.as_tensor(result["soft_mask"], dtype=torch.float32)
                if soft.ndim == 3:
                    soft = soft[..., 0]
                soft = soft.clamp(0.0, 1.0)[None, None]
                proposal_canvas = soft
                if rects is not None:
                    top, left, content_h, content_w = rects
                    soft = F.interpolate(soft[:, :, top:top + content_h, left:left + content_w], size=(height, width), mode="bilinear", align_corners=False)
                elif soft.shape[-2:] != (height, width):
                    soft = F.interpolate(
                        soft,
                        size=(height, width),
                        mode="bilinear",
                        align_corners=False,
                    )
                feature = self._select_feature(result)
                native_proposals.append(soft[0].cpu())
                target_size = condition_size or height
                proposals.append(
                    F.interpolate(
                        proposal_canvas if rects is not None else soft,
                        size=(target_size, target_size),
                        mode="bilinear",
                        align_corners=False,
                    )[0].cpu()
                )
                features.append(feature)
                condition_images.append(
                    (
                        self._aspect_condition_image(
                            image_batch[start + offset : start + offset + 1],
                            target_size,
                        )
                        if rects is not None
                        else F.interpolate(
                            source[start + offset : start + offset + 1],
                            size=(target_size, target_size),
                            mode="bilinear",
                            align_corners=False,
                        )
                    )[0].cpu()
                )
        return {
            "proposal": torch.stack(proposals, dim=0),
            "proposal_native": torch.stack(native_proposals, dim=0),
            "teacher_feature": torch.stack(features, dim=0),
            "condition_image": torch.stack(condition_images, dim=0),
        }

    @staticmethod
    def _aspect_condition_image(image, target_size):
        height, width = image.shape[-2:]
        scale = min(target_size / height, target_size / width)
        content_h, content_w = round(height * scale), round(width * scale)
        top, left = (target_size - content_h) // 2, (target_size - content_w) // 2
        resized = F.interpolate(image.float(), size=(content_h, content_w), mode="bilinear", align_corners=False)
        canvas = image.new_full((image.shape[0], image.shape[1], target_size, target_size), -1.0)
        canvas[:, :, top:top + content_h, left:left + content_w] = resized
        return canvas
