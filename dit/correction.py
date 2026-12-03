"""Proposal VAE, clean image condition, and feature-injected latent DiT."""

from math import isqrt

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from mask_vae_model import MaskDecoder, MaskVAEEncoder

from .models import DiTBlock, FinalLayer, PatchEmbed, TimestepEmbedder, get_2d_sincos_pos_embed_from_grid, modulate


class MaskedDiTBlock(DiTBlock):
    def forward(self, x, c, valid_keys):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=1)
        )
        attended = self.attn(modulate(self.norm1(x), shift_msa, scale_msa), attn_mask=valid_keys)
        x = x + gate_msa.unsqueeze(1) * attended
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


def unpatchify(tokens, patch_size, out_channels, token_grid=None):
    batch, token_count, _ = tokens.shape
    height, width = token_grid or (isqrt(token_count), isqrt(token_count))
    if height * width != token_count:
        raise ValueError("Token count does not match the supplied grid")
    pixels = tokens.reshape(
        batch, height, width, patch_size, patch_size, out_channels
    )
    pixels = torch.einsum("nhwpqc->nchpwq", pixels)
    return pixels.reshape(batch, out_channels, height * patch_size, width * patch_size)


class CleanImageEncoder(nn.Module):
    """Deterministic spatial condition; this branch is never noised."""

    def __init__(self, image_channels, base_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(image_channels, base_channels, 3, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(
                base_channels,
                base_channels * 2,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.GroupNorm(8, base_channels * 2),
            nn.SiLU(),
            nn.Conv2d(
                base_channels * 2,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
        )

    def forward(self, image):
        return self.net(image)


class SGPDiffCorrectionDiT(nn.Module):
    """SGP-Diff one-step latent DiT that predicts the proposal-latent noise."""

    def __init__(
        self,
        image_size=512,
        patch_size=4,
        image_channels=1,
        vae_base_channels=32,
        latent_channels=8,
        image_feature_channels=32,
        num_classes=2,
        hidden_size=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        teacher_channels=256,
        injection_layer=5,
        teacher_pool_mode="bilinear_postprojection",
        teacher_downsample_kernel=9,
        teacher_gate_mode="none",
        teacher_gate_initial_value=0.99,
        gradient_checkpointing=True,
        square_token_grid=False,
        teacher_area_samples=1,
    ):
        super().__init__()
        if isinstance(image_size, int):
            self.image_size = image_size
            self.image_shape = (image_size, image_size)
        else:
            self.image_size = tuple(image_size)
            self.image_shape = self.image_size
        if len(self.image_shape) != 2 or min(self.image_shape) < 1:
            raise ValueError("image_size must be a positive side length or (height, width)")
        if hidden_size % num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        if not 0 <= int(injection_layer) < int(depth):
            raise ValueError("injection_layer must index a DiT block")
        if vae_base_channels % 8 or image_feature_channels % 8:
            raise ValueError("VAE and image feature channels must be divisible by 8")
        self.patch_size = int(patch_size)
        if self.patch_size < 1:
            raise ValueError("patch_size must be positive")
        self.latent_shape = tuple((size + 3) // 4 for size in self.image_shape)
        self.latent_size = self.latent_shape[0] if isinstance(self.image_size, int) else self.latent_shape
        self.token_grid = tuple(
            (size + self.patch_size - 1) // self.patch_size for size in self.latent_shape
        )
        self.square_token_grid = bool(square_token_grid)
        self.teacher_area_samples = int(teacher_area_samples)
        if self.teacher_area_samples not in (1, 2):
            raise ValueError("teacher_area_samples must be 1 or 2")
        if self.square_token_grid:
            side = max(self.token_grid)
            self.token_grid = (side, side)
        rows = torch.arange(self.token_grid[0]) * self.patch_size
        cols = torch.arange(self.token_grid[1]) * self.patch_size
        valid_tokens = (rows[:, None] < self.latent_shape[0]) & (cols[None, :] < self.latent_shape[1])
        self.register_buffer("valid_token_mask", valid_tokens.reshape(1, 1, 1, -1), persistent=False)
        padded_height, padded_width = (size * self.patch_size for size in self.token_grid)
        self.latent_padding = (0, padded_width - self.latent_shape[1],
                               0, padded_height - self.latent_shape[0])
        self.image_channels = int(image_channels)
        self.vae_base_channels = int(vae_base_channels)
        self.latent_channels = int(latent_channels)
        self.image_feature_channels = int(image_feature_channels)
        self.num_classes = int(num_classes)
        if self.num_classes != 2:
            raise ValueError("SGP-Diff segmentation currently requires 2 classes")
        self.hidden_size = int(hidden_size)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.teacher_channels = int(teacher_channels)
        self.injection_layer = int(injection_layer)
        self.teacher_pool_mode = str(teacher_pool_mode)
        if self.teacher_pool_mode not in {
            "bilinear_postprojection",
            "content_aligned_postprojection",
            "adaptive_avg_preprojection",
            "learned_depthwise_preprojection",
        }:
            raise ValueError(
                "teacher_pool_mode must be bilinear_postprojection, "
                "content_aligned_postprojection, "
                "adaptive_avg_preprojection, or learned_depthwise_preprojection"
            )
        self.teacher_downsample_kernel = int(teacher_downsample_kernel)
        if self.teacher_downsample_kernel < 1:
            raise ValueError("teacher_downsample_kernel must be positive")
        self.teacher_gate_mode = str(teacher_gate_mode)
        if self.teacher_gate_mode not in {"none", "spatial"}:
            raise ValueError("teacher_gate_mode must be none or spatial")
        self.teacher_gate_initial_value = float(teacher_gate_initial_value)
        if not 0.0 < self.teacher_gate_initial_value < 1.0:
            raise ValueError("teacher_gate_initial_value must be in (0, 1)")
        self.gradient_checkpointing = bool(gradient_checkpointing)

        # Keep the clean GT latent space separate from the SAM3 input encoder.
        self.mask_encoder = MaskVAEEncoder(
            self.vae_base_channels, self.latent_channels
        )
        self.proposal_encoder = MaskVAEEncoder(
            self.vae_base_channels, self.latent_channels
        )
        self.image_encoder = CleanImageEncoder(
            self.image_channels,
            self.vae_base_channels,
            self.image_feature_channels,
        )
        self.mask_decoder = MaskDecoder(
            self.latent_channels, self.vae_base_channels, self.num_classes
        )
        self.x_embedder = PatchEmbed(
            (padded_height, padded_width),
            self.patch_size,
            self.latent_channels + self.image_feature_channels,
            self.hidden_size,
            bias=True,
        )
        self.t_embedder = TimestepEmbedder(self.hidden_size)
        self.blocks = nn.ModuleList(
            [
                (MaskedDiTBlock if self.square_token_grid else DiTBlock)(
                    self.hidden_size,
                    self.num_heads,
                    mlp_ratio=self.mlp_ratio,
                )
                for _ in range(self.depth)
            ]
        )
        self.epsilon_head = FinalLayer(
            self.hidden_size,
            self.patch_size,
            out_channels=self.latent_channels,
        )
        fusion_channels = 2 * self.hidden_size
        self.sam3_projection = nn.Conv2d(
            self.teacher_channels, self.hidden_size, kernel_size=1
        )
        self.teacher_downsampler = None
        if self.teacher_pool_mode == "learned_depthwise_preprojection":
            self.teacher_downsampler = nn.Conv2d(
                self.teacher_channels,
                self.teacher_channels,
                kernel_size=self.teacher_downsample_kernel,
                stride=self.teacher_downsample_kernel,
                groups=self.teacher_channels,
                bias=False,
            )
        self.norm = nn.LayerNorm(fusion_channels, elementwise_affine=True, eps=1e-6)
        self.skip = nn.Linear(fusion_channels, self.hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(fusion_channels, fusion_channels),
            nn.GELU(approximate="tanh"),
            nn.Linear(fusion_channels, self.hidden_size),
        )
        self.teacher_gate = None
        if self.teacher_gate_mode == "spatial":
            self.teacher_gate = nn.Linear(fusion_channels, 1)
        grid_height, grid_width = self.token_grid
        coordinates = np.stack(np.meshgrid(
            np.arange(grid_width, dtype=np.float32),
            np.arange(grid_height, dtype=np.float32),
        ))
        positions = get_2d_sincos_pos_embed_from_grid(self.hidden_size, coordinates)
        self.register_buffer("pos_embed", torch.from_numpy(positions).float().unsqueeze(0),
                             persistent=False)
        self.initialize_weights()

    def config_dict(self):
        return {
            "image_size": self.image_size,
            "patch_size": self.patch_size,
            "image_channels": self.image_channels,
            "vae_base_channels": self.vae_base_channels,
            "latent_channels": self.latent_channels,
            "image_feature_channels": self.image_feature_channels,
            "num_classes": self.num_classes,
            "hidden_size": self.hidden_size,
            "depth": self.depth,
            "num_heads": self.num_heads,
            "mlp_ratio": self.mlp_ratio,
            "teacher_channels": self.teacher_channels,
            "injection_layer": self.injection_layer,
            "teacher_pool_mode": self.teacher_pool_mode,
            "teacher_downsample_kernel": self.teacher_downsample_kernel,
            "teacher_gate_mode": self.teacher_gate_mode,
            "teacher_gate_initial_value": self.teacher_gate_initial_value,
            "gradient_checkpointing": self.gradient_checkpointing,
            "square_token_grid": self.square_token_grid,
            "teacher_area_samples": self.teacher_area_samples,
        }

    def initialize_weights(self):
        def initialize_linear(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        self.apply(initialize_linear)
        patch_weight = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(patch_weight.view(patch_weight.shape[0], -1))
        nn.init.zeros_(self.x_embedder.proj.bias)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.epsilon_head.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.epsilon_head.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.epsilon_head.linear.weight)
        nn.init.zeros_(self.epsilon_head.linear.bias)
        projection_weight = self.sam3_projection.weight.data
        nn.init.xavier_uniform_(
            projection_weight.view(projection_weight.shape[0], -1)
        )
        nn.init.zeros_(self.sam3_projection.bias)
        if self.teacher_downsampler is not None:
            nn.init.constant_(
                self.teacher_downsampler.weight,
                1.0 / float(self.teacher_downsample_kernel**2),
            )
        if self.teacher_gate is not None:
            nn.init.zeros_(self.teacher_gate.weight)
            initial = self.teacher_gate_initial_value
            nn.init.constant_(
                self.teacher_gate.bias,
                torch.log(torch.tensor(initial / (1.0 - initial))).item(),
            )

    def _encode_with(self, encoder, mask, deterministic=True):
        expected = self.image_shape
        if mask.shape[1:] != (1, *expected):
            raise ValueError("Mask must have shape [B,1,H,W]")
        mu, logvar = encoder(mask)
        if deterministic:
            latent = mu
        else:
            latent = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return latent, mu, logvar

    def encode_mask(self, mask, deterministic=True):
        return self._encode_with(self.mask_encoder, mask, deterministic)

    def encode_proposal(self, proposal, deterministic=True):
        return self._encode_with(
            self.proposal_encoder, proposal, deterministic
        )

    def encode_image(self, image):
        expected = self.image_shape
        if image.shape[1:] != (self.image_channels, *expected):
            raise ValueError("Image shape does not match model configuration")
        return self.image_encoder(image)

    def decode_mask(self, latent):
        if latent.ndim != 4 or latent.shape[1] != self.latent_channels:
            raise ValueError(
                f"Mask decoder expects {self.latent_channels} latent channels"
            )
        logits = self.mask_decoder(latent)
        height, width = self.image_shape
        return logits[..., :height, :width]

    def _validate_inputs(
        self,
        noisy_latent,
        image_condition,
        teacher_feature,
    ):
        latent_shape = self.latent_shape
        if noisy_latent.shape[1:] != (self.latent_channels, *latent_shape):
            raise ValueError("Noisy proposal latent shape does not match model config")
        if image_condition.shape[1:] != (
            self.image_feature_channels,
            *latent_shape,
        ):
            raise ValueError("Clean image condition shape does not match model config")
        if teacher_feature.ndim != 4 or teacher_feature.shape[1] != self.teacher_channels:
            raise ValueError(
                f"Expected SAM3 feature [B,{self.teacher_channels},H,W], "
                f"got {tuple(teacher_feature.shape)}"
            )

    def align_teacher_to_content(self, feature):
        grid = self.token_grid
        height, width = self.image_shape
        latent_height, latent_width = self.latent_shape
        patch = self.patch_size
        rows = torch.arange(grid[0], device=feature.device, dtype=torch.float32)
        cols = torch.arange(grid[1], device=feature.device, dtype=torch.float32)
        valid_rows = (latent_height - rows * patch).clamp(min=1, max=patch)
        valid_cols = (latent_width - cols * patch).clamp(min=1, max=patch)
        fractions = (0.5,) if self.teacher_area_samples == 1 else (0.25, 0.75)
        aligned = None
        for row_fraction in fractions:
            row_pixels = 4.0 * (rows * patch + (valid_rows - 1.0) * row_fraction) + 0.5
            row_grid = (2.0 * row_pixels / height - 1.0).clamp(-1.0, 1.0)
            for col_fraction in fractions:
                col_pixels = 4.0 * (cols * patch + (valid_cols - 1.0) * col_fraction) + 0.5
                col_grid = (2.0 * col_pixels / width - 1.0).clamp(-1.0, 1.0)
                yy, xx = torch.meshgrid(row_grid, col_grid, indexing="ij")
                sampling_grid = torch.stack((xx, yy), dim=-1)
                sample = F.grid_sample(
                    feature.float(),
                    sampling_grid.unsqueeze(0).expand(feature.shape[0], -1, -1, -1),
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=False,
                )
                aligned = sample if aligned is None else aligned + sample
        aligned = aligned / (len(fractions) ** 2)
        valid = self.valid_token_mask.reshape(1, 1, *grid).to(device=feature.device)
        return aligned * valid

    def inject_feature(self, tokens, teacher_feature):
        grid = self.token_grid
        feature = teacher_feature.to(device=tokens.device).float()
        feature = F.normalize(feature, p=2.0, dim=1)
        if self.teacher_pool_mode == "learned_depthwise_preprojection":
            feature = self.teacher_downsampler(feature)
            if feature.shape[-2:] != grid:
                feature = F.interpolate(
                    feature,
                    size=grid,
                    mode="bilinear",
                    align_corners=False,
                )
            feature = self.sam3_projection(feature)
        elif self.teacher_pool_mode == "adaptive_avg_preprojection":
            if feature.shape[-2:] != grid:
                if feature.shape[-2] >= grid[0] and feature.shape[-1] >= grid[1]:
                    feature = F.adaptive_avg_pool2d(feature, grid)
                else:
                    feature = F.interpolate(
                        feature,
                        size=grid,
                        mode="bilinear",
                        align_corners=False,
                    )
            feature = self.sam3_projection(feature)
        elif self.teacher_pool_mode == "content_aligned_postprojection":
            feature = self.align_teacher_to_content(self.sam3_projection(feature))
        else:
            feature = self.sam3_projection(feature)
            if feature.shape[-2:] != grid:
                feature = F.interpolate(
                    feature,
                    size=grid,
                    mode="bilinear",
                    align_corners=False,
                )
        prompt = feature.flatten(2).transpose(1, 2).to(dtype=tokens.dtype)
        merged = torch.cat([tokens, prompt], dim=-1)
        normalized = self.norm(merged)
        fused = self.skip(merged) + self.mlp(normalized)
        if self.teacher_gate is None:
            return fused
        gate = torch.sigmoid(self.teacher_gate(normalized))
        return tokens + gate * (fused - tokens)

    def forward(
        self,
        noisy_latent,
        t_diff,
        image_condition,
        teacher_feature,
    ):
        self._validate_inputs(
            noisy_latent,
            image_condition,
            teacher_feature,
        )
        features = torch.cat([noisy_latent, image_condition], dim=1)
        if any(self.latent_padding):
            features = F.pad(features, self.latent_padding)
        tokens = self.x_embedder(features)
        tokens = tokens + self.pos_embed.to(device=tokens.device, dtype=tokens.dtype)
        valid_keys = self.valid_token_mask.to(device=tokens.device)
        valid_tokens = valid_keys.reshape(1, -1, 1).to(dtype=tokens.dtype)
        if self.square_token_grid:
            tokens = tokens * valid_tokens
        time_condition = self.t_embedder(t_diff)
        for index, block in enumerate(self.blocks):
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                if self.square_token_grid:
                    tokens = checkpoint(
                        lambda x, t, active_block=block: active_block(x, t, valid_keys),
                        tokens, time_condition, use_reentrant=False,
                    )
                else:
                    tokens = checkpoint(
                        lambda x, t, active_block=block: active_block(x, t),
                        tokens, time_condition, use_reentrant=False,
                    )
            else:
                tokens = block(tokens, time_condition, valid_keys) if self.square_token_grid else block(tokens, time_condition)
            if self.square_token_grid:
                tokens = tokens * valid_tokens
            if index == self.injection_layer:
                tokens = self.inject_feature(tokens, teacher_feature)
                if self.square_token_grid:
                    tokens = tokens * valid_tokens
        epsilon = unpatchify(
            self.epsilon_head(tokens, time_condition),
            self.patch_size,
            out_channels=self.latent_channels,
            token_grid=self.token_grid,
        )
        height, width = self.latent_shape
        return epsilon[..., :height, :width]


NAOSDCorrectionDiT = SGPDiffCorrectionDiT
