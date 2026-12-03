"""Standalone mask VAE used by Stage 0 pretraining."""

import torch.nn as nn
import torch.nn.functional as F


class MaskVAEEncoder(nn.Module):
    """Encode a one-channel binary mask into a 4x smaller spatial latent."""

    def __init__(self, base_channels, latent_channels):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, base_channels, 3, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, 3, stride=2, padding=1),
            nn.GroupNorm(8, base_channels * 2),
            nn.SiLU(),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 4, 3, stride=2, padding=1),
            nn.GroupNorm(8, base_channels * 4),
            nn.SiLU(),
        )
        self.mu = nn.Conv2d(base_channels * 4, latent_channels, 3, padding=1)
        self.logvar = nn.Conv2d(base_channels * 4, latent_channels, 3, padding=1)

    def forward(self, mask):
        hidden = self.down2(self.down1(self.stem(mask)))
        return self.mu(hidden), self.logvar(hidden).clamp(-10.0, 10.0)


class MaskDecoder(nn.Module):
    """Decode a mask latent into two-class segmentation logits."""

    def __init__(self, latent_channels, base_channels, num_classes=2):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(latent_channels, base_channels * 2, 3, padding=1),
            nn.GroupNorm(8, base_channels * 2),
            nn.SiLU(),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, num_classes, 1),
        )

    def forward(self, latent):
        hidden = F.interpolate(latent, scale_factor=2.0, mode="bilinear", align_corners=False)
        hidden = self.block1(hidden)
        hidden = F.interpolate(hidden, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.block2(hidden)
