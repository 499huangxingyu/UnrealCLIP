"""Torchvision 3D Swin-B image encoder used by UnrealCLIP."""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision


class Swin3DEncoder(nn.Module):
    """Return pooled 1024-dimensional features from a (B, 3, D, H, W) volume."""

    def __init__(self):
        super().__init__()
        self.model = torchvision.models.video.swin3d_b(
            num_classes=400,
            weights=None,
        )
        self.model.head = nn.Identity()

    @property
    def out_dim(self) -> int:
        return 1024

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(images)
