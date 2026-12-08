"""Vascular Anomaly-Guided Supervision (VAG-Supervision)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VAGSupervision(nn.Module):
    """Vessel-level image-text alignment and continuous-target BCE loss."""

    def forward(
        self,
        image_features: torch.Tensor,
        vessel_text_features: torch.Tensor,
        vessel_labels: torch.Tensor,
        logit_scale: torch.Tensor,
    ) -> dict:
        if image_features.ndim != 2:
            raise ValueError("image_features must have shape (B, D)")
        if vessel_text_features.ndim != 3:
            raise ValueError("vessel_text_features must have shape (B, V, D)")
        if vessel_text_features.shape[:2] != (image_features.shape[0], 4):
            raise ValueError("VAG-Supervision expects four vessel texts per image")

        similarity = (
            image_features.unsqueeze(1) * vessel_text_features
        ).sum(dim=-1)
        logits = logit_scale * similarity
        targets = vessel_labels.to(device=logits.device, dtype=logits.dtype)
        loss = F.binary_cross_entropy_with_logits(logits, targets)
        return {
            "vag_loss": loss,
            "vessel_logits": logits,
            "vessel_similarity": similarity,
        }
