"""UnrealCLIP: global CLIP alignment plus progressive unreality supervision."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, fields
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from ..utils.checkpoint import load_checkpoint
from ..utils.distributed import gather_features
from .swin3d import Swin3DEncoder
from .vag_supervision import VAGSupervision


@dataclass
class UnrealCLIPConfig:
    text_model: str = "bert-base-uncased"
    projection_dim: int = 768
    logit_scale_init: float = 0.07
    use_gather: bool = True
    vessel_loss_weight: float = 0.2
    freeze_image: bool = False
    freeze_text: bool = False

    @classmethod
    def from_json(cls, path: str, text_model: Optional[str] = None) -> "UnrealCLIPConfig":
        with open(path, "r", encoding="utf-8") as handle:
            values = json.load(handle)
        values = dict(values)
        if "language_model_name_or_path" in values:
            values["text_model"] = values["language_model_name_or_path"]
        if "hidden_size" in values:
            values["projection_dim"] = values["hidden_size"]
        if "gather_loss" in values:
            values["use_gather"] = values["gather_loss"]
        if text_model is not None:
            values["text_model"] = text_model
        allowed = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in values.items() if key in allowed})

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(asdict(self), handle, indent=2)


class UnrealCLIP(nn.Module):
    """3D Swin-B and BERT dual encoder with the paper's two training losses."""

    def __init__(self, config: Optional[UnrealCLIPConfig] = None, **overrides):
        super().__init__()
        self.config = config or UnrealCLIPConfig(**overrides)
        self.vision_encoder = Swin3DEncoder()
        self.language_encoder = AutoModel.from_pretrained(self.config.text_model)
        text_hidden = self.language_encoder.config.hidden_size

        self.mm_vision_proj = nn.Linear(self.vision_encoder.out_dim, self.config.projection_dim)
        self.mm_language_proj = nn.Linear(text_hidden, self.config.projection_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1.0 / self.config.logit_scale_init))
        self.vag_supervision = VAGSupervision()
        self.vessel_loss_weight = self.config.vessel_loss_weight

        if self.config.freeze_image:
            self.vision_encoder.requires_grad_(False)
        if self.config.freeze_text:
            self.language_encoder.requires_grad_(False)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        text_model: Optional[str] = None,
        device: Optional[str] = None,
    ) -> "UnrealCLIP":
        config_path = os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)), "config.json")
        if os.path.isfile(config_path):
            config = UnrealCLIPConfig.from_json(config_path, text_model=text_model)
        else:
            config = UnrealCLIPConfig(text_model=text_model or "bert-base-uncased")
        model = cls(config)
        load_checkpoint(model, checkpoint_path, strict=True, verbose=True)
        if device is not None:
            model.to(device)
        model.eval()
        return model

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        features = self.vision_encoder(images)
        return F.normalize(self.mm_vision_proj(features), dim=-1)

    def encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden = self.language_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).last_hidden_state[:, 0]
        return F.normalize(self.mm_language_proj(hidden), dim=-1)

    @torch.no_grad()
    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """Return the unprojected 1024-dimensional image representation."""
        return self.vision_encoder(images)

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        vessel_input_ids: Optional[torch.Tensor] = None,
        vessel_attention_mask: Optional[torch.Tensor] = None,
        vessel_labels: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> dict:
        local_image_features = self.encode_image(images)
        local_text_features = self.encode_text(input_ids, attention_mask)

        if self.config.use_gather:
            image_features, text_features = gather_features(
                local_image_features, local_text_features
            )
        else:
            image_features, text_features = local_image_features, local_text_features

        if labels is None:
            labels = torch.arange(image_features.shape[0], device=image_features.device)
        logits_per_image = self.logit_scale * image_features @ text_features.t()
        logits_per_text = logits_per_image.t()
        clip_loss = 0.5 * (
            F.cross_entropy(logits_per_image, labels)
            + F.cross_entropy(logits_per_text, labels)
        )
        output = {
            "loss": clip_loss,
            "clip_loss": clip_loss,
            "logits": 0.5 * (logits_per_image + logits_per_text),
        }

        vessel_inputs = (vessel_input_ids, vessel_attention_mask, vessel_labels)
        if any(value is not None for value in vessel_inputs):
            if not all(value is not None for value in vessel_inputs):
                raise ValueError("Vessel ids, masks and labels must be supplied together")
            batch, vessels, length = vessel_input_ids.shape
            vessel_text = self.encode_text(
                vessel_input_ids.reshape(batch * vessels, length),
                vessel_attention_mask.reshape(batch * vessels, length),
            ).reshape(batch, vessels, -1)
            vag = self.vag_supervision(
                local_image_features, vessel_text, vessel_labels, self.logit_scale
            )
            output.update(vag)
            output["pu_loss"] = vag["vag_loss"]
            output["loss"] = clip_loss + self.vessel_loss_weight * vag["vag_loss"]
        return output
