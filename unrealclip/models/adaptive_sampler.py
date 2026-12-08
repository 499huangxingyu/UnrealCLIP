"""Difficulty-aware Adaptive Sampler for Progressive Unreality Supervision."""

from __future__ import annotations

import math
import random
from typing import Optional, Sequence

import torch
import torch.nn.functional as F


class AdaptiveSampler:
    """Track counterfactual loss by semantic bucket using an EMA.

    Bucket intervals are [b/K, (b+1)/K), except for the final bucket, which
    includes 1.0. Only counterfactual samples update their originating buckets.
    """

    def __init__(
        self,
        num_buckets: int = 5,
        alpha: float = 0.9,
        temperature: float = 1.0,
        uniform_weight: float = 0.3,
    ):
        if num_buckets < 1:
            raise ValueError("num_buckets must be positive")
        if not 0.0 <= alpha < 1.0:
            raise ValueError("alpha must be in [0, 1)")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if not 0.0 <= uniform_weight <= 1.0:
            raise ValueError("uniform_weight must be in [0, 1]")

        self.num_buckets = num_buckets
        self.alpha = alpha
        self.temperature = temperature
        self.uniform_weight = uniform_weight
        self.bucket_loss_ema = [0.0] * num_buckets
        self.bucket_sample_count = [0] * num_buckets
        self.sampling_probs = [1.0 / num_buckets] * num_buckets
        self.step = 0

    def label_to_bucket(self, label: float) -> int:
        if not 0.0 <= label <= 1.0:
            raise ValueError(f"Semantic matching labels must be in [0, 1], got {label}")
        for bucket in range(self.num_buckets - 1):
            if bucket / self.num_buckets <= label < (bucket + 1) / self.num_buckets:
                return bucket
        return self.num_buckets - 1

    def bucket_range(self, bucket: int) -> tuple[float, float]:
        return bucket / self.num_buckets, (bucket + 1) / self.num_buckets

    def sample_bucket(self, rng: Optional[random.Random] = None) -> int:
        rng = rng or random
        return rng.choices(range(self.num_buckets), weights=self.sampling_probs, k=1)[0]

    def update(self, losses: Sequence[float], bucket_indices: Sequence[int]) -> None:
        if len(losses) != len(bucket_indices):
            raise ValueError("losses and bucket_indices must have the same length")
        if not losses:
            return

        self.step += 1
        for loss, bucket in zip(losses, bucket_indices):
            if not 0 <= bucket < self.num_buckets:
                raise ValueError(f"Invalid bucket index {bucket}")
            value = float(loss)
            if not math.isfinite(value):
                continue
            self.bucket_loss_ema[bucket] = (
                self.alpha * self.bucket_loss_ema[bucket]
                + (1.0 - self.alpha) * value
            )
            self.bucket_sample_count[bucket] += 1
        self._recompute_probabilities()

    @torch.no_grad()
    def update_from_logits(
        self,
        vessel_logits: torch.Tensor,
        vessel_labels: torch.Tensor,
        flipped_mask: torch.Tensor,
        bucket_indices: torch.Tensor,
    ) -> None:
        """Update EMAs only from flipped vessels and their sampled buckets."""
        losses = F.binary_cross_entropy_with_logits(
            vessel_logits.reshape(-1).float(),
            vessel_labels.reshape(-1).float(),
            reduction="none",
        )
        selected = flipped_mask.reshape(-1).bool()
        self.update(
            losses=losses[selected].cpu().tolist(),
            bucket_indices=bucket_indices.reshape(-1)[selected].cpu().tolist(),
        )

    def _recompute_probabilities(self) -> None:
        maximum = max(self.bucket_loss_ema)
        raw = [math.exp((loss - maximum) / self.temperature) for loss in self.bucket_loss_ema]
        normalizer = sum(raw)
        self.sampling_probs = [
            (1.0 - self.uniform_weight) * value / normalizer
            + self.uniform_weight / self.num_buckets
            for value in raw
        ]

    def state_dict(self) -> dict:
        return {
            "num_buckets": self.num_buckets,
            "alpha": self.alpha,
            "temperature": self.temperature,
            "uniform_weight": self.uniform_weight,
            "bucket_loss_ema": list(self.bucket_loss_ema),
            "bucket_sample_count": list(self.bucket_sample_count),
            "sampling_probs": list(self.sampling_probs),
            "step": self.step,
        }

    def load_state_dict(self, state: dict) -> None:
        if int(state["num_buckets"]) != self.num_buckets:
            raise ValueError("Cannot restore a sampler with a different bucket count")
        self.bucket_loss_ema = [float(x) for x in state["bucket_loss_ema"]]
        self.bucket_sample_count = [int(x) for x in state["bucket_sample_count"]]
        self.sampling_probs = [float(x) for x in state["sampling_probs"]]
        self.step = int(state["step"])
