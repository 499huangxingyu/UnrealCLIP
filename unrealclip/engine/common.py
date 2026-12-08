"""Shared optimization utilities for pretraining."""

from __future__ import annotations

import math
from contextlib import nullcontext

import torch
from transformers import get_cosine_schedule_with_warmup


def build_optimizer(model: torch.nn.Module, lr: float, weight_decay: float):
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)


def build_scheduler(optimizer, total_steps: int, warmup_ratio: float):
    warmup_steps = int(math.ceil(total_steps * warmup_ratio))
    return get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)


def autocast_context(device: torch.device, precision: str):
    if device.type != "cuda":
        return nullcontext()
    if precision in ("bf16", "bfloat16"):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if precision in ("fp16", "float16"):
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def move_to_device(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


class RunningMeter:
    def __init__(self):
        self.total = 0.0
        self.count = 0

    def update(self, value: float) -> None:
        self.total += float(value)
        self.count += 1

    @property
    def average(self) -> float:
        return self.total / self.count if self.count else 0.0

    def reset(self) -> None:
        self.total = 0.0
        self.count = 0
