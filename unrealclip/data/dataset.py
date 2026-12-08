"""CCTA-report dataset and PU-Supervision training collator."""

from __future__ import annotations

import json
import os
import random
from typing import Optional

import torch
from torch.utils.data import Dataset

from ..models.adaptive_sampler import AdaptiveSampler
from ..models.pu_supervision import PUSupervision, UnrealitySemanticBase
from .transforms import build_eval_transforms, build_train_transforms, load_volume, to_multichannel, window_ct


class CCTAPretrainingDataset(Dataset):
    """Load image-report pairs and four truthful vessel-level statements."""

    def __init__(
        self,
        json_path: str,
        split: str,
        data_root: str = "",
        window: tuple[float, float] = (-500.0, 1000.0),
        in_channels: int = 3,
        augment: bool = False,
        limit: Optional[int] = None,
    ):
        with open(json_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if split not in payload:
            raise KeyError(f"Split {split!r} is absent from {json_path}")
        self.records = list(payload[split])
        if limit is not None:
            self.records = self.records[:limit]
        if not self.records:
            raise ValueError(f"No records found in split {split!r}")
        self.data_root = data_root
        self.window = window
        self.in_channels = in_channels
        self.transform = build_train_transforms() if augment else build_eval_transforms()

    def __len__(self) -> int:
        return len(self.records)

    def _path(self, path: str) -> str:
        return os.path.join(self.data_root, path) if self.data_root else path

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        image = window_ct(load_volume(self._path(record["image"])), *self.window)
        image = to_multichannel(self.transform(image), self.in_channels)

        if "report" in record:
            report = str(record["report"])
        else:
            with open(self._path(record["text"]), "r", encoding="utf-8") as handle:
                report = handle.read()

        if "vessel_texts" in record:
            vessel_texts = list(record["vessel_texts"])
            if len(vessel_texts) != 4:
                raise ValueError("vessel_texts must follow LM/LAD/LCX/RCA order")
        else:
            vessel_texts = UnrealitySemanticBase.build_statements(record["vessels"])

        return {
            "image": image,
            "report": report,
            "vessel_texts": vessel_texts,
        }


class UnrealCLIPCollator:
    """Tokenize reports and apply PU-Supervision in the main process.

    Keeping counterfactual generation here ensures DataLoader workers never hold
    stale copies of the AdaptiveSampler.
    """

    def __init__(
        self,
        tokenizer,
        pu_supervision: PUSupervision,
        sampler: Optional[AdaptiveSampler] = None,
        n_flip: int = 2,
        graded: bool = True,
        max_length: int = 512,
        vessel_max_length: int = 64,
        seed: int = 2024,
    ):
        self.tokenizer = tokenizer
        self.pu_supervision = pu_supervision
        self.sampler = sampler
        self.n_flip = n_flip
        self.graded = graded
        self.max_length = max_length
        self.vessel_max_length = vessel_max_length
        self.rng = random.Random(seed)

    def __call__(self, batch: list[dict]) -> dict:
        images = torch.stack([sample["image"] for sample in batch])
        reports = self.tokenizer(
            [sample["report"] for sample in batch],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        vessel_texts, targets, flipped, buckets = self.pu_supervision.transform_batch(
            [sample["vessel_texts"] for sample in batch],
            n_flip=self.n_flip,
            graded=self.graded,
            sampler=self.sampler,
            rng=self.rng,
        )
        flat_texts = [text for sample in vessel_texts for text in sample]
        vessels = self.tokenizer(
            flat_texts,
            max_length=self.vessel_max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        batch_size = len(batch)
        return {
            "images": images,
            "input_ids": reports["input_ids"],
            "attention_mask": reports["attention_mask"],
            "vessel_input_ids": vessels["input_ids"].reshape(batch_size, 4, -1),
            "vessel_attention_mask": vessels["attention_mask"].reshape(batch_size, 4, -1),
            "vessel_labels": targets,
            "vessel_flipped_mask": flipped,
            "vessel_bucket_indices": buckets,
        }
