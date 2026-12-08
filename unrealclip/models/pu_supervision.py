"""Progressive Unreality Supervision (PU-Supervision)."""

from __future__ import annotations

import json
import random
from collections import OrderedDict
from typing import Optional, Sequence

import torch

from .adaptive_sampler import AdaptiveSampler


VESSEL_NAMES = ("LM", "LAD", "LCX", "RCA")
VESSEL_FULL_NAMES = (
    "Left Main Coronary Artery (LM)",
    "Left Anterior Descending Artery (LAD)",
    "Left Circumflex Artery (LCX)",
    "Right Coronary Artery (RCA)",
)

DEFAULT_MODIFIER_LABELS = OrderedDict(
    (
        ("definitely", 0.0),
        ("very likely", 0.1),
        ("probably", 0.2),
        ("likely", 0.3),
        ("possibly", 0.4),
        ("may", 0.5),
        ("improbably", 0.6),
        ("unlikely", 0.7),
        ("quite unlikely", 0.8),
        ("very unlikely", 0.9),
        ("definitely not", 1.0),
    )
)


class UnrealitySemanticBase:
    """The assertion-flip operator and the graded modifier-to-label mapping."""

    def __init__(self, modifier_labels: Optional[dict[str, float]] = None):
        labels = DEFAULT_MODIFIER_LABELS if modifier_labels is None else modifier_labels
        if "maybe" in labels and "may" not in labels:
            labels = dict(labels)
            labels["may"] = labels.pop("maybe")
        if not labels:
            raise ValueError("The unreality semantic base cannot be empty")
        for modifier, label in labels.items():
            if not 0.0 <= float(label) <= 1.0:
                raise ValueError(f"Invalid label for {modifier!r}: {label}")
        self.modifier_labels = OrderedDict(
            sorted(((str(m), float(y)) for m, y in labels.items()), key=lambda item: item[1])
        )

    @classmethod
    def from_json(cls, path: str) -> "UnrealitySemanticBase":
        with open(path, "r", encoding="utf-8") as handle:
            return cls(json.load(handle))

    def to_dict(self) -> dict[str, float]:
        return dict(self.modifier_labels)

    @staticmethod
    def build_statements(vessel_labels: Sequence[int]) -> list[str]:
        if len(vessel_labels) != 4:
            raise ValueError("Expected labels in LM/LAD/LCX/RCA order")
        return [
            f"{name} has{'' if int(label) else ' no'} stenosis or plaque"
            for name, label in zip(VESSEL_FULL_NAMES, vessel_labels)
        ]

    @staticmethod
    def flip(text: str) -> str:
        if " has no " in text:
            return text.replace(" has no ", " has ", 1)
        if " has " in text:
            return text.replace(" has ", " has no ", 1)
        raise ValueError(f"VL-Text must contain 'has' or 'has no': {text!r}")

    @staticmethod
    def modify(flipped_text: str, modifier: str) -> str:
        if modifier == "definitely not":
            return f"It is definitely not the case that {flipped_text}"
        if modifier == "may":
            if " has no " in flipped_text:
                return flipped_text.replace(" has no ", " may have no ", 1)
            return flipped_text.replace(" has ", " may have ", 1)
        if " has no " in flipped_text:
            return flipped_text.replace(" has no ", f" {modifier} has no ", 1)
        if " has " in flipped_text:
            return flipped_text.replace(" has ", f" {modifier} has ", 1)
        raise ValueError(f"Modified VL-Text must contain 'has' or 'has no': {flipped_text!r}")

    def generate(self, text: str, modifier: str) -> tuple[str, float]:
        if modifier not in self.modifier_labels:
            raise KeyError(f"Unknown semantic modifier {modifier!r}")
        return self.modify(self.flip(text), modifier), self.modifier_labels[modifier]

    def modifiers_in_bucket(self, sampler: AdaptiveSampler, bucket: int) -> list[str]:
        return [
            modifier
            for modifier, label in self.modifier_labels.items()
            if sampler.label_to_bucket(label) == bucket
        ]

    def validate_buckets(self, sampler: AdaptiveSampler) -> None:
        empty = [
            bucket
            for bucket in range(sampler.num_buckets)
            if not self.modifiers_in_bucket(sampler, bucket)
        ]
        if empty:
            raise ValueError(f"Semantic buckets {empty} contain no modifiers")


class PUSupervision:
    """Construct counterfactual VL-Texts and continuous semantic labels."""

    def __init__(self, semantic_base: Optional[UnrealitySemanticBase] = None):
        self.semantic_base = semantic_base or UnrealitySemanticBase()

    def transform_batch(
        self,
        batch_texts: Sequence[Sequence[str]],
        n_flip: int = 2,
        graded: bool = True,
        sampler: Optional[AdaptiveSampler] = None,
        rng: Optional[random.Random] = None,
    ) -> tuple[list[list[str]], torch.Tensor, torch.Tensor, torch.Tensor]:
        if not 0 <= n_flip <= 4:
            raise ValueError("n_flip must be between 0 and 4")
        rng = rng or random
        bucket_mapper = sampler or AdaptiveSampler()
        self.semantic_base.validate_buckets(bucket_mapper)

        output_texts: list[list[str]] = []
        all_targets, all_flipped, all_buckets = [], [], []
        for vessel_texts in batch_texts:
            if len(vessel_texts) != 4:
                raise ValueError("Each sample must contain four VL-Texts")
            transformed = list(vessel_texts)
            targets = [1.0] * 4
            flipped_mask = [False] * 4
            bucket_indices = [-1] * 4
            for index in rng.sample(range(4), n_flip):
                if graded:
                    if sampler is not None:
                        bucket = sampler.sample_bucket(rng)
                        candidates = self.semantic_base.modifiers_in_bucket(sampler, bucket)
                        modifier = rng.choice(candidates)
                    else:
                        modifier = rng.choice(list(self.semantic_base.modifier_labels))
                        bucket = bucket_mapper.label_to_bucket(
                            self.semantic_base.modifier_labels[modifier]
                        )
                    transformed[index], targets[index] = self.semantic_base.generate(
                        vessel_texts[index], modifier
                    )
                    bucket_indices[index] = bucket
                else:
                    transformed[index] = self.semantic_base.flip(vessel_texts[index])
                    targets[index] = 0.0
                    bucket_indices[index] = 0
                flipped_mask[index] = True

            output_texts.append(transformed)
            all_targets.append(targets)
            all_flipped.append(flipped_mask)
            all_buckets.append(bucket_indices)

        return (
            output_texts,
            torch.tensor(all_targets, dtype=torch.float32),
            torch.tensor(all_flipped, dtype=torch.bool),
            torch.tensor(all_buckets, dtype=torch.long),
        )
