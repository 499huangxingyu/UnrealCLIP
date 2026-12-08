"""Strict safetensors/PyTorch checkpoint loading with useful diagnostics."""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch


@dataclass
class CheckpointReport:
    matched: int
    model_tensors: int
    missing: list[str]
    unexpected: list[str]
    shape_mismatched: list[tuple[str, tuple, tuple]]


def load_state_dict(path: str) -> dict[str, torch.Tensor]:
    extension = os.path.splitext(path)[1].lower()
    if extension == ".safetensors":
        from safetensors.torch import load_file

        return load_file(path, device="cpu")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in state and isinstance(state[key], dict):
                return state[key]
    if not isinstance(state, dict):
        raise TypeError(f"Checkpoint {path} does not contain a state dict")
    return state


def load_checkpoint(
    model: torch.nn.Module,
    path: str,
    strict: bool = True,
    verbose: bool = False,
) -> CheckpointReport:
    state = load_state_dict(path)
    state = {
        (key[len("module."):] if key.startswith("module.") else key): value
        for key, value in state.items()
    }
    own = model.state_dict()
    filtered = {}
    mismatched = []
    for key, value in state.items():
        if key in own and tuple(own[key].shape) != tuple(value.shape):
            mismatched.append((key, tuple(value.shape), tuple(own[key].shape)))
        else:
            filtered[key] = value

    incompatible = model.load_state_dict(filtered, strict=False)
    matched = len(set(filtered).intersection(own))
    report = CheckpointReport(
        matched=matched,
        model_tensors=len(own),
        missing=list(incompatible.missing_keys),
        unexpected=list(incompatible.unexpected_keys),
        shape_mismatched=mismatched,
    )
    if verbose:
        print(
            f"[checkpoint] matched {report.matched}/{report.model_tensors} tensors; "
            f"missing={len(report.missing)}, unexpected={len(report.unexpected)}, "
            f"shape_mismatched={len(report.shape_mismatched)}"
        )
    if strict and (report.missing or report.unexpected or report.shape_mismatched):
        details = [
            f"missing={report.missing[:10]}",
            f"unexpected={report.unexpected[:10]}",
            f"shape_mismatched={report.shape_mismatched[:5]}",
        ]
        raise RuntimeError("Checkpoint is incompatible with UnrealCLIP: " + "; ".join(details))
    return report


def save_checkpoint(model: torch.nn.Module, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    state = {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}
    if path.endswith(".safetensors"):
        from safetensors.torch import save_file

        save_file(state, path)
    else:
        torch.save(state, path)
