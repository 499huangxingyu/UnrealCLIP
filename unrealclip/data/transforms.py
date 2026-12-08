"""CCTA loading, HU windowing and volumetric augmentation."""

from __future__ import annotations

import numpy as np
import torch


def load_volume(path: str) -> np.ndarray:
    if path.endswith(".npy"):
        volume = np.load(path)
    elif path.endswith(".pt"):
        volume = torch.load(path, map_location="cpu", weights_only=False).numpy()
    else:
        import SimpleITK as sitk

        volume = sitk.GetArrayFromImage(sitk.ReadImage(path))
    volume = np.asarray(volume, dtype=np.float32)
    if volume.ndim == 4 and volume.shape[0] == 1:
        volume = volume[0]
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D CCTA volume, got shape {volume.shape}")
    if not np.isfinite(volume).all():
        raise ValueError("CCTA volume contains NaN or infinite values")
    return volume


def window_ct(volume: np.ndarray, minimum: float = -500.0, maximum: float = 1000.0) -> np.ndarray:
    """Clip HU values to the paper window and linearly map them to [0, 1]."""
    if maximum <= minimum:
        raise ValueError("maximum must be greater than minimum")
    image = np.clip(volume, minimum, maximum)
    image = (image - minimum) / (maximum - minimum)
    if float(image.max()) == 0.0:
        raise ValueError("CCTA volume is all zero after HU windowing")
    return image[np.newaxis].astype(np.float32)


def build_train_transforms(probability: float = 0.1):
    import monai.transforms as mtf

    return mtf.Compose(
        [
            mtf.RandRotate90(prob=probability, spatial_axes=(1, 2)),
            mtf.RandFlip(prob=probability, spatial_axis=0),
            mtf.RandFlip(prob=probability, spatial_axis=1),
            mtf.RandFlip(prob=probability, spatial_axis=2),
            mtf.ToTensor(dtype=torch.float32),
        ]
    )


def build_eval_transforms():
    import monai.transforms as mtf

    return mtf.Compose([mtf.ToTensor(dtype=torch.float32)])


def to_multichannel(image: torch.Tensor, channels: int = 3) -> torch.Tensor:
    if channels == 1:
        return image
    if image.shape[0] != 1:
        raise ValueError("Expected a single-channel CCTA tensor")
    return image.repeat(channels, 1, 1, 1)
