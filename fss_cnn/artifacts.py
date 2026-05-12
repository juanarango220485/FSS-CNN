from __future__ import annotations

from pathlib import Path

from .model import build_cnn_fss


def is_lfs_pointer(path: str | Path) -> bool:
    model_path = Path(path)
    if not model_path.exists() or model_path.stat().st_size > 1024:
        return False
    return model_path.read_text(errors="ignore").startswith("version https://git-lfs.github.com/spec/v1")


def load_regression_model(
    model_path: str | Path | None = None,
    weights_path: str | Path | None = None,
    image_size: int = 126,
):
    from tensorflow.keras.models import load_model

    if model_path is not None:
        candidate = Path(model_path)
        if candidate.exists() and not is_lfs_pointer(candidate):
            return load_model(candidate)

    if weights_path is None:
        raise FileNotFoundError("Provide a real model file or a weights file.")

    weights = Path(weights_path)
    if not weights.exists() or is_lfs_pointer(weights):
        raise FileNotFoundError(f"Weights file is missing or is a Git LFS pointer: {weights}")

    model = build_cnn_fss(dim=image_size)
    model.load_weights(weights)
    return model
