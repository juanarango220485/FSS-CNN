from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SIZE = 126
CHANNELS = 3
_TEMPERATURE_RE = re.compile(r"mm_([-+]?\d+(?:\.\d+)?)")


def list_image_files(data_dir: str | Path, limit: int | None = None) -> list[Path]:
    """Return TIFF files in a deterministic order."""
    data_path = Path(data_dir)
    files = sorted([*data_path.glob("*.tif"), *data_path.glob("*.tiff")])
    if limit is not None:
        files = files[:limit]
    if not files:
        raise FileNotFoundError(f"No TIFF files found in {data_path}")
    return files


def label_from_filename(path: str | Path) -> float:
    match = _TEMPERATURE_RE.search(Path(path).name)
    if not match:
        raise ValueError(f"Could not parse temperature label from {path}")
    return float(match.group(1))


def load_speckle_image(path: str | Path, image_size: int = IMAGE_SIZE) -> np.ndarray:
    """Load one speckle image using the same preprocessing for train and predict."""
    with Image.open(path) as image:
        image = image.convert("L").resize((image_size, image_size), Image.Resampling.LANCZOS)
        array = np.asarray(image, dtype=np.float32) / 255.0
    return np.repeat(array[..., np.newaxis], CHANNELS, axis=-1)


def load_dataset(
    data_dir: str | Path,
    image_size: int = IMAGE_SIZE,
    limit: int | None = None,
) -> tuple[np.ndarray, np.ndarray, list[Path]]:
    files = list_image_files(data_dir, limit=limit)
    x = np.stack([load_speckle_image(path, image_size=image_size) for path in files])
    y = np.asarray([label_from_filename(path) for path in files], dtype=np.float32)
    return x, y, files
