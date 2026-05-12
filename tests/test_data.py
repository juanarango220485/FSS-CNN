from pathlib import Path

import numpy as np
from PIL import Image

from fss_cnn.data import label_from_filename, list_image_files, load_dataset, load_speckle_image


def test_label_from_filename_parses_temperature() -> None:
    name = "0040FSS_1490.0nm_02.5mm_008.0C.tiff"
    assert label_from_filename(name) == 8.0


def test_list_image_files_is_sorted(tmp_path: Path) -> None:
    for name in ["b_02.5mm_002.0C.tiff", "a_02.5mm_001.0C.tiff"]:
        (tmp_path / name).write_bytes(b"")
    assert [path.name for path in list_image_files(tmp_path)] == [
        "a_02.5mm_001.0C.tiff",
        "b_02.5mm_002.0C.tiff",
    ]


def test_load_speckle_image_normalizes_and_repeats_channels(tmp_path: Path) -> None:
    path = tmp_path / "0001FSS_1490.0nm_02.5mm_001.0C.tiff"
    Image.fromarray(np.full((4, 4), 255, dtype=np.uint8)).save(path)

    image = load_speckle_image(path, image_size=2)

    assert image.shape == (2, 2, 3)
    assert image.dtype == np.float32
    assert np.allclose(image, 1.0)


def test_load_dataset_uses_dynamic_length(tmp_path: Path) -> None:
    for i in range(2):
        path = tmp_path / f"000{i}FSS_1490.0nm_02.5mm_00{i}.0C.tiff"
        Image.fromarray(np.full((4, 4), i, dtype=np.uint8)).save(path)

    x, y, files = load_dataset(tmp_path, image_size=2)

    assert x.shape == (2, 2, 2, 3)
    assert y.tolist() == [0.0, 1.0]
    assert len(files) == 2
