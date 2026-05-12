# FSS-CNN

CNN regression model for estimating temperature from FSS speckle TIFF images.

The original notebooks are kept in the repository, but the reproducible entry
points are now the Python scripts in `scripts/`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
git lfs pull
```

`model.h5`, `weights.h5`, TIFF files, and future `.keras` artifacts are tracked
with Git LFS. If `model.h5` is only a small text file that starts with
`version https://git-lfs.github.com/spec/v1`, run `git lfs pull`.

## Train

```bash
python scripts/train.py --data-dir dataset --epochs 300 --model-out artifacts/model.keras
```

Useful development run:

```bash
python scripts/train.py --data-dir dataset --epochs 1 --limit 16 --model-out artifacts/smoke.keras
```

## Predict

Predict by dataset index:

```bash
python scripts/predict.py --data-dir dataset --model artifacts/model.keras --index 40
```

Predict one file:

```bash
python scripts/predict.py --image dataset/0040FSS_1490.0nm_02.5mm_008.0C.tiff --model artifacts/model.keras
```

If you only have weights, the script can rebuild the architecture:

```bash
python scripts/predict.py --data-dir dataset --weights weights.h5 --index 40
```

## Notes

- Image files are loaded in sorted order for reproducible indexing.
- Labels are parsed from the temperature embedded after `mm_` in each filename.
- Training and prediction use the same preprocessing: grayscale resize,
  `float32` conversion, normalization to `[0, 1]`, and repeat to 3 channels.
- Regression metrics are MAE and RMSE; classification accuracy is intentionally
  not used.

## Development

For a lighter test-only environment that does not install TensorFlow:

```bash
pip install -e ".[test]"
python -m pytest -q
```
