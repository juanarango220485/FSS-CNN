# FSS-CNN

Temperature prediction from FSS speckle patterns using a convolutional neural network for regression.

This repository takes TIFF speckle images, parses the temperature label from each filename, and trains a reproducible model to estimate temperature from the speckle pattern. The original notebooks are still included, but the recommended workflow now lives in `scripts/` and `fss_cnn/`.

![Regression result](figures/Reg3.png)

## Why It Matters

- Loads TIFF files in a stable order for reproducible indexing and splits.
- Uses the same preprocessing for training and prediction.
- Reports regression metrics that match the task: MAE, RMSE, MSE, maximum error, and R2.
- Includes scripts, tests, CI, and lightweight packaging so the project is not notebook-only.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
git lfs pull
```

Models, weights, and TIFF images are handled with Git LFS. If `model.h5` is a small text file that starts with `version https://git-lfs.github.com/spec/v1`, run `git lfs pull`.

## Training

```bash
python scripts/train.py --data-dir dataset --epochs 300 --model-out artifacts/model.keras
```

Quick development run:

```bash
python scripts/train.py --data-dir dataset --epochs 1 --limit 16 --model-out artifacts/smoke.keras
```

## Prediction

Predict by sorted dataset index:

```bash
python scripts/predict.py --data-dir dataset --model artifacts/model.keras --index 40
```

Predict with existing weights:

```bash
python scripts/predict.py --data-dir dataset --weights weights.h5 --index 40
```

## Development

Run the lightweight test suite without installing TensorFlow:

```bash
pip install -e ".[test]"
python -m pytest -q
```

## Project Layout

```text
fss_cnn/        Reusable data, model, and artifact utilities
scripts/        Command-line training and prediction entry points
tests/          Parsing and preprocessing tests
dataset/        TIFF specklegrams
figures/        Training and regression visualizations
```

## Notes

- Labels are parsed from the temperature value after `mm_` in each TIFF filename.
- Preprocessing converts images to grayscale, resizes them to `126x126`, normalizes to `[0, 1]`, and repeats the image across 3 channels.
- New model artifacts should use the `.keras` format; legacy `.h5` files are kept for compatibility.
