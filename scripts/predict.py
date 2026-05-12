from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from fss_cnn.artifacts import load_regression_model
from fss_cnn.data import IMAGE_SIZE, label_from_filename, list_image_files, load_speckle_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict temperature for one FSS speckle image.")
    parser.add_argument("--data-dir", default="dataset", help="Directory used with --index.")
    parser.add_argument("--image", default=None, help="Specific TIFF image to predict.")
    parser.add_argument("--index", type=int, default=None, help="Sorted dataset index to predict.")
    parser.add_argument("--model", default="model.keras", help="Full Keras model artifact.")
    parser.add_argument("--weights", default=None, help="Fallback weights artifact.")
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    return parser.parse_args()


def resolve_image(args: argparse.Namespace) -> Path:
    if args.image:
        return Path(args.image)
    if args.index is None:
        raise SystemExit("Provide either --image or --index.")
    files = list_image_files(args.data_dir)
    if args.index < 0 or args.index >= len(files):
        raise SystemExit(f"--index must be between 0 and {len(files) - 1}.")
    return files[args.index]


def main() -> None:
    args = parse_args()
    image_path = resolve_image(args)
    model = load_regression_model(args.model, args.weights, image_size=args.image_size)
    image = load_speckle_image(image_path, image_size=args.image_size)
    prediction = model.predict(np.expand_dims(image, axis=0), verbose=0).reshape(-1)[0]

    print(f"Image: {image_path}")
    print(f"Real temperature: {label_from_filename(image_path):.2f} C")
    print(f"Predicted temperature: {prediction:.2f} C")


if __name__ == "__main__":
    main()
