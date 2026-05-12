from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.metrics import max_error, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from fss_cnn.data import IMAGE_SIZE, load_dataset
from fss_cnn.model import build_cnn_fss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the FSS-CNN regression model.")
    parser.add_argument("--data-dir", default="dataset", help="Directory containing TIFF speckle images.")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=8e-5)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="Limit images for smoke runs.")
    parser.add_argument("--model-out", default="artifacts/model.keras")
    parser.add_argument("--weights-out", default=None, help="Optional path for separate weights.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    x, y, files = load_dataset(args.data_dir, image_size=args.image_size, limit=args.limit)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    model = build_cnn_fss(dim=args.image_size, learning_rate=args.learning_rate)
    model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
        verbose=1,
    )

    model_out = Path(args.model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_out)
    if args.weights_out:
        weights_out = Path(args.weights_out)
        weights_out.parent.mkdir(parents=True, exist_ok=True)
        model.save_weights(weights_out)

    y_pred = model.predict(x_test).reshape(-1)
    mse = mean_squared_error(y_test, y_pred)
    print(f"Files: {len(files)}")
    print(f"MSE: {mse:.2f}")
    print(f"MAE: {mean_absolute_error(y_test, y_pred):.2f}")
    print(f"RMSE: {np.sqrt(mse):.2f}")
    print(f"Maximum error: {max_error(y_test, y_pred):.2f}")
    print(f"R2: {r2_score(y_test, y_pred):.4f}")


if __name__ == "__main__":
    main()
