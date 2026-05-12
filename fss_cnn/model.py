from __future__ import annotations


def build_cnn_fss(dim: int = 126, learning_rate: float = 8e-5):
    from tensorflow.keras import optimizers
    from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D
    from tensorflow.keras.metrics import MeanAbsoluteError, RootMeanSquaredError
    from tensorflow.keras.models import Sequential

    cnn = Sequential(
        [
            Conv2D(64, (3, 3), padding="same", input_shape=(dim, dim, 3), activation="relu"),
            Conv2D(64, (3, 3), padding="same", activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Conv2D(256, (3, 3), padding="same", activation="relu"),
            Conv2D(256, (3, 3), padding="same", activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Conv2D(192, (3, 3), padding="same", activation="relu"),
            Conv2D(192, (3, 3), padding="same", activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Conv2D(128, (3, 3), padding="same", activation="relu"),
            Conv2D(128, (3, 3), padding="same", activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Flatten(),
            Dense(2048, activation="relu"),
            Dropout(0.5),
            Dense(1, activation="linear"),
        ]
    )
    cnn.compile(
        loss="mean_squared_error",
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        metrics=[MeanAbsoluteError(name="mae"), RootMeanSquaredError(name="rmse")],
    )
    return cnn
