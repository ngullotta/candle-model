import tensorflow as tf
from tensorflow.keras import layers, Model
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def build_hybrid_tcn_attention(
    seq_len: int, num_features: int, num_targets: int, filters: int = 64
) -> Model:
    inputs = layers.Input(shape=(seq_len, num_features))
    x = inputs

    for d in [1, 2, 4, 8, 16]:
        conv = layers.Conv1D(
            filters=filters,
            kernel_size=3,
            padding="causal",
            dilation_rate=d,
            activation="relu",
        )(x)

        if x.shape[-1] != filters:
            x = layers.Conv1D(filters=filters, kernel_size=1, padding="same")(
                x
            )

        x = layers.Add()([x, conv])
        x = layers.LayerNormalization()(x)

    attention_out = layers.MultiHeadAttention(num_heads=4, key_dim=filters)(
        x, x
    )
    x = layers.Add()([x, attention_out])
    x = layers.LayerNormalization()(x)

    x = x[:, -1, :]
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_targets, activation="linear")(x)

    return Model(inputs, outputs, name="Hybrid_TCN_Attention")


class CompositeLoss(tf.keras.losses.Loss):
    def __init__(
        self, alpha: float = 1.0, beta: float = 1.0, gamma: float = 5.0
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.huber = tf.keras.losses.Huber(reduction="none")
        self.msle = tf.keras.losses.MeanSquaredLogarithmicError(
            reduction="none"
        )

    # Shape => (n,5) [OHLCV Data]
    #
    # This composite loss function uses the following terms:
    # - Lp = Huber(price)
    # - Lv = MSE(vol)
    # - Ls = ReLU(O-H) + ReLU(C-H) + Relu(L-O) + Relu(L-C)
    #
    # Huber smooths volatile information (price)
    # MSLE optimizes for (non negative) volume spikes
    # The ReLU's penalize the model for incorrect shapes (e.g High >= Close)
    #
    # The weights for each of these are, respectively: α, β, γ
    # Giving us a final, formal definition of:
    # Loss = αLp + βLv + γLs
    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        loss_price = tf.reduce_mean(
            self.huber(y_true[:, :4], y_pred[:, :4]), axis=-1
        )

        loss_volume = self.msle(y_true[:, 4], y_pred[:, 4])

        o, h, l, c = tf.unstack(y_pred[:, :4], axis=1)

        loss_structural = (
            tf.nn.relu(o - h)
            + tf.nn.relu(c - h)
            + tf.nn.relu(l - o)
            + tf.nn.relu(l - c)
        )

        return (
            self.alpha * loss_price
            + self.beta * loss_volume
            + self.gamma * loss_structural
        )


def prepare_data(filepath: str) -> np.ndarray:
    df = pd.read_csv(filepath)
    prev_close = df["close"].shift(1)

    for col in ["open", "high", "low", "close"]:
        df[f"log_ret_{col}"] = np.log(df[col] / prev_close)

    df["log_volume"] = np.log(df["volume"] + 1)
    df = df.dropna()

    return df[
        [
            "log_ret_open",
            "log_ret_high",
            "log_ret_low",
            "log_ret_close",
            "log_volume",
        ]
    ].values


def create_datasets(
    features: np.ndarray,
    seq_len: int,
    batch_size: int,
    split_ratio: float = 0.8,
):
    split_idx = int(len(features) * split_ratio)
    train_data = features[:split_idx]
    val_data = features[split_idx:]

    train_dataset = tf.keras.utils.timeseries_dataset_from_array(
        data=train_data[:-1],
        targets=train_data[seq_len:],
        sequence_length=seq_len,
        batch_size=batch_size,
        shuffle=True,
    )

    val_dataset = tf.keras.utils.timeseries_dataset_from_array(
        data=val_data[:-1],
        targets=val_data[seq_len:],
        sequence_length=seq_len,
        batch_size=batch_size,
        shuffle=False,
    )

    return train_dataset, val_dataset, val_data


def evaluate_model(
    model: Model,
    val_dataset: tf.data.Dataset,
    val_data: np.ndarray,
    seq_len: int,
):
    predictions = model.predict(val_dataset)

    last_known_closes = val_data[seq_len - 1 : -1, 3]
    actual_log_returns = val_data[seq_len:, :]

    predicted_prices = last_known_closes[:, None] * np.exp(predictions[:, :4])
    actual_prices = last_known_closes[:, None] * np.exp(
        actual_log_returns[:, :4]
    )

    pred_direction = np.sign(predictions[:, 3])
    actual_direction = np.sign(actual_log_returns[:, 3])
    directional_accuracy = np.mean(pred_direction == actual_direction) * 100

    model_rmse = np.sqrt(
        np.mean((predicted_prices[:, 3] - actual_prices[:, 3]) ** 2)
    )
    naive_rmse = np.sqrt(
        np.mean((last_known_closes - actual_prices[:, 3]) ** 2)
    )

    o, h, l, c = (
        predicted_prices[:, 0],
        predicted_prices[:, 1],
        predicted_prices[:, 2],
        predicted_prices[:, 3],
    )
    violations = np.sum((h < o) | (h < c) | (l > o) | (l > c))

    print(f"Directional Accuracy (Close): {directional_accuracy:.2f}%")
    print(f"Model RMSE: {model_rmse:.4f} | Naive RMSE: {naive_rmse:.4f}")
    print(f"Structural Violations: {violations} / {len(predictions)}")

    return actual_prices, predicted_prices, last_known_closes


def plot_predictions(
    actual: np.ndarray,
    predicted: np.ndarray,
    baseline: np.ndarray,
    start: int = 1000,
    end: int = 1100,
):
    plt.figure(figsize=(14, 5))
    plt.plot(
        actual[start:end, 3], label="Actual Close", marker=".", color="black"
    )
    plt.plot(
        predicted[start:end, 3],
        label="Predicted Close",
        marker=".",
        color="blue",
    )
    plt.plot(
        baseline[start:end],
        label="Naive Baseline",
        linestyle="--",
        color="red",
        alpha=0.5,
    )

    plt.title("Actual vs Predicted Close Prices")
    plt.legend()
    plt.show()


def main(
    data_path: str = "data/AAVEUSD_1.csv",
    seq_len: int = 500,
    batch_size: int = 256,
):
    features = prepare_data(data_path)
    train_dataset, val_dataset, val_data = create_datasets(
        features, seq_len, batch_size
    )

    model = build_hybrid_tcn_attention(
        seq_len=seq_len, num_features=5, num_targets=5
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=CompositeLoss(alpha=1.0, beta=0.5, gamma=10.0),
    )

    model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=50,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                patience=5, restore_best_weights=True
            )
        ],
    )

    actual_prices, predicted_prices, last_known_closes = evaluate_model(
        model, val_dataset, val_data, seq_len
    )
    plot_predictions(actual_prices, predicted_prices, last_known_closes)


if __name__ == "__main__":
    main()
