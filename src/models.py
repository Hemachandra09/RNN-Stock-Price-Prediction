"""
models.py
=========
All forecasting models used in the project.

  * Baselines (no learning):  Naive "tomorrow = today",  Moving average
  * Non-recurrent neural net: MLP  (Multi-Layer Perceptron / dense network)
  * Recurrent neural nets   : Vanilla RNN, LSTM, GRU

All neural models get the same input (window of previous prices) and produce
ONE number: the (scaled) price of the next day.
"""
import config  # noqa: F401

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers


# ----------------------------------------------------------------------------
# Baselines  (work directly on REAL prices, no training needed)
# ----------------------------------------------------------------------------
def naive_forecast(raw_windows: np.ndarray) -> np.ndarray:
    """'Persistence' model: predict that tomorrow's price = today's price."""
    return raw_windows[:, -1].copy()


def moving_average_forecast(raw_windows: np.ndarray) -> np.ndarray:
    """Predict tomorrow's price = average of the last `window` prices."""
    return raw_windows.mean(axis=1)


# ----------------------------------------------------------------------------
# Neural models
# ----------------------------------------------------------------------------
def build_model(model_type: str, window: int, units: int = 64, dropout: float = 0.2,
                lr: float = 1e-3, clipnorm=1.0, loss: str = "mse") -> keras.Model:
    """
    Build and compile a model.

    model_type : "MLP", "RNN", "LSTM" or "GRU"
    units      : size of the hidden layer
    dropout    : fraction of units randomly switched off while training
                 (a regulariser that reduces over-fitting)
    lr         : Adam learning rate
    clipnorm   : gradient clipping threshold. If the norm of a gradient is
                 bigger than this value it is scaled down to exactly this
                 value. Protects against EXPLODING gradients. None = off.
    loss       : "mse" (mean squared error) or "huber" (robust to outliers)
    """
    model_type = model_type.upper()
    inputs = keras.Input(shape=(window, 1), name="price_window")

    if model_type == "MLP":
        # Non-recurrent baseline: flatten the window and use ordinary dense layers.
        x = layers.Flatten()(inputs)
        x = layers.Dense(units, activation="relu")(x)
        x = layers.Dropout(dropout)(x)
        x = layers.Dense(units // 2, activation="relu")(x)
    elif model_type == "RNN":
        # Vanilla RNN: h_t = tanh(W x_t + U h_(t-1) + b)  -> suffers from vanishing gradients
        x = layers.SimpleRNN(units, activation="tanh")(inputs)
        x = layers.Dropout(dropout)(x)
        x = layers.Dense(units // 2, activation="relu")(x)
    elif model_type == "LSTM":
        # LSTM: has a cell state + input/forget/output gates -> keeps long memory
        x = layers.LSTM(units)(inputs)
        x = layers.Dropout(dropout)(x)
        x = layers.Dense(units // 2, activation="relu")(x)
    elif model_type == "GRU":
        # GRU: simplified LSTM with only update/reset gates -> fewer parameters
        x = layers.GRU(units)(inputs)
        x = layers.Dropout(dropout)(x)
        x = layers.Dense(units // 2, activation="relu")(x)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    outputs = layers.Dense(1, name="next_price")(x)   # linear output = regression
    model = keras.Model(inputs, outputs, name=f"{model_type}_model")

    optimizer = keras.optimizers.Adam(learning_rate=lr, clipnorm=clipnorm)
    keras_loss = keras.losses.Huber() if loss == "huber" else "mse"
    model.compile(optimizer=optimizer, loss=keras_loss, metrics=["mae"])
    return model
