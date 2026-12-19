"""
predict.py
==========
Helpers used by the Streamlit app (and usable from notebooks):
  * get_model()          -> load a pre-trained model or train a new one quickly
  * forecast_next_days() -> recursive multi-day forecast
"""
import config  # noqa: F401

import numpy as np
from tensorflow import keras

import train

NAMES = {"Vanilla RNN": "RNN", "LSTM": "LSTM", "GRU": "GRU", "MLP (non-recurrent)": "MLP"}


def pretrained_path(stock, model_type, window):
    return config.MODELS_DIR / f"{stock}_{model_type}_w{window}.keras"


def get_model(model_type, data, stock=None, epochs=30, force_train=False):
    """
    Returns (model, source_text).

    A saved model is used only if it was trained with exactly the same setup:
    bundled stock + window of 60 days + default scaling. In every other case
    (other window length, uploaded CSV ...) a new model is trained - takes
    roughly 10-60 seconds on a normal laptop.
    """
    if (stock and not force_train and data.window == config.DEFAULTS["window"]
            and data.scaling == config.DEFAULTS["scaling"]):
        path = pretrained_path(stock, model_type, data.window)
        if path.exists():
            return keras.models.load_model(path, compile=False), "pre-trained model loaded from models/ folder"
    model, hist, seconds = train.train_model(model_type, data, epochs=epochs)
    return model, f"trained just now in {seconds:.0f} s ({len(hist['loss'])} epochs, early stopping on)"


def forecast_next_days(model, data, prices, n_days):
    """
    Predict n_days into the future RECURSIVELY: the prediction for day 1 is fed
    back as an input for day 2, and so on. Errors accumulate, so treat day 2+
    forecasts as rough illustrations only.
    """
    history = list(np.asarray(prices, dtype=float)[-data.window:])
    out = []
    for _ in range(n_days):
        x = data.scale_window(np.array(history[-data.window:]))
        y_scaled = float(model(x, training=False).numpy().ravel()[0])
        price = float(data._unscale(np.array([y_scaled]), np.array([history[-1]]))[0])
        out.append(price)
        history.append(price)
    return out
