"""
train.py
========
Training, prediction and evaluation helpers (+ a small demo when run directly).

Run a quick demo (trains MLP, RNN, LSTM and GRU on one stock):
    python src/train.py --stock AAPL
"""
import config  # noqa: F401

import argparse
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras

import data_utils
import metrics
import models


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def train_model(model_type, data, cfg=None, verbose=0, extra_callbacks=None, **overrides):
    """
    Train one neural model and return (model, history_dict, seconds).

    Training strategy
      * Loss        : MSE (default) or Huber
      * Optimiser   : Adam, initial learning rate cfg['lr']
      * LR schedule : ReduceLROnPlateau  (halve LR if val-loss stalls)
      * Regularise  : Dropout layer + EarlyStopping (restore best weights)
      * Clipping    : Adam(clipnorm=...)  limits the gradient size
    """
    cfg = {**config.DEFAULTS, **(cfg or {}), **overrides}
    keras.utils.set_random_seed(int(cfg["seed"]))   # makes results reproducible

    model = models.build_model(model_type, data.window, units=cfg["units"],
                               dropout=cfg["dropout"], lr=cfg["lr"],
                               clipnorm=cfg["clipnorm"], loss=cfg["loss"])
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg["patience"],
                                      min_delta=cfg["min_delta"], restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=cfg["lr_factor"],
                                          patience=cfg["lr_patience"], min_delta=cfg["min_delta"],
                                          min_lr=1e-6),
    ] + list(extra_callbacks or [])
    # Gradient size of the UNTRAINED network (to discuss exploding gradients).
    init_norms = weight_gradient_norms(model, data.X["train"], data.y["train"])
    t0 = time.time()
    hist = model.fit(data.X["train"], data.y["train"],
                     validation_data=(data.X["val"], data.y["val"]),
                     epochs=int(cfg["epochs"]), batch_size=int(cfg["batch_size"]),
                     shuffle=True,   # shuffling TRAINING windows is safe (split is already done)
                     callbacks=callbacks, verbose=verbose)
    seconds = time.time() - t0
    history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    history["init_grad_norm_mean"] = float(init_norms.mean())
    history["init_grad_norm_max"] = float(init_norms.max())
    return model, history, seconds


# ----------------------------------------------------------------------------
# Prediction / evaluation
# ----------------------------------------------------------------------------
def predict_prices(model, data, split="test") -> np.ndarray:
    """Predict the next-day price (in dollars) for every window of a split."""
    X = data.X[split]
    parts = [model(X[i:i + 512], training=False).numpy().ravel() for i in range(0, len(X), 512)]
    return data.inverse_target(np.concatenate(parts), split)


def baseline_prices(name, data, split="test") -> np.ndarray:
    if name.startswith("Naive"):
        return models.naive_forecast(data.raw_X[split])
    return models.moving_average_forecast(data.raw_X[split])


def evaluate_prices(data, y_pred, split="test") -> dict:
    return metrics.all_metrics(data.y_price[split], y_pred, data.last_price[split])


# ----------------------------------------------------------------------------
# Vanishing-gradient / long-term-dependency diagnostics
# ----------------------------------------------------------------------------
def gradient_sensitivity(model, X) -> np.ndarray:
    """
    |d output / d input_t| averaged over many samples, for every time step t.
    Index 0 = oldest day in the window, index -1 = most recent day.
    If the values of OLD days are ~0 the network has (almost) forgotten them
    -> a symptom of the vanishing-gradient problem.
    """
    X_t = tf.convert_to_tensor(X)
    with tf.GradientTape() as tape:
        tape.watch(X_t)
        out = model(X_t, training=False)
        total = tf.reduce_sum(out)           # sum -> each sample's gradient stays independent
    grads = tape.gradient(total, X_t)        # shape (N, window, 1)
    return tf.reduce_mean(tf.abs(grads[..., 0]), axis=0).numpy()


def weight_gradient_norms(model, X, y, n_batches=40, batch_size=64) -> np.ndarray:
    """Global L2 norm of d loss / d weights for several mini-batches (no update)."""
    norms = []
    for i in range(min(n_batches, len(X) // batch_size)):
        xb = X[i * batch_size:(i + 1) * batch_size]
        yb = y[i * batch_size:(i + 1) * batch_size]
        with tf.GradientTape() as tape:
            pred = tf.squeeze(model(xb, training=True), axis=-1)
            loss = tf.reduce_mean(tf.square(pred - yb))
        grads = tape.gradient(loss, model.trainable_variables)
        norms.append(float(tf.linalg.global_norm([g for g in grads if g is not None])))
    return np.array(norms)


# ----------------------------------------------------------------------------
# Demo
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quick training demo")
    parser.add_argument("--stock", default=config.DEFAULT_STOCK)
    parser.add_argument("--window", type=int, default=config.DEFAULTS["window"])
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    df, rep = data_utils.clean_series(data_utils.load_stock(args.stock))
    d = data_utils.prepare_from_dataframe(df, window=args.window)
    print(f"{args.stock}: {rep['rows_clean']} days, test period {d.boundaries['test']}")

    for name in config.BASELINE_NAMES:
        print(f"{name:<22}", {k: round(v, 3) for k, v in evaluate_prices(d, baseline_prices(name, d)).items()})
    for mt in config.MODEL_TYPES:
        m, h, sec = train_model(mt, d, epochs=args.epochs)
        res = evaluate_prices(d, predict_prices(m, d))
        print(f"{mt:<22}", {k: round(v, 3) for k, v in res.items()}, f"({sec:.0f}s, {len(h['loss'])} epochs)")
