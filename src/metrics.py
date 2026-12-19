"""
metrics.py
==========
Evaluation metrics. ALL metrics are computed on real prices (US dollars),
not on scaled values, so the numbers are easy to interpret.
"""
import numpy as np


def mae(y_true, y_pred):
    """Mean Absolute Error: average size of the error, in dollars."""
    return float(np.mean(np.abs(y_true - y_pred)))


def mse(y_true, y_pred):
    """Mean Squared Error: punishes large errors more strongly (dollars^2)."""
    return float(np.mean((y_true - y_pred) ** 2))


def rmse(y_true, y_pred):
    """Root Mean Squared Error: square root of MSE, back in dollars."""
    return float(np.sqrt(mse(y_true, y_pred)))


def mape(y_true, y_pred):
    """Mean Absolute Percentage Error (in %). Prices are always > 0 here."""
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)


def directional_accuracy(y_true, y_pred, last_price):
    """
    % of days where the model guessed the DIRECTION (up / down) correctly,
    compared with the last known price. 50 % = coin flip.
    """
    true_dir = np.sign(y_true - last_price)
    pred_dir = np.sign(y_pred - last_price)
    if np.all(pred_dir == 0):          # e.g. the naive model never predicts a move
        return float("nan")
    return float(np.mean(true_dir == pred_dir) * 100.0)


def all_metrics(y_true, y_pred, last_price):
    """Return every metric in one dictionary."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    last_price = np.asarray(last_price, dtype=float).ravel()
    return {
        "MAE": mae(y_true, y_pred),
        "MSE": mse(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "DirAcc": directional_accuracy(y_true, y_pred, last_price),
    }
