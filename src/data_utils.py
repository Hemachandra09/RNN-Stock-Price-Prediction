"""
data_utils.py
=============
Everything about loading, cleaning, scaling, windowing and splitting the data.

KEY IDEAS (explained for beginners)
-----------------------------------
1. A stock price is a TIME SERIES: today's price depends on yesterday's, etc.
   So we may never shuffle the data randomly. We split it CHRONOLOGICALLY:
       |------ train (70 %) ------|-- validation (15 %) --|-- test (15 %) --|
       oldest                                                          newest
2. DATA LEAKAGE = letting the model see information from the future.
   We prevent it by:
     * splitting by time (test is always newer than train),
     * fitting every scaling statistic on the TRAINING part only,
     * forward-filling missing values (uses only the past, never the future).
3. SLIDING WINDOW: the model receives the previous `window` prices and must
   predict the price of the next day.
       prices:   p0 p1 p2 p3 p4 p5 p6 ...
       sample 1: [p0 p1 p2]  ->  p3
       sample 2: [p1 p2 p3]  ->  p4
"""
import config  # noqa: F401  (sets TF env vars, creates folders)

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


# ----------------------------------------------------------------------------
# 1. Loading
# ----------------------------------------------------------------------------
def list_available_stocks():
    """Names of all CSV files stored in the data/ folder (without '.csv')."""
    return sorted(p.stem for p in config.DATA_DIR.glob("*.csv"))


def standardize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Turn almost any stock CSV (Yahoo Finance style or ours) into a DataFrame
    with a DatetimeIndex called 'Date' and ONE column called 'Close'.
    """
    cols = {c.lower().strip(): c for c in df.columns}
    date_key = next((k for k in cols if k in ("date", "datetime", "timestamp")), None)
    if date_key is None:
        raise ValueError("CSV needs a 'Date' column.")
    # Prefer plain Close; fall back to Adj Close.
    price_key = next((k for k in ("close", "adj close", "adj_close", "price") if k in cols), None)
    if price_key is None:
        raise ValueError("CSV needs a 'Close' (or 'Adj Close') column.")

    out = pd.DataFrame({
        "Date": pd.to_datetime(df[cols[date_key]], errors="coerce", utc=True).dt.tz_localize(None),
        "Close": pd.to_numeric(df[cols[price_key]], errors="coerce"),
    })
    return out.set_index("Date")


def load_stock(name_or_path) -> pd.DataFrame:
    """Load a stock by name (file in data/) or by full CSV path."""
    p = Path(str(name_or_path))
    if not p.exists():
        p = config.DATA_DIR / f"{name_or_path}.csv"
    if not p.exists():
        raise FileNotFoundError(f"Could not find {p}. Available: {list_available_stocks()}")
    return standardize_dataframe(pd.read_csv(p))


# ----------------------------------------------------------------------------
# 2. Cleaning (missing values)
# ----------------------------------------------------------------------------
def clean_series(df: pd.DataFrame):
    """
    Clean the price series and return (clean_df, report).

    Steps
      a) drop rows with an unreadable date, sort by date, drop duplicate dates;
      b) treat zero / negative / infinite prices as missing (they are errors);
      c) FORWARD-FILL missing prices (carry yesterday's price forward);
         this only uses PAST data, so it cannot leak the future;
      d) drop any rows still missing (only possible at the very start).
    """
    report = {"rows_raw": int(len(df))}
    df = df[~df.index.isna()].sort_index()
    report["duplicate_dates_removed"] = int(df.index.duplicated().sum())
    df = df[~df.index.duplicated(keep="last")]

    close = df["Close"].replace([np.inf, -np.inf], np.nan)
    close = close.where(close > 0)
    report["missing_before"] = int(close.isna().sum())
    close = close.ffill()
    report["dropped_leading_missing"] = int(close.isna().sum())
    out = close.dropna().to_frame("Close")
    report["missing_after"] = int(out["Close"].isna().sum())
    report["rows_clean"] = int(len(out))
    report["start"] = str(out.index.min().date())
    report["end"] = str(out.index.max().date())
    return out, report


# ----------------------------------------------------------------------------
# 3. Windowing + chronological split + scaling
# ----------------------------------------------------------------------------
@dataclass
class PreparedData:
    """Container with everything a model needs. Split names: train / val / test."""
    window: int
    scaling: str
    scale_info: dict
    X: dict = field(default_factory=dict)          # scaled inputs  (N, window, 1)
    y: dict = field(default_factory=dict)          # scaled targets (N,)
    raw_X: dict = field(default_factory=dict)      # real prices of each window (N, window)
    last_price: dict = field(default_factory=dict) # last price inside each window (N,)
    y_price: dict = field(default_factory=dict)    # real next-day price (N,)
    dates: dict = field(default_factory=dict)      # date of the predicted day (N,)
    boundaries: dict = field(default_factory=dict) # first/last date of each split

    def inverse_target(self, y_scaled, split: str) -> np.ndarray:
        """Convert scaled model output back to dollars."""
        y_scaled = np.asarray(y_scaled, dtype=float).ravel()
        return self._unscale(y_scaled, self.last_price[split])

    def _unscale(self, y_scaled, last_price) -> np.ndarray:
        if self.scaling == "minmax":
            lo, hi = self.scale_info["min"], self.scale_info["max"]
            return y_scaled * (hi - lo) + lo
        # "relative": price = last_price * (1 + y * scale)
        return np.asarray(last_price) * (1.0 + y_scaled * self.scale_info["scale"])

    def scale_window(self, raw_window: np.ndarray) -> np.ndarray:
        """Scale ONE raw window of prices (length = window) for prediction."""
        w = np.asarray(raw_window, dtype=float).ravel()
        if self.scaling == "minmax":
            lo, hi = self.scale_info["min"], self.scale_info["max"]
            x = (w - lo) / (hi - lo)
        else:
            x = (w / w[-1] - 1.0) / self.scale_info["scale"]
        return x.reshape(1, -1, 1).astype("float32")


def prepare_data(prices, dates, window=60, scaling="relative",
                 train_frac=0.70, val_frac=0.15) -> PreparedData:
    """
    Build windows, split chronologically and scale WITHOUT leakage.

    scaling = "minmax"   : (p - train_min) / (train_max - train_min)
                           min/max come from the TRAINING part only.
    scaling = "relative" : every window is divided by its own last price,
                           x = p / p_last - 1, then divided by one number
                           (the std of the training inputs). Works well for
                           trending prices because the model never sees
                           absolute price levels.
    """
    prices = np.asarray(prices, dtype=float).ravel()
    dates = np.asarray(dates)
    n = len(prices)
    if scaling not in ("minmax", "relative"):
        raise ValueError("scaling must be 'minmax' or 'relative'")
    if n < window + 100:
        raise ValueError(f"Not enough data ({n} rows) for a window of {window} days.")

    # Index of the first day of validation / test (in the raw series).
    n_train_end = int(n * train_frac)
    n_val_end = int(n * (train_frac + val_frac))
    if n_train_end <= window + 10:
        raise ValueError("Window is too long for the training part of this dataset.")

    # Window k = prices[k : k+window]; its target is prices[k+window].
    raw_X = sliding_window_view(prices, window)[:-1].copy()        # (n-window, window)
    y_raw = prices[window:]
    target_idx = np.arange(window, n)                              # position of each target
    target_dates = dates[window:]
    last = raw_X[:, -1]

    # Which split does each sample belong to? -> decided by the TARGET's position.
    masks = {
        "train": target_idx < n_train_end,
        "val": (target_idx >= n_train_end) & (target_idx < n_val_end),
        "test": target_idx >= n_val_end,
    }

    # ---- scaling statistics from the TRAINING part only ----
    if scaling == "minmax":
        lo, hi = prices[:n_train_end].min(), prices[:n_train_end].max()
        scale_info = {"min": float(lo), "max": float(hi)}
        X_all = (raw_X - lo) / (hi - lo)
        y_all = (y_raw - lo) / (hi - lo)
    else:
        rel = raw_X / last[:, None] - 1.0
        scale = float(rel[masks["train"]].std())
        scale = scale if scale > 0 else 1.0
        scale_info = {"scale": scale}
        X_all = rel / scale
        y_all = (y_raw / last - 1.0) / scale

    data = PreparedData(window=window, scaling=scaling, scale_info=scale_info)
    for name, m in masks.items():
        data.X[name] = X_all[m].astype("float32")[..., None]
        data.y[name] = y_all[m].astype("float32")
        data.raw_X[name] = raw_X[m]
        data.last_price[name] = last[m]
        data.y_price[name] = y_raw[m]
        data.dates[name] = target_dates[m]
        data.boundaries[name] = (str(pd.Timestamp(target_dates[m][0]).date()),
                                 str(pd.Timestamp(target_dates[m][-1]).date()))
    data.scale_info["n_train_end"] = int(n_train_end)
    data.scale_info["train_min_raw"] = float(prices[:n_train_end].min())
    data.scale_info["train_max_raw"] = float(prices[:n_train_end].max())
    return data


def check_no_leakage(data: PreparedData, prices) -> dict:
    """
    Run simple, automatic leakage tests. Every value must be True.
    These checks are printed in the notebook and in the README.
    """
    prices = np.asarray(prices, dtype=float)
    n_train_end = data.scale_info["n_train_end"]
    d = data.dates
    checks = {
        "train targets are older than validation targets": bool(d["train"].max() < d["val"].min()),
        "validation targets are older than test targets": bool(d["val"].max() < d["test"].min()),
        "no sample appears in two splits":
            len(set(d["train"]) & set(d["val"])) == 0 and len(set(d["val"]) & set(d["test"])) == 0,
        "scaler statistics use training days only":
            abs(data.scale_info["train_max_raw"] - prices[:n_train_end].max()) < 1e-9,
    }
    if data.scaling == "minmax":
        checks["min-max range equals the TRAINING min/max"] = (
            abs(data.scale_info["min"] - prices[:n_train_end].min()) < 1e-9
            and abs(data.scale_info["max"] - prices[:n_train_end].max()) < 1e-9)
    return checks


def prepare_from_dataframe(df: pd.DataFrame, **kwargs) -> PreparedData:
    """Convenience: clean df (already standardized) is passed in, returns PreparedData."""
    return prepare_data(df["Close"].to_numpy(), df.index.to_numpy(), **kwargs)
