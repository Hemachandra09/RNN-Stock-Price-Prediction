"""
config.py
=========
Central place for all paths and default hyper-parameters.

IMPORTANT: this file is imported first by every other module. It silences
TensorFlow's very noisy start-up messages (must be done BEFORE importing TF).
"""
import os

# Hide TensorFlow INFO / WARNING logs and the oneDNN banner (cleaner console).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from pathlib import Path

# ----------------------------------------------------------------------------
# Paths. We build them from this file's location, so the project works no matter
# where it is stored (e.g. C:\Users\you\Desktop\stock_rnn_project) and no matter
# which folder you launch Python from.
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
HISTORY_DIR = RESULTS_DIR / "histories"
PRED_DIR = RESULTS_DIR / "predictions"

for _d in (DATA_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR, TABLES_DIR, HISTORY_DIR, PRED_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Default experiment settings (every one of them is documented in the README).
# ----------------------------------------------------------------------------
MODEL_TYPES = ["MLP", "RNN", "LSTM", "GRU"]       # neural models
RECURRENT_TYPES = ["RNN", "LSTM", "GRU"]
BASELINE_NAMES = ["Naive (last price)", "Moving average"]

DEFAULTS = dict(
    window=60,          # number of previous trading days used as input
    train_frac=0.70,    # first 70 % of the timeline  -> training
    val_frac=0.15,      # next 15 %                   -> validation
                        # last 15 %                   -> test (never used for tuning)
    scaling="relative", # "relative" (per-window) or "minmax" (global, train-only fit)
    units=64,           # hidden units of the recurrent layer
    dropout=0.2,        # dropout rate after the recurrent layer
    lr=1e-3,            # initial Adam learning rate
    clipnorm=1.0,       # gradient clipping threshold (Keras clips the L2 norm of each gradient tensor)
    batch_size=128,
    epochs=50,          # upper limit; early stopping usually stops sooner
    patience=8,         # early-stopping patience (epochs)
    lr_patience=3,      # ReduceLROnPlateau patience (epochs)
    lr_factor=0.5,      # ReduceLROnPlateau multiplies the LR by this factor
    min_delta=1e-5,     # improvements smaller than this do not count as progress
    loss="mse",
    seed=42,
)

DEFAULT_STOCK = "AAPL"
