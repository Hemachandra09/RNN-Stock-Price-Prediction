"""
run_experiments.py
==================
Runs ALL experiments of the project and stores every result on disk
(results/runs/*.json). Finished runs are skipped, so you can stop the script
at any time (Ctrl+C) and start it again - it continues where it stopped.

Stages
  main      4 models x 3 seeds on AAPL (window = 60)         -> main comparison
  window    4 models x 6 window lengths on AAPL               -> sequence-length analysis
  ablation  scaling / gradient clipping / dropout / units on AAPL
  stocks    4 models on 5 more stocks (also creates app models)
  all       everything above (about 1 hour on a normal laptop CPU)

Usage (from the project folder):
    python src/run_experiments.py --stage all
    python src/run_experiments.py --stage main
Optional:  --budget 240   stop starting new runs after 240 seconds (used for
           running in short slices; just re-run the same command to continue)
"""
import config  # noqa: F401

import argparse
import hashlib
import json
import time

import numpy as np

import data_utils
import models
import train

RUNS_DIR = config.RESULTS_DIR / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

MAIN_STOCK = config.DEFAULT_STOCK
STOCKS = ["AAPL", "AMZN", "GOOG", "JPM", "WMT", "XOM"]
WINDOWS = [5, 10, 20, 40, 60, 120]
SEEDS = [42, 43, 44]


class BudgetExceeded(Exception):
    pass


_START = time.time()
_BUDGET = None
_DATA_CACHE = {}


def get_data(stock, window, scaling):
    """Load + clean + window one stock (cached so we do it only once)."""
    key = (stock, window, scaling)
    if key not in _DATA_CACHE:
        df, _ = data_utils.clean_series(data_utils.load_stock(stock))
        d = data_utils.prepare_from_dataframe(
            df, window=window, scaling=scaling,
            train_frac=config.DEFAULTS["train_frac"], val_frac=config.DEFAULTS["val_frac"])
        _DATA_CACHE[key] = (d, df)
    return _DATA_CACHE[key]


def run_key(stock, model_type, cfg):
    """Unique, stable name for one configuration (same config -> same file)."""
    items = {k: cfg[k] for k in ("window", "scaling", "units", "dropout", "clipnorm", "loss", "lr", "seed")}
    txt = json.dumps(items, sort_keys=True)
    short = hashlib.md5(txt.encode()).hexdigest()[:8]
    return f"{stock}_{model_type}_w{cfg['window']}_s{cfg['seed']}_{short}"


def model_path(stock, model_type, window):
    return config.MODELS_DIR / f"{stock}_{model_type}_w{window}.keras"


def save_predictions(key, d, y_pred):
    import pandas as pd
    pd.DataFrame({"Date": d.dates["test"], "Actual": d.y_price["test"],
                  "LastPrice": d.last_price["test"], "Predicted": y_pred}
                 ).to_csv(config.PRED_DIR / f"{key}.csv", index=False)


def run_baselines(stock, window):
    """Baselines need no training; evaluate them on the test set."""
    d, _ = get_data(stock, window, "relative")
    for name in config.BASELINE_NAMES:
        key = f"{stock}_{name.split()[0]}_w{window}_baseline"
        path = RUNS_DIR / f"{key}.json"
        if path.exists():
            continue
        pred = train.baseline_prices(name, d, "test")
        rec = {"stock": stock, "model": name, "window": window, "seed": 0, "scaling": "none",
               "units": 0, "dropout": 0.0, "clipnorm": None, "loss": "-", "lr": 0.0,
               "test": train.evaluate_prices(d, pred, "test"),
               "val": train.evaluate_prices(d, train.baseline_prices(name, d, "val"), "val"),
               "epochs_run": 0, "best_epoch": 0, "seconds": 0.0, "params": 0, "is_baseline": True}
        path.write_text(json.dumps(rec))
        if window == config.DEFAULTS["window"]:
            save_predictions(f"{stock}_{name.split()[0]}_w{window}", d, pred)


def run_one(stock, model_type, save_model=False, save_pred=False, **overrides):
    """Train + evaluate one configuration unless a saved result already exists."""
    cfg = {**config.DEFAULTS, **overrides}
    key = run_key(stock, model_type, cfg)
    path = RUNS_DIR / f"{key}.json"
    mpath = model_path(stock, model_type, cfg["window"])
    pred_path = config.PRED_DIR / f"{key}.csv"
    need_extra = (save_model and not mpath.exists()) or (save_pred and not pred_path.exists())
    if path.exists() and not need_extra:
        return json.loads(path.read_text())

    if _BUDGET is not None and time.time() - _START > _BUDGET:
        raise BudgetExceeded()

    d, _ = get_data(stock, cfg["window"], cfg["scaling"])
    model, hist, seconds = train.train_model(model_type, d, cfg)
    y_test = train.predict_prices(model, d, "test")
    y_val = train.predict_prices(model, d, "val")
    val_loss = hist["val_loss"]
    rec = {
        "stock": stock, "model": model_type, "window": cfg["window"], "seed": cfg["seed"],
        "scaling": cfg["scaling"], "units": cfg["units"], "dropout": cfg["dropout"],
        "clipnorm": cfg["clipnorm"], "loss": cfg["loss"], "lr": cfg["lr"],
        "test": train.evaluate_prices(d, y_test, "test"),
        "val": train.evaluate_prices(d, y_val, "val"),
        "epochs_run": len(val_loss), "best_epoch": int(np.argmin(val_loss)) + 1,
        "seconds": round(seconds, 1), "params": int(model.count_params()),
        "init_grad_norm_mean": hist.pop("init_grad_norm_mean"),
        "init_grad_norm_max": hist.pop("init_grad_norm_max"),
        "sensitivity": [float(v) for v in train.gradient_sensitivity(model, d.X["test"][:500])],
        "history": hist, "is_baseline": False,
    }
    path.write_text(json.dumps(rec))
    if save_model:
        model.save(mpath)
    if save_pred:
        save_predictions(key, d, y_test)
    t = rec["test"]
    print(f"  done {key}: RMSE={t['RMSE']:.3f} MAPE={t['MAPE']:.2f}% "
          f"({rec['epochs_run']} epochs, {seconds:.0f}s)", flush=True)
    return rec


# ----------------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------------
def stage_main():
    print("== Stage: main comparison ==", flush=True)
    run_baselines(MAIN_STOCK, 60)
    for seed in SEEDS:
        for mt in config.MODEL_TYPES:
            run_one(MAIN_STOCK, mt, seed=seed, save_model=(seed == 42), save_pred=(seed == 42))


def stage_window():
    print("== Stage: sequence-length (window) study ==", flush=True)
    for w in WINDOWS:
        run_baselines(MAIN_STOCK, w)
        for mt in config.MODEL_TYPES:
            run_one(MAIN_STOCK, mt, window=w, seed=42)


def stage_ablation():
    print("== Stage: ablation study ==", flush=True)
    for mt in config.MODEL_TYPES:                      # global min-max scaling
        run_one(MAIN_STOCK, mt, scaling="minmax", save_pred=True)
    for mt in config.RECURRENT_TYPES:
        run_one(MAIN_STOCK, mt, clipnorm=None)         # no gradient clipping
        run_one(MAIN_STOCK, mt, dropout=0.0)           # no dropout
        run_one(MAIN_STOCK, mt, dropout=0.5)           # heavy dropout
        run_one(MAIN_STOCK, mt, units=16)              # small network
        run_one(MAIN_STOCK, mt, units=128)             # large network


def stage_stocks():
    print("== Stage: other stocks (+ models for the Streamlit app) ==", flush=True)
    for stock in STOCKS:
        run_baselines(stock, 60)
        for mt in config.MODEL_TYPES:
            run_one(stock, mt, seed=42, save_model=True, save_pred=True)


STAGES = {"main": stage_main, "window": stage_window,
          "ablation": stage_ablation, "stocks": stage_stocks}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=list(STAGES) + ["all"])
    ap.add_argument("--budget", type=float, default=None,
                    help="seconds after which no new run is started")
    args = ap.parse_args()
    _BUDGET = args.budget
    try:
        for name in (STAGES if args.stage == "all" else [args.stage]):
            STAGES[name]()
        print("ALL REQUESTED RUNS FINISHED.")
    except BudgetExceeded:
        print("TIME BUDGET REACHED - run the same command again to continue.")
