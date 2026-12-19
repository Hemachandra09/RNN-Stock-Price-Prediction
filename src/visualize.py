"""
visualize.py
============
Reads the saved experiment results (results/runs/*.json and
results/predictions/*.csv) and creates
   * all tables  -> results/tables/*.csv
   * all figures -> results/figures/*.png

Run AFTER run_experiments.py:
    python src/visualize.py
"""
import config  # noqa: F401

import json

import matplotlib
matplotlib.use("Agg")          # draw to files, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

import data_utils

sns.set_theme(style="whitegrid", context="notebook")
COLORS = {"MLP": "#7f7f7f", "RNN": "#d62728", "LSTM": "#1f77b4", "GRU": "#2ca02c",
          "Naive (last price)": "#000000", "Moving average": "#ff7f0e", "Actual": "#000000"}
STOCK = config.DEFAULT_STOCK
FIG = config.FIGURES_DIR
TAB = config.TABLES_DIR
DEFAULT_CFG = dict(scaling="relative", units=64, dropout=0.2, clipnorm=1.0, loss="mse")


# ----------------------------------------------------------------------------
# Helpers to read the stored runs
# ----------------------------------------------------------------------------
def load_runs():
    return [json.loads(p.read_text()) for p in sorted((config.RESULTS_DIR / "runs").glob("*.json"))]


RUNS = None


def find(stock, model, window=60, seed=42, **cfg):
    """Return the stored run that matches the settings (defaults = main config)."""
    want = {**DEFAULT_CFG, **cfg}
    for r in RUNS:
        if (r["stock"], r["model"], r["window"]) != (stock, model, window):
            continue
        if r.get("is_baseline"):
            return r
        if r["seed"] == seed and all(r[k] == v for k, v in want.items()):
            return r
    return None


def pred_path(stock, model, window=60, seed=42, **cfg):
    """Path of the saved test predictions for a run (same naming as run_experiments)."""
    from run_experiments import run_key
    full = {**config.DEFAULTS, "window": window, "seed": seed, **cfg}
    return config.PRED_DIR / f"{run_key(stock, model, full)}.csv"


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=140, bbox_inches="tight")
    plt.close()
    print("saved", name)


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
def table_main():
    rows = []
    for r in RUNS:
        if r["stock"] != STOCK or r["window"] != 60:
            continue
        if not r.get("is_baseline") and not all(r[k] == v for k, v in DEFAULT_CFG.items()):
            continue
        rows.append({"model": r["model"], "seed": r["seed"], **r["test"], "val_RMSE": r["val"]["RMSE"],
                     "epochs": r["epochs_run"], "seconds": r["seconds"], "params": r["params"],
                     "init_grad_norm_mean": r.get("init_grad_norm_mean", np.nan)})
    runs = pd.DataFrame(rows)
    runs.to_csv(TAB / "main_runs.csv", index=False)

    order = config.BASELINE_NAMES + config.MODEL_TYPES
    agg = {}
    for m in ["MAE", "MSE", "RMSE", "MAPE", "DirAcc"]:
        agg[m] = ["mean", "std"]
    s = runs.groupby("model").agg({**agg, "params": "first", "epochs": "mean", "seconds": "mean"})
    s.columns = ["_".join(c).strip("_") if c[1] in ("mean", "std") else c[0] for c in s.columns]
    s = s.reindex(order)
    s.to_csv(TAB / "main_summary.csv")
    return runs, s


def table_window():
    rows = []
    for w in [5, 10, 20, 40, 60, 120]:
        for m in config.BASELINE_NAMES[:1] + config.MODEL_TYPES:
            r = find(STOCK, m, window=w)
            if r:
                rows.append({"window": w, "model": m, **r["test"]})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "window_study.csv", index=False)
    return df


def table_ablation():
    rows = []
    settings = [("default (relative scaling, clip 1.0, dropout 0.2, 64 units)", {}),
                ("global min-max scaling", {"scaling": "minmax"}),
                ("no gradient clipping", {"clipnorm": None}),
                ("dropout 0.0", {"dropout": 0.0}), ("dropout 0.5", {"dropout": 0.5}),
                ("16 units", {"units": 16}), ("128 units", {"units": 128})]
    for label, cfg in settings:
        for m in config.MODEL_TYPES:
            if m == "MLP" and set(cfg) - {"scaling"} and cfg:
                continue
            r = find(STOCK, m, **cfg)
            if r:
                rows.append({"setting": label, "model": m, "RMSE": r["test"]["RMSE"],
                             "MAE": r["test"]["MAE"], "MAPE": r["test"]["MAPE"],
                             "epochs": r["epochs_run"],
                             "init_grad_norm_max": r.get("init_grad_norm_max", np.nan)})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "ablation.csv", index=False)
    return df


def table_stocks():
    rows = []
    for stock in ["AAPL", "AMZN", "GOOG", "JPM", "WMT", "XOM"]:
        nv = find(stock, "Naive (last price)")
        if not nv:
            continue
        for m in config.BASELINE_NAMES + config.MODEL_TYPES:
            r = find(stock, m)
            if r:
                rows.append({"stock": stock, "model": m, "RMSE": r["test"]["RMSE"], "MAPE": r["test"]["MAPE"],
                             "MAE": r["test"]["MAE"], "RMSE_vs_naive": r["test"]["RMSE"] / nv["test"]["RMSE"]})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "multi_stock.csv", index=False)
    return df


def load_pred(model, **kw):
    if model in config.BASELINE_NAMES:
        p = config.PRED_DIR / f"{STOCK}_{model.split()[0]}_w60.csv"
    else:
        p = pred_path(STOCK, model, **kw)
    return pd.read_csv(p, parse_dates=["Date"])


def table_significance():
    """Paired test: is a model's squared error really different from the naive model's?"""
    naive = load_pred("Naive (last price)")
    e_n = (naive.Actual - naive.Predicted) ** 2
    rows = []
    for m in config.BASELINE_NAMES[1:] + config.MODEL_TYPES:
        p = load_pred(m)
        e_m = (p.Actual - p.Predicted) ** 2
        d = e_n.values - e_m.values                # >0  means the model is better than naive
        t, pv = stats.ttest_1samp(d, 0.0)
        rows.append({"model": m, "mean_sq_err_naive": e_n.mean(), "mean_sq_err_model": e_m.mean(),
                     "mean_diff(naive-model)": d.mean(), "t_stat": t, "p_value": pv,
                     "significant_at_5%": bool(pv < 0.05)})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "significance_vs_naive.csv", index=False)
    return df


def table_gradients():
    rows = []
    for w in (60, 120):
        for m in config.MODEL_TYPES:
            r = find(STOCK, m, window=w)
            s = np.array(r["sensitivity"])
            old, new = s[:10].mean(), s[-10:].mean()
            rows.append({"window": w, "model": m, "mean_sens_oldest_10_days": old,
                         "mean_sens_newest_10_days": new, "old_over_new_ratio": old / new,
                         "init_grad_norm_mean": r["init_grad_norm_mean"],
                         "init_grad_norm_max": r["init_grad_norm_max"]})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "gradient_diagnostics.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def fig_history():
    df, _ = data_utils.clean_series(data_utils.load_stock(STOCK))
    d = data_utils.prepare_from_dataframe(df, window=60)
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for a, log in zip(ax, (False, True)):
        a.plot(df.index, df.Close, color="#1f3b73", lw=1)
        a.set_yscale("log" if log else "linear")
        a.set_ylabel("Adjusted close (USD)" + (" - log scale" if log else ""))
        for name, col in (("train", "#2ca02c"), ("val", "#ff7f0e"), ("test", "#d62728")):
            a.axvspan(pd.Timestamp(d.boundaries[name][0]), pd.Timestamp(d.boundaries[name][1]),
                      color=col, alpha=0.12, label=f"{name}: {d.boundaries[name][0]} to {d.boundaries[name][1]}")
    ax[0].legend(loc="upper left", fontsize=9)
    ax[0].set_title(f"{STOCK} historical adjusted closing price and chronological split")
    savefig("fig01_historical_price.png")


def fig_loss():
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=False)
    for ax, m in zip(axes.ravel(), config.MODEL_TYPES):
        h = find(STOCK, m)["history"]
        ax.plot(h["loss"], label="training loss", color=COLORS[m])
        ax.plot(h["val_loss"], label="validation loss", color="black", ls="--")
        best = int(np.argmin(h["val_loss"]))
        ax.axvline(best, color="grey", ls=":", lw=1)
        ax.set_title(f"{m}  (best epoch = {best + 1})")
        ax.set_xlabel("epoch"); ax.set_ylabel("MSE (scaled units)")
        ax.legend()
    fig.suptitle(f"Training vs validation loss - {STOCK}, 60-day window, seed 42", y=1.02)
    savefig("fig02_training_validation_loss.png")


def fig_actual_vs_pred():
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    for ax, m in zip(axes.ravel(), config.MODEL_TYPES):
        p = load_pred(m)
        ax.plot(p.Date, p.Actual, color="black", lw=1, label="Actual")
        ax.plot(p.Date, p.Predicted, color=COLORS[m], lw=1, label=f"{m} prediction")
        ax.set_title(f"{m}: RMSE = {find(STOCK, m)['test']['RMSE']:.3f} USD"); ax.legend()
    fig.suptitle(f"{STOCK} - actual vs predicted next-day price (test set)", y=1.02)
    fig.autofmt_xdate()
    savefig("fig03_actual_vs_predicted.png")

    # zoom on the last 80 trading days: all models in one graph
    fig, ax = plt.subplots(figsize=(13, 5))
    base = load_pred("LSTM").tail(80)
    ax.plot(base.Date, base.Actual, color="black", lw=2, label="Actual")
    for m in config.MODEL_TYPES:
        p = load_pred(m).tail(80)
        ax.plot(p.Date, p.Predicted, color=COLORS[m], lw=1.3, label=m)
    ax.set_title("Zoom: last 80 test days - all neural models"); ax.set_ylabel("USD"); ax.legend()
    fig.autofmt_xdate()
    savefig("fig03b_zoom_last_80_days.png")


def fig_comparison(summary):
    names = list(summary.index)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, m, log in zip(axes, ["RMSE", "MAE", "MAPE"], (True, True, True)):
        vals = summary[f"{m}_mean"].values
        err = summary[f"{m}_std"].fillna(0).values
        ax.bar(range(len(names)), vals, yerr=err, capsize=4, color=[COLORS[n] for n in names])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.replace(" (last price)", "\n(last price)") for n in names], rotation=30)
        ax.set_yscale("log")
        ax.set_title(f"{m}" + (" (%)" if m == "MAPE" else " (USD)") + " - log scale")
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle(f"{STOCK}: test-set errors (mean +/- std over 3 seeds for neural models)", y=1.03)
    savefig("fig04_model_comparison.png")


def fig_window(win):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, metric in zip(axes, ["RMSE", "MAPE"]):
        for m in config.MODEL_TYPES:
            s = win[win.model == m]
            ax.plot(s.window, s[metric], "o-", color=COLORS[m], label=m)
        s = win[win.model == "Naive (last price)"]
        ax.plot(s.window, s[metric], "k--", label="Naive baseline")
        ax.set_xlabel("input sequence length (previous days)"); ax.set_ylabel(metric)
        ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 40, 60, 120]); ax.set_xticklabels([5, 10, 20, 40, 60, 120])
        ax.legend()
    fig.suptitle(f"{STOCK}: test error vs input sequence length", y=1.02)
    savefig("fig05_error_vs_sequence_length.png")


def fig_gradients():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, w in zip(axes, (60, 120)):
        for m in config.MODEL_TYPES:
            s = np.array(find(STOCK, m, window=w)["sensitivity"])
            lag = np.arange(w, 0, -1)          # 1 = most recent day, w = oldest day
            ax.plot(lag, s / s.max(), color=COLORS[m], label=m)
        ax.set_yscale("log"); ax.set_xlabel("how many days ago (1 = yesterday)")
        ax.set_ylabel("|d output / d input| (normalised, log)")
        ax.set_title(f"window = {w} days"); ax.legend()
    fig.suptitle("Sensitivity of the prediction to each past day (long-term dependency retention)", y=1.02)
    savefig("fig06_gradient_sensitivity.png")


def fig_errors(best_model):
    """Error analysis: residuals, volatility regimes and the worst days."""
    df, _ = data_utils.clean_series(data_utils.load_stock(STOCK))
    logret = np.log(df.Close).diff()
    vol = logret.rolling(20).std().shift(1).rename("vol20")       # only PAST information
    frames = {}
    for m in ["Naive (last price)"] + config.MODEL_TYPES:
        p = load_pred(m).merge(vol, left_on="Date", right_index=True)
        p["err"] = p.Predicted - p.Actual
        p["pct_err"] = p.err / p.Actual * 100
        frames[m] = p
    best = frames[best_model]

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    axes[0].hist(best.pct_err, bins=60, color=COLORS[best_model], alpha=0.8)
    axes[0].axvline(0, color="k"); axes[0].set_xlabel("prediction error (% of actual price)")
    axes[0].set_title(f"{best_model}: error distribution")

    q = pd.qcut(best.vol20, 4, labels=["Q1 calm", "Q2", "Q3", "Q4 volatile"])
    rows = []
    for m, f in frames.items():
        qq = pd.qcut(f.vol20, 4, labels=["Q1 calm", "Q2", "Q3", "Q4 volatile"])
        for lab in qq.cat.categories:
            sub = f[qq == lab]
            rows.append({"model": m, "volatility_quartile": lab, "MAPE": sub.pct_err.abs().mean(),
                         "RMSE": float(np.sqrt((sub.err ** 2).mean()))})
    vt = pd.DataFrame(rows)
    vt.to_csv(TAB / "error_by_volatility.csv", index=False)
    sns.barplot(data=vt, x="volatility_quartile", y="MAPE", hue="model", ax=axes[1],
                palette=COLORS)
    axes[1].set_title("MAPE by recent-volatility regime (20-day std of returns)")
    axes[1].set_xlabel("")
    axes[1].set_ylim(0, vt.MAPE.max() * 1.45)
    axes[1].legend(loc="upper left", fontsize=7, ncol=2)

    worst = best.reindex(best.err.abs().sort_values(ascending=False).index).head(5)
    worst_tab = worst[["Date", "LastPrice", "Actual", "Predicted", "err", "pct_err"]].copy()
    worst_tab.to_csv(TAB / "worst_errors.csv", index=False)
    axes[2].scatter(best.Actual - best.LastPrice, best.Predicted - best.LastPrice, s=6, alpha=0.5,
                    color=COLORS[best_model])
    lim = np.abs(best.Actual - best.LastPrice).max()
    axes[2].plot([-lim, lim], [-lim, lim], "k--", lw=1)
    axes[2].set_xlabel("actual 1-day price change (USD)"); axes[2].set_ylabel("predicted 1-day price change (USD)")
    axes[2].set_title("Predicted vs actual daily change")
    savefig("fig07_error_analysis.png")

    # zoom on the single worst day
    d0 = worst.iloc[0].Date
    seg = best[(best.Date >= d0 - pd.Timedelta(days=45)) & (best.Date <= d0 + pd.Timedelta(days=45))]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(seg.Date, seg.Actual, "k-", label="Actual")
    ax.plot(seg.Date, seg.Predicted, color=COLORS[best_model], label=f"{best_model} prediction")
    ax.scatter([d0], [worst.iloc[0].Actual], color="red", zorder=5, label="largest error day")
    ax.set_title(f"Representative failure case: largest error day ({d0.date()}) - the model lags behind sudden moves")
    ax.legend(); fig.autofmt_xdate()
    savefig("fig07b_failure_case.png")
    return vt, worst_tab


def fig_stocks(ms):
    piv = ms[ms.model.isin(config.MODEL_TYPES)].pivot(index="stock", columns="model", values="RMSE_vs_naive")[config.MODEL_TYPES]
    plt.figure(figsize=(7, 4.5))
    sns.heatmap(piv, annot=True, fmt=".3f", cmap="RdYlGn_r", center=1.0, cbar_kws={"label": "RMSE / naive RMSE"})
    plt.title("RMSE relative to the naive baseline (1.0 = same, <1 = better)")
    savefig("fig08_multi_stock_heatmap.png")


def fig_ablation(ab):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    sc = ab[ab.setting.str.contains("default|min-max")]
    sns.barplot(data=sc, x="model", y="RMSE", hue="setting", ax=axes[0])
    axes[0].set_yscale("log"); axes[0].set_title("Scaling strategy (RMSE, log scale)")
    axes[0].legend(fontsize=8)
    rest = ab[~ab.setting.str.contains("min-max") & (ab.model != "MLP")]
    sns.barplot(data=rest, x="model", y="RMSE", hue="setting", ax=axes[1])
    lo, hi = rest.RMSE.min(), rest.RMSE.max()
    axes[1].set_ylim(lo - (hi - lo) * 0.5 - 0.005, hi + (hi - lo) * 0.3 + 0.005)
    axes[1].set_title("Regularisation / capacity / clipping (y-axis zoomed!)")
    axes[1].legend(fontsize=7)
    savefig("fig09_ablation.png")


def fig_minmax_failure():
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
    for ax, (label, kw) in zip(axes, [("relative per-window scaling", {}), ("global min-max scaling", {"scaling": "minmax"})]):
        p = pd.read_csv(pred_path(STOCK, "LSTM", **kw), parse_dates=["Date"])
        ax.plot(p.Date, p.Actual, "k", lw=1, label="Actual")
        ax.plot(p.Date, p.Predicted, color=COLORS["LSTM"], lw=1, label="LSTM")
        ax.set_title(f"LSTM with {label}"); ax.legend()
    fig.autofmt_xdate()
    savefig("fig10_minmax_failure.png")


if __name__ == "__main__":
    RUNS = load_runs()
    print(f"loaded {len(RUNS)} runs")
    runs, summary = table_main()
    win = table_window()
    ab = table_ablation()
    ms = table_stocks()
    sig = table_significance()
    grad = table_gradients()
    best_model = summary.loc[config.MODEL_TYPES, "RMSE_mean"].idxmin()

    fig_history(); fig_loss(); fig_actual_vs_pred(); fig_comparison(summary)
    fig_window(win); fig_gradients(); fig_errors(best_model); fig_stocks(ms)
    fig_ablation(ab); fig_minmax_failure()

    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\nMAIN SUMMARY\n", summary.round(3))
    print("\nSIGNIFICANCE\n", sig.round(4))
    print("\nGRADIENTS\n", grad.round(4))
    print("\nWINDOW\n", win.pivot(index="window", columns="model", values="RMSE").round(3))
    print("\nABLATION\n", ab.pivot(index="setting", columns="model", values="RMSE").round(3))
    print("\nSTOCKS\n", ms.pivot(index="stock", columns="model", values="RMSE").round(3))
    print("\nbest neural model:", best_model)
