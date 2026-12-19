# Stock Price Prediction Using Recurrent Neural Networks (RNN, LSTM and GRU)

A beginner-friendly minor project on **time-series forecasting**. It predicts the next trading day's closing price from the previous *N* days and compares four neural models (a non-recurrent MLP, a vanilla RNN, an LSTM and a GRU) with two simple baselines. Everything is written in Python with TensorFlow/Keras, and a Streamlit app lets you try it interactively.

> **All numbers in this README were produced by running the code in this repository** (CPU, Python 3.12, TensorFlow 2.22, Keras 3.16). Nothing was typed in by hand: the tables below are generated from the files in `results/tables/`. Your own re-run may differ slightly in the last decimals.
>
> **Educational project, not financial advice.**

---

## 1. Project overview and objectives

**Problem.** Given the previous *N* daily closing prices of a stock, predict tomorrow's closing price (one-step-ahead regression).

**Objectives**
1. Use a genuine sequential dataset and justify why it is sequential.
2. Prepare the data without leakage: missing-value handling, scaling, sliding windows, chronological train/validation/test split.
3. Implement and compare: two simple baselines, a non-recurrent MLP, a vanilla RNN, an LSTM and a GRU.
4. Document the training strategy (loss, optimiser, learning-rate schedule, dropout, gradient clipping).
5. Evaluate with MAE, MSE, RMSE and MAPE (plus directional accuracy), with several random seeds and a significance test.
6. Analyse behaviour for different sequence lengths, long-term dependencies, vanishing/exploding gradients and typical failure cases.
7. Provide a Streamlit web app.

## 2. Dataset

| Item | Value |
|---|---|
| Content | Daily **adjusted closing prices** (adjusted for splits and dividends) |
| Stocks | AAPL (main), AMZN, GOOG, JPM, WMT, XOM |
| Period | 1989-12-29 to 2018-04-11 (AAPL: 7,126 trading days; GOOG starts 2004, AMZN 1997) |
| Feature | `Close` only (univariate series) |
| Source | `stock_prices.csv` from the test resources of the open-source [PyPortfolioOpt](https://github.com/robertmartin8/PyPortfolioOpt) repository (MIT licence), re-created by `src/download_data.py` |

I could not download from Yahoo Finance in my environment, so this file was used. I did not independently verify the prices against a second source. Because the data end in April 2018, the app's "next day" forecast refers to the day after 2018-04-11, not to today. To use newer data, run `python src/download_data.py --source yahoo --tickers MSFT` (needs internet and `yfinance`; I have **not** tested that option) or upload your own CSV in the app.

**Why is this data sequential?** A price series is ordered in time and each value depends on the previous ones. On AAPL the lag-1 autocorrelation of the price is 0.9999. That statement hides an important fact, which the notebook also shows: the lag-1 autocorrelation of daily *returns* is only -0.015. Prices look highly predictable from their past because they change slowly, but the *changes* themselves are almost unpredictable. This explains the main result of the project (Section 7).

## 3. Methodology

### 3.1 Preprocessing (`src/data_utils.py`)

| Step | What is done |
|---|---|
| Missing values | Rows with unreadable dates dropped, dates sorted, duplicates removed, zero/negative/infinite prices set to missing, then **forward-filled** (only uses past data). The bundled data had no missing values, so the cleaning report shows 0 problems; I did not test the cleaning code on deliberately corrupted data. |
| Sliding window | Previous *N* prices (default 60) → next day's price. Window `k` = prices `k … k+N-1`, target = price `k+N`. |
| Chronological split | By the position of the **target day**: first 70 % train, next 15 % validation, last 15 % test. For AAPL: train 1990-03-27 → 2009-10-12 (4,928 samples), validation 2009-10-13 → 2014-01-10 (1,069), test 2014-01-13 → 2018-04-11 (1,069). Windows for validation/test may contain earlier days as *input* (they are known at forecast time); no future value is ever used as input. |
| Scaling (default, `relative`) | Each window is divided by its own last price: `x = p / p_last − 1`, then divided by one constant (the standard deviation of the **training** windows). The target uses the same transformation and is converted back to dollars for evaluation. |
| Scaling (alternative, `minmax`) | `(p − min) / (max − min)` with min/max of the **training period only**. Compared in the ablation study. |
| Padding / truncation | Not needed: all windows have the same length. Windows that would run past the start of the series are simply not created. |
| Leakage checks | `check_no_leakage()` verifies that target dates are strictly ordered train < val < test, that no sample is in two splits and that the scaling statistics equal the training-period values. They run in the notebook and in `src/test_pipeline.py`. |

**Why two scaling methods?** AAPL's price grows from about $0.1 to about $180. With global min-max scaling, the test period contains prices far **above the largest training price** (the training maximum is $19.33, the test prices go up to about $182), so the network receives inputs outside the range it was trained on. The relative scaling removes the absolute price level. Section 7.4 shows how large the difference is.

### 3.2 Models (`src/models.py`)

All neural models receive the same input `(window, 1)` and output one number (linear output layer).

| Model | Architecture | Notes |
|---|---|---|
| Naive (baseline) | tomorrow = today | no learning |
| Moving average (baseline) | tomorrow = mean of the last 60 days | no learning |
| **MLP** (non-recurrent) | Flatten → Dense(64, ReLU) → Dropout(0.2) → Dense(32, ReLU) → Dense(1) | sees the window as a flat vector, no notion of order |
| **Vanilla RNN** | SimpleRNN(64, tanh) → Dropout(0.2) → Dense(32, ReLU) → Dense(1) | `h_t = tanh(W·x_t + U·h_{t-1} + b)` |
| **LSTM** | LSTM(64) → Dropout(0.2) → Dense(32, ReLU) → Dense(1) | cell state + input, forget and output gates |
| **GRU** | GRU(64) → Dropout(0.2) → Dense(32, ReLU) → Dense(1) | update and reset gates, fewer parameters than LSTM |

### 3.3 Training strategy (`src/train.py`)

| Item | Setting |
|---|---|
| Loss | Mean squared error on the scaled target (Huber is available in `build_model`, not used in the reported runs) |
| Optimiser | Adam, initial learning rate 1e-3 |
| Learning-rate schedule | `ReduceLROnPlateau`: multiply LR by 0.5 after 3 epochs without validation improvement (minimum 1e-6) |
| Gradient clipping | `clipnorm = 1.0` (Keras clips the L2 norm of each gradient tensor); compared with "no clipping" in the ablation |
| Regularisation | Dropout 0.2 after the main layer; early stopping on validation loss (patience 8, improvements smaller than 1e-5 do not count), best weights restored |
| Batch size / epochs | 128 / at most 50 |
| Seeds | 42, 43, 44 for the main comparison (`keras.utils.set_random_seed`) |
| Shuffling | Training windows are shuffled inside the training set (safe: the split is already done) |

### 3.4 Evaluation

All metrics are computed on real prices (USD) on the test set, never on scaled values:
**MAE**, **MSE**, **RMSE**, **MAPE** (%), and **directional accuracy** (% of days where the sign of the predicted change versus the last price matches the real sign; 50 % is a coin flip; it is undefined for the naive model, which never predicts a change). The metric functions are checked against scikit-learn in `src/test_pipeline.py`.

To judge whether a model is *really* better than the naive baseline I run a **paired t-test on the daily squared errors** (seed 42 models). This is a simple Diebold–Mariano-style comparison; it assumes the daily error differences are roughly independent.

## 4. Project structure

```
stock_rnn_project/
├── README.md
├── requirements.txt
├── data/                      6 CSV files (Date, Close)
├── notebooks/
│   └── stock_price_prediction.ipynb   step-by-step walkthrough (already executed)
├── models/                    24 trained Keras models  (6 stocks x MLP/RNN/LSTM/GRU, window 60)
├── src/
│   ├── config.py              paths + default hyper-parameters
│   ├── data_utils.py          loading, cleaning, scaling, windows, split, leakage checks
│   ├── metrics.py             MAE, MSE, RMSE, MAPE, directional accuracy
│   ├── models.py              baselines + MLP / RNN / LSTM / GRU
│   ├── train.py               training, prediction, gradient diagnostics (+ quick demo)
│   ├── run_experiments.py     all experiments (main, window, ablation, stocks), resumable
│   ├── visualize.py           builds all tables and figures from the saved runs
│   ├── predict.py             helper functions used by the app
│   ├── download_data.py       creates the CSV files in data/
│   └── test_pipeline.py       quick automatic self-test
├── app/
│   └── streamlit_app.py       the web app
└── results/
    ├── figures/               12 PNG figures
    ├── tables/                CSV tables used in this README
    ├── runs/                  one JSON per training run (metrics, history, diagnostics)
    ├── predictions/           test-set predictions (CSV)

```

## 5. Installation (Windows, VS Code)

1. Install **Python 3.10, 3.11 or 3.12** (64-bit) from python.org; tick "Add Python to PATH". TensorFlow does not support every newest Python version, so avoid very new releases.
2. Install **VS Code** with the *Python* and *Jupyter* extensions.
3. Open the project folder in VS Code (*File → Open Folder → stock_rnn_project*), open a terminal (*Terminal → New Terminal*) and run:

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell refuses to run `activate`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use *Command Prompt* instead. In VS Code press `Ctrl+Shift+P` → **Python: Select Interpreter** → choose the interpreter inside `venv`.

Tested versions (Linux sandbox): Python 3.12, TensorFlow 2.22, Keras 3.16, NumPy 2.5, pandas 3.0, scikit-learn 1.9, Streamlit 1.68. **I could not test on Windows itself.**

## 6. How to run

All commands are run from the project folder (the one containing `README.md`).

| Step | Command | Time |
|---|---|---|
| 1. Self-test | `python src/test_pipeline.py` | ~30 s |
| 2. Quick demo (trains the 4 models on one stock) | `python src/train.py --stock AAPL --epochs 20` | 1-3 min |
| 3. Web app | `streamlit run app/streamlit_app.py` (if the command is not found: `python -m streamlit run app/streamlit_app.py`) | opens http://localhost:8501 |
| 4. Notebook | open `notebooks/stock_price_prediction.ipynb` in VS Code, choose the `venv` kernel, **Run All** | ~2 min |
| 5. Re-create figures and tables | `python src/visualize.py` | ~30 s |
| 6. Re-run ALL experiments | see below | about 25 min of pure training on my 1-core sandbox (plus overhead); allow 20-60 min on a laptop |

The repository already contains the results of my run. `run_experiments.py` **skips runs that already exist**, so to re-run everything from scratch first delete the old results:

```powershell
Remove-Item -Recurse -Force results\runs, results\predictions
Remove-Item models\*.keras
New-Item -ItemType Directory results\runs, results\predictions
python src/run_experiments.py --stage all
python src/visualize.py
```

You can stop with `Ctrl+C` at any time and start the same command again; finished runs are not repeated. Stages: `main`, `window`, `ablation`, `stocks`.

**Using the app.** Select a bundled stock (or upload a CSV with `Date` and `Close`/`Adj Close` columns and at least window + 100 rows), enter the number of previous days (5–120), pick a model, choose how many days to forecast and press *Run prediction*. With a bundled stock and a 60-day window a pre-trained model is loaded instantly; any other setting trains a new model (10–60 s on my machine). The app shows the predicted next-day price, the test-set metrics compared with the naive baseline, actual-vs-predicted plots and a model-comparison tab.

## 7. Results and discussion

Main experiment: **AAPL, 60-day window, test period 2014-01-13 → 2018-04-11.** Neural models: mean ± standard deviation over 3 seeds. Lower is better (except directional accuracy).

| Model | MAE | MSE | RMSE | MAPE (%) | Dir. acc. (%) | Params | Avg epochs |
|---|---|---|---|---|---|---|---|
| Naive (last price) | 1.173 | 2.787 | 1.669 | 1.022 | n/a | 0 | 0.000 |
| Moving average | 6.021 | 54.055 | 7.352 | 5.296 | 50.6 | 0 | 0.000 |
| MLP | 1.196 ± 0.007 | 2.859 ± 0.051 | 1.691 ± 0.015 | 1.041 ± 0.006 | 52.1 | 6017 | 37.000 |
| RNN | 1.185 ± 0.006 | 2.820 ± 0.026 | 1.679 ± 0.008 | 1.032 ± 0.004 | 53.0 | 6337 | 17.000 |
| LSTM | 1.172 ± 0.002 | 2.775 ± 0.003 | 1.666 ± 0.001 | 1.021 ± 0.002 | 52.3 | 19009 | 17.300 |
| GRU | 1.175 ± 0.002 | 2.785 ± 0.007 | 1.669 ± 0.002 | 1.023 ± 0.002 | 52.4 | 14977 | 16.300 |

![Model comparison](results/figures/fig04_model_comparison.png)

### 7.1 Main finding: nobody beats "tomorrow = today"

Paired t-test of each model's squared error against the naive baseline (seed 42):

| Model | Mean sq. error | Naive mean sq. error | t-statistic | p-value | Significant (5 %) |
|---|---|---|---|---|---|
| Moving average | 54.055 | 2.787 | -25.880 | 0.000 | yes |
| MLP | 2.817 | 2.787 | -1.040 | 0.299 | no |
| RNN | 2.801 | 2.787 | -0.650 | 0.518 | no |
| LSTM | 2.778 | 2.787 | 0.500 | 0.614 | no |
| GRU | 2.783 | 2.787 | 0.300 | 0.765 | no |

* The **moving average is clearly worse** than the naive model (it lags the trend).
* **LSTM and GRU reach the same accuracy as the naive baseline.** Their mean squared error is a few thousandths lower, but none of the neural models differs significantly from the naive model (all p > 0.29).
* The **vanilla RNN and the MLP are slightly worse** than the naive model in all three seeds, but this difference is also not significant in the test above.
* Both recurrent gated models are also the most **stable across seeds** (RMSE standard deviation 0.001–0.002, against 0.008 for the RNN and 0.015 for the MLP).
* Directional accuracy of the neural models is 52–53 %. This is slightly above a coin flip, but I did not test whether it is statistically meaningful.

**Interpretation.** One-day price changes are close to unpredictable noise (lag-1 autocorrelation of returns ≈ −0.015), so the best a model can do is predict "almost no change". The scatter plot in `fig07_error_analysis.png` shows exactly that: predicted daily changes are tightly concentrated around zero while the actual changes range from about −8 to +8 dollars. The beautiful overlap in the actual-vs-predicted graph is therefore **not evidence of forecasting skill**: a line that repeats yesterday's price overlaps just as well.

![Actual vs predicted](results/figures/fig03_actual_vs_predicted.png)
![Training and validation loss](results/figures/fig02_training_validation_loss.png)

Training curves (seed 42): the validation loss flattens within a few epochs for every model, so early stopping ends training after 16–37 epochs on average (see "Avg epochs" above).

### 7.2 Sequence length

Test RMSE (USD) for input windows of 5 to 120 days (AAPL, seed 42, one run per cell):

| window | Naive (last price) | MLP | RNN | LSTM | GRU |
|---|---|---|---|---|---|
| 5.000 | 1.669 | 1.674 | 1.692 | 1.669 | 1.668 |
| 10.000 | 1.669 | 1.690 | 1.668 | 1.671 | 1.671 |
| 20.000 | 1.669 | 1.686 | 1.678 | 1.667 | 1.667 |
| 40.000 | 1.669 | 1.682 | 1.683 | 1.665 | 1.667 |
| 60.000 | 1.669 | 1.678 | 1.674 | 1.667 | 1.668 |
| 120.000 | 1.669 | 1.708 | 1.676 | 1.666 | 1.672 |

Test MAPE (%):

| window | Naive (last price) | MLP | RNN | LSTM | GRU |
|---|---|---|---|---|---|
| 5.000 | 1.022 | 1.032 | 1.042 | 1.022 | 1.022 |
| 10.000 | 1.022 | 1.050 | 1.025 | 1.026 | 1.025 |
| 20.000 | 1.022 | 1.039 | 1.032 | 1.023 | 1.020 |
| 40.000 | 1.022 | 1.043 | 1.036 | 1.021 | 1.022 |
| 60.000 | 1.022 | 1.034 | 1.027 | 1.022 | 1.022 |
| 120.000 | 1.022 | 1.060 | 1.027 | 1.021 | 1.026 |

![Error vs sequence length](results/figures/fig05_error_vs_sequence_length.png)

* LSTM and GRU stay within a very narrow band (RMSE 1.665–1.672) for every window length; **longer windows do not help**.
* The MLP is the worst at the longest window (1.708 at 120 days), which fits the idea that a dense network with many more input weights has more room to over-fit; the vanilla RNN is worst at the shortest window (1.692 at 5 days). These are single-seed observations, and given the seed-to-seed spread seen above (RNN 1.674–1.688, MLP 1.678–1.707 at 60 days) **I would not call any of the small differences between windows reliable**.
* The absence of a clear benefit of long windows is consistent with the lack of long-range structure in daily returns.

### 7.3 Long-term dependencies, vanishing and exploding gradients

I measured the *sensitivity* `|∂ prediction / ∂ price(t−k)|` of every trained model to each past day (averaged over 500 test windows), and the size of the loss gradient of the *untrained* networks.

| Window | Model | Sensitivity oldest 10 days | Sensitivity newest 10 days | Old / new | Untrained grad. norm (mean / max) |
|---|---|---|---|---|---|
| 60 | MLP | 1.31e-02 | 1.31e-02 | 9.97e-01 | 8.78 / 30.87 |
| 60 | RNN | 7.35e-03 | 2.02e-02 | 3.65e-01 | 2.82 / 4.42 |
| 60 | LSTM | 4.77e-07 | 3.78e-03 | 1.26e-04 | 0.07 / 0.12 |
| 60 | GRU | 2.39e-14 | 7.11e-04 | 3.36e-11 | 0.07 / 0.12 |
| 120 | MLP | 1.12e-02 | 1.19e-02 | 9.42e-01 | 14.14 / 60.59 |
| 120 | RNN | 1.83e-03 | 1.79e-02 | 1.03e-01 | 2.51 / 3.93 |
| 120 | LSTM | 1.82e-12 | 4.67e-03 | 3.91e-10 | 0.05 / 0.09 |
| 120 | GRU | 2.08e-24 | 7.46e-03 | 2.80e-22 | 0.05 / 0.09 |

![Gradient sensitivity](results/figures/fig06_gradient_sensitivity.png)

What the data show:

* The **MLP** is equally sensitive to all days (old/new ≈ 1).
* The **vanilla RNN** keeps a noticeable sensitivity to old days at 60 days (old/new ≈ 0.36), but it drops to ≈ 0.10 at 120 days. That is the pattern expected when gradients shrink as they travel back through many time steps.
* **LSTM and GRU become almost insensitive to old days** (the oldest-day sensitivity is many orders of magnitude below the recent-day sensitivity, and it keeps falling with distance).

Caution when interpreting this: the textbook expectation is that gated cells *retain* long-term information better than a vanilla RNN, and my measurement shows the opposite. My explanation is that on this dataset old prices carry almost no information, so the gates **learned** to forget them; low sensitivity here is therefore not proof of a vanishing-gradient *failure*. This is a hypothesis, I did not run a controlled test of it. To separate "cannot remember" from "learned not to remember" one would need a task with a known long-range dependency (for example a synthetic memory task), which this project does not include.

**Exploding gradients.** At initialisation the loss gradient has mean norm ≈ 8.8 (maximum ≈ 31) for the MLP, ≈ 2.8 (maximum ≈ 4.4) for the vanilla RNN, and only ≈ 0.07 for LSTM/GRU (60-day window). The vanilla RNN and MLP gradients are 1–2 orders of magnitude larger. Nevertheless, removing gradient clipping did not change the test RMSE in any model (Section 7.4): with Adam, which normalises the update size, and with scaled inputs, training was stable without clipping on this data. I therefore cannot show a case in which clipping was necessary here; it is kept as a cheap safety measure.

### 7.4 Ablation study

Test RMSE (USD), AAPL, 60-day window, seed 42, one run per cell (the MLP only takes part in the scaling comparison):

| Setting (AAPL, seed 42, test RMSE in USD) | MLP | RNN | LSTM | GRU |
|---|---|---|---|---|
| default | 1.678 | 1.674 | 1.667 | 1.668 |
| global min-max scaling | 23.013 | 48.370 | 32.763 | 27.174 |
| no gradient clipping | n/a | 1.672 | 1.667 | 1.668 |
| dropout 0.0 | n/a | 1.730 | 1.669 | 1.666 |
| dropout 0.5 | n/a | 1.671 | 1.668 | 1.666 |
| 16 units | n/a | 1.676 | 1.667 | 1.667 |
| 128 units | n/a | 1.669 | 1.669 | 1.668 |

![Ablation](results/figures/fig09_ablation.png)

* **Scaling matters far more than anything else.** With global min-max scaling every model fails (RMSE 23–48 USD instead of about 1.67): the test prices exceed the training range and the networks cannot extrapolate. All models become much worse, even the MLP.
* **Gradient clipping, dropout and hidden size** change the RMSE by at most a few thousandths for LSTM and GRU. The only larger difference is the vanilla RNN **without dropout (1.730)**, and this is a single run, so it could be seed noise.

![Min-max failure case](results/figures/fig10_minmax_failure.png)

### 7.5 Error analysis

**Failure cases.** The five largest single-day errors of the best neural model (LSTM, seed 42):

| Date | Last price | Actual | Predicted | Error (%) |
|---|---|---|---|---|
| 2018-03-26 | 164.940 | 172.770 | 165.130 | -4.420 |
| 2018-02-02 | 167.100 | 159.850 | 167.090 | 4.530 |
| 2017-02-01 | 118.940 | 126.200 | 119.070 | -5.650 |
| 2017-08-02 | 148.320 | 155.330 | 148.430 | -4.440 |
| 2015-08-21 | 107.550 | 100.980 | 107.600 | 6.560 |

In every case the real price moved by roughly 4-6 % in one day while the model predicted roughly the previous price. The models cannot anticipate sudden moves (they react only after the fact, as the zoomed plot `fig07b_failure_case.png` shows).

**Volatility regimes.** MAPE (%) by quartile of the previous 20 days' volatility:

| volatility_quartile | Naive (last price) | MLP | RNN | LSTM | GRU |
|---|---|---|---|---|---|
| Q1 calm | 0.879 | 0.905 | 0.893 | 0.890 | 0.887 |
| Q2 | 0.902 | 0.926 | 0.904 | 0.900 | 0.900 |
| Q3 | 1.085 | 1.082 | 1.084 | 1.085 | 1.086 |
| Q4 volatile | 1.221 | 1.225 | 1.227 | 1.214 | 1.216 |

All models, including the naive one, make larger percentage errors in volatile periods (about 0.88 % in the calmest quartile to about 1.22 % in the most volatile). The neural models do not handle volatile periods better than the naive baseline.

![Error analysis](results/figures/fig07_error_analysis.png)

### 7.6 Other stocks

The same configuration (60 days, seed 42, one run per cell) on five more stocks. Test RMSE (USD):

| stock | Naive (last price) | Moving average | MLP | RNN | LSTM | GRU |
|---|---|---|---|---|---|---|
| AAPL | 1.669 | 7.352 | 1.678 | 1.674 | 1.667 | 1.668 |
| AMZN | 14.226 | 75.227 | 14.463 | 14.193 | 14.195 | 14.183 |
| GOOG | 11.129 | 43.446 | 11.430 | 11.448 | 11.057 | 11.047 |
| JPM | 0.920 | 4.024 | 0.933 | 0.927 | 0.918 | 0.920 |
| WMT | 0.910 | 4.130 | 0.919 | 0.914 | 0.914 | 0.913 |
| XOM | 0.897 | 3.287 | 0.919 | 0.919 | 0.913 | 0.918 |

RMSE divided by the naive RMSE (1.0 = same as naive):

| stock | MLP | RNN | LSTM | GRU |
|---|---|---|---|---|
| AAPL | 1.005 | 1.002 | 0.998 | 0.999 |
| AMZN | 1.017 | 0.998 | 0.998 | 0.997 |
| GOOG | 1.027 | 1.029 | 0.993 | 0.993 |
| JPM | 1.014 | 1.008 | 0.998 | 1.001 |
| WMT | 1.010 | 1.005 | 1.005 | 1.004 |
| XOM | 1.025 | 1.024 | 1.018 | 1.023 |

![Multi-stock heatmap](results/figures/fig08_multi_stock_heatmap.png)

The ratios lie between about 0.99 and 1.03: on every stock the neural models are, at best, marginally different from the naive baseline. I did not run significance tests for these stocks. The ranking of the models is not the same everywhere (for example, on XOM the naive baseline has the lowest RMSE), which is another reason not to over-read the small differences on AAPL.

### 7.7 Summary of conclusions

1. On daily closing prices the **naive baseline is extremely strong**; LSTM and GRU match it but do not significantly beat it.
2. **Gated recurrent models (LSTM, GRU) are more stable** across seeds and window lengths than the vanilla RNN and the MLP, but this is an advantage in reliability, not in accuracy.
3. **Preprocessing decides success or failure**: global min-max scaling destroys all models on a trending series.
4. Longer input windows, more units, dropout, clipping or a different loss made little measurable difference.
5. The remaining errors are concentrated on days with sudden price jumps that no model here can predict.

## 8. Limitations (please read)

* **One feature only** (adjusted close). No volume, no technical indicators, no news.
* **Data end in April 2018.** The app's next-day forecast is for 2018-04-12.
* **Main analysis is on one stock** (AAPL); five other stocks were run once each.
* **Ablation and window study use one seed** per cell, so small differences are not reliable.
* **The test set was also used for the ablation and window analyses.** These were descriptive comparisons; no model or hyper-parameter was chosen from them. Training settings were chosen in advance (typical values), except that after a first trial run I increased the batch size from 64 to 128, lowered the maximum epochs from 60 to 50 and added `min_delta` to early stopping, because one model had trained for all 60 epochs on negligible validation improvements. I changed those settings for speed, but the test RMSEs of the first runs were visible in my console at that moment, so strictly the test set was not completely blind.
* **Recursive multi-day forecasts** accumulate error and are only illustrative.
* **No transaction costs, no trading simulation.** Low RMSE does not mean a profitable strategy.
* Results were produced on CPU in a Linux environment; Windows was not tested.

## 9. References

1. Elman, J. L. (1990). Finding structure in time. *Cognitive Science*, 14(2), 179–211. (simple recurrent network)
2. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
3. Cho, K., et al. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. *EMNLP*. (GRU)
4. Bengio, Y., Simard, P., & Frasconi, P. (1994). Learning long-term dependencies with gradient descent is difficult. *IEEE Transactions on Neural Networks*, 5(2), 157–166.
5. Pascanu, R., Mikolov, T., & Bengio, Y. (2013). On the difficulty of training recurrent neural networks. *ICML*. (exploding gradients, gradient clipping)
6. Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.
7. Srivastava, N., et al. (2014). Dropout: A simple way to prevent neural networks from overfitting. *JMLR*, 15, 1929–1958.
8. Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
9. Hyndman, R. J., & Athanasopoulos, G. *Forecasting: Principles and Practice* (naive benchmark methods).
10. Fama, E. F. (1970). Efficient capital markets: A review of theory and empirical work. *Journal of Finance*, 25(2), 383–417.
