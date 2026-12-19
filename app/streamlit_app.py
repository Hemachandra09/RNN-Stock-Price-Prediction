"""
Streamlit app - Stock Price Prediction with RNN / LSTM / GRU
Run from the project folder with:
    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

# Make the src/ folder importable no matter where Streamlit is started from.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import config  # noqa: E402  (also hides TensorFlow log noise)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import data_utils  # noqa: E402
import predict  # noqa: E402
import train  # noqa: E402

st.set_page_config(page_title="Stock Price Prediction - RNN/LSTM/GRU", page_icon="📈", layout="wide")

st.markdown("""
<style>
.hero {background: linear-gradient(90deg,#1f3b73,#2b6cb0); padding: 1.2rem 1.5rem; border-radius: 12px; color: white;}
.hero h1 {margin: 0; font-size: 1.8rem; color: white;}
.hero p {margin: .3rem 0 0 0; opacity: .9;}
</style>
<div class="hero"><h1>📈 Stock Price Prediction with RNN, LSTM &amp; GRU</h1>
<p>Predict the next trading day's price from the previous N days. Educational project - not financial advice.</p></div>
""", unsafe_allow_html=True)
st.write("")


# ------------------------------------------------------------------ data helpers
@st.cache_data(show_spinner=False)
def load_bundled(name):
    return data_utils.clean_series(data_utils.load_stock(name))


def load_uploaded(file):
    raw = data_utils.standardize_dataframe(pd.read_csv(file))
    return data_utils.clean_series(raw)


@st.cache_resource(show_spinner=False)
def cached_model(dataset_key, stock, model_type, window, epochs, _data):
    """The leading underscore tells Streamlit not to hash the big data object."""
    return predict.get_model(model_type, _data, stock=stock, epochs=epochs)


# ------------------------------------------------------------------ sidebar
st.sidebar.header("⚙️ Settings")
bundled = data_utils.list_available_stocks()
choice = st.sidebar.selectbox("1. Select the stock dataset", bundled + ["Upload my own CSV..."])
uploaded = None
if choice == "Upload my own CSV...":
    uploaded = st.sidebar.file_uploader("CSV with 'Date' and 'Close' columns", type="csv")
window = st.sidebar.number_input("2. Number of previous days (input window)", min_value=5, max_value=120,
                                 value=60, step=5)
model_label = st.sidebar.selectbox("3. Prediction model", list(predict.NAMES))
n_forecast = st.sidebar.slider("Days to forecast ahead", 1, 10, 1)
epochs = st.sidebar.slider("Max training epochs (only if a new model must be trained)", 5, 50, 30)
run = st.sidebar.button("🚀 Run prediction", type="primary")
st.sidebar.caption("Pre-trained models exist for the bundled stocks with a 60-day window. "
                   "Any other setting trains a new model on the fly (10-60 s).")

# ------------------------------------------------------------------ load data
try:
    if choice == "Upload my own CSV...":
        if uploaded is None:
            st.info("Upload a CSV file in the sidebar, or pick one of the bundled stocks.")
            st.stop()
        df, report = load_uploaded(uploaded)
        stock, dataset_key = None, f"upload-{uploaded.name}-{len(df)}"
    else:
        df, report = load_bundled(choice)
        stock, dataset_key = choice, choice
except Exception as e:  # show a friendly message instead of a traceback
    st.error(f"Could not read the dataset: {e}")
    st.stop()

try:
    data = data_utils.prepare_from_dataframe(df, window=int(window), scaling="relative")
except ValueError as e:
    st.error(str(e))
    st.stop()

tab_hist, tab_pred, tab_fc, tab_cmp, tab_about = st.tabs(
    ["📊 Historical prices", "🎯 Actual vs predicted", "🔮 Forecast", "🏆 Model comparison", "ℹ️ About"])

with tab_hist:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Trading days", f"{report['rows_clean']:,}")
    c2.metric("From", report["start"])
    c3.metric("To", report["end"])
    c4.metric("Last close", f"${df.Close.iloc[-1]:,.2f}")
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(df.index, df.Close, color="#1f3b73", lw=1)
    for name, col in (("train", "#2ca02c"), ("val", "#ff7f0e"), ("test", "#d62728")):
        ax.axvspan(pd.Timestamp(data.boundaries[name][0]), pd.Timestamp(data.boundaries[name][1]),
                   color=col, alpha=0.12, label=f"{name} ({data.boundaries[name][0]} → {data.boundaries[name][1]})")
    ax.set_ylabel("Price (USD)"); ax.legend(loc="upper left", fontsize=8)
    ax.set_title(f"{choice if stock else 'Uploaded data'}: price history and chronological split")
    st.pyplot(fig)
    with st.expander("Data cleaning report"):
        st.json(report)

if not run:
    for t in (tab_pred, tab_fc):
        with t:
            st.info("👈 Choose your settings and press **Run prediction**.")
else:
    model_type = predict.NAMES[model_label]
    with st.spinner("Preparing the model (a pre-trained model loads instantly; otherwise training takes 10-60 s)..."):
        model, source = cached_model(dataset_key, stock, model_type, int(window), int(epochs), data)

    y_test = train.predict_prices(model, data, "test")
    res = train.evaluate_prices(data, y_test, "test")
    naive = train.evaluate_prices(data, train.baseline_prices("Naive (last price)", data), "test")

    with tab_pred:
        st.caption(f"Model: **{model_label}** · {source}")
        k = st.columns(4)
        k[0].metric("MAE (USD)", f"{res['MAE']:.3f}")
        k[1].metric("RMSE (USD)", f"{res['RMSE']:.3f}", delta=f"{res['RMSE'] - naive['RMSE']:+.3f} vs naive",
                    delta_color="inverse")
        k[2].metric("MSE", f"{res['MSE']:.3f}")
        k[3].metric("MAPE", f"{res['MAPE']:.2f} %")
        n_show = st.slider("Number of test days to display", 30, len(y_test), min(250, len(y_test)))
        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.plot(data.dates["test"][-n_show:], data.y_price["test"][-n_show:], "k", lw=1.5, label="Actual")
        ax.plot(data.dates["test"][-n_show:], y_test[-n_show:], color="#d62728", lw=1.2, label=f"{model_label} prediction")
        ax.set_ylabel("Price (USD)"); ax.legend(); fig.autofmt_xdate()
        st.pyplot(fig)
        st.caption("Each point is a ONE-day-ahead prediction made from the previous days' real prices. "
                   "Because prices change slowly from day to day, the red line follows the black line closely even for "
                   "a model that simply repeats yesterday's price - compare with the naive baseline "
                   f"(RMSE {naive['RMSE']:.3f}) before drawing conclusions.")
        if res["RMSE"] >= naive["RMSE"]:
            st.warning("This model is NOT better than the naive 'tomorrow = today' baseline on the test set.")

    with tab_fc:
        fc = predict.forecast_next_days(model, data, df.Close.values, int(n_forecast))
        last_date = df.index[-1]
        fdates = pd.bdate_range(last_date + pd.Timedelta(days=1), periods=int(n_forecast))
        last_close = float(df.Close.iloc[-1])
        st.metric(f"Predicted price for {fdates[0].date()} (next trading day)", f"${fc[0]:,.2f}",
                  delta=f"{(fc[0] / last_close - 1) * 100:+.2f} % vs last close ${last_close:,.2f}")
        table = pd.DataFrame({"Date": [d.date() for d in fdates], "Predicted price (USD)": np.round(fc, 2),
                              "Change vs last close (%)": np.round((np.array(fc) / last_close - 1) * 100, 2)})
        st.dataframe(table, hide_index=True)
        fig, ax = plt.subplots(figsize=(11, 4))
        tail = df.Close.iloc[-60:]
        ax.plot(tail.index, tail.values, "k", label="Recent actual prices")
        ax.plot([last_date] + list(fdates), [last_close] + fc, "o--", color="#d62728", label="Forecast")
        ax.set_ylabel("Price (USD)"); ax.legend(); fig.autofmt_xdate()
        st.pyplot(fig)
        st.warning("Educational demo only. Forecasts beyond day 1 reuse earlier predictions as inputs, so errors "
                   "accumulate. Stock prices are very hard to predict; this is not financial advice.")

with tab_cmp:
    st.subheader("Results of the full experiment (AAPL, 60-day window, test set)")
    f = config.TABLES_DIR / "main_summary.csv"
    if f.exists():
        st.dataframe(pd.read_csv(f).round(3), hide_index=True)
    img = config.FIGURES_DIR / "fig04_model_comparison.png"
    if img.exists():
        st.image(str(img))
    img = config.FIGURES_DIR / "fig05_error_vs_sequence_length.png"
    if img.exists():
        st.image(str(img))
    if not f.exists():
        st.info("Run `python src/run_experiments.py` and `python src/visualize.py` to create these results.")

with tab_about:
    st.markdown("""
**How it works.** The app takes the previous *N* closing prices, scales them without looking at the future,
and feeds them to a neural network that outputs the next day's price.

* **Vanilla RNN** - simple recurrent loop; struggles to remember far-away days (vanishing gradients).
* **LSTM** - adds a memory cell and gates to keep or forget information.
* **GRU** - a lighter version of the LSTM with two gates.
* **MLP** - a non-recurrent dense network used as a comparison baseline.

The data are real daily adjusted closing prices (1989 - April 2018). See the README for the full method and results.
""")
