"""
download_data.py
================
Creates the CSV files in the data/ folder.

SOURCE 1 (default, "github")  - the bundled dataset
    Real daily ADJUSTED closing prices of 20 US stocks (1989-12-29 .. 2018-04-11),
    taken from the open test data of the PyPortfolioOpt project on GitHub.
    This reproduces exactly the files that ship in data/.
        python src/download_data.py

SOURCE 2 ("yahoo") - any ticker, up to today (needs internet + `pip install yfinance`)
        python src/download_data.py --source yahoo --tickers MSFT TSLA INFY.NS
    NOTE: this option was NOT used to produce the reported results of this project.
"""
import config  # noqa: F401

import argparse

import pandas as pd

GITHUB_URL = ("https://raw.githubusercontent.com/robertmartin8/PyPortfolioOpt/"
              "master/tests/resources/stock_prices.csv")
DEFAULT_TICKERS = ["AAPL", "AMZN", "GOOG", "JPM", "WMT", "XOM"]


def from_github(tickers):
    table = pd.read_csv(GITHUB_URL, parse_dates=["date"])
    for t in tickers:
        s = table[["date", t]].dropna().rename(columns={"date": "Date", t: "Close"})
        s.to_csv(config.DATA_DIR / f"{t}.csv", index=False)
        print(f"saved data/{t}.csv  ({len(s)} rows, {s.Date.min().date()} -> {s.Date.max().date()})")


def from_yahoo(tickers, start):
    import yfinance as yf   # imported here so the project works without it
    for t in tickers:
        df = yf.download(t, start=start, auto_adjust=True, progress=False)
        if df.empty:
            print(f"no data for {t}")
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        out = df[["Close"]].reset_index().rename(columns={df.index.name or "Date": "Date"})
        out.to_csv(config.DATA_DIR / f"{t}.csv", index=False)
        print(f"saved data/{t}.csv  ({len(out)} rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["github", "yahoo"], default="github")
    ap.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    ap.add_argument("--start", default="2005-01-01", help="start date (yahoo only)")
    a = ap.parse_args()
    from_github(a.tickers) if a.source == "github" else from_yahoo(a.tickers, a.start)
