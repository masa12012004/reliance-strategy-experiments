"""
fetch_reliance_ohlcv.py
-----------------------
Fetch daily (1D) OHLCV data for RELIANCE (NSE) and write it to CSV.

Primary source : yfinance (Yahoo Finance)  -> ticker "RELIANCE.NS"
Usage:
    python fetch_reliance_ohlcv.py                       # full history, daily
    python fetch_reliance_ohlcv.py --start 2015-01-01    # from a date
    python fetch_reliance_ohlcv.py --start 2020-01-01 --end 2024-12-31
    python fetch_reliance_ohlcv.py --out reliance_1d.csv

Requires:
    pip install yfinance pandas
"""

import argparse
import sys
import pandas as pd


def fetch_ohlcv(symbol: str, start: str | None, end: str | None) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError:
        sys.exit("yfinance is not installed. Run: pip install yfinance pandas")

    # auto_adjust=False keeps raw OHLC and adds an 'Adj Close' column separately.
    df = yf.download(
        symbol,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=False,
        progress=False,
    )

    if df is None or df.empty:
        sys.exit(f"No data returned for {symbol}. Check the ticker / date range / network.")

    # yfinance can return a MultiIndex column frame for a single ticker; flatten it.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()  # move the Date index into a column

    # Keep a clean, predictable column set and order.
    cols = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
    df = df[[c for c in cols if c in df.columns]]

    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def main() -> None:
    p = argparse.ArgumentParser(description="Fetch RELIANCE 1D OHLCV data to CSV.")
    p.add_argument("--symbol", default="RELIANCE.NS",
                   help="Yahoo ticker (default RELIANCE.NS for NSE; use RELIANCE.BO for BSE).")
    p.add_argument("--start", default=None, help="Start date YYYY-MM-DD (default: earliest available).")
    p.add_argument("--end", default=None, help="End date YYYY-MM-DD (default: today).")
    p.add_argument("--out", default="RELIANCE_1D.csv", help="Output CSV path.")
    args = p.parse_args()

    df = fetch_ohlcv(args.symbol, args.start, args.end)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} rows to {args.out} "
          f"({df['Date'].iloc[0]} -> {df['Date'].iloc[-1]})")


if __name__ == "__main__":
    main()
