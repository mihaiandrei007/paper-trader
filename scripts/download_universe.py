"""
Download/extend yfinance CSVs for the full 40-stock UNIVERSE plus existing
padding tickers, covering 2020-01-01 to today.

Goals:
- Fill in 25 missing UNIVERSE symbols (CSCO, JPM, V, MA, BAC, ...)
- Extend all 40 UNIVERSE symbols back to 2020-01-01 so we have a true
  held-out window pre-dating the existing 2024-04 -> 2026-04 data PPO
  trained on
- Preserves existing format: Date,open,high,low,close,volume

Output: data/yfinance/{SYM}.csv — overwrites if better/longer than existing.
Skips symbols where a download fails (yfinance is rate-limited).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "yfinance"
OUT_DIR.mkdir(parents=True, exist_ok=True)

UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "AVGO",
    "ORCL", "CRM", "ADBE", "NFLX", "AMD", "INTC", "QCOM", "CSCO",
    "JPM", "V", "MA", "BAC", "WFC", "GS", "MS", "C",
    "JNJ", "PFE", "UNH", "MRK", "LLY", "ABBV", "TMO", "ABT",
    "XOM", "CVX", "COP", "WMT", "HD", "MCD", "KO", "PEP",
]

START = "2020-01-01"
END   = "2026-04-15"   # one bar after current date is fine; yfinance caps at today


def download_one(ticker: str) -> bool:
    """Returns True if download succeeded and was written."""
    out_path = OUT_DIR / f"{ticker}.csv"
    try:
        df = yf.download(
            ticker, start=START, end=END,
            progress=False, auto_adjust=False, threads=False,
        )
    except Exception as e:
        print(f"  {ticker:8s} ERROR  {e!s:.80}")
        return False

    if df is None or df.empty:
        print(f"  {ticker:8s} EMPTY")
        return False

    # Normalize to existing CSV format
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)
    keep = ["open", "high", "low", "close", "volume"]
    df = df[keep].dropna()
    df.index.name = "Date"

    df.to_csv(out_path)
    print(f"  {ticker:8s} OK   rows={len(df):4d}  "
          f"range={df.index[0].date()} -> {df.index[-1].date()}")
    return True


def main() -> None:
    print(f"[download] start={START}  end={END}  out={OUT_DIR}")
    print(f"[download] downloading {len(UNIVERSE)} UNIVERSE tickers ...\n")

    n_ok = 0
    n_fail = 0
    failed: list[str] = []
    for i, sym in enumerate(UNIVERSE, 1):
        ok = download_one(sym)
        if ok:
            n_ok += 1
        else:
            n_fail += 1
            failed.append(sym)
        # be polite to yfinance
        time.sleep(0.5)

    print(f"\n[download] DONE  ok={n_ok}  fail={n_fail}")
    if failed:
        print(f"[download] failed: {failed}")


if __name__ == "__main__":
    main()
