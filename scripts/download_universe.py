"""
Download / extend split- and dividend-ADJUSTED yfinance CSVs for the trading
UNIVERSE, covering 2020-01-01 to today.

═══════════════════════════════════════════════════════════════════════════════
SURVIVORSHIP BIAS — READ THIS (audit C6, 2026-06-15)
═══════════════════════════════════════════════════════════════════════════════
The UNIVERSE here is a fixed 2026 *snapshot* of large, still-liquid tickers
back-filled to 2020-01-01 with NO point-in-time index membership. Every backtest
that trades this fixed list over 2020-2026 is therefore SURVIVORSHIP-BIASED: it
only ever holds names that survived to 2026, so the delisted / acquired / bankrupt
losers of that period are silently excluded and returns are biased UPWARD.

Truly unbiased construction is NOT possible from this script alone — it would need
a HISTORICAL CONSTITUENTS dataset (e.g. S&P 500 membership as-of each rebalance
date) so that the tradeable set on bar T equals the actual index membership on
date T. This repo does not ship that dataset.

What this script DOES do to be honest about the limitation:
  • The universe is loaded from config/universe.txt (a documented, editable
    constant) via load_universe() — not buried as an inline literal — so the
    membership and its caveats live in one prominent place.
  • A handful of NON-SURVIVOR / laggard names (T, PARA, WBA, F, GE, ...) are
    included to REDUCE — NOT eliminate — the bias. Residual bias is still large.
  • Prices are downloaded ADJUSTED (auto_adjust=True), so a stock split no longer
    injects a phantom ~-75% return on the split day (the C6 defect).
Treat any backtest run on this universe as OPTIMISTIC.

═══════════════════════════════════════════════════════════════════════════════
DATA LAYOUT (audit H20, 2026-06-15)
═══════════════════════════════════════════════════════════════════════════════
This script writes ONLY into the TRAINING cache:

    data/yfinance/{SYM}.csv        ← daily training data  (written here)
    data/yfinance_1h/{SYM}.csv     ← hourly training data (other tooling)

It MUST NOT write into any holdout directory. The genuine out-of-sample partition
is the C4 TIME-BASED split applied inside agents.teacher_agent._RealDataBackend
(region="train" vs region="test", boundary ≈ 70/30 chronological) — NOT a separate
on-disk folder. The legacy data/holdout/ dir (it only ever held one irrelevant
BTC-USD CSV) is therefore SECONDARY and deliberately left untouched: a downloader
that wrote into it would re-create the H20 contamination it is meant to remove.

CSV format (unchanged): index column "Date", lowercase columns
open,high,low,close,volume — all already split/dividend-adjusted.

Output: data/yfinance/{SYM}.csv — overwrites if a fresh adjusted pull succeeds.
Skips symbols where a download fails or returns empty (yfinance is rate-limited).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

try:
    import yfinance as yf
except ImportError:   # keep import-time failures legible; main() needs it, helpers don't
    yf = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent.parent

# H20: this is the TRAINING cache and the ONLY directory this script writes to.
OUT_DIR = ROOT / "data" / "yfinance"

# Path to the editable universe constant. Inline fallback below is used if absent.
UNIVERSE_FILE = ROOT / "config" / "universe.txt"

START = "2020-01-01"
END   = "2026-04-15"   # yfinance caps at today; one bar past is fine

KEEP = ["open", "high", "low", "close", "volume"]


# ── Universe (loadable, NOT survivorship-unbiased — see module docstring) ──────

# Inline fallback used only if config/universe.txt is missing. Kept as a NAMED
# CONSTANT (not an inline literal at the call site) so the membership lives in one
# documented place. The trailing non-survivor names reduce — not remove — the bias.
_UNIVERSE_FALLBACK = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "AVGO",
    "ORCL", "CRM", "ADBE", "NFLX", "AMD", "INTC", "QCOM", "CSCO",
    "JPM", "V", "MA", "BAC", "WFC", "GS", "MS", "C",
    "JNJ", "PFE", "UNH", "MRK", "LLY", "ABBV", "TMO", "ABT",
    "XOM", "CVX", "COP", "WMT", "HD", "MCD", "KO", "PEP",
    # Non-survivor / laggard bias-reduction names:
    "T", "PARA", "WBA", "F", "GE",
]


def load_universe(path: Path | str | None = None) -> list[str]:
    """Return the trading universe, sourced from config/universe.txt when present.

    The file is one ticker per line; '#' starts a comment and blank lines are
    ignored. Order is preserved and duplicates removed (de-dup keeps first
    occurrence). Falls back to the inline _UNIVERSE_FALLBACK constant if the file
    is missing or empty.

    NOTE: this universe is survivorship-biased on purpose-of-convenience — see the
    module docstring. It is NOT a point-in-time index membership.
    """
    p = Path(path) if path is not None else UNIVERSE_FILE
    tickers: list[str] = []
    if p.exists():
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if line:
                tickers.append(line.upper())
    if not tickers:
        tickers = list(_UNIVERSE_FALLBACK)

    # De-duplicate, preserving first-seen order.
    seen: set[str] = set()
    deduped = [t for t in tickers if not (t in seen or seen.add(t))]
    return deduped


# Module-level UNIVERSE kept for backwards compatibility with importers.
UNIVERSE = load_universe()


# ── Pure transform (unit-testable, no network) ─────────────────────────────────

def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise a yfinance frame to the canonical lowercase OHLCV CSV format.

    Handles:
      • MultiIndex columns from yf.download (field, ticker) → flatten to field.
      • Mixed-case column names → lowercase.
      • A separate 'Adj Close' column (only present when auto_adjust=False): it is
        DROPPED. With auto_adjust=True the OHLC are already adjusted, so the engine
        consumes a single adjusted `close`; a stray adj-close column would be dead
        weight and risks downstream confusion (C6).
      • Keeps exactly [open, high, low, close, volume] and drops fully-NaN rows.

    Pure and side-effect-free so the adjusted-price / column-handling contract is
    testable with synthetic in-memory frames.
    """
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out = out.rename(columns=str.lower)

    # Drop any separate adjusted-close column variants (we adjust via auto_adjust).
    for adj in ("adj close", "adj_close", "adjclose"):
        if adj in out.columns:
            out = out.drop(columns=[adj])

    missing = [c for c in KEEP if c not in out.columns]
    if missing:
        raise KeyError(f"normalize_ohlcv: missing required columns {missing}; "
                       f"got {list(out.columns)}")

    out = out[KEEP].dropna(how="all")
    out.index.name = "Date"
    return out


# ── Download ───────────────────────────────────────────────────────────────────

def download_one(ticker: str) -> bool:
    """Download ADJUSTED daily data for one ticker into the training cache.

    Returns True if a non-empty frame was written. auto_adjust=True so split and
    dividend events are baked into the OHLC — no phantom split-day returns (C6).
    """
    if yf is None:
        print("  yfinance not installed — run `pip install yfinance`")
        return False

    out_path = OUT_DIR / f"{ticker}.csv"
    try:
        df = yf.download(
            ticker, start=START, end=END,
            progress=False, auto_adjust=True, threads=False,
        )
    except Exception as e:
        print(f"  {ticker:8s} ERROR  {e!s:.80}")
        return False

    if df is None or df.empty:
        print(f"  {ticker:8s} EMPTY")
        return False

    try:
        df = normalize_ohlcv(df)
    except KeyError as e:
        print(f"  {ticker:8s} SKIP   {e!s:.80}")
        return False

    df.to_csv(out_path)
    print(f"  {ticker:8s} OK   rows={len(df):4d}  "
          f"range={df.index[0].date()} -> {df.index[-1].date()}")
    return True


def main() -> None:
    universe = load_universe()
    print(f"[download] start={START}  end={END}  out={OUT_DIR}")
    print(f"[download] ADJUSTED (auto_adjust=True). Universe is SURVIVORSHIP-BIASED "
          f"— see module docstring.")
    print(f"[download] downloading {len(universe)} UNIVERSE tickers "
          f"into the TRAINING cache only (never holdout) ...\n")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    n_ok = 0
    n_fail = 0
    failed: list[str] = []
    for sym in universe:
        ok = download_one(sym)
        if ok:
            n_ok += 1
        else:
            n_fail += 1
            failed.append(sym)
        time.sleep(0.5)   # be polite to yfinance

    print(f"\n[download] DONE  ok={n_ok}  fail={n_fail}")
    if failed:
        print(f"[download] failed/empty (some non-survivors may be delisted): {failed}")


if __name__ == "__main__":
    main()
