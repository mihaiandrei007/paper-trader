# STATUS: PENDING (Session 3)
# Central configuration — every agent reads from this, never hardcodes values.
# Change one number here and it propagates to all agents automatically.

from dataclasses import dataclass


@dataclass
class Settings:

    # ── Capital ───────────────────────────────────────────────────────────────
    initial_cash: float = 100_000.0       # starting EUR balance

    # ── Risk limits ───────────────────────────────────────────────────────────
    max_position_pct:  float = 0.05       # max 5% of portfolio in any one symbol
    max_exposure_pct:  float = 0.95       # max 95% of portfolio deployed at once
    max_drawdown:      float = 0.12       # halt new longs if drawdown exceeds 12%
    risk_per_trade:    float = 0.01       # risk 1% of portfolio per trade (fixed-fraction)
    long_only:         bool  = True       # set False to allow short selling

    # ── Broker simulation ─────────────────────────────────────────────────────
    slippage_model:    str   = "fixed_bps"   # "fixed_bps" | "volume_pct"
    slippage_bps:      float = 5.0           # 5 basis points fixed slippage
    slippage_pct:      float = 0.001         # 0.1% of order/volume ratio (volume_pct model)
    commission_model:  str   = "percentage"  # "flat" | "percentage"
    commission_flat:   float = 1.0           # EUR per trade (flat model)
    commission_pct:    float = 0.001         # 0.10% of trade value (percentage model)
    max_volume_participation: float = 0.10   # fill at most 10% of bar volume

    # ── Indicators ────────────────────────────────────────────────────────────
    rsi_period:   int = 14
    macd_fast:    int = 12
    macd_slow:    int = 26
    macd_signal:  int = 9
    sma_short:    int = 20
    sma_long:     int = 50
    atr_period:   int = 14
    vol_window:   int = 20

    # ── Strategy (SMA Crossover) ──────────────────────────────────────────────
    rsi_overbought: float = 70.0
    rsi_oversold:   float = 30.0
    max_gap_pct:    float = 0.02    # SMA gap at which confidence saturates at 1.0

    # ── Performance ───────────────────────────────────────────────────────────
    risk_free_rate: float = 0.03    # annual, used in Sharpe/Sortino


# Default instance — import this everywhere
SETTINGS = Settings()

# Hourly-bar settings — same numeric windows, but they now measure hours not days.
# RSI(14h) ≈ 2 trading days, SMA(20h) ≈ 3 days, SMA(50h) ≈ 7.5 days.
HOURLY_SETTINGS = Settings(
    rsi_period   = 14,
    macd_fast    = 12,
    macd_slow    = 26,
    macd_signal  = 9,
    sma_short    = 20,
    sma_long     = 50,
    atr_period   = 14,
    vol_window   = 20,
)
