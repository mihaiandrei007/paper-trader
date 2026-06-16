# Tests for audit highs "H13" and "H14" (signal QUALITY, not the C3 time-axis
# plumbing covered by tests/test_signal_axis.py).
#
#   H13 — BollingerSqueezeStrategy confidence was DOUBLE-CLIPPED: the price-
#         independent |hist|/ATR ratio was clip(1.0)'d BEFORE a /5.0 rescale, then
#         clip(1.0)'d again, so it could never exceed 0.20 and for typical ratios
#         collapsed to ~0.002-0.020 — under the downstream min_confidence=0.10 risk
#         gate, so every BollingerSqueeze signal was silently discarded. The fix
#         scales the price-INDEPENDENT |hist|/ATR ratio ONCE into [0, 1] (a histogram
#         of ~0.5*ATR saturates conviction).
#
#   H14 — RSIDivergenceStrategy claimed "hidden divergence" but its conditions
#         fired a LONG whenever price was at its N-bar low and RSI was merely a
#         few points above its N-bar low — a falling-knife entry in a sustained
#         downtrend. The fix implements REGULAR divergence semantics:
#           bullish = price LOWER low than a prior swing low BUT RSI HIGHER low
#                     -> reversal-up -> long
#           bearish = price HIGHER high than a prior swing high BUT RSI LOWER
#                     high -> reversal-down -> short
#         and must NOT go long just because price prints a new N-bar low while
#         the whole RSI series is also weak/falling.
#
# As in tests/test_signal_axis.py, each strategy is fed a CONTROLLED MULTI-BAR
# sequence, one single-timestamp cross-section per generate() call (exactly how
# MarketDataAgent.next_step emits features). Written red-then-green.

from __future__ import annotations

import pandas as pd

from agents.signal_agent import (
    BollingerSqueezeStrategy,
    RSIDivergenceStrategy,
)


# ── helpers (mirror tests/test_signal_axis.py) ────────────────────────────────

def _bar(rows: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Single-bar features cross-section: index=symbol, cols=features."""
    return pd.DataFrame.from_dict(rows, orient="index")


def _run_sequence(strategy, bars: list[pd.DataFrame]) -> list[pd.DataFrame]:
    """Feed a time-ordered list of single-bar cross-sections, one call per bar."""
    ts0 = pd.Timestamp("2020-01-01")
    out = []
    for i, b in enumerate(bars):
        out.append(strategy.generate(ts0 + pd.Timedelta(days=i), b, None))
    return out


# The downstream risk gate (config/risk_config.yaml: min_confidence) discards any
# signal whose confidence is below this. H13's bug pushed BollingerSqueeze far
# under it; the fix must clear it comfortably.
MIN_CONFIDENCE_GATE = 0.10


# ── H13: BollingerSqueeze confidence must be sane, not silently zeroed ─────────

def test_h13_bollinger_squeeze_confidence_not_collapsed():
    """
    Strong-momentum squeeze setup. Under the buggy double-divide/double-clip the
    emitted confidence collapsed to ~0.002-0.02 (below the 0.10 risk gate), so
    the signal was silently discarded. The fix scales |hist|/atr_pct once into
    [0, 1], so a strong MACD histogram relative to volatility yields a usable
    confidence well above the gate (and <= 1.0).
    """
    bs = BollingerSqueezeStrategy()

    bars = []
    # 20 warm-up bars at moderate vol so the per-symbol 75th-pct baseline exists
    # and the final low-vol bar reads as a squeeze.
    for _ in range(20):
        bars.append(_bar({"SOLO": {
            "close": 100.0, "atr": 4.0, "volatility": 0.045,
            "macd": 0.0, "macd_signal": 0.0,
            "sma_short": 100.0, "sma_long": 100.0, "rsi": 50.0,
        }}))
    # Final bar: tight BB inside KC (squeeze) + a STRONG positive histogram.
    #   bb_half = 2 * 0.025 * 100 = 5.0 ; kc_half = 1.5 * 4 = 6.0 -> squeeze true.
    #   hist = 2.0 ; ATR = 4.0 ; |hist|/ATR = 0.5 -> /0.5 scale = 1.0 (saturated),
    #   well above the 0.10 gate (the bug collapsed it to ~0.01).
    bars.append(_bar({"SOLO": {
        "close": 100.0, "atr": 4.0, "volatility": 0.025,
        "macd": 2.0, "macd_signal": 0.0,
        "sma_short": 100.0, "sma_long": 100.0, "rsi": 50.0,
    }}))

    out = _run_sequence(bs, bars)
    last = out[-1].loc["SOLO"]

    assert last["signal"] == 1, "strong squeeze + positive hist should go long"
    conf = float(last["confidence"])
    assert conf > MIN_CONFIDENCE_GATE, (
        f"confidence {conf:.4f} must clear the min_confidence gate "
        f"({MIN_CONFIDENCE_GATE}); H13 collapsed it to ~0"
    )
    assert conf <= 1.0, "confidence must stay within [0, 1]"


def test_h13_bollinger_squeeze_modest_momentum_still_tradeable():
    """
    An equivalent squeeze with only MODEST momentum must still emit a confidence
    above the risk gate (not silently discarded). |hist|/ATR here is ~0.0625, which
    after the single /0.5 scale is ~0.125 — above the 0.10 gate, whereas the bug
    would have yielded ~0.0125 (discarded).
    """
    bs = BollingerSqueezeStrategy()

    bars = []
    for _ in range(20):
        bars.append(_bar({"SOLO": {
            "close": 100.0, "atr": 4.0, "volatility": 0.045,
            "macd": 0.0, "macd_signal": 0.0,
            "sma_short": 100.0, "sma_long": 100.0, "rsi": 50.0,
        }}))
    # hist = 0.25 ; ATR = 4.0 ; |hist|/ATR = 0.0625 -> /0.5 scale = 0.125.
    bars.append(_bar({"SOLO": {
        "close": 100.0, "atr": 4.0, "volatility": 0.025,
        "macd": 0.25, "macd_signal": 0.0,
        "sma_short": 100.0, "sma_long": 100.0, "rsi": 50.0,
    }}))

    out = _run_sequence(bs, bars)
    last = out[-1].loc["SOLO"]
    assert last["signal"] == 1
    assert float(last["confidence"]) > MIN_CONFIDENCE_GATE, (
        "even modest squeeze momentum must produce a tradeable confidence"
    )


# ── H14: RSIDivergence must implement REGULAR divergence, not falling knives ───

def test_h14_no_long_on_falling_knife_downtrend():
    """
    Sustained DOWNTREND: price makes a new N-bar low on every bar while RSI is
    also persistently weak AND falling (no higher low). This is a falling knife,
    NOT a divergence — the strategy must NOT go long.

    The H14 bug fired a long here because price was at its N-bar low and RSI sat
    a few points above its intra-window low. The fix requires a genuine RSI
    HIGHER low (RSI's prior swing low must be below current RSI by a clear gap
    AND price must be making a lower low than that prior swing), which a
    monotonic downtrend does not provide.
    """
    strat = RSIDivergenceStrategy(lookback=10, rsi_extreme=35.0, atr_mult=1.8,
                                  price_tol=0.012, rsi_gap=4.0)

    bars = []
    # Price grinds straight down; RSI grinds straight down with it (each bar a new
    # low for BOTH). No higher RSI low -> no bullish divergence.
    closes = [100, 99, 98, 97, 96, 95, 94, 93, 92, 91, 90, 89]
    rsis   = [45,  42, 39, 36, 33, 31, 29, 28, 27, 26, 25, 24]
    for c, r in zip(closes, rsis):
        bars.append(_bar({"AAA": {
            "close": float(c), "rsi": float(r), "atr": 0.3,
            "sma_short": c, "sma_long": c, "macd": 0.0, "macd_signal": 0.0,
        }}))

    out = _run_sequence(strat, bars)
    assert out[-1].loc["AAA", "signal"] != 1, (
        "falling-knife downtrend (price + RSI both at new lows) must NOT go long"
    )


def test_h14_regular_bullish_divergence_goes_long():
    """
    Genuine REGULAR bullish divergence: price prints a LOWER low than its prior
    swing low, but RSI prints a HIGHER low at that second low (momentum is
    improving while price still slips). Classic reversal-up -> long.

    Sequence: a first selloff bottoms (price ~94, RSI ~22), price bounces a
    little, then a SECOND leg makes a marginally lower price low (~93.5) but with
    RSI clearly higher (~33). Only per-symbol TIME history can see the two lows.
    """
    strat = RSIDivergenceStrategy(lookback=10, rsi_extreme=40.0, atr_mult=5.0,
                                  price_tol=0.012, rsi_gap=4.0)

    bars = []
    #          bar:  0    1    2    3    4    5    6    7    8    9    10
    closes = [100, 98,  96,  94,  95,  96,  95,  94,  93.5, 94, 94.5]
    #   first price low at bar 3 (94) coincides with RSI low (22);
    #   second price low at bar 8 (93.5) is LOWER, but RSI there is 33 -> HIGHER low.
    rsis   = [50,  40,  30,  22,  30,  38,  34,  30,  33,   40,  44]
    for c, r in zip(closes, rsis):
        bars.append(_bar({"AAA": {
            "close": float(c), "rsi": float(r), "atr": 0.3,
            "sma_short": c, "sma_long": c, "macd": 0.0, "macd_signal": 0.0,
        }}))

    out = _run_sequence(strat, bars)
    # Evaluate at the bar that completes the divergence (bar 8: the lower price
    # low with the higher RSI low).
    assert out[8].loc["AAA", "signal"] == 1, (
        "regular bullish divergence (price lower-low, RSI higher-low) -> long"
    )
    assert float(out[8].loc["AAA", "confidence"]) > 0.0


def test_h14_regular_bearish_divergence_goes_short():
    """
    Symmetric REGULAR bearish divergence: price prints a HIGHER high than its
    prior swing high, but RSI prints a LOWER high (momentum fading while price
    pushes up). Classic reversal-down -> short.
    """
    strat = RSIDivergenceStrategy(lookback=10, rsi_extreme=40.0, atr_mult=5.0,
                                  price_tol=0.012, rsi_gap=4.0)

    bars = []
    #          bar:  0    1    2    3    4    5    6    7    8     9    10
    closes = [100, 102, 104, 106, 105, 104, 105, 106, 106.5, 106, 105]
    #   first price high at bar 3 (106) with RSI high 78;
    #   second price high at bar 8 (106.5) is HIGHER but RSI 67 -> LOWER high.
    rsis   = [50,  60,  70,  78,  70,  62,  66,  70,  67,   60,  56]
    for c, r in zip(closes, rsis):
        bars.append(_bar({"AAA": {
            "close": float(c), "rsi": float(r), "atr": 0.3,
            "sma_short": c, "sma_long": c, "macd": 0.0, "macd_signal": 0.0,
        }}))

    out = _run_sequence(strat, bars)
    assert out[8].loc["AAA", "signal"] == -1, (
        "regular bearish divergence (price higher-high, RSI lower-high) -> short"
    )
    assert float(out[8].loc["AAA", "confidence"]) > 0.0


def test_h14_warmup_neutral():
    """No time history -> no divergence anchor -> flat (no fabricated signal)."""
    strat = RSIDivergenceStrategy(lookback=10)
    b = _bar({"AAA": {"close": 100.0, "rsi": 30.0, "atr": 0.3,
                      "sma_short": 100.0, "sma_long": 100.0,
                      "macd": 0.0, "macd_signal": 0.0}})
    out = strat.generate(pd.Timestamp("2020-01-01"), b, None)
    assert out.loc["AAA", "signal"] == 0, "insufficient history -> neutral"
