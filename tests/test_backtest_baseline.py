"""Regression tests for H4 + H5 (audit 2026-06-15): a TRUE buy-and-hold baseline
and a SINGLE, self-consistent Sharpe definition shared with the canonical
MetricsAgent.

BUG (H4): the Buy-and-Hold "baseline" in scripts/backtest_compare.py emitted
signal=1 on the first bar and 0 forever, but those signals were still routed
through `risk_agent.apply_risk` — which sized ~risk_per_trade_pct, clipped every
name to max_position_pct=0.05 of equity, dropped low-ATR names, and applied stop
logic. So the "baseline" was structurally under-invested (~5%/name, capital
biased toward cash) and could even be stopped out — i.e. it was a risk-managed
strategy, NOT buy-and-hold. A fair benchmark must allocate ~100% equal-weight at
the start of the (test-region) window and HOLD a CONSTANT share count to the end.

BUG (H5): backtest_compare reported `sharpe = mean/std * sqrt(bars_per_year)`
with NO risk-free subtraction and numpy's POPULATION std (ddof=0), while the
canonical agents.performance.MetricsAgent._sharpe subtracts a daily risk-free
rate and uses the SAMPLE std (ddof=1). For an identical equity curve the
backtest figure was systematically higher — and the "winner" was RANKED on that
inflated, inconsistent metric. The fix routes both through ONE convention
(explicit rf, explicit ddof=1, explicit periods/year).

These tests are hermetic: a tiny synthetic in-memory backend is injected into the
backtest loop, so there is NO network, NO real CSVs, and NO heavy ML deps.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import scripts.backtest_compare as bc
from agents.performance import MetricsAgent
from agents.portfolio import PortfolioAgent


# ── A tiny synthetic backend (the MarketDataAgent backend protocol) ─────────────

class _TinyBackend:
    """Two symbols, a short clean OHLCV history. Implements the backend protocol
    MarketDataAgent expects: load(), get_timestamps(), and the four frame
    accessors used by MarketDataAgent.load().

    Prices drift up monotonically so a constant-share buy-and-hold has a strictly
    rising equity curve — convenient for asserting a non-degenerate Sharpe.
    """

    def __init__(self, n_bars: int = 40, symbols=("AAA", "BBB")) -> None:
        self._symbols = list(symbols)
        self._n = n_bars
        self._index = pd.bdate_range("2024-01-02", periods=n_bars)
        self._frames: dict[str, pd.DataFrame] = {}
        for k, sym in enumerate(self._symbols):
            base = 100.0 + 10.0 * k
            # gentle deterministic upward drift, distinct per symbol
            level = base * (1.0 + 0.01 * np.arange(self._n))
            self._frames[sym] = pd.DataFrame(
                {
                    "open":   level,
                    "high":   level * 1.005,
                    "low":    level * 0.995,
                    "close":  level,
                    "volume": np.full(self._n, 1e9),
                },
                index=self._index,
            )

    # -- backend protocol -----------------------------------------------------
    def load(self) -> None:
        return None

    def get_timestamps(self) -> pd.DatetimeIndex:
        return self._index

    @property
    def symbols(self) -> list[str]:
        return list(self._symbols)

    def _panel(self, field: str) -> pd.DataFrame:
        return pd.DataFrame(
            {sym: self._frames[sym][field] for sym in self._symbols},
            index=self._index,
        )


class _StubMDA:
    """Minimal stand-in for MarketDataAgent that replays _TinyBackend bar by bar
    with the exact (ts, prices_df, features_df) contract next_step() promises.

    prices_df : index=symbol, cols=[open,high,low,close,volume]
    features_df: index=symbol, cols=[close, atr, volatility, ...]
    """

    def __init__(self, backend: _TinyBackend) -> None:
        self._backend = backend
        self._cursor = 0
        self._ts = list(backend.get_timestamps())

    def load(self) -> None:
        self._backend.load()

    def has_next(self) -> bool:
        return self._cursor < len(self._ts)

    def next_step(self):
        ts = self._ts[self._cursor]
        syms = self._backend.symbols
        prices = pd.DataFrame(
            {f: self._backend._panel(f).loc[ts] for f in
             ("open", "high", "low", "close", "volume")},
            index=syms,
        )
        close = self._backend._panel("close").loc[ts]
        # Give every symbol a healthy ATR / volatility so the risk layer (in the
        # risk-gated control path) would happily size them — i.e. the baseline is
        # NOT under-invested merely because names got dropped for low ATR.
        features = pd.DataFrame(
            {
                "close":      close,
                "atr":        close * 0.02,
                "volatility": pd.Series(0.02, index=syms),
                "rsi":        pd.Series(50.0, index=syms),
            },
            index=syms,
        )
        self._cursor += 1
        return ts, prices, features


@pytest.fixture
def patch_backend(monkeypatch):
    """Make run_backtest_episode build a _StubMDA over _TinyBackend instead of the
    real _RealDataBackend / MarketDataAgent (which need CSVs + the full universe).
    """
    backend = _TinyBackend()

    def _fake_mda(_backend, _settings):
        return _StubMDA(backend)

    # backtest_compare constructs `_RealDataBackend(UNIVERSE, n_bars, seed, region=...)`
    # then wraps it in MarketDataAgent(backend, settings). We replace BOTH so the
    # universe / CSV requirements vanish.
    monkeypatch.setattr(bc, "MarketDataAgent", _fake_mda)
    monkeypatch.setattr(
        bc, "UNIVERSE", list(backend.symbols), raising=False
    )

    # Also neutralize the lazy _RealDataBackend import inside run_backtest_episode.
    import agents.teacher_agent as ta

    class _FakeRealBackend:
        def __init__(self, *a, **k):
            self._b = backend

        def load(self):
            return None

        def get_timestamps(self):
            return backend.get_timestamps()

        @property
        def symbols(self):
            return backend.symbols

    monkeypatch.setattr(ta, "_RealDataBackend", _FakeRealBackend, raising=False)
    monkeypatch.setattr(ta, "_HourlyRealDataBackend", _FakeRealBackend, raising=False)
    return backend


# ── (a) the B&H baseline holds a CONSTANT share count and bypasses the risk layer ─

def test_buy_and_hold_holds_constant_shares(patch_backend):
    """After the entry bar, the buy-and-hold baseline must hold the SAME number of
    shares for every symbol until the end of the window — no per-bar resizing."""
    policy = bc.BuyAndHoldPolicy()
    m = bc.run_backtest_episode(policy, n_bars=40, seed=1000)

    qty_history = m["bh_qty_history"]
    # We expect at least a handful of post-entry bars recorded.
    assert len(qty_history) >= 3, "no position history captured for buy-and-hold"

    # Find the first bar at which the book is actually invested (post one-bar
    # entry delay). From there on, share counts must be frozen.
    invested = [snap for snap in qty_history if snap]
    assert invested, "buy-and-hold never actually invested any capital"
    first = invested[0]
    for snap in invested:
        assert snap == first, (
            "share count changed across the window — the baseline is being "
            f"resized per bar, not held. first={first} later={snap}"
        )

    # And it must hold MULTIPLE names (equal-weight across the universe).
    assert len(first) == len(patch_backend.symbols), (
        "buy-and-hold did not hold the full equal-weight universe"
    )


def test_buy_and_hold_is_not_risk_gated(patch_backend, monkeypatch):
    """The risk layer must NEVER see the buy-and-hold orders. If apply_risk is
    called for the B&H path the baseline is risk-managed, not buy-and-hold."""
    from agents.risk import RiskManagementAgent

    calls = {"n": 0}
    orig = RiskManagementAgent.apply_risk

    def _spy(self, *a, **k):
        calls["n"] += 1
        return orig(self, *a, **k)

    monkeypatch.setattr(RiskManagementAgent, "apply_risk", _spy)

    bc.run_backtest_episode(bc.BuyAndHoldPolicy(), n_bars=40, seed=1000)
    assert calls["n"] == 0, (
        "risk_agent.apply_risk was invoked for buy-and-hold — the baseline is "
        "routed through the risk/sizing layer (5%/name cap, stops), so it is NOT "
        "a true buy-and-hold benchmark"
    )


def test_buy_and_hold_is_substantially_invested(patch_backend):
    """A true equal-weight B&H deploys ~100% of capital, not the ~5%/name the risk
    cap would leave it at. Assert the great majority of capital is in equities at
    the end (loose bound: > 80% invested)."""
    m = bc.run_backtest_episode(bc.BuyAndHoldPolicy(), n_bars=40, seed=1000)
    invested_frac = m["bh_invested_frac"]
    assert invested_frac > 0.80, (
        f"buy-and-hold only deployed {invested_frac:.0%} of capital — the risk "
        "cap is still throttling the baseline to ~5%/name"
    )


# ── (b) reported Sharpe equals MetricsAgent Sharpe for the same equity curve ─────

def _sharpe_from_metrics_agent(equity: np.ndarray, rf: float,
                               periods_per_year: float) -> float:
    """The canonical Sharpe: explicit rf, ddof=1, explicit annualization."""
    return MetricsAgent(risk_free_rate=rf)._sharpe(
        np.asarray(equity, dtype=float), periods_per_year=periods_per_year
    )


def test_reported_sharpe_equals_metrics_agent(patch_backend):
    """The Sharpe backtest_compare reports for a policy must EQUAL MetricsAgent's
    Sharpe computed on the very same equity curve with the same rf + ddof."""
    m = bc.run_backtest_episode(bc.BuyAndHoldPolicy(), n_bars=40, seed=1000)
    equity = np.asarray(m["equity_curve"], dtype=float)

    rf = bc.RISK_FREE_RATE
    ppy = bc.bars_per_year(use_hourly=False)
    expected = _sharpe_from_metrics_agent(equity, rf, ppy)

    assert m["sharpe"] == pytest.approx(expected, rel=1e-9, abs=1e-12), (
        "backtest_compare Sharpe disagrees with MetricsAgent on the same curve"
    )


def test_reported_sharpe_uses_rf_and_ddof1_not_population_std():
    """Guard against a regression to the old (no-rf, ddof=0) formula: on a curve
    with a non-trivial mean return, the canonical (rf, ddof=1) Sharpe must differ
    from the legacy population-std / no-rf figure."""
    rng = np.random.default_rng(0)
    rets = 0.001 + 0.01 * rng.standard_normal(250)
    equity = 100_000.0 * np.cumprod(1.0 + rets)

    rf = 0.03
    ppy = 252.0

    canonical = MetricsAgent(rf)._sharpe(equity, periods_per_year=ppy)

    # Derive returns from the equity curve exactly as _sharpe does (cumprod
    # reconstruction is not byte-identical to the source `rets`).
    curve_rets = np.diff(equity) / equity[:-1]

    # The OLD, buggy convention: no rf subtraction, population std (ddof=0).
    legacy = float(curve_rets.mean() / curve_rets.std(ddof=0) * math.sqrt(ppy))

    assert canonical != pytest.approx(legacy, rel=1e-6), (
        "canonical Sharpe collapsed back onto the legacy no-rf/ddof=0 formula"
    )
    # And the canonical one must match an explicit rf + ddof=1 hand-computation.
    rf_daily = (1.0 + rf) ** (1.0 / 252.0) - 1.0
    excess = curve_rets - rf_daily
    hand = float(excess.mean() / excess.std(ddof=1) * math.sqrt(ppy))
    assert canonical == pytest.approx(hand, rel=1e-9)


def test_metrics_agent_sharpe_default_annualization_unchanged():
    """compute_all / the default _sharpe must keep annualizing at √252 so the rest
    of the engine (PortfolioAgent.get_metrics, reports) is byte-for-byte stable."""
    rng = np.random.default_rng(1)
    rets = 0.0005 + 0.008 * rng.standard_normal(300)
    equity = 50_000.0 * np.cumprod(1.0 + rets)

    agent = MetricsAgent(0.03)
    default = agent._sharpe(equity)                       # no periods kwarg
    explicit = agent._sharpe(equity, periods_per_year=252.0)
    assert default == pytest.approx(explicit, rel=1e-12)


def test_metrics_report_sharpe_matches_internal(patch_backend):
    """End-to-end: build a portfolio from the B&H run, hand it to MetricsAgent's
    public compute_all, and confirm the reported backtest Sharpe matches when both
    use the same annualization (the daily 252 convention)."""
    m = bc.run_backtest_episode(bc.BuyAndHoldPolicy(), n_bars=40, seed=1000)
    equity = np.asarray(m["equity_curve"], dtype=float)

    port = PortfolioAgent(bc.INITIAL_CASH, risk_free_rate=bc.RISK_FREE_RATE)
    # Rebuild a portfolio whose equity curve is exactly the backtest's, so
    # compute_all() consumes the identical series.
    ts = pd.bdate_range("2024-01-02", periods=len(equity))
    port._equity_history = list(zip(ts.to_pydatetime(), equity.tolist()))

    report = MetricsAgent(bc.RISK_FREE_RATE).compute_all(port)
    daily_sharpe = MetricsAgent(bc.RISK_FREE_RATE)._sharpe(equity, periods_per_year=252.0)
    assert report.sharpe_ratio == pytest.approx(daily_sharpe, rel=1e-9)
