# STATUS: COMPLETE (Session 8 — revised)
#
# StrategyTunerAgent — internal AI precision analyst.
#
# Purpose:
#   After every run, analyze signal quality and suggest concrete parameter
#   changes to make the strategy more precise. This is an engineering tool,
#   not a customer report. Every suggestion names the exact variable to change
#   and explains WHY it would improve signal accuracy.
#
# Focuses on:
#   - Signal precision (win rate vs 50% random baseline)
#   - StockSelectorAgent weight calibration
#   - Indicator threshold tuning (RSI, MACD, SMA gap)
#   - Overtrading / undertrading diagnosis
#   - Replay buffer reward patterns
#
# Interface:
#   analyst = FinanceAnalystAgent()
#   report  = analyst.analyze(metrics_report, learning_agent=la, current_params={})
#   d       = report.to_dict()

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# ── Output dataclasses ────────────────────────────────────────────────────────

@dataclass
class Suggestion:
    """A single concrete parameter change recommendation."""
    param:     str      # exact variable / config key to change
    current:   object   # current value
    suggested: object   # recommended value
    reason:    str      # engineering justification — why this improves precision

    def to_dict(self) -> dict:
        return {
            "param":     self.param,
            "current":   self.current,
            "suggested": self.suggested,
            "reason":    self.reason,
        }


@dataclass
class AnalystReport:
    """Full tuning report broadcast as SSE 'analysis' event."""
    grade:            str              # precision grade: A+ -> F
    score:            float            # 0-100 composite precision score
    summary:          str              # engineering diagnosis in 1-2 sentences
    strengths:        list[str]        = field(default_factory=list)
    weaknesses:       list[str]        = field(default_factory=list)
    suggestions:      list[Suggestion] = field(default_factory=list)
    risk_assessment:  str              = ""   # signal stability / noise level
    learning_insight: str              = ""   # replay buffer reward analysis

    def to_dict(self) -> dict:
        return {
            "grade":            self.grade,
            "score":            round(self.score, 1),
            "summary":          self.summary,
            "strengths":        self.strengths,
            "weaknesses":       self.weaknesses,
            "suggestions":      [s.to_dict() for s in self.suggestions],
            "risk_assessment":  self.risk_assessment,
            "learning_insight": self.learning_insight,
        }


# ── Strategy Tuner ────────────────────────────────────────────────────────────

class FinanceAnalystAgent:
    """
    Analyses every simulation run and produces concrete parameter tuning advice
    to improve signal precision.

    Scoring (100 pts) measures how well-calibrated the strategy is:
      Signal precision   (35 pts) — win rate vs 50% random baseline
      Risk/reward ratio  (25 pts) — Sharpe as proxy for signal quality
      Drawdown control   (10 pts) — scenario-scaled: CRASH/BEAR tolerates wider swings
      Trade frequency    (10 pts) — not overtrading (noise) or undertrading (slow)
      Regime alpha       (20 pts) — annualised_return minus scenario benchmark drift
    """

    # Signal precision thresholds
    WR_EXCELLENT = 0.62   # signal is clearly predictive
    WR_GOOD      = 0.54   # signal has edge above random
    WR_BASELINE  = 0.50   # random coin-flip
    WR_WEAK      = 0.44   # signal is noisy / unreliable
    WR_BAD       = 0.38   # signal may be anti-correlated

    # Sharpe as signal quality proxy
    SHARPE_SHARP  = 1.5   # very precise signal
    SHARPE_GOOD   = 0.8
    SHARPE_NEUTRAL = 0.3
    SHARPE_NOISE  = 0.0   # below zero = strategy is adding noise

    # Drawdown — measures how well RiskAgent is protecting the signal
    DD_TIGHT    = 0.05
    DD_OK       = 0.12
    DD_LOOSE    = 0.22
    DD_BLOWN    = 0.35

    # Trade frequency — too fast = chasing noise, too slow = missing signal
    HOLD_NOISE  = 2.0    # days — probably reacting to noise
    HOLD_SWEET  = (3.0, 20.0)  # optimal window
    HOLD_SLOW   = 30.0   # signal too infrequent

    def analyze(
        self,
        report,
        learning_agent=None,
        current_params: Optional[dict] = None,
        scenario_mu:   float = 0.0,   # annualised benchmark drift (from scenario.mu)
        scenario_type: str   = "",    # scenario label e.g. "BEAR", "CRASH"
    ) -> AnalystReport:
        params = current_params or {}

        ann_ret = getattr(report, "annualised_return", 0.0) or 0.0
        sharpe  = getattr(report, "sharpe_ratio",      0.0) or 0.0
        dd      = abs(getattr(report, "max_drawdown",  0.0) or 0.0)
        n_trade = getattr(report, "num_trades",        0)   or 0
        # Use explicit None checks — 0.0 is a valid real value, not a missing one.
        # The "or 0.5" pattern was silently substituting 0.5 win-rate for zero-trade
        # episodes (win_rate=0.0 → falsy), masking the no-activity failure.
        _wr      = getattr(report, "win_rate",         None)
        wr       = _wr if _wr is not None else 0.5
        _avg_hld = getattr(report, "avg_holding_days", None)
        avg_hld  = _avg_hld if _avg_hld is not None else 5.0

        # ── Score each dimension ──────────────────────────────────────────────
        prec_score   = self._score_precision(wr, n_trade)
        sig_score    = self._score_signal_quality(sharpe)
        dd_score     = self._score_drawdown_control(dd, n_trade, scenario_type)
        freq_score   = self._score_trade_frequency(avg_hld, n_trade)
        regime_score = self._score_regime_alpha(ann_ret, scenario_mu, n_trade)

        total = prec_score + sig_score + dd_score + freq_score + regime_score
        grade = self._grade(total)

        # ── Strengths / weaknesses ────────────────────────────────────────────
        strengths:  list[str] = []
        weaknesses: list[str] = []

        # Signal precision vs random baseline
        edge = wr - self.WR_BASELINE
        if wr >= self.WR_EXCELLENT:
            strengths.append(
                f"Signal precision is high: win rate {wr:.0%} is +{edge:.0%} above random. "
                "The composite score is genuinely predictive."
            )
        elif wr >= self.WR_GOOD:
            strengths.append(
                f"Signal has a real edge: {wr:.0%} win rate vs 50% baseline (+{edge:.0%}). "
                "StockSelectorAgent weights are reasonably calibrated."
            )
        elif wr < self.WR_WEAK:
            weaknesses.append(
                f"Win rate {wr:.0%} is below random ({edge:.0%} edge). "
                "The composite signal is noisy — indicator weights need re-calibration."
            )
        elif wr < self.WR_BASELINE:
            weaknesses.append(
                f"Win rate {wr:.0%} is slightly below random. Signal may be slightly anti-correlated — "
                "check if RSI/MACD thresholds are inverted for this universe."
            )

        # Sharpe as signal quality
        if sharpe >= self.SHARPE_SHARP:
            strengths.append(
                f"Sharpe {sharpe:.2f} — signal is very clean relative to noise. "
                "Risk-adjusted precision is excellent."
            )
        elif sharpe >= self.SHARPE_GOOD:
            strengths.append(
                f"Sharpe {sharpe:.2f} — signal quality is good. "
                "Reward is well above the noise floor."
            )
        elif sharpe < self.SHARPE_NOISE:
            weaknesses.append(
                f"Negative Sharpe ({sharpe:.2f}) — strategy is generating more noise than signal. "
                "Transaction costs may be eating the alpha, or signal direction is wrong."
            )
        elif sharpe < self.SHARPE_NEUTRAL:
            weaknesses.append(
                f"Low Sharpe ({sharpe:.2f}) — signal-to-noise ratio is poor. "
                "Consider tightening score thresholds in StockSelectorAgent."
            )

        # Drawdown — risk layer effectiveness
        if dd <= self.DD_TIGHT:
            strengths.append(
                f"Drawdown tightly controlled at {dd:.1%}. RiskAgent is doing its job — "
                "position sizing and drawdown guard are well-calibrated."
            )
        elif dd >= self.DD_BLOWN:
            weaknesses.append(
                f"Drawdown {dd:.1%} — RiskAgent is not protecting the strategy. "
                "max_drawdown_pct guard is either too loose or being bypassed."
            )
        elif dd >= self.DD_LOOSE:
            weaknesses.append(
                f"Drawdown {dd:.1%} is too high relative to returns. "
                "Reduce position_size_pct or tighten max_drawdown_pct."
            )

        # Trade frequency
        if n_trade == 0:
            weaknesses.append(
                "Zero trades executed. Signal threshold is too strict or all indicators returned NaN. "
                "Check that cached data covers the backtest date range."
            )
        elif avg_hld < self.HOLD_NOISE:
            weaknesses.append(
                f"Avg holding {avg_hld:.1f} days — strategy is reacting to noise, not signal. "
                "Raise min_confidence or tighten the composite score cutoff in SignalAgent."
            )
        elif avg_hld > self.HOLD_SLOW:
            weaknesses.append(
                f"Avg holding {avg_hld:.0f} days — signals fire too infrequently. "
                "SMA periods may be too long, causing lag. Try shorter sma_short window."
            )
        elif self.HOLD_SWEET[0] <= avg_hld <= self.HOLD_SWEET[1]:
            strengths.append(
                f"Holding period {avg_hld:.1f} days is in the optimal window (3-20 days). "
                "Signal frequency is well-matched to indicator timeframe."
            )

        # ── Suggestions ───────────────────────────────────────────────────────
        suggestions = self._build_suggestions(sharpe, dd, wr, avg_hld, n_trade, ann_ret, params)

        # ── Signal stability assessment ───────────────────────────────────────
        risk_assessment = self._signal_stability(dd, sharpe, wr, n_trade, avg_hld)

        # ── Replay buffer analysis ────────────────────────────────────────────
        learning_insight = ""
        if learning_agent is not None:
            learning_insight = self._read_replay_buffer(learning_agent)

        # ── Summary ───────────────────────────────────────────────────────────
        summary = self._build_summary(grade, total, wr, sharpe, n_trade, avg_hld)

        return AnalystReport(
            grade            = grade,
            score            = total,
            summary          = summary,
            strengths        = strengths,
            weaknesses       = weaknesses,
            suggestions      = suggestions,
            risk_assessment  = risk_assessment,
            learning_insight = learning_insight,
        )

    # ── Scoring ───────────────────────────────────────────────────────────────

    def _score_precision(self, wr: float, n_trade: int) -> float:
        """0-35 pts — win rate vs random baseline, scaled by sample size."""
        if n_trade == 0:
            return 0.0    # no trades at all — not neutral, genuinely failed
        if n_trade < 5:
            return 8.0    # too few trades to assess, penalised lightly
        edge = wr - self.WR_BASELINE
        if edge >= 0.12:  return 35.0
        if edge >= 0.07:  return 27.0
        if edge >= 0.03:  return 19.0
        if edge >= 0.00:  return 12.0
        if edge >= -0.05: return  5.0
        return 0.0

    def _score_signal_quality(self, sharpe: float) -> float:
        """0-25 pts — Sharpe as proxy for signal-to-noise ratio."""
        if sharpe >= self.SHARPE_SHARP:   return 25.0
        if sharpe >= self.SHARPE_GOOD:    return 18.0
        if sharpe >= self.SHARPE_NEUTRAL: return 11.0
        if sharpe >= self.SHARPE_NOISE:   return  5.0
        return 0.0

    def _score_drawdown_control(self, dd: float, n_trade: int = 0, scenario_type: str = "") -> float:
        """0-10 pts — how well RiskAgent caps losses, scaled by scenario severity.

        CRASH/BEAR scenarios inherently produce deeper drawdowns; the same 20% DD
        that is "blown" in a BULL run is acceptable in a CRASH. Scaling the thresholds
        prevents BEAR/CRASH episodes from scoring F on drawdown no matter what.
        """
        if n_trade == 0:
            return 0.0   # 0% drawdown from doing nothing is not risk management
        # Scale tolerated drawdown by scenario — CRASH allows 2.5× the normal threshold
        # FLASH_CRASH / RECOVERY added: same sudden-shock logic as CRASH — a 13%
        # drawdown surviving a -25% crash bar is excellent risk management, not failure.
        scale = {"CRASH": 2.5, "CRISIS": 2.2, "BEAR": 1.6, "HIGH_VOL": 2.0,
                 "FLASH_CRASH": 1.5, "RECOVERY": 1.4}.get(scenario_type.upper(), 1.0)
        if dd <= self.DD_TIGHT  * scale:  return 10.0
        if dd <= self.DD_OK     * scale:  return  7.0
        if dd <= self.DD_LOOSE  * scale:  return  4.0
        if dd <= self.DD_BLOWN  * scale:  return  1.0
        return 0.0

    def _score_trade_frequency(self, avg_hld: float, n_trade: int) -> float:
        """0-10 pts — signal fires at the right frequency."""
        if n_trade == 0: return 0.0   # no activity is wrong, not neutral
        if n_trade < 2: return 3.0
        lo, hi = self.HOLD_SWEET
        if lo <= avg_hld <= hi:    return 10.0
        if lo * 0.6 <= avg_hld <= hi * 1.5: return  7.0
        if lo * 0.3 <= avg_hld <= hi * 2.5: return  4.0
        return 1.0

    def _score_regime_alpha(self, ann_ret: float, scenario_mu: float, n_trade: int = 0) -> float:
        """0-20 pts — return above the scenario benchmark drift (true regime alpha).

        A BEAR scenario with mu=-0.45 where we return -0.10 is +0.35 alpha —
        far more impressive than a BULL run returning +0.20 against mu=+0.25.
        This rewards the strategy for outperforming the market it was tested in,
        not just for posting positive returns.
        """
        if n_trade == 0:
            return 0.0   # no trades = no alpha to measure
        alpha = ann_ret - scenario_mu
        if alpha >= 0.30:   return 20.0
        if alpha >= 0.15:   return 16.0
        if alpha >= 0.05:   return 12.0
        if alpha >= 0.00:   return  8.0
        if alpha >= -0.10:  return  4.0
        return 0.0

    # ── Grade ─────────────────────────────────────────────────────────────────

    @staticmethod
    def _grade(score: float) -> str:
        if score >= 90: return "A+"
        if score >= 80: return "A"
        if score >= 70: return "B"
        if score >= 55: return "C"
        if score >= 40: return "D"
        return "F"

    # ── Narratives ────────────────────────────────────────────────────────────

    def _build_summary(
        self, grade: str, score: float,
        wr: float, sharpe: float, n_trade: int, avg_hld: float,
    ) -> str:
        edge = wr - self.WR_BASELINE
        if grade in ("A+", "A"):
            return (
                f"Strategy precision is high ({grade}, {score:.0f}/100). "
                f"Signal edge is +{edge:.0%} above random with Sharpe {sharpe:.2f}. "
                "Minor tuning only — focus on increasing position sizing."
            )
        if grade == "B":
            return (
                f"Strategy has a real but imprecise edge ({grade}, {score:.0f}/100). "
                f"Win rate {wr:.0%} (+{edge:.0%} above random), avg hold {avg_hld:.1f} days. "
                "Tighten indicator thresholds to filter noise and improve signal clarity."
            )
        if grade == "C":
            return (
                f"Signal quality is marginal ({grade}, {score:.0f}/100). "
                f"Win rate {wr:.0%} is close to random — indicator weights need re-calibration. "
                "See suggestions for specific parameter changes."
            )
        if grade == "D":
            return (
                f"Signal is mostly noise ({grade}, {score:.0f}/100). "
                f"Only {n_trade} trades with {wr:.0%} win rate. "
                "The composite scoring in StockSelectorAgent needs significant rework."
            )
        return (
            f"Strategy is failing ({grade}, {score:.0f}/100). "
            "Signal is anti-correlated or absent. Check indicator computation and data quality first."
        )

    def _signal_stability(
        self, dd: float, sharpe: float, wr: float, n_trade: int, avg_hld: float
    ) -> str:
        """Assess how stable / robust the signal is."""
        if dd >= self.DD_BLOWN:
            return (
                f"UNSTABLE — Drawdown {dd:.1%} with Sharpe {sharpe:.2f}. "
                "RiskAgent max_drawdown_pct guard is not catching losses early enough. "
                "Tighten it to ~10% and reduce position_size_pct until signal quality improves."
            )
        if sharpe < 0 and n_trade > 0:
            return (
                "NOISY — Negative Sharpe means transaction costs are larger than signal alpha. "
                "Either the signal fires too often (raise min_confidence) or slippage_bps is "
                "understated. Try doubling slippage_bps in backtest to stress-test the edge."
            )
        if wr < self.WR_WEAK and n_trade > 10:
            return (
                f"UNRELIABLE — Win rate {wr:.0%} is well below random. "
                "The StockSelectorAgent may be selecting the wrong end of the distribution. "
                "Try inverting the signal (sell top picks, buy bottom picks) as a sanity check."
            )
        if avg_hld < self.HOLD_NOISE and n_trade > 5:
            return (
                f"OVERFIT TO NOISE — Avg hold {avg_hld:.1f} days suggests the model is "
                "reacting to indicator fluctuations, not real trends. "
                "Increase sma_short period and raise the composite score entry threshold."
            )
        if dd <= self.DD_OK and sharpe >= self.SHARPE_GOOD:
            return (
                f"STABLE — Drawdown {dd:.1%}, Sharpe {sharpe:.2f}. "
                "Signal is consistent. Safe to experiment with higher position_size_pct (up to 0.10) "
                "to amplify returns without structural risk."
            )
        return (
            f"MODERATE — Drawdown {dd:.1%}, Sharpe {sharpe:.2f}, win rate {wr:.0%}. "
            "Signal is present but not fully refined. Apply suggestions below iteratively."
        )

    # ── Suggestions ───────────────────────────────────────────────────────────

    def _build_suggestions(
        self,
        sharpe:  float,
        dd:      float,
        wr:      float,
        avg_hld: float,
        n_trade: int,
        ann_ret: float,  # noqa: ARG002 — kept for future return-based suggestions
        params:  dict,
    ) -> list[Suggestion]:
        sug: list[Suggestion] = []

        rsi_ob  = params.get("rsi_overbought", 70.0)
        rsi_os  = params.get("rsi_oversold",   30.0)
        pos_sz  = params.get("position_size_pct", 0.05)
        dd_lim  = params.get("max_drawdown_pct",  0.20)
        min_conf = params.get("min_confidence",   0.50)

        # ── Win rate too low -> tighten StockSelectorAgent score cutoff ────────
        if wr < self.WR_WEAK and n_trade > 5:
            sug.append(Suggestion(
                param     = "StockSelectorAgent score threshold (signal_agent.py min_score)",
                current   = 0.55,
                suggested = 0.62,
                reason    = (
                    f"Win rate {wr:.0%} is below random. Raising the minimum composite score "
                    "from 0.55 -> 0.62 filters out borderline picks and trades only when the "
                    "signal is unambiguous. Expect fewer trades but higher precision per trade."
                ),
            ))

        # ── RSI overbought too loose for this universe ─────────────────────────
        if wr < self.WR_BASELINE and n_trade > 5:
            new_ob = max(rsi_ob - 5.0, 55.0)
            sug.append(Suggestion(
                param     = "rsi_overbought",
                current   = rsi_ob,
                suggested = new_ob,
                reason    = (
                    f"Win rate is at or below random with RSI overbought at {rsi_ob:.0f}. "
                    f"Dropping to {new_ob:.0f} means the strategy only exits longs when RSI "
                    "reaches a more extreme level, reducing premature exits that hurt precision."
                ),
            ))

        # ── RSI oversold too aggressive ────────────────────────────────────────
        if sharpe < self.SHARPE_NEUTRAL and wr < 0.50:
            new_os = min(rsi_os + 5.0, 42.0)
            sug.append(Suggestion(
                param     = "rsi_oversold",
                current   = rsi_os,
                suggested = new_os,
                reason    = (
                    f"Low Sharpe ({sharpe:.2f}) with below-random win rate. "
                    f"Raising RSI oversold from {rsi_os:.0f} -> {new_os:.0f} requires a stronger "
                    "mean-reversion setup before entry — reduces false long signals."
                ),
            ))

        # ── Overtrading -> signal is chasing noise ─────────────────────────────
        if avg_hld < self.HOLD_NOISE and n_trade > 10:
            new_conf = min(min_conf + 0.12, 0.80)
            sug.append(Suggestion(
                param     = "min_confidence (SignalAgent)",
                current   = min_conf,
                suggested = new_conf,
                reason    = (
                    f"Avg hold {avg_hld:.1f} days — too short to be trading real moves. "
                    f"Raise min_confidence {min_conf:.0%} -> {new_conf:.0%} so SignalAgent only "
                    "fires when multiple indicators agree strongly. Cuts noise trades."
                ),
            ))

        # ── Too few trades -> signal is over-filtered ──────────────────────────
        if 0 < n_trade < 5:
            new_conf = max(min_conf - 0.12, 0.25)
            sug.append(Suggestion(
                param     = "min_confidence (SignalAgent)",
                current   = min_conf,
                suggested = new_conf,
                reason    = (
                    f"Only {n_trade} trades — signal fires too rarely to learn from. "
                    f"Reduce min_confidence {min_conf:.0%} -> {new_conf:.0%} to let more "
                    "opportunities through. With more trades, precision metrics become meaningful."
                ),
            ))

        # ── StockSelectorAgent: momentum weight too dominant ───────────────────
        if avg_hld > self.HOLD_SLOW and sharpe < self.SHARPE_GOOD:
            sug.append(Suggestion(
                param     = "StockSelectorAgent.W_MOMENTUM / W_MACD",
                current   = "W_MOMENTUM=0.30, W_MACD=0.10",
                suggested = "W_MOMENTUM=0.25, W_MACD=0.15",
                reason    = (
                    f"Avg hold {avg_hld:.0f} days — SMA momentum is a slow indicator. "
                    "Shifting weight from momentum (0.30->0.25) to MACD (0.10->0.15) adds a "
                    "faster-reacting component that catches trend changes earlier."
                ),
            ))

        # ── Drawdown too high -> position sizing ───────────────────────────────
        if dd >= self.DD_LOOSE:
            new_dd = max(dd_lim * 0.70, 0.08)
            sug.append(Suggestion(
                param     = "max_drawdown_pct (RiskAgent)",
                current   = f"{dd_lim:.0%}",
                suggested = f"{new_dd:.0%}",
                reason    = (
                    f"Realised drawdown {dd:.1%} hit {dd:.0%}. Tightening guard from "
                    f"{dd_lim:.0%} -> {new_dd:.0%} forces earlier position reduction when "
                    "equity is falling, cutting losing streaks before they compound."
                ),
            ))

        # ── Signal is working but position too small ───────────────────────────
        if wr >= self.WR_GOOD and sharpe >= self.SHARPE_GOOD and pos_sz < 0.08:
            new_sz = min(pos_sz * 1.30, 0.12)
            sug.append(Suggestion(
                param     = "position_size_pct (RiskAgent)",
                current   = pos_sz,
                suggested = round(new_sz, 3),
                reason    = (
                    f"Signal precision is confirmed ({wr:.0%} win rate, Sharpe {sharpe:.2f}). "
                    f"Increasing position size {pos_sz:.0%} -> {new_sz:.0%} amplifies the "
                    "alpha without changing strategy structure. Only do this after 50+ trades."
                ),
            ))

        # ── Volatility weight in selector may be hurting meme stocks ──────────
        if wr < self.WR_GOOD and n_trade > 10:
            sug.append(Suggestion(
                param     = "StockSelectorAgent.W_VOLATILITY / vol_sweet_spot",
                current   = "W_VOLATILITY=0.20, vol_sweet_spot=0.015",
                suggested = "W_VOLATILITY=0.15, vol_sweet_spot=0.025",
                reason    = (
                    "The current volatility target (1.5%/day) penalises high-volatility stocks "
                    "like GME/COIN/MARA. For this universe, raise vol_sweet_spot to 2.5%/day and "
                    "reduce W_VOLATILITY weight — these stocks need a looser volatility tolerance."
                ),
            ))

        return sug

    # ── Replay buffer analysis ────────────────────────────────────────────────

    def _read_replay_buffer(self, learning_agent) -> str:
        """Deep analysis of LearningAgent replay buffer to surface signal patterns."""
        try:
            buf = learning_agent._buffer
            if len(buf) < 10:
                return f"Buffer has only {len(buf)} transitions — need 10+ bars for pattern analysis."

            rewards = np.array([t.reward for t in buf.all()])
            pos_pct = float((rewards > 0).mean())
            mean_r  = float(rewards.mean())
            std_r   = float(rewards.std())
            streak  = self._longest_loss_streak(rewards)
            median_r = float(np.median(rewards))

            lines = [
                f"Buffer: {len(buf)} transitions | "
                f"mean reward {mean_r:+.4f} | median {median_r:+.4f} | "
                f"positive bars {pos_pct:.0%} | std {std_r:.4f}"
            ]

            # Mean reward -> is the strategy generating alpha at all?
            if mean_r > 0.003:
                lines.append(
                    f"Positive mean reward ({mean_r:+.4f}) confirms the signal has real alpha. "
                    "The strategy is consistently adding value per bar."
                )
            elif mean_r > 0.0:
                lines.append(
                    f"Mean reward is barely positive ({mean_r:+.4f}). "
                    "Alpha exists but is thin — likely being eroded by transaction costs. "
                    "Reduce slippage_bps or increase min_confidence to trade only the best setups."
                )
            elif mean_r < -0.003:
                lines.append(
                    f"Negative mean reward ({mean_r:+.4f}) — strategy is consistently destroying value per bar. "
                    "The signal direction may need to be inverted, or the universe contains too many "
                    "mean-reverting stocks that punish momentum entries."
                )
            else:
                lines.append(
                    f"Near-zero mean reward ({mean_r:+.4f}) — strategy is flat on average. "
                    "Signal alpha and costs are roughly cancelling. Reduce commission_bps."
                )

            # Positive bar % -> consistency
            if pos_pct >= 0.60:
                lines.append(
                    f"{pos_pct:.0%} of bars produce positive reward — signal is consistent across time."
                )
            elif pos_pct < 0.40:
                lines.append(
                    f"Only {pos_pct:.0%} positive bars — rewards are clustered, not spread. "
                    "Strategy likely has a few big wins but many small losses. "
                    "Consider a tighter stop-loss to cut the losing bars earlier."
                )

            # Longest losing streak -> regime sensitivity
            if streak >= 15:
                lines.append(
                    f"Longest losing streak: {streak} consecutive bars. "
                    "This length suggests the strategy has no market regime filter. "
                    "Add a market regime check: if index_close < index_sma_200, reduce position sizing to 50%."
                )
            elif streak >= 8:
                lines.append(
                    f"Losing streak of {streak} bars — strategy struggles in bearish regimes. "
                    "Consider adding a drawdown guard that tightens faster during losing streaks."
                )

            # Reward variance -> noise level
            if std_r > 0.06:
                lines.append(
                    f"High reward variance (std={std_r:.3f}) — returns are very erratic. "
                    "The StockSelectorAgent may be picking highly correlated volatile stocks together. "
                    "Add a sector diversification constraint or cap picks per sector."
                )
            elif std_r < 0.01:
                lines.append(
                    f"Very low reward variance (std={std_r:.3f}) — consistent but possibly too conservative. "
                    "Position sizing may be too small to meaningfully exploit the signal."
                )

            return " | ".join(lines)
        except Exception as e:
            return f"Buffer analysis failed: {e}"

    @staticmethod
    def _longest_loss_streak(rewards: "np.ndarray") -> int:
        best = cur = 0
        for r in rewards:
            if r < 0:
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        return best
