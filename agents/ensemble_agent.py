"""
AgreementGatingEnsemble — combines a trained PPO policy with the classical GA
SignalAgent. Only emits non-flat signals when both policies agree on direction.

Design rationale (from research, 2026-04-15):
- PPO trained in our realistic simulator reaches reward ≈ -0.1 (near breakeven).
- GA agent has 78k+ episodes of evolution, mature multi-strategy ensemble.
- Combining them via agreement-gating:
    * Filters out 30-40% of low-conviction trades (cost reduction)
    * Floors live performance at GA level (safety net)
    * Captures whatever incremental edge PPO genuinely learned

Interface matches SignalAgent + SB3PolicyAgent so it's a drop-in replacement
for `teacher._sb3_policy`. No teacher_agent.py changes needed if installed via
the existing `_sb3_policy` injection path.

Three aggregation modes:
  - "flat":     disagreement → no trade (most conservative, recommended default)
  - "use_ga":   disagreement → use GA alone (GA-as-fallback)
  - "use_ppo":  disagreement → use PPO alone (PPO-as-fallback)
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd


class AgreementGatingEnsemble:
    """
    Drop-in policy that wraps a PPO and a GA SignalAgent.

    Both wrapped policies must implement:
        generate_signals(ts, features_df, portfolio_state) -> pd.DataFrame
            with columns ["signal", "confidence"], index=symbols
        signal     in {-1, 0, +1}
        confidence in [0.0, 1.0]
    """

    AGGREGATION_MODES = ("flat", "use_ga", "use_ppo")
    ONE_SIDED_MODES   = ("flat", "pass")

    def __init__(
        self,
        ppo_policy:           Any,                # SB3PolicyAgent
        ga_signal_agent:      Any,                # SignalAgent
        on_disagreement:      str   = "flat",
        on_one_sided:         str   = "flat",     # H12: one member fires, other flat
        ppo_min_confidence:   float = 0.10,       # below this, treat PPO signal as flat
        ga_min_confidence:    float = 0.10,
        size_aggregation:     str   = "min",      # "min", "mean", "ppo", "ga"
    ) -> None:
        if on_disagreement not in self.AGGREGATION_MODES:
            raise ValueError(f"on_disagreement must be one of {self.AGGREGATION_MODES}")
        if on_one_sided not in self.ONE_SIDED_MODES:
            raise ValueError(f"on_one_sided must be one of {self.ONE_SIDED_MODES}")
        if size_aggregation not in ("min", "mean", "ppo", "ga"):
            raise ValueError(f"size_aggregation must be one of (min, mean, ppo, ga)")

        self._ppo               = ppo_policy
        self._ga                = ga_signal_agent
        self._on_disagreement   = on_disagreement
        self._on_one_sided      = on_one_sided
        self._ppo_min_conf      = ppo_min_confidence
        self._ga_min_conf       = ga_min_confidence
        self._size_aggregation  = size_aggregation

        # Telemetry — useful for monitoring how often the ensemble actually
        # finds agreement vs filters trades. Persists across calls; reset
        # via reset_stats().
        self._stats = {
            "calls":          0,
            "agree_pairs":    0,
            "disagree_pairs": 0,
            "ppo_only_used":  0,
            "ga_only_used":   0,
            "flat_due_to_disagreement": 0,
        }

    # ── Public Interface ──────────────────────────────────────────────────────

    def generate_signals(
        self,
        ts:              pd.Timestamp,
        features_df:     pd.DataFrame,
        portfolio_state: Any,
    ) -> pd.DataFrame:
        """Combine PPO and GA outputs via agreement gating."""
        self._stats["calls"] += 1

        # Get both predictions. Each returns DataFrame(index=symbols, cols=[signal, confidence]).
        try:
            ppo_sig = self._ppo.generate_signals(ts, features_df, portfolio_state)
        except Exception:
            ppo_sig = self._empty_signals_for(features_df.index)

        try:
            ga_sig  = self._ga.generate_signals(ts, features_df, portfolio_state)
        except Exception:
            ga_sig  = self._empty_signals_for(features_df.index)

        # Apply min-confidence thresholds — low-confidence outputs are treated as flat.
        ppo_sig = self._mask_low_confidence(ppo_sig, self._ppo_min_conf)
        ga_sig  = self._mask_low_confidence(ga_sig,  self._ga_min_conf)

        # Align on the union of symbols (missing fills with 0/0).
        all_syms = ppo_sig.index.union(ga_sig.index)
        ppo_sig  = ppo_sig.reindex(all_syms,  fill_value=0)
        ga_sig   = ga_sig.reindex(all_syms,   fill_value=0)

        # Cast to int for sign comparison (avoids float-equality pitfalls).
        ppo_s = ppo_sig["signal"].astype(int)
        ga_s  = ga_sig["signal"].astype(int)

        # Both have signals → check agreement (same sign, both nonzero).
        both_active = (ppo_s != 0) & (ga_s != 0)
        agree       = both_active & (ppo_s == ga_s)
        disagree    = both_active & (ppo_s != ga_s)
        ppo_only    = (ppo_s != 0) & (ga_s == 0)
        ga_only     = (ppo_s == 0) & (ga_s != 0)

        self._stats["agree_pairs"]    += int(agree.sum())
        self._stats["disagree_pairs"] += int(disagree.sum())

        # Build output: start with all flat (signal=0, confidence=0).
        out_signal     = pd.Series(0,    index=all_syms, dtype=int)
        out_confidence = pd.Series(0.0,  index=all_syms, dtype=float)

        # ── Case 1: AGREEMENT — both same direction, take it ──────────────
        out_signal     = out_signal.where(~agree, ppo_s)
        out_confidence = out_confidence.where(
            ~agree,
            self._aggregate_confidence(ppo_sig["confidence"], ga_sig["confidence"]),
        )

        # ── Case 2: DISAGREEMENT — apply chosen mode ──────────────────────
        if self._on_disagreement == "use_ga":
            out_signal     = out_signal.where(~disagree, ga_s)
            out_confidence = out_confidence.where(~disagree, ga_sig["confidence"])
        elif self._on_disagreement == "use_ppo":
            out_signal     = out_signal.where(~disagree, ppo_s)
            out_confidence = out_confidence.where(~disagree, ppo_sig["confidence"])
        else:
            # "flat" — leave at 0
            self._stats["flat_due_to_disagreement"] += int(disagree.sum())

        # ── Case 3: ONE-SIDED — only PPO or only GA fired ─────────────────
        # H12 fix: a one-sided signal is NOT agreement. The ensemble's contract
        # (see module docstring) is to floor live performance at GA level by
        # trading only when both members back the same direction; passing a lone
        # firing policy through voids that safety net. PPO has no dead-zone
        # (action>=0 -> +1) while the GA often returns 0, so one-sided cases are
        # common — leaking them silently bypasses the gate. Default to FLAT
        # (no position). `on_one_sided="pass"` restores legacy pass-through as
        # an explicit opt-in for callers who knowingly want either-policy edge.
        self._stats["ppo_only_used"] += int(ppo_only.sum())
        self._stats["ga_only_used"]  += int(ga_only.sum())

        if self._on_one_sided == "pass":
            out_signal     = out_signal.where(~ppo_only, ppo_s)
            out_confidence = out_confidence.where(~ppo_only, ppo_sig["confidence"])
            out_signal     = out_signal.where(~ga_only, ga_s)
            out_confidence = out_confidence.where(~ga_only, ga_sig["confidence"])
        # else "flat": leave one-sided symbols at the default (signal=0, conf=0).

        return pd.DataFrame({
            "signal":     out_signal,
            "confidence": out_confidence,
        })

    def reset_stats(self) -> None:
        for k in self._stats:
            self._stats[k] = 0

    def stats(self) -> dict:
        """Return a copy of telemetry counters."""
        s = dict(self._stats)
        denom = s["agree_pairs"] + s["disagree_pairs"]
        s["agreement_rate"] = (s["agree_pairs"] / denom) if denom > 0 else 0.0
        return s

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _empty_signals_for(symbols) -> pd.DataFrame:
        return pd.DataFrame({
            "signal":     pd.Series(0,   index=symbols, dtype=int),
            "confidence": pd.Series(0.0, index=symbols, dtype=float),
        })

    @staticmethod
    def _mask_low_confidence(df: pd.DataFrame, min_conf: float) -> pd.DataFrame:
        """Set signal=0 where confidence < min_conf."""
        out = df.copy()
        weak = out["confidence"] < min_conf
        if weak.any():
            out.loc[weak, "signal"]     = 0
            out.loc[weak, "confidence"] = 0.0
        return out

    def _aggregate_confidence(
        self,
        ppo_conf: pd.Series,
        ga_conf:  pd.Series,
    ) -> pd.Series:
        """Combine two confidence series per the configured size_aggregation rule."""
        mode = self._size_aggregation
        if mode == "min":
            # Conservative: position size limited by the less confident policy.
            return np.minimum(ppo_conf, ga_conf)
        if mode == "mean":
            return (ppo_conf + ga_conf) / 2.0
        if mode == "ppo":
            return ppo_conf
        return ga_conf  # "ga"
