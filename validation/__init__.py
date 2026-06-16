"""Validation harness (2026-06-16): rigorous, anti-overfitting, cost-realistic tools
to answer the only question that matters before risking real money -- does a strategy
have genuine out-of-sample edge, or is the backtest overfit noise?

Modules:
  cpcv            -- Combinatorial Purged Cross-Validation (purge + embargo).
  deflated_sharpe -- Probabilistic / Deflated Sharpe Ratio (multiple-testing aware).
  pbo             -- Probability of Backtest Overfitting (CSCV).

All pure functions (numpy; scipy optional with a stdlib fallback) -- no network, no
heavy deps, fully unit-testable.
"""
