# Vol-targeted sizing + cost-aware execution (design)

Date: 2026-06-16 · Area: `agents/risk.py` + `config/risk_config.yaml` · Goal: make the
trades *directly better* for a small real-money account by improving position sizing and
killing cost-bleeding/churn trades. All features are **opt-in, OFF by default**, so the
existing 204-test green behavior is unchanged unless configured on.

Honest caveat: these improve *risk-adjusted* outcomes and cut cost drag; they cannot
create edge from nothing. Synthetic tests prove the risk/cost behavior; real benefit
shows on real data (after the separate validation track).

## 1. Volatility-targeted, inverse-vol sizing

Replace fixed-%/ATR-confidence sizing (when enabled) with equal-risk, vol-targeted sizing.

- Per-symbol daily vol estimate: `sigma_i = max(atr_i / price_i, vol_floor)` (uses the
  ATR the engine already computes; `vol_floor` avoids blow-ups on ~0 vol).
- Target daily portfolio vol: `sigma_target_daily = vol_target_annual / sqrt(252)`.
- Per-position risk budget (equal risk, sqrt-n normalized, correlation ignored —
  a deliberate robust simplification): `B = sigma_target_daily / sqrt(N)` where
  `N = max_open_positions` (fixed, avoids circular dependence on the live count).
- **Notional**: `notional_i = (B / sigma_i) * equity`  →  `quantity_i = notional_i / price_i`.
  This makes each position contribute equal risk and the book target `vol_target_annual`.
- Then still clip to the existing per-symbol cap, gross-exposure cap, and buying power (H8).
- `vol_target_annual = 0` (default) → feature OFF → existing sizing path unchanged.

## 2. Cost-aware entry gate

Skip a NEW entry whose expected edge can't clear round-trip cost.
- `round_trip_cost_pct` (config, default e.g. 0.003 = 2x(commission+slippage)).
- `expected_edge_pct = confidence * (atr_i / price_i)` (per-bar vol as a proxy for the
  capturable move, scaled by conviction).
- Take the entry only if `expected_edge_pct >= cost_edge_multiple * round_trip_cost_pct`
  (`cost_edge_multiple` default 1.0). EXITS are never gated (closing is always allowed).
- `cost_aware = false` (default) → gate OFF.

## 3. Hysteresis (anti-churn deadband)

- New entry from flat requires `confidence >= enter_confidence`.
- An existing position is held unless its signal flips direction with
  `confidence >= exit_confidence` (or a genuine stop/exit fires). A weak opposing or
  same-direction signal between the bands does not churn the position.
- Defaults: `enter_confidence = exit_confidence = min_confidence` → no deadband → current
  behavior preserved. Set `enter > exit` to activate the band.

## Config additions (`RiskConfig` + `config/risk_config.yaml`)
`vol_target_annual` (0=off), `vol_floor` (0.005), `cost_aware` (false),
`round_trip_cost_pct` (0.003), `cost_edge_multiple` (1.0),
`enter_confidence` (=min_confidence), `exit_confidence` (=min_confidence).

## Testing (test-first, `tests/test_risk_sizing.py`)
- Inverse-vol: sigma_A = 2*sigma_B → notional_A ≈ 0.5*notional_B (equal risk).
- Vol target: gross book risk scales toward `vol_target_annual`.
- vol_floor caps size on a ~0-vol symbol (no blow-up).
- Cost gate: low-confidence / low-ATR entry below the cost hurdle → no order; a strong one → order; an EXIT is never gated.
- Hysteresis: confidence between exit and enter bands → no new entry; existing position held.
- Backward-compat: with all new config at defaults, existing test_risk / test_risk_buying_power behavior is unchanged.
- Integration: the synthetic backtest still runs clean with the feature enabled.

## Scope (YAGNI)
Only the three features above, all in `risk.py` + config. No covariance/correlation matrix
(inverse-vol is the robust approximation), no regime overlay (separate follow-up), no new
signals. Keep `apply_risk`'s public interface unchanged.
