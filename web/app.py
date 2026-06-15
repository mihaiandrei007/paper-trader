"""
Paper Trader — Flask SSE web dashboard backend.

Endpoints:
    GET  /                 → serve dashboard HTML
    GET  /stream           → SSE stream of simulation events
    POST /run/backtest     → start a backtest in background thread
    POST /run/live         → start live paper-trading (loops forever)
    POST /run/stop         → stop a running simulation
    GET  /run/status       → {"running": bool, "bar": int, "mode": str}
    GET  /run/report       → latest MetricsReport as JSON (or 404 if none)
    POST /data/fetch       → download & cache symbols via yfinance
    GET  /data/cached      → list of symbols already cached locally

Event stream format (one JSON object per SSE message):

    {"type":"bar",      "bar":42, "ts":"2022-03-15", "equity":101234.56, ...}
    {"type":"fill",     "symbol":"NVDA", "direction":"BUY", "qty":5, "price":450.12}
    {"type":"complete", "report":{...}}
    {"type":"error",    "message":"..."}

Usage:
    pip install flask yfinance
    python web/app.py           # http://127.0.0.1:5000
"""

from __future__ import annotations

import hmac
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Generator

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

from agents.market_data    import (MarketDataAgent, SimulatedLiveBackend,
                                    YFinanceBackend)
from agents.orchestrator   import OrchestratorAgent, RunConfig
from agents.stock_selector import StockSelectorAgent
from agents.learning_agent import LearningAgent
from agents.analyst        import FinanceAnalystAgent
from agents.teacher_agent  import TeacherAgent
from agents.memory_analyst import MemoryAnalystAgent

# 40-stock universe — large-cap US tech + high-volatility names
DEFAULT_UNIVERSE = [
    # Large-cap tech (stable)
    "NVDA", "AAPL", "MSFT", "GOOGL", "AMZN",
    "META", "TSLA", "AMD",  "INTC",  "ORCL",
    "NFLX", "PYPL", "ADBE", "CRM",   "QCOM",
    "TXN",  "AVGO", "MU",   "AMAT",  "LRCX",
    # High-volatility / meme / growth (more unpredictable)
    "GME",  "AMC",  "PLTR", "COIN",  "MARA",
    "RIOT", "SOFI", "HOOD", "RBLX",  "SNAP",
    "RIVN", "LCID", "NIO",  "XPEV",  "F",
    "SPCE", "DKNG", "PENN", "CHWY",  "BYND",
]

app = Flask(__name__, template_folder="templates", static_folder="static")

# ── Authentication (fail CLOSED) ──────────────────────────────────────────────
#
# The dashboard can start/stop training, download data and — via /cmd — drive the
# SB3/teacher control commands, so it is a remote-code-execution surface. It must
# NEVER be reachable from the network without a shared secret.
#
# Audit C5 fix — the old gate was opt-OUT and failed OPEN: an empty DASHBOARD_TOKEN
# disabled auth entirely while DASHBOARD_HOST could still bind 0.0.0.0, which put a
# fully-controllable, unauthenticated instance on the public internet (Hetzner).
#
# New behaviour:
#   • DASHBOARD_TOKEN unset/empty  → FAIL CLOSED. Mutating / control / command /
#     SSE endpoints return 503 (service refuses to expose them without a secret).
#     Only read-only/status views remain, and the server binds 127.0.0.1 *only*
#     (DASHBOARD_HOST is ignored without a token — never 0.0.0.0 unauthenticated).
#   • DASHBOARD_TOKEN set          → every mutating / control / command / SSE
#     request must carry the token (constant-time compared). 401 if missing/blank,
#     403 if wrong. A valid ?token= is promoted to an HttpOnly same-site cookie so
#     the SSE stream and dashboard fetch() calls authenticate transparently after.
#   • /cmd (the command terminal) is additionally OFF by default: it needs BOTH a
#     token AND an explicit DASHBOARD_ENABLE_CMD=1 opt-in, else it returns 403.
#
# Token may be supplied via: ?token=, Authorization: Bearer <t>, X-Auth-Token, or
# the pt_auth cookie. Config is read per-request (not cached at import) so tests
# and live env changes take effect without re-importing the module.

_AUTH_COOKIE = "pt_auth"

# Endpoints whose VIEW is safe to expose read-only on localhost without a token.
# Everything NOT in this set is treated as mutating/control and requires auth.
_READONLY_ENDPOINTS = frozenset({
    "index",            # GET /            — serve dashboard shell (no data)
    "run_status",       # GET /run/status
    "run_report",       # GET /run/report
    "data_cached",      # GET /data/cached
    "data_cached_intraday",  # GET /data/cached_intraday
    "memory_report",    # GET /memory/report
    "train_status",     # GET /train/status
    "train_log",        # GET /train/log
    "static",           # static assets (css/js)
})

# The command terminal — auth AND an explicit enable-flag are both required.
_CMD_ENDPOINT = "run_command"   # POST /cmd


def _configured_token() -> str:
    """Read DASHBOARD_TOKEN fresh each request (empty string when unset)."""
    return os.environ.get("DASHBOARD_TOKEN", "").strip()


def _cmd_enabled() -> bool:
    """The /cmd terminal stays OFF unless explicitly opted-in via env flag."""
    return os.environ.get("DASHBOARD_ENABLE_CMD", "").strip() in ("1", "true", "True", "yes")


def _supplied_token() -> str:
    """Extract a caller-supplied token from any accepted transport."""
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        return auth[len("Bearer "):].strip()
    return (
        request.args.get("token")
        or request.headers.get("X-Auth-Token")
        or request.cookies.get(_AUTH_COOKIE)
        or ""
    )


@app.before_request
def _require_token():
    endpoint  = request.endpoint or ""
    token     = _configured_token()
    is_cmd    = (endpoint == _CMD_ENDPOINT)
    read_only = (endpoint in _READONLY_ENDPOINTS) and not is_cmd

    # ── No token configured → FAIL CLOSED on everything except read-only views.
    if not token:
        if read_only:
            return None   # localhost-only viewing (entry point pins host to 127.0.0.1)
        # /cmd, all mutating/control endpoints and the SSE stream are unreachable.
        return Response(
            "Service unavailable: control endpoints are disabled because "
            "DASHBOARD_TOKEN is not set. Set DASHBOARD_TOKEN to enable them.",
            status=503, mimetype="text/plain",
        )

    # ── Token configured → enforce it on every non-readonly endpoint.
    if not read_only:
        supplied = _supplied_token()
        if not supplied:
            return Response(
                "Unauthorized — supply the token via ?token=, "
                "Authorization: Bearer <token>, or X-Auth-Token.",
                status=401, mimetype="text/plain",
            )
        if not hmac.compare_digest(supplied, token):
            return Response("Forbidden — invalid token.",
                            status=403, mimetype="text/plain")

        # /cmd needs the extra explicit opt-in on top of a valid token.
        if is_cmd and not _cmd_enabled():
            return Response(
                "Forbidden — the command terminal is disabled. "
                "Set DASHBOARD_ENABLE_CMD=1 (in addition to a token) to enable it.",
                status=403, mimetype="text/plain",
            )

    return None


@app.after_request
def _set_auth_cookie(resp: Response) -> Response:
    token = _configured_token()
    if token and request.args.get("token") and \
            hmac.compare_digest(request.args.get("token", ""), token):
        resp.set_cookie(_AUTH_COOKIE, token, httponly=True, samesite="Lax")
    return resp

CACHE_DIR    = _ROOT / "data" / "yfinance"
CACHE_DIR_1H = _ROOT / "data" / "yfinance_1h"

# ── Simulation state ──────────────────────────────────────────────────────────

_lock:    threading.Lock             = threading.Lock()
_orch:    OrchestratorAgent | None   = None
_running: bool                       = False
_mode:    str                        = ""
_bar:     int                        = 0
_report:  dict | None                = None
_clients: list[queue.Queue]          = []

# ── Global teacher + learner (persist across requests) ────────────────────────
_global_learner:  LearningAgent | None  = None
_global_teacher:  TeacherAgent  | None  = None
_data_mode:       str            = "daily"   # persists across teacher restarts
_analyst_inst     = FinanceAnalystAgent()
_memory_analyst   = MemoryAnalystAgent()
_sb3_trainer      = None   # SB3Trainer instance (created on first 'sb3 train')
_policy_mode      = "GA"   # "GA" or "PPO" — which policy the teacher is using


def _get_or_create_learner() -> LearningAgent:
    """Return the global LearningAgent, creating and loading from disk if needed."""
    global _global_learner
    if _global_learner is None:
        _global_learner = LearningAgent(symbols=DEFAULT_UNIVERSE)
        # Auto-load persisted replay buffer from disk every time
        from agents.teacher_agent import BUFFER_PATH
        import pickle
        # Try loading hot buffer from pickle
        if BUFFER_PATH.exists():
            try:
                with open(BUFFER_PATH, "rb") as f:
                    buf = pickle.load(f)
                if not hasattr(buf, "_disk_count"):
                    buf._disk_count = 0
                if not hasattr(buf, "_shard_idx"):
                    buf._shard_idx = 0
                if not hasattr(buf, "_buf"):
                    from collections import deque as _deque
                    buf._buf = _deque()
                _global_learner._buffer = buf
            except Exception:
                pass   # corrupt pickle — fall through to shard recovery

        # Always sync _disk_count from actual shard files (handles corrupt pickle case)
        try:
            from agents.learning_agent import ReplayBuffer
            arch = ReplayBuffer.ARCHIVE_DIR
            if arch.exists():
                shard_rows = 0
                for p in sorted(arch.glob("shard_*.parquet")):
                    try:
                        import pandas as _pd
                        shard_rows += len(_pd.read_parquet(p, columns=["reward"]))
                    except Exception:
                        pass
                _global_learner._buffer._disk_count = shard_rows
                _global_learner._buffer._shard_idx  = len(list(arch.glob("shard_*.parquet")))
        except Exception:
            pass
    return _global_learner


# ── SSE broadcast ─────────────────────────────────────────────────────────────

def _broadcast(event: dict) -> None:
    msg  = json.dumps(event, default=str)
    dead = []
    with _lock:
        snapshot = list(_clients)
    for q in snapshot:
        try:
            q.put_nowait(msg)
        except queue.Full:
            dead.append(q)
    if dead:
        with _lock:
            for q in dead:
                try: _clients.remove(q)
                except ValueError: pass


# ── Streaming orchestrator ────────────────────────────────────────────────────

class _StreamingOrchestrator(OrchestratorAgent):
    """Subclass that broadcasts every bar's events to all SSE clients."""

    def __init__(self) -> None:
        super().__init__()
        self._selector = StockSelectorAgent(top_n=5)
        self._learner:  LearningAgent | None = None   # created after _build()
        self._analyst   = FinanceAnalystAgent()

    def _build(self, config: RunConfig) -> None:
        super()._build(config)
        # Use the global persistent learner (already loaded from disk)
        self._learner = _get_or_create_learner()

    def _step(self) -> None:
        # Capture portfolio state before the bar executes (needed for reward)
        before_state = self._portfolio.get_state()

        super()._step()

        global _bar
        with _lock:
            _bar = self._bar_count

        state = self._portfolio.get_state()
        pnl   = state.total_value - self._portfolio.initial_equity

        _broadcast({
            "type":        "bar",
            "bar":         self._bar_count,
            "ts":          str(self._portfolio.equity_curve.index[-1].date()),
            "equity":      round(state.total_value, 2),
            "cash":        round(state.cash, 2),
            "pnl":         round(pnl, 2),
            "n_positions": len(state.positions),
        })

        # Broadcast the most recent fill (if any happened this bar)
        fills_buf = self._logger._bufs["fills"]
        if fills_buf:
            f = fills_buf[-1]
            _broadcast({
                "type":      "fill",
                "symbol":    f["symbol"],
                "direction": f["direction"],
                "qty":       round(f["quantity"], 4),
                "price":     round(f["fill_price"], 4),
            })

        # Broadcast top stock picks every bar (use signals_df via logger buffer)
        sigs_buf = self._logger._bufs["signals"]
        if sigs_buf and self._bar_count % 1 == 0:
            # Rebuild a mini features_df from the last logged signals + market data
            # We use the portfolio's equity_curve index to get the last timestamp
            try:
                last_ts   = self._portfolio.equity_curve.index[-1]
                feat_df   = pd.DataFrame(
                    {"close": self._mda._ohlcv["close"].loc[last_ts]}
                    | {name: df.loc[last_ts]
                       for name, df in self._mda._indicators.items()}
                )
                picks = self._selector.score(feat_df)
                if picks:
                    _broadcast({
                        "type":  "picks",
                        "picks": [
                            {
                                "rank":     p.rank,
                                "symbol":   p.symbol,
                                "score":    p.score,
                                "signal":   p.signal,
                                "reason":   p.reason,
                            }
                            for p in picks
                        ],
                    })
            except Exception:
                pass   # never let selector errors kill the sim loop

        # Record transition in LearningAgent replay buffer
        if self._learner is not None:
            try:
                after_state = self._portfolio.get_state()
                last_ts     = self._portfolio.equity_curve.index[-1]
                feat_df     = pd.DataFrame(
                    {"close": self._mda._ohlcv["close"].loc[last_ts]}
                    | {name: df.loc[last_ts]
                       for name, df in self._mda._indicators.items()}
                )
                syms    = self._mda.get_universe()
                enc_s   = LearningAgent.encode_state(feat_df, before_state, syms)
                enc_ns  = LearningAgent.encode_state(feat_df, after_state,  syms)
                reward  = LearningAgent.compute_reward(before_state, after_state)
                # action: use last signal vector from logger (all zeros if unavailable)
                sigs_buf = self._logger._bufs["signals"]
                n = len(syms)
                if sigs_buf and len(sigs_buf) >= n:
                    last_sigs = sigs_buf[-n:]
                    import numpy as _np
                    enc_a = _np.array([row["signal"] for row in last_sigs], dtype=float)
                    if len(enc_a) != n:
                        enc_a = _np.zeros(n)
                else:
                    import numpy as _np
                    enc_a = _np.zeros(n)
                self._learner.record_step(enc_s, enc_a, reward, enc_ns, params={
                    "source": "simulation",
                })
            except Exception:
                pass   # never let learning errors kill the sim loop

    def run_analysis(self, report, current_params: dict | None = None) -> None:
        """Call FinanceAnalystAgent and broadcast results via SSE."""
        try:
            ar = self._analyst.analyze(
                report,
                learning_agent  = self._learner,
                current_params  = current_params or {},
            )
            _broadcast({"type": "analysis", "analysis": ar.to_dict()})
        except Exception as exc:
            _broadcast({"type": "analysis", "analysis": {"error": str(exc)}})


# ── Config + backend helpers ──────────────────────────────────────────────────

def _build_cfg(body: dict) -> RunConfig:
    return RunConfig(
        symbols        = body.get("symbols", DEFAULT_UNIVERSE),
        n_bars         = int(body.get("n_bars", 504)),
        start_date     = body.get("start_date", "2022-01-03"),
        seed           = int(body.get("seed", 42)),
        initial_cash   = float(body.get("initial_cash", 100_000.0)),
        slippage_bps   = float(body.get("slippage_bps", 5.0)),
        commission_bps = float(body.get("commission_bps", 10.0)),
        log_dir        = body.get("log_dir", "logs/web_run"),
        verbose        = False,
    )


def _fetch_to_cache(symbols: list[str], period: str = "2y") -> dict[str, str]:
    """Download symbols from Yahoo Finance and cache as CSV. Returns status per symbol."""
    try:
        import yfinance as yf
    except ImportError:
        return {s: "error: pip install yfinance" for s in symbols}

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}
    for sym in symbols:
        try:
            raw = yf.Ticker(sym).history(period=period, interval="1d", auto_adjust=True)
            if raw.empty:
                results[sym] = "no data returned"
                continue
            raw.columns = [c.lower() for c in raw.columns]
            raw.index   = raw.index.tz_localize(None)
            raw[["open", "high", "low", "close", "volume"]].to_csv(CACHE_DIR / f"{sym}.csv")
            results[sym] = f"{len(raw)} bars cached"
        except Exception as e:
            results[sym] = f"error: {e}"
    return results


def _fetch_to_cache_hourly(symbols: list[str], period: str = "730d") -> dict[str, str]:
    """Download hourly bars from Yahoo Finance and cache as CSV. Returns status per symbol."""
    try:
        import yfinance as yf
    except ImportError:
        return {s: "error: pip install yfinance" for s in symbols}

    CACHE_DIR_1H.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}
    for sym in symbols:
        try:
            raw = yf.Ticker(sym).history(period=period, interval="1h", auto_adjust=True)
            if raw.empty:
                results[sym] = "no data returned"
                continue
            raw.columns = [c.lower() for c in raw.columns]
            if raw.index.tz is not None:
                raw.index = raw.index.tz_localize(None)
            raw[["open", "high", "low", "close", "volume"]].to_csv(CACHE_DIR_1H / f"{sym}.csv")
            results[sym] = f"{len(raw)} hourly bars cached"
        except Exception as e:
            results[sym] = f"error: {e}"
    return results


def _download_bg_hourly(symbols: list[str], period: str) -> None:
    """Download hourly symbols one-by-one in a background thread, broadcasting SSE progress."""
    try:
        import yfinance as yf
    except ImportError:
        _broadcast({"type": "download_complete", "ok": 0, "fail": len(symbols),
                    "error": "yfinance not installed — run: pip install yfinance"})
        return

    CACHE_DIR_1H.mkdir(parents=True, exist_ok=True)
    ok = fail = 0
    for i, sym in enumerate(symbols, 1):
        try:
            raw = yf.Ticker(sym).history(period=period, interval="1h", auto_adjust=True)
            if raw.empty:
                msg = "no data"
                fail += 1
            else:
                raw.columns = [c.lower() for c in raw.columns]
                if raw.index.tz is not None:
                    raw.index = raw.index.tz_localize(None)
                raw[["open", "high", "low", "close", "volume"]].to_csv(CACHE_DIR_1H / f"{sym}.csv")
                msg = f"{len(raw)} hourly bars"
                ok += 1
        except Exception as e:
            msg = f"error: {e}"
            fail += 1
        _broadcast({"type": "download_progress", "symbol": sym, "msg": msg,
                    "done": i, "total": len(symbols)})

    _broadcast({"type": "download_complete", "ok": ok, "fail": fail})


def _download_bg(symbols: list[str], period: str) -> None:
    """Download symbols one-by-one in a background thread, broadcasting SSE progress."""
    try:
        import yfinance as yf
    except ImportError:
        _broadcast({"type": "download_complete", "ok": 0, "fail": len(symbols),
                    "error": "yfinance not installed — run: pip install yfinance"})
        return

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ok = fail = 0
    for i, sym in enumerate(symbols, 1):
        try:
            raw = yf.Ticker(sym).history(period=period, interval="1d", auto_adjust=True)
            if raw.empty:
                msg = "no data"
                fail += 1
            else:
                raw.columns = [c.lower() for c in raw.columns]
                raw.index   = raw.index.tz_localize(None)
                raw[["open", "high", "low", "close", "volume"]].to_csv(CACHE_DIR / f"{sym}.csv")
                msg = f"{len(raw)} bars"
                ok += 1
        except Exception as e:
            msg = f"error: {e}"
            fail += 1
        _broadcast({"type": "download_progress", "symbol": sym, "msg": msg,
                    "done": i, "total": len(symbols)})

    _broadcast({"type": "download_complete", "ok": ok, "fail": fail})


# ── Simulation runners ────────────────────────────────────────────────────────

def _run_backtest(cfg: RunConfig, body: dict) -> None:
    global _running, _mode, _report, _bar, _orch
    with _lock:
        _running = True
        _mode    = "backtest"
        _bar     = 0

    try:
        # Real data: point cfg at the yfinance cache directory
        if body.get("use_real"):
            cfg.data_path = str(CACHE_DIR)
            cfg.data_mode = "per_symbol"

        orch = _StreamingOrchestrator()
        with _lock:
            _orch = orch

        report = orch.run_backtest(cfg)
        rdict  = _report_to_dict(report)
        with _lock:
            _report = rdict
        _broadcast({"type": "complete", "report": rdict})
        orch.run_analysis(report, current_params=vars(cfg))
        # Persist simulation transitions so the learner keeps real-data experience
        _save_learner_buffer()

    except Exception as exc:
        import traceback as _tb
        tb_str = _tb.format_exc()
        _tb.print_exc()
        _broadcast({"type": "error", "message": tb_str})
    finally:
        with _lock:
            _running = False
            _orch    = None


def _run_live(cfg: RunConfig, body: dict) -> None:
    """
    Live paper-trading loop. Runs until stop() is called.

    - Real data (use_real=True): uses YFinanceBackend with loop=True
      which tiles historical data ~100 times (~200 yrs) — never exhausts.
    - Simulated: uses a 50 000-bar GBM path — also never exhausts in practice.
    """
    global _running, _mode, _report, _bar, _orch
    with _lock:
        _running = True
        _mode    = "live"
        _bar     = 0

    try:
        orch = _StreamingOrchestrator()
        with _lock:
            _orch = orch

        # Build agents from cfg (this creates a small GBM backend as placeholder)
        orch._build(cfg)

        # Replace MDA with the correct backend for live mode
        from config.settings import Settings
        settings = Settings(
            initial_cash   = cfg.initial_cash,
            slippage_bps   = cfg.slippage_bps,
            commission_pct = cfg.commission_bps / 10_000,
        )

        if body.get("use_real"):
            backend = YFinanceBackend(
                symbols   = cfg.symbols,
                period    = body.get("period", "2y"),
                cache_dir = str(CACHE_DIR),
                loop      = True,
                loop_reps = 100,   # ~200 years of daily data
                seed      = cfg.seed,
            )
        else:
            backend = SimulatedLiveBackend(
                symbols = cfg.symbols,
                n_bars  = 50_000,   # ~200 trading years — never exhausts
                start   = cfg.start_date,
                seed    = cfg.seed,
            )

        backend.load()
        orch._mda = MarketDataAgent(backend, settings)
        orch._mda.load()

        # Drive the loop directly (same as run_live_paper but never sleeps on empty)
        orch._stop = False
        while not orch._stop:
            if orch._mda.has_next():
                orch._step()
            else:
                time.sleep(cfg.live_bar_interval)

        orch._logger.save()
        _broadcast({"type": "complete", "report": None})
        orch.run_analysis(None, current_params=vars(cfg))
        _save_learner_buffer()

    except Exception as exc:
        import traceback as _tb
        tb_str = _tb.format_exc()
        _tb.print_exc()
        _broadcast({"type": "error", "message": tb_str})
    finally:
        with _lock:
            _running = False
            _orch    = None


def _save_learner_buffer() -> None:
    """Persist the global learner's replay buffer and run offline training after a simulation."""
    global _global_learner
    if _global_learner is None:
        return
    try:
        from agents.teacher_agent import BUFFER_PATH, TRAINING_DIR
        import pickle, json as _json
        BUFFER_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = BUFFER_PATH.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(_global_learner._buffer, f)
        tmp.replace(BUFFER_PATH)
    except Exception:
        pass

    # Run offline training and persist best config when enough data exists
    try:
        from agents.learning_agent import TrainingConfig
        from agents.teacher_agent  import TRAINING_DIR
        import json as _json
        learner = _global_learner
        if len(learner._buffer) >= 50:
            best = learner.train_offline(TrainingConfig(
                param_keys=["sma_short", "sma_long", "rsi_overbought", "rsi_oversold",
                            "max_gap_pct", "min_confidence", "trailing_stop_pct",
                            "max_hold_bars", "breakout_pct", "regime_sensitivity"],
            ))
            if best:
                config_path = TRAINING_DIR / "best_config.json"
                with open(config_path, "w", encoding="utf-8") as f:
                    _json.dump(best, f, indent=2)
                # Close the loop: inject best replay-buffer config into evolution population
                if _global_teacher is not None:
                    try:
                        _global_teacher._evo.inject_config(best)
                    except Exception:
                        pass
    except Exception:
        pass


def _report_to_dict(report) -> dict:
    return {
        "total_return":      report.total_return,
        "annualised_return": report.annualised_return,
        "sharpe_ratio":      report.sharpe_ratio,
        "max_drawdown":      report.max_drawdown,
        "win_rate":          report.win_rate,
        "num_trades":        report.num_trades,
        "avg_holding_days":  report.avg_holding_days,
        "computed_at":       report.computed_at,
    }


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index() -> Response:
    return render_template("index.html")


@app.route("/stream")
def stream() -> Response:
    q: queue.Queue = queue.Queue(maxsize=500)
    with _lock:
        _clients.append(q)

    def generate() -> Generator[str, None, None]:
        try:
            while True:
                try:
                    msg = q.get(timeout=25)
                    yield f"data: {msg}\n\n"
                except queue.Empty:
                    yield ": keep-alive\n\n"
        except GeneratorExit:
            pass
        finally:
            with _lock:
                try: _clients.remove(q)
                except ValueError: pass

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _stop_and_wait(timeout: float = 5.0) -> None:
    """Stop any running simulation and block until it clears (max timeout seconds)."""
    global _running, _orch
    with _lock:
        orch    = _orch
        running = _running
    if running and orch is not None:
        orch.stop()
    deadline = time.time() + timeout
    while time.time() < deadline:
        with _lock:
            if not _running:
                return
        time.sleep(0.05)
    # Force-clear state if it still hasn't stopped
    with _lock:
        _running = False
        _orch    = None


@app.route("/run/backtest", methods=["POST"])
def start_backtest() -> Response:
    _stop_and_wait()
    body = request.get_json(silent=True) or {}
    cfg  = _build_cfg(body)
    threading.Thread(target=_run_backtest, args=(cfg, body), daemon=True).start()
    return jsonify({"started": True, "mode": "backtest"})


@app.route("/run/live", methods=["POST"])
def start_live() -> Response:
    _stop_and_wait()
    body = request.get_json(silent=True) or {}
    cfg  = _build_cfg(body)
    cfg.live_bar_interval = float(body.get("live_bar_interval", 0.05))
    threading.Thread(target=_run_live, args=(cfg, body), daemon=True).start()
    return jsonify({"started": True, "mode": "live"})


@app.route("/run/stop", methods=["POST"])
def stop_run() -> Response:
    with _lock:
        orch    = _orch
        running = _running
    if not running or orch is None:
        return jsonify({"stopped": False, "reason": "nothing running"})
    orch.stop()
    return jsonify({"stopped": True})


@app.route("/run/status")
def run_status() -> Response:
    with _lock:
        return jsonify({"running": _running, "bar": _bar, "mode": _mode})


@app.route("/run/report")
def run_report() -> Response:
    with _lock:
        report = _report
    if report is None:
        return jsonify({"error": "no report available yet"}), 404
    return jsonify(report)


@app.route("/data/fetch", methods=["POST"])
def data_fetch() -> Response:
    """Download and cache symbols from Yahoo Finance."""
    body    = request.get_json(silent=True) or {}
    symbols = body.get("symbols", [])
    period  = body.get("period", "2y")
    if not symbols:
        return jsonify({"error": "provide a symbols list"}), 400
    results = _fetch_to_cache(symbols, period)
    return jsonify(results)


@app.route("/data/fetch-all", methods=["POST"])
def data_fetch_all() -> Response:
    """Start a background download of all symbols, streaming progress via SSE."""
    body    = request.get_json(silent=True) or {}
    symbols = body.get("symbols", DEFAULT_UNIVERSE)
    period  = body.get("period", "2y")
    threading.Thread(target=_download_bg, args=(symbols, period), daemon=True).start()
    return jsonify({"started": True, "total": len(symbols)})


@app.route("/data/cached")
def data_cached() -> Response:
    """List symbols already downloaded to the local cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    syms = [f.stem for f in sorted(CACHE_DIR.glob("*.csv"))]
    return jsonify(syms)


@app.route("/data/fetch_intraday", methods=["POST"])
def data_fetch_intraday() -> Response:
    """Download and cache hourly bars from Yahoo Finance."""
    body    = request.get_json(silent=True) or {}
    symbols = body.get("symbols", [])
    period  = body.get("period", "730d")
    if not symbols:
        return jsonify({"error": "provide a symbols list"}), 400
    results = _fetch_to_cache_hourly(symbols, period)
    return jsonify(results)


@app.route("/data/fetch_intraday_all", methods=["POST"])
def data_fetch_intraday_all() -> Response:
    """Start a background download of all universe symbols as hourly bars."""
    body    = request.get_json(silent=True) or {}
    symbols = body.get("symbols", DEFAULT_UNIVERSE)
    period  = body.get("period", "730d")
    threading.Thread(target=_download_bg_hourly, args=(symbols, period), daemon=True).start()
    return jsonify({"started": True, "total": len(symbols)})


@app.route("/data/cached_intraday")
def data_cached_intraday() -> Response:
    """List symbols with cached hourly data."""
    CACHE_DIR_1H.mkdir(parents=True, exist_ok=True)
    syms = [f.stem for f in sorted(CACHE_DIR_1H.glob("*.csv"))]
    return jsonify(syms)


# ── Teacher routes ────────────────────────────────────────────────────────────

@app.route("/train/start", methods=["POST"])
def train_start() -> Response:
    """Start the TeacherAgent training loop."""
    global _global_teacher
    learner = _get_or_create_learner()

    # Load any previously saved buffer from disk
    if _global_teacher is None:
        _global_teacher = TeacherAgent(
            symbols      = DEFAULT_UNIVERSE,
            learner      = learner,
            analyst      = _analyst_inst,
            broadcast_fn = _broadcast,
        )
        _global_teacher.load_buffer()
    _global_teacher._data_mode = _data_mode   # apply persisted mode

    if _global_teacher.is_running():
        return jsonify({"started": False, "reason": "already running"})

    _global_teacher.start()

    # Push weak scenarios from memory report to teacher for retry focus
    try:
        report = _memory_analyst.analyze()
        if report.worst_scenarios and _global_teacher:
            # Boost weights for weak scenario types
            from agents.teacher_agent import ScenarioType
            for sc_name in report.worst_scenarios:
                try:
                    st = ScenarioType(sc_name)
                    _global_teacher._weights[st] = min(
                        _global_teacher._weights.get(st, 1.0) * 1.5, 10.0
                    )
                except ValueError:
                    pass
    except Exception:
        pass

    return jsonify({"started": True, "buffer_size": len(learner._buffer)})


@app.route("/train/stop", methods=["POST"])
def train_stop() -> Response:
    """Stop the TeacherAgent training loop."""
    global _global_teacher
    if _global_teacher is None or not _global_teacher.is_running():
        return jsonify({"stopped": False, "reason": "not running"})
    _global_teacher.stop()
    return jsonify({"stopped": True})


@app.route("/memory/report")
def memory_report() -> Response:
    """MemoryAnalystAgent full diagnostic report."""
    global _memory_analyst
    report = _memory_analyst.analyze()
    return jsonify(report.to_dict())


@app.route("/train/status")
def train_status() -> Response:
    """Current training stats."""
    global _global_teacher, _policy_mode
    if _global_teacher is None:
        learner = _get_or_create_learner()
        return jsonify({
            "running":       False,
            "episode":       0,
            "buffer_size":   len(learner._buffer),
            "best_grade":    "F",
            "last_grade":    "F",
            "current_scene": "",
            "total_fills":   0,
            "policy_mode":   _policy_mode,
        })
    s = _global_teacher.status()
    s["policy_mode"] = _policy_mode
    return jsonify(s)


@app.route("/train/log")
def train_log() -> Response:
    """Return the last N training episode log entries."""
    from agents.teacher_agent import LOG_PATH
    n = int(request.args.get("n", 50))
    if not LOG_PATH.exists():
        return jsonify([])
    lines = LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
    entries = []
    for line in lines[-n:]:
        try:
            entries.append(json.loads(line))
        except Exception:
            pass
    return jsonify(entries)


# ── Command terminal ─────────────────────────────────────────────────────────

# Tracks the active training universe (may differ from DEFAULT_UNIVERSE)
_active_universe: list[str] = list(DEFAULT_UNIVERSE)

# Stable large-cap group (first 20 in DEFAULT_UNIVERSE)
_STABLE_GROUP = DEFAULT_UNIVERSE[:20]
# High-volatility / meme group (last 20)
_MEME_GROUP   = DEFAULT_UNIVERSE[20:]


def _compute_volatilities() -> dict[str, float]:
    """Return {symbol: daily_return_std} for every CSV in the cache dir."""
    result: dict[str, float] = {}
    for csv_path in CACHE_DIR.glob("*.csv"):
        sym = csv_path.stem
        if sym == "BTC-USD":
            continue
        try:
            df = pd.read_csv(csv_path, usecols=["Date", "close"], index_col="Date")
            result[sym] = float(df["close"].pct_change().dropna().std())
        except Exception:
            pass
    return result


def _pick_universe(n: int, mode: str = "volatile") -> list[str]:
    """
    Pick n symbols from the cached CSV files.

    mode='volatile'  — top n by daily return std
    mode='diverse'   — n//2 from stable group + n//2 from meme group,
                       each sorted by volatility
    """
    vols = _compute_volatilities()
    if mode == "diverse":
        half = n // 2
        stable_sorted = sorted(
            [s for s in _STABLE_GROUP if s in vols],
            key=lambda s: vols[s], reverse=True
        )[:half]
        meme_sorted = sorted(
            [s for s in _MEME_GROUP if s in vols],
            key=lambda s: vols[s], reverse=True
        )[:n - half]
        selected = stable_sorted + meme_sorted
    else:
        selected = sorted(vols.keys(), key=lambda s: vols[s], reverse=True)[:n]
    return selected


_CMD_HELP = """\
Available commands:
  help                        — show this message
  status                      — training status
  start                       — start training
  stop                        — stop training
  universe list               — show active symbols
  universe set <n>            — pick top n most volatile symbols
  universe set <n> diverse    — pick n/2 stable + n/2 meme by volatility
  universe reset              — restore full 40-symbol universe
  mode [daily|hourly|both]    — switch real-episode data timeframe
  fetch intraday              — download hourly bars for active universe
  fetch intraday status       — count cached hourly CSVs
  sb3 train [steps]           — start PPO background training (default 100k steps)
  sb3 stop                    — stop PPO training
  sb3 status                  — show PPO training progress
  sb3 activate                — inject trained PPO model into teacher
  sb3 deactivate              — revert teacher to classic signal agent
  sb3 bc_init                 — install BC-cloned model as PPO starting checkpoint
  sb3 bc_status               — show BC pipeline file status"""


@app.route("/cmd", methods=["POST"])
def run_command() -> Response:
    global _global_teacher, _global_learner, _active_universe, _data_mode, _sb3_trainer, _policy_mode
    body = request.get_json(force=True)
    raw  = body.get("command", "").strip()
    cmd  = raw.lower()
    parts = cmd.split()

    if not parts:
        return jsonify({"output": ""})

    # ── help ──────────────────────────────────────────────────────────────────
    if parts[0] == "help":
        return jsonify({"output": _CMD_HELP})

    # ── status ────────────────────────────────────────────────────────────────
    if parts[0] == "status":
        if _global_teacher is None:
            return jsonify({"output": "no teacher initialised — press Start first"})
        s = _global_teacher.status()
        lines = [
            f"running  : {s['running']}",
            f"episode  : {s['episode']}",
            f"last grade: {s['last_grade']}   best: {s['best_grade']}",
            f"score    : {s['overall_score']}",
            f"buffer   : {s['buffer_size']}",
            f"universe : {len(_active_universe)} symbols",
        ]
        return jsonify({"output": "\n".join(lines)})

    # ── start / stop ──────────────────────────────────────────────────────────
    if parts[0] == "start":
        if _global_teacher and _global_teacher.is_running():
            return jsonify({"output": "already running"})
        if _global_teacher is None:
            learner = _get_or_create_learner()
            _global_teacher = TeacherAgent(
                symbols      = _active_universe,
                learner      = learner,
                analyst      = _analyst_inst,
                broadcast_fn = _broadcast,
            )
            _global_teacher.load_buffer()
        _global_teacher._data_mode = _data_mode   # apply persisted mode
        _global_teacher.start()
        return jsonify({"output": f"training started ({len(_active_universe)} symbols)"})

    if parts[0] == "stop":
        if _global_teacher is None or not _global_teacher.is_running():
            return jsonify({"output": "not running"})
        _global_teacher.stop()
        return jsonify({"output": "training stopped"})

    # ── universe ──────────────────────────────────────────────────────────────
    if parts[0] == "universe":
        if len(parts) < 2:
            return jsonify({"output": "usage: universe list | set <n> [diverse] | reset"})

        sub = parts[1]

        if sub == "list":
            syms = _active_universe
            lines = [f"active universe: {len(syms)} symbols"]
            for i in range(0, len(syms), 8):
                lines.append("  " + "  ".join(syms[i:i+8]))
            return jsonify({"output": "\n".join(lines)})

        if sub == "reset":
            _active_universe = list(DEFAULT_UNIVERSE)
            if _global_teacher is not None:
                _global_teacher._symbols = _active_universe
            return jsonify({"output": f"universe reset to {len(_active_universe)} symbols"})

        if sub == "set":
            if len(parts) < 3:
                return jsonify({"output": "usage: universe set <n> [diverse]"})
            try:
                n = int(parts[2])
            except ValueError:
                return jsonify({"output": f"invalid number: {parts[2]}"})
            if n < 2 or n > 100:
                return jsonify({"output": "n must be between 2 and 100"})
            mode = "diverse" if len(parts) > 3 and parts[3] == "diverse" else "volatile"
            selected = _pick_universe(n, mode)
            if not selected:
                return jsonify({"output": "no CSV data found to compute volatility"})
            _active_universe = selected
            # Update live teacher in-place (no restart needed)
            if _global_teacher is not None:
                _global_teacher._symbols = _active_universe
            vols = _compute_volatilities()
            lines = [f"universe set to {len(selected)} symbols (mode={mode}):"]
            for i in range(0, len(selected), 8):
                lines.append("  " + "  ".join(selected[i:i+8]))
            lines.append(f"\nvolatility range: {min(vols[s] for s in selected):.4f} – {max(vols[s] for s in selected):.4f} daily std")
            if _global_teacher and _global_teacher.is_running():
                lines.append("(applied live — takes effect on next episode)")
            else:
                lines.append("(start training to apply)")
            return jsonify({"output": "\n".join(lines)})

        return jsonify({"output": f"unknown universe subcommand: {sub}"})

    # ── mode ──────────────────────────────────────────────────────────────────
    if parts[0] == "mode":
        if len(parts) < 2:
            current = _global_teacher._data_mode if _global_teacher else _data_mode
            return jsonify({"output": f"current mode: {current}\nusage: mode daily | hourly | both"})
        new_mode = parts[1]
        if new_mode not in ("daily", "hourly", "both"):
            return jsonify({"output": f"unknown mode: {new_mode}  (use: daily | hourly | both)"})
        if new_mode in ("hourly", "both"):
            cached = list(CACHE_DIR_1H.glob("*.csv")) if CACHE_DIR_1H.exists() else []
            if not cached:
                return jsonify({"output": "no hourly data cached — run: fetch intraday"})
        _data_mode = new_mode   # persist globally so it survives teacher restarts
        if _global_teacher is not None:
            _global_teacher._data_mode = new_mode
        live = " (applied live)" if _global_teacher and _global_teacher.is_running() else ""
        return jsonify({"output": f"data mode -> {new_mode}{live}"})

    # ── fetch ─────────────────────────────────────────────────────────────────
    if parts[0] == "fetch":
        if len(parts) < 2 or parts[1] != "intraday":
            return jsonify({"output": "usage: fetch intraday [status]"})
        if len(parts) >= 3 and parts[2] == "status":
            cached = list(CACHE_DIR_1H.glob("*.csv")) if CACHE_DIR_1H.exists() else []
            return jsonify({"output": f"hourly cache: {len(cached)} symbols"})
        # Kick off background download for the active universe
        syms = list(_active_universe)
        threading.Thread(target=_download_bg_hourly, args=(syms, "730d"), daemon=True).start()
        return jsonify({"output": f"downloading hourly bars for {len(syms)} symbols — check log for progress"})

    # ── sb3 ───────────────────────────────────────────────────────────────────
    if parts[0] == "sb3":
        if len(parts) < 2:
            return jsonify({"output": "usage: sb3 train [steps] | stop | status | activate | deactivate"})

        sub = parts[1]

        if sub == "train":
            # Ensure learner exists
            learner = _get_or_create_learner()
            # Create trainer lazily
            if _sb3_trainer is None:
                from agents.sb3_agent import SB3Trainer
                import os
                _n_envs = int(os.environ.get("PPO_N_ENVS", "4"))
                _sb3_trainer = SB3Trainer(
                    symbols       = _active_universe,
                    learner       = learner,
                    broadcast_fn  = _broadcast,
                    total_steps   = 100_000,
                    use_real_data = True,
                    use_hourly    = (_data_mode in ("hourly", "both")),
                    n_envs        = _n_envs,
                )
            # Parse optional step count
            steps = None
            if len(parts) >= 3:
                try:
                    steps = int(parts[2])
                except ValueError:
                    return jsonify({"output": f"invalid step count: {parts[2]}"})
            if not _sb3_trainer.start(total_steps=steps):
                return jsonify({"output": "PPO training already running"})
            n = steps or 100_000
            return jsonify({"output": f"PPO training started — {n:,} steps target\nWatch the log for sb3_progress events."})

        if sub == "stop":
            if _sb3_trainer is None or not _sb3_trainer.is_training():
                return jsonify({"output": "PPO training not running"})
            _sb3_trainer.stop()
            return jsonify({"output": "PPO training stop signal sent"})

        if sub == "status":
            if _sb3_trainer is None:
                return jsonify({"output": "PPO trainer not initialised — run: sb3 train"})
            s = _sb3_trainer.status()
            lines = [
                f"training     : {s['training']}",
                f"parallel envs: {s['n_envs']}",
                f"steps done   : {s['steps_done']:,} / {s['total_steps']:,}  ({s['pct_done']}%)",
                f"best reward  : {s['best_mean_reward']}",
                f"model saved  : {s['model_exists']}",
            ]
            if s["error"]:
                lines.append(f"error: {s['error'][:200]}")
            return jsonify({"output": "\n".join(lines)})

        if sub == "activate":
            # Create trainer lazily so saved model can be loaded after server restart
            if _sb3_trainer is None:
                learner = _get_or_create_learner()
                from agents.sb3_agent import SB3Trainer
                import os
                _n_envs = int(os.environ.get("PPO_N_ENVS", "4"))
                _sb3_trainer = SB3Trainer(
                    symbols       = _active_universe,
                    learner       = learner,
                    broadcast_fn  = _broadcast,
                    use_real_data = True,
                    use_hourly    = (_data_mode in ("hourly", "both")),
                    n_envs        = _n_envs,
                )
            policy = _sb3_trainer.load_best_model()
            if policy is None:
                return jsonify({"output": "no model saved yet — wait for a checkpoint"})
            if _global_teacher is None:
                return jsonify({"output": "teacher not running — press Start first"})
            _global_teacher._sb3_policy = policy
            _policy_mode = "PPO"
            return jsonify({"output": "PPO model activated — teacher now uses PPO policy for signals"})

        if sub == "deactivate":
            if _global_teacher is None:
                return jsonify({"output": "teacher not running"})
            _global_teacher._sb3_policy = None
            _policy_mode = "GA"
            return jsonify({"output": "PPO policy deactivated — teacher back to classic signal agent"})

        if sub == "bc_init":
            # Install the behavior-cloned model as the starting checkpoint for PPO.
            # Requires that scripts/bc_pipeline.py train was run successfully first.
            import shutil
            from pathlib import Path
            bc_src = Path("data/training/sb3_model/bc_init.zip")
            bc_dst = Path("data/training/sb3_model/best_model.zip")
            if not bc_src.exists():
                return jsonify({"output":
                    "no bc_init.zip found — run `python scripts/bc_pipeline.py all` first"})
            # Backup current best_model if it exists
            if bc_dst.exists():
                backup = Path(f"data/training/sb3_model/best_model_backup_{int(time.time())}.zip")
                shutil.copy(bc_dst, backup)
            shutil.copy(bc_src, bc_dst)
            # Write marker so sb3_agent.py knows this is a BC-derived model
            # and applies gentle hyperparameters on all future resumes.
            marker = Path("data/training/sb3_model/.bc_mode")
            marker.write_text("bc")
            # Reset trainer so next sb3 train loads the new checkpoint
            if _sb3_trainer is not None and _sb3_trainer.is_training():
                return jsonify({"output":
                    "stop current training first with `sb3 stop`"})
            _sb3_trainer = None
            return jsonify({"output":
                "BC-initialized model installed as checkpoint (BC mode marker set). "
                "Now run `sb3 train <steps>` to fine-tune with PPO."})

        if sub == "bc_status":
            from pathlib import Path
            bc_src  = Path("data/training/sb3_model/bc_init.zip")
            demos   = Path("data/training/bc_demonstrations.npz")
            best    = Path("data/training/sb3_model/best_model.zip")
            lines = [
                f"demonstrations    : {'yes' if demos.exists() else 'NO'}  ({demos})",
                f"bc_init.zip       : {'yes' if bc_src.exists() else 'NO'}  ({bc_src})",
                f"best_model.zip    : {'yes' if best.exists() else 'NO'}  ({best})",
            ]
            if demos.exists():
                import numpy as _np
                d = _np.load(demos)
                lines.append(f"demo obs shape    : {d['obs'].shape}")
                lines.append(f"demo action shape : {d['action'].shape}")
            return jsonify({"output": "\n".join(lines)})

        return jsonify({"output": f"unknown sb3 subcommand: {sub}"})

    return jsonify({"output": f"unknown command: {parts[0]}  (type 'help')"})


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # FAIL CLOSED on the network bind too (audit C5):
    #   • With a token  → honour DASHBOARD_HOST (default 0.0.0.0 so it's reachable).
    #   • Without one    → IGNORE DASHBOARD_HOST entirely and pin to 127.0.0.1, so an
    #     unauthenticated instance can never land on 0.0.0.0. (Even if it somehow did,
    #     before_request still refuses every control/command/SSE endpoint with 503.)
    _token = _configured_token()
    if _token:
        host = os.environ.get("DASHBOARD_HOST") or "0.0.0.0"
    else:
        host = "127.0.0.1"
        _wanted = (os.environ.get("DASHBOARD_HOST") or "").strip()
        if _wanted and _wanted not in ("127.0.0.1", "localhost"):
            print(f"WARNING: DASHBOARD_HOST={_wanted} ignored — refusing to bind a "
                  f"public interface without DASHBOARD_TOKEN. Forcing 127.0.0.1.")
        print("WARNING: DASHBOARD_TOKEN is not set — control/command endpoints are "
              "DISABLED and the server is bound to localhost only. "
              "Set DASHBOARD_TOKEN to enable full functionality.")
    print(f"Paper Trader dashboard: http://127.0.0.1:5000  (host={host})")
    app.run(debug=False, threaded=True, port=5000, host=host)
