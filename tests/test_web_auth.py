"""Regression tests for audit C5 (2026-06-15): the Flask web dashboard
(``web/app.py``) authenticated OPT-OUT and failed OPEN.

The old gate let an empty ``DASHBOARD_TOKEN`` disable authentication entirely
while ``DASHBOARD_HOST`` could still widen the bind to ``0.0.0.0`` — that put a
fully-controllable, unauthenticated instance (start/stop training, data fetch,
and an arbitrary ``/cmd`` control terminal that drives SB3/teacher commands) on
the public internet. That is a remote-code-execution surface.

These tests pin the fixed, FAIL-CLOSED contract:

  * No token configured → mutating/control endpoints and the ``/cmd`` terminal are
    UNREACHABLE (503), never executed; read-only status views still work.
  * Token configured → control endpoints require the token: 401 when missing/blank,
    403 when wrong, success only with the exact token (constant-time compare).
  * ``/cmd`` is OFF by default even WITH a valid token: it also needs the explicit
    ``DASHBOARD_ENABLE_CMD=1`` opt-in, else 403.

Config is read per-request from the environment, so ``monkeypatch.setenv`` /
``delenv`` toggles behaviour without re-importing the module.

They are written to FAIL on the pre-fix code (which returned 200 / executed the
endpoint with no token) and PASS after the fail-closed fix.
"""
from __future__ import annotations

import json

import pytest

from web import app as webapp


# ── Fixtures ──────────────────────────────────────────────────────────────────

TOKEN = "s3cret-test-token"


@pytest.fixture
def client():
    webapp.app.config["TESTING"] = True
    return webapp.app.test_client()


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Start every test from a known-empty auth environment."""
    monkeypatch.delenv("DASHBOARD_TOKEN", raising=False)
    monkeypatch.delenv("DASHBOARD_ENABLE_CMD", raising=False)
    monkeypatch.delenv("DASHBOARD_HOST", raising=False)
    yield


# ── No token configured → FAIL CLOSED ─────────────────────────────────────────

def test_control_endpoint_unreachable_without_token(client):
    """A mutating/control endpoint must be refused (503) — NOT executed — when no
    DASHBOARD_TOKEN is configured. /run/stop returns clean JSON when it actually
    runs, so a 200 here would prove the control surface was reachable."""
    resp = client.post("/run/stop")
    assert resp.status_code == 503, (
        "control endpoint reachable without a token — fail-OPEN regression"
    )
    # And it must not have executed: no 'stopped' JSON payload leaked.
    assert b"stopped" not in resp.data


def test_data_fetch_endpoint_unreachable_without_token(client):
    """The data-download control endpoint must also fail closed (503)."""
    resp = client.post("/data/fetch", json={"symbols": ["AAPL"]})
    assert resp.status_code == 503


def test_sse_stream_unreachable_without_token(client):
    """The SSE stream is a live control channel and must fail closed too."""
    resp = client.get("/stream")
    assert resp.status_code == 503


def test_cmd_terminal_unreachable_without_token(client):
    """The /cmd command terminal must be refused without a token and must NOT
    execute the command (no command 'output' field in the body)."""
    resp = client.post("/cmd", json={"command": "status"})
    assert resp.status_code in (403, 503), "cmd terminal reachable unauthenticated"
    assert b"output" not in resp.data, "cmd terminal executed without auth"


def test_readonly_status_still_works_without_token(client):
    """Read-only viewing on localhost may remain open: /run/status returns 200
    and its expected JSON shape even with no token configured."""
    resp = client.get("/run/status")
    assert resp.status_code == 200
    body = resp.get_json()
    assert set(body) == {"running", "bar", "mode"}
    assert body["running"] is False


# ── Token configured → enforce on every control endpoint ──────────────────────

def test_control_endpoint_401_without_credential(client, monkeypatch):
    """With a token set, a control request that carries NO credential → 401."""
    monkeypatch.setenv("DASHBOARD_TOKEN", TOKEN)
    resp = client.post("/run/stop")
    assert resp.status_code == 401


def test_control_endpoint_403_with_wrong_token(client, monkeypatch):
    """A control request with the WRONG token → 403."""
    monkeypatch.setenv("DASHBOARD_TOKEN", TOKEN)
    resp = client.post("/run/stop", headers={"X-Auth-Token": "not-the-token"})
    assert resp.status_code == 403


def test_control_endpoint_200_with_correct_token(client, monkeypatch):
    """The exact token grants access; the endpoint executes and returns its JSON."""
    monkeypatch.setenv("DASHBOARD_TOKEN", TOKEN)
    resp = client.post("/run/stop", headers={"X-Auth-Token": TOKEN})
    assert resp.status_code == 200
    body = resp.get_json()
    assert "stopped" in body   # endpoint actually ran


def test_control_endpoint_accepts_bearer_header(client, monkeypatch):
    """Authorization: Bearer <token> is an accepted transport."""
    monkeypatch.setenv("DASHBOARD_TOKEN", TOKEN)
    resp = client.post("/run/stop", headers={"Authorization": f"Bearer {TOKEN}"})
    assert resp.status_code == 200


def test_control_endpoint_accepts_query_token_and_sets_cookie(client, monkeypatch):
    """A valid ?token= is accepted and promoted to an HttpOnly same-site cookie so
    subsequent SSE/fetch calls authenticate transparently."""
    monkeypatch.setenv("DASHBOARD_TOKEN", TOKEN)
    resp = client.post(f"/run/stop?token={TOKEN}")
    assert resp.status_code == 200
    set_cookie = resp.headers.get("Set-Cookie", "")
    assert "pt_auth" in set_cookie
    assert "HttpOnly" in set_cookie


def test_sse_stream_403_with_wrong_token(client, monkeypatch):
    """The SSE stream is gated by the same token check."""
    monkeypatch.setenv("DASHBOARD_TOKEN", TOKEN)
    resp = client.get("/stream", headers={"X-Auth-Token": "wrong"})
    assert resp.status_code == 403


# ── /cmd: needs BOTH a valid token AND the explicit enable-flag ───────────────

def test_cmd_forbidden_with_token_but_flag_off(client, monkeypatch):
    """Even with a VALID token, /cmd stays disabled unless DASHBOARD_ENABLE_CMD is
    set. It must return 403 and must not execute the command."""
    monkeypatch.setenv("DASHBOARD_TOKEN", TOKEN)
    # DASHBOARD_ENABLE_CMD deliberately unset.
    resp = client.post("/cmd", json={"command": "status"},
                       headers={"X-Auth-Token": TOKEN})
    assert resp.status_code == 403
    assert b"output" not in resp.data, "cmd executed despite enable-flag being off"


def test_cmd_401_without_token_even_when_flag_on(client, monkeypatch):
    """The enable-flag alone must not bypass auth: with the flag on but NO token
    supplied (token configured), /cmd → 401."""
    monkeypatch.setenv("DASHBOARD_TOKEN", TOKEN)
    monkeypatch.setenv("DASHBOARD_ENABLE_CMD", "1")
    resp = client.post("/cmd", json={"command": "status"})
    assert resp.status_code == 401
    assert b"output" not in resp.data


def test_cmd_unreachable_when_flag_on_but_no_token_configured(client, monkeypatch):
    """The enable-flag must never re-open /cmd while DASHBOARD_TOKEN is unset:
    fail-closed 503, command not executed."""
    monkeypatch.setenv("DASHBOARD_ENABLE_CMD", "1")
    resp = client.post("/cmd", json={"command": "status"})
    assert resp.status_code == 503
    assert b"output" not in resp.data


def test_cmd_runs_with_token_and_flag(client, monkeypatch):
    """With BOTH a valid token AND DASHBOARD_ENABLE_CMD=1, /cmd executes. The
    'help' command is read-only and has no side effects on global state."""
    monkeypatch.setenv("DASHBOARD_TOKEN", TOKEN)
    monkeypatch.setenv("DASHBOARD_ENABLE_CMD", "1")
    resp = client.post("/cmd", json={"command": "help"},
                       headers={"X-Auth-Token": TOKEN})
    assert resp.status_code == 200
    body = resp.get_json()
    assert "output" in body
    assert "Available commands" in body["output"]
