#!/usr/bin/env python3
"""Cost-accounting tests for the Session Browser: the usage_events ledger, the cost
provenance columns on `sessions`, and the migration that labels costs written before
either existed. Runs standalone (no pytest):

    .venv/bin/python tests/test_usage.py

Fully isolated: every database here is a temp file, built either by migrate() or by
hand in the old v2 shape; the suite never touches ~/.session-browser. Each test runs in
its own try/except so one failure doesn't hide the rest; the process exits nonzero if
any test failed.
"""
from __future__ import annotations

import sqlite3
import sys
import tempfile
from importlib import util as _ilu
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

import costs  # noqa: E402
import indexer  # noqa: E402
from usage import UsageEvent  # noqa: E402


def _load_script(name: str):
    """Import a hyphen-named script module from scripts/."""
    spec = _ilu.spec_from_file_location(name.replace("-", "_"), _REPO / "scripts" / f"{name}.py")
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


migrate = _load_script("migrate-db").migrate


def _temp_db() -> sqlite3.Connection:
    """A migrated, empty registry in a temp file — never the user's real DB. Each one
    gets a private directory: pricing keeps its lock files beside the registry
    (price-locks/), and a directory shared between runs would let them collide."""
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False, dir=tempfile.mkdtemp())
    conn = indexer.connect(tmp.name)
    migrate(conn)
    return conn


# The `sessions` table exactly as schema v2 left it: the base columns, then every
# additive column up to archived_at, in that order. Frozen here on purpose — it is the
# shape of a registry on a laptop that has not pulled v3 yet, so it must not follow
# migrate-db.py as that file grows. The other v2 tables are unchanged by v3 and are
# created by migrate() itself.
_V2_SESSIONS_DDL = """
CREATE TABLE sessions (
    session_id TEXT PRIMARY KEY, project_path TEXT, cwd TEXT, folder_name TEXT,
    start_time TEXT, last_activity TEXT, first_message TEXT, summary TEXT,
    topics TEXT, session_type TEXT, outcome TEXT, turn_count INTEGER DEFAULT 0,
    title TEXT, input_tokens INTEGER, output_tokens INTEGER, cache_read_tokens INTEGER,
    cache_write_tokens INTEGER, model_used TEXT, models_used TEXT,
    cli_source TEXT NOT NULL DEFAULT 'claude', cli_version TEXT,
    archived INTEGER NOT NULL DEFAULT 0, notes TEXT, end_logged_at TIMESTAMP,
    cost_usd REAL, enriched_at TIMESTAMP, reasoning_path TEXT,
    archived_reason TEXT, archived_at TIMESTAMP
);
"""


def _v2_db_with_row(session_id: str = "s1", cost_usd: float | None = None,
                    cli_source: str = "claude") -> sqlite3.Connection:
    """A registry in the v2 shape holding one session row, stamped user_version=2.

    A plain sqlite3 connection, not indexer.connect(): connect() would see the old
    version stamp and migrate straight away, and the tests need to call migrate()
    themselves to watch what it does to existing rows.
    """
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    conn = sqlite3.connect(tmp.name)
    conn.executescript(_V2_SESSIONS_DDL)
    conn.execute("INSERT INTO sessions (session_id, cli_source, cost_usd) VALUES (?, ?, ?)",
                 (session_id, cli_source, cost_usd))
    conn.execute("PRAGMA user_version = 2")
    conn.commit()
    return conn


def test_schema_v3_tables_and_columns():
    conn = _temp_db()
    cols = {r[1] for r in conn.execute("PRAGMA table_info(sessions)")}
    assert {"cache_write_1h_tokens", "cost_billed_usd", "cost_basis", "cost_complete",
            "price_version", "premium_requests", "cost_computed_at"} <= cols, cols
    ev = {r[1] for r in conn.execute("PRAGMA table_info(usage_events)")}
    assert {"event_id", "cache_write_5m_tokens", "cache_write_1h_tokens",
            "list_usd", "source_usd", "is_aggregate"} <= ev, ev
    assert "billed_complete" in cols, cols                       # schema v4
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 4
    print("  ok  schema v3+v4: usage_events table, cost provenance columns, user_version=4")


def test_migration_marks_existing_costs_legacy():
    conn = _v2_db_with_row(session_id="s1", cost_usd=6013.52)
    migrate(conn)
    migrate(conn)  # idempotent: a second run changes nothing
    row = conn.execute("SELECT cost_usd, cost_basis, cost_complete FROM sessions").fetchone()
    assert row == (6013.52, "legacy", 0), row
    print("  ok  v2 -> v3: an existing Claude cost is kept and labelled legacy/incomplete")


def test_migration_keeps_opencode_recorded_cost():
    conn = _v2_db_with_row(session_id="o1", cost_usd=0.0185, cli_source="opencode")
    migrate(conn)
    migrate(conn)
    row = conn.execute(
        "SELECT cost_usd, cost_billed_usd, cost_basis, cost_complete FROM sessions").fetchone()
    assert row == (0.0185, 0.0185, "source", 1), row
    print("  ok  v2 -> v3: an OpenCode-recorded cost is kept as the billed, complete figure")


def test_migration_labels_only_unlabelled_priced_rows():
    """The backfill's filter (cost_usd IS NOT NULL AND cost_basis IS NULL) is what keeps
    it additive: a session never priced stays unlabelled, and a basis a later pass wrote
    survives every re-run of migrate()."""
    conn = _v2_db_with_row(session_id="s1", cost_usd=None)
    migrate(conn)
    row = conn.execute("SELECT cost_basis, cost_complete FROM sessions").fetchone()
    assert row == (None, None), row
    conn.execute("UPDATE sessions SET cost_usd = 1.5, cost_basis = 'list-price', "
                 "cost_complete = 1")
    conn.commit()
    migrate(conn)
    row = conn.execute("SELECT cost_usd, cost_basis, cost_complete FROM sessions").fetchone()
    assert row == (1.5, "list-price", 1), row
    print("  ok  v2 -> v3: unpriced rows and already-labelled rows are left alone")


# --- pricing one usage event ------------------------------------------------------
M = 1_000_000


def _ev(model, **kw):
    """One Claude usage event on 2026-11-29; keyword arguments set its token counts."""
    kw.setdefault("ts", "2026-11-29T10:00:00Z")
    return UsageEvent(event_id="e", session_id="s", cli_source="claude", model=model, **kw)


def _two_row_pricing() -> dict:
    """A hand-made table: model "x-1" whose output price rose from $10 to $20 per
    million on 2026-09-01. Passed straight to price_event, so the real pricing.json is
    not involved."""
    row = {"input": 1, "cache_write_5m": 1, "cache_write_1h": 1, "cache_read": 1}
    return {"version": "test", "modifiers": {},
            "models": [{"ids": ["x-1"], "data_residency": False, "prices": [
                # Deliberately out of date order: the row in force is chosen by date,
                # not by position in the list.
                {"from": "2026-09-01", "output": 20, **row},
                {"from": "2026-01-01", "output": 10, **row}]}]}


def test_normalize_model():
    assert costs.normalize_model("anthropic/claude-opus-4-5-20251101") == "claude-opus-4-5"
    assert costs.normalize_model("claude-sonnet-4.6") == "claude-sonnet-4-6"
    assert costs.normalize_model("Claude-Fable-5-2[1m]") == "claude-fable-5-2"
    assert costs.normalize_model("gpt-5.5") == "gpt-5.5"
    print("  ok  normalize_model: provider prefix, date suffix, [1m], claude dots")


def test_exact_prices_current_claude_models():
    assert costs.price_event(_ev("claude-fable-5-2", input_tokens=M, output_tokens=M)) == 48.0
    assert costs.price_event(_ev("claude-fable-5-2", cache_read_tokens=M)) == 0.20
    assert costs.price_event(_ev("claude-opus-5-5", cache_write_5m_tokens=M, cache_write_1h_tokens=M)) == 13.0
    assert costs.price_event(_ev("claude-sonnet-5-5", cache_read_tokens=M)) == 0.10
    assert costs.price_event(_ev("claude-fable-5", cache_read_tokens=M)) == 1.0
    print("  ok  price_event: exact list prices, 5m and 1h cache writes priced apart")


def test_unknown_model_is_unpriced():
    assert costs.price_event(_ev("claude-fable-6", output_tokens=M)) is None
    assert costs.price_event(_ev("claude-opus", output_tokens=M)) is None      # no family fallback
    assert costs.price_event(_ev("<synthetic>")) is None
    print("  ok  price_event: unknown model is None, never a neighbouring model's rate")


def test_haiku_5_5_prompt_tier_is_per_request():
    small = _ev("claude-haiku-5-5", input_tokens=50_000, cache_read_tokens=50_000, output_tokens=M)
    large = _ev("claude-haiku-5-5", input_tokens=50_000, cache_read_tokens=50_001, output_tokens=M)
    assert round(costs.price_event(small), 4) == round(0.05 * 0.10 + 0.05 * 0.01 + 0.50, 4)
    assert round(costs.price_event(large), 4) == round(0.05 * 0.50 + 0.050001 * 0.05 + 2.50, 4)
    print("  ok  price_event: Haiku 5.5 prompt tier chosen per request at 100,000 tokens")


def test_modifiers():
    base = costs.price_event(_ev("claude-opus-5-5", output_tokens=M))                       # 20.0
    assert costs.price_event(_ev("claude-opus-5-5", output_tokens=M, speed="fast")) == 40.0
    assert costs.price_event(_ev("claude-opus-5-5", output_tokens=M, service_tier="batch")) == 10.0
    assert round(costs.price_event(_ev("claude-opus-5-5", output_tokens=M, inference_geo="us")), 6) == 22.0
    assert costs.price_event(_ev("claude-opus-4-5", output_tokens=M, inference_geo="us")) == 25.0   # pre-4.6: no uplift
    assert costs.price_event(_ev("claude-opus-5-5", output_tokens=M, web_search_requests=3)) == base + 0.03
    print("  ok  price_event: fast, batch, US inference (4.6+ only) and web search modifiers")


def test_dated_price_picks_row_in_force():
    p = _two_row_pricing()
    assert costs.price_event(_ev("x-1", output_tokens=M, ts="2026-08-31T23:59:59Z"), p) == 10.0
    assert costs.price_event(_ev("x-1", output_tokens=M, ts="2026-09-01T00:00:00Z"), p) == 20.0
    assert costs.price_event(_ev("x-1", output_tokens=M, ts="2025-12-31T00:00:00Z"), p) is None   # before any row
    print("  ok  price_event: the price row in force on the event's date is used")


def test_split_cache_write():
    assert costs.split_cache_write({"cache_creation_input_tokens": 150,
        "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 50}}) == (100, 50)
    assert costs.split_cache_write({"cache_creation_input_tokens": 150}) == (150, 0)   # no breakdown: 5-minute
    assert costs.split_cache_write({}) == (0, 0)
    print("  ok  split_cache_write: per-lifetime breakdown, else all 5-minute")


# --- Task 3: event store and roll-up ---
import json  # noqa: E402
import types  # noqa: E402

import usage  # noqa: E402


def _db_with_session(sid: str = "s1", cli_source: str = "claude") -> sqlite3.Connection:
    """A migrated temp registry holding one bare `sessions` row for the roll-up to fill."""
    conn = _temp_db()
    conn.execute("INSERT INTO sessions (session_id, cli_source) VALUES (?, ?)", (sid, cli_source))
    return conn


def _stored(event_id, model, sid="s1", **kw):
    """A usage event for session `sid`, priced the way record_session prices it."""
    kw.setdefault("ts", "2026-11-29T10:00:00Z")
    ev = UsageEvent(event_id=event_id, session_id=sid, cli_source="claude", model=model, **kw)
    ev.list_usd = costs.price_event(ev)
    ev.price_version = costs.load_pricing()["version"]
    return ev


_SUBSCRIPTION = {"mode": "subscription", "cost_provider": "computed"}


def _one(conn, sql, params=()):
    """One row as a plain tuple (indexer.connect() hands back sqlite3.Row objects)."""
    return tuple(conn.execute(sql, params).fetchone())


def _session_row(conn, sid, *cols):
    return _one(conn, f"SELECT {', '.join(cols)} FROM sessions WHERE session_id = ?", (sid,))


def test_replace_then_rollup_sums_and_prices():
    conn = _db_with_session()
    events = [_stored("e1", "claude-fable-5-2", output_tokens=M),
              _stored("e2", "claude-opus-5-5", output_tokens=M, cache_write_1h_tokens=M)]
    assert usage.replace_session_events(conn, "s1", events) == 2
    r = usage.rollup_session(conn, "s1", _SUBSCRIPTION)
    assert r["output_tokens"] == 2_000_000, r
    assert r["cache_write_tokens"] == 1_000_000, r
    assert r["cache_write_1h_tokens"] == 1_000_000, r
    assert r["cost_usd"] == 68.0, r                      # 40 + 20 + 8
    assert r["cost_complete"] == 1, r
    assert r["model_used"] in json.loads(r["models_used"]), r
    assert json.loads(r["models_used"]) == ["claude-fable-5-2", "claude-opus-5-5"], r
    assert r["price_version"] == "2026-11-29", r
    row = _session_row(conn, "s1", "output_tokens", "cache_write_tokens",
                       "cache_write_1h_tokens", "cost_usd", "cost_complete", "price_version",
                       "cost_computed_at")
    assert row[:6] == (2_000_000, 1_000_000, 1_000_000, 68.0, 1, "2026-11-29"), row
    assert row[6] and row[6].endswith("Z"), row
    print("  ok  roll-up: sums tokens, prices from stored events, writes the session row")


def test_rollup_flags_incomplete():
    conn = _db_with_session()
    usage.replace_session_events(conn, "s1", [
        _stored("e1", "claude-opus-5-5", output_tokens=M),
        _stored("e2", "claude-fable-6", output_tokens=M)])     # not in pricing.json
    r = usage.rollup_session(conn, "s1", _SUBSCRIPTION)
    assert (r["cost_usd"], r["cost_complete"]) == (20.0, 0), r
    assert _session_row(conn, "s1", "cost_usd", "cost_complete") == (20.0, 0)
    print("  ok  roll-up: an unpriced event with tokens makes the session incomplete")


def test_empty_extraction_keeps_existing_events():
    conn = _db_with_session()
    usage.replace_session_events(conn, "s1", [_stored("e1", "claude-opus-5-5", output_tokens=M),
                                              _stored("e2", "claude-opus-5-5", output_tokens=M)])
    assert usage.replace_session_events(conn, "s1", []) == 2
    n = conn.execute("SELECT COUNT(*) FROM usage_events WHERE session_id = 's1'").fetchone()[0]
    assert n == 2, n
    print("  ok  event store: an empty extraction keeps the events already stored")


def test_event_shared_by_two_sessions_is_stored_once():
    conn = _db_with_session("A")
    conn.execute("INSERT INTO sessions (session_id) VALUES ('B')")
    usage.replace_session_events(conn, "A", [_stored("e1", "claude-opus-5-5", "A", output_tokens=1),
                                             _stored("e2", "claude-opus-5-5", "A", output_tokens=1)])
    b_events = [_stored("e2", "claude-opus-5-5", "B", output_tokens=1),
                _stored("e3", "claude-opus-5-5", "B", output_tokens=1)]
    for _ in range(2):          # re-storing B does not change ownership
        assert usage.replace_session_events(conn, "B", b_events) == 1
        assert conn.execute("SELECT COUNT(*) FROM usage_events").fetchone()[0] == 3
        owner = _one(conn, "SELECT session_id FROM usage_events WHERE event_id = 'e2'")
        assert owner == ("A",), owner
    print("  ok  event store: an event two sessions share is stored once, owned by the first")


def test_billing_basis_matrix():
    cases = [({"mode": "subscription", "cost_provider": "computed"}, (None, "subscription")),
             ({"mode": "free", "cost_provider": "computed"}, (0.0, "free")),
             ({"mode": "api", "cost_provider": "computed"}, (20.0, "list-price")),
             ({"mode": "api", "cost_provider": "source"}, (0.0185, "source"))]
    for billing, want in cases:
        conn = _db_with_session()
        usage.replace_session_events(conn, "s1", [
            _stored("e1", "claude-opus-5-5", output_tokens=M, source_usd=0.0185)])
        r = usage.rollup_session(conn, "s1", billing)
        assert r["cost_usd"] == 20.0, (billing, r)
        assert (r["cost_billed_usd"], r["cost_basis"]) == want, (billing, r)
        assert _session_row(conn, "s1", "cost_billed_usd", "cost_basis") == want, billing
    print("  ok  roll-up: billed figure and cost basis follow the billing mode")


def test_rollup_with_no_events_leaves_row_alone():
    """A session with no stored events has nothing to roll up: writing zero tokens and a
    NULL cost over a figure an earlier pass wrote would lose a value the row had."""
    conn = _db_with_session()
    conn.execute("UPDATE sessions SET output_tokens = 5, cost_usd = 1.5, cost_basis = 'legacy'")
    assert usage.rollup_session(conn, "s1", _SUBSCRIPTION) == {}
    assert _session_row(conn, "s1", "output_tokens", "cost_usd", "cost_basis") == (5, 1.5, "legacy")
    print("  ok  roll-up: a session with no events keeps its existing figures")


def test_rollup_premium_requests_null_unless_reported():
    conn = _db_with_session()
    usage.replace_session_events(conn, "s1", [_stored("e1", "claude-opus-5-5", output_tokens=1)])
    assert usage.rollup_session(conn, "s1", _SUBSCRIPTION)["premium_requests"] is None
    usage.replace_session_events(conn, "s1", [
        _stored("e1", "claude-opus-5-5", output_tokens=1, premium_requests=1.0),
        _stored("e2", "claude-opus-5-5", output_tokens=1, premium_requests=0.5)])
    assert usage.rollup_session(conn, "s1", _SUBSCRIPTION)["premium_requests"] == 1.5
    print("  ok  roll-up: premium_requests summed, NULL when no event reports one")


def test_aggregate_event_on_tiered_model_prices_at_first_tier():
    day = "2026-11-29"
    assert costs.has_prompt_tiers("claude-haiku-5-5", day) is True
    assert costs.has_prompt_tiers("claude-opus-5-5", day) is False
    assert costs.has_prompt_tiers("claude-fable-6", day) is False      # unknown model
    per_request = _ev("claude-haiku-5-5", input_tokens=2 * M)
    assert costs.price_event(per_request) == 1.0                       # top tier
    aggregate = _ev("claude-haiku-5-5", input_tokens=2 * M, is_aggregate=True)
    assert costs.price_event(aggregate) == 0.2                         # first tier: lower bound
    print("  ok  price_event: an aggregate event on a tiered model prices at the first tier")


def test_aggregate_event_on_flat_model_is_unchanged():
    assert costs.price_event(_ev("claude-opus-5-5", output_tokens=M)) == 20.0
    assert costs.price_event(_ev("claude-opus-5-5", output_tokens=M, is_aggregate=True)) == 20.0
    print("  ok  price_event: an aggregate event on a flat-priced model prices as usual")


def test_rollup_marks_aggregate_tiered_session_incomplete():
    conn = _db_with_session()
    usage.replace_session_events(conn, "s1", [
        _stored("e1", "claude-haiku-5-5", input_tokens=2 * M, is_aggregate=True)])
    r = usage.rollup_session(conn, "s1", _SUBSCRIPTION)
    assert (r["cost_usd"], r["cost_complete"]) == (0.2, 0), r
    assert _session_row(conn, "s1", "cost_usd", "cost_complete") == (0.2, 0)
    stored = _one(conn, "SELECT is_aggregate FROM usage_events WHERE event_id = 'e1'")
    assert stored == (1,), stored
    print("  ok  roll-up: an aggregate event on a tiered model leaves the cost a lower bound")


def test_rollup_keeps_aggregate_flat_session_complete():
    conn = _db_with_session()
    usage.replace_session_events(conn, "s1", [
        _stored("e1", "claude-opus-5-5", output_tokens=M, is_aggregate=True)])
    r = usage.rollup_session(conn, "s1", _SUBSCRIPTION)
    assert (r["cost_usd"], r["cost_complete"]) == (20.0, 1), r
    print("  ok  roll-up: an aggregate event on a flat-priced model stays complete")


class _FakeHeader:
    def __init__(self, session_id):
        self.session_id = session_id


class _FakeAdapter:
    """Just the two members record_session uses: .name and .parse_header(path)."""
    def __init__(self, name, session_id="s1"):
        self.name = name
        self._sid = session_id

    def parse_header(self, path):
        return _FakeHeader(self._sid) if self._sid else None


def _with_extractors(extractors, fn):
    """Run fn() with `usage_extractors` replaced by a fake module (or, for None, made
    unimportable), restoring whatever was there afterwards."""
    saved = sys.modules.get("usage_extractors", _MISSING)
    if extractors is None:
        sys.modules["usage_extractors"] = None          # import raises ModuleNotFoundError
    else:
        fake = types.ModuleType("usage_extractors")
        fake.EXTRACTORS = extractors
        sys.modules["usage_extractors"] = fake
    try:
        return fn()
    finally:
        if saved is _MISSING:
            sys.modules.pop("usage_extractors", None)
        else:
            sys.modules["usage_extractors"] = saved


_MISSING = object()


def test_record_session_extracts_prices_stores_and_rolls_up():
    seen = []

    def extract(path, session_id):
        seen.append((path, session_id))
        return [UsageEvent(event_id="e1", session_id=session_id, cli_source="claude",
                           ts="2026-11-29T10:00:00Z", model="claude-opus-5-5", output_tokens=M)]

    conn = _db_with_session()
    p = Path("/nonexistent/s1.jsonl")
    r = _with_extractors({"claude": extract},
                         lambda: usage.record_session(p, _FakeAdapter("claude"), conn))
    assert seen == [(p, "s1")], seen
    assert (r["cost_usd"], r["cost_basis"], r["cost_billed_usd"]) == (20.0, "subscription", None), r
    ev = _one(conn, "SELECT list_usd, price_version FROM usage_events")
    assert ev == (20.0, "2026-11-29"), ev
    print("  ok  record_session: extract, price, store and roll up one session")


def test_record_session_default_billing_follows_source():
    def extract(path, session_id):
        return [UsageEvent(event_id="o1", session_id=session_id, cli_source="opencode",
                           ts="2026-11-29T10:00:00Z", model="claude-opus-5-5",
                           output_tokens=M, source_usd=0.0185)]

    conn = _db_with_session("o1s", "opencode")
    r = _with_extractors({"opencode": extract},
                         lambda: usage.record_session(Path("x"), _FakeAdapter("opencode", "o1s"), conn))
    assert (r["cost_billed_usd"], r["cost_basis"]) == (0.0185, "source"), r
    print("  ok  record_session: billing=None uses the source's default billing")


def test_record_session_none_without_extractor_or_header():
    conn = _db_with_session()
    p = Path("x")
    assert _with_extractors(None, lambda: usage.record_session(p, _FakeAdapter("claude"), conn)) is None
    assert _with_extractors({}, lambda: usage.record_session(p, _FakeAdapter("claude"), conn)) is None
    never = {"claude": lambda path, sid: (_ for _ in ()).throw(AssertionError("extracted"))}
    assert _with_extractors(never, lambda: usage.record_session(p, _FakeAdapter("claude", None), conn)) is None
    assert conn.execute("SELECT COUNT(*) FROM usage_events").fetchone()[0] == 0
    print("  ok  record_session: None when no extractor module, no entry, or no header")


# --- Task 4: Claude extractor ---
import json  # noqa: E402

from usage_extractors import EXTRACTORS, extract_claude  # noqa: E402


def _asst(msg_id: str, usage: dict, model: str = "claude-opus-5-5",
          ts: str = "2026-11-29T10:00:00Z", request_id: str = "req_1") -> dict:
    """One Claude Code assistant transcript record carrying `usage`."""
    return {"type": "assistant", "timestamp": ts, "requestId": request_id,
            "message": {"id": msg_id, "model": model, "usage": usage,
                        "content": [{"type": "text", "text": "hi"}]}}


def _write_jsonl(path: Path, records: list, tail: str = "") -> Path:
    """Write records as JSON Lines (creating parent dirs); `tail` is appended raw."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records) + tail, encoding="utf-8")
    return path


_USAGE_A = {"input_tokens": 10, "output_tokens": 300, "cache_read_input_tokens": 1000,
            "cache_creation_input_tokens": 150,
            "cache_creation": {"ephemeral_5m_input_tokens": 100,
                               "ephemeral_1h_input_tokens": 50}}


def _main_file() -> Path:
    """<tmp>/proj/S.jsonl: msg_A on three lines (thinking/text/tool_use, identical
    usage, as Claude Code writes one line per content block) and msg_B on one line."""
    root = Path(tempfile.mkdtemp())
    return _write_jsonl(root / "proj" / "S.jsonl",
                        [_asst("msg_A", _USAGE_A), _asst("msg_A", _USAGE_A),
                         _asst("msg_A", _USAGE_A), _asst("msg_B", {"output_tokens": 7})])


def test_claude_dedup_by_message_id():
    main = _main_file()
    evs = extract_claude(main, "S")
    assert len(evs) == 2, evs
    a = next(e for e in evs if e.event_id == "msg_A")
    assert (a.input_tokens, a.output_tokens, a.cache_read_tokens,
            a.cache_write_5m_tokens, a.cache_write_1h_tokens) == (10, 300, 1000, 100, 50), a
    assert (a.session_id, a.cli_source, a.model, a.ts, a.request_id, a.is_subagent) == (
        "S", "claude", "claude-opus-5-5", "2026-11-29T10:00:00Z", "req_1", False), a
    assert (a.list_usd, a.price_version, a.source_usd) == (None, "", None), a
    assert EXTRACTORS["claude"] is extract_claude
    print("  ok  extract_claude: one event per message id, cache writes split by lifetime")


def test_claude_last_line_wins_when_usage_differs():
    root = Path(tempfile.mkdtemp())
    main = _write_jsonl(root / "proj" / "S.jsonl",
                        [_asst("msg_A", {"output_tokens": 5}),
                         _asst("msg_A", {"output_tokens": 300})])
    evs = extract_claude(main, "S")
    assert [(e.event_id, e.output_tokens) for e in evs] == [("msg_A", 300)], evs
    print("  ok  extract_claude: a later line for the same message id replaces the earlier")


def test_claude_subagents_roll_into_parent():
    main = _main_file()
    sub = main.with_suffix("") / "subagents"
    _write_jsonl(sub / "agent-1.jsonl", [_asst("msg_C", {"output_tokens": 1})])
    _write_jsonl(sub / "workflows" / "w1" / "agent-2.jsonl", [_asst("msg_D", {"output_tokens": 2})])
    _write_jsonl(sub / "workflows" / "w1" / "journal.jsonl", [_asst("msg_E", {"output_tokens": 3})])
    (sub / "agent-1.meta.json").write_text(json.dumps(_asst("msg_F", {"output_tokens": 4})))
    evs = extract_claude(main, "S")
    ids = {e.event_id: e.is_subagent for e in evs}
    assert ids == {"msg_A": False, "msg_B": False, "msg_C": True, "msg_D": True}, ids
    assert {(e.session_id, e.cli_source) for e in evs} == {("S", "claude")}, evs
    print("  ok  extract_claude: subagent transcripts roll into the parent; journals skipped")


def test_claude_skips_synthetic_and_iterations():
    root = Path(tempfile.mkdtemp())
    it = {"output_tokens": 300, "input_tokens": 10}
    main = _write_jsonl(root / "proj" / "S.jsonl", [
        _asst("msg_X", {"input_tokens": 0, "output_tokens": 0}, model="<synthetic>"),
        _asst("msg_A", {**it, "iterations": [dict(it), dict(it)]})])
    evs = extract_claude(main, "S")
    assert [(e.event_id, e.input_tokens, e.output_tokens) for e in evs] == [("msg_A", 10, 300)], evs
    print("  ok  extract_claude: <synthetic> records skipped, usage.iterations never added")


def test_partial_last_line_is_ignored():
    root = Path(tempfile.mkdtemp())
    main = _write_jsonl(root / "proj" / "S.jsonl", [_asst("msg_A", {"output_tokens": 300})],
                        tail='{"type":"assistant","message":{"id":"msg_B","usage":{"outp')
    evs = extract_claude(main, "S")
    assert [(e.event_id, e.output_tokens) for e in evs] == [("msg_A", 300)], evs
    assert extract_claude(root / "proj" / "missing.jsonl", "S") == []
    print("  ok  extract_claude: a truncated last line or a missing file is skipped quietly")


def test_claude_modifier_fields_are_captured():
    root = Path(tempfile.mkdtemp())
    main = _write_jsonl(root / "proj" / "S.jsonl", [
        _asst("msg_A", {"output_tokens": 1, "speed": "fast", "service_tier": "standard",
                        "inference_geo": "us", "server_tool_use": {"web_search_requests": 2}}),
        _asst("msg_B", {"output_tokens": 1, "speed": None, "service_tier": None,
                        "inference_geo": None, "server_tool_use": None})])
    evs = {e.event_id: e for e in extract_claude(main, "S")}
    a, b = evs["msg_A"], evs["msg_B"]
    assert (a.speed, a.service_tier, a.inference_geo, a.web_search_requests) == (
        "fast", "standard", "us", 2), a
    assert (b.speed, b.service_tier, b.inference_geo, b.web_search_requests) == ("", "", "", 0), b
    print("  ok  extract_claude: speed, service tier, inference geo and web searches captured")


def test_claude_malformed_numbers_and_nesting_are_skipped():
    root = Path(tempfile.mkdtemp())
    # json.loads accepts NaN / Infinity / 1e400 (float nan, inf); int() of them raises.
    bad = ['{"type":"assistant","message":{"id":"msg_N","usage":{"output_tokens":NaN}}}\n',
           '{"type":"assistant","message":{"id":"msg_I","usage":'
           '{"cache_creation_input_tokens":Infinity}}}\n',
           '{"type":"assistant","message":{"id":"msg_E","usage":{"output_tokens":1e400}}}\n',
           # Nested deeply enough that json.loads raises RecursionError.
           '{"type":"assistant","usage":' + "[" * 100_000 + "]" * 100_000 + "}\n"]
    main = _write_jsonl(root / "proj" / "S.jsonl", [_asst("msg_A", {"output_tokens": 1})],
                        tail="".join(bad) + json.dumps(_asst("msg_B", {"output_tokens": 2})) + "\n")
    evs = extract_claude(main, "S")
    assert [(e.event_id, e.output_tokens) for e in evs] == [("msg_A", 1), ("msg_B", 2)], evs
    print("  ok  extract_claude: NaN, Infinity, 1e400 and over-deep lines are skipped, not raised")


def test_claude_non_string_text_fields_stored_empty():
    root = Path(tempfile.mkdtemp())
    rec = _asst("msg_A", {"output_tokens": 1, "speed": {"a": 1}, "service_tier": 3,
                          "inference_geo": ["us"]})
    rec["timestamp"], rec["requestId"] = 5, {"r": 1}
    rec["message"]["model"] = 7
    main = _write_jsonl(root / "proj" / "S.jsonl", [rec])
    (a,) = extract_claude(main, "S")
    assert (a.speed, a.service_tier, a.inference_geo, a.ts, a.request_id, a.model) == (
        "", "", "", "", "", ""), a
    print("  ok  extract_claude: non-string speed/tier/geo/timestamp/requestId/model stored as ''")


def test_claude_same_id_in_main_and_subagent_is_one_event():
    main = _main_file()
    _write_jsonl(main.with_suffix("") / "subagents" / "agent-1.jsonl",
                 [_asst("msg_B", {"output_tokens": 99})])
    evs = [e for e in extract_claude(main, "S") if e.event_id == "msg_B"]
    assert [(e.output_tokens, e.is_subagent) for e in evs] == [(99, True)], evs
    print("  ok  extract_claude: an id in both main and subagent files is one event, subagent wins")


# --- carry-over fixes from the Task 2-4 reviews ---
import io  # noqa: E402
from contextlib import redirect_stderr  # noqa: E402

import sbconfig  # noqa: E402
import usage_extractors  # noqa: E402


def test_rollup_returns_effective_model_fields():
    """With no event naming a model the row's models are kept (COALESCE) — and the
    returned dict reports what the row actually holds, not the NULLs that were bound."""
    conn = _db_with_session()
    conn.execute("UPDATE sessions SET models_used = '[\"m-1\"]', model_used = 'm-1'")
    usage.replace_session_events(conn, "s1", [_stored("e1", "", output_tokens=5)])
    r = usage.rollup_session(conn, "s1", _SUBSCRIPTION)
    assert (r["models_used"], r["model_used"]) == ('["m-1"]', "m-1"), r
    assert _session_row(conn, "s1", "models_used", "model_used") == ('["m-1"]', "m-1")
    print("  ok  roll-up: kept model fields are what the returned dict reports")


def test_source_billing_with_unrecorded_event_is_incomplete():
    conn = _db_with_session("o1", "opencode")
    usage.replace_session_events(conn, "o1", [
        _stored("e1", "claude-opus-5-5", "o1", output_tokens=M, source_usd=0.5),
        _stored("e2", "claude-opus-5-5", "o1", output_tokens=M)])        # no recorded cost
    r = usage.rollup_session(conn, "o1", {"mode": "api", "cost_provider": "source"})
    # Schema v4: the billed sum is partial (billed_complete 0); the list value, every
    # event priced, is complete — cost_complete no longer looks at source_usd.
    assert (r["cost_billed_usd"], r["cost_basis"], r["cost_complete"], r["billed_complete"]) == (
        0.5, "source", 1, 0), r
    # The same events under a subscription: the list price is complete, nothing billed.
    r = usage.rollup_session(conn, "o1", _SUBSCRIPTION)
    assert (r["cost_complete"], r["billed_complete"]) == (1, None), r
    print("  ok  roll-up: a partial recorded sum under api/source is flagged incomplete")


def test_record_session_rejects_bad_billing_before_touching_events():
    conn = _db_with_session()
    usage.replace_session_events(conn, "s1", [_stored("old", "claude-opus-5-5", output_tokens=1)])

    def extract(path, session_id):
        return [UsageEvent(event_id="new", session_id=session_id, cli_source="claude",
                           ts="2026-11-29T10:00:00Z", model="claude-opus-5-5", output_tokens=1)]

    for bad in ({"mode": "bogus", "cost_provider": "computed"},
                {"mode": "api", "cost_provider": "bogus"}):
        try:
            _with_extractors({"claude": extract},
                             lambda: usage.record_session(Path("x"), _FakeAdapter("claude"),
                                                          conn, bad))
        except ValueError:
            pass
        else:
            raise AssertionError(f"billing {bad} accepted")
        ids = [r[0] for r in conn.execute("SELECT event_id FROM usage_events")]
        assert ids == ["old"], ids
    print("  ok  record_session: an unknown billing raises before any event is replaced")


def test_rollup_without_session_row_returns_empty():
    conn = _db_with_session()
    usage.replace_session_events(conn, "ghost", [_stored("e1", "claude-opus-5-5", "ghost",
                                                         output_tokens=1)])
    assert usage.rollup_session(conn, "ghost", _SUBSCRIPTION) == {}
    print("  ok  roll-up: no `sessions` row to update returns {}")


def test_event_too_large_for_sqlite_is_skipped():
    conn = _db_with_session()
    err = io.StringIO()
    with redirect_stderr(err):
        n = usage.replace_session_events(conn, "s1", [
            _stored("big", "claude-opus-5-5", output_tokens=2 ** 63),
            _stored("ok", "claude-opus-5-5", output_tokens=1)])
    assert n == 1, n
    assert [r[0] for r in conn.execute("SELECT event_id FROM usage_events")] == ["ok"]
    lines = err.getvalue().splitlines()
    assert len(lines) == 1 and "big" in lines[0], lines
    # Only unstorable events: nothing is replaced, as for an empty extraction.
    with redirect_stderr(io.StringIO()):
        n = usage.replace_session_events(conn, "s1", [
            _stored("big", "claude-opus-5-5", input_tokens=-(2 ** 63) - 1)])
    assert n == 1, n
    print("  ok  event store: an event beyond SQLite's integer range is skipped, one stderr line")


def _with_pricing_path(path: Path, fn):
    saved = (sbconfig.PRICING_PATH, dict(costs._cache))
    sbconfig.PRICING_PATH = path
    costs._cache.update({"mtime": 0, "data": None})
    try:
        return fn()
    finally:
        sbconfig.PRICING_PATH = saved[0]
        costs._cache.clear()
        costs._cache.update(saved[1])


def test_unopenable_pricing_is_empty_but_invalid_json_raises():
    unopenable = Path(tempfile.mkdtemp())          # a directory: stat() works, open() fails
    table = _with_pricing_path(unopenable, costs.load_pricing)
    assert table == {"version": "", "models": [], "modifiers": {}}, table
    bad = Path(tempfile.mkdtemp()) / "pricing.json"
    bad.write_text("{not json")
    try:
        _with_pricing_path(bad, costs.load_pricing)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid pricing.json was accepted")
    print("  ok  load_pricing: unopenable file is the empty table; invalid JSON still raises")


def test_price_row_without_from_is_skipped():
    p = _two_row_pricing()
    p["models"][0]["prices"].append({"output": 99, "input": 1})     # no "from"
    assert costs.rates_for("x-1", "2026-10-01", 0, p)["output"] == 20
    assert costs.price_event(_ev("x-1", output_tokens=M, ts="2026-10-01T00:00:00Z"), p) == 20.0
    print("  ok  rates_for: a price row without \"from\" is skipped, not a KeyError")


def test_as_int_is_public_and_shared():
    assert costs.as_int(5) == 5 and costs.as_int(None) == 0 and costs.as_int(True) == 0
    assert costs.as_int("7") == 0 and costs.as_int(2.9) == 2
    assert usage_extractors.as_int is costs.as_int
    assert not hasattr(usage_extractors, "_n") and not hasattr(costs, "_as_int")
    print("  ok  costs.as_int is public and the extractors use it")


def test_every_migrate_labels_a_cost_written_without_a_basis():
    """The labelling is not a one-off: any cost found with no basis on any later migrate
    is called legacy — which is why every writer of cost_usd writes cost_basis with it."""
    conn = _db_with_session()
    conn.execute("UPDATE sessions SET cost_usd = 2.5")
    conn.commit()
    migrate(conn)
    assert _session_row(conn, "s1", "cost_usd", "cost_basis", "cost_complete") == (2.5, "legacy", 0)
    print("  ok  migrate: every run labels a cost left without a basis as legacy")


def test_v2_registry_self_heals_through_connect():
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    raw = sqlite3.connect(tmp.name)
    raw.executescript(_V2_SESSIONS_DDL)
    raw.executemany("INSERT INTO sessions (session_id, cli_source, cost_usd) VALUES (?, ?, ?)",
                    [("c1", "claude", 6013.52), ("o1", "opencode", 0.0185), ("n1", "codex", None)])
    raw.execute("PRAGMA user_version = 2")
    raw.commit()
    raw.close()
    conn = indexer.connect(tmp.name)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 4
    idx = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'usage_events'")}
    assert {"idx_usage_session", "idx_usage_ts"} <= idx, idx
    rows = {r[0]: tuple(r[1:]) for r in conn.execute(
        "SELECT session_id, cost_usd, cost_billed_usd, cost_basis, cost_complete FROM sessions")}
    assert rows == {"c1": (6013.52, None, "legacy", 0), "o1": (0.0185, 0.0185, "source", 1),
                    "n1": (None, None, None, None)}, rows
    print("  ok  indexer.connect(): a v2 registry heals to v4 with indexes and cost labels")


# --- Task 5: compute-costs on events, the temporary adapters, display compatibility ---
import os  # noqa: E402
import subprocess  # noqa: E402

cc = _load_script("compute-costs")


def _claude_fixture() -> Path:
    """Task 4's fixture: msg_A on three lines, msg_B, and two subagent messages."""
    main = _main_file()
    sub = main.with_suffix("") / "subagents"
    _write_jsonl(sub / "agent-1.jsonl", [_asst("msg_C", {"output_tokens": 1})])
    _write_jsonl(sub / "workflows" / "w1" / "agent-2.jsonl", [_asst("msg_D", {"output_tokens": 2})])
    return main


def test_record_session_end_to_end_claude():
    conn = _db_with_session("S")
    r = usage.record_session(_claude_fixture(), _FakeAdapter("claude", "S"), conn)
    # claude-opus-5-5 per million: input 4, output 20, cache read 0.20, 5m write 5, 1h write 8
    msg_a = (10 * 4 + 300 * 20 + 1000 * 0.20 + 100 * 5 + 50 * 8) / M          # 0.00714
    four = round(msg_a + (7 + 1 + 2) * 20 / M, 6)                             # 0.00734
    six = round(3 * msg_a + (7 + 1 + 2) * 20 / M, 6)                          # what line-summing gave
    assert four == 0.00734 and six != four
    assert _session_row(conn, "S", "output_tokens", "cost_complete", "cost_usd", "cost_basis") == (
        300 + 7 + 1 + 2, 1, four, "subscription")
    assert (r["output_tokens"], r["cost_usd"]) == (310, four), r
    subs = conn.execute("SELECT is_subagent, COUNT(*) FROM usage_events GROUP BY 1").fetchall()
    assert [tuple(x) for x in subs] == [(0, 2), (1, 2)], subs
    print("  ok  record_session end to end: 4 Claude messages priced once each, subagents in")


def test_recompute_replaces_legacy_figure():
    conn = _db_with_session("S")
    conn.execute("UPDATE sessions SET cost_usd = 6013.52, cost_basis = 'legacy', cost_complete = 0")
    usage.record_session(_claude_fixture(), _FakeAdapter("claude", "S"), conn)
    basis, cost = _session_row(conn, "S", "cost_basis", "cost_usd")
    assert basis != "legacy" and basis == "subscription" and cost == 0.00734, (basis, cost)
    print("  ok  record_session: a legacy figure is replaced by the event-priced one")


class _VaultAdapter:
    """A ClaudeSource stand-in for the vault pass: parse_header on any file, nothing live."""
    name = "claude"

    def __init__(self, sid, live=()):
        self._sid, self._live = sid, list(live)

    def discover(self):
        return iter(self._live)

    def session_id_for_path(self, p):
        return Path(p).stem

    def parse_header(self, path):
        from sources.base import SessionHeader
        # As ClaudeSource does, the id is the file stem — which for a vault copy
        # carries "@vN"; the vault pass must store the events under the row's id.
        return SessionHeader(session_id=Path(path).stem, cli_source="claude",
                             project_path=str(Path(path).parent), cwd="/x", folder_name="x",
                             start_time="2026-11-29T09:00:00Z",
                             last_activity="2026-11-29T10:00:00Z", first_message="hi",
                             turn_count=1)


def _with_archive(root: Path, fn):
    saved = reasoning.ARCHIVE
    reasoning.ARCHIVE = root
    try:
        return fn()
    finally:
        reasoning.ARCHIVE = saved


import reasoning  # noqa: E402


def test_legacy_row_without_transcript_or_vault_copy_stays_legacy():
    conn = _db_with_session("gone")
    conn.execute("UPDATE sessions SET cost_usd = 99.5, cost_basis = 'legacy', cost_complete = 0")
    empty_vault = Path(tempfile.mkdtemp())
    n = _with_archive(empty_vault, lambda: cc.recost_legacy_from_vault(
        conn, {"claude": _VaultAdapter("gone")}))
    assert n == 0, n
    assert _session_row(conn, "gone", "cost_usd", "cost_basis", "cost_complete") == (99.5, "legacy", 0)
    assert conn.execute("SELECT COUNT(*) FROM usage_events").fetchone()[0] == 0
    print("  ok  --legacy-from-vault: no transcript and no vault copy -> the row stays legacy")


def test_legacy_row_with_vault_copy_is_recomputed():
    """The vault copy is named <sid>@vN.jsonl; its events must land on the row's session,
    and a transcript that spawned a Task/Agent subagent stays incomplete (the vault holds
    no subagent files)."""
    vault = Path(tempfile.mkdtemp())
    task = _asst("msg_T", {"output_tokens": 5})
    task["message"]["content"] = [{"type": "tool_use", "id": "t1", "name": "Task", "input": {}}]
    _write_jsonl(vault / "raw" / "2026" / "11" / "withtask@v2.jsonl", [task])
    agent = _asst("msg_G", {"output_tokens": 5})
    agent["message"]["content"] = [{"type": "text", "text": "delegating"},
                                   {"type": "tool_use", "id": "t2", "name": "Agent", "input": {}}]
    _write_jsonl(vault / "raw" / "2026" / "11" / "withagent.jsonl", [agent])
    _write_jsonl(vault / "raw" / "2026" / "11" / "plain.jsonl", [_asst("msg_P", {"output_tokens": 5})])
    conn = _db_with_session("withtask")
    conn.execute("INSERT INTO sessions (session_id, cli_source) VALUES ('plain', 'claude')")
    conn.execute("INSERT INTO sessions (session_id, cli_source) VALUES ('withagent', 'claude')")
    conn.execute("INSERT INTO sessions (session_id, cli_source) VALUES ('live', 'claude')")
    conn.execute("UPDATE sessions SET cost_usd = 99.5, cost_basis = 'legacy', cost_complete = 0")
    live = [Path("/proj/live.jsonl")]
    n = _with_archive(vault, lambda: cc.recost_legacy_from_vault(
        conn, {"claude": _VaultAdapter(None, live)}))
    assert n == 3, n
    got = {r[0]: tuple(r[1:]) for r in conn.execute(
        "SELECT session_id, cost_usd, cost_basis, cost_complete FROM sessions")}
    assert got == {"withtask": (0.0001, "subscription", 0), "plain": (0.0001, "subscription", 1),
                   "withagent": (0.0001, "subscription", 0),
                   "live": (99.5, "legacy", 0)}, got
    owners = {r[0] for r in conn.execute("SELECT session_id FROM usage_events")}
    assert owners == {"withtask", "plain", "withagent"}, owners
    print("  ok  --legacy-from-vault: a vault copy re-costs its row; Task or Agent -> incomplete")


def _mirror(path: Path, sid: str, models: dict, last_ms: int = 1_785_542_460_000) -> Path:
    """A minimal OpenCode mirror file: line 1 header with stats.models, one user message,
    then one assistant message per model carrying that model's tokens and (when the
    entry has one) its recorded cost, as the adapter projects them. Message ids are
    "msg_<sid without ses_>_<n>", globally unique as OpenCode's own are."""
    path.parent.mkdir(parents=True, exist_ok=True)
    head = {"type": "session", "schema": 1,
            "info": {"id": sid, "directory": "/Users/x/proj", "version": "1.18.15",
                     "time": {"created": last_ms - 60_000, "updated": last_ms}},
            "children": [],
            "stats": {"turn_count": 1, "first_message": "hello", "title": None,
                      "model_used": max(models, key=lambda k: models[k]["output"])
                      if models else None,
                      "models": models,
                      "cost_usd": round(sum(m.get("cost") or 0 for m in models.values()), 6),
                      "start_time": last_ms - 60_000, "last_activity": last_ms,
                      "message_count": 2, "child_count": 0, "recognised_parts": 2}}
    msg = {"type": "message", "session": sid, "info": {"id": "msg_1", "role": "user"},
           "parts": [{"type": "text", "text": "hello"}]}
    lines = [head, msg]
    for n, (key, m) in enumerate(models.items()):
        provider, model = key.split("/", 1) if "/" in key else ("", key)
        info = {"id": f"msg_{sid[4:]}_{n}", "sessionID": sid, "role": "assistant",
                "providerID": provider, "modelID": model,
                "time": {"created": last_ms - 30_000 + n, "completed": last_ms - 29_000 + n},
                "tokens": {"input": m.get("input", 0), "output": m.get("output", 0),
                           "reasoning": m.get("reasoning", 0),
                           "cache": {"read": m.get("cache_read", 0),
                                     "write": m.get("cache_write", 0)}}}
        if m.get("cost") is not None:
            info["cost"] = m["cost"]
        lines.append({"type": "message", "session": sid, "info": info, "parts": []})
    path.write_text("".join(json.dumps(ln) + "\n" for ln in lines))
    return path


def test_opencode_recorded_cost_survives_upgrade():
    from sources.opencode import OpenCodeSource
    sid = "ses_portkeyGlm0000000000000001"
    conn = _v2_db_with_row(session_id=sid, cost_usd=0.0185, cli_source="opencode")
    db_path = conn.execute("PRAGMA database_list").fetchone()[2]
    conn.close()
    conn = indexer.connect(db_path)                       # the self-heal migrates v2 -> v3
    tmp = Path(tempfile.mkdtemp())
    path = _mirror(tmp / "mirror" / f"{sid}.jsonl", sid, {"portkey/glm-5.1": {
        "input": 120, "output": 900, "reasoning": 40, "cache_read": 5000, "cache_write": 300,
        "cost": 0.0185}})
    src = OpenCodeSource(data_dir=tmp / "data", mirror_dir=tmp / "mirror")
    r = cc.process(path, src, conn)
    conn.commit()
    assert (r["cost_usd"], r["cost_billed_usd"], r["cost_basis"]) == (None, 0.0185, "source"), r
    assert _session_row(conn, sid, "cost_usd", "cost_billed_usd", "cost_basis") == (
        None, 0.0185, "source")
    ev = _one(conn, "SELECT event_id, is_aggregate, source_usd, output_tokens, "
                    "cache_write_5m_tokens FROM usage_events")
    assert ev == (f"msg_{sid[4:]}_0", 0, 0.0185, 940, 300), ev
    shown = _app_view(db_path)
    assert [s["cost"]["billed_usd"] for s in shown["sessions"]] == [0.0185], shown["sessions"]
    assert [usage_report.cost_label(s["cost"])[0] for s in shown["sessions"]] == ["$0.02 billed"]
    assert abs(shown["usage"]["by_source"][0]["billed_usd"] - 0.0185) < 1e-9, shown["usage"]
    print("  ok  OpenCode upgrade: no list price, the recorded 0.0185 is billed and displayed")


def _app_view(db_path: str) -> dict:
    """GET /api/sessions and /api/stats/timeseries from the real Flask app over db_path."""
    spec = _ilu.spec_from_file_location("sb_app_usage", _REPO / "session-ui" / "app.py")
    app = _ilu.module_from_spec(spec)
    spec.loader.exec_module(app)
    orig = indexer.connect
    indexer.connect = lambda *a, **k: orig(db_path)
    try:
        c = app.app.test_client()
        return {"sessions": c.get("/api/sessions").get_json(),
                "usage": c.get("/api/stats/timeseries").get_json()}
    finally:
        indexer.connect = orig


def test_cost_label_shows_the_source_figure_for_source_rows():
    """Which figure a row shows (it was indexer.DISPLAY_COST, one SQL expression): a
    'source' row its recorded cost, labelled as billed; a subscription row its list value;
    a row not yet labelled its old figure; a 'source' row with nothing recorded says so
    rather than showing its list price as if billed."""
    rows = {"a": {"basis": "subscription", "list_usd": 2.0, "complete": True},
            "b": {"basis": "source", "list_usd": 9.0, "billed_usd": 0.5, "billed_complete": True},
            "c": {"basis": None, "list_usd": 3.0},
            "d": {"basis": "source", "list_usd": 4.0, "billed_usd": None, "billed_complete": False}}
    got = {k: usage_report.cost_label(v)[0] for k, v in rows.items()}
    assert got == {"a": "$2.00 at API list price", "b": "$0.50 billed", "c": "$3.00 (old method)",
                   "d": "not recorded"}, got
    print("  ok  cost_label: the source's billed figure for 'source' rows, else the list value")


def test_aggregate_openai_session_is_priced_at_first_tier_and_incomplete():
    """A Copilot session reports one gpt-5.4 total for the whole session. Its prompt tier
    per request is unknowable, so it is priced at the short-context rate (a lower bound)
    and the session is marked incomplete."""
    from sources.copilot import CopilotSource
    sid = "c0ffee00-1111-4222-8333-444455556666"
    root = Path(tempfile.mkdtemp())
    d = root / "session-state" / sid
    d.mkdir(parents=True)
    (d / "workspace.yaml").write_text("cwd: /x\nname: t\ncreated_at: 2026-11-29T10:00:00Z\n"
                                      "updated_at: 2026-11-29T10:05:00Z\n")
    events = [{"type": "session.model_change", "data": {"newModel": "gpt-5.4"}},
              {"type": "user.message", "data": {"content": "hi"}},
              {"type": "session.shutdown", "data": {"modelMetrics": {"gpt-5.4": {"usage": {
                  "inputTokens": 1_200_000, "outputTokens": 100_000, "cacheReadTokens": 0,
                  "cacheWriteTokens": 0, "reasoningTokens": 0}}}}}]
    path = d / "events.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    src = CopilotSource(root / "session-state")
    conn = _db_with_session(sid, "copilot")
    r = usage.record_session(path, src, conn)
    ev = _one(conn, "SELECT event_id, is_aggregate, ts, list_usd FROM usage_events")
    assert ev == (f"{sid}:gpt-5.4", 1, src.parse_header(path).last_activity, 4.5), ev
    assert (r["cost_usd"], r["cost_complete"]) == (4.5, 0), r       # not 8.25
    assert _session_row(conn, sid, "cost_usd", "cost_complete") == (4.5, 0)
    print("  ok  aggregate gpt-5.4 session: priced at the first tier (4.50, not 8.25), incomplete")


def test_opencode_adapter_keeps_zero_and_missing_costs_apart():
    sid = "ses_portkeyMix0000000000000001"
    p = _mirror(Path(tempfile.mkdtemp()) / f"{sid}.jsonl", sid, {
        "portkey/gpt-5.4": {"input": 10, "output": 5, "cost": 0.0},
        "portkey/glm-5.1": {"input": 10, "output": 1}})
    evs = {e.model: e for e in EXTRACTORS["opencode"](p, sid)}
    assert evs["portkey/gpt-5.4"].source_usd == 0.0
    assert evs["portkey/glm-5.1"].source_usd is None
    assert all(not e.is_aggregate and e.cli_source == "opencode" for e in evs.values()), evs
    print("  ok  opencode extractor: a recorded $0 stays 0.0, a missing cost stays None")


def _cost_pass_env(home: Path, config: str) -> dict:
    (home / "config.toml").write_text(config)
    env = {k: v for k, v in os.environ.items()
           if k not in ("XDG_DATA_HOME", "OPENCODE_DB", "CLAUDE_CONFIG_DIR", "CODEX_HOME")}
    env.update({"HOME": str(home), "SB_CONFIG": str(home / "config.toml"),
                "SB_DB": str(home / ".session-browser" / "registry.db")})
    return env


# config.toml as written before this plan: no per-source [billing.*], no cost_provider.
_PRE_PLAN_CONFIG = """
[billing]
mode = "subscription"
plan = "Max"
monthly_usd = 200

[enrichment]
provider = "auto"

[sources.claude]
enabled = true
"""


def test_config_without_new_keys_runs_the_cost_pass():
    home = Path(tempfile.mkdtemp())
    proj = home / ".claude" / "projects" / "-x"
    sid = "0a1b2c3d-1111-4222-8333-444455556666"
    _write_jsonl(proj / f"{sid}.jsonl", [
        {"type": "user", "cwd": "/x", "timestamp": "2026-11-29T10:00:00Z",
         "promptSource": "typed", "message": {"role": "user", "content": "hello"}},
        _asst("msg_A", _USAGE_A)])
    env = _cost_pass_env(home, _PRE_PLAN_CONFIG)
    db = home / ".session-browser" / "registry.db"
    db.parent.mkdir(parents=True)
    c = indexer.connect(db)
    c.execute("INSERT INTO sessions (session_id, cli_source) VALUES (?, 'claude')", (sid,))
    c.commit()
    c.close()
    p = subprocess.run([sys.executable, str(_REPO / "scripts" / "compute-costs.py")],
                       env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "Traceback" not in p.stderr, p.stderr
    assert "Sessions recorded: 1" in p.stdout and "incomplete: 0" in p.stdout, p.stdout
    c = sqlite3.connect(db)
    assert c.execute("SELECT cost_usd, cost_basis FROM sessions").fetchone() == (0.00714, "subscription")
    print("  ok  compute-costs main(): a pre-plan config.toml runs the cost pass, exit 0")


def test_main_reports_unpriced_models_once_each():
    home = Path(tempfile.mkdtemp())
    proj = home / ".claude" / "projects" / "-x"
    env = _cost_pass_env(home, _PRE_PLAN_CONFIG)
    db = home / ".session-browser" / "registry.db"
    db.parent.mkdir(parents=True)
    c = indexer.connect(db)
    for i, sid in enumerate(("0a1b2c3d-1111-4222-8333-44445555666%d" % k for k in range(2))):
        _write_jsonl(proj / f"{sid}.jsonl", [
            {"type": "user", "cwd": "/x", "timestamp": "2026-11-29T10:00:00Z",
             "promptSource": "typed", "message": {"role": "user", "content": "hello"}},
            _asst(f"m{i}a", {"output_tokens": 1}, model="claude-fable-9"),
            _asst(f"m{i}b", {"output_tokens": 1}, model="claude-fable-9")])
        c.execute("INSERT INTO sessions (session_id, cli_source) VALUES (?, 'claude')", (sid,))
    c.commit()
    c.close()
    p = subprocess.run([sys.executable, str(_REPO / "scripts" / "compute-costs.py")],
                       env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "Sessions recorded: 2" in p.stdout and "incomplete: 2" in p.stdout, p.stdout
    lines = [ln for ln in (p.stdout + p.stderr).splitlines() if "claude-fable-9" in ln]
    assert len(lines) == 1 and "4 event" in lines[0], lines
    print("  ok  compute-costs main(): one line per unpriced model with its event count")


# --- Task 5 fix round 1 ---
def test_legacy_figure_kept_when_nothing_is_priced():
    """A re-cost whose every event is on a model pricing.json lacks has no new figure to
    offer: a 'legacy' row keeps its stored cost and label (the office-laptop rule — no row
    loses a value it had) while its tokens and events are still refreshed. A row with any
    other basis is written as before (NULL, incomplete)."""
    conn = _db_with_session()
    conn.execute("UPDATE sessions SET cost_usd = 7.25, cost_basis = 'legacy', cost_complete = 0, "
                 "price_version = 'old', cost_billed_usd = NULL")
    usage.replace_session_events(conn, "s1", [_stored("e1", "gpt-9-max", output_tokens=40)])
    r = usage.rollup_session(conn, "s1", _SUBSCRIPTION)
    kept = (7.25, "legacy", 0, "old", None)
    assert (r["cost_usd"], r["cost_basis"], r["cost_complete"], r["price_version"],
            r["cost_billed_usd"]) == kept, r
    assert _session_row(conn, "s1", "cost_usd", "cost_basis", "cost_complete", "price_version",
                        "cost_billed_usd") == kept
    row = _session_row(conn, "s1", "output_tokens", "model_used", "cost_computed_at")
    assert row[:2] == (40, "gpt-9-max") and row[2], row
    assert r["output_tokens"] == 40 and r["model_used"] == "gpt-9-max", r
    # Not legacy: the unpriced figure is written as it always was.
    conn = _db_with_session("s2")
    conn.execute("UPDATE sessions SET cost_usd = 3.0, cost_basis = 'subscription'")
    usage.replace_session_events(conn, "s2", [_stored("e2", "gpt-9-max", "s2", output_tokens=1)])
    r = usage.rollup_session(conn, "s2", _SUBSCRIPTION)
    assert (r["cost_usd"], r["cost_basis"], r["cost_complete"]) == (None, "subscription", 0), r
    print("  ok  roll-up: nothing priced keeps a legacy row's figure; other rows unchanged")


def test_legacy_row_with_a_priced_event_takes_the_new_figure():
    conn = _db_with_session()
    conn.execute("UPDATE sessions SET cost_usd = 7.25, cost_basis = 'legacy', cost_complete = 0")
    usage.replace_session_events(conn, "s1", [
        _stored("e1", "gpt-9-max", output_tokens=40),
        _stored("e2", "claude-opus-5-5", output_tokens=M)])
    r = usage.rollup_session(conn, "s1", _SUBSCRIPTION)
    assert (r["cost_usd"], r["cost_basis"], r["cost_complete"]) == (20.0, "subscription", 0), r
    assert _session_row(conn, "s1", "cost_usd", "cost_basis") == (20.0, "subscription")
    print("  ok  roll-up: a legacy row with any priced event takes the new figure and basis")


def test_vault_pass_survives_a_bad_copy():
    """One vault copy the reader can make nothing of (a non-numeric Codex count) keeps
    its legacy figure; the rows before and after it are still re-costed and committed,
    and the pass exits 0 with nothing on stderr. (A copy whose re-cost raises is one
    `  ! <sid>:` stderr line and a rolled-back row: see
    test_vault_pass_commits_each_row_and_rolls_back_a_failed_one.)"""
    home = Path(tempfile.mkdtemp())
    vault = home / "vault" / "raw" / "2026" / "11"
    good = ["0a1b2c3d-1111-4222-8333-44445555666%d" % k for k in range(2)]
    bad = "019e18fa-0d21-7461-922c-5ccaad36df05"
    for k, sid in enumerate(good):
        _write_jsonl(vault / f"{sid}.jsonl", [
            {"type": "user", "cwd": "/x", "timestamp": "2026-11-29T10:00:00Z",
             "promptSource": "typed", "message": {"role": "user", "content": "hello"}},
            _asst(f"msg_{k}", {"output_tokens": 5})])
    _write_jsonl(vault / f"{bad}.jsonl", [
        {"timestamp": "2026-11-29T10:00:00Z", "type": "session_meta",
         "payload": {"id": bad, "timestamp": "2026-11-29T10:00:00Z", "cwd": "/x"}},
        {"timestamp": "2026-11-29T10:00:01Z", "type": "turn_context",
         "payload": {"cwd": "/x", "model": "gpt-5.5"}},
        {"timestamp": "2026-11-29T10:00:02Z", "type": "event_msg",
         "payload": {"type": "user_message", "message": "hi"}},
        {"timestamp": "2026-11-29T10:00:03Z", "type": "event_msg", "payload": {
            "type": "token_count", "info": {"total_token_usage": {"input_tokens": "lots"}}}}])
    env = _cost_pass_env(home, _PRE_PLAN_CONFIG + f"""
[sources.codex]
enabled = true
sessions_dir = "{home}/codex-sessions"

[reasoning]
archive_dir = "{home}/vault"
""")
    db = home / ".session-browser" / "registry.db"
    db.parent.mkdir(parents=True)
    c = indexer.connect(db)
    c.executemany("INSERT INTO sessions (session_id, cli_source, cost_usd, cost_basis, "
                  "cost_complete) VALUES (?, ?, 9.0, 'legacy', 0)",
                  [(good[0], "claude"), (bad, "codex"), (good[1], "claude")])
    c.commit()
    c.close()
    p = subprocess.run([sys.executable, str(_REPO / "scripts" / "compute-costs.py"),
                        "--legacy-from-vault"], env=env, capture_output=True, text=True,
                       timeout=120)
    assert p.returncode == 0 and "Traceback" not in p.stderr, p.stdout + p.stderr
    errs = [ln for ln in p.stderr.splitlines() if ln.strip()]
    assert errs == [], errs
    assert "Re-costed 2 legacy sessions" in p.stdout and "1 remain legacy" in p.stdout, p.stdout
    c = sqlite3.connect(db)
    got = dict(c.execute("SELECT session_id, cost_basis FROM sessions").fetchall())
    assert got == {good[0]: "subscription", bad: "legacy", good[1]: "subscription"}, got
    print("  ok  --legacy-from-vault: a copy with unreadable counts stays legacy; the others are re-costed")


def test_invalid_pricing_json_does_not_crash_the_cost_pass():
    """Invalid JSON, and valid JSON of the wrong shape, are both one stderr line naming
    pricing.json; main() returns normally and records nothing."""
    for text in ("{not json", "[]", '{"models": 5}', '{"models": [5]}'):
        bad = Path(tempfile.mkdtemp()) / "pricing.json"
        bad.write_text(text)
        conn = _db_with_session("s1")
        conn.execute("UPDATE sessions SET cost_usd = 4.5, cost_basis = 'subscription'")
        conn.commit()
        db = conn.execute("PRAGMA database_list").fetchone()[2]
        conn.close()
        out, err = _with_pricing_path(bad, lambda: _run_cost_pass(
            db, {"claude": _LoopAdapter([Path("/t/s1.jsonl")])}, {"claude": _one_event}))
        lines = err.splitlines()
        assert len(lines) == 1 and "pricing.json" in lines[0] and "skipped" in lines[0], (
            text, lines)
        c = sqlite3.connect(db)
        assert c.execute("SELECT COUNT(*) FROM usage_events").fetchone()[0] == 0, text
        assert c.execute("SELECT cost_usd FROM sessions").fetchone() == (4.5,), text
        c.close()
    print("  ok  compute-costs main(): invalid or wrong-shape pricing.json is one stderr "
          "line, exit 0, nothing written")


def _header_adapter(name, sid, last_activity, start_time):
    from sources.base import SessionHeader

    class A:
        def parse_header(self, path):
            return SessionHeader(session_id=sid, cli_source=name, project_path="/p", cwd="/x",
                                 folder_name="x", start_time=start_time,
                                 last_activity=last_activity, first_message="hi", turn_count=1)
    a = A()
    a.name = name
    return a


def test_aggregate_without_last_activity_is_dated_by_start_time():
    def extract(path, sid):
        return [UsageEvent(event_id=f"{sid}:claude-opus-5-5", session_id=sid, cli_source="codex",
                           model="claude-opus-5-5", output_tokens=M, is_aggregate=True)]
    conn = _db_with_session()
    r = _with_extractors({"codex": extract}, lambda: usage.record_session(
        Path("x"), _header_adapter("codex", "s1", "", "2026-11-29T09:00:00.000Z"), conn))
    assert _one(conn, "SELECT ts, list_usd FROM usage_events") == ("2026-11-29T09:00:00.000Z", 20.0)
    assert r["cost_usd"] == 20.0, r
    print("  ok  record_session: an aggregate with no last_activity is dated by start_time")


def test_skipped_unstorable_event_makes_the_session_incomplete():
    def extract(path, sid):
        base = dict(session_id=sid, cli_source="claude", ts="2026-11-29T10:00:00Z",
                    model="claude-opus-5-5")
        return [UsageEvent(event_id="ok", output_tokens=M, **base),
                UsageEvent(event_id="huge", output_tokens=2 ** 64, **base)]
    conn = _db_with_session()
    with redirect_stderr(io.StringIO()):
        r = _with_extractors({"claude": extract},
                             lambda: usage.record_session(Path("x"), _FakeAdapter("claude"), conn))
    assert (r["cost_usd"], r["cost_complete"]) == (20.0, 0), r
    assert _session_row(conn, "s1", "cost_complete") == (0,)
    print("  ok  record_session: an event too large to store leaves the session incomplete")


# --- final whole-branch review fixes ---
from contextlib import redirect_stdout  # noqa: E402


class _LoopAdapter:
    """A source for main()'s default loop: discovers `paths`; each file's session id
    is its stem."""
    name = "claude"

    def __init__(self, paths):
        self._paths = list(paths)

    def discover(self):
        return iter(self._paths)

    def session_id_for_path(self, p):
        return Path(p).stem

    def parse_header(self, path):
        return _FakeHeader(Path(path).stem)


def _one_event(path, sid):
    """An extractor: one priced claude-opus-5-5 event of 1M output tokens ($20)."""
    return [UsageEvent(event_id=f"{sid}-e1", session_id=sid, cli_source="claude",
                       ts="2026-11-29T10:00:00Z", model="claude-opus-5-5", output_tokens=M)]


def _run_cost_pass(db_path: str, registry: dict, extractors: dict) -> tuple[str, str]:
    """Run compute-costs main() in-process over `db_path` with `registry` as the sources
    and `extractors` as usage_extractors.EXTRACTORS. Returns (stdout, stderr). Never
    opens the configured registry: indexer.connect is pinned to db_path throughout."""
    saved = (sys.argv, cc.build_source_registry, indexer.connect)
    orig = indexer.connect
    sys.argv = ["compute-costs.py"]
    cc.build_source_registry = lambda *a, **k: registry
    indexer.connect = lambda *a, **k: orig(db_path)
    out, err = io.StringIO(), io.StringIO()
    try:
        with redirect_stdout(out), redirect_stderr(err):
            _with_extractors(extractors, cc.main)
    finally:
        sys.argv, cc.build_source_registry, indexer.connect = saved
    return out.getvalue(), err.getvalue()


def _committed_db(*sids: str) -> str:
    """A temp registry file holding a committed bare `sessions` row per sid; its path."""
    conn = _temp_db()
    conn.executemany("INSERT INTO sessions (session_id, cli_source) VALUES (?, 'claude')",
                     [(s,) for s in sids])
    conn.commit()
    path = conn.execute("PRAGMA database_list").fetchone()[2]
    conn.close()
    return path


def test_cost_pass_holds_no_write_lock_while_parsing():
    """While the second transcript is being read, the first one's writes are already
    committed: a second connection that will not wait at all (busy_timeout 0) can take
    the write lock."""
    db = _committed_db("s1", "s2")
    probes = []

    def extract(path, sid):
        if sid == "s2":
            probe = sqlite3.connect(db, timeout=0, isolation_level=None)
            try:
                probe.execute("PRAGMA busy_timeout = 0")
                probe.execute("BEGIN IMMEDIATE")
                probe.execute("COMMIT")
                probes.append("ok")
            except sqlite3.OperationalError as e:
                probes.append(str(e))
            finally:
                probe.close()
        return _one_event(path, sid)

    out, err = _run_cost_pass(db, {"claude": _LoopAdapter(
        [Path("/t/s1.jsonl"), Path("/t/s2.jsonl")])}, {"claude": extract})
    assert probes == ["ok"], probes
    assert "Sessions recorded: 2" in out, out + err
    c = sqlite3.connect(db)
    assert dict(c.execute("SELECT session_id, cost_usd FROM sessions")) == {"s1": 20.0, "s2": 20.0}
    print("  ok  compute-costs main(): no write transaction is open while a transcript is parsed")


def test_cost_pass_rolls_back_a_file_that_fails_after_replacing_events():
    """s2's roll-up raises after its events were replaced: s2 keeps its previous events
    and figures, and s1 and s3 are recorded and committed."""
    db = _committed_db("s1", "s2", "s3")
    c = indexer.connect(db)
    usage.replace_session_events(c, "s2", [_stored("old", "claude-opus-5-5", "s2", output_tokens=5)])
    c.execute("UPDATE sessions SET cost_usd = 7.5, cost_basis = 'subscription', output_tokens = 5 "
              "WHERE session_id = 's2'")
    c.commit()
    c.close()
    real_rollup = usage.rollup_session

    def rollup(conn, sid, *a, **k):
        if sid == "s2":
            raise RuntimeError("boom after replace")
        return real_rollup(conn, sid, *a, **k)

    usage.rollup_session = rollup
    try:
        out, err = _run_cost_pass(db, {"claude": _LoopAdapter(
            [Path(f"/t/{s}.jsonl") for s in ("s1", "s2", "s3")])}, {"claude": _one_event})
    finally:
        usage.rollup_session = real_rollup
    assert "boom after replace" in err and "Sessions recorded: 2" in out, out + err
    c = sqlite3.connect(db)
    owners = sorted(tuple(r) for r in c.execute("SELECT session_id, event_id FROM usage_events"))
    assert owners == [("s1", "s1-e1"), ("s2", "old"), ("s3", "s3-e1")], owners
    got = {r[0]: r[1:] for r in c.execute(
        "SELECT session_id, cost_usd, output_tokens FROM sessions")}
    assert got == {"s1": (20.0, M), "s2": (7.5, 5), "s3": (20.0, M)}, got
    print("  ok  compute-costs main(): a file failing after its events were replaced is "
          "rolled back; the others are committed")


def _vault_rows(vault: Path, sids: list[str]) -> str:
    """Committed legacy rows for `sids`, each with a vault copy holding one 5-token message."""
    for k, sid in enumerate(sids):
        _write_jsonl(vault / "raw" / "2026" / "11" / f"{sid}.jsonl",
                     [_asst(f"msg_{sid}", {"output_tokens": 5})])
    db = _committed_db(*sids)
    c = sqlite3.connect(db)
    c.execute("UPDATE sessions SET cost_usd = 9.0, cost_basis = 'legacy', cost_complete = 0")
    c.commit()
    c.close()
    return db


def test_vault_pass_commits_each_row_and_rolls_back_a_failed_one():
    vault = Path(tempfile.mkdtemp())
    db = _vault_rows(vault, ["va", "vb", "vc"])
    c = indexer.connect(db)
    usage.replace_session_events(c, "vb", [_stored("old", "claude-opus-5-5", "vb", output_tokens=5)])
    c.commit()
    real_rollup = usage.rollup_session

    def rollup(conn, sid, *a, **k):
        if sid == "vb":
            raise RuntimeError("boom after replace")
        return real_rollup(conn, sid, *a, **k)

    usage.rollup_session = rollup
    err = io.StringIO()
    try:
        with redirect_stderr(err):
            n = _with_archive(vault, lambda: cc.recost_legacy_from_vault(
                c, {"claude": _VaultAdapter(None)}))
    finally:
        usage.rollup_session = real_rollup
    assert n == 2 and err.getvalue().splitlines() == ["  ! vb: boom after replace"], (
        n, err.getvalue())
    # A separate connection sees only what was committed; the pass itself committed it.
    fresh = sqlite3.connect(db)
    owners = sorted(tuple(r) for r in fresh.execute("SELECT session_id, event_id FROM usage_events"))
    assert owners == [("va", "msg_va"), ("vb", "old"), ("vc", "msg_vc")], owners
    got = dict(fresh.execute("SELECT session_id, cost_basis FROM sessions"))
    assert got == {"va": "subscription", "vb": "legacy", "vc": "subscription"}, got
    assert not c.in_transaction
    print("  ok  --legacy-from-vault: each row is committed; a failed row is rolled back")


def test_vault_pass_walks_the_vault_once():
    vault = Path(tempfile.mkdtemp())
    db = _vault_rows(vault, ["wa", "wb", "wc"])
    c = indexer.connect(db)
    calls = []
    real_index, real_find = reasoning.archived_raw_index, reasoning.find_archived_raw

    def index():
        calls.append(1)
        return real_index()

    def find(sid):
        raise AssertionError("find_archived_raw walks the whole vault per row")

    reasoning.archived_raw_index, reasoning.find_archived_raw = index, find
    try:
        with redirect_stderr(io.StringIO()):
            n = _with_archive(vault, lambda: cc.recost_legacy_from_vault(
                c, {"claude": _VaultAdapter(None)}))
    finally:
        reasoning.archived_raw_index, reasoning.find_archived_raw = real_index, real_find
    assert (n, len(calls)) == (3, 1), (n, calls)
    print("  ok  --legacy-from-vault: the vault is indexed once, not walked per row")


def test_model_used_is_the_main_threads_model():
    conn = _db_with_session()
    usage.replace_session_events(conn, "s1", [
        _stored("e1", "claude-opus-5-5", output_tokens=100),
        _stored("e2", "claude-sonnet-5-5", output_tokens=5_000, is_subagent=True),
        _stored("e3", "claude-sonnet-5-5", output_tokens=5_000, is_subagent=True)])
    r = usage.rollup_session(conn, "s1", _SUBSCRIPTION)
    assert r["model_used"] == "claude-opus-5-5", r
    assert json.loads(r["models_used"]) == ["claude-opus-5-5", "claude-sonnet-5-5"], r
    assert _session_row(conn, "s1", "model_used") == ("claude-opus-5-5",)
    print("  ok  roll-up: model_used is the main thread's model, not a busier subagent's")


def test_model_used_falls_back_to_subagents_without_a_main_thread():
    conn = _db_with_session()
    usage.replace_session_events(conn, "s1", [
        _stored("e1", "claude-sonnet-5-5", output_tokens=10, is_subagent=True),
        _stored("e2", "claude-haiku-5-5", output_tokens=50, is_subagent=True)])
    r = usage.rollup_session(conn, "s1", _SUBSCRIPTION)
    assert r["model_used"] == "claude-haiku-5-5", r
    assert json.loads(r["models_used"]) == ["claude-haiku-5-5", "claude-sonnet-5-5"], r
    print("  ok  roll-up: with only subagent events, model_used is the heaviest subagent model")


def test_model_used_is_stable_across_upsert_and_rollup():
    """The hook's upsert writes the transcript header's model, and that is the label: the
    cost pass's roll-up never overwrites a non-empty model_used (a busier subagent model
    here included), so the column does not flip between the two writers."""
    from sources.base import SessionHeader
    conn = _temp_db()
    header = SessionHeader(session_id="s1", cli_source="claude", project_path="/p", cwd="/x",
                           folder_name="x", start_time="2026-11-29T09:00:00Z",
                           last_activity="2026-11-29T10:00:00Z", first_message="hi",
                           turn_count=1, model_used="claude-opus-5-5")
    usage.replace_session_events(conn, "s1", [
        _stored("e1", "claude-opus-5-5", output_tokens=100),
        _stored("e2", "claude-sonnet-5-5", output_tokens=10_000, is_subagent=True)])
    seen = []
    for step in (lambda: indexer.upsert(header, conn),
                 lambda: usage.rollup_session(conn, "s1", _SUBSCRIPTION),
                 lambda: indexer.upsert(header, conn),
                 lambda: usage.rollup_session(conn, "s1", _SUBSCRIPTION)):
        step()
        seen.append(_session_row(conn, "s1", "model_used")[0])
    assert seen == ["claude-opus-5-5"] * 4, seen
    print("  ok  model_used: the header's label survives every upsert and roll-up, never flip-flops")


def test_record_session_without_a_registry_row_stores_nothing():
    conn = _db_with_session("s1")
    r = _with_extractors({"claude": _one_event},
                         lambda: usage.record_session(Path("x"), _FakeAdapter("claude", "ghost"), conn))
    assert r is None, r
    assert conn.execute("SELECT COUNT(*) FROM usage_events").fetchone()[0] == 0
    print("  ok  record_session: a transcript with no `sessions` row stores no events")


# --- Task 11: session-end pricing, doctor, OpenCode drift ---
import re  # noqa: E402
import shutil  # noqa: E402
from datetime import date, datetime, timedelta, timezone  # noqa: E402


def _load_test_module(name: str):
    """Import a sibling test file as a module, for its fixtures (nothing runs on import)."""
    spec = _ilu.spec_from_file_location(f"_{name}", _REPO / "tests" / f"{name}.py")
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pinned_connect(db_path: str, busy_ms: int | None = None):
    """A stand-in for indexer.connect that always opens `db_path` (optionally with a
    shorter busy_timeout), so nothing under test can reach the configured registry."""
    orig = indexer.connect

    def connect(*a, **k):
        c = orig(db_path)
        if busy_ms is not None:
            c.execute(f"PRAGMA busy_timeout = {int(busy_ms)}")
        return c
    return connect


def _safely(db_path: str, path, adapter, extractors, busy_ms: int | None = None,
            force: bool = False):
    """usage.record_session_safely() over `db_path` with `extractors`; (result, stderr)."""
    saved = indexer.connect
    indexer.connect = _pinned_connect(db_path, busy_ms)
    err = io.StringIO()
    try:
        with redirect_stderr(err):
            r = _with_extractors(extractors, lambda: usage.record_session_safely(
                path, adapter, force=force))
    finally:
        indexer.connect = saved
    return r, err.getvalue()


class _ReadingAdapter(_FakeAdapter):
    """Reads the transcript the way a real adapter does — so an unreadable one raises."""
    def parse_header(self, path):
        Path(path).read_text()
        return _FakeHeader(self._sid)


def test_record_session_safely_never_raises():
    db = _committed_db("s1")
    # 1. An unreadable transcript (a directory where the file should be): one line, None.
    r, err = _safely(db, Path(tempfile.mkdtemp()), _ReadingAdapter("claude", "s1"),
                     {"claude": _one_event})
    assert r == "error", r
    assert len(err.splitlines()) == 1 and err.startswith("[usage] "), repr(err)
    # 2. A registry another process holds the write lock on, past busy_timeout.
    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    try:
        r, err = _safely(db, Path("/t/s1.jsonl"), _FakeAdapter("claude", "s1"),
                         {"claude": _one_event}, busy_ms=50)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert r == "error", r
    assert len(err.splitlines()) == 1 and err.startswith("[usage] ") and "locked" in err, repr(err)
    c = sqlite3.connect(db)
    assert c.execute("SELECT cost_usd FROM sessions").fetchone() == (None,)
    assert c.execute("SELECT COUNT(*) FROM usage_events").fetchone() == (0,)
    c.close()
    # 3. The normal case: committed, visible to a fresh connection, silent.
    r, err = _safely(db, Path("/t/s1.jsonl"), _FakeAdapter("claude", "s1"), {"claude": _one_event})
    assert r == "priced" and err == "", (r, err)
    c = sqlite3.connect(db)
    assert c.execute("SELECT cost_usd, cost_basis FROM sessions").fetchone() == (20.0, "subscription")
    c.close()
    print("  ok  record_session_safely: unreadable path / locked DB -> 'error' and one [usage] line")


def test_record_session_safely_holds_no_write_lock_while_parsing():
    db = _committed_db("s1")
    probes = []

    def extract(path, sid):
        probe = sqlite3.connect(db, timeout=0, isolation_level=None)
        try:
            probe.execute("PRAGMA busy_timeout = 0")
            probe.execute("BEGIN IMMEDIATE")
            probe.execute("COMMIT")
            probes.append("ok")
        except sqlite3.OperationalError as e:
            probes.append(str(e))
        finally:
            probe.close()
        return _one_event(path, sid)

    _, err = _safely(db, Path("/t/s1.jsonl"), _FakeAdapter("claude", "s1"), {"claude": extract})
    assert probes == ["ok"] and err == "", (probes, err)
    print("  ok  record_session_safely: another writer can lock the registry during extraction")


def test_record_session_safely_skips_without_a_pricing_table():
    """No pricing.json: pricing against an empty table would overwrite stored figures
    with NULL, so — as in the nightly pass — nothing is recorded."""
    db = _committed_db("s1")
    c = sqlite3.connect(db)
    c.execute("UPDATE sessions SET cost_usd = 3.5, cost_basis = 'legacy'")
    c.commit()
    c.close()
    missing = Path(tempfile.mkdtemp()) / "pricing.json"
    _, err = _with_pricing_path(missing, lambda: _safely(
        db, Path("/t/s1.jsonl"), _FakeAdapter("claude", "s1"), {"claude": _one_event}))
    assert err == "", err
    c = sqlite3.connect(db)
    assert c.execute("SELECT cost_usd, cost_basis FROM sessions").fetchone() == (3.5, "legacy")
    assert c.execute("SELECT COUNT(*) FROM usage_events").fetchone() == (0,)
    c.close()
    print("  ok  record_session_safely: no pricing table -> nothing written, stored cost kept")


_CLAUDE_SID = "0a1b2c3d-1111-4222-8333-444455556666"


def _claude_transcript(root: Path, sid: str = _CLAUDE_SID) -> Path:
    """A one-turn Claude Code transcript under <root>/-x/: one typed prompt, msg_A."""
    return _write_jsonl(root / "-x" / f"{sid}.jsonl", [
        {"type": "user", "cwd": "/x", "timestamp": "2026-11-29T10:00:00Z",
         "promptSource": "typed", "message": {"role": "user", "content": "hello"}},
        _asst("msg_A", _USAGE_A)])


def _run_session_hook(db: str, payload: dict, tmp: Path) -> list:
    """Run scripts/session-hook.py main() in-process with every side channel pinned to
    `tmp`: the registry to `db`, logs and the race-guard file under tmp, and
    subprocess.Popen replaced by a recorder. Returns the recorded (argv, kwargs) spawns."""
    import hookstate  # noqa: F401 — main() imports it; make sure HOOK_STATE is ours
    hook = _load_script("session-hook")
    spawns = []
    saved = (indexer.connect, subprocess.Popen, sys.stdin, sbconfig.LOG_DIR,
             sbconfig.HOOK_STATE, sbconfig.ensure_dirs)
    indexer.connect = _pinned_connect(db)
    subprocess.Popen = lambda argv, **kw: spawns.append((list(argv), kw)) or types.SimpleNamespace(pid=1)
    sys.stdin = io.StringIO(json.dumps(payload))
    sbconfig.LOG_DIR = tmp / "logs"
    sbconfig.LOG_DIR.mkdir(exist_ok=True)
    sbconfig.HOOK_STATE = tmp / "hook-state.json"
    sbconfig.ensure_dirs = lambda: None
    try:
        hook.main()
    finally:
        (indexer.connect, subprocess.Popen, sys.stdin, sbconfig.LOG_DIR,
         sbconfig.HOOK_STATE, sbconfig.ensure_dirs) = saved
    return spawns


def test_session_end_hook_prices_the_session():
    """SessionEnd and Stop each spawn the pricing pass as a detached child (never inline:
    the row has no cost when the hook returns); running that child's exact command prices
    the session. A transcript the index excludes spawns nothing."""
    tmp = Path(tempfile.mkdtemp())
    path = _claude_transcript(tmp / "projects")
    db = _committed_db()
    for event in ("SessionEnd", "Stop"):
        spawns = _run_session_hook(db, {"transcript_path": str(path), "hook_event_name": event}, tmp)
        price = [(a, kw) for a, kw in spawns if "--price" in a]
        assert len(price) == 1, (event, spawns)
        argv, kw = price[0]
        assert argv[0] == sys.executable and argv[1].endswith("session-hook.py"), argv
        # SessionEnd's figure is the session's final one: it bypasses the minimum interval.
        assert argv[2:] == ["--price", str(path)] + (["--force"] if event == "SessionEnd" else []), argv
        assert kw.get("start_new_session") is True and kw.get("stdin") == subprocess.DEVNULL, kw
        # Real log files, never the CLI's own pipes (None) or a PIPE nobody reads.
        for stream in ("stdout", "stderr"):
            f = kw.get(stream)
            assert isinstance(f, io.TextIOWrapper) and f.name.endswith("usage-hook.log"), (stream, f)
        c = sqlite3.connect(db)
        assert c.execute("SELECT cost_usd, cost_basis FROM sessions WHERE session_id = ?",
                         (_CLAUDE_SID,)).fetchone() == (None, None), event
        c.close()
    # The detached command itself, run to completion under a pre-plan config.toml.
    home = tmp / "home"
    home.mkdir()
    env = {**_cost_pass_env(home, _PRE_PLAN_CONFIG), "SB_DB": db}
    p = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "Traceback" not in p.stderr, p.stdout + p.stderr
    c = sqlite3.connect(db)
    assert c.execute("SELECT cost_usd, cost_basis FROM sessions WHERE session_id = ?",
                     (_CLAUDE_SID,)).fetchone() == (0.00714, "subscription")
    c.close()
    # A headless run the index excludes: no row, no spawn of any kind.
    sdk = _write_jsonl(tmp / "projects" / "-x" / "11111111-2222-4333-8444-555555555555.jsonl", [
        {"type": "user", "entrypoint": "sdk-cli", "cwd": "/x", "timestamp": "2026-11-29T10:00:00Z",
         "message": {"role": "user", "content": "summarise"}}])
    assert _run_session_hook(db, {"transcript_path": str(sdk),
                                  "hook_event_name": "SessionEnd"}, tmp) == []
    print("  ok  session hook: SessionEnd/Stop price in a detached child; the child prices the row")


def test_session_hook_price_mode_always_exits_zero():
    """`session-hook.py --price` with a missing file, no path, or an unreadable registry
    exits 0 and prints no traceback — the same contract as the hook itself."""
    tmp = Path(tempfile.mkdtemp())
    env = {**_cost_pass_env(tmp, _PRE_PLAN_CONFIG), "SB_DB": str(tmp / "no" / "such" / "r.db")}
    hook = str(_REPO / "scripts" / "session-hook.py")
    for extra in (["--price", str(tmp / "gone.jsonl")], ["--price"],
                  ["--price", str(_claude_transcript(tmp / "projects"))]):
        p = subprocess.run([sys.executable, hook, *extra], env=env, capture_output=True,
                           text=True, timeout=60, stdin=subprocess.DEVNULL)
        assert p.returncode == 0 and "Traceback" not in p.stderr, (extra, p.stderr)
        assert len(p.stderr.splitlines()) <= 1, (extra, p.stderr)
    print("  ok  session-hook --price exits 0 on every failure path")


class _WatchedAdapter:
    """A watcher source: every .jsonl is a session named by its stem, header from a fixed
    template (cli_source codex), so the handler's real upsert path runs."""
    name = "codex"

    def session_id_for_path(self, p):
        return Path(p).stem if str(p).endswith(".jsonl") else None

    def parse_header(self, path):
        from sources.base import SessionHeader
        return SessionHeader(session_id=Path(path).stem, cli_source="codex",
                             project_path=str(Path(path).parent),
                             cwd="/x", folder_name="x", start_time="2026-11-29T09:00:00Z",
                             last_activity="2026-11-29T10:00:00Z", first_message="hi",
                             turn_count=1)


def _codex_event(path, sid):
    return [UsageEvent(event_id=f"{sid}:claude-opus-5-5", session_id=sid, cli_source="codex",
                       ts="2026-11-29T10:00:00Z", model="claude-opus-5-5", output_tokens=M,
                       is_aggregate=True)]


def test_watcher_prices_after_upsert_and_never_on_delete():
    import watcher
    tmp = Path(tempfile.mkdtemp())
    db = _committed_db()
    logged = []
    saved = (indexer.connect, watcher._log, sbconfig.HOOK_STATE)
    indexer.connect = _pinned_connect(db)
    watcher._log = logged.append
    sbconfig.HOOK_STATE = tmp / "hook-state.json"
    err = io.StringIO()
    try:
        h = watcher._Handler(_WatchedAdapter())
        live = tmp / "cx-live.jsonl"
        live.write_text("{}\n")
        with redirect_stderr(err):
            _with_extractors({"codex": _codex_event}, lambda: h._process(str(live)))
        c = sqlite3.connect(db)
        assert c.execute("SELECT cost_usd, cost_basis FROM sessions WHERE session_id = 'cx-live'"
                         ).fetchone() == (20.0, "subscription"), logged
        c.close()
        # A failing cost pass costs one stderr line; the row is still indexed and the
        # handler returns normally (the daemon keeps running).
        def boom(path, sid):
            raise RuntimeError("extractor exploded")
        bad = tmp / "cx-bad.jsonl"
        bad.write_text("{}\n")
        with redirect_stderr(err):
            _with_extractors({"codex": boom}, lambda: h._process(str(bad)))
        assert [ln for ln in err.getvalue().splitlines() if "extractor exploded" in ln] == [
            "[usage] " + str(bad) + ": extractor exploded"], err.getvalue()
        c = sqlite3.connect(db)
        assert c.execute("SELECT cost_usd FROM sessions WHERE session_id = 'cx-bad'"
                         ).fetchone() == (None,)
        c.close()
        # A delete is an archive, never a cost pass.
        calls = []
        saved_safe = usage.record_session_safely
        usage.record_session_safely = lambda *a, **k: calls.append(a)
        try:
            live.unlink()
            h.on_deleted(types.SimpleNamespace(is_directory=False, src_path=str(live)))
        finally:
            usage.record_session_safely = saved_safe
        assert calls == [], calls
        assert any("archive [codex] cx-live" in ln for ln in logged), logged
    finally:
        indexer.connect, watcher._log, sbconfig.HOOK_STATE = saved
    print("  ok  watcher: prices after a successful upsert, survives a failing pass, not on delete")


def test_watcher_never_runs_two_passes_for_one_path_at_once():
    """A live transcript settles again while its (slow) pass is still running: the second
    settle does not start a parallel parse — it re-runs once the first finishes."""
    import threading
    import watcher
    h = watcher._Handler(_WatchedAdapter())
    started, release = threading.Event(), threading.Event()
    runs, active, peak = [], [0], [0]

    forces = []

    def slow(path, adapter, force=False):
        active[0] += 1
        peak[0] = max(peak[0], active[0])
        runs.append(path)
        forces.append(force)
        if len(runs) == 1:
            started.set()
            release.wait(10)
        active[0] -= 1

    saved = usage.record_session_safely
    usage.record_session_safely = slow
    try:
        t = threading.Thread(target=h._price, args=(Path("/t/a.jsonl"),))
        t.start()
        assert started.wait(10)
        h._price(Path("/t/a.jsonl"))      # arrives mid-pass: queued, returns at once
        h._price(Path("/t/a.jsonl"))      # a second one folds into the same re-run
        release.set()
        t.join(10)
    finally:
        usage.record_session_safely = saved
    assert runs == [Path("/t/a.jsonl")] * 2 and peak[0] == 1, (runs, peak)
    # The repeat is forced: the pass it follows just set cost_computed_at, so an
    # unforced repeat would always be skipped by the minimum interval.
    assert forces == [False, True], forces
    print("  ok  watcher: one cost pass per path at a time; a settle mid-pass re-runs once, forced")


def test_opencode_hook_prices_after_its_upsert():
    """The real hook (owning its connection) prices the root right after the upsert, with
    OpenCode's own recorded cost as the billed figure. A caller that passes its own
    connection holds the transaction, so the hook leaves pricing to it."""
    smoke = _load_test_module("test_smoke")
    hook = _load_script("opencode-hook")
    tmp = Path(tempfile.mkdtemp())
    src = smoke._oc_source(tmp)
    db = _committed_db()
    caller = _temp_db()              # opened before indexer.connect is pinned to `db`
    saved = (indexer.connect, sbconfig.HOOK_STATE)
    indexer.connect = _pinned_connect(db)
    sbconfig.HOOK_STATE = tmp / "hook-state.json"
    try:
        err = io.StringIO()
        with redirect_stderr(err):
            assert hook.run(smoke._OC_ROOT, adapter=src, spawn=False) == smoke._OC_ROOT
        assert "not verified complete" not in err.getvalue(), err.getvalue()   # a verified read
        c = sqlite3.connect(db)
        assert c.execute("SELECT cost_basis, cost_billed_usd FROM sessions WHERE session_id = ?",
                         (smoke._OC_ROOT,)).fetchone() == ("source", 0.0185)
        # One event per assistant message of the mirror, the embedded child's included,
        # each carrying the cost OpenCode recorded for it.
        per_message = [("msg_a1", 0, 0.0125), ("msg_a2", 0, 0.001), ("msg_a3", 0, 0.0),
                       ("msg_c2", 0, 0.005)]
        events = lambda: c.execute(  # noqa: E731
            "SELECT event_id, is_aggregate, source_usd FROM usage_events "
            "WHERE session_id = ? ORDER BY event_id", (smoke._OC_ROOT,)).fetchall()
        assert events() == per_message, events()
        # Priced seconds ago (well inside PRICE_MIN_INTERVAL_S) with a figure the next pass
        # must replace: OpenCode has no session-end event, so its hook always prices.
        fresh = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        c.execute("UPDATE sessions SET cost_billed_usd = 9.99, cost_computed_at = ? "
                  "WHERE session_id = ?", (fresh, smoke._OC_ROOT))
        c.commit()
        assert hook.run(smoke._OC_ROOT, adapter=src, spawn=False) == smoke._OC_ROOT
        assert c.execute("SELECT cost_billed_usd FROM sessions WHERE session_id = ?",
                         (smoke._OC_ROOT,)).fetchone() == (0.0185,)
        assert events() == per_message, events()
        c.close()
        assert hook.run(smoke._OC_ROOT, adapter=src, conn=caller, spawn=False) == smoke._OC_ROOT
        caller.commit()
        row = tuple(caller.execute("SELECT cost_basis, cost_billed_usd FROM sessions").fetchone())
        assert row == (None, None), row
        assert caller.execute("SELECT COUNT(*) FROM usage_events").fetchone()[0] == 0
    finally:
        indexer.connect, sbconfig.HOOK_STATE = saved
        caller.close()
    print("  ok  opencode hook: prices the root after its own upsert, billed at OpenCode's cost")


def _fake_repo(tmp: Path, pricing_version: str) -> Path:
    """A copy of the repo layout doctor.sh can run from without a .venv: every top-level
    entry linked to the real one, except bin/doctor.sh and sbconfig.py (copied, so the
    script's REPO and sbconfig's pricing.json resolve here), a pricing.json carrying
    `pricing_version`, and .venv/bin/python as a wrapper around this interpreter."""
    repo = tmp / "repo"
    repo.mkdir()
    for entry in _REPO.iterdir():
        if entry.name not in (".venv", ".git", "bin", "sbconfig.py", "pricing.json"):
            (repo / entry.name).symlink_to(entry)
    (repo / "bin").mkdir()
    shutil.copy(_REPO / "bin" / "doctor.sh", repo / "bin" / "doctor.sh")
    shutil.copy(_REPO / "sbconfig.py", repo / "sbconfig.py")
    table = json.loads((_REPO / "pricing.json").read_text())
    table["version"] = pricing_version
    (repo / "pricing.json").write_text(json.dumps(table))
    py = repo / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    py.chmod(0o755)
    return repo


def _iso_days_ago(days: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_doctor_reports_unpriced_recent_models():
    tmp = Path(tempfile.mkdtemp())
    stale = (date.today() - timedelta(days=75)).isoformat()
    repo = _fake_repo(tmp, stale)
    home = tmp / "home"
    home.mkdir()
    db = _committed_db("s1", "s2", "old")
    conn = sqlite3.connect(db)
    conn.execute("UPDATE sessions SET cost_usd = 1.0, cost_basis = 'legacy' WHERE session_id = 's2'")
    recent, old = _iso_days_ago(2), _iso_days_ago(45)
    rows = [("e1", "s1", "acme/mystery-1", recent, 10, None, None),
            ("e2", "s1", "acme/mystery-1", recent, 5, None, None),
            ("e3", "s1", "claude-opus-5-5", recent, 10, 0.1, None),      # priced
            ("e4", "s1", "acme/no-tokens", recent, 0, None, None),      # nothing billed
            ("e5", "old", "acme/ancient", old, 10, None, None),         # outside 30 days
            ("e6", "s1", "portkey/glm-x", recent, 10, None, 0.02)]      # cost recorded by the CLI
    conn.executemany("INSERT INTO usage_events (event_id, session_id, cli_source, model, ts, "
                     "output_tokens, list_usd, source_usd) VALUES (?, ?, 'claude', ?, ?, ?, ?, ?)",
                     rows)
    conn.commit()
    conn.close()
    env = {**_cost_pass_env(home, _PRE_PLAN_CONFIG), "SB_DB": db}
    p = subprocess.run(["bash", str(repo / "bin" / "doctor.sh")], env=env, capture_output=True,
                       text=True, timeout=180)
    out = p.stdout
    assert p.returncode == 0 and "Traceback" not in out + p.stderr, out + p.stderr
    days = (date.today() - date.fromisoformat(stale)).days
    assert (f"pricing.json is {days} days old (version {stale}) — check vendor price pages"
            in out), out
    assert "acme/mystery-1 (2 events)" in out, out
    assert "acme/no-tokens" not in out and "acme/ancient" not in out and "claude-opus-5-5 (" not in out, out
    assert "portkey/glm-x" not in out and "1 model(s) used in the last 30 days" in out, out
    assert re.search(r"1 session\(s\).*legacy.*\.venv/bin/python scripts/compute-costs\.py "
                     r"--legacy-from-vault", out), out
    print("  ok  doctor: stale pricing.json, unpriced recent models and legacy rows reported")


def _doctor_costs_block() -> str:
    """The Python of doctor.sh's [costs] section, as its heredoc holds it."""
    text = (_REPO / "bin" / "doctor.sh").read_text()
    blocks = re.findall(r"<<'PYEOF'\n(.*?)\nPYEOF", text, re.S)
    (block,) = [b for b in blocks if "usage_events" in b]
    return block


def test_doctor_cost_checks_skip_a_missing_or_v2_registry():
    tmp = Path(tempfile.mkdtemp())
    v2 = _v2_db_with_row("s1", cost_usd=2.0)
    v2_path = v2.execute("PRAGMA database_list").fetchone()[2]
    v2.close()
    for db in (str(tmp / "no" / "such" / "registry.db"), v2_path):
        env = {**_cost_pass_env(tmp, _PRE_PLAN_CONFIG), "SB_DB": db}
        p = subprocess.run([sys.executable, "-", str(_REPO)], input=_doctor_costs_block(),
                           env=env, capture_output=True, text=True, timeout=60)
        assert p.returncode == 0 and p.stderr == "", (db, p.stderr)
        assert "✗" not in p.stdout and "legacy" not in p.stdout and "events)" not in p.stdout, p.stdout
        assert "pricing.json version" in p.stdout, p.stdout
    assert not (tmp / "no").exists()
    print("  ok  doctor: cost checks skip silently with no registry or a v2 one")


# The installed OpenCode database's schema as of migration 20261010180456 — copied from
# `.schema` of a real opencode.db (read-only), trimmed to the tables the adapter reads.
_OC_20261010_DDL = """
CREATE TABLE `project` (`id` text PRIMARY KEY, `worktree` text NOT NULL, `vcs` text,
    `name` text, `icon_url` text, `icon_color` text, `time_created` integer NOT NULL,
    `time_updated` integer NOT NULL, `time_initialized` integer, `sandboxes` text NOT NULL,
    `commands` text, `icon_url_override` text, `time_active` integer DEFAULT 0 NOT NULL,
    `time_archived` integer);
CREATE TABLE `session` (`id` text PRIMARY KEY, `project_id` text NOT NULL, `parent_id` text,
    `slug` text NOT NULL, `directory` text NOT NULL, `title` text NOT NULL,
    `version` text NOT NULL, `share_url` text, `summary_additions` integer,
    `summary_deletions` integer, `summary_files` integer, `summary_diffs` text,
    `revert` text, `permission` text, `time_created` integer NOT NULL,
    `time_updated` integer NOT NULL, `time_compacting` integer, `time_archived` integer,
    `workspace_id` text, `path` text, `agent` text, `model` text,
    `cost` real DEFAULT 0 NOT NULL, `tokens_input` integer DEFAULT 0 NOT NULL,
    `tokens_output` integer DEFAULT 0 NOT NULL, `tokens_reasoning` integer DEFAULT 0 NOT NULL,
    `tokens_cache_read` integer DEFAULT 0 NOT NULL, `tokens_cache_write` integer DEFAULT 0 NOT NULL,
    `metadata` text);
CREATE TABLE `message` (`id` text PRIMARY KEY, `session_id` text NOT NULL,
    `time_created` integer NOT NULL, `time_updated` integer NOT NULL, `data` text NOT NULL);
CREATE TABLE `part` (`id` text PRIMARY KEY, `message_id` text NOT NULL,
    `session_id` text NOT NULL, `time_created` integer NOT NULL,
    `time_updated` integer NOT NULL, `data` text NOT NULL);
CREATE TABLE "migration" (id TEXT PRIMARY KEY, time_completed INTEGER NOT NULL);
"""


def _oc_20261010_source(tmp: Path, newest_migration: str):
    """An OpenCodeSource over a DB in the 20261010 shape: one root session, one typed
    prompt and one costed assistant reply, migrations up to `newest_migration`."""
    from sources.opencode import OpenCodeSource
    data = tmp / "data"
    data.mkdir(parents=True)
    conn = sqlite3.connect(str(data / "opencode.db"))
    conn.executescript(_OC_20261010_DDL)
    t, sid = 1_793_000_000_000, "ses_e8c0aaaaaaaaRealShape0000001"
    conn.executemany("INSERT INTO migration VALUES (?, ?)", [
        ("20260622202450_simplify_session_input", t), ("20260923013825_project_time_active", t),
        (newest_migration, t)])
    conn.execute("INSERT INTO project (id, worktree, time_created, time_updated, sandboxes, "
                 "time_archived) VALUES ('p1', '/Users/x/proj', ?, ?, '[]', ?)", (t, t, t))
    conn.execute("INSERT INTO session (id, project_id, slug, directory, title, version, "
                 "time_created, time_updated, cost) VALUES (?, 'p1', 'calm-lake', '/Users/x/proj', "
                 "'fix the build', '2.1.4', ?, ?, 0.042)", (sid, t, t + 5000))
    user = {"role": "user", "time": {"created": t + 1000},
            "model": {"providerID": "portkey", "modelID": "gpt-5.4"}}
    reply = {"role": "assistant", "parentID": "msg_u", "providerID": "portkey",
             "modelID": "gpt-5.4", "cost": 0.042, "time": {"created": t + 2000},
             "tokens": {"input": 1200, "output": 300, "reasoning": 0,
                        "cache": {"read": 0, "write": 0}}, "finish": "stop"}
    conn.executemany("INSERT INTO message VALUES (?, ?, ?, ?, ?)", [
        ("msg_u", sid, t + 1000, t + 1000, json.dumps(user)),
        ("msg_a", sid, t + 2000, t + 2000, json.dumps(reply))])
    conn.executemany("INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)", [
        ("prt_1", "msg_u", sid, t + 1000, t + 1000, json.dumps({"type": "text", "text": "fix the build"})),
        ("prt_2", "msg_a", sid, t + 2000, t + 2000, json.dumps({"type": "text", "text": "done"}))])
    conn.commit()
    conn.close()
    return OpenCodeSource(data_dir=data, mirror_dir=tmp / "mirror"), sid


def test_opencode_known_migration_is_current():
    import sources.opencode as oc
    tmp = Path(tempfile.mkdtemp())
    src, sid = _oc_20261010_source(tmp, "20261010180456_project_time_archived")
    conn = src._open_ro()
    try:
        warnings = src._schema_check(conn)
    finally:
        conn.close()
    assert not any("newer than this adapter was verified against" in w for w in warnings), warnings
    assert not any("lacks columns" in w for w in warnings), warnings
    report = src.sync(force=True)
    assert report.written == [sid], report
    header = src.parse_header(src.mirror_dir / f"{sid}.jsonl")
    assert (header.turn_count, header.first_message) == (1, "fix the build"), header
    (ev,) = EXTRACTORS["opencode"](src.mirror_dir / f"{sid}.jsonl", sid)
    assert (ev.model, ev.source_usd, ev.input_tokens, ev.output_tokens) == (
        "portkey/gpt-5.4", 0.042, 1200, 300), ev
    # A migration after the verified one still raises the nudge.
    later, _ = _oc_20261010_source(Path(tempfile.mkdtemp()), "20261101000000_some_future_change")
    conn = later._open_ro()
    try:
        assert any("newer than this adapter was verified against (20261010)" in w
                   for w in later._schema_check(conn)), oc._KNOWN_MIGRATION_DATE
    finally:
        conn.close()
    print("  ok  opencode: schema at 20261010180456_project_time_archived is verified and projects")


# OpenCode 2.x's v2 store, as in the installed database (trimmed to the columns read).
_OC_V2_DDL = """
CREATE TABLE session_v2 (id TEXT PRIMARY KEY, project_id TEXT, title TEXT,
    time_created INTEGER NOT NULL, time_updated INTEGER NOT NULL);
DROP TABLE session_message;
CREATE TABLE session_message (id TEXT PRIMARY KEY, session_id TEXT NOT NULL, type TEXT NOT NULL,
    seq INTEGER NOT NULL, time_created INTEGER NOT NULL, time_updated INTEGER NOT NULL,
    data TEXT NOT NULL);
"""
_V2_ONLY_MSG = ("OpenCode session(s) are stored only in the newer v2 tables and are not "
                "indexed yet")
_V2_NEWER_MSG = ("OpenCode session(s) have newer messages stored only in the v2 tables; "
                 "their usage and cost may be understated")


def _oc_v2_source(script: str = ""):
    """The smoke suite's seeded OpenCode DB (root + child in the v1 tables), then
    `script` run against it; returns (adapter, warnings from _schema_check)."""
    smoke = _load_test_module("test_smoke")
    tmp = Path(tempfile.mkdtemp())
    src = smoke._oc_source(tmp)
    if script:
        c = sqlite3.connect(str(src.db_path))
        c.executescript(script)
        c.commit()
        c.close()
    conn = src._open_ro()
    try:
        return src, smoke, src._schema_check(conn)
    finally:
        conn.close()


def test_opencode_warns_about_sessions_only_in_the_v2_tables():
    smoke = _load_test_module("test_smoke")
    t = 1_793_000_000_000                  # 2026-10-25T07:33:20Z
    day = datetime.fromtimestamp((t + 60_000) / 1000, timezone.utc).date().isoformat()
    src, _, warnings = _oc_v2_source(_OC_V2_DDL + f"""
        INSERT INTO session_v2 VALUES ('ses_v2only00000000000000001', 'p', 'a', {t}, {t + 60_000});
        INSERT INTO session_v2 VALUES ('ses_v2only00000000000000002', 'p', 'b', {t - 5}, {t});
        INSERT INTO session_v2 VALUES ('{smoke._OC_ROOT}', 'proj-hash', 'r', {t}, {t});""")
    expected = (f"2 {_V2_ONLY_MSG} (newest: {day}); their usage and cost are missing from "
                "Session Browser")
    assert [w for w in warnings if "v2 tables" in w] == [expected], warnings
    # Not fatal: the v1 sessions are still projected; printed once however many syncs.
    err = io.StringIO()
    with redirect_stderr(err):
        r1, r2 = src.sync(force=True), src.sync(force=True)
    assert r1.written == [smoke._OC_ROOT] and expected in r1.warnings and expected in r2.warnings, r1
    assert err.getvalue().count(expected) == 1, err.getvalue()
    print("  ok  opencode: sessions only in session_v2 are counted and warned about once")


def test_opencode_v2_warning_without_a_time_column_has_no_date():
    _, _, warnings = _oc_v2_source(
        "CREATE TABLE session_v2 (id TEXT PRIMARY KEY);"
        "INSERT INTO session_v2 VALUES ('ses_v2only00000000000000003');")
    assert [w for w in warnings if "v2 tables" in w] == [
        f"1 {_V2_ONLY_MSG}; their usage and cost are missing from Session Browser"], warnings
    print("  ok  opencode: a session_v2 without time columns is warned about without a date")


def test_opencode_no_v2_warning_when_absent_covered_or_odd():
    smoke = _load_test_module("test_smoke")
    cases = {
        "no session_v2 table": "",
        "every v2 id also in session": _OC_V2_DDL + f"""
            INSERT INTO session_v2 VALUES ('{smoke._OC_ROOT}', 'proj-hash', 'r', 1, 2);
            INSERT INTO session_v2 VALUES ('{smoke._OC_CHILD}', 'proj-hash', 'c', 1, 2);""",
        "session_v2 without an id column": """
            CREATE TABLE session_v2 (sid TEXT, time_updated TEXT);
            INSERT INTO session_v2 VALUES ('ses_x', 'not a time');""",
        "session_message without time or type": """
            CREATE TABLE session_v2 (id TEXT);
            INSERT INTO session_v2 VALUES ('""" + smoke._OC_ROOT + """');
            INSERT INTO session_message VALUES ('sm1', '""" + smoke._OC_ROOT + """', 'user', 1, '{}');""",
        "session_v2 is a view of something odd": """
            CREATE VIEW session_v2 AS SELECT 'ses_view' AS id, 'x' AS time_updated;""",
    }
    for name, script in cases.items():
        src, _, warnings = _oc_v2_source(script)
        assert not [w for w in warnings if "v2 tables" in w], (name, warnings)
        report = src.sync(force=True)
        assert report.written == [smoke._OC_ROOT], (name, report)
    print("  ok  opencode: no v2 warning without session_v2, when it is covered, or when odd")


def test_opencode_warns_about_newer_messages_only_in_the_v2_tables():
    smoke = _load_test_module("test_smoke")
    root, t0 = smoke._OC_ROOT, smoke._OC_T0
    # The v1 root's newest message is at t0 + 8000. The v2 store repeats msg_u1 at the same
    # time (not newer), adds a later `idle` row (not a message), and one user message
    # after everything in v1 — that one is only in v2.
    script = _OC_V2_DDL + f"""
        INSERT INTO session_v2 VALUES ('{root}', 'proj-hash', 'r', {t0}, {t0});
        INSERT INTO session_message VALUES ('msg_u1', '{root}', 'user', 1, {t0 + 1000}, {t0 + 1000}, '{{}}');
        INSERT INTO session_message VALUES ('i1', '{root}', 'idle', 2, {t0 + 90000}, {t0 + 90000}, '{{}}');"""
    _, _, warnings = _oc_v2_source(script)
    assert not [w for w in warnings if "v2 tables" in w], warnings
    _, _, warnings = _oc_v2_source(script + f"""
        INSERT INTO session_message VALUES ('msg_u9', '{root}', 'user', 3, {t0 + 9000}, {t0 + 9000}, '{{}}');""")
    assert [w for w in warnings if "v2 tables" in w] == [f"1 {_V2_NEWER_MSG}"], warnings
    print("  ok  opencode: a session whose newest messages are only in session_message is warned about")


def test_doctor_reports_opencode_v2_only_sessions():
    """doctor's [sources] block carries the adapter's v2 counts as an amber line, and says
    nothing when there is no OpenCode database."""
    text = (_REPO / "bin" / "doctor.sh").read_text()
    (block,) = [b for b in re.findall(r"<<'PYEOF'\n(.*?)\nPYEOF", text, re.S)
                if "build_source_registry" in b and "is_available" in b]
    smoke = _load_test_module("test_smoke")
    tmp = Path(tempfile.mkdtemp())
    data = tmp / "xdg" / "opencode"
    data.mkdir(parents=True)
    c = sqlite3.connect(str(data / "opencode.db"))
    smoke._oc_schema(c)
    smoke._oc_seed(c)
    c.executescript(_OC_V2_DDL + "INSERT INTO session_v2 VALUES ('ses_v2only00000000000000009', "
                    "'p', 'x', 1793000000000, 1793000000000);")
    c.commit()
    c.close()
    for xdg, want in ((tmp / "xdg", True), (tmp / "empty", False)):
        env = {**_cost_pass_env(tmp, _PRE_PLAN_CONFIG + "\n[sources.opencode]\nenabled = true\n"),
               "XDG_DATA_HOME": str(xdg)}
        p = subprocess.run([sys.executable, "-", str(_REPO)], input=block, env=env,
                           capture_output=True, text=True, timeout=60)
        assert p.returncode == 0 and "Traceback" not in p.stderr, p.stderr
        lines = [ln for ln in p.stdout.splitlines() if "v2 tables" in ln]
        if want:
            assert len(lines) == 1 and "∼" in lines[0] and f"1 {_V2_ONLY_MSG} (newest: 2026-10-" in lines[0], p.stdout
        else:
            assert lines == [], p.stdout
    print("  ok  doctor: OpenCode sessions only in the v2 tables are reported (none without a DB)")


def _counting(calls: list, on_call=None):
    """An extractor that records each call (and runs on_call(path) first); one $20 event."""
    def extract(path, sid):
        calls.append(sid)
        if on_call:
            on_call(path)
        return _one_event(path, sid)
    return extract


def _db_in_own_dir(*sids: str) -> str:
    """A committed registry alone in a fresh temp directory (its price-locks/ lives
    beside it), holding a bare `sessions` row per sid; its path."""
    path = Path(tempfile.mkdtemp()) / "registry.db"
    conn = indexer.connect(path)
    migrate(conn)
    conn.executemany("INSERT INTO sessions (session_id, cli_source) VALUES (?, 'claude')",
                     [(s,) for s in sids])
    conn.commit()
    conn.close()
    return str(path)


def _cost(db: str, sid: str = "s1"):
    c = sqlite3.connect(db)
    try:
        return c.execute("SELECT cost_usd FROM sessions WHERE session_id = ?", (sid,)).fetchone()[0]
    finally:
        c.close()


def test_held_price_lock_skips_silently_and_a_dead_one_does_not_block():
    import fcntl
    db, calls = _db_in_own_dir("s1"), []
    lock = Path(db).parent / "price-locks" / "s1.lock"
    lock.parent.mkdir(parents=True)
    holder = open(lock, "a")
    fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)      # another pass is running
    try:
        r, err = _safely(db, Path("/t/s1.jsonl"), _FakeAdapter("claude", "s1"),
                         {"claude": _counting(calls)})
    finally:
        holder.close()                                       # ... and dies: released
    assert (r, err, calls, _cost(db)) == ("skipped-locked", "", [], None), (r, err, calls)
    assert lock.exists()                                     # left behind, unlocked
    _, err = _safely(db, Path("/t/s1.jsonl"), _FakeAdapter("claude", "s1"),
                     {"claude": _counting(calls)})
    assert (err, calls, _cost(db)) == ("", ["s1"], 20.0), (err, calls)
    print("  ok  pricing lock: a held lock skips silently; a dead holder's file does not block")


def test_pricing_without_fcntl_still_prices():
    db, calls = _db_in_own_dir("s1"), []
    saved = sys.modules.get("fcntl", _MISSING)
    sys.modules["fcntl"] = None                              # `import fcntl` raises
    try:
        _, err = _safely(db, Path("/t/s1.jsonl"), _FakeAdapter("claude", "s1"),
                         {"claude": _counting(calls)})
    finally:
        if saved is _MISSING:
            sys.modules.pop("fcntl", None)
        else:
            sys.modules["fcntl"] = saved
    assert (err, calls, _cost(db)) == ("", ["s1"], 20.0), (err, calls)
    assert not (Path(db).parent / "price-locks").exists()
    print("  ok  pricing lock: without fcntl (Windows) the pass runs unlocked, as before")


def test_unusable_lock_dir_does_not_prevent_pricing():
    db, calls = _db_in_own_dir("s1"), []
    (Path(db).parent / "price-locks").write_text("a file where the lock directory should be")
    _, err = _safely(db, Path("/t/s1.jsonl"), _FakeAdapter("claude", "s1"),
                     {"claude": _counting(calls)})
    assert (err, calls, _cost(db)) == ("", ["s1"], 20.0), (err, calls)
    print("  ok  pricing lock: a lock file that cannot be created never stops the pass")


def test_transcript_growing_during_a_pass_is_priced_once_more():
    import os
    import time

    def grow(path):
        with open(path, "a") as fh:
            fh.write("{}\n")
        st = os.stat(path)
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))

    db, calls = _committed_db("s1"), []
    path = Path(tempfile.mkdtemp()) / "s1.jsonl"
    path.write_text("{}\n")
    _safely(db, path, _FakeAdapter("claude", "s1"), {"claude": _counting(calls, grow)})
    assert calls == ["s1", "s1"], calls                      # grew every time: still 2 passes
    calls.clear()
    time.sleep(0.01)
    _safely(db, path, _FakeAdapter("claude", "s1"), {"claude": _counting(calls)}, force=True)
    assert calls == ["s1"], calls                            # unchanged: one pass
    print("  ok  pricing: a transcript that grows mid-pass gets exactly one more pass")


def test_minimum_interval_skips_unless_forced():
    db, calls = _committed_db("s1"), []
    adapter, path = _FakeAdapter("claude", "s1"), Path("/t/s1.jsonl")
    _safely(db, path, adapter, {"claude": _counting(calls)})
    _safely(db, path, adapter, {"claude": _counting(calls)})           # within 60 s: skipped
    assert calls == ["s1"], calls
    _safely(db, path, adapter, {"claude": _counting(calls)}, force=True)
    assert calls == ["s1", "s1"], calls
    old = (datetime.now(timezone.utc) - timedelta(seconds=usage.PRICE_MIN_INTERVAL_S + 5)
           ).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    c = sqlite3.connect(db)
    c.execute("UPDATE sessions SET cost_computed_at = ?", (old,))
    c.commit()
    c.close()
    _safely(db, path, adapter, {"claude": _counting(calls)})           # older: priced
    assert calls == ["s1", "s1", "s1"] and usage.PRICE_MIN_INTERVAL_S == 60, calls
    print("  ok  pricing: a session priced under 60 s ago is skipped unless forced")


def test_rerun_follows_size_and_mtime_not_mtime_alone():
    """A 1-second-mtime filesystem can leave mtime unchanged by an append: a size change
    alone triggers the re-run; a rewrite that keeps both size and mtime does not."""
    import os

    def keep_mtime(change):
        def on_call(path):
            st = os.stat(path)
            change(path)
            os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
        return on_call

    db = _db_in_own_dir("s1")
    path = Path(tempfile.mkdtemp()) / "s1.jsonl"
    path.write_text("{}\n")
    calls = []
    grew = []

    def append_once(p):
        if not grew:
            grew.append(1)
            with open(p, "a") as fh:
                fh.write("{}\n")
    _safely(db, path, _FakeAdapter("claude", "s1"), {"claude": _counting(calls, keep_mtime(append_once))},
            force=True)
    assert calls == ["s1", "s1"], calls
    calls.clear()
    _safely(db, path, _FakeAdapter("claude", "s1"),
            {"claude": _counting(calls, keep_mtime(lambda p: p.write_text(p.read_text())))}, force=True)
    assert calls == ["s1"], calls
    print("  ok  pricing: re-run on a size change even with the same mtime; none when both match")


def _hold_lock(db: str, sid: str = "s1"):
    """Take `sid`'s pricing lock beside `db` from another open file; returns the handle."""
    import fcntl
    lock = Path(db).parent / "price-locks" / f"{sid}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock, "a")
    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fh


def _short_lock_wait(wait_s: float, poll_s: float, fn):
    saved = usage.PRICE_LOCK_WAIT_S, usage.PRICE_LOCK_POLL_S
    usage.PRICE_LOCK_WAIT_S, usage.PRICE_LOCK_POLL_S = wait_s, poll_s
    try:
        return fn()
    finally:
        usage.PRICE_LOCK_WAIT_S, usage.PRICE_LOCK_POLL_S = saved


def _counting_locks():
    """Wrap usage._price_lock to count its calls; returns (counter list, restore)."""
    calls, real = [], usage._price_lock

    def counted(conn, sid):
        r = real(conn, sid)
        calls.append(r[1])                  # True = found busy
        return r
    usage._price_lock = counted

    def restore():
        usage._price_lock = real
    return calls, restore


def _wait_for(cond, timeout: float = 10.0) -> bool:
    """Poll `cond` until it is true or `timeout` passes; True when it became true. For a
    condition another thread brings about — never a fixed sleep."""
    import time
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return cond()


def _forced_in_thread(db, path, adapter, extractors):
    """Start a forced record_session_safely in a thread; returns (thread, result dict)."""
    import threading
    out = {}

    def go():
        out["r"], out["err"] = _safely(db, path, adapter, extractors, force=True)
    t = threading.Thread(target=go)
    t.start()
    return t, out


def test_forced_pass_waits_for_a_held_lock_then_prices():
    db, calls = _db_in_own_dir("s1"), []
    holder = _hold_lock(db)
    polls, restore = _counting_locks()
    saved = usage.PRICE_LOCK_WAIT_S, usage.PRICE_LOCK_POLL_S
    usage.PRICE_LOCK_WAIT_S, usage.PRICE_LOCK_POLL_S = 600, 0.01   # never the limit here
    try:
        t, out = _forced_in_thread(db, Path("/t/s1.jsonl"), _FakeAdapter("claude", "s1"),
                                   {"claude": _counting(calls)})
        assert _wait_for(lambda: polls.count(True) >= 2), polls   # it is waiting, not gone
        assert calls == [] and t.is_alive()
        holder.close()                                       # the other pass finishes
        t.join(30)
        assert not t.is_alive()
    finally:
        usage.PRICE_LOCK_WAIT_S, usage.PRICE_LOCK_POLL_S = saved
        restore()
        holder.close()
    assert (out["r"], out["err"], calls, _cost(db)) == ("priced", "", ["s1"], 20.0), out
    assert polls[-1] is False and usage.PRICE_LOCK_WAIT_S == 120
    print("  ok  pricing: a forced pass waits for a held lock and prices once it is released")


def test_forced_pass_that_times_out_prints_one_line_and_unforced_returns_at_once():
    db, calls = _db_in_own_dir("s1"), []
    holder = _hold_lock(db)
    polls, restore = _counting_locks()
    try:
        r, err = _short_lock_wait(0.2, 0.05, lambda: _safely(
            db, Path("/t/s1.jsonl"), _FakeAdapter("claude", "s1"), {"claude": _counting(calls)},
            force=True))
        assert r == "skipped-locked" and calls == [], (r, calls)
        assert len(err.splitlines()) == 1 and err.startswith("[usage] "), repr(err)
        # Unforced: one look at the lock and out — no polling, whatever the wait limit.
        del polls[:]
        r, err = _short_lock_wait(600, 0.05, lambda: _safely(
            db, Path("/t/s1.jsonl"), _FakeAdapter("claude", "s1"), {"claude": _counting(calls)}))
        assert (r, err, calls, polls) == ("skipped-locked", "", [], [True]), (r, err, calls, polls)
    finally:
        restore()
        holder.close()
    print("  ok  pricing: a forced pass times out with one [usage] line; unforced skips at once")


def _lock_file(db: str, sid: str = "s1") -> Path:
    return Path(db).parent / "price-locks" / f"{sid}.lock"


def _set_record(db: str, text: str, sid: str = "s1"):
    """Write `text` as the session's lock record, as a committed pass would (the flock
    is advisory: this does not need the lock)."""
    p = _lock_file(db, sid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def _rec(path) -> str:
    """The lock record for the transcript as it is now: "<size> <mtime_ns> <ino>\\n"."""
    import os
    st = os.stat(path)
    return f"{st.st_size} {st.st_mtime_ns} {st.st_ino}\n"


def _set_cost(db: str, usd: float, computed_at: str | None):
    c = sqlite3.connect(db)
    c.execute("UPDATE sessions SET cost_usd = ?, cost_computed_at = ?", (usd, computed_at))
    c.commit()
    c.close()


def _now_z() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _waiter_behind_holder(db: str, path, extract, holder_finishes, name: str = "opencode") -> dict:
    """Hold s1's pricing lock as another pass; start a forced pass for a `name` adapter
    (default: a single-file source, which may coalesce) with `extract` as its extractor,
    which must find the lock held and wait (at least two counted busy attempts — no
    sleep); then run holder_finishes() — what the other pass does before it lets go —
    and release the lock. Returns the forced pass's {"r", "err"}."""
    holder = _hold_lock(db)
    polls, restore = _counting_locks()
    saved = usage.PRICE_LOCK_WAIT_S, usage.PRICE_LOCK_POLL_S
    usage.PRICE_LOCK_WAIT_S, usage.PRICE_LOCK_POLL_S = 600, 0.01   # never the limit here
    try:
        t, out = _forced_in_thread(db, path, _FakeAdapter(name, "s1"), {name: extract})
        assert _wait_for(lambda: polls.count(True) >= 2), polls   # it had to wait
        holder_finishes()
        holder.close()                                            # the other pass ends
        t.join(30)
        assert not t.is_alive()
    finally:
        usage.PRICE_LOCK_WAIT_S, usage.PRICE_LOCK_POLL_S = saved
        restore()
        holder.close()
    return out


def test_forced_waiters_coalesce_on_unchanged_content():
    """A forced pass that waited for another pass's lock does not re-price content that
    pass recorded as priced; it does when the transcript grew after that pass read it."""
    for grow in (False, True):
        db, calls = _db_in_own_dir("s1"), []
        path = Path(tempfile.mkdtemp()) / "s1.jsonl"
        path.write_text("{}\n")

        def first_pass_commits():
            # The first pass read the transcript as it is now, committed its figure and
            # recorded the stamp it read in the lock file ...
            _set_cost(db, 7.0, _now_z())
            _set_record(db, _rec(path))
            if grow:                               # ... and the session went on meanwhile
                with open(path, "a") as fh:
                    fh.write("{}\n")
        out = _waiter_behind_holder(db, path, _counting(calls), first_pass_commits)
        if grow:
            assert (out["r"], calls, _cost(db)) == ("priced", ["s1"], 20.0), (out, calls)
        else:
            assert (out["r"], out["err"], calls, _cost(db)) == ("skipped-recent", "", [], 7.0), (out, calls)
        assert _lock_file(db).read_text() == _rec(path)
    print("  ok  pricing: forced waiters skip content already priced, re-price content that grew")


def test_forced_waiter_prices_content_the_pass_it_waited_for_never_read():
    """The reviewer's ordering: the holder's (re-)run read the transcript at S0; the
    transcript grew to S; a forced waiter began waiting at S; the holder committed (its
    cost_computed_at is newer than the wait's start) recording S0, and released. S was
    never priced, so the waiter must price it — a newer cost_computed_at proves nothing."""
    db, calls = _db_in_own_dir("s1"), []
    path = Path(tempfile.mkdtemp()) / "s1.jsonl"
    path.write_text("{}\n")
    s0 = _rec(path)                                # what the holder read
    with open(path, "a") as fh:                    # the transcript grows to S ...
        fh.write("{}\n")
    s = _rec(path)
    assert s != s0

    def holder_rerun_commits():                    # ... before the waiter starts waiting
        _set_cost(db, 7.0, _now_z())
        _set_record(db, s0)
    out = _waiter_behind_holder(db, path, _counting(calls), holder_rerun_commits)
    assert (out["r"], out["err"], calls, _cost(db)) == ("priced", "", ["s1"], 20.0), (out, calls)
    assert _lock_file(db).read_text() == s, _lock_file(db).read_text()
    print("  ok  pricing: a waiter prices content the pass it waited for never read")


def test_forced_waiter_coalesces_on_the_record_not_the_clock():
    """The record equals the transcript's current stamp: the waiter skips, whatever
    cost_computed_at says (here: never set at all), and leaves the record as it is."""
    db, calls = _db_in_own_dir("s1"), []
    path = Path(tempfile.mkdtemp()) / "s1.jsonl"
    path.write_text("{}\n")
    out = _waiter_behind_holder(db, path, _counting(calls), lambda: _set_record(db, _rec(path)))
    assert (out["r"], out["err"], calls, _cost(db)) == ("skipped-recent", "", [], None), (out, calls)
    assert _lock_file(db).read_text() == _rec(path)
    print("  ok  pricing: a waiter coalesces on the recorded stamp, not on cost_computed_at")


def test_forced_pass_that_did_not_wait_prices_despite_a_matching_record():
    """A single-file source (one that may coalesce) whose forced pass got the lock at
    once: it prices even though the record equals the current stamp."""
    db, calls = _db_in_own_dir("s1"), []
    path = Path(tempfile.mkdtemp()) / "s1.jsonl"
    path.write_text("{}\n")
    _set_record(db, _rec(path))
    _set_cost(db, 7.0, _now_z())
    polls, restore = _counting_locks()
    try:
        r, err = _safely(db, path, _FakeAdapter("opencode", "s1"),
                         {"opencode": _counting(calls)}, force=True)
    finally:
        restore()
    assert "opencode" in usage._COALESCE_SOURCES
    assert (r, err, calls, _cost(db), polls) == ("priced", "", ["s1"], 20.0, [False]), \
        (r, err, calls, polls)
    assert _lock_file(db).read_text() == _rec(path)
    print("  ok  pricing: a forced pass that got the lock at once always prices")


def test_pass_ending_nothing_or_error_clears_the_record():
    """A pass that priced nothing or failed leaves an empty record, so no later waiter
    takes the transcript as priced; the next waiter prices it."""
    def boom(path, sid):
        raise RuntimeError("extractor bug")
    for outcome, extract in (("nothing", lambda p, sid: []), ("error", boom)):
        db, calls = _db_in_own_dir("s1"), []
        path = Path(tempfile.mkdtemp()) / "s1.jsonl"
        path.write_text("{}\n")
        _set_record(db, _rec(path))                 # a record that would be truthful now
        r, err = _safely(db, path, _FakeAdapter("claude", "s1"), {"claude": extract}, force=True)
        assert r == outcome, (outcome, r, err)
        assert _lock_file(db).read_text() == "", (outcome, _lock_file(db).read_text())
        out = _waiter_behind_holder(db, path, _counting(calls), lambda: None)
        assert (out["r"], out["err"], calls, _cost(db)) == ("priced", "", ["s1"], 20.0), (outcome, out)
        assert _lock_file(db).read_text() == _rec(path)
    print("  ok  pricing: a pass ending nothing/error clears the record; the next waiter prices")


def test_unparseable_or_empty_record_makes_a_waiter_price():
    # "{size} {mtime}" is the two-part record an earlier version wrote: never a match.
    for bad in ("", "\n", "garbage\n", "12\n", "12 x\n", "{size}\n", "{size} {mtime}\n",
                "{size} {mtime} x\n", "{size} {mtime} {ino} 9\n"):
        db, calls = _db_in_own_dir("s1"), []
        path = Path(tempfile.mkdtemp()) / "s1.jsonl"
        path.write_text("{}\n")
        size, mtime, ino = _rec(path).split()
        text = bad.format(size=size, mtime=mtime, ino=ino)
        out = _waiter_behind_holder(db, path, _counting(calls), lambda: _set_record(db, text))
        assert (out["r"], out["err"], calls) == ("priced", "", ["s1"]), (text, out, calls)
        assert _lock_file(db).read_text() == _rec(path)
    print("  ok  pricing: an empty or unparseable record never lets a waiter skip")


def test_successful_pass_records_the_stamp_it_read():
    """The record is the (size, mtime_ns, ino) taken just before the read — not the stamp at
    commit: the first pass's transcript grows while it is read, so the record it leaves
    is the pre-read stamp, and its re-run then records the grown one."""
    import os
    db = _db_in_own_dir("s1")
    path = Path(tempfile.mkdtemp()) / "s1.jsonl"
    path.write_text("{}\n")
    before = _rec(path)
    seen = []

    def grow_once_then_look(p):
        if not seen:
            seen.append(None)
            with open(p, "a") as fh:
                fh.write("{}\n")
            st = os.stat(p)
            os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
        else:
            seen.append(_lock_file(db).read_text())    # what the first pass recorded
    calls = []
    r, err = _safely(db, path, _FakeAdapter("claude", "s1"),
                     {"claude": _counting(calls, grow_once_then_look)})
    assert (r, err, calls) == ("priced", "", ["s1", "s1"]), (r, err, calls)
    size, mtime, ino = before.split()
    assert seen == [None, f"{int(size)} {int(mtime)} {int(ino)}\n"], (seen, before)
    assert int(ino) == os.stat(path).st_ino                  # appended: same inode
    assert _lock_file(db).read_text() == _rec(path) != before
    print("  ok  pricing: a committed pass records exactly the size, mtime_ns and inode it read")


def test_forced_waiter_never_coalesces_a_multi_file_source():
    """Claude's extraction also reads the session's subagents/ tree, which the stamp of
    the main transcript does not cover: a Claude waiter prices even when the record
    equals the main file's stamp; the same setup for OpenCode (one file) still skips."""
    for name, expected in (("claude", ("priced", ["s1"], 20.0)),
                           ("opencode", ("skipped-recent", [], 7.0))):
        db, calls = _db_in_own_dir("s1"), []
        path = Path(tempfile.mkdtemp()) / "s1.jsonl"
        path.write_text("{}\n")

        def holder_commits():
            _set_cost(db, 7.0, _now_z())
            _set_record(db, _rec(path))                 # main transcript unchanged
        out = _waiter_behind_holder(db, path, _counting(calls), holder_commits, name=name)
        assert (out["r"], calls, _cost(db)) == expected, (name, out, calls)
        assert out["err"] == "" and _lock_file(db).read_text() == _rec(path), (name, out)
    assert "claude" not in usage._COALESCE_SOURCES
    assert usage._COALESCE_SOURCES == frozenset({"opencode", "codex", "copilot"})
    print("  ok  pricing: a Claude waiter always prices; a single-file source's waiter coalesces")


def _rewrite_keeping_size_and_mtime(path: Path, text: str):
    """Rewrite `path` whole the way the OpenCode mirror is written (temp file +
    os.replace), with content of the same length and the same mtime_ns: only the inode
    tells the two apart."""
    import os
    st = os.stat(path)
    assert len(text.encode()) == st.st_size
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    new = os.stat(path)
    assert (new.st_size, new.st_mtime_ns) == (st.st_size, st.st_mtime_ns)
    assert new.st_ino != st.st_ino


def test_same_size_and_mtime_but_a_new_inode_is_new_content():
    # A waiter: the holder recorded the mirror it read; the mirror was then rewritten.
    db, calls = _db_in_own_dir("s1"), []
    path = Path(tempfile.mkdtemp()) / "s1.json"
    path.write_text('{"a": 1}\n')

    def holder_commits_then_mirror_rewritten():
        _set_cost(db, 7.0, _now_z())
        _set_record(db, _rec(path))
        _rewrite_keeping_size_and_mtime(path, '{"a": 2}\n')
    out = _waiter_behind_holder(db, path, _counting(calls), holder_commits_then_mirror_rewritten)
    assert (out["r"], out["err"], calls, _cost(db)) == ("priced", "", ["s1"], 20.0), (out, calls)
    assert _lock_file(db).read_text() == _rec(path)
    # The holder itself: rewritten while it was read, so it runs once more.
    db, calls = _db_in_own_dir("s1"), []
    path = Path(tempfile.mkdtemp()) / "s1.json"
    path.write_text('{"a": 1}\n')

    def rewrite_once(p):
        if len(calls) == 1:
            _rewrite_keeping_size_and_mtime(p, '{"a": 3}\n')
    r, err = _safely(db, path, _FakeAdapter("opencode", "s1"),
                     {"opencode": _counting(calls, rewrite_once)})
    assert (r, err, calls) == ("priced", "", ["s1", "s1"]), (r, err, calls)
    assert _lock_file(db).read_text() == _rec(path)
    print("  ok  pricing: same size and mtime but a new inode is new content (waiter and re-run)")


def test_record_session_safely_status_strings():
    db = _db_in_own_dir("s1")
    one = {"claude": _one_event}
    ok = lambda **k: _safely(db, Path("/t/s1.jsonl"), _FakeAdapter("claude", "s1"), one, **k)[0]  # noqa: E731
    assert ok() == "priced"
    assert ok() == "skipped-recent"
    locked = _db_in_own_dir("s3")                   # never priced, so the lock is reached
    holder = _hold_lock(locked, "s3")
    try:
        assert _safely(locked, Path("/t/s3.jsonl"), _FakeAdapter("claude", "s3"), one)[0] == \
            "skipped-locked"
    finally:
        holder.close()
    # No header, no extractor, no registry row, an extraction with no events.
    assert ok(force=True) == "priced"
    assert _safely(db, Path("/t/s1.jsonl"), _FakeAdapter("claude", None), one, force=True)[0] == "nothing"
    assert _safely(db, Path("/t/s1.jsonl"), _FakeAdapter("codex", "s1"), one, force=True)[0] == "nothing"
    assert _safely(db, Path("/t/ghost.jsonl"), _FakeAdapter("claude", "ghost"), one)[0] == "nothing"
    db2 = _db_in_own_dir("s2")
    assert _safely(db2, Path("/t/s2.jsonl"), _FakeAdapter("claude", "s2"),
                   {"claude": lambda p, sid: []})[0] == "nothing"
    r, err = _safely(db, Path(tempfile.mkdtemp()), _ReadingAdapter("claude", "s1"), one, force=True)
    assert r == "error" and err.startswith("[usage] "), (r, err)
    print("  ok  record_session_safely: priced / skipped-recent / skipped-locked / nothing / error")


class _FakeTimer:
    """Stands in for threading.Timer in a watcher handler: records the delay and the
    callback, never runs by itself; the test fires it."""
    made: list = []

    def __init__(self, delay, fn, args=()):
        import threading
        self.delay, self.fn, self.args = delay, fn, args
        self.daemon = False
        self.started = False
        self.finished = threading.Event()
        _FakeTimer.made.append(self)

    def start(self):
        self.started = True

    def cancel(self):
        self.finished.set()

    def fire(self):
        self.finished.set()
        self.fn(*self.args)


def _watcher_env(db: str, tmp: Path):
    """Pin the registry and the race-guard file, silence the watcher log; returns
    restore()."""
    import watcher
    saved = (indexer.connect, watcher._log, sbconfig.HOOK_STATE)
    indexer.connect = _pinned_connect(db)
    watcher._log = lambda msg: None
    sbconfig.HOOK_STATE = tmp / "hook-state.json"
    _FakeTimer.made = []

    def restore():
        indexer.connect, watcher._log, sbconfig.HOOK_STATE = saved
    return restore


def _trailing(h) -> list:
    import watcher
    return [k for k in h._timers if k.startswith(watcher._TRAIL_PREFIX)]


def test_watcher_schedules_one_trailing_pass_when_skipped_as_recent():
    """No wall-clock margin: the second settle comes well inside the real 60-second
    interval, and the trailing pass is fired by the test, not slept for."""
    import watcher
    tmp = Path(tempfile.mkdtemp())
    db = _committed_db()
    calls = []
    restore = _watcher_env(db, tmp)
    try:
        h = watcher._Handler(_WatchedAdapter())
        h.timer_factory = _FakeTimer
        live = tmp / "cx-trail.jsonl"
        live.write_text("{}\n")
        run = lambda: _with_extractors({"codex": _counting(calls)}, lambda: h._process(str(live)))  # noqa: E731
        run()                                       # priced
        run()                                       # within the interval: trailing scheduled
        assert calls == ["cx-trail"] and len(_trailing(h)) == 1, (calls, h._timers)
        (timer,) = _FakeTimer.made
        assert timer.started and timer.daemon, "a trailing timer must not keep the watcher alive"
        assert timer.fn == h._run_trailing and timer.args == (str(live),)
        assert 0 < timer.delay <= usage.PRICE_MIN_INTERVAL_S, timer.delay   # when it ends
        run()                                       # another settle: no second trailing pass
        assert len(_FakeTimer.made) == 1 and h._timers[_trailing(h)[0]] is timer
        # The interval ends: the trailing pass runs, forced, and prices.
        _with_extractors({"codex": _counting(calls)}, timer.fire)
        assert calls == ["cx-trail", "cx-trail"] and _trailing(h) == [], (calls, h._timers)
        assert len(_FakeTimer.made) == 1               # a forced pass schedules nothing more
    finally:
        restore()
    print("  ok  watcher: a pass skipped as recent schedules exactly one trailing pass, which prices")


def test_watcher_delete_and_stop_cancel_the_trailing_pass():
    import types as _types
    import watcher
    tmp = Path(tempfile.mkdtemp())
    db = _committed_db()
    calls = []
    restore = _watcher_env(db, tmp)
    try:
        h = watcher._Handler(_WatchedAdapter())
        h.timer_factory = _FakeTimer
        run = lambda p: _with_extractors({"codex": _counting(calls)}, lambda: h._process(str(p)))  # noqa: E731
        gone = tmp / "cx-gone.jsonl"
        gone.write_text("{}\n")
        run(gone)
        run(gone)
        (timer,) = _FakeTimer.made
        gone.unlink()
        h.on_deleted(_types.SimpleNamespace(is_directory=False, src_path=str(gone)))
        assert _trailing(h) == [] and timer.finished.is_set(), h._timers
        # Stop: every pending timer of every live handler is cancelled.
        kept = tmp / "cx-kept.jsonl"
        kept.write_text("{}\n")
        run(kept)
        run(kept)
        timer2 = _FakeTimer.made[-1]
        assert timer2 is not timer and not timer2.finished.is_set()
        watcher._Handler.cancel_all()
        assert timer2.finished.is_set() and not h._timers, h._timers
        assert calls == ["cx-gone", "cx-kept"], calls    # neither trailing pass ran
    finally:
        restore()
    print("  ok  watcher: a delete or a stop cancels the pending trailing pass")


def test_watcher_trailing_timer_is_a_real_daemon_timer():
    """The default factory is threading.Timer, and the pass it builds is a daemon."""
    import threading
    import watcher
    assert watcher._Handler.timer_factory is threading.Timer
    h = watcher._Handler(_WatchedAdapter())
    saved = usage.price_due_in
    usage.price_due_in = lambda path, adapter: 3600.0     # never fires during the test
    try:
        h._schedule_trailing("/t/x.jsonl")
        (key,) = _trailing(h)
        t = h._timers[key]
        assert isinstance(t, threading.Timer) and t.daemon and t.is_alive()
        assert t.interval == 3600.0, t.interval        # the delay is price_due_in's
    finally:
        usage.price_due_in = saved
        h._cancel_trailing("/t/x.jsonl")
    assert _trailing(h) == [] and t.finished.is_set()
    print("  ok  watcher: the trailing pass is a daemon threading.Timer, cancellable")


# --- Task 6: Codex extractor and carry-overs ---
def test_rollup_keeps_a_non_empty_model_used():
    """The indexer's header model is the label: a roll-up whose heaviest main-thread model
    differs (the user switched models mid-session) leaves model_used alone and only
    lists both in models_used."""
    conn = _db_with_session()
    conn.execute("UPDATE sessions SET model_used = 'claude-opus-5'")
    usage.replace_session_events(conn, "s1", [
        _stored("e1", "claude-opus-5", output_tokens=10),
        _stored("e2", "claude-opus-5-5", output_tokens=900),
        _stored("e3", "claude-opus-5-5", output_tokens=900)])
    r = usage.rollup_session(conn, "s1", _SUBSCRIPTION)
    assert r["model_used"] == "claude-opus-5", r
    assert json.loads(r["models_used"]) == ["claude-opus-5", "claude-opus-5-5"], r
    assert _session_row(conn, "s1", "model_used", "models_used") == (
        "claude-opus-5", '["claude-opus-5", "claude-opus-5-5"]')
    print("  ok  roll-up: a non-empty model_used is kept; models_used lists every model")


def test_rollup_fills_an_empty_model_used():
    for empty in (None, ""):
        conn = _db_with_session()
        conn.execute("UPDATE sessions SET model_used = ?", (empty,))
        usage.replace_session_events(conn, "s1", [
            _stored("e1", "claude-opus-5", output_tokens=10),
            _stored("e2", "claude-opus-5-5", output_tokens=900),
            _stored("e3", "claude-sonnet-5-5", output_tokens=5_000, is_subagent=True)])
        r = usage.rollup_session(conn, "s1", _SUBSCRIPTION)
        assert r["model_used"] == "claude-opus-5-5", (empty, r)
        assert _session_row(conn, "s1", "model_used") == ("claude-opus-5-5",), empty
    print("  ok  roll-up: a NULL or empty model_used is filled with the heaviest main-thread model")


def test_model_used_header_label_survives_upsert_and_rollup():
    from sources.base import SessionHeader
    conn = _temp_db()
    header = SessionHeader(session_id="s1", cli_source="claude", project_path="/p", cwd="/x",
                           folder_name="x", start_time="2026-11-29T09:00:00Z",
                           last_activity="2026-11-29T10:00:00Z", first_message="hi",
                           turn_count=1, model_used="claude-opus-5")
    usage.replace_session_events(conn, "s1", [
        _stored("e1", "claude-opus-5", output_tokens=10),
        _stored("e2", "claude-opus-5-5", output_tokens=900)])
    seen = []
    for step in (lambda: indexer.upsert(header, conn),
                 lambda: usage.rollup_session(conn, "s1", _SUBSCRIPTION),
                 lambda: indexer.upsert(header, conn),
                 lambda: usage.rollup_session(conn, "s1", _SUBSCRIPTION)):
        step()
        seen.append(_session_row(conn, "s1", "model_used")[0])
    assert seen == ["claude-opus-5"] * 4, seen
    print("  ok  model_used: a header model unlike the heaviest one stays the label through "
          "upsert and roll-up")


def _ids(conn, sid):
    return sorted(r[0] for r in conn.execute(
        "SELECT event_id FROM usage_events WHERE session_id = ?", (sid,)))


def test_partial_reextraction_never_drops_stored_events():
    """A subagent file gone or unreadable while the main transcript survives: the events
    read before stay stored, and the totals do not shrink."""
    conn = _db_with_session()
    full = [_stored("e1", "claude-opus-5-5", output_tokens=100),
            _stored("e2", "claude-opus-5-5", output_tokens=200, is_subagent=True),
            _stored("e3", "claude-opus-5-5", output_tokens=300, is_subagent=True)]
    assert usage.replace_session_events(conn, "s1", full) == 3
    before = usage.rollup_session(conn, "s1", _SUBSCRIPTION)
    assert usage.replace_session_events(conn, "s1", [
        _stored("e1", "claude-opus-5-5", output_tokens=100)]) == 3
    assert _ids(conn, "s1") == ["e1", "e2", "e3"], _ids(conn, "s1")
    after = usage.rollup_session(conn, "s1", _SUBSCRIPTION)
    assert (after["output_tokens"], after["cost_usd"]) == (
        before["output_tokens"], before["cost_usd"]) == (600, 0.012), (before, after)
    print("  ok  event store: a partial re-read keeps the events it no longer sees")


def test_reextracted_event_takes_its_new_values():
    conn = _db_with_session()
    usage.replace_session_events(conn, "s1", [_stored("e1", "claude-opus-5-5", output_tokens=100),
                                              _stored("e2", "claude-opus-5-5", output_tokens=5)])
    usage.replace_session_events(conn, "s1", [_stored("e1", "claude-opus-5-5", output_tokens=M)])
    row = _one(conn, "SELECT output_tokens, list_usd FROM usage_events WHERE event_id = 'e1'")
    assert row == (M, 20.0), row
    assert _ids(conn, "s1") == ["e1", "e2"]
    print("  ok  event store: an event this session owns is updated to its re-read values")


def test_reextraction_never_takes_another_sessions_event():
    conn = _db_with_session("A")
    conn.execute("INSERT INTO sessions (session_id) VALUES ('B')")
    usage.replace_session_events(conn, "A", [_stored("e1", "claude-opus-5-5", "A", output_tokens=1)])
    for out in (M, 2 * M):          # B's first store and a re-read with new values
        n = usage.replace_session_events(conn, "B", [
            _stored("e1", "claude-opus-5-5", "B", output_tokens=out),
            _stored("e2", "claude-opus-5-5", "B", output_tokens=out)])
        assert n == 1, n
        row = _one(conn, "SELECT session_id, output_tokens FROM usage_events "
                         "WHERE event_id = 'e1'")
        assert row == ("A", 1), row
        assert _one(conn, "SELECT output_tokens FROM usage_events "
                          "WHERE event_id = 'e2'") == (out,)
    print("  ok  event store: an event another session owns stays with it, unchanged")


def test_per_response_events_replace_stored_aggregates():
    """A source that moved from whole-session aggregates to per-response events: the old
    aggregate rows go, so the two are never summed together."""
    conn = _db_with_session("S", "codex")
    usage.replace_session_events(conn, "S", [
        _stored("S:gpt-5.5", "claude-opus-5-5", "S", output_tokens=M, is_aggregate=True)])
    usage.replace_session_events(conn, "S", [
        _stored("S:0", "claude-opus-5-5", "S", output_tokens=100),
        _stored("S:1", "claude-opus-5-5", "S", output_tokens=200)])
    assert _ids(conn, "S") == ["S:0", "S:1"], _ids(conn, "S")
    r = usage.rollup_session(conn, "S", _SUBSCRIPTION)
    assert (r["output_tokens"], r["cost_usd"]) == (300, 0.006), r
    print("  ok  event store: per-response events replace a session's stored aggregates")


def test_aggregate_reextraction_replaces_not_accumulates():
    conn = _db_with_session("S", "copilot")
    usage.replace_session_events(conn, "S", [
        _stored("S:claude-opus-5-5", "claude-opus-5-5", "S", output_tokens=100, is_aggregate=True),
        _stored("S:claude-sonnet-5-5", "claude-sonnet-5-5", "S", output_tokens=7,
                is_aggregate=True)])
    usage.replace_session_events(conn, "S", [
        _stored("S:claude-opus-5-5", "claude-opus-5-5", "S", output_tokens=M, is_aggregate=True)])
    assert _ids(conn, "S") == ["S:claude-opus-5-5"], _ids(conn, "S")
    r = usage.rollup_session(conn, "S", _SUBSCRIPTION)
    assert (r["output_tokens"], r["cost_usd"]) == (M, 20.0), r
    print("  ok  event store: an aggregate re-read replaces the session's aggregates")


from usage_extractors import extract_codex  # noqa: E402


def _cx_ctx(model, ts="2026-11-29T10:00:00Z", nested=False):
    """A Codex turn_context naming `model`: the current top-level record type, or the
    older shape nested as payload.type."""
    if nested:
        return {"timestamp": ts, "type": "event_msg",
                "payload": {"type": "turn_context", "model": model}}
    return {"timestamp": ts, "type": "turn_context", "payload": {"cwd": "/x", "model": model}}


def _cx_total(inp, cached, out, reasoning=0, ts="2026-11-29T10:00:01Z"):
    """A Codex token_count carrying the session's running total so far."""
    total = {"input_tokens": inp, "cached_input_tokens": cached, "output_tokens": out,
             "reasoning_output_tokens": reasoning, "total_tokens": inp + out}
    return {"timestamp": ts, "type": "event_msg", "payload": {
        "type": "token_count", "info": {"total_token_usage": total,
                                        "last_token_usage": total}}}


def _cx_write(records, name="r.jsonl", compress=False) -> Path:
    meta = {"timestamp": "2026-11-29T09:59:00Z", "type": "session_meta",
            "payload": {"id": "C", "timestamp": "2026-11-29T09:59:00Z", "cwd": "/x"}}
    p = Path(tempfile.mkdtemp()) / name
    if not compress:
        return _write_jsonl(p, [meta] + records)
    import zstandard
    text = "".join(json.dumps(r) + "\n" for r in [meta] + records)
    p = p.with_name(name + ".zst")
    p.write_bytes(zstandard.ZstdCompressor().compress(text.encode()))
    return p


def test_codex_uses_total_differences_not_last_usage():
    p = _cx_write([_cx_ctx("gpt-5.5"),
                   _cx_total(1000, 800, 50, 10, ts="2026-11-29T10:00:01Z"),
                   _cx_total(1000, 800, 50, 10, ts="2026-11-29T10:00:02Z"),   # duplicate
                   {"timestamp": "2026-11-29T10:00:03Z", "type": "event_msg",
                    "payload": {"type": "token_count", "info": None}},
                   _cx_total(3000, 2600, 120, 30, ts="2026-11-29T10:00:04Z")])
    evs = extract_codex(p, "C")
    assert len(evs) == 2, evs
    assert sum(e.input_tokens for e in evs) == 400, evs         # 3000 - 2600
    assert sum(e.cache_read_tokens for e in evs) == 2600, evs
    assert sum(e.output_tokens for e in evs) == 120, evs        # reasoning NOT added
    a, b = evs
    assert (a.event_id, a.input_tokens, a.cache_read_tokens, a.output_tokens, a.ts) == (
        "C:0", 200, 800, 50, "2026-11-29T10:00:01Z"), a
    assert (b.event_id, b.input_tokens, b.cache_read_tokens, b.output_tokens, b.ts) == (
        "C:1", 200, 1800, 70, "2026-11-29T10:00:04Z"), b
    for e in evs:
        assert (e.session_id, e.cli_source, e.model, e.is_aggregate, e.is_subagent,
                e.cache_write_5m_tokens, e.cache_write_1h_tokens, e.source_usd) == (
            "C", "codex", "gpt-5.5", False, False, 0, 0, None), e
    assert EXTRACTORS["codex"] is extract_codex
    print("  ok  codex: one event per running-total increase; reasoning stays inside output")


def test_codex_attributes_tokens_to_model_in_force():
    p = _cx_write([_cx_ctx("gpt-5.5"), _cx_total(500, 0, 100),
                   _cx_ctx("gpt-5.4"), _cx_total(900, 0, 130)])
    got = [(e.model, e.input_tokens, e.output_tokens) for e in extract_codex(p, "C")]
    assert got == [("gpt-5.5", 500, 100), ("gpt-5.4", 400, 30)], got
    print("  ok  codex: each turn's tokens go to the model in force at that turn")


def test_codex_total_reset_starts_new_baseline():
    p = _cx_write([_cx_ctx("gpt-5.5"), _cx_total(1000, 0, 100), _cx_total(300, 0, 40)])
    got = [(e.event_id, e.input_tokens, e.output_tokens) for e in extract_codex(p, "C")]
    assert got == [("C:0", 1000, 100), ("C:1", 300, 40)], got
    print("  ok  codex: a running total that goes down starts a fresh baseline")


def test_codex_reads_zstd_and_nested_turn_context():
    recs = [_cx_total(1000, 400, 250, 10)]
    for label, ctx, compress in (("top-level, plain", _cx_ctx("gpt-5.5"), False),
                                 ("payload.type, plain", _cx_ctx("gpt-5.5", nested=True), False),
                                 ("top-level, zstd", _cx_ctx("gpt-5.5"), True),
                                 ("payload.type, zstd", _cx_ctx("gpt-5.5", nested=True), True)):
        (ev,) = extract_codex(_cx_write([ctx] + recs, compress=compress), "C")
        assert (ev.model, ev.input_tokens, ev.cache_read_tokens, ev.output_tokens) == (
            "gpt-5.5", 600, 400, 250), (label, ev)
    assert extract_codex(Path("/nonexistent.jsonl"), "C") == []
    print("  ok  codex: plain and zstd rollouts, turn_context at either nesting level")


def test_codex_without_turn_context_has_no_model():
    """No turn_context: the events carry no model (the roll-up then falls back to the
    header's) rather than a guessed one."""
    p = _cx_write([_cx_total(1000, 400, 250)])
    (ev,) = extract_codex(p, "C")
    assert (ev.model, ev.input_tokens, ev.output_tokens) == ("", 600, 250), ev
    print("  ok  codex: no turn_context means no model, never a guess")


def test_codex_skips_unreadable_records():
    p = _cx_write([_cx_ctx("gpt-5.5"), _cx_total(100, 0, 10)])
    with open(p, "a", encoding="utf-8") as fh:
        fh.write('{"type":"event_msg","payload":{"type":"token_count","info":'
                 '{"total_token_usage":{"input_tokens":NaN,"output_tokens":20}}}}\n')
        # A garbled count must not read as 0: that would look like a reset, and the
        # next total would be counted again from zero.
        fh.write('{"type":"event_msg","payload":{"type":"token_count","info":'
                 '{"total_token_usage":{"input_tokens":"lots","output_tokens":15}}}}\n')
        fh.write(json.dumps(_cx_total(300, 0, 30)) + "\n")
        fh.write('{"type":"event_msg","payload":{"type":"token_cou')     # half-written
    got = [(e.event_id, e.input_tokens, e.output_tokens) for e in extract_codex(p, "C")]
    assert got == [("C:0", 100, 10), ("C:1", 200, 20)], got
    print("  ok  codex: a corrupt count or half-written line is skipped, the baseline kept")


def test_codex_per_turn_events_price_each_turn_at_its_own_tier():
    """Per-turn events are not aggregates: each turn's own prompt picks its gpt-5.5
    tier, so two 200k-token turns stay in the first tier and the cost is complete —
    where one 400k aggregate would be a lower bound."""
    from sources.codex import CodexSource
    sid = "019e18fa-0d21-7461-922c-5ccaad36df05"
    root = Path(tempfile.mkdtemp())
    day = root / "sessions" / "2026" / "11" / "29"
    meta = {"timestamp": "2026-11-29T09:59:00Z", "type": "session_meta",
            "payload": {"id": sid, "timestamp": "2026-11-29T09:59:00Z", "cwd": "/x",
                        "cli_version": "0.150.1"}}
    user = {"timestamp": "2026-11-29T10:00:00Z", "type": "event_msg",
            "payload": {"type": "user_message", "message": "hi"}}
    path = _write_jsonl(day / f"rollout-2026-11-29T09-59-00-{sid}.jsonl",
                        [meta, _cx_ctx("gpt-5.5"), user,
                         _cx_total(200_000, 0, 0), _cx_total(400_000, 0, 0)])
    src = CodexSource(root / "sessions")
    conn = _db_with_session(sid, "codex")
    # An aggregate stored by the previous release's adapter is replaced, not summed.
    usage.replace_session_events(conn, sid, [
        _stored(f"{sid}:gpt-5.5", "gpt-5.5", sid, input_tokens=400_000, is_aggregate=True)])
    r = usage.record_session(path, src, conn)
    assert _ids(conn, sid) == [f"{sid}:0", f"{sid}:1"], _ids(conn, sid)
    assert (r["input_tokens"], r["cost_usd"], r["cost_complete"]) == (400_000, 2.0, 1), r
    print("  ok  codex: per-turn events price at their own prompt tier; the session is complete")


# --- Task 7: Copilot and OpenCode extractors ---
# Carry-overs from the Task 6 review first: Codex running totals that lack a field or
# carry a negative count, and a grown rollout re-read through the event store.
def test_codex_total_missing_a_field_keeps_the_baseline():
    """An empty total ({}) would read as all zeros — a counter reset — and the next total
    would then be counted again from zero. It is unreadable instead: skipped, baseline
    kept."""
    p = _cx_write([_cx_ctx("gpt-5.5"), _cx_total(1000, 800, 50),
                   {"timestamp": "2026-11-29T10:00:02Z", "type": "event_msg", "payload": {
                       "type": "token_count", "info": {"total_token_usage": {}}}},
                   _cx_total(1200, 900, 60)])
    evs = extract_codex(p, "C")
    assert (sum(e.input_tokens for e in evs), sum(e.cache_read_tokens for e in evs),
            sum(e.output_tokens for e in evs)) == (300, 900, 60), evs
    assert [e.event_id for e in evs] == ["C:0", "C:1"], evs
    print("  ok  codex: a total missing a field the last one had is skipped, the baseline kept")


def test_codex_negative_count_is_unreadable():
    p = _cx_write([_cx_ctx("gpt-5.5"), _cx_total(1000, 800, 50),
                   _cx_total(1100, -5, 55), _cx_total(1200, 900, 60)])
    got = [(e.event_id, e.input_tokens, e.cache_read_tokens, e.output_tokens)
           for e in extract_codex(p, "C")]
    assert got == [("C:0", 200, 800, 50), ("C:1", 100, 100, 10)], got
    print("  ok  codex: a total with a negative count is skipped, the baseline kept")


def test_codex_grown_rollout_reread_keeps_ids_unique():
    """A rollout stored while short, then re-read once it has grown: the ids of the
    first read are the same responses again, so the stored events are C:0..C:n with no
    duplicates and their tokens sum to the last running total."""
    totals = [(1000, 800, 50), (1000, 800, 50), (3000, 2600, 120), (5000, 4200, 300),
              (5200, 4300, 310)]
    recs = [_cx_ctx("gpt-5.5")] + [_cx_total(*t) for t in totals]
    conn = _db_with_session("C", "codex")
    usage.replace_session_events(conn, "C", extract_codex(_cx_write(recs[:4]), "C"))
    assert _ids(conn, "C") == ["C:0", "C:1"], _ids(conn, "C")
    usage.replace_session_events(conn, "C", extract_codex(_cx_write(recs), "C"))
    assert _ids(conn, "C") == ["C:0", "C:1", "C:2", "C:3"], _ids(conn, "C")
    got = _one(conn, "SELECT SUM(input_tokens + cache_read_tokens), SUM(cache_read_tokens), "
                     "SUM(output_tokens), COUNT(DISTINCT event_id), COUNT(*) FROM usage_events")
    assert got == (5200, 4300, 310, 4, 4), got
    print("  ok  codex: a grown rollout re-read stores C:0..C:n once; tokens = the last total")


# Copilot: still one aggregate per model (it records nothing finer), with fresh input
# and premium requests read correctly.
from usage_extractors import extract_copilot, extract_opencode  # noqa: E402


def _copilot_file(records: list) -> Path:
    d = Path(tempfile.mkdtemp()) / "session-state" / "c0ffee00-1111-4222-8333-444455556666"
    return _write_jsonl(d / "events.jsonl", records)


_CP_METRICS = {
    "claude-haiku-4.5": {"requests": {"count": 66, "cost": 0},
                         "usage": {"inputTokens": 2609127, "outputTokens": 39810,
                                   "cacheReadTokens": 2412219, "cacheWriteTokens": 194758,
                                   "reasoningTokens": 0}},
    "gpt-5.4": {"requests": {"count": 908, "cost": 22},
                "usage": {"inputTokens": 1000, "outputTokens": 465, "cacheReadTokens": 600,
                          "cacheWriteTokens": 0, "reasoningTokens": 444}}}


def test_copilot_input_is_inclusive_of_cache():
    """Copilot's inputTokens already include the cache reads and writes: the fresh input
    is what is left. reasoningTokens are part of outputTokens, not added to them. The
    last shutdown carrying modelMetrics wins; the events are aggregates dated by it."""
    early = {"type": "session.shutdown", "timestamp": "2026-11-29T09:00:00.000Z",
             "data": {"modelMetrics": {"gpt-5.4": {"usage": {"inputTokens": 1}}}}}
    last = {"type": "session.shutdown", "timestamp": "2026-11-29T10:05:00.000Z",
            "data": {"totalPremiumRequests": 22, "modelMetrics": _CP_METRICS}}
    p = _copilot_file([{"type": "user.message", "data": {"content": "hi"}}, early, last])
    evs = extract_copilot(p, "S")
    by_model = {e.model: e for e in evs}
    assert set(by_model) == {"claude-haiku-4.5", "gpt-5.4"}, evs
    h = by_model["claude-haiku-4.5"]
    assert (h.input_tokens, h.cache_read_tokens, h.cache_write_5m_tokens) == (2150, 2412219, 194758)
    assert (h.output_tokens, h.premium_requests) == (39810, 0), h
    g = by_model["gpt-5.4"]
    assert (g.input_tokens, g.output_tokens, g.premium_requests) == (400, 465, 22)
    for e in evs:
        assert (e.event_id, e.session_id, e.cli_source, e.ts, e.is_aggregate,
                e.cache_write_1h_tokens) == (f"S:{e.model}", "S", "copilot",
                                             "2026-11-29T10:05:00.000Z", True, 0), e
    assert EXTRACTORS["copilot"] is extract_copilot
    print("  ok  copilot: fresh input = input - cache read - cache write; reasoning stays in "
          "output; premium requests per model")


def test_copilot_without_shutdown_event_yields_nothing():
    p = _copilot_file([{"type": "session.model_change", "data": {"newModel": "gpt-5.4"}},
                       {"type": "user.message", "data": {"content": "hi"}},
                       {"type": "assistant.message", "data": {"content": "ok",
                                                              "outputTokens": 12}}])
    assert extract_copilot(p, "S") == []
    assert extract_copilot(Path("/nonexistent/events.jsonl"), "S") == []
    conn = _db_with_session("S", "copilot")
    r = _with_extractors({"copilot": extract_copilot}, lambda: usage.record_session(
        p, _FakeAdapter("copilot", "S"), conn))
    assert r == {}, r
    assert _session_row(conn, "S", "input_tokens", "output_tokens", "cost_usd") == (
        None, None, None)
    print("  ok  copilot: no shutdown event, no events; the row keeps NULL tokens")


def test_copilot_premium_requests_never_split_from_the_session_total():
    """A per-model requests.cost that is absent leaves that model's premium_requests
    None. With none of them recorded, the session's totalPremiumRequests is not split
    across models: every event stays None."""
    metrics = {"gpt-5.4": {"usage": {"inputTokens": 10, "outputTokens": 1}},
               "claude-haiku-4.5": {"requests": {"count": 3},
                                    "usage": {"inputTokens": 20, "outputTokens": 2}}}
    p = _copilot_file([{"type": "session.shutdown",
                        "data": {"totalPremiumRequests": 5, "modelMetrics": metrics}}])
    evs = extract_copilot(p, "S")
    assert sorted((e.model, e.premium_requests, e.ts) for e in evs) == [
        ("claude-haiku-4.5", None, ""), ("gpt-5.4", None, "")], evs
    metrics["gpt-5.4"]["requests"] = {"count": 4, "cost": 1.5}
    p = _copilot_file([{"type": "session.shutdown", "data": {"modelMetrics": metrics}}])
    got = {e.model: e.premium_requests for e in extract_copilot(p, "S")}
    assert got == {"gpt-5.4": 1.5, "claude-haiku-4.5": None}, got
    print("  ok  copilot: premium requests are per model or None, never a split of the total")


# OpenCode: one event per assistant message, carrying the cost OpenCode recorded.
_OC_T = 1_785_542_400_000          # 2026-08-01T00:00:00.000Z, epoch ms


def _oc_mixed_source(tmp: Path):
    """An OpenCode database holding one Portkey-routed session with a sub-agent child —
    a GPT, a Claude and a GLM model, each with recorded costs — projected to its mirror
    file by the real adapter (so line 1's stats are the adapter's own roll-up). Returns
    (source, mirror path, root id, child id)."""
    import test_smoke
    from sources.opencode import OpenCodeSource
    root, child = ("ses_" + t.ljust(26, "0") for t in ("mixPortkeyRoot", "mixPortkeyKid"))
    data = tmp / "data"
    data.mkdir(parents=True)
    conn = sqlite3.connect(str(data / "opencode.db"))
    test_smoke._oc_schema(conn)
    T = _OC_T
    conn.execute("INSERT INTO project VALUES ('p', '/Users/x/proj', 'git', 'proj', ?, ?)", (T, T))
    for sid, parent, title in ((root, None, "compare models"), (child, root, "scan")):
        conn.execute("INSERT INTO session (id, project_id, parent_id, slug, directory, path, "
                     "title, version, time_created, time_updated) VALUES (?, 'p', ?, 's', "
                     "'/Users/x/proj', 'Users/x/proj', ?, '1.18.15', ?, ?)",
                     (sid, parent, title, T, T + 60_000))

    def msg(sid, mid, t, data):
        conn.execute("INSERT INTO message VALUES (?, ?, ?, ?, ?)", (mid, sid, t, t, json.dumps(data)))

    def asst(model, t, cost, inp, out, reasoning=0, cr=0, cw=0):
        return {"role": "assistant", "providerID": "portkey", "modelID": model, "cost": cost,
                "tokens": {"input": inp, "output": out, "reasoning": reasoning,
                           "cache": {"read": cr, "write": cw}},
                "time": {"created": t, "completed": t + 500}}
    msg(root, "msg_mixu1", T + 1000, {"role": "user", "time": {"created": T + 1000}})
    conn.execute("INSERT INTO part VALUES ('prt_mix1', 'msg_mixu1', ?, ?, ?, ?)",
                 (root, T + 1000, T + 1000, json.dumps({"type": "text", "text": "compare"})))
    msg(root, "msg_mixa1", T + 2000, asst("gpt-5.4", T + 2000, 0.0412, 1200, 300, 20, 9000, 400))
    msg(root, "msg_mixa2", T + 3000, asst("claude-sonnet-4-6", T + 3000, 0.0733, 2000, 500, 0,
                                          15000, 600))
    msg(root, "msg_mixa3", T + 4000, asst("glm-5.1", T + 4000, 0.0185, 800, 200, 40))
    msg(child, "msg_mixc1", T + 2500, {"role": "user", "time": {"created": T + 2500}})
    msg(child, "msg_mixc2", T + 2600, asst("gpt-5.4", T + 2600, 0.001234, 50, 10, 5))
    msg(child, "msg_mixc3", T + 2700, asst("glm-5.1", T + 2700, 0.000987, 30, 7))
    conn.commit()
    conn.close()
    src = OpenCodeSource(data_dir=data, mirror_dir=tmp / "mirror")
    (path,) = list(src.discover())
    return src, path, root, child


def test_opencode_one_event_per_message_with_source_cost():
    sid = "ses_" + "threeMessages".ljust(26, "0")
    p = _mirror(Path(tempfile.mkdtemp()) / f"{sid}.jsonl", sid, {
        "portkey/gpt-5.4": {"input": 10, "output": 5, "cost": 0.01},
        "portkey/glm-5.1": {"input": 20, "output": 6, "cost": 0.0085}})
    head = json.loads(p.read_text().splitlines()[0])
    child = {"type": "message", "session": "ses_" + "child".ljust(26, "0"),
             "info": {"id": "msg_m3", "role": "assistant", "providerID": "portkey",
                      "modelID": "glm-5.1", "cost": 0.002, "time": {"created": _OC_T},
                      "tokens": {"input": 3, "output": 1, "reasoning": 0,
                                 "cache": {"read": 0, "write": 0}}}}
    head["stats"]["models"]["portkey/glm-5.1"].update(input=23, output=7, cost=0.0105)
    head["stats"]["cost_usd"] = 0.0205
    rest = p.read_text().splitlines()[1:]
    p.write_text("\n".join([json.dumps(head), *rest, json.dumps(child)]) + "\n")
    evs = extract_opencode(p, sid)
    assert len(evs) == 3, evs
    sub = [e for e in evs if e.is_subagent]
    assert [e.event_id for e in sub] == ["msg_m3"], evs
    assert sub[0].ts == "2026-08-01T00:00:00.000Z", sub[0]
    assert round(sum(e.source_usd for e in evs), 6) == 0.0205 == head["stats"]["cost_usd"]
    assert all(not e.is_aggregate and e.session_id == sid for e in evs), evs
    assert EXTRACTORS["opencode"] is extract_opencode
    print("  ok  opencode: one event per assistant message, children as subagent; costs sum "
          "to line 1")


def test_opencode_mixed_portkey_models_match_the_mirror_header():
    """Through the real projection: a root and a sub-agent child, a GPT, a Claude and a
    GLM model behind Portkey. The events' recorded costs sum to line 1's cost_usd and
    their tokens to its per-model totals; the cost pass bills exactly that sum, with a
    list price only where pricing.json has the model."""
    from sources.base import to_iso_utc
    src, path, root, child = _oc_mixed_source(Path(tempfile.mkdtemp()))
    st = json.loads(path.read_text().splitlines()[0])["stats"]
    evs = extract_opencode(path, root)
    assert sorted((e.event_id, e.model, e.is_subagent) for e in evs) == [
        ("msg_mixa1", "portkey/gpt-5.4", False), ("msg_mixa2", "portkey/claude-sonnet-4-6", False),
        ("msg_mixa3", "portkey/glm-5.1", False), ("msg_mixc2", "portkey/gpt-5.4", True),
        ("msg_mixc3", "portkey/glm-5.1", True)], evs
    assert st["cost_usd"] == 0.135221, st
    assert round(sum(e.source_usd for e in evs), 6) == st["cost_usd"], evs
    assert (evs.complete, evs.problem) == (True, ""), evs.problem
    per_model: dict = {}
    for e in evs:
        acc = per_model.setdefault(e.model, [0, 0, 0, 0, 0.0])
        for i, v in enumerate((e.input_tokens, e.output_tokens, e.cache_read_tokens,
                               e.cache_write_5m_tokens, e.source_usd)):
            acc[i] += v
    assert {m: a[:4] + [round(a[4], 6)] for m, a in per_model.items()} == {
        m: [t["input"], t["output"] + t["reasoning"], t["cache_read"], t["cache_write"], t["cost"]]
        for m, t in st["models"].items()}, (per_model, st["models"])
    a1 = next(e for e in evs if e.event_id == "msg_mixa1")
    assert (a1.ts, a1.input_tokens, a1.output_tokens, a1.cache_read_tokens,
            a1.cache_write_5m_tokens, a1.source_usd) == (to_iso_utc(_OC_T + 2000), 1200, 320,
                                                         9000, 400, 0.0412), a1
    conn = _temp_db()
    indexer.upsert(src.parse_header(path), conn=conn)
    r = usage.record_session(path, src, conn)
    assert (r["cost_billed_usd"], r["cost_basis"]) == (0.135221, "source"), r
    priced = dict(conn.execute("SELECT event_id, list_usd IS NOT NULL FROM usage_events"))
    assert priced == {"msg_mixa1": 1, "msg_mixa2": 1, "msg_mixa3": 0, "msg_mixc2": 1,
                      "msg_mixc3": 0}, priced
    print("  ok  opencode: Portkey GPT/Claude/GLM with a child — costs and tokens match line 1; "
          "billed = the recorded sum")


def test_opencode_local_model_is_unpriced_at_list_but_has_source_cost():
    sid = "ses_" + "localOllama".ljust(26, "0")
    p = _mirror(Path(tempfile.mkdtemp()) / f"{sid}.jsonl", sid, {
        "ollama/qwen3.8-fast": {"input": 900, "output": 120, "cost": 0}})
    (ev,) = extract_opencode(p, sid)
    ev.list_usd = costs.price_event(ev, costs.load_pricing())
    assert (ev.model, ev.list_usd, ev.source_usd, ev.input_tokens) == (
        "ollama/qwen3.8-fast", None, 0.0, 900), ev
    print("  ok  opencode: a local model has no list price but keeps its recorded $0")


def test_opencode_skips_messages_without_id_or_spend():
    """A message with no id is skipped and counted on the result (never an id made up
    from its position), which is then not complete. User messages and assistant messages with neither tokens nor
    a recorded cost are no events; spend with no model is bucketed as the roll-up does."""
    sid = "ses_" + "edgeCases".ljust(26, "0")
    p = _mirror(Path(tempfile.mkdtemp()) / f"{sid}.jsonl", sid, {
        "portkey/gpt-5.4": {"input": 10, "output": 5, "cost": 0.01}})
    tokens = {"input": 7, "output": 3, "reasoning": 0, "cache": {"read": 0, "write": 0}}
    extra = [
        {"role": "assistant", "providerID": "portkey", "modelID": "gpt-5.4", "cost": 0.5,
         "tokens": tokens},                                                    # no id
        {"id": "msg_empty", "role": "assistant", "providerID": "portkey", "modelID": "gpt-5.4",
         "tokens": {"input": 0, "output": 0, "reasoning": 0, "cache": {"read": 0, "write": 0}}},
        {"id": "msg_nomodel", "role": "assistant", "tokens": tokens},
        {"id": "msg_user", "role": "user", "cost": 1.0, "tokens": tokens}]
    with open(p, "a", encoding="utf-8") as fh:
        for info in extra:
            fh.write(json.dumps({"type": "message", "session": sid, "info": info}) + "\n")
        # A cost too large for a float (an integer literal json reads exactly) is no
        # recorded cost, not a crash.
        fh.write('{"type":"message","session":"' + sid + '","info":{"id":"msg_huge",'
                 '"role":"assistant","providerID":"portkey","modelID":"gpt-5.4","cost":1'
                 + "0" * 400 + ',"tokens":{"input":2}}}\n')
        fh.write('{"type":"message","session":"' + sid + '","info":{"id":"msg_half')
    err = io.StringIO()
    with redirect_stderr(err):
        evs = extract_opencode(p, sid)
    got = sorted((e.event_id, e.model, e.input_tokens, e.source_usd) for e in evs)
    assert got == [(f"msg_{sid[4:]}_0", "portkey/gpt-5.4", 10, 0.01),
                   ("msg_huge", "portkey/gpt-5.4", 2, None),
                   ("msg_nomodel", "unknown/unknown", 7, None)], got
    assert err.getvalue() == "", err.getvalue()     # record_session reports it, once
    assert (evs.skipped, evs.complete, evs.problem) == (1, False, "1 message(s) with no id"), (
        evs.skipped, evs.complete, evs.problem)
    print("  ok  opencode: no id -> skipped and counted, not complete; no spend -> no event; "
          "no model -> unknown/unknown")


def test_opencode_stored_aggregates_give_way_to_message_events():
    """A session the previous release stored as per-model aggregates
    ("<sid>:<model>"): the next cost pass leaves only its per-message events, and the
    billed figure is unchanged."""
    from sources.opencode import OpenCodeSource
    sid = "ses_" + "upgradeAggs".ljust(26, "0")
    tmp = Path(tempfile.mkdtemp())
    models = {"portkey/claude-sonnet-4-6": {"input": 2000, "output": 500, "cache_read": 15000,
                                            "cache_write": 600, "cost": 0.0733},
              "portkey/glm-5.1": {"input": 800, "output": 200, "reasoning": 40, "cost": 0.0185}}
    path = _mirror(tmp / "mirror" / f"{sid}.jsonl", sid, models)
    src = OpenCodeSource(data_dir=tmp / "data", mirror_dir=tmp / "mirror")
    conn = _temp_db()
    indexer.upsert(src.parse_header(path), conn=conn)
    old = [UsageEvent(event_id=f"{sid}:{m}", session_id=sid, cli_source="opencode", model=m,
                      is_aggregate=True, ts="2026-08-01T00:01:00.000Z",
                      input_tokens=t["input"], output_tokens=t["output"] + t.get("reasoning", 0),
                      cache_read_tokens=t.get("cache_read", 0),
                      cache_write_5m_tokens=t.get("cache_write", 0), source_usd=t["cost"])
           for m, t in models.items()]
    usage.replace_session_events(conn, sid, old)
    before = usage.rollup_session(conn, sid, sbconfig.billing_for("opencode"))
    r = usage.record_session(path, src, conn)
    assert _ids(conn, sid) == [f"msg_{sid[4:]}_0", f"msg_{sid[4:]}_1"], _ids(conn, sid)
    assert _one(conn, "SELECT SUM(is_aggregate) FROM usage_events") == (0,)
    assert before["cost_billed_usd"] == r["cost_billed_usd"] == 0.0918, (before, r)
    assert _session_row(conn, sid, "cost_billed_usd", "cost_basis") == (0.0918, "source")
    assert (r["input_tokens"], r["output_tokens"]) == (before["input_tokens"],
                                                       before["output_tokens"]), (before, r)
    print("  ok  opencode: stored aggregates give way to per-message events; billed unchanged")


# Fix round 1: a full OpenCode extraction is authoritative; skipped and undated messages.
def _oc_recorded(conn, tmp: Path, sid: str, models: dict):
    """(Re)write `sid`'s mirror under tmp/mirror with `models`, index its header into
    `conn` and run the cost pass on it. Returns (roll-up values, mirror path)."""
    from sources.opencode import OpenCodeSource
    path = _mirror(tmp / "mirror" / f"{sid}.jsonl", sid, models)
    src = OpenCodeSource(data_dir=tmp / "data", mirror_dir=tmp / "mirror")
    indexer.upsert(src.parse_header(path), conn=conn)
    return usage.record_session(path, src, conn), path


def test_opencode_reverted_message_leaves_the_store():
    """OpenCode's undo deletes the reverted messages from its database and the mirror is
    re-projected without them: the next pass drops their stored events, so the billed
    figure follows the header down instead of keeping the reverted spend forever."""
    sid = "ses_" + "undoneTurn".ljust(26, "0")
    tmp, conn = Path(tempfile.mkdtemp()), _temp_db()
    two = {"portkey/gpt-5.4": {"input": 10, "output": 5, "cost": 0.04},
           "portkey/glm-5.1": {"input": 20, "output": 6, "cost": 0.0185}}
    r, _ = _oc_recorded(conn, tmp, sid, two)
    assert r["cost_billed_usd"] == 0.0585, r
    r, path = _oc_recorded(conn, tmp, sid, {"portkey/gpt-5.4": two["portkey/gpt-5.4"]})
    head = json.loads(path.read_text().splitlines()[0])
    assert _ids(conn, sid) == [f"msg_{sid[4:]}_0"], _ids(conn, sid)
    assert r["cost_billed_usd"] == head["stats"]["cost_usd"] == 0.04, r
    assert _session_row(conn, sid, "cost_billed_usd", "input_tokens") == (0.04, 10)
    print("  ok  opencode: a reverted message's event leaves the store; billed = the new header")


def test_claude_reread_without_a_message_keeps_it():
    """Claude stays non-authoritative: a session spans several files, and a read that
    misses one must not erase the usage stored from it."""
    sid = "0a1b2c3d-1111-4222-8333-444455556666"
    path = Path(tempfile.mkdtemp()) / f"{sid}.jsonl"
    conn = _db_with_session(sid)
    for recs in ([_asst("msg_A", _USAGE_A), _asst("msg_B", {"output_tokens": 7})],
                 [_asst("msg_A", _USAGE_A)]):
        _write_jsonl(path, recs)
        usage.record_session(path, _FakeAdapter("claude", sid), conn)
    assert _ids(conn, sid) == ["msg_A", "msg_B"], _ids(conn, sid)
    print("  ok  claude: a re-read missing a message keeps its stored event")


def test_authoritative_reextraction_never_touches_another_sessions_event():
    conn = _db_with_session("A")
    conn.execute("INSERT INTO sessions (session_id) VALUES ('B')")
    usage.replace_session_events(conn, "A", [_stored("e1", "claude-opus-5-5", "A", output_tokens=1)])
    usage.replace_session_events(conn, "B", [_stored("e1", "claude-opus-5-5", "B", output_tokens=9),
                                             _stored("e2", "claude-opus-5-5", "B", output_tokens=9)],
                                 authoritative=True)
    usage.replace_session_events(conn, "B", [_stored("e2", "claude-opus-5-5", "B", output_tokens=9)],
                                 authoritative=True)
    rows = sorted(tuple(r) for r in conn.execute(
        "SELECT event_id, session_id, output_tokens FROM usage_events"))
    assert rows == [("e1", "A", 1), ("e2", "B", 9)], rows
    print("  ok  event store: an authoritative re-read never deletes another session's event")


def test_empty_opencode_extraction_keeps_stored_events():
    """An unreadable mirror extracts nothing; nothing stored is deleted or re-figured."""
    sid = "ses_" + "goneMirror".ljust(26, "0")
    tmp, conn = Path(tempfile.mkdtemp()), _temp_db()
    _oc_recorded(conn, tmp, sid, {"portkey/glm-5.1": {"input": 20, "output": 6, "cost": 0.0185}})
    before = _session_row(conn, sid, "cost_billed_usd", "input_tokens", "cost_complete")
    with redirect_stderr(io.StringIO()):
        usage.record_session(tmp / "nonexistent.jsonl", _FakeAdapter("opencode", sid), conn)
    assert _ids(conn, sid) == [f"msg_{sid[4:]}_0"], _ids(conn, sid)
    assert _session_row(conn, sid, "cost_billed_usd", "input_tokens", "cost_complete") == before
    assert before[:2] == (0.0185, 20), before
    print("  ok  opencode: an empty extraction keeps the stored events and figures")


def test_authoritative_reextraction_with_many_ids():
    conn = _db_with_session("S", "opencode")
    evs = [_stored(f"msg_{k:05d}", "claude-opus-5-5", "S", output_tokens=1) for k in range(1500)]
    assert usage.replace_session_events(conn, "S", evs, authoritative=True) == 1500
    assert usage.replace_session_events(conn, "S", evs[:700] + evs[701:], authoritative=True) == 1499
    assert "msg_00700" not in _ids(conn, "S") and len(set(_ids(conn, "S"))) == 1499
    print("  ok  event store: an authoritative re-read over 1,500 ids drops exactly the missing one")


def test_opencode_message_without_id_marks_the_session_incomplete():
    sid = "ses_" + "idlessMsg".ljust(26, "0")
    model = {"portkey/gpt-5.4": {"input": 10, "output": 5, "cost": 0.04}}
    tmp, conn = Path(tempfile.mkdtemp()), _temp_db()
    r, path = _oc_recorded(conn, tmp, sid, model)
    assert r["cost_complete"] == 1, r            # complete without the id-less message
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "message", "session": sid, "info": {
            "role": "assistant", "providerID": "portkey", "modelID": "gpt-5.4", "cost": 0.5,
            "tokens": {"input": 3}}}) + "\n")
    from sources.opencode import OpenCodeSource
    err = io.StringIO()
    with redirect_stderr(err):
        r = usage.record_session(path, OpenCodeSource(data_dir=tmp / "data",
                                                      mirror_dir=tmp / "mirror"), conn)
    assert r["cost_complete"] == 0 and r["cost_billed_usd"] == 0.04, r
    assert _session_row(conn, sid, "cost_complete") == (0,)
    assert err.getvalue().splitlines() == [
        f"  ! usage: {sid}: opencode transcript not verified complete (1 message(s) with "
        "no id); stored events kept, session marked incomplete"], err.getvalue()
    print("  ok  opencode: a message skipped for having no id leaves the session incomplete")


def test_undated_message_is_priced_by_the_header_date():
    """A per-message event with no time.created is dated by the session's last activity,
    as an aggregate is, so it still finds its price row — but that row is a guess, so
    the session is incomplete. The same session with the time recorded is complete."""
    from sources.opencode import OpenCodeSource
    for dated in (False, True):
        sid = "ses_" + ("datedMsg" if dated else "undatedMsg").ljust(26, "0")
        tmp = Path(tempfile.mkdtemp())
        path = _mirror(tmp / "mirror" / f"{sid}.jsonl", sid,
                       {"portkey/gpt-5.4": {"input": 100_000, "output": 0, "cost": 0.25}})
        lines = [json.loads(ln) for ln in path.read_text().splitlines()]
        if not dated:
            del lines[2]["info"]["time"]
        path.write_text("".join(json.dumps(ln) + "\n" for ln in lines))
        src = OpenCodeSource(data_dir=tmp / "data", mirror_dir=tmp / "mirror")
        conn = _temp_db()
        indexer.upsert(src.parse_header(path), conn=conn)
        r = usage.record_session(path, src, conn)
        ts, list_usd, agg = _one(conn, "SELECT ts, list_usd, is_aggregate FROM usage_events")
        assert (list_usd, agg) == (0.25, 0) and ts, (ts, list_usd, agg)
        assert (ts == src.parse_header(path).last_activity) is not dated, ts
        assert (r["cost_usd"], r["cost_complete"]) == (0.25, 1 if dated else 0), r
    print("  ok  record_session: an undated per-message event is priced by the header date and "
          "leaves the session incomplete; a dated one does not")


def test_unpriced_summary_skips_models_with_a_recorded_cost():
    conn = _db_with_session("S", "opencode")
    usage.replace_session_events(conn, "S", [
        UsageEvent(event_id="m1", session_id="S", cli_source="opencode", model="portkey/glm-x",
                   input_tokens=10, source_usd=0.01),
        UsageEvent(event_id="m2", session_id="S", cli_source="opencode", model="ollama/qwen-x",
                   input_tokens=10)])
    assert cc._unpriced_models(conn, ["opencode"]) == [("ollama/qwen-x", 1)]
    print("  ok  compute-costs: a model with a recorded cost is not listed as unpriced")


# Fix round 2: stored OpenCode events are deleted only after a verified-complete read.
_THREE = {"portkey/gpt-5.4-mini": {"input": 100, "output": 10, "cost": 0.01},
          "portkey/claude-sonnet-4-6": {"input": 200, "output": 20, "cache_read": 50,
                                        "cost": 0.02},
          "portkey/gpt-5.4": {"input": 300, "output": 30, "reasoning": 5, "cost": 0.03}}


def _oc_three_stored(sid: str):
    """A three-message, fully priced OpenCode session recorded once from a clean mirror.
    Returns (conn, mirror path, source)."""
    from sources.opencode import OpenCodeSource
    tmp, conn = Path(tempfile.mkdtemp()), _temp_db()
    r, path = _oc_recorded(conn, tmp, sid, _THREE)
    assert (r["cost_billed_usd"], r["cost_complete"], len(_ids(conn, sid))) == (0.06, 1, 3), r
    return conn, path, OpenCodeSource(data_dir=tmp / "data", mirror_dir=tmp / "mirror")


def _with_read_failing(path: Path, fn):
    """Run fn() with usage_extractors.open replaced by a file that yields `path`'s first
    three lines (header, user message, one assistant message), then raises OSError."""
    head = path.read_text().splitlines(keepends=True)[:3]

    class _Cut:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def __iter__(self):
            yield from head
            raise OSError("disk went away")

    usage_extractors.open = _Cut
    try:
        return fn()
    finally:
        del usage_extractors.open


def _oc_rerecord(conn, path, src):
    err = io.StringIO()
    with redirect_stderr(err):
        r = usage.record_session(path, src, conn)
    return r, err.getvalue().splitlines()


def _assert_all_kept(conn, sid, r, lines, reason):
    """Nothing deleted, the billed figure and tokens unchanged, the session incomplete,
    and exactly one stderr line naming the session and `reason`."""
    assert _ids(conn, sid) == [f"msg_{sid[4:]}_{k}" for k in range(3)], _ids(conn, sid)
    assert _one(conn, "SELECT SUM(is_aggregate) FROM usage_events WHERE session_id = ?",
                (sid,)) == (0,)
    assert (r["cost_billed_usd"], r["input_tokens"], r["cost_complete"]) == (0.06, 600, 0), r
    assert _session_row(conn, sid, "cost_billed_usd", "cost_complete") == (0.06, 0)
    assert len(lines) == 1 and lines[0].startswith(f"  ! usage: {sid}: ") and reason in lines[0], lines


def test_truncated_opencode_mirror_deletes_nothing():
    """A crash mid-write can leave line 1 intact and the tail gone: the header still
    describes three messages, the file holds one. Not verified, so nothing is deleted."""
    sid = "ses_" + "cutShort".ljust(26, "0")
    conn, path, src = _oc_three_stored(sid)
    path.write_text("\n".join(path.read_text().splitlines()[:3]) + "\n")
    r, lines = _oc_rerecord(conn, path, src)
    _assert_all_kept(conn, sid, r, lines, "recorded costs sum to 0.01 but the header says 0.06")
    print("  ok  opencode: a truncated mirror deletes nothing and leaves the session incomplete")


def test_unparseable_opencode_line_deletes_nothing():
    sid = "ses_" + "garbledLine".ljust(26, "0")
    conn, path, src = _oc_three_stored(sid)
    lines = path.read_text().splitlines()
    lines[3] = '{"type":"message","info":{"role":"assistant","cost":0.0'     # garbled
    path.write_text("\n".join(lines) + "\n")
    r, err = _oc_rerecord(conn, path, src)
    _assert_all_kept(conn, sid, r, err, "1 unreadable message line(s)")
    print("  ok  opencode: an unparseable message line deletes nothing; session incomplete")


def test_opencode_read_failing_part_way_deletes_nothing():
    """The deletion guard: a read that fails after the header and one message must not
    count as the whole session (this test fails if record_session deletes on an
    unverified extraction)."""
    sid = "ses_" + "readFails".ljust(26, "0")
    conn, path, src = _oc_three_stored(sid)
    r, lines = _with_read_failing(path, lambda: _oc_rerecord(conn, path, src))
    _assert_all_kept(conn, sid, r, lines, "read failed: OSError")
    print("  ok  opencode: a read failing part-way deletes nothing; session incomplete")


def test_clean_opencode_rewrite_still_deletes_the_reverted_message():
    sid = "ses_" + "cleanUndo".ljust(26, "0")
    conn, path, src = _oc_three_stored(sid)
    two = dict(list(_THREE.items())[:2])
    r, path = _oc_recorded(conn, path.parent.parent, sid, two)
    assert _ids(conn, sid) == [f"msg_{sid[4:]}_0", f"msg_{sid[4:]}_1"], _ids(conn, sid)
    head = json.loads(path.read_text().splitlines()[0])
    assert r["cost_billed_usd"] == head["stats"]["cost_usd"] == 0.03, r
    assert r["cost_complete"] == 1, r
    print("  ok  opencode: a clean re-projection without a message deletes its event")


def test_opencode_mirror_not_matching_its_header_deletes_nothing():
    sid = "ses_" + "headerSays".ljust(26, "0")
    conn, path, src = _oc_three_stored(sid)
    _mirror(path, sid, dict(list(_THREE.items())[:2]))
    lines = path.read_text().splitlines()
    head = json.loads(lines[0])
    head["stats"]["cost_usd"] = 0.05
    path.write_text("\n".join([json.dumps(head)] + lines[1:]) + "\n")
    r, err = _oc_rerecord(conn, path, src)
    _assert_all_kept(conn, sid, r, err, "recorded costs sum to 0.03 but the header says 0.05")
    print("  ok  opencode: messages that do not add up to the header delete nothing")


def test_authoritative_delete_spans_several_chunks():
    conn = _db_with_session("S", "opencode")
    conn.execute("INSERT INTO sessions (session_id) VALUES ('T')")
    usage.replace_session_events(conn, "T", [_stored("t1", "claude-opus-5-5", "T", output_tokens=1)])
    evs = [_stored(f"msg_{k:05d}", "claude-opus-5-5", "S", output_tokens=1) for k in range(1500)]
    usage.replace_session_events(conn, "S", evs, authoritative=True)
    keep = evs[::5]
    assert usage.replace_session_events(conn, "S", keep, authoritative=True) == 300
    assert _ids(conn, "S") == sorted(e.event_id for e in keep)
    assert _ids(conn, "T") == ["t1"]
    print("  ok  event store: an authoritative delete of 1,200 ids across chunks keeps exactly "
          "the 300 re-read; another session untouched")


def test_undated_aggregate_is_not_counted_as_a_guess():
    """Aggregates are dated from the header by design; only an undated per-response
    event makes the session incomplete."""
    def extract(path, sid):
        return [UsageEvent(event_id=f"{sid}:claude-opus-5-5", session_id=sid,
                           cli_source="copilot", model="claude-opus-5-5", output_tokens=M,
                           is_aggregate=True)]
    conn = _db_with_session("s1", "copilot")
    r = _with_extractors({"copilot": extract}, lambda: usage.record_session(
        Path("x"), _header_adapter("copilot", "s1", "2026-11-29T10:00:00.000Z", ""), conn))
    assert (r["cost_usd"], r["cost_complete"]) == (20.0, 1), r
    print("  ok  record_session: an undated aggregate on a flat-priced model stays complete")


# Fix round 3: an unverified read never replaces stored aggregates; a verified empty
# read clears the session.
def _oc_with_aggregates(sid: str):
    """A three-model OpenCode session as the previous release stored it — one aggregate
    "<sid>:<model>" per model, billed 0.06 — with a clean mirror of its three messages
    on disk. Returns (conn, mirror path, source)."""
    from sources.opencode import OpenCodeSource
    tmp = Path(tempfile.mkdtemp())
    path = _mirror(tmp / "mirror" / f"{sid}.jsonl", sid, _THREE)
    src = OpenCodeSource(data_dir=tmp / "data", mirror_dir=tmp / "mirror")
    conn = _temp_db()
    indexer.upsert(src.parse_header(path), conn=conn)
    usage.replace_session_events(conn, sid, [
        UsageEvent(event_id=f"{sid}:{m}", session_id=sid, cli_source="opencode", model=m,
                   is_aggregate=True, ts="2026-08-01T00:01:00.000Z", input_tokens=t["input"],
                   output_tokens=t["output"] + t.get("reasoning", 0),
                   cache_read_tokens=t.get("cache_read", 0), source_usd=t["cost"])
        for m, t in _THREE.items()])
    r = usage.rollup_session(conn, sid, sbconfig.billing_for("opencode"))
    assert r["cost_billed_usd"] == 0.06, r
    return conn, path, src


def _assert_aggregates_kept(conn, sid, r, lines, reason):
    assert _one(conn, "SELECT COUNT(*), SUM(is_aggregate) FROM usage_events "
                      "WHERE session_id = ?", (sid,)) == (3, 3), _ids(conn, sid)
    assert (r["cost_billed_usd"], r["input_tokens"], r["cost_complete"]) == (0.06, 600, 0), r
    assert _session_row(conn, sid, "cost_billed_usd", "cost_complete") == (0.06, 0)
    assert len(lines) == 1 and lines[0].startswith(f"  ! usage: {sid}: ") and reason in lines[0], lines


def test_truncated_mirror_never_replaces_stored_aggregates():
    sid = "ses_" + "aggCutShort".ljust(26, "0")
    conn, path, src = _oc_with_aggregates(sid)
    path.write_text("\n".join(path.read_text().splitlines()[:3]) + "\n")
    r, lines = _oc_rerecord(conn, path, src)
    _assert_aggregates_kept(conn, sid, r, lines, "recorded costs sum to 0.01")
    print("  ok  opencode upgrade: a truncated mirror leaves the stored aggregates and their "
          "billed figure; session incomplete")


def test_read_failing_part_way_never_replaces_stored_aggregates():
    sid = "ses_" + "aggReadFails".ljust(26, "0")
    conn, path, src = _oc_with_aggregates(sid)
    r, lines = _with_read_failing(path, lambda: _oc_rerecord(conn, path, src))
    _assert_aggregates_kept(conn, sid, r, lines, "read failed: OSError")
    print("  ok  opencode upgrade: a read failing part-way leaves the stored aggregates; "
          "session incomplete")


def test_clean_mirror_replaces_stored_aggregates():
    sid = "ses_" + "aggCleanRead".ljust(26, "0")
    conn, path, src = _oc_with_aggregates(sid)
    r, lines = _oc_rerecord(conn, path, src)
    assert lines == [], lines
    assert _ids(conn, sid) == [f"msg_{sid[4:]}_{k}" for k in range(3)], _ids(conn, sid)
    assert _one(conn, "SELECT SUM(is_aggregate) FROM usage_events") == (0,)
    head = json.loads(path.read_text().splitlines()[0])
    assert r["cost_billed_usd"] == head["stats"]["cost_usd"] == 0.06, r
    assert r["cost_complete"] == 1, r
    print("  ok  opencode upgrade: a verified mirror replaces the aggregates; billed = header")


def test_verified_empty_mirror_clears_the_session():
    """Every assistant message undone: the mirror reconciles to no messages and $0, so
    the stored events (per-message or aggregate) go and the row is written as zero —
    not left holding the old figures, and not NULL."""
    from sources.opencode import OpenCodeSource
    sid = "ses_" + "allUndone".ljust(26, "0")
    tmp, conn = Path(tempfile.mkdtemp()), _temp_db()
    r, _ = _oc_recorded(conn, tmp, sid, dict(list(_THREE.items())[:2]))
    assert (r["cost_billed_usd"], len(_ids(conn, sid))) == (0.03, 2), r
    sid2 = "ses_" + "allUndoneAgg".ljust(26, "0")
    conn2, path2, src2 = _oc_with_aggregates(sid2)
    for c, s, (r, lines) in (
            (conn, sid, _oc_rerecord(conn, _mirror(tmp / "mirror" / f"{sid}.jsonl", sid, {}),
                                     OpenCodeSource(data_dir=tmp / "data",
                                                    mirror_dir=tmp / "mirror"))),
            (conn2, sid2, _oc_rerecord(conn2, _mirror(path2, sid2, {}), src2))):
        assert lines == [] and _ids(c, s) == [], (lines, _ids(c, s))
        got = (r["cost_billed_usd"], r["cost_usd"], r["cost_basis"], r["cost_complete"],
               r["input_tokens"], r["output_tokens"])
        assert got == (0.0, 0.0, "source", 1, 0, 0), got
        assert _session_row(c, s, "cost_billed_usd", "cost_usd", "input_tokens",
                            "output_tokens", "cache_read_tokens") == (0.0, 0.0, 0, 0, 0)
    print("  ok  opencode: a verified empty mirror clears the session's events and writes $0")


def test_unverified_empty_read_changes_nothing_stored():
    """An unreadable mirror extracts nothing and verifies nothing: the stored events and
    the billed figure stay (the session is flagged incomplete until a clean read)."""
    sid = "ses_" + "unreadable".ljust(26, "0")
    tmp, conn = Path(tempfile.mkdtemp()), _temp_db()
    r, _ = _oc_recorded(conn, tmp, sid, dict(list(_THREE.items())[:2]))
    before = _session_row(conn, sid, "cost_billed_usd", "cost_usd", "input_tokens")
    assert before == (0.03, r["cost_usd"], 300) and r["cost_complete"] == 1, (before, r)
    r, lines = _oc_rerecord(conn, tmp / "nonexistent.jsonl", _FakeAdapter("opencode", sid))
    assert _ids(conn, sid) == [f"msg_{sid[4:]}_0", f"msg_{sid[4:]}_1"], _ids(conn, sid)
    assert _session_row(conn, sid, "cost_billed_usd", "cost_usd", "input_tokens") == before
    assert r["cost_complete"] == 0 and len(lines) == 1 and "read failed" in lines[0], (r, lines)
    print("  ok  opencode: an unverified empty read keeps the stored events and figures")


def _files_touched(fn) -> tuple:
    """Run fn() while recording every path opened, stat'ed or listed (builtins/io open,
    os.stat/lstat, os.scandir, os.listdir, sqlite3.connect); (fn's result, set of paths).
    Integer file descriptors are not paths and are not recorded."""
    import builtins
    seen = set()
    names = [(builtins, "open"), (io, "open"), (os, "stat"), (os, "lstat"),
             (os, "scandir"), (os, "listdir"), (sqlite3, "connect")]
    saved = [(mod, name, getattr(mod, name)) for mod, name in names]

    def spy(real):
        def wrapped(*a, **k):
            target = a[0] if a else k.get("path", k.get("file", k.get("database")))
            if isinstance(target, (str, bytes, os.PathLike)):
                seen.add(os.path.abspath(os.fsdecode(target)))
            return real(*a, **k)
        return wrapped
    for mod, name, real in saved:
        setattr(mod, name, spy(real))
    try:
        return fn(), seen
    finally:
        for mod, name, real in saved:
            setattr(mod, name, real)


def test_coalescing_sources_extractors_read_only_their_own_file():
    """usage._COALESCE_SOURCES lets a waiting pass skip on the stamp of the file at
    `path` alone, which is only sound while those sources' extractors read nothing else:
    no sibling, no directory listing, no database. Claude's does (its subagents/ tree) —
    the positive control that the instrument sees such reads."""
    import sources.base  # noqa: F401 — imported up front: an import stats files of its own
    import sources.codex  # noqa: F401
    import sources.opencode  # noqa: F401
    import zstandard  # noqa: F401
    cx = [_cx_ctx("gpt-5.5"), _cx_total(1000, 800, 50, 10)]
    shutdown = {"type": "session.shutdown", "timestamp": "2026-11-29T10:00:00.000Z",
                "data": {"modelMetrics": _CP_METRICS}}
    _, mirror, root, _ = _oc_mixed_source(Path(tempfile.mkdtemp()))
    cases = {"codex": (_cx_write(cx), "C"), "codex (zstd)": (_cx_write(cx, compress=True), "C"),
             "copilot": (_copilot_file([shutdown]), "c0ffee00-1111-4222-8333-444455556666"),
             "opencode": (mirror, root)}
    for label, (path, sid) in cases.items():
        events, seen = _files_touched(lambda: EXTRACTORS[label.split()[0]](path, sid))
        assert events, (label, events)                       # it really read the file
        assert seen == {os.path.abspath(path)}, (label, seen)
    assert {lbl.split()[0] for lbl in cases} == set(usage._COALESCE_SOURCES)
    main = _claude_fixture()
    events, seen = _files_touched(lambda: extract_claude(main, "S"))
    assert len(seen) > 1 and os.path.abspath(main) in seen, seen     # the control
    assert "claude" not in usage._COALESCE_SOURCES
    print("  ok  coalescing sources: codex, copilot and opencode extractors read only `path`")


# --- Task 8: per-source billing ---
def _cfg(text: str | None) -> dict:
    """The config sbconfig would load from a config.toml holding `text` (None: no
    config.toml at all), layered over the committed config.toml.example."""
    path = Path(tempfile.mkdtemp()) / "config.toml"
    if text is not None:
        path.write_text(text)
    return sbconfig.load_config(path, _REPO / "config.toml.example")


def _set_billing(cfg) -> tuple:
    """Make sbconfig's billing that of `cfg` (a load_config() result): the merged
    [billing] table and the two raw layers billing_for() judges plans and fees on.
    Returns what was there, for _restore_billing."""
    saved = (sbconfig.CONFIG.get("billing"), sbconfig._DEFAULT_CONFIG, sbconfig._USER_CONFIG)
    sbconfig.CONFIG["billing"] = cfg.get("billing", {})
    sbconfig._DEFAULT_CONFIG, sbconfig._USER_CONFIG = cfg.defaults, cfg.user
    return saved


def _restore_billing(saved: tuple) -> None:
    sbconfig.CONFIG["billing"], sbconfig._DEFAULT_CONFIG, sbconfig._USER_CONFIG = saved


# Billing in every test of this suite follows the committed defaults, never the
# config.toml of the machine running it (record_session with billing=None reads it).
_set_billing(_cfg(None))


def _with_billing(text: str | None, fn):
    """Run fn() with sbconfig's [billing] as config.toml `text` layered over the example."""
    saved = _set_billing(_cfg(text))
    try:
        return fn()
    finally:
        _restore_billing(saved)


_OLD_FLAT = '[billing]\nmode = "subscription"\nplan = "Claude Max 5x"\nmonthly_usd = 100\n'
_OC_SOURCE = {"mode": "api", "cost_provider": "source"}


def _billing_of(cfg, source, *keys):
    b = sbconfig.billing_for(source, cfg)
    return {k: b[k] for k in keys} if keys else b


def test_billing_for_layers_source_over_default():
    cfg = _cfg(None)
    assert sbconfig.BILLING_MODES == ("subscription", "api", "free")
    assert sbconfig.billing_for("claude", cfg) == {
        "mode": "subscription", "plan": "Claude Max 5x", "monthly_usd": 100,
        "cost_provider": "computed"}
    oc = sbconfig.billing_for("opencode", cfg)
    assert oc["mode"] == "api" and oc["cost_provider"] == "source", oc
    assert set(oc) == {"mode", "plan", "monthly_usd", "cost_provider"}, oc
    # With no argument it reads sbconfig.CONFIG — the committed defaults in this suite.
    assert sbconfig.billing_for("opencode")["cost_provider"] == "source"
    assert sbconfig.billing_for("codex") == sbconfig.billing_for("claude", cfg)
    print("  ok  billing_for: [billing.<source>] layered over the flat [billing] default")


def test_legacy_flat_billing_config_still_works():
    """The three config.toml shapes a machine can have from before per-source billing.
    In each, OpenCode stays api/source (its recorded cost is the billed figure) because
    the example's [billing.opencode] survives the layering, and every other source takes
    the user's flat mode."""
    for label, text in (("no [billing] table", '[enrichment]\nprovider = "auto"\n'),
                        ("old flat table", _OLD_FLAT),
                        ("portability's pre-plan config", '[billing]\nmode = "subscription"\n'
                         'plan = "ChatGPT Business"\nmonthly_usd = 30\n')):
        cfg = _cfg(text)
        assert _billing_of(cfg, "opencode", *_OC_SOURCE) == _OC_SOURCE, (label, cfg["billing"])
        # Exactly as before the fee rules: plan and fee as that config states them.
        plan, fee = (("ChatGPT Business", 30) if "ChatGPT" in text else ("Claude Max 5x", 100))
        for src in ("claude", "codex", "copilot"):
            b = sbconfig.billing_for(src, cfg)
            assert b == {"mode": "subscription", "plan": plan, "monthly_usd": fee,
                         "cost_provider": "computed"}, (label, src, b)
            assert _with_billing(text, lambda: sbconfig.billing_for(src)) == b, (label, src)
    assert sbconfig.billing_for("codex", _cfg(_OLD_FLAT)) == {
        "mode": "subscription", "plan": "Claude Max 5x", "monthly_usd": 100,
        "cost_provider": "computed"}
    # How the loader merges: the user's flat keys replace the example's flat keys, and the
    # example's [billing.opencode] sub-table survives a [billing] table that does not name it.
    merged = _cfg(_OLD_FLAT.replace('"subscription"', '"api"'))["billing"]
    assert merged["mode"] == "api" and merged["opencode"]["cost_provider"] == "source", merged
    # The old flat table with mode = "api": the user's mode is the default for every source
    # without its own table; OpenCode keeps its own.
    cfg = _cfg(_OLD_FLAT.replace('"subscription"', '"api"'))
    for src in ("claude", "codex", "copilot"):
        b = sbconfig.billing_for(src, cfg)
        assert (b["mode"], b["cost_provider"], b["plan"]) == ("api", "computed", "Claude Max 5x"), (src, b)
    assert _billing_of(cfg, "opencode", *_OC_SOURCE) == _OC_SOURCE
    # A user's own [billing.opencode] overrides only the keys it names.
    cfg = _cfg(_OLD_FLAT + '[billing.opencode]\nplan = "Portkey"\n')
    assert _billing_of(cfg, "opencode", "mode", "plan", "cost_provider") == {
        "mode": "api", "plan": "Portkey", "cost_provider": "source"}
    cfg = _cfg(_OLD_FLAT + '[billing.opencode]\nmode = "free"\n')
    assert sbconfig.billing_for("opencode", cfg)["mode"] == "free"
    cfg = _cfg(_OLD_FLAT + '[billing.opencode]\ncost_provider = "computed"\n')
    assert _billing_of(cfg, "opencode", "mode", "cost_provider") == {
        "mode": "api", "cost_provider": "computed"}
    # The work-laptop shape from docs/SETUP.md.
    cfg = _cfg(_OLD_FLAT + '[billing.opencode]\nmode = "api"\nplan = "Portkey"\n'
               'cost_provider = "source"\n\n[billing.codex]\nmode = "subscription"\n'
               'plan = "ChatGPT Business"\nmonthly_usd = 30\n')
    assert sbconfig.billing_for("codex", cfg) == {
        "mode": "subscription", "plan": "ChatGPT Business", "monthly_usd": 30,
        "cost_provider": "computed"}
    assert sbconfig.billing_for("claude", cfg)["plan"] == "Claude Max 5x"
    print("  ok  billing_for: no table / old flat table / flat api — OpenCode stays api+source")


def test_unknown_billing_mode_is_loud():
    cfg = _cfg(_OLD_FLAT + '[billing.codex]\nmode = "prepaid"\n')
    try:
        sbconfig.billing_for("codex", cfg)
        raise AssertionError("no ValueError for mode = 'prepaid'")
    except ValueError as e:
        assert "codex" in str(e) and "subscription | api | free" in str(e), str(e)
    assert sbconfig.billing_for("claude", cfg)["mode"] == "subscription"    # others unaffected
    cfg = _cfg(_OLD_FLAT + '[billing.codex]\nmode = "api"\ncost_provider = "gateway"\n')
    try:
        sbconfig.billing_for("codex", cfg)
        raise AssertionError("no ValueError for cost_provider = 'gateway'")
    except ValueError as e:
        assert "codex" in str(e) and "computed | source" in str(e), str(e)
    # A bad flat mode names the source asked about, too.
    try:
        sbconfig.billing_for("copilot", _cfg('[billing]\nmode = "metered"\n'))
        raise AssertionError("no ValueError for a bad flat mode")
    except ValueError as e:
        assert "copilot" in str(e) and "subscription | api | free" in str(e), str(e)
    # sbconfig itself imports cleanly with a bad billing table: validation is per call.
    home = Path(tempfile.mkdtemp())
    (home / "config.toml").write_text('[billing.codex]\nmode = "prepaid"\n')
    env = {**os.environ, "SB_CONFIG": str(home / "config.toml")}
    p = subprocess.run([sys.executable, "-c", "import sbconfig; print(sbconfig.billing_is_assumed"
                        "('codex'), sbconfig.billing_shown('codex')['mode'])"],
                       cwd=_REPO, env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and p.stdout.split() == ["True", "None"], p.stdout + p.stderr
    print("  ok  billing_for: unknown mode / cost provider -> ValueError naming source and values")


def test_billing_shown_reports_a_bad_table_without_raising():
    b = _with_billing(_OLD_FLAT + '[billing.codex]\nmode = "prepaid"\n',
                      lambda: sbconfig.billing_shown("codex"))
    assert b["mode"] is None and "prepaid" in b["error"], b
    print("  ok  billing_shown: a bad table is mode None plus its error, never an exception")


def test_billing_for_normalises_values():
    cfg = _cfg(_OLD_FLAT + '[billing.codex]\nmode = " API "\ncost_provider = "Source"\n'
               'monthly_usd = "30"\n')
    assert _billing_of(cfg, "codex", "mode", "cost_provider", "monthly_usd") == {
        "mode": "api", "cost_provider": "source", "monthly_usd": 30.0}
    for raw, want in (('"19.99"', 19.99), ('"abc"', None), ('"nan"', None), ("true", None),
                      ("25", 25)):
        cfg = _cfg(_OLD_FLAT + f'[billing.codex]\nmonthly_usd = {raw}\n')
        assert sbconfig.billing_for("codex", cfg)["monthly_usd"] == want, (raw, want)
    assert sbconfig.billing_for("codex", {"billing": {"mode": "api"}})["monthly_usd"] is None
    # OpenCode is billed per use (its own table sets mode "api"): no plan, no flat fee.
    oc = sbconfig.billing_for("opencode", _cfg(_OLD_FLAT))
    assert (oc["mode"], oc["cost_provider"], oc["plan"], oc["monthly_usd"]) == (
        "api", "source", "", None), oc
    assert sbconfig.billing_for("claude", _cfg(_OLD_FLAT))["monthly_usd"] == 100
    print("  ok  billing_for: mode / cost_provider ignore case and spaces; monthly_usd is a number")


def test_malformed_billing_tables_are_loud():
    """A value where a table belongs is never read as an empty table (which would drop
    OpenCode to subscription silently): billing_for raises, the display helpers do not,
    and the cost pass reports it in one stderr line and exits 0."""
    for text, ok, bad in (('billing = "subscription"\n', (), ("claude", "opencode")),
                          ('[billing]\nopencode = "free"\n', ("claude",), ("opencode",))):
        cfg = _cfg(text)
        for src in ok:
            sbconfig.billing_for(src, cfg)
        for src in bad:
            try:
                sbconfig.billing_for(src, cfg)
                raise AssertionError(f"no ValueError for {src} under {text!r}")
            except ValueError as e:
                assert "[billing" in str(e) and "table" in str(e), str(e)
        assert _with_billing(text, lambda: sbconfig.billing_shown("opencode"))["mode"] is None
    # `billing = "subscription"`: the real script, in its own process — one line, exit 0.
    home = Path(tempfile.mkdtemp())
    proj = home / ".claude" / "projects" / "-x"
    sid = "0a1b2c3d-1111-4222-8333-444455556677"
    _write_jsonl(proj / f"{sid}.jsonl", [
        {"type": "user", "cwd": "/x", "timestamp": "2026-11-29T10:00:00Z",
         "promptSource": "typed", "message": {"role": "user", "content": "hello"}},
        _asst("msg_A", _USAGE_A)])
    env = _cost_pass_env(home, 'billing = "subscription"\n\n[sources.claude]\nenabled = true\n')
    db = home / ".session-browser" / "registry.db"
    db.parent.mkdir(parents=True)
    c = indexer.connect(db)
    c.execute("INSERT INTO sessions (session_id, cli_source) VALUES (?, 'claude')", (sid,))
    c.commit()
    c.close()
    p = subprocess.run([sys.executable, str(_REPO / "scripts" / "compute-costs.py")],
                       env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "Traceback" not in p.stderr, p.stdout + p.stderr
    lines = [ln for ln in p.stderr.splitlines() if "[billing" in ln]
    assert len(lines) == 1 and "table" in lines[0], p.stderr
    assert sqlite3.connect(db).execute("SELECT cost_basis FROM sessions").fetchone() == (None,)
    # `[billing] opencode = "free"`: OpenCode alone is skipped, with one line.
    db2 = _committed_db("s1")
    c = indexer.connect(db2)
    c.execute("INSERT INTO sessions (session_id, cli_source) VALUES ('ses_x', 'opencode')")
    c.commit()
    c.close()
    out, err = _with_billing('[billing]\nopencode = "free"\n', lambda: _run_cost_pass(
        db2, {"claude": _NamedLoopAdapter("claude", [Path("/t/s1.jsonl")]),
              "opencode": _NamedLoopAdapter("opencode", [Path("/t/ses_x.jsonl")])},
        {"claude": _one_event, "opencode": _one_event}))
    assert len(err.splitlines()) == 1 and "[billing.opencode]" in err, err
    assert "Sessions recorded: 1" in out, out
    print("  ok  billing_for: a value where a table belongs is loud; the cost pass says so once")


def test_record_session_uses_configured_billing():
    """billing=None takes sbconfig.billing_for(adapter.name) — on the nightly path and
    on the hooks' and watcher's record_session_safely alike."""
    conn = _db_with_session()
    r = _with_billing(_OLD_FLAT + '[billing.claude]\nmode = "api"\n', lambda: _with_extractors(
        {"claude": _one_event}, lambda: usage.record_session(Path("/t/s1.jsonl"),
                                                             _FakeAdapter("claude"), conn)))
    assert (r["cost_usd"], r["cost_billed_usd"], r["cost_basis"]) == (20.0, 20.0, "list-price"), r
    db = _committed_db("s1")
    got = _with_billing(_OLD_FLAT + '[billing.claude]\nmode = "api"\n', lambda: _safely(
        db, Path("/t/s1.jsonl"), _FakeAdapter("claude", "s1"), {"claude": _one_event}))
    assert got == ("priced", ""), got
    c = sqlite3.connect(db)
    assert c.execute("SELECT cost_billed_usd, cost_basis FROM sessions").fetchone() == (20.0, "list-price")
    c.close()
    got = _with_billing(_OLD_FLAT + '[billing.claude]\nmode = "free"\n', lambda: _safely(
        db, Path("/t/s1.jsonl"), _FakeAdapter("claude", "s1"), {"claude": _one_event}, force=True))
    assert got == ("priced", ""), got
    c = sqlite3.connect(db)
    assert c.execute("SELECT cost_billed_usd, cost_basis FROM sessions").fetchone() == (0.0, "free")
    c.close()
    # A bad billing table on the hook path: one [usage] line naming the source, no raise,
    # and the row keeps what it had.
    r, err = _with_billing(_OLD_FLAT + '[billing.claude]\nmode = "prepaid"\n', lambda: _safely(
        db, Path("/t/s1.jsonl"), _FakeAdapter("claude", "s1"), {"claude": _one_event}, force=True))
    assert r == "error" and len(err.splitlines()) == 1 and err.startswith("[usage] "), (r, err)
    assert "claude" in err and "subscription | api | free" in err, err
    c = sqlite3.connect(db)
    assert c.execute("SELECT cost_billed_usd, cost_basis FROM sessions").fetchone() == (0.0, "free")
    c.close()
    print("  ok  record_session / record_session_safely: billing=None follows the config")


class _NamedLoopAdapter(_LoopAdapter):
    def __init__(self, name, paths=()):
        super().__init__(paths)
        self.name = name


def test_compute_costs_skips_a_source_with_bad_billing():
    """[billing.codex] mode = "prepaid": one stderr line naming codex and the allowed
    modes, codex left as it was (its transcript-less rows too), every other source
    costed, and main() returns normally (exit 0)."""
    db = _committed_db("s1")
    c = indexer.connect(db)
    c.executemany("INSERT INTO sessions (session_id, cli_source) VALUES (?, 'codex')",
                  [("x1",), ("x2",), ("gone",)])
    usage.replace_session_events(c, "gone", [_stored("g1", "claude-opus-5-5", "gone", output_tokens=M)])
    usage.rollup_session(c, "gone", _SUBSCRIPTION)
    c.commit()
    c.close()

    def codex_event(path, sid):
        return [UsageEvent(event_id=f"{sid}-e1", session_id=sid, cli_source="codex",
                           ts="2026-11-29T10:00:00Z", model="claude-opus-5-5", output_tokens=M)]
    registry = {"claude": _NamedLoopAdapter("claude", [Path("/t/s1.jsonl")]),
                "codex": _NamedLoopAdapter("codex", [Path("/t/x1.jsonl"), Path("/t/x2.jsonl")])}
    out, err = _with_billing(_OLD_FLAT + '[billing.codex]\nmode = "prepaid"\n', lambda: _run_cost_pass(
        db, registry, {"claude": _one_event, "codex": codex_event}))
    assert len(err.splitlines()) == 1, err
    assert "codex" in err and "subscription | api | free" in err and "Traceback" not in err, err
    assert "Sessions recorded: 1" in out, out
    c = sqlite3.connect(db)
    got = {r[0]: r[1:] for r in c.execute("SELECT session_id, cost_usd, cost_basis FROM sessions")}
    assert got == {"s1": (20.0, "subscription"), "x1": (None, None), "x2": (None, None),
                   "gone": (20.0, "subscription")}, got
    c.close()
    # The vault pass resolves billing once per source too: one line, no row touched.
    c = indexer.connect(db)
    c.execute("UPDATE sessions SET cost_usd = 1.5, cost_basis = 'legacy' WHERE cli_source = 'codex'")
    c.commit()
    err = io.StringIO()
    with redirect_stderr(err):
        n = _with_billing(_OLD_FLAT + '[billing.codex]\nmode = "prepaid"\n',
                          lambda: cc.recost_legacy_from_vault(c, {"codex": _NamedLoopAdapter("codex")}))
    assert n == 0 and len(err.getvalue().splitlines()) == 1 and "codex" in err.getvalue(), err.getvalue()
    c.close()
    print("  ok  compute-costs: a bad [billing.<source>] skips that source with one line, exit 0")


def _transcriptless_db() -> str:
    """A registry with stored events and no transcript for: an OpenCode session billed
    from its recorded cost ("oc"), a complete Claude session ("c1"), an incomplete one
    ("c2"); and a legacy Claude row with no events at all ("old")."""
    db = _committed_db("c1", "c2", "old", "live")
    c = indexer.connect(db)
    c.execute("INSERT INTO sessions (session_id, cli_source) VALUES ('oc', 'opencode')")
    usage.replace_session_events(c, "oc", [
        UsageEvent(event_id=f"oc-{k}", session_id="oc", cli_source="opencode",
                   ts="2026-11-29T10:00:00Z", model="portkey/glm-5.1", output_tokens=100,
                   source_usd=usd, price_version="2026-01-01")
        for k, usd in enumerate((0.0185, 0.0215))])
    usage.rollup_session(c, "oc", sbconfig.billing_for("opencode"))
    for sid in ("c1", "c2"):
        ev = _stored(f"{sid}-e", "claude-opus-5-5", sid, output_tokens=M)
        ev.price_version = "2026-01-01"
        usage.replace_session_events(c, sid, [ev])
        usage.rollup_session(c, sid, _SUBSCRIPTION, missing_events=sid == "c2")
    c.execute("UPDATE sessions SET cost_usd = 3.0, cost_basis = 'legacy', price_version = 'v1' "
              "WHERE session_id = 'old'")
    # "nv": events stored with no price_version; "lg": a legacy row whose events price
    # nothing, so its roll-up would keep the legacy figure.
    c.executemany("INSERT INTO sessions (session_id, cli_source) VALUES (?, 'claude')",
                  [("nv",), ("lg",)])
    ev = _stored("nv-e", "claude-opus-5-5", "nv", output_tokens=M)
    ev.price_version = ""
    usage.replace_session_events(c, "nv", [ev])
    usage.rollup_session(c, "nv", _SUBSCRIPTION)
    c.execute("UPDATE sessions SET price_version = 'p-nv' WHERE session_id = 'nv'")
    usage.replace_session_events(c, "lg", [_stored("lg-e", "gpt-9-max", "lg", output_tokens=7)])
    c.execute("UPDATE sessions SET cost_usd = 2.5, cost_basis = 'legacy', price_version = 'v0', "
              "cost_computed_at = '2026-01-01T00:00:00.000Z' WHERE session_id = 'lg'")
    c.commit()
    c.close()
    return db


def _rows(db: str) -> dict:
    c = sqlite3.connect(db)
    try:
        return {r[0]: r[1:] for r in c.execute(
            "SELECT session_id, cost_usd, cost_billed_usd, cost_basis, cost_complete, "
            "price_version FROM sessions ORDER BY session_id")}
    finally:
        c.close()


def _run_one_source(db_path: str, registry: dict, extractors: dict, source: str):
    """_run_cost_pass() with `--source <source>` on the command line."""
    real = cc.argparse.ArgumentParser.parse_args

    def parse_args(self, args=None, namespace=None):
        return real(self, ["--source", source], namespace)
    cc.argparse.ArgumentParser.parse_args = parse_args
    try:
        return _run_cost_pass(db_path, registry, extractors)
    finally:
        cc.argparse.ArgumentParser.parse_args = real


def test_compute_costs_relabels_sessions_without_a_transcript():
    db = _transcriptless_db()
    registry = {"claude": _NamedLoopAdapter("claude", [Path("/t/live.jsonl")])}
    before = _rows(db)
    assert before["oc"][:4] == (None, 0.04, "source", 0), before   # glm: no list price
    assert before["c1"][1:4] == (None, "subscription", 1) and before["c2"][3] == 0, before

    def run(text):
        return _with_billing(text, lambda: _run_cost_pass(db, registry, {"claude": _one_event}))
    out, err = run(_OLD_FLAT)
    assert err == "", err
    same = _rows(db)
    assert {k: v for k, v in same.items() if k != "live"} == {
        k: v for k, v in before.items() if k != "live"}, same
    out, err = run(_OLD_FLAT + '[billing.claude]\nmode = "api"\n')
    assert err == "", err
    flipped = _rows(db)
    assert flipped["c1"] == (20.0, 20.0, "list-price", 1, "2026-01-01"), flipped
    assert flipped["c2"] == (20.0, 20.0, "list-price", 0, "2026-01-01"), flipped   # stays incomplete
    assert flipped["oc"] == before["oc"] and flipped["old"] == before["old"], flipped
    assert flipped["nv"][2:] == ("list-price", 1, "p-nv"), flipped   # no event version: kept
    lg = sqlite3.connect(db).execute(
        "SELECT cost_usd, cost_basis, price_version, cost_computed_at FROM sessions "
        "WHERE session_id = 'lg'").fetchone()
    assert lg == (2.5, "legacy", "v0", "2026-01-01T00:00:00.000Z"), lg   # not rewritten
    assert flipped["live"][1:3] == (20.0, "list-price"), flipped     # the main loop's own row
    out, err = run(_OLD_FLAT)
    back = _rows(db)
    assert back["c1"] == (20.0, None, "subscription", 1, "2026-01-01"), back
    assert back["c2"] == (20.0, None, "subscription", 0, "2026-01-01"), back
    assert back["oc"] == before["oc"] and back["old"] == (3.0, None, "legacy", None, "v1"), back
    # --source limits the relabel pass to that source.
    _with_billing(_OLD_FLAT + '[billing.claude]\nmode = "api"\n', lambda: _run_one_source(
        db, registry, {"claude": _one_event}, "opencode"))
    assert _rows(db)["c1"][2] == "subscription", _rows(db)
    print("  ok  compute-costs: transcript-less sessions follow the billing config from stored events")


def test_keep_legacy_yields_to_a_recorded_source_cost():
    """Under api/source a legacy row whose events carry a recorded cost but no list price
    takes that recorded cost and basis 'source'; with no recorded cost either, or under a
    billing that does not bill from the source, it keeps its legacy figure."""
    def legacy_row(sid, source_usd):
        conn = _db_with_session(sid, "opencode")
        conn.execute("UPDATE sessions SET cost_usd = 0.5, cost_basis = 'legacy', "
                     "price_version = 'v1' WHERE session_id = ?", (sid,))
        usage.replace_session_events(conn, sid, [UsageEvent(
            event_id=f"{sid}-1", session_id=sid, cli_source="opencode",
            ts="2026-11-29T10:00:00Z", model="portkey/glm-5.1", output_tokens=100,
            source_usd=source_usd)])
        return conn
    oc = {"mode": "api", "cost_provider": "source"}
    conn = legacy_row("a", 0.0185)
    r = usage.rollup_session(conn, "a", oc)
    assert (r["cost_billed_usd"], r["cost_basis"]) == (0.0185, "source"), r
    assert _session_row(conn, "a", "cost_usd", "cost_billed_usd", "cost_basis") == (None, 0.0185, "source")
    conn = legacy_row("b", None)
    r = usage.rollup_session(conn, "b", oc)
    assert _session_row(conn, "b", "cost_usd", "cost_billed_usd", "cost_basis", "price_version") == (
        0.5, None, "legacy", "v1"), r
    conn = legacy_row("c", 0.0185)
    usage.rollup_session(conn, "c", _SUBSCRIPTION)
    assert _session_row(conn, "c", "cost_usd", "cost_basis") == (0.5, "legacy")
    # A PARTIAL recorded sum never replaces the legacy figure: an event with tokens and
    # no recorded cost, or events that could not be stored.
    conn = legacy_row("d", 0.0185)
    usage.replace_session_events(conn, "d", [UsageEvent(
        event_id="d-2", session_id="d", cli_source="opencode", ts="2026-11-29T10:00:00Z",
        model="portkey/glm-5.1", output_tokens=50, source_usd=None)])
    usage.rollup_session(conn, "d", oc)
    assert _session_row(conn, "d", "cost_usd", "cost_billed_usd", "cost_basis") == (
        0.5, None, "legacy")
    conn = legacy_row("e", 0.0185)
    usage.rollup_session(conn, "e", oc, missing_events=1)
    assert _session_row(conn, "e", "cost_usd", "cost_basis") == (0.5, "legacy")
    # Every event recorded, nothing missing: the whole recorded sum is taken.
    conn = legacy_row("f", 0.0185)
    usage.replace_session_events(conn, "f", [UsageEvent(
        event_id="f-2", session_id="f", cli_source="opencode", ts="2026-11-29T10:00:00Z",
        model="portkey/glm-5.1", output_tokens=50, source_usd=0.0015)])
    usage.rollup_session(conn, "f", oc)
    assert _session_row(conn, "f", "cost_usd", "cost_billed_usd", "cost_basis") == (
        None, 0.02, "source")
    print("  ok  roll-up: only a whole recorded source cost replaces a legacy figure")


# --- Task 9: usage API on events ---
_OC_API = {"mode": "api", "plan": "", "monthly_usd": 0, "cost_provider": "source"}
_API_COMPUTED = {"mode": "api", "plan": "", "monthly_usd": None, "cost_provider": "computed"}
_FREE = {"mode": "free", "plan": "", "monthly_usd": None, "cost_provider": "computed"}


def _oc_event(eid, sid, source_usd, model="portkey/glm-5.1", **kw):
    """An OpenCode per-message event, priced as record_session prices it (a Portkey GLM
    model has no list price, so list_usd stays None)."""
    kw.setdefault("ts", "2026-11-29T10:00:00Z")
    kw.setdefault("output_tokens", 100)
    ev = UsageEvent(event_id=eid, session_id=sid, cli_source="opencode", model=model,
                    source_usd=source_usd, **kw)
    ev.list_usd = costs.price_event(ev)
    ev.price_version = costs.load_pricing()["version"]
    return ev


def _flags(conn, sid):
    return _session_row(conn, sid, "cost_complete", "billed_complete")


def test_billed_complete_splits_from_list_completeness_for_opencode():
    """An OpenCode gateway session on a model with no list price and a recorded cost on
    every message: the list value is incomplete, the billed figure is exact."""
    conn = _db_with_session("oc", "opencode")
    usage.replace_session_events(conn, "oc", [_oc_event("m1", "oc", 0.0185),
                                              _oc_event("m2", "oc", 0.0215)])
    r = usage.rollup_session(conn, "oc", _OC_API)
    assert (r["cost_usd"], r["cost_billed_usd"], r["cost_basis"]) == (None, 0.04, "source"), r
    assert (r["cost_complete"], r["billed_complete"]) == (0, 1), r
    assert _flags(conn, "oc") == (0, 1)
    # One message without a recorded cost: the billed sum is partial.
    usage.replace_session_events(conn, "oc", [_oc_event("m3", "oc", None)])
    r = usage.rollup_session(conn, "oc", _OC_API)
    assert (r["cost_complete"], r["billed_complete"]) == (0, 0), r
    assert _flags(conn, "oc") == (0, 0)
    # A list-priced model with one unrecorded message: the LIST value is now complete
    # (cost_complete no longer depends on source_usd), the billed one is not.
    conn = _db_with_session("oc2", "opencode")
    usage.replace_session_events(conn, "oc2", [
        _oc_event("g1", "oc2", 0.01, model="claude-opus-5-5"),
        _oc_event("g2", "oc2", None, model="claude-opus-5-5")])
    r = usage.rollup_session(conn, "oc2", _OC_API)
    assert r["cost_usd"] is not None and (r["cost_complete"], r["billed_complete"]) == (1, 0), r
    # Events that could not be stored leave both incomplete.
    conn = _db_with_session("oc3", "opencode")
    usage.replace_session_events(conn, "oc3", [_oc_event("h1", "oc3", 0.5)])
    r = usage.rollup_session(conn, "oc3", _OC_API, missing_events=1)
    assert (r["cost_complete"], r["billed_complete"]) == (0, 0), r
    print("  ok  billed_complete: OpenCode no-list-price + recorded cost -> list 0, billed 1")


def test_billed_complete_by_basis():
    conn = _db_with_session("sub")
    usage.replace_session_events(conn, "sub", [_stored("a1", "claude-opus-5-5", "sub",
                                                       output_tokens=M)])
    r = usage.rollup_session(conn, "sub", _SUBSCRIPTION)
    assert (r["cost_basis"], r["cost_complete"], r["billed_complete"]) == ("subscription", 1, None), r
    assert _flags(conn, "sub") == (1, None)
    # api / computed: the billed figure IS the list figure, so the flags are equal.
    for missing, want in ((0, 1), (1, 0)):
        r = usage.rollup_session(conn, "sub", _API_COMPUTED, missing_events=missing)
        assert (r["cost_basis"], r["cost_complete"], r["billed_complete"]) == (
            "list-price", want, want), (missing, r)
        assert _flags(conn, "sub") == (want, want)
    usage.replace_session_events(conn, "sub", [_stored("a2", "gpt-9-max", "sub", output_tokens=5)])
    r = usage.rollup_session(conn, "sub", _API_COMPUTED)
    assert (r["cost_complete"], r["billed_complete"]) == (0, 0), r       # unpriced model
    # free: nothing is paid, so the billed 0.0 is exact whatever the list value.
    r = usage.rollup_session(conn, "sub", _FREE)
    assert (r["cost_basis"], r["cost_billed_usd"], r["cost_complete"], r["billed_complete"]) == (
        "free", 0.0, 0, 1), r
    # The keep-legacy branch keeps both flags as they are.
    conn = _db_with_session("lg")
    conn.execute("UPDATE sessions SET cost_usd = 2.5, cost_basis = 'legacy', cost_complete = 0, "
                 "billed_complete = 0 WHERE session_id = 'lg'")
    usage.replace_session_events(conn, "lg", [_stored("l1", "gpt-9-max", "lg", output_tokens=7)])
    r = usage.rollup_session(conn, "lg", _API_COMPUTED)
    assert (r["cost_usd"], r["cost_basis"], r["cost_complete"], r["billed_complete"]) == (
        2.5, "legacy", 0, 0), r
    assert _flags(conn, "lg") == (0, 0)
    # A verified-empty OpenCode session: zero is exact on both counts.
    conn = _db_with_session("e", "opencode")
    r = usage.rollup_session(conn, "e", _OC_API, empty_is_zero=True)
    assert (r["cost_complete"], r["billed_complete"]) == (1, 1), r
    print("  ok  billed_complete: subscription NULL, api/computed = cost_complete, free 1, "
          "legacy kept")


# The `sessions` table as schema v3 left it: v2's columns then v3's cost columns. Frozen,
# like _V2_SESSIONS_DDL: it is the shape of a registry that has not pulled v4 yet.
_V3_SESSIONS_DDL = _V2_SESSIONS_DDL.replace(
    "archived_reason TEXT, archived_at TIMESTAMP\n",
    "archived_reason TEXT, archived_at TIMESTAMP,\n"
    "    cache_write_1h_tokens INTEGER, cost_billed_usd REAL, cost_basis TEXT,\n"
    "    cost_complete INTEGER, price_version TEXT, premium_requests REAL,\n"
    "    cost_computed_at TIMESTAMP\n")


def _v3_db(rows: list[tuple], events: list[tuple]) -> sqlite3.Connection:
    """A v3 registry (user_version 3, no billed_complete) in a private temp directory,
    holding `rows` (session_id, cli_source, cost_usd, cost_billed_usd, cost_basis,
    cost_complete) and `events` (event_id, session_id, output_tokens, source_usd).
    A plain sqlite3 connection, so migrate() is called by the test itself."""
    db = Path(tempfile.mkdtemp()) / "registry.db"
    conn = sqlite3.connect(str(db))
    conn.executescript(_V3_SESSIONS_DDL)
    mig = _load_script("migrate-db")
    conn.executescript(mig.BASE_DDL)            # usage_events exactly as v3 created it
    assert "billed_complete" not in {r[1] for r in conn.execute("PRAGMA table_info(sessions)")}
    conn.executemany("INSERT INTO sessions (session_id, cli_source, cost_usd, cost_billed_usd, "
                     "cost_basis, cost_complete) VALUES (?, ?, ?, ?, ?, ?)", rows)
    conn.executemany("INSERT INTO usage_events (event_id, session_id, cli_source, ts, model, "
                     "output_tokens, source_usd) VALUES (?, ?, 'opencode', "
                     "'2026-11-29T10:00:00Z', 'portkey/glm-5.1', ?, ?)", events)
    conn.execute("PRAGMA user_version = 3")
    conn.commit()
    return conn


def test_migration_backfills_billed_complete_on_a_v3_registry():
    rows = [("lg", "claude", 6.0, None, "legacy", 0),
            ("fr", "claude", 1.0, 0.0, "free", 0),
            ("lp1", "claude", 2.0, 2.0, "list-price", 1),
            ("lp0", "claude", 2.0, 2.0, "list-price", 0),
            ("src_whole", "opencode", None, 0.04, "source", 0),
            ("src_part", "opencode", None, 0.02, "source", 0),
            ("src_zero_tok", "opencode", None, 0.02, "source", 0),
            ("src_pre_v3", "opencode", 0.0185, 0.0185, "source", 1),
            ("sub", "claude", 3.0, None, "subscription", 1),
            ("never", "codex", None, None, None, None)]
    events = [("w1", "src_whole", 100, 0.02), ("w2", "src_whole", 50, 0.02),
              ("p1", "src_part", 100, 0.02), ("p2", "src_part", 100, None),
              ("z1", "src_zero_tok", 100, 0.02), ("z2", "src_zero_tok", 0, None)]
    conn = _v3_db(rows, events)
    migrate(conn)
    first = {r[0]: r[1:] for r in conn.execute(
        "SELECT session_id, billed_complete, cost_complete FROM sessions")}
    assert first == {"lg": (0, 0), "fr": (1, 0), "lp1": (1, 1), "lp0": (0, 0),
                     "src_whole": (1, 0), "src_part": (0, 0), "src_zero_tok": (1, 0),
                     "src_pre_v3": (1, 1), "sub": (None, 1), "never": (None, None)}, first
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 4
    # Idempotent, and only rows still NULL: a value a roll-up wrote is never overwritten.
    conn.execute("UPDATE sessions SET billed_complete = 0 WHERE session_id = 'src_whole'")
    conn.commit()
    migrate(conn)
    again = {r[0]: r[1:] for r in conn.execute(
        "SELECT session_id, billed_complete, cost_complete FROM sessions")}
    assert again == {**first, "src_whole": (0, 0)}, again
    print("  ok  migrate v3 -> v4: billed_complete backfilled per basis, once, cost_complete "
          "untouched")


def _v2_db_private(session_id: str, cost_usd: float, cli_source: str) -> str:
    """_v2_db_with_row(), but in a private temp directory; returns the file's path."""
    db = Path(tempfile.mkdtemp()) / "registry.db"
    conn = sqlite3.connect(str(db))
    conn.executescript(_V2_SESSIONS_DDL)
    conn.execute("INSERT INTO sessions (session_id, cli_source, cost_usd) VALUES (?, ?, ?)",
                 (session_id, cli_source, cost_usd))
    conn.execute("PRAGMA user_version = 2")
    conn.commit()
    conn.close()
    return str(db)


def test_office_laptop_glm_session_is_billed_complete_after_upgrade():
    """A v2 registry with a Portkey GLM session: the self-heal labels its pre-v3 figure
    and backfills billed_complete 1, and after one nightly pass the session's billed
    figure — OpenCode's recorded cost, with no list price anywhere — is still exact and
    flagged complete, while its list value is flagged incomplete."""
    from sources.opencode import OpenCodeSource
    sid = "ses_" + "officeGlmV4".ljust(26, "0")
    db = _v2_db_private(sid, 0.0185, "opencode")
    conn = indexer.connect(db)                                   # v2 -> v4
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 4
    assert _session_row(conn, sid, "cost_basis", "cost_billed_usd", "billed_complete") == (
        "source", 0.0185, 1)
    tmp = Path(tempfile.mkdtemp())
    path = _mirror(tmp / "mirror" / f"{sid}.jsonl", sid, {"portkey/glm-5.1": {
        "input": 120, "output": 900, "cache_read": 5000, "cache_write": 300, "cost": 0.0185}})
    src = OpenCodeSource(data_dir=tmp / "data", mirror_dir=tmp / "mirror")
    r = _with_billing(_PRE_PLAN_CONFIG, lambda: cc.process(path, src, conn))
    conn.commit()
    assert (r["cost_billed_usd"], r["cost_basis"], r["billed_complete"]) == (0.0185, "source", 1), r
    assert _session_row(conn, sid, "cost_usd", "cost_billed_usd", "cost_complete",
                        "billed_complete") == (None, 0.0185, 0, 1)
    print("  ok  office laptop: after upgrade + one nightly pass a GLM session is billed-complete")


def test_vault_recost_with_subagents_marks_the_billed_figure_incomplete_too():
    """--legacy-from-vault marks a Claude copy that spawned a subagent incomplete; under
    api/computed its billed figure is the list figure, so billed_complete follows."""
    vault = Path(tempfile.mkdtemp())
    task = _asst("msg_T9", {"output_tokens": 5})
    task["message"]["content"] = [{"type": "tool_use", "id": "t1", "name": "Task", "input": {}}]
    _write_jsonl(vault / "raw" / "2026" / "11" / "spawner.jsonl", [task])
    conn = _db_with_session("spawner")
    conn.execute("UPDATE sessions SET cost_usd = 99.5, cost_basis = 'legacy', cost_complete = 0")
    n = _with_billing(_OLD_FLAT + '[billing.claude]\nmode = "api"\n', lambda: _with_archive(
        vault, lambda: cc.recost_legacy_from_vault(conn, {"claude": _VaultAdapter(None)})))
    assert n == 1, n
    assert _session_row(conn, "spawner", "cost_basis", "cost_complete", "billed_complete") == (
        "list-price", 0, 0)
    print("  ok  --legacy-from-vault: a subagent-spawning copy is billed-incomplete under api")


def _ue(eid, sid, source, ts, model="claude-opus-5-5", list_usd=None, source_usd=None, **kw):
    """A stored usage event with its prices given outright (no pricing table involved)."""
    ev = UsageEvent(event_id=eid, session_id=sid, cli_source=source, ts=ts, model=model, **kw)
    ev.list_usd, ev.source_usd, ev.price_version = list_usd, source_usd, "2026-11-29"
    return ev


def _usage_db(sessions: list[tuple], events: list[UsageEvent], rollup: dict | None = None) -> str:
    """A committed temp registry: `sessions` rows (session_id, cli_source, last_activity,
    folder_name) and their events; each session is rolled up under `rollup[source]`
    (default: the source's billing from sbconfig) so its cost columns are filled."""
    conn = _temp_db()
    conn.executemany("INSERT INTO sessions (session_id, cli_source, last_activity, folder_name) "
                     "VALUES (?, ?, ?, ?)", sessions)
    for sid, source, *_ in sessions:
        evs = [e for e in events if e.session_id == sid]
        if evs:
            usage.replace_session_events(conn, sid, evs)
            usage.rollup_session(conn, sid, (rollup or {}).get(source)
                                 or sbconfig.billing_for(source))
    conn.commit()
    db = conn.execute("PRAGMA database_list").fetchone()[2]
    conn.close()
    return db


def _usage_get(db: str, now: str = "2026-11-15T12:00:00+00:00", billing: str | None = _OLD_FLAT,
               path: str = "/api/stats/timeseries", raw: bool = False):
    """GET `path` from the real Flask app over `db`, with [billing] as config.toml
    `billing` and "now" pinned to `now` (UTC)."""
    spec = _ilu.spec_from_file_location("sb_app_v2", _REPO / "session-ui" / "app.py")
    app = _ilu.module_from_spec(spec)
    spec.loader.exec_module(app)
    app._now = lambda: datetime.fromisoformat(now)
    orig = indexer.connect
    indexer.connect = lambda *a, **k: orig(db)
    try:
        def get():
            r = app.app.test_client().get(path)
            assert r.status_code == 200, (r.status_code, r.get_data(as_text=True)[:500])
            return r.get_data(as_text=True) if raw else r.get_json()
        return _with_billing(billing, get)
    finally:
        indexer.connect = orig


_V2_ROW_KEYS = {"sessions", "work_tokens", "cache_read_tokens", "list_usd", "billed_usd"}


def test_usage_per_day_attributes_by_event_date():
    db = _usage_db([("s1", "claude", "2026-11-03T18:00:00.000Z", "proj")], [
        _ue("e1", "s1", "claude", "2026-11-01T09:00:00Z", list_usd=5.0, output_tokens=10),
        _ue("e2", "s1", "claude", "2026-11-03T09:00:00Z", list_usd=7.0, output_tokens=20),
        _ue("e3", "s1", "claude", "", list_usd=1.0, output_tokens=5)])       # undated
    d = _usage_get(db, billing=_OLD_FLAT.replace('"subscription"', '"api"'))
    v2 = d
    assert v2["per_day"] == [
        {"day": "2026-11-01", "sessions": 1, "work_tokens": 10, "cache_read_tokens": 0,
         "list_usd": 5.0, "billed_usd": 5.0, "unpriced_events": 0, "unbilled_events": 0,
         "partial_sessions": 0, "billed_partial_sessions": 0, "unbilled_reason": None},
        {"day": "2026-11-03", "sessions": 1, "work_tokens": 20, "cache_read_tokens": 0,
         "list_usd": 7.0, "billed_usd": 7.0, "unpriced_events": 0, "unbilled_events": 0,
         "partial_sessions": 0, "billed_partial_sessions": 0, "unbilled_reason": None}], v2["per_day"]
    # The undated event is in every total, never in a day.
    assert v2["by_model"][0]["list_usd"] == 13.0 and v2["by_model"][0]["work_tokens"] == 35, v2
    print("  ok  usage v2: per_day follows each event's date, not the session's last activity")


def test_usage_separates_cache_reads_from_work_tokens():
    db = _usage_db([("s1", "claude", "2026-11-03T18:00:00.000Z", "proj")], [
        _ue("e1", "s1", "claude", "2026-11-03T09:00:00Z", list_usd=1.0, input_tokens=10,
            output_tokens=20, cache_write_5m_tokens=30, cache_read_tokens=1000)])
    v2 = _usage_get(db)
    for rows in (v2["per_day"], v2["by_model"], v2["by_project"], v2["by_source"]):
        assert (rows[0]["work_tokens"], rows[0]["cache_read_tokens"]) == (60, 1000), rows
    # 1-hour cache writes are work too.
    db = _usage_db([("s1", "claude", "2026-11-03T18:00:00.000Z", "proj")], [
        _ue("e1", "s1", "claude", "2026-11-03T09:00:00Z", list_usd=1.0, cache_write_1h_tokens=7,
            cache_read_tokens=3)])
    assert _usage_get(db)["per_day"][0]["work_tokens"] == 7
    print("  ok  usage v2: work_tokens = input + output + cache writes; cache reads apart")


def _month_db() -> str:
    """Claude (subscription) list 50.0 this month and 40.0 last month; OpenCode
    (api/source) one unlisted message with a recorded 2.5 this month."""
    return _usage_db(
        [("c1", "claude", "2026-11-10T18:00:00.000Z", "a"),
         ("o1", "opencode", "2026-11-11T18:00:00.000Z", "b")],
        [_ue("c-oct", "c1", "claude", "2026-10-31T23:59:59Z", list_usd=40.0, output_tokens=1),
         _ue("c-nov", "c1", "claude", "2026-11-01T00:00:00Z", list_usd=50.0, output_tokens=1),
         _ue("o-nov", "o1", "opencode", "2026-11-11T10:00:00Z", model="portkey/glm-5.1",
             source_usd=2.5, output_tokens=1)])


def test_usage_month_figures_by_billing_mode():
    d = _usage_get(_month_db())
    assert _m5(d["month"]) == {"list_usd": 50.0, "billed_usd": 2.5, "subscription_usd": 100,
                          "subscription_usd_complete": True,
                          "subscriptions": [{"plan": "Claude Max 5x", "monthly_usd": 100,
                                             "sources": ["claude"], "assumed": False,
                                             "list_usd": 50.0}]}, d
    src = {r["source"]: r for r in d["by_source"]}
    assert src["claude"]["billed_usd"] is None and src["claude"]["list_usd"] == 90.0, src
    assert src["opencode"]["billed_usd"] == 2.5 and src["opencode"]["list_usd"] is None, src
    assert src["claude"]["billing"] == {"mode": "subscription", "plan": "Claude Max 5x",
                                        "monthly_usd": 100, "cost_provider": "computed",
                                        "assumed": False}, src
    assert d["billing_errors"] == [], d
    # A month with nothing in it: no subscription is counted, and there is no figure.
    assert _m5(_usage_get(_month_db(), now="2027-01-02T00:00:00+00:00")["month"]) == {
        "list_usd": None, "billed_usd": None, "subscription_usd": None,
        "subscription_usd_complete": True, "subscriptions": []}
    # Claude on api/computed: its list figure is the billed one.
    api = _OLD_FLAT + '[billing.claude]\nmode = "api"\n'
    assert _m5(_usage_get(_month_db(), billing=api)["month"]) == {
        "list_usd": 50.0, "billed_usd": 52.5, "subscription_usd": None,
        "subscription_usd_complete": True, "subscriptions": []}
    free = _OLD_FLAT + '[billing.claude]\nmode = "free"\n'
    assert _usage_get(_month_db(), billing=free)["month"]["billed_usd"] == 2.5
    print("  ok  usage v2: month list / billed / subscription follow each source's billing")


def test_usage_month_counts_one_shared_subscription_once():
    """Codex and Copilot with no [billing.<cli>] table resolve to the same flat default
    subscription as Claude: one $100 plan, not three. A CLI with its own table is its
    own subscription."""
    sessions = [(f"{s}1", s, "2026-11-10T18:00:00.000Z", "a") for s in ("claude", "codex", "copilot")]
    events = [_ue(f"{s}-e", f"{s}1", s, "2026-11-05T10:00:00Z", list_usd=1.0, output_tokens=1)
              for s in ("claude", "codex", "copilot")]
    db = _usage_db(sessions, events)
    assert _usage_get(db)["month"]["subscription_usd"] == 100
    own = _OLD_FLAT + '[billing.codex]\nplan = "ChatGPT Business"\nmonthly_usd = 30\n'
    assert _usage_get(db, billing=own)["month"]["subscription_usd"] == 130
    # Only Codex active this month: the default plan it resolves to is still counted once.
    db = _usage_db([("x1", "codex", "2026-11-10T18:00:00.000Z", "a")],
                   [_ue("x-e", "x1", "codex", "2026-11-05T10:00:00Z", list_usd=1.0, output_tokens=1)])
    assert _usage_get(db)["month"]["subscription_usd"] == 100
    print("  ok  usage v2: one flat default subscription is counted once across CLIs")


def test_usage_coverage_lists_unpriced_models_and_incomplete_sessions():
    db = _usage_db(
        [("c1", "claude", "2026-11-10T18:00:00.000Z", "a"),
         ("c2", "claude", "2026-11-10T18:00:00.000Z", "a"),
         ("o1", "opencode", "2026-11-11T18:00:00.000Z", "b"),
         ("o2", "opencode", "2026-11-11T18:00:00.000Z", "b"),
         ("lg", "claude", "2026-01-01T00:00:00.000Z", "a"),
         ("np", "codex", "2026-11-01T00:00:00.000Z", "a")],
        [_ue("c1-e", "c1", "claude", "2026-11-05T10:00:00Z", list_usd=1.0, output_tokens=1),
         _ue("c2-a", "c2", "claude", "2026-11-05T10:00:00Z", model="gpt-9-max", output_tokens=5),
         _ue("c2-b", "c2", "claude", "2026-11-05T11:00:00Z", model="gpt-9-max", output_tokens=5),
         _ue("c2-z", "c2", "claude", "2026-11-05T11:00:00Z", model="gpt-9-max"),   # no tokens
         _ue("o1-a", "o1", "opencode", "2026-11-11T10:00:00Z", model="portkey/glm-5.1",
             source_usd=0.02, output_tokens=3),
         _ue("o1-b", "o1", "opencode", "2026-11-11T10:01:00Z", model="ollama/qwen3",
             source_usd=0.0, output_tokens=3),
         _ue("o2-a", "o2", "opencode", "2026-11-11T10:00:00Z", model="portkey/glm-5.1",
             source_usd=None, output_tokens=3)])
    c = sqlite3.connect(db)
    c.execute("UPDATE sessions SET cost_usd = 9.0, cost_basis = 'legacy', cost_complete = 0, "
              "billed_complete = 0 WHERE session_id = 'lg'")
    c.commit()
    c.close()
    cov = _usage_get(db, now="2026-12-09T08:00:00+00:00")["coverage"]
    assert cov == {"sessions": 6, "priced": 4, "incomplete": 4, "legacy": 1,
                   # the legacy row has no events: outside every figure, not counted yet
                   "legacy_uncounted": 1, "uncounted": 1,
                   # o2's partial recorded cost; the legacy row has no billed figure to be
                   # partial (fix round 1, finding 8)
                   "billed_incomplete": 1,
                   # most events first, then by name
                   "unpriced_models": [{"model": "gpt-9-max", "events": 2},
                                       {"model": "portkey/glm-5.1", "events": 2},
                                       {"model": "ollama/qwen3", "events": 1}],
                   "zero_source_cost": [{"source": "opencode", "model": "ollama/qwen3", "events": 1}],
                   "price_version": costs.load_pricing()["version"],
                   "pricing_age_days": (date(2026, 12, 9) - date.fromisoformat(
                       costs.load_pricing()["version"])).days}, cov
    by_model = {r["model"]: r for r in _usage_get(db)["by_model"]}
    assert by_model["gpt-9-max"]["priced"] is False and by_model["claude-opus-5-5"]["priced"] is True
    assert by_model["gpt-9-max"]["list_usd"] is None and by_model["gpt-9-max"]["sessions"] == 1
    print("  ok  usage v2: coverage counts sessions, lists unpriced and $0-recorded models")


def test_usage_bad_billing_config_reports_errors_and_still_answers():
    db = _usage_db([("x1", "codex", "2026-11-10T18:00:00.000Z", "a"),
                    ("c1", "claude", "2026-11-10T18:00:00.000Z", "a")],
                   [_ue("x-e", "x1", "codex", "2026-11-05T10:00:00Z", list_usd=3.0, output_tokens=1),
                    _ue("c-e", "c1", "claude", "2026-11-05T10:00:00Z", list_usd=1.0, output_tokens=1)],
                   rollup={"codex": _SUBSCRIPTION, "claude": _SUBSCRIPTION})
    bad = _OLD_FLAT + '[billing.codex]\nmode = "prepaid"\n'
    v2 = _usage_get(db, billing=bad)
    errs = v2["billing_errors"]
    assert [e["source"] for e in errs] == ["codex"] and "prepaid" in errs[0]["error"], errs
    src = {r["source"]: r for r in v2["by_source"]}
    assert src["codex"]["billed_usd"] is None and src["codex"]["list_usd"] == 3.0, src
    assert src["codex"]["billing"]["mode"] is None, src
    # Codex's billing cannot be read, so it may be a subscription no one can see.
    assert _m5(v2["month"]) == {"list_usd": 4.0, "billed_usd": None, "subscription_usd": 100,
                          "subscription_usd_complete": False,
                          "subscriptions": [{"plan": "Claude Max 5x", "monthly_usd": 100,
                                             "sources": ["claude"], "assumed": False,
                                             "list_usd": 1.0}]}, v2["month"]
    print("  ok  usage v2: a bad [billing.<cli>] is reported in billing_errors, never a 500")


def test_non_finite_monthly_usd_never_reaches_json():
    db = _usage_db([("c1", "claude", "2026-11-10T18:00:00.000Z", "a")],
                   [_ue("c-e", "c1", "claude", "2026-11-05T10:00:00Z", list_usd=1.0, output_tokens=1)])
    for lit in ("inf", "-inf", "nan"):
        billing = f'[billing]\nmode = "subscription"\nplan = "X"\nmonthly_usd = {lit}\n'
        assert sbconfig.billing_for("claude", _cfg(billing))["monthly_usd"] is None, lit
        for path in ("/api/stats/timeseries", "/api/stats"):
            text = _usage_get(db, billing=billing, path=path, raw=True)
            assert "Infinity" not in text and "NaN" not in text, (lit, path, text[:300])
            body = json.loads(text)
            shown = body["billing"] if "billing" in body else body["by_source"][0]["billing"]
            assert shown["monthly_usd"] is None, (lit, path, shown)
        v2 = _usage_get(db, billing=billing)
        assert (v2["month"]["subscription_usd"], v2["month"]["subscription_usd_complete"],
                _s5(v2["month"]["subscriptions"])) == (
            0, False, [{"plan": "X", "monthly_usd": None, "sources": ["claude"],
                        "assumed": False, "list_usd": 1.0}]), (lit, v2["month"])
    print("  ok  sbconfig: a TOML inf / nan monthly_usd is None; no Infinity/NaN in the JSON")


# --- Task 9, fix round 1 ---
def _three_cli_db() -> str:
    """Claude, Codex and Copilot each with one priced event this month (November 2026)."""
    clis = ("claude", "codex", "copilot")
    return _usage_db([(f"{s}1", s, "2026-11-10T18:00:00.000Z", "a") for s in clis],
                     [_ue(f"{s}-e", f"{s}1", s, "2026-11-05T10:00:00Z", list_usd=1.0,
                          output_tokens=1) for s in clis])


def test_one_subscription_is_counted_once_and_never_borrows_a_fee():
    """A subscription is its resolved (plan, monthly_usd): sources that resolve alike are
    one, whether or not they have a table of their own; a table that names another plan
    without a fee has an unknown fee, never the flat table's."""
    db = _three_cli_db()
    flat = {"plan": "Claude Max 5x", "monthly_usd": 100, "assumed": False}
    all3 = ["claude", "codex", "copilot"]
    plus = {"plan": "ChatGPT Plus", "sources": ["codex"], "assumed": False, "list_usd": 1.0}
    rows = [
        ("all three on the flat default", "", 100, True,
         [{**flat, "sources": all3, "list_usd": 3.0}]),
        ("codex: its own plan and fee", '[billing.codex]\nplan = "ChatGPT Plus"\nmonthly_usd = 20\n',
         120, True, [{**plus, "monthly_usd": 20},
                     {**flat, "sources": ["claude", "copilot"], "list_usd": 2.0}]),
        ("codex: its own plan, an unreadable fee",
         '[billing.codex]\nplan = "ChatGPT Plus"\nmonthly_usd = "twenty"\n', 100, False,
         [{**plus, "monthly_usd": None},
          {**flat, "sources": ["claude", "copilot"], "list_usd": 2.0}]),
        ("codex: its own plan, no fee", '[billing.codex]\nplan = "ChatGPT Plus"\n', 100, False,
         [{**plus, "monthly_usd": None},
          {**flat, "sources": ["claude", "copilot"], "list_usd": 2.0}]),
        ("codex: a table restating the mode", '[billing.codex]\nmode = "subscription"\n', 100,
         True, [{**flat, "sources": all3, "list_usd": 3.0}]),
        ("claude: a table restating the default plan and fee",
         '[billing.claude]\nplan = "Claude Max 5x"\nmonthly_usd = 100\n', 100, True,
         [{**flat, "sources": all3, "list_usd": 3.0}]),
    ]
    for label, extra, usd, complete, subs in rows:
        m = _usage_get(db, billing=_OLD_FLAT + extra)["month"]
        assert (m["subscription_usd"], m["subscription_usd_complete"], _s5(m["subscriptions"])) == (
            usd, complete, subs), (label, m)
    cfg = _cfg(_OLD_FLAT + '[billing.codex]\nplan = "ChatGPT Plus"\n')
    assert sbconfig.billing_for("codex", cfg)["monthly_usd"] is None
    # A table that leaves plan unset, or sets the flat plan, inherits the flat fee.
    for extra in ('[billing.codex]\nmode = "subscription"\n', '[billing.codex]\nplan = "Claude Max 5x"\n'):
        assert sbconfig.billing_for("codex", _cfg(_OLD_FLAT + extra))["monthly_usd"] == 100, extra
    print("  ok  usage v2: a subscription is its resolved plan and fee; a fee is never borrowed")


def test_v2_billed_is_null_only_when_no_metered_source_contributes():
    # Only subscription events this month: nothing metered.
    sub_only = _usage_db([("c1", "claude", "2026-11-10T18:00:00.000Z", "a")],
                         [_ue("c-e", "c1", "claude", "2026-11-05T10:00:00Z", list_usd=3.0,
                              output_tokens=1)])
    m = _usage_get(sub_only)["month"]
    assert (m["list_usd"], m["billed_usd"]) == (3.0, None), m
    # No events at all this month: no figure either way.
    m = _usage_get(sub_only, now="2026-07-01T00:00:00+00:00")["month"]
    assert (m["list_usd"], m["billed_usd"]) == (None, None), m
    # The only metered event this month was recorded at $0: billed is a real 0.0; it has
    # no list price, so list_usd is null.
    zero = _usage_db([("o1", "opencode", "2026-11-10T18:00:00.000Z", "a")],
                     [_ue("o-e", "o1", "opencode", "2026-11-05T10:00:00Z", model="ollama/qwen3",
                          source_usd=0.0, output_tokens=1)])
    v2 = _usage_get(zero)
    assert (v2["month"]["list_usd"], v2["month"]["billed_usd"]) == (None, 0.0), v2["month"]
    assert v2["per_day"][0]["billed_usd"] == 0.0 and v2["by_source"][0]["billed_usd"] == 0.0, v2
    print("  ok  usage v2: billed is null only when no api/free source contributes; a month "
          "with no events is null")


def test_relabel_round_trip_keeps_an_exact_recorded_cost_complete():
    """A transcript-less OpenCode session on a model with no list price and a cost recorded
    on every message, moved to a subscription and back by config: its billed figure is
    exact again, as before. One that had events missing stays billed-incomplete."""
    db = _transcriptless_db()
    c = indexer.connect(db)
    c.execute("INSERT INTO sessions (session_id, cli_source) VALUES ('ocm', 'opencode')")
    usage.replace_session_events(c, "ocm", [_oc_event("ocm-1", "ocm", 0.5)])
    usage.rollup_session(c, "ocm", sbconfig.billing_for("opencode"), missing_events=1)
    c.commit()
    c.close()
    registry = {"claude": _NamedLoopAdapter("claude", [Path("/t/live.jsonl")])}

    def run(text):
        out, err = _with_billing(text, lambda: _run_cost_pass(db, registry, {"claude": _one_event}))
        assert err == "", err

    def flags():
        c = sqlite3.connect(db)
        try:
            return {r[0]: r[1:] for r in c.execute(
                "SELECT session_id, cost_basis, cost_complete, billed_complete FROM sessions "
                "WHERE session_id IN ('oc', 'ocm')")}
        finally:
            c.close()
    assert flags() == {"oc": ("source", 0, 1), "ocm": ("source", 0, 0)}, flags()
    run(_OLD_FLAT + '[billing.opencode]\nmode = "subscription"\n')
    assert flags() == {"oc": ("subscription", 0, None), "ocm": ("subscription", 0, None)}, flags()
    run(_OLD_FLAT)
    assert flags() == {"oc": ("source", 0, 1), "ocm": ("source", 0, 0)}, flags()
    # Rows rolled up before missing_events existed (NULL): judged by their flags — a
    # 'source' row billed-complete had nothing missing; anything else is taken as missing.
    c = sqlite3.connect(db)
    c.execute("UPDATE sessions SET missing_events = NULL WHERE session_id IN ('oc', 'ocm')")
    c.commit()
    c.close()
    run(_OLD_FLAT + '[billing.opencode]\nmode = "subscription"\n')
    run(_OLD_FLAT)
    assert flags() == {"oc": ("source", 0, 1), "ocm": ("source", 0, 0)}, flags()
    print("  ok  compute-costs relabel: source -> subscription -> source keeps an exact "
          "recorded cost billed-complete")


def _month_of(db, extra):
    m = _usage_get(db, billing=extra)["month"]
    return m["subscription_usd"], m["subscription_usd_complete"], _s5(m["subscriptions"])


def test_a_fee_belongs_to_the_plan_it_was_written_with():
    """Judged on the user's own layer, not the merge over config.toml.example."""
    db = _three_cli_db()
    all3 = ["claude", "codex", "copilot"]
    # A flat plan of the user's own with no fee: unknown, not the example's $100.
    flat_plus = '[billing]\nmode = "subscription"\nplan = "ChatGPT Plus"\n'
    assert sbconfig.billing_for("claude", _cfg(flat_plus))["monthly_usd"] is None
    mine = {"sources": all3, "assumed": False, "list_usd": 3.0}
    assert _month_of(db, flat_plus) == (0, False, [
        {"plan": "ChatGPT Plus", "monthly_usd": None, **mine}])
    assert _month_of(db, flat_plus + "monthly_usd = 20\n") == (20, True, [
        {"plan": "ChatGPT Plus", "monthly_usd": 20, **mine}])
    # A fee alone applies to the example's plan.
    assert sbconfig.billing_for("claude", _cfg('[billing]\nmonthly_usd = 200\n'))[
        "plan"] == "Claude Max 5x"
    assert sbconfig.billing_for("claude", _cfg('[billing]\nmonthly_usd = 200\n'))[
        "monthly_usd"] == 200
    # OpenCode on a subscription of its own, named without a fee.
    oc_db = _usage_db([("c1", "claude", "2026-11-10T18:00:00.000Z", "a"),
                       ("o1", "opencode", "2026-11-11T18:00:00.000Z", "b")],
                      [_ue("c-e", "c1", "claude", "2026-11-05T10:00:00Z", list_usd=1.0,
                           output_tokens=1),
                       _ue("o-e", "o1", "opencode", "2026-11-05T10:00:00Z",
                           model="portkey/glm-5.1", source_usd=0.1, output_tokens=1)])
    zen = _OLD_FLAT + '[billing.opencode]\nmode = "subscription"\nplan = "OpenCode Zen"\n'
    assert sbconfig.billing_for("opencode", _cfg(zen))["monthly_usd"] is None
    assert _month_of(oc_db, zen) == (100, False, [
        {"plan": "Claude Max 5x", "monthly_usd": 100, "sources": ["claude"], "assumed": False,
         "list_usd": 1.0},
        {"plan": "OpenCode Zen", "monthly_usd": None, "sources": ["opencode"],
         "assumed": False, "list_usd": None}])
    # OpenCode switched to "subscription" and nothing else: the flat plan, counted once.
    sub = _OLD_FLAT + '[billing.opencode]\nmode = "subscription"\n'
    assert _month_of(oc_db, sub) == (100, True, [
        {"plan": "Claude Max 5x", "monthly_usd": 100, "sources": ["claude", "opencode"],
         "assumed": False, "list_usd": 1.0}])
    # The flat plan in another case and spacing is the same plan, with its fee.
    variant = _OLD_FLAT + '[billing.codex]\nplan = "claude max 5x "\n'
    assert sbconfig.billing_for("codex", _cfg(variant))["monthly_usd"] == 100
    assert _month_of(db, variant) == (100, True, [{"plan": "Claude Max 5x", "monthly_usd": 100, **mine}])
    print("  ok  billing: a fee belongs to the plan it was written with, on the user's layer")


def test_subscription_total_is_rounded():
    db = _three_cli_db()
    cfg = ('[billing]\nmode = "subscription"\nplan = "Pro"\nmonthly_usd = 9.99\n'
           '[billing.codex]\nplan = "ChatGPT Plus"\nmonthly_usd = 20\n')
    total, complete, subs = _month_of(db, cfg)
    assert (total, complete, len(subs)) == (29.99, True, 2), (total, subs)
    print("  ok  usage v2: subscription_usd is rounded like every money figure")


# --- Task 9, fix round 3 ---
_PER_USE_OC = {"mode": "api", "plan": "", "monthly_usd": None, "cost_provider": "source"}


def _max5x(mode="subscription"):
    return {"mode": mode, "plan": "Claude Max 5x", "monthly_usd": 100, "cost_provider": "computed"}


def test_a_per_use_source_carries_no_plan_or_fee_unless_its_table_sets_one():
    """A source whose own [billing.<source>] table sets mode "api" or "free" pays no flat
    fee: with no plan or monthly_usd in either layer's table for it, it resolves to plan
    "" and monthly_usd None. Sources without a table of their own are unchanged."""
    for label, text in (("no config.toml", None),
                        ("no [billing] table", '[enrichment]\nprovider = "auto"\n'),
                        ("old flat table", _OLD_FLAT)):
        cfg = _cfg(text)
        assert sbconfig.billing_for("opencode", cfg) == _PER_USE_OC, label
        for src in ("claude", "codex", "copilot"):
            assert sbconfig.billing_for(src, cfg) == _max5x(), (label, src)
    flat_api = _OLD_FLAT.replace('"subscription"', '"api"')
    cfg = _cfg(flat_api)
    for src in ("claude", "codex", "copilot"):
        assert sbconfig.billing_for(src, cfg) == _max5x("api"), src
    assert sbconfig.billing_for("opencode", cfg) == _PER_USE_OC
    portkey = _OLD_FLAT + '[billing.opencode]\nmode = "api"\nplan = "Portkey"\n'
    b = sbconfig.billing_for("opencode", _cfg(portkey))
    assert (b["plan"], b["monthly_usd"]) == ("Portkey", None), b
    b = sbconfig.billing_for("opencode", _cfg(portkey + "monthly_usd = 0\n"))
    assert (b["plan"], b["monthly_usd"]) == ("Portkey", 0), b
    b = sbconfig.billing_for("copilot", _cfg(_OLD_FLAT + '[billing.copilot]\nmode = "free"\n'))
    assert (b["mode"], b["plan"], b["monthly_usd"]) == ("free", "", None), b
    b = sbconfig.billing_for("opencode", _cfg(_OLD_FLAT + '[billing.opencode]\nmode = "subscription"\n'))
    assert (b["mode"], b["plan"], b["monthly_usd"]) == ("subscription", "Claude Max 5x", 100), b
    # Through the routes: OpenCode's billing shows no plan and no fee.
    oc_db = _usage_db([("c1", "claude", "2026-11-10T18:00:00.000Z", "a"),
                       ("o1", "opencode", "2026-11-11T18:00:00.000Z", "b")],
                      [_ue("c-e", "c1", "claude", "2026-11-05T10:00:00Z", list_usd=1.0,
                           output_tokens=1),
                       _ue("o-e", "o1", "opencode", "2026-11-05T10:00:00Z",
                           model="portkey/glm-5.1", source_usd=0.1, output_tokens=1)])
    d = _usage_get(oc_db)
    oc = next(r for r in d["by_source"] if r["source"] == "opencode")
    assert oc["billing"] == {**_PER_USE_OC, "assumed": False}, oc
    assert _usage_get(oc_db, path="/api/stats")["billing_by_source"]["opencode"] == _PER_USE_OC
    assert _s5(d["month"]["subscriptions"]) == [
        {"plan": "Claude Max 5x", "monthly_usd": 100, "sources": ["claude"], "assumed": False,
         "list_usd": 1.0}], d["month"]
    print("  ok  billing: a per-use source has no plan or fee unless its own table sets one")


def test_pricing_age_is_never_negative():
    db = _three_cli_db()
    cov = _usage_get(db, now="2020-01-01T00:00:00+00:00")["coverage"]
    assert cov["pricing_age_days"] == 0, cov
    print("  ok  usage v2: pricing_age_days is clamped at 0")


# --- Task 10: display ---
import usage_report  # noqa: E402

_LEGACY_TITLE = ("Computed before per-response accounting and not recomputable; it may be "
                 "too high or too low")

# Decision B's copy table: (cost object, text, title). The Python cost_label and the SPA's
# fmtCost must both produce exactly these strings (the second is driven with node).
_FMTCOST_CASES = [
    ({"basis": None, "list_usd": None, "billed_usd": None}, "", ""),
    ({"basis": "subscription", "list_usd": None, "billed_usd": None, "input": 0}, "", ""),
    ({"basis": "legacy", "list_usd": 6.0, "billed_usd": None, "complete": False, "input": 10},
     "$6.00 (old method)", _LEGACY_TITLE),
    ({"basis": "subscription", "list_usd": None, "complete": False, "output": 5},
     "unpriced", "No list price for this model in pricing.json"),
    ({"basis": "subscription", "list_usd": 12.34, "complete": True, "output": 5,
      "cache_read": 900}, "$12.34 at API list price", "Not billed — covered by your subscription"),
    ({"basis": "subscription", "list_usd": 123.456, "complete": False, "output": 5},
     "≥ $123 at API list price",
     "Some usage in this session has no list price or could not be read"),
    ({"basis": "subscription", "list_usd": 0.125, "complete": True, "output": 1},
     "$0.13 at API list price", "Not billed — covered by your subscription"),   # a tie rounds up
    ({"basis": "free", "list_usd": 0.5, "billed_usd": 0.0, "complete": True,
      "billed_complete": True, "output": 3}, "free", "$0.50 at API list price"),
    ({"basis": "free", "list_usd": None, "billed_usd": 0.0, "complete": False,
      "billed_complete": True, "output": 3}, "free", "No list price for this model"),
    ({"basis": "list-price", "list_usd": 2.5, "billed_usd": 2.5, "complete": True,
      "billed_complete": True, "input": 9}, "$2.50 metered", "Tokens × public list price"),
    ({"basis": "list-price", "list_usd": 2.5, "billed_usd": 2.5, "complete": False,
      "billed_complete": False, "input": 9}, "≥ $2.50 metered",
     "Some usage in this session has no list price"),
    ({"basis": "list-price", "list_usd": 0.0, "billed_usd": 0.0, "complete": True,
      "billed_complete": True, "input": 9}, "$0.00 metered", "Tokens × public list price"),
    ({"basis": "list-price", "list_usd": None, "billed_usd": None, "complete": False,
      "billed_complete": False, "input": 9}, "unpriced",
     "No list price for this model in pricing.json"),
    ({"basis": "source", "list_usd": None, "billed_usd": None, "complete": False,
      "billed_complete": False, "output": 4}, "not recorded",
     "The CLI recorded no cost for this session"),
    ({"basis": "source", "list_usd": 0.05, "billed_usd": 0.0412, "complete": True,
      "billed_complete": True, "output": 4}, "$0.04 billed",
     "Cost recorded by the CLI itself · $0.05 at API list price"),
    # The office laptop: a Portkey GLM session — exact recorded cost, no list price.
    ({"basis": "source", "list_usd": None, "billed_usd": 0.0185, "complete": False,
      "billed_complete": True, "input": 120, "output": 940, "cache_read": 5000,
      "cache_write": 300}, "$0.02 billed",
     "Cost recorded by the CLI itself · no list price for this model"),
    ({"basis": "source", "list_usd": None, "billed_usd": 0.0185, "complete": False,
      "billed_complete": False, "output": 4}, "≥ $0.02 billed",
     "Some messages in this session have no recorded cost"),
    ({"basis": None, "list_usd": None, "billed_usd": None, "output": 4}, "not priced yet",
     "The nightly cost pass has not priced this session yet"),
    # Fix round 1: a recorded zero, sub-cent amounts, and the cases run by hand in review.
    ({"basis": "source", "list_usd": None, "billed_usd": 0.0, "complete": False,
      "billed_complete": True, "output": 4}, "$0.00 billed",
     "Cost recorded by the CLI itself · no list price for this model"),
    ({"basis": "source", "list_usd": None, "billed_usd": 0.004, "complete": False,
      "billed_complete": True, "output": 4}, "<$0.01 billed",
     "Cost recorded by the CLI itself · no list price for this model"),
    ({"basis": "subscription", "list_usd": 0.004, "complete": True, "output": 4},
     "<$0.01 at API list price", "Not billed — covered by your subscription"),
    ({"basis": "subscription", "list_usd": 0.004, "complete": False, "output": 4},
     "≥ <$0.01 at API list price",
     "Some usage in this session has no list price or could not be read"),
    ({"basis": "legacy", "list_usd": None, "billed_usd": None, "complete": False, "input": 10},
     "unpriced", "Computed before per-response accounting; no figure was kept"),
    ({"basis": "prepaid", "list_usd": 1.0, "billed_usd": 1.0, "output": 4}, "", ""),
    ({"basis": "list-price", "list_usd": 2.5, "billed_usd": None, "complete": True,
      "billed_complete": False, "input": 9}, "not recorded",
     "No metered figure was recorded for this session"),
]


def test_cost_label_copy_table():
    for cost, text, title in _FMTCOST_CASES:
        assert usage_report.cost_label(cost) == (text, title), (cost, usage_report.cost_label(cost))
    glm = _FMTCOST_CASES[15][0]
    text, title = usage_report.cost_label(glm)
    assert "≥" not in text and "unpriced" not in text and text == "$0.02 billed", text
    assert usage_report.cost_label(None) == ("", "")
    print("  ok  cost_label: decision B's copy table, string for string (GLM: $0.02 billed)")


def test_money_rounds_like_javascript_tofixed():
    for v, want in ((0.0185, "0.02"), (0.125, "0.13"), (0.005, "0.01"), (2.675, "2.67"),
                    (99.995, "100"), (100.5, "101"), (171.404848, "171"), (0, "0.00")):
        assert usage_report.money(v) == want, (v, usage_report.money(v), want)
    print("  ok  money(): JS toFixed rounding (half up on the exact float), whole dollars >= 100")


_USAGE_TOP = {"per_day", "by_model", "by_project", "by_source", "month", "coverage",
              "billing_errors", "error"}


def test_usage_route_answers_the_event_figures_at_top_level():
    d = _usage_get(_month_db())
    assert set(d) == _USAGE_TOP and d["error"] is None, sorted(d)
    for gone in ("v2", "v2_error", "totals", "month_cost", "notional", "billing",
                 "billing_by_source"):
        assert gone not in d, gone
    assert d["month"]["list_usd"] == 50.0 and d["month"]["billed_usd"] == 2.5, d["month"]
    assert [r["day"] for r in d["per_day"]] == ["2026-10-31", "2026-11-01", "2026-11-11"]
    print("  ok  usage route: per_day / by_* / month / coverage / billing_errors at top level, "
          "no legacy keys")


def test_usage_route_failure_is_null_keys_and_an_error():
    db = _month_db()

    def broken(*a, **k):
        raise RuntimeError("boom\nsecond line")
    saved = usage_report.build
    usage_report.build = broken
    err = io.StringIO()
    try:
        with redirect_stderr(err):
            bad = _usage_get(db)
    finally:
        usage_report.build = saved
    assert bad == {**dict.fromkeys(_USAGE_TOP - {"error"}), "error": "RuntimeError: boom second line"}, bad
    lines = err.getvalue().splitlines()
    assert len(lines) == 1 and "boom" in lines[0], err.getvalue()
    print("  ok  usage route: a failure answers 200 with every key null and one error line")


def test_session_cost_object_has_only_the_new_keys():
    db = _usage_db([("c1", "claude", "2026-11-10T18:00:00.000Z", "a"),
                    ("o1", "opencode", "2026-11-11T18:00:00.000Z", "b")],
                   [_ue("c1-e", "c1", "claude", "2026-11-05T10:00:00Z", list_usd=12.34,
                        input_tokens=1, output_tokens=2, cache_read_tokens=3,
                        cache_write_5m_tokens=4, cache_write_1h_tokens=5),
                    _ue("o1-e", "o1", "opencode", "2026-11-11T10:00:00Z", model="portkey/glm-5.1",
                        source_usd=0.04, output_tokens=9)])
    rows = {r["session_id"]: r["cost"] for r in _usage_get(db, path="/api/sessions")}
    keys = {"list_usd", "billed_usd", "basis", "complete", "billed_complete", "input", "output",
            "cache_read", "cache_write", "cache_write_1h", "premium_requests", "price_version"}
    assert set(rows["c1"]) == keys and set(rows["o1"]) == keys, rows
    assert rows["c1"] == {"list_usd": 12.34, "billed_usd": None, "basis": "subscription",
                          "complete": True, "billed_complete": None, "input": 1, "output": 2,
                          "cache_read": 3, "cache_write": 9, "cache_write_1h": 5,
                          "premium_requests": None,
                          "price_version": costs.load_pricing()["version"]}, rows["c1"]
    o = rows["o1"]
    assert (o["list_usd"], o["billed_usd"], o["basis"], o["complete"], o["billed_complete"]) == (
        None, 0.04, "source", False, True), o
    thread = _usage_get(db, path="/api/sessions/c1/thread")
    assert all(set(s["cost"]) == keys for s in thread["siblings"]), thread
    print("  ok  session cost object: list/billed/basis/complete/billed_complete; no usd/notional")


def test_billing_is_assumed_only_when_the_user_set_no_plan_or_fee():
    cases = [  # (config.toml, source, assumed)
        (None, None, True), (None, "claude", True), (None, "codex", True),
        ('[enrichment]\nprovider = "auto"\n', "claude", True),
        ('[billing]\nmode = "subscription"\n', "claude", True),
        (_OLD_FLAT, None, False), (_OLD_FLAT, "claude", False), (_OLD_FLAT, "copilot", False),
        ('[billing]\nplan = "ChatGPT Plus"\n', "claude", False),
        ('[billing]\nmonthly_usd = 200\n', None, False),
        ('[billing.codex]\nplan = "ChatGPT Plus"\nmonthly_usd = 20\n', "codex", False),
        ('[billing.codex]\nplan = "ChatGPT Plus"\nmonthly_usd = 20\n', "claude", True),
        ('[billing.codex]\nplan = "ChatGPT Plus"\nmonthly_usd = 20\n', None, True),
        ('[billing.codex]\nmode = "subscription"\n', "codex", True),
    ]
    for text, source, want in cases:
        assert sbconfig.billing_is_assumed(source, _cfg(text)) is want, (text, source)
        assert _with_billing(text, lambda: sbconfig.billing_is_assumed(source)) is want, (text, source)
    # Never raises, whatever the layers hold.
    assert sbconfig.billing_is_assumed("claude", {"billing": "subscription"}) is True
    assert sbconfig.billing_is_assumed("claude", {"billing": {"claude": 3}}) is True
    print("  ok  billing_is_assumed: true only when config.toml sets no plan or fee for it")


def test_subscriptions_carry_assumed_and_their_own_list_value():
    db = _three_cli_db()
    all3 = ["claude", "codex", "copilot"]
    d = _usage_get(db, billing=None)              # no config.toml: the example's default
    assert _s5(d["month"]["subscriptions"]) == [
        {"plan": "Claude Max 5x", "monthly_usd": 100, "sources": all3, "assumed": True,
         "list_usd": 3.0}], d["month"]
    assert all(r["billing"]["assumed"] is True for r in d["by_source"]), d["by_source"]
    d = _usage_get(db)                            # the owner's shape: the plan written out
    assert _s5(d["month"]["subscriptions"]) == [
        {"plan": "Claude Max 5x", "monthly_usd": 100, "sources": all3, "assumed": False,
         "list_usd": 3.0}], d["month"]
    assert all(r["billing"]["assumed"] is False for r in d["by_source"]), d["by_source"]
    # Codex on a plan of its own, Claude and Copilot on the example's default.
    own = '[billing.codex]\nplan = "ChatGPT Plus"\nmonthly_usd = 20\n'
    assert _s5(_usage_get(db, billing=own)["month"]["subscriptions"]) == [
        {"plan": "ChatGPT Plus", "monthly_usd": 20, "sources": ["codex"], "assumed": False,
         "list_usd": 1.0},
        {"plan": "Claude Max 5x", "monthly_usd": 100, "sources": ["claude", "copilot"],
         "assumed": True, "list_usd": 2.0}]
    # One subscription shared by a source the user configured and one they did not: it is
    # the user's (assumed only when EVERY source on it is).
    mixed = '[billing.codex]\nplan = "Claude Max 5x"\nmonthly_usd = 100\n'
    assert _s5(_usage_get(db, billing=mixed)["month"]["subscriptions"]) == [
        {"plan": "Claude Max 5x", "monthly_usd": 100, "sources": all3, "assumed": False,
         "list_usd": 3.0}]
    print("  ok  month.subscriptions: assumed (all sources on the example's default) and "
          "their own list value")


def test_usage_window_matches_the_month_and_counts_a_fee_per_month():
    db = _month_db()
    conn = indexer.connect(db)
    try:
        nov = _with_billing(_OLD_FLAT, lambda: usage_report.window(conn, "2026-11-01", "2026-12-01"))
        month = _usage_get(db)["month"]
        assert {k: nov[k] for k in month} == month, (nov, month)
        assert (nov["sessions"], nov["work_tokens"], nov["incomplete_sessions"],
                nov["billed_incomplete_sessions"], nov["billing_errors"]) == (2, 2, 1, 0, []), nov
        # October and November: Claude's subscription was used in both, so its fee counts
        # twice; its list value is the two months' work.
        two = _with_billing(_OLD_FLAT, lambda: usage_report.window(conn, "2026-10-01", "2026-12-01"))
        assert (two["subscription_usd"], two["list_usd"], two["billed_usd"]) == (200, 90.0, 2.5), two
        assert _s5(two["subscriptions"]) == [{"plan": "Claude Max 5x", "monthly_usd": 100,
                                         "sources": ["claude"], "assumed": False,
                                         "list_usd": 90.0}], two
        # All time is the open window; a window with nothing in it has no figure.
        assert _with_billing(_OLD_FLAT, lambda: usage_report.window(conn))["list_usd"] == 90.0
        empty = _with_billing(_OLD_FLAT, lambda: usage_report.window(conn, "2027-01-01"))
        assert (empty["sessions"], empty["list_usd"], empty["billed_usd"],
                empty["subscription_usd"], empty["subscriptions"]) == (0, None, None, None, []), empty
    finally:
        conn.close()
    print("  ok  usage_report.window: this month equals the route's month; a fee per month used")


def test_copy_context_usage_line_uses_the_card_text():
    db = _usage_db([("ok", "claude", "2026-11-10T18:00:00.000Z", "a"),
                    ("part", "claude", "2026-11-10T18:00:00.000Z", "a"),
                    ("oc", "opencode", "2026-11-10T18:00:00.000Z", "a")],
                   [_ue("ok-e", "ok", "claude", "2026-11-05T10:00:00Z", list_usd=2.0,
                        input_tokens=10, output_tokens=20, cache_write_5m_tokens=30,
                        cache_read_tokens=1000),
                    _ue("p-1", "part", "claude", "2026-11-05T10:00:00Z", list_usd=2.0, output_tokens=1),
                    _ue("p-2", "part", "claude", "2026-11-05T10:00:00Z", model="gpt-9-max",
                        output_tokens=1),
                    _ue("oc-e", "oc", "opencode", "2026-11-05T10:00:00Z", model="portkey/glm-5.1",
                        source_usd=0.0185, output_tokens=1)])

    def usage_line(sid):
        md = _usage_get(db, path=f"/api/sessions/{sid}/context")["markdown"]
        return next(ln for ln in md.splitlines() if ln.startswith("- **Usage:**"))
    assert usage_line("ok") == (
        "- **Usage:** 1,060 tokens (60 + 1,000 cache read) · $2.00 at API list price"), usage_line("ok")
    assert usage_line("part") == (
        "- **Usage:** 2 tokens (2 + 0 cache read) · ≥ $2.00 at API list price"), usage_line("part")
    assert usage_line("oc") == "- **Usage:** 1 tokens (1 + 0 cache read) · $0.02 billed", usage_line("oc")
    for sid in ("ok", "part", "oc"):
        md = _usage_get(db, path=f"/api/sessions/{sid}/context")["markdown"]
        assert "≈" not in md and "list-price equiv" not in md, md
    print("  ok  Copy Context: work + cache-read tokens, then the card's own cost text")



import shutil  # noqa: E402

_SPA = _REPO / "session-ui" / "static" / "index.html"


def _js_function_source(name: str) -> str:
    """Source text of one top-level `function name(...){ ... }` in the SPA (as in
    tests/test_smoke.py)."""
    html = _SPA.read_text()
    start = html.index(f"function {name}(")
    if html[max(0, start - 6):start] == "async ":
        start -= 6
    depth = 0
    for i in range(start, len(html)):
        if html[i] == "{":
            depth += 1
        elif html[i] == "}":
            depth -= 1
            if depth == 0:
                return html[start:i + 1]
    raise AssertionError(f"unterminated function {name}")


_SPA_FUNCS = ("esc", "money", "usd", "feeText", "humanTokens", "tokTip", "fmtCost", "costHtml",
              "lowerBound", "rowListText", "rowBilledText", "boundSentences", "boundNotes", "multipleText", "subPlain", "subLabel", "billingPlain", "billingText",
              "sourceName", "usageHeadline", "coverageLines", "billingErrorLines",
              "sourceRow", "barRows", "statTile", "heatmap", "renderStats")


def _node(body: str, data=None):
    """Run `body` under node with the SPA's display functions defined and `DATA` bound to
    `data` (JSON); returns what the script prints as JSON on its last line. None when node
    is not installed."""
    if not shutil.which("node"):
        return None
    src = "\n".join(_js_function_source(n) for n in _SPA_FUNCS)
    driver = ("const SRC_HEX = {};\n" + src + "\nconst DATA = " + json.dumps(data) + ";\n" + body)
    f = Path(tempfile.mkdtemp()) / "t.js"
    f.write_text(driver)
    p = subprocess.run(["node", str(f)], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, (p.returncode, p.stderr[-800:])
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_fmtcost_copy_table():
    """fmtCost (JS) gives decision B's exact strings, the same as cost_label (Python)."""
    got = _node("console.log(JSON.stringify(DATA.map(c => fmtCost(c))));",
                [c for c, _, _ in _FMTCOST_CASES])
    if got is None:
        print("  --  node not installed: fmtCost check skipped")
        return
    for (cost, text, title), js in zip(_FMTCOST_CASES, got):
        assert js == {"text": text, "title": title}, (cost, js)
        assert (js["text"], js["title"]) == usage_report.cost_label(cost), cost
    assert _node("console.log(JSON.stringify([fmtCost(null), fmtCost(undefined)]));") == [
        {"text": "", "title": ""}, {"text": "", "title": ""}]
    print("  ok  fmtCost: decision B's copy table, identical to the Python cost_label")


def test_card_cost_html_escapes_and_never_shows_approx():
    got = _node("console.log(JSON.stringify(DATA.map(c => costHtml(c))));",
                [c for c, _, _ in _FMTCOST_CASES])
    if got is None:
        print("  --  node not installed: card check skipped")
        return
    for (cost, text, title), html in zip(_FMTCOST_CASES, got):
        assert "≈" not in html, html
        if text:
            assert f">{text}</span>" in html.replace("&#39;", "'").replace("&lt;", "<"), (text, html)
    glm = got[15]
    assert ">$0.02 billed</span>" in glm and "≥" not in glm and "unpriced" not in glm, glm
    assert 'title="Cost recorded by the CLI itself · no list price for this model"' in glm, glm
    assert "6.4K tok" in glm, glm
    # Money nobody paid is never painted as a bill: a $12.34 list value stays grey.
    assert 'class="text-slate-500 text-xs font-mono"' in got[4], got[4]
    print("  ok  card: fmtCost text in the corner, tooltip escaped, no ≈, GLM $0.02 billed")


def test_usage_tab_render_helpers_exact_copy():
    sub = {"plan": "Claude Max 5x", "monthly_usd": 100, "sources": ["claude"], "assumed": False,
           "list_usd": 171.404848}
    cases = {
        "owner": {"list_usd": 176.4, "billed_usd": None, "subscription_usd": 100,
                  "subscription_usd_complete": True, "subscriptions": [sub]},
        "assumed": {"list_usd": 3.0, "billed_usd": None, "subscription_usd": None,
                    "subscription_usd_complete": True,
                    "subscriptions": [{**sub, "assumed": True, "list_usd": 3.0}]},
        "mixed": {"list_usd": 3.0, "billed_usd": 0.1330, "subscription_usd": 20,
                  "subscription_usd_complete": True, "subscriptions": [
                      {"plan": "ChatGPT Plus", "monthly_usd": 20, "sources": ["codex"],
                       "assumed": False, "list_usd": 50.0},
                      {**sub, "sources": ["claude", "copilot"], "assumed": True, "list_usd": 2.0}]},
        "same name, two fees": {"list_usd": 3.0, "billed_usd": None, "subscription_usd": 130,
                                "subscription_usd_complete": True, "subscriptions": [
                                    {**sub, "sources": ["claude"], "list_usd": 1.0},
                                    {**sub, "monthly_usd": 30, "sources": ["codex"],
                                     "list_usd": None}]},
        "no fee, no name": {"list_usd": None, "billed_usd": 0.0, "subscription_usd": 0,
                            "subscription_usd_complete": False, "subscriptions": [
                                {"plan": "", "monthly_usd": None, "sources": ["codex"],
                                 "assumed": False, "list_usd": None}]},
        "empty": {"list_usd": None, "billed_usd": None, "subscription_usd": None,
                  "subscription_usd_complete": True, "subscriptions": []},
    }
    got = _node("""console.log(JSON.stringify({
  heads: Object.fromEntries(Object.entries(DATA.cases).map(([k, m]) => [k, usageHeadline(m)])),
  billing: DATA.billing.map(billingText),
  cov: coverageLines(DATA.cov),
  cov0: coverageLines({...DATA.cov, billed_incomplete: 0, unpriced_models: [], zero_source_cost: []}),
  errs: billingErrorLines([{source: 'codex', error: "[billing.codex] mode = 'prepaid' is not one of subscription | api | free"}]),
  usd: [usd(null), usd(0), usd(0.0185), usd(171.4), usd(undefined)],
  row: sourceRow(DATA.copilot)}));""", {
        "cases": cases,
        "billing": [{"mode": "api", "plan": "Portkey", "monthly_usd": None},
                    {"mode": "api", "plan": "", "monthly_usd": None},
                    {"mode": "free", "plan": "", "monthly_usd": None},
                    {"mode": "subscription", "plan": "ChatGPT Business", "monthly_usd": 30,
                     "assumed": False},
                    {"mode": "subscription", "plan": "Claude Max 5x", "monthly_usd": 100,
                     "assumed": True},
                    {"mode": "subscription", "plan": "", "monthly_usd": None, "assumed": False},
                    {"mode": None, "plan": "", "monthly_usd": None, "error": "x"}],
        "cov": {"sessions": 110, "priced": 98, "incomplete": 45, "legacy": 0,
                "billed_incomplete": 2, "price_version": "2026-11-29", "pricing_age_days": 4,
                "unpriced_models": [{"model": "ollama/qwen35", "events": 176},
                                    {"model": "ollama/gemma4", "events": 4}],
                "zero_source_cost": [{"source": "opencode", "model": "ollama/qwen35", "events": 176}]},
        "copilot": {"source": "copilot", "sessions": 5, "work_tokens": 20_294_355,
                    "cache_read_tokens": 293_855_791, "list_usd": 156.756855, "billed_usd": None,
                    "premium_requests": 106.14,
                    "billing": {"mode": "subscription", "plan": "Claude Max 5x",
                                "monthly_usd": 100, "assumed": False}}})
    if got is None:
        print("  --  node not installed: Usage tab check skipped")
        return
    # The headline copy itself is pinned by test_headline_puts_the_multiple_inside_each_subscription.
    h = got["heads"]
    assert h["empty"] == ["No usage recorded this month."], h
    assert got["billing"] == ["per use · Portkey", "per use", "free", "ChatGPT Business $30/mo",
                              "Claude Max 5x $100/mo (default — set your plan in config.toml)",
                              "(unnamed plan) — fee not set", "billing not readable"], got["billing"]
    assert got["cov"] == [
        "98 of 110 sessions priced · 45 incomplete · 2 with an incomplete billed figure · 0 on "
        "the old method · prices as of 2026-11-29",
        "No list price: ollama/qwen35 (176), ollama/gemma4 (4)",
        "Recorded at $0 by OpenCode: ollama/qwen35 (176)"], got["cov"]
    assert got["cov0"] == ["98 of 110 sessions priced · 45 incomplete · 0 on the old method · "
                           "prices as of 2026-11-29"], got["cov0"]
    assert got["errs"] == ["Billing settings for codex could not be read: [billing.codex] mode = "
                           "&#39;prepaid&#39; is not one of subscription | api | free"], got["errs"]
    assert got["usd"] == ["—", "$0.00", "$0.02", "$171", "—"], got["usd"]
    assert ("Claude Max 5x $100/mo · 5 sessions · 20.3M work + 293.9M cache read tok · list $157 "
            "· billed — · 106.14 premium requests") in got["row"], got["row"]
    print("  ok  Usage tab: headline, plans, per-use / free billing, coverage, errors, — for null")


def test_usage_tab_escapes_untrusted_names():
    evil = "<img src=x onerror=alert(1)>"
    d = {"per_day": [], "by_model": [{"model": evil, "sessions": 1, "work_tokens": 5,
                                      "cache_read_tokens": 0, "list_usd": None, "priced": False}],
         "by_project": [{"project": evil, "sessions": 1, "work_tokens": 5, "cache_read_tokens": 0,
                         "list_usd": None, "billed_usd": None}],
         "by_source": [{"source": evil, "sessions": 1, "work_tokens": 5, "cache_read_tokens": 0,
                        "list_usd": None, "billed_usd": None, "premium_requests": None,
                        "billing": {"mode": "api", "plan": evil, "monthly_usd": None}}],
         "month": {"list_usd": None, "billed_usd": None, "subscription_usd": 0,
                   "subscription_usd_complete": True, "subscriptions": [
                       {"plan": evil, "monthly_usd": 5, "sources": [evil], "assumed": False,
                        "list_usd": None},
                       {"plan": evil, "monthly_usd": 6, "sources": ["x"], "assumed": False,
                        "list_usd": None}]},
         "coverage": {"sessions": 1, "priced": 0, "incomplete": 1, "legacy": 0,
                      "billed_incomplete": 0, "price_version": evil, "pricing_age_days": None,
                      "unpriced_models": [{"model": evil, "events": 1}],
                      "zero_source_cost": [{"model": evil, "events": 1}]},
         "billing_errors": [{"source": evil, "error": evil}], "error": None}
    html = _node("""
const view = {innerHTML: ''};
globalThis.$ = () => view;
globalThis.fetchJson = async () => DATA;
renderStats().then(() => console.log(JSON.stringify(view.innerHTML)));""", d)
    if html is None:
        print("  --  node not installed: escaping check skipped")
        return
    assert "<img" not in html and "&lt;img src=x onerror=alert(1)&gt;" in html, html[:400]
    assert html.count("&lt;img") >= 9, html.count("&lt;img")
    bad = _node("""
const view = {innerHTML: ''};
globalThis.$ = () => view;
globalThis.fetchJson = async () => ({error: DATA});
renderStats().then(() => console.log(JSON.stringify(view.innerHTML)));""", evil)
    assert "<img" not in bad and "Could not build the usage figures: &lt;img" in bad, bad
    print("  ok  Usage tab: plan, model, project, source, version and error names are escaped")


def _setup_work_laptop_billing() -> str:
    """The work-laptop [billing] example from docs/SETUP.md, as written there."""
    setup = (_REPO / "docs" / "SETUP.md").read_text()
    after = setup[setup.index("A work laptop"):]
    return after[after.index("```toml\n") + 8:after.index("\n```", after.index("```toml"))] + "\n"


def test_office_laptop_usage_tab_render():
    """OpenCode through a gateway (GPT, Claude and GLM models, each with its recorded cost),
    Codex on its own subscription, no Claude Code at all, and config.toml exactly as
    docs/SETUP.md's work-laptop example: the headline names the Codex subscription only,
    metered spend is the sum of OpenCode's recorded costs, the GLM card reads "$0.02
    billed" with no "≥", and no "Claude Max" appears anywhere on the page."""
    work = _setup_work_laptop_billing()
    assert "[billing.codex]" in work and "[billing.opencode]" in work, work
    cfg = _cfg(work)
    oc = {"o-gpt": ("portkey/gpt-5.4", 0.0412, 0.05), "o-cl": ("portkey/claude-sonnet-4-6", 0.0733, 0.08),
          "o-glm": ("portkey/glm-5.1", 0.0185, None)}
    db = _usage_db(
        [*((sid, "opencode", "2026-11-12T18:00:00.000Z", "eval") for sid in oc),
         ("x1", "codex", "2026-11-12T18:00:00.000Z", "api")],
        [*(_ue(f"{sid}-e", sid, "opencode", "2026-11-12T10:00:00Z", model=m, source_usd=c,
               list_usd=lp, input_tokens=120, output_tokens=900, cache_read_tokens=5000)
           for sid, (m, c, lp) in oc.items()),
         _ue("x1-e", "x1", "codex", "2026-11-12T10:00:00Z", model="gpt-5.5", list_usd=2.0,
             input_tokens=1000, output_tokens=50, cache_read_tokens=8000)],
        rollup={"opencode": sbconfig.billing_for("opencode", cfg),
                "codex": sbconfig.billing_for("codex", cfg)})
    usage = _usage_get(db, billing=work)
    sessions = _usage_get(db, billing=work, path="/api/sessions")
    assert usage["month"]["billed_usd"] == round(sum(c for _, c, _ in oc.values()), 6), usage["month"]
    out = _node("""
const view = {innerHTML: ''};
globalThis.$ = () => view;
globalThis.fetchJson = async () => DATA.usage;
renderStats().then(() => console.log(JSON.stringify({
  page: view.innerHTML, head: usageHeadline(DATA.usage.month),
  cards: Object.fromEntries(DATA.sessions.map(s => [s.session_id, [fmtCost(s.cost).text, costHtml(s.cost)]]))})));""",
                {"usage": usage, "sessions": sessions})
    if out is None:
        print("  --  node not installed: office-laptop render skipped")
        return
    assert [_strip_tags(x) for x in out["head"]] == [
        "Subscriptions: $30 this month (ChatGPT Business $30/mo · $2.00 of work at list price "
        "(0.1×)). The same work at API list price: $2.00.", "Metered spend this month: $0.13."], out["head"]
    assert {k: v[0] for k, v in out["cards"].items()} == {
        "o-gpt": "$0.04 billed", "o-cl": "$0.07 billed", "o-glm": "$0.02 billed",
        "x1": "$2.00 at API list price"}, out["cards"]
    assert "≥" not in out["cards"]["o-glm"][1] and "unpriced" not in out["cards"]["o-glm"][1]
    every = out["page"] + "".join(v[1] for v in out["cards"].values())
    assert "Claude Max" not in every and "≈" not in every, every[:600]
    assert "per use · &lt;gateway&gt;" in out["page"], out["page"][:600]
    # The header line no longer carries a plan at all.
    assert "billing" not in _js_function_source("loadMetaInner"), "header still reads billing"
    print("  ok  office laptop render: Codex subscription only, metered = OpenCode's recorded "
          "costs, GLM $0.02 billed, no Claude Max")


def _load_mcp(db: str):
    """The MCP server module, reading `db`."""
    srv_dir = _REPO / "mcp" / "session-memory"
    sys.path.insert(0, str(srv_dir))
    spec = _ilu.spec_from_file_location("sb_mcp_t10", srv_dir / "server.py")
    srv = _ilu.module_from_spec(spec)
    spec.loader.exec_module(srv)
    srv.common.DB_PATH = db
    return srv


def test_mcp_session_payload_has_basis_and_completeness():
    db = _usage_db([("c1", "claude", "2026-11-10T18:00:00.000Z", "a"),
                    ("o1", "opencode", "2026-11-11T18:00:00.000Z", "b")],
                   [_ue("c1-e", "c1", "claude", "2026-11-05T10:00:00Z", list_usd=12.34,
                        output_tokens=2),
                    _ue("o1-e", "o1", "opencode", "2026-11-11T10:00:00Z", model="portkey/glm-5.1",
                        source_usd=0.0185, output_tokens=9)])
    srv = _load_mcp(db)
    keys = ("cost_list_usd", "cost_billed_usd", "cost_basis", "cost_complete", "cost_billed_complete")
    c1, o1 = srv.get_session_summary("c1"), srv.get_session_summary("o1")
    assert "cost_usd" not in c1 and "cost_usd" not in o1, c1
    assert tuple(c1[k] for k in keys) == (12.34, None, "subscription", True, None), c1
    assert tuple(o1[k] for k in keys) == (None, 0.0185, "source", False, True), o1
    doc = srv.get_session_summary.__doc__
    assert "list price" in doc and "subscription" in doc and "billed" in doc, doc
    assert "≈" not in doc and "notional" not in doc, doc
    print("  ok  MCP get_session_summary: list / billed / basis / both completeness flags")


def _script_env(db: str, billing: str | None) -> dict:
    """Environment for running a report script over `db` with config.toml = `billing`,
    everything else in a private temp HOME."""
    home = Path(tempfile.mkdtemp())
    (home / ".session-browser").mkdir()
    env = _cost_pass_env(home, billing or "")
    env["SB_DB"] = db
    return env


def _run_script(name: str, db: str, billing: str | None, *args) -> subprocess.CompletedProcess:
    p = subprocess.run([sys.executable, str(_REPO / "scripts" / f"{name}.py"), *args],
                       env=_script_env(db, billing), cwd=_REPO, capture_output=True, text=True,
                       timeout=120)
    assert p.returncode == 0, (name, p.returncode, p.stderr[-800:])
    return p


def _this_month_db() -> tuple[str, str]:
    """Claude (subscription) worth 50.0 at list price and OpenCode (api/source) with a
    recorded 2.5 on a model with no list price, both today (UTC); and one Claude event
    last year, outside this month. Returns (db, today 'YYYY-MM-DD')."""
    now = datetime.now(timezone.utc)
    ts = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    db = _usage_db([("c1", "claude", ts.replace("Z", ".000Z"), "a"),
                    ("o1", "opencode", ts.replace("Z", ".000Z"), "b")],
                   [_ue("c-now", "c1", "claude", ts, list_usd=50.0, output_tokens=3,
                        cache_read_tokens=40),
                    _ue("c-old", "c1", "claude", f"{now.year - 1}-01-15T10:00:00Z", list_usd=7.0,
                        output_tokens=1),
                    _ue("o-now", "o1", "opencode", ts, model="portkey/glm-5.1", source_usd=2.5,
                        output_tokens=2)])
    return db, now.strftime("%Y-%m-%d")


def test_report_data_separates_billed_from_list():
    db, _ = _this_month_db()
    rep = json.loads(_run_script("report-data", db, _OLD_FLAT, "--window", "this-month").stdout)
    st = rep["stats"]
    for gone in ("cost_usd", "cost_is_notional"):
        assert gone not in st, st
    assert (st["list_usd"], st["billed_usd"], st["subscription_usd"],
            st["subscription_usd_complete"]) == (50.0, 2.5, 100, True), st
    assert _s5(st["subscriptions"]) == [{"plan": "Claude Max 5x", "monthly_usd": 100,
                                    "sources": ["claude"], "assumed": False, "list_usd": 50.0}], st
    assert (st["incomplete_sessions"], st["billed_incomplete_sessions"], st["legacy_sessions"]) == (
        1, 0, 0), st
    # All time: last year's Claude event too, and its month's fee.
    st = json.loads(_run_script("report-data", db, _OLD_FLAT, "--window", "all").stdout)["stats"]
    assert (st["list_usd"], st["billed_usd"], st["subscription_usd"]) == (57.0, 2.5, 200), st
    # Nothing metered: billed is null, never 0.
    sub = _usage_db([("c1", "claude", "2026-06-01T10:00:00.000Z", "a")],
                    [_ue("c-e", "c1", "claude", "2026-06-01T10:00:00Z", list_usd=3.0, output_tokens=1)])
    st = json.loads(_run_script("report-data", sub, _OLD_FLAT, "--from", "2026-06-01",
                                "--to", "2026-06-30").stdout)["stats"]
    assert (st["list_usd"], st["billed_usd"]) == (3.0, None), st
    print("  ok  report-data: list value, billed (null when nothing metered), subscriptions, "
          "incomplete counts")


def _stats_columns(out: str, label: str) -> tuple[str, str]:
    """(list, billed) — the last two columns of the stats-report line starting `label`
    (columns are separated by two or more spaces; "≥ $50.00" is one column)."""
    import re
    line = next(ln for ln in out.splitlines() if ln.strip().startswith(label))
    return tuple(re.split(r"\s{2,}", line.strip())[-2:])


def test_stats_report_prints_list_and_billed_columns():
    db, _ = _this_month_db()
    out = _run_script("stats-report", db, _OLD_FLAT).stdout
    assert "≈" not in out and "notional" not in out, out
    assert _stats_columns(out, "this month") == ("≥ $50.00", "$2.50"), out
    assert _stats_columns(out, "all") == ("≥ $57.00", "$2.50"), out
    assert "list" in out and "billed" in out, out
    by_cli = out[out.index("By CLI"):]
    assert _stats_columns(by_cli, "claude") == ("$57.00", "—"), by_cli
    assert _stats_columns(by_cli, "opencode") == ("unpriced", "$2.50"), by_cli
    billing = out[out.index("Billing"):]
    assert "claude     subscription · Claude Max 5x $100/mo" in billing, billing
    assert "opencode   api" in billing and "Claude Max" not in billing.split("opencode")[1].split("\n")[0], billing
    assert "Subscriptions this month: $100 (Claude Max 5x $100/mo)" in out, out
    # The example's default plan, never set by the user, is marked as such.
    out = _run_script("stats-report", db, None).stdout
    assert "claude     subscription · Claude Max 5x $100/mo (default)" in out, out
    # A plan that resolves empty never prints as an empty name.
    out = _run_script("stats-report", db, '[billing]\nplan = ""\nmonthly_usd = 5\n').stdout
    assert "(unnamed plan) $5/mo" in out and "·  $5" not in out, out
    print("  ok  stats-report: list and billed columns (— for none), billing per CLI, "
          "(default) marked")


def test_three_month_totals_agree():
    """The Usage tab's month, `sb stats`' this-month line and report-data's this-month
    window are the same numbers."""
    db, _ = _this_month_db()
    ui = _usage_get(db, now=datetime.now(timezone.utc).isoformat())["month"]
    st = json.loads(_run_script("report-data", db, _OLD_FLAT, "--window", "this-month").stdout)["stats"]
    out = _run_script("stats-report", db, _OLD_FLAT).stdout
    assert (ui["list_usd"], ui["billed_usd"], ui["subscription_usd"]) == (
        st["list_usd"], st["billed_usd"], st["subscription_usd"]) == (50.0, 2.5, 100), (ui, st)
    assert _stats_columns(out, "this month") == ("≥ $50.00", "$2.50"), out
    assert (ui["incomplete_sessions"], ui["billed_incomplete_sessions"]) == (
        st["incomplete_sessions"], st["billed_incomplete_sessions"]) == (1, 0), (ui, st)
    assert ui["subscriptions"] == st["subscriptions"], (ui, st)
    print("  ok  month totals: Usage tab = sb stats = report-data")


def test_no_approx_sign_in_ui_or_reports():
    files = ["session-ui/static/index.html", "session-ui/app.py", "scripts/stats-report.py",
             "scripts/report-data.py", "skills/work-journal/templates/timeline.html",
             "skills/work-journal/SKILL.md", "skills/work-journal/references/report-style.md",
             "mcp/session-memory/server.py", "usage_report.py", "sbconfig.py", "costs.py",
             "scripts/compute-costs.py", "scripts/migrate-db.py", "config.toml.example",
             "README.md", *(str(p.relative_to(_REPO)) for p in (_REPO / "docs").glob("*.md"))]
    for f in files:
        assert "≈" not in (_REPO / f).read_text(), f
    for f in ("README.md", "docs/ARCHITECTURE.md", "docs/GLOSSARY.md", "docs/SETUP.md"):
        text = (_REPO / f).read_text()
        assert "notional" not in text.lower() and "DISPLAY_COST" not in text, f
    print("  ok  no ≈ in the UI, the API, the MCP server, the reports, the skill or the docs")


def test_work_journal_skill_names_the_money_honestly():
    skill = (_REPO / "skills" / "work-journal" / "SKILL.md").read_text()
    for needle in ("value at API list price", "billed_usd", "subscription_usd", "list_usd"):
        assert needle in skill, needle
    assert "spent" in skill and "notional" not in skill and "cost_usd" not in skill, skill
    tpl = (_REPO / "skills" / "work-journal" / "templates" / "timeline.html").read_text()
    assert "cost_usd" not in tpl and "cost_is_notional" not in tpl, "template reads old keys"
    for key in ("st.list_usd", "st.billed_usd", "st.subscription_usd"):
        assert key in tpl, key
    print("  ok  work-journal skill and timeline: list value is never called spending")



def test_demo_seeds_usage_events_with_a_mix_of_bases():
    """`sb demo` seeds usage events and rolls them up, so the Usage tab and the cards show
    the real cost display: a Claude session with a subagent's events, an OpenCode session
    on a model with no list price, Codex, Copilot with premium requests, and one legacy
    archived session with no events. Every row with a cost has a basis, and the demo
    database is the only registry it opens."""
    home = Path(tempfile.mkdtemp())
    probe = (
        "import importlib.util, json, sqlite3, sys\n"
        f"sys.path.insert(0, {str(_REPO)!r})\n"
        "sys.argv = ['demo.py']\n"
        f"spec = importlib.util.spec_from_file_location('demo', {str(_REPO / 'scripts' / 'demo.py')!r})\n"
        "demo = importlib.util.module_from_spec(spec); spec.loader.exec_module(demo)\n"
        "import sbconfig\n"
        "demo.seed()\n"
        "sys.path.insert(0, " + repr(str(_REPO / "session-ui")) + ")\n"
        "import app\n"
        "c = app.app.test_client()\n"
        "con = sqlite3.connect(str(demo._DB)); con.row_factory = sqlite3.Row\n"
        "print(json.dumps({'db': str(sbconfig.DB_PATH), 'demo_db': str(demo._DB),\n"
        "  'rows': [dict(r) for r in con.execute('SELECT session_id, cli_source, archived, cost_usd, "
        "cost_billed_usd, cost_basis, cost_complete, billed_complete, premium_requests, "
        "(SELECT COUNT(*) FROM usage_events e WHERE e.session_id = s.session_id) AS events, "
        "(SELECT COUNT(*) FROM usage_events e WHERE e.session_id = s.session_id AND e.is_subagent) "
        "AS subagent FROM sessions s')],\n"
        "  'usage': c.get('/api/stats/timeseries').get_json(),\n"
        "  'cards': [s['cost'] for s in c.get('/api/sessions').get_json()] + "
        "[s['cost'] for s in c.get('/api/sessions?state=archived').get_json()]}))\n")
    env = {k: v for k, v in os.environ.items() if k not in ("SB_DB", "SB_CONFIG")}
    env["HOME"] = str(home)
    p = subprocess.run([sys.executable, "-c", probe], env=env, cwd=_REPO, capture_output=True,
                       text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-1500:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["db"] == out["demo_db"] and str(home) not in out["db"], out["db"]
    assert not (home / ".session-browser" / "registry.db").exists()
    rows = {r["session_id"]: r for r in out["rows"]}
    assert all(r["cost_basis"] for r in rows.values() if r["cost_usd"] is not None
               or r["cost_billed_usd"] is not None), rows
    by = lambda src: [r for r in rows.values() if r["cli_source"] == src]  # noqa: E731
    assert any(r["subagent"] for r in by("claude")) and all(
        r["cost_basis"] == "subscription" for r in by("claude") if r["events"]), by("claude")
    oc = by("opencode")[0]
    assert (oc["cost_basis"], oc["cost_usd"], oc["cost_billed_usd"], oc["billed_complete"]) == (
        "source", None, 0.31, 1), oc
    assert all(r["premium_requests"] for r in by("copilot")), by("copilot")
    assert any(r["events"] for r in by("codex")), by("codex")
    legacy = [r for r in rows.values() if r["cost_basis"] == "legacy"]
    assert len(legacy) == 1 and legacy[0]["archived"] and legacy[0]["events"] == 0, legacy
    u = out["usage"]
    assert u["error"] is None and u["coverage"]["legacy"] == 1, u["coverage"]
    assert {r["source"] for r in u["by_source"]} == {"claude", "codex", "copilot", "opencode"}, u
    assert u["month"]["subscriptions"] and u["month"]["subscriptions"][0]["assumed"] is True, u["month"]
    labels = sorted({usage_report.cost_label(c)[0].split(" ", 1)[-1] for c in out["cards"]})
    assert {"at API list price", "billed", "(old method)"} <= set(labels), labels
    assert all(usage_report.cost_label(c)[0] for c in out["cards"]), out["cards"]
    print("  ok  sb demo: usage events with a subagent, gateway, Copilot premium requests and "
          "a legacy row; only the demo registry is opened")


def test_usage_tab_uses_only_classes_the_vendored_stylesheet_has():
    """session-ui/static/tailwind.css is a vendored subset with no build step: a class the
    Usage tab or the cards use that is not in it silently does nothing."""
    import re
    css = (_REPO / "session-ui" / "static" / "tailwind.css").read_text()
    src = "\n".join(_js_function_source(n) for n in (
        "costHtml", "barRows", "sourceRow", "renderStats", "statTile", "heatmap"))
    used = set()
    for group in re.findall(r'class="([^"$]*)"', src) + re.findall(r"p\('([^']*)'\)", src) + \
            re.findall(r"'(text-[a-z]+-\d+)'", src):
        used.update(group.split())
    used -= {"hm"}
    missing = [c for c in sorted(used) if "." + re.sub(r"([:/.\[\]])", r"\\\1", c) not in css]
    assert not missing, missing
    print("  ok  Usage tab and cards: every class exists in the vendored tailwind.css")



# --- Task 10, fix round 1 ---
def _strip_tags(html: str) -> str:
    import html as _html
    import re
    return _html.unescape(re.sub(r"<[^>]+>", "", html))


# The keys of `month` and of a subscription as Task 10 first pinned them; the later keys
# (incomplete counts, months, fee_total) are pinned by the fix-round-1 tests.
_OLD_SUB_KEYS = ("plan", "monthly_usd", "sources", "assumed", "list_usd")


def _s5(subs):
    return [{k: x[k] for k in _OLD_SUB_KEYS} for x in subs]


def _m5(m):
    return {**{k: m[k] for k in ("list_usd", "billed_usd", "subscription_usd",
                                 "subscription_usd_complete")}, "subscriptions": _s5(m["subscriptions"])}


def test_money_under_a_cent_reads_less_than_a_cent():
    assert [usage_report.usd(v) for v in (None, 0, 0.0, 0.004, 0.0049, 0.005, 0.0185, 171.4)] == [
        "—", "$0.00", "$0.00", "<$0.01", "<$0.01", "$0.01", "$0.02", "$171"]
    got = _node("console.log(JSON.stringify([null, 0, 0.004, 0.0049, 0.005, 0.0185, 171.4].map(usd)));")
    if got is not None:
        assert got == ["—", "$0.00", "<$0.01", "<$0.01", "$0.01", "$0.02", "$171"], got
    stats = _load_script("stats-report")
    assert [stats._usd(v) for v in (None, 0.0, 0.004, 1234.5)] == ["—", "$0.00", "<$0.01", "$1,234.50"]
    assert stats._usd(0.004, lower=True) == "≥ <$0.01" and stats._usd(None, lower=True) == "—"
    tl = _timeline_moneyTiles({"billed_usd": 0.004, "list_usd": 0.0, "subscriptions": []})
    if tl is not None:
        assert ["<$0.01", "spent (metered)"] in tl and ["$0.00", "value at API list price"] in tl, tl
    print("  ok  money: 0 < v < 0.005 reads <$0.01 everywhere; 0 is $0.00; null is —")


def _timeline_moneyTiles(st):
    """moneyTiles(st) from the work-journal timeline template, run under node."""
    if not shutil.which("node"):
        return None
    html = (_REPO / "skills" / "work-journal" / "templates" / "timeline.html").read_text()

    def fn(name):
        start = html.index(f"function {name}(")
        depth = 0
        for i in range(start, len(html)):
            depth += {"{": 1, "}": -1}.get(html[i], 0)
            if html[i] == "}" and depth == 0:
                return html[start:i + 1]
    driver = fn("usdText") + "\n" + fn("moneyTiles") + (
        f"\nconsole.log(JSON.stringify(moneyTiles({json.dumps(st)})));")
    f = Path(tempfile.mkdtemp()) / "t.js"
    f.write_text(driver)
    p = subprocess.run(["node", str(f)], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    return json.loads(p.stdout.strip().splitlines()[-1])


_SUB = {"plan": "Claude Max 5x", "monthly_usd": 100, "sources": ["claude"], "assumed": False,
        "list_usd": 171.404848, "incomplete_sessions": 0, "months": 1, "fee_total": 100}


def _month(subs, **kw):
    base = {"list_usd": None, "billed_usd": None, "subscription_usd": 0,
            "subscription_usd_complete": True, "subscriptions": subs, "incomplete_sessions": 0,
            "billed_incomplete_sessions": 0}
    return {**base, **kw}


def test_headline_puts_the_multiple_inside_each_subscription():
    cases = {
        "owner": _month([_SUB], list_usd=176.4, subscription_usd=100),
        "two": _month([{**_SUB, "plan": "ChatGPT Plus", "monthly_usd": 20, "fee_total": 20,
                        "sources": ["codex"], "list_usd": 500.0},
                       {**_SUB, "monthly_usd": 100, "list_usd": 10.0}], subscription_usd=120),
        "tiny": _month([{**_SUB, "list_usd": 1.0}], subscription_usd=100),
        "assumed": _month([{**_SUB, "assumed": True, "list_usd": 3.0}], subscription_usd=None,
                          assumed_subscriptions=1),
        "mixed": _month([{**_SUB, "plan": "ChatGPT Business", "monthly_usd": 30, "fee_total": 30,
                          "sources": ["codex"], "list_usd": 2.0},
                         {**_SUB, "assumed": True, "list_usd": 2.0}], subscription_usd=30,
                        assumed_subscriptions=1, billed_usd=0.133),
        "same name": _month([{**_SUB, "list_usd": 1.0},
                             {**_SUB, "monthly_usd": 30, "fee_total": 30, "sources": ["codex"],
                              "list_usd": None}], subscription_usd=130),
        "no fee": _month([{**_SUB, "plan": "", "monthly_usd": None, "fee_total": None,
                           "list_usd": None}], subscription_usd=0, subscription_usd_complete=False,
                         billed_usd=0.0),
    }
    got = _node("console.log(JSON.stringify(Object.fromEntries(Object.entries(DATA).map("
                "([k, m]) => [k, usageHeadline(m)]))));", cases)
    if got is None:
        print("  --  node not installed: headline check skipped")
        return
    h = {k: [_strip_tags(x) for x in v] for k, v in got.items()}
    assert h["owner"] == ["Subscriptions: $100 this month (Claude Max 5x $100/mo · $171 of work at "
                          "list price (1.7×)). The same work at API list price: $171."], h["owner"]
    assert h["two"] == ["Subscriptions: $120 this month (ChatGPT Plus $20/mo · $500 of work at list "
                        "price (25.0×), Claude Max 5x $100/mo · $10.00 of work at list price (0.1×)). "
                        "The same work at API list price: $510."], h["two"]
    assert h["tiny"][0].startswith("Subscriptions: $100 this month (Claude Max 5x $100/mo · $1.00 "
                                   "of work at list price (<0.1×))."), h["tiny"]
    assert h["assumed"] == [
        "Subscriptions: a default plan not confirmed this month (Claude Max 5x $100/mo (default — "
        "set your plan in config.toml) · $3.00 of work at list price). The same work at API list "
        "price: $3.00."], h["assumed"]
    assert h["mixed"] == [
        "Subscriptions: $30 + a default plan not confirmed this month (ChatGPT Business $30/mo · "
        "$2.00 of work at list price (0.1×), Claude Max 5x $100/mo (default — set your plan in "
        "config.toml) · $2.00 of work at list price). The same work at API list price: $4.00.",
        "Metered spend this month: $0.13."], h["mixed"]
    assert h["same name"] == [
        "Subscriptions: $130 this month (Claude Max 5x $100/mo (claude) · $1.00 of work at list "
        "price (<0.1×), Claude Max 5x $30/mo (codex)). The same work at API list price: $1.00."], h
    assert h["no fee"] == [
        "Subscriptions: fee not set this month ((unnamed plan) — fee not set). The same "
        "work at API list price: —.", "Metered spend this month: $0.00."], h["no fee"]
    print("  ok  headline: the multiple is each subscription's own; default plans not summed as spent")


def test_month_lower_bounds_are_marked():
    note = "1 session(s) this month have usage that could not be priced."
    billed_note = "1 session(s) this month have a billed figure that is incomplete."
    clean = _month([_SUB], list_usd=171.4, billed_usd=2.5, subscription_usd=100)
    part = _month([{**_SUB, "incomplete_sessions": 1}], list_usd=171.4, billed_usd=2.5,
                  subscription_usd=100, incomplete_sessions=1, billed_incomplete_sessions=1)
    usage = {"per_day": [], "by_model": [], "by_project": [], "by_source": [], "billing_errors": [],
             "coverage": {"sessions": 1, "priced": 1, "incomplete": 1, "legacy": 0,
                          "billed_incomplete": 1, "price_version": "v", "unpriced_models": [],
                          "zero_source_cost": []}, "error": None}
    got = _node("""
const out = {};
for (const [k, m] of Object.entries(DATA.months)) {
  const view = {innerHTML: ''};
  globalThis.$ = () => view;
  globalThis.fetchJson = async () => ({...DATA.usage, month: m});
  await renderStats();
  out[k] = {head: usageHeadline(m), page: view.innerHTML};
}
console.log(JSON.stringify(out));""", {"months": {"clean": clean, "part": part}, "usage": usage})
    if got is None:
        print("  --  node not installed: lower-bound check skipped")
        return
    c, p = got["clean"], got["part"]
    assert [_strip_tags(x) for x in c["head"]][1] == "Metered spend this month: $2.50.", c["head"]
    assert "≥" not in _strip_tags(c["page"]) and ">$171<" in c["page"], c["page"][:600]
    heads = [_strip_tags(x) for x in p["head"]]
    assert heads[0].endswith("The same work at API list price: ≥ $171."), heads
    assert "· ≥ $171 of work at list price (≥ 1.7×)" in heads[0], heads
    assert heads[1] == "Metered spend this month: ≥ $2.50.", heads
    assert p["head"][0].count(f'title="{note}"') == 1, p["head"]
    # The metered figure's tooltip is the billed reason, never the list one.
    assert p["head"][1].count(f'title="{billed_note}"') == 1 and note not in p["head"][1], p["head"]
    assert ">≥ $171<" in p["page"] and f'title="{note}"' in p["page"], p["page"][:900]
    # sb stats: the same marks on the window lines, and the note.
    db, _ = _this_month_db()
    out = _run_script("stats-report", db, _OLD_FLAT).stdout
    assert _stats_columns(out, "this month") == ("≥ $50.00", "$2.50"), out
    assert "  ≥ 1 session(s) this month have usage that could not be priced." in out, out
    # A clean month: exact figures, no mark, no note.
    clean = _usage_db([("c1", "claude", "2026-06-01T10:00:00.000Z", "a")],
                      [_ue("c-e", "c1", "claude", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                           list_usd=3.0, output_tokens=1)])
    out = _run_script("stats-report", clean, _OLD_FLAT).stdout
    assert _stats_columns(out, "this month") == ("$3.00", "—") and "≥" not in out, out
    print("  ok  lower bounds: ≥ on the month's list / billed figures with a note; clean month exact")


def test_month_carries_its_incomplete_counts_and_fee_totals():
    db, _ = _this_month_db()
    m = _usage_get(db, now=datetime.now(timezone.utc).isoformat())["month"]
    assert (m["incomplete_sessions"], m["billed_incomplete_sessions"]) == (1, 0), m
    assert m["subscriptions"] == [{"plan": "Claude Max 5x", "monthly_usd": 100, "sources": ["claude"],
                                   "assumed": False, "list_usd": 50.0, "incomplete_sessions": 0,
                                   "uncounted_sessions": 0, "months": 1, "fee_total": 100}], m
    # A partial billed figure is counted only for a basis that has one ('source', 'list-price').
    part = _usage_db([("o1", "opencode", "2026-11-10T18:00:00.000Z", "a"),
                      ("lg", "claude", "2026-11-10T18:00:00.000Z", "a")],
                     [_ue("o1-a", "o1", "opencode", "2026-11-05T10:00:00Z", model="portkey/glm-5.1",
                          source_usd=0.1, output_tokens=1),
                      _ue("o1-b", "o1", "opencode", "2026-11-05T10:00:00Z", model="portkey/glm-5.1",
                          source_usd=None, output_tokens=1),
                      _ue("lg-e", "lg", "claude", "2026-11-05T10:00:00Z", list_usd=1.0, output_tokens=1)])
    c = sqlite3.connect(part)
    c.execute("UPDATE sessions SET cost_basis='legacy', cost_complete=0, billed_complete=0 "
              "WHERE session_id='lg'")
    c.commit()
    c.close()
    d = _usage_get(part)
    assert d["month"]["billed_incomplete_sessions"] == 1, d["month"]
    assert d["coverage"]["billed_incomplete"] == 1, d["coverage"]
    print("  ok  month: its own incomplete counts; a subscription's months and fee_total")


def test_a_fee_is_counted_per_month_and_reconciles():
    db = _month_db()
    conn = indexer.connect(db)
    try:
        two = _with_billing(_OLD_FLAT, lambda: usage_report.window(conn, "2026-10-01", "2026-12-01"))
    finally:
        conn.close()
    (sub,) = two["subscriptions"]
    assert (sub["months"], sub["fee_total"], two["subscription_usd"]) == (2, 200, 200), two
    assert two["subscription_usd"] == sum(s["fee_total"] for s in two["subscriptions"]
                                          if s["fee_total"] is not None)
    print("  ok  multi-month window: months and fee_total per subscription add up to the total")


def test_stats_report_does_not_add_a_default_plan_as_spent():
    db, _ = _this_month_db()
    out = _run_script("stats-report", db, None).stdout
    assert "Subscriptions this month: a default plan not confirmed (Claude Max 5x $100/mo (default))" in out, out
    out = _run_script("stats-report", db, '[billing.claude]\nplan = "Pro"\nmonthly_usd = 20\n').stdout
    assert "Subscriptions this month: $20 (Pro $20/mo)" in out, out
    print("  ok  sb stats: a default plan is listed, never added to the total as spent")


def test_usage_tiles_name_their_period_and_zero_cost_names_the_source():
    cov = {"sessions": 3, "priced": 3, "incomplete": 0, "legacy": 0, "billed_incomplete": 0,
           "price_version": "v", "unpriced_models": [],
           "zero_source_cost": [{"source": "opencode", "model": "ollama/q", "events": 3},
                                {"source": "<b>x</b>", "model": "m", "events": 1}]}
    usage = {"per_day": [], "by_model": [], "by_project": [], "billing_errors": [], "coverage": cov,
             "error": None, "month": _month([], list_usd=1.0),
             "by_source": [{"source": "opencode", "sessions": 1, "work_tokens": 5,
                            "cache_read_tokens": 0, "list_usd": None, "billed_usd": 0.0,
                            "premium_requests": None,
                            "billing": {"mode": "api", "plan": "P" * 300, "monthly_usd": None}}]}
    got = _node("""
const view = {innerHTML: ''};
globalThis.$ = () => view;
globalThis.fetchJson = async () => DATA;
renderStats().then(() => console.log(JSON.stringify({page: view.innerHTML, cov: coverageLines(DATA.coverage)})));""", usage)
    if got is None:
        print("  --  node not installed: tile check skipped")
        return
    text = _strip_tags(got["page"])
    for cap in ("sessions in the totals", "work tokens, all time", "tokens read from cache, all time",
                "this month at API list price"):
        assert cap in text, cap
    assert got["cov"][1:] == ["Recorded at $0 by OpenCode: ollama/q (3)",
                              "Recorded at $0 by &lt;b&gt;x&lt;/b&gt;: m (1)"], got["cov"]
    row = got["page"][got["page"].index("per use"):]
    assert 'class="truncate' in got["page"] and 'title="per use · ' + "P" * 300 in got["page"], row[:200]
    print("  ok  Usage tab: tiles say all time / this month; $0 note names its CLI; long rows truncate")


def test_report_data_counts_sessions_with_usage_over_utc_instants():
    """A session that started on the last local day of the previous month and has usage this
    month is in sessions_with_usage, and its money is counted; the JSON states the UTC instants."""
    from datetime import date as _date, timezone as _tz
    rd = _load_script("report-data")
    db = _usage_db([("late", "claude", "2026-11-03T10:00:00.000Z", "a")],
                   [_ue("late-e", "late", "claude", "2026-11-02T10:00:00Z", list_usd=4.0, output_tokens=1),
                    _ue("late-o", "late", "claude", "2026-10-31T23:00:00Z", list_usd=9.0, output_tokens=1)])
    c = sqlite3.connect(db)
    c.execute("UPDATE sessions SET start_time='2026-10-31T22:00:00.000Z'")
    c.commit()
    c.close()
    conn = indexer.connect(db)
    try:
        rep = _with_billing(_OLD_FLAT, lambda: rd.build_report(
            conn, _date(2026, 11, 1), _date(2026, 11, 30), "November", tz=_tz.utc,
            today=_date(2026, 12, 3)))
        # The same dates in UTC+2: local 1 November starts at 22:00 UTC on 31 October.
        plus2 = _with_billing(_OLD_FLAT, lambda: rd.build_report(
            conn, _date(2026, 11, 1), _date(2026, 11, 30), "November",
            tz=_tz(timedelta(hours=2)), today=_date(2026, 12, 3)))
    finally:
        conn.close()
    st = rep["stats"]
    assert (st["sessions"], st["sessions_with_usage"], st["list_usd"]) == (0, 1, 4.0), st
    assert rep["usage_window_utc"] == {"from": "2026-11-01T00:00:00Z", "to": "2026-12-01T00:00:00Z"}, rep
    st = plus2["stats"]
    assert (st["sessions"], st["sessions_with_usage"], st["list_usd"]) == (1, 1, 13.0), st
    assert plus2["usage_window_utc"] == {"from": "2026-10-31T22:00:00Z", "to": "2026-11-30T22:00:00Z"}
    # Both events fall in local November: one month of the fee, not two.
    assert (st["subscription_usd"], [x["months"] for x in st["subscriptions"]]) == (100, [1]), st
    skill = (_REPO / "skills" / "work-journal" / "SKILL.md").read_text()
    assert "sessions_with_usage" in skill and "usage_window_utc" in skill, skill
    print("  ok  report-data: sessions_with_usage and money over the window's UTC instants")


def test_timeline_marks_bounds_and_never_counts_a_default_fee_as_spent():
    st = {"billed_usd": 2.5, "billed_incomplete_sessions": 1, "list_usd": 50.0,
          "incomplete_sessions": 2, "subscription_usd": 30, "subscription_usd_complete": True,
          "sessions_with_usage": 3,
          "subscriptions": [{"plan": "ChatGPT Business", "monthly_usd": 30, "assumed": False,
                             "months": 1, "fee_total": 30, "sources": ["codex"]},
                            {"plan": "Claude Max 5x", "monthly_usd": 100, "assumed": True,
                             "months": 1, "fee_total": 100, "sources": ["claude"]}]}
    tiles = _timeline_moneyTiles(st)
    if tiles is None:
        print("  --  node not installed: timeline check skipped")
        return
    assert ["≥ $2.50", "spent (metered)"] in tiles, tiles
    assert ["≥ $50.00", "value at API list price"] in tiles, tiles
    assert ["$30.00", "subscription fees"] in tiles, tiles
    assert ["$100.00", "Claude Max 5x (a default plan, not confirmed — not counted as spent)"] in tiles, tiles
    assert not any(t[0] == "$130.00" for t in tiles), tiles
    skill = (_REPO / "skills" / "work-journal" / "SKILL.md").read_text()
    assert "assumed" in skill and "never state" in skill.lower(), skill
    print("  ok  timeline: ≥ on partial figures; a default plan's fee listed apart, never as spent")


def test_bridges_are_written_beside_the_active_registry():
    """sbconfig.bridges_dir() is resolved per call from the registry in use (SB_DB, or the
    connection's own file); the app writes a bridge beside the registry its connection
    has open, whatever sbconfig's import-time DB_PATH is."""
    home = Path(tempfile.mkdtemp())
    reg = Path(tempfile.mkdtemp()) / "demo" / "registry.db"
    reg.parent.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in ("SB_CONFIG",)}
    env.update({"HOME": str(home), "SB_DB": str(reg)})
    p = subprocess.run([sys.executable, "-c", "import sbconfig; print(sbconfig.bridges_dir())"],
                       cwd=_REPO, env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and p.stdout.strip() == str(reg.parent / "bridges"), p.stdout + p.stderr
    # A registry still at the legacy ~/.claude location keeps them out of ~/.claude.
    assert sbconfig.bridges_dir(sbconfig._OLD_DB) == sbconfig._NEW_DB.parent / "bridges"
    assert not hasattr(sbconfig, "BRIDGES_DIR"), "a module constant frozen at import"
    db = _usage_db([("s1", "claude", "2026-11-10T18:00:00.000Z", "a")], [])
    spec = _ilu.spec_from_file_location("sb_app_br", _REPO / "session-ui" / "app.py")
    app = _ilu.module_from_spec(spec)
    spec.loader.exec_module(app)
    conn = indexer.connect(db)
    try:
        out = app._build_bridge(conn, "s1", "codex")
    finally:
        conn.close()
    assert Path(out["path"]).parent == Path(db).parent / "bridges" and Path(out["path"]).exists()
    demo = (_REPO / "scripts" / "demo.py").read_text()
    assert "~/.session-browser/bridges" not in demo, "demo docstring still sends bridges home"
    print("  ok  bridges: written beside the active registry (the demo's stay in its sandbox)")


def _in_zone(tz: str, db: str, body: str) -> dict:
    """Run `body` (Python; prints one JSON line) in a process whose local zone is `tz`,
    with report-data loaded as `rd`, its registry `db` and billing = _OLD_FLAT."""
    code = ("import importlib.util, json, sys\n"
            f"sys.path.insert(0, {str(_REPO)!r})\n"
            f"spec = importlib.util.spec_from_file_location('rd', {str(_REPO / 'scripts' / 'report-data.py')!r})\n"
            "rd = importlib.util.module_from_spec(spec); spec.loader.exec_module(rd)\n"
            "import indexer\nfrom datetime import date\n"
            f"conn = indexer.connect({db!r})\n" + body)
    env = _script_env(db, _OLD_FLAT)
    env["TZ"] = tz
    p = subprocess.run([sys.executable, "-c", code], env=env, cwd=_REPO, capture_output=True,
                       text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-1500:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_local_window_counts_a_fee_once_in_its_own_zone():
    """Asia/Kolkata (UTC+5:30), this month: an event at 2026-11-30T20:00Z is local 1
    December. With the 2 December event it is ONE local month of the fee, not two."""
    db = _usage_db([("k1", "claude", "2026-12-02T10:00:00.000Z", "a")],
                   [_ue("k-a", "k1", "claude", "2026-11-30T20:00:00Z", list_usd=1.0, output_tokens=1),
                    _ue("k-b", "k1", "claude", "2026-12-02T10:00:00Z", list_usd=2.0, output_tokens=1)])
    rep = _in_zone("Asia/Kolkata", db, (
        "r = rd.build_report(conn, date(2026, 12, 1), date(2026, 12, 31), 'Dec', today=date(2026, 12, 3))\n"
        "print(json.dumps({'w': r['usage_window_utc'], 'st': r['stats']}))"))
    st = rep["st"]
    assert rep["w"] == {"from": "2026-11-30T18:30:00Z", "to": None}, rep["w"]
    assert (st["list_usd"], st["subscription_usd"]) == (3.0, 100), st
    assert [(x["months"], x["fee_total"]) for x in st["subscriptions"]] == [(1, 100)], st
    print("  ok  local window: a fee's months are counted in the window's own zone (Kolkata: 1)")


def test_local_window_bounds_follow_daylight_saving_on_their_own_date():
    """Europe/London, an August window run in December: 1 August starts at 23:00Z on 31
    July (BST), not 00:00Z; a session starting 00:30 BST on 1 August is in the window both
    as a started session and as one with usage, and its money counts."""
    db = _usage_db([("b1", "claude", "2026-07-31T23:40:00.000Z", "a")],
                   [_ue("b-e", "b1", "claude", "2026-07-31T23:30:00Z", list_usd=5.0, output_tokens=1),
                    _ue("b-x", "b1", "claude", "2026-07-31T22:30:00Z", list_usd=7.0, output_tokens=1)])
    c = sqlite3.connect(db)
    c.execute("UPDATE sessions SET start_time = '2026-07-31T23:30:00.000Z'")
    c.commit()
    c.close()
    rep = _in_zone("Europe/London", db, (
        "r = rd.build_report(conn, date(2026, 8, 1), date(2026, 8, 31), 'Aug', today=date(2026, 12, 3))\n"
        "print(json.dumps({'w': r['usage_window_utc'], 'st': r['stats']}))"))
    st = rep["st"]
    assert rep["w"] == {"from": "2026-07-31T23:00:00Z", "to": "2026-08-31T23:00:00Z"}, rep["w"]
    assert (st["sessions"], st["sessions_with_usage"], st["list_usd"]) == (1, 1, 5.0), st
    assert [(x["months"], x["fee_total"]) for x in st["subscriptions"]] == [(1, 100)], st
    skill = (_REPO / "skills" / "work-journal" / "SKILL.md").read_text()
    assert "local time" in skill and "UTC month" in skill, "SKILL.md: say the window is local"
    print("  ok  local window: each bound in the zone's offset on its own date (BST: 23:00Z)")


def test_money_text_is_escaped_where_it_reaches_html():
    m = _month([], list_usd=0.004, billed_usd=0.004, incomplete_sessions=1,
               billed_incomplete_sessions=1)
    sub = _month([{**_SUB, "list_usd": 0.004, "incomplete_sessions": 1}], subscription_usd=100)
    rows = [{"model": "m", "sessions": 1, "work_tokens": 5, "cache_read_tokens": 0,
             "list_usd": 0.004, "billed_usd": 0.004, "unpriced_events": 0, "unbilled_events": 0}]
    got = _node("console.log(JSON.stringify([usageHeadline(DATA.m), usageHeadline(DATA.sub), "
                "barRows(DATA.rows, 'model', true)]));", {"m": m, "sub": sub, "rows": rows})
    if got is None:
        print("  --  node not installed: escaping check skipped")
        return
    for html in (*got[0], *got[1], got[2]):
        assert "<$" not in html, html
    assert [_strip_tags(x) for x in got[0]] == ["Metered spend this month: ≥ <$0.01."], got[0]
    assert _strip_tags(got[1][0]).endswith("The same work at API list price: ≥ <$0.01."), got[1]
    assert "&lt;$0.01" in got[2], got[2]
    print("  ok  money text is escaped wherever it reaches innerHTML (<$0.01 included)")


def test_no_known_fee_reads_fee_not_set():
    m = _month([{**_SUB, "plan": "ChatGPT Plus", "monthly_usd": None, "fee_total": None,
                 "list_usd": None}], subscription_usd=0, subscription_usd_complete=False)
    part = _month([{**_SUB, "plan": "ChatGPT Plus", "monthly_usd": None, "fee_total": None,
                    "list_usd": None, "sources": ["codex"]},
                   {**_SUB, "monthly_usd": 30, "fee_total": 30}], subscription_usd=30,
                  subscription_usd_complete=False)
    got = _node("console.log(JSON.stringify([usageHeadline(DATA[0]), usageHeadline(DATA[1])]));", [m, part])
    if got is not None:
        assert _strip_tags(got[0][0]).startswith(
            "Subscriptions: fee not set this month (ChatGPT Plus — fee not set)."), got[0]
        assert _strip_tags(got[1][0]).startswith("Subscriptions: $30 (total incomplete) this month"), got[1]
    stats = _load_script("stats-report")
    assert stats.subscriptions_line(m) == (
        "  Subscriptions this month: fee not set (ChatGPT Plus — fee not set)"), stats.subscriptions_line(m)
    assert stats.subscriptions_line(part).startswith("  Subscriptions this month: $30 (total incomplete) (")
    print("  ok  no known fee: 'fee not set', never a $0 spend (UI and sb stats)")


def test_period_bound_follows_the_events_in_that_period():
    """The ≥ on a period's list figure comes from that period's own events: an unpriced
    event last month does not mark this month, an unpriced event this month does — even
    for a session the cost pass has not rolled up yet."""
    def month_of(events, rolled=True):
        db = _usage_db([("s1", "claude", "2026-11-20T10:00:00.000Z", "a")], events)
        if not rolled:
            c = sqlite3.connect(db)
            c.execute("UPDATE sessions SET cost_complete = NULL, cost_basis = NULL")
            c.commit()
            c.close()
        return _usage_get(db)["month"]
    priced_now = _ue("now", "s1", "claude", "2026-11-10T10:00:00Z", list_usd=2.0, output_tokens=1)
    unpriced_then = _ue("then", "s1", "claude", "2026-10-10T10:00:00Z", model="gpt-9-max", output_tokens=1)
    unpriced_now = _ue("now2", "s1", "claude", "2026-11-11T10:00:00Z", model="gpt-9-max", output_tokens=1)
    priced_then = _ue("then2", "s1", "claude", "2026-10-11T10:00:00Z", list_usd=2.0, output_tokens=1)
    m = month_of([priced_now, unpriced_then])
    assert (m["incomplete_sessions"], m["subscriptions"][0]["incomplete_sessions"]) == (0, 0), m
    m = month_of([priced_then, unpriced_now])
    assert (m["incomplete_sessions"], m["subscriptions"][0]["incomplete_sessions"]) == (1, 1), m
    m = month_of([priced_then, unpriced_now], rolled=False)
    assert m["incomplete_sessions"] == 1, m
    # A cause no event carries (events the extractor could not read) keeps the session flag.
    db = _usage_db([("s1", "claude", "2026-11-20T10:00:00.000Z", "a")], [priced_now])
    c = sqlite3.connect(db)
    c.execute("UPDATE sessions SET missing_events = 1, cost_complete = 0")
    c.commit()
    c.close()
    assert _usage_get(db)["month"]["incomplete_sessions"] == 1
    print("  ok  period ≥: from that period's own unpriced events (missing events: the session flag)")


def test_rows_mark_partial_and_unpriced_figures():
    """Office laptop: OpenCode's list figure leaves out the GLM usage (≥), its billed figure
    is whole; a model with no priced event reads 'unpriced', never '—'; a clean row is exact."""
    oc = {"o-gpt": ("portkey/gpt-5.4", 0.0412, 0.05), "o-glm": ("portkey/glm-5.1", 0.0185, None),
          "o-nr": ("portkey/glm-5.1", None, None)}
    db = _usage_db([*((sid, "opencode", "2026-11-12T18:00:00.000Z", "eval") for sid in oc),
                    ("c1", "claude", "2026-11-12T18:00:00.000Z", "api")],
                   [*(_ue(f"{sid}-e", sid, "opencode", "2026-11-12T10:00:00Z", model=m, source_usd=c,
                          list_usd=lp, output_tokens=9) for sid, (m, c, lp) in oc.items()),
                    _ue("c1-e", "c1", "claude", "2026-11-12T10:00:00Z", list_usd=2.0, output_tokens=5)])
    d = _usage_get(db)
    src = {r["source"]: r for r in d["by_source"]}
    assert (src["opencode"]["unpriced_events"], src["opencode"]["unbilled_events"]) == (2, 1), src
    assert (src["claude"]["unpriced_events"], src["claude"]["unbilled_events"]) == (0, 0), src
    glm = next(r for r in d["by_model"] if r["model"] == "portkey/glm-5.1")
    assert (glm["list_usd"], glm["unpriced_events"]) == (None, 2), glm
    got = _node("console.log(JSON.stringify({src: DATA.by_source.map(sourceRow), "
                "models: barRows(DATA.by_model, 'model', true)}));", d)
    if got is not None:
        rows = {r["source"]: _strip_tags(h) for r, h in zip(d["by_source"], got["src"])}
        assert "list ≥ $0.05 · billed ≥ $0.06" in rows["opencode"], rows["opencode"]
        assert "list $2.00 · billed —" in rows["claude"], rows["claude"]
        models = _strip_tags(got["models"])
        assert "unpriced" in models and "—\n" not in models.split("portkey/glm-5.1")[1][:80], models
    out = _run_script("stats-report", db, _OLD_FLAT).stdout
    by_cli = out[out.index("By CLI"):out.index("By project")]
    assert _stats_columns(by_cli, "opencode") == ("≥ $0.05", "≥ $0.06"), by_cli
    assert _stats_columns(by_cli, "claude") == ("$2.00", "—"), by_cli
    by_model = out[out.index("By model"):out.index("By CLI")]
    assert _stats_columns(by_model, "portkey/glm-5.1") == ("unpriced", "≥ $0.02"), by_model
    print("  ok  rows: ≥ when part of a row's usage has no price / no recorded cost; 'unpriced' "
          "when none has")


def test_money_formatters_agree_on_ties_and_the_hundred_edge():
    vals = [0, 0.004, 0.005, 0.125, 2.675, 99.99, 99.995, 99.999, 100, 100.5, 1234.5]
    py = [usage_report.usd(v) for v in vals]
    assert py == ["$0.00", "<$0.01", "$0.01", "$0.13", "$2.67", "$99.99", "$100", "$100", "$100",
                  "$101", "$1235"], py
    js = _node("console.log(JSON.stringify(DATA.map(usd)));", vals)
    if js is not None:
        assert js == py, (js, py)
    stats = _load_script("stats-report")
    assert [stats._usd(v) for v in (0.125, 2.675, 99.995, 1234.5)] == [
        "$0.13", "$2.67", "$100.00", "$1,234.50"]
    tl = _timeline_moneyTiles({"list_usd": 1234.5, "billed_usd": 0.125, "subscriptions": []})
    if tl is not None:
        assert ["$1,234.50", "value at API list price"] in tl and ["$0.13", "spent (metered)"] in tl, tl
    print("  ok  money formatters: half-up ties, whole dollars once rounded to 100, grouping")


def test_lower_bound_note_is_a_visible_line():
    usage = {"per_day": [], "by_model": [], "by_project": [], "by_source": [], "billing_errors": [],
             "coverage": {"sessions": 1, "priced": 1, "incomplete": 1, "legacy": 0,
                          "billed_incomplete": 0, "price_version": "v", "unpriced_models": [],
                          "zero_source_cost": []}, "error": None,
             "month": _month([], list_usd=5.0, billed_usd=1.0, incomplete_sessions=2,
                             billed_incomplete_sessions=1)}
    page = _node("""
const view = {innerHTML: ''};
globalThis.$ = () => view;
globalThis.fetchJson = async () => DATA;
renderStats().then(() => console.log(JSON.stringify(view.innerHTML)));""", usage)
    if page is None:
        print("  --  node not installed: note check skipped")
        return
    text = _strip_tags(page)
    assert "2 session(s) this month have usage that could not be priced." in text, text
    assert "1 session(s) this month have a billed figure that is incomplete." in text, text
    clean = _node("""
const view = {innerHTML: ''};
globalThis.$ = () => view;
globalThis.fetchJson = async () => DATA;
renderStats().then(() => console.log(JSON.stringify(view.innerHTML)));""",
                  {**usage, "month": _month([], list_usd=5.0)})
    assert "could not be priced" not in _strip_tags(clean), clean
    print("  ok  lower-bound note: a visible line under the headline, not only a tooltip")



# --- Task 10, fix round 3 ---
_COMPUTED_CLAUDE = _OLD_FLAT + '[billing.claude]\nmode = "api"\n'


def _row_cells_spa(usage: dict) -> dict:
    """{project or source: (list text, billed text)} as the SPA's rows print them."""
    got = _node("console.log(JSON.stringify({p: DATA.by_project.map(r => [r.project, rowListText(r), rowBilledText(r)]),"
                " s: DATA.by_source.map(r => [r.source, rowListText(r), rowBilledText(r)])}));", usage)
    if got is None:
        return None
    return {k: (a, b) for k, a, b in got["p"] + got["s"]}


def test_row_billed_cell_says_why_it_is_missing():
    """Under api/computed a metered row with no list price is 'unpriced' (the CLI's
    recording is irrelevant); under api/source it is 'not recorded'; a row mixing both
    is 'incomplete'. The SPA and sb stats print the same words."""
    db = _usage_db(
        [("c1", "claude", "2026-11-12T18:00:00.000Z", "pc"),
         ("o1", "opencode", "2026-11-12T18:00:00.000Z", "ps"),
         ("c2", "claude", "2026-11-12T18:00:00.000Z", "pm"),
         ("o2", "opencode", "2026-11-12T18:00:00.000Z", "pm")],
        [_ue("c1-e", "c1", "claude", "2026-11-12T10:00:00Z", model="gpt-9-max", output_tokens=5),
         _ue("o1-e", "o1", "opencode", "2026-11-12T10:00:00Z", model="portkey/glm-5.1", output_tokens=5),
         _ue("c2-e", "c2", "claude", "2026-11-12T10:00:00Z", model="gpt-9-max", output_tokens=5),
         _ue("o2-e", "o2", "opencode", "2026-11-12T10:00:00Z", model="gpt-9-max", output_tokens=5)],
        rollup={"claude": sbconfig.billing_for("claude", _cfg(_COMPUTED_CLAUDE))})
    d = _usage_get(db, billing=_COMPUTED_CLAUDE)
    proj = {r["project"]: r for r in d["by_project"]}
    assert {k: (proj[k]["billed_usd"], proj[k]["unbilled_reason"]) for k in ("pc", "ps", "pm")} == {
        "pc": (None, "unpriced"), "ps": (None, "not recorded"), "pm": (None, "incomplete")}, proj
    src = {r["source"]: r["unbilled_reason"] for r in d["by_source"]}
    assert src == {"claude": "unpriced", "opencode": "not recorded"}, src
    model = {r["model"]: r["unbilled_reason"] for r in d["by_model"]}
    assert model == {"gpt-9-max": "incomplete", "portkey/glm-5.1": "not recorded"}, model
    cells = _row_cells_spa(d)
    if cells is not None:
        assert {k: cells[k][1] for k in ("pc", "ps", "pm", "claude", "opencode")} == {
            "pc": "unpriced", "ps": "not recorded", "pm": "incomplete", "claude": "unpriced",
            "opencode": "not recorded"}, cells
    out = _run_script("stats-report", db, _COMPUTED_CLAUDE).stdout
    for section, end, name, want in (("By project", None, "pc", "unpriced"),
                                     ("By project", None, "ps", "not recorded"),
                                     ("By project", None, "pm", "incomplete"),
                                     ("By CLI", "By project", "claude", "unpriced"),
                                     ("By CLI", "By project", "opencode", "not recorded"),
                                     ("By model", "By CLI", "gpt-9-max", "incomplete")):
        part = out[out.index(section):out.index(end) if end else None]
        assert _stats_columns(part, name)[1] == want, (name, part)
    print("  ok  row billed cell: unpriced (computed) / not recorded (source) / incomplete (both)")


def test_row_markers_count_missing_events_and_tiered_aggregates():
    """A row whose only gap is a session with missing events, or an aggregate event on a
    model priced by prompt-size tier, is a lower bound like the periods are; a clean row
    is exact. The billed figure of a source-billed session with missing events too."""
    db = _usage_db(
        [("m1", "claude", "2026-11-12T18:00:00.000Z", "pmiss"),
         ("k1", "claude", "2026-11-12T18:00:00.000Z", "pclean"),
         ("t1", "copilot", "2026-11-12T18:00:00.000Z", "ptier"),
         ("o1", "opencode", "2026-11-12T18:00:00.000Z", "pocmiss")],
        [_ue("m1-e", "m1", "claude", "2026-11-12T10:00:00Z", list_usd=10.0, output_tokens=5),
         _ue("k1-e", "k1", "claude", "2026-11-12T10:00:00Z", list_usd=3.0, output_tokens=5),
         _ue("t1-e", "t1", "copilot", "2026-11-12T10:00:00Z", model="gpt-5.4", list_usd=4.5,
             input_tokens=1_200_000, is_aggregate=True),
         _ue("o1-e", "o1", "opencode", "2026-11-12T10:00:00Z", model="portkey/glm-5.1",
             source_usd=0.5, output_tokens=5)])
    c = sqlite3.connect(db)
    c.execute("UPDATE sessions SET missing_events = 1, cost_complete = 0, billed_complete = 0 "
              "WHERE session_id IN ('m1', 'o1')")
    c.commit()
    c.close()
    assert costs.has_prompt_tiers("gpt-5.4", "2026-11-12"), "fixture needs a tiered model"
    d = _usage_get(db)
    proj = {r["project"]: r for r in d["by_project"]}
    assert {k: (proj[k]["partial_sessions"], proj[k]["billed_partial_sessions"]) for k in proj} == {
        "pmiss": (1, 0), "pclean": (0, 0), "ptier": (1, 0), "pocmiss": (1, 1)}, proj
    cells = _row_cells_spa(d)
    if cells is not None:
        assert cells["pmiss"] == ("≥ $10.00", "—") and cells["pclean"] == ("$3.00", "—"), cells
        assert cells["ptier"][0] == "≥ $4.50" and cells["pocmiss"] == ("unpriced", "≥ $0.50"), cells
    out = _run_script("stats-report", db, _OLD_FLAT).stdout
    part = out[out.index("By project"):]
    assert _stats_columns(part, "pmiss") == ("≥ $10.00", "—"), part
    assert _stats_columns(part, "pclean") == ("$3.00", "—"), part
    assert _stats_columns(part, "ptier") == ("≥ $4.50", "—"), part
    assert _stats_columns(part, "pocmiss") == ("unpriced", "≥ $0.50"), part
    print("  ok  row markers: missing events and tiered aggregates make a row a lower bound")


def test_bound_notes_read_the_same_on_both_surfaces():
    m = _month([], list_usd=5.0, billed_usd=1.0, incomplete_sessions=2,
               billed_incomplete_sessions=1)
    py = usage_report.bound_notes(m)
    assert py == ["2 session(s) this month have usage that could not be priced.",
                  "1 session(s) this month have a billed figure that is incomplete."], py
    js = _node("console.log(JSON.stringify(boundNotes(DATA)));", m)
    if js is not None:
        assert [_strip_tags(x) for x in js] == py, (js, py)
    assert usage_report.bound_notes(_month([], list_usd=5.0)) == []
    # sb stats prints exactly those sentences for this month.
    db, _ = _this_month_db()
    out = _run_script("stats-report", db, _OLD_FLAT).stdout
    month = _usage_get(db, now=datetime.now(timezone.utc).isoformat())["month"]
    for note in usage_report.bound_notes(month):
        assert f"  ≥ {note}" in out, (note, out)
    assert "≥ billed figure:" not in out and "≥ list value:" not in out, out
    print("  ok  lower-bound notes: one wording, in the Usage tab and in sb stats")


# --- PR 3 final fix wave ---
import html as _html  # noqa: E402

_UNCOUNTED = ("{n} session(s) this month are not counted yet — figures fill in after the "
              "next nightly run (or run sb refresh).")


def _upgraded_db(n: int = 3) -> tuple[str, str]:
    """A v2 registry right after `git pull`: `n` Claude sessions active this month with
    their old figure and token totals and no usage events, plus one bare session with no
    usage at all; the first connect migrates it (the old figures become 'legacy').
    Returns (db path, the sessions' last_activity)."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    db = Path(tempfile.mkdtemp()) / "registry.db"
    conn = sqlite3.connect(str(db))
    conn.executescript(_V2_SESSIONS_DDL)
    conn.executemany(
        "INSERT INTO sessions (session_id, cli_source, start_time, last_activity, folder_name, "
        "input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, cost_usd) "
        "VALUES (?, 'claude', ?, ?, 'p', 1000, 200, 5000, 300, ?)",
        [(f"old{i}", ts, ts, 50.0 + i) for i in range(n)])
    conn.execute("INSERT INTO sessions (session_id, cli_source, start_time, last_activity) "
                 "VALUES ('bare', 'claude', ?, ?)", (ts, ts))
    conn.execute("PRAGMA user_version = 2")
    conn.commit()
    conn.close()
    indexer.connect(str(db)).close()        # the self-heal: v2 -> v4, figures 'legacy'
    return str(db), ts


def _price_now(db: str, sid: str, list_usd: float, ts: str, new: bool = True,
               source: str = "claude", **kw) -> None:
    """Price one session as the session-end hook would: one event at `ts` worth
    `list_usd` (or with kw's prices), rolled up under the source's billing."""
    conn = indexer.connect(db)
    if new:
        conn.execute("INSERT INTO sessions (session_id, cli_source, start_time, last_activity, "
                     "folder_name) VALUES (?, ?, ?, ?, 'p')", (sid, source, ts, ts))
    usage.replace_session_events(conn, sid, [_ue(f"{sid}-e", sid, source, ts[:19] + "Z",
                                                 list_usd=list_usd, output_tokens=10, **kw)])
    usage.rollup_session(conn, sid, sbconfig.billing_for(source, _cfg(_OLD_FLAT)))
    conn.commit()
    conn.close()


def _month_tile(page: str) -> str:
    """The big text of the Usage tab's "this month at API list price" tile."""
    import re
    m = re.search(r'text-2xl font-bold [^"]*">([^<]*)</div>\s*<div class="text-xs '
                  r'text-slate-500 mt-1">this month at API list price', page)
    return _html.unescape(m.group(1))


_RENDER_ALL = """
const view = {innerHTML: ''};
globalThis.$ = () => view;
globalThis.fetchJson = async () => DATA;
renderStats().then(() => console.log(JSON.stringify({page: view.innerHTML,
  head: usageHeadline(DATA.month), notes: boundNotes(DATA.month),
  cov: coverageLines(DATA.coverage)})));"""


def _surfaces(db: str, billing: str = _OLD_FLAT) -> dict:
    """What each surface shows for `db` now: the usage route's JSON, the SPA rendered from
    it (None without node), `sb stats` and report-data's this-month stats."""
    usage_json = _usage_get(db, now=datetime.now(timezone.utc).isoformat(), billing=billing)
    spa = _node(_RENDER_ALL, usage_json)
    if spa is not None:
        spa = {"page": spa["page"], "tile": _month_tile(spa["page"]),
               "head": [_strip_tags(x) for x in spa["head"]], "head_html": spa["head"],
               "notes": [_strip_tags(x) for x in spa["notes"]],
               "cov": [_html.unescape(x) for x in spa["cov"]]}
    stats = _run_script("stats-report", db, billing).stdout
    rep = json.loads(_run_script("report-data", db, billing, "--window", "this-month").stdout)
    return {"usage": usage_json, "spa": spa, "stats": stats, "rep": rep["stats"]}


def _stats_coverage(out: str) -> str:
    return next(ln.strip() for ln in out.splitlines() if " sessions priced · " in ln)


def test_upgrade_window_figures_are_lower_bounds_until_every_session_is_counted():
    """Between `git pull` and the first nightly run, sessions carry their old figure and
    no usage events. Each surface says the month is not counted yet (three legacy
    sessions: their plan is listed, its work "not counted yet"), marks the figure as a
    lower bound once one session is priced, and drops every mark once all four are."""
    db, ts = _upgraded_db(3)
    # (1) Only uncounted sessions this month: the plan they are on is in use, listed with
    # its fee, and its work is not counted yet.
    s = _surfaces(db)
    m, cov = s["usage"]["month"], s["usage"]["coverage"]
    assert (m["uncounted_sessions"], m["uncounted_billed_sessions"], m["list_usd"],
            m["subscription_usd"]) == (3, 0, None, 100), m
    assert m["subscriptions"] == [{"plan": "Claude Max 5x", "monthly_usd": 100,
                                   "sources": ["claude"], "assumed": False, "list_usd": None,
                                   "incomplete_sessions": 0, "uncounted_sessions": 3,
                                   "months": 1, "fee_total": 100}], m["subscriptions"]
    assert (cov["uncounted"], cov["legacy"], cov["legacy_uncounted"]) == (3, 3, 3), cov
    note = _UNCOUNTED.format(n=3)
    assert usage_report.bound_notes(m) == [note], usage_report.bound_notes(m)
    stats = s["stats"]
    assert _stats_columns(stats, "this month") == ("—", "—"), stats
    assert f"  ≥ {note}" in stats and "No usage" not in stats, stats
    assert ("Subscriptions this month: $100 (Claude Max 5x $100/mo (sessions not counted yet))"
            in stats), stats
    assert ("3 on the old method (not in the totals) · 3 not counted yet (not in the totals) · "
            in _stats_coverage(stats)), stats
    assert (s["rep"]["uncounted_sessions"], s["rep"]["list_usd"], s["rep"]["subscription_usd"]) == (
        3, None, 100), s["rep"]
    tl = _timeline_moneyTiles(s["rep"])
    if tl is not None:
        assert ["$100.00", "subscription fees"] in tl, tl
        assert ["$100.00", "Claude Max 5x (sessions not counted yet)"] in tl, tl
        assert ["3", "sessions not counted yet (figures are lower bounds)"] in tl, tl
    if s["spa"] is not None:
        assert s["spa"]["head"] == [
            "Subscriptions: $100 this month (Claude Max 5x $100/mo · work not counted yet). The "
            "same work at API list price: not counted yet."], s["spa"]["head"]
        assert s["spa"]["tile"] == "—" and s["spa"]["notes"] == [note], s["spa"]
        assert s["spa"]["cov"][0] == _stats_coverage(stats), (s["spa"]["cov"], stats)
        # The sessions tile counts only sessions the totals hold: the bare one, not the
        # three not counted yet.
        assert re.search(r">1</div>\s*<div[^>]*>sessions in the totals<", s["spa"]["page"]), \
            s["spa"]["page"][:600]
    # (2) One session priced at session end (a $65.69 one): a lower bound, never exact.
    _price_now(db, "fresh", 65.69, ts)
    s = _surfaces(db)
    m = s["usage"]["month"]
    assert (m["list_usd"], m["uncounted_sessions"]) == (65.69, 3), m
    assert m["subscriptions"][0]["uncounted_sessions"] == 3, m["subscriptions"]
    assert usage_report.bound_notes(m) == [note]
    assert _stats_columns(s["stats"], "this month") == ("≥ $65.69", "—"), s["stats"]
    assert f"  ≥ {note}" in s["stats"], s["stats"]
    assert (s["rep"]["list_usd"], s["rep"]["uncounted_sessions"]) == (65.69, 3), s["rep"]
    if s["spa"] is not None:
        assert s["spa"]["head"] == [
            "Subscriptions: $100 this month (Claude Max 5x $100/mo · ≥ $65.69 of work at list "
            "price (≥ 0.7×)). The same work at API list price: ≥ $65.69."], s["spa"]["head"]
        assert "(0.7×)" not in _strip_tags(s["spa"]["page"]), "a multiple printed without ≥"
        assert s["spa"]["tile"] == "≥ $65.69" and s["spa"]["notes"] == [note], s["spa"]
        assert f'title="{_html.escape(note)}"' in s["spa"]["head_html"][0], s["spa"]["head_html"]
    # (3) The nightly pass has priced every session: exact figures, no note.
    for i in range(3):
        _price_now(db, f"old{i}", 1.0, ts, new=False)
    s = _surfaces(db)
    m, cov = s["usage"]["month"], s["usage"]["coverage"]
    assert (m["list_usd"], m["uncounted_sessions"], cov["uncounted"], cov["legacy"]) == (
        68.69, 0, 0, 0), (m, cov)
    assert usage_report.bound_notes(m) == []
    assert _stats_columns(s["stats"], "this month") == ("$68.69", "—"), s["stats"]
    assert "≥" not in s["stats"] and "not counted yet" not in s["stats"], s["stats"]
    assert (s["rep"]["list_usd"], s["rep"]["uncounted_sessions"]) == (68.69, 0), s["rep"]
    if s["spa"] is not None:
        assert s["spa"]["head"] == [
            "Subscriptions: $100 this month (Claude Max 5x $100/mo · $68.69 of work at list "
            "price (0.7×)). The same work at API list price: $68.69."], s["spa"]["head"]
        assert s["spa"]["tile"] == "$68.69" and s["spa"]["notes"] == [], s["spa"]
        assert "≥" not in _strip_tags(s["spa"]["page"]), s["spa"]["page"][:800]
        assert "not counted yet" not in s["spa"]["page"], s["spa"]["cov"]
        assert s["spa"]["cov"][0] == _stats_coverage(s["stats"]), (s["spa"]["cov"], s["stats"])
    print("  ok  upgrade window: 'not counted yet', then ≥ with the note, then exact — on the "
          "Usage tab, sb stats and report-data alike")


def test_an_uncounted_metered_session_marks_the_billed_figure():
    """An OpenCode session whose recorded figure has no events yet leaves the metered
    figure a lower bound, with the not-counted sentence as its reason."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    db = _usage_db([("o1", "opencode", ts, "eval")],
                   [_ue("o1-e", "o1", "opencode", ts[:19] + "Z", model="portkey/glm-5.1",
                        source_usd=0.5, output_tokens=9)])
    c = sqlite3.connect(db)
    c.execute("INSERT INTO sessions (session_id, cli_source, last_activity, cost_usd, "
              "cost_billed_usd, cost_basis, cost_complete) "
              "VALUES ('o2', 'opencode', ?, 0.3, 0.3, 'source', 1)", (ts,))
    # A recorded $0 with no tokens (a session that never reached a model) has nothing to
    # count: it is not "not counted yet".
    c.execute("INSERT INTO sessions (session_id, cli_source, last_activity, cost_usd, "
              "cost_billed_usd, cost_basis, cost_complete) "
              "VALUES ('o3', 'opencode', ?, 0.0, 0.0, 'source', 1)", (ts,))
    c.commit()
    c.close()
    s = _surfaces(db)
    m = s["usage"]["month"]
    assert (m["billed_usd"], m["uncounted_sessions"], m["uncounted_billed_sessions"]) == (
        0.5, 1, 1), m
    assert _stats_columns(s["stats"], "this month") == ("—", "≥ $0.50"), s["stats"]
    assert s["rep"]["uncounted_billed_sessions"] == 1, s["rep"]
    if s["spa"] is not None:
        assert s["spa"]["head"] == ["Metered spend this month: ≥ $0.50."], s["spa"]["head"]
        note = _html.escape(_UNCOUNTED.format(n=1))
        assert f'title="{note}"' in s["spa"]["head_html"][0], s["spa"]["head_html"]
    print("  ok  an uncounted per-use session marks the metered figure ≥ (not-counted reason)")


def test_coverage_says_old_figures_are_outside_the_totals_only_when_they_are():
    """The 'on the old method' clause says '(not in the totals)' only for legacy rows
    with no events; a legacy row whose events are stored (its models unpriced) is in."""
    base = {"sessions": 5, "priced": 2, "incomplete": 3, "legacy": 3, "billed_incomplete": 0,
            "price_version": "v", "unpriced_models": [], "zero_source_cost": []}
    cases = [{**base, "uncounted": 3, "legacy_uncounted": 3},
             {**base, "uncounted": 2, "legacy_uncounted": 1},
             {**base, "uncounted": 0, "legacy_uncounted": 0}]
    py = [usage_report.coverage_line(c) for c in cases]
    assert py == [
        "2 of 5 sessions priced · 3 incomplete · 3 on the old method (not in the totals) · "
        "3 not counted yet (not in the totals) · prices as of v",
        "2 of 5 sessions priced · 3 incomplete · 3 on the old method (1 not in the totals) · "
        "2 not counted yet (not in the totals) · prices as of v",
        "2 of 5 sessions priced · 3 incomplete · 3 on the old method · prices as of v"], py
    js = _node("console.log(JSON.stringify(DATA.map(c => coverageLines(c)[0])));", cases)
    if js is not None:
        assert [_html.unescape(x) for x in js] == py, (js, py)
    print("  ok  coverage line: '(not in the totals)' for uncounted and event-less legacy rows")


def test_report_subscription_usd_counts_only_confirmed_fees():
    """report-data's (and the route's) subscription_usd is the known fees of the plans the
    user set — null when there is none — and assumed_subscriptions counts the defaults.
    The Usage tab and sb stats print what they printed before."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    # The office laptop with a config written before any billing key: OpenCode through
    # Portkey and a Codex session, so Codex resolves to the example's default plan.
    pre = '[enrichment]\nprovider = "auto"\n'
    db = _usage_db([("o1", "opencode", ts, "eval"), ("x1", "codex", ts, "api")],
                   [_ue("o1-e", "o1", "opencode", ts[:19] + "Z", model="portkey/glm-5.1",
                        source_usd=0.0185, output_tokens=9),
                    _ue("x1-e", "x1", "codex", ts[:19] + "Z", model="gpt-5.5", list_usd=2.0,
                        output_tokens=50)])
    s = _surfaces(db, billing=pre)
    for got in (s["rep"], s["usage"]["month"]):
        assert (got["subscription_usd"], got["assumed_subscriptions"],
                got["subscription_usd_complete"]) == (None, 1, True), got
        assert [x["assumed"] for x in got["subscriptions"]] == [True], got
    assert ("Subscriptions this month: a default plan not confirmed (Claude Max 5x $100/mo "
            "(default))") in s["stats"], s["stats"]
    if s["spa"] is not None:
        assert s["spa"]["head"][0] == (
            "Subscriptions: a default plan not confirmed this month (Claude Max 5x $100/mo "
            "(default — set your plan in config.toml) · $2.00 of work at list price). The same "
            "work at API list price: $2.00."), s["spa"]["head"]
    # A real $30 plan beside an assumed default: 30 spent, one default not counted.
    cfg30 = '[billing.codex]\nplan = "ChatGPT Business"\nmonthly_usd = 30\n'
    db = _usage_db([("c1", "claude", ts, "a"), ("x1", "codex", ts, "api")],
                   [_ue("c1-e", "c1", "claude", ts[:19] + "Z", list_usd=5.0, output_tokens=5),
                    _ue("x1-e", "x1", "codex", ts[:19] + "Z", model="gpt-5.5", list_usd=2.0,
                        output_tokens=50)])
    s = _surfaces(db, billing=cfg30)
    for got in (s["rep"], s["usage"]["month"]):
        assert (got["subscription_usd"], got["assumed_subscriptions"],
                got["subscription_usd_complete"]) == (30, 1, True), got
    assert ("Subscriptions this month: $30 + a default plan not confirmed (ChatGPT Business "
            "$30/mo, Claude Max 5x $100/mo (default))") in s["stats"], s["stats"]
    if s["spa"] is not None:
        assert s["spa"]["head"][0].startswith(
            "Subscriptions: $30 + a default plan not confirmed this month (ChatGPT Business "
            "$30/mo · $2.00 of work at list price (0.1×), Claude Max 5x $100/mo (default — set "
            "your plan in config.toml) · $5.00 of work at list price)."), s["spa"]["head"]
    tl = _timeline_moneyTiles(s["rep"])
    if tl is not None:
        assert ["$30.00", "subscription fees"] in tl, tl
        assert ["$100.00", "Claude Max 5x (a default plan, not confirmed — not counted as spent)"] in tl, tl
    skill = (_REPO / "skills" / "work-journal" / "SKILL.md").read_text()
    assert "assumed_subscriptions" in skill and "NON-assumed" in skill, skill
    assert "a default plan, not confirmed — not counted as spent" in skill, skill
    assert "uncounted_sessions" in skill, skill
    print("  ok  subscription_usd: confirmed fees only (null when none); assumed_subscriptions "
          "counts the defaults; the screens read as before")


def test_a_subscription_shared_by_several_clis_names_them():
    """A subscription covering more than one CLI lists them — the headline, sb stats and
    the timeline — so a plan copied from the example for every CLI is visible as such."""
    shared = {**_SUB, "sources": ["claude", "codex", "copilot"]}
    m = _month([shared], list_usd=171.4, subscription_usd=100)
    got = _node("console.log(JSON.stringify(usageHeadline(DATA)));", m)
    if got is not None:
        assert [_strip_tags(x) for x in got] == [
            "Subscriptions: $100 this month (Claude Max 5x $100/mo (claude, codex, copilot) · "
            "$171 of work at list price (1.7×)). The same work at API list price: $171."], got
    stats = _load_script("stats-report")
    assert stats.subscriptions_line(m) == (
        "  Subscriptions this month: $100 (Claude Max 5x $100/mo (claude, codex, copilot))"), \
        stats.subscriptions_line(m)
    assumed = _month([{**shared, "sources": ["claude", "codex"], "assumed": True}],
                     subscription_usd=None, assumed_subscriptions=1)
    assert stats.subscriptions_line(assumed) == (
        "  Subscriptions this month: a default plan not confirmed (Claude Max 5x $100/mo "
        "(claude, codex) (default))"), stats.subscriptions_line(assumed)
    # One CLI reads as before.
    assert stats.subscriptions_line(_month([_SUB], subscription_usd=100)) == (
        "  Subscriptions this month: $100 (Claude Max 5x $100/mo)")
    tl = _timeline_moneyTiles({**m, "subscriptions": [shared]})
    if tl is not None:
        assert ["$100.00", "Claude Max 5x (claude, codex, copilot)"] in tl, tl
    print("  ok  shared subscription: its CLIs are listed on the Usage tab, sb stats and timeline")


def _doctor_costs(db: str, config: str) -> str:
    """Run doctor.sh's [costs] block over `db` with config.toml = `config`; its stdout."""
    tmp = Path(tempfile.mkdtemp())
    env = {**_cost_pass_env(tmp, config), "SB_DB": db}
    p = subprocess.run([sys.executable, "-", str(_REPO)], input=_doctor_costs_block(), env=env,
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and p.stderr == "", (p.returncode, p.stderr)
    return p.stdout


_SHARED_PLAN = ("[billing] names one plan (Claude Max 5x, $100/mo) for claude, codex — add "
                "[billing.<cli>] tables if they are on different plans")


def test_doctor_notes_one_example_plan_for_several_active_clis():
    now = datetime.now(timezone.utc)
    recent, old = (now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                   (now - timedelta(days=40)).strftime("%Y-%m-%dT%H:%M:%SZ"))

    def v4(codex_ts):
        return _usage_db([("c1", "claude", recent, "a"), ("x1", "codex", codex_ts, "b"),
                          ("o1", "opencode", recent, "c")],
                         [_ue("c1-e", "c1", "claude", recent, list_usd=1.0, output_tokens=1),
                          _ue("x1-e", "x1", "codex", codex_ts, model="gpt-5.5", list_usd=1.0,
                              output_tokens=1),
                          _ue("o1-e", "o1", "opencode", recent, model="portkey/glm-5.1",
                              source_usd=0.1, output_tokens=1)])
    both = v4(recent)
    out = _doctor_costs(both, _OLD_FLAT)
    assert _SHARED_PLAN in out, out
    assert _SHARED_PLAN not in _doctor_costs(v4(old), _OLD_FLAT), "only one CLI active"
    assert _SHARED_PLAN not in _doctor_costs(both, _PRE_PLAN_CONFIG), "a plan of the user's own"
    assert "names one plan" not in _doctor_costs(both, ""), "no flat plan of the user's at all"
    split = _OLD_FLAT + '[billing.codex]\nplan = "ChatGPT Plus"\nmonthly_usd = 20\n'
    assert "names one plan" not in _doctor_costs(both, split), "codex has a table of its own"
    # Registries older than v4 are skipped silently by this check.
    v2 = _v2_db_private("s1", 2.0, "claude")
    v3 = _v3_db([("c1", "claude", 1.0, None, "subscription", 1),
                 ("x1", "codex", 1.0, None, "subscription", 1)], [])
    v3.executemany("INSERT INTO usage_events (event_id, session_id, cli_source, ts, model, "
                   "output_tokens, list_usd) VALUES (?, ?, ?, ?, 'gpt-5.5', 1, 1.0)",
                   [("c1-e", "c1", "claude", recent), ("x1-e", "x1", "codex", recent)])
    v3.commit()
    v3_path = v3.execute("PRAGMA database_list").fetchone()[2]
    v3.close()
    for db in (v2, v3_path):
        assert "names one plan" not in _doctor_costs(db, _OLD_FLAT), db
    assert subprocess.run(["bash", "-n", str(_REPO / "bin" / "doctor.sh")]).returncode == 0
    print("  ok  doctor: one example plan named for several active CLIs is pointed out (v4 only)")


def test_plan_must_be_text():
    """A plan that is not text is a BillingConfigError, flat or per CLI: the Usage route
    still answers (with billing_errors), sb stats and report-data exit as they do for a bad
    mode, with no traceback."""
    for text, table in (("[billing]\nplan = 5\n", "[billing]"),
                        ("[billing]\nplan = true\n", "[billing]"),
                        ('[billing.codex]\nplan = ["a"]\n', "[billing.codex]")):
        try:
            sbconfig.billing_for("codex", _cfg(text))
        except sbconfig.BillingConfigError as e:
            assert e.table == table and "plan" in str(e) and "text" in str(e), (text, e)
        else:
            raise AssertionError(f"no error for {text!r}")
        assert _with_billing(text, lambda: sbconfig.billing_shown("codex"))["mode"] is None
    assert sbconfig.billing_for("codex", _cfg('[billing.codex]\nplan = "Plus"\n'))["plan"] == "Plus"
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    db = _usage_db([("c1", "claude", ts, "a"), ("x1", "codex", ts, "b")],
                   [_ue("c1-e", "c1", "claude", ts[:19] + "Z", list_usd=1.0, output_tokens=1),
                    _ue("x1-e", "x1", "codex", ts[:19] + "Z", list_usd=1.0, output_tokens=1)])
    for bad in ("[billing]\nplan = 5\n", "[billing]\nplan = true\n",
                '[billing.codex]\nplan = ["a"]\n'):
        d = _usage_get(db, billing=bad)
        assert d["billing_errors"] and "plan" in d["billing_errors"][0]["error"], d["billing_errors"]
        for script, args in (("stats-report", ()), ("report-data", ("--window", "this-month"))):
            codes = []
            for cfg in (bad, '[billing]\nmode = "prepaid"\n'):
                p = subprocess.run([sys.executable, str(_REPO / "scripts" / f"{script}.py"), *args],
                                   env=_script_env(db, cfg), cwd=_REPO, capture_output=True,
                                   text=True, timeout=120)
                assert "Traceback" not in p.stdout + p.stderr, (script, cfg, p.stderr[-600:])
                codes.append(p.returncode)
            assert codes[0] == codes[1] == 0, (script, bad, codes)
    print("  ok  billing: a plan that is not text is a contained BillingConfigError everywhere")


# One real transcript per CLI: a Claude session with a subagent file, a Codex rollout, a
# Copilot session and an OpenCode mirror (a recorded cost and a model with none).
_T1_CLAUDE = "0a1b2c3d-1111-4222-8333-444455556666"
_T1_CODEX = "019e18fa-0d21-7461-922c-5ccaad36df05"
_T1_COPILOT = "c0ffee00-1111-4222-8333-444455556666"
_T1_OC = "ses_" + "t1Mirror".ljust(26, "0")


def _four_cli_transcripts(root: Path) -> dict:
    """{source: (transcript path, adapter, session id)} under `root`."""
    from sources.claude import ClaudeSource
    from sources.codex import CodexSource
    from sources.copilot import CopilotSource
    from sources.opencode import OpenCodeSource
    user = {"type": "user", "cwd": "/Users/x/proj", "version": "2.0.0", "promptSource": "typed",
            "timestamp": "2026-11-29T09:59:00.000Z",
            "message": {"role": "user", "content": "hello"}}
    main = _write_jsonl(root / "claude" / "-Users-x-proj" / f"{_T1_CLAUDE}.jsonl",
                        [user, _asst("msg_A", _USAGE_A),
                         _asst("msg_B", {"output_tokens": 7}, model="claude-fable-5-2")])
    _write_jsonl(main.with_suffix("") / "subagents" / "agent-1.jsonl",
                 [_asst("msg_C", {"input_tokens": 5, "output_tokens": 40})])
    meta = {"timestamp": "2026-11-29T09:59:00Z", "type": "session_meta",
            "payload": {"id": _T1_CODEX, "timestamp": "2026-11-29T09:59:00Z", "cwd": "/x",
                        "cli_version": "0.150.1"}}
    cx_user = {"timestamp": "2026-11-29T10:00:00Z", "type": "event_msg",
               "payload": {"type": "user_message", "message": "hi"}}
    cx = _write_jsonl(root / "codex" / "2026" / "11" / "29" /
                      f"rollout-2026-11-29T09-59-00-{_T1_CODEX}.jsonl",
                      [meta, _cx_ctx("gpt-5.5"), cx_user, _cx_total(1000, 200, 50),
                       _cx_total(3000, 900, 120, ts="2026-11-29T10:00:02Z")])
    d = root / "copilot" / _T1_COPILOT
    d.mkdir(parents=True)
    (d / "workspace.yaml").write_text("cwd: /x\nname: t\ncreated_at: 2026-11-29T10:00:00Z\n"
                                      "updated_at: 2026-11-29T10:05:00Z\n")
    _write_jsonl(d / "events.jsonl", [
        {"type": "user.message", "data": {"content": "hi"}},
        {"type": "session.shutdown", "timestamp": "2026-11-29T10:05:00.000Z",
         "data": {"totalPremiumRequests": 22, "modelMetrics": _CP_METRICS}}])
    oc = _mirror(root / "oc" / "mirror" / f"{_T1_OC}.jsonl", _T1_OC, {
        "portkey/gpt-5.4": {"input": 100, "output": 50, "cache_read": 400, "cost": 0.04},
        "portkey/glm-5.1": {"input": 10, "output": 5}})
    return {"claude": (main, ClaudeSource(root / "claude"), _T1_CLAUDE),
            "codex": (cx, CodexSource(root / "codex"), _T1_CODEX),
            "copilot": (d / "events.jsonl", CopilotSource(root / "copilot"), _T1_COPILOT),
            "opencode": (oc, OpenCodeSource(data_dir=root / "oc" / "data",
                                            mirror_dir=root / "oc" / "mirror"), _T1_OC)}


_COST_COLS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
              "cache_write_1h_tokens", "cost_usd", "cost_billed_usd", "cost_basis",
              "cost_complete", "billed_complete", "missing_events", "price_version",
              "premium_requests", "model_used", "models_used")


def _cost_state(db: str) -> tuple[dict, list]:
    """({session id: its cost and token columns}, every stored event) of `db`."""
    c = sqlite3.connect(db)
    try:
        rows = {r[0]: r[1:] for r in c.execute(
            f"SELECT session_id, {', '.join(_COST_COLS)} FROM sessions ORDER BY 1")}
        events = c.execute("SELECT * FROM usage_events ORDER BY event_id").fetchall()
    finally:
        c.close()
    return rows, events


def _four_cli_db(files: dict) -> str:
    conn = _temp_db()
    conn.executemany("INSERT INTO sessions (session_id, cli_source, last_activity) "
                     "VALUES (?, ?, '2026-11-29T10:05:00.000Z')",
                     [(sid, src) for src, (_, _, sid) in files.items()])
    conn.commit()
    db = conn.execute("PRAGMA database_list").fetchone()[2]
    conn.close()
    return db


def test_session_end_and_nightly_pricing_write_the_same_figures():
    """usage.record_session_safely (the session-end hooks) and compute-costs' per-file
    path (the nightly pass) write identical cost and token columns and events for the
    same transcript — for each CLI."""
    files = _four_cli_transcripts(Path(tempfile.mkdtemp()))
    nightly, hook = _four_cli_db(files), _four_cli_db(files)

    def run():
        conn = indexer.connect(nightly)
        try:
            for path, adapter, _ in files.values():
                cc.process(path, adapter, conn)
                conn.commit()
        finally:
            conn.close()
        saved = indexer.connect
        indexer.connect = _pinned_connect(hook)
        err = io.StringIO()
        try:
            with redirect_stderr(err):
                got = [usage.record_session_safely(path, adapter, force=True)
                       for path, adapter, _ in files.values()]
        finally:
            indexer.connect = saved
        return got, err.getvalue()
    got, err = _with_billing(_COMPUTED_CLAUDE, run)
    assert got == ["priced"] * 4 and err == "", (got, err)
    a, b = _cost_state(nightly), _cost_state(hook)
    assert a == b, (a, b)
    rows, events = a
    assert {k: v[_COST_COLS.index("cost_basis")] for k, v in rows.items()} == {
        _T1_CLAUDE: "list-price", _T1_CODEX: "subscription", _T1_COPILOT: "subscription",
        _T1_OC: "source"}, rows
    assert len(events) >= 6 and any(e[6] for e in events), events     # is_subagent
    print("  ok  session-end and nightly pricing agree column for column, for every CLI")


def _real_cost_pass(db: str, registry: dict) -> tuple[str, str]:
    """compute-costs main() in-process over `db` with `registry` as the sources and the
    real usage_extractors module."""
    saved = (sys.argv, cc.build_source_registry, indexer.connect)
    orig = indexer.connect
    sys.argv = ["compute-costs.py"]
    cc.build_source_registry = lambda *a, **k: registry
    indexer.connect = lambda *a, **k: orig(db)
    out, err = io.StringIO(), io.StringIO()
    try:
        with redirect_stdout(out), redirect_stderr(err):
            cc.main()
    finally:
        sys.argv, cc.build_source_registry, indexer.connect = saved
    return out.getvalue(), err.getvalue()


def test_the_cost_pass_is_idempotent():
    """Two full cost passes over unchanged transcripts: every session cost column is the
    same apart from cost_computed_at, the events are the same, and the usage route answers
    the same JSON."""
    files = _four_cli_transcripts(Path(tempfile.mkdtemp()))
    db = _four_cli_db(files)
    # A session whose transcript is gone, with stored events: the relabel pass re-rolls it.
    conn = indexer.connect(db)
    conn.execute("INSERT INTO sessions (session_id, cli_source, last_activity) "
                 "VALUES ('gone', 'claude', '2026-11-20T10:00:00.000Z')")
    usage.replace_session_events(conn, "gone", [_stored("gone-e", "claude-opus-5-5", "gone",
                                                         output_tokens=1000)])
    conn.commit()
    conn.close()
    registry = {src: adapter for src, (_, adapter, _) in files.items()}

    def snapshot():
        c = sqlite3.connect(db)
        try:
            computed = dict(c.execute("SELECT session_id, cost_computed_at FROM sessions"))
        finally:
            c.close()
        return _cost_state(db), computed

    def twice():
        runs = []
        for _ in range(2):
            out, err = _real_cost_pass(db, registry)
            assert err == "" and "Sessions recorded: 4" in out, (out, err)
            runs.append((snapshot(), _usage_get(db, now="2026-11-30T12:00:00+00:00",
                                                billing=_COMPUTED_CLAUDE)))
        return runs
    (first, r1), (second, r2) = _with_billing(_COMPUTED_CLAUDE, twice)
    assert first[0] == second[0], (first[0], second[0])
    assert all(first[1][k] for k in first[1] if k != "gone") and set(first[1]) == set(second[1])
    assert r1 == r2, (r1, r2)
    print("  ok  cost pass: a second run over the same transcripts changes nothing but "
          "cost_computed_at")


def test_doctor_cost_section_on_v4_and_silent_on_v2():
    """doctor's [costs] block: on a v4 registry its pricing and coverage lines (and the
    whole doctor.sh exits 0 over it); on a v2 registry only the pricing line; on v3 its
    registry checks, read-only."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    v4 = _usage_db([("c1", "claude", now, "a")],
                   [_ue("c1-e", "c1", "claude", now, list_usd=1.0, output_tokens=1)])
    out = _doctor_costs(v4, _OLD_FLAT)
    assert "pricing.json" in out and ("every model used in the last 30 days has a list price "
                                      "or a recorded cost") in out, out
    assert "✗" not in out and "names one plan" not in out, out
    v2 = _v2_db_private("s1", 2.0, "claude")
    out = _doctor_costs(v2, _OLD_FLAT)
    assert "pricing.json" in out and "every model" not in out and "legacy" not in out, out
    tmp = Path(tempfile.mkdtemp())
    repo = _fake_repo(tmp, json.loads((_REPO / "pricing.json").read_text())["version"])
    full = subprocess.run(["bash", str(repo / "bin" / "doctor.sh")],
                          env={**_cost_pass_env(tmp, _OLD_FLAT), "SB_DB": v4},
                          capture_output=True, text=True, timeout=180)
    assert full.returncode == 0 and "Traceback" not in full.stdout + full.stderr, full.stderr[-600:]
    assert "[costs]" in full.stdout and "every model used in the last 30 days" in full.stdout, \
        full.stdout
    # A v3 registry already has usage_events, so the block runs its registry checks on it
    # (they read only v3 columns) — read-only: the registry stays v3.
    recent = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    v3 = _v3_db([("c1", "claude", 1.0, None, "legacy", 0)], [])
    v3.execute("INSERT INTO usage_events (event_id, session_id, cli_source, ts, model, "
               "output_tokens) VALUES ('e', 'c1', 'claude', ?, 'acme/x', 1)", (recent,))
    v3.commit()
    v3_path = v3.execute("PRAGMA database_list").fetchone()[2]
    v3.close()
    out = _doctor_costs(v3_path, _OLD_FLAT)
    assert "acme/x (1 events)" in out and "1 session(s) keep a legacy cost figure" in out, out
    assert sqlite3.connect(v3_path).execute("PRAGMA user_version").fetchone()[0] == 3
    print("  ok  doctor [costs]: pricing and coverage lines on v4; registry checks skipped on "
          "v2, run read-only on v3")


# --- PR 3 final fix wave, second pass ---
def _mixed_uncounted_db(ts: str) -> str:
    """Codex on its own $30 plan with $4.00 of priced work this month; Claude on the user's
    flat Claude Max 5x plan with two sessions not counted yet (old figures, no events);
    OpenCode (per use) with one session not counted yet."""
    db = _usage_db([("x1", "codex", ts, "api")],
                   [_ue("x1-e", "x1", "codex", ts[:19] + "Z", model="gpt-5.5", list_usd=4.0,
                        output_tokens=50)])
    c = sqlite3.connect(db)
    c.executemany("INSERT INTO sessions (session_id, cli_source, last_activity, input_tokens, "
                  "output_tokens, cost_usd, cost_basis, cost_complete) "
                  "VALUES (?, 'claude', ?, 1000, 200, 50.0, 'legacy', 0)",
                  [("c1", ts), ("c2", ts)])
    c.execute("INSERT INTO sessions (session_id, cli_source, last_activity, cost_usd, "
              "cost_billed_usd, cost_basis, cost_complete) "
              "VALUES ('o1', 'opencode', ?, 0.3, 0.3, 'source', 1)", (ts,))
    c.commit()
    c.close()
    return db


_CODEX_30 = _OLD_FLAT + '[billing.codex]\nplan = "ChatGPT Business"\nmonthly_usd = 30\n'


def test_a_subscription_whose_sessions_are_not_counted_yet_is_still_listed():
    """The reviewer's case: a user plan whose sessions this month are all uncounted is in
    use — listed with its fee, its work 'not counted yet' — beside a priced $30 plan; the
    same-work figure is a lower bound counted over the subscription population; a month
    whose metered sessions are all uncounted says so on its metered line."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    s = _surfaces(_mixed_uncounted_db(ts), billing=_CODEX_30)
    m = s["usage"]["month"]
    assert (m["subscription_usd"], m["subscription_usd_complete"], m["uncounted_sessions"],
            m["uncounted_billed_sessions"], m["billed_usd"]) == (130, True, 3, 1, None), m
    assert [(x["plan"], x["list_usd"], x["uncounted_sessions"], x["months"], x["fee_total"])
            for x in m["subscriptions"]] == [("ChatGPT Business", 4.0, 0, 1, 30),
                                             ("Claude Max 5x", None, 2, 1, 100)], m
    assert s["rep"]["subscription_usd"] == 130 and s["rep"]["subscriptions"] == m["subscriptions"]
    assert ("Subscriptions this month: $130 (ChatGPT Business $30/mo, Claude Max 5x $100/mo "
            "(sessions not counted yet))") in s["stats"], s["stats"]
    assert _stats_columns(s["stats"], "this month") == ("≥ $4.00", "—"), s["stats"]
    tl = _timeline_moneyTiles(s["rep"])
    if tl is not None:
        assert ["$130.00", "subscription fees"] in tl, tl
        assert ["$100.00", "Claude Max 5x (sessions not counted yet)"] in tl, tl
        assert ["≥ $4.00", "value at API list price"] in tl, tl
    if s["spa"] is not None:
        assert s["spa"]["head"] == [
            "Subscriptions: $130 this month (ChatGPT Business $30/mo · $4.00 of work at list "
            "price (0.1×), Claude Max 5x $100/mo · work not counted yet). The same work at API "
            "list price: ≥ $4.00.",
            "Metered spend this month is not counted yet."], s["spa"]["head"]
        # The same-work figure's reason counts the subscriptions' population only: 3 - 1.
        assert f'title="{_html.escape(_UNCOUNTED.format(n=2))}"' in s["spa"]["head_html"][0], \
            s["spa"]["head_html"][0]
    # A plan with priced work AND uncounted sessions reads "≥ $X of work … (≥ N×)".
    part = _month([{**_SUB, "list_usd": 171.4, "uncounted_sessions": 1}], list_usd=171.4,
                  subscription_usd=100, uncounted_sessions=1)
    got = _node("console.log(JSON.stringify([usageHeadline(DATA[0]), usageHeadline(DATA[1])]));",
                [part, _month([], uncounted_sessions=2)])
    if got is not None:
        assert [_strip_tags(x) for x in got[0]] == [
            "Subscriptions: $100 this month (Claude Max 5x $100/mo · ≥ $171 of work at list "
            "price (≥ 1.7×)). The same work at API list price: ≥ $171."], got[0]
        # Nothing else to print (e.g. their billing cannot be read): the month says so.
        assert got[1] == ["Usage this month is not counted yet."], got[1]
    print("  ok  a plan whose sessions are not counted yet is listed with its fee, as a lower "
          "bound; metered-only uncounted reads 'not counted yet'")


def test_metered_spend_not_counted_yet_when_every_metered_session_is_uncounted():
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    db = _usage_db([], [])
    c = sqlite3.connect(db)
    c.execute("INSERT INTO sessions (session_id, cli_source, last_activity, cost_usd, "
              "cost_billed_usd, cost_basis, cost_complete) "
              "VALUES ('o1', 'opencode', ?, 0.3, 0.3, 'source', 1)", (ts,))
    c.commit()
    c.close()
    s = _surfaces(db)
    m = s["usage"]["month"]
    assert (m["billed_usd"], m["uncounted_sessions"], m["uncounted_billed_sessions"],
            m["subscriptions"]) == (None, 1, 1, []), m
    assert _stats_columns(s["stats"], "this month") == ("—", "—"), s["stats"]
    assert f"  ≥ {_UNCOUNTED.format(n=1)}" in s["stats"], s["stats"]
    assert s["rep"]["uncounted_billed_sessions"] == 1, s["rep"]
    tl = _timeline_moneyTiles(s["rep"])
    if tl is not None:
        assert tl == [["1", "sessions not counted yet (figures are lower bounds)"]], tl
    if s["spa"] is not None:
        assert s["spa"]["head"] == ["Metered spend this month is not counted yet."], s["spa"]["head"]
    print("  ok  metered-only month not counted yet: the metered line says so")


def test_legacy_evidence_is_a_figure_or_tokens_not_the_label():
    """A legacy row with $0 and no tokens (its transcript yields no events) is not 'not
    counted yet' forever; one with a non-zero old figure and no token totals still is."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    db = _usage_db([], [])
    c = sqlite3.connect(db)
    c.executemany("INSERT INTO sessions (session_id, cli_source, last_activity, cost_usd, "
                  "cost_basis, cost_complete) VALUES (?, 'claude', ?, ?, 'legacy', 0)",
                  [("zero", ts, 0.0), ("old", ts, 12.5)])
    c.commit()
    c.close()
    d = _usage_get(db, now=datetime.now(timezone.utc).isoformat())
    assert (d["month"]["uncounted_sessions"], d["coverage"]["uncounted"],
            d["coverage"]["legacy_uncounted"], d["coverage"]["legacy"]) == (1, 1, 1, 2), d
    print("  ok  uncounted evidence: tokens or a non-zero figure; the legacy label alone is not")


def test_a_bad_flat_plan_fails_only_the_clis_that_inherit_it():
    """A non-text flat plan is an error for a CLI that takes its plan from [billing], never
    for one whose plan comes from its own table or that is per use with no plan — OpenCode
    keeps its recorded billed figure."""
    bad = '[billing]\nplan = 5\n'
    oc = sbconfig.billing_for("opencode", _cfg(bad))
    assert (oc["mode"], oc["cost_provider"], oc["plan"]) == ("api", "source", ""), oc
    own = sbconfig.billing_for("codex", _cfg(bad + '[billing.codex]\nplan = "Plus"\nmonthly_usd = 20\n'))
    assert (own["plan"], own["monthly_usd"]) == ("Plus", 20), own
    try:
        sbconfig.billing_for("claude", _cfg(bad))
    except sbconfig.BillingConfigError as e:
        assert e.table == "[billing]", e.table
    else:
        raise AssertionError("claude inherits the bad flat plan")
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    db = _usage_db([("o1", "opencode", ts, "eval"), ("c1", "claude", ts, "a")],
                   [_ue("o1-e", "o1", "opencode", ts[:19] + "Z", model="portkey/glm-5.1",
                        source_usd=0.25, output_tokens=9),
                    _ue("c1-e", "c1", "claude", ts[:19] + "Z", list_usd=1.0, output_tokens=1)])
    d = _usage_get(db, now=datetime.now(timezone.utc).isoformat(), billing=bad)
    assert [e["source"] for e in d["billing_errors"]] == ["claude"], d["billing_errors"]
    assert d["month"]["billed_usd"] == 0.25, d["month"]
    src = {r["source"]: r for r in d["by_source"]}
    assert src["opencode"]["billed_usd"] == 0.25 and src["opencode"]["billing"]["mode"] == "api", src
    print("  ok  bad flat plan: only CLIs that inherit it fail; OpenCode keeps its billed figure")


if __name__ == "__main__":
    print("Session Browser cost-accounting tests")
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for fn in tests:
        try:
            fn()
        except Exception as e:  # noqa: BLE001 — report, keep running the rest
            failures += 1
            print(f"  FAIL {fn.__name__}: {e}")
    if failures:
        print(f"\n{failures}/{len(tests)} test(s) FAILED.")
        sys.exit(1)
    print(f"\nAll {len(tests)} tests passed.")
