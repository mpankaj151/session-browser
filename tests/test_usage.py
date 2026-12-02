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
    """A migrated, empty registry in a temp file — never the user's real DB."""
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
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
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 3
    print("  ok  schema v3: usage_events table, cost provenance columns, user_version=3")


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


def test_default_billing():
    assert usage.default_billing("opencode") == {"mode": "api", "cost_provider": "source"}
    for src in ("claude", "codex", "copilot"):
        assert usage.default_billing(src) == {"mode": "subscription", "cost_provider": "computed"}
    print("  ok  default_billing: OpenCode bills from its own record, the rest are subscriptions")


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
    assert (r["cost_billed_usd"], r["cost_basis"], r["cost_complete"]) == (0.5, "source", 0), r
    # The same events under a subscription: the list price is complete.
    r = usage.rollup_session(conn, "o1", _SUBSCRIPTION)
    assert r["cost_complete"] == 1, r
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
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 3
    idx = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'usage_events'")}
    assert {"idx_usage_session", "idx_usage_ts"} <= idx, idx
    rows = {r[0]: tuple(r[1:]) for r in conn.execute(
        "SELECT session_id, cost_usd, cost_billed_usd, cost_basis, cost_complete FROM sessions")}
    assert rows == {"c1": (6013.52, None, "legacy", 0), "o1": (0.0185, 0.0185, "source", 1),
                    "n1": (None, None, None, None)}, rows
    print("  ok  indexer.connect(): a v2 registry heals to v3 with indexes and cost labels")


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
    assert [s["cost"]["usd"] for s in shown["sessions"]] == [0.0185], shown["sessions"]
    assert abs(shown["usage"]["totals"]["cost"] - 0.0185) < 1e-9, shown["usage"]["totals"]
    assert abs(shown["usage"]["by_source"][0]["cost"] - 0.0185) < 1e-9, shown["usage"]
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


def test_display_cost_prefers_the_source_figure():
    conn = _db_with_session("a")
    conn.executemany("INSERT INTO sessions (session_id, cli_source) VALUES (?, ?)",
                     [("b", "opencode"), ("c", "claude")])
    conn.execute("UPDATE sessions SET cost_usd = 2.0, cost_basis = 'subscription' WHERE session_id = 'a'")
    conn.execute("UPDATE sessions SET cost_usd = 9.0, cost_billed_usd = 0.5, cost_basis = 'source' "
                 "WHERE session_id = 'b'")
    conn.execute("UPDATE sessions SET cost_usd = 3.0 WHERE session_id = 'c'")    # no basis yet
    # A source row with no recorded cost on any model, but a list-priced model: the list
    # figure is shown rather than a blank.
    conn.execute("INSERT INTO sessions (session_id, cli_source, cost_usd, cost_billed_usd, "
                 "cost_basis) VALUES ('d', 'opencode', 4.0, NULL, 'source')")
    got = dict(conn.execute(f"SELECT session_id, {indexer.DISPLAY_COST} FROM sessions").fetchall())
    assert got == {"a": 2.0, "b": 0.5, "c": 3.0, "d": 4.0}, got
    print("  ok  DISPLAY_COST: the source's billed figure for 'source' rows (else its list "
          "price), else cost_usd")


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
    before = usage.rollup_session(conn, sid, usage.default_billing("opencode"))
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
    r = usage.rollup_session(conn, sid, usage.default_billing("opencode"))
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
