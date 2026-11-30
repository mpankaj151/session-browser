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
            "list_usd", "source_usd"} <= ev, ev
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
