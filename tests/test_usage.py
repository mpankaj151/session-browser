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

import indexer  # noqa: E402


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
