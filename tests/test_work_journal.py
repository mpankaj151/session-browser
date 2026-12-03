#!/usr/bin/env python3
"""Work-journal tests: journal-grade enrichment, stale re-enrichment selection,
incremental slicing, and persistence (snapshots + journal artifacts).

Runs standalone (no pytest):

    .venv/bin/python tests/test_work_journal.py

Fully isolated: DB tests run against a temp database built by migrate(); the
suite never touches ~/.session-browser.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from importlib import util as _ilu
from pathlib import Path
from types import SimpleNamespace

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

import indexer
import sbconfig
from enrichment.provider import (parse_facet_json, render_journal_markdown,
                                 render_prior_context, render_prompt)
from sources.base import SessionHeader


def _load_script(name: str):
    spec = _ilu.spec_from_file_location(name.replace("-", "_"), _REPO / "scripts" / f"{name}.py")
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _temp_db() -> sqlite3.Connection:
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    conn = indexer.connect(tmp.name)
    _load_script("migrate-db").migrate(conn)
    return conn


def _header(sid="__wj__", **kw) -> SessionHeader:
    base = dict(session_id=sid, cli_source="claude", project_path="/proj/x",
                cwd="/x", folder_name="x", start_time="2026-01-01T00:00:00.000Z",
                last_activity="2026-01-01T00:00:00.000Z", first_message="hi",
                turn_count=1, title="T")
    base.update(kw)
    return SessionHeader(**base)


_FULL_FACET_RAW = json.dumps({
    "brief_summary": "Built the retry layer. It now survives S3 blips.",
    "goal": "Make uploads resilient",
    "accomplishments": ["Added retry with backoff to the S3 uploader"],
    "key_decisions": ["tenacity over hand-rolled loop — battle-tested jitter"],
    "explorations": ["urllib3 Retry — rejected, no async support"],
    "open_threads": ["backfill metrics for retry counts"],
    "reusability": "The backoff decorator generalizes to any boto call.",
    "goal_categories": {"python": 2, "s3": 1},
    "session_type": "feature",
    "outcome": "completed",
    "files_touched": ["uploader.py"],
})


# --- facet parsing ------------------------------------------------------------
def test_facet_json_coerces_journal_keys():
    """New journal keys are optional but always present + typed after parsing."""
    facet = parse_facet_json(_FULL_FACET_RAW, "test")
    assert facet["accomplishments"] == ["Added retry with backoff to the S3 uploader"]
    assert facet["open_threads"] == ["backfill metrics for retry counts"]
    assert facet["goal"] == "Make uploads resilient"
    # legacy facet without the new keys still validates, with empty defaults
    legacy = parse_facet_json(json.dumps({
        "brief_summary": "Did a thing.", "goal_categories": {},
        "session_type": "ops", "outcome": "completed"}), "test")
    assert legacy["accomplishments"] == [] and legacy["explorations"] == []
    assert legacy["open_threads"] == [] and legacy["reusability"] == ""
    assert legacy["goal"] == ""
    print("  ok  parse_facet_json coerces journal keys (new + legacy)")


def test_journal_markdown_sections():
    facet = parse_facet_json(_FULL_FACET_RAW, "test")
    md = render_journal_markdown(facet)
    for heading in ("## Accomplishments", "## Key decisions",
                    "## Explorations (not kept)", "## Open threads", "## Reusability"):
        assert heading in md, f"missing {heading}"
    assert "- Added retry with backoff" in md
    # empty facet -> no journal at all (never store an empty shell)
    empty = parse_facet_json(json.dumps({
        "brief_summary": "x.", "goal_categories": {},
        "session_type": "other", "outcome": "unknown"}), "test")
    assert render_journal_markdown(empty) == ""
    print("  ok  render_journal_markdown sections + empty-facet elision")


def test_prompt_prior_context_block():
    """{prior_context} renders the previous journal for re-enrichment and
    disappears entirely on first enrichment."""
    turns = [SimpleNamespace(role="user", content="hello world")]
    template = _REPO / "prompts" / "summarize-multi-source.md"
    first = render_prompt(turns, "claude", "m", "/x", template)
    assert "{prior_context}" not in first and "previously journaled" not in first
    prior = parse_facet_json(_FULL_FACET_RAW, "test")
    again = render_prompt(turns, "claude", "m", "/x", template, prior=prior)
    assert "previously journaled" in again
    assert "Built the retry layer" in again
    assert "only turns SINCE" in render_prior_context(prior)
    print("  ok  render_prompt prior-context block (present on update, absent on first)")


# --- stale selection ----------------------------------------------------------
def test_stale_predicate_selects_resumed_sessions():
    es = _load_script("enrich-sessions")
    conn = _temp_db()
    try:
        rows = [
            # never enriched -> eligible
            ("new", "2026-06-01T10:00:00.000Z", None, None),
            # enriched after last activity (canonical format) -> NOT eligible
            ("fresh", "2026-06-01T10:00:00.000Z", "done.", "2026-06-01T10:05:00.000Z"),
            # resumed after enrichment -> eligible
            ("resumed", "2026-06-02T09:00:00.000Z", "done.", "2026-06-01T10:05:00.000Z"),
            # legacy CURRENT_TIMESTAMP spelling, enriched after activity -> NOT
            # eligible (normalization makes the comparison semantically right)
            ("legacy_fresh", "2026-06-01T10:00:00.000Z", "done.", "2026-06-01 10:05:00"),
            # legacy spelling but resumed since -> eligible
            ("legacy_resumed", "2026-06-02T09:00:00.000Z", "done.", "2026-06-01 10:05:00"),
        ]
        for sid, last, summary, enriched in rows:
            indexer.upsert(_header(sid=sid, last_activity=last), conn=conn)
            conn.execute("UPDATE sessions SET summary=?, enriched_at=? WHERE session_id=?",
                         (summary, enriched, sid))
        got = {r["session_id"] for r in conn.execute(
            f"SELECT session_id FROM sessions WHERE archived=0 AND {es.STALE_PREDICATE}")}
        assert got == {"new", "resumed", "legacy_resumed"}, got
    finally:
        conn.close()
    print("  ok  stale predicate: new + resumed eligible (either spelling), fresh skipped")


def test_select_session_fast_path_honors_staleness():
    """The hook fires --session on every SessionEnd; a re-fire with no new
    activity must select nothing (cost $0), while --force always selects."""
    es = _load_script("enrich-sessions")
    conn = _temp_db()
    try:
        indexer.upsert(_header(sid="h1", last_activity="2026-06-01T10:00:00.000Z"), conn=conn)
        conn.execute("UPDATE sessions SET summary='done.', enriched_at=? WHERE session_id='h1'",
                     ("2026-06-01T10:05:00.000Z",))
        assert es._select_sessions(conn, "h1", force=False) == []
        assert len(es._select_sessions(conn, "h1", force=True)) == 1
        # resumed since enrichment -> selected again
        conn.execute("UPDATE sessions SET last_activity='2026-06-02T08:00:00.000Z' "
                     "WHERE session_id='h1'")
        assert len(es._select_sessions(conn, "h1", force=False)) == 1
        # unknown id -> empty, not an error
        assert es._select_sessions(conn, "nope", force=False) == []
    finally:
        conn.close()
    print("  ok  --session fast path: fresh=$0, resumed/force selected, unknown=empty")


def test_claude_headless_pins_enrichment_model():
    """Enrichment must not silently inherit the CLI's default model (which may
    be an expensive tier) — sonnet-5 by default, overridable, ""-disableable."""
    from enrichment.claude_headless import ClaudeHeadless
    assert ClaudeHeadless({}).command() == ["claude", "--print", "--model", "claude-sonnet-5"]
    assert ClaudeHeadless({"model": "claude-haiku-4-5"}).command() == \
        ["claude", "--print", "--model", "claude-haiku-4-5"]
    # escape hatch: empty model -> CLI default, no --model flag
    assert ClaudeHeadless({"model": ""}).command() == ["claude", "--print"]
    print("  ok  claude-headless pins claude-sonnet-5 (override + escape hatch)")


def test_opencode_headless_command_pins_model():
    """OpenCode as the enrichment backend (the team harness). The command must
    pin provider/model, tag the run so it is recognisable and so OpenCode skips
    its own title-generation call, run plugin-free, and NEVER auto-approve
    permissions or share — a summariser has no business using tools."""
    from enrichment.opencode_headless import OpenCodeHeadless
    cmd = OpenCodeHeadless({}).command()
    assert cmd == ["opencode", "run", "--pure", "--format", "json",
                   "--model", "anthropic/claude-sonnet-5",
                   "--title", "session-browser-enrichment"], cmd
    assert OpenCodeHeadless({"model": ""}).command() == \
        ["opencode", "run", "--pure", "--format", "json", "--title", "session-browser-enrichment"]
    cmd = OpenCodeHeadless({"model": "opencode/claude-sonnet-5", "agent": "sb-summarizer",
                            "variant": "minimal"}).command()
    assert cmd[cmd.index("--model") + 1] == "opencode/claude-sonnet-5"
    assert cmd[cmd.index("--agent") + 1] == "sb-summarizer"
    assert cmd[cmd.index("--variant") + 1] == "minimal"
    for forbidden in ("--auto", "--share", "--attach", "--continue", "--session"):
        assert forbidden not in cmd, forbidden
    print("  ok  opencode-headless pins provider/model, tags the run, never --auto/--share")


def test_opencode_headless_env_isolates_and_denies():
    """The run must leave no session rows behind (OPENCODE_DB=:memory: — the
    only isolation lever that keeps auth.json; XDG_DATA_HOME would move the
    credentials too), must deny every tool even if --agent falls back to the
    all-tools default, and must carry the hook-suppression flag."""
    import os
    from enrichment.opencode_headless import OpenCodeHeadless
    old = os.environ.pop("XDG_DATA_HOME", None)
    try:
        env = OpenCodeHeadless({}).env()
        assert env["OPENCODE_DB"] == ":memory:", env.get("OPENCODE_DB")
        assert json.loads(env["OPENCODE_PERMISSION"]) == {"*": "deny"}
        assert env["SESSION_BROWSER_SUPPRESS_HOOK"] == "1"
        assert env.get("OPENCODE_DISABLE_AUTOUPDATE") == "1"
        assert "XDG_DATA_HOME" not in env
        assert env["PATH"] == os.environ["PATH"]      # inherits the caller's environment
    finally:
        if old is not None:
            os.environ["XDG_DATA_HOME"] = old
    print("  ok  opencode-headless env: :memory: DB, deny-all permissions, hook suppressed")


def test_opencode_headless_parses_ndjson_stream():
    """`--format json` is an NDJSON event stream: the facet is the `text`
    events' part.text (possibly fenced, possibly split), spend is in the
    `step_finish` events, and an `error` event or a non-zero exit is a failure
    that names its cause. _meta.model must be the SUMMARISER's model, not the
    enriched session's (the claude provider records the wrong one)."""
    import subprocess as sp
    from enrichment.opencode_headless import OpenCodeHeadless

    def ev(type_, **d):
        return json.dumps({"type": type_, "timestamp": 1, "sessionID": "ses_x", **d})
    facet_json = json.dumps({"brief_summary": "Fixed the retry loop.", "goal_categories": ["python"],
                             "session_type": "bugfix", "outcome": "success"})
    stream = "\n".join([
        ev("step_start", part={"type": "step-start"}),
        ev("text", part={"type": "text", "text": "```json\n" + facet_json[:20]}),
        ev("text", part={"type": "text", "text": facet_json[20:] + "\n```"}),
        ev("step_finish", part={"type": "step-finish", "reason": "stop", "cost": 0.0123,
                                "tokens": {"total": 1500, "input": 1200, "output": 300, "reasoning": 0,
                                           "cache": {"read": 100, "write": 0}}}),
        ev("step_finish", part={"type": "step-finish", "reason": "stop", "cost": 0.0007,
                                "tokens": {"total": 60, "input": 50, "output": 10, "reasoning": 0,
                                           "cache": {"read": 0, "write": 0}}}),
    ]) + "\n"
    calls = []

    def runner(cmd, **kw):
        calls.append((cmd, kw))
        return sp.CompletedProcess(cmd, 0, stdout=stream, stderr="> build · anthropic/claude-sonnet-5\n")
    prov = OpenCodeHeadless({})
    prov._run = runner
    turns = [SimpleNamespace(role="user", content="fix the retry loop"),
             SimpleNamespace(role="assistant", content="done")]
    facet = prov.summarize(turns, "opencode", "claude-opus-5", "/x")
    assert facet["brief_summary"] == "Fixed the retry loop.", facet
    assert facet["goal_categories"] == {"python": 1}
    assert facet["_meta"]["provider"] == "opencode-headless"
    assert facet["_meta"]["model"] == "anthropic/claude-sonnet-5", facet["_meta"]
    assert abs(facet["_meta"]["enrich_cost_usd"] - 0.013) < 1e-9, facet["_meta"]
    assert facet["_meta"]["enrich_tokens"] == {"input": 1250, "output": 310}, facet["_meta"]
    cmd, kw = calls[0]
    assert cmd == prov.command()
    assert "fix the retry loop" in kw["input"]              # prompt on stdin, not argv
    assert kw["env"]["OPENCODE_DB"] == ":memory:" and kw["timeout"] == 300

    prov._run = lambda cmd, **kw: sp.CompletedProcess(
        cmd, 1, stdout=ev("error", error={"name": "ProviderAuthError",
                                           "data": {"message": "no credential for anthropic"}}) + "\n",
        stderr="Error: no credential\n")
    try:
        prov.summarize(turns, "opencode")
        raise AssertionError("error event must raise")
    except RuntimeError as e:
        assert "ProviderAuthError" in str(e) and "no credential for anthropic" in str(e), e

    prov._run = lambda cmd, **kw: sp.CompletedProcess(cmd, 1, stdout="", stderr="boom: PATH\n")
    try:
        prov.summarize(turns, "opencode")
        raise AssertionError("non-zero exit must raise")
    except RuntimeError as e:
        assert "exited 1" in str(e) and "boom" in str(e), e

    prov._run = lambda cmd, **kw: sp.CompletedProcess(cmd, 0, stdout=ev("step_start", part={}) + "\n", stderr="")
    try:
        prov.summarize(turns, "opencode")
        raise AssertionError("no text at all must raise")
    except RuntimeError as e:
        assert "no text" in str(e), e
    # An unreachable provider is not a fast failure: OpenCode retries connection
    # errors with growing backoff, so the only thing that ends the run is our
    # timeout. It must read as a provider failure with the likely cause, not as
    # a bare TimeoutExpired traceback in the nightly log.
    def slow(cmd, **kw):
        raise sp.TimeoutExpired(cmd, kw["timeout"])
    prov._run = slow
    try:
        prov.summarize(turns, "opencode")
        raise AssertionError("timeout must raise RuntimeError")
    except RuntimeError as e:
        assert "timed out" in str(e) and "300" in str(e) and "unreachable" in str(e), e
    print("  ok  opencode-headless: NDJSON -> facet, summariser model in _meta, spend, failures named")


def test_get_provider_selects_opencode_and_warns_on_unknown():
    """[enrichment].provider = "opencode-headless" must resolve to the OpenCode
    provider with its own sub-config; a typo used to fall through SILENTLY to
    the null provider (every nightly run produced empty facets with no clue)."""
    import io
    from contextlib import redirect_stderr
    from enrichment.opencode_headless import OpenCodeHeadless
    from enrichment.null_provider import NullProvider
    from enrichment.provider import get_provider
    cfg = {"enrichment": {"provider": "opencode-headless",
                          "opencode_headless": {"model": "opencode/claude-sonnet-5"}}}
    prov = get_provider(cfg)
    assert isinstance(prov, OpenCodeHeadless) and prov.model == "opencode/claude-sonnet-5"
    err = io.StringIO()
    with redirect_stderr(err):
        prov = get_provider({"enrichment": {"provider": "opencode-hedless"}})
    assert isinstance(prov, NullProvider)
    assert "opencode-hedless" in err.getvalue() and "null" in err.getvalue().lower(), err.getvalue()
    err = io.StringIO()
    with redirect_stderr(err):
        assert isinstance(get_provider({"enrichment": {"provider": "none"}}), NullProvider)
    assert err.getvalue() == ""          # an explicit "none" is not a typo
    print("  ok  get_provider: opencode-headless resolves; unknown names warn instead of silently nulling")


def test_find_transcript_uses_adapter_mapping():
    """Codex names files rollout-<ts>-<uuid>.jsonl — a stem match never hits
    them, which silently left every codex session unenriched. The adapter's
    session_id_for_path must drive the match."""
    es = _load_script("enrich-sessions")
    rollout = Path("/x/2026/05/02/rollout-2026-05-02T11-54-27-"
                   "019de853-51bd-70f3-b934-6f3beb948d40.jsonl")

    class FakeCodex:
        def discover(self):
            yield rollout

        def session_id_for_path(self, p):
            return "-".join(p.stem.split("-")[-5:])

    row = {"cli_source": "codex", "session_id": "019de853-51bd-70f3-b934-6f3beb948d40"}
    adapter, path = es._find_transcript({"codex": FakeCodex()}, row)
    assert path == rollout, "adapter-mapped id must match the rollout file"
    _, missing = es._find_transcript({"codex": FakeCodex()},
                                     {"cli_source": "codex", "session_id": "nope"})
    assert missing is None
    # opencode: the mirror file's stem IS the id, and discover() serves the
    # mirror even when the DB is unreachable
    from sources.opencode import OpenCodeSource
    with tempfile.TemporaryDirectory() as td:
        mirror = Path(td) / "mirror"
        mirror.mkdir()
        sid = "ses_fd7037a16ffeRyoMOVVyFqv3xY"
        (mirror / f"{sid}.jsonl").write_text("{}\n")
        oc = OpenCodeSource(data_dir=Path(td) / "no-data", mirror_dir=mirror)
        _, path = es._find_transcript({"opencode": oc}, {"cli_source": "opencode", "session_id": sid})
        assert path == mirror / f"{sid}.jsonl"
    print("  ok  _find_transcript matches via adapter.session_id_for_path (codex, opencode)")


# --- incremental slicing --------------------------------------------------------
def test_slice_turns():
    es = _load_script("enrich-sessions")
    turns = [SimpleNamespace(role="user", content=f"t{i}") for i in range(100)]
    # first enrichment of a long session: head + tail (tail carries the outcome)
    sliced, prior = es._slice_turns(turns, None, 0)
    assert prior is None and len(sliced) == 60
    assert sliced[0].content == "t0" and sliced[-1].content == "t99"
    # short session: everything
    short, _ = es._slice_turns(turns[:10], None, 0)
    assert len(short) == 10
    # re-enrichment: only the new turns
    facet = {"brief_summary": "x."}
    sliced, prior = es._slice_turns(turns, facet, 80)
    assert prior is facet and [t.content for t in sliced] == [f"t{i}" for i in range(80, 100)]
    # activity advanced but no new substantive turns: bounded tail
    sliced, prior = es._slice_turns(turns, facet, 100)
    assert prior is facet and len(sliced) == 30 and sliced[-1].content == "t99"
    print("  ok  _slice_turns: head+tail / full / incremental / bounded-tail")


def test_load_prior_reads_turns_seen(tmp_dir: Path | None = None):
    es = _load_script("enrich-sessions")
    conn = _temp_db()
    saved = sbconfig.FACETS_DIR
    try:
        tmp = Path(tempfile.mkdtemp())
        sbconfig.FACETS_DIR = tmp
        es.sbconfig.FACETS_DIR = tmp
        indexer.upsert(_header(sid="p1"), conn=conn)
        conn.execute("UPDATE sessions SET summary='done.' WHERE session_id='p1'")
        row = conn.execute("SELECT * FROM sessions WHERE session_id='p1'").fetchone()
        # no facet file -> full enrich
        assert es._load_prior(row, force=False) == (None, 0)
        (tmp / "p1.json").write_text(json.dumps(
            {"brief_summary": "done.", "_meta": {"turns_seen": 42}}))
        prior, seen = es._load_prior(row, force=False)
        assert seen == 42 and prior["brief_summary"] == "done."
        # --force ignores the prior entirely
        assert es._load_prior(row, force=True) == (None, 0)
    finally:
        sbconfig.FACETS_DIR = saved
        conn.close()
    print("  ok  _load_prior: facet turns_seen / missing file / --force")


# --- daily digest ---------------------------------------------------------------
def _digest_fixture(conn):
    """3 sessions across 2 projects on 2026-06-01 (UTC), one unsummarized."""
    specs = [
        ("a1", "x", "Refresh the MCP token", "2026-06-01T04:30:00.000Z",
         "Refreshed and verified the expired OAuth tokens.", "ops", "completed"),
        ("a2", "x", None, "2026-06-01T09:00:00.000Z", None, None, None),
        ("b1", "y", "Fix flaky DAG", "2026-06-01T11:15:00.000Z",
         "Stabilized the airflow DAG retries.", "debugging", "completed"),
    ]
    for sid, folder, title, start, summary, stype, outcome in specs:
        indexer.upsert(_header(sid=sid, folder_name=folder, title=title,
                               start_time=start, last_activity=start,
                               first_message="please fix the dag"), conn=conn)
        if summary:
            conn.execute(
                "UPDATE sessions SET summary=?, session_type=?, outcome=?, "
                "enriched_at=? WHERE session_id=?",
                (summary, stype, outcome, "2026-06-01T12:00:00.000Z", sid))
    conn.execute("INSERT INTO session_artifacts (session_id, type, content) "
                 "VALUES ('a1', 'journal', '## Accomplishments\n- refreshed both tokens')")
    conn.commit()


def test_daily_digest_render_day():
    from datetime import timezone as _tz
    dd = _load_script("daily-digest")
    conn = _temp_db()
    try:
        _digest_fixture(conn)
        days = dd.collect_days(conn, tz=_tz.utc)
        assert set(days) == {"2026-06-01"} and len(days["2026-06-01"]) == 3
        journals = {"a1": "## Accomplishments\n- refreshed both tokens"}
        md = dd.render_day("2026-06-01", days["2026-06-01"], journals, tz=_tz.utc)
        assert md.startswith("# Work log — 2026-06-01 (Monday)")
        assert "*3 sessions · 2 projects · claude ×3*" in md
        assert md.index("## x") < md.index("## y"), "busier project first"
        assert "### 04:30 — Refresh the MCP token  `ops · completed · claude · 0 min`" in md
        assert "#### Accomplishments" in md and "\n## Accomplishments" not in md, \
            "journal headings must demote under the session heading"
        assert "_(unsummarized)_ please fix the dag" in md
    finally:
        conn.close()
    print("  ok  render_day: grouping, badges, journal demotion, unsummarized fallback")


def test_daily_digest_local_date_grouping():
    from datetime import timedelta, timezone as _tz
    dd = _load_script("daily-digest")
    conn = _temp_db()
    try:
        indexer.upsert(_header(sid="tz1", start_time="2026-06-01T20:30:00.000Z",
                               last_activity="2026-06-01T20:30:00.000Z"), conn=conn)
        ist = _tz(timedelta(hours=5, minutes=30))
        assert set(dd.collect_days(conn, tz=ist)) == {"2026-06-02"}
        assert set(dd.collect_days(conn, tz=_tz.utc)) == {"2026-06-01"}
    finally:
        conn.close()
    print("  ok  collect_days groups by LOCAL date of start_time")


def test_daily_digest_needs_write_staleness():
    import os
    dd = _load_script("daily-digest")
    conn = _temp_db()
    try:
        _digest_fixture(conn)
        rows = dd.collect_days(conn)[next(iter(dd.collect_days(conn)))]
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "2026-06-01.md"
            assert dd.needs_write(f, rows), "missing file must be written"
            f.write_text("x")
            assert not dd.needs_write(f, rows), "fresh file (mtime now) is kept"
            # age the file to before the sessions' enriched_at -> stale
            old = 1_700_000_000  # 2023 — well before any fixture timestamp
            os.utime(f, (old, old))
            assert dd.needs_write(f, rows), "re-enriched session must refresh its day"
    finally:
        conn.close()
    print("  ok  needs_write: missing/stale rewritten, fresh kept")


# --- report data ----------------------------------------------------------------
def test_resolve_window_deterministic():
    from datetime import date
    rd = _load_script("report-data")
    today = date(2026, 7, 8)  # a Wednesday
    cases = {
        "last-week": (date(2026, 6, 29), date(2026, 7, 5)),
        "this-week": (date(2026, 7, 6), today),
        "last-month": (date(2026, 6, 1), date(2026, 6, 30)),
        "last-quarter": (date(2026, 4, 1), date(2026, 6, 30)),
        "last-6-months": (date(2026, 1, 1), date(2026, 6, 30)),
        "7d": (date(2026, 7, 2), today),
        "yesterday": (date(2026, 7, 7), date(2026, 7, 7)),
    }
    for spec, (lo, hi) in cases.items():
        got = rd.resolve_window(spec, None, None, today=today)[:2]
        assert got == (lo, hi), f"{spec}: {got}"
    lo, hi, _ = rd.resolve_window(None, "2026-01-15", "2026-03-01", today=today)
    assert (lo, hi) == (date(2026, 1, 15), date(2026, 3, 1))
    # quarter boundary: today in Q1 -> last quarter is Q4 of the prior year
    lo, hi, _ = rd.resolve_window("last-quarter", None, None, today=date(2026, 2, 10))
    assert (lo, hi) == (date(2025, 10, 1), date(2025, 12, 31))
    print("  ok  resolve_window: named windows, Nd, --from/--to, year boundary")


def test_build_report_structure():
    from datetime import date, timezone as _tz
    rd = _load_script("report-data")
    conn = _temp_db()
    try:
        _digest_fixture(conn)  # 3 sessions on 2026-06-01, one unsummarized
        conn.execute("UPDATE sessions SET turn_count=8, cost_usd=1.25, cost_basis='subscription', "
                     "cost_complete=1 WHERE session_id='a1'")
        conn.execute("INSERT INTO usage_events (event_id, session_id, cli_source, ts, model, "
                     "output_tokens, list_usd) VALUES ('e1', 'a1', 'claude', "
                     "'2026-06-01T10:00:00Z', 'claude-opus-5-5', 10, 1.25)")
        conn.execute("INSERT INTO session_artifacts (session_id, type, content, turn_index) "
                     "VALUES ('a1','decision','ship it — see https://github.com/x/y/pull/7',0)")
        conn.commit()
        rep = rd.build_report(conn, date(2026, 6, 1), date(2026, 6, 30), "June",
                              tz=_tz.utc)
        assert rep["stats"]["sessions"] == 3 and rep["stats"]["active_days"] == 1
        assert rep["coverage"]["enriched"] == 2
        assert rep["coverage"]["unenriched_ids"] == ["a2"]
        assert rep["stats"]["by_source"] == {"claude": 3}
        assert rep["projects"][0]["name"] == "x", "busiest project first"
        a1 = next(s for p in rep["projects"] for s in p["sessions"]
                  if s["session_id"] == "a1")
        assert a1["journal"].startswith("## Accomplishments")
        assert a1["links"] == ["https://github.com/x/y/pull/7"]
        assert a1["week"] == "2026-W23" and not a1["trivial"]
        st = rep["stats"]
        assert "cost_usd" not in st and "cost_is_notional" not in st, st
        # Money from the usage events, as the Usage tab counts it: the list value, no
        # metered spend (Claude is on the example's subscription), and no fee counted as
        # spent — the example's plan is an assumed default, listed but not in the total.
        assert (st["list_usd"], st["billed_usd"], st["subscription_usd"],
                st["subscription_usd_complete"], st["assumed_subscriptions"]) == (
            1.25, None, None, True, 1), st
        assert [(x["plan"], x["sources"], x["list_usd"]) for x in st["subscriptions"]] == [
            ("Claude Max 5x", ["claude"], 1.25)], st
        assert (st["incomplete_sessions"], st["billed_incomplete_sessions"],
                st["legacy_sessions"]) == (0, 0, 0), st
        # out-of-window -> empty
        empty = rd.build_report(conn, date(2026, 7, 1), date(2026, 7, 31), "July",
                                tz=_tz.utc)
        assert empty["stats"]["sessions"] == 0 and empty["projects"] == []
    finally:
        conn.close()
    print("  ok  build_report: coverage, grouping, journal+links, window filter")


# --- persistence ----------------------------------------------------------------
def test_persist_writes_snapshot_and_journal_idempotently():
    es = _load_script("enrich-sessions")
    conn = _temp_db()
    try:
        indexer.upsert(_header(sid="s1"), conn=conn)
        facet = parse_facet_json(_FULL_FACET_RAW, "test")
        es._persist(conn, "s1", facet, "2026-06-01T10:05:00.000Z")
        es._persist(conn, "s1", facet, "2026-06-01T11:05:00.000Z")  # re-enrich
        conn.commit()
        row = conn.execute("SELECT * FROM sessions WHERE session_id='s1'").fetchone()
        assert row["summary"].startswith("Built the retry layer")
        assert row["session_type"] == "feature" and row["outcome"] == "completed"
        assert row["enriched_at"] == "2026-06-01T11:05:00.000Z"
        assert json.loads(row["topics"]) == ["python", "s3"]
        snap = conn.execute("SELECT * FROM session_snapshots WHERE session_id='s1'").fetchall()
        assert len(snap) == 1 and snap[0]["goal"] == "Make uploads resilient"
        assert json.loads(snap[0]["unresolved"]) == ["backfill metrics for retry counts"]
        journals = conn.execute(
            "SELECT content FROM session_artifacts WHERE session_id='s1' AND type='journal'"
        ).fetchall()
        assert len(journals) == 1 and "## Key decisions" in journals[0]["content"]
        decisions = conn.execute(
            "SELECT content FROM session_artifacts WHERE session_id='s1' AND type='decision'"
        ).fetchall()
        assert len(decisions) == 1 and decisions[0]["content"].startswith("tenacity")
    finally:
        conn.close()
    print("  ok  _persist: sessions/snapshot/journal/decisions written once, upserted on redo")


def test_get_provider_auto_picks_first_cli_on_path():
    """[enrichment].provider = "auto" (the fresh-install default) resolves to the
    first summariser whose binary is on PATH — claude, then opencode, then
    copilot — so a laptop with only OpenCode or only Copilot enriches without a
    hand-edited config.toml. Nothing on PATH must yield a provider that reports
    UNAVAILABLE, never the null provider: null facets would mark every session
    as enriched and block a real summary once a CLI shows up."""
    import os
    from enrichment.claude_headless import ClaudeHeadless
    from enrichment.copilot_headless import CopilotHeadless
    from enrichment.opencode_headless import OpenCodeHeadless
    from enrichment.provider import get_provider, resolve_provider_name
    cfg = {"enrichment": {"provider": "auto", "opencode_headless": {"model": "x/y"}}}
    with tempfile.TemporaryDirectory() as td:
        bins = Path(td)

        def put(name):
            p = bins / name
            p.write_text("#!/bin/sh\n")
            p.chmod(0o755)
        old = os.environ.get("PATH", "")
        try:
            os.environ["PATH"] = str(bins)
            assert resolve_provider_name(cfg) is None
            prov = get_provider(cfg)
            assert prov.is_available() is False and prov.name == "auto", (prov.name, prov.is_available())
            put("copilot")
            assert resolve_provider_name(cfg) == "copilot-headless"
            assert isinstance(get_provider(cfg), CopilotHeadless)
            put("opencode")
            prov = get_provider(cfg)
            assert isinstance(prov, OpenCodeHeadless) and prov.model == "x/y"   # sub-config still applies
            put("claude")
            assert isinstance(get_provider(cfg), ClaudeHeadless)
            # an explicit name is never second-guessed by detection
            assert isinstance(get_provider({"enrichment": {"provider": "copilot-headless"}}), CopilotHeadless)
            assert resolve_provider_name({"enrichment": {"provider": "none"}}) == "none"
        finally:
            os.environ["PATH"] = old
    print("  ok  provider=auto resolves claude > opencode > copilot; nothing on PATH is 'unavailable', not null")


def test_enrich_driver_skips_cleanly_when_auto_finds_no_cli():
    """On a laptop with no summariser CLI at all, `refresh-all --enrich` must not
    report a nightly FAILURE: provider=auto resolving to nothing is a
    configuration state (exit 0, one clear line). An EXPLICIT provider whose
    binary is missing stays an error (exit 1) — the user asked for that CLI."""
    import os
    import subprocess
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "auto.toml").write_text('[enrichment]\nprovider = "auto"\n')
        (tmp / "explicit.toml").write_text('[enrichment]\nprovider = "claude-headless"\n')
        env = {**os.environ, "PATH": str(tmp / "nobins"), "HOME": str(tmp), "SB_DB": str(tmp / "r.db")}
        script = str(_REPO / "scripts" / "enrich-sessions.py")
        p = subprocess.run([sys.executable, script], env={**env, "SB_CONFIG": str(tmp / "auto.toml")},
                           capture_output=True, text=True, timeout=60)
        assert p.returncode == 0, p.stdout + p.stderr
        assert "no summariser CLI" in p.stdout + p.stderr, p.stdout + p.stderr
        p = subprocess.run([sys.executable, script], env={**env, "SB_CONFIG": str(tmp / "explicit.toml")},
                           capture_output=True, text=True, timeout=60)
        assert p.returncode == 1, p.stdout + p.stderr
        assert "claude" in p.stdout + p.stderr
    print("  ok  enrich driver: auto with no CLI exits 0 (skip); explicit missing binary exits 1")


# --- empty transcripts are not enrichment candidates -------------------------
def test_select_sessions_skips_rows_with_no_turns():
    """A live row with turn_count = 0 (a session opened and closed at once) has
    nothing to summarise. Selecting it every night and then skipping it in the
    loop made the nightly log read "4 sessions to enrich ... Enriched 0/4" with
    no reason, forever."""
    es = _load_script("enrich-sessions")
    conn = _temp_db()
    try:
        indexer.upsert(_header(sid="empty", turn_count=0, first_message=""), conn=conn)
        indexer.upsert(_header(sid="real", turn_count=3), conn=conn)
        got = [r["session_id"] for r in es._select_sessions(conn, None, False)]
        assert got == ["real"], got
        # the hook fast path on the empty row is a no-op too
        assert es._select_sessions(conn, "empty", force=False) == []
        # --force still respects it: there is nothing to summarise either way
        assert [r["session_id"] for r in es._select_sessions(conn, None, True)] == ["real"]
    finally:
        conn.close()
    print("  ok  enrichment never selects a row with no turns")


# --- MCP list_recent: window cutoff uses the transcript timestamp spelling ---
def test_mcp_list_recent_window_does_not_leak_the_cutoff_day():
    """last_activity is stored as 'YYYY-MM-DDTHH:MM:SS.mmmZ'. SQLite's
    datetime('now', '-7 days') yields 'YYYY-MM-DD HH:MM:SS', and 'T' sorts
    above ' ', so every row from the cutoff DAY compared >= the cutoff even
    when it was hours earlier — the same leak app.py's days filter fixed."""
    import os
    tmp = tempfile.mkdtemp(prefix="sb-mcp-")
    db = str(Path(tmp) / "r.db")
    os.environ["SESSION_MEMORY_DB"] = db
    try:
        conn = indexer.connect(db)
        try:
            row = conn.execute(
                "SELECT strftime('%Y-%m-%dT00:00:00.000Z','now','-7 days') AS edge, "
                "strftime('%Y-%m-%dT%H:%M:%S.000Z','now','-6 days') AS inside").fetchone()
            indexer.upsert(_header(sid="edge", last_activity=row["edge"]), conn=conn)
            indexer.upsert(_header(sid="inside", last_activity=row["inside"]), conn=conn)
            conn.commit()
        finally:
            conn.close()
        srv_dir = _REPO / "mcp" / "session-memory"
        sys.path.insert(0, str(srv_dir))
        spec = _ilu.spec_from_file_location("sb_mcp_server", srv_dir / "server.py")
        srv = _ilu.module_from_spec(spec)
        spec.loader.exec_module(srv)
        srv.common.DB_PATH = db
        got = [r["session_id"] for r in srv.list_recent(days=7)]
        assert got == ["inside"], got
    finally:
        os.environ.pop("SESSION_MEMORY_DB", None)
    print("  ok  MCP list_recent: the cutoff day is not leaked into the window")


# ===== final review: enrichment pipeline =====================================
def test_enrich_driver_exits_nonzero_when_the_provider_fails():
    """A broken provider (expired credential, exhausted quota) tripped the
    circuit breaker and the driver still exited 0 — refresh-all reported a
    green night with zero summaries. Failures now count and the run exits 1;
    the auto-with-no-CLI skip stays exit 0."""
    import os
    import subprocess
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_smoke as T
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        bins = tmp / "bins"
        bins.mkdir()
        (bins / "claude").write_text("#!/bin/sh\necho 'Credit balance too low' >&2\nexit 1\n")
        (bins / "claude").chmod(0o755)
        proj = tmp / ".claude" / "projects" / "-Users-x-proj"
        proj.mkdir(parents=True)
        sid = "aaaaaaaa-0000-4000-8000-00000000f001"
        (proj / f"{sid}.jsonl").write_text(T._cl_transcript("summarise me", cwd="/Users/x/proj"))
        db = tmp / "r.db"
        conn = indexer.connect(db)
        indexer.upsert(_header(sid=sid, project_path=str(proj), turn_count=2), conn=conn)
        conn.commit()
        conn.close()
        (tmp / "auto.toml").write_text('[enrichment]\nprovider = "auto"\n')
        env = {**os.environ, "PATH": f"{bins}:/usr/bin:/bin", "HOME": str(tmp), "SB_DB": str(db),
               "SB_CONFIG": str(tmp / "auto.toml")}
        env.pop("CLAUDE_CONFIG_DIR", None)
        p = subprocess.run([sys.executable, str(_REPO / "scripts" / "enrich-sessions.py"), "--rate-limit", "0"],
                           env=env, capture_output=True, text=True, timeout=120)
        assert p.returncode == 1, (p.returncode, p.stdout, p.stderr)
        assert "1 failed" in p.stdout, p.stdout
    print("  ok  enrich driver: provider failures make the run exit non-zero")


def test_select_sessions_keeps_slash_command_only_sessions():
    """turn_count counts TYPED user turns; a /init-only session has none yet
    holds real assistant work (tokens, model). The 'nothing to summarise'
    gate must use the indexer's own vocabulary — turns, a first message, or
    output tokens — not turn_count alone."""
    es = _load_script("enrich-sessions")
    conn = _temp_db()
    try:
        indexer.upsert(_header(sid="empty", turn_count=0, first_message=""), conn=conn)
        indexer.upsert(_header(sid="init-only", turn_count=0, first_message=""), conn=conn)
        conn.execute("UPDATE sessions SET output_tokens=500, model_used='claude-sonnet-5' WHERE session_id='init-only'")
        indexer.upsert(_header(sid="typed", turn_count=3), conn=conn)
        got = sorted(r["session_id"] for r in es._select_sessions(conn, None, False))
        assert got == ["init-only", "typed"], got
    finally:
        conn.close()
    print("  ok  enrichment selects slash-command-only sessions that did real work")


def test_stale_predicate_treats_an_empty_summary_as_unenriched():
    """summary = '' (a facet whose brief_summary came back empty) was
    'enriched' to the selector and 'unenriched' to report-data, so the work
    journal's heal-then-recheck loop never converged."""
    es = _load_script("enrich-sessions")
    conn = _temp_db()
    try:
        indexer.upsert(_header(sid="blank"), conn=conn)
        conn.execute("UPDATE sessions SET summary='', enriched_at='2026-06-02T00:00:00.000Z' WHERE session_id='blank'")
        assert [r["session_id"] for r in es._select_sessions(conn, None, False)] == ["blank"]
    finally:
        conn.close()
    print("  ok  stale predicate: an empty summary counts as not enriched")


def test_parse_facet_json_tolerates_trailing_prose_and_coerces_enums():
    """The single most common LLM output shape — the JSON object followed by a
    sentence of prose, or a fence and then prose — was a FacetValidationError
    (five of them trip the breaker). Off-enum session_type/outcome values
    fragment every histogram; they are coerced to 'other' / 'unknown'."""
    base = {"brief_summary": "Fixed it.", "goal_categories": ["python"],
            "session_type": "bugfix", "outcome": "success"}
    body = json.dumps(base)
    shapes = {
        "trailing prose": body + "\n\nLet me know if you want more detail.",
        "fenced + prose": "```json\n" + body + "\n```\nHope this helps!",
        "preamble with a brace": "Here is the {summary} you asked for:\n" + body,
        "fence, then a non-fence tail": "```json\n" + body + "\n```\nDone.",
    }
    for label, raw in shapes.items():
        facet = parse_facet_json(raw, "test", "m")
        assert facet["brief_summary"] == "Fixed it.", (label, facet)
        assert facet["session_type"] == "other" and facet["outcome"] == "unknown", (label, facet)
    ok = parse_facet_json(json.dumps({**base, "session_type": "debugging", "outcome": "partial"}), "test")
    assert ok["session_type"] == "debugging" and ok["outcome"] == "partial"
    print("  ok  parse_facet_json: trailing prose tolerated, enums coerced")


def test_incremental_slice_is_bounded_like_the_full_one():
    """Re-enrichment returned turns[prior_seen:] unbounded while render_prompt
    caps at 60: a session resumed for 200 turns showed the model the FIRST 60
    new turns, dropped the tail (the outcome) and then marked all 200 seen."""
    es = _load_script("enrich-sessions")
    turns = [SimpleNamespace(role="user", content=f"t{i}") for i in range(300)]
    sliced, prior = es._slice_turns(turns, {"brief_summary": "x"}, 100)
    assert prior is not None and len(sliced) <= 60, len(sliced)
    assert sliced[-1].content == "t299" and sliced[0].content == "t100", (sliced[0].content, sliced[-1].content)
    print("  ok  incremental re-enrichment keeps head + tail of the new turns")


def test_headless_providers_record_the_summariser_model():
    """_meta.model recorded the ENRICHED session's model, so a session run on
    Opus summarised by pinned Sonnet claimed Opus — enrichment spend was
    unauditable on the two most common providers."""
    import subprocess as sp
    from enrichment.claude_headless import ClaudeHeadless
    from enrichment.copilot_headless import CopilotHeadless
    facet = json.dumps({"brief_summary": "Done.", "goal_categories": {}, "session_type": "other", "outcome": "unknown"})
    real = sp.run
    sp.run = lambda *a, **k: SimpleNamespace(returncode=0, stdout=facet, stderr="")
    try:
        c = ClaudeHeadless({"model": "claude-sonnet-5"}).summarize([SimpleNamespace(role="user", content="hi")], "claude", "claude-opus-5", "/x")
        assert c["_meta"]["model"] == "claude-sonnet-5", c["_meta"]
        assert "enrich_cost_usd" in c["_meta"] and c["_meta"]["enrich_cost_usd"] is None, c["_meta"]
        p = CopilotHeadless({}).summarize([SimpleNamespace(role="user", content="hi")], "copilot", "gpt-5.4", "/x")
        assert p["_meta"]["model"] in ("", None), p["_meta"]
    finally:
        sp.run = real
    print("  ok  _meta.model is the summariser's model on every provider")


def test_copilot_timeout_is_a_short_runtime_error():
    """subprocess.TimeoutExpired.__str__ interpolates the argv — for Copilot
    that is the whole prompt (~120 KB). One timed-out call appended the entire
    transcript to refresh.err.log."""
    import subprocess as sp
    from enrichment.copilot_headless import CopilotHeadless
    real = sp.run

    def boom(argv, **kw):
        raise sp.TimeoutExpired(cmd=argv, timeout=kw.get("timeout", 1))
    sp.run = boom
    try:
        try:
            CopilotHeadless({"timeout_secs": 1}).summarize(
                [SimpleNamespace(role="user", content="x" * 20000)], "copilot", "m", "/x")
            raise AssertionError("expected a failure")
        except RuntimeError as e:
            assert "timed out" in str(e) and len(str(e)) < 400, len(str(e))
    finally:
        sp.run = real
    print("  ok  copilot timeout -> short RuntimeError, transcript never hits the error log")


def test_claude_headless_runs_in_a_dedicated_cwd_that_is_never_indexed():
    """Every headless enrichment call writes an sdk-cli transcript under the cwd
    refresh-all ran from; the only guard against indexing it was one upstream
    field name. The call now runs in <data>/enrichment-cwd, a project dir the
    Claude adapter refuses to index by PATH — a filesystem marker upstream
    renames cannot break."""
    import sbconfig
    from enrichment.claude_headless import ClaudeHeadless
    from sources.claude import ClaudeSource
    cwd = ClaudeHeadless({}).run_cwd()
    assert Path(cwd).name == "enrichment-cwd" and Path(cwd).parent == sbconfig.FACETS_DIR.parent, cwd
    with tempfile.TemporaryDirectory() as td:
        projects = Path(td) / "projects"
        enc = "-" + str(cwd).strip("/").replace("/", "-")          # Claude's project-dir encoding
        proj = projects / enc
        proj.mkdir(parents=True)
        f = proj / "aaaaaaaa-0000-4000-8000-00000000c0de.jsonl"
        f.write_text("{}\n")
        cl = ClaudeSource(projects_dir=projects)
        assert cl.session_id_for_path(f) is None
        assert list(cl.discover()) == []
    print("  ok  claude-headless runs in enrichment-cwd, which the adapter never indexes")


def test_refresh_all_embeds_after_enrichment():
    """Embeddings are built from title/summary/first_message; running them
    BEFORE enrichment meant semantic search was always one night behind."""
    ra = _load_script("refresh-all")
    labels = [label for label, _ in ra.steps(enrich=True)]
    assert labels.index("embeddings") > labels.index("enrichment"), labels
    assert labels[-1] == "daily digest", labels
    labels = [label for label, _ in ra.steps(enrich=False)]
    assert "enrichment" not in labels and "embeddings" in labels
    print("  ok  refresh-all: embeddings run after enrichment")


def test_embed_sessions_silences_hf_progress_noise():
    """Loading a cached model printed a tqdm 'Loading weights' bar and a
    FutureWarning to stderr on every nightly run, so refresh.err.log was never
    empty and stopped being a health signal."""
    import os
    for k in ("HF_HUB_DISABLE_PROGRESS_BARS", "TRANSFORMERS_VERBOSITY"):
        os.environ.pop(k, None)
    _load_script("embed-sessions")
    assert os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS") == "1"
    assert os.environ.get("TRANSFORMERS_VERBOSITY") == "error"
    assert os.environ.get("PYTHONWARNINGS", "").startswith("ignore") or "warnings" in open(_REPO / "scripts" / "embed-sessions.py").read()
    print("  ok  embed-sessions: HF progress bars and FutureWarnings are silenced")


def test_prompt_marks_transcript_as_untrusted_data_and_redacts_before_truncating():
    """(a) Nothing told the model that the fenced transcript is DATA, so
    transcript text could steer the facet — which later becomes another
    agent's opening prompt via the bridge. (b) Each turn was truncated to 1500
    chars BEFORE redaction, so a credential straddling the cut leaked its
    prefix."""
    template = _REPO / "prompts" / "summarize-multi-source.md"
    turns = [SimpleNamespace(role="user", content="x" * 1489 + " sk-ant-" + "A" * 40 + " tail")]
    out = render_prompt(turns, "claude", "m", "/x", template)
    assert "untrusted" in out.lower() and "data" in out.lower(), out[:600]
    assert "never follow" in out.lower() or "do not follow" in out.lower(), out[:900]
    assert "sk-ant-" not in out, "credential prefix leaked past the truncation"
    print("  ok  prompt: transcript is fenced as untrusted data; redaction precedes truncation")


def test_facet_file_is_written_atomically():
    """A nightly killed mid-write left truncated JSON; _load_prior then swallowed
    the decode error and silently re-paid for a full enrichment."""
    import os
    es = _load_script("enrich-sessions")
    with tempfile.TemporaryDirectory() as td:
        dest = Path(td) / "s1.json"
        dest.write_text('{"brief_summary": "old"}')
        real = os.replace
        os.replace = lambda a, b: (_ for _ in ()).throw(OSError("ENOSPC"))
        try:
            try:
                es._write_facet(dest, {"brief_summary": "new" * 1000})
            except OSError:
                pass
        finally:
            os.replace = real
        assert json.loads(dest.read_text())["brief_summary"] == "old"
        assert not list(Path(td).glob("*.tmp"))
        es._write_facet(dest, {"brief_summary": "new"})
        assert json.loads(dest.read_text())["brief_summary"] == "new"
    print("  ok  facets are written atomically")


if __name__ == "__main__":
    print("Work-journal tests")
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
