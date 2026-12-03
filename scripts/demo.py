#!/usr/bin/env python3
"""Demo mode — see the full UI in 30 seconds with zero of your own sessions.

Seeds a throwaway database with synthetic sessions (no personal data), then
launches the web UI pointed at it. Nothing touches your real registry, archive
or CLI directories: the demo writes its own config override (SB_CONFIG) so the
reasoning archive and the Claude projects dir live in the same temp folder —
which is also what lets one archived demo session be genuinely restorable.

    sb demo                  # or: .venv/bin/python scripts/demo.py
    sb demo --port 7699      # another port (default: [ui].port, 7655)

Vocabulary (docs/GLOSSARY.md): a *session* is one conversation with a coding CLI; a
*transcript* is the file the CLI writes while it happens; *enrichment* is the summary a
model writes about a finished session; *archived* means the transcript is gone but the row
remains; *restore* means copying a saved transcript back so the session is live again.

HOW THE SANDBOX WORKS. Two environment variables, both set at import time, before any
module that resolves a path is imported:
  * SB_DB      the registry file to use — a fresh demo.db in the temp directory.
  * SB_CONFIG  a config.toml written on the fly. sbconfig layers it over
               config.toml.example, so it only has to override two settings: the reasoning
               archive directory and the Claude projects directory. Everything else (ports,
               providers, thresholds) comes from the shipped defaults.
That second override is the load-bearing one. It is what lets this demo show a REAL archive
lifecycle instead of a screenshot of one: the archived session below gets a genuine
transcript written into the temp tree and a genuine byte-for-byte copy in the temp
reasoning archive, so the UI's Restore button runs the same restore.py code path as on real
data, finds the copy, writes it back into the temp Claude projects directory and re-indexes
the row as live. Because both directories are inside the temp tree, nothing in ~/.claude,
~/.session-browser or ~/claude-reasoning-archive is read or written at any point.

The demo seeds one row per entry in the two tables below, with the usage events the
cost pass would have stored for each (one per billed API response: a Claude session
with a subagent's responses, an OpenCode session on a gateway model with no list price
but a recorded cost, Codex, Copilot with premium requests, and one archived session
from before per-response accounting with no events at all), rolls every session up
exactly as the nightly pass does (usage.rollup_session), so the Usage tab and every card
show the real cost display. It then starts the real Flask app in-process (not a mock)
and serves it.

Nothing reaches the real registry: SB_DB is set before any project module is imported,
so sbconfig.DB_PATH — the one path every reader and writer opens — is the demo's file,
and main() refuses to serve if it is not. A Bridge clicked in the demo writes its primer
beside that registry (sbconfig.bridges_dir(): <temp dir>/bridges/), so the sandbox holds
everything the demo writes. Nothing cleans up the temp directory: it is a
mkdtemp under the system temp dir, and leaving it lets you poke at demo.db afterwards.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from importlib import util as _ilu
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

# Point the whole stack at a temp tree BEFORE importing anything that resolves
# paths. mkdtemp gives a fresh private (0700) dir — a fixed /tmp name would
# collide (and race) with other users on a shared host.
_TMP = Path(tempfile.mkdtemp(prefix="session-browser-demo-"))
_DB = _TMP / "demo.db"
# Arguments are parsed up here, at import time, because the port has to be in the config
# file before session-ui/app.py is imported and reads it.
_ARGS = argparse.ArgumentParser(description="Session Browser demo on synthetic data")
_ARGS.add_argument("--port", type=int, default=None, help="UI port (default: [ui].port from config)")
_OPTS = _ARGS.parse_args()
# A minimal config.toml. sbconfig layers it over config.toml.example, so only the two
# directories that MUST be redirected are named — everything else inherits the defaults.
# The archive dir is where transcript copies are kept; the projects dir is where the Claude
# adapter looks for transcripts. Together they make the archived session restorable inside
# the sandbox.
_override = [
    "[reasoning]", f'archive_dir = "{_TMP / "archive"}"',
    "[sources.claude]", f'projects_dir = "{_TMP / "claude" / "projects"}"',
]
if _OPTS.port:
    _override += ["[ui]", f"port = {_OPTS.port}"]
(_TMP / "config.toml").write_text("\n".join(_override) + "\n")
# Set BEFORE the first project import below: sbconfig reads both at import time, and every
# other module takes its paths from sbconfig.
os.environ["SB_DB"] = str(_DB)
os.environ["SB_CONFIG"] = str(_TMP / "config.toml")

import indexer  # noqa: E402


def _load(name: str):
    """Import a sibling script by file name, e.g. _load("migrate-db").

    Needed because these file names contain hyphens, which are not legal in a Python module
    name, so a plain `import` cannot reach them.
    """
    spec = _ilu.spec_from_file_location(name.replace("-", "_"), _REPO / "scripts" / f"{name}.py")
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _iso(dt: datetime) -> str:
    """Format a timestamp the way Claude Code writes them, e.g. 2026-09-11T08:12:04.000Z.

    The whole tool sorts on these strings directly, so the fixed width and the trailing Z
    matter: they make lexical order equal chronological order.
    """
    return dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")


# The live sessions. Invented, not sampled from anyone's history — the point is to show the
# UI (four different CLIs, a spread of dates, topics, costs and outcomes) with no personal
# data anywhere. `tokens` is the session total; seed() splits it into the four token
# buckets in realistic proportions. `days_ago` positions the row on the timeline.
# `cost` is the session's value at API list price — or, for OpenCode, the cost OpenCode
# recorded (its gateway model has no list price). seed() turns each row into usage events.
# (title, source, model, folder, turns, summary, topics, type, outcome, tokens, cost, days_ago)
_DEMO = [
    ("Add JWT auth to the FastAPI service", "claude", "claude-opus-5", "api-server", 42,
     "Implemented OAuth2 password flow with JWT access + refresh tokens, pydantic settings for secrets, and pytest coverage for expiry and role checks.",
     ["python", "security", "api"], "feature", "completed", 3_600_000, 4.31, 0),
    ("Fix flaky Playwright checkout tests", "claude", "claude-sonnet-5", "webshop", 27,
     "Root-caused the flake to a race between cart hydration and the payment iframe; replaced sleeps with locator assertions and stubbed the gateway.",
     ["testing", "debugging"], "bugfix", "completed", 1_300_000, 0.87, 0),
    ("Migrate the blog to Astro content collections", "copilot", "gpt-5.4", "blog", 33,
     "Moved 120 markdown posts into typed content collections with zod frontmatter schemas and view transitions between pages.",
     ["astro", "frontend"], "refactor", "completed", 1_100_000, 1.42, 1),
    ("Design the payment webhook retry strategy", "codex", "gpt-5.5", "api-server", 18,
     "Compared outbox-table polling vs queue-backed retries; chose the outbox pattern for exactly-once semantics and sketched the migration.",
     ["architecture", "planning"], "planning", "partial", 2_100_000, 2.05, 1),
    ("Wire the GLM gateway into the eval harness", "opencode", "zai/glm-5.1", "eval-harness", 24,
     "Added a provider adapter for the team's GLM gateway, normalised its token accounting, and made the eval harness pick models per suite.",
     ["python", "tooling"], "feature", "completed", 910_000, 0.31, 2),
    ("Set up CI pipeline with matrix builds", "copilot", "claude-haiku-4.5", "webshop", 15,
     "GitHub Actions workflow with a python/node matrix, dependency caching, and a release job gated on the full test suite.",
     ["ci-cd", "tooling"], "feature", "completed", 217_000, 0.09, 4),
    ("Profile and fix the slow dashboard query", "claude", "claude-opus-5", "analytics", 51,
     "EXPLAIN ANALYZE showed a seq scan on events; added a partial covering index and an hourly materialized view. P95 4.2s -> 80ms.",
     ["postgres", "performance"], "bugfix", "completed", 6_900_000, 6.78, 5),
    ("Brainstorm plugin architecture for the CLI", "codex", "gpt-5.5", "devtool", 22,
     "Explored entry-point discovery vs a manifest registry; settled on a hybrid with lazy loading and a capability handshake.",
     ["architecture", "python"], "planning", "completed", 1_300_000, 1.90, 12),
    ("Refactor the auth module for testability", "claude", "claude-sonnet-5", "api-server", 30,
     "Extracted the token service behind a protocol, injected the clock, and removed the global session singleton so tests can run in parallel.",
     ["python", "testing"], "refactor", "completed", 2_400_000, 1.55, 20),
]


def _events(sid: str, src: str, model: str, tokens: int, cost: float, ts: str,
            subagent: bool = False) -> list:
    """The usage events the cost pass would store for one demo session: `tokens` split
    20/5/72/3 (input / output / cache read / cache write — a long real session is mostly
    cached history re-read cheaply), priced at `cost`.

      claude    one main response and, with `subagent`, a subagent's (30% of the work)
      opencode  per message with the cost OpenCode recorded; the gateway model has no
                list price, so list_usd stays None — never a guessed number
      copilot   one aggregate event per model (Copilot records only session totals),
                with its premium requests
      codex     one per response
    """
    import costs
    from usage import UsageEvent
    version = costs.load_pricing().get("version", "")

    def ev(eid, share, **kw):
        t = int(tokens * share)
        return UsageEvent(event_id=f"{sid}:{eid}", session_id=sid, cli_source=src, ts=ts,
                          model=model, input_tokens=int(t * 0.2), output_tokens=int(t * 0.05),
                          cache_read_tokens=int(t * 0.72), cache_write_5m_tokens=int(t * 0.03),
                          price_version=version, **kw)
    if src == "opencode":
        return [ev("m1", 0.6, source_usd=round(cost * 0.6, 6)),
                ev("m2", 0.4, source_usd=round(cost * 0.4, 6))]
    if src == "copilot":
        return [ev(model, 1.0, list_usd=cost, is_aggregate=True,
                   premium_requests=round(tokens / 100_000, 2))]
    if subagent:
        return [ev("main", 0.7, list_usd=round(cost * 0.7, 6)),
                ev("agent", 0.3, list_usd=round(cost * 0.3, 6), is_subagent=True)]
    return [ev("r1", 1.0, list_usd=cost)]


def _price(conn, sid: str, events: list) -> None:
    """Store `events` and roll the session up under its CLI's billing, as the nightly
    cost pass does: token columns, cost_usd, cost_billed_usd, cost_basis and both
    completeness flags, all written together."""
    import sbconfig
    import usage
    usage.replace_session_events(conn, sid, events)
    usage.rollup_session(conn, sid, sbconfig.billing_for(events[0].cli_source))


def seed():
    """Create the demo registry and fill it with the synthetic rows.

    Writes only to the temp tree. Goes through the real indexer.upsert() so the rows have
    exactly the shape the real pipeline produces, fills the enrichment columns directly
    with an UPDATE (normally the LLM enrichment's job), and stores each session's usage
    events and rolls them up through usage.py — the cost pass's own code — so every cost
    on screen carries its cost basis.
    """
    from sources.base import SessionHeader
    conn = indexer.connect(str(_DB))
    _load("migrate-db").migrate(conn)
    now = datetime.now(timezone.utc)
    for i, (title, src, model, folder, turns, summary, topics, stype, outcome, tokens, cost, ago) in enumerate(_DEMO):
        # `hours=i` spreads rows that share a days_ago value across the day, so the list is
        # never a block of identical timestamps.
        ts = now - timedelta(days=ago, hours=i)
        # Deliberately shaped like a UUID but obviously fake, so a demo row can never be
        # mistaken for a real session id if a demo database is ever opened by accident.
        sid = f"demo-{i:04d}-0000-0000-000000000000"
        h = SessionHeader(session_id=sid, cli_source=src, project_path=f"/demo/{folder}",
                          cwd=f"/demo/{folder}", folder_name=folder, start_time=_iso(ts),
                          last_activity=_iso(ts), first_message=summary, turn_count=turns,
                          title=title, model_used=model)
        indexer.upsert(h, conn=conn)
        import json as _json
        # The columns enrichment fills later: summary, topics, type, outcome.
        conn.execute(
            "UPDATE sessions SET summary=?, topics=?, session_type=?, outcome=? WHERE session_id=?",
            (summary, _json.dumps(topics), stype, outcome, sid))
        # The first Claude session spawned a subagent: its responses are the session's too.
        _price(conn, sid, _events(sid, src, model, tokens, cost, _iso(ts), subagent=(i == 0)))
    conn.commit()
    _seed_archived(conn, now)
    conn.commit()
    conn.close()


# Two sessions whose transcripts "aged out" (Claude Code's cleanupPeriodDays):
# one still has a raw copy in the reasoning archive and can be restored with
# one click; the other never got one and is metadata-only.
# ("Aged out" = the CLI deleted the transcript itself; Claude Code removes files older than
# its cleanupPeriodDays, 30 by default. The row survives, which is the whole reason this
# tool exists.) The trailing flag in each tuple is has_copy — whether a copy reached the
# vault in time. The pair is deliberate: the Archived tab must show BOTH a restorable row
# and an unrestorable one, so what Restore can and cannot do is visible, not implied.
# Their days_ago values (41, 48) are past the 30-day cleanup window on purpose.
_ARCHIVED = [
    ("Prototype the rate limiter middleware", "claude", "claude-opus-5", "api-server", 19,
     "Sketched a token-bucket limiter as ASGI middleware with per-route budgets and a Redis-backed store; left the tests for later.",
     ["python", "api"], "feature", "partial", 1_900_000, 1.62, 41, True),
    ("Spike: swap the search index to SQLite FTS5", "codex", "gpt-5.4", "devtool", 11,
     "Measured FTS5 against the old grep-based search on 30k docs; 40x faster, but the tokenizer needs a custom stemmer.",
     ["research", "performance"], "research", "completed", 640_000, 0.55, 48, False),
]


def _seed_archived(conn, now: datetime) -> None:
    """Seed the two archived rows, one of them genuinely restorable.

    For the restorable one this writes a real (tiny) transcript and hands it to
    reasoning.archive_raw(), the same function the nightly pipeline uses — so the vault
    ends up holding a real copy at a real path, and the UI's Restore button exercises the
    production code path rather than a stub.
    """
    import json as _json
    from sources.base import SessionHeader
    import reasoning
    # Claude Code names a project directory after the working directory with the path
    # separators turned into hyphens, so /demo/api-server becomes "-demo-api-server". The
    # demo reproduces that exactly, because restore.py computes the destination the same
    # way and would otherwise put the file back where nothing looks for it.
    projects = _TMP / "claude" / "projects" / "-demo-api-server"
    projects.mkdir(parents=True, exist_ok=True)
    for i, (title, src, model, folder, turns, summary, topics, stype, outcome, tokens, cost, ago, has_copy) in enumerate(_ARCHIVED):
        ts = now - timedelta(days=ago, hours=i)
        sid = f"demo-aged-{i:04d}-0000-000000000000"
        # Only the claude row gets a path inside the sandbox's projects tree: restore is
        # decided per row by the owning adapter, which refuses to write outside its own
        # tree. The codex row keeps an invented path and so is honestly not restorable.
        project_path = str(projects) if src == "claude" else f"/demo/{folder}"
        h = SessionHeader(session_id=sid, cli_source=src, project_path=project_path,
                          cwd=f"/demo/{folder}", folder_name=folder, start_time=_iso(ts),
                          last_activity=_iso(ts), first_message=summary, turn_count=turns,
                          title=title, model_used=model)
        indexer.upsert(h, conn=conn)
        conn.execute(
            "UPDATE sessions SET summary=?, topics=?, session_type=?, outcome=? WHERE session_id=?",
            (summary, _json.dumps(topics), stype, outcome, sid))
        if has_copy:
            _price(conn, sid, _events(sid, src, model, tokens, cost, _iso(ts)))
        else:
            # Priced before per-response accounting, its transcript long gone: the old
            # figure is kept and labelled 'legacy' (shown as "(old method)"), with no
            # usage events — exactly what an upgraded registry holds for such a row.
            conn.execute(
                "UPDATE sessions SET input_tokens=?, output_tokens=?, cache_read_tokens=?, "
                "cache_write_tokens=?, cost_usd=?, cost_basis='legacy', cost_complete=0, "
                "billed_complete=0 WHERE session_id=?",
                (int(tokens * 0.2), int(tokens * 0.05), int(tokens * 0.72), int(tokens * 0.03),
                 cost, sid))
        # TRANSCRIPT_MISSING (rather than NOT_A_SESSION) is what keeps these rows visible in
        # the Archived tab and counted in the usage totals — they were real conversations.
        indexer.archive(sid, indexer.TRANSCRIPT_MISSING, conn=conn)
        if has_copy:
            # the nightly refresh copied this transcript into the vault before it aged out
            # A minimal but genuine Claude Code transcript: one JSON object per line, a user
            # message followed by an assistant reply, with the keys the adapter reads
            # (type, uuid, sessionId, cwd, timestamp, message). Small on purpose — it only
            # has to parse and re-index after a restore.
            lines = [
                {"type": "user", "uuid": "u1", "sessionId": sid, "cwd": f"/demo/{folder}", "timestamp": _iso(ts),
                 "message": {"role": "user", "content": title}},
                {"type": "assistant", "uuid": "a1", "sessionId": sid, "timestamp": _iso(ts),
                 "message": {"role": "assistant", "model": model, "content": [{"type": "text", "text": summary}]}},
            ]
            # Written OUTSIDE the projects tree and never moved there: the session must
            # look aged-out (no transcript where the CLI would keep it) while a copy exists
            # in the vault. archive_raw() copies it into <archive>/raw/YYYY/MM/, which is
            # exactly where restore.py will go looking for it.
            transcript = _TMP / f"{sid}.jsonl"
            transcript.write_text("".join(_json.dumps(ln) + "\n" for ln in lines))
            reasoning.archive_raw(transcript, {"session_id": sid, "last_activity": _iso(ts)})


def main():
    """Seed the sandbox and serve the real UI against it until Ctrl-C."""
    import sbconfig
    # The guard behind "nothing touches your real registry": every reader and writer
    # opens sbconfig.DB_PATH, which SB_DB pointed at the sandbox before any import.
    if Path(sbconfig.DB_PATH).resolve() != _DB.resolve():
        raise SystemExit(f"demo: refusing to run — the registry resolves to {sbconfig.DB_PATH}, "
                         f"not the sandbox {_DB}")
    seed()
    print(f"Demo DB seeded ({len(_DEMO)} live + {len(_ARCHIVED)} archived synthetic sessions) at {_DB}")
    # Launch the Flask app in-process; SB_DB is already set so it uses the demo DB.
    # Imported here, not at the top of the file: importing it resolves paths from SB_DB and
    # SB_CONFIG, which are only set once the sandbox above exists.
    sys.path.insert(0, str(_REPO / "session-ui"))
    import app as flask_app
    print(f"Starting the UI at http://{flask_app.HOST}:{flask_app.PORT}  (Ctrl-C to stop; your real data is untouched)")
    flask_app.sbconfig.ensure_dirs()
    flask_app.app.run(host=flask_app.HOST, port=flask_app.PORT, debug=False, threaded=True)


if __name__ == "__main__":
    main()
