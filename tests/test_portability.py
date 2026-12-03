#!/usr/bin/env python3
"""Single-CLI laptop scenarios — the promise that Session Browser works on any
laptop that has ANY ONE of claude / codex / copilot / opencode (or only the
transcripts of one whose binary is gone).

Each scenario seeds ONE CLI's sessions into an isolated HOME, puts only that
CLI's stub binary on a stripped PATH, points the config at an empty override
file (so config.toml.example's defaults apply, exactly like a fresh install),
and runs the REAL scripts as subprocesses: the nightly pipeline, enrichment,
and `cr`. Runs standalone, no pytest:

    .venv/bin/python tests/test_portability.py
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "tests"))

import test_smoke as T  # noqa: E402  — fixture builders live there

FACET = json.dumps({"brief_summary": "Stub summary.", "goal_categories": {"testing": 1},
                    "session_type": "debugging", "outcome": "completed", "key_decisions": ["d1"],
                    "files_touched": [], "accomplishments": ["a1"], "open_threads": [],
                    "goal": "g", "reusability": ""})
CL_SID = "0a1b2c3d-1111-4222-8333-444455556666"
CP_SID = "b2c3d4e5-2222-4333-8444-555566667777"

# Stub CLIs: log every invocation; answer the headless-enrichment call shapes
# each real CLI has (claude: prompt on stdin; copilot: prompt as -p argv;
# opencode: prompt on stdin, NDJSON out) with the fixed facet above.
_STUBS = {
    "claude": r'''echo "claude $*" >> "$STUB_LOG"
case " $* " in *" --print "*) cat >/dev/null; printf '%s' "$FACET";; *) echo "claude-stub $*";; esac''',
    "copilot": r'''echo "copilot $1" >> "$STUB_LOG"
case "$1" in -p) printf '%s' "$FACET";; *) echo "copilot-stub $*";; esac''',
    "codex": r'''echo "codex $*" >> "$STUB_LOG"
echo "codex-stub $*"''',
    "opencode": r'''echo "opencode $*" >> "$STUB_LOG"
case "$1" in
  run) cat >/dev/null
       printf '{"type":"text","part":{"text":%s}}\n' "$FACET_JSON"
       printf '{"type":"step_finish","part":{"cost":0.01,"tokens":{"input":10,"output":5}}}\n';;
  *) echo "opencode-stub $*";;
esac''',
}


def _seed(home: Path, cli: str) -> str:
    """One indexable session for `cli` under home; returns its id."""
    if cli == "claude":
        d = home / ".claude" / "projects" / "-Users-x-proj"
        d.mkdir(parents=True)
        (d / f"{CL_SID}.jsonl").write_text(T._cl_transcript("hello claude", cwd="/Users/x/proj"))
        return CL_SID
    if cli == "codex":   # a COLD rollout: zstd-compressed in place, as Codex does after ~7 days
        T._cx_tree(home / ".codex", T._cx_rollout(), root="sessions", compress=True)
        return T._CX_ID
    if cli == "copilot":
        d = home / ".copilot" / "session-state" / CP_SID
        d.mkdir(parents=True)
        (d / "workspace.yaml").write_text(
            "cwd: /Users/x/proj\nname: hello copilot\n"
            "created_at: 2026-08-01T10:00:00Z\nupdated_at: 2026-08-01T10:05:00Z\n")
        events = [{"type": "session.model_change", "data": {"newModel": "gpt-5.4"}},
                  {"type": "user.message", "data": {"content": "hello copilot"}},
                  {"type": "assistant.message", "data": {"content": "hi there"}}]
        (d / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        return CP_SID
    if cli == "opencode":
        d = home / ".local" / "share" / "opencode"
        d.mkdir(parents=True)
        conn = sqlite3.connect(str(d / "opencode.db"))
        T._oc_schema(conn)
        T._oc_seed(conn)
        conn.close()
        return T._OC_ROOT
    raise ValueError(cli)


class Laptop:
    """An isolated HOME with one CLI's sessions and (optionally) its stub binary."""

    def __init__(self, cli: str, with_binary: bool = True, seed=None):
        self.cli, self.with_binary = cli, with_binary
        self.tmp = Path(tempfile.mkdtemp(prefix=f"sb-laptop-{cli}-"))
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.bins = self.tmp / "bin"
        self.bins.mkdir()
        self.stub_log = self.tmp / "stub.log"
        if with_binary:
            stub = self.bins / cli
            stub.write_text("#!/usr/bin/env bash\n" + _STUBS[cli] + "\n")
            stub.chmod(0o755)
        self.sid = (seed or _seed)(self.home, cli)
        (self.tmp / "config.toml").write_text("# fresh laptop: no overrides\n")
        env = {k: v for k, v in os.environ.items()
               if k not in ("XDG_DATA_HOME", "OPENCODE_DB", "CLAUDE_CONFIG_DIR", "CODEX_HOME")}
        env.update({
            "HOME": str(self.home), "PATH": f"{self.bins}:/usr/bin:/bin",
            "SB_CONFIG": str(self.tmp / "config.toml"),
            "SB_DB": str(self.home / ".session-browser" / "registry.db"),
            # never fetch the embedding model in a test; the step must SKIP, not fail
            "SB_ALLOW_MODEL_DOWNLOAD": "0", "HF_HUB_OFFLINE": "1",
            "STUB_LOG": str(self.stub_log), "FACET": FACET, "FACET_JSON": json.dumps(FACET),
        })
        self.env = env

    def run(self, *cmd: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(list(cmd), env=self.env, capture_output=True, text=True,
                              timeout=600, cwd=str(cwd or self.home))

    def script(self, name: str, *args: str) -> subprocess.CompletedProcess:
        return self.run(sys.executable, str(_REPO / "scripts" / name), *args)

    def rows_by_source(self) -> dict[str, int]:
        db = Path(self.env["SB_DB"])
        if not db.exists():
            return {}
        conn = sqlite3.connect(str(db))
        try:
            return dict(conn.execute("SELECT cli_source, COUNT(*) FROM sessions GROUP BY 1").fetchall())
        finally:
            conn.close()

    def facet(self) -> dict | None:
        p = self.home / ".session-browser" / "facets" / f"{self.sid}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def raw_copies(self) -> list[Path]:
        root = self.home / "claude-reasoning-archive" / "raw"
        # cold Codex copies keep their .jsonl.zst representation
        return sorted(root.rglob(f"{self.sid}*.jsonl*")) if root.exists() else []

    def stub_calls(self) -> list[str]:
        return self.stub_log.read_text().splitlines() if self.stub_log.exists() else []


def _out(p: subprocess.CompletedProcess) -> str:
    return (p.stdout or "") + (p.stderr or "")


def _check_pipeline(lap: Laptop) -> None:
    r = lap.script("refresh-all.py")
    assert r.returncode == 0, f"[{lap.cli}] refresh-all exit {r.returncode}:\n{_out(r)[-1500:]}"
    assert "✗" not in _out(r), _out(r)[-1500:]
    assert lap.rows_by_source() == {lap.cli: 1}, (lap.cli, lap.rows_by_source())
    assert lap.raw_copies(), f"[{lap.cli}] no raw archive copy — the session is not restorable"


def _check_enrichment(lap: Laptop, expect_provider: str | None) -> None:
    r = lap.script("enrich-sessions.py")
    assert r.returncode == 0, f"[{lap.cli}] enrich exit {r.returncode}:\n{_out(r)[-800:]}"
    facet = lap.facet()
    if expect_provider is None:
        assert facet is None and "enrichment skipped" in _out(r), _out(r)[-400:]
        return
    assert facet is not None, f"[{lap.cli}] no facet written:\n{_out(r)[-800:]}"
    assert facet["_meta"]["provider"] == expect_provider, facet["_meta"]
    assert facet["brief_summary"] == "Stub summary."


def _check_resume(lap: Laptop, expect_fragment: str | None) -> None:
    r = lap.run("bash", str(_REPO / "bin" / "resume-here.sh"), lap.sid)
    if expect_fragment is None:   # binary absent: a clear refusal, not exit 127
        assert r.returncode == 1 and "not on PATH" in r.stderr, (r.returncode, _out(r))
        return
    assert r.returncode == 0, (lap.cli, r.returncode, _out(r))
    assert expect_fragment in r.stdout, (lap.cli, r.stdout)


def test_claude_only_laptop():
    lap = Laptop("claude")
    _check_pipeline(lap)
    _check_enrichment(lap, "claude-headless")
    assert any(c.startswith("claude --print") for c in lap.stub_calls()), lap.stub_calls()
    _check_resume(lap, f"claude-stub --resume {lap.sid}")
    print("  ok  claude-only laptop: index, auto-enrich via claude, cr")


def test_codex_only_laptop():
    lap = Laptop("codex")
    _check_pipeline(lap)
    _check_enrichment(lap, None)          # no summariser CLI: clean skip, exit 0
    _check_resume(lap, f"codex-stub resume {lap.sid}")   # cold (.zst) rollout
    print("  ok  codex-only laptop: index a cold rollout, enrichment skips cleanly, cr")


def test_copilot_only_laptop():
    lap = Laptop("copilot")
    _check_pipeline(lap)
    _check_enrichment(lap, "copilot-headless")
    _check_resume(lap, f"copilot-stub --resume={lap.sid}")
    print("  ok  copilot-only laptop: index, auto-enrich via copilot, cr")


def test_opencode_only_laptop():
    lap = Laptop("opencode")
    _check_pipeline(lap)
    assert (lap.home / ".session-browser" / "opencode-mirror" / f"{lap.sid}.jsonl").exists()
    _check_enrichment(lap, "opencode-headless")
    run_call = next((c for c in lap.stub_calls() if c.startswith("opencode run")), "")
    assert "--pure" in run_call and "--auto" not in run_call, run_call
    _check_resume(lap, f"opencode-stub --session {lap.sid}")
    print("  ok  opencode-only laptop: mirror + index, auto-enrich via opencode run, cr")


def test_claude_transcripts_without_binary():
    """The work-laptop trajectory: Claude Code uninstalled, its transcripts
    still on disk. They must stay indexed and restorable; resume says why not."""
    lap = Laptop("claude", with_binary=False)
    _check_pipeline(lap)
    _check_enrichment(lap, None)
    _check_resume(lap, None)
    print("  ok  claude transcripts with no binary: still indexed + archived; cr explains")


# --- the office laptop: OpenCode through Portkey, an old config, a v2 registry ---------
# Three Portkey-routed models, each with the cost OpenCode recorded for it: one OpenAI
# and one Anthropic model pricing.json lists (a list price exists, but the recorded cost
# is what was billed) and a GLM model it never will (no list price at all).
# OpenCode ids are "ses_" + 26 alphanumerics; the adapter skips any other mirror name.
_OFFICE = {"ses_" + tag.ljust(26, "0"): cost for tag, cost in (
    ("officeGpt", ("portkey/gpt-5.4", 0.0412)),
    ("officeClaude", ("portkey/claude-sonnet-4-6", 0.0733)),
    ("officeGlm", ("portkey/glm-5.1", 0.0185)))}

# config.toml as written before the true-cost plan: no [billing.<source>] tables and no
# cost_provider key anywhere.
_PRE_PLAN_CONFIG = """
[billing]
mode = "subscription"
plan = "ChatGPT Business"
monthly_usd = 30

[enrichment]
provider = "auto"
"""


def _seed_office(home: Path, cli: str) -> str:
    """Stub OpenCode mirror files for the three sessions, and a v2 registry holding the
    cost the pre-plan cost pass stored for each (OpenCode's own recorded sum)."""
    import test_usage as U
    mirror = home / ".session-browser" / "opencode-mirror"
    for i, (sid, (model, cost)) in enumerate(sorted(_OFFICE.items())):
        U._mirror(mirror / f"{sid}.jsonl", sid, {model: {
            "input": 1200 + i, "output": 300, "reasoning": 20, "cache_read": 9000,
            "cache_write": 400, "cost": cost}}, last_ms=1_785_542_460_000 + i * 60_000)
    conn = sqlite3.connect(str(home / ".session-browser" / "registry.db"))
    conn.executescript(U._V2_SESSIONS_DDL)
    conn.executemany("INSERT INTO sessions (session_id, cli_source, cost_usd) "
                     "VALUES (?, 'opencode', ?)", [(sid, c) for sid, (_, c) in _OFFICE.items()])
    conn.execute("PRAGMA user_version = 2")
    conn.commit()
    conn.close()
    return sorted(_OFFICE)[0]


_SHOWN = r"""
import importlib.util, json, sys
sys.path.insert(0, sys.argv[1])
spec = importlib.util.spec_from_file_location("sb_app", sys.argv[1] + "/session-ui/app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)
c = app.app.test_client()
sys.path.insert(0, sys.argv[1] + "/mcp/session-memory")
spec = importlib.util.spec_from_file_location("sb_mcp", sys.argv[1] + "/mcp/session-memory/server.py")
mcp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mcp)
rows = c.get("/api/sessions").get_json()
usage = c.get("/api/stats/timeseries").get_json()
print(json.dumps({"rows": {s["session_id"]: s["cost"]["billed_usd"] for s in rows},
                  "complete": {s["session_id"]: s["cost"]["billed_complete"] for s in rows},
                  "mcp": {s["session_id"]: mcp.get_session_summary(s["session_id"])["cost_billed_usd"]
                          for s in rows},
                  "mcp_complete": {s["session_id"]:
                                   mcp.get_session_summary(s["session_id"])["cost_billed_complete"]
                                   for s in rows},
                  "total": sum(r["billed_usd"] for r in usage["by_source"]),
                  "error": usage["error"]}))
"""


def test_office_laptop_opencode_portkey_v2_registry():
    """git pull + the normal nightly run on the office laptop, with no manual step and no
    config edit: the registry migrates itself, the cost pass runs on the new tables, and
    every session still shows the cost OpenCode recorded — the GLM one included."""
    lap = Laptop("opencode", seed=_seed_office)
    (lap.tmp / "config.toml").write_text(_PRE_PLAN_CONFIG)
    r = lap.script("refresh-all.py")
    out = _out(r)
    assert r.returncode == 0, f"refresh-all exit {r.returncode}:\n{out[-1500:]}"
    assert "✗" not in out and "Traceback" not in out, out[-1500:]
    db = sqlite3.connect(lap.env["SB_DB"])
    try:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 4
        rows = {sid: (basis, billed, computed) for sid, basis, billed, computed in db.execute(
            "SELECT session_id, cost_basis, cost_billed_usd, cost_computed_at FROM sessions")}
        flags = {sid: (lc, bc) for sid, lc, bc in db.execute(
            "SELECT session_id, cost_complete, billed_complete FROM sessions")}
        events = {sid: (eid, agg, usd) for sid, eid, agg, usd in db.execute(
            "SELECT session_id, event_id, is_aggregate, source_usd FROM usage_events")}
        n_events = db.execute("SELECT COUNT(*) FROM usage_events").fetchone()[0]
    finally:
        db.close()
    assert set(rows) == set(_OFFICE), rows
    for sid, (_, cost) in _OFFICE.items():
        basis, billed, computed = rows[sid]
        assert basis == "source" and billed == cost and computed, (sid, rows[sid])
        # The recorded cost is the exact billed figure — flagged complete for every model,
        # the GLM one included although it has no list price (its list value is incomplete).
        assert flags[sid][1] == 1, (sid, flags[sid])
    glm = next(sid for sid, (model, _) in _OFFICE.items() if "glm" in model)
    assert flags[glm] == (0, 1), flags
    # The cost pass wrote the new tables: one per-message event per session (each mirror
    # holds one assistant message), carrying the cost OpenCode recorded for it.
    assert n_events == 3, events
    assert events == {sid: (f"msg_{sid[4:]}_0", 0, c) for sid, (_, c) in _OFFICE.items()}, events
    p = lap.run(sys.executable, "-c", _SHOWN, str(_REPO))
    assert p.returncode == 0, _out(p)[-1500:]
    shown = json.loads(p.stdout.strip().splitlines()[-1])
    assert shown["rows"] == {sid: c for sid, (_, c) in _OFFICE.items()}, shown
    assert shown["complete"] == {sid: True for sid in _OFFICE}, shown
    assert shown["mcp"] == shown["rows"] and shown["mcp_complete"] == shown["complete"], shown
    assert shown["error"] is None and abs(shown["total"] - sum(c for _, c in _OFFICE.values())) < 1e-9, shown
    total = round(sum(c for _, c in _OFFICE.values()), 6)          # 0.133
    stats = lap.script("stats-report.py")            # `sb stats`: the all-time line
    all_line = next(ln for ln in stats.stdout.splitlines() if ln.strip().startswith("all"))
    assert stats.returncode == 0 and all_line.split()[-1] == f"${total:.2f}", _out(stats)[-800:]
    assert "Traceback" not in _out(stats), _out(stats)[-800:]
    rep = lap.script("report-data.py", "--window", "all")    # the work-journal report
    assert rep.returncode == 0, _out(rep)[-800:]
    st = json.loads(rep.stdout)["stats"]
    assert st["billed_usd"] == total and st["billed_incomplete_sessions"] == 0, st
    print("  ok  office laptop: v2 registry + pre-plan config + Portkey OpenCode -> recorded "
          "costs in UI, MCP, stats and report")


if __name__ == "__main__":
    print("Session Browser portability scenarios (one CLI per laptop)")
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for fn in tests:
        try:
            fn()
        except Exception as e:  # noqa: BLE001 — report, keep running the rest
            failures += 1
            print(f"  FAIL {fn.__name__}: {e}")
    if failures:
        print(f"\n{failures}/{len(tests)} scenario(s) FAILED.")
        sys.exit(1)
    print(f"\nAll {len(tests)} scenarios passed.")
