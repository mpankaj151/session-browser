#!/usr/bin/env bash
# Health check for the Session Browser install.
#
#   ./bin/doctor.sh        (usually run as `sb doctor`)
#
# Takes no arguments and changes no session data: every section only reads, except that
# the [database] section opens the registry as every tool run does, which upgrades an
# older registry's schema in place (indexer.connect). It is the first thing to run when
# something looks wrong, and the thing to paste into a bug report.
#
# HOW TO READ THE OUTPUT — three marks, and the middle one matters most:
#   green ✓   fine.
#   amber ∼   an OPTIONAL piece is absent, or a normal state that is worth knowing (no
#             transcripts for a CLI you don't use, the ~2 GB search stack skipped by a
#             --lite install, Claude Code not installed here). Not a problem to fix.
#   red   ✗   actually broken: fix this.
#
# SECTIONS, in order: the venv and its libraries; the registry database; costs (price
# table age, unpriced models, legacy figures); "resume sync"
# (duplicate Claude transcripts); which CLIs have transcripts on disk; the enrichment
# summariser; the Claude hook and the OpenCode plugin; the background jobs and the web UI.
#
# `set -uo pipefail` deliberately WITHOUT -e: a health check must report every section
# even when an early one fails. Each Python section is its own short program, so a
# traceback in one cannot take the rest of the report down with it.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$REPO/.venv/bin/python"
# Two tiny printers so the green/amber/red vocabulary is spelled once. The \033[..m
# sequences are terminal colour codes; amber lines are written with printf inline because
# they carry a remedy after the mark.
ok(){ printf "  \033[32m✓\033[0m %s\n" "$1"; }
bad(){ printf "  \033[31m✗\033[0m %s\n" "$1"; }

echo "Session Browser — doctor"
echo "repo: $REPO"

echo "[python & deps]"
if [ -x "$PY" ]; then ok "venv python present"; else bad "venv python missing — run install.sh"; fi
"$PY" - <<'PYEOF'
# Import each requirement by name instead of shelling out to `pip list`: this proves the
# library actually loads on THIS interpreter, which is what the tool needs.
#   flask = the web UI, numpy = semantic search, watchdog = the file watcher,
#   yaml = Copilot's workspace files.
import importlib, sys
for m in ["flask","numpy","watchdog","yaml"]:
    try: importlib.import_module(m); print(f"  \033[32m✓\033[0m import {m}")
    except Exception as e: print(f"  \033[31m✗\033[0m import {m}: {e}")
# optional (--lite installs skip it): absence is a mode, not a failure
try: importlib.import_module("sentence_transformers"); print("  \033[32m✓\033[0m import sentence_transformers")
except Exception: print("  \033[33m∼\033[0m sentence_transformers absent (--lite: semantic search falls back to keyword/full-text)")
# sqlite extension capability (optional fast path)
# Some Python builds (pyenv's, notably) compile sqlite3 without the ability to load
# extensions, which rules out sqlite-vec. That is why vectors are stored as plain bytes
# and compared with numpy instead — see docs/ARCHITECTURE.md. Reported for information:
# the numpy path is fast enough for thousands of sessions, so absence is amber, not red.
import sqlite3
c=sqlite3.connect(":memory:")
# no backslashes inside f-string {} — that's a SyntaxError before Python 3.12 (PEP 701)
loadable = hasattr(c, "enable_load_extension")
mark = "\033[32m✓\033[0m" if loadable else "\033[33m∼\033[0m"
state = "available" if loadable else "absent (numpy backend in use)"
print(f"  {mark} sqlite loadable-extensions {state}")
PYEOF

echo "[database]"
# Three numbers that together say whether the pipeline has actually run: how many sessions
# are indexed, how many have an embedding (semantic search), how many have a reasoning
# trail extracted. A healthy install has the last two close behind the first.
"$PY" - "$REPO" <<'PYEOF'
import sys; sys.path.insert(0, sys.argv[1])   # repo path, NOT cwd — doctor may run from anywhere
import indexer, sbconfig
# Any failure here (a missing or unreadable database, an un-migrated schema) is reported
# as one red line rather than a traceback — doctor exists to be readable when broken.
try:
    c=indexer.connect()
    n=c.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
    e=c.execute("SELECT COUNT(*) FROM session_embeddings").fetchone()[0]
    r=c.execute("SELECT COUNT(*) FROM sessions WHERE reasoning_path IS NOT NULL").fetchone()[0]
    print(f"  \033[32m✓\033[0m db at {sbconfig.DB_PATH}")
    print(f"  \033[32m✓\033[0m {n} sessions · {e} embedded · {r} with reasoning trails")
except Exception as ex:
    print(f"  \033[31m✗\033[0m db error: {ex}")
PYEOF

echo "[costs]"
# Three checks on the cost figures (docs/ARCHITECTURE.md has the cost model):
#   pricing.json age  — list prices are copied by hand from the vendors' pages, and its
#                       "version" is the date they were checked; past 60 days, re-check.
#   unpriced models   — a model used in the last 30 days that pricing.json does not list
#                       by its exact id, on events whose CLI recorded no cost either, has
#                       no cost at all (never a guessed one). A model with a recorded cost
#                       (OpenCode through a gateway) is not a pricing gap and is not listed.
#   legacy rows       — costs written before per-event pricing; compute-costs can re-cost
#                       the ones whose transcript is gone from their raw-vault copy.
#   one example plan  — (v4 registries) a flat [billing] that is exactly the example's
#                       plan and fee, used by more than one subscription CLI in the last
#                       30 days: an info line, since a copied block may be a guess.
# Read-only: the registry is opened with mode=ro, and a registry that does not exist yet,
# or predates the usage_events table (schema v2), simply skips the registry checks.
"$PY" - "$REPO" <<'PYEOF'
import json, sqlite3, sys; sys.path.insert(0, sys.argv[1])
from datetime import date, datetime, timedelta, timezone
import sbconfig
AMBER, GREEN, RED = "\033[33m∼\033[0m", "\033[32m✓\033[0m", "\033[31m✗\033[0m"
try:
    with open(sbconfig.PRICING_PATH) as fh:
        version = str(json.load(fh).get("version", ""))
except Exception as ex:
    version = None
    print(f"  {RED} pricing.json unreadable ({ex}) — the cost pass is skipped until it is fixed")
if version is not None:
    try:
        age = (date.today() - date.fromisoformat(version[:10])).days
    except ValueError:
        print(f"  {AMBER} pricing.json version {version!r} is not a YYYY-MM-DD date — cannot tell its age")
    else:
        if age > 60:
            print(f"  {AMBER} pricing.json is {age} days old (version {version}) — check vendor price pages")
        else:
            print(f"  {GREEN} pricing.json version {version} ({age} days old)")
def registry_checks(conn):
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "usage_events" not in tables:
        return                        # a v2 registry: nothing priced per event yet
    since = (datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%S")
    unpriced = conn.execute(
        "SELECT COALESCE(NULLIF(model, ''), '(no model)'), COUNT(*) FROM usage_events "
        "WHERE list_usd IS NULL AND source_usd IS NULL AND ts >= ? AND input_tokens + output_tokens "
        "+ cache_read_tokens + cache_write_5m_tokens + cache_write_1h_tokens > 0 "
        "GROUP BY 1 ORDER BY 2 DESC, 1", (since,)).fetchall()
    if unpriced:
        print(f"  {AMBER} {len(unpriced)} model(s) used in the last 30 days have no list price in "
              "pricing.json and no cost recorded by their CLI:")
        for model, n in unpriced:
            print(f"      {model} ({n} events)")
    else:
        print(f"  {GREEN} every model used in the last 30 days has a list price or a recorded cost")
    legacy = conn.execute("SELECT COUNT(*) FROM sessions WHERE cost_basis = 'legacy'").fetchone()[0]
    if legacy:
        print(f"  {AMBER} {legacy} session(s) keep a legacy cost figure (written before per-event "
              "pricing) — re-cost from the raw vault: .venv/bin/python scripts/compute-costs.py --legacy-from-vault")
    if conn.execute("PRAGMA user_version").fetchone()[0] < 4:
        return                        # older than v4: the check below is skipped
    # A config.toml copied whole from the example names its flat plan for every CLI with
    # no table of its own. When several subscription CLIs were used under that one plan,
    # say so: they may really be on different plans (doctor cannot know).
    if sbconfig.flat_billing_is_example():
        plan, fee = sbconfig.EXAMPLE_FLAT_PLAN
        shared = []
        for (src,) in conn.execute("SELECT DISTINCT cli_source FROM usage_events "
                                   "WHERE ts >= ? ORDER BY 1", (since,)):
            try:
                b = sbconfig.billing_for(src)
            except ValueError:
                continue
            if (b["mode"] == "subscription" and b["monthly_usd"] == fee
                    and sbconfig.plan_key(b["plan"]) == sbconfig.plan_key(plan)):
                shared.append(src)
        if len(shared) > 1:
            print(f"  {AMBER} [billing] names one plan ({plan}, ${fee}/mo) for {', '.join(shared)} "
                  "— add [billing.<cli>] tables if they are on different plans")
# No registry yet (a fresh install): nothing to check, and nothing is created here.
if sbconfig.DB_PATH.is_file():
    try:
        conn = sqlite3.connect(sbconfig.DB_PATH.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            registry_checks(conn)
        finally:
            conn.close()
    except sqlite3.Error as ex:
        print(f"  {AMBER} cost checks skipped: {ex}")
PYEOF

echo "[resume sync]"
# Checks the side effects of `cr` (bin/resume-here.sh). A symlinked transcript is healthy:
# every directory reads the one canonical file. A session with REAL copies in more than
# one project directory has forked — the two histories drift apart from the moment both
# are used — which happens on filesystems without symlinks, or after copying a tree
# around. scripts/reconcile-sessions.py repairs that while preserving genuine forks.
"$PY" - "$REPO" <<'PYEOF'
import collections, sys; sys.path.insert(0, sys.argv[1])
from pathlib import Path
from sources.registry import _make_claude
proj = _make_claude().projects_dir          # honours $CLAUDE_CONFIG_DIR
real = collections.defaultdict(list)   # session_id -> [dirs] for REAL files
links = 0
if proj.exists():
    for d in proj.iterdir():
        if not d.is_dir(): continue
        for f in d.glob("*.jsonl"):
            if f.is_symlink(): links += 1
            else: real[f.stem].append(d.name)
# More than one REAL file for the same id = diverged copies. Symlinks are counted, not
# collected, precisely because they are never a divergence.
dupes = {k: v for k, v in real.items() if len(v) > 1}
print(f"  \033[32m✓\033[0m {links} resume symlink(s) (always in sync with origin)")
if dupes:
    print(f"  \033[33m∼\033[0m {len(dupes)} session(s) have diverged REAL copies in >1 dir:")
    for sid, dirs in list(dupes.items())[:5]:
        print(f"      {sid[:8]} in {len(dirs)} dirs")
    print("      -> reconcile safely (forks preserved):  scripts/reconcile-sessions.py --apply")
else:
    print("  \033[32m✓\033[0m no diverged copies — every session has a single canonical transcript")
PYEOF

echo "[sources]"
# One line per supported CLI. Two INDEPENDENT facts, deliberately kept apart:
#   is_available()  — are there transcripts on disk for this CLI? That is all indexing,
#                     search, stats and the Archived/Restore flow ever need.
#   has_binary()    — is the CLI itself installed in this shell? Only resume and bridge
#                     need that, so its absence is a note, not a failure.
# A laptop that no longer has Claude Code installed still browses its whole Claude history.
"$PY" - "$REPO" <<'PYEOF'
import contextlib, io, sys; sys.path.insert(0, sys.argv[1])
from sources.registry import build_source_registry
for name,a in build_source_registry().items():
    avail=a.is_available()          # transcripts on disk (indexing never needs the binary)
    hb=getattr(a, "has_binary", None)
    binary="" if hb is None else (" · binary on PATH" if hb() else " · binary NOT on PATH (resume/bridge from this shell will fail)")
    mark="\033[32m✓\033[0m" if avail else "\033[33m∼\033[0m"
    print(f"  {mark} {name}: {'transcripts found' if avail else 'no transcripts yet (nothing to index)'}{binary}")
    # OpenCode 2.x can keep sessions in a v2 store this adapter does not read yet; the
    # adapter's own check (read-only) counts them. No database, an unreadable one or no
    # v2 tables: no line.
    gaps = getattr(a, "_v2_store_gaps", None)
    if callable(gaps) and hasattr(a, "_open_ro"):
        try:
            with contextlib.redirect_stderr(io.StringIO()):   # unreadable: no line at all
                conn = a._open_ro()
            if conn is not None:
                try:
                    for w in gaps(conn):
                        print(f"  \033[33m∼\033[0m {name}: {w}")
                finally:
                    conn.close()
        except Exception:
            pass
PYEOF

echo "[enrichment]"
# "Enrichment" is the one place this tool asks a language model for anything: it runs an
# installed coding CLI non-interactively to summarise a session (title, topics, decisions,
# open threads). This section answers the three questions behind every "my summaries never
# appear" report: which provider is configured, which one that resolved to, and is its
# binary actually on PATH. The default `auto` picks the first of claude / opencode /
# copilot it finds, so the answer differs per machine.
"$PY" - "$REPO" <<'PYEOF'
import shutil, sys; sys.path.insert(0, sys.argv[1])
import sbconfig
from enrichment.provider import _PROVIDERS, get_provider, resolve_provider_name
# `configured` is what config.toml says; `name` is what it resolved to. The label shows
# both when they differ ("auto -> claude-headless"), which is the interesting case.
configured = sbconfig.CONFIG.get("enrichment", {}).get("provider", "auto")
name = resolve_provider_name(sbconfig.CONFIG)
label = f"{configured} -> {name}" if configured == "auto" and name else str(configured)
# Four outcomes, and only the typo is red: no CLI found at all and an explicit "none" are
# both legitimate configurations in which enrichment simply skips.
if name is None:
    print("  \033[33m∼\033[0m provider: auto found no summariser CLI on PATH (claude / opencode / copilot) — "
          "enrichment is skipped; install one or set [enrichment].provider")
elif name == "none":
    print("  \033[33m∼\033[0m provider: none (no LLM summaries)")
elif name not in _PROVIDERS:
    print(f"  \033[31m✗\033[0m provider: {name!r} is not a known provider — summaries will be empty")
else:
    prov = get_provider(sbconfig.CONFIG)
    binary = getattr(prov, "binary", _PROVIDERS[name][2])
    model = getattr(prov, "model", "")
    have = shutil.which(binary) is not None
    mark = "\033[32m✓\033[0m" if have else "\033[31m✗\033[0m"
    print(f"  {mark} provider: {label}  model: {model or '(CLI default)'}  binary: {binary} "
          f"{'found' if have else 'NOT on PATH'}")
PYEOF

echo "[hook]"
# The two instant-indexing integrations: Claude Code's Stop/SessionEnd hook and the
# OpenCode plugin. Both are optional accelerators — the watcher indexes everything anyway
# — so a missing one is amber. A plain grep for the script name is enough here; install.sh
# owns the actual JSON editing. Same $CLAUDE_CONFIG_DIR default as the installer.
SETTINGS="${CLAUDE_CONFIG_DIR:-$HOME/.claude}/settings.json"
if grep -q "session-hook.py" "$SETTINGS" 2>/dev/null; then ok "Claude Stop hook registered"; else
  if command -v claude >/dev/null 2>&1; then
    printf "  \033[33m∼\033[0m Claude Stop hook NOT registered (live indexing still works via watcher; ./install.sh --no-backfill --no-scheduler)\n"
  else
    printf "  \033[33m∼\033[0m Claude Code not installed here — no Stop hook needed\n"
  fi
fi
# The plugin script reports its own state: "installed", "stale..." (a file from an older
# repo path or version — red, because it is loaded and wrong), or anything else meaning
# not installed. `|| echo unknown` keeps a missing/failing script from aborting the line.
OCP_STATUS="$("$PY" "$REPO/scripts/install-opencode-plugin.py" --status 2>/dev/null || echo "unknown")"
case "$OCP_STATUS" in
  installed) ok "OpenCode plugin installed";;
  stale*) printf "  \033[31m✗\033[0m OpenCode plugin %s\n" "$OCP_STATUS";;
  *) printf "  \033[33m∼\033[0m OpenCode plugin not installed (./install.sh --opencode-plugin; the watcher covers OpenCode within seconds)\n";;
esac

echo "[watcher / ui]"
# One line per background job, phrased for the scheduler this OS actually has.
# The two jobs install.sh sets up: the always-on watcher (indexes transcripts as the CLIs
# write them) and the nightly refresh (costs, reasoning trails, search indexes, LLM
# summaries). Without them nothing keeps the registry current, so this is the section to
# check when the UI stops showing today's work.
if [ "$(uname)" = "Darwin" ]; then
  # Capture once; grep against a here-string so `grep -q` closing early can't
  # SIGPIPE launchctl and trip pipefail (which would falsely report "not loaded").
  JOBS="$(launchctl list 2>/dev/null || true)"
  if grep -q sessionbrowser.watcher <<< "$JOBS"; then ok "watcher launchd job loaded"; else
    printf "  \033[33m∼\033[0m watcher launchd job not loaded (./install.sh --no-backfill)\n"; fi
  if grep -q sessionbrowser.refresh <<< "$JOBS"; then ok "nightly refresh job loaded"; else
    printf "  \033[33m∼\033[0m nightly refresh job not loaded (run refresh-all.py manually to update)\n"; fi
elif command -v systemctl >/dev/null 2>&1; then
  if systemctl --user is-active --quiet session-browser-watcher.service 2>/dev/null; then ok "watcher systemd --user unit active"; else
    printf "  \033[33m∼\033[0m watcher systemd --user unit not active (docs/SETUP.md §5)\n"; fi
  if systemctl --user is-active --quiet session-browser-refresh.timer 2>/dev/null; then ok "nightly refresh systemd timer active"; else
    printf "  \033[33m∼\033[0m nightly refresh systemd timer not active (docs/SETUP.md §5; or run refresh-all.py manually)\n"; fi
else
  printf "  \033[33m∼\033[0m no launchd/systemd here — run watcher.py and scripts/refresh-all.py yourself (docs/SETUP.md §5)\n"
fi
# The UI port comes from [ui].port (config.toml) — the same value app.py binds.
# Asking sbconfig rather than hard-coding a number is what makes doctor still correct
# after the documented remedy for a busy port (change [ui].port and restart). The literal
# in the line below is only the fallback for when config cannot be read at all, and a test
# in tests/test_smoke.py greps this file to keep it that way.
UI_PORT="$("$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); import sbconfig; print(int(sbconfig.CONFIG.get("ui", {}).get("port", 7655)))' "$REPO" 2>/dev/null || echo 7655)"
# port_held — is ANY process listening on the UI port? No arguments; status only.
# Returns 0 (held) / 1 (free, or undecidable). lsof is standard on macOS but not installed
# on every Linux, so `ss` is tried next; with neither, report "free" rather than guess —
# the worst outcome is the friendlier "UI not running" message.
# Is something listening on the UI port? lsof is not a given on Linux.
port_held() {
  if command -v lsof >/dev/null 2>&1; then lsof -ti tcp:"$UI_PORT" >/dev/null 2>&1
  elif command -v ss >/dev/null 2>&1; then ss -ltn 2>/dev/null | grep -q ":$UI_PORT "
  else return 1; fi
}
# --max-time: a wedged/suspended process holding the port accepts the TCP
# connect but never answers — without a deadline this health check hangs forever.
# Three distinct outcomes, which is why the port test and the HTTP test are separate:
# answering (green), held but not answering — a wedged or suspended process (red, with the
# fix), or nothing there at all, which just means the UI is not started (amber).
if curl -s --max-time 3 "localhost:$UI_PORT/health" >/dev/null 2>&1; then ok "UI responding on :$UI_PORT"; else
  if port_held; then
    printf "  \033[31m✗\033[0m :%s is held by a process that isn't answering — try: sb stop, then sb ui\n" "$UI_PORT"
  else
    printf "  \033[33m∼\033[0m UI not running (start with: sb ui)\n"
  fi
fi
