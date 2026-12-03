---
name: work-journal
description: Generate work summaries from the session-browser registry — across
  Claude Code, Codex CLI, Copilot CLI, and OpenCode. Use when the user asks "what did I do
  today/yesterday/last week/last month/last quarter", requests a weekly-summary,
  monthly-summary, review-summary, performance review, self-assessment,
  accomplishments report, brag doc, stand-up status, or a timeline of their
  coding work. Reads only the enriched work journal (never raw transcripts).
---

# work-journal

Turn the registry's journal-grade session records into a report for any time
window. Capture is automatic (Stop/SessionEnd hooks + watcher + nightly
enrichment); this skill is the read layer.

## Resolve paths first

The skill directory may be a symlink into `~/.claude/skills`. Resolve the repo:

```bash
REPO="$(cd "$(dirname "$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "<this skill dir>/SKILL.md")")/../.." && pwd)"   # readlink -f is missing on macOS < 12.3
PY="$REPO/.venv/bin/python"
```

Output paths come from `[reports]` / `[digest]` in the repo's config
(defaults: `~/.session-browser/reports`, `~/.session-browser/daily-logs`).

## Mode: daily — "what did I do today / yesterday"

1. `"$PY" "$REPO/scripts/daily-digest.py" --date <YYYY-MM-DD>` (local date; this
   regenerates the file even for today).
2. Read `<daily_dir>/<YYYY-MM-DD>.md` and present it conversationally in
   stand-up framing. No report files are written.

## Modes: weekly-summary / monthly-summary / review-summary

**Step 1 — pre-flight (always):**

```bash
"$PY" "$REPO/scripts/report-data.py" --check-only --window <window>
```

If `unenriched_ids` or `stale_ids` is non-empty, or `on_disk_all_time` counts
clearly exceed what the registry has indexed, heal before reporting:

```bash
"$PY" "$REPO/scripts/backfill.py"            # index anything the hooks missed
"$PY" "$REPO/scripts/enrich-sessions.py"     # journals new + stale (resumed) sessions
```

Re-run the check and tell the user what was healed (e.g. "journaled 6 codex
sessions that were never enriched"). If enrichment fails (provider down, quota),
DO NOT block: generate the report with `(unsummarized)` fallbacks and say so.

**Step 2 — data:** resolve the user's phrasing to a window
(`last-week`, `last-month`, `last-quarter`, `last-6-months`, `Nd`, or
`--from/--to` for anything custom — the script owns date math, don't compute
dates yourself), then:

```bash
"$PY" "$REPO/scripts/report-data.py" --window <window> > /tmp/worklog-report.json
```

**Money in the report (non-negotiable wording).** `stats` carries two dollar
figures and the subscription fees, never one "cost":

- `list_usd` — what the window's tokens are worth at public API list prices. Under
  a subscription this is NOT money spent: always call it
  "value at API list price", never "cost" or "spent".
- `billed_usd` — money actually metered (per-use CLIs; `null` when nothing was).
  Only this figure, and the fees of the user's own plans, may be called "spent"
  or "cost".
- `subscriptions` — the flat plans in use, each with `monthly_usd`, `months` (the
  calendar months of the window it was used in), `fee_total` (fee × months) and
  `sources` (the CLIs on it). `subscription_usd` is the sum of the known
  `fee_total`s of the NON-assumed subscriptions only — `null` when there is no
  non-assumed subscription at all. A plan with `"assumed": true` is the shipped
  default, not a plan the user configured. Describe it as
  "a default plan, not confirmed — not counted as spent": never state its fee as
  money spent, and leave it out of any total you call spending;
  `assumed_subscriptions` counts them.
  `subscription_usd_complete: false` means a fee of the user's own plans is not
  configured — say the total is incomplete.
- `incomplete_sessions` / `billed_incomplete_sessions` — when > 0, the list value
  / billed figure is a lower bound: write "at least $X". `uncounted_sessions` —
  sessions active in the window whose usage is not counted yet (the nightly cost
  pass has not stored their usage): when > 0 every money figure is a lower bound
  ("at least $X"), and say how many sessions are not counted yet;
  `uncounted_billed_sessions` > 0 makes `billed_usd` one too. A subscription with
  `uncounted_sessions` > 0 is in use (its fee counts as usual), but its work is only
  partly counted — not at all when its `list_usd` is null: say "not counted yet"
  rather than give a figure. `legacy_sessions` —
  sessions on the old method, outside all of these figures.
- `sessions` counts sessions STARTED in the window; `sessions_with_usage` counts
  the sessions with usage in it, which is the population the money figures cover —
  cite `sessions_with_usage` next to any money figure. `usage_window_utc` gives the
  exact UTC instants the money covers: the report's window is in local time, so its
  month can differ from the Usage tab's UTC month by the zone offset.

A `null` figure is unknown, not $0: omit it or say it is not available. An amount
under half a cent is "<$0.01", not $0.

**Step 3 — Markdown report:** read `references/report-style.md` for the
structure of the requested mode. If the file named by `[reports].style_override`
exists, read it too — its instructions WIN over the defaults (personal /
company framing). Write the report to `<out_dir>/summary-<from>-to-<to>.md`.

Non-negotiable: every non-trivial session in the window appears in its
project's section. Compression happens only in the narrative sections
(executive summary, highlights, themes) — never by dropping sessions.

**Step 4 — HTML timeline:**

```bash
cp "<this skill dir>/templates/timeline.html" "<out_dir>/timeline-<from>-to-<to>.html"
```

Then edit the copy: replace the `{}` inside
`<script id="worklog-data" type="application/json">{}</script>` with the
report JSON from Step 2, plus one added key you author:
`"narrative": {"summary": "<2-4 sentences>", "highlights": ["...", ...]}`.

**Step 5 —** report both file paths (and the healing note from Step 1). Do not
open the files.

## Mode: checkpoint (optional, mid/end-session)

journal to function; enrichment covers every session automatically.
