# Architecture

Session Browser is a local pipeline that indexes AI-CLI transcripts into one
SQLite database, plus a Flask UI and an MCP server on top. Everything is
source-agnostic behind an adapter protocol.

## Data flow

```mermaid
flowchart TD
    subgraph Sources
      C[~/.claude/projects/*.jsonl]
      P[~/.copilot/session-state/*/events.jsonl]
      X[~/.codex/sessions/**/rollout-*.jsonl]
      O[~/.local/share/opencode/opencode.db<br/>→ opencode-mirror/ses_*.jsonl]
    end

    C & P & X & O --> AD[sources/*.py adapters<br/>SessionSource protocol]

    subgraph Indexing
      HOOK[session-hook.py<br/>Claude Stop hook] --> IDX
      WATCH[watcher.py<br/>launchd / systemd daemon] --> IDX
      BACK[backfill.py] --> IDX
      IDX[indexer.py<br/>COALESCE upsert] --> DB[(registry.db)]
    end
    AD --> HOOK & WATCH & BACK

    subgraph Enrichment pipeline - nightly
      COST[compute-costs.py] --> DB
      REAS[extract-reasoning.py] --> DB
      REAS --> ARCH[~/claude-reasoning-archive]
      FTS[build-fts.py] --> DB
      EMB[embed-sessions.py] --> DB
      ENR[enrich-sessions.py<br/>claude --print | opencode run | copilot -p] --> DB
    end
    DB --> COST & REAS & FTS & EMB & ENR

    subgraph Consumers
      UI[session-ui/app.py<br/>Flask + SPA]
      MCP[mcp/session-memory<br/>6 tools]
      CR[cr / sb shell]
    end
    DB --> UI & MCP
    AD --> CR
```

## Key design decisions

**Adapter protocol (`sources/base.py`).** Every CLI implements `SessionSource`:
`discover`, `parse_header` (cheap, no full read), `parse_full`,
`session_id_for_path` (identity without reading — used on delete),
`resume_command`, `is_available`. The indexer, DB, UI, watcher, and MCP server
never mention a specific CLI — adding one is a new file + one registry line.

**DB-backed sources: the mirror pattern (`sources/opencode.py`).** Every
consumer — the watcher's delete handler, `archive_raw`, restore, FTS, the cost
and reasoning extractors — assumes one plain-text file per session at the path
`discover()` yields. OpenCode keeps everything in one SQLite DB, so its adapter
*projects* the DB (opened read-only; the binary is never invoked on this path
because even `opencode db path` rewrote the WAL) into one JSONL per root
session: line 1 is the export-shaped `Session.Info` + children + the stats every
consumer reads, then one line per message with its parts. Children roll their
cost into the root. A manifest of per-tree fingerprints limits rewrites to
changed sessions; a session gone from the DB is archived to the raw vault
before its mirror file is unlinked, so the ordinary delete path archives the
row as transcript-missing and Restore can bring it back. Guard rails around
that deletion: `sync()` serialises on `<mirror>/.sync.lock` (the OpenCode
plugin and the watcher both project the same root within seconds), temp files
are unique per writer, a mirror file whose line-1 `source.db` is not this
daemon's DB is never touched (a shell with `XDG_DATA_HOME`/`OPENCODE_DB` set
versus a job without it), and with the reasoning archive disabled the file is
kept rather than destroyed. Re-projection carries forward tool outputs that
were inlined before OpenCode purged the spilled blob.

**COALESCE upsert (`indexer.py`).** Re-indexing a session must never clobber
enrichment (summary, topics, cost, reasoning_path). The upsert updates cheap
fields (last_activity, turn_count) but `COALESCE(NULLIF(old,''), NULLIF(new,''))`
preserves everything derived, and treats `''` as absent so a header parsed
before the first user turn doesn't pin a field empty. Every upsert also sets
`archived=0` and clears `archived_reason` — a parsed file exists, so the
session is alive.

**Archive lifecycle (`archived`, `archived_reason`).** Rows are never deleted.
`archive()` flips `archived=1` and must say why: `transcript-missing` (the
canonical file vanished — Claude Code's `cleanupPeriodDays`, a manual `rm`) or
`not-a-session` (a subagent sidechain / workflow journal that never held a
conversation). Without the reason the two are indistinguishable, and an
Archived view built on the flag alone drowns real sessions under sidechain
noise. Consumers never spell the flag: `indexer.LIVE` (a file exists — for
enrichment, reasoning extraction, prune), `indexer.VISIBLE` (what the user sees
and what usage stats count: live + transcript-missing), `indexer.ARCHIVED_VISIBLE`
(the Archived tab); a test greps the tree to keep it that way. `restore.py`
brings a transcript-missing session back from `<archive>/raw/` — `refresh-all`
copies every indexable transcript there before extracting reasoning, which
makes the reasoning archive a durable transcript vault. Restore uses
`copyfile`, not `copy2`: the restored file needs a fresh mtime or an age-based
cleanup would delete it again on its next pass. Whether a row is restorable is
decided per ROW (`restore.supported_for`): an adapter refuses recorded paths
outside its tree, so a registry carried over from another machine shows the
truth instead of a Restore button that 409s.

**Two-tier live indexing.** The Claude **Stop hook** (and, opt-in, the
**OpenCode plugin** — `scripts/opencode-hook.py` spawned on `session.idle` /
`session.deleted`) indexes a session the instant it ends (tens of ms) and
detaches reasoning extraction. The **watcher** (a launchd / systemd --user daemon,
singleton-locked) catches everything else — Copilot, Codex, OpenCode DB writes
via `sync_trigger()`, and anything a hook missed — via filesystem events, with
a 30s race-guard (`hookstate.py`, shared by every hook) so the two paths never
double-process. Hooks are contractually exit-0 so a broken config can never
block a CLI's session end.

**Timestamps.** `to_iso_utc()` normalizes every source to one canonical,
lexicographically-sortable UTC form, so mixed Claude/Copilot/Codex lists order
correctly under a plain `ORDER BY`.

**Vector search without a native extension.** pyenv's `sqlite3` can't load
`sqlite-vec`, so embeddings are stored as float32 BLOBs and searched with a
numpy brute-force cosine — trivially fast for thousands of sessions. If an
extension-capable interpreter is present, the `sessions_vec` fast path is used
automatically. The stored `dim` is the true vector length, so changing
`[embeddings].model` triggers a clean re-embed instead of a crash.

**Redaction at every egress.** Anything that leaves the tool — Copy Context,
Export, Bridge, the full-text index, the reasoning archive, the LLM enrichment
prompt and its persisted output, and every MCP tool result — passes through
`redact.py`, which masks API keys, tokens (`sk-`, `sk_live_`, `github_pat_`,
`npm_`, `xox*`, `hf_`, `glpat-`, `pypi-`, Slack webhook URLs, AWS, Google, JWTs,
`Authorization:` headers), `*_SECRET`/`*_KEY`
assignments (including JSON form), `user:password@` URL credentials, and
private-key blocks. Bare hashes in prose survive so the FTS index stays
searchable by commit SHA.

**Two figures: list value and billed money.** Token totals are facts; a dollar
figure is only meaningful with what it is. The unit priced is one *usage event* —
one billed API response — stored in `usage_events` (`usage.py`): Claude Code
responses are keyed by message id, so a response its transcript writes as several
lines counts once, and subagent transcripts roll into the parent session. Codex is
read per response, as the differences between its running token totals, each on the
model in force at the time. OpenCode is read per assistant message, each carrying the
cost OpenCode recorded. Copilot records only whole-session totals, so it is one
aggregate event per model. `costs.price_event()` matches the exact model id in
`pricing.json` (no substring or family fallback) and takes the dated price row in
force on the event's day, per-request prompt-size tiers and modifiers (fast, batch,
US inference, web search) included; an aggregate event takes the first tier.

Each session row then carries two figures and their labels:
- `cost_usd` — the **list value**: the events at public API list price. NULL when
  nothing could be priced; an unknown model is never $0 and never a neighbour's rate.
- `cost_billed_usd` — the **billed figure**: money actually metered. Under a
  subscription it is NULL (no session is billed; the plan's monthly fee is the money).
- `cost_basis` — which applies, from the CLI's `[billing.<cli>]` table over the flat
  `[billing]` default (`sbconfig.billing_for()`): `subscription`, `list-price` (api,
  tokens at list price), `source` (api, the CLI's own recorded cost — OpenCode's),
  `free`, or `legacy` (a pre-v3 figure whose transcript is gone, kept rather than lost).
- `cost_complete` / `billed_complete` — whether each figure is whole; 0 makes it a
  lower bound. They are separate, so a gateway model with no list price but a recorded
  cost is list-incomplete yet billed-exact.

Every screen shows the figure the basis makes meaningful, with words saying which:
the SPA's `fmtCost()` and its Python twin `usage_report.cost_label()` (Copy Context)
print "$X at API list price", "$X metered", "$X billed", "free" or "$X (old method)",
a partial figure as "≥ $X", and an unknown amount as a word ("unpriced", "not
recorded") — never one merged number; the MCP server hands both figures, the basis
and both flags to the client as they are. The usage route, `sb stats` and the
work-journal reports read the events through `usage_report` (`build()` for the Usage
tab's UTC month, `window()` for any span — UTC days for `sb stats`, the UTC instants
a report's local dates start and end at), so a month is the same figure everywhere:
its list value, its metered spend, and the flat subscriptions in use with their fees
— a plan taken from `config.toml.example` rather than the user's config is marked
`assumed`, shown as a default and never counted in `subscription_usd`. A session
with usage but no stored events yet (between an upgrade and the nightly pass) is
in none of the figures: each period counts it as `uncounted_sessions`, by its
last activity, and its figures are shown as lower bounds.

**Works on any laptop.** `is_available()` means transcripts on disk, never
the binary (`has_binary()` is a separate, optional hint for resume/bridge);
`config.toml` is layered over `config.toml.example`; the registry follows
`CLAUDE_CONFIG_DIR` / `CODEX_HOME` / `XDG_DATA_HOME` / `OPENCODE_DB` and the
installer bakes them into the launchd/systemd jobs; `[enrichment].provider =
"auto"` picks the first summariser CLI on PATH and skips cleanly with exit 0
when there is none. `tests/test_portability.py` boots one-CLI laptops with
stub binaries and runs the real pipeline.

## Storage

| What | Where |
|------|-------|
| Registry (sessions, artifacts, embeddings, FTS) | `~/.session-browser/registry.db` (WAL) |
| Enrichment facets / bridge primers | `~/.session-browser/{facets,bridges}/` |
| Raw transcripts + readable reasoning trails | `~/claude-reasoning-archive/{raw,readable}/YYYY/MM/` |
| OpenCode mirror (one JSONL per root session; also the backup) | `~/.session-browser/opencode-mirror/` |

## Module map

```
sources/{base,claude,copilot,codex,opencode,registry}.py   adapters + protocol
indexer.py                                         upsert / archive
restore.py + scripts/restore-session.py            archived -> live again
watcher.py + hookstate.py + scripts/session-hook.py   two-tier live indexing
scripts/opencode-hook.py + plugins/opencode/        OpenCode plugin side
scripts/render-job.py + launchd/ + systemd/         background-job templates
reasoning.py + scripts/extract-reasoning.py        decision trails
costs.py + scripts/compute-costs.py                tokens -> USD
usage.py                                           usage events: store + roll up
usage_report.py                                    usage figures over the events: Usage tab,
                                                   sb stats, reports; cost labels
usage_extractors.py                                transcript -> usage events
semsearch.py + scripts/embed-sessions.py           numpy cosine vector search
redact.py                                          secret masking
enrichment/                                         pluggable LLM summarizers
session-ui/app.py + static/                         Flask API + vanilla-JS SPA
mcp/session-memory/                                 6 MCP tools
```
