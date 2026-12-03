# Session Browser

**One local, private home for every AI coding session** — across Claude Code,
GitHub Copilot CLI, Codex, and OpenCode. Search everything, see what each session *would*
have cost on the API, resume any session from any directory, hand a session off
between CLIs, and read a decision/reasoning trail for every one.

[![CI](https://github.com/mpankaj151/session-browser/actions/workflows/ci.yml/badge.svg)](https://github.com/mpankaj151/session-browser/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Platform macOS | Linux](https://img.shields.io/badge/platform-macOS%20%7C%20Linux-lightgrey)
![License MIT](https://img.shields.io/badge/license-MIT-green)

Everything runs and stays on your machine: SQLite + Flask + vanilla JS + numpy.
No cloud services, no telemetry, no external requests — the UI even works offline.

![Session Browser demo — search, cross-CLI bridge, usage dashboard, light/dark](docs/demo.gif)

*30-second tour on synthetic `sb demo` data — the sessions list, search, the
Archived tab with one-click Restore, the usage dashboard, and light mode.*

## Why

If you run several AI CLIs and long, multi-day sessions, your work scatters
across `~/.claude`, `~/.copilot`, `~/.codex`, and OpenCode's SQLite database in
formats you can't search, resume from elsewhere, or carry between tools.
Session Browser unifies them into one searchable index and adds the things the
CLIs don't give you:

- **"What would this have cost on the API?"** — real token volume, its value at
  public API list price, and the money actually billed, kept apart: a flat-rate
  Max/Pro plan finally has a usage signal, and per-use spend is never confused with it.
- **Resume from anywhere** — not just the original project directory.
- **Port a session to another CLI** — Claude ↔ Copilot ↔ Codex ↔ OpenCode handoff.
- **Nothing ages out** — a session whose transcript the CLI deleted stays in
  the **Archived** tab, and most come back with one click.
- **A reasoning trail** — how each session actually reached its decisions.
- **Any laptop, any subset of CLIs** — one of them or all four, macOS or Linux;
  the UI only ever offers actions the machine in front of you can perform.

## Quick start

**Prereqs:** git and Python 3.11+ — macOS: `brew install python@3.12` (the stock
`python3` on a Mac is often 3.9) · Debian/Ubuntu: `sudo apt install python3.12 python3.12-venv`.

```bash
curl -fsSL https://raw.githubusercontent.com/mpankaj151/session-browser/main/bootstrap.sh | bash
source ~/.zshrc   # or ~/.bashrc — the installer prints which
sb ui             # http://127.0.0.1:7655
```

> Heads-up: the default install includes the semantic-search ML stack (~2 GB).
> Skip it with `SB_INSTALL_ARGS=--lite` before the one-liner — everything else
> works; search falls back to keyword + full-text.

No sessions yet? See the whole thing with synthetic data:

```bash
sb demo
```

Prefer to clone first? See [docs/SETUP.md](docs/SETUP.md) for the manual install,
Linux scheduling, the MCP server, and a troubleshooting matrix.

```bash
git clone https://github.com/mpankaj151/session-browser.git && cd session-browser
./install.sh          # --lite skips the ~2 GB semantic-search stack
./bin/install-cr.sh   # adds cr / sb shell shortcuts
```

## Shell shortcuts

```bash
cr <session_id>       # resume ANY session in the CURRENT directory
sb ui                 # start the web UI
sb stats              # ccusage-style usage report in the terminal
sb demo [--port N]    # launch a synthetic-data demo (your data untouched)
sb doctor             # health check
sb refresh [--enrich] # run the indexing pipeline now
```

## Features

### Usage dashboard — the shareable one

A GitHub-style activity heatmap, per-model/project/CLI breakdowns, and a
headline in two figures, never one:

- *"Subscriptions: $100 this month (Claude Max 5x $100/mo · $171 of work at list
  price (1.7×)). The same work at API list price: $171."* — what your flat plans
  cost, and what the same work would have cost at public API prices: an intensity
  measure, not money you paid. A plan you never set in `config.toml` is listed as
  the shipped default ("a default plan not confirmed"), never added to the total,
  and gets no multiple.
- *"Metered spend this month: $0.13."* — money actually billed per use (an API
  key, or a gateway whose cost OpenCode recorded).

A figure that is only a lower bound — some session behind it has usage that could
not be priced — reads "≥ $X", with the reason as its tooltip; an amount under half
a cent reads "<$0.01", never as a $0.00 it was not.

Work tokens (input, output, cache writes) and cache reads are shown as separate
numbers, and a coverage line says how much could be priced: sessions priced,
incomplete figures (shown as "≥ $X"), sessions on the old method, the models with
no list price, and the prices' version. A figure nobody knows is "—", never $0.
Each session card says which figure it shows: "$X at API list price" (subscription),
"$X metered", "$X billed" (the CLI's own recorded cost), "free" or "(old method)".

![Usage dashboard](docs/screenshot-usage.png)

Prices come from `pricing.json`: each model listed by its exact id, with dated
price rows so a price change applies from the day it took effect (Claude 5 family
incl. Fable/Mythos, Opus/Sonnet/Haiku 4.x, GPT-5.x). Claude Code sessions are
priced per API response — each response counted once, however many transcript
lines repeat it — and include the subagents they spawned. An unknown model is
left unpriced and the session marked incomplete, never guessed. OpenCode sessions
carry their own per-message USD for every provider; that recorded cost is shown
as-is as the billed figure (cost basis "source"), even for models `pricing.json`
does not list. How each CLI is billed — subscription, per use, free — is set per CLI
in `config.toml` (`[billing]`, see [docs/SETUP.md](docs/SETUP.md)).

**Upgrading to per-response costs.** After pulling this version:

- Restart the UI (`sb stop`, then `sb ui`): a UI process started before the
  upgrade keeps reading the old cost column.
- The first nightly run re-costs every session that still has a transcript.
  Claude figures change: each response is counted once, and subagent usage is
  now included.
- Sessions whose transcripts are gone keep their old figures, labelled as
  computed by the old method (cost basis `legacy` in the registry). To
  recompute them from the raw vault, run once:
  `.venv/bin/python scripts/compute-costs.py --legacy-from-vault`
- The registry grows (roughly double), because per-response usage is stored.
- Run `sb refresh` once after pulling (or wait for the nightly run). Until then the
  Usage tab covers only the sessions priced since the upgrade, and marks its
  figures as lower bounds ("≥", "not counted yet").
- Check the flat `[billing]` table in your `config.toml`: it applies to every CLI
  that has no `[billing.<cli>]` table of its own. Give each CLI on a different
  plan its own table (a gateway or other per-use CLI: `mode = "api"`).
- MCP: `get_session_summary`'s `cost_usd` is now `cost_list_usd`, beside the new
  `cost_billed_usd`, `cost_basis`, `cost_complete` and `cost_billed_complete`.

Also available in the terminal: `sb stats` (today / 7d / 30d / this month / all,
with `list` and `billed` columns), and the same month's figures in the work-journal
reports.

### Search everything, three ways

**Keyword** (title/summary/topics), **Semantic** (vector similarity), and
**Full-text** (FTS5 over the actual conversation — find sessions by what was
*discussed*). Filter by folder, source, topic, or time.

![Sessions list](docs/screenshot-sessions.png)

### AI summaries & topics (uses your own quota)

The one-line summaries, topic tags, and session-type/outcome labels on the cards
are written by an LLM through your **own** CLI (`claude --print`, `copilot`, or
`opencode run` — `[enrichment].provider` is `auto`: whichever is on PATH; pin one per machine) — no API key, but
it spends your plan's quota. So it's split by cost:

- **Your existing history is NOT enriched at install** (that could be hundreds of
  sessions). Summarize it once with `sb refresh --enrich`, or opt in up front
  with `./install.sh --enrich`. Until then, cards show each session's first
  message instead of a summary.
- **New sessions are enriched automatically** by the nightly job — a small
  incremental spend, since only sessions without a summary are ever sent.

Everything else (search, costs, resume, bridge, reasoning trails) works with
enrichment never run. Transcripts are redacted *before* the LLM sees them (see
Privacy below).

### Resume from anywhere — `cr <session_id>`

A plain `claude --resume` only works from the session's original directory. `cr`
ports the session's memory to wherever you are, then resumes — Claude (symlink
into the encoded project dir), Copilot (repoint workspace cwd), Codex (resume in
place). The UI's **Resume** button copies exactly this command.

### Archived sessions — nothing ages out of the browser

Claude Code deletes transcripts older than `cleanupPeriodDays` (default 30).
Session Browser never deletes a row: when a transcript vanishes, the session
moves to the **Archived** tab with everything the index already knew — title,
summary, topics, cost, reasoning trail — and it still counts in the usage
dashboard. Because the nightly refresh copies every transcript into the
reasoning archive *before* extracting from it, most archived sessions come back
with one click (**♻ Restore**), after which `cr <id>` and `--resume` work again.

```bash
.venv/bin/python scripts/restore-session.py --all          # which archived sessions can come back?
.venv/bin/python scripts/restore-session.py --all --apply  # restore every one that can
```

![Archived tab](docs/screenshot-archived.png)

Restore is offered only when it will succeed: a raw copy exists *and* the
session's adapter can put it back on this machine (an aged-out row that never
got a copy says so instead). OpenCode restores also re-import the session into
OpenCode itself, so `opencode --session <id>` works again.

Raise `cleanupPeriodDays` in `~/.claude/settings.json` to stop the deletions at
the source; Archived is the safety net for the ones that already happened.

### The reasoning / decision trail

For each session, a turn-by-turn reconstruction of the **visible reasoning** and
the **exact action sequence** — a readable Markdown trail per session, plus raw +
readable archives under `~/claude-reasoning-archive/`.

> **Honest limitation:** Claude Code and Codex store extended thinking without
> its text (only a signature / encrypted blob), so the *internal* chain-of-thought
> isn't recoverable. The trail captures visible reasoning + actions and flags
> turns where hidden thinking occurred. Copilot *does* persist `reasoningText`.

### Bridge — hand a session to another CLI

No CLI can natively resume another's session, so **🌉 Bridge** writes a
target-specific handoff primer and a command that starts a fresh session in the
other CLI, in the same project dir, seeded with the full context. The menu
lists only the CLIs installed on this machine, and a command never `cd`s into
a directory that doesn't exist here (sessions synced from another laptop).

### Carry context between sessions

**📋 Copy Context** / **⬇ Export** build a portable markdown primer — goal,
summary, topics, key decisions, recent reasoning, tokens/cost, the resume
command, and pointers to the transcript + trail.

### Privacy: secret redaction

Every primer that leaves the tool (Copy, Export, Bridge), the full-text index,
the reasoning archive, LLM enrichment (both the prompt and what gets stored),
and every MCP tool result pass through `redact.py`, which masks API keys and
tokens (`sk-`, `sk_live_`, `github_pat_`, `npm_`, `xox*`, `hf_`, `glpat-`,
`pypi-`, Slack webhook URLs, AWS, Google, JWT, `Authorization:` headers),
`*_SECRET`/`*_KEY` assignments (including JSON form), `user:password@` URL
credentials, and private-key blocks.

### MCP server — let your CLI recall past work

Six stdio tools (`search_sessions`, `get_session_summary`, `get_session_snippet`,
`list_recent`, `get_decisions`, `get_reasoning`), nothing Claude-specific in
them; descriptors flag aged-out sessions so an agent never suggests resuming a
transcript that is gone. Registration for all four CLIs in
[docs/SETUP.md](docs/SETUP.md).

### Work journal — your performance review, already written

Every session is journaled automatically: a **SessionEnd hook** enriches the
just-ended session into accomplishments, key decisions with rationale,
explorations that were set aside, open threads, and a reusability note.
Resumed sessions re-journal incrementally instead of going stale. A nightly
**daily digest** assembles `daily-logs/YYYY-MM-DD.md` per day (no LLM cost),
and the **work-journal skill** (linked into `~/.claude/skills` at install)
turns any window into a report: ask Claude *"what did I do last week"*,
*"monthly summary"*, or *"draft my self-assessment for the last quarter"* and
get a paste-ready Markdown summary plus a self-contained HTML timeline —
generated from the journal, never by re-reading months of transcripts.

## How it stays fresh

- **Stop hook** indexes a Claude session the moment it stops responding
  (always exits 0 — it can never block your session).
- **SessionEnd hook** additionally journals the ended session (detached; a
  re-fire with no new activity costs nothing).
- **OpenCode plugin** (opt-in: `./install.sh --opencode-plugin`) does the same
  for OpenCode — indexes a session the moment a turn settles, re-syncs on
  deletion so the row lands in the Archived tab.
- **Watcher** (launchd on macOS, systemd --user on Linux) catches Copilot/Codex/OpenCode and anything else
  via filesystem events (for OpenCode: writes to its database).
- **Nightly refresh** (01:00) runs the full pipeline: costs, reasoning, full-text,
  embeddings, LLM journals for anything the hooks missed, daily digests.

macOS wires these via launchd, Linux via systemd --user units — both installed
by `install.sh`, and both inherit `CLAUDE_CONFIG_DIR` / `CODEX_HOME` /
`XDG_DATA_HOME` / `OPENCODE_DB` from the shell that ran the installer (details in
[docs/SETUP.md](docs/SETUP.md)).

## Supported CLIs

| CLI | Index | Cost | Reasoning | Resume | Bridge | Archive → Restore |
|-----|:--:|:--:|:--:|:--:|:--:|:--:|
| Claude Code | ✅ | ✅ | ✅ visible + flagged | ✅ | ✅ | ✅ |
| GitHub Copilot CLI | ✅ | ✅ | ✅ real reasoning text | ✅ | ✅ | ✅ |
| Codex CLI | ✅ | ✅ | ✅ visible + flagged | ✅ | ✅ | ✅ (plain or zstd rollouts) |
| OpenCode | ✅ | ✅ real per-message USD, any provider | ✅ real reasoning text | ✅ | ✅ | ✅ + re-import into OpenCode |

Any subset works. A CLI counts as present when its **transcripts** are on disk —
indexing, search, costs, the archive and Restore never need the binary; only
Resume and Bridge do, and the UI checks that per machine. Relocated homes
(`CLAUDE_CONFIG_DIR`, `CODEX_HOME`, `XDG_DATA_HOME`, `OPENCODE_DB`) are honoured
everywhere, `config.toml` is a per-machine override layered over
`config.toml.example`, and `[enrichment].provider = "auto"` summarises through
whichever of `claude` / `opencode` / `copilot` is installed (or skips cleanly).

OpenCode keeps its sessions in one SQLite database; the adapter projects each
root session (sub-agents embedded) to a JSONL file under
`~/.session-browser/opencode-mirror/`, which doubles as a backup — OpenCode
hard-deletes on `session delete` and purges large tool outputs after 7 days.

Adding another (Gemini, Aider, Ollama, …) is one file — see
[docs/ADDING-A-CLI.md](docs/ADDING-A-CLI.md).

## Roadmap

- Decision-trail → PR description export
- Gemini CLI, Aider adapters
- Budget alerts on metered spend
- Homebrew / pipx packaging

Contributions welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

## Docs

- [SETUP.md](docs/SETUP.md) — install, Linux scheduling, MCP, troubleshooting
- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — data flow + design decisions
- [ADDING-A-CLI.md](docs/ADDING-A-CLI.md) — write an adapter in one file
- [GLOSSARY.md](docs/GLOSSARY.md) — every AI and pipeline term in plain language, for readers new to coding assistants

## License

MIT — see [LICENSE](LICENSE).
