# Setup guide

Step-by-step install for a fresh machine, plus a troubleshooting matrix.

## 1. Prerequisites

| Need | macOS | Linux |
|------|-------|-------|
| Python 3.11+ | `brew install python@3.12` | `sudo apt install python3.12 python3.12-venv` (Ubuntu 22.04 ships 3.10, which is too old) |
| git | preinstalled / `brew install git` | `sudo apt install git` |
| A supported CLI | [Claude Code](https://claude.com/claude-code) and/or [Copilot CLI](https://github.com/github/copilot-cli) / [Codex](https://github.com/openai/codex) / [OpenCode](https://opencode.ai) | same |

You need at least one supported CLI **with existing session history** for the
browser to have anything to show. No history yet? Run `sb demo` after install to
see the UI with synthetic data.

## 2. One-command install

```bash
curl -fsSL https://raw.githubusercontent.com/mpankaj151/session-browser/main/bootstrap.sh | bash
```

This clones to `~/session-browser` (override with `SB_HOME`), runs `install.sh`,
and adds the `cr`/`sb` shell shortcuts. Pass installer flags with
`SB_INSTALL_ARGS`, e.g.:

```bash
SB_INSTALL_ARGS="--lite" curl -fsSL .../bootstrap.sh | bash
```

### Or clone and install manually

```bash
git clone https://github.com/mpankaj151/session-browser.git
cd session-browser
./install.sh                 # add --lite to skip the ~2 GB semantic-search stack
./bin/install-cr.sh          # adds cr / sb to your shell rc
source ~/.zshrc
```

## 3. What install.sh does

1. Creates a venv and installs `requirements.txt` (plus sentence-transformers
   unless `--lite`).
2. Writes a minimal `config.toml` **override** file if none exists (git-ignored;
   only the keys you want to change). It is layered over `config.toml.example`,
   so anything you don't set keeps that file's documented default — and a new
   source or provider added by `git pull` just works. `$SB_CONFIG` points a run
   at a different override file.
3. Builds the SQLite schema and backfills every existing session.
4. Computes costs, extracts reasoning trails, builds the full-text and vector
   indexes.
5. **If Claude Code is present** (`claude` on PATH or `~/.claude` exists):
   registers the Claude Stop + SessionEnd hooks in `settings.json` (backup
   kept; `$CLAUDE_CONFIG_DIR` honoured) — Stop indexes instantly; SessionEnd
   journals the ended session — and links the work-journal skill into the same
   directory's `skills/` (the `checkpoint` / `snapshot` scaffolds are not
   linked until they are implemented). On a laptop
   without Claude Code this step is skipped with one line; the watcher still
   indexes everything. (OpenCode's equivalent is `--opencode-plugin`.)
6. Installs the background jobs: launchd agents on macOS, systemd --user units on
   Linux (live watcher + nightly 01:00 refresh). `CLAUDE_CONFIG_DIR`,
   `CODEX_HOME`, `XDG_DATA_HOME` and `OPENCODE_DB` set in the shell that runs
   the installer are baked into the jobs, so a relocated CLI home is indexed by
   the daemon too (re-run `./install.sh` after changing them). Without either
   scheduler, it prints the two commands to schedule yourself.

Install flags:

| Flag | Effect |
|---|---|
| `--lite` | Skip the ~2 GB semantic-search ML stack; search falls back to keyword + full-text |
| `--enrich` | Also LLM-journal your **existing** history during install (spends your plan's quota; the hooks + nightly job cover *new* sessions regardless). Later: `sb refresh --enrich`. Enrichment runs on `claude-sonnet-5` by default — change or clear it via `[enrichment.claude_headless] model` in `config.toml`, or switch the backend to OpenCode with `[enrichment] provider = "opencode-headless"` (model `anthropic/claude-sonnet-5`; needs `opencode auth login`) |
| `--no-hook` | Don't register the Claude hooks or link the skills |
| `--opencode-plugin` | Install the OpenCode plugin (`~/.config/opencode/plugins/session-browser.js`): indexes a session the moment a turn settles, re-syncs on deletion. Optional — the watcher already picks OpenCode changes up within seconds |
| `--no-scheduler` (alias `--no-launchd`) | Don't install the background jobs (launchd on macOS, systemd --user on Linux) |
| `--no-backfill` | Don't index existing sessions now |

## 4. Post-install checklist

```bash
sb doctor
```

Everything should be green (or amber for optional pieces). Then:

```bash
sb ui        # http://127.0.0.1:7655
sb stats     # terminal usage report
```

### Billing per CLI

Token counts are facts; whether a dollar figure is money you paid depends on how
each CLI is billed. Every session has a *list value* (its tokens at public API list
price) and, when it was billed per use, a *billed figure*; the Usage tab, `sb stats`
and the reports keep the two apart. `[billing]` in `config.toml` is the default for
every CLI, and a `[billing.<cli>]` table (`claude`, `codex`, `copilot`, `opencode`)
overrides it for one CLI, key by key:

| key | values |
|---|---|
| `mode` | `subscription` (a flat plan: sessions show their value "at API list price", nothing is billed per session, and the plan's fee is counted once a month), `api` (pay per use: the billed figure is money spent — "metered" or, with `cost_provider = "source"`, "billed"), `free` (local or free models: billed $0) |
| `plan`, `monthly_usd` | under `subscription`, the plan's name and monthly fee (a number), shown on the Usage tab as "Claude Max 5x $100/mo" and summed into the month's subscription total; under `api`, `plan` is only a label ("per use · Portkey") and `monthly_usd` is not used |
| `cost_provider` | in `api` mode, where the billed figure comes from: `computed` (tokens at list price from `pricing.json`, the default) or `source` (the cost the CLI recorded itself — OpenCode does, per message) |

With no billing settings at all, OpenCode already shows the cost OpenCode
recorded: `config.toml.example` ships `[billing.opencode] mode = "api",
cost_provider = "source"`, and a `config.toml` that has only the
flat `[billing]` table (or none) keeps it. Every other CLI takes the flat
`[billing]` table. `mode` and `cost_provider` ignore case. Give each plan its own
`monthly_usd`: a `plan` you name without one — in `[billing]` or a `[billing.<cli>]` —
has an unknown fee, never another plan's price, and the usage data then reports that
fee as not set and the month's subscription total as incomplete. Plan names are
compared ignoring case and surrounding spaces. A `[billing.<cli>]` table that sets
`monthly_usd` without a `plan` is a separate subscription with the same plan name at
that fee — so name the plan when a CLI has its own fee.

The plan and fee in `config.toml.example` ("Claude Max 5x", $100) are an example.
Until your own `config.toml` sets `plan` or `monthly_usd` — in `[billing]` or the
CLI's own table — the Usage tab shows that subscription as "Claude Max 5x $100/mo
(default — set your plan in config.toml)", gives it no "(N×)" comparison and never
adds its fee to the subscription total (the headline says "+ a default plan not
confirmed"), and `sb stats` marks it "(default)".

The flat `[billing]` table applies to every CLI that has no table of its own, so
check it after upgrading and give each CLI on a different plan its own
`[billing.<cli>]` table (a gateway or other per-use CLI: `mode = "api"`). A
subscription shared by several CLIs lists them ("Claude Max 5x $100/mo (claude,
codex)"), and `sb doctor` points out the example's plan named for several CLIs.

A personal laptop — Claude Code on a subscription, OpenCode on local or free
models:

```toml
[billing]
mode        = "subscription"
plan        = "Claude Max 5x"
monthly_usd = 100

[billing.opencode]
mode = "free"
```

A work laptop — OpenCode routed through a gateway with the cost recorded by
OpenCode, and Codex on a ChatGPT subscription:

```toml
[billing.opencode]
mode          = "api"           # billed per use: no flat fee
plan          = "<gateway>"     # a label only ("per use · <gateway>")
cost_provider = "source"

[billing.codex]
mode        = "subscription"
plan        = "ChatGPT Business"
monthly_usd = 30
```

The nightly cost pass applies a change to every session, including those whose
transcript the CLI has since deleted (re-billed from their stored usage events).
An unknown `mode` or `cost_provider`, or a plain value where a table belongs
(`billing = "subscription"`, `[billing] opencode = "free"`), skips the cost pass of
the CLIs that table governs with one error line naming the table; their stored
figures are kept, and the Usage tab says "Billing settings for <cli> could not be
read: …" until it is fixed.

## 5. Background jobs on Linux (systemd --user)

`install.sh` installs the two background jobs itself: launchd agents on macOS,
and on Linux — when a `systemctl --user` session is reachable — these units in
`~/.config/systemd/user/` (rendered from `systemd/*.template` with your repo,
venv and log paths baked in):

| unit | what |
|---|---|
| `session-browser-watcher.service` | live indexing (`watcher.py`), restarts on failure |
| `session-browser-refresh.timer` → `.service` | nightly 01:00 `refresh-all.py --enrich`, catches up after sleep (`Persistent=true`) |

Check them with `sb doctor` or `systemctl --user status session-browser-watcher`.
User units run while you are logged in; to keep the watcher alive after logout:
`loginctl enable-linger $USER`. `./uninstall.sh` disables and removes them.

Without systemd (or over SSH with no user session bus) the installer prints the
two commands to schedule yourself — a `cron` line for the refresh plus
`nohup .venv/bin/python watcher.py &` in your shell rc is enough.

## 6. Register the MCP server (optional)

Let your coding CLI recall past sessions (search, session detail, decisions).
The server is a plain stdio MCP server with nothing CLI-specific in it, so any
MCP-capable client can use it — register it with whichever CLI(s) you run.
Everywhere below, `PY` = `/absolute/path/to/session-browser/.venv/bin/python`
and `SERVER` = `/absolute/path/to/session-browser/mcp/session-memory/server.py`.

**Claude Code** — `claude mcp add session-memory -- PY SERVER` (user scope: add
`--scope user`). Claude Code reads MCP servers from `~/.claude.json` or a
project's `.mcp.json` — not from `~/.claude/settings.json`, which holds hooks
and permissions (and which `install.sh` rewrites). The file-level equivalent,
in `.mcp.json` at the project root:

```json
{ "mcpServers": { "session-memory": { "command": "PY", "args": ["SERVER"] } } }
```

**Codex CLI** — `~/.codex/config.toml`:

```toml
[mcp_servers.session-memory]
command = "PY"
args    = ["SERVER"]
```

**OpenCode** — `~/.config/opencode/opencode.json` (or a project's `opencode.json`):

```json
{ "mcp": { "session-memory": { "type": "local", "command": ["PY", "SERVER"], "enabled": true } } }
```

**Copilot CLI** — `/mcp add` inside the CLI, or `~/.copilot/mcp-config.json`:

```json
{ "mcpServers": { "session-memory": { "type": "local", "command": "PY", "args": ["SERVER"], "tools": ["*"] } } }
```

## 7. Uninstall

```bash
./uninstall.sh            # removes hooks, launchd/systemd jobs, the OpenCode plugin, skill links, cr/sb shell blocks
./uninstall.sh --purge    # also deletes ~/.session-browser (the database)
```

The reasoning archive at `~/claude-reasoning-archive` is always left intact.

## Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| `cr` says `<cli> is not on PATH` | The session exists but that CLI is not installed in this shell (or a daemon PATH). Indexing, search and the Archived/Restore flow never need the binary; only resume and bridge do. |
| Sessions of a relocated CLI are missing | `CLAUDE_CONFIG_DIR`, `CODEX_HOME` and `XDG_DATA_HOME` are followed when the source's path in `config.toml` is left at the default — export them in the shell that runs `sb`/the watcher, or set the path explicitly. |
| `venv` creation fails | Missing the venv module for the interpreter the installer picked (Linux): `sudo apt install python3.12-venv` (match the version `install.sh` printed). |
| Install aborts on `settings.json` | Your `~/.claude/settings.json` is malformed. The installer now warns and skips the hook — fix the JSON and re-run with `--no-backfill --no-scheduler`. |
| No sessions shown | No history for enabled sources yet, or backfill was skipped. Run `sb refresh`, or `sb demo` to preview with synthetic data. |
| Port 7655 busy | `sb stop`, or change `[ui].port` in `config.toml`. |
| Stop hook not firing | Open Claude Code's `/hooks` once to reload settings, or restart it. `sb doctor` shows whether it's registered. |
| Semantic search empty / errors | `--lite` install (no model) → it falls back to keyword/full-text automatically. To enable: `pip install sentence-transformers` then `sb refresh`. |
| Enrichment summaries never appear | `[enrichment].provider` defaults to `auto` (first of `claude`/`opencode`/`copilot` on PATH; `sb doctor` → `[enrichment]` shows which one it picked, or that none was found). The nightly job needs that binary on PATH. On Intel Macs check `sb doctor` → sources; re-run `./install.sh` so the launchd PATH picks up your binary. `sb doctor` → `[enrichment]` shows the configured provider + model; a typo'd provider name is reported in `refresh.err.log`. |
| OpenCode enrichment fails with a provider/auth error | `opencode-headless` needs a credential for the configured provider: `opencode auth login` (or the provider's API-key env var), then confirm with `opencode models anthropic \| grep claude-sonnet-5`. A machine without one should stay on `claude-headless`. |
| MCP server exits with `needs the mcp 1.x SDK` / `No module named mcp.server.fastmcp` | The `mcp` package on that Python is 2.x (FastMCP was renamed). `.venv/bin/pip install 'mcp>=1.0,<2'` — `requirements.txt` pins it; a hand-installed newer SDK does not. |
| Semantic search crashes after changing `[embeddings].model` | Run `sb refresh` (or `.venv/bin/python scripts/embed-sessions.py --force`) to re-embed at the new dimension. |
| Something else — where are the logs? | `~/.session-browser/logs/`: `watcher.log` (live indexing) plus `watcher.out.log` / `watcher.err.log` (the job's own streams), `refresh.out.log` / `refresh.err.log` (nightly pipeline), `ui.log` (`sb ui`), `reasoning-hook.log` / `enrich-hook.log` / `usage-hook.log` (Stop hook; the last is the per-turn cost pass), `opencode-hook.log` / `opencode-plugin.log` (OpenCode plugin). The `price-locks/` directory beside the registry (`~/.session-browser/price-locks/`) holds one lock file per session priced live; each holds a one-line record of the transcript state last priced. It is safe to delete when no session is running: a missing record only causes one extra pricing pass. |
| Everything broke after moving the repo | The launchd jobs, Stop hook, and `cr`/`sb` functions bake in absolute paths. Re-run `./install.sh && ./bin/install-cr.sh` from the new location — both repoint stale entries automatically — then restart the UI (`sb stop; sb ui`) and confirm with `sb doctor`. |
