"""Central config + path resolution for the Session Browser.

Loads config.toml (falling back to config.toml.example), expands ~ in paths, and
exposes the canonical filesystem locations. Importable from every script and the
Flask app so there is one source of truth.

Where this sits in the pipeline: nowhere near the data. Nothing here opens a transcript
(the file a coding CLI writes for one conversation — see docs/GLOSSARY.md) or touches
the registry database. This module only answers "where does that live, and what did the
user configure?". It is imported — usually first — by the indexer, the watcher, every
script under scripts/, the Flask UI and the MCP server, so an exception raised at import
time here takes the whole tool down. Hence the defensive style below: every lookup is
`.get()` with the documented default rather than an index that could KeyError on a
hand-edited config.

Two layers of configuration, merged at import time:
  1. config.toml.example — committed, complete, documented: the defaults.
  2. config.toml         — git-ignored, one per machine: only the overrides.
See load_config() for why layering (rather than "the file, if present") matters.

Environment variables override both, because they describe *this* machine's layout:
  SB_CONFIG          path to the override file itself
  SB_DB              path to the registry database (used by `sb demo` for a throwaway one)
  CLAUDE_CONFIG_DIR  a relocated Claude Code home; consulted here only for the legacy
                     database location (the source adapters use it via sources/registry.py)

Vocabulary used below (session, transcript, registry, enrichment, facet, token...) is
defined once in docs/GLOSSARY.md; docs/ARCHITECTURE.md draws the pipeline.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore

# The checkout this file lives in. .resolve() follows symlinks, so a repo reached through
# a symlinked path still finds config.toml.example and pricing.json next to the real file.
_REPO_ROOT = Path(__file__).resolve().parent


def _expand(p: str) -> Path:
    """Turn a configured path string into a real absolute path.

    Expands a leading `~` and resolves symlinks and `..`, because several call sites
    compare paths for containment (an adapter refusing to write outside its own tree, for
    example) and two spellings of the same directory must compare equal.
    """
    return Path(os.path.expanduser(p)).resolve()


def _deep_merge(base: dict, override: dict) -> dict:
    """base with override's keys applied; nested tables merge, everything else replaces.

    Recursive so that `[sources.claude] enabled = false` in config.toml overrides only
    that one key and inherits the rest of the example's `[sources.claude]` block. A plain
    dict.update() would have replaced the whole table and dropped the other keys.
    """
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _load_toml(path: Path) -> dict[str, Any]:
    """Parse one TOML file into nested dicts. Binary mode: tomllib only accepts bytes,
    and decoding is TOML's own job (it is always UTF-8)."""
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def config_path() -> Path:
    """The per-machine override file: $SB_CONFIG, else <repo>/config.toml.

    $SB_CONFIG lets the test suite and `sb demo` point the whole stack at a scratch
    config without touching the user's own. Note this is deliberately not _expand()ed:
    the file need not exist yet (load_config() checks), and resolving a missing path is
    pointless here.
    """
    env = os.environ.get("SB_CONFIG")
    return Path(os.path.expanduser(env)) if env else _REPO_ROOT / "config.toml"


class LayeredConfig(dict):
    """load_config()'s result: the merged config, plus the two layers it was merged from —
    `defaults` (config.toml.example as parsed) and `user` (the machine's config.toml as
    parsed, {} when there is none). The merge loses who wrote a key; billing_for() needs
    to know, because a plan's fee belongs to the layer that wrote that plan."""

    def __init__(self, merged: dict, defaults: dict, user: dict):
        super().__init__(merged)
        self.defaults, self.user = defaults, user


def load_config(path: Path | str | None = None, defaults: Path | str | None = None) -> dict[str, Any]:
    """config.toml LAYERED over config.toml.example.

    The example is the complete, documented default set; config.toml holds a
    machine's overrides. Any section or key the override omits inherits the
    example's value, so a config.toml written before a source or enrichment
    provider existed keeps working after `git pull` instead of silently
    dropping the new [sources.<cli>] block. Switch a source off explicitly with
    `enabled = false` — deleting its block no longer does that.

    Both arguments exist for the tests, which layer a temporary override over a temporary
    defaults file: `path` is the override (default: config_path()), `defaults` is the
    baseline (default: <repo>/config.toml.example). A missing file on either side is not
    an error — a fresh checkout with no config.toml must still start up.

    Returns a LayeredConfig: the merged dict, which also keeps both layers as parsed.
    """
    defaults_path = Path(defaults) if defaults else _REPO_ROOT / "config.toml.example"
    base = _load_toml(defaults_path) if defaults_path.exists() else {}
    override_path = Path(os.path.expanduser(str(path))) if path else config_path()
    user = _load_toml(override_path) if override_path.exists() else {}
    return LayeredConfig(_deep_merge(base, user) if user else base, base, user)


# Read once, at import time. Every module shares this dict, so a config change needs a
# restart of the watcher / UI — which is what the installer does anyway.
CONFIG = load_config()
CONFIG_PATH = config_path()
# The two layers CONFIG was merged from, as parsed (private: billing_for() reads them to
# tell which layer wrote a plan and its fee). {} when there is no config.toml.
_DEFAULT_CONFIG: dict = CONFIG.defaults
_USER_CONFIG: dict = CONFIG.user

REPO_ROOT = _REPO_ROOT

# --- Canonical paths (dual DB-path resolution: new location, legacy fallback) --
# .get() with defaults everywhere: a hand-edited config.toml missing a key must
# degrade to the documented default, not KeyError every tool at import time.
_PATHS = CONFIG.get("paths", {})
# Where the registry lives today.
_NEW_DB = _expand(_PATHS.get("db", "~/.session-browser/registry.db"))
# Where early versions kept it, inside Claude Code's own home. Still honoured so an
# existing install keeps its history after an upgrade instead of starting from an empty
# database; CLAUDE_CONFIG_DIR is followed because that home can be relocated.
_OLD_DB = Path(os.path.expanduser(os.environ.get("CLAUDE_CONFIG_DIR") or "~/.claude")) / "session-registry.db"
# SB_DB env override wins over everything — used by `sb demo` to point the whole
# stack at a throwaway seeded database without touching the real registry.
_ENV_DB = os.environ.get("SB_DB")
if _ENV_DB:
    DB_PATH = Path(os.path.expanduser(_ENV_DB))
else:
    # Prefer whichever one actually exists; if neither does (first install) create the
    # new one. Never both: _NEW_DB wins, so a half-finished migration is not ambiguous.
    DB_PATH = _NEW_DB if _NEW_DB.exists() else (_OLD_DB if _OLD_DB.exists() else _NEW_DB)


def bridges_dir(db_path: str | Path | None = None) -> Path:
    """Where Bridge primers (the handoff files the UI's Bridge button writes) go: a
    bridges/ folder beside the registry in use — `db_path`, the file the caller's
    connection has open, or DB_PATH when None — ~/.session-browser/bridges on a normal
    install. Resolved per call, never frozen at import, so a sandbox with its own registry
    (`sb demo`, a test that pins a temp one) keeps them inside the sandbox. A registry
    still at the legacy ~/.claude location keeps them in ~/.session-browser, never under
    ~/.claude."""
    db = Path(db_path) if db_path else DB_PATH
    return (_NEW_DB.parent if db == _OLD_DB else db.parent) / "bridges"


# Enrichment output (the short structured summary a model writes about a session) is
# stored twice: as JSON files here, and in registry columns. The files are the durable
# copy — the database can be rebuilt from transcripts, these cannot.
FACETS_DIR = _expand(_PATHS.get("facets_dir", "~/.session-browser/facets"))
# The 30-second "a hook just indexed this session" note shared with the watcher; the
# file format and TTL live in hookstate.py.
HOOK_STATE = _expand(_PATHS.get("hook_state", "~/.session-browser/.hook-state.json"))
# Background jobs have no terminal, so the watcher and the nightly scripts log here.
LOG_DIR = _expand(_PATHS.get("log_dir", "~/.session-browser/logs"))

# The reasoning archive holds two things: readable/ (the assistant's own "thinking" text
# rendered as Markdown) and raw/ (a byte-for-byte copy of every transcript). The raw copy
# is what makes a session restorable after its CLI deletes the original, so switching
# `enabled` off also gives up restore. See docs/GLOSSARY.md -> "reasoning archive".
REASONING_ENABLED = bool(CONFIG.get("reasoning", {}).get("enabled", True))
REASONING_ARCHIVE = _expand(CONFIG.get("reasoning", {}).get("archive_dir", "~/claude-reasoning-archive"))

# One Markdown page per local day, assembled from per-session journals with no model call.
DAILY_DIR = _expand(CONFIG.get("digest", {}).get("daily_dir", "~/.session-browser/daily-logs"))

# Generated weekly/monthly reports, plus an optional user-written style file that is
# prepended to the report prompt (kept outside the repo so `git pull` never clobbers it).
REPORTS_DIR = _expand(CONFIG.get("reports", {}).get("out_dir", "~/.session-browser/reports"))
REPORT_STYLE_OVERRIDE = _expand(CONFIG.get("reports", {}).get(
    "style_override", "~/.session-browser/report-style.md"))

# Semantic search settings. The model name is stored alongside each vector, so changing
# it triggers a clean re-embed rather than mixing incompatible vectors; "auto" lets
# semsearch.py pick the fastest backend available on this machine.
EMBED_MODEL = CONFIG.get("embeddings", {}).get("model", "all-MiniLM-L6-v2")
EMBED_BACKEND = CONFIG.get("embeddings", {}).get("backend", "auto")

# How each CLI's usage is billed, which decides what a session's billed figure is. Under a
# flat subscription no session is billed individually: the dollar figure computed from
# token counts is its value at API list price, and the money spent is the plan's monthly
# fee. `mode = "api"` (pay per request) is the case where the figure is money billed;
# "free" means nothing is paid.
BILLING_MODES = ("subscription", "api", "free")
# Where an "api" source's billed figure comes from: "computed" prices its tokens at list
# price (pricing.json); "source" takes the cost the CLI recorded itself (OpenCode).
COST_PROVIDERS = ("computed", "source")


class BillingConfigError(ValueError):
    """A [billing] table billing_for() cannot use. `table` names the table at fault —
    "[billing]" when the flat default is (every CLI without its own value is then
    affected), "[billing.<cli>]" when only that CLI's table is — so a caller can report
    one problem once, however many CLIs it touches."""

    def __init__(self, table: str, message: str):
        super().__init__(message)
        self.table = table


def _word(value):
    """A mode / cost_provider as written, normalised ("API " -> "api"); non-strings as is."""
    return value.strip().lower() if isinstance(value, str) else value


def _usd(value) -> float | int | None:
    """monthly_usd as a number: a finite number stays, a numeric string ("30", "19.99")
    is converted, anything else (absent, unparseable, a boolean, or a non-finite value —
    TOML's `inf` / `nan` literals as much as the strings "inf" / "nan") is None — never a
    guess, and never a value the JSON responses would have to spell Infinity or NaN."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        try:
            usd = float(value.strip())
        except ValueError:
            return None
        return usd if math.isfinite(usd) else None
    return None


def _billing_table(config: dict | None) -> dict:
    """The [billing] table ({} when there is none); raises BillingConfigError when
    `billing` exists but is not a table (e.g. `billing = "subscription"`)."""
    table = (CONFIG if config is None else config).get("billing", {})
    if not isinstance(table, dict):
        raise BillingConfigError("[billing]", f"[billing] must be a table, not {table!r}")
    return table


def plan_key(plan):
    """The form two plan names are compared in: case and surrounding spaces ignored
    ("claude max 5x " is "Claude Max 5x"). A plan is still shown as written."""
    return plan.strip().casefold() if isinstance(plan, str) else plan


def _table(layer: dict, *keys) -> dict:
    """layer[keys[0]][keys[1]]... when every step is a table, else {} — for reading a raw
    layer, whose shape the merged table has already been checked against."""
    for key in keys:
        layer = layer.get(key) if isinstance(layer, dict) else None
    return layer if isinstance(layer, dict) else {}


def _over(pair: tuple, layer: dict) -> tuple:
    """(plan, monthly_usd) after one layer's table over `pair`. A fee belongs to the plan
    it was written with:
      the table sets monthly_usd           -> its fee, with its plan (else pair's plan)
      it sets a plan that differs from     -> that plan, fee None (unknown — never the
      pair's (plan_key), no monthly_usd       other plan's price)
      otherwise                            -> its plan as written, if any, and pair's fee
    """
    plan, fee = pair
    if "monthly_usd" in layer:
        return layer.get("plan", plan), layer["monthly_usd"]
    if "plan" in layer and plan_key(layer["plan"]) != plan_key(plan):
        return layer["plan"], None
    return layer.get("plan", plan), fee


def _plan_and_fee(source: str | None, defaults: dict, user: dict) -> tuple:
    """The resolved (plan, monthly_usd) of `source` (None: the flat default), judged on
    the layer each key was written in — never on the merged table, which cannot say
    whether the user set a fee:
      flat    the example's flat pair, then the user's flat [billing] over it (_over)
      source  that flat pair, then the example's [billing.<source>], then the user's
              [billing.<source>], each over the last (_over); a source table that sets
              neither plan nor fee inherits the flat pair — unless it sets a per-use
              mode (below)
    So a user's [billing] plan = "ChatGPT Plus" with no fee has fee None, not the
    example's Claude Max price; a [billing.<cli>] naming another plan without a fee has
    fee None; one restating the flat plan (in any case or spacing) shares its fee.

    A per-use source pays no flat fee: when the source's own table sets a mode other
    than "subscription" ("api" or "free" — the user's table first, else the example's)
    and neither layer's table for it sets plan or monthly_usd, it resolves to ("", None)
    rather than the flat pair. A source with no table of its own (Claude under a flat
    mode = "api") keeps the flat pair, and an own table with mode "subscription" and
    no plan or fee joins the flat subscription."""
    pair = _over(("", None), _table(defaults, "billing"))
    pair = _over(pair, _table(user, "billing"))
    if source is not None:
        own_d, own_u = _table(defaults, "billing", source), _table(user, "billing", source)
        mode = _word(own_u.get("mode", own_d.get("mode")))
        if (mode is not None and mode != "subscription"
                and not any(k in t for t in (own_d, own_u) for k in ("plan", "monthly_usd"))):
            return "", None
        pair = _over(pair, own_d)
        pair = _over(pair, own_u)
    return pair


def _resolve(table: dict, own: dict, source: str | None, pair: tuple) -> dict:
    """The flat [billing] mode overlaid with `own` (the source's merged table) for mode
    and cost_provider, with `pair` (_plan_and_fee) as plan and monthly_usd; normalised
    and validated. `source` None resolves the flat default alone."""
    out = {"mode": table.get("mode", "subscription"), "plan": pair[0],
           "monthly_usd": pair[1], "cost_provider": "computed"}
    out.update({key: own[key] for key in ("mode", "cost_provider") if key in own})
    out["mode"], out["cost_provider"] = _word(out["mode"]), _word(out["cost_provider"])
    out["monthly_usd"] = _usd(out["monthly_usd"])
    if out["mode"] not in BILLING_MODES:
        if "mode" in own:
            table_name, where = f"[billing.{source}]", f"[billing.{source}] mode"
        else:
            table_name = where = "[billing]"
            where += " mode" + (f" (the default for {source})" if source else "")
        raise BillingConfigError(table_name, f"{where} = {out['mode']!r} is not one of "
                                             f"{' | '.join(BILLING_MODES)}")
    if out["cost_provider"] not in COST_PROVIDERS:
        raise BillingConfigError(
            f"[billing.{source}]", f"[billing.{source}] cost_provider = "
            f"{out['cost_provider']!r} is not one of {' | '.join(COST_PROVIDERS)}")
    return out


def billing_for(source: str, config: dict | None = None) -> dict:
    """How `source` (e.g. "claude", "opencode") is billed: exactly
    {"mode", "plan", "monthly_usd", "cost_provider"}.

    Starts from the flat `[billing]` keys (mode, plan, monthly_usd) — the default for every
    source without a table of its own — and overlays `[billing.<source>]`. cost_provider
    defaults to "computed" and is read only from the source's own table. mode and
    cost_provider are matched without regard to case or surrounding spaces; monthly_usd
    is a number (a numeric string is converted) or None.

    plan and monthly_usd are judged on the layer that wrote them (_plan_and_fee): a fee
    belongs to the plan it was written with, so a plan the user names without a fee —
    in [billing] or in [billing.<source>] — has monthly_usd None rather than a fee
    borrowed from another plan (the example's, or the flat one); a plan restating the one
    it overrides (case and spaces ignored) keeps that one's fee.

    Resolved over CONFIG, so over the layering load_config() does: a config.toml that has
    only the old flat `[billing]` table (or none at all) still inherits the example's
    `[billing.opencode]` (mode "api", cost_provider "source"), because a nested table the
    override does not name is kept; and a user's own `[billing.opencode]` overrides only
    the keys it sets. `config` replaces CONFIG — for the tests: a LayeredConfig (from
    load_config) brings its own layers; a plain dict is taken as the user's whole config,
    with no example layer under it.

    Raises BillingConfigError (a ValueError) naming the source and the allowed values for
    a mode outside BILLING_MODES or a cost provider outside COST_PROVIDERS, for a `plan`
    that is not text where the source resolves it (its own table, or the flat one it
    inherits), and when
    `billing` or `billing.<source>` exists but is not a table — a malformed table is
    never read as an empty one, which would silently drop OpenCode's own billing. Called
    per use, never at import, so a bad table fails only the cost passes it governs.
    """
    table = _billing_table(config)
    own = table.get(source, {})
    if not isinstance(own, dict):
        raise BillingConfigError(f"[billing.{source}]",
                                 f"[billing.{source}] must be a table, not {own!r}")
    # A plan is a name: anything else (a number, a boolean, a list) is rejected here,
    # loudly, rather than reaching a screen that joins it into text — but only for the
    # source it reaches: the table that wrote it is its own when it sets one, else the flat
    # [billing] it inherits. A source whose plan comes from its own table, or a per-use one
    # with no plan, still resolves when the flat plan is bad.
    pair = _plan_and_fee(source, *_layers(config))
    if not isinstance(pair[0], str):
        name = f"[billing.{source}]" if "plan" in own else "[billing]"
        raise BillingConfigError(name, f"{name} plan = {pair[0]!r} must be text, "
                                       'e.g. plan = "Claude Max 5x"')
    return _resolve(table, own, source, pair)


def _layers(config: dict | None) -> tuple[dict, dict]:
    """(defaults, user) for `config`: CONFIG's own layers when None; a LayeredConfig's
    layers; a plain dict as the user's whole config over no defaults."""
    if config is None:
        return _DEFAULT_CONFIG, _USER_CONFIG
    if isinstance(config, LayeredConfig):
        return config.defaults, config.user
    return {}, config


def billing_shown(source: str) -> dict:
    """billing_for(source) for display — the UI's and reports' readers — never raising:
    a table billing_for() rejects comes back as mode None with its message under "error",
    so a bad config shows as unknown rather than failing the page."""
    try:
        return billing_for(source)
    except ValueError as e:
        return {"mode": None, "plan": "", "monthly_usd": None, "cost_provider": None,
                "error": str(e)}


def billing_is_assumed(source: str | None = None, config: dict | None = None) -> bool:
    """Is the subscription plan and fee resolved for `source` (None: the flat [billing]
    table) the shipped example's rather than the user's own? True when the user's
    config.toml sets neither `plan` nor `monthly_usd` in its flat [billing] table nor in
    [billing.<source>] — so "Claude Max 5x, $100" there is config.toml.example's default,
    not a fact about this machine, and must be shown as an assumption. `config` as for
    billing_for(). Never raises: a layer that cannot be read counts as assumed, which
    only ever adds that caveat."""
    try:
        _, user = _layers(config)
        tables = [_table(user, "billing")]
        if source is not None:
            tables.append(_table(user, "billing", source))
        return not any(key in table for table in tables for key in ("plan", "monthly_usd"))
    except Exception:  # noqa: BLE001 — a display hint must never fail a page
        return True


# The plan and fee config.toml.example has always shipped as its flat [billing] default.
# A config.toml that is a full copy of the example states them as the plan of every CLI
# without a table of its own; whether that was ever confirmed cannot be known.
EXAMPLE_FLAT_PLAN = ("Claude Max 5x", 100)


def flat_billing_is_example(config: dict | None = None) -> bool:
    """Does the user's OWN flat [billing] table name exactly the example's plan and fee
    (EXAMPLE_FLAT_PLAN; the plan compared by plan_key)? `config` as for billing_for().
    `sb doctor` uses it to point out a copied default; never raises."""
    try:
        flat = _table(_layers(config)[1], "billing")
        return (plan_key(flat.get("plan")) == plan_key(EXAMPLE_FLAT_PLAN[0])
                and _usd(flat.get("monthly_usd")) == EXAMPLE_FLAT_PLAN[1])
    except Exception:  # noqa: BLE001 — a hint must never fail a health check
        return False


# Per-model prices, committed with the repo rather than configured: they are facts about
# the vendors, not a user preference.
PRICING_PATH = _REPO_ROOT / "pricing.json"

# Title given to every headless `opencode run` the enricher spawns. Shared with
# the OpenCode source adapter, which must never index our own enrichment runs
# (they normally never persist — OPENCODE_DB=:memory: — but a title is the one
# field we control end to end, so it is the belt-and-braces marker).
OPENCODE_ENRICHMENT_TITLE = "session-browser-enrichment"


def ensure_dirs() -> None:
    """Create the runtime directories if missing (safe to call repeatedly).

    Only the three the tool writes to unconditionally: the registry's folder, the facets
    folder and the log folder. Deliberately not the reasoning archive — that one may be
    disabled or point at external storage, and the extractor creates it when it runs.
    Called at start-up by the watcher, the hooks and the installer; idempotent, so no
    caller has to check first.
    """
    for d in (_NEW_DB.parent, FACETS_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)


def source_config(name: str) -> dict[str, Any]:
    """The `[sources.<name>]` table (e.g. "claude", "copilot"), or {} if there is none.

    Callers must treat every key as optional — see sources/registry.py, which reads the
    directory keys out of this and falls back to each CLI's documented default.
    """
    return CONFIG.get("sources", {}).get(name, {})


def enabled_sources() -> list[str]:
    """Names of the CLIs to index, in config-file order.

    Only `enabled = true` counts: a source must be switched off explicitly, because the
    layering above means deleting its block just restores the example's defaults.
    A name here is not a promise that the adapter exists or that the CLI is installed —
    sources/registry.py skips unknown names, and `is_available()` decides the rest.
    """
    srcs = CONFIG.get("sources", {})
    return [name for name, c in srcs.items() if c.get("enabled")]
