"""Token → USD cost helpers, shared by compute-costs.py and the Flask app.

A **token** is the unit an AI model reads and writes text in — roughly four characters of
English, so ~750 words is ~1000 tokens. Every request a coding CLI makes is billed per
token, which is why token counts are the raw measure of "how much did this session use".
There are five kinds, and they cost wildly different amounts:

  * input          — tokens sent to the model (your prompt plus the conversation so far)
  * output         — tokens the model generated (its reply); several times dearer than input
  * cache_write_5m — the first time a long, unchanging prefix of a conversation is stored
                     on the vendor's side for five minutes, so later requests need not
                     re-send it; a bit dearer than a plain input token
  * cache_write_1h — the same, kept for an hour; dearer again
  * cache_read     — re-using that stored prefix on a later request; roughly a tenth the
                     price of an input token, which is why long sessions cost far less than
                     their raw size suggests

See docs/GLOSSARY.md ("Token", "Cache read / cache write tokens", "Price row", "Pricing
tier").

The unit priced here is one **usage event** (usage.UsageEvent): the usage one API
response reported. price_event() turns one event into its public list price:

  1. normalize_model() cleans the recorded model id ("anthropic/claude-opus-4-5-20251101"
     -> "claude-opus-4-5").
  2. rates_for() finds the pricing.json entry listing that EXACT id, the dated price row
     in force on the event's UTC date, and — for models whose rate depends on prompt
     size — the tier that this one request's prompt falls in.
  3. The token cost at those rates is scaled by the event's modifiers (fast mode, the
     batch tier, US-only inference) and web searches are added on top.

Matching is exact on purpose. There is no substring or family fallback: an id pricing.json
does not list is unpriced (None), never priced at a similar-looking model's rate. A new
model release therefore shows up as a visible gap instead of a quietly wrong figure.

Who uses this module: usage.record_session() — run over every transcript by
scripts/compute-costs.py — prices each stored event with price_event() and rolls the
session's figures up in the registry. Nothing here touches the network or the database —
it is pure arithmetic over pricing.json, so it is cheap to call in a loop.

Caveat worth repeating to a newcomer: under a flat monthly subscription no money is
actually billed per session, so this figure is the session's *value at API list price* —
an intensity measure — and the money spent is the plan's fee (see docs/ARCHITECTURE.md,
"Two figures: list value and billed money").
"""
from __future__ import annotations

import json
import re

import sbconfig
from usage import UsageEvent

# Process-wide memo of the parsed pricing.json, keyed on the file's modification time.
# compute-costs.py prices thousands of events in one run and the Flask app reads prices
# per request, so re-reading and re-parsing the JSON every time would be pure waste — but
# editing pricing.json must take effect without a restart, hence the mtime check rather
# than a plain "load once".
_cache: dict = {"mtime": 0, "data": None}

# The five per-million-token rates every price row (or tier) carries, paired with the
# UsageEvent field each one multiplies.
_RATE_FIELDS = (
    ("input", "input_tokens"),
    ("output", "output_tokens"),
    ("cache_read", "cache_read_tokens"),
    ("cache_write_5m", "cache_write_5m_tokens"),
    ("cache_write_1h", "cache_write_1h_tokens"),
)


def load_pricing() -> dict:
    """The parsed pricing.json, cached until the file's mtime changes.

    Shape (pricing.json itself records where the numbers came from, in "sources"):
        {"version": "2026-11-29",
         "sources": ["platform.claude.com/docs/en/about-claude/pricing (2026-11-29)", ...],
         "modifiers": {"fast": 2.0, "batch": 0.5, "inference_geo_us": 1.1,
                       "web_search_per_request": 0.01},
         "models": [{"ids": ["claude-opus-5-5"], "data_residency": true,
                     "prices": [{"from": "1970-01-01", "input": 4, "output": 20,
                                 "cache_write_5m": 5, "cache_write_1h": 8,
                                 "cache_read": 0.20}]}, ...]}
    Every rate is USD per MILLION tokens. A price row either carries the five rates
    directly or a "tiers" list chosen by prompt size (see rates_for).

    A missing pricing.json, or one that exists but cannot be opened (permissions, a
    directory in its place), is not an error: it returns an empty table, which makes every
    model unpriced — a NULL cost and an incomplete flag rather than a crash or a wrong $0.
    Raises only if the file opens but holds invalid JSON (a typo in the table should be
    loud, not silently priced at zero).
    """
    p = sbconfig.PRICING_PATH
    try:
        mtime = p.stat().st_mtime
        if _cache["data"] is None or mtime != _cache["mtime"]:
            with open(p) as fh:
                data = json.load(fh)
            _cache.update({"data": data, "mtime": mtime})
    except OSError:
        return {"version": "", "models": [], "modifiers": {}}
    return _cache["data"]


# A trailing release date on a model id: "claude-opus-4-5-20251101".
_DATE_SUFFIX = re.compile(r"-\d{8}$")
# A dot between two digits: the "4.6" in "claude-sonnet-4.6".
_DIGIT_DOT = re.compile(r"(?<=\d)\.(?=\d)")


def normalize_model(model: str) -> str:
    """The model id as pricing.json spells it.

    CLIs record the same model several ways, and these rules are applied in order:
      * lower-case                     "Claude-Fable-5-2"           -> "claude-fable-5-2"
      * drop any provider prefix       "anthropic/claude-sonnet-5"  -> "claude-sonnet-5"
      * drop the 1M-context marker     "claude-fable-5-2[1m]"       -> "claude-fable-5-2"
      * drop a trailing release date   "claude-opus-4-5-20251101"   -> "claude-opus-4-5"
      * Claude only: dots between digits become dashes, because Copilot writes
        "claude-sonnet-4.6" where Anthropic's id is "claude-sonnet-4-6". OpenAI ids keep
        their dots ("gpt-5.5" is the real id).
    """
    m = (model or "").strip().lower()
    m = m.rsplit("/", 1)[-1]
    if m.endswith("[1m]"):
        m = m[: -len("[1m]")]
    m = _DATE_SUFFIX.sub("", m)
    if m.startswith("claude-"):
        m = _DIGIT_DOT.sub("-", m)
    return m


def _model_entry(model: str, pricing: dict) -> dict | None:
    """The pricing.json entry whose ids list this model exactly (after normalising)."""
    norm = normalize_model(model)
    if not norm:
        return None
    for entry in pricing.get("models", []):
        if norm in entry.get("ids", ()):
            return entry
    return None


def _row_in_force(model: str, day: str, pricing: dict | None) -> dict | None:
    """The price row of `model` in force on UTC date `day`: the one with the latest
    "from" on or before it. None for an unknown model, an empty day, or a day before
    every row."""
    pricing = pricing if pricing is not None else load_pricing()
    entry = _model_entry(model, pricing)
    if entry is None or not day:
        return None
    # A row with no "from" date cannot be placed in time, so it is never in force.
    in_force = [r for r in entry.get("prices", [])
                if isinstance(r.get("from"), str) and r["from"] <= day]
    if not in_force:
        return None
    return max(in_force, key=lambda r: r["from"])


def has_prompt_tiers(model: str, day: str, pricing: dict | None = None) -> bool:
    """True when `model`'s price on `day` depends on the size of each request's prompt
    (its row in force holds "tiers"). False for flat-priced and unknown models alike.

    The roll-up asks this about aggregate events: a total covering many requests cannot
    say which tier each request fell in, so its price on such a model is a lower bound.
    """
    row = _row_in_force(model, day, pricing)
    return bool(row and row.get("tiers"))


def rates_for(model: str, day: str, prompt_tokens: int,
              pricing: dict | None = None) -> dict | None:
    """The five per-million rates for `model` on UTC date `day` ("YYYY-MM-DD"), or None.

    Prices change over time, so each model carries dated rows; the one in force is the row
    with the latest "from" on or before `day`. A day before every row — or an empty day —
    has no price in force and returns None rather than borrowing the nearest row.

    Some models price by the size of the request's prompt (Haiku 5.5 doubles past 100,000
    prompt tokens; GPT-5.5 past 272,000). Such a row holds "tiers" in ascending order and
    the first whose max_prompt_tokens covers `prompt_tokens` applies; the last tier has no
    cap. `prompt_tokens` must be ONE request's prompt — a session's summed tokens would
    always land in the top tier.

    None for an unknown model too; the caller decides what unpriced means.
    """
    row = _row_in_force(model, day, pricing)
    if row is None:
        return None
    tiers = row.get("tiers")
    if not tiers:
        return row
    for tier in tiers:
        cap = tier.get("max_prompt_tokens")
        if cap is None or prompt_tokens <= cap:
            return tier
    return None   # a malformed table whose last tier is capped: unpriced, not guessed


def price_event(ev: UsageEvent, pricing: dict | None = None) -> float | None:
    """The public list price of one usage event in USD, or None when it cannot be priced.

    Order of operations, each step applied to the result of the one before:
      1. tokens at the rates of the price row and prompt tier in force (rates_for);
         the prompt is input + cache read + cache writes of this request — except for
         an aggregate event (is_aggregate), which always takes the first tier
      2. x modifiers.fast              when speed == "fast"
      3. x modifiers.batch             when service_tier == "batch"
      4. x modifiers.inference_geo_us  when inference_geo == "us" AND the model has
         data_residency (Claude 4.6 and later; earlier models carry no uplift)
      5. + web_search_requests x modifiers.web_search_per_request
    Rounded to 6 decimal places, so sums of many events do not drift on float noise.

    None — never 0 — for a model pricing.json does not list, or a date before its first
    price row: an unpriced event is a visible gap, not a free one.
    """
    pricing = pricing if pricing is not None else load_pricing()
    entry = _model_entry(ev.model, pricing)
    if entry is None:
        return None
    # An aggregate event sums many requests, so its token total says nothing about any
    # one request's prompt. Pricing it as prompt size 0 selects the FIRST (cheapest) tier
    # — a true lower bound; the roll-up marks such a session incomplete. Flat-priced
    # models have no tiers, so this changes nothing for them.
    prompt = 0 if ev.is_aggregate else (ev.input_tokens + ev.cache_read_tokens
                                        + ev.cache_write_5m_tokens + ev.cache_write_1h_tokens)
    rates = rates_for(ev.model, (ev.ts or "")[:10], prompt, pricing)
    if rates is None:
        return None
    # Rates are per million tokens: multiply first, divide once, to keep round numbers
    # (1,000,000 x 0.20) exact.
    usd = sum((getattr(ev, field) or 0) * rates.get(rate, 0) for rate, field in _RATE_FIELDS) / 1e6
    mods = pricing.get("modifiers", {})
    if ev.speed == "fast":
        usd *= mods.get("fast", 1.0)
    if ev.service_tier == "batch":
        usd *= mods.get("batch", 1.0)
    if ev.inference_geo == "us" and entry.get("data_residency"):
        usd *= mods.get("inference_geo_us", 1.0)
    usd += (ev.web_search_requests or 0) * mods.get("web_search_per_request", 0.0)
    return round(usd, 6)


def split_cache_write(usage: dict) -> tuple[int, int]:
    """Cache-write tokens of one Claude `usage` block, split by lifetime: (5m, 1h).

    The two lifetimes are billed at different rates, so they must stay apart. Current
    transcripts give the breakdown next to the total:
        {"cache_creation_input_tokens": 150,
         "cache_creation": {"ephemeral_5m_input_tokens": 100,
                            "ephemeral_1h_input_tokens": 50}}          -> (100, 50)
    Some older records put that breakdown dict in cache_creation_input_tokens itself;
    it is read the same way. With no breakdown at all the total is counted as 5-minute,
    the default lifetime. Non-numeric values count as 0.
    """
    total = usage.get("cache_creation_input_tokens")
    breakdown = usage.get("cache_creation")
    if isinstance(total, dict):
        breakdown, total = total, None
    if isinstance(breakdown, dict):
        five = as_int(breakdown.get("ephemeral_5m_input_tokens"))
        hour = as_int(breakdown.get("ephemeral_1h_input_tokens"))
        if five or hour:
            return five, hour
    return as_int(total), 0


def as_int(val) -> int:
    """A token/request count as an int; 0 for None, a missing field, a bool or a non-number.

    Shared by every extractor that reads counts out of a transcript. A non-finite float
    (json.loads accepts NaN, Infinity and 1e400) makes int() raise; the caller skips such
    a record.
    """
    return int(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else 0
