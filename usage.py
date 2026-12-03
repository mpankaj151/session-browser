"""Usage events: one record per billed API response, the unit costs are computed over.

A coding CLI makes many model requests per session, and each response reports its own
token usage. Pricing those responses one at a time — rather than a session's lumped
totals — is what lets the cost be exact: prices differ per model, change on dated
boundaries, depend on the size of that one request's prompt (Haiku 5.5's tiers), and are
scaled by per-request modifiers (fast mode, the batch tier, US-only inference). See
docs/GLOSSARY.md for the token kinds.

This module defines the record (`UsageEvent`); costs.price_event() turns one into a list
price in USD. Each field maps onto a column of the `usage_events` table that
scripts/migrate-db.py creates.

It also owns that table's writes and the session figures derived from it:
  * replace_session_events() stores one session's events;
  * rollup_session() sums them onto the session's `sessions` row — tokens, models, the
    list-price cost and whether it is complete, and the billed figure, its basis and
    whether it is complete;
  * record_session() does the whole pass for one transcript: extract, price, store, roll up.
None of them commits; the caller owns the transaction.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

import sbconfig


@dataclass
class UsageEvent:
    """One API response's usage, as read from a transcript.

    Token fields are counts of that one response, never running totals. The two
    cache-write fields are split by cache lifetime because they are billed differently:
    a 1-hour cache write costs more than a 5-minute one.
    """
    # Stable id of the response (Claude: message.id), the usage_events primary key.
    event_id: str
    session_id: str
    cli_source: str
    # When the response happened (ISO-8601, UTC). Its date picks the price row in force.
    ts: str = ""
    # The model id exactly as the CLI recorded it; costs.normalize_model() cleans it up.
    model: str = ""
    request_id: str = ""
    # True when a subagent made the request; it still belongs to the parent session.
    is_subagent: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_5m_tokens: int = 0
    cache_write_1h_tokens: int = 0
    # Per-request pricing modifiers as the vendor reports them: speed "fast",
    # service_tier "batch", inference_geo "us". Empty means "standard".
    speed: str = ""
    service_tier: str = ""
    inference_geo: str = ""
    # Server-side web searches, billed per request on top of tokens.
    web_search_requests: int = 0
    # Copilot's premium-request count, when the source reports one.
    premium_requests: float | None = None
    # List price of this event in USD, and which pricing.json version produced it.
    # None means the model could not be priced — never 0.
    list_usd: float | None = None
    price_version: str = ""
    # A cost the source recorded itself (OpenCode), kept as reported.
    source_usd: float | None = None
    # True when this one record is a total covering many API requests — a source that
    # reports only one figure per model for a whole session (Copilot). No single
    # request's prompt size is known, so a prompt-size price tier cannot be chosen:
    # costs.price_event() takes the first tier and rollup_session() marks the cost
    # incomplete.
    is_aggregate: bool = False


# SQL: "this usage_events row carries tokens" — the one spelling every query over the
# ledger uses (the roll-up here, scripts/migrate-db.py's backfill, compute-costs' unpriced
# list, usage_report). Unqualified column names: inside a subquery FROM usage_events they
# resolve to that table even where an outer `sessions` has columns of the same name.
HAS_TOKENS = ("input_tokens + output_tokens + cache_read_tokens "
              "+ cache_write_5m_tokens + cache_write_1h_tokens > 0")


# usage_events columns, in UsageEvent field order: the dataclass and the table are kept
# one-to-one, so the insert is built from the fields rather than listed twice.
_COLUMNS = tuple(f.name for f in fields(UsageEvent))
_UPDATE_SET = ", ".join(f"{c} = excluded.{c}" for c in _COLUMNS if c != "event_id")
_INSERT_SQL = (
    f"INSERT INTO usage_events ({', '.join(_COLUMNS)}) "
    f"VALUES ({', '.join(':' + c for c in _COLUMNS)}) "
    # An id the session already owns takes the re-read values (a later transcript line
    # can carry a larger final usage). The same response can also appear in two
    # sessions' transcripts (a resumed or forked session replays its parent's history):
    # the first session to store it keeps it, unchanged, so it is counted once across
    # the registry — the WHERE turns that conflict into a no-op.
    f"ON CONFLICT(event_id) DO UPDATE SET {_UPDATE_SET} "
    "WHERE usage_events.session_id = excluded.session_id"
)


# SQLite's INTEGER is a signed 64-bit value; binding a Python int outside it raises.
_SQLITE_INT_MIN, _SQLITE_INT_MAX = -(2 ** 63), 2 ** 63 - 1


def _storable(ev: UsageEvent) -> bool:
    """False when one of the event's integer fields is outside SQLite's INTEGER range —
    a corrupt count no real response reports, and one that would fail the whole insert."""
    return all(_SQLITE_INT_MIN <= v <= _SQLITE_INT_MAX for v in asdict(ev).values()
               if isinstance(v, int) and not isinstance(v, bool))


def replace_session_events(conn, session_id: str, events: list[UsageEvent], *,
                           authoritative: bool = False) -> int:
    """Store `events` as `session_id`'s usage. Returns how many rows the session owns
    afterwards.

    Stored per-response events never shrink on a re-read. An extraction is only as
    complete as the files it could open: a subagent transcript that vanished or cannot
    be read while the main one survives must not delete the responses stored from it.
    So a per-response event (is_aggregate false) is upserted by event_id — a new id is
    inserted, an id this session owns takes the new values — and a stored event missing
    from `events` is left as it is. An event another session already owns stays with
    that session, unchanged (see _INSERT_SQL), so the count can be lower than
    len(events).

    Aggregate events are the exception: each restates a whole-session total, so a
    re-read replaces the session's stored aggregates rather than adding to them. And
    any non-empty extraction deletes them — when a source moves from aggregates to
    per-response events, its old totals must not be summed with the new events.

    An empty list changes nothing: an extraction that found no usage (a transcript cut
    short, a format the extractor no longer reads) must not wipe events stored from an
    earlier, fuller read. The one exception is an empty list passed with
    `authoritative`: the caller has verified that the session now holds no usage at all
    (an OpenCode undo removed every assistant message), so every stored row of this
    session, aggregates included, is deleted.

    `authoritative` lifts the never-shrink rule for a source whose extraction is always
    the whole session (usage_extractors.AUTHORITATIVE — OpenCode, whose mirror is one
    file read whole, and whose undo deletes the reverted messages): a non-empty
    extraction then also deletes this session's stored per-response events whose id it
    no longer contains, so the session's usage is exactly what the source now records.
    Only this session's rows are deleted — never an event another session owns — and an
    empty extraction still changes nothing. An id present but unstorable this time is
    not "missing": its stored row is kept.

    An event with a count SQLite cannot store (beyond 64 bits) is skipped, with one
    stderr line for the call, so one corrupt record never costs the session its other
    events; a list of nothing but such events counts as empty.
    """
    storable = [ev for ev in events if _storable(ev)]
    if len(storable) < len(events):
        bad = [ev.event_id for ev in events if not _storable(ev)]
        print(f"  ! usage: skipped {len(bad)} event(s) of {session_id} with a count too "
              f"large to store (first: {bad[0]})", file=sys.stderr)
    seen = {ev.event_id for ev in events}
    events = storable
    if authoritative and not seen:
        conn.execute("DELETE FROM usage_events WHERE session_id = ?", (session_id,))
    elif events:
        conn.execute("DELETE FROM usage_events WHERE session_id = ? AND is_aggregate = 1",
                     (session_id,))
        if authoritative:
            gone = [r[0] for r in conn.execute(
                "SELECT event_id FROM usage_events WHERE session_id = ? AND is_aggregate = 0",
                (session_id,)) if r[0] not in seen]
            # In chunks: one bound parameter per id, under SQLite's variable limit.
            for i in range(0, len(gone), 500):
                chunk = gone[i:i + 500]
                conn.execute(f"DELETE FROM usage_events WHERE session_id = ? AND event_id IN "
                             f"({', '.join('?' * len(chunk))})", (session_id, *chunk))
        # Stored under the session being written, whatever the event says: this call is
        # what decides ownership (a subagent's events belong to the parent session).
        conn.executemany(_INSERT_SQL, [{**asdict(ev), "session_id": session_id}
                                       for ev in events])
    return conn.execute("SELECT COUNT(*) FROM usage_events WHERE session_id = ?",
                        (session_id,)).fetchone()[0]


def _billed(billing: dict, cost_usd: float | None,
            source_usd: float | None) -> tuple[float | None, str]:
    """(cost_billed_usd, cost_basis) for a session under `billing`:

      mode          cost_provider   cost_billed_usd       cost_basis
      subscription  any             NULL                  'subscription'
      free          any             0.0                   'free'
      api           computed        cost_usd (list price) 'list-price'
      api           source          sum of source_usd     'source'

    Raises ValueError for any other combination rather than guess a figure.
    """
    mode, provider = billing.get("mode"), billing.get("cost_provider")
    if mode == "subscription":
        return None, "subscription"
    if mode == "free":
        return 0.0, "free"
    if mode == "api" and provider == "computed":
        return cost_usd, "list-price"
    if mode == "api" and provider == "source":
        return source_usd, "source"
    raise ValueError(f"unknown billing {billing!r}")


def basis_of(billing: dict) -> str:
    """The cost_basis a rolled-up session takes under `billing` (see _billed); raises
    ValueError for a billing _billed() rejects. A 'legacy' row can still keep its label
    (see rollup_session)."""
    return _billed(billing, None, None)[1]


def _round(usd: float | None) -> float | None:
    """A USD sum rounded as price_event rounds each event, so float noise from adding
    many events never shows up as a stray last digit."""
    return None if usd is None else round(usd, 6)


def rollup_session(conn, session_id: str, billing: dict, missing_events: int = 0, *,
                   empty_is_zero: bool = False, skip_kept_legacy: bool = False) -> dict:
    """Recompute `session_id`'s figures from its stored usage events and write them onto
    its `sessions` row. Returns the values written ({} when it has no events).

      input/output/cache_read_tokens  sums over the events
      cache_write_tokens              5-minute + 1-hour writes; cache_write_1h_tokens the
                                      1-hour share alone
      premium_requests                sum; NULL when no event reports one
      models_used                     sorted JSON array of the models seen, subagents
                                      included
      model_used                      only when the row's is NULL or empty (the
                                      indexer's header model is the label): the model
                                      with the most output tokens on the main thread
                                      (ties: alphabetical first), over the subagents
                                      only when there is no main thread
      cost_usd                        sum of the priced events' list_usd; NULL if none
      cost_complete                   completeness of cost_usd, the LIST value only: 1
                                      unless an event with tokens is unpriced, or an
                                      aggregate event sits on a model priced by prompt
                                      size (its figure is then only a lower bound), or
                                      `missing_events` of the session's events could
                                      not be stored at all. It does not look at
                                      source_usd — that is billed_complete's business
      price_version                   the current pricing.json version
      cost_computed_at                now, UTC
      cost_billed_usd / cost_basis    by `billing` — see _billed()
      missing_events                  `missing_events`, kept for later roll-ups from the
                                      stored events (scripts/compute-costs.py's relabel)
      billed_complete                 completeness of cost_billed_usd, by basis:
                                        'source'        1 when every event with tokens
                                                        has a recorded source_usd and
                                                        `missing_events` is 0, else 0
                                        'list-price'    cost_complete
                                        'free'          1
                                        'subscription'  NULL (nothing billed per session)
                                      So a gateway OpenCode session on a model with no
                                      list price, with a cost recorded on every message,
                                      is cost_complete 0 and billed_complete 1.

    cost_usd, cost_basis, cost_billed_usd and both completeness flags are always
    written together, in one
    statement: the nightly migration labels any row with a cost and no basis 'legacy',
    and a billed figure left over from an earlier pass would contradict the new cost.

    A session with no stored events is left untouched: zero tokens and a NULL cost would
    overwrite figures an earlier pass wrote with a guess — unless `empty_is_zero`, which
    the caller passes only when the source verified that the session holds no usage (an
    authoritative extraction that is complete and empty): then zero is the figure, and
    the row is written with zero tokens and a cost, list and billed, of 0.0. And when no event could be
    priced (cost_usd would be NULL) on a row still labelled 'legacy', its cost_usd,
    cost_basis, cost_complete, cost_billed_usd and price_version are kept as they are:
    a NULL is no better a figure than the old one, and no row may lose a value it had
    (billed_complete and missing_events are kept with them).
    The exception is source billing (api / source) with a WHOLE recorded cost — at least
    one event carries source_usd, every event with tokens does, and no event is missing
    (`missing_events` 0): that recorded sum is the billed figure, so the row takes it
    and basis 'source' even though nothing was list-priced. A partial recorded sum never
    replaces a legacy figure. Its tokens, models,
    premium_requests and cost_computed_at are still written. Likewise models_used and
    model_used are kept when no event names a model; the returned dict then holds the
    kept values, so it always matches the row. Returns {} as well when there is no
    `sessions` row to write to — and, with `skip_kept_legacy`, when the row is 'legacy'
    and would keep its figure: nothing is written then, not even cost_computed_at (the
    relabel pass in scripts/compute-costs.py, which revisits such rows every run). Does
    not commit.
    """
    import costs   # here, not at the top: costs imports this module for UsageEvent

    (n, main_n, inp, out, cache_read, cache_write, cache_1h, premium, list_sum, source_sum,
     unpriced, unrecorded) = conn.execute(
        "SELECT COUNT(*), SUM(is_subagent = 0), SUM(input_tokens), SUM(output_tokens), "
        "SUM(cache_read_tokens), "
        "SUM(cache_write_5m_tokens + cache_write_1h_tokens), SUM(cache_write_1h_tokens), "
        "SUM(premium_requests), SUM(list_usd), SUM(source_usd), "
        f"SUM(list_usd IS NULL AND {HAS_TOKENS}), SUM(source_usd IS NULL AND {HAS_TOKENS}) "
        "FROM usage_events WHERE session_id = ?", (session_id,)).fetchone()
    if not n:
        if not empty_is_zero:
            return {}
        # Verified to hold no usage: every sum is a real zero, not an unknown.
        inp = out = cache_read = cache_write = cache_1h = 0
        list_sum = source_sum = 0.0

    # (model, output tokens over all events, over the main thread's, main-thread events)
    by_model = conn.execute(
        "SELECT model, SUM(output_tokens), "
        "SUM(CASE WHEN is_subagent = 0 THEN output_tokens ELSE 0 END), SUM(is_subagent = 0) "
        "FROM usage_events "
        "WHERE session_id = ? AND model IS NOT NULL AND model != '' GROUP BY model",
        (session_id,)).fetchall()
    models = sorted(r[0] for r in by_model)
    # model_used has one owner: indexer.upsert(), which writes the transcript header's
    # model on every hook and watcher event. That need not be the model with the most
    # output — a user who switched models mid-session has two — so a roll-up that
    # wrote its own pick would flip the label back and forth between nightly runs and
    # hook events. The roll-up therefore only FILLS an empty model_used (see the UPDATE
    # below), with the heaviest main-thread model: ranked over subagent events too, a
    # busy cheaper subagent would label the session. Only a session with no main-thread
    # event at all is ranked over its subagents.
    ranked = ([(m, main_out) for m, _, main_out, main_k in by_model if main_k] if main_n
              else [(m, all_out) for m, all_out, _, _ in by_model])
    model_used = min(ranked, key=lambda r: (-r[1], r[0]))[0] if ranked else None

    pricing = costs.load_pricing()
    aggregate_tiered = any(
        costs.has_prompt_tiers(model, day, pricing)
        for model, day in conn.execute(
            "SELECT DISTINCT model, substr(ts, 1, 10) FROM usage_events "
            "WHERE session_id = ? AND is_aggregate = 1", (session_id,)))

    cost_usd = _round(list_sum)
    billed, basis = _billed(billing, cost_usd, _round(source_sum))
    partial_source = basis == "source" and bool(unrecorded)
    # The two completeness flags (see the docstring): the list value's, and the billed
    # figure's by basis.
    cost_complete = 0 if (unpriced or aggregate_tiered or missing_events) else 1
    billed_complete = {"source": 0 if (partial_source or missing_events) else 1,
                       "list-price": cost_complete, "free": 1}.get(basis)
    values = {
        "input_tokens": inp, "output_tokens": out, "cache_read_tokens": cache_read,
        "cache_write_tokens": cache_write, "cache_write_1h_tokens": cache_1h,
        "premium_requests": premium,
        "models_used": json.dumps(models) if models else None,
        "model_used": model_used,
        "cost_usd": cost_usd,
        "cost_complete": cost_complete,
        "price_version": pricing.get("version", ""),
        "cost_computed_at": datetime.now(timezone.utc).isoformat(
            timespec="milliseconds").replace("+00:00", "Z"),
        "cost_billed_usd": billed, "cost_basis": basis,
        "billed_complete": billed_complete,
        # Kept on the row so a later roll-up from the stored events alone (the relabel
        # pass) knows whether events were missing — see scripts/migrate-db.py.
        "missing_events": int(missing_events or 0),
    }
    # :keep_legacy is 1 when there is no new figure to offer — nothing was list-priced
    # and, under source billing, the recorded sum is absent or partial; a row still
    # labelled 'legacy' then keeps each cost column's stored value (the seven are
    # written, or kept, together).
    whole_source = (basis == "source" and billed is not None and not partial_source
                    and not missing_events)
    keep_legacy = cost_usd is None and not whole_source
    if skip_kept_legacy and keep_legacy and (conn.execute(
            "SELECT cost_basis FROM sessions WHERE session_id = ?",
            (session_id,)).fetchone() or (None,))[0] == "legacy":
        return {}
    cost_cols = ("cost_usd", "cost_complete", "price_version", "cost_billed_usd", "cost_basis",
                 "billed_complete", "missing_events")
    keep = ("CASE WHEN :keep_legacy AND cost_basis = 'legacy' "
            "THEN {col} ELSE :{col} END")
    conn.execute(
        "UPDATE sessions SET input_tokens = :input_tokens, output_tokens = :output_tokens, "
        "cache_read_tokens = :cache_read_tokens, cache_write_tokens = :cache_write_tokens, "
        "cache_write_1h_tokens = :cache_write_1h_tokens, "
        "premium_requests = :premium_requests, "
        "models_used = COALESCE(:models_used, models_used), "
        # Kept unless NULL or empty — the indexer's header model is the label.
        "model_used = COALESCE(NULLIF(model_used, ''), :model_used, model_used), "
        "cost_computed_at = :cost_computed_at, "
        + ", ".join(f"{c} = {keep.format(col=c)}" for c in cost_cols)
        + " WHERE session_id = :session_id",
        {**values, "session_id": session_id, "keep_legacy": int(keep_legacy)})
    row = conn.execute(
        f"SELECT models_used, model_used, {', '.join(cost_cols)} FROM sessions "
        "WHERE session_id = ?", (session_id,)).fetchone()
    if row is None:
        return {}
    # The effective values: the COALESCE and CASE above may have kept stored ones.
    values.update(zip(("models_used", "model_used") + cost_cols, tuple(row)))
    return values


def record_session(path: Path, adapter, conn, billing: dict | None = None) -> dict | None:
    """The full cost pass for one transcript: extract its usage events, price each one,
    store them, and roll the session up. Returns rollup_session()'s values.

    None — with nothing written — when there is no extractor for this CLI (the
    usage_extractors module or its entry for adapter.name is absent), the transcript's
    header does not parse, or the registry has no `sessions` row for its session (events
    stored for a row that does not exist would claim their ids before the real owner's
    pass). Extraction and pricing finish before the first write, so a caller that commits
    per transcript never holds the write lock while one is read. An event with no
    timestamp (an aggregate, or a message whose time was not recorded) is dated by the
    header's last_activity (start_time when that is empty). An event too large to store
    is skipped and leaves the session incomplete, and so do records the extractor itself
    had to skip (a usage_extractors.Extraction's `skipped` count) and non-aggregate
    events dated from the header (their price row is a guess). A source in
    usage_extractors.AUTHORITATIVE has its events stored with authoritative=True (see
    replace_session_events) only when the extraction is verified complete
    (Extraction.complete) — a verified EMPTY extraction then clears the session and
    rolls it up to zero tokens and a 0.0 cost. Otherwise the session is marked
    incomplete, one stderr line names the session and the reason, and nothing stored is
    lowered: what was read is upserted without deleting anything, or, if the session
    still holds aggregate rows from an earlier release, its events are left untouched.
    `billing` defaults to sbconfig.billing_for(adapter.name) — the [billing] config, for
    the nightly pass and the hooks' and watcher's record_session_safely alike; an unknown
    mode or cost provider raises ValueError before anything is written, so a bad config
    never leaves events replaced under a stale roll-up. Does not commit.
    """
    billing = billing if billing is not None else sbconfig.billing_for(adapter.name)
    _billed(billing, None, None)      # validate now; raises ValueError
    try:
        # Imported here so this module works (and its tests run) without the extractor
        # table; only the module itself being absent counts as "no extractor" — an
        # import error inside it is a bug and propagates.
        import usage_extractors
        from usage_extractors import EXTRACTORS
    except ModuleNotFoundError as e:
        if e.name != "usage_extractors":
            raise
        return None
    import costs   # here, not at the top: costs imports this module for UsageEvent

    extract = EXTRACTORS.get(adapter.name)
    if extract is None:
        return None
    header = adapter.parse_header(path)
    if header is None:
        return None
    if conn.execute("SELECT 1 FROM sessions WHERE session_id = ?",
                    (header.session_id,)).fetchone() is None:
        return None
    events = extract(path, header.session_id)
    pricing = costs.load_pricing()
    undated = 0
    for ev in events:
        # An aggregate covers a whole session and has no one time of its own, and a
        # response whose time was not recorded has lost its own: either is dated by the
        # session's last activity, which picks the price row in force. For a response
        # that is a guess at its price row, so it leaves the session incomplete (an
        # aggregate is dated this way by design and is judged by the aggregate rule).
        if not ev.ts:
            undated += not ev.is_aggregate
            ev.ts = (getattr(header, "last_activity", "")
                     or getattr(header, "start_time", "") or "")
        ev.list_usd = costs.price_event(ev, pricing)
        ev.price_version = pricing.get("version", "")
    # Counted here rather than returned by replace_session_events (which reports the
    # rows the session owns): a skipped event is usage the roll-up cannot see.
    skipped = (sum(1 for ev in events if not _storable(ev))
               + getattr(events, "skipped", 0) + undated)
    # A source in AUTHORITATIVE replaces its stored events outright only when the
    # extractor verified this read is the whole session — even when that read is empty
    # (every message undone): the session is then cleared and rolled up to zero.
    # Otherwise (a file cut short, an unparseable line, sums that do not match its own
    # header) the session is incomplete until a clean read, and its stored events are
    # never lowered: what was read is upserted without deleting anything — or, when the
    # session still holds whole-session aggregates from an earlier release, nothing is
    # written at all, since any upsert deletes those aggregates and a partial read
    # would then replace the session's whole recorded total with a part of it.
    sid = header.session_id
    authoritative = adapter.name in getattr(usage_extractors, "AUTHORITATIVE", ())
    verified = authoritative and getattr(events, "complete", False)
    if authoritative and not verified:
        skipped += 1
        print(f"  ! usage: {sid}: {adapter.name} transcript not verified complete "
              f"({getattr(events, 'problem', '') or 'no verification'}); stored events "
              "kept, session marked incomplete", file=sys.stderr)
        if conn.execute("SELECT 1 FROM usage_events WHERE session_id = ? AND is_aggregate = 1 "
                        "LIMIT 1", (sid,)).fetchone() is None:
            replace_session_events(conn, sid, events)
    else:
        replace_session_events(conn, sid, events, authoritative=verified)
    return rollup_session(conn, sid, billing, missing_events=skipped,
                          empty_is_zero=verified and not events)


# The live paths price a session at most once a minute: a long turn makes the watcher
# re-read a large live transcript at every quiet spell, and Claude's Stop hook fires after
# every reply. A figure under a minute old is current enough while the session runs; the
# session's final figure comes from a forced pass (Claude's SessionEnd, every OpenCode
# hook run) or, for a watched transcript, the watcher's trailing pass (watcher._Handler).
PRICE_MIN_INTERVAL_S = 60
# How long a FORCED pass waits for another pass's lock on the same session, polling every
# PRICE_LOCK_POLL_S. The forced callers are the Claude hook's --price --force child and the
# OpenCode hook process, both detached, and the watcher's mid-pass repeat and trailing
# pass, which wait on the watcher's own Timer threads (daemon threads for the trailing
# pass); none of them is a CLI's own process, so waiting blocks no CLI. Two minutes covers
# the parse of the largest real transcripts, re-run included. Unforced passes never wait.
# Waiters coalesce on evidence, not clocks: a pass that commits records in its lock file
# the transcript's (size, mtime, inode) it read; a forced pass that had to wait skips only
# when that record equals the transcript's stamp now — and only for _COALESCE_SOURCES
# (see _priced_pass).
PRICE_LOCK_WAIT_S = 120
PRICE_LOCK_POLL_S = 0.5
# The sources whose usage extraction reads the one file at the transcript path and
# nothing else, so the stamp of that file covers everything a pass priced. "claude" is
# excluded: its extraction also reads <session>/subagents/**/agent-*.jsonl, which the
# stamp of the main transcript does not cover, so a subagent file can grow while the
# main file's stamp stays the same — a Claude waiter always prices. Never add a source
# whose extraction reads more than that one file.
_COALESCE_SOURCES = frozenset({"opencode", "codex", "copilot"})


def record_session_safely(path: Path, adapter, *, force: bool = False) -> str:
    """record_session() for one transcript as its own committed unit of work, for the
    live paths — the hooks' detached tier and the watcher — where a failure must never
    reach the caller. Returns what happened, as one of:

      "priced"          the session's events and figures were written
      "skipped-recent"  not forced, and the session was priced under
                        PRICE_MIN_INTERVAL_S ago — nothing read; or forced, found the
                        lock held and waited for it, the source is a single-file one
                        (_COALESCE_SOURCES — never Claude), and the lock file's record —
                        the (size, mtime, inode) a committed pass read and priced —
                        equals the transcript's (size, mtime, inode) now — nothing read
      "skipped-locked"  another pass holds the session's lock: an unforced pass returns
                        at once; a forced one waits up to PRICE_LOCK_WAIT_S and, if the
                        lock is still held, gives up with one stderr line
      "nothing"         nothing to record: no usable pricing table, no extractor for
                        this CLI, no header, no registry row, or no usage in the file
      "error"           any exception, reported as one stderr line

    Opens its own registry connection (indexer.connect, so a busy registry is waited on
    for at most its 5-second busy_timeout), records, commits and closes. Any exception —
    an unreadable transcript, a registry still locked after the timeout, a bad price
    table, a bug in an extractor — is swallowed and reported as exactly one stderr line,
    `[usage] <path>: <error>`; the uncommitted writes are discarded with the connection,
    so the session keeps its previous events and figures. The nightly cost pass will try
    again.

    Four guards keep the live paths from piling up on one session:
      * minimum interval — unless `force`, a session whose cost_computed_at is under
        PRICE_MIN_INTERVAL_S old is skipped (one SELECT, before any parsing);
      * one pass per session at a time, across processes — a non-blocking lock on
        <registry dir>/price-locks/<session>.lock (see _price_lock). The OS drops the lock
        when its process dies, so a crashed pass never blocks the next;
      * latest state wins — the transcript's (size, mtime, inode) is read before parsing
        and again after the lock is released; if any moved, the pass runs once more,
        forced (without waiting for the lock), so a pass skipped meanwhile cannot leave
        an older figure behind. Size catches an append within the same second on a
        filesystem with 1-second mtimes; the inode catches a whole-file rewrite through
        a temp file and os.replace (the OpenCode mirror) that keeps both. At most one
        re-run;
      * coalescing — for a single-file source only (_COALESCE_SOURCES), a forced pass
        that had to wait for the lock does not re-price content a committed pass already
        priced, judged only by the stamp recorded in the lock file (see _priced_pass) —
        never by cost_computed_at, which a pass writes after its read and the nightly
        pass writes without the lock.

    The lock is never held while the transcript is read: record_session() extracts and
    prices before its first write, and this connection has no transaction open until
    then. With no usable pricing table (pricing.json missing or empty) nothing is done,
    as in scripts/compute-costs.py: re-costing against an empty table would replace
    stored figures with NULL. Makes no network call.
    """
    try:
        import costs    # here, not at the top: costs imports this module for UsageEvent
        if not costs.load_pricing().get("models"):
            return "nothing"
        status, started = _priced_pass(path, adapter, force=force, wait=force)
        if started is not None and _stamp(path) not in (None, started):
            _priced_pass(path, adapter, force=True, wait=False)
        return status
    except Exception as e:  # noqa: BLE001 — a live path must never fail on a cost pass
        _report(path, e)
        return "error"


def _report(path, error) -> None:
    """The one `[usage] <path>: <error>` stderr line; never raises."""
    try:
        print(f"[usage] {path}: {error}".replace("\n", " "), file=sys.stderr)
    except Exception:  # noqa: BLE001
        pass            # a closed stderr must not turn into an exception either


def _stamp(path) -> tuple[int, int, int] | None:
    """(size, mtime in ns, inode) of the file, or None when it cannot be read.
    Transcripts are appended to, so size grows with every write even when a coarse mtime
    does not move, and the inode never changes. An OpenCode mirror is rewritten whole
    through a temp file and os.replace, which always gives it a new inode — so two
    contents of equal length written within one coarse mtime tick still differ."""
    try:
        st = Path(path).stat()
        return st.st_size, st.st_mtime_ns, st.st_ino
    except (OSError, ValueError):
        return None


def price_due_in(path, adapter) -> float:
    """Seconds until an unforced pass for this transcript's session is no longer skipped
    by the minimum interval (0 when it is due now). For the watcher, which schedules its
    trailing pass for that moment. Never raises: when it cannot tell, the full interval."""
    try:
        import indexer
        conn = indexer.connect()
        try:
            age = _priced_age(conn, _session_key(path, adapter))
        finally:
            conn.close()
    except Exception:  # noqa: BLE001
        return float(PRICE_MIN_INTERVAL_S)
    if age is None or age >= PRICE_MIN_INTERVAL_S:
        return 0.0
    return PRICE_MIN_INTERVAL_S - age


def _session_key(path, adapter) -> str:
    """The session id the live guards key on: the adapter's id for the path (no read
    of the file), else the file name's stem."""
    fn = getattr(adapter, "session_id_for_path", None)
    sid = None
    if callable(fn):
        try:
            sid = fn(Path(path))
        except Exception:  # noqa: BLE001
            sid = None
    return str(sid or Path(path).stem)


def _computed_at(conn, session_id: str) -> datetime | None:
    """The session's cost_computed_at as an aware UTC datetime, or None when it was never
    computed or does not parse. A plain SELECT — no transaction."""
    import sqlite3
    try:
        row = conn.execute("SELECT cost_computed_at FROM sessions WHERE session_id = ?",
                           (session_id,)).fetchone()
    except sqlite3.Error:
        return None
    if not row or not row[0]:
        return None
    try:
        at = datetime.fromisoformat(str(row[0]).replace("Z", "+00:00"))
    except ValueError:
        return None
    return at if at.tzinfo is not None else at.replace(tzinfo=timezone.utc)


def _priced_age(conn, session_id: str) -> float | None:
    """Seconds since the session's cost was computed, or None when it never was (or the
    value does not parse, or lies in the future)."""
    at = _computed_at(conn, session_id)
    if at is None:
        return None
    age = (datetime.now(timezone.utc) - at).total_seconds()
    return age if age >= 0 else None


def _priced_recently(conn, session_id: str) -> bool:
    """True when the session's cost was computed under PRICE_MIN_INTERVAL_S ago."""
    age = _priced_age(conn, session_id)
    return age is not None and age < PRICE_MIN_INTERVAL_S


def _price_lock(conn, session_id: str):
    """Take the session's pricing lock without waiting, in a price-locks/ directory
    beside the registry file `conn` has open — so the lock is scoped to the registry
    being written (a throwaway `sb demo` registry, or a test's, never contends with the
    real one). Returns (handle, busy):

      (open file, False)  taken; closing the handle releases it
      (None, True)        another pass holds it
      (None, False)       no lock is possible — no fcntl (Windows), a registry with no
                          file (in-memory), or a lock file that cannot be created or
                          locked — and the caller prices unlocked, as before this guard

    Lock files are never deleted: removing one a live pass holds would let a second
    pass lock a new file of the same name.

    The file is opened read-write without truncating, because its content is the
    session's priced-stamp record (_write_record / _record_matches), which must survive
    from one pass to the next. Invariant: a record is written only after a pass has
    committed the figures for the content it read at that stamp, while it still holds
    the lock, and any pass that ends otherwise empties it. So a record left behind by a
    crashed process is stale only in the safe direction — that content was priced."""
    try:
        import fcntl
    except ImportError:
        return None, False
    import os
    import re
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", session_id)[:200]
    if not safe:
        return None, False
    try:
        # PRAGMA database_list: (seq, name, file) per attached database; "main" first.
        db_file = conn.execute("PRAGMA database_list").fetchone()[2]
        if not db_file:
            return None, False
        locks = Path(db_file).parent / "price-locks"
        locks.mkdir(parents=True, exist_ok=True)
        fd = os.open(locks / f"{safe}.lock", os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fh = os.fdopen(fd, "r+", encoding="ascii", errors="replace")
        except BaseException:
            os.close(fd)
            raise
    except Exception:  # noqa: BLE001
        return None, False
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fh, False
    except BlockingIOError:
        fh.close()
        return None, True
    except Exception:  # noqa: BLE001 — e.g. a filesystem without locks
        fh.close()
        return None, False


def _priced_pass(path, adapter, *, force: bool, wait: bool) -> tuple[str, tuple | None]:
    """One guarded pass: (status, the transcript's _stamp() captured just before it
    was read — None when it could not be stat'ed or nothing was read). `force` skips the
    minimum interval; `wait` makes a held lock a bounded wait instead of a skip. Errors
    propagate to the caller."""
    import time
    import indexer  # here: indexer is not needed by anything else in this module
    sid = _session_key(path, adapter)
    conn = indexer.connect()
    try:
        # The interval check comes before the lock, so the lock is only ever held by a
        # pass that will actually read the transcript.
        if not force and _priced_recently(conn, sid):
            return "skipped-recent", None
        lock, busy = _price_lock(conn, sid)
        waited = False
        if busy and wait:
            waited = True       # found held at least once: may coalesce (below)
            deadline = time.monotonic() + PRICE_LOCK_WAIT_S
            while busy and time.monotonic() < deadline:
                time.sleep(PRICE_LOCK_POLL_S)
                lock, busy = _price_lock(conn, sid)
            if busy:
                _report(path, f"pricing lock for {sid} still held after {PRICE_LOCK_WAIT_S}s; "
                              "left to the next pass")
        if busy:
            return "skipped-locked", None
        # The lock file's record after this pass: None = leave it as it is; () = empty it;
        # a stamp = the content this pass read and committed.
        record = ()
        try:
            if (waited and lock is not None
                    and getattr(adapter, "name", None) in _COALESCE_SOURCES
                    and _record_matches(lock, _stamp(path))):
                # Coalesce a burst of forced waiters (the OpenCode plugin can start one
                # hook per idle event): a committed pass recorded that it priced the
                # transcript at exactly the size, mtime and inode it has now, under this
                # lock — do not parse it again. The record stays: it is still true.
                record = None
                return "skipped-recent", None
            started = _stamp(path)
            r = record_session(path, adapter, conn)
            conn.commit()
            if r and started is not None:
                record = started
            return ("priced" if r else "nothing"), started
        finally:
            if lock is not None:
                if record is not None:
                    _write_record(lock, record)
                lock.close()        # releases the flock
    finally:
        conn.close()    # without a commit, closing discards the session's writes


def _write_record(fh, stamp) -> None:
    """Replace the lock file's record with `stamp` ("<size> <mtime_ns> <ino>\\n"), or
    empty it when `stamp` is falsy. Called only while the lock is held. Never raises: a
    record that cannot be written must not change the pass's result — and if the truncate
    itself failed, the old record may stay, which is why a record is only ever a claim
    about content that was priced (see _price_lock)."""
    try:
        fh.seek(0)
        fh.truncate()
        if stamp:
            fh.write(" ".join(str(int(v)) for v in stamp) + "\n")
        fh.flush()
    except Exception:  # noqa: BLE001
        pass


def _record_matches(fh, stamp) -> bool:
    """True when the lock file's record parses to exactly `stamp` (the transcript's
    (size, mtime_ns, inode) now): exactly three digit tokens. Anything else — no stamp
    (the transcript cannot be stat'ed), an empty or unparseable record, the two-token
    record an earlier version wrote, a different stamp, a read error — is False, and the
    caller prices."""
    if stamp is None:
        return False
    try:
        fh.seek(0)
        parts = fh.read(128).split()
        if len(parts) != 3 or not all(p.isdigit() for p in parts):
            return False
        return tuple(int(p) for p in parts) == tuple(stamp)
    except Exception:  # noqa: BLE001
        return False
