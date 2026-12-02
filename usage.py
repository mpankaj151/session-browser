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
    list-price cost, whether that cost is complete, and the billed figure and its basis;
  * record_session() does the whole pass for one transcript: extract, price, store, roll up.
None of them commits; the caller owns the transaction.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path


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


def default_billing(source: str) -> dict:
    """How a CLI's usage is billed when config says nothing: OpenCode runs on metered API
    keys and records each message's cost itself, so its own figure is the billed one;
    every other CLI runs under a flat subscription, where nothing is billed per session."""
    if source == "opencode":
        return {"mode": "api", "cost_provider": "source"}
    return {"mode": "subscription", "cost_provider": "computed"}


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


def _round(usd: float | None) -> float | None:
    """A USD sum rounded as price_event rounds each event, so float noise from adding
    many events never shows up as a stray last digit."""
    return None if usd is None else round(usd, 6)


def rollup_session(conn, session_id: str, billing: dict, missing_events: int = 0, *,
                   empty_is_zero: bool = False) -> dict:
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
      cost_complete                   1 unless an event with tokens is unpriced, or an
                                      aggregate event sits on a model priced by prompt
                                      size (its figure is then only a lower bound), or —
                                      when the billed figure is the source's own record
                                      (api / source) — an event with tokens has no
                                      recorded cost, so the billed sum is partial; or
                                      `missing_events` of the session's events could
                                      not be stored at all
      price_version                   the current pricing.json version
      cost_computed_at                now, UTC
      cost_billed_usd / cost_basis    by `billing` — see _billed()

    cost_usd, cost_basis and cost_billed_usd are always written together, in one
    statement: the nightly migration labels any row with a cost and no basis 'legacy',
    and a billed figure left over from an earlier pass would contradict the new cost.

    A session with no stored events is left untouched: zero tokens and a NULL cost would
    overwrite figures an earlier pass wrote with a guess — unless `empty_is_zero`, which
    the caller passes only when the source verified that the session holds no usage (an
    authoritative extraction that is complete and empty): then zero is the figure, and
    the row is written with zero tokens and a cost, list and billed, of 0.0. And when no event could be
    priced (cost_usd would be NULL) on a row still labelled 'legacy', its cost_usd,
    cost_basis, cost_complete, cost_billed_usd and price_version are kept as they are:
    a NULL is no better a figure than the old one, and no row may lose a value it had.
    Its tokens, models, premium_requests and cost_computed_at are still written. Likewise models_used and
    model_used are kept when no event names a model; the returned dict then holds the
    kept values, so it always matches the row. Returns {} as well when there is no
    `sessions` row to write to. Does not commit.
    """
    import costs   # here, not at the top: costs imports this module for UsageEvent

    has_tokens = ("input_tokens + output_tokens + cache_read_tokens "
                  "+ cache_write_5m_tokens + cache_write_1h_tokens > 0")
    (n, main_n, inp, out, cache_read, cache_write, cache_1h, premium, list_sum, source_sum,
     unpriced, unrecorded) = conn.execute(
        "SELECT COUNT(*), SUM(is_subagent = 0), SUM(input_tokens), SUM(output_tokens), "
        "SUM(cache_read_tokens), "
        "SUM(cache_write_5m_tokens + cache_write_1h_tokens), SUM(cache_write_1h_tokens), "
        "SUM(premium_requests), SUM(list_usd), SUM(source_usd), "
        f"SUM(list_usd IS NULL AND {has_tokens}), SUM(source_usd IS NULL AND {has_tokens}) "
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
    values = {
        "input_tokens": inp, "output_tokens": out, "cache_read_tokens": cache_read,
        "cache_write_tokens": cache_write, "cache_write_1h_tokens": cache_1h,
        "premium_requests": premium,
        "models_used": json.dumps(models) if models else None,
        "model_used": model_used,
        "cost_usd": cost_usd,
        "cost_complete": 0 if (unpriced or aggregate_tiered or partial_source
                               or missing_events) else 1,
        "price_version": pricing.get("version", ""),
        "cost_computed_at": datetime.now(timezone.utc).isoformat(
            timespec="milliseconds").replace("+00:00", "Z"),
        "cost_billed_usd": billed, "cost_basis": basis,
    }
    # :keep_cost is 1 when nothing was priced and the row is still 'legacy'; each cost
    # column then keeps its stored value (the five are written, or kept, together).
    cost_cols = ("cost_usd", "cost_complete", "price_version", "cost_billed_usd", "cost_basis")
    keep = ("CASE WHEN :cost_usd IS NULL AND cost_basis = 'legacy' "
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
        {**values, "session_id": session_id})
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
    still holds aggregate rows from an earlier release, its events are left untouched. `billing` defaults to default_billing(adapter.name); an
    unknown mode or cost provider raises ValueError before anything is written, so a bad
    config never leaves events replaced under a stale roll-up. Does not commit.
    """
    billing = billing if billing is not None else default_billing(adapter.name)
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
