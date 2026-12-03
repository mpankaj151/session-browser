"""Per-CLI extractors: read one session's transcript(s) into a list of UsageEvents.

Each extractor takes (transcript path, session id) and returns one `usage.UsageEvent`
per billed API response — never per transcript line. Pricing is not done here: the
events leave with list_usd and price_version unset, and costs.price_event() fills them
in later; source_usd is set only where the CLI recorded a cost itself (OpenCode).
EXTRACTORS maps a source name (the adapter's `name`) to its extractor so callers can
dispatch without knowing the CLIs.

Every extractor is read-only and tolerant: a file that cannot be opened contributes
nothing, and a line that is not valid JSON (typically a half-written last line of a
session still in progress) is skipped.

An extractor for a source listed in usage._COALESCE_SOURCES must read only the file at
`path`, because live pricing skips re-reading when that file's stamp is unchanged.

Claude and OpenCode are read per response (OpenCode per assistant message, with the
cost it recorded), and so is Codex (from the differences between its running totals).
Copilot records only whole-session totals per model, so each becomes one aggregate
event (is_aggregate=True) — see extract_copilot for what that can and cannot tell the
pricing.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable

import costs
from costs import as_int
from usage import UsageEvent


class Extraction(list):
    """A list of UsageEvents that also says how far it can be trusted.

      skipped   usage records the extractor saw but could not turn into an event (an
                OpenCode message with no id); usage.record_session() adds the count to
                the roll-up's missing_events, so such a session is marked incomplete.
      complete  True only when the extractor has VERIFIED that these events are the
                session's whole usage (extract_opencode: read to the end, every line
                parsed, every message kept, and the sums reconcile with the file's own
                header). Only a complete extraction of an AUTHORITATIVE source may delete
                stored events (see record_session).
      problem   why it is not complete, for the one stderr line record_session prints.

    A plain list means nothing skipped and nothing verified."""
    skipped: int = 0
    complete: bool = False
    problem: str = ""


def _s(val) -> str:
    """A text field as a str; "" for null or any non-string value (a dict, a number)."""
    return val if isinstance(val, str) else ""


def _claude_file(path: Path, session_id: str, is_subagent: bool,
                 events: dict[str, UsageEvent]) -> None:
    """Fold one Claude Code JSONL file's usage records into `events`, keyed by message id.

    Claude Code writes one transcript line per content block of a response (thinking,
    text, tool_use...), and every one of those lines repeats the same message.id and the
    same usage. Summing lines therefore counts one response two or three times; keying
    by message.id counts it once. When lines for one id disagree (rare: a later line
    carries the final, larger usage) the last line seen wins.
    """
    try:
        fh = open(path, "r", encoding="utf-8", errors="replace")
    except OSError:
        return
    try:
        with fh:
            for line in fh:
                # Substring prefilter before the JSON parse: transcripts run to megabytes
                # and only a minority of lines are assistant records carrying usage.
                if '"usage"' not in line or '"assistant"' not in line:
                    continue
                try:
                    rec = json.loads(line)
                except (ValueError, RecursionError):
                    # Invalid JSON (JSONDecodeError is a ValueError), or nesting deep
                    # enough to exhaust the parser's recursion limit.
                    continue
                if not isinstance(rec, dict) or rec.get("type") != "assistant":
                    continue
                msg = rec.get("message")
                if not isinstance(msg, dict):
                    continue
                usage = msg.get("usage")
                msg_id = msg.get("id")
                if not isinstance(usage, dict) or not msg_id:
                    continue
                model = _s(msg.get("model"))
                # "<synthetic>" records are errors Claude Code generates client-side (no
                # API call was made); their usage is all zeros and nothing was billed.
                if model == "<synthetic>":
                    continue
                stu = usage.get("server_tool_use")
                # A non-finite count (NaN, Infinity, 1e400 all parse) makes int() raise
                # here or inside split_cache_write; skip that one record rather than
                # lose every event of the session.
                try:
                    five, hour = costs.split_cache_write(usage)
                    # Only the top-level usage is read. Some records also carry
                    # usage.iterations[], whose entries repeat that same usage; adding
                    # them would double-count the response.
                    event = UsageEvent(
                        event_id=str(msg_id),
                        session_id=session_id,
                        cli_source="claude",
                        ts=_s(rec.get("timestamp")),
                        model=model,
                        request_id=_s(rec.get("requestId")),
                        is_subagent=is_subagent,
                        input_tokens=as_int(usage.get("input_tokens")),
                        output_tokens=as_int(usage.get("output_tokens")),
                        cache_read_tokens=as_int(usage.get("cache_read_input_tokens")),
                        cache_write_5m_tokens=five,
                        cache_write_1h_tokens=hour,
                        # null in the transcript means "standard"; stored as "".
                        speed=_s(usage.get("speed")),
                        service_tier=_s(usage.get("service_tier")),
                        inference_geo=_s(usage.get("inference_geo")),
                        web_search_requests=as_int(stu.get("web_search_requests"))
                        if isinstance(stu, dict) else 0,
                    )
                except (ValueError, OverflowError, TypeError):
                    continue
                events[event.event_id] = event
    except OSError:
        # A read error part-way through keeps what was read before it.
        return


def extract_claude(path: Path, session_id: str) -> list[UsageEvent]:
    """Every billed response of one Claude Code session, its subagents included.

    `path` is the main transcript, <project>/<session-uuid>.jsonl. Subagents (helper
    conversations the session spawned) write their own transcripts underneath it:

        <project>/<session-uuid>/subagents/agent-<id>.jsonl
        <project>/<session-uuid>/subagents/workflows/<wf-id>/agent-<id>.jsonl

    Their responses are billed to the same account, so they belong to this session and
    come back with is_subagent=True. The sibling agent-<id>.meta.json and workflow
    journal.jsonl files hold no usage of their own and are never read.

    The main file is read first, then the subagent files in sorted path order, so the
    result is deterministic; a message id seen in more than one file is still one event,
    and the last one read wins.
    """
    path = Path(path)
    events: dict[str, UsageEvent] = {}
    _claude_file(path, session_id, False, events)
    sub_dir = path.with_suffix("") / "subagents"
    try:
        sub_files = sorted(sub_dir.glob("**/agent-*.jsonl")) if sub_dir.is_dir() else []
    except OSError:
        sub_files = []
    for sub in sub_files:
        _claude_file(sub, session_id, True, events)
    return list(events.values())


# The three running-total fields a Codex token_count carries that are billed.
# reasoning_output_tokens is deliberately absent: it is a part of output_tokens, not
# an addition to it.
_CODEX_FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens")


def _codex_count(val) -> int:
    """One running-total field as an int: 0 when absent, ValueError when present but not
    a finite, non-negative number. Unlike as_int, a garbled count must not read as 0 —
    in a running total a 0 (or a negative) looks like a counter reset, and the next good
    record would then be counted again from zero."""
    if val is None:
        return 0
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"not a token count: {val!r}")
    n = int(val)             # ValueError / OverflowError for NaN and Infinity
    if n < 0:
        raise ValueError(f"negative token count: {val!r}")
    return n


def extract_codex(path: Path, session_id: str) -> list[UsageEvent]:
    """One event per increase of a Codex rollout's running token total.

    Codex never logs one response's usage on its own. Every token_count record restates
    the session's total so far in payload.info.total_token_usage:

      {"timestamp": "...", "type": "event_msg", "payload": {"type": "token_count",
       "info": {"total_token_usage": {"input_tokens": 3000, "cached_input_tokens": 2600,
                                      "output_tokens": 120,
                                      "reasoning_output_tokens": 30, ...}}}}

    So each event is the difference from the previous total. Four traps:
      * the same total is often written twice in a row — a difference with no field
        increased is no event at all;
      * input_tokens INCLUDES cached_input_tokens: the fresh input is the difference
        of input minus the difference of cached (never below 0), and the cached part
        is billed as a cache read, at about a tenth of the rate;
      * output_tokens already INCLUDES reasoning_output_tokens — adding the two bills
        the reasoning twice;
      * a total that goes down (a counter reset) is a fresh baseline: that record's
        difference is taken from zero.

    Each event carries the model of the turn_context in force when it was written —
    turn_context is the record type in current rollouts and payload.type in older ones,
    and a new one is written whenever the user switches model — so a session that
    switched is priced per model. With no turn_context before it, an event's model is
    "" (the roll-up then keeps the header's label; the event is unpriced): never a
    guessed model. The event's time is its record's timestamp, which picks the dated
    price row. Codex writes a token_count after each model response, so an event is one
    request's usage, not an aggregate: its own prompt (input + cache read) picks the
    price tier. Codex bills no cache writes.

    event_id is "<session_id>:<n>", n counting the events emitted so far: a rollout is
    append-only, so the same response keeps the same id on every re-read. Plain and
    zstd rollouts are both read (sources.codex.open_rollout); a record that does not
    parse, carries a count that is not a finite non-negative number, or lacks a field the
    previous total had counted, is skipped (the baseline stays the last good total), and
    a read that fails part-way keeps the events read before it.
    """
    from sources.codex import ROLLOUT_ERRORS, open_rollout   # plain or zstd — never a bare open()
    events: list[UsageEvent] = []
    model = ""
    prev = dict.fromkeys(_CODEX_FIELDS, 0)
    try:
        with open_rollout(Path(path)) as fh:
            for line in fh:
                # Prefilter before the JSON parse: most lines are conversation.
                if "turn_context" not in line and "token_count" not in line:
                    continue
                try:
                    rec = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                p = rec.get("payload") if isinstance(rec, dict) else None
                if not isinstance(p, dict):
                    continue
                if "turn_context" in (rec.get("type"), p.get("type")):
                    model = _s(p.get("model")) or model
                    continue
                if p.get("type") != "token_count":
                    continue
                info = p.get("info")
                total = info.get("total_token_usage") if isinstance(info, dict) else None
                if not isinstance(total, dict):
                    continue          # the first token_count of a session has info: null
                # A field the previous total counted that this one lacks would read as 0,
                # i.e. a reset: the total is unreadable, not a fresh baseline.
                if any(total.get(k) is None and prev[k] for k in _CODEX_FIELDS):
                    continue
                try:
                    cur = {k: _codex_count(total.get(k)) for k in _CODEX_FIELDS}
                except (ValueError, OverflowError):
                    continue          # a garbled count: skip the record, keep the baseline
                reset = any(cur[k] < prev[k] for k in _CODEX_FIELDS)
                base = dict.fromkeys(_CODEX_FIELDS, 0) if reset else prev
                d = {k: cur[k] - base[k] for k in _CODEX_FIELDS}
                prev = cur
                if not any(v > 0 for v in d.values()):
                    continue
                events.append(UsageEvent(
                    event_id=f"{session_id}:{len(events)}",
                    session_id=session_id,
                    cli_source="codex",
                    ts=_s(rec.get("timestamp")),
                    model=model,
                    input_tokens=max(0, d["input_tokens"] - d["cached_input_tokens"]),
                    cache_read_tokens=d["cached_input_tokens"],
                    output_tokens=d["output_tokens"],
                ))
    except ROLLOUT_ERRORS:            # I/O, or a corrupt/truncated zstd frame
        pass
    return events


def _finite(val) -> float | None:
    """A recorded number (a cost, a premium-request count) as a float; None when it is
    absent or not a finite number. 0 stays 0.0: a recorded zero is a real figure."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        f = float(val)       # OverflowError: an integer too large for a float
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


def extract_copilot(path: Path, session_id: str) -> list[UsageEvent]:
    """One aggregate event per model of a Copilot session, from its shutdown record.

    Copilot never logs a response's usage on its own. When a session ends it writes a
    session.shutdown event whose data.modelMetrics holds the WHOLE session's totals per
    model; a resumed session writes another, so the last one carrying modelMetrics wins.
    A real one, trimmed:

      {"type":"session.shutdown","timestamp":"2026-05-12T20:12:23.336Z",
       "data":{"totalPremiumRequests":5,"modelMetrics":{"claude-haiku-4.5":{
         "requests":{"count":24,"cost":5},
         "usage":{"inputTokens":579942,"outputTokens":4366,"cacheReadTokens":546060,
                  "cacheWriteTokens":33786,"reasoningTokens":0}}}}}

    Two traps in those numbers:
      * inputTokens INCLUDES the cache reads and the cache writes: the fresh input is
        inputTokens - cacheReadTokens - cacheWriteTokens (never below 0);
      * reasoningTokens are a part of outputTokens — adding them bills them twice.

    premium_requests is that model's requests.cost (Copilot's premium-request count,
    0 for an included model, possibly fractional), None when the model records none.
    The session's totalPremiumRequests is never split across models: with no per-model
    figure there is no honest way to divide it, so every event is then None.

    Each event is a total covering many requests (is_aggregate=True), so what it cannot
    know it does not guess: costs.price_event() prices a model with prompt-size tiers at
    the first tier and the roll-up marks the session incomplete, and every cache write
    counts as 5-minute. event_id is "<session_id>:<model>", so a re-read replaces the
    same rows. ts is the shutdown record's own timestamp; without one it stays "" and
    usage.record_session() dates the event by the session's last activity.

    A session that never shut down cleanly has no such record and yields no events —
    its row keeps NULL tokens rather than being reported as free. So does a file that
    cannot be read to the end: an earlier shutdown is not the session's total. A model
    whose counts are not finite, non-negative numbers is skipped.
    """
    from sources.base import to_iso_utc
    shutdown = None
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if "modelMetrics" not in line:
                    continue
                try:
                    rec = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                data = rec.get("data") if isinstance(rec, dict) else None
                if isinstance(data, dict) and isinstance(data.get("modelMetrics"), dict):
                    shutdown = rec
    except OSError:
        return []
    if shutdown is None:
        return []
    ts = to_iso_utc(shutdown.get("timestamp")) if isinstance(shutdown.get("timestamp"), str) else ""
    events = []
    for model, info in shutdown["data"]["modelMetrics"].items():
        if not isinstance(info, dict):
            continue
        u = info.get("usage") if isinstance(info.get("usage"), dict) else {}
        req = info.get("requests") if isinstance(info.get("requests"), dict) else {}
        try:
            inp, out, read, write = (as_int(u.get(k)) for k in (
                "inputTokens", "outputTokens", "cacheReadTokens", "cacheWriteTokens"))
        except (ValueError, OverflowError):
            continue
        if min(inp, out, read, write) < 0:
            continue
        events.append(UsageEvent(
            event_id=f"{session_id}:{model}", session_id=session_id, cli_source="copilot",
            ts=ts, model=model, is_aggregate=True,
            input_tokens=max(0, inp - read - write), output_tokens=out,
            cache_read_tokens=read, cache_write_5m_tokens=write,
            premium_requests=_finite(req.get("cost"))))
    return events


def extract_opencode(path: Path, session_id: str) -> list[UsageEvent]:
    """One event per assistant message of an OpenCode mirror file, sub-agents included,
    each carrying the cost OpenCode recorded for it.

    The mirror (sources/opencode.py) is line 1, the session header, then one line per
    message of the root session and of every sub-agent child embedded in it:

      {"type":"message","session":"ses_…","info":{"id":"msg_…","role":"assistant",
       "providerID":"portkey","modelID":"glm-5.1","cost":0.0185,
       "time":{"created":1785542402000,"completed":1785542405000},
       "tokens":{"input":800,"output":200,"reasoning":40,"cache":{"read":0,"write":0}}},
       "parts":[…]}

    Each assistant message is one model response, so its event is not an aggregate and
    its own prompt picks the price tier. The events must add up to line 1's
    stats.models, which the adapter's roll-up (_project_root) builds from the same
    messages. What is shared with it is the model key: the same helper,
    sources.opencode._model_key ("provider/model"; spend with no model is bucketed under
    "unknown/unknown", as there). The token and cost reads are re-implemented here to
    the same rules — input; output plus reasoning; cache read; cache write, counted as
    5-minute; cost — and a test plus the real-file check hold the two to each other.
    A message on a child session (its line's "session" is not the root's id) has
    is_subagent=True. ts is the message's creation time ("" when not recorded:
    record_session then dates it by the session).

    source_usd is the message's recorded cost — what a metered or gateway-routed provider
    (Portkey on the office laptop) actually billed, including models pricing.json will
    never list: a number is kept as is (0.0 included), a missing cost stays None. A
    message carrying neither tokens nor a recorded cost is no event.

    event_id is the message's own id (OpenCode's are globally unique, "msg_…"). A message
    without one is skipped and counted in the result's `skipped` (see Extraction): an id
    made up from its position would change whenever the file is re-projected.

    The result is an Extraction whose `complete` says whether it may replace the stored
    events outright (OpenCode is in AUTHORITATIVE: after an undo the reverted messages
    are gone from the mirror, and their stored events must go too). It is True only when
    every one of these holds:
      * the file was read to the end — an OSError at open or part-way through returns
        the events read so far, not complete;
      * no line that may hold an assistant message failed to parse, and no message's
        token counts were unreadable;
      * no message was skipped for a missing id;
      * the events reconcile with line 1: their recorded costs, summed per model and
        rounded as the roll-up rounds them, equal stats.cost_usd to 6 decimal places,
        and their input, output (+ reasoning), cache-read and cache-write sums equal the
        totals of stats.models. A header without those stats cannot vouch for anything.
    A file cut short after line 1 (a crash mid-write) or hand-damaged therefore never
    deletes stored usage: record_session stores what was read without deleting, marks
    the session incomplete and prints one stderr line with `problem`. Nothing is printed
    here.
    """
    # TODO: move a shared message_spend(info) helper into sources/opencode.py, used by
    # both _project_root and this extractor, once that file is free to edit, so the token
    # and cost rules live in one place.
    from sources.base import to_iso_utc
    from sources.opencode import _model_key
    events: dict[str, UsageEvent] = {}
    root = session_id
    no_id = bad = 0
    stats = None
    # Recorded cost per model, summed in file order — the order the roll-up adds them.
    spend: dict[str, float] = {}
    problems: list[str] = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for n, line in enumerate(fh):
                # Line 1 names the root; after it, prefilter before the JSON parse —
                # tool output inlined in the mirror makes most lines large and irrelevant.
                if n and '"assistant"' not in line:
                    continue
                try:
                    rec = json.loads(line)
                except (ValueError, RecursionError):
                    bad += 1
                    continue
                if not isinstance(rec, dict):
                    bad += 1
                    continue
                if rec.get("type") == "session":
                    head = rec.get("info") if isinstance(rec.get("info"), dict) else {}
                    root = _s(head.get("id")) or root
                    stats = rec.get("stats") if n == 0 else stats
                    continue
                info = rec.get("info")
                if (rec.get("type") != "message" or not isinstance(info, dict)
                        or info.get("role") != "assistant"):
                    continue
                tk = info.get("tokens") if isinstance(info.get("tokens"), dict) else {}
                cache = tk.get("cache") if isinstance(tk.get("cache"), dict) else {}
                try:
                    inp, out, read, write = (as_int(tk.get("input")),
                                             as_int(tk.get("output")) + as_int(tk.get("reasoning")),
                                             as_int(cache.get("read")), as_int(cache.get("write")))
                except (ValueError, OverflowError):
                    bad += 1
                    continue
                source_usd = _finite(info.get("cost"))
                if source_usd is None and not any((inp, out, read, write)):
                    continue
                msg_id = _s(info.get("id"))
                if not msg_id:
                    no_id += 1
                    continue
                when = info.get("time") if isinstance(info.get("time"), dict) else {}
                model = _model_key(info) or "unknown/unknown"
                spend[model] = spend.get(model, 0.0) + (source_usd or 0.0)
                events[msg_id] = UsageEvent(
                    event_id=msg_id, session_id=session_id, cli_source="opencode",
                    ts=to_iso_utc(when.get("created")),
                    model=model,
                    is_subagent=rec.get("session") != root,
                    input_tokens=inp, output_tokens=out,
                    cache_read_tokens=read, cache_write_5m_tokens=write,
                    source_usd=source_usd)
    except OSError as e:
        problems.append(f"read failed: {e.__class__.__name__}")
    out = Extraction(events.values())
    out.skipped = no_id
    if bad:
        problems.append(f"{bad} unreadable message line(s)")
    if no_id:
        problems.append(f"{no_id} message(s) with no id")
    if not problems:
        mismatch = _opencode_reconcile(out, spend, stats)
        if mismatch:
            problems.append(mismatch)
    out.complete = not problems
    out.problem = "; ".join(problems)
    return out


def _opencode_reconcile(events: list[UsageEvent], spend: dict, stats) -> str:
    """"" when `events` add up to the mirror header's `stats`, else what does not.

    The header's cost_usd is the roll-up's: each model's costs summed in file order,
    rounded to 6 places, then the models summed and rounded again — so the events'
    costs are summed the same way rather than in one pass, which could differ in the
    last place. Tokens are compared as totals over all models."""
    models = stats.get("models") if isinstance(stats, dict) else None
    cost = stats.get("cost_usd") if isinstance(stats, dict) else None
    if (not isinstance(models, dict) or _finite(cost) is None
            or not all(isinstance(m, dict) for m in models.values())):
        return "no header stats to check against"
    ours = round(sum(round(v, 6) for v in spend.values()), 6)
    if abs(ours - cost) >= 5e-7:
        return f"recorded costs sum to {ours} but the header says {cost}"
    try:
        theirs = tuple(sum(as_int(m.get(k)) for m in models.values()) for k in (
            "input", "output", "reasoning", "cache_read", "cache_write"))
    except (ValueError, OverflowError):
        return "header token totals unreadable"
    theirs = (theirs[0], theirs[1] + theirs[2], theirs[3], theirs[4])
    mine = tuple(sum(getattr(e, f) for e in events) for f in (
        "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_5m_tokens"))
    if mine != theirs:
        return f"token totals {mine} differ from the header's {theirs}"
    return ""


EXTRACTORS: dict[str, Callable[[Path, str], list[UsageEvent]]] = {
    "claude": extract_claude,
    "codex": extract_codex,
    "copilot": extract_copilot,
    "opencode": extract_opencode,
}

# Sources whose extraction can be the session's whole usage: when the extractor has
# verified that it is (Extraction.complete), their events are stored with
# replace_session_events(authoritative=True), so an event no longer in the transcript is
# deleted; an unverified extraction is only upserted and leaves the session incomplete.
# OpenCode belongs here: its mirror is one file, read whole, and
# OpenCode's undo deletes the reverted messages from its database (the mirror is then
# re-projected without them), so keeping their stored events would bill spend OpenCode no
# longer records. Claude and Codex do not: a Claude session spans several files (its
# subagent transcripts can vanish or fail to open while the main one survives) and a
# Codex rollout only grows, so a partial read must never erase usage stored from a
# fuller one. Copilot's aggregates are replaced on every read anyway.
AUTHORITATIVE = {"opencode"}
