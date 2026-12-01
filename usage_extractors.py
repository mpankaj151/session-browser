"""Per-CLI extractors: read one session's transcript(s) into a list of UsageEvents.

Each extractor takes (transcript path, session id) and returns one `usage.UsageEvent`
per billed API response — never per transcript line. Pricing is not done here: the
events leave with list_usd, price_version and source_usd unset, and costs.price_event()
fills them in later. EXTRACTORS maps a source name (the adapter's `name`) to its
extractor so callers can dispatch without knowing the CLIs.

Every extractor is read-only and tolerant: a file that cannot be opened contributes
nothing, and a line that is not valid JSON (typically a half-written last line of a
session still in progress) is skipped.

Claude is read per response, and so is Codex (from the differences between its running
totals). Copilot and OpenCode are, for now, read as whole-session totals turned into one
aggregate event per model — see the "Temporary" note below for what that can and cannot
tell the pricing.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Callable

import costs
from costs import as_int
from usage import UsageEvent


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


# --- Temporary: Copilot and OpenCode as whole-session aggregates ---------------------
# These two readers predate usage events: each returns one session's token totals per
# model, not one record per API response. Until they are rewritten per response, every
# per-model total becomes ONE aggregate event (is_aggregate=True), so all four CLIs are
# stored and rolled up the same way. What an aggregate cannot know, it does not guess:
#   * its time — left empty; usage.record_session() dates it by the session's last
#     activity, which is the price row the old per-session pricing used too;
#   * which prompt-size tier each request fell in — costs.price_event() takes the first
#     tier and the roll-up marks the session incomplete (a lower bound, not a figure);
#   * the cache lifetime — every cache write counts as 5-minute, the default.
# The token arithmetic inside the readers is unchanged from compute-costs.py.

def _usage_copilot(path: Path) -> tuple[dict, dict]:
    """Copilot persists complete per-model usage in the session.shutdown event's
    data.modelMetrics.<model>.usage. reasoningTokens are billed as output.

    So unlike Claude there is nothing to accumulate: one event holds the session's final
    totals per model. Shape:

      {"type":"session.shutdown","data":{"modelMetrics":{
         "gpt-5.4":{"usage":{"inputTokens":1000,"outputTokens":100,
                             "cacheReadTokens":500,"cacheWriteTokens":0,
                             "reasoningTokens":40}}}}}

    "Reasoning tokens" are the ones the model spent thinking before replying. They are
    not shown to the user but they are generated, and vendors bill them at the output
    rate — so they are folded into `output` rather than tracked separately.

    A session that never shut down cleanly has no such event; that yields empty tallies
    and no events, rather than a session reported as free.
    """
    totals = defaultdict(int)
    per_model = defaultdict(lambda: defaultdict(int))
    mm = None
    try:
        for line in open(path, "r", encoding="utf-8", errors="replace"):
            if "modelMetrics" not in line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            data = rec.get("data", {})
            if isinstance(data, dict) and isinstance(data.get("modelMetrics"), dict):
                # Keep the LAST one: a session that was resumed writes more than one
                # shutdown event, and the final one carries the complete totals.
                mm = data["modelMetrics"]  # keep the last one seen
    except OSError:
        return totals, per_model
    if not mm:
        return totals, per_model
    for model, info in mm.items():
        u = info.get("usage", {}) if isinstance(info, dict) else {}
        mapped = {
            "input": int(u.get("inputTokens", 0) or 0),
            "output": int(u.get("outputTokens", 0) or 0) + int(u.get("reasoningTokens", 0) or 0),
            "cache_read": int(u.get("cacheReadTokens", 0) or 0),
            "cache_write": int(u.get("cacheWriteTokens", 0) or 0),
        }
        for k, v in mapped.items():
            totals[k] += v
            per_model[model][k] += v
    return totals, per_model


def _usage_opencode(path: Path) -> tuple[dict, dict, dict]:
    """OpenCode stores per-message USD and tokens for EVERY provider (priced from
    its models.dev catalogue, or recorded from a gateway such as Portkey), and the
    adapter rolls them up per provider/model on line 1 of the mirror file. That cost
    is what was billed — GLM, Qwen, Kimi, MiniMax are not in pricing.json and never
    will be — so the third element maps each model to its recorded cost: a float
    (0.0 is a real, free figure) or None when the header records none.
    Reasoning tokens fold into output (the copilot precedent).

    Everything is read from line 1 of the mirror file — the header the adapter writes,
    whose `stats.models` maps each model to its rolled-up tokens and cost:

      {"type":"session","info":{…},"stats":{"models":{
         "anthropic/claude-sonnet-5":{"input":120,"output":900,"reasoning":40,
                                      "cache_read":5000,"cache_write":300,"cost":0.0185}}}}

    An unreadable or header-less mirror returns empty tallies, so no event is written.
    """
    totals = defaultdict(int)
    per_model = defaultdict(lambda: defaultdict(int))
    recorded: dict[str, float | None] = {}
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            head = json.loads(fh.readline())
    except (OSError, json.JSONDecodeError):
        return totals, per_model, recorded
    models = (head.get("stats") or {}).get("models") if isinstance(head, dict) else None
    for model, tk in (models or {}).items():
        mapped = {
            "input": int(tk.get("input") or 0),
            "output": int(tk.get("output") or 0) + int(tk.get("reasoning") or 0),
            "cache_read": int(tk.get("cache_read") or 0),
            "cache_write": int(tk.get("cache_write") or 0),
        }
        for k, v in mapped.items():
            totals[k] += v
            per_model[model][k] += v
        c = tk.get("cost")
        recorded[model] = float(c) if isinstance(c, (int, float)) and not isinstance(c, bool) else None
    return totals, per_model, recorded


def _aggregate_events(session_id: str, source: str, per_model: dict,
                      recorded: dict | None = None) -> list[UsageEvent]:
    """One aggregate UsageEvent per model of a whole-session tally (see the note above).

    event_id is "<session_id>:<model>", stable across runs, so a re-read replaces the
    same rows. `recorded` maps a model to the cost the source itself recorded (OpenCode);
    it becomes that event's source_usd — None stays None, 0.0 stays 0.0.
    """
    recorded = recorded or {}
    return [UsageEvent(event_id=f"{session_id}:{model}", session_id=session_id,
                       cli_source=source, model=model, is_aggregate=True,
                       input_tokens=toks.get("input", 0), output_tokens=toks.get("output", 0),
                       cache_read_tokens=toks.get("cache_read", 0),
                       cache_write_5m_tokens=toks.get("cache_write", 0),
                       source_usd=recorded.get(model))
            for model, toks in per_model.items()]


def extract_copilot(path: Path, session_id: str) -> list[UsageEvent]:
    """A Copilot session's per-model shutdown totals as aggregate events (temporary)."""
    return _aggregate_events(session_id, "copilot", _usage_copilot(path)[1])


def extract_opencode(path: Path, session_id: str) -> list[UsageEvent]:
    """An OpenCode mirror's per-model totals as aggregate events, each carrying the cost
    OpenCode recorded for that model as source_usd (temporary)."""
    _, per_model, recorded = _usage_opencode(path)
    return _aggregate_events(session_id, "opencode", per_model, recorded)


EXTRACTORS: dict[str, Callable[[Path, str], list[UsageEvent]]] = {
    "claude": extract_claude,
    "codex": extract_codex,
    "copilot": extract_copilot,
    "opencode": extract_opencode,
}
