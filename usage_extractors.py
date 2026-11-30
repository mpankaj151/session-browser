"""Per-CLI extractors: read one session's transcript(s) into a list of UsageEvents.

Each extractor takes (transcript path, session id) and returns one `usage.UsageEvent`
per billed API response — never per transcript line. Pricing is not done here: the
events leave with list_usd, price_version and source_usd unset, and costs.price_event()
fills them in later. EXTRACTORS maps a source name (the adapter's `name`) to its
extractor so callers can dispatch without knowing the CLIs.

Every extractor is read-only and tolerant: a file that cannot be opened contributes
nothing, and a line that is not valid JSON (typically a half-written last line of a
session still in progress) is skipped.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import costs
from usage import UsageEvent


def _n(val) -> int:
    """A token/request count as an int; 0 for None, a missing field or a non-number.

    A non-finite float (json.loads accepts NaN, Infinity and 1e400) makes int() raise;
    the caller skips such a record.
    """
    return int(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else 0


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
                        input_tokens=_n(usage.get("input_tokens")),
                        output_tokens=_n(usage.get("output_tokens")),
                        cache_read_tokens=_n(usage.get("cache_read_input_tokens")),
                        cache_write_5m_tokens=five,
                        cache_write_1h_tokens=hour,
                        # null in the transcript means "standard"; stored as "".
                        speed=_s(usage.get("speed")),
                        service_tier=_s(usage.get("service_tier")),
                        inference_geo=_s(usage.get("inference_geo")),
                        web_search_requests=_n(stu.get("web_search_requests"))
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


EXTRACTORS: dict[str, Callable[[Path, str], list[UsageEvent]]] = {
    "claude": extract_claude,
}
