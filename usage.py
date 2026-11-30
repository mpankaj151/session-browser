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
"""
from __future__ import annotations

from dataclasses import dataclass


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
