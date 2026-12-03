"""Usage report: the session-browser's usage figures built on the usage_events ledger.

usage.py stores one row per billed API response (a usage event) and rolls each session
up; this module answers the questions asked of all of them at once — how much work was
done per day, per model, per project and per CLI, what it is worth at list price, what
was actually billed under each CLI's billing (sbconfig.billing_for), which flat
subscriptions were in use this month, and how complete the pricing is. Its one public
function, build(), returns the `v2` object of the UI's /api/stats/timeseries route; the
MCP server and the report scripts can call it the same way.

Read-only: it reads the registry through the connection it is handed and writes nothing.
"""
from __future__ import annotations

from datetime import date, datetime, timezone

import costs
import indexer
import sbconfig
from usage import HAS_TOKENS


# One row per (event day, event model, session) — the single pass over usage_events every
# `v2` figure is folded from (see build). Grouped first and only then joined to
# `sessions`, so the join probes a few hundred groups rather than every event. day is substr(ts, 1, 10): '' or NULL for an undated event. work_tokens is the
# work a model did — fresh input, output, and cache writes of both lifetimes; cache reads
# are a separate number, because they dwarf the rest and cost a tenth as much. `unpriced`
# counts events with tokens and no list price; `zero_source` events with tokens whose
# recorded cost is exactly 0. SUM() of nothing but NULLs is NULL: "no figure", never 0.
_V2_GROUPS = (
    "SELECT g.*, s.cli_source AS source, "
    "COALESCE(NULLIF(s.folder_name, ''), '—') AS project FROM ("
    "  SELECT session_id, substr(ts, 1, 10) AS day, "
    "  COALESCE(NULLIF(model, ''), 'unknown') AS model, "
    "  SUM(input_tokens + output_tokens + cache_write_5m_tokens + cache_write_1h_tokens) "
    "    AS work_tokens, "
    "  SUM(cache_read_tokens) AS cache_read_tokens, SUM(list_usd) AS list_usd, "
    "  SUM(source_usd) AS source_usd, SUM(premium_requests) AS premium_requests, "
    f"  SUM(list_usd IS NULL AND {HAS_TOKENS}) AS unpriced, "
    f"  SUM(source_usd = 0 AND {HAS_TOKENS}) AS zero_source "
    "  FROM usage_events GROUP BY day, model, session_id) g "
    f"JOIN sessions s ON s.session_id = g.session_id WHERE {indexer.VISIBLE}")


def _money(usd):
    """A USD sum rounded as each event is (usage._round): float noise from adding many
    events never shows as a stray last digit. None stays None."""
    return None if usd is None else round(usd, 6)


def _billed_part(billing: dict | None, list_usd, source_usd):
    """What one source's events add to a billed figure (the table in build()):
    list_usd under api/computed, source_usd under api/source, 0.0 under free, and None —
    nothing, not zero — under a subscription or a billing that could not be read."""
    if billing is None:
        return None
    if billing["mode"] == "free":
        return 0.0
    if billing["mode"] == "api":
        return list_usd if billing["cost_provider"] == "computed" else source_usd
    return None


def _fold(rows, key, billing: dict) -> dict:
    """Merge _V2_GROUPS rows into one total per key(row): sessions = the distinct
    sessions among them; token counts added; list_usd summed over the rows that have one
    (None when none does); billed_usd the sum of each row's _billed_part under its
    source's billing (None when nothing contributes); premium_requests likewise."""
    out: dict = {}
    for r in rows:
        acc = out.setdefault(key(r), {
            "sessions": set(), "work_tokens": 0, "cache_read_tokens": 0, "list_usd": None,
            "billed_usd": None, "premium_requests": None, "unpriced": 0})
        acc["sessions"].add(r["session_id"])
        acc["work_tokens"] += r["work_tokens"] or 0
        acc["cache_read_tokens"] += r["cache_read_tokens"] or 0
        acc["unpriced"] += r["unpriced"] or 0
        for col, val in (("list_usd", r["list_usd"]), ("premium_requests", r["premium_requests"]),
                         ("billed_usd", _billed_part(billing.get(r["source"]), r["list_usd"],
                                                     r["source_usd"]))):
            if val is not None:
                acc[col] = (acc[col] or 0) + val
    for acc in out.values():
        acc["sessions"] = len(acc["sessions"])
        acc["list_usd"], acc["billed_usd"] = _money(acc["list_usd"]), _money(acc["billed_usd"])
    return out


def _by_cost(item):
    """Sort key: highest list_usd first (unpriced rows after every priced one), then most
    work tokens, then the name."""
    name, acc = item
    return (acc["list_usd"] is None, -(acc["list_usd"] or 0), -acc["work_tokens"], str(name))


_ROW_KEYS = ("sessions", "work_tokens", "cache_read_tokens", "list_usd", "billed_usd")


def _counted(pairs: dict) -> list:
    """{model: events} as [{"model", "events"}], most events first, then by name."""
    return [{"model": k, "events": n} for k, n in sorted(pairs.items(), key=lambda x: (-x[1], x[0]))]


def build(conn, *, now=None) -> dict:
    """The usage figures built on usage_events — the `v2` object of
    /api/stats/timeseries. `now` is an aware UTC datetime (it picks this calendar month);
    None means the current time.

    Every figure below counts only events of visible sessions (indexer.VISIBLE: live, plus
    real sessions whose transcript aged out — that spend happened). Sessions with no
    stored events (a pre-v3 'legacy' figure, a session never priced) are in no event
    figure; `coverage` counts them.

    Dates are UTC: an event's day is substr(ts, 1, 10). An event with an empty ts has no
    day, so it is left out of the two date-bound figures, per_day and `month`, and is
    counted in by_model, by_project, by_source and coverage.

    Money. For each source the billing is sbconfig.billing_for(source), read per request:
      list_usd    the sum of the events' list prices (usage_events.list_usd); None when
                  no event in that group has one — never 0 for "could not be priced"
      billed_usd  money actually metered, per source by its billing:
                    api / computed  the events' list_usd
                    api / source    the events' source_usd (the cost the CLI recorded)
                    free            0
                    subscription    nothing: a source on a subscription adds nothing,
                                    and its by_source billed_usd is None
                  summed over the sources in the group.
      Null versus 0, for every list_usd and billed_usd here, `month`'s included: a
      figure is None when nothing in its bucket contributes one, and a number (0.0
      included) when at least one event does. For list_usd an event contributes when it
      has a list price. For billed_usd it contributes when its source is metered-capable
      (mode api or free) AND its amount is known: always under free (0), its list price
      under api/computed, its recorded cost under api/source. An api event whose amount
      is unknown never turns the bucket into a $0 — so a bucket of only subscription,
      unknown-billing or unpriced/unrecorded events is None, and a month with no events
      at all is None for both.
      A source whose billing cannot be read (a bad [billing] table) is treated as
      unknown — its events count in list_usd only — and is listed in `billing_errors`
      as {"source", "error"}; the route never fails on it.
    month — the current UTC calendar month, from the 1st 00:00 to the next 1st:
      list_usd / billed_usd as above over the month's events.
      subscriptions — the distinct flat subscriptions in use this month, as
      [{"plan", "monthly_usd", "sources"}], by plan name. A source counts when its mode is
      "subscription" and it has at least one event this month. A subscription IS its
      resolved (plan, monthly_usd) pair, the plan compared by sbconfig.plan_key (case and
      surrounding spaces ignored; shown as the alphabetically first of its sources wrote
      it): sources that resolve to the same pair are one
      subscription, whether or not they have a [billing.<source>] table of their own —
      one Claude plan with Codex and Copilot unconfigured, or with a table restating it,
      is one $100 subscription, not two or three. (sbconfig never lends a fee: a table
      naming another plan without its own monthly_usd resolves to monthly_usd None.)
      subscription_usd — the sum of the KNOWN fees of those subscriptions, rounded like
      every money figure here; 0 when none was used or none has a known fee.
      subscription_usd_complete — false when any subscription in use has no known fee
      (monthly_usd None: "fee not set"), or when a source with events this month has a
      billing that cannot be read (it may be a subscription no one can see); true
      otherwise.

    Groupings (lists of dicts; each row's `sessions` = distinct sessions with an event
    in that group): per_day by event day, ascending; by_model by the event's model
    ("unknown" when none was recorded), with `priced` false when any of its events with
    tokens has no list price; by_project by the session's folder ("—" when none);
    by_source by CLI, with its `billing` (sbconfig.billing_shown: mode None plus "error"
    for a bad table) and premium_requests (Copilot's count; None for the others). The
    last three are ordered by list_usd, highest first, unpriced rows last.

    coverage: sessions (visible), priced (visible sessions rolled up from events: a basis
    other than 'legacy'), incomplete (cost_complete = 0: the list value is partial —
    legacy rows included), legacy (basis 'legacy'), billed_incomplete (billed_complete =
    0), unpriced_models (models with events that have tokens and no list price),
    zero_source_cost (models on a source whose cost_provider is "source" with events
    that have tokens and a recorded cost of exactly 0 — a local model, or a gateway
    model OpenCode has no price for; never to be read as free), both most events
    first; price_version (pricing.json's) and pricing_age_days (days from that
    version's date to `now`, never below 0; None when it is not a date).

    Cost: one aggregate pass over usage_events (_V2_GROUPS — a few hundred rows come
    back, never the events) and one over the visible sessions. Read-only.
    """
    if now is None:
        now = datetime.now(timezone.utc)
    sources = [r[0] for r in conn.execute(
        f"SELECT DISTINCT cli_source FROM sessions WHERE {indexer.VISIBLE} ORDER BY 1")]
    billing: dict = {}
    shown: dict = {}
    errors = []
    for src in sources:
        try:
            billing[src] = shown[src] = sbconfig.billing_for(src)
        except ValueError as e:
            billing[src], shown[src] = None, sbconfig.billing_shown(src)
            errors.append({"source": src, "error": str(e)})

    rows = conn.execute(_V2_GROUPS).fetchall()
    days = _fold([r for r in rows if r["day"]], lambda r: r["day"], billing)
    per_day = [{"day": k, **{c: acc[c] for c in _ROW_KEYS}} for k, acc in sorted(days.items())]
    models = _fold(rows, lambda r: r["model"], billing)
    by_model = [{"model": k, **{c: acc[c] for c in _ROW_KEYS if c != "billed_usd"},
                 "priced": acc["unpriced"] == 0}
                for k, acc in sorted(models.items(), key=_by_cost)]
    projects = _fold(rows, lambda r: r["project"], billing)
    by_project = [{"project": k, **{c: acc[c] for c in _ROW_KEYS}}
                  for k, acc in sorted(projects.items(), key=_by_cost)]
    per_source = _fold(rows, lambda r: r["source"], billing)
    by_source = [{"source": k, "billing": shown[k], **{c: acc[c] for c in _ROW_KEYS},
                  "premium_requests": acc["premium_requests"]}
                 for k, acc in sorted(per_source.items(), key=_by_cost)]

    # This UTC calendar month, as day bounds: [first of this month, first of the next).
    start = f"{now.year:04d}-{now.month:02d}-01"
    end = f"{now.year + now.month // 12:04d}-{now.month % 12 + 1:02d}-01"
    in_month = [r for r in rows if r["day"] and start <= r["day"] < end]
    m = _fold(in_month, lambda r: "month", billing).get("month") or {}
    subs: dict = {}         # (plan_key(plan), monthly_usd) -> {source: plan as written}
    unreadable = False      # a source active this month whose billing cannot be read
    for r in in_month:
        b = billing.get(r["source"])
        if b is None:
            unreadable = True
        elif b["mode"] == "subscription":
            key = (sbconfig.plan_key(b["plan"]), b["monthly_usd"])
            subs.setdefault(key, {})[r["source"]] = b["plan"]
    # Shown with the plan as the alphabetically first of its sources wrote it.
    subscriptions = sorted(
        ({"plan": names[min(names)], "monthly_usd": fee, "sources": sorted(names)}
         for (_, fee), names in subs.items()),
        key=lambda x: (str(sbconfig.plan_key(x["plan"])), x["monthly_usd"] is None,
                       x["monthly_usd"] or 0))
    month = {"list_usd": m.get("list_usd"), "billed_usd": m.get("billed_usd"),
             "subscription_usd": _money(sum(s["monthly_usd"] for s in subscriptions
                                            if s["monthly_usd"] is not None)),
             "subscription_usd_complete": not unreadable and all(
                 s["monthly_usd"] is not None for s in subscriptions),
             "subscriptions": subscriptions}

    cov = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(cost_basis IS NOT NULL AND cost_basis != 'legacy'), 0), "
        "COALESCE(SUM(cost_complete = 0), 0), COALESCE(SUM(cost_basis = 'legacy'), 0), "
        f"COALESCE(SUM(billed_complete = 0), 0) FROM sessions WHERE {indexer.VISIBLE}"
    ).fetchone()
    unpriced: dict = {}
    zero: dict = {}
    for r in rows:
        if r["unpriced"]:
            unpriced[r["model"]] = unpriced.get(r["model"], 0) + r["unpriced"]
        b = billing.get(r["source"])
        if r["zero_source"] and b is not None and b["cost_provider"] == "source":
            zero[r["model"]] = zero.get(r["model"], 0) + r["zero_source"]
    version = costs.load_pricing().get("version", "")
    try:
        age = max(0, (now.date() - date.fromisoformat(str(version)[:10])).days)
    except ValueError:
        age = None
    coverage = {
        "sessions": cov[0], "priced": cov[1], "incomplete": cov[2], "legacy": cov[3],
        "billed_incomplete": cov[4], "unpriced_models": _counted(unpriced),
        "zero_source_cost": _counted(zero), "price_version": version,
        "pricing_age_days": age,
    }
    return {"per_day": per_day, "by_model": by_model, "by_project": by_project,
            "by_source": by_source, "month": month, "coverage": coverage,
            "billing_errors": errors}
