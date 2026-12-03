"""Usage report: the session-browser's usage figures built on the usage_events ledger.

usage.py stores one row per billed API response (a usage event) and rolls each session
up; this module answers the questions asked of all of them at once — how much work was
done per day, per model, per project and per CLI, what it is worth at list price, what
was actually billed under each CLI's billing (sbconfig.billing_for), which flat
subscriptions were in use this month, and how complete the pricing is. Its one public
function build() returns the body of the UI's /api/stats/timeseries route; window()
returns the same money and subscription figures over any span of time — UTC days, or the
UTC instants a local-date window starts and ends at — for the report scripts
(scripts/stats-report.py, scripts/report-data.py), so a month reads the same everywhere. cost_label() is the one-line cost text of a session (the Python twin of
the SPA's fmtCost, used by Copy Context).

Read-only: it reads the registry through the connection it is handed and writes nothing.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import ROUND_HALF_UP, Decimal

import costs
import indexer
import sbconfig
from usage import HAS_TOKENS


# One row per (event day, event model, session) — the single pass over usage_events every
# figure here is folded from (see build). Grouped first and only then joined to
# `sessions`, so the join probes a few hundred groups rather than every event. day is
# substr(ts, 1, 10): '' or NULL for an undated event. {where} narrows the events (window()
# bounds them by timestamp; build() takes them all); {group} is the time bucket — the UTC
# day, or the minute when window() must place events in a local month (no zone's offset
# is finer than a minute) — and `stamp` an event timestamp of the bucket. work_tokens is the
# work a model did — fresh input, output, and cache writes of both lifetimes; cache reads
# are a separate number, because they dwarf the rest and cost a tenth as much. `unpriced`
# counts events with tokens and no list price, `unrecorded` those with no recorded cost;
# `zero_source` events with tokens whose recorded cost is exactly 0; `aggregate` the
# whole-session totals (Copilot). SUM() of nothing but NULLs is NULL: "no figure", never 0.
_V2_GROUPS = (
    "SELECT g.*, s.cli_source AS source, "
    "COALESCE(NULLIF(s.folder_name, ''), '—') AS project, "
    "s.cost_complete AS cost_complete, s.billed_complete AS billed_complete, "
    "s.cost_basis AS cost_basis, s.missing_events AS missing_events FROM ("
    "  SELECT session_id, substr(ts, 1, 10) AS day, MIN(ts) AS stamp, "
    "  COALESCE(NULLIF(model, ''), 'unknown') AS model, "
    "  SUM(input_tokens + output_tokens + cache_write_5m_tokens + cache_write_1h_tokens) "
    "    AS work_tokens, "
    "  SUM(cache_read_tokens) AS cache_read_tokens, SUM(list_usd) AS list_usd, "
    "  SUM(source_usd) AS source_usd, SUM(premium_requests) AS premium_requests, "
    f"  SUM(list_usd IS NULL AND {HAS_TOKENS}) AS unpriced, "
    f"  SUM(source_usd IS NULL AND {HAS_TOKENS}) AS unrecorded, "
    f"  SUM(source_usd = 0 AND {HAS_TOKENS}) AS zero_source, SUM(is_aggregate) AS aggregate "
    "  FROM usage_events {where} GROUP BY {group}, model, session_id) g "
    f"JOIN sessions s ON s.session_id = g.session_id WHERE {indexer.VISIBLE}")


# Visible sessions that show usage but have no stored usage events: after the v3/v4
# migration every session carries its old figure (labelled 'legacy', or 'source' for
# OpenCode) and has no events until the nightly pass re-costs it, and a session can be
# indexed before anything prices it. Evidence of usage is a token total or a non-zero
# cost figure (the migration gives every legacy row its old, non-NULL figure) — a $0 with
# no tokens (an OpenCode session that never reached a model, a legacy row whose
# transcript yields no events) has nothing to add, so it is not evidence. No event figure
# includes them: they are "not counted yet", and each is placed in a period by its
# last_activity (the rule the old figures used).
_UNCOUNTED = (
    "SELECT session_id, cli_source AS source, COALESCE(last_activity, '') AS last_activity, "
    "cost_basis FROM sessions s "
    f"WHERE {indexer.VISIBLE} AND (COALESCE(input_tokens, 0) + COALESCE(output_tokens, 0) "
    "+ COALESCE(cache_read_tokens, 0) + COALESCE(cache_write_tokens, 0) > 0 "
    "OR COALESCE(cost_usd, 0) <> 0 OR COALESCE(cost_billed_usd, 0) <> 0) "
    "AND NOT EXISTS (SELECT 1 FROM usage_events e WHERE e.session_id = s.session_id)")


def _uncounted_in(rows, start: str | None, end: str | None) -> list:
    """The _UNCOUNTED rows whose last_activity is in [start, end) — bounds as window()'s;
    None leaves that side open. A row with no last_activity is in no bounded period."""
    if start is None and end is None:
        return list(rows)
    return [r for r in rows if r["last_activity"]
            and (start is None or r["last_activity"] >= start)
            and (end is None or r["last_activity"] < end)]


# The bases that have a billed figure, and so can have a partial one. A legacy row's
# billed_complete is 0 by migration, and a subscription's is NULL: neither is a partial bill.
_BILLED_BASES = ("source", "list-price")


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


def _unbilled(billing: dict | None, r) -> int:
    """How many of a row's events are metered (their source billed per use, mode "api")
    with no known amount: unpriced under cost_provider "computed", unrecorded under
    "source". 0 for a subscription, free or unreadable billing — nothing metered there."""
    if billing is None or billing["mode"] != "api":
        return 0
    return (r["unpriced"] if billing["cost_provider"] == "computed" else r["unrecorded"]) or 0


def _fold(rows, key, billing: dict) -> dict:
    """Merge _V2_GROUPS rows into one total per key(row): sessions = the distinct
    sessions among them; token counts added; list_usd summed over the rows that have one
    (None when none does); billed_usd the sum of each row's _billed_part under its
    source's billing (None when nothing contributes); premium_requests likewise. And
    what a screen needs to say how far each figure can be trusted:
      unpriced_events          events with tokens and no list price (list_usd leaves
                               them out)
      unbilled_events          metered events with no known amount (billed_usd leaves
                               them out)
      partial_sessions         sessions whose list figure in this row is a lower bound:
                               an unpriced event, an aggregate event on a prompt-tiered
                               model, or events missing (_flags — the periods' rule)
      billed_partial_sessions  the same for the billed figure (per-use billing only)
      unbilled_reason          why metered usage has no amount: "unpriced" (a
                               cost_provider "computed" source — the model has no list
                               price), "not recorded" ("source" — the CLI recorded
                               none), "incomplete" (both), None (no such event)"""
    flags = _flags(rows, billing)
    out: dict = {}
    for r in rows:
        acc = out.setdefault(key(r), {
            "sessions": set(), "work_tokens": 0, "cache_read_tokens": 0, "list_usd": None,
            "billed_usd": None, "premium_requests": None, "unpriced": 0, "unbilled": 0,
            "lp": set(), "bp": set(), "why": set()})
        acc["sessions"].add(r["session_id"])
        acc["work_tokens"] += r["work_tokens"] or 0
        acc["cache_read_tokens"] += r["cache_read_tokens"] or 0
        acc["unpriced"] += r["unpriced"] or 0
        b = billing.get(r["source"])
        n = _unbilled(b, r)
        acc["unbilled"] += n
        if n:
            acc["why"].add("unpriced" if b["cost_provider"] == "computed" else "not recorded")
        lp, bp = flags[id(r)]
        if lp:
            acc["lp"].add(r["session_id"])
        if bp:
            acc["bp"].add(r["session_id"])
        for col, val in (("list_usd", r["list_usd"]), ("premium_requests", r["premium_requests"]),
                         ("billed_usd", _billed_part(billing.get(r["source"]), r["list_usd"],
                                                     r["source_usd"]))):
            if val is not None:
                acc[col] = (acc[col] or 0) + val
    for acc in out.values():
        acc["sessions"] = len(acc["sessions"])
        acc["list_usd"], acc["billed_usd"] = _money(acc["list_usd"]), _money(acc["billed_usd"])
        acc["unpriced_events"], acc["unbilled_events"] = acc["unpriced"], acc["unbilled"]
        acc["partial_sessions"], acc["billed_partial_sessions"] = len(acc["lp"]), len(acc["bp"])
        why = acc["why"]
        acc["unbilled_reason"] = (None if not why else "incomplete" if len(why) > 1
                                  else next(iter(why)))
    return out


def _by_cost(item):
    """Sort key: highest list_usd first (unpriced rows after every priced one), then most
    work tokens, then the name."""
    name, acc = item
    return (acc["list_usd"] is None, -(acc["list_usd"] or 0), -acc["work_tokens"], str(name))


_ROW_KEYS = ("sessions", "work_tokens", "cache_read_tokens", "list_usd", "billed_usd",
             "unpriced_events", "unbilled_events", "partial_sessions",
             "billed_partial_sessions", "unbilled_reason")


def _counted(pairs: dict) -> list:
    """{model: events} as [{"model", "events"}], most events first, then by name."""
    return [{"model": k, "events": n} for k, n in sorted(pairs.items(), key=lambda x: (-x[1], x[0]))]


def _billings(conn) -> tuple[dict, dict, list]:
    """(billing, shown, errors) for every source with a visible session: billing[src] is
    sbconfig.billing_for(src), or None when it cannot be read; shown[src] is the display
    form (sbconfig.billing_shown, plus "assumed"); errors lists {"source", "error"} for
    each unreadable one."""
    sources = [r[0] for r in conn.execute(
        f"SELECT DISTINCT cli_source FROM sessions WHERE {indexer.VISIBLE} ORDER BY 1")]
    billing: dict = {}
    shown: dict = {}
    errors = []
    for src in sources:
        try:
            billing[src] = sbconfig.billing_for(src)
            shown[src] = {**billing[src], "assumed": sbconfig.billing_is_assumed(src)}
        except ValueError as e:
            billing[src] = None
            shown[src] = {**sbconfig.billing_shown(src), "assumed": False}
            errors.append({"source": src, "error": str(e)})
    return billing, shown, errors


def _unattributed(r, flag: str) -> bool:
    """A partial figure no single event explains: events the extractor could not read
    (sessions.missing_events > 0). A session rolled up before that column existed (NULL)
    falls back to its own completeness flag — the one case the session flag still decides."""
    if r["missing_events"] is not None:
        return r["missing_events"] > 0
    return r[flag] == 0


def _flags(rows, billing: dict) -> dict:
    """{id(row): (list_partial, billed_partial)} for each _V2_GROUPS row: does this row's
    usage make the list value / billed figure of whatever contains it a lower bound? The
    rule is _partial's, applied row by row, so a period, a model, a project and a CLI are
    all judged by the same evidence."""
    pricing = costs.load_pricing()
    tiered: dict = {}

    def on_tier(r) -> bool:
        if not r["aggregate"]:
            return False
        k = (r["model"], r["day"] or "")
        if k not in tiered:
            tiered[k] = costs.has_prompt_tiers(r["model"], r["day"] or "", pricing)
        return tiered[k]
    out = {}
    for r in rows:
        b = billing.get(r["source"])
        lp = (r["unpriced"] or 0) > 0 or on_tier(r) or _unattributed(r, "cost_complete")
        bp = b is not None and b["mode"] == "api" and (
            _unbilled(b, r) > 0 or (b["cost_provider"] == "computed" and on_tier(r))
            or _unattributed(r, "billed_complete"))
        out[id(r)] = (lp, bp)
    return out


def bound_notes(month: dict) -> list:
    """The sentences that explain a month's "≥" marks — one per reason, none for a clean
    month: sessions whose list value could not be priced, sessions whose billed figure is
    incomplete, and sessions not counted yet (uncounted_sessions). The SPA's boundNotes()
    prints the same words; so does `sb stats`."""
    out = []
    if month.get("incomplete_sessions"):
        out.append(f"{month['incomplete_sessions']} session(s) this month have usage that "
                   "could not be priced.")
    if month.get("billed_incomplete_sessions"):
        out.append(f"{month['billed_incomplete_sessions']} session(s) this month have a "
                   "billed figure that is incomplete.")
    if month.get("uncounted_sessions"):
        out.append(f"{month['uncounted_sessions']} session(s) this month are not counted yet "
                   "— figures fill in after the next nightly run (or run sb refresh).")
    return out


def coverage_line(c: dict) -> str:
    """The first coverage line under the Usage tab's tiles, and `sb stats`' last line (the
    SPA's coverageLines() prints the same):
      P of N sessions priced · I incomplete [· B with an incomplete billed figure] ·
      G on the old method [(not in the totals)] [· U not counted yet (not in the totals)] ·
      prices as of <version>
    "(not in the totals)" on the old-method clause when those rows have no events ("(L not
    in the totals)" when only L of them have none); the not-counted clause when
    coverage.uncounted > 0."""
    line = f"{c['priced']} of {c['sessions']} sessions priced · {c['incomplete']} incomplete"
    if c.get("billed_incomplete"):
        line += f" · {c['billed_incomplete']} with an incomplete billed figure"
    line += f" · {c['legacy']} on the old method"
    out_l = c.get("legacy_uncounted") or 0
    if out_l:
        line += (" (not in the totals)" if out_l >= c["legacy"]
                 else f" ({out_l} not in the totals)")
    if c.get("uncounted"):
        line += f" · {c['uncounted']} not counted yet (not in the totals)"
    return line + f" · prices as of {c.get('price_version') or '—'}"


def _partial(rows, billing: dict) -> tuple:
    """(list_partial, billed_partial): the session ids, among `rows`, whose list value /
    billed figure is partial BECAUSE OF THESE ROWS — so a period is marked by its own
    usage, not by an unpriced event in another month (_flags decides each row):
      list    an event with tokens and no list price; an aggregate event (one total over
              many requests) on a model priced by prompt-size tier that day, which can
              only be priced as a lower bound; or a session with events missing
              (_unattributed — no event carries that, so the session decides)
      billed  only under per-use (api) billing: a metered event with no known amount
              (_unbilled); under "computed", the aggregate-on-a-tier case too; or the
              session's missing events
    """
    flags = _flags(rows, billing)
    lst = {r["session_id"] for r in rows if flags[id(r)][0]}
    billed = {r["session_id"] for r in rows if flags[id(r)][1]}
    return lst, billed


def _period(rows, billing: dict, shown: dict, start: str | None, end: str | None,
            month_of=None, uncounted=()) -> dict:
    """The money and subscription figures of the _V2_GROUPS rows dated in [start, end)
    (UTC 'YYYY-MM-DD' bounds; None leaves that side open). An undated row is in no period.
    `uncounted` are the period's _UNCOUNTED rows (already placed by last_activity).

    sessions, work_tokens, cache_read_tokens, list_usd, billed_usd: as in build() —
    `sessions` is the sessions with usage in the period, the population every money
    figure here covers.
    incomplete_sessions / billed_incomplete_sessions: of those, the sessions whose list
    value / billed figure for THIS period is partial (_partial: decided by the period's
    own events; missing events, which no event carries, by the session) — a figure with
    any is a lower bound.
    uncounted_sessions: sessions with usage in the period that no figure here includes
    yet (_UNCOUNTED) — any makes every figure of the period a lower bound;
    uncounted_billed_sessions: those of them on a metered source (mode api or free), which
    make the billed figure one too.
    subscriptions: as `month` in build(), each also with incomplete_sessions (its own
    sessions with a partial list value in the period, by the same rule),
    uncounted_sessions (the period's uncounted sessions whose source resolves to it),
    months (the calendar months of the period in which it had usage — month_of(timestamp)
    gives an event's month, and an uncounted session's last_activity its month; the UTC
    month when None) and fee_total (monthly_usd × months; None when the fee is not set).
    A subscription is in use in the period when one of its sources has events OR uncounted
    sessions there: one whose sessions are all uncounted is listed too (list_usd None),
    so its fee is never missing from the total. subscription_usd is the sum of the known fee_totals of the subscriptions
    NOT assumed (an assumed one is the example's default, never money the user is known to
    have spent) — so a quarter reconciles — and None when no non-assumed subscription was
    in use at all; assumed_subscriptions counts the assumed ones (listed, never added in).
    subscription_usd_complete is false when a non-assumed subscription's fee is not set or
    a source's billing cannot be read; an assumed subscription alone never makes it false.
    """
    inside = [r for r in rows if r["day"] and (start is None or r["day"] >= start)
              and (end is None or r["day"] < end)]
    tot = _fold(inside, lambda r: 0, billing).get(0) or {
        "sessions": 0, "work_tokens": 0, "cache_read_tokens": 0, "list_usd": None,
        "billed_usd": None}
    list_partial, billed_partial = _partial(inside, billing)
    subs: dict = {}         # (plan_key(plan), monthly_usd) -> names, months, list, rows
    unreadable = False      # a source active in the period whose billing cannot be read
    for r in inside:
        b = billing.get(r["source"])
        if b is None:
            unreadable = True
        elif b["mode"] == "subscription":
            acc = subs.setdefault((sbconfig.plan_key(b["plan"]), b["monthly_usd"]),
                                  {"names": {}, "months": set(), "list_usd": None, "rows": []})
            acc["names"][r["source"]] = b["plan"]
            acc["months"].add(month_of(r["stamp"]) if month_of else r["day"][:7])
            if r["list_usd"] is not None:
                acc["list_usd"] = (acc["list_usd"] or 0) + r["list_usd"]
            acc["rows"].append(r)
    # An uncounted session puts its subscription in use in the period too — listed even
    # when none of its sessions there has events (its list_usd then None) — and counts in
    # its uncounted_sessions; its month is its last_activity's.
    metered_uncounted = 0
    for u in uncounted:
        b = billing.get(u["source"])
        if b is None:
            unreadable = True
        elif b["mode"] in ("api", "free"):
            metered_uncounted += 1
        elif b["mode"] == "subscription":
            acc = subs.setdefault((sbconfig.plan_key(b["plan"]), b["monthly_usd"]),
                                  {"names": {}, "months": set(), "list_usd": None, "rows": []})
            acc["names"][u["source"]] = b["plan"]
            if u["last_activity"]:
                acc["months"].add(month_of(u["last_activity"]) if month_of
                                  else u["last_activity"][:7])
            acc["uncounted"] = acc.get("uncounted", 0) + 1
    # Shown with the plan as the alphabetically first of its sources wrote it.
    subscriptions = sorted(
        ({"plan": acc["names"][min(acc["names"])], "monthly_usd": fee,
          "sources": sorted(acc["names"]),
          "assumed": all(shown[s].get("assumed") for s in acc["names"]),
          "list_usd": _money(acc["list_usd"]),
          "incomplete_sessions": len(_partial(acc["rows"], billing)[0]),
          "uncounted_sessions": acc.get("uncounted", 0),
          "months": len(acc["months"]),
          "fee_total": None if fee is None else _money(fee * len(acc["months"]))}
         for (_, fee), acc in subs.items()),
        key=lambda x: (str(sbconfig.plan_key(x["plan"])), x["monthly_usd"] is None,
                       x["monthly_usd"] or 0))
    mine = [s for s in subscriptions if not s["assumed"]]
    return {"sessions": tot["sessions"], "work_tokens": tot["work_tokens"],
            "cache_read_tokens": tot["cache_read_tokens"], "list_usd": tot["list_usd"],
            "billed_usd": tot["billed_usd"],
            "subscription_usd": _money(sum(s["fee_total"] for s in mine
                                           if s["fee_total"] is not None)) if mine else None,
            "subscription_usd_complete": not unreadable and all(
                s["monthly_usd"] is not None for s in mine),
            "assumed_subscriptions": len(subscriptions) - len(mine),
            "subscriptions": subscriptions,
            "incomplete_sessions": len(list_partial),
            "billed_incomplete_sessions": len(billed_partial),
            "uncounted_sessions": len(uncounted),
            "uncounted_billed_sessions": metered_uncounted}


def window(conn, start: str | None = None, end: str | None = None, *, month_of=None) -> dict:
    """The figures of build()'s `month`, over any span of usage events: those whose
    timestamp is in [start, end), each bound a UTC 'YYYY-MM-DD' (a whole day) or
    'YYYY-MM-DDTHH:MM:SS' (an instant, as report-data's local-date windows convert to),
    None for an open side — window(conn) is all time. An undated event is in no window.
    `month_of(timestamp) -> 'YYYY-MM'` places an event in the calendar month a
    subscription's fee is counted for: pass the window's own zone (report-data's local
    windows do), so a local month is one month even where it straddles two UTC months;
    None counts UTC months, as the Usage tab does.
    Sessions not counted yet (_UNCOUNTED) are placed in the window by their
    last_activity, compared with the same bounds.
    Returns _period()'s keys plus "billing_errors" (as in build()). Same events, billing
    and rules as the Usage tab, so this month here is the tab's month to the cent.
    Read-only."""
    billing, shown, errors = _billings(conn)
    where, params = [], []
    for op, bound in ((">=", start), ("<", end)):
        if bound is not None:
            # Text comparison against the stored ISO-8601 UTC stamp: a bare day or an
            # instant without zone sorts at or below every stamp of that moment.
            where.append(f"ts {op} ?")
            params.append(bound)
    sql = _V2_GROUPS.format(where=("WHERE " + " AND ".join(where)) if where else "",
                            group="day" if month_of is None else "substr(ts, 1, 16)")
    rows = conn.execute(sql, params).fetchall()
    uncounted = _uncounted_in(conn.execute(_UNCOUNTED).fetchall(), start, end)
    return {**_period(rows, billing, shown, None, None, month_of, uncounted),
            "billing_errors": errors}


def usd(v) -> str:
    """A money figure as every screen prints it: "—" when there is none, "<$0.01" for an
    amount under half a cent (so it never reads as a recorded zero), else "$" + money()."""
    if v is None:
        return "—"
    return "<$0.01" if 0 < v < 0.005 else "$" + money(v)


def fee_text(v) -> str:
    """A monthly fee or a sum of fees: whole dollars without cents ("100"), else two
    decimals ("9.99") — the same in a plan's "$30/mo" and in a total."""
    return str(int(v)) if float(v).is_integer() else f"{v:.2f}"


def money(usd) -> str:
    """A dollar amount as the SPA's money() prints it: cents below $100, whole dollars
    once the amount ROUNDED to cents reaches 100 (99.995 is "100", never "100.00") —
    rounded half up on the float's exact value, which is what JavaScript's toFixed does
    (Python's own formatting rounds a tie to even)."""
    cents = Decimal(usd).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if cents >= 100:
        return str(Decimal(usd).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    return str(cents)


def cents(usd) -> str:
    """A dollar amount always to the cent with thousands grouped ("1,234.50"), rounded
    the same way as money() — for the terminal and report surfaces that print cents."""
    return f"{Decimal(usd).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):,}"


# The tooltip of a figure computed by the old, per-line method (cost basis 'legacy').
_LEGACY_TITLE = ("Computed before per-response accounting and not recomputable; "
                 "it may be too high or too low")


def cost_label(cost: dict | None) -> tuple[str, str]:
    """(text, title) for one session's cost object (app._row_to_dict's `cost`): the
    Python twin of the SPA's fmtCost(), string for string — Copy Context prints it, and a
    test runs both over one table of cases. Which figure is shown, and how it is
    labelled, follows the session's cost basis:
      no tokens and no figure      ""
      legacy                       "$X (old method)"
      subscription                 "$X at API list price" — "≥ $X …" when the list value
                                   is partial; "unpriced" when nothing has a list price
      free                         "free"
      list-price (api, computed)   "$X metered" — "≥ $X metered" when partial
      source (the CLI's own cost)  "$X billed" — "≥ $X billed" when a message has no
                                   recorded cost; "not recorded" when none has
    $X is usd(): "<$0.01" under half a cent, "$0.00" only for a real zero; a figure is
    never guessed — an unknown amount is a word, never $0.
    """
    if not isinstance(cost, dict):
        return "", ""
    lst, billed, basis = cost.get("list_usd"), cost.get("billed_usd"), cost.get("basis")
    tokens = sum(int(cost.get(k) or 0) for k in ("input", "output", "cache_read", "cache_write"))
    if tokens <= 0 and lst is None and billed is None:
        return "", ""

    if basis == "source":
        if billed is None:
            return "not recorded", "The CLI recorded no cost for this session"
        if cost.get("billed_complete") is True:
            return f"{usd(billed)} billed", "Cost recorded by the CLI itself" + (
                f" · {usd(lst)} at API list price" if lst is not None
                else " · no list price for this model")
        return f"≥ {usd(billed)} billed", "Some messages in this session have no recorded cost"
    if basis == "free":
        return "free", (f"{usd(lst)} at API list price" if lst is not None
                        else "No list price for this model")
    if basis is None and lst is None:
        return "not priced yet", "The nightly cost pass has not priced this session yet"
    if basis in ("legacy", None) and lst is not None:
        return f"{usd(lst)} (old method)", _LEGACY_TITLE
    if basis == "legacy":           # a legacy row with no figure kept
        return "unpriced", "Computed before per-response accounting; no figure was kept"
    if basis not in ("subscription", "list-price"):
        return "", ""
    if basis == "list-price" and billed is None and lst is not None:
        return "not recorded", "No metered figure was recorded for this session"
    shown = billed if basis == "list-price" else lst
    if shown is None:
        return "unpriced", "No list price for this model in pricing.json"
    complete = cost.get("complete") is True
    if basis == "list-price":
        return ((f"{usd(shown)} metered", "Tokens × public list price") if complete else
                (f"≥ {usd(shown)} metered", "Some usage in this session has no list price"))
    if complete:
        return f"{usd(shown)} at API list price", "Not billed — covered by your subscription"
    return (f"≥ {usd(shown)} at API list price",
            "Some usage in this session has no list price or could not be read")


def build(conn, *, now=None) -> dict:
    """The usage figures built on usage_events — the body of /api/stats/timeseries. `now` is an aware UTC datetime (it picks this calendar month);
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
      list_usd / billed_usd as above over the month's events; incomplete_sessions /
      billed_incomplete_sessions — the sessions with usage this month whose list value /
      billed figure is partial, so the figure is a lower bound when they are > 0.
      subscriptions — the distinct flat subscriptions in use this month, as
      [{"plan", "monthly_usd", "sources", "assumed", "list_usd", "incomplete_sessions",
      "months", "fee_total"}], by plan name (months is 1 here; see _period).
      `assumed` is true when every source on it takes its plan and fee from
      config.toml.example rather than the user's own config (sbconfig.billing_is_assumed)
      — a default to be shown as such, never as the user's plan. `list_usd` is the value
      at API list price of that subscription's events this month (None when none has a
      list price) — the "same work at list price" its fee is compared with.
      A source counts when its mode is "subscription" and it has at least one event this
      month, or a session not counted yet (see uncounted_sessions). A subscription IS its
      resolved (plan, monthly_usd) pair, the plan compared by sbconfig.plan_key (case and
      surrounding spaces ignored; shown as the alphabetically first of its sources wrote
      it): sources that resolve to the same pair are one
      subscription, whether or not they have a [billing.<source>] table of their own —
      one Claude plan with Codex and Copilot unconfigured, or with a table restating it,
      is one $100 subscription, not two or three. (sbconfig never lends a fee: a table
      naming another plan without its own monthly_usd resolves to monthly_usd None.)
      subscription_usd — the sum of the KNOWN fee_totals of those subscriptions that are
      NOT assumed (an assumed fee is never counted as spent), rounded like every money
      figure here; None when no non-assumed subscription was used this month, 0 when
      none of them has a known fee. assumed_subscriptions — how many assumed ones are
      listed (never added in).
      subscription_usd_complete — false when any non-assumed subscription in use has no
      known fee (monthly_usd None: "fee not set"), or when a source with events this
      month has a billing that cannot be read (it may be a subscription no one can see);
      true otherwise — an assumed subscription alone never makes it false.
      uncounted_sessions — visible sessions whose last_activity is this month, that show
      usage (tokens or a non-zero cost figure) and have no stored events yet: in none of the figures, so any makes them lower bounds;
      uncounted_billed_sessions — those on a metered source (api or free), which make the
      billed figure one too. Each subscription also carries uncounted_sessions (its
      sources' share); a subscription whose sessions this month are all uncounted is still
      listed (list_usd None), so its fee is in subscription_usd.

    Groupings (lists of dicts; each row's `sessions` = distinct sessions with an event
    in that group): per_day by event day, ascending; by_model by the event's model
    ("unknown" when none was recorded), with `priced` false when any of its events with
    tokens has no list price; by_project by the session's folder ("—" when none);
    by_source by CLI, with its `billing` (sbconfig.billing_shown: mode None plus "error"
    for a bad table; plus "assumed", sbconfig.billing_is_assumed) and premium_requests
    (Copilot's count; None for the others). The last three are ordered by list_usd,
    highest first, unpriced rows last.

    coverage: sessions (visible), priced (visible sessions rolled up from events: a basis
    other than 'legacy'), incomplete (cost_complete = 0: the list value is partial —
    legacy rows included), legacy (basis 'legacy'), legacy_uncounted (of those, the ones
    with no stored events — outside every figure), uncounted (all visible sessions not
    counted yet, of any date — see `month`; the tiles and groupings leave them out too),
    billed_incomplete (billed_complete = 0 on a basis with a billed figure: 'source',
    'list-price'), unpriced_models (models
    with events that have tokens and no list price, as {"model", "events"}),
    zero_source_cost ({"source", "model", "events"} per model on a source whose
    cost_provider is "source" with events
    that have tokens and a recorded cost of exactly 0 — a local model, or a gateway
    model OpenCode has no price for; never to be read as free), both most events
    first; price_version (pricing.json's) and pricing_age_days (days from that
    version's date to `now`, never below 0; None when it is not a date).

    Cost: one aggregate pass over usage_events (_V2_GROUPS — a few hundred rows come
    back, never the events) and one over the visible sessions. Read-only.
    """
    if now is None:
        now = datetime.now(timezone.utc)
    billing, shown, errors = _billings(conn)
    rows = conn.execute(_V2_GROUPS.format(where="", group="day")).fetchall()
    days = _fold([r for r in rows if r["day"]], lambda r: r["day"], billing)
    per_day = [{"day": k, **{c: acc[c] for c in _ROW_KEYS}} for k, acc in sorted(days.items())]
    models = _fold(rows, lambda r: r["model"], billing)
    by_model = [{"model": k, **{c: acc[c] for c in _ROW_KEYS}, "priced": acc["unpriced"] == 0}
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
    uncounted = conn.execute(_UNCOUNTED).fetchall()
    p = _period(rows, billing, shown, start, end, uncounted=_uncounted_in(uncounted, start, end))
    month = {k: p[k] for k in ("list_usd", "billed_usd", "subscription_usd",
                               "subscription_usd_complete", "assumed_subscriptions",
                               "subscriptions", "incomplete_sessions",
                               "billed_incomplete_sessions", "uncounted_sessions",
                               "uncounted_billed_sessions")}

    cov = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(cost_basis IS NOT NULL AND cost_basis != 'legacy'), 0), "
        "COALESCE(SUM(cost_complete = 0), 0), COALESCE(SUM(cost_basis = 'legacy'), 0), "
        f"COALESCE(SUM(billed_complete = 0 AND cost_basis IN {_BILLED_BASES!r}), 0) "
        f"FROM sessions WHERE {indexer.VISIBLE}"
    ).fetchone()
    unpriced: dict = {}
    zero: dict = {}
    for r in rows:
        if r["unpriced"]:
            unpriced[r["model"]] = unpriced.get(r["model"], 0) + r["unpriced"]
        b = billing.get(r["source"])
        if r["zero_source"] and b is not None and b["cost_provider"] == "source":
            key = (r["source"], r["model"])
            zero[key] = zero.get(key, 0) + r["zero_source"]
    version = costs.load_pricing().get("version", "")
    try:
        age = max(0, (now.date() - date.fromisoformat(str(version)[:10])).days)
    except ValueError:
        age = None
    coverage = {
        "sessions": cov[0], "priced": cov[1], "incomplete": cov[2], "legacy": cov[3],
        "legacy_uncounted": sum(r["cost_basis"] == "legacy" for r in uncounted),
        "uncounted": len(uncounted),
        "billed_incomplete": cov[4], "unpriced_models": _counted(unpriced),
        "zero_source_cost": [{"source": src, "model": m, "events": n} for (src, m), n in
                             sorted(zero.items(), key=lambda x: (-x[1], x[0]))],
        "price_version": version,
        "pricing_age_days": age,
    }
    return {"per_day": per_day, "by_model": by_model, "by_project": by_project,
            "by_source": by_source, "month": month, "coverage": coverage,
            "billing_errors": errors}
