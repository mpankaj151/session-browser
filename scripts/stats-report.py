#!/usr/bin/env python3
"""Terminal usage report — a ccusage-style breakdown, no UI needed.

    sb stats            # today / 7d / 30d / this month / all + per-model, CLI, project
    sb stats --days 90

Reads the same usage events the Usage tab does, through the same module
(usage_report), so this month's figures here are the tab's to the cent.

What is being counted, for a reader new to AI tooling (docs/GLOSSARY.md has the
rest): **tokens** are the word-pieces a model reads and writes — roughly four
characters of English each — and every vendor bills per token, so token totals are
the raw measure of how much a session used. They come in four flavours: input
(what was sent), output (what the model wrote, several times more expensive), and
cache write / cache read (the unchanged start of a long conversation, kept on the
vendor's side; writing costs a little more than a normal input token, reading about
a tenth). "work" below is input + output + cache writes; cache reads are printed
apart, because a long session is mostly re-read history and would drown the rest.

Two dollar columns, never one:
  list    the value at public API list price (pricing.json) — under a flat
          subscription an intensity measure, not money spent;
  billed  money actually metered: per-use (api) CLIs at list price or at the cost
          the CLI recorded, free CLIs at $0. A subscription's money is its monthly
          fee, printed on the "Subscriptions this month" line.
"—" means no figure at all (nothing priced, nothing metered), never $0. Windows are
UTC calendar days of the usage events, like the Usage tab.

No model is called here and nothing is spent — this is a read-only report over
events scripts/compute-costs.py already stored. `sb stats` is the shell wrapper.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import indexer  # noqa: E402
import usage_report  # noqa: E402


def _h(n: int) -> str:
    """Human-readable token count: 1234567 -> '1.2M'. Largest unit that fits wins."""
    n = n or 0
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= div:
            return f"{n/div:.1f}{unit}"
    return str(n)


def _bold(s):  # noqa: ANN001
    """Wrap text in the ANSI bold escape sequence for terminal output.

    \\033[1m turns bold on, \\033[0m resets everything. Harmless in a pipe or a
    file — the sequences simply show as text — so there is no isatty() check."""
    return f"\033[1m{s}\033[0m"


def _usd(v, lower: bool = False) -> str:
    """A money column: '$1,234.56'; '<$0.01' under half a cent (never a fake zero); '—'
    when there is no figure at all. `lower` marks a lower bound: '≥ $1,234.56'."""
    if v is None:
        return "—"
    text = "<$0.01" if 0 < v < 0.005 else "$" + usage_report.cents(v)
    return "≥ " + text if lower else text


def _row_money(r: dict) -> tuple[str, str]:
    """(list, billed) columns of a By model / CLI / project row, as the SPA's rowListText
    and rowBilledText print them: "≥ $X" when a session in the row makes the figure a
    lower bound (partial_sessions / billed_partial_sessions); "unpriced" when the row has
    tokens and no priced event at all; a billed figure with no amount names why
    (unbilled_reason: "unpriced", "not recorded" or "incomplete")."""
    tokens = (r["work_tokens"] or 0) + (r["cache_read_tokens"] or 0)
    lst = ("unpriced" if r["list_usd"] is None and tokens and r["unpriced_events"]
           else _usd(r["list_usd"], r["partial_sessions"] > 0))
    billed = ((r["unbilled_reason"] or "not recorded")
              if r["billed_usd"] is None and r["unbilled_events"]
              else _usd(r["billed_usd"], r["billed_partial_sessions"] > 0))
    return lst, billed


_fee = usage_report.fee_text


def plan_text(b: dict) -> str:
    """One subscription as `<plan> $<fee>/mo`, or `<plan> — fee not set`; an empty plan
    name is '(unnamed plan)', never blank; a subscription covering more than one CLI lists
    them, `<plan> $<fee>/mo (claude, codex)` (as the Usage tab does — one plan named for
    several CLIs may be a copied default); a plan config.toml never set (the example's
    default, `assumed`) is marked '(default)'."""
    plan = b.get("plan") if str(b.get("plan") or "").strip() else "(unnamed plan)"
    fee = " — fee not set" if b.get("monthly_usd") is None else f" ${_fee(b['monthly_usd'])}/mo"
    sources = b.get("sources") or []
    shared = f" ({', '.join(sources)})" if len(sources) > 1 else ""
    return plan + fee + shared + (" (default)" if b.get("assumed") else "")


def billing_text(b: dict) -> str:
    """A CLI's billing: its mode, and its plan and fee only under a subscription."""
    if b.get("mode") is None:
        return f"billing not readable: {b.get('error', '')}"
    if b["mode"] == "subscription":
        return "subscription · " + plan_text(b)
    if b["mode"] == "api":
        return "api · " + ("cost recorded by the CLI" if b.get("cost_provider") == "source"
                           else "tokens at list price")
    return b["mode"]


def _line(label: str, n: int, work: int, cache: int, lst, billed, list_partial: int = 0,
          billed_partial: int = 0) -> str:
    """One table line; `lst` / `billed` are figures (formatted here, "≥" when the matching
    partial count is > 0) or already-formatted column text."""
    lst = lst if isinstance(lst, str) else _usd(lst, list_partial > 0)
    billed = billed if isinstance(billed, str) else _usd(billed, billed_partial > 0)
    return (f"  {str(label)[:28]:<28} {n:>4}   {_h(work):>7} work  {_h(cache):>7} cache read"
            f"  {lst:>13}  {billed:>13}")


def _header() -> str:
    return f"  {'':<28} {'':>4}   {'':>7}       {'':>7}           {'list':>13}  {'billed':>13}"


def window_start(days: int, today) -> str:
    """The first UTC day of an N-day window ending today: today itself plus the N-1 days
    before it, as 'YYYY-MM-DD' — compared with each event's own day (substr(ts, 1, 10)),
    so no time of day can pull the day before the window in."""
    return (today - timedelta(days=days - 1)).isoformat()


def _window_line(label: str, w: dict) -> str:
    """One usage_report.window() as a line, its list / billed figure marked '≥' when a
    session in it has usage that could not be priced, or is not counted yet (for the
    billed figure: one on a metered CLI)."""
    return _line(label, w["sessions"], w["work_tokens"], w["cache_read_tokens"], w["list_usd"],
                 w["billed_usd"], w["incomplete_sessions"] + w["uncounted_sessions"],
                 w["billed_incomplete_sessions"] + w["uncounted_billed_sessions"])


def window_line(conn, label: str, start: str | None) -> str:
    """One window from `start` (a UTC day, None for all time) up to now."""
    return _window_line(label, usage_report.window(conn, start))


def subscriptions_line(m: dict) -> str:
    """This month's subscriptions: the user's own plans' fees as the total (the window's
    subscription_usd) — a plan taken from config.toml.example is listed, marked
    "(default)", and never added in; a plan with sessions not counted yet is marked
    "(sessions not counted yet)"."""
    mine = [s for s in m["subscriptions"] if not s["assumed"]]
    total = ""
    if any(s["fee_total"] is not None for s in mine) and m["subscription_usd"] is not None:
        total = f"${_fee(m['subscription_usd'])}" + (
            "" if m["subscription_usd_complete"] else " (total incomplete)")
    elif mine:
        total = "fee not set"           # never a "$0" that reads as money spent
    if any(s["assumed"] for s in m["subscriptions"]):
        total += (" + " if total else "") + "a default plan not confirmed"
    plans = [plan_text(s) + (" (sessions not counted yet)" if s.get("uncounted_sessions") else "")
             for s in m["subscriptions"]]
    return f"  Subscriptions this month: {total} ({', '.join(plans)})"


def main() -> None:
    """Print the whole report: windows, this month's subscriptions, three breakdowns,
    each CLI's billing and the pricing coverage. Read-only; always exits 0 — there is no
    failure mode beyond an unreadable database, which raises."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=0, help="also show a custom window")
    args = ap.parse_args()

    conn = indexer.connect()
    today = datetime.now(timezone.utc).date()
    print(_bold("Session Browser — usage report"))
    print(f"\n{_bold('By window')} (UTC days; sessions with usage in the window)")
    print(_header())
    month = usage_report.window(conn, today.replace(day=1).isoformat())
    windows = [("today", usage_report.window(conn, today.isoformat())),
               ("7 days", usage_report.window(conn, window_start(7, today))),
               ("30 days", usage_report.window(conn, window_start(30, today)))]
    if args.days:
        windows.append((f"{args.days}d", usage_report.window(conn, window_start(args.days, today))))
    windows += [("this month", month), ("all", usage_report.window(conn))]
    for label, w in windows:
        print(_window_line(label, w))
    # "≥" means a lower bound; say how many sessions make this month's figures one.
    # The same sentences as the Usage tab's notes (usage_report.bound_notes).
    for note in usage_report.bound_notes(month):
        print(f"  ≥ {note}")
    if any(w["incomplete_sessions"] or w["billed_incomplete_sessions"] for _, w in windows) \
            and not (month["incomplete_sessions"] or month["billed_incomplete_sessions"]):
        print("  ≥ marks a lower bound: some sessions in that window have usage that could "
              "not be priced")
    if any(w["uncounted_sessions"] for _, w in windows) and not month["uncounted_sessions"]:
        print("  ≥ marks a lower bound: some sessions in that window are not counted yet — "
              "figures fill in after the next nightly run (or run sb refresh)")
    if month["subscriptions"]:
        print("\n" + subscriptions_line(month))

    report = usage_report.build(conn)
    conn.close()
    for title, rows, key in (("By model", report["by_model"], "model"),
                             ("By CLI", report["by_source"], "source"),
                             ("By project", report["by_project"], "project")):
        print(f"\n{_bold(title)}")
        print(_header())
        for r in rows[:10]:
            print(_line(r[key], r["sessions"], r["work_tokens"], r["cache_read_tokens"],
                        *_row_money(r)))
    print(f"\n{_bold('Billing')}")
    for r in report["by_source"]:
        print(f"  {r['source']:<10} {billing_text(r['billing'])}")
    for e in report["billing_errors"]:
        print(f"  Billing settings for {e['source']} could not be read: {e['error']}")
    print(f"\n  {usage_report.coverage_line(report['coverage'])}")


if __name__ == "__main__":
    main()
