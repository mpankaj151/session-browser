#!/usr/bin/env python3
"""Compute per-session token usage and USD cost — for every source.

A **token** is the unit a model reads and writes text in — about four characters of
English — and every request a coding CLI makes is billed per token. Transcripts record
those counts; this script stores them as usage events (one per billed API response, see
usage.py) and rolls each session up into its token columns and dollar figures. The token
kinds and why they cost so differently are explained in costs.py and docs/GLOSSARY.md.

Under a flat monthly subscription no money is billed per session at all, so the list
figure is the session's value at API list price — an intensity measure, not an invoice —
and the billed figure stays empty (docs/ARCHITECTURE.md, "Two figures: list value and
billed money").

All the work per transcript is usage.record_session(): the source's extractor
(usage_extractors.EXTRACTORS) reads its events, costs.price_event() prices each at the
exact model id's dated list price, and the roll-up writes the session row — cost_usd
(list price), cost_billed_usd and cost_basis (what was actually billed, and how that is
known), cost_complete (0 when anything could not be priced at list price) and
billed_complete (0 when the billed figure is partial; NULL under a subscription). How
each source is billed comes from config.toml's [billing] tables (sbconfig.billing_for).
This script only walks the transcripts and reports.

Rules that keep the numbers honest:
  * A model pricing.json does not list by its exact id is never priced as a similar
    model: its events are unpriced, the session is marked incomplete, and the run ends
    with one line per such model and how many events it has.
  * With no usable pricing table at all (pricing.json missing or unreadable) the pass
    does nothing: re-costing against an empty table would erase every stored figure.
  * A source whose [billing] table names an unknown mode or cost provider is skipped
    with one stderr line; its stored figures are kept and the other sources still run.

Modes:
  (default)            every available source's live transcripts; `--source` limits it.
                       Then every session with stored usage events but no live
                       transcript is rolled up again from those events, so its billed
                       figure and basis follow the current [billing] config.
  --legacy-from-vault  rows still labelled 'legacy' (a pre-v3 figure) whose transcript is
                       gone: re-costed from their raw-vault copy when one exists.

Pipeline position: run by the nightly `refresh-all`, after indexing. Writes usage_events
and the cost columns of existing registry rows. Never creates rows, never deletes them.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

# Scripts run directly, not as a package: put the repo root on the import path first.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import costs  # noqa: E402
import indexer  # noqa: E402
import reasoning  # noqa: E402
import sbconfig  # noqa: E402
import usage  # noqa: E402
from sources.registry import build_source_registry  # noqa: E402
from usage_extractors import EXTRACTORS  # noqa: E402


def process(path: Path, adapter, conn, billing: dict | None = None) -> dict | None:
    """Cost one transcript: usage.record_session()'s values for its session, or None.

    None (or {}) means nothing was recorded: no pricing table to price with, no
    extractor for this source, a header that does not parse, no registry row for the
    session, or no usage in the file. `billing` defaults to the source's configured
    billing (sbconfig.billing_for). Does not commit; main() commits after each file.
    Tests call it with a temp connection.
    """
    if not costs.load_pricing().get("models"):
        return None
    return usage.record_session(path, adapter, conn, billing)


def _billing(source: str, bad: set) -> dict | None:
    """sbconfig.billing_for(source), or None when config gives the source an unusable
    billing table (an unknown mode or cost provider, or a value where a table belongs) —
    so the caller skips the source and moves on. Each faulty table is reported as one
    stderr line the first time per run (`bad` holds the tables already reported): a bad
    flat [billing] is one line however many sources it leaves without billing."""
    try:
        return sbconfig.billing_for(source)
    except ValueError as e:
        table = getattr(e, "table", f"[billing.{source}]")
        if table not in bad:
            bad.add(table)
            who = source if table != "[billing]" else "every source that uses it"
            print(f"  ! {e}; {who} skipped, stored costs kept", file=sys.stderr)
        return None


def _session_id(adapter, path: Path) -> str:
    """The session id a transcript belongs to; its file stem when the adapter cannot
    say (never raises — this only decides which sessions count as live)."""
    try:
        return adapter.session_id_for_path(path) or path.stem
    except Exception:  # noqa: BLE001
        return path.stem


def _shown(r: dict) -> str:
    """The dollar column of a per-file line: list price, else the billed figure — each
    marked incomplete by its own flag (cost_complete for the list price,
    billed_complete for the billed figure; cost_complete when there is neither)."""
    usd, complete = r["cost_usd"], r["cost_complete"]
    if usd is None and r["cost_billed_usd"] is not None:
        usd, complete = r["cost_billed_usd"], r.get("billed_complete")
    text = "unpriced" if usd is None else f"${usd:.4f}"
    return text + ("" if complete else " (incomplete)")


class _AsSession:
    """An adapter whose headers carry one fixed session id.

    A raw-vault copy is named <session_id>@vN.jsonl, and an adapter that takes the id from
    the file name (Claude does) would read "<id>@v3". The vault pass knows the row the
    copy belongs to, so it pins the id: the events land on that row and nowhere else.
    """

    def __init__(self, adapter, session_id: str):
        self.name, self._adapter, self._sid = adapter.name, adapter, session_id

    def parse_header(self, path: Path):
        h = self._adapter.parse_header(path)
        return None if h is None else dataclasses.replace(h, session_id=self._sid)


def _spawned_subagents(path: Path) -> bool:
    """True when a Claude transcript calls the Task or Agent tool — a subagent ran, and
    its own transcript (never copied to the vault) held usage this copy cannot show."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"tool_use"' not in line:
                    continue
                try:
                    rec = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                msg = rec.get("message") if isinstance(rec, dict) else None
                content = msg.get("content") if isinstance(msg, dict) else None
                if isinstance(content, list) and rec.get("type") == "assistant" and any(
                        isinstance(b, dict) and b.get("type") == "tool_use"
                        and b.get("name") in ("Task", "Agent") for b in content):
                    return True
    except OSError:
        pass
    return False


def recost_legacy_from_vault(conn, registry: dict, bad: set | None = None) -> int:
    """Re-cost every 'legacy' row whose live transcript is gone from its raw-vault copy.
    Returns how many rows were re-costed.

    A row keeps the 'legacy' label after the nightly pass only when no live transcript
    produced events for it — usually because its CLI's cleanup deleted the file. The
    vault (reasoning.archived_raw_index) may still hold a copy; it is costed exactly as a
    live transcript would be. Subagent transcripts are never copied to the vault, so a
    Claude session whose copy shows a Task or Agent call is left marked incomplete.
    A row with a live transcript (the default pass's job), no vault copy, or a copy that
    yields no events keeps its legacy figure. The vault is walked once for the whole
    pass, not once per row. A source whose billing config is bad is skipped with one
    stderr line (see _billing), however many rows it has.

    Each row is guarded on its own: a copy that cannot be read is one `  ! <sid>: <error>`
    stderr line, the row's uncommitted writes are rolled back (it keeps its previous
    events and figures), and the pass moves on. Each row is committed as soon as it is
    written, as in the default pass, so the write lock is never held while the next copy
    is read and a failure late in the run never loses the re-costs before it.
    """
    rows = conn.execute(
        "SELECT session_id, cli_source FROM sessions WHERE cost_basis = 'legacy'").fetchall()
    live: dict[str, set] = {}
    vault: dict | None = None
    done = 0
    bad = set() if bad is None else bad
    for sid, source in rows:
        adapter = registry.get(source)
        if adapter is None or source not in EXTRACTORS:
            continue
        billing = _billing(source, bad)
        if billing is None:
            continue
        try:
            if source not in live:
                live[source] = {adapter.session_id_for_path(p) for p in adapter.discover()}
            if sid in live[source]:
                continue
            if vault is None:
                vault = reasoning.archived_raw_index()
            copy = vault.get(sid)
            if copy is None:
                continue
            # Read before the row is written, so no file is read inside its transaction.
            spawned = source == "claude" and _spawned_subagents(copy)
            r = usage.record_session(copy, _AsSession(adapter, sid), conn, billing)
            if r and spawned:
                # Calls are missing (the subagents'), so the list value is incomplete, and
                # so is a billed figure computed from it — or recorded per call.
                conn.execute("UPDATE sessions SET cost_complete = 0, billed_complete = "
                             "CASE WHEN cost_basis IN ('list-price', 'source') THEN 0 "
                             "ELSE billed_complete END, "
                             "missing_events = MAX(COALESCE(missing_events, 0), 1) "
                             "WHERE session_id = ?", (sid,))
            conn.commit()
            if r:
                done += 1
        except Exception as e:  # noqa: BLE001 — one bad copy must not end the pass
            # A failure after the row's events were replaced must not leave them
            # half-written for a later commit: undo this row, keep the others.
            conn.rollback()
            print(f"  ! {sid}: {e}", file=sys.stderr)
    return done


def relabel_without_transcript(conn, live: set, sources: list[str] | None,
                               bad: set) -> int:
    """Roll up again, from their stored usage events, the sessions that have events but
    no live transcript, so a [billing] change reaches them too. Returns how many rows
    changed basis.

    The default pass re-records only sessions whose transcript it found (`live`, their
    ids); a session whose CLI deleted its transcript would otherwise keep the basis and
    billed figure of the config in force when it was last read, forever. Only a row whose
    cost_basis differs from the one its source's billing now gives is rolled up
    (usage.rollup_session; a 'legacy' row can still keep its figure there). A row with
    no stored events is never touched: it keeps its 'legacy' figure, and neither is a
    'legacy' row whose roll-up would keep that figure. `sources` limits the
    pass (`--source`); None means every source. A source with a bad billing config is
    skipped (see _billing).

    The stored events cannot say whether the last read of the transcript was whole; the
    row's missing_events (what the last roll-up knew) does, and is passed on, so a row
    that was missing events stays incomplete and one that was whole — a recorded cost on
    a model with no list price included — keeps an exact billed figure through any number
    of billing changes. A row rolled up before that column existed (NULL) is judged by its
    flags: nothing missing when cost_complete is 1, or its basis is 'source' and
    billed_complete is 1; otherwise it is rolled up as missing events (the safe
    direction: never an exact flag on a guess). Since nothing is re-priced, the row's
    price_version is the one its events were priced with (the row's previous one when
    they carry none), not the current table's. Each
    row is guarded and committed on its own, like the other passes.
    """
    rows = conn.execute(
        "SELECT session_id, cli_source, cost_basis, cost_complete, price_version, "
        "billed_complete, missing_events FROM sessions s "
        "WHERE EXISTS (SELECT 1 FROM usage_events e WHERE e.session_id = s.session_id)"
    ).fetchall()
    done = 0
    for sid, source, basis, complete, version, billed_complete, missing in rows:
        if sid in live or (sources is not None and source not in sources):
            continue
        billing = _billing(source, bad)
        if billing is None:
            continue
        try:
            if basis == usage.basis_of(billing):
                continue
            # skip_kept_legacy: a 'legacy' row the roll-up would leave as it is is not
            # rewritten at all — it is revisited every run, and its cost_computed_at
            # must not move each night for nothing.
            if missing is None:     # rolled up before missing_events existed
                whole = complete == 1 or (basis == "source" and billed_complete == 1)
                missing = 0 if whole else 1
            r = usage.rollup_session(conn, sid, billing, missing_events=missing,
                                     skip_kept_legacy=True)
            if not r:
                continue
            # The version the events were priced with; events stored without one leave
            # the row's version as it was before this roll-up (never NULL, never the
            # current table's, which priced nothing here).
            conn.execute(
                "UPDATE sessions SET price_version = COALESCE((SELECT NULLIF(MAX(price_version), "
                "'') FROM usage_events WHERE session_id = ?), ?) "
                "WHERE session_id = ? AND cost_basis != 'legacy'", (sid, version, sid))
            conn.commit()
            done += r.get("cost_basis") != basis
        except Exception as e:  # noqa: BLE001 — one bad row must not end the pass
            conn.rollback()
            print(f"  ! {sid}: {e}", file=sys.stderr)
    return done


def _unpriced_models(conn, sources: list[str]) -> list[tuple[str, int]]:
    """(model, event count) for every model with tokens but no list price, in `sources`.

    An event that carries a cost the source recorded itself (source_usd, OpenCode) is
    not counted: its cost is known, so a missing list price there is no pricing gap —
    on a gateway setup such models are most of the list, and the lines were noise."""
    if not sources:
        return []
    marks = ",".join("?" * len(sources))
    return [tuple(r) for r in conn.execute(
        "SELECT model, COUNT(*) FROM usage_events WHERE list_usd IS NULL "
        "AND source_usd IS NULL "
        f"AND {usage.HAS_TOKENS} AND cli_source IN ({marks}) "
        "GROUP BY model ORDER BY model", sources)]


def main() -> None:
    """Walk every available source's transcripts, cost each one, print a line per hit,
    then the totals and every unpriced model.

    Always exits 0: an individual transcript that fails is reported on stderr, its
    uncommitted writes are rolled back, and the sweep continues, because a nightly run
    must not be marked failed by one bad file. A pricing.json that is missing, unreadable,
    not valid JSON or not shaped as a pricing table is one stderr line and no pass at all
    — never a traceback, and never a re-cost against an empty table.

    Each file is committed as soon as it is recorded. The write transaction opens at its
    first write (usage.record_session extracts and prices before writing anything), so
    the registry's write lock is held only for one session's delete and re-insert, never
    while the next transcript is read — hooks wait at most 5 seconds for it
    (indexer.connect's busy_timeout).
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", help="limit to one source (claude|codex|copilot|opencode)")
    ap.add_argument("--legacy-from-vault", action="store_true",
                    help="re-cost 'legacy' rows whose transcript is gone from the raw vault")
    args = ap.parse_args()
    try:
        models = costs.load_pricing().get("models")
        if not isinstance(models, list):
            raise TypeError(f"'models' is {type(models).__name__}, not a list")
        # Price one event of an unlisted model: it walks every entry, the way the first
        # real event would, so a malformed entry fails here rather than once per file.
        costs.price_event(usage.UsageEvent(event_id="", session_id="", cli_source="",
                                           ts="1970-01-01", model="pricing-shape-probe"))
        usable, problem = bool(models), "no models"
    except ValueError as e:          # invalid JSON (json.JSONDecodeError is a ValueError)
        usable, problem = False, f"invalid JSON: {e}"
    except (AttributeError, TypeError) as e:     # valid JSON, not shaped as a table
        usable, problem = False, f"not a pricing table: {e}"
    if not usable:
        print(f"  ! pricing table {sbconfig.PRICING_PATH} unusable ({problem}); cost pass "
              "skipped, stored costs kept", file=sys.stderr)
        return
    conn = indexer.connect()
    if args.legacy_from_vault:
        # Every enabled source, available or not: the vault matters most for a CLI whose
        # transcripts are all gone from this machine.
        registry = build_source_registry()
        if args.source:
            registry = {k: v for k, v in registry.items() if k == args.source}
        n = recost_legacy_from_vault(conn, registry, set())
        conn.commit()
        left = conn.execute(
            "SELECT COUNT(*) FROM sessions WHERE cost_basis = 'legacy'").fetchone()[0]
        conn.close()
        print(f"Re-costed {n} legacy sessions from the vault; {left} remain legacy.")
        return
    # only_available=True skips CLIs with no transcripts on this machine.
    registry = build_source_registry(only_available=True)
    if args.source:
        registry = {k: v for k, v in registry.items() if k == args.source}
    recorded = incomplete = 0
    bad: set = set()
    live: set = set()
    for name, adapter in registry.items():
        if name not in EXTRACTORS:
            continue
        files = list(adapter.discover())
        # Every transcript found is live, costed or not: the relabel pass below leaves
        # its session to this loop (and to the next run, if it failed here).
        live.update(_session_id(adapter, p) for p in files)
        billing = _billing(name, bad)
        if billing is None:
            continue
        print(f"[{name}] {len(files)} files")
        for path in files:
            try:
                r = process(path, adapter, conn, billing)
                # Commit before the next file is read, so its parsing never runs inside
                # this one's write transaction (a no-op when nothing was written).
                conn.commit()
                if r:
                    recorded += 1
                    incomplete += not r["cost_complete"]
                    sid = adapter.session_id_for_path(path) or path.stem
                    print(f"  {_shown(r)}  in={r['input_tokens']} out={r['output_tokens']} "
                          f"cr={r['cache_read_tokens']} cw={r['cache_write_tokens']}  {sid[:8]}")
            except Exception as e:  # noqa: BLE001
                # Report and carry on: one malformed transcript must not abort a sweep
                # over thousands. A failure after its events were replaced is undone,
                # so the session keeps its previous events and figures.
                conn.rollback()
                print(f"  ! {path.name}: {e}", file=sys.stderr)
    relabelled = relabel_without_transcript(
        conn, live, [args.source] if args.source else None, bad)
    unpriced = _unpriced_models(conn, [n for n in registry if n in EXTRACTORS])
    conn.close()
    print(f"Sessions recorded: {recorded}, incomplete: {incomplete}.")
    if relabelled:
        print(f"Sessions without a transcript re-billed from stored events: {relabelled}.")
    for model, count in unpriced:
        print(f"  ? unpriced model '{model}': {count} event(s) — add its exact id to "
              "pricing.json if it has a public list price")


if __name__ == "__main__":
    main()
