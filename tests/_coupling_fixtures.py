# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Hand-built cases F1-F11 for the coupling graph.

Each expected result is written by hand as literals (``EdgeExp``), next to a drawing of
the days. The brute-force oracle in ``tests/test_coupling_fixtures.py`` reproduces them.

Three families of cases
- F1-F8 (``CouplingCase``): events by cell. Every case holds ONE atmospheric ``XMask`` with ONE
  ``EventCatalog`` and one marine ``XMask`` with one ``EventCatalog``, on a
  1 x n structured grid (dims ``y``, ``x``; one cell for most cases, two per side in F3). Each case
  declares its spatial rule and the domain that rule needs:
  ``same_support`` (``air_over_ocean`` + ``ocean``, the same cell centre on both sides; the unit is
  the cell) or ``coastal_pairs`` (``air_over_land`` + ``ocean``; the units are the rows of a real
  ``PairsTable`` built with the public ``xhw.build_nearest_sea_pairs``). The one-unit cases use
  ``same_support``. ``f1-foreign-unit`` and F3 use ``coastal_pairs``.
- F9 (``TrackedCase``): tracked events as abstract Python data: the cells each event occupies
  per day and whether the cell has thermal evidence.
- F10 (``AggCase``) and F11 (``LinkCase``): grid and column pieces with weights, and the link of
  edges to a known compound phase. These cases also use abstract Python data.
  Later fixtures use real ObjectField, LineageGraph and OverlapTable inputs.

Nodes and units (F1-F8)
- A node is identified by ``NodeKey(side, catalog run_id, event_id)`` of its catalog row, never by
  an external label. The labels of the literals (``A1``, ``M2``...) are readable aliases; each one
  is drawn as (cell, first day, last day) and ``CouplingCase.node_keys()`` resolves it against the
  rows of the catalog (exactly one row per label, every row labelled).
- A unit is named after the cells: the cell name in ``same_support`` (``u``), and
  ``<land cell>-<sea cell>`` for a row of the pairs table in ``coastal_pairs`` (``L1-O2``).

Inputs for graphs of cell events (F1-F8)
- ``CELL_CASES[name]()`` gives the ``CouplingCase``; ``case.ahw`` and ``case.marine`` are the two
  ``Fixture(mask, catalog)``; ``case.pairs`` is the ``PairsTable`` (``None`` in ``same_support``);
  ``coupling_spec(case)`` is the ``xhw.CouplingSpec`` (``strategy="event_first"``, with
  ``max_separation_days``); ``analysis_window(case)`` is W as two time stamps;
  ``case.node_keys()`` maps each label of the literals to its ``NodeKey``.

Index convention: day ``k`` is the integer ``k``; the mask time axis
starts on 1999-12-31 + ``first`` days, so day 0 is a padding day (valid, absent) and one more
padding day follows the last real day, unless a case says otherwise (F5 censored, F6 prefixes).
Intervals are inclusive. A and M are qualified events unless a case says it holds a candidate.

Parameters of each case (``Params``)
- ``max_separation_days`` S: a precedence is admitted if ``0 <= separation <= S``.
- ``lag_window`` [L, H]: only computes ``lag_in_window``; never filters an edge.
- ``basis``: ``event_membership`` or ``exceedance`` (layer on which "present" is read). A
  candidate (``qualified=False``) is never present under either basis: it has no membership.
- ``window`` W: inclusive days over which contact and measures are taken; the event dates and
  censoring stay the original ones.
- ``min_phase_days``: controls which compound phases can link to the edge.

Conventions of ``EdgeExp`` (one accepted or pending edge of the graph, keyed by event labels)
- ``kind``: ``concurrent``, ``a_precedes_m`` or ``m_precedes_a``; ``subtype`` only if concurrent:
  ``partial``, ``a_in_m``, ``m_in_a``, ``equal_interval``, or ``undetermined`` when the feasible
  positions of a censored start or end give more than one of the others (a
  censored start may be earlier, a censored end later, across the days that are not observable).
  ``lag = start_M - start_A`` on the original (observed) starts.
- ``lag_in_window``: ``L <= lag <= H``; ``None`` means "the lag is not exact" (some start is
  censored), even when the window alone would already decide.
- ``separation``: ``start(second) - end(first) - 1`` on the observed ends for a precedence, else
  ``None``. An accepted precedence has it in ``[0, S]``; a pending one may exceed S if a feasible
  position of its censored end gives a separation in ``[0, S]`` or an overlap.
- ``i`` / ``u``: calendar days in common / in the union of the two intervals clipped to W.
- ``contact`` (D): days of W with both parents present in the same unit; empty for a precedence.
- ``witnesses``: sorted ``(day, unit)`` pairs. Concurrence: every contact pair. Precedence: for
  each unit where both endpoints hold, the two pairs ``(end_first, u)`` and ``(start_second, u)``
  allow one or more units, with two rows per unit.
- ``frac_a`` / ``frac_m``: ``(|D|, active days of that parent in W)``, never divided.
- ``observed``: the same pair of fractions restricted to unit-days with joint valid data; ``None``
  means "equal to ``frac_a``/``frac_m``". ``unobserved``: contact days without joint data.
- ``status``: ``accepted`` or ``pending``; ``reasons`` explains a pending edge
  (``first_end_censored``, ``second_start_censored``).
- ``phases``: ``(unit, first_day, last_day, eligibility)`` of the compound phases (runs of days with
  both sides present in that unit, at least ``min_phase_days`` long) that hold some contact
  witness ``(day, unit)`` of the edge. Only contact witnesses are crossed, by day AND unit; an
  endpoint witness of a precedence never links to a phase. ``eligibility`` is the local
  eligibility of the relation: ``eligible``, ``not_eligible`` (lag outside [L, H]) or
  ``pending_uncertain_lag`` (some start censored); it never removes the edge.
- ``provisional``: some original end of either parent is censored (``edge_extent_provisional``):
  the durations and measures describe the available part only. F6 at cut 9 (open marine end)
  and at cut 10 (closed) differ only here.

Search state of an event without an accepted edge
``Expected.isolated`` holds the events without any edge; ``Expected.unaccepted`` those whose
edges are all pending (their own state is summarised apart from the state of the edge).
- ``no_partner``: the whole horizon was looked at (its own days for concurrence, contrary ends in
  ``[s - S - 1, s - 1]`` and contrary starts in ``[e + 1, e + S + 1]``) with valid data, no
  candidate of the other side, no exceedance run that could still qualify and no open end of
  its own (``known_unmatched`` in the graph).
- ``undetermined``: some day of the horizon is unknown, outside W or before the source; an
  exceedance run without a catalog row touches an invalid day or an edge of W or of the source
  (``qualification_context``), or its own end is open for lack of data.
- ``pending``: no reason above, and (monitoring) the event is a candidate, or a candidate of the
  other side lies in its horizon, or it has a pending edge, or the horizon needs days after the
  cut while W reaches the cut (the future of the prefix only; a W that ends before the cut gives
  ``undetermined``). ``undetermined`` prevails over ``pending``.
- ``no_support``: it has no unit with both sides in the domain (``undetermined`` with
  reason ``no_support``).

Scope of the abstract F10 literals
- The literals N and Q per side and per edge of F10 (grid and column), with their units: only
  the numerator of each edge (``contrib``) and their union are written here.
- The explicit observability of the pieces that F10 leaves out: a missing piece reads as absent.
- Their observed counts do not restrict the aggregated edges to joint validity.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple

import numpy as np
from _compound_fixtures import MISSING_DATA, START
from _fixtures import (
    Fixture,
    ahw_baseline,
    baseline,
    catalog,
    days,
    flags,
    grid,
    hobday,
    mask_dataset,
    perkins2013,
    provenance,
)

import xhw

ORIGIN = np.datetime64(START, "D")   # day 0 of every case
OUTSIDE_DOMAIN = 1                   # invalid_reason bit

CONCURRENT, A_PRECEDES_M, M_PRECEDES_A = "concurrent", "a_precedes_m", "m_precedes_a"
ACCEPTED, PENDING = "accepted", "pending"
NO_PARTNER, UNDETERMINED, NO_SUPPORT = "no_partner", "undetermined", "no_support"
ELIGIBLE, NOT_ELIGIBLE, PENDING_LAG = "eligible", "not_eligible", "pending_uncertain_lag"
SAME_SUPPORT, COASTAL_PAIRS = "same_support", "coastal_pairs"
MAX_DISTANCE_KM = 50.0


class Params(NamedTuple):
    max_separation_days: int
    lag_window: tuple[int, int]
    basis: str
    window: tuple[int, int]
    min_phase_days: int = 1


class EdgeExp(NamedTuple):
    kind: str
    subtype: str | None
    lag: int
    lag_in_window: bool | None
    separation: int | None
    i: int
    u: int
    contact: tuple[int, ...]
    witnesses: tuple[tuple[int, str], ...]
    frac_a: tuple[int, int]
    frac_m: tuple[int, int]
    status: str = ACCEPTED
    reasons: tuple[str, ...] = ()
    phases: tuple[tuple[str, int, int, str], ...] = ()
    unobserved: tuple[int, ...] = ()
    observed: tuple[tuple[int, int], tuple[int, int]] | None = None
    provisional: bool = False


class Expected(NamedTuple):
    edges: dict                         # (a_label, m_label) -> EdgeExp
    isolated: dict | None = None        # label -> no_partner | undetermined | pending | no_support
    degrees: dict | None = None         # label -> accepted edges (only labels with some)
    n_components: int | None = None     # connected components of the accepted edges
    totals: dict | None = None          # sum_contact_days, union_a_cell_days, union_m_cell_days
    unaccepted: dict | None = None      # label -> state, nodes whose edges are all pending


class NodeKey(NamedTuple):
    """External key of a node: side, run id of its catalog and event id in it."""

    side: str
    run_id: str
    event_id: int


def rng(first: int, last: int) -> tuple[int, ...]:
    return tuple(range(first, last + 1))


def wit(unit: str, *day_numbers: int) -> tuple[tuple[int, str], ...]:
    """Witnesses ``(day, unit)`` of one unit."""
    return tuple((d, unit) for d in day_numbers)


def day_number(stamps) -> np.ndarray:
    return ((np.asarray(stamps).astype("datetime64[D]") - ORIGIN)
            // np.timedelta64(1, "D")).astype(int)


# --- F1-F8: real masks and catalogs, one per side -----------------------------------------------

class CellSpec(NamedTuple):
    """One cell of a side: its exceedance runs (and events, unless ``mem_runs``), ``candidates``
    (short exceedance runs without membership: a candidate row in monitoring, no row in
    retrospective), ``invalid`` days (NaN or +inf, both treated as missing) and the label
    of each catalog row."""

    name: str
    runs: tuple = ()
    labels: tuple | None = None
    mem_runs: tuple | None = None
    candidates: tuple = ()
    invalid: tuple = ()
    inf_at: tuple = ()
    outside_domain: bool = False
    lat: float = -12.0
    lon: float = -77.5


@dataclass(frozen=True)
class Side:
    fixture: Fixture
    cells: dict          # (iy, ix) -> cell name
    drawn: dict          # label -> (cell name, first day, last day), as drawn by hand


@dataclass(frozen=True)
class CouplingCase:
    name: str
    rule: str
    a: Side
    m: Side
    params: Params
    expected: Expected
    pairs: object = None          # xhw.PairsTable in coastal_pairs, None in same_support
    note: str = ""

    @property
    def ahw(self) -> Fixture:
        return self.a.fixture

    @property
    def marine(self) -> Fixture:
        return self.m.fixture

    def node_keys(self) -> dict:
        """Label -> ``NodeKey``, resolved against the catalog rows (one row per label, every
        row labelled)."""
        out = {}
        for side, s in (("a", self.a), ("m", self.m)):
            cat = s.fixture.catalog.dataset
            run = s.fixture.catalog.provenance.run_id
            loc = list(zip(cat["index_y"].values.tolist(), cat["index_x"].values.tolist()))
            first, last = day_number(cat["start"].values), day_number(cat["end"].values)
            index_of = {name: idx for idx, name in s.cells.items()}
            for label, (cell, s0, e0) in s.drawn.items():
                rows = [k for k in range(len(loc))
                        if loc[k] == index_of[cell] and first[k] == s0 and last[k] == e0]
                assert len(rows) == 1, f"{self.name}: {label} matches rows {rows}"
                out[label] = NodeKey(side, run, int(cat["event_id"].values[rows[0]]))
            assert len({k for k in out.values() if k.side == side}) == len(loc), (
                f"{self.name}: unlabelled rows on side {side}")
        return out


# side -> (value on exceedance days, value otherwise, threshold, reference)
_VALUES = {"a": (31.0, 26.0, 30.0, 25.0), "m": (13.0, 10.0, 12.0, 10.0),
           "c": (7.0, 10.0, 8.0, 10.0)}


def _runs(flag: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], None
    for k, value in enumerate(flag):
        if value and start is None:
            start = k
        if not value and start is not None:
            out.append((start, k - 1))
            start = None
    if start is not None:
        out.append((start, len(flag) - 1))
    return out


def make_side(side: str, cells: tuple[CellSpec, ...], *, last: int, run_id: str, domain: str,
              first: int = 0, min_days: int | None = None, max_gap_days: int | None = None,
              missing_policy: str | None = None, mode: str = "retrospective") -> Side:
    """One mask (1 x n cells) and ONE catalog of one side, written from day lists.

    ``side`` is ``a`` (AHW, ``perkins2013`` TX90), ``m`` (MHW, ``hobday``) or ``c`` (MCS, lower
    tail). The mask covers days ``first..last``; ``min_days`` overrides the persistence of the
    profile. Catalog rows go by (cell, start); event ids are 1..n in that order.
    """
    n_days, n = last - first + 1, len(cells)
    shape = (n_days, 1, n)
    exc, mem = np.zeros(shape, bool), np.zeros(shape, bool)
    hot, cold, threshold, reference = _VALUES[side]
    temp = np.full(shape, cold)
    reason = np.zeros(shape, np.uint8)
    dom = np.ones((1, n), bool)
    for c, cell in enumerate(cells):
        def mark(runs_) -> np.ndarray:
            return flags(n_days, *(d - first for s, e in runs_ for d in days(s, e)))

        exc[:, 0, c] = mark((*cell.runs, *cell.candidates))
        mem[:, 0, c] = mark(cell.runs if cell.mem_runs is None else cell.mem_runs)
        temp[:, 0, c] = np.where(exc[:, 0, c], hot, cold)
        for d in (*cell.invalid, *cell.inf_at):
            temp[d - first, 0, c] = np.inf if d in cell.inf_at else np.nan
            reason[d - first, 0, c] = MISSING_DATA
        if cell.outside_domain:
            temp[:, 0, c] = np.nan
            reason[:, 0, c] = OUTSIDE_DOMAIN
            dom[0, c] = False
    overrides = {"min_duration_days": min_days or (3 if side == "a" else 5)}
    if max_gap_days is not None:
        overrides["max_gap_days"] = max_gap_days
    if missing_policy is not None:
        overrides["missing_policy"] = missing_policy
    # monitoring needs a baseline that ends before the first day of the mask
    ref = {"reference_period": ("1970-01-01", "1999-12-30")} if mode == "monitoring" else {}
    if side == "a":
        definition, base = perkins2013("max", **overrides), ahw_baseline(**ref)
    else:
        if side == "c":
            overrides.update(phenomenon="mcs", tail="lower", comparator="<", percentile=10.0,
                             category_scheme=None)
        definition, base = hobday(**overrides), baseline(**ref)
    spec = grid(support="surface", topology="structured", spatial_dims=("y", "x"),
                coords=xhw.CoordRoles(lat="lat", lon="lon"),
                cell_measure=xhw.CellMeasure(kind="unit"), domain=domain)
    times = (ORIGIN + np.arange(first, last + 1)).astype("datetime64[ns]")
    coords = {"lat": (("y", "x"), np.array([[c.lat for c in cells]])),
              "lon": (("y", "x"), np.array([[c.lon for c in cells]]))}
    ds = mask_dataset(times, ("time", "y", "x"), temp, threshold, reference, exc, mem,
                      mem & ~exc, reason, definition.variable, coords,
                      {"domain_mask": (("y", "x"), dom)})
    mask = xhw.XMask.from_dataset(ds, grid=spec, definition=definition, baseline=base,
                                  provenance=provenance(run_id))
    rows, drawn, count = [], {}, 0
    for c, cell in enumerate(cells):
        valid = reason[:, 0, c] == 0
        found = [(s, e, True) for s, e in _runs(mem[:, 0, c])]
        if mode == "monitoring":
            found += [(s, e, False) for s, e in _runs(exc[:, 0, c] & ~mem[:, 0, c])]
        found.sort()
        labels = cell.labels if cell.labels is not None else tuple(
            f"{'A' if side == 'a' else 'M'}{count + k + 1}" for k in range(len(found)))
        assert len(labels) == len(found), f"{run_id}: {len(labels)} labels, {len(found)} events"
        count += len(found)
        for (s, e, qualified), label in zip(found, labels):
            why = 0
            if s == 0:
                why |= 1                      # window_start
            elif not valid[s - 1]:
                why |= 4                      # missing_data
            left = why != 0
            if e == n_days - 1:
                why |= 2                      # window_end
            elif not valid[e + 1]:
                why |= 4
            right = e == n_days - 1 or not valid[e + 1]
            ex, gap = exc[s:e + 1, 0, c], (mem & ~exc)[s:e + 1, 0, c]
            rows.append(((0, c), s, e, e - s + 1, int(ex.sum()), int(gap.sum()), left, right,
                         why, qualified, False))
            drawn[label] = (cell.name, s + first, e + first)
    return Side(Fixture(mask, catalog(mask, rows, mode=mode)),
                {(0, c): cell.name for c, cell in enumerate(cells)}, drawn)


def _build_pairs(a: Side, m: Side, **kw):
    """The real coastal table (public API); the oracle only reads which pairs exist."""
    return xhw.build_nearest_sea_pairs(a.fixture.mask, m.fixture.mask,
                                       max_distance_km=MAX_DISTANCE_KM, **kw)


def coupling_spec(case: CouplingCase) -> xhw.CouplingSpec:
    """The ``CouplingSpec`` for cell events (``event_first``, with S explicit)."""
    par = case.params
    spatial = (() if case.rule == SAME_SUPPORT else
               (("pairs_table", case.pairs.checksum), ("max_distance_km", MAX_DISTANCE_KM)))
    return xhw.CouplingSpec(
        strategy="event_first",
        phenomena=("ahw", case.marine.mask.definition.phenomenon), spatial_rule=case.rule,
        spatial_params=spatial, lag_window_days=par.lag_window, membership_basis=par.basis,
        min_phase_days=par.min_phase_days, matching="many_to_many",
        max_separation_days=par.max_separation_days)


def analysis_window(case: CouplingCase) -> tuple[np.datetime64, np.datetime64]:
    """W as two inclusive time stamps of the masks."""
    w0, w1 = case.params.window
    return tuple((ORIGIN + np.timedelta64(d, "D")).astype("datetime64[ns]") for d in (w0, w1))


_SIDE_KEYS = ("min_days", "max_gap_days", "missing_policy", "mode")


def _pair(name: str, a_runs, m_runs, expected: Expected, *, last: int, S: int = 10,
          lag=(-10, 10), basis: str = "event_membership", min_phase: int = 1, first: int = 0,
          window=None, a=None, m=None, mcs: bool = False, mode: str = "retrospective",
          note: str = "") -> CouplingCase:
    """A one-unit ``same_support`` case: one AHW cell (air over ocean) and one marine cell with
    the same centre. ``a``/``m`` hold cell keywords (``invalid``, ``candidates``...) and side
    keywords (``min_days``, ``max_gap_days``, ``missing_policy``)."""
    sides = []
    for key, runs, extra, domain in (("a", a_runs, a, "air_over_ocean"),
                                     ("c" if mcs else "m", m_runs, m, "ocean")):
        extra = dict(extra or {})
        side_kw = {k: extra.pop(k) for k in _SIDE_KEYS if k in extra}
        side_kw.setdefault("mode", mode)
        sides.append(make_side(key, (CellSpec("u", runs, **extra),), last=last, first=first,
                               run_id=f"{name}-{'ahw' if key == 'a' else 'mhw'}",
                               domain=domain, **side_kw))
    return CouplingCase(name, SAME_SUPPORT, sides[0], sides[1],
                        Params(S, lag, basis, window or (first, last), min_phase), expected,
                        note=note)


def _edge(**kw) -> EdgeExp:
    return EdgeExp(**kw)


# --- F1. Precedence and inclusive limit -----------------------------------------
#
#   day:  0 1 2 3 4 5 6 7 8 9 10 11
#   AHW:  . A A A . . . . . . .  .      A1 1-3
#   MHW:  . . . . . M M M M M M  .      M1 5-10, same unit

def case_f1(tag: str, S: int, lag=(-10, 10)) -> CouplingCase:
    edge = _edge(kind=A_PRECEDES_M, subtype=None, lag=4, lag_in_window=lag[0] <= 4 <= lag[1],
                 separation=1, i=0, u=9, contact=(), witnesses=wit("u", 3, 5),
                 frac_a=(0, 3), frac_m=(0, 6))
    edges = {("A1", "M1"): edge} if S >= 1 else {}
    # S = 0: a separation of 1 day is above the limit; the whole horizon was observed
    isolated = {} if S >= 1 else {"A1": NO_PARTNER, "M1": NO_PARTNER}
    return _pair(f"f1-{tag}", ((1, 3),), ((5, 10),), Expected(edges, isolated), last=11, S=S,
                 lag=lag, note="separation 1 day, lag +4 is only an attribute (lag_in_window)")


def case_f1_foreign_unit() -> CouplingCase:
    """The same days, but the sea cell is 1 degree (~111 km) from the land cell: the coastal
    table (50 km) has no pair, so neither event has a unit (no_support), not "no partner"."""
    name = "f1-foreign-unit"
    a = make_side("a", (CellSpec("L", ((1, 3),), lat=0.0, lon=0.0),), last=11,
                  run_id=f"{name}-ahw", domain="air_over_land")
    m = make_side("m", (CellSpec("O", ((5, 10),), lat=0.0, lon=1.0),), last=11,
                  run_id=f"{name}-mhw", domain="ocean")
    return CouplingCase(name, COASTAL_PAIRS, a, m,
                        Params(1, (-10, 10), "event_membership", (0, 11)),
                        Expected({}, {"A1": NO_SUPPORT, "M1": NO_SUPPORT}),
                        pairs=_build_pairs(a, m))


#   A1 has its whole search horizon inside the source:
#   day:  0 1 2 3 4 5 6 7 8 9 10 11 12 13
#   AHW:  . . A A A ? . . . . .  .  .  .      A1 2-4; day 5 without data -> right censored
#   MHW:  . . . . . . . M M M M  M  .  .      M1 7-11; S = 1
#   observed separation 7 - 4 - 1 = 2 > S, but A1 may end on 5 (feasible separation 1): pending.
#   Both nodes stay undetermined: A1 has its own end open for lack of data, and day 5 (without
#   data) is a possible contrary end in the horizon [5, 6] of M1.
#   Control known: day 5 observed absent, A1 ends on 4 for sure: separation 2 > 1, discard.
#   Control bounded: day 5 invalid but day 6 valid and absent, M1 8-12 (source to day 14): A1
#   ends on 5 at most, minimum separation 8 - 5 - 1 = 2 > 1: no edge (a censored end stops at
#   the first valid day).

def case_f1_censored_end(tag: str) -> CouplingCase:
    m_runs, last, invalid = ((7, 11),), 13, (5,)
    if tag == "censored":
        edge = _edge(kind=A_PRECEDES_M, subtype=None, lag=5, lag_in_window=True, separation=2,
                     i=0, u=8, contact=(), witnesses=wit("u", 4, 7), frac_a=(0, 3),
                     frac_m=(0, 5), status=PENDING, reasons=("first_end_censored",),
                     provisional=True)
        expected = Expected({("A1", "M1"): edge}, {},
                            unaccepted={"A1": UNDETERMINED, "M1": UNDETERMINED})
    elif tag == "known":
        expected, invalid = Expected({}, {"A1": NO_PARTNER, "M1": NO_PARTNER}), ()
    else:
        m_runs, last = ((8, 12),), 14
        expected = Expected({}, {"A1": UNDETERMINED, "M1": NO_PARTNER})
    return _pair(f"f1-{tag}-end", ((2, 4),), m_runs, expected, last=last, S=1,
                 a={"invalid": invalid},
                 note="A censored end moves only across the unobservable days next to it")


# --- F2. Opposite direction and one common day -----------------------------
#
#   day:  0 1 2 3 4 5 6 7 8 9
#   MHW:  . M M M M M . . . .       M1 1-5
#   AHW:  . . . . . . A A A .       A1 6-8        -> m_precedes_a, separation 0
#   variant A 5-7: day 5 is common -> partial concurrence

def case_f2_precedence(mcs: bool = False) -> CouplingCase:
    edge = _edge(kind=M_PRECEDES_A, subtype=None, lag=-5, lag_in_window=True, separation=0,
                 i=0, u=8, contact=(), witnesses=wit("u", 5, 6), frac_a=(0, 3), frac_m=(0, 5))
    return _pair("f2-mcs" if mcs else "f2-precedence", ((6, 8),), ((1, 5),),
                 Expected({("A1", "M1"): edge}, {}), last=9, mcs=mcs)


def case_f2_one_common_day(min_phase: int) -> CouplingCase:
    phases = (("u", 5, 5, ELIGIBLE),) if min_phase == 1 else ()
    edge = _edge(kind=CONCURRENT, subtype="partial", lag=-4, lag_in_window=True, separation=None,
                 i=1, u=7, contact=(5,), witnesses=wit("u", 5), frac_a=(1, 3), frac_m=(1, 5),
                 phases=phases)
    return _pair(f"f2-common-day-min{min_phase}", ((5, 7),), ((1, 5),),
                 Expected({("A1", "M1"): edge}, {}), last=9, min_phase=min_phase,
                 note="a minimum phase of 2 days leaves the edge (1 witness day) and no phase")


# --- F3. Real many-to-many -------------------------------------------------------
#
#   ONE AHW mask and catalog with two land cells, ONE MHW mask and catalog with two sea cells:
#   L1 (0, -0.1) and L2 (0, +0.1) on land; O1 (-0.1, 0) and O2 (+0.1, 0) at sea. Each land cell
#   is at the same distance (~15.7 km) from both sea cells, so build_nearest_sea_pairs with
#   ties="all" gives the four pairs (L1,O1) (L1,O2) (L2,O1) (L2,O2).
#   day:   0 1 2 3 4 5 6 7 8 9
#   A1@L1: . . A A A . . . . .      A1 2-4
#   A2@L2: . . . . . A A A . .      A2 5-7
#   M1@O1: . M M M M M . . . .      M1 1-5
#   M2@O2: . . . . M M M M M .      M2 4-8

def case_f3() -> CouplingCase:
    a = make_side("a", (CellSpec("L1", ((2, 4),), labels=("A1",), lat=0.0, lon=-0.1),
                        CellSpec("L2", ((5, 7),), labels=("A2",), lat=0.0, lon=0.1)),
                  last=9, run_id="f3-ahw", domain="air_over_land")
    m = make_side("m", (CellSpec("O1", ((1, 5),), labels=("M1",), lat=-0.1, lon=0.0),
                        CellSpec("O2", ((4, 8),), labels=("M2",), lat=0.1, lon=0.0)),
                  last=9, run_id="f3-mhw", domain="ocean")

    def edge(unit, subtype, lag, contact, i, u, frac_a, frac_m):
        return _edge(kind=CONCURRENT, subtype=subtype, lag=lag, lag_in_window=True,
                     separation=None, i=i, u=u, contact=contact, witnesses=wit(unit, *contact),
                     frac_a=frac_a, frac_m=frac_m,
                     phases=((unit, contact[0], contact[-1], ELIGIBLE),))

    edges = {
        ("A1", "M1"): edge("L1-O1", "a_in_m", -1, (2, 3, 4), 3, 5, (3, 3), (3, 5)),
        ("A1", "M2"): edge("L1-O2", "partial", 2, (4,), 1, 7, (1, 3), (1, 5)),
        ("A2", "M1"): edge("L2-O1", "partial", -4, (5,), 1, 7, (1, 3), (1, 5)),
        ("A2", "M2"): edge("L2-O2", "a_in_m", -1, (5, 6, 7), 3, 5, (3, 3), (3, 5)),
    }
    expected = Expected(
        edges, {}, degrees={"A1": 2, "A2": 2, "M1": 2, "M2": 2}, n_components=1,
        totals={"sum_contact_days": 8, "union_a_cell_days": 6, "union_m_cell_days": 8})
    return CouplingCase("f3-many-to-many", COASTAL_PAIRS, a, m,
                        Params(10, (-10, 10), "event_membership", (0, 9)), expected,
                        pairs=_build_pairs(a, m, ties="all"),
                        note="contacts {2,3,4} {4} {5} {5,6,7}: 8 days by edge, 3 + 3 cell-days "
                             "of air")


# --- F4. Containment in both directions and equality -------------------------------------
#
#   day:    0 1 2 3 4 5 6 7 8 9 10 11
#   MHW:    . M M M M M M M M M M  .       M1 1-10
#   AHW:    . . . . A A A . . . .  .       A1 4-6        -> a_in_m, lag -3
#   inverse: AHW 1-10 and MHW 4-6 (3-day synthetic marine profile)  -> m_in_a, lag +3
#   equal:   both 4-8 -> equal_interval, lag 0
#   narrow lag [-1, +1]: the edge stays and the phase link retains the not_eligible flag

def case_f4(tag: str) -> CouplingCase:
    if tag in ("a-in-m", "narrow-lag"):
        lag = (-1, 1) if tag == "narrow-lag" else (-10, 10)
        inside = lag[0] <= -3 <= lag[1]
        edge = _edge(kind=CONCURRENT, subtype="a_in_m", lag=-3, lag_in_window=inside,
                     separation=None, i=3, u=10, contact=(4, 5, 6), witnesses=wit("u", 4, 5, 6),
                     frac_a=(3, 3), frac_m=(3, 10),
                     phases=(("u", 4, 6, ELIGIBLE if inside else NOT_ELIGIBLE),))
        return _pair(f"f4-{tag}", ((4, 6),), ((1, 10),), Expected({("A1", "M1"): edge}, {}),
                     last=11, lag=lag)
    if tag == "m-in-a":
        edge = _edge(kind=CONCURRENT, subtype="m_in_a", lag=3, lag_in_window=True,
                     separation=None, i=3, u=10, contact=(4, 5, 6), witnesses=wit("u", 4, 5, 6),
                     frac_a=(3, 10), frac_m=(3, 3), phases=(("u", 4, 6, ELIGIBLE),))
        return _pair("f4-m-in-a", ((1, 10),), ((4, 6),), Expected({("A1", "M1"): edge}, {}),
                     last=11, m={"min_days": 3})
    edge = _edge(kind=CONCURRENT, subtype="equal_interval", lag=0, lag_in_window=True,
                 separation=None, i=5, u=5, contact=rng(4, 8), witnesses=wit("u", *rng(4, 8)),
                 frac_a=(5, 5), frac_m=(5, 5), phases=(("u", 4, 8, ELIGIBLE),))
    return _pair("f4-equal", ((4, 8),), ((4, 8),), Expected({("A1", "M1"): edge}, {}), last=11)


# --- F5. Censored start and clipped window -----------------------------------------------
#
#   censored: the masks start on day 1, so M1 (1-10) touches the window start: left_censored
#   day:   1 2 3 4 5 6 7 8 9 10 11
#   MHW:   M M M M M M M M M M  .        M1 1-10 (start unknown), W = 4-6, [L,H] = [-3,-3]
#   AHW:   . . . A A A . . . .  .        A1 4-6
#   not censored: masks from day 0 (observed absent), M1 starts on 1 for sure
#   M1 starts on day 1 or earlier and ends on 10: it contains A1 for sure (subtype a_in_m).

def case_f5(censored: bool) -> CouplingCase:
    edge = _edge(kind=CONCURRENT, subtype="a_in_m", lag=-3,
                 lag_in_window=None if censored else True, separation=None, i=3, u=3,
                 contact=(4, 5, 6), witnesses=wit("u", 4, 5, 6),
                 frac_a=(3, 3), frac_m=(3, 3),
                 phases=(("u", 4, 6, PENDING_LAG if censored else ELIGIBLE),),
                 provisional=censored)
    return _pair("f5-censored" if censored else "f5-known", ((4, 6),), ((1, 10),),
                 Expected({("A1", "M1"): edge}, {}), last=11, first=1 if censored else 0,
                 window=(4, 6), lag=(-3, -3),
                 note="the start of M stays 1 (original date), W only limits contact and measures")


#   Equal observed intervals 4-8, A left censored (day 3 without data).
#   day:   0 1 2 3 4 5 6 7 8 9 10
#   AHW:   . . . ? A A A A A .  .        A1 4-8, may start on 3 -> M inside A, or equal
#   MHW:   . . . . M M M M M .  .        M1 4-8, start and end known
#   subtype undetermined; lag 0 not exact; the concurrence is accepted.

def case_f5_equal_a_censored() -> CouplingCase:
    edge = _edge(kind=CONCURRENT, subtype="undetermined", lag=0, lag_in_window=None,
                 separation=None, i=5, u=5, contact=rng(4, 8), witnesses=wit("u", *rng(4, 8)),
                 frac_a=(5, 5), frac_m=(5, 5), phases=(("u", 4, 8, PENDING_LAG),),
                 provisional=True)
    return _pair("f5-equal-a-censored", ((4, 8),), ((4, 8),),
                 Expected({("A1", "M1"): edge}, {}), last=10, a={"invalid": (3,)})


# --- F6. Candidate and open end, monitoring ------------------------------------------
#
#   day:    0 1 2 3 4 5 6 7 8 9 10
#   AHW:    . . A A A . . . . . .       A1 2-4 known
#   MHW:    . . . . . M M M M M .       M starts on 5; minimum 5 days
#   cut 7:  M 5-7 is a candidate (3 days, no membership): no edge, no witness, no fraction;
#           both nodes pending (the candidate lies in the horizon [0, 6] of A1)
#   cut 9:  M 5-9 qualified, end censored (window end): edge accepted, extent provisional
#   cut 10: day 10 observed absent, M closes on 9 (not censored): extent closed
#   S = 1 here (it was 10). Control cut7-s10: with S = 10 the horizons of A1, [-9, 15], and of
#   the candidate M, [5 - 10 - 1, 7 + 10 + 1] = [-6, 18], start before the source (day 0): both
#   nodes undetermined, which prevails over the candidate.
#   Variant cut7-exceedance: the same prefix under basis exceedance: still no edge, both pending.

def _f6(name: str, cut: int, m_runs, *, a_runs=((2, 4),), m_candidates=(), expected: Expected,
        a=None, m=None, S: int = 1, basis: str = "event_membership") -> CouplingCase:
    return _pair(name, a_runs, m_runs, expected, last=cut, S=S, mode="monitoring", a=a,
                 m={"candidates": m_candidates, **(m or {})}, basis=basis)


def _f6_edge(m_days: int, **kw) -> EdgeExp:
    fields = dict(kind=A_PRECEDES_M, subtype=None, lag=3, lag_in_window=True, separation=0, i=0,
                  u=3 + m_days, contact=(), witnesses=wit("u", 4, 5), frac_a=(0, 3),
                  frac_m=(0, m_days))
    fields.update(kw)
    return _edge(**fields)


def case_f6(tag: str) -> CouplingCase:
    if tag == "cut7":
        return _f6("f6-cut7", 7, (), m_candidates=((5, 7),),
                   expected=Expected({}, {"A1": PENDING, "M1": PENDING}))
    if tag == "cut7-s10":
        return _f6("f6-cut7-s10", 7, (), m_candidates=((5, 7),), S=10,
                   expected=Expected({}, {"A1": UNDETERMINED, "M1": UNDETERMINED}))
    if tag == "cut7-exceedance":
        return _f6("f6-cut7-exceedance", 7, (), m_candidates=((5, 7),), basis="exceedance",
                   expected=Expected({}, {"A1": PENDING, "M1": PENDING}))
    if tag == "cut9":
        return _f6("f6-cut9", 9, ((5, 9),),
                   expected=Expected({("A1", "M1"): _f6_edge(5, provisional=True)}, {}))
    if tag == "cut10":
        return _f6("f6-cut10", 10, ((5, 9),),
                   expected=Expected({("A1", "M1"): _f6_edge(5)}, {}))
    if tag == "candidate-in-horizon":
        # A1 3-5, S = 1; the horizon of A1 is [1, 7] and M is a candidate on day 7 (cut 7)
        return _f6("f6-candidate-in-horizon", 7, (), a_runs=((3, 5),), m_candidates=((7, 7),),
                   expected=Expected({}, {"A1": PENDING, "M1": PENDING}))
    if tag in ("candidate-past-flank", "candidate-at-cut6"):
        # A1 3-5, S = 0, horizon [2, 6]. M is a candidate on day 6.
        # past-flank: prefix to day 12 and day 7 without data: the candidate can no longer be
        # resolved by waiting -> both undetermined. at-cut6: the prefix ends on day 6, the
        # candidate touches the cut (the future of the prefix) -> both pending.
        past = tag == "candidate-past-flank"
        state = UNDETERMINED if past else PENDING
        return _f6(f"f6-{tag}", 12 if past else 6, (), a_runs=((3, 5),), m_candidates=((6, 6),),
                   S=0, m={"invalid": (7,)} if past else None,
                   expected=Expected({}, {"A1": state, "M1": state}))
    if tag == "a-end-censored":
        # day 5 without data in A: A1 ends on 4 with an invalid neighbour -> right censored
        # day 5 has no joint data: the observed fraction of M loses its day 5 (4 active days)
        # both nodes undetermined: A1 has its own end open; day 5 is unknown in the horizon of M1
        edge = _f6_edge(5, status=PENDING, reasons=("first_end_censored",),
                        observed=((0, 3), (0, 4)), provisional=True)
        return _f6("f6-a-end-censored", 10, ((5, 9),), a={"invalid": (5,)},
                   expected=Expected({("A1", "M1"): edge}, {},
                                     unaccepted={"A1": UNDETERMINED, "M1": UNDETERMINED}))
    # m-start-censored: day 4 without data in M -> M1 starts on 5 with an invalid neighbour
    # day 4 has no joint data: the observed fraction of A loses its day 4 (2 active days)
    # both nodes undetermined: M1 has its own start open; day 4 is unknown in the horizon of A1
    edge = _f6_edge(5, status=PENDING, reasons=("second_start_censored",), lag_in_window=None,
                    observed=((0, 2), (0, 5)), provisional=True)
    return _f6("f6-m-start-censored", 10, ((5, 9),), m={"invalid": (4,)},
               expected=Expected({("A1", "M1"): edge}, {},
                                 unaccepted={"A1": UNDETERMINED, "M1": UNDETERMINED}))


# --- F7. Missing data and absence -----------------------------------------------
#
#   day:  0 1 2 3 4 5 6 7 8 9
#   AHW:  . . . A A A . . . .      A1 3-5 in u; S = 1, [L,H] = [2,4]; M has no events
#   horizon of A1 on the marine side: days 3-5 (concurrence), contrary starts in [6,7]
#   (end + 1 .. end + S + 1) and contrary ends in [1,2] (start - S - 1 .. start - 1).
#   The marine profile lasts one day, so an unobserved day could hide an event.
#   own-end-open: day 6 without data in A, so A1 may go on (its own end is open).

_F7_UNKNOWN = {"unknown-day4": (4,), "all-observed": (), "last-start-day7": (7,),
               "beyond-horizon-day8": (8,), "contrary-end-day2": (2,), "first-end-day1": (1,),
               "before-horizon-day0": (0,), "own-end-open": ()}
_F7_STATE = {"unknown-day4": UNDETERMINED, "all-observed": NO_PARTNER,
             "last-start-day7": UNDETERMINED, "beyond-horizon-day8": NO_PARTNER,
             "contrary-end-day2": UNDETERMINED, "first-end-day1": UNDETERMINED,
             "before-horizon-day0": NO_PARTNER, "outside-domain": NO_SUPPORT,
             "inf-day4": UNDETERMINED, "own-end-open": UNDETERMINED}


def case_f7(tag: str) -> CouplingCase:
    m = {"min_days": 1, "max_gap_days": 0}
    if tag == "outside-domain":
        m["outside_domain"] = True
    elif tag == "inf-day4":
        m["inf_at"] = (4,)         # +inf instead of NaN in the source: still missing
    else:
        m["invalid"] = _F7_UNKNOWN[tag]
    a = {"invalid": (6,)} if tag == "own-end-open" else None
    return _pair(f"f7-{tag}", ((3, 5),), (), Expected({}, {"A1": _F7_STATE[tag]}), last=9, S=1,
                 lag=(2, 4), a=a, m=m)


#   The horizon of A1 3-5 with S = 1 ends on day 7. M has no events:
#   cut6-monitoring:    monitoring prefix to day 6 (W = 0-6); only day 7 is missing and it is
#                       the future of the prefix -> pending.
#   cut6-retrospective: the same source closed on day 6: day 7 lies beyond it -> undetermined.
#   cut7-observed:      monitoring prefix to day 7, all observed without events -> no_partner.
#   fixed-window:       monitoring prefix to day 7, fixed W = 0-5 and S = 2: horizon [0, 8]; days
#                       6-7 are outside W although observed -> undetermined, not pending.

def case_f7_horizon(tag: str) -> CouplingCase:
    mode = "retrospective" if tag == "cut6-retrospective" else "monitoring"
    last = 6 if tag.startswith("cut6") else 7
    S, window = (2, (0, 5)) if tag == "fixed-window" else (1, None)
    state = {"cut6-monitoring": PENDING, "cut6-retrospective": UNDETERMINED,
             "cut7-observed": NO_PARTNER, "fixed-window": UNDETERMINED}[tag]
    return _pair(f"f7-{tag}", ((3, 5),), (), Expected({}, {"A1": state}), last=last, S=S,
                 mode=mode, window=window)


#   Open qualification context in retrospective mode, A1 3-5, S = 1, horizon [1, 7]:
#   day:  1 2 3 4 5 6 7 8 9
#   MHW:  . . . . . . x ? .      exceedance on day 7 only, no catalog row (5-day profile)
#   context-open:   W = 1-7 and day 8 without data: the run may still qualify -> undetermined
#   context-closed: W = 1-8 and day 8 observed absent: closed by valid absences -> no_partner

def case_f7_context(tag: str) -> CouplingCase:
    open_ = tag == "context-open"
    return _pair(f"f7-{tag}", ((3, 5),), (),
                 Expected({}, {"A1": UNDETERMINED if open_ else NO_PARTNER}), last=9, S=1,
                 window=(1, 7) if open_ else (1, 8),
                 m={"candidates": ((7, 7),), "invalid": (8,) if open_ else ()})


# --- F8. Two phases of the same parents ----------------------------------------------
#
#   day:    0 1 2 3 4 5 6 7 8 9 10 11 12 13
#   MHW exc . x x x x x . . x x x  x  x  .     M1 1-12, days 6,7 joined gap (after qualifying)
#   AHW:    . . . . A A A A A A .  .  .  .     A1 4-9
#   membership: D = 4-9, one phase | exceedance: D = {4,5,8,9}, two phases
#   variant: day 6 of the gap has no data (policy as_non_exceedance)

def case_f8(tag: str) -> CouplingCase:
    m = {"mem_runs": ((1, 12),)}
    common = dict(kind=CONCURRENT, subtype="a_in_m", lag=-3, lag_in_window=True, separation=None,
                  i=6, u=12)
    if tag == "exceedance":
        edge = _edge(contact=(4, 5, 8, 9), witnesses=wit("u", 4, 5, 8, 9), frac_a=(4, 6),
                     frac_m=(4, 10), phases=(("u", 4, 5, ELIGIBLE), ("u", 8, 9, ELIGIBLE)),
                     **common)
    else:
        extra = {}
        if tag == "invalid-gap-day":
            m.update(invalid=(6,), missing_policy="as_non_exceedance")
            extra = dict(unobserved=(6,), observed=((5, 5), (5, 11)))
        edge = _edge(contact=rng(4, 9), witnesses=wit("u", *rng(4, 9)), frac_a=(6, 6),
                     frac_m=(6, 12), phases=(("u", 4, 9, ELIGIBLE),), **extra, **common)
    return _pair(f"f8-{tag}", ((4, 9),), ((1, 5), (8, 12)), Expected({("A1", "M1"): edge}, {}),
                 last=13, basis="exceedance" if tag == "exceedance" else "event_membership", m=m)


    #   Own joined gap without data during the overlap, S = 0:
#   day:    0 1 2 3 4 5 6 7 8 9 10 11 12 13 14
#   AHW exc . . x x x x ? ? x x x  x  .  .  .     A1 2-11, days 6-7 joined gap without data
#   MHW:    . . . . . . M M . . .  .  .  .  .     M1 6-7 (2-day profile), valid
#   exceedance: no witness, and the state of A on 6-7 is unknown: both nodes undetermined
#   membership: A is present on 6-7 by membership: two witnesses with no valid A data
#   mirror (exceedance): M1 1-12 with a joined gap 6-7 without data, A1 6-7: both undetermined

def case_f8_own_gap(tag: str) -> CouplingCase:
    if tag == "mirror":
        return _pair("f8-own-gap-mirror", ((6, 7),), ((1, 5), (8, 12)),
                     Expected({}, {"A1": UNDETERMINED, "M1": UNDETERMINED}), last=14, S=0,
                     basis="exceedance", a={"min_days": 2},
                     m={"mem_runs": ((1, 12),), "invalid": (6, 7),
                        "missing_policy": "as_non_exceedance"})
    a = {"mem_runs": ((2, 11),), "invalid": (6, 7), "max_gap_days": 2}
    if tag == "exceedance":
        expected = Expected({}, {"A1": UNDETERMINED, "M1": UNDETERMINED})
    else:
        edge = _edge(kind=CONCURRENT, subtype="m_in_a", lag=4, lag_in_window=True,
                     separation=None, i=2, u=10, contact=(6, 7), witnesses=wit("u", 6, 7),
                     frac_a=(2, 10), frac_m=(2, 2), phases=(("u", 6, 7, ELIGIBLE),),
                     unobserved=(6, 7), observed=((0, 8), (0, 0)))
        expected = Expected({("A1", "M1"): edge}, {})
    return _pair(f"f8-own-gap-{tag}", ((2, 5), (8, 11)), ((6, 7),), expected, last=14, S=0,
                 basis=tag, a=a, m={"min_days": 2})


#   The contrary end of a pending precedence is a pending unit-day, S = 1:
#   day:  0 1 2 3 4 5 6 7 8 9 10 11 12 13
#   AHW:  . . . A A A . . . . .  .  .  .      A1 3-5, end known
#   MHW:  . . . . . . ? M M M M  M  .  .      M1 7-11, start censored (day 6 without data)
#   A1 -> M1 pending; for A1, day 6 is unknown and day 7 pending: undetermined prevails.

def case_f1_censored_start() -> CouplingCase:
    edge = _edge(kind=A_PRECEDES_M, subtype=None, lag=4, lag_in_window=None, separation=1, i=0,
                 u=8, contact=(), witnesses=wit("u", 5, 7), frac_a=(0, 3), frac_m=(0, 5),
                 status=PENDING, reasons=("second_start_censored",), provisional=True)
    return _pair("f1-censored-start", ((3, 5),), ((7, 11),),
                 Expected({("A1", "M1"): edge}, {},
                          unaccepted={"A1": UNDETERMINED, "M1": UNDETERMINED}),
                 last=13, S=1, m={"invalid": (6,)})


#   Cause of a qualification context, retrospective, A1 3-5, S = 0, horizon [2, 6]:
#   marine exceedance on day 6 only, without a catalog row.
#   flank-invalid: day 7 without data (W = whole axis) -> undetermined (context + unknown_day)
#   flank-window:  W = 0-6, day 7 valid but outside W -> undetermined (context + window_limit)

def case_f7_flank(tag: str) -> CouplingCase:
    invalid = tag == "flank-invalid"
    return _pair(f"f7-context-{tag}", ((3, 5),), (), Expected({}, {"A1": UNDETERMINED}),
                 last=9, S=0, window=None if invalid else (0, 6),
                 m={"candidates": ((6, 6),), "invalid": (7,) if invalid else ()})


CELL_CASES = {
    "f1-s1": lambda: case_f1("s1", 1),
    "f1-s0": lambda: case_f1("s0", 0),
    "f1-lag-window": lambda: case_f1("lag-window", 1, lag=(0, 2)),
    "f1-foreign-unit": case_f1_foreign_unit,
    **{f"f1-{tag}-end": (lambda t=tag: case_f1_censored_end(t)) for tag in (
        "censored", "known", "bounded")},
    "f2-precedence": case_f2_precedence,
    "f2-mcs": lambda: case_f2_precedence(mcs=True),
    "f2-common-day-min1": lambda: case_f2_one_common_day(1),
    "f2-common-day-min2": lambda: case_f2_one_common_day(2),
    "f3": case_f3,
    "f4-a-in-m": lambda: case_f4("a-in-m"),
    "f4-m-in-a": lambda: case_f4("m-in-a"),
    "f4-equal": lambda: case_f4("equal"),
    "f4-narrow-lag": lambda: case_f4("narrow-lag"),
    "f5-censored": lambda: case_f5(True),
    "f5-known": lambda: case_f5(False),
    "f5-equal-a-censored": case_f5_equal_a_censored,
    **{f"f6-{tag}": (lambda t=tag: case_f6(t)) for tag in (
        "cut7", "cut7-s10", "cut7-exceedance", "cut9", "cut10", "candidate-in-horizon",
        "candidate-past-flank", "candidate-at-cut6",
        "a-end-censored", "m-start-censored")},
    **{f"f7-{tag}": (lambda t=tag: case_f7(t)) for tag in _F7_STATE},
    **{f"f7-{tag}": (lambda t=tag: case_f7_horizon(t)) for tag in (
        "cut6-monitoring", "cut6-retrospective", "cut7-observed", "fixed-window")},
    **{f"f7-{tag}": (lambda t=tag: case_f7_context(t)) for tag in (
        "context-open", "context-closed")},
    "f8-membership": lambda: case_f8("membership"),
    "f8-exceedance": lambda: case_f8("exceedance"),
    "f8-invalid-gap-day": lambda: case_f8("invalid-gap-day"),
    **{f"f8-own-gap-{tag}": (lambda t=tag: case_f8_own_gap(t)) for tag in (
        "exceedance", "event_membership", "mirror")},
    "f1-censored-start": case_f1_censored_start,
    **{f"f7-context-{tag}": (lambda t=tag: case_f7_flank(t)) for tag in (
        "flank-invalid", "flank-window")},
}


# --- F9. Tracked event that moves ----------------------------------------------

class Patch(NamedTuple):
    """A cell a tracked event occupies on one day. ``thermal`` is False for a cell added only by
    morphology (it connects the object but is no thermal evidence)."""

    cell: str
    thermal: bool = True


@dataclass(frozen=True)
class Tracked:
    label: object                 # hashable key of the node
    start: int                    # calendar extent, bridged days included
    end: int
    members: dict                 # day -> tuple of Patch; a bridged day has none
    qualified: bool = True
    left_censored: bool = False
    right_censored: bool = False


@dataclass(frozen=True)
class TrackedCase:
    name: str
    a: tuple[Tracked, ...]
    m: tuple[Tracked, ...]
    params: Params
    edges: dict                    # (a_label, m_label) -> EdgeExp
    note: str = ""


def _members(spec: dict) -> dict:
    """``{day: "x"}`` or ``{day: "x,y"}``; ``!y`` marks a morphology-only cell."""
    out = {}
    for day, text in spec.items():
        cells = [c for c in text.split(",") if c]
        out[day] = tuple(Patch(c[1:], False) if c.startswith("!") else Patch(c) for c in cells)
    return out


#   cells x and y are neighbours with thermal evidence.
#   day:   1   2    3   4   5  6 ... 10
#   A1:   {x} {x,y} {y}  .   .                  A1 1-3 (moves from x to y)
#   M1:    .   .    .    .  {x}{x}...{x}         M1 5-10 starts in x   -> no edge
#   M1':   .   .    .    .  {y}{y}...{y}         M1 starts in y   -> edge A1 -> M1, lag +4,
#                                                  witnesses (3,y) and (5,y), separation 1
#   life footprints overlap in both, but precedence compares only the two end days.
#   two-units: A1 ends on {x,y} and M1 starts on {x,y}: two witness units, two rows each.

def _f9_params() -> Params:
    return Params(1, (-10, 10), "event_membership", (0, 12))


def case_f9(tag: str) -> TrackedCase:
    a_members = {1: "x", 2: "x,y", 3: "y"}
    a_end = 3
    m_cell = "x" if tag == "start-x" else "x,y" if tag == "two-units" else "y"
    m_start, m_end = 5, 10
    m_members = {d: m_cell for d in rng(m_start, m_end)}
    edges: dict = {}
    if tag == "morphology-only":
        a_members[3] = "!y"
    if tag == "bridge-day":
        a_members, a_end = {1: "x", 2: "x", 3: "", 4: "x"}, 4
        m_start, m_end, m_members = 3, 3, {3: "x"}
    if tag == "two-units":
        a_members[3] = "x,y"
    if tag in ("start-y", "two-units"):
        units = ("x", "y") if tag == "two-units" else ("y",)
        edges[("A1", "M1")] = _edge(
            kind=A_PRECEDES_M, subtype=None, lag=4, lag_in_window=True, separation=1, i=0, u=9,
            contact=(), witnesses=tuple(sorted((d, u) for u in units for d in (3, 5))),
            frac_a=(0, 3), frac_m=(0, 6))
    a = Tracked("A1", 1, a_end, _members(a_members))
    m = Tracked("M1", m_start, m_end, _members(m_members))
    return TrackedCase(f"f9-{tag}", (a,), (m,), _f9_params(), edges)


TRACKED_CASES = {f"f9-{t}": (lambda t=t: case_f9(t)) for t in (
    "start-x", "start-y", "morphology-only", "bridge-day", "two-units")}


# --- F10. Grid and column ------------------------------------------------------

class Piece(NamedTuple):
    """A piece of one side in a unit and day: ``measure`` in km2 (grid), m2 (air column) or m3
    (marine layers). ``status`` is active, inactive, unknown or outside (not evaluable: it leaves
    the denominator). ``event`` is the parent that owns an active piece. ``thickness`` in m."""

    side: str
    unit: str
    day: int
    event: str | None
    measure: int | Fraction
    status: str = "active"
    thickness: int | Fraction | None = None


@dataclass(frozen=True)
class AggEvent:
    label: str
    side: str
    start: int
    end: int


class AggExpected(NamedTuple):
    edges: dict                         # (a, m) -> EdgeExp
    isolated: dict | None
    contrib: dict                       # (a, m) -> (N_A, N_M or None): measure * day of the edge
    union: tuple | None                 # (union N_A, union N_M or None)
    states: dict                        # (side, unit, day) -> (state, f, coverage)


@dataclass(frozen=True)
class AggCase:
    name: str
    events: tuple[AggEvent, ...]
    pieces: tuple[Piece, ...]
    threshold: dict                     # side -> theta (grid) / phi (marine column)
    params: Params
    expected: AggExpected
    epsilon: Fraction = Fraction(0)
    z_extent: int | Fraction | None = None   # column: range of the marine layers (m)
    min_cover: Fraction | None = None   # column: minimum vertical coverage
    horizontal_area: int | None = None  # column: area of the column cell (m2)
    note: str = ""


_HALF = Fraction(1, 2)


def _agg_params(S: int = 1) -> Params:
    return Params(S, (-10, 10), "event_membership", (0, 9))


def _grid_edge(lag: int, a_day: int, unit: str = "j") -> EdgeExp:
    """Edge A (one active day, a_day=4) with M (days 3-5): a_in_m, one contact day on ``unit``."""
    return _edge(kind=CONCURRENT, subtype="a_in_m", lag=lag, lag_in_window=True, separation=None,
                 i=1, u=3, contact=(a_day,), witnesses=wit(unit, a_day), frac_a=(1, 1),
                 frac_m=(1, 3), phases=((unit, a_day, a_day, ELIGIBLE),))


def _m_cell_pieces(first: int, last: int, event: str = "M1", measure: int = 10,
                   unit: str = "j") -> list[Piece]:
    return [Piece("m", unit, d, event, measure) for d in range(first, last + 1)]


#   unit j: 10 km2 eligible of air (pieces of 3, 2 and 5 km2) and 10 km2 of sea; theta = 0.5.
#   day 4: A1 (3, active) + A2 (2, active) + 5 inactive -> f = 5/10 >= 0.5: present. M1 on 3-5.
#   Two edges (one per contributing parent), contributions 3 and 2 km2*day, union 5, one phase.
#   Variant unknown: the 5 km2 piece is unknown on day 4 -> the unit state is unknown, no witness.
#   Variant precedence: A1 3-4 and A2 3-3, M1 5-7; on day 4 the 2 km2 of A2 are gone: 3/10 < 0.5.
#   Variant two units: j (A1 5 of 10 km2, M1) and k (A2 10 of 10 km2, M2) both present on day 4:
#   two phases on the same day; each edge links only the phase of its own unit.

def case_f10_grid(tag: str) -> AggCase:
    events = (AggEvent("A1", "a", 4, 4), AggEvent("A2", "a", 4, 4), AggEvent("M1", "m", 3, 5))
    pieces = [Piece("a", "j", 4, "A1", 3), Piece("a", "j", 4, "A2", 2),
              Piece("a", "j", 4, None, 5, "inactive")] + _m_cell_pieces(3, 5)
    threshold = {"a": _HALF, "m": _HALF}
    if tag == "base":
        expected = AggExpected(
            {("A1", "M1"): _grid_edge(-1, 4), ("A2", "M1"): _grid_edge(-1, 4)}, {},
            contrib={("A1", "M1"): (3, None), ("A2", "M1"): (2, None)}, union=(5, None),
            states={("a", "j", 4): ("present", _HALF, None),
                    ("m", "j", 4): ("present", Fraction(1), None)})
        return AggCase("f10-grid-base", events, tuple(pieces), threshold, _agg_params(), expected)
    if tag == "unknown":
        pieces[2] = Piece("a", "j", 4, None, 5, "unknown")
        expected = AggExpected(
            {}, {"A1": UNDETERMINED, "A2": UNDETERMINED, "M1": UNDETERMINED}, contrib={},
            union=None, states={("a", "j", 4): ("unknown", None, None)})
        return AggCase("f10-grid-unknown", events, tuple(pieces), threshold, _agg_params(),
                       expected)
    if tag == "two-units":
        events = (AggEvent("A1", "a", 4, 4), AggEvent("A2", "a", 4, 4),
                  AggEvent("M1", "m", 3, 5), AggEvent("M2", "m", 3, 5))
        pieces = ([Piece("a", "j", 4, "A1", 5), Piece("a", "j", 4, None, 5, "inactive"),
                   Piece("a", "k", 4, "A2", 10)]
                  + _m_cell_pieces(3, 5) + _m_cell_pieces(3, 5, "M2", unit="k"))
        expected = AggExpected(
            {("A1", "M1"): _grid_edge(-1, 4), ("A2", "M2"): _grid_edge(-1, 4, "k")}, {},
            contrib={("A1", "M1"): (5, None), ("A2", "M2"): (10, None)}, union=(15, None),
            states={("a", "j", 4): ("present", _HALF, None),
                    ("a", "k", 4): ("present", Fraction(1), None)})
        return AggCase("f10-grid-two-units", events, tuple(pieces), threshold, _agg_params(),
                       expected)
    events = (AggEvent("A1", "a", 3, 4), AggEvent("A2", "a", 3, 3), AggEvent("M1", "m", 5, 7))
    pieces = [Piece("a", "j", 3, "A1", 3), Piece("a", "j", 3, "A2", 2),
              Piece("a", "j", 3, None, 5, "inactive"),
              Piece("a", "j", 4, "A1", 3), Piece("a", "j", 4, None, 2, "inactive"),
              Piece("a", "j", 4, None, 5, "inactive")] + _m_cell_pieces(5, 7)
    edge = _edge(kind=A_PRECEDES_M, subtype=None, lag=2, lag_in_window=True, separation=1, i=0,
                 u=4, contact=(), witnesses=((3, "j"), (5, "j")), frac_a=(0, 1), frac_m=(0, 3))
    expected = AggExpected(
        {("A2", "M1"): edge}, {"A1": NO_PARTNER}, contrib={}, union=None,
        states={("a", "j", 3): ("present", _HALF, None),
                ("a", "j", 4): ("absent", Fraction(3, 10), None)})
    return AggCase("f10-grid-precedence", events, tuple(pieces), threshold, _agg_params(),
                   expected)


#   column j of 100 m2, marine layers 0-5 m (inactive) and 5-20 m (active): weights 500 and 1500 m3.
#   f = 1500 / 2000 = 0.75 >= phi 0.5; coverage c = 20 / 20 = 1; the air is active over the column.
#   One contact: 100 m2*day of air and 1500 m3*day of sea.
#   Remapped air: two pieces of 50 m2 (A1, A2): two edges of 750 m3*day, union 1500.
#   Low coverage: only the 5 m layer is evaluable (c = 0.25 < 0.5): the column is out of the
#   domain on that day (state "outside", coverage kept), so both events have no support.
#   Fractional volume: column of 2 m2, one active layer of 3/2 m (3 m3), air piece of 1 m2 of the
#   2 m2: the edge holds 3 * 1/2 = 3/2 m3*day and the union keeps 3/2 (not 1).

def _column_edge() -> EdgeExp:
    return _edge(kind=CONCURRENT, subtype="equal_interval", lag=0, lag_in_window=True,
                 separation=None, i=1, u=1, contact=(4,), witnesses=wit("j", 4), frac_a=(1, 1),
                 frac_m=(1, 1), phases=(("j", 4, 4, ELIGIBLE),))


def case_f10_column(tag: str) -> AggCase:
    marine = [Piece("m", "j", 4, None, 500, "inactive", 5),
              Piece("m", "j", 4, "M1", 1500, "active", 15)]
    air = [Piece("a", "j", 4, "A1", 100)]
    events = [AggEvent("A1", "a", 4, 4), AggEvent("M1", "m", 4, 4)]
    threshold = {"a": _HALF, "m": _HALF}
    extra = dict(z_extent=20, min_cover=_HALF, horizontal_area=100)
    sea_state = ("m", "j", 4)
    if tag == "base":
        expected = AggExpected(
            {("A1", "M1"): _column_edge()}, {}, contrib={("A1", "M1"): (100, 1500)},
            union=(100, 1500),
            states={("a", "j", 4): ("present", Fraction(1), None),
                    sea_state: ("present", Fraction(3, 4), Fraction(1))})
    elif tag == "remapped-air":
        air = [Piece("a", "j", 4, "A1", 50), Piece("a", "j", 4, "A2", 50)]
        events.insert(1, AggEvent("A2", "a", 4, 4))
        expected = AggExpected(
            {("A1", "M1"): _column_edge(), ("A2", "M1"): _column_edge()}, {},
            contrib={("A1", "M1"): (50, 750), ("A2", "M1"): (50, 750)}, union=(100, 1500),
            states={("a", "j", 4): ("present", Fraction(1), None)})
    elif tag == "fractional-volume":
        air = [Piece("a", "j", 4, "A1", 1), Piece("a", "j", 4, None, 1, "inactive")]
        marine = [Piece("m", "j", 4, "M1", 3, "active", Fraction(3, 2))]
        extra = dict(z_extent=Fraction(3, 2), min_cover=_HALF, horizontal_area=2)
        expected = AggExpected(
            {("A1", "M1"): _column_edge()}, {}, contrib={("A1", "M1"): (1, Fraction(3, 2))},
            union=(1, Fraction(3, 2)),
            states={("a", "j", 4): ("present", _HALF, None),
                    sea_state: ("present", Fraction(1), Fraction(1))})
    else:       # low-coverage
        marine = [Piece("m", "j", 4, "M1", 500, "active", 5),
                  Piece("m", "j", 4, None, 1500, "outside", 15)]
        expected = AggExpected({}, {"A1": NO_SUPPORT, "M1": NO_SUPPORT}, contrib={}, union=None,
                               states={sea_state: ("outside", None, Fraction(1, 4))})
    return AggCase(f"f10-column-{tag}", tuple(events), tuple(air + marine), threshold,
                   _agg_params(), expected, **extra)


AGG_CASES = {
    "f10-grid-base": lambda: case_f10_grid("base"),
    "f10-grid-unknown": lambda: case_f10_grid("unknown"),
    "f10-grid-precedence": lambda: case_f10_grid("precedence"),
    "f10-grid-two-units": lambda: case_f10_grid("two-units"),
    "f10-column-base": lambda: case_f10_column("base"),
    "f10-column-remapped-air": lambda: case_f10_column("remapped-air"),
    "f10-column-low-coverage": lambda: case_f10_column("low-coverage"),
    "f10-column-fractional-volume": lambda: case_f10_column("fractional-volume"),
}


# --- F10 with real objects --------------------------------------------------------------------
#
# The abstract F10 cases above stay as a separate oracle. Here every case is built with the
# public API: one XMask and one EventCatalog (``xhw.build_catalog``) per side on regular
# latitude-longitude grids with CF bounds, an ``OverlapTable`` (``xhw.build_overlap_table``) for
# ``coupling_grid`` and for the column over another grid, and a volume mask with CF depth
# bounds for ``column_projection``. The literals are written by hand: the areas are the analytic
# area of a latitude-longitude rectangle, ``R^2 * dlon * (sin lat1 - sin lat0)`` (``sphere``,
# below, R = 6371 km), compared with ``REAL_RTOL``/``REAL_ATOL`` (the table areas come from another
# evaluation order of the same formula). Units: km2 day for remapped air and the coupling grid,
# m2 day for air on a shared column grid, and m3 day for the marine voxels.
#
# Measures of an edge (a in source cell k, m), in its unit j:
#   jv(d) = all in-domain pieces of the air side valid and the marine side valid in j;
#   D_jv = contact days with jv; T_X = active days of the parent in W.
#   air:          N = a_kj |D_jv|        Q = a_kj |T_A & jv|        Q nat = A_k |T_A & valid_k|
#   grid marine:  N = a_kj |D_jv|        Q = E_j |T_M & jv|         Q nat = A_dst |T_M & valid_j|
#   common marine: N = w |D_jv|          Q = w |T_M & jv|          Q nat = V |T_M & valid_vox|
#   remapped marine: N = w a_kj/A_dst |D_jv|; Q = w E_j/A_dst |T_M & jv|
#   Q nat = V |T_M & valid_vox|. On a common grid, air uses a_kj = A_k = cell area in m2.
# Unions deduplicate: air by (piece, day); grid marine numerator by (piece, day) and
# denominator by (unit, day); column marine by (voxel, piece, day).

REAL_R_KM = 6371.0
REAL_RTOL, REAL_ATOL = 1e-12, 1e-9


def sphere(lat0: float, lat1: float, lon0: float, lon1: float) -> float:
    """Area (km2) of a latitude-longitude rectangle on the sphere of radius 6371 km."""
    return REAL_R_KM ** 2 * math.radians(lon1 - lon0) * (
        math.sin(math.radians(lat1)) - math.sin(math.radians(lat0)))


class GCell(NamedTuple):
    """One cell (surface: ``(iy, ix)``) or voxel (volume: ``(iz, iy, ix)``) of a real side: its
    event runs (exceedance = membership unless ``mem_runs``), their labels, exceedance runs with no
    catalog row (``loose``, shorter than the profile) and days without data (``invalid``)."""

    index: tuple
    runs: tuple = ()
    labels: tuple = ()
    mem_runs: tuple | None = None
    loose: tuple = ()
    invalid: tuple = ()


def _axis(edges) -> tuple[np.ndarray, np.ndarray]:
    edges = np.asarray(edges, float)
    return (edges[:-1] + edges[1:]) / 2, np.stack((edges[:-1], edges[1:]), 1)


def real_side(side: str, cells, *, lat_edges, lon_edges, last: int, run_id: str,
              z_edges=None, area_m2: float | None = None, outside=(), min_days: int = 1,
              max_gap_days: int = 0, missing_policy: str | None = None):
    """One real side: a surface (or, with `z_edges`, a volume) mask with CF bounds, and its
    catalog built by ``xhw.build_catalog``. Returns ``(Fixture, drawn)`` where ``drawn`` maps
    every label to ``(index, first day)``. `outside` lists cells (or voxels) outside the domain;
    `area_m2` declares an area cell measure (the same value for every horizontal cell)."""
    lat, lat_b = _axis(lat_edges)
    lon, lon_b = _axis(lon_edges)
    volume = z_edges is not None
    hshape = (lat.size, lon.size)
    if volume:
        z, z_b = _axis(z_edges)
        shape = (z.size, *hshape)
        dims = ("time", "z", "y", "x")
    else:
        shape, dims = hshape, ("time", "y", "x")
    T = last + 1
    exc = np.zeros((T, *shape), bool)
    mem = np.zeros((T, *shape), bool)
    reason = np.zeros((T, *shape), np.uint8)
    dom = np.ones(shape, bool)
    drawn = {}
    for cell in cells:
        for s, e in (*cell.runs, *cell.loose):
            exc[(slice(s, e + 1), *cell.index)] = True
        for s, e in (cell.runs if cell.mem_runs is None else cell.mem_runs):
            mem[(slice(s, e + 1), *cell.index)] = True
        for d in cell.invalid:
            reason[(d, *cell.index)] = MISSING_DATA
            exc[(d, *cell.index)] = False
        events = cell.runs if cell.mem_runs is None else cell.mem_runs
        assert len(cell.labels) == len(events), f"{run_id}: labels of {cell.index}"
        for (s, _e), label in zip(events, cell.labels):
            drawn[label] = (tuple(cell.index), s)
    for index in outside:
        dom[index] = False
        reason[(slice(None), *index)] = OUTSIDE_DOMAIN
        exc[(slice(None), *index)] = False
        mem[(slice(None), *index)] = False
    hot, cold, threshold, reference = _VALUES["a" if side == "a" else "m"]
    temp = np.where(exc, hot, cold)
    temp[reason != 0] = np.nan
    overrides = {"min_duration_days": min_days, "max_gap_days": max_gap_days}
    if missing_policy is not None:
        overrides["missing_policy"] = missing_policy
    if side == "a":
        definition, base = perkins2013("max", **overrides), ahw_baseline()
    else:
        definition, base = hobday(**overrides), baseline()
    coords = {"lat": ("y", lat, {"bounds": "lat_bnds"}), "lon": ("x", lon, {"bounds": "lon_bnds"})}
    statics = {"domain_mask": (dims[1:], dom), "lat_bnds": (("y", "bnds"), lat_b),
               "lon_bnds": (("x", "bnds"), lon_b)}
    measure = xhw.CellMeasure(kind="unit")
    if area_m2 is not None:
        statics["cell_area"] = (("y", "x"), np.full(hshape, float(area_m2)), {"units": "m2"})
        measure = xhw.CellMeasure(kind="area", var="cell_area", units="m2")
    vertical, roles = None, xhw.CoordRoles(lat="lat", lon="lon")
    if volume:
        coords["z"] = ("z", z, {"units": "m", "positive": "down", "bounds": "z_bnds"})
        statics["z_bnds"] = (("z", "bnds"), z_b, {"units": "m"})
        statics["dz"] = ("z", z_b[:, 1] - z_b[:, 0], {"units": "m"})
        vertical = xhw.VerticalSpec(coordinate="z", thickness="dz", thickness_units="m",
                                    time_dependent=False)
        roles = xhw.CoordRoles(lat="lat", lon="lon", depth="z")
    times = (ORIGIN + np.arange(T)).astype("datetime64[ns]")
    ds = mask_dataset(times, dims, temp, threshold, reference, exc, mem, mem & ~exc, reason,
                      definition.variable, coords, statics)
    spec = grid(support="volume" if volume else "surface", topology="structured",
                spatial_dims=dims[1:], coords=roles, cell_measure=measure, vertical=vertical,
                domain="air_over_ocean" if side == "a" else "ocean")
    mask = xhw.XMask.from_dataset(ds, grid=spec, definition=definition, baseline=base,
                                  provenance=provenance(run_id))
    cat = xhw.build_catalog(mask, analysis_mode="retrospective",
                            provenance=provenance(f"{run_id}-catalog", (run_id,)))
    return Fixture(mask, cat), drawn


class MeasureExp(NamedTuple):
    """N, Q and Q native of an edge per side, in ``unit_a`` / ``unit_m``."""

    n_a: float
    q_a: float
    qn_a: float
    n_m: float
    q_m: float
    qn_m: float


class RealExpected(NamedTuple):
    edges: dict                       # (a_label, m_label) -> EdgeExp
    isolated: dict                    # label -> state, nodes without any edge
    measures: dict                    # (a_label, m_label) -> MeasureExp
    unions: dict                      # n_a, n_m (and q_m in the grid): deduplicated
    unaccepted: dict | None = None


@dataclass(frozen=True)
class RealAggCase:
    """A real F10 case: two sides, an overlap table for different grids, and the rule parameters.
    and the hand-written literals. ``units`` names the units: the flat index of the target cell
    target grid or the common horizontal cells, in C order over (y, x)."""

    name: str
    rule: str                          # coupling_grid | column_projection
    a: Fixture
    m: Fixture
    drawn: dict                        # label -> (side, index, first day)
    units: dict                        # unit key -> name
    params: Params
    expected: RealExpected
    unit_a: str
    unit_m: str
    overlap: object = None
    theta: float | None = None         # air binarization threshold when remapping
    phi: float | None = None           # column threshold
    epsilon: float = 0.0               # declared tolerance of both comparisons
    min_cover: float | None = None     # minimum vertical coverage of a column
    depth: tuple | None = None         # (depth_min_m, depth_max_m)
    note: str = ""

    def node_keys(self) -> dict:
        out = {}
        for side, fx in (("a", self.a), ("m", self.m)):
            cat = fx.catalog.dataset
            dims = fx.mask.grid.spatial_dims
            index = list(zip(*(cat[f"index_{d}"].values.tolist() for d in dims)))
            first = day_number(cat["start"].values)
            run = fx.catalog.provenance.run_id
            for label, (s_, idx, d0) in self.drawn.items():
                if s_ != side:
                    continue
                rows = [k for k in range(len(index)) if tuple(index[k]) == idx and first[k] == d0]
                assert len(rows) == 1, f"{self.name}: {label} matches rows {rows}"
                out[label] = NodeKey(side, run, int(cat["event_id"].values[rows[0]]))
            assert len([k for k in out.values() if k.side == side]) == len(index), (
                f"{self.name}: unlabelled rows on side {side}")
        return out


# geometry of the grid cases: target cell j = lat [0, 1] x lon [0, 1] (k = lon [1, 2]); the air
# grid is shifted 0.5 degrees in longitude and 0.4 in latitude: bands L = [-0.6, 0.4] and
# H = [0.4, 1.4], columns W = [-0.5, 0.5], E = [0.5, 1.5], F = [1.5, 2.5]
_LAT_AIR, _LON_AIR = (-0.6, 0.4, 1.4), (-0.5, 0.5, 1.5, 2.5)
AJ = sphere(0, 1, 0, 1)                    # area of j (= of k), all pieces in the domain
P_HE = sphere(0.4, 1, 0.5, 1)              # piece of cell (H, E) in j (~0.6 of j)
P_LE = sphere(0, 0.4, 0.5, 1)              # piece of cell (L, E) in j (~0.4 of j)
C_HE = sphere(0.4, 1.4, 0.5, 1.5)          # whole source cell (H, E)
C_LE = sphere(-0.6, 0.4, 0.5, 1.5)
H, L, W_, E_, F_ = 1, 0, 0, 1, 2           # indices of the air bands and columns


def _grid_case(name, air, sea, expected, *, lon_target=(0, 1), lat_air=_LAT_AIR,
               lon_air=_LON_AIR, last=8, theta=0.5, eps=1e-3, S=1, basis="event_membership",
               a_kw=None, m_kw=None, unit_names=None, note=""):
    a, da = real_side("a", air, lat_edges=lat_air, lon_edges=lon_air, last=last,
                      run_id=f"{name}-ahw", **(a_kw or {}))
    m, dm = real_side("m", sea, lat_edges=(0, 1), lon_edges=lon_target, last=last,
                      run_id=f"{name}-mhw", **(m_kw or {}))
    table = xhw.build_overlap_table(a.mask, m.mask)
    drawn = {k: ("a", *v) for k, v in da.items()} | {k: ("m", *v) for k, v in dm.items()}
    return RealAggCase(name, "coupling_grid", a, m, drawn, unit_names or {0: "j", 1: "k"},
                       Params(S, (-10, 10), basis, (0, last)), expected, "km2 day",
                       "km2 day", overlap=table, theta=theta, epsilon=eps, note=note)


def _conc(lag, i, u, contact, unit="j", frac_m=None, **kw) -> EdgeExp:
    return _edge(kind=CONCURRENT, subtype=kw.pop("subtype", "a_in_m"), lag=lag,
                 lag_in_window=True, separation=None, i=i, u=u, contact=contact,
                 witnesses=wit(unit, *contact), frac_a=(len(contact), kw.pop("ta", 1)),
                 frac_m=frac_m or (len(contact), 3),
                 phases=kw.pop("phases", ((unit, contact[0], contact[-1], ELIGIBLE),)), **kw)


def real_grid(tag: str) -> RealAggCase:
    """F10 on the grid with real objects. A1 in cell (H, E) and A2 in (L, E) fill the eastern
    half of j: f = 1/2 by symmetry of longitude, theta = 0.5, epsilon = 0.001."""
    sea = (GCell((0, 0), ((3, 5),), ("M1",)),)
    pair = (GCell((H, E_), ((4, 4),), ("A1",)), GCell((L, E_), ((4, 4),), ("A2",)))
    base_measures = {("A1", "M1"): MeasureExp(P_HE, P_HE, C_HE, P_HE, 3 * AJ, 3 * AJ),
                     ("A2", "M1"): MeasureExp(P_LE, P_LE, C_LE, P_LE, 3 * AJ, 3 * AJ)}
    if tag == "base":
        edges = {("A1", "M1"): _conc(-1, 1, 3, (4,)), ("A2", "M1"): _conc(-1, 1, 3, (4,))}
        return _grid_case("g-base", pair, sea, RealExpected(
            edges, {}, base_measures, {"n_a": P_HE + P_LE, "n_m": P_HE + P_LE, "q_m": 3 * AJ}))
    if tag == "unknown":
        # the inactive cell (H, W) has no data on day 4: the air side of j is unknown that day
        air = (*pair, GCell((H, W_), invalid=(4,)))
        return _grid_case("g-unknown", air, sea, RealExpected(
            {}, {"A1": UNDETERMINED, "A2": UNDETERMINED, "M1": UNDETERMINED}, {}, {}))
    if tag == "precedence":
        # A1 3-4, A2 3-3, M1 5-7: day 3 f = 1/2 (present); day 4 only A1, f = P_HE / AJ ~ 0.3 <
        # 0.5 (absent): A1 has no end witness; A2 -> M1 with separation 1
        air = (GCell((H, E_), ((3, 4),), ("A1",)), GCell((L, E_), ((3, 3),), ("A2",)))
        edge = _edge(kind=A_PRECEDES_M, subtype=None, lag=2, lag_in_window=True, separation=1,
                     i=0, u=4, contact=(), witnesses=((3, "j"), (5, "j")), frac_a=(0, 1),
                     frac_m=(0, 3))
        return _grid_case("g-precedence", air, (GCell((0, 0), ((5, 7),), ("M1",)),),
                          RealExpected({("A2", "M1"): edge}, {"A1": NO_PARTNER},
                                       {("A2", "M1"): MeasureExp(0, P_LE, C_LE, 0, 3 * AJ,
                                                                 3 * AJ)},
                                       {"n_a": 0, "n_m": 0, "q_m": 3 * AJ}), last=9)
    if tag == "two-units":
        # air aligned with the target in longitude: A1 in (H, [0,1]) feeds only j, A2 in
        # (H, [1,2]) only k; each covers ~0.6 of its unit (present); one phase per unit
        p = sphere(0.4, 1, 0, 1)
        c = sphere(0.4, 1.4, 0, 1)
        air = (GCell((H, 0), ((4, 4),), ("A1",)), GCell((H, 1), ((4, 4),), ("A2",)))
        sea2 = (GCell((0, 0), ((3, 5),), ("M1",)), GCell((0, 1), ((3, 5),), ("M2",)))
        edges = {("A1", "M1"): _conc(-1, 1, 3, (4,)),
                 ("A2", "M2"): _conc(-1, 1, 3, (4,), unit="k")}
        measures = {("A1", "M1"): MeasureExp(p, p, c, p, 3 * AJ, 3 * AJ),
                    ("A2", "M2"): MeasureExp(p, p, c, p, 3 * AJ, 3 * AJ)}
        return _grid_case("g-two-units", air, sea2, RealExpected(
            edges, {}, measures, {"n_a": 2 * p, "n_m": 2 * p, "q_m": 6 * AJ}),
            lon_target=(0, 1, 2), lon_air=(0, 1, 2))
    if tag == "exact-threshold":
        # the four cells of j active on day 4, theta = 1, epsilon = 0: f = 1 exactly
        p_hw, p_lw = sphere(0.4, 1, 0, 0.5), sphere(0, 0.4, 0, 0.5)
        c_hw, c_lw = sphere(0.4, 1.4, -0.5, 0.5), sphere(-0.6, 0.4, -0.5, 0.5)
        air = (*pair, GCell((H, W_), ((4, 4),), ("A3",)), GCell((L, W_), ((4, 4),), ("A4",)))
        edges = {(x, "M1"): _conc(-1, 1, 3, (4,)) for x in ("A1", "A2", "A3", "A4")}
        measures = {**base_measures,
                    ("A3", "M1"): MeasureExp(p_hw, p_hw, c_hw, p_hw, 3 * AJ, 3 * AJ),
                    ("A4", "M1"): MeasureExp(p_lw, p_lw, c_lw, p_lw, 3 * AJ, 3 * AJ)}
        total = P_HE + P_LE + p_hw + p_lw
        return _grid_case("g-exact-threshold", air, sea, RealExpected(
            edges, {}, measures, {"n_a": total, "n_m": total, "q_m": 3 * AJ}), theta=1.0, eps=0.0)
    if tag == "g1-gap":
        # M1 1-7 with a joined gap on day 4 without data; contact on day 4 by membership,
        # no joint validity: N = Q(air) = 0 and the observed fractions are 0
        sea_gap = (GCell((0, 0), ((1, 3), (5, 7)), ("M1",), mem_runs=((1, 7),), invalid=(4,)),)
        edges = {x: _conc(-3, 1, 7, (4,), frac_m=(1, 7), unobserved=(4,),
                          observed=((0, 0), (0, 6))) for x in (("A1", "M1"), ("A2", "M1"))}
        measures = {("A1", "M1"): MeasureExp(0, 0, C_HE, 0, 6 * AJ, 6 * AJ),
                    ("A2", "M1"): MeasureExp(0, 0, C_LE, 0, 6 * AJ, 6 * AJ)}
        return _grid_case("g-g1-gap", pair, sea_gap, RealExpected(
            edges, {}, measures, {"n_a": 0, "n_m": 0, "q_m": 6 * AJ}),
            m_kw={"max_gap_days": 1, "missing_policy": "as_non_exceedance"})
    if tag == "g4-loose":
        # A1 alone (absent unit), the sea of j exceeds on day 7 only (no row: 2-day profile)
        # and has no data on day 8: the run may still qualify -> A1 undetermined
        air = (GCell((H, E_), ((3, 5),), ("A1",)),)
        return _grid_case("g-g4-loose", air, (GCell((0, 0), loose=((7, 7),), invalid=(8,)),),
                          RealExpected({}, {"A1": UNDETERMINED}, {}, {}),
                          m_kw={"min_days": 2}, last=10)
    if tag == "g4-other-piece":
        # A1 and A2 valid on 3-5, the inactive cell (H, W) without data on day 4: the air
        # side of j is unknown on a day of both nodes; the sea is observed without events
        air = (GCell((H, E_), ((3, 5),), ("A1",)), GCell((L, E_), ((3, 5),), ("A2",)),
               GCell((H, W_), invalid=(4,)))
        return _grid_case("g-g4-other-piece", air, (GCell((0, 0)),), RealExpected(
            {}, {"A1": UNDETERMINED, "A2": UNDETERMINED}, {}, {}))
    if tag == "g5-censored":
        # A1 3-4 with its own day 5 without data (right censored) and the inactive cell
        # (H, W) without data on day 4: the air side of j is unknown on the end of A1 and A2;
        # M1 6-9. No end witness, no edge; every node undetermined (see the note)
        air = (GCell((H, E_), ((3, 4),), ("A1",), invalid=(5,)),
               GCell((L, E_), ((3, 4),), ("A2",)), GCell((H, W_), invalid=(4,)))
        return _grid_case("g-g5-censored", air, (GCell((0, 0), ((6, 9),), ("M1",)),),
                          RealExpected({}, {"A1": UNDETERMINED, "A2": UNDETERMINED,
                                            "M1": UNDETERMINED}, {}, {}), last=11,
                          note="a censored end whose unit is unknown on its observed end day "
                               "gives no witness")
    # g5-two-units: A1 in (H, E) feeds j (lon 0.5-1) and k (lon 1-1.5), ~0.3 of each, theta =
    # 0.25. In j: M1 3-5, an accepted edge; in k the sea has no data on day 4, so the search of
    # A1 in k is undetermined; the accepted edge in j prevails.
    air = (GCell((H, E_), ((4, 4),), ("A1",)),)
    sea2 = (GCell((0, 0), ((3, 5),), ("M1",)), GCell((0, 1), invalid=(4,)))
    return _grid_case("g-g5-two-units", air, sea2, RealExpected(
        {("A1", "M1"): _conc(-1, 1, 3, (4,))}, {},
        {("A1", "M1"): MeasureExp(P_HE, P_HE, C_HE, P_HE, 3 * AJ, 3 * AJ)},
        {"n_a": P_HE, "n_m": P_HE, "q_m": 3 * AJ}), lon_target=(0, 1, 2), theta=0.25)


# geometry on a shared grid: one horizontal cell of 100 m2 (declared measure), layers
# 0-5 and 5-20 m, range [0, 20], phi = 0.5, minimum coverage 0.5, epsilon = 0
_CELL = (-0.5, 0.5)


def _column_case(name, air, voxels, expected, *, z_edges=(0, 5, 20), area=100.0, depth=(0, 20),
                 phi=0.5, min_cover=0.5, outside=(), last=6, note=""):
    a, da = real_side("a", air, lat_edges=_CELL, lon_edges=_CELL, last=last,
                      run_id=f"{name}-ahw", area_m2=area)
    m, dm = real_side("m", voxels, lat_edges=_CELL, lon_edges=_CELL, z_edges=z_edges,
                      last=last, run_id=f"{name}-mhw", area_m2=area, outside=outside)
    drawn = {k: ("a", *v) for k, v in da.items()} | {k: ("m", *v) for k, v in dm.items()}
    return RealAggCase(name, "column_projection", a, m, drawn, {0: "c"},
                       Params(1, (-10, 10), "event_membership", (0, last)), expected, "m2 day",
                       "m3 day", phi=phi, min_cover=min_cover, depth=depth, note=note)


def _col_edge(**kw) -> EdgeExp:
    return _conc(0, 1, 1, (4,), unit="c", subtype="equal_interval", frac_m=(1, 1), **kw)


def real_column(tag: str) -> RealAggCase:
    """F10 column projection on a shared grid with real objects."""
    air = (GCell((0, 0), ((4, 4),), ("A1",)),)
    if tag == "base":
        # only the 5-20 m layer is active: f = 1500 / 2000 = 0.75, coverage 1
        return _column_case("c-base", air, (GCell((1, 0, 0), ((4, 4),), ("M1",)),), RealExpected(
            {("A1", "M1"): _col_edge()}, {},
            {("A1", "M1"): MeasureExp(100, 100, 100, 1500, 1500, 1500)},
            {"n_a": 100, "n_m": 1500}))
    if tag == "fractional-volume":
        # 1 m2, one layer 0-1.5 m: w = 1.5 m3
        return _column_case("c-fractional-volume", air, (GCell((0, 0, 0), ((4, 4),), ("M1",)),),
                            RealExpected({("A1", "M1"): _col_edge()}, {},
                                         {("A1", "M1"): MeasureExp(1, 1, 1, 1.5, 1.5, 1.5)},
                                         {"n_a": 1, "n_m": 1.5}),
                            z_edges=(0, 1.5), area=1.0, depth=(0, 1.5))
    if tag == "two-voxels":
        # one air parent over two voxels: two edges; the air union counts the cell once
        voxels = (GCell((0, 0, 0), ((4, 4),), ("M1",)), GCell((1, 0, 0), ((4, 4),), ("M2",)))
        return _column_case("c-two-voxels", air, voxels, RealExpected(
            {("A1", "M1"): _col_edge(), ("A1", "M2"): _col_edge()}, {},
            {("A1", "M1"): MeasureExp(100, 100, 100, 500, 500, 500),
             ("A1", "M2"): MeasureExp(100, 100, 100, 1500, 1500, 1500)},
            {"n_a": 100, "n_m": 2000}))
    if tag == "geometry-coverage":
        # the 5-20 m layer is outside the domain: coverage 5 / 20 = 0.25 < 0.5, no support
        return _column_case("c-geometry-coverage", air, (GCell((0, 0, 0), ((4, 4),), ("M1",)),),
                            RealExpected({}, {"A1": NO_SUPPORT, "M1": NO_SUPPORT}, {}, {}),
                            outside=((1, 0, 0),))
    if tag == "outside-and-missing":
        # outside the domain prevails over unknown (the 0-5 m layer lacks data on day 4)
        return _column_case(
            "c-outside-and-missing", air, (GCell((0, 0, 0), ((3, 3),), ("M1",), invalid=(4,)),),
            RealExpected({}, {"A1": NO_SUPPORT, "M1": NO_SUPPORT}, {}, {}),
            outside=((1, 0, 0),))
    # missing-coverage: both layers in the domain (c = 1); the 0-5 m layer has no data on
    # day 4: the column is unknown that day, no contact, both nodes undetermined
    return _column_case("c-missing-coverage", air,
                        (GCell((0, 0, 0), invalid=(4,)), GCell((1, 0, 0), ((4, 4),), ("M1",))),
                        RealExpected({}, {"A1": UNDETERMINED, "M1": UNDETERMINED}, {}, {}))


# column over another grid: the volume cell j = lat [0, 1] x lon [0, 1] with its spherical
# area as cell measure (m2); air cells lon [-0.5, 0.5] (west, A1) and [0.5, 1.5] (east, A2), lat
# [0, 1]: two halves of j. Layers 0-5 and 5-20 m, theta = phi = 0.5, epsilon = 0.
HALF = sphere(0, 1, 0, 0.5)
AJ_M2 = AJ * 1e6


def real_column_grid(tag: str) -> RealAggCase:
    east = GCell((0, 1), ((4, 4),), ("A2",))
    if tag == "remapped":
        air = (GCell((0, 0), ((4, 4),), ("A1",)), east)
        outside, depth = (), (0, 20)
        w = AJ_M2 * 15
        edges = {("A1", "M1"): _col_edge(), ("A2", "M1"): _col_edge()}
        cell = sphere(0, 1, -0.5, 0.5)
        measures = {("A1", "M1"): MeasureExp(HALF, HALF, cell, w * HALF / AJ, w, w),
                    ("A2", "M1"): MeasureExp(HALF, HALF, sphere(0, 1, 0.5, 1.5),
                                             w * HALF / AJ, w, w)}
        unions = {"n_a": 2 * HALF, "n_m": w}
    else:
        # the west air cell is outside its domain (E_j = HALF, horizontal coverage 1/2) and
        # the range [0, 10] cuts the 5-20 m layer to 5 m (effective < native): w = A 5, column
        # f = 5 / 10 = 0.5 >= phi; Q = w E_j / A_dst, Q native = the whole voxel A 15
        air, outside, depth = (east,), ((0, 0),), (0, 10)
        w = AJ_M2 * 5
        edges = {("A2", "M1"): _col_edge()}
        measures = {("A2", "M1"): MeasureExp(HALF, HALF, sphere(0, 1, 0.5, 1.5),
                                             w * HALF / AJ, w * HALF / AJ, AJ_M2 * 15)}
        unions = {"n_a": HALF, "n_m": w * HALF / AJ}
    name = f"c5b-{tag}"
    a, da = real_side("a", air, lat_edges=(0, 1), lon_edges=(-0.5, 0.5, 1.5), last=6,
                      run_id=f"{name}-ahw", outside=outside)
    m, dm = real_side("m", (GCell((1, 0, 0), ((4, 4),), ("M1",)),), lat_edges=(0, 1),
                      lon_edges=(0, 1), z_edges=(0, 5, 20), last=6, run_id=f"{name}-mhw",
                      area_m2=AJ_M2)
    drawn = {k: ("a", *v) for k, v in da.items()} | {k: ("m", *v) for k, v in dm.items()}
    return RealAggCase(name, "column_projection", a, m, drawn, {0: "c"},
                       Params(1, (-10, 10), "event_membership", (0, 6)),
                       RealExpected(edges, {}, measures, unions), "km2 day", "m3 day",
                       overlap=xhw.build_overlap_table(a.mask, m.mask), theta=0.5, phi=0.5,
                       min_cover=0.5, depth=depth)


REAL_CASES = {
    **{f"real-g-{t}": (lambda t=t: real_grid(t)) for t in (
        "base", "unknown", "precedence", "two-units", "exact-threshold", "g1-gap", "g4-loose",
        "g4-other-piece", "g5-censored", "g5-two-units")},
    **{f"real-c-{t}": (lambda t=t: real_column(t)) for t in (
        "base", "fractional-volume", "two-voxels", "geometry-coverage", "outside-and-missing",
        "missing-coverage")},
    **{f"real-c5b-{t}": (lambda t=t: real_column_grid(t)) for t in ("remapped", "g2")},
}


# --- F11. Keys across runs and links to a known compound phase ------------------------

@dataclass(frozen=True)
class LinkCase:
    """Tracked events of two runs plus a known compound phase table.

    Node key = ``(phenomenon, run_id, event_id)``; both runs hold an event with id 7. ``phases``
    are ``(phase_run_id, phase_number, unit, first_day, last_day)`` of a given CompoundPhase.
    """

    name: str
    a_run: str
    m_run: str
    a_events: tuple[Tracked, ...]
    m_events: tuple[Tracked, ...]
    phases: tuple
    params: Params
    edges: dict                    # (a_key, m_key) -> EdgeExp
    links: dict                    # (a_key, m_key) -> ((phase_run_id, phase_number, n_days), ...)


#: The two catalogs given to the constructor, written apart from the literals of F11:
#: phenomenon -> (catalog run id, event ids it holds). The variant adds A9.
F11_CATALOGS = {
    "base": {"ahw": ("run-A", (7, 8)), "mhw": ("run-M", (3, 7))},
    "foreign-phase": {"ahw": ("run-A", (7, 8, 9)), "mhw": ("run-M", (3, 7))},
}


#   unit j, phase 9 of the run "phase-run": days 4-6.
#   A7 (tracked) 4-5 and A8 6-6 in j; M3 (marine) 4-6 in j; M7 (marine) 30-34 in j.
#   day:  1 2 3 4 5 6
#   A7:   . . . A A .
#   A8:   . . . . . A
#   M3:   . . . M M M
#   A9:   A A A . . .     (variant foreign-phase only)
#   A7-M3: D = {4,5} (2 days of phase 9, a_in_m, lag 0); A8-M3: D = {6} (1 day, a_in_m, lag -2).
#   A7 and M7 are different nodes (phenomenon and run) although both have event id 7.
#   Variant foreign-phase: A9 1-3 precedes M3 (separation 0); its endpoint witness (4, j) lies in
#   phase 9, which A9 never fed: zero links.

def case_f11(tag: str = "base") -> LinkCase:
    a_run, m_run = "run-A", "run-M"

    def key(phen, run, event_id):
        return (phen, run, event_id)

    a7 = Tracked(key("ahw", a_run, 7), 4, 5, _members({4: "j", 5: "j"}))
    a8 = Tracked(key("ahw", a_run, 8), 6, 6, _members({6: "j"}))
    m3 = Tracked(key("mhw", m_run, 3), 4, 6, _members({4: "j", 5: "j", 6: "j"}))
    m7 = Tracked(key("mhw", m_run, 7), 30, 34, _members({d: "j" for d in rng(30, 34)}))
    edges = {
        (a7.label, m3.label): _edge(
            kind=CONCURRENT, subtype="a_in_m", lag=0, lag_in_window=True, separation=None, i=2,
            u=3, contact=(4, 5), witnesses=wit("j", 4, 5), frac_a=(2, 2), frac_m=(2, 3)),
        (a8.label, m3.label): _edge(
            kind=CONCURRENT, subtype="a_in_m", lag=-2, lag_in_window=True, separation=None, i=1,
            u=3, contact=(6,), witnesses=wit("j", 6), frac_a=(1, 1), frac_m=(1, 3)),
    }
    links = {(a7.label, m3.label): (("phase-run", 9, 2),),
             (a8.label, m3.label): (("phase-run", 9, 1),)}
    a_events = (a7, a8)
    if tag == "foreign-phase":
        a9 = Tracked(key("ahw", a_run, 9), 1, 3, _members({1: "j", 2: "j", 3: "j"}))
        a_events = (a7, a8, a9)
        edges[(a9.label, m3.label)] = _edge(
            kind=A_PRECEDES_M, subtype=None, lag=3, lag_in_window=True, separation=0, i=0, u=6,
            contact=(), witnesses=wit("j", 3, 4), frac_a=(0, 3), frac_m=(0, 3))
        links[(a9.label, m3.label)] = ()
    name = "f11-link" if tag == "base" else f"f11-{tag}"
    return LinkCase(name, a_run, m_run, a_events, (m3, m7), (("phase-run", 9, "j", 4, 6),),
                    Params(3, (-10, 10), "event_membership", (0, 40)), edges, links)


# --- Real tracked events for F9 and F11 --------------------------------------------------------
#
# Each tracked side uses the public API: synthetic XMask -> ``build_catalog`` (local temporal
# catalog) -> ``build_objects`` -> ``build_lineage`` -> ``to_event_catalog`` (tracked
# catalog, whose active rows are the nodes). The abstract cases (``TRACKED_CASES``, ``case_f11``)
# stay as a separate oracle; the real variants change only what the geometry forces:
# - "morphology": the cell y is added by a ``close`` step between z1 and z2 (a spatial closing
#   only adds a cell between active cells of the same day, so {!y} alone cannot happen);
# - "bridge": the track step bridges one day (``max_gap_days=1``) with no local event at x;
# - F11 runs on the grid: the target cell j holds two air source cells, so A7 (days 4-5) and
#   A8 (day 6) are two tracked events whose patches never overlap. Their genealogy gives them IDs
#   (1, 2, 3), not 7, 8, 9: the run, not the integer, tells the nodes apart (key below).
#
# Conventions of the literals (``TrackedExpected``)
# - A node is ``NodeKey(side, run id of the tracked catalog, event id)``; on a side given by cells
#   (mixed case) it is the key of the local catalog row. Labels are drawn as
#   ``(side, first day, flat cell on that day)``, resolved against the VIGENT rows only.
# - Units are named after cells (``same_support``: the cell) or the target cell (grid: ``j``).
# - Evidence: a cell-day is thermal evidence of a tracked node if it is a member (label of an
#   object of the event, absorbed events included), was not added by morphology and belongs to a
#   qualified event of the local catalog under the basis. In ``same_support`` evidence implies the
#   presence of the cell, so the node contributes to the unit; in the grid it contributes to j if
#   the air side of j is present that day, counted with ALL the qualified cells of the side.
# - ``EdgeExp`` uses ``frac_a``/``frac_m`` = (|D|, |T_X|), with T_X
#   the days of W with evidence of the node in the support. A precedence is read on the ends of
#   the tracked catalog and needs evidence on both end days; its witnesses are
#   ``(end_first, u)`` and ``(start_second, u)`` for every common unit.
# - State literals are provided for nodes without an accepted edge where censoring by missing
#   data is covered by the oracle. The tracked horizon uses its own contribution unit-days
#   for concurrence and the units of its
#   end (start) day over ``[e + 1, e + S + 1]`` (``[s - S - 1, s - 1]``) for precedence. The
#   cases with an end censored by missing data list excluded labels and pairs in ``p5`` and
#   carry no literal for them (status, reasons, extent and states are not compared).
# - Measures N, Q and Q native are written only for the cases of trivial area
#   (``same_support`` with a unit cell measure: cell-days).

ROW_NEIGHBOURS = xhw.Footprint.explicit(((0, -1), (0, 1)))   # left and right, one row
TRACK_W = (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)                    # three air columns over j


def tracked_recipe(basis: str, *, close: bool = False, track_gap: int = 0,
                   min_cells: int | None = None) -> xhw.SpatialRecipe:
    """Patches of 4 neighbours (no area filter unless ``min_cells``), tracked by any shared
    cell."""
    steps = (xhw.RecipeStep.morph("close", ROW_NEIGHBOURS),) if close else ()
    area = xhw.MinArea.none() if min_cells is None else xhw.MinArea(kind="cells",
                                                                     value=min_cells)
    steps += (xhw.RecipeStep.segment(footprint=xhw.Footprint.connected(1), min_area=area),
              xhw.RecipeStep.track(max_gap_days=track_gap))
    return xhw.SpatialRecipe(input_layer=basis, steps=steps)


def tracked_mask(side: str, cells, *, lon_edges, last: int, run_id: str, lat_edges=(0, 1),
                 mode: str = "retrospective", min_days: int = 1, max_gap_days: int = 0):
    """One surface side (one row of cells with CF bounds, unit cell measure) and its LOCAL
    catalog built by ``xhw.build_catalog``. ``cells`` are ``GCell`` (labels unused: the nodes of
    a tracked side are named by ``drawn``). Monitoring uses a baseline that ends before day 0."""
    lat, lat_b = _axis(lat_edges)
    lon, lon_b = _axis(lon_edges)
    shape = (lat.size, lon.size)
    T = last + 1
    exc = np.zeros((T, *shape), bool)
    mem = np.zeros((T, *shape), bool)
    reason = np.zeros((T, *shape), np.uint8)
    for cell in cells:
        for s, e in (*cell.runs, *cell.loose):
            exc[(slice(s, e + 1), *cell.index)] = True
        for s, e in (cell.runs if cell.mem_runs is None else cell.mem_runs):
            mem[(slice(s, e + 1), *cell.index)] = True
        for d in cell.invalid:
            reason[(d, *cell.index)] = MISSING_DATA
            exc[(d, *cell.index)] = False
    hot, cold, threshold, reference = _VALUES[side]
    temp = np.where(exc, hot, cold)
    temp[reason != 0] = np.nan
    overrides = {"min_duration_days": min_days, "max_gap_days": max_gap_days}
    ref = {"reference_period": ("1970-01-01", "1999-12-30")} if mode == "monitoring" else {}
    if side == "a":
        definition, base = perkins2013("max", **overrides), ahw_baseline(**ref)
    else:
        definition, base = hobday(**overrides), baseline(**ref)
    coords = {"lat": ("y", lat, {"bounds": "lat_bnds"}), "lon": ("x", lon, {"bounds": "lon_bnds"})}
    statics = {"domain_mask": (("y", "x"), np.ones(shape, bool)),
               "lat_bnds": (("y", "bnds"), lat_b), "lon_bnds": (("x", "bnds"), lon_b)}
    times = (ORIGIN + np.arange(T)).astype("datetime64[ns]")
    ds = mask_dataset(times, ("time", "y", "x"), temp, threshold, reference, exc, mem,
                      mem & ~exc, reason, definition.variable, coords, statics)
    spec = grid(support="surface", topology="structured", spatial_dims=("y", "x"),
                coords=xhw.CoordRoles(lat="lat", lon="lon"),
                cell_measure=xhw.CellMeasure(kind="unit"),
                domain="air_over_ocean" if side == "a" else "ocean")
    mask = xhw.XMask.from_dataset(ds, grid=spec, definition=definition, baseline=base,
                                  provenance=provenance(run_id))
    local = xhw.build_catalog(mask, analysis_mode=mode,
                              provenance=provenance(f"{run_id}-local", (run_id,)))
    return Fixture(mask, local)


@dataclass(frozen=True)
class TrackedSide:
    """The five products of one tracked side, linked by their run ids."""

    mask: object          # XMask
    local: object         # EventCatalog point_temporal, the source of the evidence
    objects: object       # ObjectField
    lineage: object       # LineageGraph
    tracked: object       # EventCatalog object_tracked: one row per spacetime event

    @property
    def fixture(self) -> Fixture:
        return Fixture(self.mask, self.local)

    @property
    def frozen(self) -> tuple[int, ...]:
        """Event ids frozen by a join in monitoring (``merged_into`` > 0): never nodes."""
        ds = self.tracked.dataset
        if "merged_into" not in ds:
            return ()
        ids, into = ds["event_id"].values, ds["merged_into"].values
        return tuple(int(i) for i, k in zip(ids, into) if k > 0)

    def event_cells(self) -> dict:
        """Event id -> {day: frozenset of flat cells}: the members of every row of the tracked
        catalog (absorbed events included), read from the lineage and the label field."""
        obj, lin = self.objects, self.lineage.dataset
        g = obj.grid
        lab = np.asarray(obj.dataset["label"].transpose(g.time_dim, *g.spatial_dims).values)
        lab = lab.reshape(lab.shape[0], -1)
        first = int(day_number(obj.dataset[g.time_dim].values[:1])[0])
        days_ = day_number(lin["object_time"].values)
        labels = np.asarray(lin["object_label"].values)
        out = {}
        for event_id in self.tracked.dataset["event_id"].values.tolist():
            cells: dict = {}
            for row in self.lineage.members(spacetime_event=int(event_id)).tolist():
                d = int(days_[row])
                cells.setdefault(d, set()).update(
                    np.flatnonzero(lab[d - first] == labels[row]).tolist())
            out[int(event_id)] = {d: frozenset(c) for d, c in cells.items()}
        return out

    def added(self) -> np.ndarray:
        """(day index, flat cell) cells added by morphology."""
        g = self.objects.grid
        a = np.asarray(self.objects.dataset["added"].transpose(g.time_dim,
                                                               *g.spatial_dims).values)
        return a.reshape(a.shape[0], -1)


def track_side(fx: Fixture, recipe, *, mode: str = "retrospective",
               merge_rule: str = "new_event", run_id: str | None = None) -> TrackedSide:
    """ObjectField -> LineageGraph -> tracked catalog of one side, with deterministic run ids."""
    run = run_id or fx.mask.provenance.run_id
    objects = xhw.build_objects(fx.mask, recipe=recipe, analysis_mode=mode,
                                provenance=provenance(f"{run}-objects",
                                                      (fx.mask.provenance.run_id,)))
    lineage = xhw.build_lineage(objects, merge_rule=merge_rule,
                                provenance=provenance(f"{run}-lineage",
                                                      (objects.provenance.run_id,)))
    tracked = lineage.to_event_catalog(
        fx.mask, provenance=provenance(f"{run}-tracked", (fx.mask.provenance.run_id,
                                                          lineage.provenance.run_id)))
    return TrackedSide(fx.mask, fx.catalog, objects, lineage, tracked)


def check_chain(ts: TrackedSide) -> None:
    """The provenance chain mask -> local catalog / objects -> lineage -> tracked catalog, with
    the checks on the catalogs, object field and lineage graph."""
    run = ts.mask.provenance.run_id
    assert ts.local.granularity == "point_temporal" and ts.local.source_mask_run_id == run
    assert ts.objects.source_mask_run_id == run
    assert ts.lineage.source_objects_run_id == ts.objects.provenance.run_id
    assert ts.lineage.source_mask_run_id == run
    assert ts.tracked.granularity == "object_tracked" and ts.tracked.source_mask_run_id == run
    ts.lineage.check_catalog(ts.tracked)
    ts.lineage.check_against(ts.objects)
    ts.local.check_against(ts.mask)
    ts.tracked.check_against(ts.mask)


class EvidenceExp(NamedTuple):
    """Cell-days of a tracked node. ``member``: cells with the label of an object of the
    event; of them ``morphology`` (added) and ``unqualified`` (not added, outside a qualified
    event of the local catalog under the basis). ``bridged``: days of [start, end] without
    patch. Evidence = member - morphology - unqualified."""

    member: int
    morphology: int = 0
    unqualified: int = 0
    bridged: int = 0


class TrackedExpected(NamedTuple):
    edges: dict                       # (a, m) -> EdgeExp
    units: dict                       # (a, m) -> units holding a witness, sorted
    evidence: dict                    # label -> EvidenceExp (tracked nodes)
    states: dict  # label -> state, for nodes without an accepted edge covered by the oracle
    n_nodes: dict                     # side -> nodes (active rows only)
    frozen: dict                      # side -> frozen rows of the tracked catalog
    links: dict                       # (a, m) -> ((unit, first, last, contribution days), ...)
    measures: dict | None = None      # (a, m) -> MeasureExp in cell day (trivial area only)
    p5: tuple = ()                    # labels and pairs whose status/state is not written


@dataclass(frozen=True)
class RealTrackedCase:
    """A real F9 or F11 case. ``a`` and ``m`` are ``TrackedSide`` or, on a side given by cells,
    ``Fixture``. Grid attributes (``overlap``, ``theta``, ``epsilon``) as in ``RealAggCase``;
    ``phases`` is the CompoundPhase built on local catalogs (grid cases)."""

    name: str
    rule: str
    a: object
    m: object
    drawn: dict                        # label -> (side, first day, flat cell on that day)
    units: dict                        # flat unit -> name
    params: Params
    expected: TrackedExpected
    overlap: object = None
    theta: float | None = None
    epsilon: float = 0.0
    phases: object = None
    note: str = ""

    def side(self, side: str):
        return self.a if side == "a" else self.m

    def fixture(self, side: str) -> Fixture:
        s = self.side(side)
        return s.fixture if isinstance(s, TrackedSide) else s

    def node_keys(self) -> dict:
        """Label -> ``NodeKey``; every active row (or cell-catalog row) is labelled once."""
        out = {}
        for side in ("a", "m"):
            s = self.side(side)
            drawn = {k: v for k, v in self.drawn.items() if v[0] == side}
            if isinstance(s, TrackedSide):
                cat, cells = s.tracked.dataset, s.event_cells()
                run, frozen = s.tracked.provenance.run_id, set(s.frozen)
                ids = [int(i) for i in cat["event_id"].values if int(i) not in frozen]
                first = dict(zip(cat["event_id"].values.tolist(),
                                 day_number(cat["start"].values).tolist()))
                for label, (_s, d0, cell) in drawn.items():
                    rows = [i for i in ids if first[i] == d0 and cell in cells[i].get(d0, ())]
                    assert len(rows) == 1, f"{self.name}: {label} matches events {rows}"
                    out[label] = NodeKey(side, run, rows[0])
            else:
                cat = s.catalog.dataset
                dims = s.mask.grid.spatial_dims
                shape = tuple(int(s.mask.dataset.sizes[d]) for d in dims)
                flat = np.ravel_multi_index(tuple(cat[f"index_{d}"].values for d in dims), shape)
                first = day_number(cat["start"].values)
                run, ids = s.catalog.provenance.run_id, cat["event_id"].values.tolist()
                for label, (_s, d0, cell) in drawn.items():
                    rows = [k for k in range(len(ids)) if flat[k] == cell and first[k] == d0]
                    assert len(rows) == 1, f"{self.name}: {label} matches rows {rows}"
                    out[label] = NodeKey(side, run, int(ids[rows[0]]))
            assert len([k for k in out.values() if k.side == side]) == len(ids), (
                f"{self.name}: unlabelled nodes on side {side}")
        return out


_F9_LON = (0, 1, 2)                      # cells x (0) and y (1)
_F9_LON3 = (0, 1, 2, 3)                  # three cells on one row
_F9_UNITS = {0: "x", 1: "y"}


def _tracked_pair(name, air, sea, expected, *, lon=_F9_LON, units=_F9_UNITS, last=12,
                  basis="event_membership", S=1, window=(0, 12), a_recipe=None, m_recipe=None,
                  a_kw=None, m_kw=None, sea_by_cell=False, mode="retrospective",
                  merge_rule="new_event", drawn=None, note="") -> RealTrackedCase:
    """A ``same_support`` case on one row of cells: both sides tracked unless ``sea_by_cell``."""
    fa = tracked_mask("a", air, lon_edges=lon, last=last, run_id=f"{name}-ahw", mode=mode,
                      **(a_kw or {}))
    fm = tracked_mask("m", sea, lon_edges=lon, last=last, run_id=f"{name}-mhw", mode=mode,
                      **(m_kw or {}))
    a = track_side(fa, a_recipe or tracked_recipe(basis), mode=mode, merge_rule=merge_rule)
    m = fm if sea_by_cell else track_side(fm, m_recipe or tracked_recipe(basis), mode=mode,
                                          merge_rule=merge_rule)
    return RealTrackedCase(name, SAME_SUPPORT, a, m, drawn, units,
                           Params(S, (-10, 10), basis, window), expected, note=note)


def _prec(first_end: int, second_start: int, units, *, lag: int, u: int, ta: int, tm: int,
          kind: str = A_PRECEDES_M) -> EdgeExp:
    return _edge(kind=kind, subtype=None, lag=lag, lag_in_window=True,
                 separation=second_start - first_end - 1, i=0, u=u, contact=(),
                 witnesses=tuple(sorted((d, n) for n in units for d in (first_end, second_start))),
                 frac_a=(0, ta), frac_m=(0, tm))


def real_f9(tag: str) -> RealTrackedCase:
    """F9 with real objects. Drawing of each variant next to its literals."""
    G = GCell
    drawn = {"A1": ("a", 1, 0), "M1": ("m", 5, 0)}
    if tag in ("start-x", "start-y", "mixed", "gap"):
        #   day:  1   2    3   4   5 ... 10
        #   A1:  {x} {x,y} {y}  .  .           one tracked event 1-3 (moves from x to y)
        #   M1:   .   .    .    . {c} ... {c}  c = x (start-x) or y (start-y, mixed, gap)
        #   gap: the air cell y has no data on day 4 (the day after A1 ends).
        cell = 0 if tag == "start-x" else 1
        air = (G((0, 0), ((1, 2),)), G((0, 1), ((2, 3),), invalid=(4,) if tag == "gap" else ()))
        sea = (G((0, cell), ((5, 10),)),)
        drawn["M1"] = ("m", 5, cell)
        evidence = {"A1": EvidenceExp(4)}
        if tag != "mixed":
            evidence["M1"] = EvidenceExp(6)
        if tag == "start-x":
            # life footprints overlap but precedence compares the end day of A1 ({y}) with the start
            # day of M1 ({x}): no edge. A1 starts on day 1, so the contrary ends [-1, 0] leave
            # the source: undetermined. M1 sees its whole horizon: no partner
            return _tracked_pair(f"f9r-{tag}", air, sea, TrackedExpected(
                {}, {}, evidence, {"A1": UNDETERMINED, "M1": NO_PARTNER}, {"a": 1, "m": 1},
                {"a": 0, "m": 0}, {}), drawn=drawn)
        edge = _prec(3, 5, ("y",), lag=4, u=9, ta=3, tm=6)
        exp = TrackedExpected({("A1", "M1"): edge}, {("A1", "M1"): ("y",)}, evidence, {},
                              {"a": 1, "m": 1}, {"a": 0, "m": 0},
                              {("A1", "M1"): ()},
                              p5=("A1", "M1", ("A1", "M1")) if tag == "gap" else ())
        return _tracked_pair(f"f9r-{tag}", air, sea, exp, drawn=drawn,
                             sea_by_cell=tag == "mixed")
    if tag == "two-units":
        #   A1: {x} {x,y} {x,y};  M1: {x,y} days 5-10: two witness units, two rows each
        air = (G((0, 0), ((1, 3),)), G((0, 1), ((2, 3),)))
        sea = (G((0, 0), ((5, 10),)), G((0, 1), ((5, 10),)))
        edge = _prec(3, 5, ("x", "y"), lag=4, u=9, ta=3, tm=6)
        return _tracked_pair("f9r-two-units", air, sea, TrackedExpected(
            {("A1", "M1"): edge}, {("A1", "M1"): ("x", "y")},
            {"A1": EvidenceExp(5), "M1": EvidenceExp(12)}, {}, {"a": 1, "m": 1},
            {"a": 0, "m": 0}, {("A1", "M1"): ()}), drawn=drawn)
    if tag in ("morphology-y", "morphology-z1"):
        #   cells z1 (0), y (1), z2 (2) on one row; close with the left/right footprint
        #   day:  1     2        3
        #   A1:  {z1} {z1,y} {z1,!y,z2}     y is added by the closing on day 3 (not evidence)
        #   M1 starts on day 5 in y (no edge: the end day of A1 has evidence in z1 and z2 only)
        #   or in z1 (edge, witnesses (3, z1) and (5, z1))
        cell = 1 if tag == "morphology-y" else 0
        air = (G((0, 0), ((1, 3),)), G((0, 1), ((2, 2),)), G((0, 2), ((3, 3),)))
        sea = (G((0, cell), ((5, 10),)),)
        units = {0: "z1", 1: "y", 2: "z2"}
        drawn["M1"] = ("m", 5, cell)
        evidence = {"A1": EvidenceExp(6, morphology=1), "M1": EvidenceExp(6)}
        recipe = tracked_recipe("event_membership", close=True)
        if tag == "morphology-y":
            return _tracked_pair("f9r-morphology-y", air, sea, TrackedExpected(
                {}, {}, evidence, {"A1": UNDETERMINED, "M1": NO_PARTNER}, {"a": 1, "m": 1},
                {"a": 0, "m": 0}, {}), lon=_F9_LON3, units=units, a_recipe=recipe, drawn=drawn)
        edge = _prec(3, 5, ("z1",), lag=4, u=9, ta=3, tm=6)
        return _tracked_pair("f9r-morphology-z1", air, sea, TrackedExpected(
            {("A1", "M1"): edge}, {("A1", "M1"): ("z1",)}, evidence, {}, {"a": 1, "m": 1},
            {"a": 0, "m": 0}, {("A1", "M1"): ()}), lon=_F9_LON3, units=units, a_recipe=recipe,
            drawn=drawn)
    if tag == "bridge":
        #   day:  1   2   3   4
        #   A1:  {x} {x}  .  {x}    the track bridges day 3 (max_gap_days=1); x has no local
        #                           event that day (two local events, 1-2 and 4-4)
        #   M1:   .   .  {x}  .     no edge: A1 has no patch on day 3 (contact needs a cell)
        air = (G((0, 0), ((1, 2), (4, 4))),)
        sea = (G((0, 0), ((3, 3),)),)
        drawn["M1"] = ("m", 3, 0)
        return _tracked_pair("f9r-bridge", air, sea, TrackedExpected(
            {}, {}, {"A1": EvidenceExp(3, bridged=1), "M1": EvidenceExp(1)},
            {"A1": UNDETERMINED, "M1": NO_PARTNER}, {"a": 1, "m": 1}, {"a": 0, "m": 0}, {}),
            lon=(0, 1), units={0: "x"}, a_recipe=tracked_recipe("event_membership",
                                                                track_gap=1), drawn=drawn)
    if tag == "endpoint":
        #   exceedance basis, air persistence 3 days. x: event 1-3; y: loose run 3-4 (no
        #   local event: member of the patch with no thermal evidence).
        #   day:  1   2   3      4
        #   A1:  {x} {x} {x,~y} {~y}     the end day 4 has no evidence: no end unit
        #   M1 {x,y} days 6-10: no edge (with the last day WITH evidence, 3, there would be one)
        air = (G((0, 0), ((1, 3),)), G((0, 1), loose=((3, 4),)))
        sea = (G((0, 0), ((6, 10),)), G((0, 1), ((6, 10),)))
        drawn["M1"] = ("m", 6, 0)
        return _tracked_pair("f9r-endpoint", air, sea, TrackedExpected(
            {}, {}, {"A1": EvidenceExp(5, unqualified=2), "M1": EvidenceExp(10)},
            {"A1": UNDETERMINED, "M1": NO_PARTNER}, {"a": 1, "m": 1}, {"a": 0, "m": 0}, {}),
            basis="exceedance", a_kw={"min_days": 3}, drawn=drawn)
    if tag in ("split", "merge"):
        #   three cells x0, x1, x2 on one row; M1 covers the three on days 2-4
        #   split (1 -> 2):  day 1 {x0,x1,x2}, day 2 {x0} {x2}      one event 1-2
        #   merge (2 -> 1):  day 1 {x0} {x2},  day 2 {x0,x1,x2}     one event 1-2
        #   contact on day 2 in two (split) or three (merge) units: ONE contact day
        if tag == "split":
            air = (G((0, 0), ((1, 2),)), G((0, 1), ((1, 1),)), G((0, 2), ((1, 2),)))
            wunits = ("x0", "x2")
        else:
            air = (G((0, 0), ((1, 2),)), G((0, 1), ((2, 2),)), G((0, 2), ((1, 2),)))
            wunits = ("x0", "x1", "x2")
        sea = tuple(G((0, c), ((2, 4),)) for c in range(3))
        drawn["M1"] = ("m", 2, 0)
        n = len(wunits)
        edge = _edge(kind=CONCURRENT, subtype="partial", lag=1, lag_in_window=True,
                     separation=None, i=1, u=4, contact=(2,),
                     witnesses=tuple((2, w) for w in wunits), frac_a=(1, 2), frac_m=(1, 3),
                     phases=tuple((w, 2, 2, ELIGIBLE) for w in wunits))
        # cell-days (unit measure): N = witness unit-days, Q = evidence cell-days of T_X
        measures = {("A1", "M1"): MeasureExp(n, 5, 5, n, 9, 9)}
        return _tracked_pair(f"f9r-{tag}", air, sea, TrackedExpected(
            {("A1", "M1"): edge}, {("A1", "M1"): wunits},
            {"A1": EvidenceExp(5), "M1": EvidenceExp(9)}, {}, {"a": 1, "m": 1},
            {"a": 0, "m": 0}, {("A1", "M1"): tuple((w, 2, 2, 1) for w in wunits)},
            measures=measures), lon=_F9_LON3, units={0: "x0", 1: "x1", 2: "x2"}, drawn=drawn)
    if tag == "frozen":
        #   monitoring, merge_rule new_event. Cells x0, x1, x2:
        #   day:  1     2-3         4             5
        #   A:   {x0} {x0} {x2} {x0,x1,x2}       {x1}
        #   E1 (x0, from day 1) and E2 (x2, from day 2) join on day 4 and are frozen into E3,
        #   which starts on day 1 (the earliest absorbed day) and is the only node.
        #   M1 in x1 days 4-6: contact on days 4 and 5 in x1
        air = (G((0, 0), ((1, 4),)), G((0, 2), ((2, 4),)), G((0, 1), ((4, 5),)))
        sea = (G((0, 1), ((4, 6),)),)
        drawn = {"A3": ("a", 1, 0), "M1": ("m", 4, 1)}
        edge = _edge(kind=CONCURRENT, subtype="partial", lag=3, lag_in_window=True,
                     separation=None, i=2, u=6, contact=(4, 5), witnesses=wit("x1", 4, 5),
                     frac_a=(2, 5), frac_m=(2, 3), phases=(("x1", 4, 5, ELIGIBLE),))
        return _tracked_pair("f9r-frozen", air, sea, TrackedExpected(
            {("A3", "M1"): edge}, {("A3", "M1"): ("x1",)},
            {"A3": EvidenceExp(9), "M1": EvidenceExp(3)}, {}, {"a": 1, "m": 1},
            {"a": 2, "m": 0}, {("A3", "M1"): (("x1", 4, 5, 2),)}),
            lon=_F9_LON3, units={0: "x0", 1: "x1", 2: "x2"}, mode="monitoring", drawn=drawn)
    raise ValueError(tag)


def real_f11(tag: str = "base") -> RealTrackedCase:
    """F11 on the grid. Target j = lat [0, 1] x lon [0, 1]; the air row lat [0, 1] has
    three columns W, C, E of 1/3 degree, so each piece is exactly 1/3 of j (symmetry in
    longitude). theta = 0.3 (base, foreign-phase) or 0.5 (filtered), epsilon = 0.001.

    - base: A7 in W days 4-5 and A8 in E day 6 (two tracked events: their patches never
      overlap); M3 in j days 4-6 and M7 days 30-34. One compound phase in j, days 4-6, fed by the
      local events; links (j, 4, 6) with contributions 2 (A7) and 1 (A8).
    - foreign-phase: A9 in E days 1-3 precedes M3 (separation 0); its endpoint witness (4, j)
      lies in the phase but a precedence never links: zero links.
    - filtered: two air rows (lat [0, 0.5] and [0.5, 1]); A7 fills the W column (two
      cells) on days 4-5; a one-cell local event in the upper E cell on day 4 is dropped by the
      area filter (``MinArea`` of 2 cells), so it is in no node. Day 4: the air side of j holds
      W and half of E, f = 1/3 + ~1/6 ~ 0.49998 >= 0.45 (present); day 5 only W, f = 1/3
      (absent). A7 - M3 has contact on day 4 only. Counting member cells only would give
      f = 1/3 on day 4 and no edge.
    """
    G = GCell
    theta = 0.45 if tag == "filtered" else 0.3
    last = 40
    lat_air = (0, 0.5, 1) if tag == "filtered" else (0, 1)
    if tag == "filtered":
        air = (G((0, 0), ((4, 5),)), G((1, 0), ((4, 5),)), G((1, 2), ((4, 4),)))
    else:
        air = (G((0, 0), ((4, 5),)), G((0, 2), ((6, 6),) if tag == "base" else
                                           ((1, 3), (6, 6))))
    sea = (G((0, 0), ((4, 6), (30, 34))),)
    name = f"f11r-{tag}"
    fa = tracked_mask("a", air, lon_edges=TRACK_W, lat_edges=lat_air, last=last,
                      run_id=f"{name}-ahw")
    fm = tracked_mask("m", sea, lon_edges=(0, 1), last=last, run_id=f"{name}-mhw")
    a = track_side(fa, tracked_recipe("event_membership",
                                      min_cells=2 if tag == "filtered" else None))
    m = track_side(fm, tracked_recipe("event_membership"))
    overlap = xhw.build_overlap_table(fa.mask, fm.mask)
    drawn = {"A7": ("a", 4, 0), "M3": ("m", 4, 0), "M7": ("m", 30, 0)}
    par = Params(3, (-10, 10), "event_membership", (0, last))
    if tag == "filtered":
        edges = {("A7", "M3"): _edge(
            kind=CONCURRENT, subtype="a_in_m", lag=0, lag_in_window=True, separation=None, i=2,
            u=3, contact=(4,), witnesses=wit("j", 4), frac_a=(1, 2), frac_m=(1, 3),
            phases=(("j", 4, 4, ELIGIBLE),))}
        exp = TrackedExpected(edges, {("A7", "M3"): ("j",)}, {"A7": EvidenceExp(4),
                              "M3": EvidenceExp(3), "M7": EvidenceExp(5)},
                              {"M7": NO_PARTNER}, {"a": 1, "m": 2}, {"a": 0, "m": 0},
                              {("A7", "M3"): (("j", 4, 4, 1),)})
    else:
        drawn["A8"] = ("a", 6, 2)
        edges = {
            ("A7", "M3"): _edge(
                kind=CONCURRENT, subtype="a_in_m", lag=0, lag_in_window=True, separation=None,
                i=2, u=3, contact=(4, 5), witnesses=wit("j", 4, 5), frac_a=(2, 2),
                frac_m=(2, 3), phases=(("j", 4, 6, ELIGIBLE),)),
            ("A8", "M3"): _edge(
                kind=CONCURRENT, subtype="a_in_m", lag=-2, lag_in_window=True, separation=None,
                i=1, u=3, contact=(6,), witnesses=wit("j", 6), frac_a=(1, 1), frac_m=(1, 3),
                phases=(("j", 4, 6, ELIGIBLE),))}
        units = {("A7", "M3"): ("j",), ("A8", "M3"): ("j",)}
        links = {("A7", "M3"): (("j", 4, 6, 2),), ("A8", "M3"): (("j", 4, 6, 1),)}
        evidence = {"A7": EvidenceExp(2), "A8": EvidenceExp(1), "M3": EvidenceExp(3),
                    "M7": EvidenceExp(5)}
        n_a = 2
        if tag == "foreign-phase":
            drawn["A9"] = ("a", 1, 2)
            edges[("A9", "M3")] = _prec(3, 4, ("j",), lag=3, u=6, ta=3, tm=3)
            units[("A9", "M3")] = ("j",)
            links[("A9", "M3")] = ()
            evidence["A9"] = EvidenceExp(3)
            n_a = 3
        exp = TrackedExpected(edges, units, evidence, {"M7": NO_PARTNER}, {"a": n_a, "m": 2},
                              {"a": 0, "m": 0}, links)
    spec = xhw.CouplingSpec(
        strategy="mask_first", phenomena=("ahw", "mhw"), spatial_rule="coupling_grid",
        spatial_params=(("grid", overlap.checksum), ("remap", "fractional_coverage"),
                        ("binarization_threshold", theta)),
        lag_window_days=par.lag_window, membership_basis=par.basis,
        min_phase_days=par.min_phase_days, matching="many_to_many")
    w = tuple((ORIGIN + np.timedelta64(d, "D")).astype("datetime64[ns]") for d in par.window)
    with warnings.catch_warnings():
        # the AHW and MHW profiles declare different day definitions
        warnings.simplefilter("ignore", xhw.XHWDataQualityWarning)
        phases = xhw.build_compound_phases((fa.mask, fa.catalog), (fm.mask, fm.catalog), spec,
                                           window=w, overlap=overlap, tolerance=1e-3)
    return RealTrackedCase(name, "coupling_grid", a, m, drawn, {0: "j"}, par, exp,
                           overlap=overlap, theta=theta, epsilon=1e-3, phases=phases)


REAL_TRACKED_CASES = {
    **{f"f9r-{t}": (lambda t=t: real_f9(t)) for t in (
        "start-x", "start-y", "two-units", "morphology-y", "morphology-z1", "bridge",
        "endpoint", "split", "merge", "mixed", "gap", "frozen")},
    **{f"f11r-{t}": (lambda t=t: real_f11(t)) for t in ("base", "foreign-phase", "filtered")},
}


# --- f9r-gap with a tracked end censored by missing data --------------------------------------
#
#   day:   1    2     3    4    5 ... 10
#   A1:   {x} {x,y}  {y}   ?                 the air cell y has no data on day 4
#   M1:                         {y} ... {y}
#   The last-day cells of A1 are {y}; day 4 is open, day 5 is valid (g = 0): open
#   right 1, so A1 is right censored (missing_data) and its end may move up to day 4.
#   The precedence A1 -> M1 (separation 1 <= S) is PENDING with first_end_censored, and its
#   extent is provisional. Both nodes keep only that pending edge:
#   - A1: its own end is open for lack of data -> undetermined;
#   - M1: the pending edge would make it pending, but its horizon holds the air cell y on day 4
#     (start units {y} over [3, 4]) without data -> undetermined.

def real_f9_gap() -> RealTrackedCase:
    case = real_f9("gap")
    edge = case.expected.edges[("A1", "M1")]._replace(
        status=PENDING, reasons=("first_end_censored",), provisional=True)
    expected = case.expected._replace(
        edges={("A1", "M1"): edge}, states={"A1": UNDETERMINED, "M1": UNDETERMINED}, p5=())
    return RealTrackedCase(case.name, case.rule, case.a, case.m, case.drawn, case.units,
                           case.params, expected, note="Tracked end censored by missing data")


REAL_TRACKED_CASES["f9r-gap"] = real_f9_gap


# --- tracked sides on coastal pairs and the coupling grid -------------------------------------
#
# Kept apart from REAL_TRACKED_CASES: the monitoring case holds a candidate, which the oracle of
# the abstract fixtures omit. Grid measures are in km2 day (``GRID_3B_MEASURES``).

def _sides_3b(name, air, sea, *, lon_a, lon_m=None, lat_a=(0, 1), lat_m=(0, 1), last=12,
              mode="retrospective", air_tracked=True, sea_tracked=True, m_kw=None):
    fa = tracked_mask("a", air, lon_edges=lon_a, lat_edges=lat_a, last=last,
                      run_id=f"{name}-ahw", mode=mode)
    fm = tracked_mask("m", sea, lon_edges=lon_m or lon_a, lat_edges=lat_m, last=last,
                      run_id=f"{name}-mhw", mode=mode, **(m_kw or {}))
    a = track_side(fa, tracked_recipe("event_membership"), mode=mode) if air_tracked else fa
    m = track_side(fm, tracked_recipe("event_membership"), mode=mode) if sea_tracked else fm
    return a, m


def real_3b(tag: str) -> RealTrackedCase:
    G = GCell
    if tag == "mixed-sea":
        #   same_support, the air by cells, the sea tracked; cells x (0) and y (1), S = 1
        #   day:  1  2  3  4   5    6     7   8  9
        #   A1:   y  y  y  .                          air event of cell y, 1-3
        #   M1:              {y} {x,y} {x}            one tracked marine event 5-7
        #   A2:                              x  x     air event of cell x, 8-9
        #   A1 -> M1: end of A1 (3, y), start of M1 (5, y): separation 1, lag 4
        #   M1 -> A2: end of M1 (7, x), start of A2 (8, x): separation 0, lag 5 - 8 = -3
        a, m = _sides_3b("x3b-mixed-sea", (G((0, 1), ((1, 3),)), G((0, 0), ((8, 9),))),
                         (G((0, 1), ((5, 6),)), G((0, 0), ((6, 7),))), lon_a=_F9_LON,
                         air_tracked=False)
        edges = {("A1", "M1"): _prec(3, 5, ("y",), lag=4, u=6, ta=3, tm=3),
                 ("A2", "M1"): _prec(7, 8, ("x",), lag=-3, u=5, ta=2, tm=3,
                                     kind=M_PRECEDES_A)}
        exp = TrackedExpected(edges, {("A1", "M1"): ("y",), ("A2", "M1"): ("x",)},
                              {"M1": EvidenceExp(4)}, {}, {"a": 2, "m": 1}, {"a": 0, "m": 0},
                              {("A1", "M1"): (), ("A2", "M1"): ()})
        return RealTrackedCase("x3b-mixed-sea", SAME_SUPPORT, a, m,
                               {"A1": ("a", 1, 1), "A2": ("a", 8, 0), "M1": ("m", 5, 1)},
                               _F9_UNITS, Params(1, (-10, 10), "event_membership", (0, 12)),
                               exp)
    if tag == "monitoring":
        #   monitoring, cut on day 10 (the last day, W reaches it), S = 3; the air tracked, the
        #   sea by cells with a marine persistence of 2 days.
        #   A1 tracked in x, days 4-6; A2 tracked in y, days 7-8 (no shared cell: two events)
        #   the sea has one exceedance day, x on day 10 (the cut): a candidate row (Mc)
        #   A1: its end unit x over [7, 10] holds the candidate on day 10 -> pending
        #   A2: its end unit y over [9, 12] passes the cut: days 11-12 are the future -> pending
        #   Mc: a candidate makes no edge and is pending because no data are missing
        a, m = _sides_3b("x3b-monitoring", (G((0, 0), ((4, 6),)), G((0, 1), ((7, 8),))),
                         (G((0, 0), loose=((10, 10),)),), lon_a=_F9_LON, last=10,
                         mode="monitoring", sea_tracked=False, m_kw={"min_days": 2})
        exp = TrackedExpected({}, {}, {"A1": EvidenceExp(3), "A2": EvidenceExp(2)},
                              {"A1": PENDING, "A2": PENDING, "Mc": PENDING},
                              {"a": 2, "m": 1}, {"a": 0, "m": 0}, {})
        return RealTrackedCase("x3b-monitoring", SAME_SUPPORT, a, m,
                               {"A1": ("a", 4, 0), "A2": ("a", 7, 1), "Mc": ("m", 10, 0)},
                               _F9_UNITS, Params(3, (-10, 10), "event_membership", (0, 10)),
                               exp)
    if tag == "grid-two-units":
        #   coupling_grid: targets j = lon [0, 1] and k = lon [1, 2] (lat [0, 1]); the air rows
        #   L = lat [-0.6, 0.4] and H = [0.4, 1.4], columns aligned with the targets.
        #   A1: one tracked patch on (H, 0) and (H, 1), day 4; each covers ~0.6 of its target
        #   (present with theta 0.5). M1: one tracked patch on j and k, days 3-5.
        #   One edge with two units: contact (4, j) and (4, k), ONE contact day.
        a, m = _sides_3b("x3b-grid", (G((1, 0), ((4, 4),)), G((1, 1), ((4, 4),))),
                         (G((0, 0), ((3, 5),)), G((0, 1), ((3, 5),))), lon_a=(0, 1, 2),
                         lat_a=(-0.6, 0.4, 1.4), last=8)
        edge = _edge(kind=CONCURRENT, subtype="a_in_m", lag=-1, lag_in_window=True,
                     separation=None, i=1, u=3, contact=(4,), witnesses=((4, "j"), (4, "k")),
                     frac_a=(1, 1), frac_m=(1, 3))
        exp = TrackedExpected({("A1", "M1"): edge}, {("A1", "M1"): ("j", "k")},
                              {"A1": EvidenceExp(2), "M1": EvidenceExp(6)}, {},
                              {"a": 1, "m": 1}, {"a": 0, "m": 0}, {("A1", "M1"): ()})
        overlap = xhw.build_overlap_table(a.mask, m.mask)
        return RealTrackedCase("x3b-grid-two-units", "coupling_grid", a, m,
                               {"A1": ("a", 4, 2), "M1": ("m", 3, 0)}, {0: "j", 1: "k"},
                               Params(1, (-10, 10), "event_membership", (0, 8)), exp,
                               overlap=overlap, theta=0.5, epsilon=1e-3)
    raise ValueError(tag)


#: N, Q, Q native per side of the grid case, km2 day: the air pieces p of (H, 0) in j and of
#: (H, 1) in k (same area by symmetry in longitude), the whole air cells c, the target cells.
_P2 = sphere(0.4, 1, 0, 1)
GRID_3B_MEASURES = MeasureExp(2 * _P2, 2 * _P2, 2 * sphere(0.4, 1.4, 0, 1),
                              2 * _P2, 6 * sphere(0, 1, 0, 1), 6 * sphere(0, 1, 0, 1))

REAL_TRACKED_3B = {f"x3b-{t}": (lambda t=t: real_3b(t))
                   for t in ("mixed-sea", "monitoring", "grid-two-units")}


def real_3b_coastal() -> RealTrackedCase:
    """coastal_pairs with both sides tracked; the geometry of F3 (ties="all": every land cell
    pairs with both sea cells, four units L1-O1, L1-O2, L2-O1, L2-O2), persistence of 1 day.

    day:   2    3    4        5     6
    A1:   {L1} {L1} {L1,L2}  {L2}            one tracked air event 2-5 (5 member cell-days)
    M1:             {O1,O2}  {O1,O2} {O1,O2}  one tracked marine event 4-6 (6 cell-days)
    contact: day 4 in the four units, day 5 in L2-O1 and L2-O2: two contact days, six witness
    rows, four units; lag 2, partial; T_A = {2, 3, 4, 5}, T_M = {4, 5, 6}.
    With 2 m2 per cell (``COASTAL_3B_MEASURES``): N_A counts each land cell once per day
    (day 4: L1, L2; day 5: L2) = 3 x 2 = 6, although it lies in two pairs; N_M: O1 and O2 on
    days 4 and 5 = 8; Q_A = Q native A = 5 x 2 = 10; Q_M = Q native M = 6 x 2 = 12.
    The case carries its PairsTable in ``phases`` (RealTrackedCase has no pairs field)."""
    a = make_side("a", (CellSpec("L1", ((2, 4),), labels=("a1",), lat=0.0, lon=-0.1),
                        CellSpec("L2", ((4, 5),), labels=("a2",), lat=0.0, lon=0.1)),
                  last=9, run_id="x3b-coastal-ahw", domain="air_over_land", min_days=1)
    m = make_side("m", (CellSpec("O1", ((4, 6),), labels=("m1",), lat=-0.1, lon=0.0),
                        CellSpec("O2", ((4, 6),), labels=("m2",), lat=0.1, lon=0.0)),
                  last=9, run_id="x3b-coastal-mhw", domain="ocean", min_days=1)
    ta = track_side(a.fixture, tracked_recipe("event_membership"))
    tm = track_side(m.fixture, tracked_recipe("event_membership"))
    pairs = _build_pairs(a, m, ties="all")
    ds = pairs.dataset
    units = {k: f"{a.cells[(0, int(ds['pair_land_index_x'].values[k]))]}-"
                f"{m.cells[(0, int(ds['pair_sea_index_x'].values[k]))]}"
             for k in range(pairs.n_pairs)}
    names = ("L1-O1", "L1-O2", "L2-O1", "L2-O2")
    edge = _edge(kind=CONCURRENT, subtype="partial", lag=2, lag_in_window=True, separation=None,
                 i=2, u=5, contact=(4, 5),
                 witnesses=tuple(sorted([(4, n) for n in names] + [(5, "L2-O1"),
                                                                   (5, "L2-O2")])),
                 frac_a=(2, 4), frac_m=(2, 3))
    exp = TrackedExpected({("A1", "M1"): edge}, {("A1", "M1"): names},
                          {"A1": EvidenceExp(5), "M1": EvidenceExp(6)}, {}, {"a": 1, "m": 1},
                          {"a": 0, "m": 0}, {("A1", "M1"): ()})
    return RealTrackedCase("x3b-coastal", COASTAL_PAIRS, ta, tm,
                           {"A1": ("a", 2, 0), "M1": ("m", 4, 0)}, units,
                           Params(1, (-10, 10), "event_membership", (0, 9)), exp,
                           overlap=None, phases=pairs)


COASTAL_3B_MEASURES = MeasureExp(6.0, 10.0, 10.0, 8.0, 12.0, 12.0)
REAL_TRACKED_3B["x3b-coastal"] = real_3b_coastal


# --- tracked coastal unions and column projection ---------------------------------------------

def real_3b_coastal_inland() -> RealTrackedCase:
    """x3b-coastal plus an inland land cell L3 (lon 2, about 222 km from the sea, no pair) with
    its own tracked event A2 on days 8-9. A2 holds thermal evidence (2 cell-days) but
    feeds no unit: it is a node with ``no_support`` (undetermined), never
    ``no_thermal_evidence``. The edge A1 - M1 is that of x3b-coastal."""
    base = real_3b_coastal()
    a = make_side("a", (CellSpec("L1", ((2, 4),), labels=("a1",), lat=0.0, lon=-0.1),
                        CellSpec("L2", ((4, 5),), labels=("a2",), lat=0.0, lon=0.1),
                        CellSpec("L3", ((8, 9),), labels=("a3",), lat=0.0, lon=2.0)),
                  last=9, run_id="x3b-inland-ahw", domain="air_over_land", min_days=1)
    m = make_side("m", (CellSpec("O1", ((4, 6),), labels=("m1",), lat=-0.1, lon=0.0),
                        CellSpec("O2", ((4, 6),), labels=("m2",), lat=0.1, lon=0.0)),
                  last=9, run_id="x3b-inland-mhw", domain="ocean", min_days=1)
    ta = track_side(a.fixture, tracked_recipe("event_membership"))
    tm = track_side(m.fixture, tracked_recipe("event_membership"))
    pairs = _build_pairs(a, m, ties="all")
    ds = pairs.dataset
    units = {}
    for k in range(pairs.n_pairs):
        land = a.cells[(0, int(ds["pair_land_index_x"].values[k]))]
        sea = m.cells[(0, int(ds["pair_sea_index_x"].values[k]))]
        units[k] = f"{land}-{sea}"
    exp = base.expected._replace(
        evidence={**base.expected.evidence, "A2": EvidenceExp(2)},
        states={"A2": NO_SUPPORT}, n_nodes={"a": 2, "m": 1})
    return RealTrackedCase("x3b-coastal-inland", COASTAL_PAIRS, ta, tm,
                           {"A1": ("a", 2, 0), "A2": ("a", 8, 2), "M1": ("m", 4, 0)}, units,
                           base.params, exp, phases=pairs)


def real_3d(tag: str) -> RealTrackedCase:
    G = GCell
    if tag == "col-5a":
        #   Shared grid: two columns c0, c1 of 100 m2, layers 0-5 and 5-20 m, phi 0.5, coverage 1,
        #   epsilon 0.001. A1 tracked on both air cells, day 4. M1 tracked on the 5-20 m voxels:
        #   day 3 {(5-20, c0)}, day 4 {(5-20, c0), (5-20, c1)}; each column f = 1500/2000 = 0.75.
        #   Contact (4, c0) and (4, c1): one day, two units; lag -1, a_in_m.
        #   COL_5A_MEASURES: air N = Q = Q native = 2 x 100 = 200 m2 day; volume
        #   N = 2 x 1500 = 3000, Q = Q native = 3 voxel-days x 1500 = 4500 m3 day.
        a, _ = real_side("a", (G((0, 0), ((4, 4),), ("a1",)), G((0, 1), ((4, 4),), ("a2",))),
                         lat_edges=_CELL, lon_edges=(-0.5, 0.5, 1.5), last=6,
                         run_id="x3d-col5a-ahw", area_m2=100.0)
        m, _ = real_side("m", (G((1, 0, 0), ((3, 4),), ("m1",)),
                               G((1, 0, 1), ((4, 4),), ("m2",))),
                         lat_edges=_CELL, lon_edges=(-0.5, 0.5, 1.5), z_edges=(0, 5, 20),
                         last=6, run_id="x3d-col5a-mhw", area_m2=100.0)
        edge = _edge(kind=CONCURRENT, subtype="a_in_m", lag=-1, lag_in_window=True,
                     separation=None, i=1, u=2, contact=(4,), witnesses=((4, "c0"), (4, "c1")),
                     frac_a=(1, 1), frac_m=(1, 2))
        exp = TrackedExpected({("A1", "M1"): edge}, {("A1", "M1"): ("c0", "c1")},
                              {"A1": EvidenceExp(2), "M1": EvidenceExp(3)}, {},
                              {"a": 1, "m": 1}, {"a": 0, "m": 0}, {("A1", "M1"): ()})
        return RealTrackedCase(
            "x3d-col-5a", "column_projection",
            track_side(a, tracked_recipe("event_membership")),
            track_side(m, tracked_recipe("event_membership")),
            {"A1": ("a", 4, 0), "M1": ("m", 3, 2)}, {0: "c0", 1: "c1"},
            Params(1, (-10, 10), "event_membership", (0, 6)), exp, epsilon=1e-3)
    if tag == "col-5b":
        #   Different grids: volume cell j = lat [0, 1] x lon [0, 1] (spherical area), air west
        #   lon [-0.5, 0.5] and east [0.5, 1.5] (two halves of j, HALF each). A1 tracked on both
        #   air cells, day 4 (air f = 1); M1 tracked on the 5-20 m voxel, day 4 (f = 0.75).
        #   theta = phi = 0.5, epsilon 0. Contact (4, c); equal_interval, lag 0.
        #   COL_5B_MEASURES: air N = Q = 2 HALF (km2 day), Q native = both whole air cells;
        #   volume w = AJ_M2 x 15: N = w (HALF/AJ twice), Q = w (E_j = AJ), Q native = w.
        a, _ = real_side("a", (G((0, 0), ((4, 4),), ("a1",)), G((0, 1), ((4, 4),), ("a2",))),
                         lat_edges=(0, 1), lon_edges=(-0.5, 0.5, 1.5), last=6,
                         run_id="x3d-col5b-ahw")
        m, _ = real_side("m", (G((1, 0, 0), ((4, 4),), ("m1",)),), lat_edges=(0, 1),
                         lon_edges=(0, 1), z_edges=(0, 5, 20), last=6, run_id="x3d-col5b-mhw",
                         area_m2=AJ_M2)
        edge = _edge(kind=CONCURRENT, subtype="equal_interval", lag=0, lag_in_window=True,
                     separation=None, i=1, u=1, contact=(4,), witnesses=((4, "c"),),
                     frac_a=(1, 1), frac_m=(1, 1))
        exp = TrackedExpected({("A1", "M1"): edge}, {("A1", "M1"): ("c",)},
                              {"A1": EvidenceExp(2), "M1": EvidenceExp(1)}, {},
                              {"a": 1, "m": 1}, {"a": 0, "m": 0}, {("A1", "M1"): ()})
        return RealTrackedCase(
            "x3d-col-5b", "column_projection",
            track_side(a, tracked_recipe("event_membership")),
            track_side(m, tracked_recipe("event_membership")),
            {"A1": ("a", 4, 0), "M1": ("m", 4, 1)}, {0: "c"},
            Params(1, (-10, 10), "event_membership", (0, 6)), exp,
            overlap=xhw.build_overlap_table(a.mask, m.mask), theta=0.5, epsilon=0.0)
    if tag == "grid-bands":
        #   coupling_grid, targets j, k, l (lon [0,1], [1,2], [2,3]); air rows L, H as in
        #   x3b-grid-two-units; S = 0, W = [0, 12].
        #   A1 tracked on (H,0), (H,1) day 4; M1 tracked on j, k days 3-5: the edge of
        #   x3b-grid-two-units (bands of 1 and 2 units split j and k).
        #   A2 tracked on (H,2) days 8-9 (unit l); M2 tracked on l days 1-2. No common unit-day
        #   and no end in the same unit within S = 0: both without edge.
        #   A2: own (8-9, l), end l over [10, 10], start l over [7, 7]: the sea is absent there
        #   with data -> no_partner. M2: own (1-2, l), end l over [3, 3], start l over [0, 0]:
        #   the air of l is absent with data -> no_partner.
        a = track_side(tracked_mask("a", (G((1, 0), ((4, 4),)), G((1, 1), ((4, 4),)),
                                          G((1, 2), ((8, 9),))),
                                    lon_edges=(0, 1, 2, 3), lat_edges=(-0.6, 0.4, 1.4),
                                    last=12, run_id="x3d-bands-ahw"),
                       tracked_recipe("event_membership"))
        m = track_side(tracked_mask("m", (G((0, 0), ((3, 5),)), G((0, 1), ((3, 5),)),
                                          G((0, 2), ((1, 2),))),
                                    lon_edges=(0, 1, 2, 3), last=12, run_id="x3d-bands-mhw"),
                       tracked_recipe("event_membership"))
        edge = _edge(kind=CONCURRENT, subtype="a_in_m", lag=-1, lag_in_window=True,
                     separation=None, i=1, u=3, contact=(4,), witnesses=((4, "j"), (4, "k")),
                     frac_a=(1, 1), frac_m=(1, 3))
        exp = TrackedExpected({("A1", "M1"): edge}, {("A1", "M1"): ("j", "k")},
                              {"A1": EvidenceExp(2), "M1": EvidenceExp(6),
                               "A2": EvidenceExp(2), "M2": EvidenceExp(2)},
                              {"A2": NO_PARTNER, "M2": NO_PARTNER}, {"a": 2, "m": 2},
                              {"a": 0, "m": 0}, {("A1", "M1"): ()})
        return RealTrackedCase(
            "x3d-grid-bands", "coupling_grid", a, m,
            {"A1": ("a", 4, 3), "A2": ("a", 8, 5), "M1": ("m", 3, 0), "M2": ("m", 1, 2)},
            {0: "j", 1: "k", 2: "l"}, Params(0, (-10, 10), "event_membership", (0, 12)), exp,
            overlap=xhw.build_overlap_table(a.mask, m.mask), theta=0.5, epsilon=1e-3)
    raise ValueError(tag)


COL_5A_MEASURES = MeasureExp(200.0, 200.0, 200.0, 3000.0, 4500.0, 4500.0)
COL_5B_MEASURES = MeasureExp(2 * HALF, 2 * HALF,
                             sphere(0, 1, -0.5, 0.5) + sphere(0, 1, 0.5, 1.5),
                             AJ_M2 * 15, AJ_M2 * 15, AJ_M2 * 15)
REAL_TRACKED_3D = {f"x3d-{t}": (lambda t=t: real_3d(t))
                   for t in ("col-5a", "col-5b", "grid-bands")}
REAL_TRACKED_3D["x3b-coastal-inland"] = real_3b_coastal_inland
