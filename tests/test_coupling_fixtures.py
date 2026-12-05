# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Check hand-written cases F1-F11 against an independent brute-force oracle.

The oracle enumerates every pair of events and every (day, unit) by brute force. It reads only
arrays of the masks (``exceedance``, ``event_membership``, ``valid``, ``domain_mask``, ``lat``,
``lon``), the columns of the catalogs (dates, location, censoring flags and reason,
``qualified``, the catalog run id) and, in ``coastal_pairs``, which pairs the pairs table holds;
or the abstract Python data of F9-F11. The oracle is independent of the coupling implementation.

The mutation tests use ``mut`` to break individual rules and check that the literals detect it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import NamedTuple

import numpy as np
import pytest
from _coupling_fixtures import (
    A_PRECEDES_M,
    ACCEPTED,
    AGG_CASES,
    CELL_CASES,
    COASTAL_PAIRS,
    CONCURRENT,
    ELIGIBLE,
    F11_CATALOGS,
    M_PRECEDES_A,
    NO_PARTNER,
    NO_SUPPORT,
    NOT_ELIGIBLE,
    PENDING,
    PENDING_LAG,
    REAL_ATOL,
    REAL_CASES,
    REAL_RTOL,
    REAL_TRACKED_CASES,
    SAME_SUPPORT,
    TRACK_W,
    TRACKED_CASES,
    UNDETERMINED,
    EdgeExp,
    EvidenceExp,
    GCell,
    MeasureExp,
    NodeKey,
    Params,
    TrackedSide,
    _runs,
    analysis_window,
    case_f11,
    check_chain,
    coupling_spec,
    day_number,
    sphere,
    track_side,
    tracked_mask,
    tracked_recipe,
)

import xhw

CELLS = {name: build() for name, build in CELL_CASES.items()}
TRACKED = {name: build() for name, build in TRACKED_CASES.items()}
AGG = {name: build() for name, build in AGG_CASES.items()}
UNBOUNDED = 10**6               # slack of an end that touches the edge of the source
WINDOW_END = 2                  # censor_reason bit


# --- shared rules: classify one pair of events ----------------------------------------------

@dataclass(frozen=True)
class Ev:
    """One event: observed ends ``s``/``e`` and the feasible extremes of a censored end
    (``s_lo`` <= s, ``e_hi`` >= e; equal to them when the end is known)."""

    key: object
    s: int
    e: int
    left: bool = False
    right: bool = False
    qualified: bool = True
    s_lo: int | None = None
    e_hi: int | None = None
    cell: tuple = ()
    reason: int = 0

    def __post_init__(self):
        if self.s_lo is None:
            object.__setattr__(self, "s_lo", self.s)
        if self.e_hi is None:
            object.__setattr__(self, "e_hi", self.e)


def _signs(lo: int, hi: int) -> set:
    return {s for s in (-1, 0, 1) if (s < 0 and lo < 0) or (s == 0 and lo <= 0 <= hi)
            or (s > 0 and hi > 0)}


def _class(ds: int, de: int) -> str:
    """Temporal class from sign(start_A - start_M) and sign(end_A - end_M)."""
    if ds == 0 and de == 0:
        return "equal_interval"
    if ds >= 0 and de <= 0:
        return "a_in_m"
    if ds <= 0 and de >= 0:
        return "m_in_a"
    return "partial"


def subtype_of(a: Ev, m: Ev, observed_only: bool) -> str:
    """Subtype certain over every feasible order of the two starts and of the two ends."""
    if observed_only:
        return _class(int(np.sign(a.s - m.s)), int(np.sign(a.e - m.e)))
    starts = _signs(a.s_lo - m.s, a.s - m.s_lo)
    ends = _signs(a.e - m.e_hi, a.e_hi - m.e)
    found = {_class(x, y) for x in starts for y in ends}
    return found.pop() if len(found) == 1 else "undetermined"


def classify(a: Ev, m: Ev, par: Params, contact, prec_fn, ta, tm, joint_valid, mut=None):
    """The edge of one pair of events, or None.

    ``contact`` are the (day, unit) pairs with both parents present; ``prec_fn(first_is_a)``
    gives the endpoint witnesses of a precedence (empty if no unit holds both endpoints);
    ``ta``/``tm`` the active days of each parent in W; ``joint_valid(d)`` whether both sides
    have data on day d."""
    w0, w1 = par.window
    low, high = par.lag_window
    if a.e < w0 or a.s > w1 or m.e < w0 or m.s > w1:
        return None                                     # events that miss the window
    reasons: list[str] = []
    if not (a.qualified and m.qualified):
        leak = mut == "candidate_on_exceedance" or (
            mut == "candidate_on_exceedance_basis" and par.basis == "exceedance")
        if not leak:
            return None              # a candidate has no qualified evidence: no edge
        reasons.append("unqualified_parent")
    lag = (a.s - m.s) if mut == "lag_sign" else (m.s - a.s)
    lag_in_window = None if (a.left or m.left) else (low <= lag <= high)
    separation = None
    provisional = mut != "closed_extent" and (a.left or a.right or m.left or m.right)
    if contact:
        if mut == "min_phase_as_edge" and len({d for d, _ in contact}) < par.min_phase_days:
            return None
        kind, witnesses = CONCURRENT, sorted(contact)
        subtype = subtype_of(a, m, observed_only=mut == "observed_subtype")
    else:
        if a.e < m.s:
            kind, first, second = A_PRECEDES_M, a, m
        elif m.e < a.s:
            kind, first, second = M_PRECEDES_A, m, a
        else:
            return None            # intervals overlap without a witness: no precedence by sign
        separation = second.s - first.e - 1
        limit = par.max_separation_days
        if separation >= limit if mut == "exclusive_S" else separation > limit:
            # a censored decisive end may move across the unobservable days next to it
            if mut == "observed_separation" or not (first.right or second.left):
                return None
            if second.s_lo - first.e_hi - 1 > limit:
                return None
        if not (w0 <= first.e <= w1 and w0 <= second.s <= w1):
            return None
        witnesses = sorted(prec_fn(kind == A_PRECEDES_M))
        if not witnesses:
            return None
        subtype = None
        if first.right:
            reasons.append("first_end_censored")
        if second.left:
            reasons.append("second_start_censored")
    ia = set(range(max(a.s, w0), min(a.e, w1) + 1))
    im = set(range(max(m.s, w0), min(m.e, w1) + 1))
    d_days = sorted({d for d, _ in contact})
    observed_days = {d for d in d_days if joint_valid(d)}
    jv_a = {d for d in ta if joint_valid(d)}
    jv_m = {d for d in tm if joint_valid(d)}
    return EdgeExp(
        kind=kind, subtype=subtype, lag=lag, lag_in_window=lag_in_window, separation=separation,
        i=len(ia & im), u=len(ia | im), contact=tuple(d_days), witnesses=tuple(witnesses),
        frac_a=(len(d_days), len(ta)), frac_m=(len(d_days), len(tm)),
        status=PENDING if reasons else ACCEPTED, reasons=tuple(sorted(reasons)),
        unobserved=tuple(sorted(set(d_days) - observed_days)),
        observed=((len(observed_days), len(jv_a)), (len(observed_days), len(jv_m))),
        provisional=bool(provisional))


def eligibility(edge: EdgeExp, mut=None) -> str:
    """Eligibility of the local phase relation behind a phase link."""
    if mut == "phase_without_eligibility":
        return ELIGIBLE
    if edge.lag_in_window is None:
        return PENDING_LAG
    return ELIGIBLE if edge.lag_in_window else NOT_ELIGIBLE


def runs_of(day_list) -> list[list[int]]:
    out, run = [], []
    for d in sorted(day_list) + [None]:
        if run and (d is None or d != run[-1] + 1):
            out.append(run)
            run = []
        if d is not None:
            run.append(d)
    return out


def link_phases(edge: EdgeExp, both: dict, par: Params, mut=None) -> tuple:
    """Phases (runs of days with both sides present in a unit) that hold a CONTACT witness of
    the edge, crossed by day and unit. ``both``: unit -> days with both present."""
    if edge.kind != CONCURRENT:
        return ()
    out = []
    for unit in sorted(both):
        for run in runs_of(both[unit]):
            if len(run) < par.min_phase_days:
                continue
            if mut == "phase_by_day_only":
                hit = any(d in run for d, _ in edge.witnesses)
            else:
                hit = any((d, unit) in set(edge.witnesses) for d in run)
            if hit:
                out.append((unit, run[0], run[-1], eligibility(edge, mut)))
    return tuple(out)


def summarize(edges: dict, isolated, extra=None) -> dict:
    """Degrees, components and totals of the accepted edges (union-find, brute force)."""
    accepted = {k: v for k, v in edges.items() if v.status == ACCEPTED}
    degrees: dict = {}
    parent: dict = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for a, m in accepted:
        degrees[a] = degrees.get(a, 0) + 1
        degrees[m] = degrees.get(m, 0) + 1
        parent[find(a)] = find(m)
    return {"edges": edges, "isolated": isolated, "degrees": degrees,
            "n_components": len({find(x) for x in parent}), **(extra or {})}


# --- oracle for F1-F8: real masks and catalogs ----------------------------------------------

class SideData:
    """Plain arrays of one side (its mask and its single catalog), by cell and day number."""

    def __init__(self, side: str, fixture, mut=None):
        ds, cat = fixture.mask.dataset, fixture.catalog.dataset
        days_ = day_number(ds["time"].values)
        self.at = {int(d): k for k, d in enumerate(days_)}
        self.first, self.last = int(days_[0]), int(days_[-1])

        def layer(name):
            return np.asarray(ds[name].transpose("time", "y", "x").values, bool)

        self.exc, self.mem, self.valid = layer("exceedance"), layer("event_membership"), \
            layer("valid")
        self.domain = np.asarray(ds["domain_mask"].transpose("y", "x").values, bool)
        self.lat = np.asarray(ds["lat"].transpose("y", "x").values)
        self.lon = np.asarray(ds["lon"].transpose("y", "x").values)
        self.monitoring = fixture.catalog.analysis_mode == "monitoring"
        self.mut = mut
        run = fixture.catalog.provenance.run_id
        first, last = day_number(cat["start"].values), day_number(cat["end"].values)
        self.events: dict = {}
        for k in range(first.size):
            cell = (int(cat["index_y"].values[k]), int(cat["index_x"].values[k]))
            s, e = int(first[k]), int(last[k])
            left, right = bool(cat["left_censored"].values[k]), bool(
                cat["right_censored"].values[k])
            ev = Ev(NodeKey(side, run, int(cat["event_id"].values[k])), s, e, left, right,
                    bool(cat["qualified"].values[k]),
                    s_lo=s - self.open_days(cell, s, -1) if left else s,
                    e_hi=(e + (UNBOUNDED if mut == "unbounded_censored_end"
                               else self.open_days(cell, e, +1)) if right else e),
                    cell=cell, reason=int(cat["censor_reason"].values[k]))
            self.events.setdefault(cell, []).append(ev)

    def flag(self, cell, day, basis) -> bool:
        k = self.at.get(day)
        if k is None:
            return False
        if basis == "event_membership":
            return bool(self.mem[k][cell])
        return bool(self.exc[k][cell] and self.mem[k][cell])

    def present(self, ev: Ev, day, basis) -> bool:
        if not (ev.s <= day <= ev.e):
            return False
        if not ev.qualified:          # a candidate has no membership: never present
            k = self.at.get(day)
            leak = self.mut == "candidate_on_exceedance" or (
                self.mut == "candidate_on_exceedance_basis" and basis == "exceedance")
            return leak and k is not None and bool(self.exc[k][ev.cell])
        return self.flag(ev.cell, day, basis)

    def observed(self, cell, day) -> bool:
        k = self.at.get(day)
        return k is not None and bool(self.valid[k][cell])

    def open_days(self, cell, day, step) -> int:
        """Unobservable days next to ``day`` in direction ``step``; unbounded at the source
        edge."""
        n, d = 0, day + step
        while not self.observed(cell, d):
            if d not in self.at:
                return UNBOUNDED
            n, d = n + 1, d + step
        return n

    def candidate_on(self, cell, day) -> bool:
        return any(not ev.qualified and ev.s <= day <= ev.e for ev in self.events.get(cell, ()))

    def candidate_stuck(self, cell, day) -> bool:
        """A candidate covering ``day`` with an end open on a source day without data, or at
        the start of the source: waiting for more days cannot resolve it."""
        for ev in self.events.get(cell, ()):
            if not ev.qualified and ev.s <= day <= ev.e:
                before, after = ev.s - 1, ev.e + 1
                if before < self.first or not self.observed(cell, before):
                    return True
                if after <= self.last and not self.observed(cell, after):
                    return True
        return False

    def loose(self, cell, day) -> bool:
        k = self.at.get(day)
        return k is not None and bool(self.exc[k][cell] and not self.mem[k][cell])

    def context_open(self, cell, day, w0, w1) -> bool:
        """``day`` lies in an exceedance run without membership (and without a catalog row)
        whose run touches an invalid day, an edge of W or an edge of the source."""
        if not self.loose(cell, day):
            return False
        lo, hi = day, day
        while self.loose(cell, lo - 1):
            lo -= 1
        while self.loose(cell, hi + 1):
            hi += 1
        return not (lo - 1 >= w0 and hi + 1 <= w1 and self.observed(cell, lo - 1)
                    and self.observed(cell, hi + 1))


def oracle_units(case, A: SideData, M: SideData) -> dict:
    """Unit label -> (A cell, M cell) with both cells in their domain. ``same_support``: the same
    position with the same centre; ``coastal_pairs``: the rows of the pairs table."""
    pairs = []
    if case.rule == SAME_SUPPORT:
        for cell, name in case.a.cells.items():
            if cell in case.m.cells and A.lat[cell] == M.lat[cell] and A.lon[cell] == M.lon[cell]:
                assert case.m.cells[cell] == name
                pairs.append((name, cell, cell))
    else:
        ds = case.pairs.dataset
        for k in range(ds.sizes["pair"]):
            ca = (int(ds["pair_land_index_y"].values[k]), int(ds["pair_land_index_x"].values[k]))
            cm = (int(ds["pair_sea_index_y"].values[k]), int(ds["pair_sea_index_x"].values[k]))
            pairs.append((f"{case.a.cells[ca]}-{case.m.cells[cm]}", ca, cm))
    return {name: (ca, cm) for name, ca, cm in pairs if A.domain[ca] and M.domain[cm]}


def oracle_cells(case, mut=None) -> dict:
    par, basis = case.params, case.params.basis
    w0, w1 = par.window
    A, M = SideData("a", case.ahw, mut), SideData("m", case.marine, mut)
    units = oracle_units(case, A, M)
    edges: dict = {}
    for unit, (ca, cm) in units.items():
        both = {unit: [d for d in range(w0, w1 + 1)
                       if A.flag(ca, d, basis) and M.flag(cm, d, basis)]}
        for ea in A.events.get(ca, []):
            for em in M.events.get(cm, []):
                contact = [(d, unit) for d in range(w0, w1 + 1)
                           if A.present(ea, d, basis) and M.present(em, d, basis)]

                def prec(first_is_a, ea=ea, em=em, unit=unit):
                    (first, f_side), (second, s_side) = (((ea, A), (em, M)) if first_is_a
                                                         else ((em, M), (ea, A)))
                    if f_side.present(first, first.e, basis) and s_side.present(
                            second, second.s, basis):
                        return [(first.e, unit), (second.s, unit)]
                    return []

                ta = {d for d in range(w0, w1 + 1) if A.present(ea, d, basis)}
                tm = {d for d in range(w0, w1 + 1) if M.present(em, d, basis)}
                edge = classify(ea, em, par, contact, prec, ta, tm,
                                lambda d, ca=ca, cm=cm: A.observed(ca, d) and M.observed(cm, d),
                                mut)
                if edge is None:
                    continue
                edge = edge._replace(phases=link_phases(edge, both, par, mut))
                assert (ea.key, em.key) not in edges, "a pair of events lives in one unit"
                edges[(ea.key, em.key)] = edge
    if mut == "best_parent":
        best: dict = {}
        for (a, m), edge in edges.items():
            if a not in best or (len(edge.contact), m) > (len(edges[(a, best[a])].contact),
                                                          best[a]):
                best[a] = m
        edges = {k: v for k, v in edges.items() if best[k[0]] == k[1]}
    linked = {x for pair in edges for x in pair}
    accepted = {k: v for k, v in edges.items() if v.status == ACCEPTED}
    with_accepted = {x for pair in accepted for x in pair}
    isolated, unaccepted = {}, {}
    for side, own, other in (("a", A, M), ("m", M, A)):
        for evs in own.events.values():
            for ev in evs:
                if ev.key in with_accepted:
                    continue
                state = node_state(case, side, ev, own, other, units, ev.key in linked, mut)
                (unaccepted if ev.key in linked else isolated)[ev.key] = state
    cell_of = {ev.key: ev.cell for side in (A, M) for evs in side.events.values() for ev in evs}
    union_a = {(cell_of[a], d) for (a, m), v in accepted.items() for d in v.contact}
    union_m = {(cell_of[m], d) for (a, m), v in accepted.items() for d in v.contact}
    totals = {"sum_contact_days": sum(len(v.contact) for v in accepted.values()),
              "union_a_cell_days": len(union_a), "union_m_cell_days": len(union_m)}
    return summarize(edges, isolated, {"totals": totals, "unaccepted": unaccepted})


def node_state(case, side, ev: Ev, own: SideData, other: SideData, units, pending_edge,
               mut) -> str:
    """Search state of an event without an accepted edge.

    Every reason is collected first; ``undetermined`` prevails over ``pending``. A missing day
    after the source counts as the future of the prefix (``pending``) only in monitoring and
    only if W reaches the cut; a W that ends earlier is a fixed limit (``undetermined``)."""
    par = case.params
    w0, w1 = par.window
    S = par.max_separation_days
    mine = [(ca, cm) for ca, cm in units.values() if (ca if side == "a" else cm) == ev.cell]
    if not mine:
        return NO_PARTNER if mut == "no_unit_as_absent" else NO_SUPPORT
    states = set()
    if not ev.qualified or pending_edge:
        states.add(PENDING)                              # a candidate, or a pending precedence
    if (ev.left or ev.right) and mut != "ignore_own_open_end":
        # an open end of its own: the horizon itself is not fixed
        future = (ev.right and not ev.left and own.monitoring and ev.reason & WINDOW_END
                  and w1 == own.last)
        states.add(PENDING if future else UNDETERMINED)
    lo, hi = (ev.s - S, ev.e + S) if mut == "short_horizon" else (ev.s - S - 1, ev.e + S + 1)
    for ca, cm in mine:
        cell = cm if side == "a" else ca
        for d in range(lo, hi + 1):
            if not (w0 <= d <= w1) or d not in other.at:
                future = other.monitoring and d > other.last and w1 == other.last
                states.add(PENDING if future else UNDETERMINED)
            elif (par.basis == "exceedance" and ev.s <= d <= ev.e and not own.observed(ev.cell, d)
                  and mut != "own_validity_ignored"):
                states.add(UNDETERMINED)     # the node's own state is unknown on that day
            elif other.flag(cell, d, par.basis):
                continue                     # a qualified event of the other side: known
            elif not other.observed(cell, d) and mut != "invalid_as_absent":
                states.add(UNDETERMINED)
            elif other.candidate_on(cell, d):
                if mut != "candidate_flank_ignored" and other.candidate_stuck(cell, d):
                    states.add(UNDETERMINED)     # an end open on a past day without data
                elif mut != "ignore_candidates":
                    states.add(PENDING)
            elif mut != "ignore_qualification_context" and other.context_open(cell, d, w0, w1):
                states.add(UNDETERMINED)
    for state in (UNDETERMINED, PENDING):
        if state in states:
            return state
    return NO_PARTNER


# --- oracle for F9 and F11: tracked events ---------------------------------------------------

def thermal(ev, day) -> set:
    return {p.cell for p in ev.members.get(day, ()) if p.thermal}


def tracked_edges(a_events, m_events, par: Params, mut=None) -> dict:
    w0, w1 = par.window
    edges = {}
    for ta_ev in a_events:
        for tm_ev in m_events:
            contact = [(d, u) for d in range(max(ta_ev.start, tm_ev.start, w0),
                                             min(ta_ev.end, tm_ev.end, w1) + 1)
                       for u in sorted(thermal(ta_ev, d) & thermal(tm_ev, d))]

            def prec(first_is_a, ta_ev=ta_ev, tm_ev=tm_ev):
                first, second = (ta_ev, tm_ev) if first_is_a else (tm_ev, ta_ev)
                common = sorted(thermal(first, first.end) & thermal(second, second.start))
                if mut == "one_witness_unit":
                    common = common[:1]
                return [x for u in common for x in ((first.end, u), (second.start, u))]

            ta = {d for d in range(w0, w1 + 1) if thermal(ta_ev, d)}
            tm = {d for d in range(w0, w1 + 1) if thermal(tm_ev, d)}
            a = Ev(ta_ev.label, ta_ev.start, ta_ev.end, ta_ev.left_censored,
                   ta_ev.right_censored, ta_ev.qualified)
            m = Ev(tm_ev.label, tm_ev.start, tm_ev.end, tm_ev.left_censored,
                   tm_ev.right_censored, tm_ev.qualified)
            edge = classify(a, m, par, contact, prec, ta, tm, lambda d: True, mut)
            if edge is not None:
                edges[(a.key, m.key)] = edge
    return edges


def oracle_link(case, mut=None) -> dict:
    """Edges of the tracked events and their links to the known compound phases (one per phase).
    Only contact witnesses of a concurrence are crossed with a phase, by day and unit."""
    edges = tracked_edges(case.a_events, case.m_events, case.params, mut)
    links = {}
    for pair, edge in edges.items():
        crossed = (set(edge.witnesses)
                   if edge.kind == CONCURRENT or mut == "endpoint_witness_in_phase" else set())
        found = []
        for run, number, unit, first, last in case.phases:
            if mut == "phase_to_each_parent":
                n = last - first + 1 if any(u == unit and first <= d <= last
                                            for d, u in crossed) else 0
            else:
                n = len({d for d, u in crossed if u == unit and first <= d <= last})
            if n:
                found.append((run, number, n))
        links[pair] = tuple(found)
    return {"edges": edges, "links": links}


def binding_problems(case, catalogs: dict) -> list:
    """Node keys (every node, isolated ones included) that are not rows of the catalog given
    for their phenomenon, and catalog rows that have no node."""
    nodes = [e.label for e in (*case.a_events, *case.m_events)]
    problems = [key for key in nodes
                if key[0] not in catalogs or key[1] != catalogs[key[0]][0]
                or key[2] not in catalogs[key[0]][1]]
    for phen, (run, ids) in catalogs.items():
        problems += [(phen, run, i) for i in ids if (phen, run, i) not in nodes]
    return problems


def permute(case, a_ids: dict, m_ids: dict):
    """The same case with other event ids (same partition, dates and measures)."""
    def relabel(key):
        phen, run, event_id = key
        return (phen, run, (a_ids if phen == "ahw" else m_ids).get(event_id, event_id))

    return replace(
        case,
        a_events=tuple(replace(e, label=relabel(e.label)) for e in case.a_events),
        m_events=tuple(replace(e, label=relabel(e.label)) for e in case.m_events),
        edges={(relabel(a), relabel(m)): v for (a, m), v in case.edges.items()},
        links={(relabel(a), relabel(m)): v for (a, m), v in case.links.items()})


# --- oracle for F10: pieces with weights -----------------------------------------------------

def agg_state(case, side, unit, day):
    """(state, f, coverage) of one side in a unit and day, from the pieces only. A column under
    the minimum vertical coverage is out of the domain that day (state ``outside``)."""
    pieces = [p for p in case.pieces if (p.side, p.unit, p.day) == (side, unit, day)]
    if not pieces:
        return ("absent", None, None)
    eligible = [p for p in pieces if p.status != "outside"]
    cover = None
    if side == "m" and case.z_extent:
        cover = Fraction(sum(Fraction(p.thickness) for p in eligible)) / Fraction(case.z_extent)
        if cover < case.min_cover:
            return ("outside", None, cover)
    if not eligible:
        return ("outside", None, cover)
    if any(p.status == "unknown" for p in eligible):
        return ("unknown", None, cover)
    f = Fraction(sum(p.measure for p in eligible if p.status == "active")) / Fraction(
        sum(p.measure for p in eligible))
    return ("present" if f >= case.threshold[side] - case.epsilon else "absent", f, cover)


def oracle_agg(case, mut=None) -> dict:
    par = case.params
    w0, w1 = par.window
    events = {e.label: e for e in case.events}
    units = sorted({p.unit for p in case.pieces})

    def contribution(label, unit, day):
        return sum(p.measure for p in case.pieces
                   if (p.event, p.unit, p.day) == (label, unit, day) and p.status == "active")

    def present(side, unit, day):
        return agg_state(case, side, unit, day)[0] == "present"

    both = {u: [d for d in range(w0, w1 + 1) if present("a", u, d) and present("m", u, d)]
            for u in units}
    edges, contrib = {}, {}
    pairs = [(a, m) for a in events.values() if a.side == "a"
             for m in events.values() if m.side == "m"]
    for a, m in pairs:
        contact = [(d, u) for d in range(w0, w1 + 1) for u in units
                   if contribution(a.label, u, d) and contribution(m.label, u, d)
                   and present("a", u, d) and present("m", u, d)]

        def prec(first_is_a, a=a, m=m):
            first, second = (a, m) if first_is_a else (m, a)
            return [x for u in units
                    if contribution(first.label, u, first.end)
                    and present(first.side, u, first.end)
                    and contribution(second.label, u, second.start)
                    and present(second.side, u, second.start)
                    for x in ((first.end, u), (second.start, u))]

        ta = {d for d in range(w0, w1 + 1)
              if any(contribution(a.label, u, d) for u in units)}
        tm = {d for d in range(w0, w1 + 1)
              if any(contribution(m.label, u, d) for u in units)}
        ea, em = Ev(a.label, a.start, a.end), Ev(m.label, m.start, m.end)
        edge = classify(ea, em, par, contact, prec, ta, tm, lambda d: True, mut)
        if edge is None:
            continue
        edges[(a.label, m.label)] = edge._replace(phases=link_phases(edge, both, par, mut))
        n_a = sum(contribution(a.label, u, d) for d, u in contact)
        n_m = None
        if case.horizontal_area:
            n_m = sum(contribution(m.label, u, d) * Fraction(contribution(a.label, u, d),
                                                              case.horizontal_area)
                      for d, u in contact)
        if edge.contact:                    # measures of a precedence are not asserted here
            contrib[(a.label, m.label)] = (n_a, n_m)
    linked = {x for pair in edges for x in pair}
    isolated = {}
    S = par.max_separation_days
    for ev in events.values():
        if ev.label in linked:
            continue
        other = "m" if ev.side == "a" else "a"
        mine = sorted({p.unit for p in case.pieces if p.event == ev.label})
        own_days = set(range(ev.start, ev.end + 1))

        def out_of_domain(u, d):
            return mut != "uncovered_as_absent" and "outside" in (
                agg_state(case, ev.side, u, d)[0], agg_state(case, other, u, d)[0])

        supported = [u for u in mine if not all(out_of_domain(u, d) for d in own_days)]
        if not supported:
            isolated[ev.label] = NO_SUPPORT
            continue
        horizon = own_days | set(range(ev.end + 1, ev.end + S + 2)) | set(
            range(ev.start - S - 1, ev.start))
        known = ("unknown",) if mut == "uncovered_as_absent" else ("unknown", "outside")
        looked = all(
            w0 <= d <= w1 and agg_state(case, other, u, d)[0] not in known
            and (d not in own_days or agg_state(case, ev.side, u, d)[0] not in known)
            for d in horizon for u in supported)
        isolated[ev.label] = NO_PARTNER if looked else UNDETERMINED
    with_contact = {k: v for k, v in edges.items() if v.contact}
    union_a = sum(contribution(a, u, d) for (a, u, d) in {
        (a, u, d) for (a, m), v in with_contact.items() for d, u in v.witnesses})
    union_m = None
    if case.horizontal_area:
        total = Fraction(0)
        for (m, u, d) in {(m, u, d) for (a, m), v in with_contact.items() for d, u in v.witnesses}:
            shares = Fraction(sum(contribution(a, u, d) for a in {
                a for (a, mm) in with_contact if mm == m}), case.horizontal_area)
            total += contribution(m, u, d) * min(Fraction(1), shares)
        union_m = int(total) if mut == "int_union" else total
    states = {key: agg_state(case, *key) for key in case.expected.states}
    return {"edges": edges, "isolated": isolated, "contrib": contrib,
            "union": (union_a, union_m) if with_contact else None, "states": states}


# --- helpers for the comparisons ---------------------------------------------------------------

def normalized(edges: dict) -> dict:
    """Literal edges with ``observed=None`` expanded to the plain fractions."""
    return {key: edge._replace(observed=(edge.frac_a, edge.frac_m) if edge.observed is None
                               else edge.observed) for key, edge in edges.items()}


def keyed(case, edges: dict) -> dict:
    """Literal edges keyed by the ``NodeKey`` of their labels."""
    nodes = case.node_keys()
    return {(nodes[a], nodes[m]): edge for (a, m), edge in normalized(edges).items()}


def by_label(case, mapping: dict) -> dict:
    """Oracle output keyed by ``NodeKey`` (or pairs of them) back to the labels."""
    label = {key: name for name, key in case.node_keys().items()}

    def name(k):
        return tuple(label[x] for x in k) if isinstance(k[0], NodeKey) else label[k]

    return {name(k): v for k, v in mapping.items()}


def cells_agree(case, got) -> bool:
    exp, nodes = case.expected, case.node_keys()
    ok = got["edges"] == keyed(case, exp.edges)
    if exp.isolated is not None:
        ok &= got["isolated"] == {nodes[k]: v for k, v in exp.isolated.items()}
    if exp.degrees is not None:
        ok &= got["degrees"] == {nodes[k]: v for k, v in exp.degrees.items()}
    if exp.n_components is not None:
        ok &= got["n_components"] == exp.n_components
    for key, value in (exp.totals or {}).items():
        ok &= got["totals"][key] == value
    ok &= got["unaccepted"] == {nodes[k]: v for k, v in (exp.unaccepted or {}).items()}
    return ok


def agg_agrees(case, got) -> bool:
    exp = case.expected
    return (got["edges"] == normalized(exp.edges)
            and (exp.isolated is None or got["isolated"] == exp.isolated)
            and got["contrib"] == exp.contrib and got["union"] == exp.union
            and got["states"] == exp.states)


# --- validation of fixture masks, catalogs and graph inputs -----------------------------------

@pytest.mark.parametrize("name", CELLS)
def test_cells_are_valid_m0b_objects(name):
    case = CELLS[name]
    for fixture in (case.ahw, case.marine):
        fixture.mask.check_invariants()
        fixture.catalog.check_invariants()
        fixture.catalog.check_against(fixture.mask)
    assert case.ahw.mask.definition.phenomenon == "ahw"
    assert case.marine.mask.definition.phenomenon == ("mcs" if name == "f2-mcs" else "mhw")
    # the domain that the declared rule needs
    assert case.marine.mask.grid.domain == "ocean"
    assert case.ahw.mask.grid.domain == (
        "air_over_ocean" if case.rule == SAME_SUPPORT else "air_over_land")
    assert (case.pairs is None) == (case.rule == SAME_SUPPORT)
    spec = coupling_spec(case)
    assert spec.strategy == "event_first" and spec.spatial_rule == case.rule
    assert spec.max_separation_days == case.params.max_separation_days
    if case.rule == COASTAL_PAIRS:
        assert dict(spec.spatial_params)["pairs_table"] == case.pairs.checksum
        case.pairs.check_invariants()
    spec.check_catalogs(case.ahw.catalog, case.marine.catalog)
    w0, w1 = analysis_window(case)
    times = case.ahw.mask.dataset["time"].values
    assert times[0] <= w0 <= w1 <= times[-1]


@pytest.mark.parametrize("name", CELLS)
def test_labels_resolve_to_one_catalog_row_each(name):
    case = CELLS[name]
    nodes = case.node_keys()
    assert len(set(nodes.values())) == len(nodes)
    for side, fixture in (("a", case.ahw), ("m", case.marine)):
        run = fixture.catalog.provenance.run_id
        ids = fixture.catalog.dataset["event_id"].values.tolist()
        assert sorted(k.event_id for k in nodes.values() if k.side == side) == sorted(ids)
        assert {k.run_id for k in nodes.values() if k.side == side} <= {run}


def test_f3_has_one_catalog_per_side_and_four_real_pairs():
    case = CELLS["f3"]
    assert case.ahw.catalog.dataset.sizes["event"] == 2
    assert case.marine.catalog.dataset.sizes["event"] == 2
    assert case.pairs.n_pairs == 4
    A, M = SideData("a", case.ahw), SideData("m", case.marine)
    assert set(oracle_units(case, A, M)) == {"L1-O1", "L1-O2", "L2-O1", "L2-O2"}
    assert set(case.pairs.dataset["pair_n_ties"].values.tolist()) == {2}


def test_f1_foreign_unit_has_an_empty_pairs_table():
    case = CELLS["f1-foreign-unit"]
    assert case.pairs.n_pairs == 0
    A, M = SideData("a", case.ahw), SideData("m", case.marine)
    assert oracle_units(case, A, M) == {}


# --- oracle against the hand-written literals --------------------------------------------------

@pytest.mark.parametrize("name", CELLS)
def test_oracle_matches_literals_cells(name):
    case = CELLS[name]
    got, exp, nodes = oracle_cells(case), case.expected, case.node_keys()
    assert got["edges"] == keyed(case, exp.edges)
    if exp.isolated is not None:
        assert got["isolated"] == {nodes[k]: v for k, v in exp.isolated.items()}
    if exp.degrees is not None:
        assert got["degrees"] == {nodes[k]: v for k, v in exp.degrees.items()}
    if exp.n_components is not None:
        assert got["n_components"] == exp.n_components
    for key, value in (exp.totals or {}).items():
        assert got["totals"][key] == value, key
    # separate search states for nodes whose edges are all pending
    assert got["unaccepted"] == {nodes[k]: v for k, v in (exp.unaccepted or {}).items()}


@pytest.mark.parametrize("name", TRACKED)
def test_oracle_matches_literals_tracked(name):
    case = TRACKED[name]
    assert tracked_edges(case.a, case.m, case.params) == normalized(case.edges)


@pytest.mark.parametrize("name", AGG)
def test_oracle_matches_literals_aggregated(name):
    case = AGG[name]
    got, exp = oracle_agg(case), case.expected
    assert got["edges"] == normalized(exp.edges)
    if exp.isolated is not None:
        assert got["isolated"] == exp.isolated
    assert got["contrib"] == exp.contrib
    assert got["union"] == exp.union
    assert got["states"] == exp.states


@pytest.mark.parametrize("tag", ["base", "foreign-phase"])
def test_oracle_matches_literals_link(tag):
    case = case_f11(tag)
    got = oracle_link(case)
    assert got["edges"] == normalized(case.edges)
    assert got["links"] == case.links


# --- invariants of the literals -----------------------------------------------------------

def all_literal_edges():
    for name, case in CELLS.items():
        for key, edge in case.expected.edges.items():
            yield f"{name}{key}", edge, case.params
    for name, case in TRACKED.items():
        for key, edge in case.edges.items():
            yield f"{name}{key}", edge, case.params
    for name, case in AGG.items():
        for key, edge in case.expected.edges.items():
            yield f"{name}{key}", edge, case.params
    for tag in ("base", "foreign-phase"):
        f11 = case_f11(tag)
        for key, edge in f11.edges.items():
            yield f"f11-{tag}{key}", edge, f11.params


@pytest.mark.parametrize("label,edge,par", list(all_literal_edges()),
                         ids=[x[0] for x in all_literal_edges()])
def test_literal_edge_invariants(label, edge, par):
    assert edge.i <= edge.u
    assert len(edge.contact) <= edge.i                     # |D| <= calendar days in common
    assert edge.frac_a[0] == edge.frac_m[0] == len(edge.contact)
    assert edge.frac_a[0] <= edge.frac_a[1] and edge.frac_m[0] <= edge.frac_m[1]
    assert len(set(edge.witnesses)) == len(edge.witnesses) and list(edge.witnesses) == sorted(
        edge.witnesses)
    if edge.kind == CONCURRENT:
        assert edge.contact and edge.subtype and edge.separation is None
        assert {d for d, _ in edge.witnesses} == set(edge.contact)
        for unit, first, last, elig in edge.phases:
            assert any((d, unit) in edge.witnesses for d in range(first, last + 1))
            assert elig == {None: PENDING_LAG, True: ELIGIBLE, False: NOT_ELIGIBLE}[
                edge.lag_in_window]
    else:
        assert edge.contact == () and edge.subtype is None and edge.phases == ()
        assert edge.i == 0 and edge.separation >= 0
        if edge.status == ACCEPTED:
            assert edge.separation <= par.max_separation_days
        # one or more witness units, each with the two endpoint days
        dates = sorted({d for d, _ in edge.witnesses})
        assert len(dates) == 2 and dates[1] - dates[0] - 1 == edge.separation
        units = {u for _, u in edge.witnesses}
        assert units and set(edge.witnesses) == {(d, u) for d in dates for u in units}
    assert (edge.status == ACCEPTED) == (edge.reasons == ())
    if edge.reasons or edge.lag_in_window is None or edge.subtype == "undetermined":
        assert edge.provisional                         # only a censored end makes them so
    assert set(edge.unobserved) <= set(edge.contact)
    if edge.observed is not None:
        assert edge.observed[0][0] == len(edge.contact) - len(edge.unobserved)


# --- cross-checks that no single oracle step can fake -------------------------------------------

def test_f6_catalog_rows_carry_the_prefix_state():
    """Cut 7: a candidate; cut 9: qualified, end censored; cut 10: closed on day 9, no censoring."""
    def m_row(name):
        cat = CELLS[name].marine.catalog.dataset
        return {k: cat[k].values[0].item() for k in ("qualified", "left_censored", "right_censored",
                                                    "duration_days")}

    assert m_row("f6-cut7") == {"qualified": False, "left_censored": False,
                                "right_censored": True, "duration_days": 3}
    assert m_row("f6-cut9") == {"qualified": True, "left_censored": False,
                                "right_censored": True, "duration_days": 5}
    assert m_row("f6-cut10") == {"qualified": True, "left_censored": False,
                                 "right_censored": False, "duration_days": 5}
    # the first cut only holds data up to day 7: the mask ends there
    assert CELLS["f6-cut7"].marine.mask.dataset.sizes["time"] == 8
    # cut 9 and cut 10 differ in the edge only by the open marine extent
    cut9 = CELLS["f6-cut9"].expected.edges[("A1", "M1")]
    cut10 = CELLS["f6-cut10"].expected.edges[("A1", "M1")]
    assert cut9.provisional and not cut10.provisional
    assert cut9._replace(provisional=False) == cut10


def test_f6_cut7_candidate_gives_no_witness_and_no_fraction():
    got = oracle_cells(CELLS["f6-cut7"])
    assert got["edges"] == {}
    assert sorted(by_label(CELLS["f6-cut7"], got["isolated"]).items()) == [
        ("A1", PENDING), ("M1", PENDING)]


def test_f7_infinite_source_is_missing_like_nan():
    """+inf in the source is the same missing day: same literal as the NaN variant."""
    inf, nan = CELLS["f7-inf-day4"], CELLS["f7-unknown-day4"]
    assert inf.expected == nan.expected
    ds = inf.marine.mask.dataset
    assert np.isposinf(ds["temperature"].values[4, 0, 0]) and not bool(ds["valid"].values[4, 0, 0])
    assert by_label(inf, oracle_cells(inf)["isolated"]) == by_label(
        nan, oracle_cells(nan)["isolated"])


def test_f5_start_is_not_replaced_by_the_window():
    case = CELLS["f5-censored"]
    cat = case.marine.catalog.dataset
    assert bool(cat["left_censored"].values[0]) and int(cat["censor_reason"].values[0]) == 1
    # M starts on day 1 (the window starts on 4): lag stays -3 and not 4 - 4 = 0
    assert case.expected.edges[("A1", "M1")].lag == -3


def test_censored_end_and_its_control_differ_only_in_the_day_without_data():
    pending, known = CELLS["f1-censored-end"], CELLS["f1-known-end"]
    a_p, a_k = pending.ahw.catalog.dataset, known.ahw.catalog.dataset
    assert bool(a_p["right_censored"].values[0]) and int(a_p["censor_reason"].values[0]) == 4
    assert not bool(a_k["right_censored"].values[0])
    assert (day_number(a_p["end"].values) == day_number(a_k["end"].values)).all()
    edge = pending.expected.edges[("A1", "M1")]
    assert edge.separation == 2 > pending.params.max_separation_days and edge.status == PENDING


def test_f2_with_mcs_changes_only_the_phenomenon():
    mcs, mhw = CELLS["f2-mcs"], CELLS["f2-precedence"]
    assert mcs.expected == mhw.expected
    assert by_label(mcs, oracle_cells(mcs)["edges"]) == by_label(mhw, oracle_cells(mhw)["edges"])


def test_f8_bases_share_the_arista_and_differ_in_the_contact():
    member = by_label(CELLS["f8-membership"], oracle_cells(CELLS["f8-membership"])["edges"])
    exceed = by_label(CELLS["f8-exceedance"], oracle_cells(CELLS["f8-exceedance"])["edges"])
    assert list(member) == list(exceed) == [("A1", "M1")]
    assert member[("A1", "M1")].contact == (4, 5, 6, 7, 8, 9)
    assert exceed[("A1", "M1")].contact == (4, 5, 8, 9)
    assert len(member[("A1", "M1")].phases) == 1
    assert len(exceed[("A1", "M1")].phases) == 2


def test_f1_lag_window_only_changes_lag_in_window():
    base = by_label(CELLS["f1-s1"], oracle_cells(CELLS["f1-s1"])["edges"])
    narrow = by_label(CELLS["f1-lag-window"], oracle_cells(CELLS["f1-lag-window"])["edges"])
    key = ("A1", "M1")
    assert base[key].lag_in_window is True and narrow[key].lag_in_window is False
    assert base[key]._replace(lag_in_window=False) == narrow[key]


def test_f4_narrow_lag_keeps_the_edge_and_the_phase_with_its_eligibility():
    wide = CELLS["f4-a-in-m"].expected.edges[("A1", "M1")]
    narrow = CELLS["f4-narrow-lag"].expected.edges[("A1", "M1")]
    assert wide.status == narrow.status == ACCEPTED
    assert [p[:3] for p in wide.phases] == [p[:3] for p in narrow.phases] == [("u", 4, 6)]
    assert wide.phases[0][3] == ELIGIBLE and narrow.phases[0][3] == NOT_ELIGIBLE


def test_f11_keys_distinguish_phenomenon_and_run():
    case = case_f11()
    keys = [e.label for e in (*case.a_events, *case.m_events)]
    assert len(set(keys)) == len(keys)
    assert sum(1 for k in keys if k[2] == 7) == 2       # both runs hold an event with id 7
    catalogs = F11_CATALOGS["base"]
    assert binding_problems(case, catalogs) == []
    # a catalog of another run with the same integers must fail the check
    assert binding_problems(case, {**catalogs, "ahw": ("run-A2", (7, 8))}) != []
    assert binding_problems(case, {**catalogs, "mhw": ("run-M2", (3, 7))}) != []


@pytest.mark.parametrize("moved", [("mhw", "run-M2", 7), ("mhw", "run-M", 70)])
def test_f11_binding_checks_the_isolated_node_too(moved):
    """M7 has no edge; changing only its run or only its id must fail the check."""
    case = case_f11()
    m3, m7 = case.m_events
    assert m7.label == ("mhw", "run-M", 7) and all(m7.label not in pair for pair in case.edges)
    broken = replace(case, m_events=(m3, replace(m7, label=moved)))
    assert binding_problems(broken, F11_CATALOGS["base"]) != []


def test_f11_variant_inventory_holds_the_extra_node():
    case = case_f11("foreign-phase")
    assert binding_problems(case, F11_CATALOGS["foreign-phase"]) == []
    assert binding_problems(case, F11_CATALOGS["base"]) != []


def test_f11_permuting_ids_keeps_partition_dates_and_measures():
    case = case_f11()
    moved = permute(case, {7: 2, 8: 5}, {3: 9, 7: 1})
    got = oracle_link(moved)
    assert got["edges"] == normalized(moved.edges) and got["links"] == moved.links
    # nothing but the keys changed
    assert sorted(map(repr, got["edges"].values())) == sorted(
        map(repr, oracle_link(case)["edges"].values()))
    assert sorted(got["links"].values()) == sorted(oracle_link(case)["links"].values())
    assert set(got["edges"]) != set(oracle_link(case)["edges"])


def test_xhw_api_used_to_prepare_the_cases_is_public():
    assert {"build_nearest_sea_pairs", "CouplingSpec", "XMask", "EventCatalog"} <= set(
        xhw.__all__)


# --- mutations: the literals must be able to fail ----------------------------------------------

@pytest.mark.parametrize("name,mutation", [
    ("f1-s1", "lag_sign"),                  # inverted lag sign
    ("f2-precedence", "lag_sign"),
    ("f1-s1", "exclusive_S"),               # exclusive limit instead of inclusive
    ("f2-common-day-min2", "min_phase_as_edge"),    # phase minimum used as edge minimum
    ("f3", "best_parent"),                  # one best parent per event
    ("f7-unknown-day4", "invalid_as_absent"),       # valid=False read as absence
    ("f7-contrary-end-day2", "invalid_as_absent"),
    ("f6-cut7", "candidate_on_exceedance"),         # a candidate read on its exceedance
    ("f1-censored-end", "observed_separation"),     # discard by S without the censoring
    ("f6-candidate-in-horizon", "ignore_candidates"),   # a candidate is not absence
    ("f7-own-end-open", "ignore_own_open_end"),     # an open own end is not absence
    ("f7-first-end-day1", "short_horizon"),         # horizon [s - S, e + S] misses day 1
    ("f7-last-start-day7", "short_horizon"),        # ... and day 7
    ("f1-foreign-unit", "no_unit_as_absent"),       # no unit is not "no partner"
    ("f5-equal-a-censored", "observed_subtype"),    # subtype from the observed dates
    ("f6-cut9", "closed_extent"),                   # an open end is not a closed extent
    ("f1-bounded-end", "unbounded_censored_end"),   # a censored end stops at a valid day
    ("f6-cut7-exceedance", "candidate_on_exceedance_basis"),    # no candidate under exceedance
    ("f7-context-open", "ignore_qualification_context"),
    ("f1-censored-end", "ignore_own_open_end"),     # a pending edge keeps the open own end
    ("f8-own-gap-exceedance", "own_validity_ignored"),  # own state unknown on the overlap
    ("f8-own-gap-mirror", "own_validity_ignored"),
    ("f6-candidate-past-flank", "candidate_flank_ignored"),     # undetermined prevails
    ("f4-narrow-lag", "phase_without_eligibility"),  # the phase link keeps local phase eligibility
])
def test_mutated_oracle_disagrees_with_literals(name, mutation):
    case = CELLS[name]
    assert cells_agree(case, oracle_cells(case))
    assert not cells_agree(case, oracle_cells(case, mut=mutation))


@pytest.mark.parametrize("name,mutation", [
    ("f10-column-low-coverage", "uncovered_as_absent"),   # low coverage is out of the domain
    ("f10-grid-two-units", "phase_by_day_only"),          # phases crossed by day and unit
    ("f10-column-fractional-volume", "int_union"),        # the union keeps the fraction
])
def test_mutated_aggregated_oracle_disagrees_with_literals(name, mutation):
    case = AGG[name]
    assert agg_agrees(case, oracle_agg(case))
    assert not agg_agrees(case, oracle_agg(case, mut=mutation))


def test_mutation_one_witness_unit_disagrees():
    case = TRACKED["f9-two-units"]
    assert tracked_edges(case.a, case.m, case.params, mut="one_witness_unit") != normalized(
        case.edges)


def test_mutation_whole_phase_to_each_parent_disagrees():
    case = case_f11()
    assert oracle_link(case, mut="phase_to_each_parent")["links"] != case.links


def test_mutation_endpoint_witness_in_phase_disagrees():
    case = case_f11("foreign-phase")
    assert oracle_link(case, mut="endpoint_witness_in_phase")["links"] != case.links


# --- oracle for aggregated units in the real F10 cases -------------------------------
#
# Brute force over (unit, day). It reads the masks (exceedance, membership, valid, domain, CF
# bounds, cell area), the catalog rows and, as data, the columns of the OverlapTable; it imports
# nothing from xhw._compound* or xhw._coupling and never calls remap_states or project.

REAL = {name: build() for name, build in REAL_CASES.items()}


class RealSide:
    """One side over (time, flat cell) in the order of its own spatial dims."""

    def __init__(self, side: str, fixture, basis: str):
        ds, cat = fixture.mask.dataset, fixture.catalog.dataset
        self.dims = fixture.mask.grid.spatial_dims
        self.shape = tuple(int(ds.sizes[d]) for d in self.dims)
        days_ = day_number(ds["time"].values)
        self.first, self.last = int(days_[0]), int(days_[-1])
        T = days_.size

        def layer(name):
            return np.asarray(ds[name].transpose("time", *self.dims).values, bool).reshape(T, -1)

        self.exc, self.mem, self.valid = layer("exceedance"), layer("event_membership"), \
            layer("valid")
        self.basis = basis
        run = fixture.catalog.provenance.run_id
        index = tuple(np.asarray(cat[f"index_{d}"].values, int) for d in self.dims)
        cells = np.ravel_multi_index(index, self.shape) if cat.sizes["event"] else []
        first, last = day_number(cat["start"].values), day_number(cat["end"].values)
        self.qualified_day = np.zeros_like(self.mem)
        self.events = []
        for k, cell in enumerate(np.asarray(cells, int).tolist()):
            s, e = int(first[k]), int(last[k])
            left, right = bool(cat["left_censored"].values[k]), bool(
                cat["right_censored"].values[k])
            qual = bool(cat["qualified"].values[k])
            if qual:
                self.qualified_day[s:e + 1, cell] = True
            self.events.append(Ev(NodeKey(side, run, int(cat["event_id"].values[k])), s, e,
                                  left, right, qual,
                                  s_lo=s - self.open_days(cell, s, -1) if left else s,
                                  e_hi=e + self.open_days(cell, e, +1) if right else e,
                                  cell=cell))

    def at(self, day) -> int | None:
        return day if self.first <= day <= self.last else None

    def present(self, cell, day) -> bool:
        k = self.at(day)
        if k is None:
            return False
        on = self.mem[k, cell] and self.qualified_day[k, cell]
        return bool(on and (self.basis == "event_membership" or self.exc[k, cell]))

    def ok(self, cell, day) -> bool:
        k = self.at(day)
        return k is not None and bool(self.valid[k, cell])

    def unknown(self, cell, day) -> bool:
        return not self.present(cell, day) and not self.ok(cell, day)

    def open_days(self, cell, day, step) -> int:
        n, d = 0, day + step
        while not self.ok(cell, d):
            if self.at(d) is None:
                return UNBOUNDED
            n, d = n + 1, d + step
        return n

    def loose(self, cell, day) -> bool:
        k = self.at(day)
        return k is not None and bool(self.exc[k, cell] and not self.mem[k, cell])

    def context_open(self, cell, day, w0, w1) -> bool:
        """A loose exceedance run through ``day`` with a flank that is invalid, outside W
        or outside the source."""
        if not self.loose(cell, day):
            return False
        lo, hi = day, day
        while self.loose(cell, lo - 1):
            lo -= 1
        while self.loose(cell, hi + 1):
            hi += 1
        return not (lo - 1 >= w0 and hi + 1 <= w1 and self.ok(cell, lo - 1)
                    and self.ok(cell, hi + 1))


class RealUnit(NamedTuple):
    name: str
    air: tuple            # ((source cell, piece area, whole source cell area), ...)
    E: float              # eligible area of the unit (sum of the in-domain air pieces)
    A_dst: float          # target-cell area after remapping or common-grid column area
    marine: tuple         # ((cell or voxel, weight, whole volume), ...); weight None in the grid
    evaluated: bool       # False: a column under the minimum vertical coverage (outside)


def _layers(case):
    """Effective thickness h, whole thickness and domain of each layer from the CF bounds."""
    ds = case.m.mask.dataset
    bounds = np.asarray(ds[ds["z"].attrs["bounds"]].values, float)
    top, bottom = bounds.min(axis=1), bounds.max(axis=1)
    zmin, zmax = case.depth
    h = np.maximum(0.0, np.minimum(bottom, zmax) - np.maximum(top, zmin))
    domain = np.asarray(ds["domain_mask"].transpose("z", "y", "x").values, bool)
    return h, bottom - top, domain.reshape(top.size, -1), zmax - zmin


def real_units(case) -> dict:
    """Unit key -> RealUnit, from the overlap table or common-grid column geometry."""
    units = {}
    if case.overlap is not None:
        tab = case.overlap.dataset
        src_dims = str(tab.attrs["grid_source_dims"]).split()
        dst_dims = str(tab.attrs["grid_target_dims"]).split()
        src_shape = tuple(int(case.a.mask.dataset.sizes[d]) for d in src_dims)
        dst_shape = tuple(int(case.m.mask.dataset.sizes[d]) for d in dst_dims)
        src = np.ravel_multi_index(tuple(tab[f"piece_src_index_{d}"].values for d in src_dims),
                                   src_shape)
        dst = np.ravel_multi_index(tuple(tab[f"piece_dst_index_{d}"].values for d in dst_dims),
                                   dst_shape)
        area = tab["piece_area_km2"].values
        whole = tab["piece_src_area_km2"].values
        inside = tab["piece_in_domain"].values.astype(bool)
        a_dst = tab["piece_dst_area_km2"].values
        for j in sorted(set(dst.tolist())):
            rows = [k for k in range(dst.size) if dst[k] == j and inside[k]]
            air = tuple((int(src[k]), float(area[k]), float(whole[k])) for k in rows)
            e_j = 0.0
            for _c, a, _w in air:
                e_j += a
            units[j] = (air, e_j, float(a_dst[rows[0]]))
    if case.rule == "coupling_grid":
        return {j: RealUnit(case.units[j], air, e, a, ((j, None, None),), True)
                for j, (air, e, a) in units.items()}
    h, thick, domain, span = _layers(case)
    cell_area = np.asarray(case.m.mask.dataset["cell_area"].values, float).reshape(-1)
    out = {}
    for c in range(cell_area.size):
        eff = np.where(domain[:, c], h, 0.0)
        covered = eff.sum() > 0 and eff.sum() / span >= case.min_cover
        marine = tuple((z * cell_area.size + c, float(cell_area[c] * eff[z]),
                        float(cell_area[c] * thick[z])) for z in range(h.size) if eff[z] > 0)
        if case.overlap is None:                       # air and column share a cell
            out[c] = RealUnit(case.units[c], ((c, float(cell_area[c]), float(cell_area[c])),),
                              float(cell_area[c]), float(cell_area[c]), marine, bool(covered))
        elif c in units:
            air, e, a = units[c]
            out[c] = RealUnit(case.units[c], air, e, a, marine, bool(covered))
    return out


def side_state(case, side: str, data: RealSide, unit: RealUnit, day: int, mut=None) -> str:
    """present / absent / unknown / outside of one side of a unit on one day."""
    eps = case.epsilon
    native = (side == "a" and case.overlap is None) or (side == "m" and case.rule ==
                                                         "coupling_grid")
    if side == "m" and not unit.evaluated:
        return "outside"
    if native:
        cell = unit.air[0][0] if side == "a" else unit.marine[0][0]
        if data.present(cell, day):
            return "present"
        return "unknown" if not data.ok(cell, day) else "absent"
    parts = ([(c, a) for c, a, _w in unit.air] if side == "a"
             else [(v, w) for v, w, _V in unit.marine])
    if mut != "unknown_piece_as_absent" and any(data.unknown(c, day) for c, _ in parts):
        return "unknown"
    active, total = 0.0, 0.0
    for c, weight in parts:
        total += weight
        if data.present(c, day):
            active += weight
    limit = (case.theta if side == "a" else case.phi) - eps
    f = active / total
    return "present" if (f > limit if mut == "exclusive_threshold" else f >= limit) else "absent"


def side_valid(side: str, data: RealSide, unit: RealUnit, day: int) -> bool:
    cells = [c for c, *_ in (unit.air if side == "a" else unit.marine)]
    return all(data.ok(c, day) for c in cells)


def oracle_real(case, mut=None) -> dict:
    par, basis = case.params, case.params.basis
    w0, w1 = par.window
    A, M = RealSide("a", case.a, basis), RealSide("m", case.m, basis)
    units = real_units(case)
    edges, measures, uses = {}, {}, []
    for unit in units.values():
        if not unit.evaluated:
            continue
        air_cells = {c: (a, whole) for c, a, whole in unit.air}
        sea_cells = {v: (w, whole) for v, w, whole in unit.marine}

        def state(side, d, unit=unit):
            return side_state(case, side, A if side == "a" else M, unit, d, mut)

        def jv(d, unit=unit):
            return side_valid("a", A, unit, d) and side_valid("m", M, unit, d)

        both = {unit.name: [d for d in range(w0, w1 + 1)
                            if state("a", d) == "present" and state("m", d) == "present"]}
        for ea in [ev for ev in A.events if ev.cell in air_cells]:
            for em in [ev for ev in M.events if ev.cell in sea_cells]:
                def gives(data, ev, d):
                    return ev.s <= d <= ev.e and data.present(ev.cell, d)

                contact = [(d, unit.name) for d in range(w0, w1 + 1)
                           if gives(A, ea, d) and gives(M, em, d)
                           and state("a", d) == "present" and state("m", d) == "present"]

                def prec(first_is_a, ea=ea, em=em, unit=unit):
                    (f, fd, fs), (s_, sd, ss) = (((ea, A, "a"), (em, M, "m")) if first_is_a
                                                 else ((em, M, "m"), (ea, A, "a")))
                    if (gives(fd, f, f.e) and side_state(case, fs, fd, unit, f.e, mut) ==
                            "present" and gives(sd, s_, s_.s)
                            and side_state(case, ss, sd, unit, s_.s, mut) == "present"):
                        return [(f.e, unit.name), (s_.s, unit.name)]
                    return []

                ta = {d for d in range(w0, w1 + 1) if gives(A, ea, d)}
                tm = {d for d in range(w0, w1 + 1) if gives(M, em, d)}
                edge = classify(ea, em, par, contact, prec, ta, tm, jv, mut)
                if edge is None:
                    continue
                edge = edge._replace(phases=link_phases(edge, both, par, mut))
                edges[(ea.key, em.key)] = edge
                d_all = sorted({d for d, _ in contact})
                d_jv = d_all if mut == "n_without_joint_validity" else [d for d in d_all
                                                                         if jv(d)]
                a_kj, a_k = air_cells[ea.cell]
                w, vol = sea_cells[em.cell]
                ta_jv, tm_jv = [d for d in ta if jv(d)], [d for d in tm if jv(d)]
                ta_ok, tm_ok = [d for d in ta if A.ok(ea.cell, d)], [d for d in tm
                                                                     if M.ok(em.cell, d)]
                if case.rule == "coupling_grid":
                    m_n, m_q, m_qn = a_kj * len(d_jv), unit.E * len(tm_jv), unit.A_dst * len(tm_ok)
                    m_piece = a_kj
                elif case.overlap is None:
                    m_n, m_q, m_qn = w * len(d_jv), w * len(tm_jv), vol * len(tm_ok)
                    m_piece = w
                else:
                    share = 1.0 if mut == "q5b_without_ej" else unit.E / unit.A_dst
                    m_piece = w * a_kj / unit.A_dst
                    m_n, m_q, m_qn = m_piece * len(d_jv), w * share * len(tm_jv), vol * len(tm_ok)
                measures[(ea.key, em.key)] = MeasureExp(
                    a_kj * len(d_jv), a_kj * len(ta_jv), a_k * len(ta_ok), m_n, m_q, m_qn)
                uses.append((ea.cell, em.cell, unit, d_jv, tm_jv, a_kj, m_piece))
    unions = real_unions(case, uses, mut)
    linked = {x for pair in edges for x in pair}
    with_accepted = {x for pair, v in edges.items() if v.status == ACCEPTED for x in pair}
    ends: dict = {}
    for (a, m), v in edges.items():
        if v.status != ACCEPTED:
            ends.setdefault(a, set()).update(d for d, _ in v.witnesses)
            ends.setdefault(m, set()).update(d for d, _ in v.witnesses)
    isolated, unaccepted = {}, {}
    for side, own, other in (("a", A, M), ("m", M, A)):
        for ev in own.events:
            if ev.key in with_accepted:
                continue
            state = real_node_state(case, side, ev, own, other, units, ev.key in linked, mut)
            (unaccepted if ev.key in linked else isolated)[ev.key] = state
    return {"edges": edges, "measures": measures, "unions": unions, "isolated": isolated,
            "unaccepted": unaccepted}


def real_unions(case, uses, mut) -> dict:
    """Deduplicated totals: air by (piece, day); grid sea numerator by (piece, day) and
    denominator by (unit, day); column sea by (voxel, piece, day)."""
    if not uses:
        return {}
    if mut == "union_by_sum":
        n_a = sum(a * len(d) for _c, _v, _u, d, _t, a, _m in uses)
        n_m = sum(m * len(d) for _c, _v, _u, d, _t, _a, m in uses)
        out = {"n_a": n_a, "n_m": n_m}
    else:
        air = {((c, u.name), d): a for c, _v, u, ds, _t, a, _m in uses for d in ds}
        if case.rule == "coupling_grid":
            sea = {((c, u.name), d): m for c, _v, u, ds, _t, _a, m in uses for d in ds}
        else:
            sea = {(v, (c, u.name), d): m for c, v, u, ds, _t, _a, m in uses for d in ds}
        out = {"n_a": sum(air.values()), "n_m": sum(sea.values())}
    if case.rule == "coupling_grid":
        days = [((u.name, d), u.E) for _c, _v, u, _d, ts, _a, _m in uses for d in ts]
        out["q_m"] = (sum(e for _k, e in days) if mut == "union_by_sum"
                      else sum(dict(days).values()))
    return out


def real_node_state(case, side, ev, own, other, units, pending_edge, mut) -> str:
    """Search state of a node without an accepted edge, over all the units it feeds.
    Undetermined prevails over pending."""
    par = case.params
    w0, w1 = par.window
    S = par.max_separation_days
    mine = [u for u in units.values()
            if ev.cell in [c for c, *_ in (u.air if side == "a" else u.marine)]]
    if not [u for u in mine if u.evaluated]:
        return NO_SUPPORT
    states = set()
    if pending_edge:
        states.add(PENDING)
    if ev.left or ev.right:
        states.add(UNDETERMINED)
    other_side = "m" if side == "a" else "a"
    for unit in [u for u in mine if u.evaluated]:
        feeding = [c for c, *_ in (unit.marine if side == "a" else unit.air)]
        for d in range(ev.s - S - 1, ev.e + S + 2):
            if not (w0 <= d <= w1) or other.at(d) is None:
                states.add(UNDETERMINED)
                continue
            if ev.s <= d <= ev.e and side_state(case, side, own, unit, d, mut) == "unknown":
                states.add(UNDETERMINED)             # its own side of the unit is unknown
            theirs = side_state(case, other_side, other, unit, d, mut)
            if theirs == "unknown":
                states.add(UNDETERMINED)
            elif theirs != "present" and any(other.context_open(c, d, w0, w1)
                                             for c in feeding):
                states.add(UNDETERMINED)             # open qualification context
    for state in (UNDETERMINED, PENDING):
        if state in states:
            return state
    return NO_PARTNER


def _close(x, y) -> bool:
    return math.isclose(float(x), float(y), rel_tol=REAL_RTOL, abs_tol=REAL_ATOL)


def real_agrees(case, got) -> bool:
    exp, nodes = case.expected, case.node_keys()
    keyed_edges = {(nodes[a], nodes[m]): e._replace(
        observed=(e.frac_a, e.frac_m) if e.observed is None else e.observed)
        for (a, m), e in exp.edges.items()}
    ok = got["edges"] == keyed_edges
    ok &= got["isolated"] == {nodes[k]: v for k, v in exp.isolated.items()}
    ok &= got["unaccepted"] == {nodes[k]: v for k, v in (exp.unaccepted or {}).items()}
    want = {(nodes[a], nodes[m]): v for (a, m), v in exp.measures.items()}
    ok &= set(got["measures"]) == set(want) and all(
        all(_close(x, y) for x, y in zip(got["measures"][k], want[k])) for k in want)
    ok &= set(got["unions"]) == set(exp.unions) and all(
        _close(got["unions"][k], v) for k, v in exp.unions.items())
    return bool(ok)


@pytest.mark.parametrize("name", REAL)
def test_real_cases_are_valid_inputs(name):
    case = REAL[name]
    for fx in (case.a, case.m):
        fx.mask.check_invariants()
        fx.catalog.check_invariants()
        fx.catalog.check_against(fx.mask)
    nodes = case.node_keys()
    assert len(set(nodes.values())) == len(nodes)
    if case.overlap is not None:
        case.overlap.check_invariants()
        case.overlap.locate(case.a.mask, case.m.mask)


def _bounds_of(mask, name):
    ds = mask.dataset
    return np.asarray(ds[ds[name].attrs["bounds"]].values, float)


@pytest.mark.parametrize("name", [n for n in REAL if REAL[n].overlap is not None])
def test_real_overlap_areas_are_the_analytic_intersections(name):
    """Check every piece against the intersection of the CF bounds of its cells."""
    case = REAL[name]
    tab = case.overlap.dataset
    src_lat, src_lon = _bounds_of(case.a.mask, "lat"), _bounds_of(case.a.mask, "lon")
    dst_lat, dst_lon = _bounds_of(case.m.mask, "lat"), _bounds_of(case.m.mask, "lon")
    for k in range(case.overlap.n_pieces):
        sy, sx = int(tab["piece_src_index_y"].values[k]), int(tab["piece_src_index_x"].values[k])
        ty, tx = int(tab["piece_dst_index_y"].values[k]), int(tab["piece_dst_index_x"].values[k])
        lat0, lat1 = max(src_lat[sy, 0], dst_lat[ty, 0]), min(src_lat[sy, 1], dst_lat[ty, 1])
        lon0, lon1 = max(src_lon[sx, 0], dst_lon[tx, 0]), min(src_lon[sx, 1], dst_lon[tx, 1])
        assert math.isclose(float(tab["piece_area_km2"].values[k]),
                            sphere(lat0, lat1, lon0, lon1), rel_tol=REAL_RTOL, abs_tol=REAL_ATOL)


@pytest.mark.parametrize("name", REAL)
def test_real_oracle_matches_literals(name):
    case = REAL[name]
    got, exp, nodes = oracle_real(case), case.expected, case.node_keys()
    assert got["edges"] == {(nodes[a], nodes[m]): e._replace(
        observed=(e.frac_a, e.frac_m) if e.observed is None else e.observed)
        for (a, m), e in exp.edges.items()}
    assert got["isolated"] == {nodes[k]: v for k, v in exp.isolated.items()}
    assert got["unaccepted"] == {nodes[k]: v for k, v in (exp.unaccepted or {}).items()}
    want = {(nodes[a], nodes[m]): v for (a, m), v in exp.measures.items()}
    assert set(got["measures"]) == set(want)
    for key, value in want.items():
        for field, x, y in zip(MeasureExp._fields, got["measures"][key], value):
            assert _close(x, y), (key, field, x, y)
    assert set(got["unions"]) == set(exp.unions)
    for key, value in exp.unions.items():
        assert _close(got["unions"][key], value), (key, got["unions"][key], value)
    assert real_agrees(case, got)


@pytest.mark.parametrize("name,mutation", [
    ("real-g-exact-threshold", "exclusive_threshold"),      # f = 1 = theta - 0 must be present
    ("real-g-unknown", "unknown_piece_as_absent"),          # a piece without data is unknown
    ("real-g-g4-other-piece", "unknown_piece_as_absent"),
    ("real-g-g1-gap", "n_without_joint_validity"),
    ("real-c-two-voxels", "union_by_sum"),                  # the air cell counts once
    ("real-g-base", "union_by_sum"),                        # the sea unit-day once
    ("real-c5b-g2", "q5b_without_ej"),  # weight remapped marine Q by E_j/A_dst
])
def test_mutated_real_oracle_disagrees_with_literals(name, mutation):
    case = REAL[name]
    assert real_agrees(case, oracle_real(case))
    assert not real_agrees(case, oracle_real(case, mut=mutation))


# --- oracle for real tracked cases F9 and F11 -------------------------------------------------
#
# Brute force over (node, day, cell). It reads as DATA the masks, the local catalogs, the label
# and ``added`` fields of the ObjectField, the members of the LineageGraph and the rows of the
# tracked catalog, plus the columns of the OverlapTable (grid); it imports nothing from
# xhw._compound* or xhw._coupling. It uses ``classify`` and ``link_phases`` with the thermal
# evidence of each tracked node, all qualified cells for unit totals, evidence on the end day,
# and only active tracked rows as nodes.

REAL_TRACKED = {name: build() for name, build in REAL_TRACKED_CASES.items()}


class TNode(NamedTuple):
    key: NodeKey
    ev: Ev
    evidence: dict                 # day -> frozenset of flat cells with thermal evidence
    counts: EvidenceExp | None     # tracked nodes only


def tracked_nodes(case, side: str, data: RealSide, mut=None) -> tuple[list, int]:
    """Nodes of one side and the number of frozen rows left out."""
    s = case.side(side)
    if not isinstance(s, TrackedSide):
        nodes = [TNode(ev.key, ev, {d: frozenset((ev.cell,)) for d in range(ev.s, ev.e + 1)
                                    if data.present(ev.cell, d)}, None)
                 for ev in data.events if ev.qualified]
        return nodes, 0
    cat, run = s.tracked.dataset, s.tracked.provenance.run_id
    frozen = set() if mut == "frozen_as_node" else set(s.frozen)
    cells, added = s.event_cells(), s.added()
    starts, ends = day_number(cat["start"].values), day_number(cat["end"].values)
    nodes = []
    for k, event_id in enumerate(cat["event_id"].values.tolist()):
        if event_id in frozen:
            continue
        evidence, member, morph, unq = {}, 0, 0, 0
        for d, cs in cells[event_id].items():
            for c in cs:
                member += 1
                if added[d - data.first, c]:
                    morph += 1
                    thermal = mut == "morphology_as_evidence"
                elif data.present(c, d):
                    thermal = True
                else:
                    unq += 1
                    thermal = mut == "unqualified_as_evidence"
                if thermal:
                    evidence.setdefault(d, set()).add(c)
        s0, e0 = int(starts[k]), int(ends[k])
        bridged = sum(1 for d in range(s0, e0 + 1) if d not in cells[event_id])
        ev = Ev(NodeKey(side, run, int(event_id)), s0, e0,
                bool(cat["left_censored"].values[k]), bool(cat["right_censored"].values[k]))
        nodes.append(TNode(ev.key, ev, {d: frozenset(c) for d, c in evidence.items()},
                           EvidenceExp(member, morph, unq, bridged)))
    return nodes, len(frozen)


class TrackedUnits:
    """Units of a case and the state of each side in a unit and day."""

    def __init__(self, case, A: RealSide, M: RealSide, mut=None):
        self.case, self.A, self.M, self.mut = case, A, M, mut
        if case.rule == SAME_SUPPORT:
            self.cells = {name: {"a": (c,), "m": (c,)} for c, name in case.units.items()}
            self.air = {}
        else:
            units = real_units(case)
            self.cells = {u.name: {"a": tuple(c for c, *_ in u.air),
                                   "m": tuple(v for v, *_ in u.marine)} for u in units.values()}
            self.air = {u.name: u for u in units.values()}
        self.members: dict = {}            # day -> air cells that are evidence of some node

    def state(self, side: str, unit: str, day: int) -> str:
        data = self.A if side == "a" else self.M
        if data.at(day) is None:
            return "outside"
        if side == "a" and unit in self.air:
            u = self.air[unit]
            if any(data.unknown(c, day) for c, *_ in u.air):
                return "unknown"
            active = 0.0
            for c, area, _w in u.air:
                use = (c in self.members.get(day, ()) if self.mut == "members_only_threshold"
                       else True)
                if use and data.present(c, day):
                    active += area
            limit = self.case.theta - self.case.epsilon
            return "present" if active / u.E >= limit else "absent"
        (cell,) = self.cells[unit][side]
        if data.present(cell, day):
            return "present"
        return "unknown" if not data.ok(cell, day) else "absent"

    def contrib(self, side: str, node: TNode, day: int) -> set:
        """Units the node feeds on that day: a unit with an evidence cell of the node, present
        for its side (implied in same_support and for the native marine cell)."""
        cells = node.evidence.get(day, frozenset())
        out = set()
        for unit, by_side in self.cells.items():
            if not cells & set(by_side[side]):
                continue
            if side == "a" and unit in self.air and self.state("a", unit, day) != "present":
                continue
            out.add(unit)
        return out


def _ends(units: TrackedUnits, side: str, node: TNode, mut) -> tuple:
    """(end day, its units), (start day, its units): the ends of the tracked catalog,
    with evidence required on that very day."""
    fed = sorted(d for d in node.evidence if units.contrib(side, node, d))
    e, s = node.ev.e, node.ev.s
    if mut == "endpoint_last_evidence" and fed:
        e, s = fed[-1], fed[0]
    return (e, units.contrib(side, node, e)), (s, units.contrib(side, node, s))


def tracked_state(case, units: TrackedUnits, side: str, node: TNode, pending: bool) -> str:
    """Search state of a node without accepted edge over its required unit-days;
    undetermined prevails over pending."""
    par = case.params
    w0, w1 = par.window
    S = par.max_separation_days
    other_side = "m" if side == "a" else "a"
    other = units.M if side == "a" else units.A
    states = {PENDING} if pending else set()
    if node.ev.left or node.ev.right:
        states.add(UNDETERMINED)
    if not node.evidence:
        states.add(UNDETERMINED)                         # no thermal evidence at all
    horizon = {(d, u) for d in node.evidence if w0 <= d <= w1
               for u in units.contrib(side, node, d)}
    (e, ue), (s, us) = _ends(units, side, node, None)
    horizon |= {(d, u) for d in range(e + 1, e + S + 2) for u in ue}
    horizon |= {(d, u) for d in range(s - S - 1, s) for u in us}
    for d, u in sorted(horizon):
        if not (w0 <= d <= w1) or other.at(d) is None:
            states.add(UNDETERMINED)
            continue
        theirs = units.state(other_side, u, d)
        if theirs == "unknown":
            states.add(UNDETERMINED)
        elif theirs != "present" and any(other.context_open(c, d, w0, w1)
                                         for c in units.cells[u][other_side]):
            states.add(UNDETERMINED)
    for state in (UNDETERMINED, PENDING):
        if state in states:
            return state
    return NO_PARTNER


def oracle_tracked(case, mut=None) -> dict:
    par, basis = case.params, case.params.basis
    w0, w1 = par.window
    A, M = RealSide("a", case.fixture("a"), basis), RealSide("m", case.fixture("m"), basis)
    a_nodes, a_frozen = tracked_nodes(case, "a", A, mut)
    m_nodes, m_frozen = tracked_nodes(case, "m", M, mut)
    units = TrackedUnits(case, A, M, mut)
    for node in a_nodes:
        for d, cs in node.evidence.items():
            units.members.setdefault(d, set()).update(cs)
    both = {u: [d for d in range(A.first, A.last + 1)
                if units.state("a", u, d) == "present" and units.state("m", u, d) == "present"]
            for u in units.cells}

    def joint_valid(d):
        return (A.at(d) is not None and M.at(d) is not None and bool(A.valid[d - A.first].all())
                and bool(M.valid[d - M.first].all()))

    edges, links, edge_units, measures = {}, {}, {}, {}
    for a in a_nodes:
        for m in m_nodes:
            contact = [(d, u) for d in range(max(a.ev.s, m.ev.s, w0), min(a.ev.e, m.ev.e, w1) + 1)
                       for u in sorted(units.contrib("a", a, d) & units.contrib("m", m, d))]

            def prec(first_is_a, a=a, m=m):
                first, fs = (a, "a") if first_is_a else (m, "m")
                second, ss = (m, "m") if first_is_a else (a, "a")
                (de, ue), _ = _ends(units, fs, first, mut)
                _, (ds, us) = _ends(units, ss, second, mut)
                return [x for u in sorted(ue & us) for x in ((de, u), (ds, u))]

            ta = {d for d in a.evidence if w0 <= d <= w1}
            tm = {d for d in m.evidence if w0 <= d <= w1}
            edge = classify(a.ev, m.ev, par, contact, prec, ta, tm, joint_valid)
            if edge is None:
                continue
            edge = edge._replace(phases=link_phases(edge, both, par))
            pair = (a.key, m.key)
            edges[pair] = edge
            edge_units[pair] = tuple(sorted({u for _, u in edge.witnesses}))
            found = []
            for unit, first, last, _elig in edge.phases:
                n = len({d for d, u in edge.witnesses if u == unit and first <= d <= last})
                if mut == "phase_to_each_parent":
                    n = last - first + 1
                found.append((unit, first, last, n))
            links[pair] = tuple(found)
            if case.expected.measures is not None:
                n_w = sum(1 for d, _u in edge.witnesses if edge.kind == CONCURRENT
                          and joint_valid(d))

                def q(node, t):
                    return sum(len(node.evidence[d]) for d in t if joint_valid(d))

                def qn(node, data):
                    return sum(1 for d, cs in node.evidence.items() for c in cs if data.ok(c, d))

                measures[pair] = MeasureExp(n_w, q(a, ta), qn(a, A), n_w, q(m, tm), qn(m, M))
    accepted = {k for pair, e in edges.items() if e.status == ACCEPTED for k in pair}
    with_pending = {k for pair, e in edges.items() if e.status != ACCEPTED for k in pair}
    states = {}
    for side, nodes in (("a", a_nodes), ("m", m_nodes)):
        for node in nodes:
            if node.key not in accepted:
                states[node.key] = tracked_state(case, units, side, node,
                                                 node.key in with_pending)
    return {"edges": edges, "units": edge_units, "links": links, "states": states,
            "evidence": {n.key: n.counts for n in (*a_nodes, *m_nodes) if n.counts is not None},
            "n_nodes": {"a": len(a_nodes), "m": len(m_nodes)},
            "frozen": {"a": a_frozen, "m": m_frozen}, "measures": measures, "both": both}


_P5_FIELDS = {"status": None, "reasons": None, "provisional": None}


def tracked_agrees(case, got) -> bool:
    """Compare the oracle with the literals for edges and states covered by the fixture."""
    exp, nodes = case.expected, case.node_keys()
    p5_pairs = {(nodes[x[0]], nodes[x[1]]) for x in exp.p5 if isinstance(x, tuple)}
    p5_nodes = {nodes[x] for x in exp.p5 if not isinstance(x, tuple)}

    def strip(pair, edge):
        return edge._replace(**_P5_FIELDS) if pair in p5_pairs else edge

    want = {(nodes[a], nodes[m]): e for (a, m), e in normalized(exp.edges).items()}
    ok = {k: strip(k, v) for k, v in got["edges"].items()} == {
        k: strip(k, v) for k, v in want.items()}
    ok &= got["units"] == {(nodes[a], nodes[m]): v for (a, m), v in exp.units.items()}
    ok &= got["links"] == {(nodes[a], nodes[m]): v for (a, m), v in exp.links.items()}
    ok &= {k: v for k, v in got["states"].items() if k not in p5_nodes} == {
        nodes[k]: v for k, v in exp.states.items()}
    ok &= got["evidence"] == {nodes[k]: v for k, v in exp.evidence.items()}
    ok &= got["n_nodes"] == exp.n_nodes and got["frozen"] == exp.frozen
    if exp.measures is not None:
        ok &= got["measures"] == {(nodes[a], nodes[m]): v for (a, m), v in exp.measures.items()}
    return bool(ok)


@pytest.mark.parametrize("name", REAL_TRACKED)
def test_real_tracked_chain_and_labels(name):
    """Every tracked side is a verified chain of public products, and every active row (or
    cell-catalog row) carries exactly one label."""
    case = REAL_TRACKED[name]
    for side in ("a", "m"):
        s = case.side(side)
        if isinstance(s, TrackedSide):
            check_chain(s)
            assert s.objects.source_layer == case.params.basis
    keys = case.node_keys()
    assert len(set(keys.values())) == len(keys)


@pytest.mark.parametrize("name", REAL_TRACKED)
def test_real_tracked_oracle_matches_literals(name):
    case = REAL_TRACKED[name]
    got, exp, nodes = oracle_tracked(case), case.expected, case.node_keys()
    assert got["evidence"] == {nodes[k]: v for k, v in exp.evidence.items()}
    assert got["n_nodes"] == exp.n_nodes and got["frozen"] == exp.frozen
    assert set(got["edges"]) == {(nodes[a], nodes[m]) for a, m in exp.edges}
    assert tracked_agrees(case, got)


@pytest.mark.parametrize("name", REAL_TRACKED)
def test_real_tracked_literal_edge_invariants(name):
    case = REAL_TRACKED[name]
    for key, edge in case.expected.edges.items():
        test_literal_edge_invariants(f"{name}{key}", edge, case.params)
        assert case.expected.units[key] == tuple(sorted({u for _, u in edge.witnesses}))


@pytest.mark.parametrize("name,mutation", [
    ("f9r-morphology-y", "morphology_as_evidence"),       # an added cell is no evidence
    ("f9r-endpoint", "unqualified_as_evidence"),          # a member needs a qualified event
    ("f11r-filtered", "members_only_threshold"),          # theta on all qualified cells
    ("f9r-endpoint", "endpoint_last_evidence"),           # the end day of the catalog
    ("f9r-frozen", "frozen_as_node"),                     # frozen rows are not nodes
    ("f11r-base", "phase_to_each_parent"),                # F11: only the shared phase days
])
def test_mutated_tracked_oracle_disagrees_with_literals(name, mutation):
    case = REAL_TRACKED[name]
    assert tracked_agrees(case, oracle_tracked(case))
    assert not tracked_agrees(case, oracle_tracked(case, mut=mutation))


def test_real_f9_matches_the_abstract_literals_it_keeps():
    """Where the geometry allows it, the real variant has the abstract edge."""
    for real, abstract in (("f9r-start-y", "f9-start-y"), ("f9r-two-units", "f9-two-units"),
                           ("f9r-start-x", "f9-start-x"), ("f9r-bridge", "f9-bridge-day")):
        assert REAL_TRACKED[real].expected.edges == TRACKED[abstract].edges, real
    assert (REAL_TRACKED["f9r-mixed"].expected.edges
            == REAL_TRACKED["f9r-start-y"].expected.edges)


def test_f11r_reproduces_the_abstract_links_with_m3_ids():
    """The abstract F11 and its tracked counterpart have the same edges,
    contributions and phase days; only the integers differ."""
    for tag in ("base", "foreign-phase"):
        real, abstract = REAL_TRACKED[f"f11r-{tag}"].expected, case_f11(tag)
        # F11 stores the expected phase links separately in ``links``.
        assert sorted(e._replace(phases=()) for e in real.edges.values()) == sorted(
            abstract.edges.values())
        assert sorted(n for v in real.links.values() for *_, n in v) == sorted(
            n for v in abstract.links.values() for *_, n in v)


def test_f11r_same_integer_on_both_sides_is_two_nodes():
    case = REAL_TRACKED["f11r-base"]
    keys = case.node_keys()
    assert keys["A7"].event_id == keys["M3"].event_id == 1
    assert keys["A7"] != keys["M3"] and keys["A7"].run_id != keys["M3"].run_id


@pytest.mark.parametrize("name", [n for n in REAL_TRACKED if REAL_TRACKED[n].phases is not None])
def test_f11r_phases_come_from_the_local_catalogs(name):
    """Compound phases use local catalog IDs. The oracle checks their runs of days with
    both sides present."""
    case = REAL_TRACKED[name]
    ph = case.phases
    assert ph.source_catalog_run_id_a == case.a.local.provenance.run_id
    assert ph.source_catalog_run_id_m == case.m.local.provenance.run_id
    assert ph.source_catalog_run_id_a != case.a.tracked.provenance.run_id
    ds = ph.dataset
    got = sorted(zip(day_number(ds["phase_start"].values).tolist(),
                     day_number(ds["phase_end"].values).tolist()))
    both = oracle_tracked(case)["both"]["j"]
    assert got == [(r[0], r[-1]) for r in runs_of(both)]
    want = {(u, f, la) for e in case.expected.edges.values() for u, f, la, _ in e.phases}
    assert {("j", f, la) for f, la in got} == want
    local_ids = set(case.a.local.dataset["event_id"].values.tolist())
    assert set(ds["relation_event_id_a"].values.tolist()) <= local_ids


def test_f11r_filtered_has_a_phase_relation_without_node():
    """A one-cell event dropped by the area filter feeds the phase without a tracked node."""
    case = REAL_TRACKED["f11r-filtered"]
    ds, local = case.phases.dataset, case.a.local.dataset
    cells = {d: c for e in case.a.event_cells().values() for d, c in e.items()}
    dims = case.a.mask.grid.spatial_dims
    shape = tuple(int(case.a.mask.dataset.sizes[d]) for d in dims)
    flat = np.ravel_multi_index(tuple(local[f"index_{d}"].values for d in dims), shape)
    first = day_number(local["start"].values)
    covered = {int(i) for i, c, d in zip(local["event_id"].values, flat, first)
               if c in cells.get(int(d), ())}
    related = set(ds["relation_event_id_a"].values.tolist())
    assert len(related) == 3 and len(related - covered) == 1


def test_tracked_products_of_another_run_are_refused():
    """The same tracked event ids from another run fail the existing checks of the chain."""
    case = REAL_TRACKED["f11r-base"]
    other = track_side(case.a.fixture, tracked_recipe("event_membership"), run_id="other")
    assert (other.tracked.dataset["event_id"].values.tolist()
            == case.a.tracked.dataset["event_id"].values.tolist())
    with pytest.raises(xhw.XHWError):
        case.a.lineage.check_catalog(other.tracked)
    with pytest.raises(xhw.XHWError):
        case.a.lineage.check_against(other.objects)
    shifted = tracked_mask("a", (GCell((0, 0), ((4, 5),)), GCell((0, 2), ((6, 6),))),
                           lon_edges=TRACK_W, last=40, run_id="another-mask")
    with pytest.raises(xhw.XHWError):
        case.a.lineage.to_event_catalog(shifted.mask)


def test_new_event_vigent_row_starts_on_the_earliest_absorbed_day():
    """Monitoring, ``merge_rule="new_event"``: the active event E3 holds the members of the two
    frozen ones and its start is the earliest of theirs."""
    case = REAL_TRACKED["f9r-frozen"]
    cat = case.a.tracked.dataset
    start = dict(zip(cat["event_id"].values.tolist(), day_number(cat["start"].values).tolist()))
    into = dict(zip(cat["event_id"].values.tolist(), cat["merged_into"].values.tolist()))
    assert into == {1: 3, 2: 3, 3: 0}
    assert start[3] == min(start[1], start[2]) == 1
    cells = case.a.event_cells()
    for frozen in (1, 2):
        for d, cs in cells[frozen].items():
            assert cs <= cells[3][d]


@pytest.mark.parametrize("seed", range(12))
def test_event_membership_end_days_always_hold_evidence(seed):
    """With ``event_membership`` a real recipe (closing,
    bridged track) never leaves the first or last day of a tracked event without thermal
    evidence: the closing adds cells only between active cells of the same day, and a bridged
    day is interior. Random masks, both modes."""
    rng_ = np.random.default_rng(seed)
    n_cells, last = 6, 20
    flag = rng_.random((last + 1, n_cells)) < 0.45
    flag[0] = flag[-1] = False
    cells = []
    for c in range(n_cells):
        runs = _runs(flag[:, c])
        cells.append(GCell((0, c), tuple(r for r in runs if r[1] - r[0] >= 1),
                           loose=tuple(r for r in runs if r[1] == r[0])))
    mode = "monitoring" if seed % 2 else "retrospective"
    fx = tracked_mask("a", cells, lon_edges=tuple(range(n_cells + 1)), last=last,
                      run_id=f"rand-{seed}", mode=mode, min_days=2)
    ts = track_side(fx, tracked_recipe("event_membership", close=True, track_gap=1),
                    mode=mode)
    check_chain(ts)
    data = RealSide("a", ts.fixture, "event_membership")
    added = ts.added()
    cat = ts.tracked.dataset
    for event_id, s, e in zip(cat["event_id"].values.tolist(),
                              day_number(cat["start"].values), day_number(cat["end"].values)):
        members = ts.event_cells()[event_id]
        for d in (int(s), int(e)):
            assert any(not added[d, c] and data.present(c, d) for c in members[d]), (
                seed, event_id, d)
