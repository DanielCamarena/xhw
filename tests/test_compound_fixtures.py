# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Check hand-written compound phase cases against an independent oracle.

The oracle below works on plain per-day boolean arrays (present, valid) and parent intervals,
and reads the fixture masks only as
data (xarray values); it calls nothing from xhw. A disagreement between the oracle and a
hand-written expected value means the case or the definition is wrong: fix the case, never
the expected value to make it pass.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from _compound_fixtures import (
    ALL_CASES,
    CompoundCase,
    coastal_cases,
    series_cases,
)

CASES = {name: build() for name, build in ALL_CASES.items()}


# --- oracle ---------------------------------------------------------------------------------

def runs(flag) -> list[tuple[int, int]]:
    """Maximal runs of True as inclusive (first, last) positions."""
    out, start = [], None
    for k, value in enumerate(flag):
        if value and start is None:
            start = k
        elif not value and start is not None:
            out.append((start, k - 1))
            start = None
    if start is not None:
        out.append((start, len(flag) - 1))
    return out


def side(fixture) -> dict:
    """Plain per-day arrays of one phenomenon (index == day number)."""
    ds = fixture.mask.dataset
    cat = fixture.catalog.dataset
    mem = np.asarray(ds["event_membership"].values, bool)
    exc = np.asarray(ds["exceedance"].values, bool)
    return {
        "mem": mem, "exc": exc, "valid": np.asarray(ds["valid"].values, bool),
        "anomaly": np.asarray(ds["temperature"].values - ds["reference"].values, float),
        "censored": np.asarray(cat["left_censored"].values, bool)
        | np.asarray(cat["right_censored"].values, bool),
    }


def basis_flag(s: dict, basis: str) -> np.ndarray:
    """Layer on which 'present' is read: membership, or exceedance within the parents."""
    return s["mem"] if basis == "event_membership" else s["exc"] & s["mem"]


def state(flag, valid) -> str:
    """present / absent / unknown for one phenomenon and day."""
    if flag:
        return "present"   # incl. a missing day inside an event: counted as present
    return "absent" if valid else "unknown"


def joint(sa: str, sm: str) -> str:
    if "unknown" in (sa, sm):
        return "unknown"   # conservative rule: one invalid side is enough
    if sa == "present" and sm == "present":
        return "both"
    if sa == "present":
        return "only_a"
    if sm == "present":
        return "only_m"
    return "neither"


def oracle_states(a_flag, a_valid, m_flag, m_valid, days) -> list[str]:
    return [joint(state(a_flag[d], a_valid[d]), state(m_flag[d], m_valid[d])) for d in days]


def oracle(case: CompoundCase) -> dict:
    a, m = side(case.ahw), side(case.mhw)
    w0, w1 = case.expected.window
    window = list(range(w0, w1 + 1))
    fa, fm = basis_flag(a, case.membership_basis), basis_flag(m, case.membership_basis)
    day_state = dict(zip(window, oracle_states(fa, a["valid"], fm, m["valid"], window)))
    out_counts = {k: sum(v == k for v in day_state.values())
                  for k in ("both", "only_a", "only_m", "neither", "unknown")}

    both = [d in day_state and day_state[d] == "both" for d in range(len(fa))]
    phases = [(s, e) for s, e in runs(both) if e - s + 1 >= 1]   # min_phase_days = 1
    n_missing = [sum((not a["valid"][d]) or (not m["valid"][d]) for d in range(s, e + 1))
                 for s, e in phases]

    parents = {"a": runs(a["mem"]), "m": runs(m["mem"])}

    def summarize(own: str, opp: str, o: dict, flag) -> tuple:
        fractions, classes, containers = [], [], []
        for p0, p1 in parents[own]:
            active = [d for d in range(p0, p1 + 1) if flag[d] and w0 <= d <= w1]
            num = sum(day_state[d] == "both" for d in active)
            container = [k + 1 for k, (q0, q1) in enumerate(parents[opp])
                         if q0 <= p0 and p1 <= q1]
            unresolved = any(day_state[d] == "unknown" for d in range(p0, p1 + 1)
                             if w0 <= d <= w1) or bool(o["censored"][parents[own].index((p0, p1))])
            if unresolved:
                cls = "undetermined"
            elif num == 0:
                cls = "stand_alone"
            elif len(container) == 1:
                # The parent's whole interval must lie inside one parent of the opposite side.
                # Individual active days need not all be concurrent.
                cls = "contained"
            elif num == len(active):
                cls = "covered"
            else:
                cls = "partial"
            fractions.append((num, len(active)))
            classes.append(cls)
            containers.append(container[0] if cls == "contained" else None)
        return tuple(fractions), tuple(classes), tuple(containers)

    frac_a, cls_a, con_a = summarize("a", "m", a, fa)
    frac_m, cls_m, con_m = summarize("m", "a", m, fm)

    def parent_of(own: str, s: int, e: int) -> int:
        hits = [k + 1 for k, (p0, p1) in enumerate(parents[own]) if p0 <= s and e <= p1]
        assert len(hits) == 1, "a phase must lie inside exactly one parent per side"
        return hits[0]

    phase_parents = []
    for s, e in phases:
        ia, im = parent_of("a", s, e), parent_of("m", s, e)
        phase_parents.append((s, e, ia, im, parents["m"][im - 1][0] - parents["a"][ia - 1][0]))

    # The peak is the day of maximum anomaly (temperature minus reference) of the M parent.
    peak_position = []
    for s, e, _, im, _ in phase_parents:
        p0, p1 = parents["m"][im - 1]
        peak = p0 + int(np.nanargmax(m["anomaly"][p0:p1 + 1]))
        peak_position.append("before_anomaly_peak" if e < peak else
                             "after_anomaly_peak" if s > peak else "spans_anomaly_peak")
    return {"phases": tuple(phases), "counts": out_counts, "fractions_a": frac_a,
            "fractions_m": frac_m, "classes_a": cls_a, "classes_m": cls_m,
            "container_a": con_a, "container_m": con_m,
            "phase_parents": tuple(phase_parents), "n_missing_days": tuple(n_missing),
            "peak_position": tuple(peak_position), "parents": parents}


# --- fixture mask and catalog validation ------------------------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_masks_and_catalogs_are_valid(name):
    case = CASES[name]
    for fixture, phenomenon in ((case.ahw, "ahw"), (case.mhw, "mhw")):
        fixture.mask.check_invariants()
        fixture.catalog.check_invariants()
        fixture.catalog.check_against(fixture.mask)
        assert fixture.mask.definition.phenomenon == phenomenon
        assert fixture.catalog.definition.phenomenon == phenomenon
    assert case.ahw.mask.grid.domain == "land" and case.mhw.mask.grid.domain == "ocean"
    assert case.ahw.mask.dataset.sizes["time"] == case.mhw.mask.dataset.sizes["time"]
    assert bool(np.all(case.ahw.mask.dataset["time"].values
                       == case.mhw.mask.dataset["time"].values))


@pytest.mark.parametrize("name", CASES)
def test_catalog_events_are_the_membership_runs(name):
    """Catalog start/end (as day numbers) are the runs of event_membership, event_id by start."""
    case = CASES[name]
    for fixture in (case.ahw, case.mhw):
        origin = fixture.mask.dataset["time"].values[0]
        cat = fixture.catalog.dataset
        starts = ((cat["start"].values - origin) // np.timedelta64(1, "D")).astype(int)
        ends = ((cat["end"].values - origin) // np.timedelta64(1, "D")).astype(int)
        mem = np.asarray(fixture.mask.dataset["event_membership"].values, bool)
        assert list(zip(starts, ends)) == runs(mem)
        assert list(cat["event_id"].values) == list(range(1, len(starts) + 1))


def test_g_missing_day_is_bridged_inside_the_event():
    case = CASES["g"]
    ds = case.mhw.mask.dataset
    assert not bool(ds["valid"].values[6]) and bool(ds["event_membership"].values[6])
    assert bool(ds["joined_gap"].values[6]) and not bool(ds["exceedance"].values[6])
    assert int(ds["invalid_reason"].values[6]) == 2   # missing_data


# --- oracle against the hand-written expected values ----------------------------------------

FIELDS = ("phases", "counts", "fractions_a", "fractions_m", "classes_a", "classes_m",
          "container_a", "container_m", "phase_parents", "n_missing_days")


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("field", FIELDS)
def test_oracle_matches_hand_written_expectation(name, field):
    case = CASES[name]
    assert oracle(case)[field] == getattr(case.expected, field)


def test_peak_position_uses_the_anomaly_not_the_temperature():
    case = CASES["i"]
    result = oracle(case)
    assert result["peak_position"] == case.expected.peak_position
    m = side(case.mhw)
    # the case is a real trap: the SST maximum (day 8) is not the anomaly maximum (day 5)
    temperature = np.asarray(case.mhw.mask.dataset["temperature"].values)
    assert int(np.argmax(temperature)) == 8 and int(np.argmax(m["anomaly"])) == 5


def test_counts_add_up_to_the_window():
    for case in CASES.values():
        w0, w1 = case.expected.window
        assert sum(case.expected.counts.values()) == w1 - w0 + 1


def test_j_bases_differ_only_in_what_is_active():
    exc, mem = CASES["j_exceedance"], CASES["j_event_membership"]
    assert exc.expected.phases == mem.expected.phases           # same shared days...
    assert exc.expected.classes_a == ("covered",)               # ...but another question
    assert mem.expected.classes_a == ("partial",)
    assert exc.expected.container_a == mem.expected.container_a == (None,)


# --- k: same (empty) intersection, different series ------------------------------------------

@pytest.mark.parametrize("case", series_cases(), ids=lambda c: c.name)
def test_series_counts_and_daily_states(case):
    a = [c == "1" for c in case.a]
    m = [c == "1" for c in case.m]
    valid = [True] * len(a)
    states = tuple(oracle_states(a, valid, m, valid, range(len(a))))
    assert states == case.states
    assert {k: states.count(k) for k in case.counts} == case.counts
    assert runs([s == "both" for s in states]) == []      # empty intersection in all of them


def test_series_with_equal_intersection_are_distinguishable_by_state():
    k1, k2, k3 = series_cases()
    assert k1.states != k2.states            # same intersection, different daily states
    assert k1.counts == k2.counts            # same day counts
    assert k1.counts != k3.counts            # ...but not for a series with other marginals


# --- l: coastal pairs, nearest sea cell with fixed tie-break ----------------------------------

EARTH_RADIUS_KM = 6371.0


def haversine_km(p, q) -> float:
    """Great-circle distance in km between (lat, lon) points in degrees (R = 6371 km)."""
    la1, lo1, la2, lo2 = (math.radians(v) for v in (*p, *q))
    h = (math.sin((la2 - la1) / 2) ** 2
         + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


#: numerical tolerance for a distance tie (1 micrometre): absorbs floating-point error of the
#: haversine for geometrically exact ties (four equidistant cells) and nothing else
TIE_TOLERANCE_KM = 1e-9


def nearest_pairs(land, sea, max_km, *, all_ties=False):
    """One pair per land cell: smallest distance, then smallest latitude, then smallest
    longitude. ``max_km`` is applied to the unrounded distance (``<=``); distances
    within TIE_TOLERANCE_KM of the minimum are ties. ``all_ties`` keeps every tie."""
    pairs = []
    for cell in land:
        dist = [(haversine_km(cell, s), s) for s in sea]
        dist = [(d, s) for d, s in dist if d <= max_km]
        if not dist:
            continue
        best = min(d for d, _ in dist)
        ties = sorted(s for d, s in dist if d - best <= TIE_TOLERANCE_KM)
        pairs += [(cell, s) for s in (ties if all_ties else ties[:1])]
    return tuple(pairs)


@pytest.mark.parametrize("case", coastal_cases(), ids=lambda c: c.name)
def test_coastal_pair_rule(case):
    assert nearest_pairs(case.land, case.sea, case.max_distance_km) == case.pairs
    assert (nearest_pairs(case.land, case.sea, case.max_distance_km, all_ties=True)
            == case.sensitivity_pairs)
    if case.distance_km is not None:
        land, sea = case.pairs[0]
        assert haversine_km(land, sea) == pytest.approx(case.distance_km, abs=0.02)


def test_l1_four_cells_are_really_equidistant():
    case = coastal_cases()[0]
    distances = [haversine_km(case.land[0], s) for s in case.sea]
    assert max(distances) - min(distances) <= TIE_TOLERANCE_KM


def test_a_pair_exactly_at_the_maximum_distance_is_kept():
    # The limit is inclusive and applied to the unrounded distance.
    land, sea = (0.0, 0.0), (0.0, 0.1)
    limit = haversine_km(land, sea)
    assert nearest_pairs((land,), (sea,), limit) == ((land, sea),)
    assert nearest_pairs((land,), (sea,), limit * (1 - 1e-12)) == ()
