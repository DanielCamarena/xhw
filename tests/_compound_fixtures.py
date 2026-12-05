# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Hand-built cases for compound phases.

Each case pairs one-cell phenomena, A (atmospheric, AHW, ``perkins2013`` TX90) and M (marine,
MHW, ``hobday``),
built with ``point_mask``/``catalog`` like F7, plus the EXPECTED result written by hand as
literals.

Index convention (the one of F7): the mask time axis starts on 1999-12-31 and index ``k`` is
"day k"; index 0 is a padding day, so no event touches the window start (which would censor
it), and one more padding day follows the last real day. Days are therefore numbered from 1.
``window`` is the evaluation window ``(first_day, last_day)`` over which the day counts and
the parent denominators are taken. The padding days are outside it. Phases use
``min_phase_days = 1`` everywhere. Intervals are inclusive.

Expected-value conventions
- ``phases``: ``(start, end)`` of each concurrent phase (maximal runs of days with both
  phenomena present).
- ``fractions_a`` / ``fractions_m``: per parent (event_id 1, 2, ... in start order within each
  catalog), ``(numerator, denominator)`` in days: active days of the parent that are
  concurrent, over its active days in the window. Never a pre-divided ratio.
- ``classes_*`` / ``container_*``: class of each parent and, if ``contained``, the
  event_id of the single opposing parent that contains it.
- ``phase_parents``: ``(phase_start, phase_end, a_event_id, m_event_id, lag_start)`` with
  ``lag_start = start_M - start_A`` of the parents.
- ``n_missing_days``: per phase, days of the phase on which a side has no data but is inside
  an event as a joined gap.
- ``counts``: day counts ``both / only_a / only_m / neither / unknown`` over the window.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from _fixtures import (
    Fixture,
    ahw_baseline,
    baseline,
    catalog,
    days,
    flags,
    grid,
    hobday,
    perkins2013,
    point_mask,
)

import xhw

START = "1999-12-31"
MISSING_DATA = 2  # invalid_reason bit of missing data
_TEMP_ATTRS = {"units": "degC", "units_metadata": "temperature: on_scale"}


class Expected(NamedTuple):
    window: tuple[int, int]
    phases: tuple[tuple[int, int], ...]
    counts: dict
    fractions_a: tuple[tuple[int, int], ...]
    fractions_m: tuple[tuple[int, int], ...]
    classes_a: tuple[str, ...]
    classes_m: tuple[str, ...]
    container_a: tuple[int | None, ...]
    container_m: tuple[int | None, ...]
    phase_parents: tuple[tuple[int, int, int, int, int], ...]
    n_missing_days: tuple[int, ...]
    peak_position: tuple[str, ...] | None = None  # per phase, relative to the M parent


@dataclass(frozen=True)
class CompoundCase:
    name: str
    ahw: Fixture
    mhw: Fixture
    expected: Expected
    membership_basis: str = "event_membership"
    note: str = ""


def counts(both: int, only_a: int, only_m: int, neither: int, unknown: int = 0) -> dict:
    return {"both": both, "only_a": only_a, "only_m": only_m, "neither": neither,
            "unknown": unknown}


def _row(start: int, end: int, n_gap: int = 0) -> tuple:
    """Catalog row of a qualified, uncensored one-cell event (written from the days)."""
    duration = end - start + 1
    return ((), start, end, duration, duration - n_gap, n_gap, False, False, 0, True, False)


def _ahw(last_day: int, exc_runs, *, mem_runs=None, invalid=(), max_gap_days=None,
         run_id: str, domain: str = "land") -> Fixture:
    """AHW one-cell mask: TX 31 on exceedance days, threshold 30, reference 25 (``domain``)."""
    n = last_day + 2
    exc = flags(n, *(d for s, e in exc_runs for d in days(s, e)))
    mem = flags(n, *(d for s, e in (mem_runs or exc_runs) for d in days(s, e)))
    temp = np.where(exc, 31.0, 26.0)
    reason = np.zeros(n, np.uint8)
    for d in invalid:
        temp[d], reason[d] = np.nan, MISSING_DATA
    extra = {} if max_gap_days is None else {"max_gap_days": max_gap_days}
    definition = perkins2013("max", **extra)
    mask = point_mask(temp, exc, mem, mem & ~exc, definition=definition, start=START,
                      invalid_reason=reason, threshold=30.0, reference=25.0,
                      grid_spec=grid(domain=domain), base=ahw_baseline(), run_id=run_id)
    rows = [_row(s, e, int(np.sum(mem[s:e + 1] & ~exc[s:e + 1]))) for s, e in _runs(mem)]
    return Fixture(mask, catalog(mask, rows))


def _mhw(last_day: int, exc_runs, *, mem_runs=None, invalid=(), max_gap_days=None,
         missing_policy=None, run_id: str, extra=None, rows=None) -> Fixture:
    """MHW one-cell mask: SST 13 on exceedance days, threshold 12, reference 10 (ocean)."""
    n = last_day + 2
    exc = flags(n, *(d for s, e in exc_runs for d in days(s, e)))
    mem = flags(n, *(d for s, e in (mem_runs or exc_runs) for d in days(s, e)))
    temp = np.where(exc, 13.0, 10.0)
    reason = np.zeros(n, np.uint8)
    for d in invalid:
        temp[d], reason[d] = np.nan, MISSING_DATA
    overrides = {}
    if max_gap_days is not None:
        overrides["max_gap_days"] = max_gap_days
    if missing_policy is not None:
        overrides["missing_policy"] = missing_policy
    mask = point_mask(temp, exc, mem, mem & ~exc, definition=hobday(**overrides), start=START,
                      invalid_reason=reason, base=baseline(), run_id=run_id, extra=extra)
    if rows is None:
        rows = [_row(s, e, int(np.sum(mem[s:e + 1] & ~exc[s:e + 1]))) for s, e in _runs(mem)]
    return Fixture(mask, catalog(mask, rows))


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


def _series(name: str, last_day: int, a: tuple, m: tuple, window, exp: Expected,
            **kw) -> CompoundCase:
    """Case with AHW days `a` and MHW days `m` (lists of (start, end)), one event each run."""
    return CompoundCase(
        name, _ahw(last_day, a, run_id=f"{name}-ahw"),
        _mhw(last_day, m, run_id=f"{name}-mhw"), exp, **kw)


# --- a. Base case ----------------------------------------------------------------------

def case_a_base() -> CompoundCase:
    """A 4-6, M 1-10: phase [4,6]; A 3/3 contained in M, M 3/10 partial; lag 1 - 4 = -3."""
    return _series("a-base", 10, ((4, 6),), ((1, 10),), (1, 10), Expected(
        window=(1, 10), phases=((4, 6),), counts=counts(3, 0, 7, 0),
        fractions_a=((3, 3),), fractions_m=((3, 10),),
        classes_a=("contained",), classes_m=("partial",),
        container_a=(1,), container_m=(None,),
        phase_parents=((4, 6, 1, 1, -3),), n_missing_days=(0,)))


# --- b. Precedence without concurrence ----------------------------------------

def case_b_precedence() -> CompoundCase:
    """A 1-3, M 5-10: no phase. Both parents stand alone."""
    return _series("b-precedence", 10, ((1, 3),), ((5, 10),), (1, 10), Expected(
        window=(1, 10), phases=(), counts=counts(0, 3, 6, 1),
        fractions_a=((0, 3),), fractions_m=((0, 6),),
        classes_a=("stand_alone",), classes_m=("stand_alone",),
        container_a=(None,), container_m=(None,),
        phase_parents=(), n_missing_days=()))


# --- c. Two AHW inside one MHW ------------------------------------------------

def case_c_two_ahw_one_mhw() -> CompoundCase:
    """A1 2-4 and A2 7-9 inside M 1-10: two phases, one M parent; union 6 days, M 6/10."""
    return _series("c-two-ahw", 10, ((2, 4), (7, 9)), ((1, 10),), (1, 10), Expected(
        window=(1, 10), phases=((2, 4), (7, 9)), counts=counts(6, 0, 4, 0),
        fractions_a=((3, 3), (3, 3)), fractions_m=((6, 10),),
        classes_a=("contained", "contained"), classes_m=("partial",),
        container_a=(1, 1), container_m=(None,),
        phase_parents=((2, 4, 1, 1, -1), (7, 9, 2, 1, -6)), n_missing_days=(0, 0)))


# --- d. One AHW across two MHW ------------------------------------------------

def case_d_ahw_across_two_mhw() -> CompoundCase:
    """A 3-10 over M1 1-5 and M2 8-12: phases [3,5], [8,10]; A 6/8 (denominator once).

    Days 6-7 have no MHW. Two MHW separated by two days are one event under the default
    Hobday ``max_gap_days=2``, so the marine mask uses the declared variant
    ``max_gap_days=0``; the expected values are those of the case as stated.
    """
    ahw = _ahw(12, ((3, 10),), run_id="d-ahw")
    mhw = _mhw(12, ((1, 5), (8, 12)), max_gap_days=0, run_id="d-mhw")
    return CompoundCase("d-across-two-mhw", ahw, mhw, Expected(
        window=(1, 12), phases=((3, 5), (8, 10)), counts=counts(6, 2, 4, 0),
        fractions_a=((6, 8),), fractions_m=((3, 5), (3, 5)),
        classes_a=("partial",), classes_m=("partial", "partial"),
        container_a=(None,), container_m=(None, None),
        phase_parents=((3, 5, 1, 1, -2), (8, 10, 1, 2, 5)), n_missing_days=(0, 0)))


# --- e. Inclusive borders -----------------------------------

def case_e1_shared_border_day() -> CompoundCase:
    """A 3-5 and M 5-9 share day 5: phase [5,5]; A 1/3 and M 1/5 partial; lag 5 - 3 = +2."""
    return _series("e1-border", 10, ((3, 5),), ((5, 9),), (1, 10), Expected(
        window=(1, 10), phases=((5, 5),), counts=counts(1, 2, 4, 3),
        fractions_a=((1, 3),), fractions_m=((1, 5),),
        classes_a=("partial",), classes_m=("partial",),
        container_a=(None,), container_m=(None,),
        phase_parents=((5, 5, 1, 1, 2),), n_missing_days=(0,)))


def case_e2_adjacent_no_overlap() -> CompoundCase:
    """A 3-5 and M 6-10 are adjacent, share no day: no phase."""
    return _series("e2-adjacent", 10, ((3, 5),), ((6, 10),), (1, 10), Expected(
        window=(1, 10), phases=(), counts=counts(0, 3, 5, 2),
        fractions_a=((0, 3),), fractions_m=((0, 5),),
        classes_a=("stand_alone",), classes_m=("stand_alone",),
        container_a=(None,), container_m=(None,),
        phase_parents=(), n_missing_days=()))


# --- f. Conservative unknown ---------------------------------------------------------

def case_f_conservative_unknown() -> CompoundCase:
    """Day 9: A absent with certainty, M without data -> unknown, not neither.

    Day 11 is the mirror (M absent, A without data). A 3-5 inside M 2-6: phase [3,5]. Under
    Kleene logic both days would be known absences ("neither" = 7); the accepted rule is
    conservative, so neither = 5 and unknown = 2. Missing days lie outside every event.
    """
    ahw = _ahw(12, ((3, 5),), invalid=(11,), run_id="f-ahw")
    mhw = _mhw(12, ((2, 6),), invalid=(9,), run_id="f-mhw")
    return CompoundCase("f-unknown", ahw, mhw, Expected(
        window=(1, 12), phases=((3, 5),), counts=counts(3, 0, 2, 5, 2),
        fractions_a=((3, 3),), fractions_m=((3, 5),),
        classes_a=("contained",), classes_m=("partial",),
        container_a=(1,), container_m=(None,),
        phase_parents=((3, 5, 1, 1, -1),), n_missing_days=(0,)))


# --- g. Missing day inside a marine event counts as present ------------------------------

def case_g_missing_day_inside_event() -> CompoundCase:
    """M member 1-12, day 6 without data but inside the event (joined gap); A 5-7.

    M exceeds on days 1-5 and 7-12. Both runs qualify and are joined. Day 6 is invalid due
    to missing data but bridged under Hobday ``missing_policy="as_non_exceedance"``. It counts
    as present: phase [5,7] with n_missing_days = 1. Window days 1-12, so only_m = 9.
    """
    ahw = _ahw(12, ((5, 7),), run_id="g-ahw")
    mhw = _mhw(12, ((1, 5), (7, 12)), mem_runs=((1, 12),), invalid=(6,),
               missing_policy="as_non_exceedance", run_id="g-mhw")
    return CompoundCase("g-missing-in-event", ahw, mhw, Expected(
        window=(1, 12), phases=((5, 7),), counts=counts(3, 0, 9, 0),
        fractions_a=((3, 3),), fractions_m=((3, 12),),
        classes_a=("contained",), classes_m=("partial",),
        container_a=(1,), container_m=(None,),
        phase_parents=((5, 7, 1, 1, -4),), n_missing_days=(1,)))


# --- h. Day counts -------------------------------------------------------------------

def case_h_counts() -> CompoundCase:
    """20 days, M 1-10, M without data on day 12, A 4-6 and 14-16."""
    ahw = _ahw(20, ((4, 6), (14, 16)), run_id="h-ahw")
    mhw = _mhw(20, ((1, 10),), invalid=(12,), run_id="h-mhw")
    return CompoundCase("h-counts", ahw, mhw, Expected(
        window=(1, 20), phases=((4, 6),), counts=counts(3, 3, 7, 6, 1),
        fractions_a=((3, 3), (0, 3)), fractions_m=((3, 10),),
        classes_a=("contained", "stand_alone"), classes_m=("partial",),
        container_a=(1, None), container_m=(None,),
        phase_parents=((4, 6, 1, 1, -3),), n_missing_days=(0,)))


# --- i. Classes and position relative to the anomaly peak -----------------------------

def case_i_classes_and_peak() -> CompoundCase:
    """M 1-8; A1 2-4, A2 7-9. M peaks (max ANOMALY) on day 5.

    Day 5: SST 15, reference 10, anomaly 5. Day 8: SST 17 (the maximum SST) but reference 14
    and threshold 16, anomaly 3. Other days: SST 13, reference 10, anomaly 3. So the
    anomaly peak is day 5 while the temperature peak is day 8: phase [7,8] is
    ``after_anomaly_peak`` and would be ``spans_*`` if the SST peak were used by mistake.
    A1 is contained, phase [2,4] before the peak; A2 partial (2 of 3), phase [7,8] after the
    peak; M partial (5 of 8).
    """
    n = 11
    temp = np.full(n, 10.0)
    temp[1:9] = 13.0
    temp[5], temp[8] = 15.0, 17.0
    threshold = np.full(n, 12.0)
    threshold[8] = 16.0
    reference = np.full(n, 10.0)
    reference[8] = 14.0
    exc = flags(n, *days(1, 8))
    extra = {"threshold": ("time", threshold, _TEMP_ATTRS),
             "reference": ("time", reference, _TEMP_ATTRS)}
    mask = point_mask(temp, exc, exc.copy(), flags(n), definition=hobday(), start=START,
                      base=baseline(), run_id="i-mhw", extra=extra)
    mhw = Fixture(mask, catalog(mask, [_row(1, 8)]))
    ahw = _ahw(9, ((2, 4), (7, 9)), run_id="i-ahw")
    return CompoundCase("i-classes-peak", ahw, mhw, Expected(
        window=(1, 9), phases=((2, 4), (7, 8)), counts=counts(5, 1, 3, 0),
        fractions_a=((3, 3), (2, 3)), fractions_m=((5, 8),),
        classes_a=("contained", "partial"), classes_m=("partial",),
        container_a=(1, None), container_m=(None,),
        phase_parents=((2, 4, 1, 1, -1), (7, 8, 2, 1, -6)), n_missing_days=(0, 0),
        peak_position=("before_anomaly_peak", "after_anomaly_peak")))


# --- j. covered with the exceedance layer -----------------------------------------

def _case_j(basis: str, expected: Expected) -> CompoundCase:
    """A exceeds 1-5 and 7-12 (day 6 is a joined gap); M1 1-5 and M2 7-12.

    A profile: ``perkins2013`` TX90 with ``max_gap_days=1`` (Perkins itself has 0 and
    cannot hold a joined gap; the profile name is kept and only the gap rule is the declared
    variant). M profile: hobday with ``max_gap_days=0`` (declared variant), because the
    default ``max_gap_days=2`` would join M1 and M2 across day 6.
    """
    ahw = _ahw(12, ((1, 5), (7, 12)), mem_runs=((1, 12),), max_gap_days=1, run_id="j-ahw")
    mhw = _mhw(12, ((1, 5), (7, 12)), max_gap_days=0, run_id="j-mhw")
    return CompoundCase(f"j-{basis}", ahw, mhw, expected, membership_basis=basis)


def case_j_exceedance() -> CompoundCase:
    """Exceedance layer: all A active days (1-5, 7-12) are concurrent: A covered, no container."""
    return _case_j("exceedance", Expected(
        window=(1, 12), phases=((1, 5), (7, 12)), counts=counts(11, 0, 0, 1),
        fractions_a=((11, 11),), fractions_m=((5, 5), (6, 6)),
        classes_a=("covered",), classes_m=("contained", "contained"),
        container_a=(None,), container_m=(1, 1),
        phase_parents=((1, 5, 1, 1, 0), (7, 12, 1, 2, 6)), n_missing_days=(0, 0)))


def case_j_event_membership() -> CompoundCase:
    """Membership layer: A is 1-12 and day 6 has no MHW: A partial (11 of 12)."""
    return _case_j("event_membership", Expected(
        window=(1, 12), phases=((1, 5), (7, 12)), counts=counts(11, 1, 0, 0),
        fractions_a=((11, 12),), fractions_m=((5, 5), (6, 6)),
        classes_a=("partial",), classes_m=("contained", "contained"),
        container_a=(None,), container_m=(1, 1),
        phase_parents=((1, 5, 1, 1, 0), (7, 12, 1, 2, 6)), n_missing_days=(0, 0)))


# --- m. contained is interval containment, not full daily concurrency ---------

def case_m_contained_without_full_concurrency() -> CompoundCase:
    """A 5-7; M exceeds 1-5 and 7-12 with day 6 a valid joined gap (member 1-12); exceedance layer.

    Days concurrent on the exceedance layer: 5 and 7 (day 6: A exceeds, M does not) -> phases
    [5,5] and [7,7]; A fraction 2/3. A's interval 5-7 lies inside the single M parent 1-12, so A
    is ``contained`` by interval containment even though only two of its active days are
    concurrent. M: active days 1-5 and 7-12 (11), concurrent 2 -> partial.
    """
    ahw = _ahw(12, ((5, 7),), run_id="m-ahw")
    mhw = _mhw(12, ((1, 5), (7, 12)), mem_runs=((1, 12),), run_id="m-mhw")
    return CompoundCase("m-contained-not-fully-concurrent", ahw, mhw, Expected(
        window=(1, 12), phases=((5, 5), (7, 7)), counts=counts(2, 1, 9, 0),
        fractions_a=((2, 3),), fractions_m=((2, 11),),
        classes_a=("contained",), classes_m=("partial",),
        container_a=(1,), container_m=(None,),
        phase_parents=((5, 5, 1, 1, -4), (7, 7, 1, 1, -4)), n_missing_days=(0, 0)),
        membership_basis="exceedance")


# --- k. Same intersection, different series: series and counts only ---------------

@dataclass(frozen=True)
class SeriesCase:
    name: str
    a: str  # daily presence of A, '1'/'0'
    m: str
    counts: dict
    states: tuple[str, ...]  # per-day joint state, written by hand


def series_cases() -> tuple[SeriesCase, ...]:
    """Four-day series; the intersection is empty in all of them (no concurrent day).

    k1 and k2 give the same day counts but different daily states; k3 has other marginals
    (the counts differ). Concurrence alone cannot tell them apart.
    """
    return (
        SeriesCase("k1", "1100", "0011", counts(0, 2, 2, 0),
                   ("only_a", "only_a", "only_m", "only_m")),
        SeriesCase("k2", "1010", "0101", counts(0, 2, 2, 0),
                   ("only_a", "only_m", "only_a", "only_m")),
        SeriesCase("k3", "1110", "0001", counts(0, 3, 1, 0),
                   ("only_a", "only_a", "only_a", "only_m")),
    )


# --- l. Coastal pairs: nearest sea cell, fixed tie-break ------------------------------

@dataclass(frozen=True)
class CoastalCase:
    name: str
    land: tuple[tuple[float, float], ...]    # (lat, lon) of land cell centres
    sea: tuple[tuple[float, float], ...]     # (lat, lon) of sea cell centres
    max_distance_km: float
    pairs: tuple[tuple[tuple[float, float], tuple[float, float]], ...]   # (land, sea), fixed rule
    sensitivity_pairs: tuple[tuple[tuple[float, float], tuple[float, float]], ...]  # all ties
    distance_km: float | None = None   # distance of the chosen pair (haversine, R = 6371 km)


def coastal_cases() -> tuple[CoastalCase, ...]:
    """Tie, no tie and too-far cases (distances: great circle, R = 6371 km, ~111.19 km/deg).

    Tie: land (0, 0) and sea at (+-0.125, +-0.125): the four are at 0.125 * sqrt(2) = 0.1768
    deg ~ 19.66 km; rule: smaller distance, then smaller latitude, then smaller longitude ->
    (-0.125, -0.125); the sensitivity variant keeps the four.
    """
    four = ((-0.125, -0.125), (-0.125, 0.125), (0.125, -0.125), (0.125, 0.125))
    return (
        CoastalCase("l1-tie", ((0.0, 0.0),), four, 50.0,
                    pairs=(((0.0, 0.0), (-0.125, -0.125)),),
                    sensitivity_pairs=tuple(((0.0, 0.0), s) for s in four), distance_km=19.66),
        # no tie: L1 -> S1 (13.90 km; S2 is at 27.80 km); L2 -> S1 (13.90 km). One sea cell
        # serves two land cells.
        CoastalCase("l2-no-tie", ((0.0, 0.0), (0.0, 0.25)), ((0.0, 0.125), (0.0, -0.25)), 50.0,
                    pairs=(((0.0, 0.0), (0.0, 0.125)), ((0.0, 0.25), (0.0, 0.125))),
                    sensitivity_pairs=(((0.0, 0.0), (0.0, 0.125)),
                                       ((0.0, 0.25), (0.0, 0.125))),
                    distance_km=13.90),
        # farther than max_distance_km: 1 deg ~ 111.19 km > 50 km -> no pair.
        CoastalCase("l3-too-far", ((0.0, 0.0),), ((0.0, 1.0),), 50.0, pairs=(),
                    sensitivity_pairs=()),
        # nearly equal but NOT a tie: (0, 0.1) is ~1.1e-7 km closer than (0, -0.100000001), far
        # above the numerical tie tolerance, so the nearer cell wins even though the other has
        # the smaller longitude.
        CoastalCase("l4-near-not-tie", ((0.0, 0.0),), ((0.0, -0.100000001), (0.0, 0.1)), 50.0,
                    pairs=(((0.0, 0.0), (0.0, 0.1)),),
                    sensitivity_pairs=(((0.0, 0.0), (0.0, 0.1)),), distance_km=11.12),
    )


# --- n. undetermined parents: a censored parent and a parent with an unknown day -----------

def case_n_undetermined() -> CompoundCase:
    """M1 starts on the first mask day (left censored); M2 has a day without A data inside it.

    Mask days 0-15 and the evaluation window is the whole axis (0, 15): this is the only case
    whose window starts on the mask start, so that M1 [0,5] really touches it. A 3-5 inside M1;
    M2 [9,13] (three days after M1, so the default ``max_gap_days=2`` does not join them);
    A has no data on day 11, outside any event. Joint states: days 0-2 only_m, 3-5 both,
    6-8 neither, 9-10 and 12-13 only_m, day 11 unknown (M present, A without data), 14-15
    neither. M1 and M2 are ``undetermined``: the first is censored (its start is unknown), the
    second has an unknown day in its interval, although it shows no concurrent day (it must not
    be called ``stand_alone``). A is ``contained`` in M1 (its whole interval lies inside the
    interval of M1, whose observed part contains it).
    """
    ahw = _ahw(14, ((3, 5),), invalid=(11,), run_id="n-ahw")
    rows = [((), 0, 5, 6, 6, 0, True, False, 1, True, False),    # window_start censoring
            ((), 9, 13, 5, 5, 0, False, False, 0, True, False)]
    mhw = _mhw(14, ((0, 5), (9, 13)), run_id="n-mhw", rows=rows)
    return CompoundCase("n-undetermined", ahw, mhw, Expected(
        window=(0, 15), phases=((3, 5),), counts=counts(3, 0, 7, 5, 1),
        fractions_a=((3, 3),), fractions_m=((3, 6), (0, 5)),
        classes_a=("contained",), classes_m=("undetermined", "undetermined"),
        container_a=(1,), container_m=(None, None),
        phase_parents=((3, 5, 1, 1, -3),), n_missing_days=(0,)))


def over_ocean(case: CompoundCase) -> CompoundCase:
    """The same case with the AHW grid over the ocean (``air_over_ocean``), as ``same_support``
    needs; only the declared domain changes, the data and the expected values do not."""
    mask = case.ahw.mask
    grid_over_ocean = replace(mask.grid, domain="air_over_ocean")
    moved = xhw.XMask.from_dataset(mask.dataset, grid=grid_over_ocean, definition=mask.definition,
                                   baseline=mask.baseline, provenance=mask.provenance)
    return replace(case, ahw=Fixture(moved, case.ahw.catalog))


ALL_CASES = {
    "a": case_a_base, "b": case_b_precedence, "c": case_c_two_ahw_one_mhw,
    "d": case_d_ahw_across_two_mhw, "e1": case_e1_shared_border_day,
    "e2": case_e2_adjacent_no_overlap, "f": case_f_conservative_unknown,
    "g": case_g_missing_day_inside_event, "h": case_h_counts, "i": case_i_classes_and_peak,
    "j_exceedance": case_j_exceedance, "j_event_membership": case_j_event_membership,
    "m": case_m_contained_without_full_concurrency, "n": case_n_undetermined,
}
