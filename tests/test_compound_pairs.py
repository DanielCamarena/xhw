# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Check nearest-sea pairs and compound phases with the ``coastal_pairs`` rule.

Expected values are hand-written literals. Day ``k`` is mask index ``k``. The time axis
starts on 1999-12-31 and index 0 is a
padding day, so no event touches the window start unless a test says so. Land cells are the AHW
mask and sea cells the MHW mask, both 1 x n grids with 2-D latitude and longitude.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import xarray as xr
from _compound_fixtures import coastal_cases
from _fixtures import (
    Fixture,
    ahw_baseline,
    baseline,
    catalog,
    grid,
    hobday,
    mask_dataset,
    perkins2013,
    provenance,
)

import xhw
from xhw._compound import CLASS_MEANINGS, CompoundPhase, build_compound_phases
from xhw._compound_pairs import PairsTable, build_nearest_sea_pairs, table_checksum

pytestmark = pytest.mark.filterwarnings("ignore::xhw.XHWDataQualityWarning")

START = "1999-12-31"
ORIGIN = np.datetime64(START, "ns")
ONE_DAY = np.timedelta64(1, "D")
LAST = 12


def label(k: int, hour: int = 0) -> np.datetime64:
    return ORIGIN + k * ONE_DAY + np.timedelta64(hour, "h")


def day(value) -> int:
    return int((np.datetime64(value, "ns").astype("datetime64[D]")
                - np.datetime64(START, "D")) // ONE_DAY)


WINDOW = (label(1), label(LAST))


def side(cells, events, *, ahw, run_id, last_day=LAST, hour=0, invalid=(), in_domain=None,
         fraction=None, area=None, definition=None, domain=None, lat_shift=0.0) -> Fixture:
    """One side on a 1 x n grid. ``events``: cell index -> list of (first, last) day runs (one
    event each, exceedance = membership). ``invalid``: (cell, day) without data."""
    n_days, n = last_day + 2, len(cells)
    exc = np.zeros((n_days, 1, n), bool)
    for c, runs in events.items():
        for s, e in runs:
            exc[s:e + 1, 0, c] = True
    temp = np.where(exc, 31.0 if ahw else 13.0, 26.0 if ahw else 10.0)
    reason = np.zeros(exc.shape, np.uint8)
    for c, d in invalid:
        temp[d, 0, c], reason[d, 0, c] = np.nan, 2
    dom = np.ones((1, n), bool) if in_domain is None else np.array([in_domain], bool)
    reason[:, 0, ~dom[0]] = 1
    definition = definition or (perkins2013("max") if ahw else hobday())
    first = np.datetime64(START, "D")
    times = (np.arange(first, first + np.timedelta64(n_days, "D")).astype("datetime64[ns]")
             + np.timedelta64(hour, "h"))
    statics = {"domain_mask": (("y", "x"), dom)}
    if fraction is not None:
        statics["domain_fraction"] = (("y", "x"), np.array([fraction], float))
    if area is not None:
        statics["cell_area"] = (("y", "x"), np.array([area], float), {"units": "m2"})
    coords = {"lat": (("y", "x"), np.array([[c[0] + lat_shift for c in cells]])),
              "lon": (("y", "x"), np.array([[c[1] for c in cells]]))}
    ds = mask_dataset(times, ("time", "y", "x"), temp, 30.0 if ahw else 12.0,
                      25.0 if ahw else 10.0, exc, exc.copy(), np.zeros_like(exc), reason,
                      definition.variable, coords, statics)
    spec = grid(support="surface", topology="structured", spatial_dims=("y", "x"),
                coords=xhw.CoordRoles(lat="lat", lon="lon"),
                cell_measure=(xhw.CellMeasure(kind="area", var="cell_area", units="m2")
                              if area is not None else xhw.CellMeasure(kind="unit")),
                domain=domain or ("air_over_land" if ahw else "ocean"),
                domain_fraction="domain_fraction" if fraction is not None else None)
    mask = xhw.XMask.from_dataset(ds, grid=spec, definition=definition,
                                  baseline=ahw_baseline() if ahw else baseline(),
                                  provenance=provenance(run_id))
    rows = []
    for c in sorted(events):
        for s, e in events[c]:
            left, right = s == 0, e == n_days - 1
            rows.append(((0, c), s, e, e - s + 1, e - s + 1, 0, left, right,
                         int(left) + 2 * int(right), True, False))
    return Fixture(mask, catalog(mask, rows))


def coupling(table, *, max_km=50.0, checksum=None, lag=(-10, 10)):
    return xhw.CouplingSpec(
        strategy="mask_first", phenomena=("ahw", "mhw"), spatial_rule="coastal_pairs",
        spatial_params=(("pairs_table", checksum or table.checksum), ("max_distance_km", max_km)),
        lag_window_days=lag, membership_basis="event_membership", min_phase_days=1,
        matching="many_to_many")


def table_for(ahw, mhw, **kw) -> PairsTable:
    kw.setdefault("max_distance_km", 50.0)
    return build_nearest_sea_pairs(ahw.mask, mhw.mask, **kw)


def run(ahw, mhw, *, table=None, window=WINDOW, cpl=None, **kw) -> CompoundPhase:
    table = table or table_for(ahw, mhw)
    return build_compound_phases(
        (ahw.mask, ahw.catalog), (mhw.mask, mhw.catalog), cpl or coupling(table),
        window=window, pairs=table, **kw)


def col(table, name):
    return table.dataset[name].values


def pairs_of(table):
    return tuple(((float(a), float(b)), (float(c), float(d))) for a, b, c, d in zip(
        col(table, "pair_land_lat"), col(table, "pair_land_lon"), col(table, "pair_sea_lat"),
        col(table, "pair_sea_lon")))


# --- the constructor: nearest sea cell, ties, cap --------------------------------------------


@pytest.mark.parametrize("case", coastal_cases(), ids=lambda c: c.name)
def test_the_constructor_reproduces_the_hand_written_coastal_cases(case):
    ahw = side(case.land, {}, ahw=True, run_id="l-ahw")
    mhw = side(case.sea, {}, ahw=False, run_id="l-mhw")
    table = table_for(ahw, mhw, max_distance_km=case.max_distance_km)
    table.check_invariants()
    assert pairs_of(table) == case.pairs
    assert pairs_of(table_for(ahw, mhw, max_distance_km=case.max_distance_km, ties="all")
                    ) == case.sensitivity_pairs
    if case.distance_km is not None:
        assert col(table, "pair_distance_km")[0] == pytest.approx(case.distance_km, abs=0.02)


SOUTH_W, SOUTH_E, NORTH_W, NORTH_E = (
    (-10.125, -77.125), (-10.125, -76.875), (-9.875, -77.125), (-9.875, -76.875))


def tie_masks():
    land = side(((-10.0, -77.0),), {}, ahw=True, run_id="t-ahw")
    sea = side((SOUTH_W, SOUTH_E, NORTH_W, NORTH_E), {}, ahw=False, run_id="t-mhw")
    return land, sea


def test_at_10_south_two_cells_tie_and_the_smaller_longitude_wins():
    # distances at 10S: the two southern cells 19.506073 km, the two
    # northern ones 19.509768 km; with the default 1e-9 km only the southern pair ties
    table = table_for(*tie_masks())
    assert [s for _, s in pairs_of(table)] == [SOUTH_W]
    assert col(table, "pair_n_ties").tolist() == [2]
    assert col(table, "pair_distance_km")[0] == pytest.approx(19.506073, abs=1e-5)


def test_with_a_declared_tolerance_and_ties_all_the_four_neighbours_come_out():
    land, sea = tie_masks()
    default_all = table_for(land, sea, ties="all")
    assert [s for _, s in pairs_of(default_all)] == [SOUTH_W, SOUTH_E]
    four = table_for(land, sea, ties="all", tie_tolerance_km=0.05)
    assert [s for _, s in pairs_of(four)] == [SOUTH_W, SOUTH_E, NORTH_W, NORTH_E]
    assert col(four, "pair_n_ties").tolist() == [4, 4, 4, 4]
    assert col(four, "pair_distance_km") == pytest.approx(
        [19.506073, 19.506073, 19.509768, 19.509768], abs=1e-5)
    assert four.dataset.attrs["pairs_tie_tolerance_km"] == 0.05
    first = table_for(land, sea, tie_tolerance_km=0.05)           # ties="first" keeps one
    assert [s for _, s in pairs_of(first)] == [SOUTH_W] and col(first, "pair_n_ties")[0] == 4
    four.check_invariants()


def test_a_pair_exactly_at_the_cap_is_kept_and_the_checksum_is_deterministic():
    land = side(((0.0, 0.0),), {}, ahw=True, run_id="c-ahw")
    sea = side(((0.0, 0.1),), {}, ahw=False, run_id="c-mhw")
    distance = float(col(table_for(land, sea), "pair_distance_km")[0])
    assert table_for(land, sea, max_distance_km=distance).n_pairs == 1       # <=, unrounded
    assert table_for(land, sea, max_distance_km=distance * (1 - 1e-12)).n_pairs == 0
    assert table_for(land, sea).checksum == table_for(land, sea).checksum


# --- bands -----------------------------------------------------------------------------------

BAND_LAND = ((0.0, 0.1), (0.0, 0.3), (0.0, 0.5), (0.0, 0.9))        # ~11.1, 33.4, 55.6, 100.1 km


def band_masks():
    return (side(BAND_LAND, {}, ahw=True, run_id="b-ahw"),
            side(((0.0, 0.0),), {}, ahw=False, run_id="b-mhw"))


def test_three_bands_give_three_different_tables_and_the_far_cell_has_no_pair():
    ahw, mhw = band_masks()
    everything = table_for(ahw, mhw, max_distance_km=60.0)
    assert col(everything, "pair_land_lon").tolist() == [0.1, 0.3, 0.5]    # 0.9 deg: no pair
    tables = [table_for(ahw, mhw, max_distance_km=60.0, band_km=b)
              for b in ((0.0, 20.0), (20.0, 40.0), (40.0, 60.0))]
    assert [col(t, "pair_land_lon").tolist() for t in tables] == [[0.1], [0.3], [0.5]]
    assert len({t.checksum for t in (*tables, everything)}) == 4
    assert col(tables[1], "pair_band_lo_km").tolist() == [20.0]
    assert col(tables[1], "pair_band_hi_km").tolist() == [40.0]
    assert np.isnan(col(everything, "pair_band_lo_km")).all()
    for t in tables:
        t.check_invariants()


def test_the_band_is_open_below_and_closed_above():
    ahw, mhw = band_masks()
    d = float(col(table_for(ahw, mhw, max_distance_km=60.0), "pair_distance_km")[1])
    upper_closed = table_for(ahw, mhw, max_distance_km=60.0, band_km=(0.0, d))
    assert col(upper_closed, "pair_land_lon").tolist() == [0.1, 0.3]
    lower_open = table_for(ahw, mhw, max_distance_km=60.0, band_km=(d, 60.0))
    assert col(lower_open, "pair_land_lon").tolist() == [0.5]


@pytest.mark.parametrize("band", [(30.0, 20.0), (-1.0, 20.0), (0.0, 70.0)])
def test_an_invalid_band_is_refused(band):
    with pytest.raises(xhw.ValidationError, match="band_km"):
        table_for(*band_masks(), max_distance_km=60.0, band_km=band)


# --- land fraction ---------------------------------------------------------------------------

LAND3, SEA3 = ((0.0, 0.0), (0.0, 0.25)), ((0.0, 0.125),)     # both land cells 13.90 km from the sea


def test_the_land_fraction_is_stored_when_the_grid_has_it_and_marked_otherwise():
    sea = side(SEA3, {}, ahw=False, run_id="f-mhw")
    with_fraction = side(LAND3, {}, ahw=True, run_id="f-ahw", fraction=[0.9, 0.4])
    table = table_for(with_fraction, sea)
    assert col(table, "pair_land_fraction").tolist() == [0.9, 0.4]
    assert table.dataset.attrs["pairs_land_fraction_status"] == "from_domain_fraction"
    kept = table_for(with_fraction, sea, min_land_fraction=0.5)
    assert col(kept, "pair_land_fraction").tolist() == [0.9] and kept.n_pairs == 1
    without = side(LAND3, {}, ahw=True, run_id="f-ahw2")
    unchecked = table_for(without, sea)
    assert np.isnan(col(unchecked, "pair_land_fraction")).all()
    assert unchecked.dataset.attrs["pairs_land_fraction_status"] == "not_checked"
    with pytest.raises(xhw.ValidationError, match="domain_fraction"):
        table_for(without, sea, min_land_fraction=0.5)


# --- the shared sea cell: union, never a sum of pairs --------------


def case3(**kw):
    ahw = side(LAND3, {0: [(3, 5)], 1: [(4, 7)]}, ahw=True, run_id="p3-ahw", area=[100.0, 200.0],
               hour=kw.pop("hour_a", 0), **kw.pop("ahw_kw", {}))
    mhw = side(SEA3, {0: [(1, 10)]}, ahw=False, run_id="p3-mhw", area=[300.0],
               hour=kw.pop("hour_m", 0), **kw.pop("mhw_kw", {}))
    return ahw, mhw


def parent_rows(result):
    ds, names = result.dataset, CLASS_MEANINGS.split()
    return {(int(s), int(p)): (int(c), int(a), names[int(k)], int(z), int(sh))
            for s, p, c, a, k, z, sh in zip(
                ds["parent_side"].values, ds["parent_index_pair"].values,
                ds["parent_concurrent_days"].values, ds["parent_active_days"].values,
                ds["parent_class"].values, ds["parent_container_event_id"].values,
                ds["parent_shared_by"].values)}


def phases_of(result):
    ds = result.dataset
    return sorted((int(p), day(s), day(e)) for p, s, e in zip(
        ds["phase_index_pair"].values, ds["phase_start"].values, ds["phase_end"].values))


def tally(result, state):
    return result.dataset[f"n_days_{state}"].values.tolist()


def test_a_sea_cell_that_serves_two_land_cells():
    result = run(*case3())
    result.check_invariants()
    ds = result.dataset
    assert result.pairs.n_pairs == 2
    assert col(result.pairs, "pair_land_index_x").tolist() == [0, 1]
    assert col(result.pairs, "pair_sea_index_x").tolist() == [0, 0]
    # window days 1..12: pair 0 both 3-5; pair 1 both 4-7; the sea event covers days 1-10
    assert tally(result, "both") == [3, 4]
    assert tally(result, "only_a") == [0, 0]
    assert tally(result, "only_m") == [7, 6]
    assert tally(result, "neither") == [2, 2]
    assert tally(result, "unknown") == [0, 0]
    assert phases_of(result) == [(0, 3, 5), (1, 4, 7)]
    # lag_start = start_M - start_A = 1 - 3 and 1 - 4; no shift: aligned = lag_start
    assert ds["relation_lag_start_days"].values.tolist() == [-2, -3]
    assert ds["relation_lag_start_aligned_days"].values.tolist() == [-2, -3]
    # (concurrent, active, class, container event, shared_by) per (side, pair)
    assert parent_rows(result) == {
        (0, 0): (3, 3, "contained", 1, 1), (0, 1): (4, 4, "contained", 1, 1),
        (1, 0): (3, 10, "partial", 0, 2), (1, 1): (4, 10, "partial", 0, 2)}
    # one row per SOURCE event: (n_pairs, active days, concurrent days by union of its pairs)
    sources = {(int(s), int(e)): (int(n), int(a), int(c)) for s, e, n, a, c in zip(
        ds["source_side"].values, ds["source_event_id"].values, ds["source_n_pairs"].values,
        ds["source_active_days"].values, ds["source_concurrent_days"].values)}
    assert sources == {(0, 1): (1, 3, 3), (0, 2): (1, 4, 4), (1, 1): (2, 10, 5)}   # 5/10, not 7/10
    # totals by union: 5 distinct sea days (3-7), 7 land (cell, day) since the land cells differ
    assert int(ds["total_cell_days_both_m"]) == 5 and int(ds["total_cell_days_both_a"]) == 7
    assert float(ds["total_area_days_both_a"]) == 100.0 * 3 + 200.0 * 4
    assert float(ds["total_area_days_both_m"]) == 300.0 * 5                  # not 300 * 7
    assert "shared_area" not in ds


# --- calendar dates and daily definitions -----------------------------


def comparable(result):
    ds = result.dataset
    return {name: ds[name].values for name in ds.data_vars
            if name.startswith(("state_", "n_days_", "phase_", "parent_", "relation_", "source_",
                                "total_")) and ds[name].dtype.kind != "M"}


def test_stamps_at_00_and_at_12_pair_by_date_and_give_the_same_result():
    same = run(*case3())
    shifted = run(*case3(hour_m=12))
    for name, values in comparable(same).items():
        np.testing.assert_array_equal(comparable(shifted)[name], values, name)
    ds = shifted.dataset
    assert ds["time_stamp_m"].values.tolist() == [label(k, 12).astype("datetime64[ns]").tolist()
                                                  for k in range(1, LAST + 1)]
    assert ds["time_stamp_a"].values.tolist() == [label(k).astype("datetime64[ns]").tolist()
                                                  for k in range(1, LAST + 1)]
    assert ds.attrs["time_matching"] == "date" and ds.attrs["day_shift_days"] == 0
    # the saved marine dates keep the marine stamp (12:00)
    assert day(ds["relation_start_m"].values[0]) == 1
    assert ds["relation_start_m"].values[0] == label(1, 12)
    shifted.check_invariants()


def test_exact_matching_refuses_different_stamps_and_accepts_identical_ones():
    with pytest.raises(xhw.ValidationError, match="identical"):
        run(*case3(hour_m=12), time_matching="exact")
    exact = run(*case3(), time_matching="exact")
    default = run(*case3())
    np.testing.assert_array_equal(exact.dataset["state_joint"].values,
                                  default.dataset["state_joint"].values)
    assert exact.dataset.attrs["time_matching"] == "exact"


def test_an_extra_day_in_one_side_is_refused_not_filled():
    with pytest.raises(xhw.ValidationError, match="same dates"):
        run(*case3(mhw_kw={"last_day": LAST + 1}))


def test_different_day_definitions_warn_by_default_and_are_saved():
    ahw, mhw = case3()          # AHW offset:-05:00 against the native MHW day
    with pytest.warns(xhw.XHWDataQualityWarning, match="day_definition differs"):
        result = run(ahw, mhw)
    attrs = result.dataset.attrs
    assert (attrs["day_definition_a"], attrs["day_definition_m"]) == ("offset:-05:00", "native")
    assert attrs["on_day_definition_mismatch"] == "warn"


def test_different_day_definitions_are_an_error_if_asked():
    with pytest.raises(xhw.ValidationError, match="day_definition"):
        run(*case3(), on_day_definition_mismatch="error")
    utc_a, utc_m = case3(ahw_kw={"definition": perkins2013("max", day_definition="UTC")},
                         mhw_kw={"definition": hobday(day_definition="UTC", max_gap_days=0)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run(utc_a, utc_m, on_day_definition_mismatch="error").check_invariants()


# --- the declared day shift ---------------------------------------------------

SHIFT_LAND, SHIFT_SEA = ((0.0, 0.0),), ((0.0, 0.1),)


def shifted(a_runs, m_runs, **kw):
    ahw = side(SHIFT_LAND, {0: a_runs}, ahw=True, run_id="s-ahw", last_day=14)
    mhw = side(SHIFT_SEA, {0: m_runs}, ahw=False, run_id="s-mhw", last_day=14)
    return run(ahw, mhw, window=None, **kw)


def lags(result):
    ds = result.dataset
    return (int(ds["relation_lag_start_days"].values[0]),
            int(ds["relation_lag_start_aligned_days"].values[0]))


def test_shift_plus_one_trims_the_last_day_censors_the_phase_and_keeps_the_original_lag():
    # A 10-14, M 11-15 (mask days 0-15): the air day d is compared with the sea day d+1
    plain = shifted([(10, 14)], [(11, 15)])
    assert phases_of(plain) == [(0, 11, 14)]                    # both on 11-14 without a shift
    assert plain.dataset["phase_right_censored"].values.tolist() == [False]
    assert lags(plain) == (1, 1) and day(plain.window_end) == 15
    result = shifted([(10, 14)], [(11, 15)], day_shift=1)
    result.check_invariants()
    ds = result.dataset
    assert phases_of(result) == [(0, 10, 14)]                   # sea 11-15 moved onto 10-14
    assert ds["phase_right_censored"].values.tolist() == [True]  # touches the last evaluable day
    assert ds["phase_left_censored"].values.tolist() == [False]
    assert lags(result) == (1, 0)                               # lag_start +1, aligned 0
    assert (day(result.window_start), day(result.window_end)) == (0, 14)    # day 15 has no partner
    assert ds.sizes["time"] == 15 and ds.attrs["day_shift_days"] == 1
    assert ds["time_stamp_m"].values[0] == label(1)
    # events keep their original dates
    assert day(ds["relation_start_m"].values[0]) == 11
    m_rows = ds["parent_side"].values == 1
    assert (day(ds["parent_start"].values[m_rows][0]), day(ds["parent_end"].values[m_rows][0])
            ) == (11, 15)


def test_shift_minus_one_trims_the_first_day_and_censors_the_phase_on_the_left():
    # A 1-5, M 0-4 (M touches the mask start, so it is left censored): air d against sea d-1
    plain = shifted([(1, 5)], [(0, 4)])
    assert phases_of(plain) == [(0, 1, 4)]
    assert plain.dataset["phase_left_censored"].values.tolist() == [False]
    assert lags(plain) == (-1, -1)
    result = shifted([(1, 5)], [(0, 4)], day_shift=-1)
    result.check_invariants()
    assert phases_of(result) == [(0, 1, 5)]
    assert result.dataset["phase_left_censored"].values.tolist() == [True]
    assert lags(result) == (-1, 0)
    assert (day(result.window_start), day(result.window_end)) == (1, 15)
    assert result.dataset["time_stamp_m"].values[0] == label(0)


def test_the_shift_must_be_minus_one_zero_or_plus_one():
    with pytest.raises(xhw.ValidationError, match="day_shift"):
        shifted([(10, 14)], [(11, 15)], day_shift=2)


# --- missing data of one end of a pair -------------------------------------------------------


def test_a_day_without_data_at_one_end_makes_that_pair_unknown_and_spares_the_other():
    land = ((0.0, 0.0), (0.0, 1.0))
    sea = ((0.0, 0.1), (0.0, 1.1))
    ahw = side(land, {0: [(3, 6)], 1: [(3, 6)]}, ahw=True, run_id="u-ahw", invalid=((0, 7),))
    mhw = side(sea, {0: [(2, 8)], 1: [(2, 8)]}, ahw=False, run_id="u-mhw")
    result = run(ahw, mhw)
    result.check_invariants()
    assert col(result.pairs, "pair_land_index_x").tolist() == [0, 1]
    assert col(result.pairs, "pair_sea_index_x").tolist() == [0, 1]
    # window days 1-12; pair 0: day 7 has no air data and the sea is in an event: unknown
    assert tally(result, "both") == [4, 4]
    assert tally(result, "only_m") == [2, 3]
    assert tally(result, "neither") == [5, 5]
    assert tally(result, "unknown") == [1, 0]
    assert phases_of(result) == [(0, 3, 6), (1, 3, 6)]
    ds = result.dataset
    assert ds["phase_right_censored"].values.tolist() == [True, False]
    assert ds["phase_left_censored"].values.tolist() == [False, False]
    rows = parent_rows(result)
    assert rows[(1, 0)][2] == "undetermined" and rows[(1, 1)][2] == "partial"
    assert rows[(0, 0)][2:4] == ("contained", 1) and rows[(0, 1)][2:4] == ("contained", 2)


# --- rejections --------------------------------------------------------------------------


def test_a_table_whose_checksum_is_not_the_one_of_the_coupling_is_refused():
    ahw, mhw = case3()
    table = table_for(ahw, mhw)
    with pytest.raises(xhw.ValidationError, match="pairs_table"):
        run(ahw, mhw, table=table, cpl=coupling(table, checksum="sha256:" + "0" * 64))
    with pytest.raises(xhw.ValidationError, match="max_distance_km"):
        run(ahw, mhw, table=table, cpl=coupling(table, max_km=60.0))


def resealed(table, edit) -> PairsTable:
    ds = table.to_dataset()
    edit(ds)
    ds.attrs["pairs_checksum"] = table_checksum(ds)
    return PairsTable.from_dataset(ds)


def test_a_duplicate_pair_is_refused_even_if_the_table_is_resealed():
    ahw, mhw = case3()

    def copy_row0(ds):
        for name in ds.data_vars:
            if name != "pair_id":
                ds[name].values[1] = ds[name].values[0]

    bad = resealed(table_for(ahw, mhw), copy_row0)
    with pytest.raises(xhw.InvariantError, match="duplicate"):
        run(ahw, mhw, table=bad, cpl=coupling(bad))


def test_a_distance_equal_to_the_open_lower_end_of_the_band_is_refused_even_if_resealed():
    ahw, mhw = band_masks()
    good = table_for(ahw, mhw, max_distance_km=60.0, band_km=(20.0, 40.0))     # the 33.4 km pair
    good.check_invariants()

    def lower_end_at_the_distance(ds):
        ds["pair_band_lo_km"].values[:] = ds["pair_distance_km"].values

    bad = resealed(good, lower_end_at_the_distance)
    with pytest.raises(xhw.InvariantError, match="outside the band"):
        bad.check_invariants()


@pytest.mark.parametrize("kwargs", [{"ties": "all", "tie_tolerance_km": 0.05},
                                    {"tie_tolerance_km": 0.05},
                                    {"band_km": (0.0, 40.0), "max_distance_km": 60.0}])
def test_blocks_along_both_axes_give_the_same_table_as_a_single_block(monkeypatch, kwargs):
    land, sea = tie_masks() if "band_km" not in kwargs else band_masks()
    one_block = table_for(land, sea, **kwargs)
    monkeypatch.setattr("xhw._compound_pairs._CHUNK_DISTANCES", 2)   # 2 sea cells x 1 land cell
    many_blocks = table_for(land, sea, **kwargs)
    assert many_blocks.checksum == one_block.checksum
    assert col(many_blocks, "pair_n_ties").tolist() == col(one_block, "pair_n_ties").tolist()


def test_an_end_outside_its_domain_mask_is_refused():
    ahw, mhw = case3()
    table = table_for(ahw, mhw)
    dry_sea = side(SEA3, {}, ahw=False, run_id="d-mhw", area=[300.0], in_domain=[False])
    with pytest.raises(xhw.ValidationError, match="domain mask"):
        run(ahw, dry_sea, table=table)
    no_land = side(LAND3, {0: [(3, 5)]}, ahw=True, run_id="d-ahw", area=[100.0, 200.0],
                   in_domain=[True, False])
    with pytest.raises(xhw.ValidationError, match="domain mask"):
        run(no_land, mhw, table=table)


def test_a_table_of_other_grids_is_refused_by_its_coordinates():
    ahw, mhw = case3()
    table = table_for(ahw, mhw)
    moved = side(SEA3, {0: [(1, 10)]}, ahw=False, run_id="g-mhw", area=[300.0], lat_shift=0.01)
    with pytest.raises(xhw.ValidationError, match="other grids"):
        run(ahw, moved, table=table)


def test_the_atmospheric_domain_must_be_air_over_land():
    ahw, mhw = case3()
    table = table_for(ahw, mhw)
    over_ocean = side(LAND3, {0: [(3, 5)], 1: [(4, 7)]}, ahw=True, run_id="w-ahw",
                      area=[100.0, 200.0], domain="air_over_ocean")
    with pytest.raises(xhw.ValidationError, match="air_over_land"):
        run(over_ocean, mhw, table=table)
    with pytest.raises(xhw.ValidationError, match="air_over_land"):
        build_nearest_sea_pairs(over_ocean.mask, mhw.mask, max_distance_km=50.0)


# --- round trip and invariants ---------------------------------------------------------------


def same(back: CompoundPhase, result: CompoundPhase) -> None:
    assert back.coupling == result.coupling and back.window_start == result.window_start
    assert back.pairs.checksum == result.pairs.checksum
    assert set(back.dataset.data_vars) == set(result.dataset.data_vars)
    for name in result.dataset.data_vars:
        np.testing.assert_array_equal(back.dataset[name].values, result.dataset[name].values, name)
    for key in ("time_matching", "day_shift_days", "on_day_definition_mismatch"):
        assert back.dataset.attrs[key] == result.dataset.attrs[key]


def full_result():
    return run(*case3(ahw_kw={"fraction": [0.9, 0.4]}), day_shift=0)


def test_round_trip_through_a_dataset():
    result = full_result()
    back = CompoundPhase.from_dataset(result.to_dataset())
    back.check_invariants()
    back.pairs.check_invariants()
    same(back, result)


def test_round_trip_through_netcdf_keeps_the_pairs_table(tmp_path):
    result = full_result()
    path = tmp_path / "pairs.nc"
    result.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf") as opened:
        back = CompoundPhase.from_dataset(opened.load())
    back.check_invariants()
    same(back, result)
    assert col(back.pairs, "pair_land_fraction").tolist() == [0.9, 0.4]


# --- schema version of the table ---------------------------------------------------


def unmarked(ds):
    ds = ds.copy(deep=True)
    del ds.attrs["pairs_schema_version"]
    return ds


def test_the_table_carries_its_schema_version_outside_the_checksum():
    table = full_result().pairs
    ds = table.to_dataset()
    assert ds.attrs["pairs_schema_version"] == "0.1"
    assert table_checksum(unmarked(ds)) == table_checksum(ds) == table.checksum


def test_an_unmarked_table_is_read_as_0_1_only_if_its_checksum_matches():
    ds = unmarked(full_result().pairs.to_dataset())
    assert PairsTable.from_dataset(ds).dataset.attrs["pairs_schema_version"] == "0.1"
    ds["pair_distance_km"].values[0] += 1.0
    with pytest.raises(xhw.SchemaError, match="pairs_schema_version"):
        PairsTable.from_dataset(ds)


def test_another_major_version_is_refused_and_a_newer_minor_warns():
    ds = full_result().pairs.to_dataset()
    ds.attrs["pairs_schema_version"] = "1.0"
    with pytest.raises(xhw.SchemaError, match="incompatible"):
        PairsTable.from_dataset(ds)
    ds.attrs["pairs_schema_version"] = "0.9"
    with pytest.warns(xhw.XHWSchemaWarning, match="newer"):
        back = PairsTable.from_dataset(ds)
    back.check_invariants()


def test_a_declared_but_empty_version_is_not_taken_for_a_missing_one():
    ds = full_result().pairs.to_dataset()
    for value in (None, ""):
        ds.attrs["pairs_schema_version"] = value
        with pytest.raises(xhw.SchemaError, match="MAJOR.MINOR"):
            PairsTable.from_dataset(ds)


def test_a_result_written_before_0_2_2_is_read_and_gets_the_table_version():
    result = full_result()
    back = CompoundPhase.from_dataset(unmarked(result.to_dataset()))
    back.check_invariants()
    assert back.dataset.attrs["pairs_schema_version"] == "0.1"
    same(back, result)
    tampered = unmarked(result.to_dataset())
    tampered["pair_distance_km"].values[0] += 1.0
    with pytest.raises(xhw.SchemaError, match="pairs_schema_version"):
        CompoundPhase.from_dataset(tampered)


def broken(edit):
    ds = full_result().to_dataset().copy(deep=True)
    return CompoundPhase.from_dataset(edit(ds))


def bump(name, amount):
    def edit(ds):
        ds[name] = ds[name].copy(data=ds[name].values + amount)
        return ds
    return edit


def set_attr(name, value):
    def edit(ds):
        ds.attrs[name] = value
        return ds
    return edit


def duplicate_pair(ds):
    for name in ds.data_vars:
        if name.startswith("pair_") and name != "pair_id" and ds[name].dims == ("pair",):
            values = ds[name].values.copy()
            values[1] = values[0]
            ds[name] = ds[name].copy(data=values)
    return ds


@pytest.mark.parametrize("edit, message", [
    (bump("n_days_both", 1), "n_days_both"),
    (set_attr("pairs_checksum", "sha256:" + "0" * 64), "checksum"),
    (bump("pair_distance_km", 1e6), "distance"),
    (duplicate_pair, "duplicate"),
    (bump("parent_shared_by", 1), "shared"),
    (bump("total_cell_days_both_m", 1), "total_cell_days_both_m"),
    (bump("source_concurrent_days", 1), "source_concurrent_days"),
    (set_attr("day_shift_days", 1), "time_stamp_m"),
])
def test_check_invariants_fails_on_a_manipulated_pairs_result(edit, message):
    with pytest.raises(xhw.InvariantError, match=message):
        broken(edit).check_invariants()


def test_check_invariants_passes_on_the_untouched_result():
    full_result().check_invariants()


def test_the_coupling_id_does_not_change_with_the_day_options():
    ahw, mhw = case3()
    table = table_for(ahw, mhw)
    plain, trial = run(ahw, mhw, table=table), run(ahw, mhw, table=table, day_shift=1)
    assert plain.coupling.spec_id == trial.coupling.spec_id          # time shift is an option
    assert plain.dataset.attrs["day_shift_days"] != trial.dataset.attrs["day_shift_days"]


def test_the_haversine_of_the_table_agrees_with_an_independent_formula():
    land = side(((-10.0, -77.0),), {}, ahw=True, run_id="h-ahw")
    sea = side(((-10.125, -77.125),), {}, ahw=False, run_id="h-mhw")
    p1, p2 = math.radians(-10.0), math.radians(-10.125)
    h = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(-0.125) / 2) ** 2)
    expected = 2 * 6371.0 * math.asin(math.sqrt(h))
    assert float(col(table_for(land, sea), "pair_distance_km")[0]) == pytest.approx(
        expected, abs=1e-9)
