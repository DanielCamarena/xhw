# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Check `build_compound_phases` on a common support against hand-written cases.

The expected values of cases a-n come from the literals in ``_compound_fixtures``. The AHW of
each case is rebuilt over the ocean (``air_over_ocean``) so both masks share the same cells.
"""

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr
from _compound_fixtures import (
    ALL_CASES,
    START,
    CompoundCase,
    _row,
    case_a_base,
    case_d_ahw_across_two_mhw,
    case_i_classes_and_peak,
    case_j_exceedance,
    case_n_undetermined,
    over_ocean,
)
from _fixtures import (
    Fixture,
    ahw_baseline,
    baseline,
    catalog,
    days,
    f6_volume,
    flags,
    grid,
    hobday,
    perkins2013,
    point_mask,
    provenance,
    surface_dataset,
    surface_grid,
)

import xhw
from xhw import _compound
from xhw._compound import CLASS_MEANINGS, POSITION_MEANINGS, CompoundPhase, build_compound_phases

pytestmark = pytest.mark.filterwarnings("ignore::xhw.XHWDataQualityWarning")

ONE_DAY = np.timedelta64(1, "D")
ORIGIN = np.datetime64(START, "ns")
CASES = {name: build() for name, build in ALL_CASES.items()}


def spec(basis="event_membership", *, min_phase_days=1, lag=(-10, 10), **kw):
    return xhw.CouplingSpec(
        strategy=kw.pop("strategy", "mask_first"), phenomena=("ahw", "mhw"),
        spatial_rule=kw.pop("spatial_rule", "same_support"), spatial_params=(),
        lag_window_days=lag, membership_basis=basis, min_phase_days=min_phase_days,
        matching="many_to_many", **kw)


def day_label(k: int) -> np.datetime64:
    return ORIGIN + k * ONE_DAY


def run(case: CompoundCase, *, over=True, **kw) -> CompoundPhase:
    case = over_ocean(case) if over else case
    kw.setdefault("window", tuple(day_label(k) for k in case.expected.window))
    options = {k: kw.pop(k) for k in ("min_phase_days", "lag") if k in kw}
    return build_compound_phases(
        (case.ahw.mask, case.ahw.catalog), (case.mhw.mask, case.mhw.catalog),
        spec(case.membership_basis, **options), **kw)


def day(value) -> int:
    return int((value - ORIGIN) // ONE_DAY)


def parents_of(result: CompoundPhase, side: int):
    """(event_ids, fractions, classes, containers) of one side, ordered by event id."""
    ds = result.dataset
    names = CLASS_MEANINGS.split()
    rows = sorted((int(i), int(c), int(a), names[int(k)], int(z))
                  for s, i, c, a, k, z in zip(
                      ds["parent_side"].values, ds["parent_event_id"].values,
                      ds["parent_concurrent_days"].values, ds["parent_active_days"].values,
                      ds["parent_class"].values, ds["parent_container_event_id"].values)
                  if int(s) == side)
    return (tuple((c, a) for _, c, a, _, _ in rows), tuple(k for *_, k, _ in rows),
            tuple(z or None for *_, z in rows))


def observed(result: CompoundPhase) -> dict:
    ds = result.dataset
    positions = POSITION_MEANINGS.split()
    return {
        "phases": tuple(zip(map(day, ds["phase_start"].values), map(day, ds["phase_end"].values))),
        "counts": {k: int(ds[f"n_days_{k}"].values)
                   for k in ("both", "only_a", "only_m", "neither", "unknown")},
        "fractions_a": parents_of(result, 0)[0], "classes_a": parents_of(result, 0)[1],
        "container_a": parents_of(result, 0)[2],
        "fractions_m": parents_of(result, 1)[0], "classes_m": parents_of(result, 1)[1],
        "container_m": parents_of(result, 1)[2],
        "phase_parents": tuple(zip(
            map(day, ds["phase_start"].values), map(day, ds["phase_end"].values),
            (int(v) for v in ds["relation_event_id_a"].values),
            (int(v) for v in ds["relation_event_id_m"].values),
            (int(v) for v in ds["relation_lag_start_days"].values))),
        "n_missing_days": tuple(int(v) for v in ds["phase_n_missing_days"].values),
        "peak_position": tuple(positions[int(v)] for v in ds["relation_peak_position_m"].values),
    }


FIELDS = ("phases", "counts", "fractions_a", "fractions_m", "classes_a", "classes_m",
          "container_a", "container_m", "phase_parents", "n_missing_days")


# --- the hand-written cases a-n ----------------------------------------------------------------


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("field", FIELDS)
def test_reproduces_the_hand_written_expectation(name, field):
    result = run(CASES[name])
    assert observed(result)[field] == getattr(CASES[name].expected, field)


@pytest.mark.parametrize("name", CASES)
def test_result_is_a_valid_container(name):
    result = run(CASES[name])
    result.check_invariants()
    assert sum(observed(result)["counts"].values()) == (
        CASES[name].expected.window[1] - CASES[name].expected.window[0] + 1)


def test_peak_position_follows_the_anomaly_not_the_temperature():
    case = case_i_classes_and_peak()
    assert observed(run(case))["peak_position"] == case.expected.peak_position


def test_a_catalog_peak_date_takes_precedence_over_the_mask():
    case = over_ocean(case_i_classes_and_peak())
    ds = case.mhw.catalog.dataset
    ds["peak_date"] = ("event", np.array([day_label(3)], dtype="datetime64[ns]"))
    cat = xhw.EventCatalog.from_dataset(
        ds, mask=case.mhw.mask, granularity="point_temporal", analysis_mode="retrospective",
        provenance=case.mhw.catalog.provenance)
    result = run(replace(case, mhw=Fixture(case.mhw.mask, cat)), over=False)
    # peak on day 3: phase [2,4] spans it (it was 'before' with the mask anomaly peak, day 5)
    assert observed(result)["peak_position"] == ("spans_anomaly_peak", "after_anomaly_peak")


def test_j_layers_change_the_question_not_the_shared_days():
    exceedance = observed(run(case_j_exceedance()))
    membership = observed(run(CASES["j_event_membership"]))
    assert exceedance["phases"] == membership["phases"]
    assert exceedance["classes_a"] == ("covered",) and membership["classes_a"] == ("partial",)


# --- lag, minimum days, window ---------------------------------------------------------------


def status(result):
    return [int(v) for v in result.dataset["relation_status"].values]


def test_lag_outside_the_window_does_not_delete_the_phase():
    case = case_a_base()                    # lag = 1 - 4 = -3
    outside = run(case, lag=(-1, 1))
    assert observed(outside)["phases"] == ((4, 6),)
    assert status(outside) == [_compound.NOT_ELIGIBLE]
    assert [bool(v) for v in outside.dataset["relation_lag_in_window"].values] == [False]
    assert int(outside.dataset["n_days_both"].values) == 3    # raw concurrence unchanged


@pytest.mark.parametrize("lag", [(-3, 0), (-5, -3)])
def test_the_lag_window_is_inclusive(lag):
    assert status(run(case_a_base(), lag=lag)) == [_compound.ELIGIBLE]


def test_a_censored_parent_start_leaves_the_relation_pending():
    result = run(case_n_undetermined())     # M1 starts on the first mask day, left censored
    assert status(result) == [_compound.PENDING]
    assert [bool(v) for v in result.dataset["relation_lag_uncertain"].values] == [True]
    assert [int(v) for v in result.dataset["relation_lag_start_days"].values] == [-3]


def test_min_phase_days_drops_short_runs_from_the_phases_but_not_from_the_day_counts():
    result = run(case_i_classes_and_peak(), min_phase_days=3)    # runs [2,4] and [7,8]
    assert observed(result)["phases"] == ((2, 4),)
    assert observed(result)["counts"]["both"] == 5
    result.check_invariants()


def test_a_phase_touching_the_window_edge_is_censored_and_so_are_its_parents():
    case = case_a_base()                    # A 4-6 and M 1-10; window 5-10 cuts both
    result = run(case, window=(day_label(5), day_label(10)))
    ds = result.dataset
    assert observed(result)["phases"] == ((5, 6),)
    assert [bool(v) for v in ds["phase_left_censored"].values] == [True]
    assert [bool(v) for v in ds["phase_right_censored"].values] == [False]
    assert observed(result)["counts"] == {"both": 2, "only_a": 0, "only_m": 4, "neither": 0,
                                          "unknown": 0}
    assert observed(result)["classes_a"] == ("undetermined",)
    assert observed(result)["classes_m"] == ("undetermined",)
    assert observed(result)["fractions_m"] == ((2, 6),)


def test_the_window_must_be_days_of_the_time_axis():
    with pytest.raises(xhw.ValidationError, match="window"):
        run(case_a_base(), window=(np.datetime64("1990-01-01"), day_label(5)))
    with pytest.raises(xhw.ValidationError, match="window"):
        run(case_a_base(), window=(day_label(6), day_label(5)))


# --- validations -------------------------------------------------------------------------------


def build(case, over=True, coupling=None, **kw):
    case = over_ocean(case) if over else case
    return build_compound_phases(
        (case.ahw.mask, case.ahw.catalog), (case.mhw.mask, case.mhw.catalog),
        coupling or spec(case.membership_basis), **kw)


def test_only_mask_first_is_accepted():
    with pytest.raises(xhw.ValidationError, match="mask_first"):
        build(case_a_base(), coupling=spec(strategy="event_first"))


def test_column_projection_needs_a_volume_marine_mask():
    coupling = xhw.CouplingSpec(
        strategy="mask_first", phenomena=("ahw", "mhw"), spatial_rule="column_projection",
        spatial_params=(("depth_min_m", 0.0), ("depth_max_m", 50.0), ("column_threshold", 0.5),
                        ("min_vertical_coverage", 0.8)),
        lag_window_days=(-5, 5), membership_basis="event_membership", min_phase_days=1,
        matching="many_to_many")
    with pytest.raises(xhw.ValidationError, match="volume marine mask"):
        build(case_a_base(), coupling=coupling, tolerance=0.0)


def test_coupling_grid_needs_its_overlap_table():
    coupling = xhw.CouplingSpec(
        strategy="mask_first", phenomena=("ahw", "mhw"), spatial_rule="coupling_grid",
        spatial_params=(("grid", "g"), ("remap", "fractional_coverage"),
                        ("binarization_threshold", 0.5)),
        lag_window_days=(-5, 5), membership_basis="event_membership", min_phase_days=1,
        matching="many_to_many")
    with pytest.raises(xhw.ValidationError, match="OverlapTable"):
        build(case_a_base(), coupling=coupling)


def test_coastal_pairs_needs_its_pairs_table():
    coupling = xhw.CouplingSpec(
        strategy="mask_first", phenomena=("ahw", "mhw"), spatial_rule="coastal_pairs",
        spatial_params=(("pairs_table", "t"), ("max_distance_km", 50.0)),
        lag_window_days=(-5, 5), membership_basis="event_membership", min_phase_days=1,
        matching="many_to_many")
    with pytest.raises(xhw.ValidationError, match="PairsTable"):
        build(case_a_base(), coupling=coupling)


@pytest.mark.parametrize("option", [{"day_shift": 1}, {"time_matching": "date"}])
def test_the_pairs_options_do_not_apply_to_same_support(option):
    with pytest.raises(xhw.ValidationError, match="coastal_pairs"):
        build(case_a_base(), **option)


def test_a_catalog_of_another_mask_is_refused():
    case = over_ocean(case_a_base())
    other = over_ocean(CASES["b"])
    with pytest.raises(xhw.ValidationError, match="source mask run id"):
        build_compound_phases((case.ahw.mask, other.ahw.catalog), (case.mhw.mask, case.mhw.catalog),
                              spec())


def test_catalogs_must_match_the_declared_phenomena():
    case = over_ocean(case_a_base())
    with pytest.raises(xhw.ValidationError, match="expected"):
        build_compound_phases((case.mhw.mask, case.mhw.catalog), (case.ahw.mask, case.ahw.catalog),
                              spec())


def test_different_daily_times_are_refused_not_realigned():
    case = over_ocean(case_a_base())
    ds = case.ahw.mask.dataset
    ds = ds.assign_coords(time=ds["time"] + ONE_DAY)
    mask = xhw.XMask.from_dataset(ds, grid=case.ahw.mask.grid, definition=case.ahw.mask.definition,
                                  baseline=case.ahw.mask.baseline,
                                  provenance=case.ahw.mask.provenance)
    shifted = Fixture(mask, catalog(mask, [_row(4, 6)]))
    with pytest.raises(xhw.ValidationError, match="identical daily times"):
        build(replace(case, ahw=shifted), over=False)


def test_a_land_atmospheric_domain_points_to_coastal_pairs():
    with pytest.raises(xhw.ValidationError, match="coastal_pairs"):
        build(case_a_base(), over=False)    # AHW over land, MHW over the ocean


def test_a_volume_is_refused():
    case = over_ocean(case_a_base())
    volume = f6_volume()
    with pytest.raises(xhw.NotSupportedError, match="volume"):
        build_compound_phases((volume.mask, volume.catalog), (case.mhw.mask, case.mhw.catalog),
                              spec())


def test_provenance_must_list_both_masks():
    case = over_ocean(case_a_base())
    own = provenance("compound-test", parents=(case.ahw.mask.provenance.run_id,))
    with pytest.raises(xhw.ValidationError, match="parents"):
        build(case, over=False, provenance=own)


def test_provenance_lists_both_mask_run_ids_as_parents():
    result = run(case_a_base())
    case = case_a_base()
    assert set(result.provenance.parents) == {case.ahw.mask.provenance.run_id,
                                              case.mhw.mask.provenance.run_id}
    assert result.source_mask_run_id_a == case.ahw.mask.provenance.run_id


def _redefined(fixture: Fixture, rows, **changes) -> Fixture:
    mask = fixture.mask
    new = xhw.XMask.from_dataset(
        mask.dataset, grid=mask.grid, definition=replace(mask.definition, **changes),
        baseline=mask.baseline, provenance=mask.provenance)
    return Fixture(new, catalog(new, rows))


def test_a_different_day_definition_warns():
    case = over_ocean(case_d_ahw_across_two_mhw())      # offset:-05:00 vs native; same gap rule
    with pytest.warns(XHWDataQualityWarning, match="day_definition"):
        build(case, over=False)


def test_a_different_gap_rule_warns():
    case = over_ocean(case_j_exceedance())              # A max_gap_days=1, M max_gap_days=0
    with pytest.warns(XHWDataQualityWarning, match="gap rule"):
        build(case, over=False)


def test_equal_day_definition_and_gap_rule_raise_no_warning():
    case = over_ocean(case_d_ahw_across_two_mhw())
    mhw = _redefined(case.mhw, [_row(1, 5), _row(8, 12)], day_definition="offset:-05:00")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build(replace(case, mhw=mhw), over=False)
    assert [w for w in caught if issubclass(w.category, XHWDataQualityWarning)] == []


XHWDataQualityWarning = xhw.XHWDataQualityWarning


# --- a surface with several cells ------------------------------------------------------------

DAYS = 10
SHAPE = (DAYS, 7, 7)
TIMES = np.arange(np.datetime64("2000-01-01"), np.datetime64("2000-01-11")).astype(
    "datetime64[ns]")
#: (y, x) -> (first, last) exceedance days; A: 3-5 (3 days), M: 2-7 (6 days)
A_EVENTS = {(1, 1): (3, 5), (2, 4): (3, 5)}
M_EVENTS = {(1, 1): (2, 7), (3, 3): (2, 7), (4, 2): (2, 7), (5, 5): (2, 7)}
A_NO_DATA_DAY9 = (5, 5)       # A has no data on day 9, outside any event
A_OUT_OF_DOMAIN = (3, 3)      # outside the atmospheric domain only


def surface_side(definition, events, run_id, *, ahw, shift_lat=0.0, transpose=False,
                 area_scale=1.0, bounds_shift=None):
    temp, exc = np.full(SHAPE, 10.0), np.zeros(SHAPE, bool)
    reason = np.zeros(SHAPE, np.uint8)
    for (y, x), (s, e) in events.items():
        exc[s:e + 1, y, x] = True
    temp[exc] = 13.0
    reason[:, :, 0] = 1                                   # land column: outside both domains
    if ahw:
        y, x = A_NO_DATA_DAY9
        temp[9, y, x], reason[9, y, x] = np.nan, 2
        reason[:, 3, 3] = 1
    ds = surface_dataset(temp, exc, exc.copy(), reason, definition, TIMES)
    if ahw:
        ds["domain_mask"].values[A_OUT_OF_DOMAIN] = False
    lat = ds["lat"].values + shift_lat
    attrs = {} if bounds_shift is None else {"bounds": "lat_bnds"}
    ds = ds.assign_coords(lat=("y", lat, attrs), y=np.arange(10, 17), x=np.arange(20, 27))
    if bounds_shift is not None:
        ds["lat_bnds"] = (("y", "nv"), lat[:, None] + np.array([[-0.5, 0.5]]) + bounds_shift)
    ds["cell_area"] = ds["cell_area"] * area_scale
    dims = ("x", "y") if transpose else ("y", "x")
    if transpose:
        ds = ds.transpose("time", "x", "y")
    grid = replace(surface_grid(), spatial_dims=dims,
                   domain="air_over_ocean" if ahw else "ocean")
    mask = xhw.XMask.from_dataset(
        ds, grid=grid, definition=definition, baseline=ahw_baseline() if ahw else baseline(),
        provenance=provenance(run_id))
    ordered = [(tuple(cell[::-1]) if transpose else cell, s, e) for cell, (s, e) in events.items()]
    rows = [(loc, s, e, e - s + 1, e - s + 1, 0, False, False, 0, True, False)
            for loc, s, e in ordered]
    return Fixture(mask, catalog(mask, rows))


def surface_pair(*, bounds=None, **kw):
    """AHW and MHW surfaces; `bounds` (a latitude shift, 0.0 = same) adds CF bounds to both."""
    ahw = surface_side(perkins2013(), A_EVENTS, "surf-ahw", ahw=True, bounds_shift=bounds, **kw)
    mhw = surface_side(hobday(), M_EVENTS, "surf-mhw", ahw=False,
                       transpose=kw.get("transpose", False),
                       bounds_shift=None if bounds is None else 0.0)
    return ahw, mhw


def build_surface(ahw, mhw, **kw):
    return build_compound_phases((ahw.mask, ahw.catalog), (mhw.mask, mhw.catalog),
                                 spec(**kw.pop("coupling", {})), **kw)


def cell(ds, name, y, x):
    return int(ds[name].isel(y=y, x=x).values)


#: hand-written tallies (both, only_a, only_m, neither, unknown) of the 10 window days per cell
SURFACE_COUNTS = {
    (1, 1): (3, 0, 3, 4, 0),    # A 3-5 inside M 2-7: both 3-5, M alone 2, 6, 7
    (2, 4): (0, 3, 0, 7, 0),    # A only
    (3, 3): (0, 0, 0, 0, 0),    # outside the atmospheric domain: counts in nothing
    (4, 2): (0, 0, 6, 4, 0),    # M only
    (5, 5): (0, 0, 6, 3, 1),    # M only; day 9 has no A data and no M event: unknown
    (1, 0): (0, 0, 0, 0, 0),    # land column
}


def chunked(mask, chunks):
    """The same XMask with Dask-backed variables (lazy on construction, as for real inputs)."""
    return xhw.XMask.from_dataset(mask.dataset.chunk(chunks), grid=mask.grid,
                                  definition=mask.definition, baseline=mask.baseline,
                                  provenance=mask.provenance)


@pytest.mark.parametrize("chunks", [
    {"time": 1}, {"y": 1, "x": 1}, {"time": 4, "y": 3, "x": 2}, {"time": 4}])
def test_dask_chunked_masks_give_the_eager_result_whatever_the_chunking(chunks):
    # A run that crosses chunks must give the same result as one without chunks. The
    # time chunks of 4 days cut the phases (days 3-5) in the middle. The function computes the
    # variables it needs (declared in its docstring), so the result is plain NumPy either way.
    ahw, mhw = surface_pair()
    eager = build_surface(ahw, mhw)
    lazy = build_surface(Fixture(chunked(ahw.mask, chunks), ahw.catalog),
                         Fixture(chunked(mhw.mask, chunks), mhw.catalog))
    assert lazy.dataset.identical(eager.dataset)
    assert not any(v.chunks for v in lazy.dataset.variables.values())   # nothing stays lazy
    lazy.check_invariants()


@pytest.mark.parametrize("transpose", [False, True])
def test_a_surface_tallies_every_cell_and_ignores_the_out_of_domain_one(transpose):
    result = build_surface(*surface_pair(transpose=transpose))
    result.check_invariants()
    ds = result.dataset
    for (y, x), expected in SURFACE_COUNTS.items():
        got = tuple(cell(ds, f"n_days_{k}", y, x)
                    for k in ("both", "only_a", "only_m", "neither", "unknown"))
        assert got == expected, (y, x)
    assert not bool(ds["eligible"].isel(y=3, x=3)) and not bool(ds["eligible"].isel(y=1, x=0))
    assert bool(ds["eligible"].isel(y=1, x=1))
    # the out-of-domain cell: A is outside, M keeps its own present days, the joint is outside
    assert set(ds["state_a"].isel(y=3, x=3).values.tolist()) == {_compound.OUTSIDE}
    assert ds["state_m"].isel(y=3, x=3).values[2:8].tolist() == [_compound.PRESENT] * 6
    assert set(ds["state_joint"].isel(y=3, x=3).values.tolist()) == {_compound.J_OUTSIDE}


@pytest.mark.parametrize("transpose", [False, True])
def test_a_surface_has_one_phase_and_no_parent_from_the_out_of_domain_cell(transpose):
    result = build_surface(*surface_pair(transpose=transpose))
    ds = result.dataset
    assert [int(v) for v in ds["phase_index_y"].values] == [1]
    assert [int(v) for v in ds["phase_index_x"].values] == [1]
    assert ds["phase_start"].values.tolist() == [TIMES[3].tolist()]
    assert ds["phase_end"].values.tolist() == [TIMES[5].tolist()]
    assert ds["phase_id"].isel(y=1, x=1).values.tolist() == [0, 0, 0, 1, 1, 1, 0, 0, 0, 0]
    assert int((ds["phase_id"] > 0).sum()) == 3
    cells = sorted((int(s), int(y), int(x)) for s, y, x in zip(
        ds["parent_side"].values, ds["parent_index_y"].values, ds["parent_index_x"].values))
    # M parents of (1,1), (4,2), (5,5), none of the out-of-domain (3,3); A parents (1,1), (2,4)
    assert cells == [(0, 1, 1), (0, 2, 4), (1, 1, 1), (1, 4, 2), (1, 5, 5)]
    by = {(int(s), int(y), int(x)): (int(k), int(c), int(a)) for s, y, x, k, c, a in zip(
        ds["parent_side"].values, ds["parent_index_y"].values, ds["parent_index_x"].values,
        ds["parent_class"].values, ds["parent_concurrent_days"].values,
        ds["parent_active_days"].values)}
    assert by[(0, 1, 1)] == (_compound.CONTAINED, 3, 3)
    assert by[(1, 1, 1)] == (_compound.PARTIAL, 3, 6)
    assert by[(0, 2, 4)] == (_compound.STAND_ALONE, 0, 3)
    assert by[(1, 4, 2)] == (_compound.STAND_ALONE, 0, 6)
    assert by[(1, 5, 5)] == (_compound.STAND_ALONE, 0, 6)    # its unknown day 9 is outside it


def test_a_half_step_shift_of_the_latitudes_is_refused():
    ahw, mhw = surface_pair(shift_lat=0.5)
    with pytest.raises(xhw.ValidationError, match="lat"):
        build_surface(ahw, mhw)


def test_different_spatial_sizes_are_refused():
    ahw, mhw = surface_pair()
    point = over_ocean(case_a_base())
    with pytest.raises(xhw.ValidationError, match="supports differ"):
        build_compound_phases((ahw.mask, ahw.catalog), (point.mhw.mask, point.mhw.catalog), spec())


# --- the container: round trips and invariants -----------------------------------------------


def test_dataset_schema():
    ds = run(CASES["a"]).dataset
    assert ds["state_a"].dtype == np.int8 and ds["state_joint"].dtype == np.int8
    assert ds["phase_id"].dtype == np.int32
    assert ds["state_joint"].attrs["flag_meanings"] == _compound.JOINT_MEANINGS
    assert ds["state_joint"].attrs["flag_values"].tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert ds["state_a"].attrs["flag_values"].tolist() == [0, 1, 2, 3, 4]
    assert ds["state_a"].attrs["flag_meanings"] == (
        "outside_domain absent present unknown candidate")
    assert ds["phase_status"].attrs["flag_meanings"] == "confirmed provisional pending"
    assert ds["parent_class"].attrs["flag_meanings"].endswith("undetermined pending")
    assert ds["n_days_pending"].dtype == np.int64
    assert ds["n_days_both"].dtype == np.int64 and ds["phase_start"].dtype.kind == "M"


def test_a_built_result_carries_the_schema_version_of_the_package():
    result = run(CASES["a"])
    assert result.schema_version == xhw._schema.SCHEMA_VERSIONS["CompoundPhase"]
    assert result.to_dataset().attrs["xhw_schema_version"] == result.schema_version


def test_a_newer_minor_is_kept_when_the_product_is_read_and_written_again():
    ds = run(CASES["a"]).to_dataset()
    ds.attrs["xhw_schema_version"] = "0.99"
    with pytest.warns(xhw.XHWSchemaWarning, match="newer"):
        back = CompoundPhase.from_dataset(ds)
    assert back.schema_version == "0.99"
    assert back.to_dataset().attrs["xhw_schema_version"] == "0.99"     # not relabelled
    back.check_invariants()


def same(back: CompoundPhase, result: CompoundPhase) -> None:
    for attr in ("coupling", "grid_a", "grid_m", "definition_a", "definition_m", "baseline_a",
                 "baseline_m", "provenance", "analysis_mode", "source_mask_run_id_a",
                 "source_mask_run_id_m", "source_catalog_run_id_a", "source_catalog_run_id_m",
                 "window_start", "window_end"):
        assert getattr(back, attr) == getattr(result, attr), attr
    assert set(back.dataset.data_vars) == set(result.dataset.data_vars)
    for name in result.dataset.data_vars:
        np.testing.assert_array_equal(back.dataset[name].values, result.dataset[name].values, name)


@pytest.mark.parametrize("name", ["a", "b", "f", "n"])
def test_round_trip_through_a_dataset(name):
    result = run(CASES[name])
    back = CompoundPhase.from_dataset(result.to_dataset())
    back.check_invariants()
    same(back, result)


@pytest.mark.parametrize("name", ["a", "b", "g"])
@pytest.mark.parametrize("decode_timedelta", [None, True])
def test_round_trip_through_netcdf(name, decode_timedelta, tmp_path):
    """Also read with ``decode_timedelta=True``, the default of older xarray versions: the
    ``units: days`` columns come back as timedeltas and are read as the integer days written."""
    result = run(CASES[name])
    path = tmp_path / "phases.nc"
    result.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf", decode_timedelta=decode_timedelta) as opened:
        if decode_timedelta:
            assert opened["relation_lag_start_days"].dtype.kind == "m"
        back = CompoundPhase.from_dataset(opened.load())
    back.check_invariants()
    same(back, result)
    lag = "relation_lag_start_days"
    assert back.dataset[lag].dtype == np.int64
    assert back.dataset[lag].attrs == result.dataset[lag].attrs


def test_a_decoded_days_column_with_a_fraction_of_a_day_is_refused(tmp_path):
    result = run(CASES["a"])
    path = tmp_path / "phases.nc"
    result.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf", decode_timedelta=True) as opened:
        ds = opened.load()
    ds["relation_lag_start_days"] = ds["relation_lag_start_days"] + np.timedelta64(12, "h")
    with pytest.raises(xhw.SchemaError, match="whole days"):
        CompoundPhase.from_dataset(ds)


@pytest.mark.parametrize("name,value", [
    ("window_start", "2030-01-01T00:00:00"), ("window_end", "2030-01-01T00:00:00"),
    ("window_start", ["2000-01-01T00:00:00", "2000-01-01T00:00:00"]),
    ("min_phase_days", 99), ("membership_basis", "exceedance")])
def test_a_stored_attribute_that_contradicts_the_product_is_refused(name, value):
    ds = run(CASES["a"]).to_dataset()
    assert ds.attrs[name] != value
    ds.attrs[name] = value
    with pytest.raises(xhw.SchemaError, match=name):
        CompoundPhase.from_dataset(ds)


def test_a_time_axis_without_dates_is_refused():
    ds = run(CASES["a"]).to_dataset()
    ds = ds.assign_coords(time=np.full(ds.sizes["time"], np.datetime64("NaT", "ns")))
    ds.attrs.update(window_start="NaT", window_end="NaT")
    with pytest.raises(xhw.SchemaError, match="must hold dates"):
        CompoundPhase.from_dataset(ds)


@pytest.mark.parametrize("name,dtype", [
    ("phase_duration_days", "float64"), ("phase_number", "int64"), ("phase_status", "int32"),
    ("relation_lag_in_window", "int8"), ("parent_event_id", "int32"), ("parent_start", "int64")])
def test_a_table_column_of_another_dtype_is_refused(name, dtype):
    ds = run(CASES["a"]).to_dataset()
    ds[name] = ds[name].astype(dtype)
    with pytest.raises(xhw.SchemaError, match=f"{name}.*expected"):
        CompoundPhase.from_dataset(ds)


def test_only_the_declared_day_counts_are_converted():
    """A variable outside the schema's day counts is left as read: not converted, and not
    computed (a lazy auxiliary variable whose task fails stays untouched)."""
    dask = pytest.importorskip("dask")
    import dask.array as darr

    def fail():
        raise RuntimeError("the auxiliary variable was computed")

    ds = run(CASES["a"]).to_dataset()
    ds["auxiliary_lag"] = ("auxiliary", darr.from_delayed(
        dask.delayed(fail)(), shape=(3,), dtype="timedelta64[ns]"))
    back = CompoundPhase.from_dataset(ds)
    assert back.dataset["auxiliary_lag"].dtype.kind == "m"


def test_surface_round_trip_through_netcdf(tmp_path):
    result = build_surface(*surface_pair())
    path = tmp_path / "surface.nc"
    result.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf") as opened:
        back = CompoundPhase.from_dataset(opened.load())
    back.check_invariants()
    same(back, result)


def test_the_dataset_is_read_only_and_tampered_metadata_is_refused():
    result = run(CASES["a"])
    with pytest.raises(ValueError):
        result._dataset["phase_id"].values[0] = 1
    ds = result.to_dataset()
    ds.attrs["coupling_id"] = "sha256:" + "0" * 64
    with pytest.raises(xhw.SchemaError, match="coupling_id"):
        CompoundPhase.from_dataset(ds)
    ds = result.to_dataset()
    ds.attrs["xhw_schema"] = "XMask"
    with pytest.raises(xhw.SchemaError):
        CompoundPhase.from_dataset(ds)


def broken(edit):
    ds = run(CASES["a"]).to_dataset().copy(deep=True)
    return CompoundPhase.from_dataset(edit(ds))


def _set(name, value):
    def edit(ds):
        ds[name] = ds[name].copy(data=np.broadcast_to(value(ds[name].values), ds[name].shape))
        return ds
    return edit


def _first_day(name, code):
    def edit(ds):
        values = ds[name].values.copy()
        values[0] = code
        ds[name] = ds[name].copy(data=values)
        return ds
    return edit


@pytest.mark.parametrize("edit, message", [
    (_set("n_days_both", lambda v: v + 1), "n_days_both"),
    (_first_day("state_joint", _compound.J_BOTH), "state_joint"),
    (_first_day("phase_id", 1), "phase_id"),
    (_set("parent_concurrent_days", lambda v: v + 1), "concurrent"),
    (_set("relation_lag_start_days", lambda v: v * 0 + 7), "lag"),
    (_set("phase_end", lambda v: v - ONE_DAY), "phase"),
    (_set("parent_class", lambda v: v * 0 + _compound.COVERED), "parent|covered|container"),
])
def test_check_invariants_fails_on_a_manipulated_dataset(edit, message):
    with pytest.raises(xhw.InvariantError, match=message):
        broken(edit).check_invariants()


def test_check_invariants_passes_on_the_untouched_cases():
    for name in ("a", "h", "n"):
        run(CASES[name]).check_invariants()


# --- censoring next to an unknown day -----------------------------------------------------

POINT_START = np.datetime64("2000-01-01", "ns")


def pday(value) -> int:
    return int((value - POINT_START) // ONE_DAY)


_RUNS = iter(range(10**6))


def point_side(*, ahw, runs_, invalid=(), mode="retrospective", n=16, member=None):
    """One-cell phenomenon on 2000-01-01.. with a catalog made by `build_catalog` (days = indices).

    `runs_` are the exceedance runs; `member` the event membership runs (default: the same).
    """
    exc = flags(n, *(d for s_, e in runs_ for d in days(s_, e)))
    mem = flags(n, *(d for s_, e in (runs_ if member is None else member) for d in days(s_, e)))
    temp = np.where(exc, 31.0 if ahw else 13.0, 26.0 if ahw else 10.0)
    reason = np.zeros(n, np.uint8)
    for d in invalid:
        temp[d], reason[d] = np.nan, 2
    extra = (dict(definition=perkins2013(), threshold=30.0, reference=25.0,
                  grid_spec=grid(domain="air_over_ocean"), base=ahw_baseline()) if ahw else
             dict(definition=hobday(), base=baseline()))
    mask = point_mask(temp, exc, mem, mem & ~exc, invalid_reason=reason,
                      run_id=f"pt-{'a' if ahw else 'm'}-{next(_RUNS)}", **extra)
    return Fixture(mask, xhw.build_catalog(mask, analysis_mode=mode))


def compound(a: Fixture, m: Fixture, **kw) -> CompoundPhase:
    coupling = spec(min_phase_days=kw.pop("min_phase_days", 1))
    return build_compound_phases((a.mask, a.catalog), (m.mask, m.catalog), coupling, **kw)


def censoring(result):
    ds = result.dataset
    return (tuple(pday(v) for v in ds["phase_start"].values),
            tuple(pday(v) for v in ds["phase_end"].values),
            [bool(v) for v in ds["phase_left_censored"].values],
            [bool(v) for v in ds["phase_right_censored"].values])


@pytest.mark.parametrize("modes", [("retrospective", "monitoring"),
                                   ("monitoring", "retrospective")])
def test_catalogs_with_different_analysis_modes_are_refused(modes):
    # Retrospective and monitoring catalogs give different meanings to candidates, IDs, and
    # censoring, whichever side uses which mode.
    a = point_side(ahw=True, runs_=[(4, 6)], mode=modes[0])
    m = point_side(ahw=False, runs_=[(1, 10)], mode=modes[1])
    with pytest.raises(xhw.ValidationError, match="same analysis_mode"):
        compound(a, m)


def test_an_unknown_day_before_the_phase_censors_it_on_the_left():
    a = point_side(ahw=True, runs_=[(4, 6)], invalid=(3,), n=14)       # A without data on day 3
    m = point_side(ahw=False, runs_=[(1, 10)], n=14)
    result = compound(a, m)
    assert censoring(result) == ((4,), (6,), [True], [False])
    result.check_invariants()


def test_an_unknown_day_of_the_other_side_censors_the_left_end_too():
    a = point_side(ahw=True, runs_=[(2, 6)], n=14)
    m = point_side(ahw=False, runs_=[(4, 10)], invalid=(3,), n=14)     # M without data on day 3
    assert censoring(compound(a, m)) == ((4,), (6,), [True], [False])


def test_an_unknown_day_after_the_phase_censors_it_on_the_right():
    a = point_side(ahw=True, runs_=[(4, 8)], n=14)
    m = point_side(ahw=False, runs_=[(1, 6)], invalid=(7,), n=14)      # M without data on day 7
    result = compound(a, m)
    assert censoring(result) == ((4,), (6,), [False], [True])
    result.check_invariants()


def test_a_known_absence_next_to_the_phase_does_not_censor_it():
    a = point_side(ahw=True, runs_=[(4, 6)], n=14)
    m = point_side(ahw=False, runs_=[(1, 10)], n=14)
    assert censoring(compound(a, m)) == ((4,), (6,), [False], [False])


def test_a_day_without_data_that_m1_put_inside_the_event_does_not_censor():
    result = run(CASES["g"])               # day 6 of M is a joined gap without data: present
    ds = result.dataset
    assert [bool(v) for v in ds["phase_left_censored"].values] == [False]
    assert [bool(v) for v in ds["phase_right_censored"].values] == [False]


def test_in_the_hand_written_cases_only_the_window_edge_censors_and_nothing_is_pending():
    for name, case in CASES.items():
        ds = run(case).dataset
        first, last = (day_label(k) for k in case.expected.window)
        assert ([bool(v) for v in ds["phase_left_censored"].values]
                == [bool(v == first) for v in ds["phase_start"].values]), name
        assert ([bool(v) for v in ds["phase_right_censored"].values]
                == [bool(v == last) for v in ds["phase_end"].values]), name
        assert int(ds["n_days_pending"].values) == 0, name
        assert set(ds["phase_status"].values.tolist()) <= {_compound.CONFIRMED}


# --- monitoring: candidates, provisional and pending phases -------------------------------


def monitoring_pair(m_exc, m_mem=None, *, a_runs=((10, 15),), mode="monitoring"):
    a = point_side(ahw=True, runs_=list(a_runs), mode=mode)
    m = point_side(ahw=False, runs_=list(m_exc), member=m_mem, mode=mode)
    return a, m


def joint_codes(result):
    return result.dataset["state_joint"].values.tolist()


def test_a_monitoring_candidate_is_pending_not_absent():
    a, m = monitoring_pair([(14, 15)], m_mem=[])        # A qualified 10-15; M candidate 14-15
    assert m.catalog.dataset["qualified"].values.tolist() == [False]
    result = compound(a, m)
    result.check_invariants()
    ds = result.dataset
    assert ds["state_m"].values.tolist()[14:] == [_compound.CANDIDATE] * 2
    assert joint_codes(result)[10:14] == [_compound.J_ONLY_A] * 4      # known absence of M
    assert joint_codes(result)[14:] == [_compound.J_PENDING] * 2
    counts = {k: int(ds[f"n_days_{k}"].values)
              for k in ("both", "only_a", "only_m", "neither", "unknown", "pending")}
    assert counts == {"both": 0, "only_a": 4, "only_m": 0, "neither": 10, "unknown": 0,
                      "pending": 2}
    assert len(ds["phase_start"]) == 0
    rows = {(int(s_), int(q)): (int(k), int(act), int(c), bool(cen))
            for s_, q, k, act, c, cen in zip(
                ds["parent_side"].values, ds["parent_qualified"].values,
                ds["parent_class"].values, ds["parent_active_days"].values,
                ds["parent_concurrent_days"].values, ds["parent_censored"].values)}
    # the candidate is listed (class pending, its 2 candidate days); the qualified A that holds
    # the pending days is undetermined, not stand_alone
    assert rows[(1, 0)] == (_compound.PENDING_CLASS, 2, 0, True)
    assert rows[(0, 1)] == (_compound.UNDETERMINED, 6, 0, True)


def test_a_candidate_next_to_a_known_absence_is_pending_not_neither():
    # neither means two known absences; a candidate is not a known absence, so its days
    # are pending even though no phase can form.
    a = point_side(ahw=True, runs_=[], mode="monitoring")           # A never present
    m = point_side(ahw=False, runs_=[(14, 15)], member=[], mode="monitoring")
    result = compound(a, m)
    ds = result.dataset
    assert ds["state_m"].values.tolist()[14:] == [_compound.CANDIDATE] * 2   # still a candidate
    assert joint_codes(result)[14:] == [_compound.J_PENDING] * 2
    assert set(joint_codes(result)[:14]) == {_compound.J_NEITHER}
    assert int(ds["n_days_pending"].values) == 2 and int(ds["n_days_neither"].values) == 14
    assert int(ds["phase_id"].values.max()) == 0                    # no phase either way


def test_an_unknown_day_prevails_over_a_candidate():
    a = point_side(ahw=True, runs_=[(10, 13)], invalid=(14,), mode="monitoring")
    m = point_side(ahw=False, runs_=[(14, 15)], member=[], mode="monitoring")
    assert joint_codes(compound(a, m))[14] == _compound.J_UNKNOWN


def test_an_open_qualified_run_is_a_provisional_phase():
    a, m = monitoring_pair([(11, 15)])                  # M qualified 11-15, A 10-15
    result = compound(a, m, min_phase_days=3)
    result.check_invariants()
    ds = result.dataset
    assert [(pday(s_), pday(e)) for s_, e in zip(ds["phase_start"].values,
                                                 ds["phase_end"].values)] == [(11, 15)]
    assert ds["phase_status"].values.tolist() == [_compound.PROVISIONAL]
    assert [bool(v) for v in ds["phase_right_censored"].values] == [True]
    assert ds["phase_id"].values.tolist()[11:] == [1] * 5


def test_an_open_short_run_is_kept_as_pending_with_its_observed_duration():
    a, m = monitoring_pair([(11, 15)])
    result = compound(a, m, min_phase_days=7)           # observed 5 days < 7
    result.check_invariants()
    ds = result.dataset
    assert ds["phase_status"].values.tolist() == [_compound.PENDING_PHASE]
    assert ds["phase_duration_days"].values.tolist() == [5]
    assert ds["phase_id"].values.tolist()[11:] == [1] * 5           # identified, not discarded


def test_the_same_run_is_confirmed_in_a_retrospective_result():
    a, m = monitoring_pair([(11, 15)], mode="retrospective")
    result = compound(a, m, min_phase_days=3)
    assert result.dataset["phase_status"].values.tolist() == [_compound.CONFIRMED]
    short = compound(a, m, min_phase_days=7)
    assert len(short.dataset["phase_start"]) == 0       # known short run: dropped
    assert int(short.dataset["n_days_pending"].values) == 0


def test_a_closed_short_run_is_dropped_even_in_monitoring():
    a = point_side(ahw=True, runs_=[(3, 8)], mode="monitoring")
    m = point_side(ahw=False, runs_=[(1, 5)], mode="monitoring")    # both 3-5, away from the edge
    result = compound(a, m, min_phase_days=4)
    assert len(result.dataset["phase_start"]) == 0
    assert int(result.dataset["n_days_both"].values) == 3


# --- geometry -----------------------------------------------------------------------------


def test_the_geometry_evidence_is_saved():
    assert run(CASES["a"]).to_dataset().attrs["geometry_evidence"] == "centres_only"
    result = build_surface(*surface_pair())
    assert result.to_dataset().attrs["geometry_evidence"] == "centres+cell_measure"
    with_bounds = build_surface(*surface_pair(bounds=0.0))
    assert with_bounds.geometry_evidence == "centres+cell_measure+bounds"


def test_same_centres_with_different_cell_areas_are_refused():
    ahw, mhw = surface_pair(area_scale=4.0)             # 4 times the area, same centres
    with pytest.raises(xhw.ValidationError, match="cell measures differ"):
        build_surface(ahw, mhw)


def test_a_tiny_area_difference_within_the_tolerance_is_accepted():
    ahw, mhw = surface_pair(area_scale=1.0 + 1e-9)
    assert build_surface(ahw, mhw).geometry_evidence == "centres+cell_measure"


def test_geometry_declared_by_only_one_input_warns_and_is_not_counted():
    # Bounds declared by only one side cannot be compared. Record the geometry evidence
    # used and warn about the missing comparison.
    ahw = surface_side(perkins2013(), A_EVENTS, "surf-ahw", ahw=True, bounds_shift=0.0)
    mhw = surface_side(hobday(), M_EVENTS, "surf-mhw", ahw=False, bounds_shift=None)
    with pytest.warns(xhw.XHWDataQualityWarning, match="declared by only one input"):
        result = build_surface(ahw, mhw)
    assert result.geometry_evidence == "centres+cell_measure"      # bounds not used
    with warnings.catch_warnings(record=True) as caught:             # both sides: no warning
        warnings.simplefilter("always")
        build_surface(*surface_pair(bounds=0.0))
    assert not [w for w in caught if "declared by only one input" in str(w.message)]


def test_same_centres_with_different_bounds_are_refused():
    ahw, mhw = surface_pair(bounds=0.25)
    with pytest.raises(xhw.ValidationError, match="bounds"):
        build_surface(ahw, mhw)


# --- spatial index coordinates -------------------------------------------------------------------


@pytest.mark.parametrize("transpose", [False, True])
def test_the_index_coordinates_of_the_spatial_dimensions_are_kept(transpose):
    result = build_surface(*surface_pair(transpose=transpose))
    ds = result.dataset
    assert ds["y"].values.tolist() == list(range(10, 17))
    assert ds["x"].values.tolist() == list(range(20, 27))
    assert int(ds["n_days_both"].sel(y=11, x=21)) == 3            # cell (1, 1) by label
    assert int(ds["n_days_only_a"].sel(y=12, x=24)) == 3          # cell (2, 4)
    assert bool(ds["eligible"].sel(y=13, x=23)) is False          # cell (3, 3)


def test_the_index_coordinates_survive_the_round_trip(tmp_path):
    result = build_surface(*surface_pair())
    path = tmp_path / "labelled.nc"
    result.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf") as opened:
        back = CompoundPhase.from_dataset(opened.load())
    assert back.dataset["y"].values.tolist() == list(range(10, 17))
    assert int(back.dataset["n_days_both"].sel(y=11, x=21)) == 3
    same(back, result)


# --- stronger invariants ---------------------------------------------------------------------


def _drop_relations(ds):
    return ds.isel(relation=slice(0, 0))


def _repeat_relation(ds):
    return ds.isel(relation=[0, 0])


@pytest.mark.parametrize("edit, message", [
    (_drop_relations, "exactly one relation"),
    (_repeat_relation, "exactly one relation"),
    (_set("parent_concurrent_days", lambda v: v * 0 + 1), "parent_concurrent_days"),
    (_set("parent_active_days", lambda v: v + 1), "parent_active_days|concurrent"),
    (_set("parent_n_unknown_days", lambda v: v * 0 + 2), "unknown"),
    (_set("parent_n_phases", lambda v: v * 0 + 999), "parent_n_phases"),
    (_set("phase_left_censored", lambda v: ~v), "left censoring"),
    (_set("phase_status", lambda v: v * 0 + 1), "phase_status"),
])
def test_check_invariants_rejects_more_manipulations(edit, message):
    with pytest.raises(xhw.InvariantError, match=message):
        broken(edit).check_invariants()


def test_check_invariants_rejects_a_monitoring_result_with_a_phase_status_altered():
    a, m = monitoring_pair([(11, 15)])
    ds = compound(a, m, min_phase_days=3).to_dataset().copy(deep=True)
    ds["phase_status"] = ds["phase_status"].copy(data=np.array([_compound.CONFIRMED], np.int8))
    with pytest.raises(xhw.InvariantError, match="phase_status"):
        CompoundPhase.from_dataset(ds).check_invariants()


# --- gaps, by hand: an unknown day in a parent, between phases, and inside an event -------------
# Point cells on 2000-01-01.., n = 16 days, whole axis as window; every expected value below was
    # Expected states use unknown precedence, phase censoring and parent classes.


def parent_rows(result):
    """(side, event_id) -> (class, active, concurrent, unknown) of every parent."""
    ds = result.dataset
    return {(int(s_), int(i)): (int(k), int(act), int(c), int(u)) for s_, i, k, act, c, u in zip(
        ds["parent_side"].values, ds["parent_event_id"].values, ds["parent_class"].values,
        ds["parent_active_days"].values, ds["parent_concurrent_days"].values,
        ds["parent_n_unknown_days"].values)}


def tally(result):
    ds = result.dataset
    return tuple(int(ds[f"n_days_{k}"].values)
                 for k in ("both", "only_a", "only_m", "neither", "unknown", "pending"))


@pytest.mark.parametrize("gap_on_m", [True, False])
def test_a_day_without_data_between_two_concurrent_runs_splits_the_phase_and_censors_both(gap_on_m):
    # one side is present on days 3-9; the other on 1-5 and 7-12 and has no data on day 6
    # (outside any event of its own: unknown, not absence). Joint: 3-5 both, 6 unknown, 7-9 both.
    whole, broken = [(3, 9)], [(1, 5), (7, 12)]
    a = point_side(ahw=True, runs_=broken if gap_on_m is False else whole,
                   invalid=() if gap_on_m else (6,))
    m = point_side(ahw=False, runs_=whole if gap_on_m is False else broken,
                   invalid=(6,) if gap_on_m else ())
    result = compound(a, m)
    result.check_invariants()
    assert censoring(result) == ((3, 7), (5, 9), [False, True], [True, False])
    assert joint_codes(result)[6] == _compound.J_UNKNOWN
    # both 3-5 and 7-9; unknown day 6; the broken side alone on 1-2 and 10-12 (5 days);
    # the other 16 - 6 - 1 - 5 = 4 days are neither
    other_only = 5
    expected = (6, 0, other_only, 4, 1, 0) if gap_on_m else (6, other_only, 0, 4, 1, 0)
    assert tally(result) == expected


def test_the_parent_that_holds_the_unknown_day_is_undetermined_even_with_concurrent_days():
    a = point_side(ahw=True, runs_=[(3, 9)])
    m = point_side(ahw=False, runs_=[(1, 5), (7, 12)], invalid=(6,))   # M no data on day 6
    rows = parent_rows(compound(a, m))
    # A 3-9: 7 active days, 6 concurrent, 1 unknown: not partial or covered but undetermined
    assert rows[(0, 1)] == (_compound.UNDETERMINED, 7, 6, 1)


def test_an_unknown_day_outside_a_parent_does_not_change_its_class():
    a = point_side(ahw=True, runs_=[(4, 6)], invalid=(13,))        # A no data on day 13 only
    m = point_side(ahw=False, runs_=[(1, 10)])
    rows = parent_rows(compound(a, m))
    assert rows[(0, 1)] == (_compound.CONTAINED, 3, 3, 0)          # 4-6 inside M 1-10
    assert rows[(1, 1)] == (_compound.PARTIAL, 10, 3, 0)           # M 1-10 shares 3 of 10 days
    assert tally(compound(a, m)) == (3, 0, 7, 5, 1, 0)             # only day 13 is unknown


def test_a_day_without_data_on_both_sides_is_unknown():
    a = point_side(ahw=True, runs_=[(2, 4)], invalid=(8,))
    m = point_side(ahw=False, runs_=[(2, 6)], invalid=(8,))       # M needs 5 days to qualify
    result = compound(a, m)
    assert joint_codes(result)[8] == _compound.J_UNKNOWN
    assert tally(result) == (3, 0, 2, 10, 1, 0)           # both 2-4, M alone 5-6, day 8 unknown


def test_a_day_without_data_that_the_atmospheric_event_joined_is_present_and_counted():
    # the mirror of case g: A has no data on day 6 but its event 3-9 joins it (event membership);
    # M is present on 1-12. One phase 3-9 with one missing day, not censored, and A is contained.
    a = point_side(ahw=True, runs_=[(3, 5), (7, 9)], member=[(3, 9)], invalid=(6,))
    m = point_side(ahw=False, runs_=[(1, 12)])
    result = compound(a, m)
    result.check_invariants()
    ds = result.dataset
    assert censoring(result) == ((3,), (9,), [False], [False])
    assert ds["phase_n_missing_days"].values.tolist() == [1]
    assert tally(result) == (7, 0, 5, 4, 0, 0)
    assert parent_rows(result)[(0, 1)][0] == _compound.CONTAINED


def test_a_day_without_data_joined_by_both_events_counts_once_as_missing():
    # both events join day 6, which has no data on either side: the day is present on both
    # sides, so the phase 3-9 is one phase with ONE missing day (days, not invalid sides)
    a = point_side(ahw=True, runs_=[(3, 5), (7, 9)], member=[(3, 9)], invalid=(6,))
    m = point_side(ahw=False, runs_=[(1, 5), (7, 12)], member=[(1, 12)], invalid=(6,))
    result = compound(a, m)
    result.check_invariants()
    assert censoring(result) == ((3,), (9,), [False], [False])
    assert result.dataset["phase_n_missing_days"].values.tolist() == [1]
    assert tally(result) == (7, 0, 5, 4, 0, 0)
