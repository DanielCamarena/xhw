# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Check the overlap table and compound phases on a coupling grid.

The expected values use the analytic area of a latitude-longitude rectangle,
``R^2 * dlon * (sin lat1 - sin lat0)``, implemented independently in ``rect_area``. Day ``k``
is mask index ``k``. The time axis starts on 1999-12-31, with a padding day at index 0.
Cells are described by the coordinates of
their centres; the atmospheric grid (``ahw``, domain ``air_over_ocean``) is the remapped side and
the marine one (``mhw``, ``ocean``) the target grid.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr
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
from xhw._compound import (
    ABSENT,
    CANDIDATE,
    CLASS_MEANINGS,
    J_BOTH,
    J_PENDING,
    J_UNKNOWN,
    PRESENT,
    UNKNOWN,
    CompoundPhase,
    build_compound_phases,
)
from xhw._compound_grid import OverlapTable, build_overlap_table, table_checksum

pytestmark = pytest.mark.filterwarnings("ignore::xhw.XHWDataQualityWarning")

START = "1999-12-31"
ORIGIN = np.datetime64(START, "ns")
ONE_DAY = np.timedelta64(1, "D")
LAST = 12
R = 6371.0
_IDS = itertools.count()


def label(k: int) -> np.datetime64:
    return ORIGIN + k * ONE_DAY


def day(value) -> int:
    return int((np.datetime64(value, "ns").astype("datetime64[D]")
                - np.datetime64(START, "D")) // ONE_DAY)


WINDOW = (label(1), label(LAST))


def rect_area(lat0, lat1, lon0, lon1) -> float:
    """Area (km2) of a latitude-longitude rectangle on the sphere of radius 6371 km."""
    return R ** 2 * math.radians(lon1 - lon0) * (
        math.sin(math.radians(lat1)) - math.sin(math.radians(lat0)))


# the equatorial target cell [-0.125, 0.125]^2 and one of its four quarters
E0 = rect_area(-0.125, 0.125, -0.125, 0.125)
Q = rect_area(0.0, 0.125, 0.0, 0.125)
SW, SE, NW, NE = (-0.125, -0.125), (-0.125, 0.125), (0.125, -0.125), (0.125, 0.125)
A_AXIS = [-0.125, 0.125]


# --- masks on regular latitude-longitude grids ------------------------------------------------


def gside(lats, lons, events, *, ahw, last_day=LAST, invalid=(), outside=(), dims=("y", "x"),
          candidates=None, mode="retrospective", two_d=False, run_id=None,
          bounds=None, min_days=1) -> Fixture:
    """One side on a regular grid with 1-D ``lat`` (along y) and ``lon`` (along x). ``events``
    and ``candidates`` map (lat, lon) of a cell centre to day runs (one event each; candidates
    are unqualified events); ``invalid`` lists ((lat, lon), day) without data; ``outside`` the
    cells outside the domain. ``dims`` is the order of the spatial dimensions of the data.
    A one-cell axis declares CF bounds of 0.25 degrees (its size is otherwise unknown);
    ``bounds=False`` leaves them out. ``min_days`` is the minimum duration of the definition
    (1: the hand-written events may be one day long; qualified events must reach it)."""
    lats, lons = np.asarray(lats, float), np.asarray(lons, float)
    n_days, ny, nx = last_day + 2, lats.size, lons.size

    def where(c):
        return (int(np.flatnonzero(np.isclose(lats, c[0]))[0]),
                int(np.flatnonzero(np.isclose(lons, c[1]))[0]))

    exc = np.zeros((n_days, ny, nx), bool)
    for source in (events, candidates or {}):
        for c, runs in source.items():
            for s, e in runs:
                exc[(slice(s, e + 1), *where(c))] = True
    temp = np.where(exc, 31.0 if ahw else 13.0, 26.0 if ahw else 10.0)
    reason = np.zeros(exc.shape, np.uint8)
    for c, d in invalid:
        iy, ix = where(c)
        temp[d, iy, ix], reason[d, iy, ix] = np.nan, 2
    dom = np.ones((ny, nx), bool)
    for c in outside:
        dom[where(c)] = False
        reason[(slice(None), *where(c))] = 1
    definition = (perkins2013("max", min_duration_days=min_days) if ahw
                  else hobday(min_duration_days=min_days))
    first = np.datetime64(START, "D")
    times = np.arange(first, first + np.timedelta64(n_days, "D")).astype("datetime64[ns]")
    swap = dims == ("x", "y")

    def lay(a):
        return np.transpose(a, (0, 2, 1)) if swap and a.ndim == 3 else (a.T if swap else a)

    coords = ({"lat": (("y", "x"), np.repeat(lats[:, None], nx, 1)),
               "lon": (("y", "x"), np.repeat(lons[None, :], ny, 0))} if two_d
              else {"lat": ("y", lats), "lon": ("x", lons)})
    extra = {}
    if bounds is not False and not two_d:
        for name, axis, dim in (("lat", lats, "y"), ("lon", lons, "x")):
            if axis.size == 1 or bounds:
                extra[f"{name}_bnds"] = ((dim, "bnds"), np.stack((axis - 0.125, axis + 0.125), 1))
                coords[name] = (dim, axis, {"bounds": f"{name}_bnds"})
    ds = mask_dataset(times, ("time", *dims), lay(temp), 30.0 if ahw else 12.0,
                      25.0 if ahw else 10.0, lay(exc), lay(exc.copy()), np.zeros_like(lay(exc)),
                      lay(reason), definition.variable, coords,
                      {"domain_mask": (dims, lay(dom)), **extra})
    spec = grid(support="surface", topology="structured", spatial_dims=dims,
                coords=xhw.CoordRoles(lat="lat", lon="lon"),
                cell_measure=xhw.CellMeasure(kind="unit"),
                domain="air_over_ocean" if ahw else "ocean")
    run = run_id or f"g{next(_IDS)}-{'a' if ahw else 'm'}"
    # monitoring needs a baseline that ends before the window
    causal = ({"reference_period": ("1970-01-01", "1999-12-30")} if mode == "monitoring" else {})
    mask = xhw.XMask.from_dataset(ds, grid=spec, definition=definition,
                                  baseline=ahw_baseline(**causal) if ahw else baseline(**causal),
                                  provenance=provenance(run))
    rows = []
    for qualified, source in ((True, events), (False, candidates or {})):
        for c in sorted(source):
            iy, ix = where(c)
            index = {"y": iy, "x": ix}
            for s, e in source[c]:
                left, right = s == 0, e == n_days - 1
                rows.append(((index[dims[0]], index[dims[1]]), s, e, e - s + 1, e - s + 1, 0,
                             left, right, int(left) + 2 * int(right), qualified, False))
    rows.sort(key=lambda r: (lats[r[0][dims.index("y")]], lons[r[0][dims.index("x")]], r[1]))
    return Fixture(mask, catalog(mask, rows, mode=mode))


def coupling(table, theta=0.5, *, checksum=None, lag=(-10, 10)):
    return xhw.CouplingSpec(
        strategy="mask_first", phenomena=("ahw", "mhw"), spatial_rule="coupling_grid",
        spatial_params=(("grid", checksum or table.checksum), ("remap", "fractional_coverage"),
                        ("binarization_threshold", theta)),
        lag_window_days=lag, membership_basis="event_membership", min_phase_days=1,
        matching="many_to_many")


def run(ahw, mhw, *, theta=0.5, eps=1e-3, table=None, window=WINDOW, min_coverage=None,
        cpl=None, **kw) -> CompoundPhase:
    table = table or build_overlap_table(ahw.mask, mhw.mask, min_coverage=min_coverage)
    return build_compound_phases(
        (ahw.mask, ahw.catalog), (mhw.mask, mhw.catalog), cpl or coupling(table, theta),
        window=window, overlap=table, tolerance=eps, **kw)


def std(a_events, m_events, **kw):
    """The equatorial case: one target cell [-0.125, 0.125]^2 over four atmospheric quarters."""
    a_kw = kw.pop("a_kw", {})
    m_kw = kw.pop("m_kw", {})
    return (gside(A_AXIS, A_AXIS, a_events, ahw=True, **a_kw),
            gside([0.0], [0.0], m_events, ahw=False, **m_kw))


def col(result, name):
    return result.dataset[name].values


def frac(result, unit=0):
    return col(result, "fraction_a")[:, unit]


def phases_of(result):
    ds = result.dataset
    return sorted((int(c), day(s), day(e)) for c, s, e in zip(
        ds["phase_index_cell"].values, ds["phase_start"].values, ds["phase_end"].values))


def comparable(result):
    ds = result.dataset
    return {n: ds[n].values for n in ds.data_vars
            if not n.startswith(("piece_", "cell_index"))}


def assert_same_results(a: CompoundPhase, b: CompoundPhase) -> None:
    left, right = comparable(a), comparable(b)
    assert set(left) == set(right)
    for name in left:
        np.testing.assert_array_equal(left[name], right[name], name)


def parents(result, side):
    """(event id, unit) -> row of the parent table, as a dict of plain values."""
    ds, names = result.dataset, CLASS_MEANINGS.split()
    return {(int(i), int(u)): {
        "active": int(a), "concurrent": int(c), "class": names[int(k)], "container": int(z),
        "n_phases": int(n), "numerator": float(num), "denominator": float(den),
        "fraction_temporal": float(ft), "fraction_area": float(fa), "area": float(area)}
        for s, i, u, a, c, k, z, n, num, den, ft, fa, area in zip(
            ds["parent_side"].values, ds["parent_event_id"].values,
            ds["parent_index_cell"].values, ds["parent_active_days"].values,
            ds["parent_concurrent_days"].values, ds["parent_class"].values,
            ds["parent_container_event_id"].values, ds["parent_n_phases"].values,
            ds["parent_area_time_numerator_km2_day"].values,
            ds["parent_area_time_denominator_km2_day"].values,
            ds["parent_fraction_temporal"].values, ds["parent_fraction_area_time"].values,
            ds["parent_piece_area_km2"].values) if int(s) == side}


# --- three quarters ------------------------------------------------------------------------


@pytest.mark.parametrize("theta, state", [(0.5, PRESENT), (0.75, PRESENT), (1.0, ABSENT)])
def test_t01_three_quarters_active_give_a_fraction_of_three_quarters(theta, state):
    result = run(*std({SW: [(3, 5)], SE: [(3, 5)], NW: [(3, 5)]}, {(0.0, 0.0): [(1, 10)]}),
                 theta=theta)
    result.check_invariants()
    # window days 1..12: days 3-5 are positions 2-4; the four quarters have the same area at
    # the equator, so three of them are 3/4 of the eligible area
    assert frac(result)[2:5] == pytest.approx([0.75] * 3, abs=1e-6)
    assert frac(result)[[0, 1, 5, 11]] == pytest.approx([0.0] * 4)
    assert col(result, "state_a")[2:5, 0].tolist() == [state] * 3
    assert phases_of(result) == ([(0, 3, 5)] if state == PRESENT else [])
    assert float(col(result, "cell_eligible_area_km2")[0]) == pytest.approx(E0, rel=1e-9)


# --- the asymmetry of the halves and the declared tolerance --------------------------------


def lat11(active):
    ahw = gside([-11.125, -10.875], [-0.125, 0.125],
                {(lat, lon): [(3, 5)] for lat, lon in active}, ahw=True)
    mhw = gside([-11.0], [0.0], {(-11.0, 0.0): [(1, 10)]}, ahw=False)
    return ahw, mhw


def test_t02_the_southern_half_at_11_south_is_slightly_smaller():
    south = (math.sin(math.radians(-11.0)) - math.sin(math.radians(-11.125))) / (
        math.sin(math.radians(-10.875)) - math.sin(math.radians(-11.125)))
    assert south == pytest.approx(0.499893, abs=1e-6)
    south_cells = [(-11.125, -0.125), (-11.125, 0.125)]
    north_cells = [(-10.875, -0.125), (-10.875, 0.125)]
    for eps, expected in ((0.0, ABSENT), (1e-3, PRESENT)):
        result = run(*lat11(south_cells), theta=0.5, eps=eps)
        assert frac(result)[3] == pytest.approx(south, abs=1e-6)
        assert col(result, "state_a")[3, 0] == expected
        assert float(result.dataset.attrs["grid_tolerance"]) == eps
    for eps in (0.0, 1e-3):                                       # the northern half: 0.500107
        result = run(*lat11(north_cells), theta=0.5, eps=eps)
        assert frac(result)[3] == pytest.approx(1 - south, abs=1e-6)
        assert col(result, "state_a")[3, 0] == PRESENT


# --- a day without data is unknown, not 3/3 nor 3/4 --------------------------------


def unknown_case():
    ahw = gside(A_AXIS, A_AXIS, {SW: [(3, 5)], SE: [(3, 5)], NW: [(3, 5)]}, ahw=True,
                invalid=[(NE, 4)])
    mhw = gside([0.0], [0.0], {(0.0, 0.0): [(1, 10)]}, ahw=False)
    return ahw, mhw


def test_t03_a_quarter_without_data_makes_the_day_unknown():
    result = run(*unknown_case())
    result.check_invariants()
    assert col(result, "state_a")[2:5, 0].tolist() == [PRESENT, UNKNOWN, PRESENT]
    assert col(result, "state_joint")[2:5, 0].tolist() == [J_BOTH, J_UNKNOWN, J_BOTH]
    assert np.isnan(frac(result)[3]) and frac(result)[2] == pytest.approx(0.75, abs=1e-6)
    assert phases_of(result) == [(0, 3, 3), (0, 5, 5)]           # the unknown day splits them
    ds = result.dataset
    assert ds["phase_right_censored"].values.tolist() == [True, False]
    assert ds["phase_left_censored"].values.tolist() == [False, True]


def test_t15_an_unknown_day_is_outside_the_exact_and_the_evaluable_area():
    result = run(*unknown_case())
    ds = result.dataset
    # 12 window days; day 4 is unknown, so 11 are evaluable and 1 is not. Both (binarized): days
    # 3 and 5 -> 2 E. Exact: only days 3 and 5 have active quarters (3/4 E each) with the sea
    # in an event; the sea present on day 4 does not count (unknown)
    assert float(ds["total_area_time_evaluable_km2_day"]) == pytest.approx(11 * E0, rel=1e-9)
    assert float(ds["total_area_time_not_evaluable_km2_day"]) == pytest.approx(E0, rel=1e-9)
    assert int(ds["total_cell_days_both"]) == 2
    assert float(ds["total_area_days_both_binarized_km2_day"]) == pytest.approx(2 * E0, rel=1e-9)
    assert float(ds["total_area_days_both_exact_km2_day"]) == pytest.approx(1.5 * E0, rel=1e-6)


# --- coverage of the domain ----------------------------------------------------------------


def coverage_case(**kw):
    ahw = gside(A_AXIS, [-0.125, 0.125, 0.375],
                {(-0.125, 0.125): [(3, 5)], (-0.125, 0.375): [(3, 5)]}, ahw=True,
                outside=[(0.125, 0.375)])
    mhw = gside([0.0], [0.0, 0.25], {(0.0, 0.0): [(1, 10)], (0.0, 0.25): [(1, 10)]}, ahw=False)
    return ahw, mhw


def test_t04_a_minimum_coverage_leaves_the_partly_covered_cell_out():
    ahw, mhw = coverage_case()
    everything = build_overlap_table(ahw.mask, mhw.mask)
    full = build_overlap_table(ahw.mask, mhw.mask, min_coverage=1.0)
    everything.check_invariants()
    full.check_invariants()
    assert (everything.n_cells, full.n_cells) == (2, 1)
    assert full.dataset["piece_dst_lon"].values.tolist() == [0.0] * 4
    assert float(full.dataset.attrs["grid_min_coverage"]) == 1.0
    assert everything.dataset.attrs["grid_min_coverage"] == "none"
    coverage = everything.dataset["piece_dst_coverage"].values
    assert sorted(set(np.round(coverage, 9))) == [0.75, 1.0]
    assert int(everything.dataset["piece_in_domain"].sum()) == 7            # 4 + 3 of 4
    assert full.checksum != everything.checksum


def test_t04_the_fraction_of_a_partly_covered_cell_is_over_the_covered_part():
    # unit 1 (lon 0.25) has three eligible quarters; two of them are active: 2/3 > 0.6 (it would
    # be 2/4 < 0.6 over the whole cell). Unit 0 has one active quarter of four
    result = run(*coverage_case(), theta=0.6, eps=0.0)
    result.check_invariants()
    assert col(result, "cell_lon").tolist() == [0.0, 0.25]
    assert col(result, "cell_coverage") == pytest.approx([1.0, 0.75], abs=1e-9)
    assert frac(result, 0)[3] == pytest.approx(0.25, abs=1e-6)
    assert frac(result, 1)[3] == pytest.approx(2 / 3, abs=1e-6)
    assert col(result, "state_a")[3].tolist() == [ABSENT, PRESENT]
    area = col(result, "cell_eligible_area_km2")
    assert area[1] == pytest.approx(0.75 * area[0], rel=1e-9)


# --- conservation of the area ---------------------------------------------------------------


def test_t05_the_pieces_add_up_to_the_cells_and_to_the_intersection_of_the_extents():
    # source extent [-.25,.25]x[-.25,.5]; target extent [-.375,.375]x[-.375,.625]
    src = gside([-0.125, 0.125], [-0.125, 0.125, 0.375], {}, ahw=True)
    dst = gside([-0.25, 0.0, 0.25], [-0.25, 0.0, 0.25, 0.5], {}, ahw=False)
    table = build_overlap_table(src.mask, dst.mask)
    table.check_invariants()
    ds = table.dataset
    area = ds["piece_area_km2"].values
    assert (area > 0).all()
    assert area.sum() == pytest.approx(rect_area(-0.25, 0.25, -0.25, 0.5), rel=1e-9)
    lat, lon = ds["piece_dst_lat"].values, ds["piece_dst_lon"].values
    interior = (lat == 0.0) & (lon == 0.0)                                   # fully inside
    assert area[interior].sum() == pytest.approx(rect_area(-0.125, 0.125, -0.125, 0.125),
                                                 rel=1e-9)
    assert ds["piece_dst_area_km2"].values[interior][0] == pytest.approx(E0, rel=1e-9)
    # the corner cell [.125,.375]x[.375,.625] only overlaps the source on [.125,.25]x[.375,.5]
    corner = (lat == 0.25) & (lon == 0.5)
    assert area[corner].sum() == pytest.approx(rect_area(0.125, 0.25, 0.375, 0.5), rel=1e-9)
    assert ds["piece_dst_coverage"].values[corner][0] == pytest.approx(
        rect_area(0.125, 0.25, 0.375, 0.5) / rect_area(0.125, 0.375, 0.375, 0.625), rel=1e-9)


def test_t05_a_resealed_table_with_a_wrong_area_is_refused():
    src, dst = gside(A_AXIS, A_AXIS, {}, ahw=True), gside([0.0], [0.0], {}, ahw=False)
    good = build_overlap_table(src.mask, dst.mask)
    ds = good.to_dataset()
    ds["piece_area_km2"].values[0] *= 1.001
    ds.attrs["grid_checksum"] = table_checksum(ds)
    with pytest.raises(xhw.InvariantError):
        OverlapTable.from_dataset(ds).check_invariants()
    tampered = good.to_dataset()
    tampered["piece_area_km2"].values[0] *= 1.001          # not resealed: the checksum fails
    with pytest.raises(xhw.InvariantError, match="checksum"):
        OverlapTable.from_dataset(tampered).check_invariants()


# --- exact area against binarized area -----------------------------------------------------


def test_t06_the_exact_area_differs_from_the_binarized_one_by_the_expected_amount():
    # day 3: SW, SE, NW (3/4); day 4: SW (1/4); day 5: SW, SE (1/2); the sea is present on 3-5.
    # theta 0.5 (tolerance 0.001): active on days 3 and 5 -> binarized 2 E over 2 cell-days.
    # Exact: (3/4 + 1/4 + 1/2) E = 1.5 E. Evaluable: 12 E (every day), not evaluable: 0
    result = run(*std({SW: [(3, 5)], SE: [(3, 3), (5, 5)], NW: [(3, 3)]}, {(0.0, 0.0): [(3, 5)]}))
    result.check_invariants()
    ds = result.dataset
    assert phases_of(result) == [(0, 3, 3), (0, 5, 5)]
    assert int(ds["total_cell_days_both"]) == 2
    assert float(ds["total_area_days_both_binarized_km2_day"]) == pytest.approx(2 * E0, rel=1e-9)
    assert float(ds["total_area_days_both_exact_km2_day"]) == pytest.approx(1.5 * E0, rel=1e-6)
    assert float(ds["total_area_time_evaluable_km2_day"]) == pytest.approx(12 * E0, rel=1e-9)
    assert float(ds["total_area_time_not_evaluable_km2_day"]) == 0.0
    assert ds["total_area_days_both_exact_km2_day"].attrs["units"] == "km2 day"


# --- two source events in one phase --------------------------------------------------------

T7_A = {SW: [(3, 5)], SE: [(4, 7)], NW: [(9, 10)]}
T7_M = {(0.0, 0.0): [(1, 10)]}


def test_t07_a_phase_is_related_to_every_source_event_active_in_it():
    result = run(*std(T7_A, T7_M), theta=0.25)
    result.check_invariants()
    ds = result.dataset
    # f: day 3 SW 1/4; days 4-5 SW+SE 1/2; days 6-7 SE 1/4; day 8 none; days 9-10 NW 1/4
    assert phases_of(result) == [(0, 3, 7), (0, 9, 10)]
    rel = list(zip(ds["relation_phase"].values.tolist(), ds["relation_event_id_a"].values.tolist(),
                   ds["relation_event_id_m"].values.tolist()))
    # events by (lat, lon): SW = 1, SE = 2, NW = 3; the NW event does not touch phase 1
    assert rel == [(1, 1, 1), (1, 2, 1), (2, 3, 1)]
    assert ds["relation_concurrent_days"].values.tolist() == [3, 4, 2]
    assert ds["relation_lag_start_days"].values.tolist() == [-2, -3, -8]      # start_M = 1
    assert ds["relation_piece_area_km2"].values == pytest.approx([Q] * 3, rel=1e-9)
    assert ds["relation_area_time_km2_day"].values == pytest.approx(
        [3 * Q, 4 * Q, 2 * Q], rel=1e-9)
    rows = parents(result, 0)
    assert rows[(1, 0)]["class"] == "contained" and rows[(1, 0)]["container"] == 1
    assert [rows[(i, 0)]["n_phases"] for i in (1, 2, 3)] == [1, 1, 1]
    sea = parents(result, 1)[(1, 0)]
    assert (sea["active"], sea["concurrent"], sea["n_phases"]) == (10, 7, 2)   # two phases


def test_a_source_event_inside_a_marine_one_is_partial_if_the_cell_misses_some_of_its_days():
    # SW active 3-6, SE 4-5, theta 0.5: the cell reaches 1/2 only
    # on days 4-5. The SW event lies inside the marine event 1-10, but two of its four days are not
    # 'both': partial, since containment requires every active day to be concurrent.
    result = run(*std({SW: [(3, 6)], SE: [(4, 5)]}, {(0.0, 0.0): [(1, 10)]}), theta=0.5)
    result.check_invariants()
    sw = parents(result, 0)[(1, 0)]
    assert (sw["active"], sw["concurrent"], sw["class"], sw["container"]) == (4, 2, "partial", 0)


def test_check_invariants_refuses_a_contained_parent_with_non_concurrent_days():
    result = run(*std({SW: [(3, 6)], SE: [(4, 5)]}, {(0.0, 0.0): [(1, 10)]}), theta=0.5)
    ds = result.to_dataset().copy(deep=True)
    names = CLASS_MEANINGS.split()
    row = int(np.flatnonzero((ds["parent_side"].values == 0)
                             & (ds["parent_event_id"].values == 1))[0])
    ds["parent_class"].values[row] = names.index("contained")
    ds["parent_container_event_id"].values[row] = 1
    with pytest.raises(xhw.InvariantError, match="contained parent with non-concurrent days"):
        CompoundPhase.from_dataset(ds).check_invariants()


def test_a_marine_event_is_never_contained_in_one_of_several_source_events():
    # SW and SE both active 1-10 and both contain the
    # marine event 3-6; the cell is 'both' on its four days only because two quarters add up to
    # theta 0.5. The other side of a target cell is an area aggregate of source events, so the
    # marine parent is covered, not contained in either of them.
    result = run(*std({SW: [(1, 10)], SE: [(1, 10)]}, {(0.0, 0.0): [(3, 6)]}), theta=0.5)
    result.check_invariants()
    sea = parents(result, 1)[(1, 0)]
    assert (sea["active"], sea["concurrent"], sea["class"], sea["container"]) == (
        4, 4, "covered", 0)


# --- geometries that are not admitted ------------------------------------------------------


def test_t08_an_irregular_latitude_step_is_refused():
    src = gside([0.0, 0.25, 0.6], [-0.125, 0.125], {}, ahw=True)
    dst = gside([0.0], [0.0], {}, ahw=False)
    with pytest.raises(xhw.ValidationError, match="equally spaced"):
        build_overlap_table(src.mask, dst.mask)


def test_t08_two_dimensional_coordinates_are_refused():
    src = gside(A_AXIS, A_AXIS, {}, ahw=True, two_d=True)
    dst = gside([0.0], [0.0], {}, ahw=False)
    with pytest.raises(xhw.ValidationError, match="1-D"):
        build_overlap_table(src.mask, dst.mask)
    with pytest.raises(xhw.ValidationError, match="1-D"):
        build_overlap_table(dst.mask, src.mask)


def test_t08_longitudes_of_two_conventions_are_refused_not_converted():
    src = gside([-0.125, 0.125], [359.5, 359.75], {}, ahw=True)           # 0..360
    dst = gside([0.0], [-0.25, 0.0], {}, ahw=False)                        # -180..180
    with pytest.raises(xhw.ValidationError, match="longitude convention"):
        build_overlap_table(src.mask, dst.mask)


def test_t08_a_single_cell_axis_needs_declared_bounds():
    src = gside([0.0], [-0.125, 0.125], {}, ahw=True, bounds=False)
    dst = gside([0.0], [0.0], {}, ahw=False)
    with pytest.raises(xhw.ValidationError, match="bounds"):
        build_overlap_table(src.mask, dst.mask)


# --- identical grids reduce to same_support ------------------------------------------------

SAME = [-0.125, 0.125]
T9_A = {SW: [(3, 6)], SE: [(4, 8)], NW: [(2, 3)], NE: [(5, 9)]}
T9_M = {SW: [(1, 5)], SE: [(7, 10)], NW: [(2, 3)], NE: [(1, 12)]}
PHASE_COLUMNS = ("phase_number", "phase_start", "phase_end", "phase_duration_days",
                 "phase_n_missing_days", "phase_left_censored", "phase_right_censored",
                 "phase_status")
RELATION_COLUMNS = ("relation_phase", "relation_event_id_a", "relation_event_id_m",
                    "relation_start_a", "relation_start_m", "relation_lag_start_days",
                    "relation_lag_in_window", "relation_lag_uncertain", "relation_status",
                    "relation_days_from_parent_start_a", "relation_days_from_parent_start_m",
                    "relation_peak_position_a", "relation_peak_position_m")
PARENT_COLUMNS = ("parent_side", "parent_event_id", "parent_start", "parent_end",
                  "parent_active_days", "parent_concurrent_days", "parent_n_unknown_days",
                  "parent_n_pending_days", "parent_n_phases", "parent_censored",
                  "parent_qualified", "parent_class", "parent_container_event_id")


def test_t09_two_identical_grids_give_the_result_of_same_support():
    ahw = gside(SAME, SAME, T9_A, ahw=True, invalid=[(NE, 11)])
    mhw = gside(SAME, SAME, T9_M, ahw=False, invalid=[(SE, 6)])
    table = build_overlap_table(ahw.mask, mhw.mask)
    assert table.n_pieces == table.n_cells == 4                 # one piece of coverage 1 per cell
    assert np.all(np.round(table.dataset["piece_dst_coverage"].values, 12) == 1.0)
    got = run(ahw, mhw, theta=1.0, eps=0.0, table=table)
    got.check_invariants()
    base = build_compound_phases(
        (ahw.mask, ahw.catalog), (mhw.mask, mhw.catalog), xhw.CouplingSpec(
            strategy="mask_first", phenomena=("ahw", "mhw"), spatial_rule="same_support",
            spatial_params=(), lag_window_days=(-10, 10), membership_basis="event_membership",
            min_phase_days=1, matching="many_to_many"), window=WINDOW)
    # same_support is over (time, y, x); the units of the grid are the cells in (lat, lon) order
    ds_g, ds_s = got.dataset, base.dataset
    for name in ("state_a", "state_m", "state_joint", "phase_id"):
        np.testing.assert_array_equal(ds_g[name].values.reshape(LAST, -1),
                                      ds_s[name].values.reshape(LAST, -1), name)
    for name in ("n_days_both", "n_days_only_a", "n_days_only_m", "n_days_neither",
                 "n_days_unknown", "n_days_pending"):
        np.testing.assert_array_equal(ds_g[name].values.reshape(-1), ds_s[name].values.reshape(-1))
    for name in (*PHASE_COLUMNS, *RELATION_COLUMNS, *PARENT_COLUMNS):
        np.testing.assert_array_equal(ds_g[name].values, ds_s[name].values, name)
    flat = (ds_s["phase_index_y"].values * 2 + ds_s["phase_index_x"].values)
    np.testing.assert_array_equal(ds_g["phase_index_cell"].values, flat)
    # the fraction is the state itself: 1 where present, 0 where absent, NaN where unknown
    state, fraction = ds_g["state_a"].values, ds_g["fraction_a"].values
    np.testing.assert_array_equal(fraction == 1.0, state == PRESENT)
    np.testing.assert_array_equal(np.isnan(fraction), state == UNKNOWN)
    assert J_UNKNOWN in set(ds_g["state_joint"].values.reshape(-1).tolist())


# --- monitoring ---------------------------------------------------------------------------


def test_t10_a_candidate_quarter_that_decides_the_threshold_is_pending():
    # mask days 0-13, whole axis. SW and SE are qualified 8-13; NW is an unqualified candidate on
    # 12-13; the sea is present 8-13. theta 0.75, tolerance 0.001: confirmed 1/2 < 0.749 and with
    # the candidate 3/4 >= 0.749 -> pending on days 12-13; days 8-11 are a known absence
    ahw = gside(A_AXIS, A_AXIS, {SW: [(8, 13)], SE: [(8, 13)]}, ahw=True,
                candidates={NW: [(12, 13)]}, mode="monitoring", min_days=3)
    mhw = gside([0.0], [0.0], {(0.0, 0.0): [(8, 13)]}, ahw=False, mode="monitoring", min_days=3)
    result = run(ahw, mhw, theta=0.75, window=None)
    result.check_invariants()
    ds = result.dataset
    assert ds["state_a"].values[8:14, 0].tolist() == [ABSENT] * 4 + [CANDIDATE] * 2
    assert ds["state_joint"].values[8:14, 0].tolist() == [3] * 4 + [J_PENDING] * 2   # only_m
    assert ds["fraction_a"].values[[8, 12], 0] == pytest.approx([0.5, 0.5], abs=1e-6)
    assert phases_of(result) == []
    # pending days are not evaluable: 14 window days, 2 pending
    assert float(ds["total_area_time_not_evaluable_km2_day"]) == pytest.approx(2 * E0, rel=1e-9)
    assert float(ds["total_area_time_evaluable_km2_day"]) == pytest.approx(12 * E0, rel=1e-9)


# --- the order of the grids does not matter ---------------------------------------

T13_A_LATS, T13_M_LATS = [-0.125, 0.125, 0.375], [0.0, 0.25]
T13_A = {(-0.125, -0.125): [(3, 5)], (0.125, 0.125): [(4, 7)], (0.375, -0.125): [(9, 10)]}
T13_M = {(0.0, 0.0): [(1, 10)], (0.25, 0.0): [(2, 12)]}


def t13(*, a_lats=T13_A_LATS, m_lats=T13_M_LATS, dims=("y", "x")):
    return (gside(a_lats, A_AXIS, T13_A, ahw=True, dims=dims),
            gside(m_lats, [0.0], T13_M, ahw=False, dims=dims))


def test_t11_swapping_the_order_of_the_spatial_dimensions_changes_nothing():
    base = run(*t13(), theta=0.25)
    swapped_masks = t13(dims=("x", "y"))
    swapped = run(*swapped_masks, theta=0.25)
    assert (build_overlap_table(*[f.mask for f in swapped_masks]).checksum
            == build_overlap_table(*[f.mask for f in t13()]).checksum)
    swapped.check_invariants()
    assert_same_results(base, swapped)


@pytest.mark.parametrize("a_lats, m_lats", [
    (T13_A_LATS[::-1], T13_M_LATS), (T13_A_LATS, T13_M_LATS[::-1]),
    (T13_A_LATS[::-1], T13_M_LATS[::-1])])
def test_t13_latitudes_in_the_opposite_order_give_the_same_table_and_result(a_lats, m_lats):
    base_masks, other_masks = t13(), t13(a_lats=a_lats, m_lats=m_lats)
    base_table = build_overlap_table(*[f.mask for f in base_masks])
    other_table = build_overlap_table(*[f.mask for f in other_masks])
    assert other_table.checksum == base_table.checksum
    assert (other_table.dataset["piece_area_km2"].values > 0).all()
    np.testing.assert_array_equal(other_table.dataset["piece_area_km2"].values,
                                  base_table.dataset["piece_area_km2"].values)
    other_table.check_invariants()
    result = run(*other_masks, theta=0.25)
    result.check_invariants()
    assert_same_results(run(*base_masks, theta=0.25), result)


# --- a parent that serves two target cells -------------------------------------------------


def two_cells_case():
    ahw = gside(A_AXIS, [-0.125, 0.125, 0.375], {(-0.125, 0.125): [(3, 5)]}, ahw=True)
    mhw = gside([0.0], [0.0, 0.25], {(0.0, 0.0): [(1, 4)], (0.0, 0.25): [(4, 8)]}, ahw=False)
    return ahw, mhw


def test_t12_a_source_event_in_two_target_cells_keeps_one_instance_per_cell():
    result = run(*two_cells_case(), theta=0.25)
    result.check_invariants()
    ds = result.dataset
    # the event X (cell [0,.25]x[-.25,0], days 3-5) gives 1/4 of each target cell. Unit 0 has
    # the sea on days 1-4 -> both on 3-4; unit 1 the sea on 4-8 -> both on 4-5
    assert phases_of(result) == [(0, 3, 4), (1, 4, 5)]
    assert ds["relation_concurrent_days"].values.tolist() == [2, 2]
    sources_a = parents(result, 0)
    piece = rect_area(-0.125, 0.0, 0.0, 0.125)                 # X inside unit 0
    piece_1 = rect_area(-0.125, 0.0, 0.125, 0.25)              # X inside unit 1
    cell_x = rect_area(-0.25, 0.0, 0.0, 0.25)
    for unit, area in ((0, piece), (1, piece_1)):
        row = sources_a[(1, unit)]
        assert (row["active"], row["concurrent"], row["class"], row["n_phases"]) == (
            3, 2, "partial", 1)
        assert row["area"] == pytest.approx(area, rel=1e-9)
        assert row["numerator"] == pytest.approx(2 * area, rel=1e-9)
        assert row["denominator"] == pytest.approx(3 * cell_x, rel=1e-9)
        assert row["fraction_temporal"] == pytest.approx(2 / 3)
        assert row["fraction_area"] == pytest.approx(2 * area / (3 * cell_x), rel=1e-9)
    assert sources_a[(1, 0)]["fraction_area"] == pytest.approx(1 / 6, abs=1e-4)   # a piece is 1/4
    # the summary of the source event: the union of its days, not the sum of the two cells
    side = ds["source_side"].values == 0
    assert ds["source_n_cells"].values[side].tolist() == [2]
    assert ds["source_active_days"].values[side].tolist() == [3]
    assert ds["source_concurrent_days"].values[side].tolist() == [3]     # {3,4} U {4,5}, not 4
    sea = parents(result, 1)
    assert (sea[(1, 0)]["active"], sea[(1, 0)]["concurrent"]) == (4, 2)
    assert (sea[(2, 1)]["active"], sea[(2, 1)]["concurrent"]) == (5, 2)
    cell_area = rect_area(-0.125, 0.125, -0.125, 0.125)
    assert float(ds["total_area_days_both_binarized_km2_day"]) == pytest.approx(
        4 * cell_area, rel=1e-9)
    assert int(ds["total_cell_days_both"]) == 4
    # exact: X is active on 3-5 and each unit has 1/4 of its area active while the sea is there
    assert float(ds["total_area_days_both_exact_km2_day"]) == pytest.approx(
        2 * piece + 2 * piece_1, rel=1e-6)


# --- the declared day shift ----------------------------------------------------------------


ALL4 = (SW, SE, NW, NE)


def shifted(a_runs, m_runs, **kw):
    ahw = gside(A_AXIS, A_AXIS, {c: a_runs for c in ALL4}, ahw=True, last_day=14)
    mhw = gside([0.0], [0.0], {(0.0, 0.0): m_runs}, ahw=False, last_day=14)
    return run(ahw, mhw, window=None, **kw)


def lags(result):
    ds = result.dataset
    return (set(ds["relation_lag_start_days"].values.tolist()),
            set(ds["relation_lag_start_aligned_days"].values.tolist()))


def test_t14_shift_plus_one_with_remapped_cells_follows_the_stage_2_contract():
    plain = shifted([(10, 14)], [(11, 15)])
    assert phases_of(plain) == [(0, 11, 14)] and lags(plain) == ({1}, {1})
    assert plain.dataset.sizes["relation"] == 4                  # one per source event
    result = shifted([(10, 14)], [(11, 15)], day_shift=1)
    result.check_invariants()
    ds = result.dataset
    assert phases_of(result) == [(0, 10, 14)]
    assert ds["phase_right_censored"].values.tolist() == [True]
    assert lags(result) == ({1}, {0})                            # original lag; aligned = lag - k
    assert (day(result.window_start), day(result.window_end)) == (0, 14)
    assert ds.attrs["day_shift_days"] == 1 and ds["time_stamp_m"].values[0] == label(1)


def test_t14_shift_minus_one_trims_the_first_day_and_censors_on_the_left():
    plain = shifted([(1, 5)], [(0, 4)])
    assert phases_of(plain) == [(0, 1, 4)]
    result = shifted([(1, 5)], [(0, 4)], day_shift=-1)
    result.check_invariants()
    assert phases_of(result) == [(0, 1, 5)]
    assert result.dataset["phase_left_censored"].values.tolist() == [True]
    assert lags(result) == ({-1}, {0})
    assert (day(result.window_start), day(result.window_end)) == (1, 15)


# --- declared options, rejections and consistency -----------------------------------------------


def test_the_tolerance_is_required_and_must_lie_in_zero_threshold():
    ahw, mhw = std(T7_A, T7_M)
    table = build_overlap_table(ahw.mask, mhw.mask)
    base = dict(window=WINDOW, overlap=table)
    pair = ((ahw.mask, ahw.catalog), (mhw.mask, mhw.catalog))
    with pytest.raises(xhw.ValidationError, match="tolerance"):
        build_compound_phases(*pair, coupling(table), **base)
    for eps in (-0.1, 0.5, 0.75):
        with pytest.raises(xhw.ValidationError, match="tolerance"):
            build_compound_phases(*pair, coupling(table), tolerance=eps, **base)


def test_the_coupling_needs_its_overlap_table_and_the_checksum_must_match():
    ahw, mhw = std(T7_A, T7_M)
    table = build_overlap_table(ahw.mask, mhw.mask)
    pair = ((ahw.mask, ahw.catalog), (mhw.mask, mhw.catalog))
    with pytest.raises(xhw.ValidationError, match="OverlapTable"):
        build_compound_phases(*pair, coupling(table), window=WINDOW, tolerance=1e-3)
    with pytest.raises(xhw.ValidationError, match="grid"):
        run(ahw, mhw, table=table, cpl=coupling(table, checksum="sha256:" + "0" * 64))


def test_a_table_of_other_grids_is_refused_by_its_coordinates():
    ahw, mhw = std(T7_A, T7_M)
    table = build_overlap_table(ahw.mask, mhw.mask)
    moved = gside([0.01], [0.0], {(0.01, 0.0): [(1, 10)]}, ahw=False)
    with pytest.raises(xhw.ValidationError, match="other grids"):
        run(ahw, moved, table=table)


def test_the_atmospheric_domain_must_be_air_over_ocean():
    ahw, mhw = std(T7_A, T7_M)
    table = build_overlap_table(ahw.mask, mhw.mask)
    ocean_a = xhw.XMask.from_dataset(
        ahw.mask.dataset, grid=replace(ahw.mask.grid, domain="air_over_land"),
        definition=ahw.mask.definition, baseline=ahw.mask.baseline,
        provenance=ahw.mask.provenance)
    with pytest.raises(xhw.ValidationError, match="air_over_ocean"):
        build_compound_phases((ocean_a, ahw.catalog), (mhw.mask, mhw.catalog),
                              coupling(table), window=WINDOW, overlap=table, tolerance=1e-3)


def test_same_support_does_not_take_an_overlap_table():
    ahw, mhw = std(T7_A, T7_M)
    table = build_overlap_table(ahw.mask, mhw.mask)
    base = xhw.CouplingSpec(
        strategy="mask_first", phenomena=("ahw", "mhw"), spatial_rule="same_support",
        spatial_params=(), lag_window_days=(-10, 10), membership_basis="event_membership",
        min_phase_days=1, matching="many_to_many")
    with pytest.raises(xhw.ValidationError, match="coupling_grid"):
        build_compound_phases((ahw.mask, ahw.catalog), (mhw.mask, mhw.catalog), base,
                              window=WINDOW, overlap=table)


def test_the_options_are_attributes_and_do_not_change_the_coupling_id():
    ahw, mhw = std(T7_A, T7_M)
    table = build_overlap_table(ahw.mask, mhw.mask)
    one = run(ahw, mhw, table=table, theta=0.25, eps=1e-3)
    two = run(ahw, mhw, table=table, theta=0.25, eps=0.0)
    assert one.coupling.spec_id == two.coupling.spec_id
    attrs = one.dataset.attrs
    assert attrs["grid_tolerance"] == 1e-3 and attrs["grid_binarization_threshold"] == 0.25
    assert attrs["grid_checksum"] == table.checksum and attrs["grid_min_coverage"] == "none"
    assert (attrs["grid_remapped_side"], attrs["grid_target_side"]) == ("atmospheric", "marine")
    assert one.dataset["fraction_a"].dtype == np.float32


# --- bands of target cells --------------------------------------------------------------------


def band_case(mode="retrospective"):
    """Six target cells of 0.5 degrees under a 0.25-degree source grid shifted by a half cell,
    so the source cells on lat 0 and lon 0 / 0.5 straddle two or four target cells; with a day
    without data on each side and, in monitoring, a candidate at the end of the window."""
    a_lats, a_lons = [-0.5, -0.25, 0.0, 0.25, 0.5], [-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]
    a_events = {(0.0, 0.0): [(2, 6)], (0.0, 0.5): [(3, 9)], (-0.25, 0.25): [(1, 4), (7, 10)],
                (0.25, 0.75): [(5, 11)], (0.5, -0.5): [(2, 4)], (-0.5, 1.0): [(8, 12)],
                (0.25, 0.0): [(4, 8)]}
    m_events = {(-0.25, -0.25): [(1, 6)], (-0.25, 0.25): [(2, 10)], (0.25, 0.25): [(4, 12)],
                (0.25, 0.75): [(3, 8)], (-0.25, 0.75): [(6, 12)], (0.25, -0.25): [(2, 5)]}
    # monitoring: events of at least 3 days, a 2-day candidate open at the end of the axis
    kw = ({"mode": mode, "min_days": 3, "candidates": {(0.0, 0.0): [(12, 13)]}}
          if mode == "monitoring" else {})
    ahw = gside(a_lats, a_lons, a_events, ahw=True, invalid=[((0.25, 0.25), 5)], **kw)
    kw.pop("candidates", None)
    mhw = gside([-0.25, 0.25], [-0.25, 0.25, 0.75], m_events, ahw=False,
                invalid=[((0.25, 0.75), 7)], **kw)
    return ahw, mhw


# A band wider than the grid is covered by tile_cells=50: the two-cell case runs only 1, 2, 50.
BAND_CASES = [
    *(("two_cells", {}, n) for n in (1, 2, 50)),
    *((case, kw, n)
      for case, kw in (("bands", {}), ("bands", {"day_shift": 1}), ("bands", {"day_shift": -1}),
                       ("monitoring", {"window": None}))
      for n in (1, 2, 4, 5, 6, 50)),
]


@pytest.mark.parametrize("case, kw, tile_cells", BAND_CASES)
def test_bands_of_any_width_give_the_result_of_a_single_band(case, kw, tile_cells):
    ahw, mhw = (two_cells_case() if case == "two_cells"
                else band_case("monitoring" if case == "monitoring" else "retrospective"))
    table = build_overlap_table(ahw.mask, mhw.mask)
    whole = run(ahw, mhw, theta=0.25, table=table, **kw)
    assert tile_cells == 50 or tile_cells <= whole.dataset.sizes["cell"]
    tiled = run(ahw, mhw, theta=0.25, table=table, tile_cells=tile_cells, **kw)
    tiled.check_invariants()
    assert whole.dataset.sizes["phase"] > 0 and whole.dataset.sizes["source"] > 0
    xr.testing.assert_identical(tiled.dataset, whole.dataset)


def test_a_source_event_split_between_bands_counts_the_union_of_its_days():
    # X reaches units 0 and 1, concurrent on {3,4} and {4,5}; with one band
    # per unit each band sees 2 days, and the result keeps the union, 3, not the sum, 4
    result = run(*two_cells_case(), theta=0.25, tile_cells=1)
    result.check_invariants()
    ds = result.dataset
    side = ds["source_side"].values == 0
    assert [row["concurrent"] for row in parents(result, 0).values()] == [2, 2]
    assert ds["source_n_cells"].values[side].tolist() == [2]
    assert ds["source_concurrent_days"].values[side].tolist() == [3]


def test_the_band_width_is_an_execution_option_noted_in_the_provenance_only():
    ahw, mhw = band_case()
    table = build_overlap_table(ahw.mask, mhw.mask)
    whole = run(ahw, mhw, theta=0.25, table=table)
    tiled = run(ahw, mhw, theta=0.25, table=table, tile_cells=2)
    assert tiled.coupling.spec_id == whole.coupling.spec_id
    assert tiled.dataset.attrs == whole.dataset.attrs

    def step(result):
        return dict(result.provenance.steps[0].params)

    assert step(tiled)["grid_tile_cells"] == 2 and "grid_tile_cells" not in step(whole)


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "2"])
def test_a_band_width_that_is_not_a_positive_integer_is_refused(value):
    ahw, mhw = band_case()
    with pytest.raises(xhw.ValidationError, match="tile_cells"):
        run(ahw, mhw, tile_cells=value)


def test_bands_belong_to_the_coupling_grid_rule():
    ahw, mhw = std(T7_A, T7_M)
    base = xhw.CouplingSpec(
        strategy="mask_first", phenomena=("ahw", "mhw"), spatial_rule="same_support",
        spatial_params=(), lag_window_days=(-10, 10), membership_basis="event_membership",
        min_phase_days=1, matching="many_to_many")
    with pytest.raises(xhw.ValidationError, match="tile_cells"):
        build_compound_phases((ahw.mask, ahw.catalog), (mhw.mask, mhw.catalog), base,
                              window=WINDOW, tile_cells=1)


# --- round trip and invariants ------------------------------------------------------------------


def full_result():
    return run(*std(T7_A, T7_M), theta=0.25)


def same(back: CompoundPhase, result: CompoundPhase) -> None:
    assert back.coupling == result.coupling and back.window_start == result.window_start
    assert back.overlap.checksum == result.overlap.checksum
    assert set(back.dataset.data_vars) == set(result.dataset.data_vars)
    for name in result.dataset.data_vars:
        np.testing.assert_array_equal(back.dataset[name].values, result.dataset[name].values, name)
    for key in ("grid_tolerance", "grid_binarization_threshold", "time_matching"):
        assert back.dataset.attrs[key] == result.dataset.attrs[key]


def test_round_trip_through_a_dataset_and_through_netcdf(tmp_path):
    result = full_result()
    back = CompoundPhase.from_dataset(result.to_dataset())
    back.check_invariants()
    back.overlap.check_invariants()
    same(back, result)
    path = tmp_path / "grid.nc"
    result.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf") as opened:
        again = CompoundPhase.from_dataset(opened.load())
    again.check_invariants()
    same(again, result)


def test_the_table_round_trips_with_its_checksum():
    ahw, mhw = std(T7_A, T7_M)
    table = build_overlap_table(ahw.mask, mhw.mask)
    back = OverlapTable.from_dataset(table.to_dataset())
    back.check_invariants()
    assert back.checksum == table.checksum == table_checksum(table.to_dataset())


def test_a_timedelta_identifier_is_refused():
    """Only the day counts of a CompoundPhase or CouplingGraph are read back from timedeltas;
    a table column read as a timedelta is not an int64 column."""
    ahw, mhw = std(T7_A, T7_M)
    ds = build_overlap_table(ahw.mask, mhw.mask).to_dataset()
    ds["piece_id"] = (ds["piece_id"].dims, ds["piece_id"].values.astype("timedelta64[D]"))
    with pytest.raises(xhw.SchemaError, match="piece_id"):
        OverlapTable.from_dataset(ds)


# --- schema version of the table ---------------------------------------------------


def unmarked(ds):
    ds = ds.copy(deep=True)
    del ds.attrs["grid_schema_version"]
    return ds


def test_the_overlap_table_carries_its_schema_version_outside_the_checksum():
    table = full_result().overlap
    ds = table.to_dataset()
    assert ds.attrs["grid_schema_version"] == "0.1"
    assert table_checksum(unmarked(ds)) == table_checksum(ds) == table.checksum


def test_an_unmarked_overlap_table_is_read_as_0_1_only_if_its_checksum_matches():
    ds = unmarked(full_result().overlap.to_dataset())
    assert OverlapTable.from_dataset(ds).dataset.attrs["grid_schema_version"] == "0.1"
    ds["piece_area_km2"].values[0] *= 1.001
    with pytest.raises(xhw.SchemaError, match="grid_schema_version"):
        OverlapTable.from_dataset(ds)


def test_another_major_version_of_the_overlap_table_is_refused():
    ds = full_result().overlap.to_dataset()
    ds.attrs["grid_schema_version"] = "1.0"
    with pytest.raises(xhw.SchemaError, match="incompatible"):
        OverlapTable.from_dataset(ds)
    ds.attrs["grid_schema_version"] = "0.9"
    with pytest.warns(xhw.XHWSchemaWarning, match="newer"):
        OverlapTable.from_dataset(ds).check_invariants()
    ds.attrs["grid_schema_version"] = None
    with pytest.raises(xhw.SchemaError, match="MAJOR.MINOR"):
        OverlapTable.from_dataset(ds)


def test_a_grid_result_written_before_0_2_2_is_read_and_gets_the_table_version():
    result = full_result()
    back = CompoundPhase.from_dataset(unmarked(result.to_dataset()))
    back.check_invariants()
    assert back.dataset.attrs["grid_schema_version"] == "0.1"
    same(back, result)


def broken(edit):
    ds = full_result().to_dataset().copy(deep=True)
    return CompoundPhase.from_dataset(edit(ds))


def bump(name, amount):
    def edit(ds):
        ds[name] = ds[name].copy(data=ds[name].values + amount)
        return ds
    return edit


def fill(name, value):
    def edit(ds):
        ds[name] = ds[name].copy(data=np.full_like(ds[name].values, value))
        return ds
    return edit


def set_attr(name, value):
    def edit(ds):
        ds.attrs[name] = value
        return ds
    return edit


@pytest.mark.parametrize("edit, message", [
    (bump("n_days_both", 1), "n_days_both"),
    (set_attr("grid_checksum", "sha256:" + "0" * 64), "checksum"),
    (bump("fraction_a", 0.3), "fraction_a"),
    (bump("total_area_days_both_exact_km2_day", 1.0), "total_area_days_both_exact"),
    (bump("total_area_time_not_evaluable_km2_day", 1.0), "total_area_time_not_evaluable"),
    (bump("total_cell_days_both", 1), "total_cell_days_both"),
    (bump("parent_fraction_temporal", 0.1), "parent_fraction_temporal"),
    (set_attr("grid_tolerance", 0.9), "tolerance"),
    # the source summary (one row per side and event) against its parent rows
    (bump("source_n_cells", 1), "source_n_cells"),
    (bump("source_active_days", 1), "source_active_days"),
    (bump("source_concurrent_days", 99), "source_concurrent_days outside the bounds"),
    (fill("source_concurrent_days", -1), "source_concurrent_days outside the bounds"),
])
def test_check_invariants_fails_on_a_manipulated_grid_result(edit, message):
    with pytest.raises(xhw.InvariantError, match=message):
        broken(edit).check_invariants()


def test_check_invariants_passes_on_the_untouched_result():
    full_result().check_invariants()
