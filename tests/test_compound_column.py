# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Column projection of a volume MHW against a surface AHW.

The hand-written expectations use an MHW born at the surface that sinks over five days
(d1..d5 = days 1..5 of a 7-day axis),
an AHW on d1-d3, layers 0-5, 5-15, 15-30 and 30-40 m with the floor at 40 m (a fifth layer, 40-50
m, is outside the domain) and the range [0, 50]: effective thicknesses 5, 10, 15 and 10 m, coverage
0.8. A second column has only its first layer inside the domain (coverage 0.1, never evaluated).
Volumes and areas are written as multiples of the cell area A read from the input.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import xarray as xr
from _fixtures import ahw_baseline, hobday, perkins2013, provenance
from _object_fixtures import make_mask, make_volume_mask

import xhw
from xhw._compound import (
    CLASS_MEANINGS,
    ELIGIBLE,
    J_UNKNOWN,
    OUTSIDE,
    CompoundPhase,
    build_compound_phases,
)
from xhw._compound_grid import build_overlap_table

T = 7
DZ = (5.0, 10.0, 15.0, 10.0, 10.0)
DEPTH = (2.5, 10.0, 22.5, 35.0, 45.0)
#: layer -> (first, last) day of its voxel event in column 0 (the sinking MHW)
LAYERS = {0: (1, 3), 1: (2, 4), 2: (3, 5), 3: (4, 5)}
AHW_DAYS = (1, 3)
#: same day definition and gap rule on both sides, so no warning is expected
DAY = "offset:-05:00"
CLASS = {name: k for k, name in enumerate(CLASS_MEANINGS.split())}


#: layer edges written by hand: 0, 5, 15, 30, 40, 50 m (the CF bounds the column requires)
EDGES = (0.0, 5.0, 15.0, 30.0, 40.0, 50.0)


def volume_mask(unknown=(), bounds=True):
    exc = np.zeros((T, 5, 1, 2), bool)
    for layer, (s, e) in LAYERS.items():
        exc[s:e + 1, layer, 0, 0] = True
    exc[1:6, 0, 0, 1] = True                     # column 1: only its first layer exists
    domain = np.ones((5, 1, 2), bool)
    domain[4, 0, 0] = False                      # column 0: floor at 40 m
    domain[1:, 0, 1] = False                     # column 1: floor at 5 m
    mask = make_volume_mask(exc, dz=DZ, depth=DEPTH, domain=domain,
                            definition=hobday(min_duration_days=1, max_gap_days=0,
                                              day_definition=DAY))
    if not unknown and not bounds:
        return mask
    ds = mask.dataset.copy(deep=True)
    if bounds:
        ds["z_bnds"] = (("z", "nv"), np.column_stack((EDGES[:-1], EDGES[1:])), {"units": "m"})
        ds["z"] = ds["z"].assign_attrs(bounds="z_bnds")
    for t, z in unknown:                         # no data, outside any event
        ds["temperature"][t, z, 0, 0] = np.nan
        ds["invalid_reason"][t, z, 0, 0] = 2
        ds["valid"][t, z, 0, 0] = False
    return xhw.XMask.from_dataset(ds, grid=mask.grid, definition=mask.definition,
                                  baseline=mask.baseline, provenance=mask.provenance)


def ahw_mask(exc=None, **kw):
    if exc is None:
        exc = np.zeros((T, 1, 2), bool)
        exc[AHW_DAYS[0]:AHW_DAYS[1] + 1, 0, :] = True
    definition = perkins2013(min_duration_days=1, day_definition=DAY)
    m = make_mask(exc, run_id="column-ahw", **kw)  # built as an ocean mask, then re-declared
    ds = m.dataset.copy()
    for name in ("temperature", "threshold", "reference"):
        ds[name] = ds[name].copy()
        ds[name].attrs = {**ds[name].attrs, **({"standard_name": definition.variable}
                                                if "standard_name" in ds[name].attrs else {})}
    return xhw.XMask.from_dataset(ds, grid=replace(m.grid, domain="air_over_ocean"),
                                  definition=definition, baseline=ahw_baseline(),
                                  provenance=m.provenance)


def pair(mask):
    return mask, xhw.build_catalog(mask, analysis_mode="retrospective",
                                   provenance=provenance(mask.provenance.run_id + "-cat",
                                                         (mask.provenance.run_id,)))


def coupling(phi=0.5, depth=(0.0, 50.0), coverage=0.8, extra=()):
    params = [("depth_min_m", depth[0]), ("depth_max_m", depth[1])]
    if phi is not None:
        params.append(("column_threshold", phi))
    if coverage is not None:
        params.append(("min_vertical_coverage", coverage))
    return xhw.CouplingSpec(
        strategy="mask_first", phenomena=("ahw", "mhw"), spatial_rule="column_projection",
        spatial_params=tuple(params) + tuple(extra), lag_window_days=(-10, 10),
        membership_basis="event_membership", min_phase_days=1, matching="many_to_many")


def run(phi=0.5, depth=(0.0, 50.0), coverage=0.8, unknown=(), tolerance=0.0, **kw):
    vol = volume_mask(unknown)
    return build_compound_phases(pair(ahw_mask()), pair(vol), coupling(phi, depth, coverage),
                                 tolerance=tolerance, **kw), vol


def area_of(vol) -> float:
    return float(vol.dataset["cell_area"].values[0, 0])


def phases(result):
    ds = result.dataset
    days = ((ds["phase_start"].values - ds["time"].values[0]) // np.timedelta64(1, "D"))
    return [(int(s), int(s + d - 1)) for s, d in zip(days, ds["phase_duration_days"].values)]


def voxel_parents(result):
    ds = result.dataset
    out = {}
    for r in np.flatnonzero(ds["parent_side"].values == 1):
        out[int(ds["parent_layer_index"].values[r])] = (
            int(ds["parent_active_days"].values[r]), int(ds["parent_concurrent_days"].values[r]),
            int(ds["parent_class"].values[r]))
    return out


# --- the hand case, operator by operator (§4) --------------------------------------------------

#: operator -> (phi, range, coverage): phases (first, last), area-time / A, volume-time / A.
#: With the range [0, 5] the shallow column (floor at 5 m) covers the whole range, so it is
#: evaluated too and adds its own phase (its MHW lasts d1-d5): 3 A and 15 A more.
OPERATORS = {
    "surface_only": (1.0, (0.0, 5.0), 1.0, [(1, 3), (1, 3)], 6.0, 30.0),
    "any_layer": (0.01, (0.0, 50.0), 0.8, [(1, 3)], 3.0, 50.0),
    "phi_0.5": (0.5, (0.0, 50.0), 0.8, [(3, 3)], 1.0, 30.0),
    "all_layers": (1.0, (0.0, 50.0), 0.8, [], 0.0, 0.0),
}


@pytest.mark.parametrize("name", OPERATORS)
def test_the_hand_case_per_operator(name):
    phi, depth, coverage, expected, at, vt = OPERATORS[name]
    result, vol = run(phi, depth, coverage)
    result.check_invariants()
    A = area_of(vol)
    ds = result.dataset
    assert phases(result) == expected
    assert float(ds["total_area_time_both_m2_day"]) == pytest.approx(at * A, rel=1e-12)
    assert float(ds["total_volume_time_both_m3_day"]) == pytest.approx(vt * A, rel=1e-12)
    assert ds["phase_volume_time_m3_day"].values.sum() == pytest.approx(vt * A, rel=1e-12)


def test_the_daily_fraction_of_the_sinking_mhw():
    result, _ = run(0.5)
    f = result.dataset["fraction_m"].values[:, 0, 0]
    np.testing.assert_allclose(f[1:6], [5 / 40, 15 / 40, 30 / 40, 35 / 40, 25 / 40], rtol=1e-6)
    assert f[0] == 0.0 and f[6] == 0.0


def test_the_column_geometry_follows_the_floor_and_the_coverage():
    result, vol = run(0.5)
    ds = result.dataset
    A = area_of(vol)
    assert ds["column_thickness_m"].values[0].tolist() == [40.0, 5.0]
    np.testing.assert_allclose(ds["column_coverage"].values[0], [0.8, 0.1])
    assert ds["column_evaluated"].values[0].tolist() == [True, False]
    assert float(ds["column_volume_m3"].values[0, 0]) == pytest.approx(40 * A, rel=1e-12)
    # the shallow column is outside the projection, not absent: no tally, no parent
    assert (ds["state_m"].values[:, 0, 1] == OUTSIDE).all()
    assert not ds["eligible"].values[0, 1]
    assert ds["n_days_neither"].values[0, 1] == 0
    assert set(ds["parent_index_x"].values.tolist()) == {0}


def test_a_coverage_minimum_above_the_column_leaves_it_outside():
    result, _ = run(0.5, coverage=0.81)
    result.check_invariants()
    ds = result.dataset
    assert not ds["eligible"].values.any()
    assert ds.sizes["phase"] == 0 and ds.sizes["parent"] == 0


def test_phi_0_5_relations_lags_and_parents():
    result, vol = run(0.5)
    ds = result.dataset
    A = area_of(vol)
    # one phase (d3) and one relation per layer active that day: L1, L2, L3
    assert ds["relation_layer_index"].values.tolist() == [0, 1, 2]
    assert ds["relation_lag_start_days"].values.tolist() == [0, 1, 2]
    assert (ds["relation_status"].values == ELIGIBLE).all()
    np.testing.assert_allclose(ds["relation_piece_volume_m3"].values, [5 * A, 10 * A, 15 * A],
                               rtol=1e-12)
    assert ds["relation_concurrent_days"].values.tolist() == [1, 1, 1]
    # every voxel event is active three days except L4 (two), concurrent only on d3
    assert voxel_parents(result) == {0: (3, 1, CLASS["partial"]), 1: (3, 1, CLASS["partial"]),
                                     2: (3, 1, CLASS["partial"]),
                                     3: (2, 0, CLASS["stand_alone"])}
    atm = ds["parent_side"].values == 0
    assert ds["parent_class"].values[atm].tolist() == [CLASS["partial"]]
    np.testing.assert_allclose(ds["parent_fraction_volume_time"].values[~atm],
                               [1 / 3, 1 / 3, 1 / 3, 0.0])
    assert np.isnan(ds["parent_fraction_volume_time"].values[atm]).all()
    assert np.isnan(ds["parent_fraction_area_time"].values[~atm]).all()
    np.testing.assert_allclose(ds["parent_fraction_area_time"].values[atm], [1 / 3])


def test_any_layer_contains_the_surface_voxel_and_covers_the_ahw():
    result, _ = run(0.01)
    ds = result.dataset
    assert voxel_parents(result) == {0: (3, 3, CLASS["contained"]), 1: (3, 2, CLASS["partial"]),
                                     2: (3, 1, CLASS["partial"]),
                                     3: (2, 0, CLASS["stand_alone"])}
    atm = ds["parent_side"].values == 0
    # several layers feed the column: the AHW parent is covered, never contained
    assert ds["parent_class"].values[atm].tolist() == [CLASS["covered"]]
    np.testing.assert_allclose(ds["relation_concurrent_days"].values, [3, 2, 1])


def test_a_layer_cut_by_the_range_counts_its_effective_thickness():
    # range [0, 20]: L3 (15-30 m) keeps 5 m; f = .25, .75, 1, .75, .25 on d1..d5
    result, vol = run(0.5, depth=(0.0, 20.0), coverage=1.0)
    result.check_invariants()
    A = area_of(vol)
    ds = result.dataset
    assert phases(result) == [(2, 3)]
    assert float(ds["total_volume_time_both_m3_day"]) == pytest.approx(35 * A, rel=1e-12)
    layer3 = ds["parent_layer_index"].values == 2
    assert ds["parent_piece_volume_m3"].values[layer3] == pytest.approx(5 * A, rel=1e-12)
    # numerator: 5 m x 1 concurrent day; denominator: the whole 15 m voxel x 3 active days
    np.testing.assert_allclose(ds["parent_fraction_volume_time"].values[layer3], [1 / 9])


def test_an_unknown_layer_makes_the_column_unknown():
    # d3 with L4 without data (1 1 1 ?): conservative rule, even though f >= 0.5 either way
    result, _ = run(0.5, unknown=[(3, 3)])
    result.check_invariants()
    ds = result.dataset
    assert ds["state_joint"].values[3, 0, 0] == J_UNKNOWN
    assert np.isnan(ds["fraction_m"].values[3, 0, 0])
    assert phases(result) == []
    assert ds["n_days_unknown"].values[0, 0] == 1
    atm = ds["parent_side"].values == 0
    assert ds["parent_class"].values[atm].tolist() == [CLASS["undetermined"]]


def test_a_layer_outside_the_range_is_ignored_when_unknown():
    # the same missing day in a layer outside [0, 20] does not touch the column
    result, _ = run(0.5, depth=(0.0, 20.0), coverage=1.0, unknown=[(3, 3)])
    assert phases(result) == [(2, 3)]


# --- contract ---------------------------------------------------------------------


def test_the_new_keys_are_optional_and_enter_the_spec_id():
    bare = coupling(phi=None, coverage=None)
    assert bare.spatial_params == (("depth_min_m", 0.0), ("depth_max_m", 50.0))
    assert coupling(0.5).spec_id != bare.spec_id != coupling(0.6).spec_id


@pytest.mark.parametrize("extra", [(("column_threshold", 0.0),), (("column_threshold", 1.5),),
                                   (("min_vertical_coverage", 0.0),),
                                   (("grid", "abc"),),
                                   (("grid", "abc"), ("remap", "fractional_coverage")),
                                   (("other", 1.0),)])
def test_bad_column_parameters_are_refused(extra):
    with pytest.raises(xhw.ValidationError):
        coupling(phi=None, coverage=None, extra=extra)


@pytest.mark.parametrize("phi, coverage", [(None, 0.8), (0.5, None)])
def test_phi_and_the_coverage_have_no_default(phi, coverage):
    vol = volume_mask()
    with pytest.raises(xhw.ValidationError, match="no default"):
        build_compound_phases(pair(ahw_mask()), pair(vol), coupling(phi, coverage=coverage),
                              tolerance=0.0)


@pytest.mark.parametrize("tolerance", [None, 0.5, -0.1])
def test_the_tolerance_is_declared_and_below_phi(tolerance):
    with pytest.raises(xhw.ValidationError, match="tolerance"):
        run(0.5, tolerance=tolerance)


def test_a_different_horizontal_grid_needs_its_overlap_table():
    extra = (("grid", "abc"), ("remap", "fractional_coverage"), ("binarization_threshold", 0.5))
    with pytest.raises(xhw.ValidationError, match="OverlapTable"):
        build_compound_phases(pair(ahw_mask()), pair(volume_mask()),
                              coupling(extra=extra), tolerance=0.0)


def test_the_surface_rules_still_refuse_a_volume():
    spec = replace(coupling(phi=None, coverage=None), spatial_rule="same_support",
                   spatial_params=())
    with pytest.raises(xhw.NotSupportedError, match="column_projection"):
        build_compound_phases(pair(ahw_mask()), pair(volume_mask()), spec)


def test_a_shifted_horizontal_grid_is_refused():
    ahw = ahw_mask()
    ds = ahw.dataset.assign_coords(lat=ahw.dataset["lat"] + 0.25)
    moved = xhw.XMask.from_dataset(ds, grid=ahw.grid, definition=ahw.definition,
                                   baseline=ahw.baseline, provenance=ahw.provenance)
    with pytest.raises(xhw.ValidationError, match="coordinates differ"):
        build_compound_phases(pair(moved), pair(volume_mask()), coupling(), tolerance=0.0)


# --- the container -----------------------------------------------------------------------------


def test_round_trip_through_netcdf(tmp_path):
    result, _ = run(0.5)
    path = tmp_path / "column.nc"
    result.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        back = CompoundPhase.from_dataset(ds.load())
    back.check_invariants()
    assert back.coupling == result.coupling
    xr.testing.assert_identical(back.dataset, result.dataset)


@pytest.mark.parametrize("name, change", [
    ("relation_piece_volume_m3", lambda v: v * 1.5),
    ("phase_volume_time_m3_day", lambda v: v * 0.5),
    ("fraction_m", lambda v: np.where(np.isnan(v), v, 0.0).astype(np.float32)),
    ("column_coverage", lambda v: v + 0.1),
    ("total_volume_time_both_m3_day", lambda v: v * 3.0),
    ("parent_volume_time_numerator_m3_day", lambda v: v + 1.0),
    # Fractions inside the valid range can still contradict their counts.
    ("parent_fraction_temporal", lambda v: np.zeros_like(v)),
    ("parent_fraction_volume_time", lambda v: np.where(np.isnan(v), v, 0.0)),
    ("parent_volume_time_denominator_m3_day", lambda v: v * 2.0),
    ("total_volume_time_both_m3_day", lambda v: v * 1.1),
    ("fraction_m", lambda v: np.where(v == np.float32(0.75), np.float32(0.9), v)),
    ("layer_bottom_m", lambda v: v + 1.0),
])
def test_check_invariants_fails_on_a_manipulated_result(name, change):
    result, _ = run(0.5)
    ds = result.to_dataset()
    ds[name] = (ds[name].dims, change(ds[name].values), ds[name].attrs)
    with pytest.raises(xhw.InvariantError):
        CompoundPhase.from_dataset(ds).check_invariants()


def test_check_invariants_fails_on_a_false_single_layer_column():
    # Declare 'one layer' for a four-layer column so the AHW parent can be
    # contained by the surface voxel
    result, _ = run(0.01)
    ds = result.to_dataset()
    n_layers = ds["column_n_layers"].values.copy()
    n_layers[0, 0] = 1
    ds["column_n_layers"] = (ds["column_n_layers"].dims, n_layers)
    atm = np.flatnonzero(ds["parent_side"].values == 0)[0]
    klass = ds["parent_class"].values.copy()
    box = ds["parent_container_event_id"].values.copy()
    surface = np.flatnonzero(ds["parent_layer_index"].values == 0)[0]
    klass[atm], box[atm] = CLASS["contained"], ds["parent_event_id"].values[surface]
    ds["parent_class"] = (("parent",), klass, ds["parent_class"].attrs)
    ds["parent_container_event_id"] = (("parent",), box, ds["parent_container_event_id"].attrs)
    with pytest.raises(xhw.InvariantError, match="column_n_layers"):
        CompoundPhase.from_dataset(ds).check_invariants()


def test_check_invariants_fails_on_a_false_contained_atmospheric_parent():
    # Declare the AHW parent contained despite several layers and only 1 of 3 concurrent days.
    # by a voxel event of its cell
    result, _ = run(0.5)
    ds = result.to_dataset()
    atm = np.flatnonzero(ds["parent_side"].values == 0)[0]
    voxel = np.flatnonzero(ds["parent_side"].values == 1)[0]
    klass = ds["parent_class"].values.copy()
    box = ds["parent_container_event_id"].values.copy()
    klass[atm], box[atm] = CLASS["contained"], ds["parent_event_id"].values[voxel]
    ds["parent_class"] = (("parent",), klass, ds["parent_class"].attrs)
    ds["parent_container_event_id"] = (("parent",), box, ds["parent_container_event_id"].attrs)
    with pytest.raises(xhw.InvariantError, match="contained"):
        CompoundPhase.from_dataset(ds).check_invariants()


# --- column projection over a different horizontal grid -------------------------------------
#
# The AHW lives on 2-degree cells centred at latitudes -11, -9 and longitudes -80, -78 (edges
# -12/-10/-8 and -81/-79/-77); the volume on the 1-degree cells of the hand case (latitude -10,
# longitudes -80 and -79). Column 0 ([-10.5, -9.5] x [-80.5, -79.5]) is cut by the latitude edge
# -10 into two AHW pieces; column 1 (the shallow one, never evaluated) into four.


def rect_km2(lat0, lat1, lon0, lon1):
    """Exact area of a latitude-longitude rectangle (R = 6371 km), written out by hand."""
    return 6371.0 ** 2 * np.radians(lon1 - lon0) * (np.sin(np.radians(lat1))
                                                     - np.sin(np.radians(lat0)))


def coarse_ahw(cells):
    exc = np.zeros((T, 2, 2), bool)
    for y, x in cells:
        exc[AHW_DAYS[0]:AHW_DAYS[1] + 1, y, x] = True
    return ahw_mask(exc, step=2.0, lat0=-11.0)


def with_lat_bounds(mask):
    """The volume has a single latitude: its cell size needs CF bounds."""
    ds = mask.dataset.copy()
    ds["lat_bnds"] = (("y", "nv"), np.array([[-10.5, -9.5]]))
    ds["lat"] = ds["lat"].assign_attrs(bounds="lat_bnds")
    return xhw.XMask.from_dataset(ds, grid=mask.grid, definition=mask.definition,
                                  baseline=mask.baseline, provenance=mask.provenance)


def run_grid(cells=((0, 0), (1, 0), (0, 1), (1, 1)), theta=0.5, phi=0.5, tolerance=0.0):
    ahw, vol = coarse_ahw(cells), with_lat_bounds(volume_mask())
    table = build_overlap_table(ahw, vol)
    extra = (("grid", table.checksum), ("remap", "fractional_coverage"),
             ("binarization_threshold", theta))
    result = build_compound_phases(pair(ahw), pair(vol), coupling(phi, extra=extra),
                                   tolerance=tolerance, overlap=table)
    return result, vol, table


def test_the_overlap_table_takes_the_columns_of_a_volume():
    _, _, table = run_grid()
    assert table.target_dims == ("y", "x")
    assert table.n_cells == 2
    # column 0 is cut in two pieces by the latitude edge -10, column 1 in four
    assert np.diff(np.append(table.first_pieces(), table.n_pieces)).tolist() == [2, 4]


def test_5b_reproduces_the_hand_case_when_the_air_covers_the_column():
    result, vol, _ = run_grid()
    result.check_invariants()
    ds = result.dataset
    A = area_of(vol)
    assert phases(result) == [(3, 3)]
    assert float(ds["total_volume_time_both_m3_day"]) == pytest.approx(30 * A, rel=1e-12)
    cell0 = rect_km2(-10.5, -9.5, -80.5, -79.5)
    assert float(ds["total_area_time_both_km2_day"]) == pytest.approx(cell0, rel=1e-9)
    np.testing.assert_allclose(ds["fraction_a"].values[1:4, 0], 1.0)
    # two AHW cells x three layers active on d3
    assert ds.sizes["relation"] == 6
    assert sorted(ds["relation_layer_index"].values.tolist()) == [0, 0, 1, 1, 2, 2]
    assert voxel_parents(result) == {0: (3, 1, CLASS["partial"]), 1: (3, 1, CLASS["partial"]),
                                     2: (3, 1, CLASS["partial"]),
                                     3: (2, 0, CLASS["stand_alone"])}
    atm = ds["parent_side"].values == 0
    assert ds["parent_class"].values[atm].tolist() == [CLASS["partial"]] * 2
    np.testing.assert_allclose(ds["parent_fraction_temporal"].values[atm], [1 / 3, 1 / 3])
    # each AHW parent is the piece of its 2-degree cell inside column 0
    np.testing.assert_allclose(
        np.sort(ds["parent_piece_area_km2"].values[atm]),
        np.sort([rect_km2(-10.5, -10.0, -80.5, -79.5), rect_km2(-10.0, -9.5, -80.5, -79.5)]),
        rtol=1e-9)
    assert ds["source_n_cells"].values.tolist() == [1, 1]
    assert ds["source_concurrent_days"].values.tolist() == [1, 1]


@pytest.mark.parametrize("theta, expected", [(0.5, []), (0.45, [(3, 3)])])
def test_5b_binarizes_the_air_fraction_of_the_column(theta, expected):
    # only the southern AHW cell is hot: it covers [-10.5, -10] of column 0, a bit less than half
    # of the column south of the equator
    half = rect_km2(-10.5, -10.0, -80.5, -79.5) / rect_km2(-10.5, -9.5, -80.5, -79.5)
    assert 0.45 < half < 0.5
    result, _, _ = run_grid(cells=((0, 0),), theta=theta)
    result.check_invariants()
    ds = result.dataset
    np.testing.assert_allclose(ds["fraction_a"].values[1:4, 0], half, rtol=1e-6)
    assert phases(result) == expected
    assert ds.sizes["relation"] == (3 if expected else 0)


def test_5b_round_trip_through_netcdf(tmp_path):
    result, _, _ = run_grid()
    path = tmp_path / "column_grid.nc"
    result.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        back = CompoundPhase.from_dataset(ds.load())
    back.check_invariants()
    xr.testing.assert_identical(back.dataset, result.dataset)
    assert back.overlap.checksum == result.overlap.checksum


def test_5b_result_written_before_0_2_2_is_read_and_gets_the_table_version():
    """Read a column result whose embedded overlap table has no schema version."""
    result, _, _ = run_grid()
    ds = result.to_dataset()
    assert ds.attrs["grid_schema_version"] == "0.1"
    del ds.attrs["grid_schema_version"]
    back = CompoundPhase.from_dataset(ds)
    back.check_invariants()
    xr.testing.assert_identical(back.dataset, result.dataset)


@pytest.mark.parametrize("name, change", [
    ("fraction_a", lambda v: np.where(np.isnan(v), v, np.float32(0.6)).astype(np.float32)),
    ("total_area_time_both_exact_km2_day", lambda v: v * 1.1),
    ("source_concurrent_days", lambda v: v + 1),
    ("relation_piece_area_km2", lambda v: v * 10.0),
    ("parent_area_time_denominator_km2_day", lambda v: v * 2.0),
])
def test_5b_check_invariants_fails_on_a_manipulated_result(name, change):
    result, _, _ = run_grid()
    ds = result.to_dataset()
    ds[name] = (ds[name].dims, change(ds[name].values), ds[name].attrs)
    with pytest.raises(xhw.InvariantError):
        CompoundPhase.from_dataset(ds).check_invariants()


def test_5b_relations_count_the_days_both_events_share():
    # southern AHW cell hot on d1-d3, northern one on d2-d3; any layer (phi 0.01), theta 0.45:
    # the column is 'both' on d1-d3 (d1: only the southern half, f ~ 0.49). Hand oracle of the
    # days each pair shares inside the phase (layers L1 d1-d3, L2 d2-d4, L3 d3-d5):
    #   south: L1 d1-d3 = 3, L2 d2-d3 = 2, L3 d3 = 1;  north: L1 2, L2 2, L3 1
    exc = np.zeros((T, 2, 2), bool)
    exc[1:4, 0, 0] = True
    exc[2:4, 1, 0] = True
    ahw, vol = ahw_mask(exc, step=2.0, lat0=-11.0), with_lat_bounds(volume_mask())
    table = build_overlap_table(ahw, vol)
    extra = (("grid", table.checksum), ("remap", "fractional_coverage"),
             ("binarization_threshold", 0.45))
    result = build_compound_phases(pair(ahw), pair(vol), coupling(0.01, extra=extra),
                                   tolerance=0.0, overlap=table)
    result.check_invariants()
    ds = result.dataset
    assert phases(result) == [(1, 3)]
    south = rect_km2(-10.5, -10.0, -80.5, -79.5)
    piece = ds["relation_piece_area_km2"].values
    is_south = np.isclose(piece, south, rtol=1e-9)
    got = sorted(zip(is_south.tolist(), ds["relation_layer_index"].values.tolist(),
                     ds["relation_concurrent_days"].values.tolist()))
    assert got == [(False, 0, 2), (False, 1, 2), (False, 2, 1),
                   (True, 0, 3), (True, 1, 2), (True, 2, 1)]


def _relation_changed(ds, name, row, value):
    values = ds[name].values.copy()
    values[row] = value
    ds[name] = (ds[name].dims, values, ds[name].attrs)
    return ds


@pytest.mark.parametrize("case", ["unknown_atmospheric_event", "half_piece", "fewer_days_5a"])
def test_check_invariants_fails_on_a_relation_without_its_parents(case):
    if case == "fewer_days_5a":
        result, _ = run(0.01)
        ds = _relation_changed(result.to_dataset(), "relation_concurrent_days", 0, 1)
    else:
        result, _, _ = run_grid()
        ds = result.to_dataset()
        if case == "unknown_atmospheric_event":
            ds = _relation_changed(ds, "relation_event_id_a", 0, 999999)
        else:
            ds["relation_piece_area_km2"] = (
                ds["relation_piece_area_km2"].dims, ds["relation_piece_area_km2"].values * 0.5,
                ds["relation_piece_area_km2"].attrs)
    with pytest.raises(xhw.InvariantError):
        CompoundPhase.from_dataset(ds).check_invariants()


# --- required layer bounds -------------------------------------------------------------------


def test_a_volume_without_vertical_bounds_is_refused():
    with pytest.raises(xhw.ValidationError, match="CF bounds"):
        build_compound_phases(pair(ahw_mask()), pair(volume_mask(bounds=False)), coupling(),
                              tolerance=0.0)


def _rebounded(mask, edges=EDGES, depth=None):
    ds = mask.dataset.copy(deep=True)
    ds["z_bnds"] = (("z", "nv"), np.column_stack((edges[:-1], edges[1:])), {"units": "m"})
    if depth is not None:
        ds = ds.assign_coords(z=("z", np.asarray(depth, float), dict(ds["z"].attrs)))
    ds["z"] = ds["z"].assign_attrs(bounds="z_bnds")
    return xhw.XMask.from_dataset(ds, grid=mask.grid, definition=mask.definition,
                                  baseline=mask.baseline, provenance=mask.provenance)


def test_bounds_that_disagree_with_the_thickness_are_refused():
    vol = _rebounded(volume_mask(), edges=(0.0, 6.0, 15.0, 30.0, 40.0, 50.0))
    with pytest.raises(xhw.ValidationError, match="disagree"):
        build_compound_phases(pair(ahw_mask()), pair(vol), coupling(), tolerance=0.0)


def test_levels_off_the_centre_of_their_layers_give_the_same_column():
    # as in GLORYS12V1, each level sits above the centre of its layer (here at 40 % of it); the
    # projection depends only on the declared edges, so the hand case is unchanged
    edges = np.asarray(EDGES)
    depth = edges[:-1] + 0.4 * np.diff(edges)
    vol = _rebounded(volume_mask(), depth=depth)
    result = build_compound_phases(pair(ahw_mask()), pair(vol), coupling(0.5), tolerance=0.0)
    result.check_invariants()
    assert phases(result) == [(3, 3)]
    np.testing.assert_allclose(result.dataset["fraction_m"].values[1:6, 0, 0],
                               [5 / 40, 15 / 40, 30 / 40, 35 / 40, 25 / 40], rtol=1e-6)
