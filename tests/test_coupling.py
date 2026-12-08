# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Check `build_coupling_graph` against the hand-written cases F1-F8.

The literals of ``tests/_coupling_fixtures.py`` are the acceptance oracle: every case is built
with its real inputs (masks, catalogs, pairs table, CouplingSpec and W) and the graph is
translated back to the vocabulary of the literals by NodeKey. The graph search states
(``known_unmatched``, ``undetermined`` with ``no_support``) are translated to the labels of the
fixtures (``no_partner``, ``no_support``). The phase links are checked
against the compound phases built with ``xhw.build_compound_phases`` (same recipe, ``mask_first``,
no separation).
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import math
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
from _coupling_fixtures import (
    _CELL,
    AJ_M2,
    CELL_CASES,
    COASTAL_3B_MEASURES,
    COASTAL_PAIRS,
    COL_5A_MEASURES,
    COL_5B_MEASURES,
    E_,
    F_,
    GRID_3B_MEASURES,
    MAX_DISTANCE_KM,
    NO_PARTNER,
    NO_SUPPORT,
    ORIGIN,
    PENDING,
    REAL_ATOL,
    REAL_CASES,
    REAL_RTOL,
    REAL_TRACKED_3B,
    REAL_TRACKED_3D,
    REAL_TRACKED_CASES,
    UNDETERMINED,
    CellSpec,
    EdgeExp,
    Expected,
    GCell,
    H,
    L,
    MeasureExp,
    NodeKey,
    RealExpected,
    _grid_case,
    _pair,
    _sides_3b,
    analysis_window,
    coupling_spec,
    day_number,
    make_side,
    real_side,
    sphere,
    track_side,
    tracked_mask,
    tracked_recipe,
)
from _coupling_fixtures import (
    TrackedSide as FixtureTrackedSide,
)
from _fixtures import Fixture, provenance

import xhw
from xhw._compound import CompoundPhase
from xhw._coupling import (
    R_CANDIDATE,
    R_COMPLETE,
    R_CONTEXT,
    R_CUTOFF,
    R_NO_SUPPORT,
    R_SOURCE_LIMIT,
    R_UNKNOWN_DAY,
    R_WINDOW_LIMIT,
    CouplingGraph,
    TrackedSide,
    _evaluate_tracked,
    build_coupling_graph,
)
from xhw._errors import InvariantError, SchemaError, ValidationError

pytestmark = pytest.mark.filterwarnings("ignore::xhw.XHWDataQualityWarning")

CASES = {name: build() for name, build in CELL_CASES.items()}
SUBTYPES = {0: None, 1: "partial", 2: "a_in_m", 3: "m_in_a", 4: "equal_interval",
            5: "undetermined"}
KINDS = {0: "concurrent", 1: "a_precedes_m", 2: "m_precedes_a"}
ELIG = {0: "not_eligible", 1: "eligible", 2: "pending_uncertain_lag"}
STATE = {1: UNDETERMINED, 2: PENDING, 3: NO_PARTNER}


def inputs(case):
    return (case.ahw.mask, case.ahw.catalog), (case.marine.mask, case.marine.catalog)


def twin_phases(case):
    """The compound phases built with the same recipe (mask_first, no separation)."""
    spec = dataclasses.replace(coupling_spec(case), strategy="mask_first",
                               max_separation_days=None)
    return xhw.build_compound_phases(*inputs(case), spec, window=analysis_window(case),
                                     pairs=case.pairs)


def build(case, phases=None, **kw):
    return build_coupling_graph(*inputs(case), coupling_spec(case), window=analysis_window(case),
                                pairs=case.pairs, phases=phases, **kw)


def unit_label(case, unit: int) -> str:
    if case.rule == COASTAL_PAIRS:
        ds = case.pairs.dataset
        ca = (int(ds["pair_land_index_y"].values[unit]), int(ds["pair_land_index_x"].values[unit]))
        cm = (int(ds["pair_sea_index_y"].values[unit]), int(ds["pair_sea_index_x"].values[unit]))
        return f"{case.a.cells[ca]}-{case.m.cells[cm]}"
    shape = (case.ahw.mask.dataset.sizes["y"], case.ahw.mask.dataset.sizes["x"])
    return case.a.cells[tuple(int(i) for i in np.unravel_index(unit, shape))]


def translate(case, graph, phases=None, label=None) -> dict:
    """Edges by NodeKey as ``EdgeExp`` plus node states, in the vocabulary of the fixtures.
    `label` names a unit of a grid case (``phase_index_cell`` of the associated CompoundPhase)."""
    unit_label_ = label or (lambda unit: unit_label(case, unit))
    ds = graph.dataset
    v = {name: np.asarray(ds[name].values) for name in ds.data_vars}
    key = {int(n): NodeKey("a" if s == 0 else "m", str(r), int(i)) for n, s, r, i in zip(
        v["node_number"], v["node_side"], v["node_catalog_run_id"], v["node_event_id"])}
    phase_rows = {}
    if phases is not None:
        pds = phases.dataset
        unit_dim = "pair" if case.rule == COASTAL_PAIRS else None
        for k, number in enumerate(pds["phase_number"].values.tolist()):
            if label is not None and "phase_index_cell" in pds:
                unit = int(pds["phase_index_cell"].values[k])
            elif unit_dim:
                unit = int(pds["phase_index_pair"].values[k])
            else:
                unit = int(np.ravel_multi_index(
                    (int(pds["phase_index_y"].values[k]), int(pds["phase_index_x"].values[k])),
                    (pds.sizes["y"], pds.sizes["x"])))
            phase_rows[number] = (unit_label_(unit), int(day_number(
                pds["phase_start"].values[k])), int(day_number(pds["phase_end"].values[k])))
    edges = {}
    for k, number in enumerate(v["edge_number"].tolist()):
        w = v["witness_edge"] == number
        units = [unit_label_(int(u)) for u in v["witness_unit"][w]]
        da, dm = day_number(v["witness_day_a"][w]), day_number(v["witness_day_m"][w])
        kind = int(v["edge_association_type"][k])
        if kind == 0:
            witnesses = sorted(set(zip(da.tolist(), units)))
            invalid = ~(v["witness_valid_a"][w] & v["witness_valid_m"][w])
            unobserved = tuple(sorted(set(da[invalid].tolist())))
        else:
            witnesses = sorted({(int(d), u) for d, u in zip(da, units)}
                               | {(int(d), u) for d, u in zip(dm, units)})
            unobserved = ()
        links = []
        lw = v["edge_phase_edge"] == number
        for p, rel in zip(v["edge_phase_number"][lw], v["edge_phase_relation_status"][lw]):
            links.append((*phase_rows[int(p)], ELIG[int(rel)]))
        bits = int(v["edge_pending_reason"][k])
        reasons = tuple(sorted(name for bit, name in ((1, "first_end_censored"),
                                                      (2, "second_start_censored")) if bits & bit))
        lag_code = int(v["edge_lag_in_window"][k])
        contact = int(v["edge_contact_days"][k])
        jv = int(v["edge_contact_days_joint_valid"][k])
        edges[(key[int(v["edge_node_a"][k])], key[int(v["edge_node_m"][k])])] = EdgeExp(
            kind=KINDS[kind], subtype=SUBTYPES[int(v["edge_temporal_subtype"][k])],
            lag=int(v["edge_lag_start_days"][k]),
            lag_in_window=None if lag_code == 2 else bool(lag_code),
            separation=None if kind == 0 else int(v["edge_separation_days"][k]),
            i=int(v["edge_interval_intersection_days"][k]),
            u=int(v["edge_interval_union_days"][k]),
            contact=tuple(sorted({d for d, _ in witnesses})) if kind == 0 else (),
            witnesses=tuple(witnesses),
            frac_a=(contact, int(v["edge_active_days_a"][k])),
            frac_m=(contact, int(v["edge_active_days_m"][k])),
            status="accepted" if int(v["edge_status"][k]) == 0 else PENDING, reasons=reasons,
            phases=tuple(sorted(links)) if phases is not None else (),
            unobserved=unobserved,
            observed=((jv, int(v["edge_active_days_a_joint_valid"][k])),
                      (jv, int(v["edge_active_days_m_joint_valid"][k]))),
            provisional=bool(v["edge_extent_provisional"][k]))
    linked = set(v["edge_node_a"].tolist()) | set(v["edge_node_m"].tolist())
    isolated, unaccepted = {}, {}
    for n, status, why, units in zip(v["node_number"], v["node_search_status"],
                                     v["node_search_reason"], v["node_n_units"]):
        if int(status) == 0:
            continue
        label = NO_SUPPORT if (int(why) & R_NO_SUPPORT and int(units) == 0) else STATE[int(status)]
        (unaccepted if int(n) in linked else isolated)[key[int(n)]] = label
    return {"edges": edges, "isolated": isolated, "unaccepted": unaccepted}


def expected_edges(case, with_phases: bool) -> dict:
    nodes = case.node_keys()
    out = {}
    for (a, m), edge in case.expected.edges.items():
        edge = edge._replace(observed=(edge.frac_a, edge.frac_m) if edge.observed is None
                             else edge.observed)
        if not with_phases:
            edge = edge._replace(phases=())
        out[(nodes[a], nodes[m])] = edge
    return out


# --- acceptance: the constructor reproduces F1-F8 -------------------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_the_graph_reproduces_the_hand_written_case(name):
    case = CASES[name]
    graph = build(case)
    graph.check_invariants()
    graph.check_against(*inputs(case), pairs=case.pairs)
    got, nodes = translate(case, graph), case.node_keys()
    assert got["edges"] == expected_edges(case, with_phases=False)
    if case.expected.isolated is not None:
        assert got["isolated"] == {nodes[k]: s for k, s in case.expected.isolated.items()}
    assert got["unaccepted"] == {nodes[k]: s for k, s in (case.expected.unaccepted or {}).items()}
    ds = graph.dataset
    assert graph.phase_link_status == "not_evaluated"
    assert (ds["edge_n_phases"].values == -1).all() and ds.sizes["edge_phase"] == 0
    if case.expected.degrees is not None:
        accepted = ds["edge_status"].values == 0
        number = dict(zip(ds["node_number"].values.tolist(),
                          translate_keys(ds)))
        deg = {}
        for a, m in zip(ds["edge_node_a"].values[accepted], ds["edge_node_m"].values[accepted]):
            for n in (a, m):
                deg[number[int(n)]] = deg.get(number[int(n)], 0) + 1
        assert deg == {nodes[k]: d for k, d in case.expected.degrees.items()}


def translate_keys(ds):
    return [NodeKey("a" if s == 0 else "m", str(r), int(i)) for s, r, i in zip(
        ds["node_side"].values, ds["node_catalog_run_id"].values, ds["node_event_id"].values)]


@pytest.mark.parametrize("name", CASES)
def test_the_phase_links_carry_compound_phase_eligibility(name):
    case = CASES[name]
    phases = twin_phases(case)
    graph = build(case, phases=phases)
    graph.check_invariants()
    graph.check_against(*inputs(case), pairs=case.pairs, phases=phases)
    got = translate(case, graph, phases)
    assert got["edges"] == expected_edges(case, with_phases=True)
    assert graph.phase_link_status == "evaluated"


def test_f3_totals_by_union_of_cell_days():
    case = CASES["f3"]
    ds = build(case).dataset
    accepted = ds["edge_status"].values == 0
    assert int(ds["edge_contact_days"].values[accepted].sum()) == 8
    assert ds.sizes["node"] == 4 and ds.sizes["edge"] == 4


def test_qualification_context_is_the_reason_of_the_open_run():
    graph = build(CASES["f7-context-open"])
    ds = graph.dataset
    a = ds["node_side"].values == 0
    assert int(ds["node_search_status"].values[a][0]) == 1
    assert int(ds["node_search_reason"].values[a][0]) & R_CONTEXT
    closed = build(CASES["f7-context-closed"]).dataset
    assert int(closed["node_search_reason"].values[0]) & R_COMPLETE


# --- round trip ---------------------------------------------------------------------------------

def same_tables(a: CouplingGraph, b: CouplingGraph) -> None:
    da, db = a.dataset, b.dataset
    assert set(da.data_vars) == set(db.data_vars)
    for name in da.data_vars:
        x, y = np.asarray(da[name].values), np.asarray(db[name].values)
        if x.dtype.kind in "UO":
            x, y = x.astype(str), y.astype(str)
        assert x.dtype.kind == y.dtype.kind or x.dtype.kind in "UO", name
        assert np.array_equal(x, y, equal_nan=x.dtype.kind == "f"), name


@pytest.mark.parametrize("name", ["f8-membership", "f1-s1", "f7-all-observed", "f3",
                                  "f1-foreign-unit"])
def test_round_trip_through_netcdf(tmp_path, name):
    """Populated tables, a precedence without phases, empty tables and the link not evaluated."""
    case = CASES[name]
    graph = build(case)
    path = tmp_path / "graph.nc"
    graph.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf") as opened:
        back = CouplingGraph.from_dataset(opened.load())
    back.check_invariants()
    same_tables(graph, back)
    assert back.coupling == graph.coupling and back.provenance == graph.provenance
    for dim in ("node", "edge", "witness", "edge_phase"):
        assert back.dataset.sizes[dim] == graph.dataset.sizes[dim]
    for name in ("node_search_required_days", "edge_contact_days", "witness_unit",
                 "edge_phase_contribution_days"):
        assert back.dataset[name].dtype == np.int64       # counts stay integers, not timedelta
    assert back.dataset["node_search_reason"].dtype == np.uint16


def test_round_trip_with_phase_links(tmp_path):
    case = CASES["f8-exceedance"]
    graph = build(case, phases=twin_phases(case))
    path = tmp_path / "graph.nc"
    graph.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf") as opened:
        back = CouplingGraph.from_dataset(opened.load())
    back.check_invariants()
    same_tables(graph, back)
    assert back.dataset.sizes["edge_phase"] == 2


def test_another_major_is_refused_and_a_newer_minor_warns():
    ds = build(CASES["f1-s1"]).to_dataset()
    ds.attrs["xhw_schema_version"] = "1.0"
    with pytest.raises(SchemaError, match="incompatible"):
        CouplingGraph.from_dataset(ds)
    ds.attrs["xhw_schema_version"] = "0.9"
    with pytest.warns(xhw.XHWSchemaWarning):
        CouplingGraph.from_dataset(ds)


def test_the_edge_view_of_an_accepted_edge():
    graph = build(CASES["f3"])
    view = graph.edge_view(1)
    assert view.sizes["edge"] == 1 and view.sizes["node"] == 2 and view.sizes["witness"] == 3
    pending = build(CASES["f1-censored-end"])
    with pytest.raises(ValidationError, match="accepted"):
        pending.edge_view(1)


def test_check_against_rebuilds_the_graph_and_finds_a_change():
    case = CASES["f3"]
    graph = build(case)
    graph.check_against(*inputs(case), pairs=case.pairs)
    ds = graph.to_dataset()
    # edge A1-M1: TM with joint validity 5 -> 4 and its union 5 -> 4, internally consistent
    for name in ("edge_active_days_m_joint_valid", "edge_active_union_days_joint_valid"):
        values = np.array(ds[name].values, copy=True)
        values[0] -= 1
        ds[name] = ds[name].copy(data=values)
    tampered = CouplingGraph.from_dataset(ds)
    tampered.check_invariants()
    with pytest.raises(InvariantError, match="invariant 15: edge_active_days_m_joint_valid"):
        tampered.check_against(*inputs(case), pairs=case.pairs)


# --- invariants: one mutation each ---------------------------------------------------------------

def mutated(name, column, edit, phases=False):
    case = CASES[name]
    graph = build(case, phases=twin_phases(case) if phases else None)
    ds = graph.to_dataset()
    values = np.array(ds[column].values, copy=True)
    edit(values)
    ds[column] = ds[column].copy(data=values)
    return CouplingGraph.from_dataset(ds)


def _set(index, value):
    def edit(values):
        values[index] = value
    return edit


@pytest.mark.parametrize("name,column,edit,number", [
    ("f3", "node_event_id", _set(1, 1), 2),                       # duplicate key in a catalog
    ("f5-known", "node_left_censored", _set(1, True), 3),         # censored only because of W
    ("f3", "edge_node_m", _set(0, 1), 4),                         # an A node as marine end
    ("f5-censored", "edge_lag_in_window", _set(0, 1), 5),         # uncertain lag written as 1
    ("f4-equal", "edge_temporal_subtype", _set(0, 2), 6),         # equal written as a_in_m
    ("f1-s1", "witness_day_m", lambda v: v.__setitem__(
        0, v[0] + np.timedelta64(1, "D")), 9),                    # marine endpoint moved to day 6
    ("f6-a-end-censored", "edge_status", _set(0, 0), 8),          # pending made accepted
    ("f8-invalid-gap-day", "edge_contact_days_joint_valid", _set(0, 6), 10),
    ("f7-last-start-day7", "node_search_status", _set(0, 3), 12),  # known_unmatched w/o horizon
    ("f1-s0", "node_search_unknown_days", _set(0, 1), 12),
    ("f1-s1", "edge_n_phases", _set(0, 0), 14),                   # 0 without evaluation
    ("f1-s1", "edge_separation_days", _set(0, 2), 7),
    ("f8-membership", "witness_unit", lambda v: v.__setitem__(slice(None), 999), 9),
    ("f1-s1", "edge_interval_union_days", _set(0, 999), 10),     # only u
    ("f3", "edge_active_union_days_joint_valid", _set(0, -7), 10),  # only the joint union
    ("f7-last-start-day7", "node_search_status", _set(0, 2), 12),  # pending for undetermined
    ("f7-all-observed", "node_index_a_x", _set(0, 5), 2),         # one side, out of range
    ("f5-known", "node_censor_reason", _set(0, 128), 3),          # reserved bit
])
def test_each_invariant_fails_on_its_mutation(name, column, edit, number):
    graph = mutated(name, column, edit)
    with pytest.raises(InvariantError, match=f"invariant {number}"):
        graph.check_invariants()


def test_a_phase_contribution_changed_fails_invariant_13():
    graph = mutated("f8-exceedance", "edge_phase_contribution_days", _set(0, 4), phases=True)
    with pytest.raises(InvariantError, match="invariant 13"):
        graph.check_invariants()


def test_a_dtype_change_fails_on_reading():
    ds = build(CASES["f1-s1"]).to_dataset()
    ds["witness_unit"] = ds["witness_unit"].astype(np.float32)
    with pytest.raises(SchemaError, match="invariant 1"):
        CouplingGraph.from_dataset(ds)


def test_a_tampered_coupling_id_fails_on_reading():
    ds = build(CASES["f1-s1"]).to_dataset()
    ds.attrs["coupling_id"] = "sha256:" + "0" * 64
    with pytest.raises(SchemaError, match="coupling_id"):
        CouplingGraph.from_dataset(ds)


# --- input validation ---------------------------------------

def spec_with(case, **kw):
    return dataclasses.replace(coupling_spec(case), **kw)


def test_max_separation_days_is_required_when_running():
    case = CASES["f1-s1"]
    with pytest.raises(ValidationError, match="max_separation_days"):
        build_coupling_graph(*inputs(case), spec_with(case, max_separation_days=None))


def test_a_mask_first_recipe_is_refused():
    case = CASES["f1-s1"]
    with pytest.raises(ValidationError, match="event_first"):
        build_coupling_graph(*inputs(case), spec_with(case, strategy="mask_first",
                                                      max_separation_days=None))


def with_renamed_y(side):
    """The same side with the dimension ``y`` named ``yy``."""
    mask, cat = side
    grid = dataclasses.replace(mask.grid, spatial_dims=tuple(
        "yy" if d == "y" else d for d in mask.grid.spatial_dims))
    moved = xhw.XMask.from_dataset(mask.dataset.rename(y="yy"), grid=grid,
                                   definition=mask.definition, baseline=mask.baseline,
                                   provenance=mask.provenance)
    return moved, xhw.EventCatalog.from_dataset(
        cat.dataset.rename(index_y="index_yy"), mask=moved, granularity=cat.granularity,
        analysis_mode=cat.analysis_mode, provenance=cat.provenance)


def test_sides_with_other_dimension_names_are_refused_with_the_reason():
    """The memory estimate runs before the support check and must not assume shared dims."""
    case = CASES["f1-s1"]
    ahw, mhw = inputs(case)
    with pytest.raises(ValidationError, match="same spatial dimensions"):
        build_coupling_graph(ahw, with_renamed_y(mhw), coupling_spec(case))
    case = COLUMN["real-c-base"]
    ahw, mhw = grid_inputs(case)
    with pytest.raises(ValidationError, match="dim"):
        build_coupling_graph(ahw, with_renamed_y(mhw), col_spec(case), tolerance=case.epsilon)


def test_a_column_without_its_declared_options_is_refused():
    """A column needs an explicit threshold, minimum vertical coverage and tolerance."""
    case = CASES["f1-s1"]
    spec = spec_with(case, spatial_rule="column_projection",
                     spatial_params=(("depth_min_m", 0.0), ("depth_max_m", 10.0)))
    with pytest.raises(ValidationError, match="column_threshold"):
        build_coupling_graph(*inputs(case), spec)


@pytest.mark.parametrize("kw,match", [
    ({"pairs": "x"}, "pairs is only valid"),
    ({"time_matching": "date"}, "time_matching='exact'"),
    ({"on_day_definition_mismatch": "maybe"}, "on_day_definition_mismatch"),
    ({"max_working_bytes": 0}, "max_working_bytes"),
    ({"provenance": "x"}, "provenance must be a Provenance"),
    ({"phases": "x"}, "phases must be a CompoundPhase"),
    ({"window": ("x",)}, "window must be"),
])
def test_bad_arguments_of_same_support(kw, match):
    case = CASES["f1-s1"]
    args = {"window": None, **kw}
    with pytest.raises(ValidationError, match=match):
        build_coupling_graph(*inputs(case), coupling_spec(case), **args)


def test_coastal_needs_its_table():
    case = CASES["f3"]
    with pytest.raises(ValidationError, match="needs pairs"):
        build_coupling_graph(*inputs(case), coupling_spec(case))
    other = CASES["f1-foreign-unit"].pairs
    with pytest.raises(ValidationError, match="checksum differs"):
        build_coupling_graph(*inputs(case), coupling_spec(case), pairs=other)


def test_a_point_temporal_pair_is_required():
    case = CASES["f1-s1"]
    with pytest.raises(ValidationError, match="ahw must be"):
        build_coupling_graph(case.ahw.mask, inputs(case)[1], coupling_spec(case))


def test_swapped_phenomena_and_mixed_modes_are_refused():
    case, monitoring = CASES["f1-s1"], CASES["f6-cut10"]
    with pytest.raises(ValidationError):
        build_coupling_graph(inputs(case)[1], inputs(case)[0], coupling_spec(case))
    with pytest.raises(ValidationError, match="analysis_mode|identical daily times|same"):
        build_coupling_graph(inputs(monitoring)[0], inputs(case)[1], coupling_spec(case))


def test_coastal_inputs_are_refused_by_same_support():
    case = CASES["f3"]
    spec = spec_with(case, spatial_rule="same_support", spatial_params=())
    with pytest.raises(ValidationError, match="air_over_ocean|dimensions"):
        build_coupling_graph(*inputs(case), spec)


def test_a_provenance_without_the_masks_or_with_a_source_id_is_refused():
    case = CASES["f1-s1"]
    with pytest.raises(ValidationError, match="parents"):
        build(case, provenance=xhw.Provenance.new(parents=("x",)))
    parents = (case.ahw.mask.provenance.run_id, case.marine.mask.provenance.run_id)
    clash = dataclasses.replace(xhw.Provenance.new(parents=parents), run_id=parents[0])
    with pytest.raises(ValidationError, match="collides"):
        build(case, provenance=clash)


def test_the_budget_stops_before_building():
    case = CASES["f3"]
    with pytest.raises(MemoryError, match="budget is 1"):
        build(case, max_working_bytes=1)
    edges_only = build(case).dataset
    need = edges_only.attrs["execution_summary"]
    assert '"E":4' in need


@pytest.mark.parametrize("field,edit", [
    ("window_start", lambda case: dict(window=(analysis_window(case)[0] + np.timedelta64(1, "D"),
                                               analysis_window(case)[1]))),
    ("lag_window_days", lambda case: dict(spec=dict(lag_window_days=(-1, 1)))),
    ("min_phase_days", lambda case: dict(spec=dict(min_phase_days=2))),
])
def test_an_incompatible_phase_product_names_the_field(field, edit):
    case = CASES["f3"]
    change = edit(case)
    spec = dataclasses.replace(coupling_spec(case), strategy="mask_first",
                               max_separation_days=None, **change.get("spec", {}))
    phases = xhw.build_compound_phases(*inputs(case), spec,
                                       window=change.get("window", analysis_window(case)),
                                       pairs=case.pairs)
    with pytest.raises(ValidationError, match=f"incompatible CompoundPhase: {field}"):
        build(case, phases=phases)


def test_a_phase_product_of_another_table_is_refused():
    case = CASES["f3"]
    table = xhw.build_nearest_sea_pairs(case.ahw.mask, case.marine.mask, max_distance_km=50.0)
    spec = dataclasses.replace(coupling_spec(case), strategy="mask_first",
                               max_separation_days=None,
                               spatial_params=(("pairs_table", table.checksum),
                                               ("max_distance_km", 50.0)))
    phases = xhw.build_compound_phases(*inputs(case), spec, window=analysis_window(case),
                                       pairs=table)
    with pytest.raises(ValidationError, match="incompatible CompoundPhase: spatial_params"):
        build(case, phases=phases)


# --- order of the catalog rows -------------------------------------------------------------------

def shuffled(fixture, order):
    cat = fixture.catalog
    ds = cat.dataset.isel(event=order)
    return xhw.EventCatalog.from_dataset(ds, mask=fixture.mask, granularity=cat.granularity,
                                         analysis_mode=cat.analysis_mode,
                                         provenance=cat.provenance)


def test_shuffled_catalog_rows_give_the_same_tables():
    case = CASES["f3"]
    graph = build(case)
    a = shuffled(case.ahw, [1, 0])
    m = shuffled(case.marine, [1, 0])
    again = build_coupling_graph((case.ahw.mask, a), (case.marine.mask, m), coupling_spec(case),
                                 window=analysis_window(case), pairs=case.pairs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        same_tables(graph, again)


# --- edge classification ---------------------------------------------------------------------

def node_row(graph, side: int) -> dict:
    ds = graph.dataset
    k = int(np.flatnonzero(ds["node_side"].values == side)[0])
    return {name[5:]: ds[name].values[k].item() for name in ds.data_vars
            if ds[name].dims == ("node",)}


def test_own_gap_without_data_keeps_both_nodes_undetermined_under_exceedance():
    for name in ("f8-own-gap-exceedance", "f8-own-gap-mirror"):
        graph = build(CASES[name])
        for side in (0, 1):
            row = node_row(graph, side)
            assert row["search_status"] == 1 and row["search_reason"] & R_UNKNOWN_DAY, name


def test_own_gap_under_membership_gives_witnesses_without_valid_air_data():
    ds = build(CASES["f8-own-gap-event_membership"]).dataset
    assert ds["witness_valid_a"].values.tolist() == [False, False]
    assert ds["witness_valid_m"].values.tolist() == [True, True]
    assert ds["witness_joined_gap_a"].values.tolist() == [True, True]


def test_a_catalog_without_the_row_of_a_membership_run_is_refused():
    case = CASES["f4-a-in-m"]
    cat = case.marine.catalog
    dropped = xhw.EventCatalog.from_dataset(
        cat.dataset.isel(event=[]), mask=case.marine.mask, granularity=cat.granularity,
        analysis_mode=cat.analysis_mode, provenance=cat.provenance)
    with pytest.raises(InvariantError, match="catalog does not match mask"):
        build_coupling_graph(inputs(case)[0], (case.marine.mask, dropped), coupling_spec(case),
                             window=analysis_window(case))


def test_the_contrary_end_of_a_pending_precedence_is_a_pending_unit_day():
    row = node_row(build(CASES["f1-censored-start"]), 0)
    # horizon [1, 7] of A1: day 6 unknown (no marine data), day 7 the pending start of M1
    assert row["search_unknown_days"] == 1 and row["search_pending_days"] == 1
    assert row["search_evaluable_days"] == 5 and row["search_status"] == 1


@pytest.mark.parametrize("name,cause", [("f7-context-flank-invalid", R_UNKNOWN_DAY),
                                        ("f7-context-flank-window", R_WINDOW_LIMIT)])
def test_the_cause_of_a_qualification_context_is_recorded(name, cause):
    row = node_row(build(CASES[name]), 0)
    assert row["search_status"] == 1
    assert row["search_reason"] & R_CONTEXT and row["search_reason"] & cause
    # the flank (day 7) is outside the horizon [2, 6]: it adds no required unit-day
    assert row["search_required_days"] == 5


def test_a_huge_separation_is_counted_by_intervals():
    S = 10**9
    case = _pair("huge-s", ((3, 5),), (), Expected({}, {}), last=9, S=S)
    row = node_row(build(case), 0)
    required = (5 + S + 1) - (3 - S - 1) + 1
    assert row["search_required_days"] == required
    assert row["search_uncovered_days"] == required - 10       # the source holds days 0-9
    assert row["search_evaluable_days"] == 10
    assert row["search_status"] == 1 and row["search_reason"] & R_SOURCE_LIMIT


# --- graph validation -------------------------------------------------------------------------

def edited(graph, **columns):
    ds = graph.to_dataset()
    for name, edit in columns.items():
        values = np.array(ds[name].values, copy=True)
        values = edit(values) if callable(edit) else edit
        ds[name] = (ds[name].dims, values, ds[name].attrs)
    return ds


def test_cg01_two_atmospheric_and_three_marine_nodes_pass_the_index_check():
    case = _pair("two-three", ((1, 3), (8, 10)), ((1, 5), (8, 12), (16, 20)), Expected({}, {}),
                 last=22)
    graph = build(case)
    ds = graph.dataset
    assert (ds["node_side"].values == 0).sum() == 2 and (ds["node_side"].values == 1).sum() == 3
    graph.check_invariants()


def test_cg02_an_edge_without_witnesses_fails():
    graph = build(CASES["f1-s1"])
    ds = graph.to_dataset().isel(witness=[])
    ds["edge_n_witnesses"] = ds["edge_n_witnesses"] * 0
    with pytest.raises(InvariantError, match="invariant 9: every edge needs at least one witness"):
        CouplingGraph.from_dataset(ds).check_invariants()


def test_cg03_a_coastal_witness_in_another_pair_fails_against_the_table():
    case = CASES["f3"]
    graph = build(case)
    ds = graph.to_dataset()
    units = np.array(ds["witness_unit"].values, copy=True)
    first = ds["witness_edge"].values == 1          # A1-M1 lives in pair 0 (L1-O1)
    assert set(units[first].tolist()) == {0}
    units[first] = 1                                 # L1-O2: order and uniqueness kept
    ds["witness_unit"] = ds["witness_unit"].copy(data=units)
    tampered = CouplingGraph.from_dataset(ds)
    tampered.check_invariants()                      # the table is not inside the graph
    with pytest.raises(InvariantError, match=r"invariant 9: witness row 0 \(edge 1\) lies in "
                                             r"unit 1"):
        tampered.check_against(*inputs(case), pairs=case.pairs)


def test_cg06_check_against_compares_the_phase_product_given():
    case = CASES["f8-exceedance"]
    phases = twin_phases(case)
    graph = build(case, phases=phases)
    graph.check_against(*inputs(case), phases=phases)
    ds = graph.to_dataset()
    ds.attrs["source_phase_run_id"] = "other"
    with pytest.raises(InvariantError, match="source_phase_run_id"):
        CouplingGraph.from_dataset(ds).check_against(*inputs(case), phases=phases)


def test_cg06_check_against_compares_the_sources_of_each_side():
    case, other = CASES["f1-s1"], CASES["f1-lag-window"]
    graph = build(case)
    with pytest.raises(InvariantError, match="source_mask_run_id_a"):
        graph.check_against(*inputs(other))


@pytest.mark.parametrize("name,value,match", [
    ("max_separation_days", 7, "max_separation_days"),
    ("membership_basis", "exceedance", "membership_basis"),
    ("min_phase_days", 3, "min_phase_days"),
    ("graph_run_id", "other", "graph_run_id"),
    ("grid_id_a", "sha256:" + "0" * 64, "grid_id_a"),
])
def test_cg07_one_attribute_changed_alone_is_refused_on_reading(name, value, match):
    ds = build(CASES["f1-s1"]).to_dataset()
    ds.attrs[name] = value
    with pytest.raises(SchemaError, match=match):
        CouplingGraph.from_dataset(ds)


def test_cg07_codes_and_units_are_checked_against_the_schema():
    ds = build(CASES["f1-s1"]).to_dataset()
    ds["edge_status"].attrs["flag_meanings"] = "pending accepted"
    with pytest.raises(SchemaError, match="edge_status"):
        CouplingGraph.from_dataset(ds)
    ds = build(CASES["f1-s1"]).to_dataset()
    ds["edge_area_time_native_a"].attrs["units"] = "km2 day"
    with pytest.raises(SchemaError, match="m2 day"):
        CouplingGraph.from_dataset(ds)


def test_cg07_source_windows_and_the_cutoff_are_emitted():
    retro = build(CASES["f1-s1"]).dataset.attrs
    mon = build(CASES["f6-cut9"]).dataset.attrs
    assert retro["source_window_end_a"] == "2000-01-11T00:00:00.000000000"
    assert "analysis_cutoff" not in retro
    assert mon["analysis_cutoff"] == mon["source_window_end_a"]
    assert mon["analysis_cutoff"] == "2000-01-09T00:00:00.000000000"


def test_cg08_a_filled_witness_day_survives_netcdf(tmp_path):
    case = CASES["f4-equal"]
    mask = case.ahw.mask
    ds = mask.dataset.copy()
    filled = np.zeros(ds["valid"].shape, bool)
    filled[4] = True                                 # day 4 of A: valid, but filled
    ds["filled"] = (ds["valid"].dims, filled)
    refilled = xhw.XMask.from_dataset(ds, grid=mask.grid, definition=mask.definition,
                                      baseline=mask.baseline, provenance=mask.provenance)
    graph = build_coupling_graph((refilled, case.ahw.catalog), inputs(case)[1],
                                 coupling_spec(case), window=analysis_window(case))
    path = tmp_path / "graph.nc"
    graph.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf") as opened:
        back = CouplingGraph.from_dataset(opened.load()).dataset
    days = day_number(back["witness_day_a"].values).tolist()
    assert dict(zip(days, back["witness_filled_a"].values.tolist())) == {
        4: True, 5: False, 6: False, 7: False, 8: False}
    assert not back["witness_filled_m"].values.any()
    assert back["witness_valid_a"].values.all()


def test_cg09_the_edge_view_derives_the_ratios():
    view = build(CASES["f4-a-in-m"]).edge_view(1)
    # A 4-6 inside M 1-10: i/u = 3/10, D/TA = 3/3, D/TM = 3/10; no area -> NaN
    assert float(view["ratio_interval_iou"]) == pytest.approx(0.3)
    assert float(view["ratio_active_iou"]) == pytest.approx(0.3)
    assert float(view["ratio_contact_a"]) == 1.0
    assert float(view["ratio_contact_m"]) == pytest.approx(0.3)
    assert np.isnan(float(view["ratio_area_n_q_a"]))
    assert np.isnan(float(view["ratio_area_q_native_m"]))
    gap = build(CASES["f8-own-gap-event_membership"]).edge_view(1)
    assert np.isnan(float(gap["ratio_contact_m_joint_valid"]))     # 0 / 0: no valid A on 6-7
    assert float(gap["ratio_contact_a_joint_valid"]) == 0.0         # 0 / 8


def test_cg10_a_newer_minor_keeps_its_version_and_extra_column():
    case = CASES["f3"]
    ds = build(case).to_dataset()
    ds.attrs["xhw_schema_version"] = "0.9"
    ds["edge_extra_score"] = ("edge", np.arange(ds.sizes["edge"], dtype=float))
    with pytest.warns(xhw.XHWSchemaWarning):
        graph = CouplingGraph.from_dataset(ds)
    graph.check_invariants()
    graph.check_against(*inputs(case), pairs=case.pairs)      # known requirements only
    again = graph.to_dataset()
    assert again.attrs["xhw_schema_version"] == "0.9" and "edge_extra_score" in again


def test_cg11_object_strings_are_accepted_and_non_text_objects_refused():
    case = CASES["f1-s1"]
    graph = build(case)
    ds = graph.to_dataset()
    ds["node_catalog_run_id"] = ("node", np.array(ds["node_catalog_run_id"].values.tolist(),
                                                  dtype=object))
    CouplingGraph.from_dataset(ds).check_against(*inputs(case))
    ds["node_catalog_run_id"] = ("node", np.array([1, 2], dtype=object))
    with pytest.raises(SchemaError, match="node_catalog_run_id"):
        CouplingGraph.from_dataset(ds)


def test_cg12_an_edge_to_a_missing_node_names_the_edge():
    graph = CouplingGraph.from_dataset(edited(build(CASES["f1-s1"]), edge_node_m=np.array([999])))
    with pytest.raises(InvariantError, match=r"invariant 4: edges \[1\] refer to missing nodes"):
        graph.check_invariants()


def test_cg13_a_pending_edge_with_an_unqualified_parent_fails():
    graph = build(CASES["f1-censored-end"])
    side = graph.dataset["node_side"].values
    ds = edited(graph, node_qualified=lambda v: np.where(side == 0, False, v))
    with pytest.raises(InvariantError, match="invariant 4: an edge"):
        CouplingGraph.from_dataset(ds).check_invariants()


def test_cg13_a_subtype_excluded_by_the_known_ends_fails_despite_a_censored_start():
    # F5 censored: M starts on day 1 or earlier and ends on 10, A is 4-6: only a_in_m is possible
    graph = build(CASES["f5-censored"])
    ds = edited(graph, edge_temporal_subtype=np.array([4], np.int8))
    with pytest.raises(InvariantError, match="invariant 6: edge 1"):
        CouplingGraph.from_dataset(ds).check_invariants()


def test_cg14_a_window_between_stamps_or_after_the_source_is_refused():
    case = CASES["f1-s1"]
    graph = build(case)
    ds = graph.to_dataset()
    ds.attrs["window_start"] = "1999-12-31T01:00:00"     # between two daily stamps
    with pytest.raises(InvariantError, match="window_start .* is not a day"):
        CouplingGraph.from_dataset(ds).check_against(*inputs(case))
    late = dataclasses.replace(graph, window_end="2000-03-01T00:00:00")
    with pytest.raises(InvariantError, match="window_end .* is not a day"):
        late.check_against(*inputs(case))


def test_cg15_check_against_takes_the_budget_of_the_rebuild():
    case = CASES["f3"]
    graph = build(case, max_working_bytes=10**7)
    graph.check_against(*inputs(case), pairs=case.pairs, max_working_bytes=10**7)
    with pytest.raises(MemoryError, match="budget is 1000"):
        graph.check_against(*inputs(case), pairs=case.pairs, max_working_bytes=1000)


# --- graph invariants and input compatibility ------------------------------------------------

def summary(graph) -> dict:
    return json.loads(graph.dataset.attrs["execution_summary"])


def phases_with(case, edit):
    """The corresponding CompoundPhase with one column edited and read back."""
    ds = twin_phases(case).to_dataset()
    edit(ds)
    return CompoundPhase.from_dataset(ds)


def test_f01_an_inconsistent_phase_product_is_refused():
    def longer(ds):
        ds["phase_duration_days"] = ds["phase_duration_days"] + 1

    case = CASES["f8-exceedance"]
    with pytest.raises(InvariantError):
        build(case, phases=phases_with(case, longer))


@pytest.mark.parametrize("side", ["a", "m"])
def test_f02_relation_starts_are_checked_against_the_catalogs(side):
    def shifted(ds):
        name = f"relation_start_{side}"
        ds[name] = ds[name] + np.timedelta64(1, "h")

    case = CASES["f8-exceedance"]
    with pytest.raises(ValidationError, match=f"relation_start_{side}"):
        build(case, phases=phases_with(case, shifted))


def test_f03_the_marine_clock_of_a_coastal_product_is_compared():
    def later(ds):
        ds["time_stamp_m"] = ds["time_stamp_m"] + np.timedelta64(1, "h")    # same date

    case = CASES["f3"]
    with pytest.raises(ValidationError, match="incompatible CompoundPhase: time_stamp_m"):
        build(case, phases=phases_with(case, later))


def test_f04_permuted_marine_dims_keep_the_location_shape_by_name():
    def side(kind, run_id, domain, runs):
        cells = tuple(CellSpec(f"c{k}", runs if k == 2 else (), lat=0.0, lon=float(k))
                      for k in range(3))
        return make_side(kind, cells, last=7, run_id=run_id, domain=domain).fixture

    air = side("a", "perm-ahw", "air_over_ocean", ((2, 4),))
    sea = side("m", "perm-mhw", "ocean", ((1, 5),))
    mask, cat = sea.mask, sea.catalog
    moved = xhw.XMask.from_dataset(mask.dataset.transpose("time", "x", "y"),
                                   grid=dataclasses.replace(mask.grid, spatial_dims=("x", "y")),
                                   definition=mask.definition, baseline=mask.baseline,
                                   provenance=mask.provenance)
    moved_cat = xhw.EventCatalog.from_dataset(cat.dataset, mask=moved, granularity=cat.granularity,
                                              analysis_mode=cat.analysis_mode,
                                              provenance=cat.provenance)
    spec = xhw.CouplingSpec(strategy="event_first", phenomena=("ahw", "mhw"),
                            spatial_rule="same_support", spatial_params=(),
                            lag_window_days=(-10, 10), membership_basis="event_membership",
                            min_phase_days=1, matching="many_to_many", max_separation_days=1)
    graph = build_coupling_graph((air.mask, air.catalog), (moved, moved_cat), spec)
    graph.check_invariants()
    ds = graph.dataset
    assert json.loads(ds.attrs["location_shape_m"]) == [3, 1]          # (x, y), by name
    marine = ds["node_side"].values == 1
    assert ds["node_index_m_x"].values[marine].tolist() == [2]
    assert ds.sizes["edge"] == 1


def test_f05_many_units_and_no_events_are_refused_before_building():
    cells = tuple(CellSpec(f"c{k}", (), lat=0.0, lon=0.01 * k) for k in range(400))
    air = make_side("a", cells, last=1, run_id="many-ahw", domain="air_over_ocean").fixture
    sea = make_side("m", cells, last=1, run_id="many-mhw", domain="ocean").fixture
    spec = xhw.CouplingSpec(strategy="event_first", phenomena=("ahw", "mhw"),
                            spatial_rule="same_support", spatial_params=(),
                            lag_window_days=(-10, 10), membership_basis="event_membership",
                            min_phase_days=1, matching="many_to_many", max_separation_days=1)
    old_estimate = 6 * 2 * 800                     # the input arrays only (T = 2, 800 cells)
    with pytest.raises(MemoryError, match="geometry, units"):
        build_coupling_graph((air.mask, air.catalog), (sea.mask, sea.catalog), spec,
                             max_working_bytes=old_estimate + 1)


def test_f06_links_are_budgeted_only_with_a_phase_product():
    case = CASES["f8-exceedance"]
    without = summary(build(case))
    assert without["counts"]["P"] == 0 and without["estimated_bytes_by_part"]["links"] == 0
    with_phases = summary(build(case, phases=twin_phases(case)))
    assert with_phases["counts"]["P"] == 2                          # counted in the first pass
    assert with_phases["estimated_bytes_by_part"]["phase_field"] > 0
    with pytest.raises(MemoryError, match="budget"):
        build(case, phases=twin_phases(case), max_working_bytes=without["estimated_bytes"])


def test_f07_the_width_of_the_run_ids_is_budgeted():
    case = CASES["f1-s1"]
    cat = case.ahw.catalog
    long_cat = xhw.EventCatalog.from_dataset(
        cat.dataset, mask=case.ahw.mask, granularity=cat.granularity,
        analysis_mode=cat.analysis_mode,
        provenance=provenance("r" * 400, parents=(case.ahw.mask.provenance.run_id,)))
    short = summary(build(case))["estimated_bytes_by_part"]["nodes"]
    graph = build_coupling_graph((case.ahw.mask, long_cat), inputs(case)[1], coupling_spec(case),
                                 window=analysis_window(case))
    assert summary(graph)["estimated_bytes_by_part"]["nodes"] > short + 2 * 4 * 300


def test_f08_the_run_of_the_phase_product_is_not_a_graph_run():
    case = CASES["f8-exceedance"]
    phases = twin_phases(case)
    with pytest.raises(ValidationError, match="collides"):
        build(case, phases=phases, provenance=phases.provenance)


def test_f10_the_summary_tells_two_empty_graphs_apart():
    by_index = summary(build(CASES["f1-s0"]))            # separation 1 > S = 0: never examined
    candidate = summary(build(CASES["f6-cut7"]))         # examined, the marine row is a candidate
    assert by_index["counts"]["E"] == candidate["counts"]["E"] == 0
    assert by_index["index"] == {"pairs_examined": 0, "pairs_excluded_by_index": 1}
    assert candidate["index"] == {"pairs_examined": 1, "pairs_excluded_by_index": 0}
    assert candidate["outcomes"] == {"candidate_parent": 1} and by_index["outcomes"] == {}


def test_f11_the_temporal_index_examines_only_the_feasible_intervals():
    a_runs = tuple((10 * k + 1, 10 * k + 3) for k in range(5))
    m_runs = tuple((10 * k + 5, 10 * k + 9) for k in range(5))
    graph = build(_pair("sparse", a_runs, m_runs, Expected({}, {}), last=52, S=1))
    stats = summary(graph)
    # A_k (10k+1..10k+3) meets only M_k (starts 10k+5) and M_(k-1) (ends 10k-1): 9 of 25 pairs
    assert stats["index"] == {"pairs_examined": 9, "pairs_excluded_by_index": 16}
    assert stats["outcomes"] == {"precedence_accepted": 9}
    assert graph.dataset.sizes["edge"] == 9


def test_f12_a_horizon_that_does_not_fit_in_int64_is_refused():
    case = CASES["f1-s1"]
    spec = dataclasses.replace(coupling_spec(case), max_separation_days=(1 << 63) - 1)
    with pytest.raises(ValidationError, match="node_search_required_days would exceed int64"):
        build_coupling_graph(*inputs(case), spec, window=analysis_window(case))


def test_h1_a_candidate_stuck_on_a_past_missing_day_is_undetermined():
    row = node_row(build(CASES["f6-candidate-past-flank"]), 0)
    assert row["search_status"] == 1
    assert row["search_reason"] & R_CANDIDATE and row["search_reason"] & R_CONTEXT
    assert row["search_reason"] & R_UNKNOWN_DAY
    assert node_row(build(CASES["f6-candidate-at-cut6"]), 0)["search_status"] == 2


def test_h2_every_cause_of_a_day_is_a_reason():
    case = _pair("h2", ((2, 5), (8, 11)), (), Expected({}, {}), last=14, S=0, basis="exceedance",
                 a={"mem_runs": ((2, 11),), "invalid": (6, 7), "max_gap_days": 2},
                 m={"candidates": ((6, 6),), "invalid": (7,)})
    row = node_row(build(case), 0)
    assert row["search_unknown_days"] == 2
    assert row["search_reason"] & R_UNKNOWN_DAY and row["search_reason"] & R_CONTEXT


def test_h3_a_limit_between_the_old_and_the_new_estimate_fails():
    case = CASES["f3"]
    c = summary(build(case))["counts"]
    old = 6 * c["T"] * c["cells"] + 192 * c["N"] + 320 * c["E"] + 96 * c["K"]
    with pytest.raises(MemoryError):
        build(case, max_working_bytes=old + 1)


def shifted_side(fixture, delta):
    """The same side with every stamp moved by `delta`; the catalog is read back from its
    serialized form, whose window follows the axis."""
    mask, cat = fixture.mask, fixture.catalog
    times = mask.dataset["time"].values + delta
    moved = xhw.XMask.from_dataset(
        mask.dataset.assign_coords(time=times), grid=mask.grid, definition=mask.definition,
        baseline=mask.baseline, provenance=mask.provenance)
    rows = cat.to_dataset()
    for name in ("start", "end"):
        rows[name] = rows[name] + delta
    rows.attrs["window_start"] = str(np.datetime_as_string(times[0], unit="s"))
    rows.attrs["window_end"] = str(np.datetime_as_string(times[-1], unit="s"))
    return moved, xhw.EventCatalog.from_dataset(rows)


def test_cg_r01_a_noon_axis_survives_build_read_and_check():
    """Build, read and check a graph with daily timestamps at noon."""
    case = CASES["f1-s1"]
    delta = np.timedelta64(12, "h")
    ahw, mhw = shifted_side(case.ahw, delta), shifted_side(case.marine, delta)
    graph = build_coupling_graph(ahw, mhw, coupling_spec(case))
    assert graph.window_start.startswith("1999-12-31T12:00:00")
    back = CouplingGraph.from_dataset(graph.to_dataset())
    back.check_against(ahw, mhw)


def test_cg_r01_a_fraction_of_a_second_is_refused_on_entry():
    """Reject daily timestamps with fractional seconds before building a catalog or graph."""
    case = CASES["f1-s1"]
    with pytest.raises(ValidationError, match="fraction of a second"):
        shifted_side(case.ahw, np.timedelta64(123, "ms"))


def test_cg_r02_complete_no_match_only_with_known_unmatched():
    graph = build(CASES["f1-s1"])
    ds = edited(graph, node_search_reason=lambda v: (v | R_COMPLETE).astype(np.uint16))
    with pytest.raises(InvariantError, match="invariant 12: complete_no_match"):
        CouplingGraph.from_dataset(ds).check_invariants()


def test_cg_r03_a_precedence_keeps_activity_on_its_end_days():
    graph = build(CASES["f1-s1"])
    d = graph.dataset
    ds = edited(graph, edge_active_days_a=np.array([0]),
                edge_active_days_a_joint_valid=np.array([0]),
                edge_active_union_days=d["edge_active_days_m"].values.copy(),
                edge_active_union_days_joint_valid=d["edge_active_days_m_joint_valid"].values.copy())
    with pytest.raises(InvariantError, match="invariant 10: every edge has activity"):
        CouplingGraph.from_dataset(ds).check_invariants()


def test_cg_r04_the_endpoint_witness_has_the_exact_stamp_of_its_parent():
    graph = build(CASES["f1-s1"])
    ds = edited(graph, witness_day_m=lambda v: v + np.timedelta64(1, "h"))
    with pytest.raises(InvariantError, match="invariant 9: endpoint witness rows"):
        CouplingGraph.from_dataset(ds).check_invariants()


def test_cg_r05_gap_counts_are_zero_under_exceedance():
    graph = build(CASES["f8-exceedance"])
    ds = edited(graph, edge_contact_gap_missing_days=np.array([1]))
    with pytest.raises(InvariantError, match="must be 0 under the exceedance basis"):
        CouplingGraph.from_dataset(ds).check_invariants()


def test_cg_r05_gap_counts_follow_the_witnesses_under_membership():
    graph = build(CASES["f8-invalid-gap-day"])
    assert int(graph.dataset["edge_contact_gap_missing_days"].values[0]) == 1
    ds = edited(graph, edge_contact_gap_missing_days=np.array([0]))
    with pytest.raises(InvariantError, match="joined gap without data"):
        CouplingGraph.from_dataset(ds).check_invariants()


def test_cg_r06_phase_numbers_start_at_one():
    case = CASES["f8-exceedance"]
    graph = build(case, phases=twin_phases(case))
    ds = edited(graph, edge_phase_number=lambda v: (v - v.min()).astype(np.int32))
    with pytest.raises(
        InvariantError, match="invariant 13: CompoundPhase numbers its phases from 1"
    ):
        CouplingGraph.from_dataset(ds).check_invariants()


@pytest.mark.parametrize("name,attr", [("f1-s1", "granularity_a"), ("f1-s1", "phenomenon_m"),
                                       ("f3", "pairs_schema_version")])
def test_cg_r07_one_missing_attribute_is_refused(name, attr):
    ds = build(CASES[name]).to_dataset()
    del ds.attrs[attr]
    with pytest.raises(SchemaError, match=attr):
        CouplingGraph.from_dataset(ds)


def test_cg_r08_out_of_range_indices_and_missing_nodes_give_invariant_errors():
    graph = build(CASES["f1-s1"])
    side = graph.dataset["node_side"].values
    ds = edited(graph, node_index_a_x=lambda v: np.where(side == 0, 999, v))
    with pytest.raises(InvariantError, match=r"invariant 2: .*\(nodes \[1\]\)"):
        CouplingGraph.from_dataset(ds).check_invariants()
    case = CASES["f3"]
    broken = CouplingGraph.from_dataset(edited(build(case), edge_node_m=lambda v: v * 0 + 999))
    with pytest.raises(InvariantError, match="invariant 4: edges"):
        broken.check_against(*inputs(case), pairs=case.pairs)


# --- build options and memory limits ----------------------------------------------------------

def with_axis_labels(fixture, y=10, x=20):
    """The same side with labels on its spatial axes (dimension coordinates)."""
    mask, cat = fixture.mask, fixture.catalog
    ds = mask.dataset.assign_coords(y=("y", [y]), x=("x", [x]))
    moved = xhw.XMask.from_dataset(ds, grid=mask.grid, definition=mask.definition,
                                   baseline=mask.baseline, provenance=mask.provenance)
    return moved, xhw.EventCatalog.from_dataset(cat.dataset, mask=moved,
                                                granularity=cat.granularity,
                                                analysis_mode=cat.analysis_mode,
                                                provenance=cat.provenance)


def test_f03_a_phase_product_without_the_source_latitude_is_refused():
    case = CASES["f8-membership"]

    def drop(ds):
        return ds.drop_vars("lat")

    ds = drop(twin_phases(case).to_dataset())
    with pytest.raises(ValidationError, match="coordinate 'lat' of the source is missing"):
        build(case, phases=CompoundPhase.from_dataset(ds))


def test_f03_a_phase_product_with_other_axis_labels_is_refused():
    case = CASES["f8-membership"]
    ahw, mhw = with_axis_labels(case.ahw), with_axis_labels(case.marine)
    spec = dataclasses.replace(coupling_spec(case), strategy="mask_first",
                               max_separation_days=None)
    phases = xhw.build_compound_phases(ahw, mhw, spec, window=analysis_window(case))
    graph = build_coupling_graph(ahw, mhw, coupling_spec(case), window=analysis_window(case),
                                 phases=phases)
    assert graph.dataset.sizes["edge_phase"] == 1
    ds = phases.to_dataset().assign_coords(x=("x", [21]))
    with pytest.raises(ValidationError, match="coordinate x"):
        build_coupling_graph(ahw, mhw, coupling_spec(case), window=analysis_window(case),
                             phases=CompoundPhase.from_dataset(ds))


def test_f05a_a_one_byte_budget_stops_before_the_coastal_validation(monkeypatch):
    def forbidden(self):
        raise AssertionError("the content of the pairs table was validated")

    monkeypatch.setattr(xhw.PairsTable, "check_invariants", forbidden)
    with pytest.raises(MemoryError, match="budget is 1"):
        build(CASES["f3"], max_working_bytes=1)


def test_f05b_the_unit_index_estimate_covers_the_measured_size():
    """400 common cells, no events: check the limit on unit-index memory."""
    cells = tuple(CellSpec(f"c{k}", (), lat=0.0, lon=0.01 * k) for k in range(400))
    air = make_side("a", cells, last=0, run_id="u400-ahw", domain="air_over_ocean").fixture
    sea = make_side("m", cells, last=0, run_id="u400-mhw", domain="ocean").fixture
    spec = xhw.CouplingSpec(strategy="event_first", phenomena=("ahw", "mhw"),
                            spatial_rule="same_support", spatial_params=(),
                            lag_window_days=(-10, 10), membership_basis="event_membership",
                            min_phase_days=1, matching="many_to_many", max_separation_days=1)
    graph = build_coupling_graph((air.mask, air.catalog), (sea.mask, sea.catalog), spec)
    assert summary(graph)["estimated_bytes_by_part"]["units"] >= 161880


def test_f07_the_node_estimate_covers_the_measured_size():
    """40 atmospheric nodes, no edges: check the limit on node-row memory."""
    air_cells = tuple(CellSpec(f"c{k}", ((1, 3),), lat=0.0, lon=0.01 * k) for k in range(40))
    sea_cells = tuple(CellSpec(f"c{k}", (), lat=0.0, lon=0.01 * k) for k in range(40))
    air = make_side("a", air_cells, last=5, run_id="n40-ahw", domain="air_over_ocean").fixture
    sea = make_side("m", sea_cells, last=5, run_id="n40-mhw", domain="ocean").fixture
    spec = xhw.CouplingSpec(strategy="event_first", phenomena=("ahw", "mhw"),
                            spatial_rule="same_support", spatial_params=(),
                            lag_window_days=(-10, 10), membership_basis="event_membership",
                            min_phase_days=1, matching="many_to_many", max_separation_days=1)
    graph = build_coupling_graph((air.mask, air.catalog), (sea.mask, sea.catalog), spec)
    s = summary(graph)
    assert s["counts"]["N"] == 40 and s["counts"]["E"] == 0
    assert s["estimated_bytes_by_part"]["nodes"] >= 33336


def test_f06_the_check_of_the_phase_product_is_budgeted():
    case = CASES["f8-exceedance"]
    graph = build(case, phases=twin_phases(case))
    parts = summary(graph)["estimated_bytes_by_part"]
    assert parts["phase_check"] > 0
    with pytest.raises(MemoryError, match="budget"):
        build(case, phases=twin_phases(case),
              max_working_bytes=summary(graph)["estimated_bytes"] - parts["phase_check"])


def test_f12_an_empty_selection_passes_with_a_huge_separation():
    case = CASES["f1-s1"]
    last = analysis_window(case)[1]
    spec = dataclasses.replace(coupling_spec(case), max_separation_days=1 << 62)
    graph = build_coupling_graph(*inputs(case), spec, window=(last, last))
    assert graph.dataset.sizes["node"] == 0 and graph.dataset.sizes["edge"] == 0


# --- coupling grid ----------------------------------------------------------------------------

REAL = {name: build_() for name, build_ in REAL_CASES.items()}
GRID = {name: case for name, case in REAL.items() if case.rule == "coupling_grid"}


def grid_spec(case, *, theta=None, strategy="event_first"):
    return xhw.CouplingSpec(
        strategy=strategy, phenomena=("ahw", "mhw"), spatial_rule="coupling_grid",
        spatial_params=(("grid", case.overlap.checksum), ("remap", "fractional_coverage"),
                        ("binarization_threshold", case.theta if theta is None else theta)),
        lag_window_days=case.params.lag_window, membership_basis=case.params.basis,
        min_phase_days=case.params.min_phase_days, matching="many_to_many",
        max_separation_days=case.params.max_separation_days if strategy == "event_first"
        else None)


def grid_inputs(case):
    return (case.a.mask, case.a.catalog), (case.m.mask, case.m.catalog)


def grid_window(case):
    w0, w1 = case.params.window
    return tuple((ORIGIN + np.timedelta64(d, "D")).astype("datetime64[ns]") for d in (w0, w1))


def grid_build(case, *, theta=None, eps=None, phases=None, **kw):
    return build_coupling_graph(*grid_inputs(case), grid_spec(case, theta=theta),
                                window=grid_window(case), overlap=case.overlap,
                                tolerance=case.epsilon if eps is None else eps, phases=phases,
                                **kw)


def grid_twin(case, eps=None):
    return xhw.build_compound_phases(*grid_inputs(case), grid_spec(case, strategy="mask_first"),
                                     window=grid_window(case), overlap=case.overlap,
                                     tolerance=case.epsilon if eps is None else eps)


def grid_label(case):
    tab = case.overlap.dataset
    first = case.overlap.first_pieces()
    shape = tuple(int(case.m.mask.dataset.sizes[d]) for d in case.overlap.target_dims)
    cells = np.ravel_multi_index(tuple(tab[f"piece_dst_index_{d}"].values[first]
                                       for d in case.overlap.target_dims), shape)
    return lambda unit: case.units[int(cells[unit])]


def grid_measures(graph) -> dict:
    ds = graph.dataset
    keys = translate_keys(ds)
    number = dict(zip(ds["node_number"].values.tolist(), keys))
    cols = ("numerator_a", "denominator_a", "native_a", "numerator_m", "denominator_m",
            "native_m")
    return {(number[int(a)], number[int(m)]): MeasureExp(
        *(float(ds[f"edge_area_time_{c}"].values[k]) for c in cols))
        for k, (a, m) in enumerate(zip(ds["edge_node_a"].values, ds["edge_node_m"].values))}


def close(x, y) -> bool:
    return math.isclose(float(x), float(y), rel_tol=REAL_RTOL, abs_tol=REAL_ATOL)


def assert_real_case(case, graph, phases=None):
    exp, nodes = case.expected, case.node_keys()
    got = translate(case, graph, phases, label=grid_label(case))
    want = {(nodes[a], nodes[m]): e._replace(
        observed=(e.frac_a, e.frac_m) if e.observed is None else e.observed,
        phases=e.phases if phases is not None else ()) for (a, m), e in exp.edges.items()}
    assert got["edges"] == want
    assert got["isolated"] == {nodes[k]: v for k, v in exp.isolated.items()}
    assert got["unaccepted"] == {nodes[k]: v for k, v in (exp.unaccepted or {}).items()}
    measures = grid_measures(graph)
    assert set(measures) == {(nodes[a], nodes[m]) for a, m in exp.measures}
    for (a, m), value in exp.measures.items():
        for field, x, y in zip(MeasureExp._fields, measures[(nodes[a], nodes[m])], value):
            assert close(x, y), (a, m, field, x, y)
    ds = graph.dataset
    for name, key in (("union_area_time_numerator_a", "n_a"),
                      ("union_area_time_numerator_m", "n_m"),
                      ("union_area_time_denominator_m", "q_m")):
        assert close(float(ds[name].values), exp.unions.get(key, 0.0)), name
    assert ds["edge_area_time_numerator_a"].attrs["units"] == "km2 day"


@pytest.mark.parametrize("name", GRID)
def test_the_grid_graph_reproduces_the_real_case(name):
    case = GRID[name]
    graph = grid_build(case)
    graph.check_invariants()
    graph.check_against(*grid_inputs(case), overlap=case.overlap)
    assert_real_case(case, graph)
    assert graph.phase_link_status == "not_evaluated"


@pytest.mark.parametrize("name", GRID)
def test_the_grid_graph_links_the_twin_phases(name):
    case = GRID[name]
    phases = grid_twin(case)
    graph = grid_build(case, phases=phases)
    graph.check_invariants()
    graph.check_against(*grid_inputs(case), overlap=case.overlap, phases=phases)
    assert_real_case(case, graph, phases)


def test_theta_and_epsilon_decide_the_air_side_of_the_unit():
    case = GRID["real-g-base"]                 # f = 1/2 on day 4
    assert grid_build(case, theta=0.6, eps=0.001).dataset.sizes["edge"] == 0
    assert grid_build(case, theta=0.6, eps=0.15).dataset.sizes["edge"] == 2
    assert float(grid_build(case, theta=0.6, eps=0.15).dataset.attrs["grid_tolerance"]) == 0.15


def test_g6_a_phase_product_with_another_epsilon_is_refused():
    case = GRID["real-g-base"]
    with pytest.raises(ValidationError, match="incompatible CompoundPhase: grid_tolerance"):
        grid_build(case, phases=grid_twin(case, eps=0.002))


def test_the_grid_needs_its_table_and_its_tolerance():
    case = GRID["real-g-base"]
    with pytest.raises(ValidationError, match="needs `overlap`"):
        build_coupling_graph(*grid_inputs(case), grid_spec(case), tolerance=0.001)
    with pytest.raises(ValidationError, match="needs `tolerance`"):
        build_coupling_graph(*grid_inputs(case), grid_spec(case), overlap=case.overlap)
    other = GRID["real-g-two-units"].overlap
    with pytest.raises(ValidationError, match="grid checksum"):
        build_coupling_graph(*grid_inputs(case), grid_spec(case), overlap=other,
                             tolerance=0.001)
    with pytest.raises(ValidationError, match="belong to the coupling_grid"):
        build(CASES["f1-s1"], tolerance=0.001)


def test_a_column_without_a_tolerance_is_refused():
    case = REAL["real-c-base"]
    spec = xhw.CouplingSpec(
        strategy="event_first", phenomena=("ahw", "mhw"), spatial_rule="column_projection",
        spatial_params=(("depth_min_m", 0.0), ("depth_max_m", 20.0), ("column_threshold", 0.5),
                        ("min_vertical_coverage", 0.5)), lag_window_days=(-10, 10),
        membership_basis="event_membership", min_phase_days=1, matching="many_to_many",
        max_separation_days=1)
    with pytest.raises(ValidationError, match="needs `tolerance`"):
        build_coupling_graph(*grid_inputs(case), spec)


@pytest.mark.parametrize("name", ["real-g-base", "real-g-g1-gap", "real-g-unknown"])
def test_the_grid_graph_round_trips_through_netcdf(tmp_path, name):
    case = GRID[name]
    phases = grid_twin(case)
    graph = grid_build(case, phases=phases)
    path = tmp_path / "grid.nc"
    graph.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf") as opened:
        back = CouplingGraph.from_dataset(opened.load())
    back.check_invariants()
    same_tables(graph, back)
    back.check_against(*grid_inputs(case), overlap=case.overlap, phases=phases)


def test_the_grid_graph_does_not_depend_on_the_order_of_the_rows():
    case = GRID["real-g-exact-threshold"]
    graph = grid_build(case)
    cat = case.a.catalog
    turned = xhw.EventCatalog.from_dataset(
        cat.dataset.isel(event=list(range(cat.dataset.sizes["event"]))[::-1]), mask=case.a.mask,
        granularity=cat.granularity, analysis_mode=cat.analysis_mode, provenance=cat.provenance)
    again = build_coupling_graph((case.a.mask, turned), grid_inputs(case)[1], grid_spec(case),
                                 window=grid_window(case), overlap=case.overlap,
                                 tolerance=case.epsilon)
    same_tables(graph, again)


def grid_mutated(name, column, edit):
    ds = edited(grid_build(GRID[name]), **{column: edit})
    return CouplingGraph.from_dataset(ds)


@pytest.mark.parametrize("column,edit,match", [
    ("edge_piece_area_a", lambda v: v * 1e6, "exceeds edge_cell_area_a"),
    ("edge_area_time_numerator_a", lambda v: v * 2, "numerator_a != piece"),
    ("edge_area_time_denominator_m", lambda v: v * 2, "E_j x active days"),
    ("witness_fraction_a", lambda v: (v * 0.5).astype(np.float32), "below theta - epsilon"),
    ("witness_fraction_m", lambda v: np.ones_like(v), "witness_fraction_m"),
    ("witness_unit", lambda v: v + 5, "outside the units of the overlap table"),
    ("union_area_time_numerator_a", lambda v: v * 3, "deduplicated"),
])
def test_each_new_grid_invariant_fails_on_its_mutation(column, edit, match):
    with pytest.raises(InvariantError, match=match):
        grid_mutated("real-g-base", column, edit).check_invariants()


def test_the_grid_attributes_are_checked_against_the_coupling():
    ds = grid_build(GRID["real-g-base"]).to_dataset()
    ds.attrs["grid_binarization_threshold"] = 0.4
    with pytest.raises(SchemaError, match="grid_binarization_threshold"):
        CouplingGraph.from_dataset(ds)
    ds = grid_build(GRID["real-g-base"]).to_dataset()
    del ds.attrs["grid_tolerance"]
    with pytest.raises(SchemaError, match="grid_tolerance"):
        CouplingGraph.from_dataset(ds)


def test_a_grid_witness_in_a_unit_without_a_piece_of_its_parent_fails_against_the_table():
    case = GRID["real-g-two-units"]                    # A1 feeds only j (unit 0), A2 only k
    graph = grid_build(case)
    ds = graph.to_dataset()
    units = np.array(ds["witness_unit"].values, copy=True)
    units[ds["witness_edge"].values == 1] = 1
    ds["witness_unit"] = ds["witness_unit"].copy(data=units)
    tampered = CouplingGraph.from_dataset(ds)
    tampered.check_invariants()
    with pytest.raises(InvariantError, match="has no piece of the source cell of its parent"):
        tampered.check_against(*grid_inputs(case), overlap=case.overlap)


# --- column projection on common and different grids -----------------------------------------

COLUMN = {name: case for name, case in REAL.items() if case.rule == "column_projection"}


def col_spec(case, *, strategy="event_first", phi=None, cmin=None, depth=None):
    depth = case.depth if depth is None else depth
    params = [("depth_min_m", float(depth[0])), ("depth_max_m", float(depth[1])),
              ("column_threshold", case.phi if phi is None else phi),
              ("min_vertical_coverage", case.min_cover if cmin is None else cmin)]
    if case.overlap is not None:
        params += [("grid", case.overlap.checksum), ("remap", "fractional_coverage"),
                   ("binarization_threshold", case.theta)]
    return xhw.CouplingSpec(
        strategy=strategy, phenomena=("ahw", "mhw"), spatial_rule="column_projection",
        spatial_params=tuple(params), lag_window_days=case.params.lag_window,
        membership_basis=case.params.basis, min_phase_days=case.params.min_phase_days,
        matching="many_to_many",
        max_separation_days=case.params.max_separation_days if strategy == "event_first"
        else None)


def col_build(case, *, phases=None, eps=None, **spec_kw):
    return build_coupling_graph(*grid_inputs(case), col_spec(case, **spec_kw),
                                window=grid_window(case), overlap=case.overlap,
                                tolerance=case.epsilon if eps is None else eps, phases=phases)


def col_twin(case, eps=None):
    return xhw.build_compound_phases(*grid_inputs(case), col_spec(case, strategy="mask_first"),
                                     window=grid_window(case), overlap=case.overlap,
                                     tolerance=case.epsilon if eps is None else eps)


def col_label(case):
    return grid_label(case) if case.overlap is not None else (lambda unit: case.units[unit])


def col_measures(graph) -> dict:
    ds = graph.dataset
    number = dict(zip(ds["node_number"].values.tolist(), translate_keys(ds)))
    cols = ("edge_area_time_numerator_a", "edge_area_time_denominator_a",
            "edge_area_time_native_a", "edge_volume_time_numerator_m",
            "edge_volume_time_denominator_m", "edge_volume_time_native_m")
    return {(number[int(a)], number[int(m)]): MeasureExp(
        *(float(ds[c].values[k]) for c in cols))
        for k, (a, m) in enumerate(zip(ds["edge_node_a"].values, ds["edge_node_m"].values))}


def assert_column_case(case, graph, phases=None):
    exp, nodes = case.expected, case.node_keys()
    got = translate(case, graph, phases, label=col_label(case))
    want = {(nodes[a], nodes[m]): e._replace(
        observed=(e.frac_a, e.frac_m) if e.observed is None else e.observed,
        phases=e.phases if phases is not None else ()) for (a, m), e in exp.edges.items()}
    assert got["edges"] == want
    assert got["isolated"] == {nodes[k]: v for k, v in exp.isolated.items()}
    assert got["unaccepted"] == {nodes[k]: v for k, v in (exp.unaccepted or {}).items()}
    measures = col_measures(graph)
    assert set(measures) == {(nodes[a], nodes[m]) for a, m in exp.measures}
    for (a, m), value in exp.measures.items():
        for field, x, y in zip(MeasureExp._fields, measures[(nodes[a], nodes[m])], value):
            assert close(x, y), (a, m, field, x, y)
    ds = graph.dataset
    assert close(float(ds["union_area_time_numerator_a"].values), exp.unions.get("n_a", 0.0))
    assert close(float(ds["union_volume_time_numerator_m"].values), exp.unions.get("n_m", 0.0))
    assert np.isnan(float(ds["union_area_time_numerator_m"].values))
    assert ds["edge_area_time_numerator_a"].attrs["units"] == case.unit_a
    assert ds["edge_volume_time_numerator_m"].attrs["units"] == "m3 day"


@pytest.mark.parametrize("name", COLUMN)
def test_the_column_graph_reproduces_the_real_case(name):
    case = COLUMN[name]
    graph = col_build(case)
    graph.check_invariants()
    graph.check_against(*grid_inputs(case), overlap=case.overlap)
    assert_column_case(case, graph)


@pytest.mark.parametrize("name", COLUMN)
def test_the_column_graph_links_the_twin_phases(name):
    case = COLUMN[name]
    phases = col_twin(case)
    graph = col_build(case, phases=phases)
    graph.check_invariants()
    graph.check_against(*grid_inputs(case), overlap=case.overlap, phases=phases)
    assert_column_case(case, graph, phases)


def test_phi_the_range_and_the_minimum_coverage_decide_the_column():
    base = COLUMN["real-c-base"]                  # f = 0.75 on day 4, coverage 1
    assert col_build(base, phi=0.8).dataset.sizes["edge"] == 0
    narrow = col_build(base, depth=(5, 20))       # only the 5-20 m layer is weighted: f = 1
    assert narrow.dataset.sizes["edge"] == 1
    assert float(narrow.dataset["edge_weight_m"].values[0]) == 1500.0
    thin = COLUMN["real-c-geometry-coverage"]     # coverage 0.25: outside with 0.5
    assert col_build(thin).dataset.sizes["edge"] == 0
    assert col_build(thin, cmin=0.2).dataset.sizes["edge"] == 1


def test_g6_a_column_product_with_another_epsilon_is_refused():
    case = COLUMN["real-c-base"]
    with pytest.raises(ValidationError, match="incompatible CompoundPhase: column_tolerance"):
        col_build(case, phases=col_twin(case, eps=0.01))


def test_g6_other_layer_edges_with_the_same_label_are_refused():
    case = COLUMN["real-c-base"]
    ds = col_twin(case).to_dataset()
    ds["layer_bottom_m"] = ds["layer_bottom_m"].copy(data=ds["layer_bottom_m"].values + 1.0)
    assert ds.attrs["column_layer_bounds"] == "cf_bounds"              # the label is the same
    with pytest.raises(ValidationError, match="incompatible CompoundPhase: layer_bottom_m"):
        col_build(case, phases=CompoundPhase.from_dataset(ds))


@pytest.mark.parametrize("name", ["real-c-base", "real-c5b-remapped", "real-c-missing-coverage"])
def test_the_column_graph_round_trips_through_netcdf(tmp_path, name):
    case = COLUMN[name]
    phases = col_twin(case)
    graph = col_build(case, phases=phases)
    path = tmp_path / "column.nc"
    graph.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf") as opened:
        back = CouplingGraph.from_dataset(opened.load())
    back.check_invariants()
    same_tables(graph, back)
    back.check_against(*grid_inputs(case), overlap=case.overlap, phases=phases)


def test_the_column_graph_does_not_depend_on_the_order_of_the_rows():
    case = COLUMN["real-c-two-voxels"]
    graph = col_build(case)
    cat = case.m.catalog
    turned = xhw.EventCatalog.from_dataset(
        cat.dataset.isel(event=list(range(cat.dataset.sizes["event"]))[::-1]), mask=case.m.mask,
        granularity=cat.granularity, analysis_mode=cat.analysis_mode, provenance=cat.provenance)
    again = build_coupling_graph(grid_inputs(case)[0], (case.m.mask, turned), col_spec(case),
                                 window=grid_window(case), tolerance=case.epsilon)
    same_tables(graph, again)


def col_mutated(name, column, edit):
    return CouplingGraph.from_dataset(edited(col_build(COLUMN[name]), **{column: edit}))


@pytest.mark.parametrize("column,edit,match", [
    ("edge_weight_m", lambda v: v * 10, "voxel weight"),
    ("edge_area_time_numerator_m", lambda v: np.zeros_like(v), "is NaN in a column"),
    ("edge_volume_time_numerator_m", lambda v: v / 2, "volume N and Q"),
    ("witness_fraction_m", lambda v: (v * 0.4).astype(np.float32), "column fraction below"),
    ("witness_unit", lambda v: v + 3, "outside the columns"),
    ("union_volume_time_numerator_m", lambda v: v * 3, "deduplicated"),
])
def test_each_new_column_invariant_fails_on_its_mutation(column, edit, match):
    with pytest.raises(InvariantError, match=match):
        col_mutated("real-c-two-voxels", column, edit).check_invariants()


def test_volumes_outside_a_column_fail():
    graph = grid_build(GRID["real-g-base"])
    ds = edited(graph, edge_volume_time_numerator_m=lambda v: np.ones_like(v))
    with pytest.raises(InvariantError, match="is NaN outside a column"):
        CouplingGraph.from_dataset(ds).check_invariants()


def test_the_column_attributes_are_checked_against_the_coupling():
    ds = col_build(COLUMN["real-c-base"]).to_dataset()
    ds.attrs["column_threshold"] = 0.6
    with pytest.raises(SchemaError, match="column_threshold"):
        CouplingGraph.from_dataset(ds)


# --- the graph records the schema version of CompoundPhase -----------------------

def test_f09_the_graph_records_the_version_of_the_phase_product_it_was_linked_to():
    case = CASES["f8-exceedance"]

    def newer(ds):
        ds.attrs["xhw_schema_version"] = "0.99"

    with pytest.warns(xhw.XHWSchemaWarning, match="newer"):
        phases = phases_with(case, newer)
    graph = build(case, phases=phases)
    assert graph.dataset.attrs["source_phase_schema_version"] == "0.99"
    graph.check_against(*inputs(case), pairs=case.pairs, phases=phases)
    # the same run relabelled with the version of the package is not the product of the graph
    relabelled = phases.to_dataset()
    relabelled.attrs["xhw_schema_version"] = xhw._schema.SCHEMA_VERSIONS["CompoundPhase"]
    with pytest.raises(InvariantError, match="source_phase_schema_version"):
        graph.check_against(*inputs(case), pairs=case.pairs,
                            phases=CompoundPhase.from_dataset(relabelled))


# --- bands of coupling-grid units -------------------------------------------------------------

def band_case():
    """Three target cells j, k, l (lon 0-1, 1-2, 2-3); the air is shifted 0.5 degrees, so the
    cells (H, E) and (H, F) each feed two neighbouring units: with one unit per band a source
    cell is shared by two bands. theta = 0.25. The cell (L, F) has no data on day 6 and the sea
    of l none on day 9, so the search of some nodes meets unknown days in one band only."""
    air = (GCell((H, E_), ((4, 4),), ("A1",)), GCell((H, F_), ((4, 5),), ("A2",)),
           GCell((H, 3), ((5, 6),), ("A3",)), GCell((L, F_), invalid=(6,)))
    sea = (GCell((0, 0), ((3, 5),), ("M1",)), GCell((0, 1), ((3, 6),), ("M2",)),
           GCell((0, 2), ((4, 7),), ("M3",), invalid=(9,)))
    return _grid_case("g-bands", air, sea, RealExpected({}, {}, {}, {}), lon_target=(0, 1, 2, 3),
                      lon_air=(-0.5, 0.5, 1.5, 2.5, 3.5), theta=0.25, last=11,
                      unit_names={0: "j", 1: "k", 2: "l"})


BANDED = {"real-g-two-units": REAL["real-g-two-units"],
          "real-g-g5-two-units": REAL["real-g-g5-two-units"], "g-bands": band_case()}


def banded_dataset(case, tile, phases=None, **kw):
    prov = xhw.Provenance.new(parents=(case.a.mask.provenance.run_id,
                                       case.m.mask.provenance.run_id))
    ds = grid_build(case, phases=phases, tile_cells=tile, provenance=prov, **kw).to_dataset()
    summary_ = json.loads(ds.attrs.pop("execution_summary"))
    ds.attrs.pop("xhw_provenance")
    ds.attrs.pop("graph_run_id")
    return ds, summary_


@pytest.mark.parametrize("name", BANDED)
@pytest.mark.parametrize("tile", [1, 2, 99])
def test_bands_give_the_same_graph(name, tile):
    case = BANDED[name]
    one, s1 = banded_dataset(case, None)
    many, sn = banded_dataset(case, tile)
    xr.testing.assert_identical(one, many)
    units = int(one.attrs["grid_n_units"])
    assert s1["bands"] == 1 and s1["tile_cells"] is None
    assert sn["bands"] == -(-units // tile) and sn["tile_cells"] == tile


@pytest.mark.parametrize("tile", [1, 2])
def test_bands_give_the_same_phase_links(tile):
    case = BANDED["g-bands"]
    phases = grid_twin(case)
    one, _ = banded_dataset(case, None, phases=phases)
    many, _ = banded_dataset(case, tile, phases=phases)
    xr.testing.assert_identical(one, many)
    assert one.sizes["edge_phase"] > 0 and one.sizes["edge"] >= 4
    # a node of the shared cell takes part in two units, searched in two bands
    graph = grid_build(case, phases=phases, tile_cells=tile)
    graph.check_invariants()
    graph.check_against(*grid_inputs(case), overlap=case.overlap, phases=phases, tile_cells=1)
    assert 2 in set(graph.dataset["node_n_units"].values.tolist())


def test_a_budget_that_only_smaller_bands_meet():
    case = BANDED["g-bands"]
    small = summary(grid_build(case, tile_cells=1))["estimated_bytes"]
    large = summary(grid_build(case))["estimated_bytes"]
    assert small < large
    grid_build(case, tile_cells=1, max_working_bytes=small)
    with pytest.raises(MemoryError, match="budget"):
        grid_build(case, max_working_bytes=small)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_invalid_tile_cells_are_refused(bad):
    with pytest.raises(ValidationError, match="tile_cells must be None or an integer >= 1"):
        grid_build(BANDED["g-bands"], tile_cells=bad)


def test_tile_cells_belongs_to_the_grid_only():
    with pytest.raises(ValidationError, match="belongs to the coupling_grid rule"):
        build(CASES["f1-s1"], tile_cells=1)
    case = COLUMN["real-c-base"]
    with pytest.raises(ValidationError, match="the column has no bands"):
        build_coupling_graph(*grid_inputs(case), col_spec(case), window=grid_window(case),
                             tolerance=case.epsilon, tile_cells=1)


# --- 2d: the search of nodes without an accepted edge, reduced across bands ----------------------

def split_case():
    """(a) A1 in cell (H, E) feeds j (lon 0-1) and k (lon 1-2), theta = 0.25. The sea of j is
    observed without events around A1 (known, no partner there); the sea of k has no data on
    day 4. M1 in j (days 9-10) is too far for S = 1. No accepted edge at all."""
    air = (GCell((H, E_), ((3, 5),), ("A1",)),)
    sea = (GCell((0, 0), ((9, 10),), ("M1",)), GCell((0, 1), invalid=(4,)))
    return _grid_case("g-split", air, sea, RealExpected({}, {}, {}, {}), lon_target=(0, 1, 2),
                      theta=0.25, last=12)


def to_monitoring(fixture, run_id):
    """The same side as a monitoring prefix: a baseline that ends before the mask
    and a catalog that keeps the candidates."""
    mask = fixture.mask
    base = dataclasses.replace(mask.baseline, reference_period=("1970-01-01", "1999-12-30"))
    moved = xhw.XMask.from_dataset(mask.dataset, grid=mask.grid, definition=mask.definition,
                                   baseline=base, provenance=mask.provenance)
    return moved, xhw.build_catalog(moved, analysis_mode="monitoring",
                                    provenance=provenance(f"{run_id}-monitoring",
                                                          (mask.provenance.run_id,)))


def split_monitoring_inputs():
    """(b) Monitoring prefix to day 7: in j the sea exceeds on day 7 only (a 2-day profile: a
    candidate at the cut, pending); in k the sea has no data on day 4 (undetermined)."""
    air = (GCell((H, E_), ((3, 5),), ("A1",)),)
    sea = (GCell((0, 0), loose=((7, 7),)), GCell((0, 1), invalid=(4,)))
    case = _grid_case("g-split-mon", air, sea, RealExpected({}, {}, {}, {}),
                      lon_target=(0, 1, 2), theta=0.25, last=7, m_kw={"min_days": 2})
    return case, to_monitoring(case.a, "g-split-mon-a"), to_monitoring(case.m, "g-split-mon-m")


def search_columns(ds):
    return {name: ds[name].values.tolist() for name in (
        "node_side", "node_search_status", "node_search_reason", "node_n_units",
        "node_search_required_days", "node_search_evaluable_days", "node_search_unknown_days",
        "node_search_pending_days", "node_search_uncovered_days")}


@pytest.mark.parametrize("tile", [1, 2, 99])
def test_a_node_split_across_bands_without_an_edge_is_reduced_once(tile):
    case = split_case()
    one, _ = banded_dataset(case, None)
    many, sn = banded_dataset(case, tile)
    xr.testing.assert_identical(one, many)
    assert search_columns(one) == search_columns(many)
    assert one.sizes["edge"] == 0 and (tile >= 2 or sn["bands"] == 2)
    a = int(np.flatnonzero(one["node_side"].values == 0)[0])
    m = int(np.flatnonzero(one["node_side"].values == 1)[0])
    # A1: known in j, an unknown day in k -> undetermined; two units, horizon 1-7 in each
    assert int(one["node_search_status"].values[a]) == 1
    assert int(one["node_n_units"].values[a]) == 2
    assert int(one["node_search_required_days"].values[a]) == 2 * 7
    assert int(one["node_search_unknown_days"].values[a]) == 1
    assert int(one["node_search_reason"].values[a]) & R_UNKNOWN_DAY
    # M1 (no edge, one unit, horizon 7-12 observed) -> known_unmatched
    assert int(one["node_search_status"].values[m]) == 3
    assert int(one["node_search_reason"].values[m]) & R_COMPLETE


@pytest.mark.parametrize("tile", [1, 2, 99])
def test_pending_in_one_band_and_undetermined_in_another_gives_undetermined(tile):
    case, ahw, mhw = split_monitoring_inputs()

    def dataset(tile_cells):
        prov = xhw.Provenance.new(parents=(ahw[0].provenance.run_id, mhw[0].provenance.run_id))
        ds = build_coupling_graph(ahw, mhw, grid_spec(case), window=grid_window(case),
                                  overlap=case.overlap, tolerance=case.epsilon,
                                  tile_cells=tile_cells, provenance=prov).to_dataset()
        for name in ("execution_summary", "xhw_provenance", "graph_run_id"):
            ds.attrs.pop(name)
        return ds

    one, many = dataset(None), dataset(tile)
    xr.testing.assert_identical(one, many)
    assert search_columns(one) == search_columns(many)
    a = int(np.flatnonzero(one["node_side"].values == 0)[0])
    m = int(np.flatnonzero(one["node_side"].values == 1)[0])
    reason = int(one["node_search_reason"].values[a])
    assert int(one["node_search_status"].values[a]) == 1               # undetermined wins
    assert reason & R_CANDIDATE and reason & R_UNKNOWN_DAY
    assert int(one["node_search_pending_days"].values[a]) >= 1
    assert int(one["node_search_unknown_days"].values[a]) == 1
    assert int(one["node_search_status"].values[m]) == 2               # the candidate itself
    assert not bool(one["node_qualified"].values[m])


@pytest.mark.parametrize("name", GRID)
def test_every_real_grid_case_is_the_same_with_one_unit_per_band(name):
    case = GRID[name]
    one, _ = banded_dataset(case, None)
    many, _ = banded_dataset(case, 1)
    xr.testing.assert_identical(one, many)
    assert search_columns(one) == search_columns(many)


# --- tracked sides on a common support ---------------------------------------------------------
#
# These tests compare the graph with the hand-written literals in ``REAL_TRACKED_CASES``.

TRACKED_REAL = {n: b() for n, b in REAL_TRACKED_CASES.items() if n.startswith("f9r-")}


def side_input(s):
    """The constructor input of one side of a real tracked case."""
    if isinstance(s, FixtureTrackedSide):
        return TrackedSide(s.mask, s.local, s.objects, s.lineage, s.tracked)
    return (s.mask, s.catalog)


def tracked_spec(case, basis=None) -> xhw.CouplingSpec:
    par = case.params
    return xhw.CouplingSpec(
        strategy="event_first", phenomena=("ahw", "mhw"), spatial_rule="same_support",
        spatial_params=(), lag_window_days=par.lag_window,
        membership_basis=basis or par.basis, min_phase_days=par.min_phase_days,
        matching="many_to_many", max_separation_days=par.max_separation_days)


def tracked_window(case):
    return tuple((ORIGIN + np.timedelta64(d, "D")).astype("datetime64[ns]")
                 for d in case.params.window)


def tracked_build(case, a=None, m=None, **kw):
    return build_coupling_graph(a or side_input(case.a), m or side_input(case.m),
                                kw.pop("spec", None) or tracked_spec(case),
                                window=tracked_window(case), **kw)


@pytest.mark.parametrize("name", TRACKED_REAL)
def test_tracked_graph_reproduces_the_hand_written_case(name):
    case = TRACKED_REAL[name]
    graph = tracked_build(case)
    graph.check_invariants()
    got = translate(case, graph, label=lambda u: case.units[int(u)])
    nodes, exp = case.node_keys(), case.expected
    want = {(nodes[a], nodes[m]): e._replace(
        phases=(), observed=(e.frac_a, e.frac_m) if e.observed is None else e.observed)
        for (a, m), e in exp.edges.items()}
    assert got["edges"] == want
    assert {**got["isolated"], **got["unaccepted"]} == {nodes[k]: v
                                                       for k, v in exp.states.items()}
    ds = graph.dataset
    side = ds["node_side"].values
    assert {"a": int((side == 0).sum()), "m": int((side == 1).sum())} == exp.n_nodes
    counted = json.loads(ds.attrs["execution_summary"])["counts"]
    assert (counted["E"], counted["K"]) == (ds.sizes["edge"], ds.sizes["witness"])
    for s_ in ("a", "m"):
        if f"n_frozen_events_{s_}" in ds.attrs:
            assert ds.attrs[f"n_frozen_events_{s_}"] == exp.frozen[s_]
        else:
            assert exp.frozen[s_] == 0
    row = {NodeKey("a" if s == 0 else "m", str(r), int(i)): k for k, (s, r, i) in enumerate(zip(
        side, ds["node_catalog_run_id"].values, ds["node_event_id"].values))}
    for label, ev in exp.evidence.items():
        k = row[nodes[label]]
        assert (int(ds["node_member_cell_days"].values[k]),
                int(ds["node_morphology_cell_days"].values[k]),
                int(ds["node_unqualified_cell_days"].values[k]),
                int(ds["node_bridged_days"].values[k])) == tuple(ev), label
    number = {int(n): k for k, n in enumerate(ds["node_number"].values)}
    for k in range(ds.sizes["edge"]):
        pair = (nodes_by_row(ds, number, nodes, int(ds["edge_node_a"].values[k])),
                nodes_by_row(ds, number, nodes, int(ds["edge_node_m"].values[k])))
        assert int(ds["edge_n_units"].values[k]) == len(exp.units[pair])
        for name_ in ("edge_piece_area_a", "edge_cell_area_a", "edge_unit_area"):
            assert np.isnan(ds[name_].values[k])


def nodes_by_row(ds, number, nodes, node_number):
    k = number[node_number]
    key = NodeKey("a" if int(ds["node_side"].values[k]) == 0 else "m",
                  str(ds["node_catalog_run_id"].values[k]), int(ds["node_event_id"].values[k]))
    return {v: name for name, v in nodes.items()}[key]


def test_f9r_gap_is_a_pending_precedence_by_missing_data():
    """The end of A1 may move across its open day 4."""
    case = TRACKED_REAL["f9r-gap"]
    ds = tracked_build(case).dataset
    k = int(np.flatnonzero(ds["node_side"].values == 0)[0])
    assert int(ds["node_open_days_right"].values[k]) == 1
    assert bool(ds["node_right_censored"].values[k])
    assert int(ds["node_censor_reason"].values[k]) == 4                 # missing_data
    assert ds["edge_status"].values.tolist() == [1]
    assert ds["edge_pending_reason"].values.tolist() == [1]            # first_end_censored


def test_tracked_endpoint_without_evidence_has_its_reason():
    """The end day of A1 in f9r-endpoint holds only an unqualified member."""
    ds = tracked_build(TRACKED_REAL["f9r-endpoint"]).dataset
    a = int(np.flatnonzero(ds["node_side"].values == 0)[0])
    assert int(ds["node_tracked_reason"].values[a]) == 4                # end without evidence
    assert ds.sizes["edge"] == 0


def test_frozen_rows_are_counted_not_nodes():
    case = TRACKED_REAL["f9r-frozen"]
    ds = tracked_build(case).dataset
    assert ds.attrs["n_frozen_events_a"] == 2 and ds.attrs["lineage_merge_rule_a"] == "new_event"
    assert ds["node_event_id"].values[ds["node_side"].values == 0].tolist() == [3]


def with_area(s, value: float, run: str):
    """The same tracked side with an area cell measure of `value` m2 per cell."""
    ds = s.mask.dataset
    shape = tuple(int(ds.sizes[d]) for d in ("y", "x"))
    ds["cell_area"] = (("y", "x"), np.full(shape, value), {"units": "m2"})
    grid = dataclasses.replace(s.mask.grid, cell_measure=xhw.CellMeasure(
        kind="area", var="cell_area", units="m2"))
    mask = xhw.XMask.from_dataset(ds, grid=grid, definition=s.mask.definition,
                                  baseline=s.mask.baseline, provenance=provenance(run))
    local = xhw.build_catalog(mask, analysis_mode="retrospective",
                              provenance=provenance(f"{run}-local", (run,)))
    out = track_side(Fixture(mask, local), tracked_recipe(s.objects.source_layer))
    return TrackedSide(out.mask, out.local, out.objects, out.lineage, out.tracked)


@pytest.mark.parametrize("name", ["f9r-split", "f9r-merge"])
def test_tracked_measures_count_each_piece_day_once(name):
    """Check unions by piece-day using the fixture cell-days times 2 m2."""
    case = TRACKED_REAL[name]
    a, m = with_area(case.a, 2.0, f"{name}-area-a"), with_area(case.m, 2.0, f"{name}-area-m")
    graph = tracked_build(case, a=a, m=m)
    graph.check_invariants()
    ds = graph.dataset
    exp = 2.0 * np.array(case.expected.measures[("A1", "M1")])
    got = [float(ds[f"edge_area_time_{k}_{x}"].values[0]) for x in ("a",) for k in (
        "numerator", "denominator", "native")] + [
        float(ds[f"edge_area_time_{k}_m"].values[0]) for k in ("numerator", "denominator",
                                                               "native")]
    assert got == exp.tolist()
    assert float(ds["union_area_time_numerator_a"]) == exp[0]
    assert float(ds["union_area_time_numerator_m"]) == exp[3]
    assert float(ds["union_area_time_denominator_m"]) == exp[4]
    assert ds["witness_measure_a"].values.tolist() == [2.0] * int(exp[0] / 2)
    assert ds["witness_unit_measure"].values.tolist() == [2.0] * int(exp[0] / 2)


def test_tracked_round_trip_through_netcdf(tmp_path):
    graph = tracked_build(TRACKED_REAL["f9r-gap"])
    path = tmp_path / "tracked.nc"
    graph.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        back = CouplingGraph.from_dataset(ds.load())
    back.check_invariants()
    same_tables(graph, back)
    assert back.dataset.attrs["granularity_a"] == "object_tracked"


@pytest.mark.parametrize("name", ["f9r-two-units", "f9r-mixed", "f9r-frozen"])
def test_tracked_check_against_rebuilds_from_the_sources(name):
    case = TRACKED_REAL[name]
    graph = tracked_build(case)
    graph.check_against(side_input(case.a), side_input(case.m))
    with pytest.raises(InvariantError, match="tracked or by cells"):
        graph.check_against((case.a.mask, case.a.local), side_input(case.m))


def other_runs(case):
    """Each piece of the air side of f11-like f9r-start-y from another run (same content)."""
    s = case.a
    other = track_side(Fixture(s.mask, s.local), tracked_recipe("event_membership"),
                       run_id="other")
    ds = s.mask.dataset
    mask2 = xhw.XMask.from_dataset(ds, grid=s.mask.grid, definition=s.mask.definition,
                                   baseline=s.mask.baseline, provenance=provenance("mask-2"))
    local2 = xhw.build_catalog(mask2, analysis_mode="retrospective",
                               provenance=provenance("mask-2-local", ("mask-2",)))
    base = (s.mask, s.local, s.objects, s.lineage, s.tracked)
    return {"mask": TrackedSide(mask2, local2, *base[2:]),
            "local": TrackedSide(s.mask, local2, *base[2:]),
            "objects": TrackedSide(*base[:2], other.objects, *base[3:]),
            "lineage": TrackedSide(*base[:3], other.lineage, s.tracked),
            "tracked": TrackedSide(*base[:4], other.tracked)}


@pytest.mark.parametrize("piece,match", [
    ("mask", "objects do not come from the ahw mask"),
    ("local", "catalog does not come from the ahw mask"),
    ("objects", "lineage does not come from the ahw objects"),
    ("lineage", "lineage does not come from the ahw objects"),
    ("tracked", "does not list this graph as a parent"),
])
def test_a_piece_of_another_run_is_refused(piece, match):
    case = TRACKED_REAL["f9r-start-y"]
    with pytest.raises(ValidationError, match=match):
        tracked_build(case, a=other_runs(case)[piece])


def _lineage_schema_01(graph) -> xr.Dataset:
    """Serialize a LineageGraph as schema 0.1, with window censoring and without open-day counts
    or qualification flags."""
    ds = graph.to_dataset().drop_vars([
        "event_open_days_left", "event_open_days_right", "branch_open_days_left",
        "branch_open_days_right", "event_qualified"])
    w0, w1 = (np.datetime64(ds.attrs[f"window_{e}"], "ns") for e in ("start", "end"))
    for kind in ("event", "branch"):
        for side, edge, bound in (("left", "start", w0), ("right", "end", w1)):
            name = f"{kind}_{side}_censored"
            ds[name] = (ds[name].dims, ds[f"{kind}_{edge}"].values == bound, ds[name].attrs)
    ds.attrs["xhw_schema_version"] = "0.1"
    return ds


def test_a_lineage_of_schema_01_asks_to_rebuild():
    """The coupling graph requires open-day counts absent from LineageGraph schema 0.1."""
    case = TRACKED_REAL["f9r-start-y"]
    s = case.a
    old = xhw.LineageGraph.from_dataset(_lineage_schema_01(s.lineage))
    side = TrackedSide(s.mask, s.local, s.objects, old, old.to_event_catalog(s.mask))
    with pytest.raises(ValidationError, match="rebuild it with build_lineage"):
        tracked_build(case, a=side)


def test_objects_on_another_layer_than_the_basis_are_refused():
    case = TRACKED_REAL["f9r-endpoint"]                    # objects on exceedance
    with pytest.raises(ValidationError, match="must be the same"):
        tracked_build(case, spec=tracked_spec(case, basis="event_membership"))


def test_bands_outside_the_grid_stay_refused_with_a_tracked_side():
    # Bands are available for coupling_grid, including with tracked sides.
    case = TRACKED_REAL["f9r-start-y"]
    with pytest.raises(ValidationError, match="tile_cells. belongs to the coupling_grid rule"):
        tracked_build(case, tile_cells=1)


@pytest.mark.parametrize("column,edit,match", [
    ("node_member_cell_days", lambda v: v * 0 - 2, "must be >= 0 on a tracked node"),
    ("node_morphology_cell_days", lambda v: v + 100, "morphology \\+ unqualified exceed"),
    ("node_bridged_days", lambda v: v + 100, "bridged days exceed the duration"),
    ("node_open_days_right", lambda v: v * 0, "right censoring of a tracked node"),
    ("node_tracked_reason", lambda v: v | 1, "no_thermal_evidence if and only if"),
    ("edge_n_units", lambda v: v + 1, "edge_n_units differs"),
    ("witness_measure_a", lambda v: v * 0 - 1.0, "witness_measure_a is negative"),
])
def test_tracked_invariants_reject_an_edited_column(column, edit, match):
    case = TRACKED_REAL["f9r-gap"]
    a = with_area(case.a, 2.0, "inv-a") if column == "witness_measure_a" else None
    m = with_area(case.m, 2.0, "inv-m") if column == "witness_measure_a" else None
    graph = tracked_build(case, a=a, m=m)
    ds = edited(graph, **{column: edit})
    with pytest.raises(InvariantError, match=match):
        CouplingGraph.from_dataset(ds).check_invariants()


def test_tracked_numerator_follows_its_witnesses():
    case = TRACKED_REAL["f9r-split"]
    a, m = with_area(case.a, 2.0, "num-a"), with_area(case.m, 2.0, "num-m")
    graph = tracked_build(case, a=a, m=m)
    ds = edited(graph, edge_area_time_numerator_a=lambda v: v + 2.0,
                edge_area_time_denominator_a=lambda v: v + 2.0,
                edge_area_time_native_a=lambda v: v + 2.0,
                union_area_time_numerator_a=lambda v: v)
    with pytest.raises(InvariantError, match="contact witnesses valid on both sides"):
        CouplingGraph.from_dataset(ds).check_invariants()


def test_tracked_index_columns_and_attributes_are_structural():
    graph = tracked_build(TRACKED_REAL["f9r-start-y"])
    ds = edited(graph, node_index_a_x=lambda v: v * 0)
    with pytest.raises(InvariantError, match="a tracked node has no cell"):
        CouplingGraph.from_dataset(ds).check_invariants()
    ds = graph.to_dataset()
    del ds.attrs["n_frozen_events_a"]
    with pytest.raises(SchemaError, match="n_frozen_events_a"):
        CouplingGraph.from_dataset(ds)
    ds = graph.to_dataset().drop_vars("edge_n_units")
    with pytest.raises(SchemaError, match="edge_n_units"):
        CouplingGraph.from_dataset(ds)


def test_presence_without_node_is_counted():
    """Common support: f9r-start-y with a minimum area of 2 cells. Day 1 {x} and day 3 {y}
    of the air are one-cell patches dropped by object tracking. The event keeps day 2 {x, y} only.
    A local air event is still present on x day 1 and y day 3, without a node: 2 unit-days.
    M1 (y, days 5-10) looks at y on days 3-4 (its start unit): presence_without_node."""
    case = TRACKED_REAL["f9r-start-y"]
    s = case.a
    recipe = xhw.SpatialRecipe(input_layer="event_membership", steps=(
        xhw.RecipeStep.segment(footprint=xhw.Footprint.connected(1),
                               min_area=xhw.MinArea(kind="cells", value=2)),
        xhw.RecipeStep.track()))
    out = track_side(Fixture(s.mask, s.local), recipe, run_id="pwn")
    graph = tracked_build(case, a=TrackedSide(out.mask, out.local, out.objects, out.lineage,
                                              out.tracked))
    graph.check_invariants()
    g = graph.dataset
    assert g.attrs["presence_without_node_unit_days_a"] == 2
    side = g["node_side"].values
    assert g["node_member_cell_days"].values[side == 0].tolist() == [2]
    assert g["node_tracked_reason"].values[side == 1].tolist() == [8]
    assert g.sizes["edge"] == 0               # A ends on day 2, M starts on day 5: S = 1


# --- tracked sides on coastal pairs and the coupling grid ------------------------------------
#
# Literals written by hand before running the constructor: ``REAL_TRACKED_3B`` (mixed with the
# sea tracked, monitoring with a candidate and the cut, a coastal pair of tracked events, a pair
# in two grid units) and the F11 cases on the grid (``f11r-*``).

TRACKED_3B = {n: b() for n, b in REAL_TRACKED_3B.items()}
F11_REAL = {n: REAL_TRACKED_CASES[n]() for n in ("f11r-base", "f11r-foreign-phase",
                                                 "f11r-filtered")}
ALL_3B = {**TRACKED_3B, **F11_REAL}


def spec_3b(case, strategy="event_first") -> xhw.CouplingSpec:
    par = case.params
    if case.rule == "coupling_grid":
        params = (("grid", case.overlap.checksum), ("remap", "fractional_coverage"),
                  ("binarization_threshold", case.theta))
    elif case.rule == COASTAL_PAIRS:
        params = (("pairs_table", case.phases.checksum), ("max_distance_km", 50.0))
    else:
        params = ()
    return xhw.CouplingSpec(
        strategy=strategy, phenomena=("ahw", "mhw"), spatial_rule=case.rule,
        spatial_params=params, lag_window_days=par.lag_window, membership_basis=par.basis,
        min_phase_days=par.min_phase_days, matching="many_to_many",
        max_separation_days=par.max_separation_days if strategy == "event_first" else None)


def build_3b(case, a=None, m=None, phases=None, pairs=None, spec=None, **kw):
    grid = case.rule == "coupling_grid"
    coastal = case.rule == COASTAL_PAIRS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", xhw.XHWDataQualityWarning)      # day definitions
        return build_coupling_graph(
            a or side_input(case.a), m or side_input(case.m), spec or spec_3b(case),
            window=tracked_window(case), overlap=case.overlap if grid else None,
            tolerance=case.epsilon if grid else None,
            pairs=(pairs or case.phases) if coastal else None, phases=phases, **kw)


def keyed_literals(case):
    nodes = case.node_keys()
    return nodes, {(nodes[a], nodes[m]): e._replace(
        phases=(), observed=(e.frac_a, e.frac_m) if e.observed is None else e.observed)
        for (a, m), e in case.expected.edges.items()}


@pytest.mark.parametrize("name", ALL_3B)
def test_tracked_3b_reproduces_the_hand_written_case(name):
    case = ALL_3B[name]
    graph = build_3b(case)
    graph.check_invariants()
    got = translate(case, graph, label=lambda u: case.units[int(u)])
    nodes, want = keyed_literals(case)
    assert got["edges"] == want
    assert {**got["isolated"], **got["unaccepted"]} == {nodes[k]: v
                                                       for k, v in case.expected.states.items()}
    ds = graph.dataset
    side = ds["node_side"].values
    assert {"a": int((side == 0).sum()), "m": int((side == 1).sum())} == case.expected.n_nodes
    row = {NodeKey("a" if s == 0 else "m", str(r), int(i)): k for k, (s, r, i) in enumerate(zip(
        side, ds["node_catalog_run_id"].values, ds["node_event_id"].values))}
    for label, ev in case.expected.evidence.items():
        k = row[nodes[label]]
        assert (int(ds["node_member_cell_days"].values[k]),
                int(ds["node_morphology_cell_days"].values[k]),
                int(ds["node_unqualified_cell_days"].values[k]),
                int(ds["node_bridged_days"].values[k])) == tuple(ev), label
    number = {int(n): k for k, n in enumerate(ds["node_number"].values)}
    for k in range(ds.sizes["edge"]):
        pair = (nodes_by_row(ds, number, nodes, int(ds["edge_node_a"].values[k])),
                nodes_by_row(ds, number, nodes, int(ds["edge_node_m"].values[k])))
        assert int(ds["edge_n_units"].values[k]) == len(case.expected.units[pair])


def test_monitoring_candidate_and_cut_are_pending_for_their_own_reasons():
    """x3b-monitoring: A1 is pending for the candidate on the cut day in its end unit; A2 for
    the future of the prefix after the cut, never undetermined."""
    case = TRACKED_3B["x3b-monitoring"]
    ds = build_3b(case).dataset
    nodes = case.node_keys()
    key = {NodeKey("a" if s == 0 else "m", str(r), int(i)): int(why) for s, r, i, why in zip(
        ds["node_side"].values, ds["node_catalog_run_id"].values, ds["node_event_id"].values,
        ds["node_search_reason"].values)}
    a1, a2 = key[nodes["A1"]], key[nodes["A2"]]
    assert a1 & R_CANDIDATE and not a1 & R_CUTOFF
    assert a2 & R_CUTOFF and not a2 & R_CANDIDATE


def area_case(case, value=2.0):
    a = with_area(case.a, value, f"{case.name}-area-a")
    m = with_area(case.m, value, f"{case.name}-area-m")
    return a, m


def test_coastal_measures_count_a_land_cell_once_per_day():
    """x3b-coastal with 2 m2 per cell: the land cell L2 lies in two pairs on day 4 and 5 and
    its area counts once per day; the witnesses carry it in each unit."""
    case = TRACKED_3B["x3b-coastal"]
    a, m = area_case(case)
    pairs = xhw.build_nearest_sea_pairs(a.mask, m.mask, max_distance_km=50.0, ties="all")
    spec = dataclasses.replace(spec_3b(case), spatial_params=(
        ("pairs_table", pairs.checksum), ("max_distance_km", 50.0)))
    graph = build_3b(case, a=a, m=m, pairs=pairs, spec=spec)
    graph.check_invariants()
    ds = graph.dataset
    got = [float(ds[f"edge_area_time_{k}_{x}"].values[0]) for x in ("a", "m")
           for k in ("numerator", "denominator", "native")]
    exp = COASTAL_3B_MEASURES
    assert got == [exp.n_a, exp.q_a, exp.qn_a, exp.n_m, exp.q_m, exp.qn_m]
    assert float(ds["union_area_time_numerator_a"]) == exp.n_a
    assert float(ds["union_area_time_numerator_m"]) == exp.n_m
    assert float(ds["union_area_time_denominator_m"]) == exp.q_m
    assert float(ds["witness_measure_a"].values.sum()) == 12.0    # 6 witnesses x 2 m2


def test_grid_measures_of_a_pair_in_two_units():
    case = TRACKED_3B["x3b-grid-two-units"]
    ds = build_3b(case).dataset
    got = [float(ds[f"edge_area_time_{k}_{x}"].values[0]) for x in ("a", "m")
           for k in ("numerator", "denominator", "native")]
    exp = GRID_3B_MEASURES
    want = [exp.n_a, exp.q_a, exp.qn_a, exp.n_m, exp.q_m, exp.qn_m]
    assert all(math.isclose(x, y, rel_tol=REAL_RTOL, abs_tol=REAL_ATOL)
               for x, y in zip(got, want)), (got, want)
    assert math.isclose(float(ds["union_area_time_denominator_m"]), exp.q_m,
                        rel_tol=REAL_RTOL)
    assert ds["edge_n_units"].values.tolist() == [2]
    assert np.allclose(ds["witness_measure_a"].values, exp.n_a / 2, rtol=REAL_RTOL)


def test_grid_tracked_round_trip_through_netcdf(tmp_path):
    case = F11_REAL["f11r-base"]
    graph = build_3b(case, phases=case.phases)
    path = tmp_path / "grid_tracked.nc"
    graph.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        back = CouplingGraph.from_dataset(ds.load())
    back.check_invariants()
    same_tables(graph, back)


@pytest.mark.parametrize("name", ["x3b-coastal", "x3b-grid-two-units", "x3b-mixed-sea"])
def test_tracked_3b_check_against_rebuilds_from_the_sources(name):
    case = TRACKED_3B[name]
    graph = build_3b(case)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", xhw.XHWDataQualityWarning)
        graph.check_against(side_input(case.a), side_input(case.m),
                            pairs=case.phases if case.rule == COASTAL_PAIRS else None,
                            overlap=case.overlap)


# --- compound phases built on local catalogs --------------------------------------------------

def links_of(case, graph) -> dict:
    """(a label, m label) -> ((unit, first day, last day, contribution), ...) of the graph."""
    ds, pds = graph.dataset, case.phases.dataset
    nodes = case.node_keys()
    label = {v: k for k, v in nodes.items()}
    key = {int(n): NodeKey("a" if s == 0 else "m", str(r), int(i)) for n, s, r, i in zip(
        ds["node_number"].values, ds["node_side"].values, ds["node_catalog_run_id"].values,
        ds["node_event_id"].values)}
    phase = {int(p): (case.units[int(u)], int(day_number(s0)), int(day_number(s1)))
             for p, u, s0, s1 in zip(pds["phase_number"].values,
                                     pds["phase_index_cell"].values,
                                     pds["phase_start"].values, pds["phase_end"].values)}
    out = {}
    for k in range(ds.sizes["edge"]):
        pair = (label[key[int(ds["edge_node_a"].values[k])]],
                label[key[int(ds["edge_node_m"].values[k])]])
        rows = ds["edge_phase_edge"].values == k + 1
        out[pair] = tuple(sorted((*phase[int(p)], int(c)) for p, c in zip(
            ds["edge_phase_number"].values[rows],
            ds["edge_phase_contribution_days"].values[rows])))
    return out


@pytest.mark.parametrize("name,without_nodes", [
    ("f11r-base", 0), ("f11r-foreign-phase", 0),
    # f11r-filtered: the one-cell event of the upper E cell on day 4 is in a phase relation
    # (its phase j, day 4) but in no tracked node (dropped by the area filter): 1 relation
    ("f11r-filtered", 1)])
def test_f11r_links_and_contributions(name, without_nodes):
    """F11: A7 feeds the phase (j, 4-6) on days 4-5 (2) and A8 on day 6 (1); the precedence of
    A9 touches the phase with its end witness and gets no link."""
    case = F11_REAL[name]
    graph = build_3b(case, phases=case.phases)
    graph.check_invariants()
    assert links_of(case, graph) == case.expected.links
    assert graph.dataset.attrs["phase_relations_without_nodes"] == without_nodes
    got = translate(case, graph, phases=case.phases, label=lambda u: case.units[int(u)])
    nodes = case.node_keys()
    want = {(nodes[a], nodes[m]): e._replace(
        observed=(e.frac_a, e.frac_m) if e.observed is None else e.observed)
        for (a, m), e in case.expected.edges.items()}
    assert got["edges"] == want                      # with the phases and their eligibility
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", xhw.XHWDataQualityWarning)
        graph.check_against(side_input(case.a), side_input(case.m), overlap=case.overlap,
                            phases=case.phases)


def test_a_phase_product_on_the_tracked_catalog_runs_is_refused():
    """The CompoundPhase must use the local catalogs: one whose catalog run is that of
    the tracked catalog is another product."""
    case = F11_REAL["f11r-base"]
    ds = case.phases.to_dataset()
    ds.attrs["source_catalog_run_id_a"] = case.a.tracked.provenance.run_id
    with pytest.raises(ValidationError, match="source_catalog_run_id_a"):
        build_3b(case, phases=CompoundPhase.from_dataset(ds))


def test_relations_without_nodes_is_structural_and_nonnegative():
    case = F11_REAL["f11r-filtered"]
    graph = build_3b(case, phases=case.phases)
    ds = graph.to_dataset()
    ds.attrs["phase_relations_without_nodes"] = -1
    with pytest.raises(InvariantError, match="phase_relations_without_nodes must be >= 0"):
        CouplingGraph.from_dataset(ds).check_invariants()
    ds = graph.to_dataset()
    del ds.attrs["phase_relations_without_nodes"]
    with pytest.raises(SchemaError, match="phase_relations_without_nodes"):
        CouplingGraph.from_dataset(ds)


def test_grid_sea_numerator_is_the_shared_air_piece():
    case = TRACKED_3B["x3b-grid-two-units"]
    ds = edited(build_3b(case), edge_area_time_numerator_m=lambda v: v * 0.5)
    with pytest.raises(InvariantError, match="shared air piece"):
        CouplingGraph.from_dataset(ds).check_invariants()


def test_coastal_numerator_never_exceeds_its_witnesses():
    case = TRACKED_3B["x3b-coastal"]
    a, m = area_case(case)
    pairs = xhw.build_nearest_sea_pairs(a.mask, m.mask, max_distance_km=50.0, ties="all")
    spec = dataclasses.replace(spec_3b(case), spatial_params=(
        ("pairs_table", pairs.checksum), ("max_distance_km", 50.0)))
    graph = build_3b(case, a=a, m=m, pairs=pairs, spec=spec)
    ds = edited(graph, edge_area_time_numerator_a=lambda v: v + 100.0,
                edge_area_time_denominator_a=lambda v: v + 100.0,
                edge_area_time_native_a=lambda v: v + 100.0)
    with pytest.raises(InvariantError, match="exceeds the measures of its contact witnesses"):
        CouplingGraph.from_dataset(ds).check_invariants()


def test_tracked_budget_counts_before_building():
    """With a tiny budget the build stops before computing the pieces of a tracked side."""
    case = TRACKED_3B["x3b-grid-two-units"]
    with pytest.raises(MemoryError, match="pieces of the tracked sides|input arrays"):
        build_3b(case, max_working_bytes=10_000)


# --- tracked evidence, coastal unions and column projection -----------------------------------

TRACKED_3D = {n: b() for n, b in REAL_TRACKED_3D.items()}


def spec_3d(case, strategy="event_first") -> xhw.CouplingSpec:
    if case.rule != "column_projection":
        return spec_3b(case, strategy)
    params = [("depth_min_m", 0.0), ("depth_max_m", 20.0), ("column_threshold", 0.5),
              ("min_vertical_coverage", 0.5)]
    if case.overlap is not None:
        params += [("grid", case.overlap.checksum), ("remap", "fractional_coverage"),
                   ("binarization_threshold", case.theta)]
    par = case.params
    return xhw.CouplingSpec(
        strategy=strategy, phenomena=("ahw", "mhw"), spatial_rule="column_projection",
        spatial_params=tuple(params), lag_window_days=par.lag_window,
        membership_basis=par.basis, min_phase_days=par.min_phase_days,
        matching="many_to_many",
        max_separation_days=par.max_separation_days if strategy == "event_first" else None)


def build_3d(case, **kw):
    if case.rule != "column_projection":
        return build_3b(case, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", xhw.XHWDataQualityWarning)
        return build_coupling_graph(side_input(case.a), side_input(case.m), spec_3d(case),
                                    window=tracked_window(case), overlap=case.overlap,
                                    tolerance=case.epsilon, **kw)


def assert_literals(case, graph):
    got = translate(case, graph, label=lambda u: case.units[int(u)])
    nodes, want = keyed_literals(case)
    assert got["edges"] == want
    assert {**got["isolated"], **got["unaccepted"]} == {nodes[k]: v
                                                       for k, v in case.expected.states.items()}
    ds = graph.dataset
    side = ds["node_side"].values
    assert {"a": int((side == 0).sum()), "m": int((side == 1).sum())} == case.expected.n_nodes
    row = {NodeKey("a" if s == 0 else "m", str(r), int(i)): k for k, (s, r, i) in enumerate(zip(
        side, ds["node_catalog_run_id"].values, ds["node_event_id"].values))}
    for label, ev in case.expected.evidence.items():
        k = row[nodes[label]]
        assert (int(ds["node_member_cell_days"].values[k]),
                int(ds["node_morphology_cell_days"].values[k]),
                int(ds["node_unqualified_cell_days"].values[k]),
                int(ds["node_bridged_days"].values[k])) == tuple(ev), label
    return nodes, row


@pytest.mark.parametrize("name", TRACKED_3D)
def test_tracked_3d_reproduces_the_hand_written_case(name):
    case = TRACKED_3D[name]
    graph = build_3d(case)
    graph.check_invariants()
    assert_literals(case, graph)


def test_h2_a_tracked_event_without_units_has_evidence_and_no_support():
    case = TRACKED_3D["x3b-coastal-inland"]
    graph = build_3d(case)
    nodes, row = assert_literals(case, graph)
    ds = graph.dataset
    k = row[nodes["A2"]]
    assert int(ds["node_tracked_reason"].values[k]) == 0           # never no_thermal_evidence
    assert int(ds["node_n_units"].values[k]) == 0
    assert int(ds["node_search_reason"].values[k]) & R_NO_SUPPORT


def _h1_ctx(gap_cell: int):
    """Two units u0, u1 (cells c0, c1, same_support). A on day 4 in both, M on day 4 in u0
    only: one contact (4, u0). The cell `gap_cell` of A is in a joined gap without data that
    day. The synthetic input isolates the active pieces of a contact witness."""
    T = 7

    def data(gap):
        valid, gaps = np.ones((T, 2), bool), np.zeros((T, 2), bool)
        if gap is not None:
            valid[4, gap], gaps[4, gap] = False, True
        ev = SimpleNamespace(s=np.array([4]), e=np.array([4]), left=np.array([False]),
                             right=np.array([False]), qual=np.array([True]),
                             s_lo=np.array([4]), e_hi=np.array([4]))
        return SimpleNamespace(ev=ev, valid=valid, gap=gaps, filled=np.zeros((T, 2), bool),
                               area=None)

    pieces = {("a", 0): (np.array([4, 4]), np.array([0, 1]), np.array([0, 1]),
                         np.ones(2, bool)),
              ("m", 0): (np.array([4]), np.array([0]), np.array([0]), np.ones(1, bool))}
    # the intrinsic evidence of each node (Q native) and the units of each cell
    trk = {"a": SimpleNamespace(by_node=[(np.array([4, 4]), np.array([0, 1]))]),
           "m": SimpleNamespace(by_node=[(np.array([4]), np.array([0]))])}
    units = {0: [(0, 0)], 1: [(1, 1)]}
    return SimpleNamespace(A=data(gap_cell), M=data(None), w0=0, w1=6, S=1, grid=None,
                           column=None, lag_window=(-10, 10), unit_air=np.array([0, 1]),
                           unit_sea=np.array([0, 1]), contrib_cache=pieces, trk=trk,
                           units_of={"a": units, "m": units},
                           whole={"a": np.full(2, np.nan), "m": np.full(2, np.nan)})


def test_h1_a_joined_gap_outside_the_contact_unit_is_not_a_contact_gap():
    row = _evaluate_tracked(_h1_ctx(gap_cell=1), 0, 0, {})
    assert row["counts"][-1] == 0               # the gap lies in u1, the contact in u0
    row = _evaluate_tracked(_h1_ctx(gap_cell=0), 0, 0, {})
    assert row["counts"][-1] == 1               # the gap lies in the contact unit itself


def test_h3_one_contact_day_in_two_phases_of_two_units():
    """In x3b-grid-two-units with local compound phases, the contact on day 4 lies in the
    phase of j and in that of k. Two links of 1 day each for one contact day."""
    case = TRACKED_3B["x3b-grid-two-units"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", xhw.XHWDataQualityWarning)
        phases = xhw.build_compound_phases(
            (case.a.mask, case.a.local), (case.m.mask, case.m.local),
            spec_3b(case, "mask_first"), window=tracked_window(case), overlap=case.overlap,
            tolerance=case.epsilon)
    graph = build_3b(case, phases=phases)
    graph.check_invariants()
    ds = graph.dataset
    assert ds["edge_contact_days"].values.tolist() == [1]
    assert ds["edge_phase_contribution_days"].values.tolist() == [1, 1]
    case_ph = dataclasses.replace(case, phases=phases)
    assert links_of(case_ph, graph) == {("A1", "M1"): (("j", 4, 4, 1), ("k", 4, 4, 1))}


def cell_side_with_area(fx, value: float, run: str):
    ds = fx.mask.dataset
    ds["cell_area"] = (("y", "x"), np.full((ds.sizes["y"], ds.sizes["x"]), value),
                       {"units": "m2"})
    grid = dataclasses.replace(fx.mask.grid, cell_measure=xhw.CellMeasure(
        kind="area", var="cell_area", units="m2"))
    mask = xhw.XMask.from_dataset(ds, grid=grid, definition=fx.mask.definition,
                                  baseline=fx.mask.baseline, provenance=provenance(run))
    cat = xhw.EventCatalog.from_dataset(
        fx.catalog.dataset, mask=mask, granularity=fx.catalog.granularity,
        analysis_mode=fx.catalog.analysis_mode, provenance=provenance(f"{run}-cat", (run,)))
    return mask, cat


def test_stage1_coastal_unions_count_each_cell_day_once():
    """Check the measures on F3, with each land cell in two coastal pairs and 3 m2 per cell.
    contact cell-days of the land L1 {2, 3, 4} and L2 {5, 6, 7} -> 6; of the sea O1
    {2, 3, 4, 5} and O2 {4, 5, 6, 7} -> 8; active sea cell-days O1 1-5 and O2 4-8 -> 10.
    Before the fix the land cells counted once per pair (L1 on day 4 and L2 on day 5 twice:
    8 cell-days, 24 m2 day) and every active sea day once per pair (20 by hand)."""
    case = CASES["f3"]
    a = cell_side_with_area(case.ahw, 3.0, "f3-area-ahw")
    m = cell_side_with_area(case.marine, 3.0, "f3-area-mhw")
    pairs = xhw.build_nearest_sea_pairs(a[0], m[0], max_distance_km=MAX_DISTANCE_KM, ties="all")
    spec = dataclasses.replace(coupling_spec(case), spatial_params=(
        ("pairs_table", pairs.checksum), ("max_distance_km", MAX_DISTANCE_KM)))
    graph = build_coupling_graph(a, m, spec, window=analysis_window(case), pairs=pairs)
    graph.check_invariants()
    ds = graph.dataset
    assert float(ds["union_area_time_numerator_a"]) == 6 * 3.0
    assert float(ds["union_area_time_numerator_m"]) == 8 * 3.0
    assert float(ds["union_area_time_denominator_m"]) == 10 * 3.0


@pytest.mark.parametrize("name,measures", [("x3d-col-5a", COL_5A_MEASURES),
                                           ("x3d-col-5b", COL_5B_MEASURES)])
def test_tracked_column_measures(name, measures):
    case = TRACKED_3D[name]
    ds = build_3d(case).dataset
    got = [float(ds[f"edge_area_time_{k}_a"].values[0]) for k in ("numerator", "denominator",
                                                                   "native")]
    got += [float(ds[f"edge_volume_time_{k}_m"].values[0]) for k in ("numerator", "denominator",
                                                                     "native")]
    assert all(math.isclose(x, y, rel_tol=REAL_RTOL, abs_tol=REAL_ATOL)
               for x, y in zip(got, measures)), (got, measures)
    assert np.isnan(ds["edge_area_time_numerator_m"].values[0])        # never mixed
    assert math.isclose(float(ds["union_volume_time_numerator_m"]), measures.n_m,
                        rel_tol=REAL_RTOL)
    assert math.isclose(float(ds["union_volume_time_denominator_m"]), measures.q_m,
                        rel_tol=REAL_RTOL)
    assert ds["witness_measure_m"].attrs["units"] == "m3"


@pytest.mark.parametrize("name", ["x3d-col-5a", "x3d-col-5b"])
def test_tracked_column_check_against_and_netcdf(name, tmp_path):
    case = TRACKED_3D[name]
    graph = build_3d(case)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", xhw.XHWDataQualityWarning)
        graph.check_against(side_input(case.a), side_input(case.m), overlap=case.overlap)
    path = tmp_path / "column_tracked.nc"
    graph.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf") as opened:
        back = CouplingGraph.from_dataset(opened.load())
    back.check_invariants()
    same_tables(graph, back)


def without_run(graph) -> xr.Dataset:
    ds = graph.dataset
    ds.attrs.pop("execution_summary")
    return ds


def grid_phases(case):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", xhw.XHWDataQualityWarning)
        return xhw.build_compound_phases(
            (case.a.mask, case.a.local), (case.m.mask, case.m.local),
            spec_3b(case, "mask_first"), window=tracked_window(case), overlap=case.overlap,
            tolerance=case.epsilon)


@pytest.mark.parametrize("name,with_phases", [("x3d-grid-bands", False),
                                              ("x3d-grid-bands", True),
                                              ("x3b-grid-two-units", True)])
def test_tracked_bands_give_the_graph_of_one_band(name, with_phases):
    """A tracked node crosses bands; the result does not depend on them: identical
    to one band with tile_cells 1, 2 and 99, phase links and nodes without edges included."""
    case = {**TRACKED_3B, **TRACKED_3D}[name]
    phases = grid_phases(case) if with_phases else None
    one = build_3b(case, phases=phases)
    one.check_invariants()
    for tile in (1, 2, 99):
        banded = build_3b(case, phases=phases, tile_cells=tile)
        xr.testing.assert_identical(without_run(one), without_run(banded))
        assert json.loads(banded.dataset.attrs["execution_summary"])["tile_cells"] == tile


# --- tracked sides and column projection ------------------------------------------------------

def col_spec_5a(S=1, depth=(0.0, 20.0), phi=0.5, cmin=0.5) -> xhw.CouplingSpec:
    return xhw.CouplingSpec(
        strategy="event_first", phenomena=("ahw", "mhw"), spatial_rule="column_projection",
        spatial_params=(("depth_min_m", float(depth[0])), ("depth_max_m", float(depth[1])),
                        ("column_threshold", phi), ("min_vertical_coverage", cmin)),
        lag_window_days=(-10, 10), membership_basis="event_membership", min_phase_days=1,
        matching="many_to_many", max_separation_days=S)


def same_spec(S=1) -> xhw.CouplingSpec:
    return xhw.CouplingSpec(
        strategy="event_first", phenomena=("ahw", "mhw"), spatial_rule="same_support",
        spatial_params=(), lag_window_days=(-10, 10), membership_basis="event_membership",
        min_phase_days=1, matching="many_to_many", max_separation_days=S)


def days_window(last: int):
    return tuple((ORIGIN + np.timedelta64(d, "D")).astype("datetime64[ns]") for d in (0, last))


def as_tracked(fx) -> TrackedSide:
    t = track_side(fx, tracked_recipe("event_membership"))
    return TrackedSide(t.mask, t.local, t.objects, t.lineage, t.tracked)


def transposed(fx, order: tuple, run: str):
    """The same side declared with its spatial dimensions in `order` (a new run, its catalog
    rebuilt by build_catalog)."""
    ds = fx.mask.dataset.transpose(fx.mask.grid.time_dim, *order, ...)
    grid = dataclasses.replace(fx.mask.grid, spatial_dims=tuple(order))
    mask = xhw.XMask.from_dataset(ds, grid=grid, definition=fx.mask.definition,
                                  baseline=fx.mask.baseline, provenance=provenance(run))
    return Fixture(mask, xhw.build_catalog(mask, analysis_mode="retrospective",
                                           provenance=provenance(f"{run}-local", (run,))))


def build_quiet(*args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", xhw.XHWDataQualityWarning)
        return build_coupling_graph(*args, **kw)


@pytest.mark.parametrize("order", [("y", "x"), ("x", "y")])
def test_gpt_h1_column_5a_with_the_air_in_either_horizontal_order(order):
    """On a shared 2 x 2 grid, the off-diagonal cell (y=0, x=1) has an air event and a
    tracked marine voxel below it (5-20 m, f = 0.75) on day 4. Whatever order the air
    declares, one edge with its witness in that physical cell (by hand)."""
    G = GCell
    edges = dict(lat_edges=(0, 0.5, 1), lon_edges=(0, 0.5, 1), last=6, area_m2=100.0)
    a, _ = real_side("a", (G((0, 1), ((4, 4),), ("a1",)),), run_id="h1c-ahw", **edges)
    m, _ = real_side("m", (G((1, 0, 1), ((4, 4),), ("m1",)),), run_id="h1c-mhw",
                     z_edges=(0, 5, 20), **edges)
    if order != ("y", "x"):
        a = transposed(a, order, "h1c-ahw-xy")
    graph = build_quiet((a.mask, a.catalog), as_tracked(m), col_spec_5a(),
                        window=days_window(6), tolerance=1e-3)
    graph.check_invariants()
    ds = graph.dataset
    assert ds.sizes["edge"] == 1 and ds.sizes["witness"] == 1
    unit = int(ds["witness_unit"].values[0])
    cell = dict(zip(order, np.unravel_index(unit, (2, 2))))
    assert (int(cell["y"]), int(cell["x"])) == (0, 1)


@pytest.mark.parametrize("order", [("y", "x"), ("x", "y")])
def test_gpt_h1_same_support_with_the_air_in_either_order(order):
    """same_support on 2 x 2 cells, the off-diagonal cell (y=0, x=1): one air event of cells and
    one tracked marine event there on day 4. Tracking needs (y, x), so the sea stays in (y, x)
    and the air is declared in (y, x) or (x, y): the sea is read in the air order. One edge
    with its witness in that physical cell (by hand)."""
    G = GCell
    kw = dict(lat_edges=(0, 0.5, 1), lon_edges=(0, 0.5, 1), last=6)
    a = tracked_mask("a", (G((0, 1), ((4, 4),)),), run_id="h1s-ahw", **kw)
    m = tracked_mask("m", (G((0, 1), ((4, 4),)),), run_id="h1s-mhw", **kw)
    if order != ("y", "x"):
        a = transposed(a, order, "h1s-ahw-xy")
    graph = build_quiet((a.mask, a.catalog), as_tracked(m), same_spec(),
                        window=days_window(6))
    graph.check_invariants()
    ds = graph.dataset
    assert ds.sizes["edge"] == 1 and ds.sizes["witness"] == 1
    cell = dict(zip(order, np.unravel_index(int(ds["witness_unit"].values[0]), (2, 2))))
    assert (int(cell["y"]), int(cell["x"])) == (0, 1)


def test_gpt_h2_q_native_keeps_a_member_cell_without_unit():
    """same_support, cells x and y of 100 m2. The air domain excludes y (no unit there). Air
    event in x on day 4; tracked marine event on {x, y} on day 4, both valid. By hand:
    N_M = Q_M = 100 (the unit x), Q native M = 200 (both member cells)."""
    G = GCell
    kw = dict(lat_edges=(0, 1), lon_edges=(0, 1, 2), last=6, area_m2=100.0)
    a, _ = real_side("a", (G((0, 0), ((4, 4),), ("a1",)),), run_id="h2s-ahw",
                     outside=((0, 1),), **kw)
    m, _ = real_side("m", (G((0, 0), ((4, 4),), ("m1",)), G((0, 1), ((4, 4),), ("m2",))),
                     run_id="h2s-mhw", **kw)
    graph = build_quiet((a.mask, a.catalog), as_tracked(m), same_spec(),
                        window=days_window(6))
    graph.check_invariants()
    ds = graph.dataset
    assert ds.sizes["edge"] == 1
    assert float(ds["edge_area_time_numerator_m"].values[0]) == 100.0
    assert float(ds["edge_area_time_denominator_m"].values[0]) == 100.0
    assert float(ds["edge_area_time_native_m"].values[0]) == 200.0


def test_gpt_h2_q_native_keeps_a_voxel_outside_the_depth_range():
    """On a shared grid, one column of 100 m2 with layers 0-10 and 10-20 m and depth range 0-10 m
    (the second layer is outside the range). The tracked sea event has one voxel in each layer.
    event on day 4. By hand: N = Q = 1000 m3 day (the first voxel), Q native = 2 x 1000."""
    G = GCell
    kw = dict(lat_edges=_CELL, lon_edges=_CELL, last=6, area_m2=100.0)
    a, _ = real_side("a", (G((0, 0), ((4, 4),), ("a1",)),), run_id="h2c-ahw", **kw)
    m, _ = real_side("m", (G((0, 0, 0), ((4, 4),), ("m1",)), G((1, 0, 0), ((4, 4),), ("m2",))),
                     run_id="h2c-mhw", z_edges=(0, 10, 20), **kw)
    graph = build_quiet((a.mask, a.catalog), as_tracked(m), col_spec_5a(depth=(0.0, 10.0)),
                        window=days_window(6), tolerance=1e-3)
    graph.check_invariants()
    ds = graph.dataset
    assert ds.sizes["edge"] == 1
    assert float(ds["edge_volume_time_numerator_m"].values[0]) == 1000.0
    assert float(ds["edge_volume_time_denominator_m"].values[0]) == 1000.0
    assert float(ds["edge_volume_time_native_m"].values[0]) == 2000.0


def test_gpt_r1_joint_validity_is_taken_by_unit_day_before_the_dates():
    """same_support, cells x and y. Day 4: tracked A in x, tracked M in {x, y}; the air has
    no data in y that day. Contact (4, x) with data on both sides. By hand: 1 contact day with
    joint validity; active days with joint validity A 1, M 1, intersection 1, union 1."""
    G = GCell
    kw = dict(lon_edges=(0, 1, 2), last=8)
    a = tracked_mask("a", (G((0, 0), ((4, 4),)), G((0, 1), invalid=(4,))), run_id="r1-ahw", **kw)
    m = tracked_mask("m", (G((0, 0), ((4, 4),)), G((0, 1), ((4, 4),))), run_id="r1-mhw", **kw)
    graph = build_quiet(as_tracked(a), as_tracked(m), same_spec(), window=days_window(8))
    graph.check_invariants()
    ds = graph.dataset
    assert ds.sizes["edge"] == 1
    got = {name: int(ds[name].values[0]) for name in (
        "edge_contact_days_joint_valid", "edge_active_days_a_joint_valid",
        "edge_active_days_m_joint_valid", "edge_active_intersection_days_joint_valid",
        "edge_active_union_days_joint_valid")}
    assert got == dict.fromkeys(got, 1)


def test_gpt_r3_a_known_absent_end_opens_no_precedence_window():
    """On a shared grid, one column of 100 m2, layers 0-5 and 5-20 m, S = 0. A tracked voxel
    0-5 m layer on day 4 only: the column is known and under phi (f = 500/2000 = 0.25) at its
    start and end. The air has no event and no data on day 5. By hand: no edge; the horizon is
    the evidence day 4 alone, known (air absent with data) -> known_unmatched (3)."""
    G = GCell
    kw = dict(lat_edges=_CELL, lon_edges=_CELL, last=8, area_m2=100.0)
    a, _ = real_side("a", (G((0, 0), invalid=(5,)),), run_id="r3-ahw", **kw)
    m, _ = real_side("m", (G((0, 0, 0), ((4, 4),), ("m1",)),), run_id="r3-mhw",
                     z_edges=(0, 5, 20), **kw)
    graph = build_quiet((a.mask, a.catalog), as_tracked(m), col_spec_5a(S=0),
                        window=days_window(8), tolerance=1e-3)
    graph.check_invariants()
    ds = graph.dataset
    assert ds.sizes["edge"] == 0
    marine = ds["node_side"].values == 1
    assert ds["node_search_status"].values[marine].tolist() == [3]



def test_check_against_gives_each_warning_of_the_rebuild_once():
    """The rebuild repeats warnings about day definitions and gap rules.
    They used to be silenced with warnings.catch_warnings, which hid every one of them and,
    being process-wide, those of other threads; now each distinct one is given once."""
    case = CASES["f7-fixed-window"]
    graph = build(case)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        graph.check_against(*inputs(case), pairs=case.pairs)
    quality = [str(w.message) for w in caught if issubclass(w.category, xhw.XHWDataQualityWarning)]
    assert len(quality) == 2 and len(set(quality)) == 2
    assert any(m.startswith("day_definition differs") for m in quality)
    assert any(m.startswith("the gap rule differs") for m in quality)
    # given again by check_against, at its caller: emitted straight from the rebuild they would
    # name a line of xhw
    names = {Path(w.filename).name for w in caught
             if issubclass(w.category, xhw.XHWDataQualityWarning)}
    assert names == {Path(__file__).name}


def test_check_against_gives_a_warning_repeated_by_the_rebuild_once(monkeypatch):
    """The rebuild of a graph may repeat a warning. check_against
    gives it once, at its caller."""
    from xhw._errors import warn

    coupling = importlib.import_module("xhw._coupling")
    real = coupling.build_coupling_graph

    def rebuild_twice_warned(*args, **kwargs):
        for _ in range(2):
            warn("repeated by the rebuild", xhw.XHWDataQualityWarning)
        return real(*args, **kwargs)

    case = CASES["f7-fixed-window"]
    graph = build(case)
    monkeypatch.setattr(coupling, "build_coupling_graph", rebuild_twice_warned)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        graph.check_against(*inputs(case), pairs=case.pairs)
    repeated = [w for w in caught if str(w.message) == "repeated by the rebuild"]
    assert len(repeated) == 1 and Path(repeated[0].filename).name == Path(__file__).name


# --- minimum duration of tracked events -------------------------------------------------------
#
# Cells x (0) and y (1) on one row, same_support,
# S = 1; the air tracked with a track step of minimum duration m, the sea tracked with m = 1.

def qual_side(side, cells, *, m=1, last=12, mode="retrospective", run):
    fx = tracked_mask(side, cells, lon_edges=(0, 1, 2), last=last, run_id=run, mode=mode)
    recipe = xhw.SpatialRecipe(input_layer="event_membership", steps=(
        xhw.RecipeStep.segment(footprint=xhw.Footprint.connected(1),
                               min_area=xhw.MinArea.none()),
        xhw.RecipeStep.track(min_duration_days=m)))
    t = track_side(fx, recipe, mode=mode)
    return TrackedSide(t.mask, t.local, t.objects, t.lineage, t.tracked)


def node_rows(ds, side_code):
    return np.flatnonzero(ds["node_side"].values == side_code)


def test_qual_a_mixed_catalog_keeps_the_qualified_event_only():
    """m = 3. Air: x on days 2-3 (2 days, short) and y on days 7-10 (4 days). Sea: x on days
    2-4. By hand: one air node (y, 7-10), one unqualified air event left out; no edge (the
    short event is no node); the air of x is present without a node on days 2 and 3, seen by
    the sea node in its own days (presence_without_node, bit 8); both nodes known_unmatched."""
    G = GCell
    a = qual_side("a", (G((0, 0), ((2, 3),)), G((0, 1), ((7, 10),))), m=3, run="qa-ahw")
    m = qual_side("m", (G((0, 0), ((2, 4),)),), run="qa-mhw")
    graph = build_quiet(a, m, same_spec(), window=days_window(12))
    graph.check_invariants()
    graph.check_against(a, m)
    ds = graph.dataset
    air, sea = node_rows(ds, 0), node_rows(ds, 1)
    assert air.size == 1 and sea.size == 1
    assert day_number(ds["node_start"].values[air]).tolist() == [7]
    assert ds.attrs["n_unqualified_events_a"] == 1 and ds.attrs["n_unqualified_events_m"] == 0
    assert ds.sizes["edge"] == 0
    assert ds.attrs["presence_without_node_unit_days_a"] == 2
    assert int(ds["node_tracked_reason"].values[sea[0]]) == 8
    assert ds["node_search_status"].values.tolist() == [3, 3]


def test_qual_b_an_empty_catalog_gives_no_node_on_that_side():
    """m = 100: the air event of x (days 2-4) is short, the air catalog is empty. By hand: no
    air node, no edge, one unqualified event; the sea node (x, 2-4) sees the air present
    without node on its three days."""
    G = GCell
    a = qual_side("a", (G((0, 0), ((2, 4),)),), m=100, run="qb-ahw")
    m = qual_side("m", (G((0, 0), ((2, 4),)),), run="qb-mhw")
    assert a.tracked.dataset.sizes["event"] == 0
    graph = build_quiet(a, m, same_spec(), window=days_window(12))
    graph.check_invariants()
    ds = graph.dataset
    assert node_rows(ds, 0).size == 0 and node_rows(ds, 1).size == 1
    assert ds.sizes["edge"] == 0
    assert ds.attrs["n_unqualified_events_a"] == 1
    assert ds.attrs["presence_without_node_unit_days_a"] == 3
    assert int(ds["node_tracked_reason"].values[node_rows(ds, 1)[0]]) == 8


def test_qual_c_monitoring_absorption_in_two_cuts():
    """Monitoring, new_event, m = 3, cells x0, x1, x2 (the case f9r-frozen).
    Cut on day 3: E1 = x0 days 1-3 (3 days, qualified), E2 = x2 days 2-3 (2 days, short): one
    air node, one unqualified event, x2 present without node on days 2 and 3.
    Cut on day 12: day 4 joins x0, x1, x2: E1 and E2 are frozen into E3 (1-5, qualified).
    The catalog holds E1 (frozen, qualified) and E3; E2 (frozen, short) is left out, but its
    objects have the active root E3: E3 keeps all 9 member cell-days. One frozen row, one
    unqualified event; the edge E3 - M1 (x1, days 4-6) of f9r-frozen: contact days 4 and 5."""
    G = GCell
    lon = (0, 1, 2, 3)

    def side(name, cells, m, last):
        fx = tracked_mask(name, cells, lon_edges=lon, last=last, run_id=f"qc-{name}-{last}",
                          mode="monitoring")
        recipe = xhw.SpatialRecipe(input_layer="event_membership", steps=(
            xhw.RecipeStep.segment(footprint=xhw.Footprint.connected(1),
                                   min_area=xhw.MinArea.none()),
            xhw.RecipeStep.track(min_duration_days=m)))
        t = track_side(fx, recipe, mode="monitoring")
        return TrackedSide(t.mask, t.local, t.objects, t.lineage, t.tracked)

    a3 = side("a", (G((0, 0), ((1, 3),)), G((0, 2), ((2, 3),))), 3, 3)
    m3 = side("m", (G((0, 1), loose=((3, 3),)),), 1, 3)          # no qualified sea event yet
    ds = build_quiet(a3, m3, same_spec(), window=days_window(3)).dataset
    assert node_rows(ds, 0).size == 1
    assert ds.attrs["n_unqualified_events_a"] == 1 and ds.attrs["n_frozen_events_a"] == 0
    assert ds.attrs["presence_without_node_unit_days_a"] == 2

    a12 = side("a", (G((0, 0), ((1, 4),)), G((0, 2), ((2, 4),)), G((0, 1), ((4, 5),))), 3, 12)
    m12 = side("m", (G((0, 1), ((4, 6),)),), 1, 12)
    graph = build_quiet(a12, m12, same_spec(), window=days_window(12))
    graph.check_invariants()
    ds = graph.dataset
    air = node_rows(ds, 0)
    assert ds["node_event_id"].values[air].tolist() == [3]
    assert int(ds["node_member_cell_days"].values[air[0]]) == 9
    assert ds.attrs["n_frozen_events_a"] == 1 and ds.attrs["n_unqualified_events_a"] == 1
    assert ds.sizes["edge"] == 1
    assert ds["edge_contact_days"].values.tolist() == [2]


def test_qual_d_with_m_1_nothing_changes():
    """m = 1 (the default): every event is catalogued, the count of unqualified events is 0,
    and the edge of f9r-start-y is unchanged."""
    case = TRACKED_REAL["f9r-start-y"]
    ds = tracked_build(case).dataset
    assert ds.attrs["n_unqualified_events_a"] == 0 and ds.attrs["n_unqualified_events_m"] == 0
    assert ds.sizes["edge"] == 1


def test_qual_the_unqualified_count_is_structural_and_nonnegative():
    graph = tracked_build(TRACKED_REAL["f9r-start-y"])
    ds = graph.to_dataset()
    ds.attrs["n_unqualified_events_a"] = -1
    with pytest.raises(InvariantError, match="unqualified"):
        CouplingGraph.from_dataset(ds).check_invariants()
    ds = graph.to_dataset()
    del ds.attrs["n_unqualified_events_a"]
    with pytest.raises(SchemaError, match="n_unqualified_events_a"):
        CouplingGraph.from_dataset(ds)


# --- Dask chunks against eager inputs ---------------------------------------------------------
# The builder computes the variables it needs, so masks and object fields read with
# Dask chunks must give the eager graph, whatever the chunks cut: time chunks of 1 and 3 days split
# events, gaps and phases in the middle, and every spatial dimension goes one cell per chunk.


def _chunked(ds: xr.Dataset, time_dim: str, days: int) -> xr.Dataset:
    return ds.chunk({d: (days if d == time_dim else 1) for d in ds.dims})


def chunked_mask(mask: xhw.XMask, days: int) -> xhw.XMask:
    out = xhw.XMask.from_dataset(_chunked(mask.to_dataset(), mask.grid.time_dim, days))
    assert out.dataset["event_membership"].chunks                     # really lazy
    return out


def chunked_side(side, days: int):
    if isinstance(side, FixtureTrackedSide):
        objects = xhw.ObjectField.from_dataset(
            _chunked(side.objects.to_dataset(), side.mask.grid.time_dim, days))
        assert objects.dataset["track_id"].chunks
        return TrackedSide(chunked_mask(side.mask, days), side.local, objects, side.lineage,
                           side.tracked)
    return (chunked_mask(side.mask, days), side.catalog)


def comparable(graph: CouplingGraph) -> xr.Dataset:
    ds = graph.dataset
    for key in ("execution_summary", "graph_run_id", "xhw_provenance"):
        ds.attrs.pop(key, None)
    return ds


def _cell_pair(case, days, phases=None):
    a = (chunked_mask(case.ahw.mask, days), case.ahw.catalog)
    m = (chunked_mask(case.marine.mask, days), case.marine.catalog)
    lazy = build_coupling_graph(a, m, coupling_spec(case), window=analysis_window(case),
                                pairs=case.pairs, phases=phases)
    return build(case, phases=phases), lazy


def _grid_pair(case, days, tile=None, phases=None):
    kw = dict(window=grid_window(case), overlap=case.overlap, tolerance=case.epsilon,
              phases=phases, tile_cells=tile)
    lazy = build_coupling_graph((chunked_mask(case.a.mask, days), case.a.catalog),
                                (chunked_mask(case.m.mask, days), case.m.catalog),
                                grid_spec(case), **kw)
    return grid_build(case, phases=phases, tile_cells=tile), lazy


def _column_pair(case, days):
    lazy = build_coupling_graph((chunked_mask(case.a.mask, days), case.a.catalog),
                                (chunked_mask(case.m.mask, days), case.m.catalog),
                                col_spec(case), window=grid_window(case), overlap=case.overlap,
                                tolerance=case.epsilon)
    return col_build(case), lazy


def _tracked_3d_pair(case, days):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", xhw.XHWDataQualityWarning)
        lazy = build_coupling_graph(chunked_side(case.a, days), chunked_side(case.m, days),
                                    spec_3d(case), window=tracked_window(case),
                                    overlap=case.overlap, tolerance=case.epsilon)
    return build_3d(case), lazy


CHUNK_RUNS = {
    **{f"cell:{n}": (lambda d, c=c: _cell_pair(c, d)) for n, c in CASES.items()},
    **{f"grid:{n}:{t}": (lambda d, c=c, t=t: _grid_pair(c, d, t))
       for n, c in {**GRID, **BANDED}.items() for t in (None, 1)},
    **{f"column:{n}": (lambda d, c=c: _column_pair(c, d)) for n, c in COLUMN.items()},
    **{f"tracked:{n}": (lambda d, c=c: (tracked_build(c), tracked_build(
        c, a=chunked_side(c.a, d), m=chunked_side(c.m, d)))) for n, c in TRACKED_REAL.items()},
    **{f"3b:{n}": (lambda d, c=c: (build_3b(c), build_3b(
        c, a=chunked_side(c.a, d), m=chunked_side(c.m, d)))) for n, c in ALL_3B.items()},
    **{f"3d:{n}": (lambda d, c=c: _tracked_3d_pair(c, d)) for n, c in TRACKED_3D.items()
       if c.rule == "column_projection"},
}


@pytest.mark.parametrize("days", [1, 3])
@pytest.mark.parametrize("run", CHUNK_RUNS)
def test_dask_chunked_inputs_give_the_eager_graph(run, days):
    eager, lazy = CHUNK_RUNS[run](days)
    xr.testing.assert_identical(comparable(eager), comparable(lazy))
    assert not any(v.chunks for v in lazy.dataset.variables.values())   # nothing stays lazy
    lazy.check_invariants()


@pytest.mark.parametrize("days", [1, 3])
def test_dask_chunks_keep_the_phase_links(days):
    for name in ("f3", "f8-membership"):
        case = CASES[name]
        eager, lazy = _cell_pair(case, days, phases=twin_phases(case))
        assert lazy.dataset.sizes["edge_phase"] > 0
        xr.testing.assert_identical(comparable(eager), comparable(lazy))
    case = BANDED["g-bands"]
    eager, lazy = _grid_pair(case, days, tile=1, phases=grid_twin(case))
    assert lazy.dataset.sizes["edge_phase"] > 0
    xr.testing.assert_identical(comparable(eager), comparable(lazy))


# --- tracked event qualification across spatial rules -----------------------------------------


def _with_min_duration(side, m: int):
    """Rebuild the tracked side with a minimum track duration of `m`.
    Shorter events stay in the graph and are omitted from the tracked catalog."""
    recipe = side.objects.recipe
    steps = tuple(dataclasses.replace(s, min_duration_days=m) if s.op == "track" else s
                  for s in recipe.steps)
    t = track_side(Fixture(side.mask, side.local), dataclasses.replace(recipe, steps=steps),
                   mode=side.objects.analysis_mode)
    return TrackedSide(t.mask, t.local, t.objects, t.lineage, t.tracked)


def _tracked_any(case, a, m):
    if case.rule == "column_projection":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", xhw.XHWDataQualityWarning)
            return build_coupling_graph(a, m, spec_3d(case), window=tracked_window(case),
                                        overlap=case.overlap, tolerance=case.epsilon)
    return build_3b(case, a=a, m=m)


def _edges_by_event(graph) -> dict:
    ds = graph.dataset
    event = dict(zip(ds["node_number"].values.tolist(), ds["node_event_id"].values.tolist()))
    return {(event[int(a)], event[int(m)]): (int(t_), int(s), int(c))
            for a, m, t_, s, c in zip(ds["edge_node_a"].values, ds["edge_node_m"].values,
                                      ds["edge_association_type"].values,
                                      ds["edge_status"].values, ds["edge_contact_days"].values)}


QUAL_CASES = {**ALL_3B, **TRACKED_3D}


@pytest.mark.parametrize("m", [2, 3])
@pytest.mark.parametrize("name", QUAL_CASES)
def test_min_duration_over_one_on_every_rule_with_tracked_sides(name, m):
    """Check m > 1 on same_support, coastal_pairs, coupling_grid and column_projection.
    The oracle takes events of duration >= m directly from the LineageGraph and counts others
    in n_unqualified_events; and the edges are those of m = 1 (whose graph reproduces the
    hand-written literals of each case) between the remaining nodes. The rebuild agrees."""
    case = QUAL_CASES[name]
    base = _tracked_any(case, side_input(case.a), side_input(case.m))
    sides = {s: (_with_min_duration(getattr(case, s), m)
                 if isinstance(getattr(case, s), FixtureTrackedSide)
                 else side_input(getattr(case, s))) for s in ("a", "m")}
    graph = _tracked_any(case, sides["a"], sides["m"])
    graph.check_invariants()
    kw = ({"pairs": case.phases} if case.rule == COASTAL_PAIRS
          else {"overlap": case.overlap} if case.overlap is not None else {})
    graph.check_against(sides["a"], sides["m"], **kw)
    ds = graph.dataset
    kept = {}
    for s, code in (("a", 0), ("m", 1)):
        if not isinstance(sides[s], TrackedSide):
            continue
        lin = sides[s].lineage.dataset
        long_ = lin["event_duration_days"].values >= m
        kept[code] = set(lin["event_number"].values[long_].tolist())
        assert set(ds["node_event_id"].values[ds["node_side"].values == code].tolist()) \
            == kept[code]
        assert int(ds.attrs[f"n_unqualified_events_{s}"]) == int((~long_).sum())
    want = {k: v for k, v in _edges_by_event(base).items()
            if all(k[c] in ev for c, ev in kept.items())}
    assert _edges_by_event(graph) == want


def test_min_duration_over_one_leaves_events_out_on_every_rule():
    """The parametrized test above is not vacuous: with m = 3 every rule loses an event."""
    lost = {}
    for name, case in QUAL_CASES.items():
        for s in ("a", "m"):
            side = getattr(case, s)
            if isinstance(side, FixtureTrackedSide):
                d = side.lineage.dataset["event_duration_days"].values
                lost[case.rule] = lost.get(case.rule, 0) + int((d < 3).sum())
    assert all(lost.get(rule, 0) > 0 for rule in
               ("same_support", COASTAL_PAIRS, "coupling_grid", "column_projection")), lost


@pytest.mark.parametrize("m", [1, 3])
def test_the_survivor_merge_rule_keeps_the_older_event_as_the_node(m):
    """Monitoring, merge_rule="survivor", the cells of test_qual_c cut on day 12: x0 days 1-4,
    x2 days 2-4, x1 days 4-5 (air); x1 days 4-6 (sea). Day 4 joins the three air patches.
    Under survivor the older event E1 keeps its name and absorbs E2 (by hand: E1 = 1-5, member
    cell-days 4 + 3 + 2 = 9; E2 frozen into E1). With m = 1 the catalog holds E1 and E2
    (frozen): one air node E1, one frozen row. With m = 3 E2 (2 days) is out of the catalog:
    one air node E1, no frozen row, one unqualified event. Either way the edge is E1 - M1,
    contact days 4 and 5."""
    G = GCell
    lon = (0, 1, 2, 3)

    def side(name, cells, m_, run):
        fx = tracked_mask(name, cells, lon_edges=lon, last=12, run_id=run, mode="monitoring")
        recipe = xhw.SpatialRecipe(input_layer="event_membership", steps=(
            xhw.RecipeStep.segment(footprint=xhw.Footprint.connected(1),
                                   min_area=xhw.MinArea.none()),
            xhw.RecipeStep.track(min_duration_days=m_)))
        t = track_side(fx, recipe, mode="monitoring", merge_rule="survivor")
        return TrackedSide(t.mask, t.local, t.objects, t.lineage, t.tracked)

    a = side("a", (G((0, 0), ((1, 4),)), G((0, 2), ((2, 4),)), G((0, 1), ((4, 5),))), m,
             f"qs-a-{m}")
    s = side("m", (G((0, 1), ((4, 6),)),), 1, f"qs-m-{m}")
    graph = build_quiet(a, s, same_spec(), window=days_window(12))
    graph.check_invariants()
    graph.check_against(a, s)
    ds = graph.dataset
    air = node_rows(ds, 0)
    assert ds["node_event_id"].values[air].tolist() == [1]
    assert day_number(ds["node_start"].values[air]).tolist() == [1]
    assert day_number(ds["node_end"].values[air]).tolist() == [5]
    assert int(ds["node_member_cell_days"].values[air[0]]) == 9
    assert ds.attrs["n_frozen_events_a"] == (1 if m == 1 else 0)
    assert ds.attrs["n_unqualified_events_a"] == (0 if m == 1 else 1)
    assert ds.sizes["edge"] == 1
    assert ds["edge_contact_days"].values.tolist() == [2]
    assert int(ds["node_event_id"].values[ds["node_number"].values.tolist().index(
        int(ds["edge_node_a"].values[0]))]) == 1


def _tracked(t):
    return TrackedSide(t.mask, t.local, t.objects, t.lineage, t.tracked)


def test_grid_native_q_counts_a_member_cell_outside_every_unit():
    """x3b-grid-two-units plus a third air cell (H, 2), lon [2, 3], in the same tracked patch on
    day 4, outside the targets j and k. By hand: N and Q do not change (GRID_3B_MEASURES); the
    native Q of the air gains that whole cell by its own geometry: 3 x sphere(0.4, 1.4, 0, 1)
    instead of 2 x (every member cell with valid evidence, before the support cuts it)."""
    G = GCell
    a, m = _sides_3b("x3b-grid-out",
                     (G((1, 0), ((4, 4),)), G((1, 1), ((4, 4),)), G((1, 2), ((4, 4),))),
                     (G((0, 0), ((3, 5),)), G((0, 1), ((3, 5),))), lon_a=(0, 1, 2, 3),
                     lon_m=(0, 1, 2), lat_a=(-0.6, 0.4, 1.4), last=8)
    overlap = xhw.build_overlap_table(a.mask, m.mask)
    spec = xhw.CouplingSpec(
        strategy="event_first", phenomena=("ahw", "mhw"), spatial_rule="coupling_grid",
        spatial_params=(("grid", overlap.checksum), ("remap", "fractional_coverage"),
                        ("binarization_threshold", 0.5)),
        lag_window_days=(-10, 10), membership_basis="event_membership", min_phase_days=1,
        matching="many_to_many", max_separation_days=1)
    graph = build_coupling_graph(_tracked(a), _tracked(m), spec, window=days_window(8),
                                 overlap=overlap, tolerance=1e-3)
    graph.check_invariants()
    ds = graph.dataset
    got = [float(ds[f"edge_area_time_{k}_{x}"].values[0]) for x in ("a", "m")
           for k in ("numerator", "denominator", "native")]
    e = GRID_3B_MEASURES
    want = [e.n_a, e.q_a, 3 * sphere(0.4, 1.4, 0, 1), e.n_m, e.q_m, e.qn_m]
    assert ds.sizes["edge"] == 1
    assert all(math.isclose(x, y, rel_tol=REAL_RTOL, abs_tol=REAL_ATOL)
               for x, y in zip(got, want)), (got, want)


def test_column_5b_native_q_counts_an_air_cell_outside_the_volume_cell():
    """x3d-col-5b plus a third air cell lon [1.5, 2.5] in the tracked air patch on day 4,
    outside the volume cell j = lon [0, 1]. By hand: N and Q of both sides do not change
    (COL_5B_MEASURES); the native Q of the air gains sphere(0, 1, 1.5, 2.5)."""
    G = GCell
    fa, _ = real_side("a", (G((0, 0), ((4, 4),), ("a1",)), G((0, 1), ((4, 4),), ("a2",)),
                            G((0, 2), ((4, 4),), ("a3",))),
                      lat_edges=(0, 1), lon_edges=(-0.5, 0.5, 1.5, 2.5), last=6,
                      run_id="x3d-5b-out-ahw")
    fm, _ = real_side("m", (G((1, 0, 0), ((4, 4),), ("m1",)),), lat_edges=(0, 1),
                      lon_edges=(0, 1), z_edges=(0, 5, 20), last=6, run_id="x3d-5b-out-mhw",
                      area_m2=AJ_M2)
    a = _tracked(track_side(fa, tracked_recipe("event_membership")))
    m = _tracked(track_side(fm, tracked_recipe("event_membership")))
    overlap = xhw.build_overlap_table(a.mask, m.mask)
    spec = xhw.CouplingSpec(
        strategy="event_first", phenomena=("ahw", "mhw"), spatial_rule="column_projection",
        spatial_params=(("depth_min_m", 0.0), ("depth_max_m", 20.0), ("column_threshold", 0.5),
                        ("min_vertical_coverage", 0.5), ("grid", overlap.checksum),
                        ("remap", "fractional_coverage"), ("binarization_threshold", 0.5)),
        lag_window_days=(-10, 10), membership_basis="event_membership", min_phase_days=1,
        matching="many_to_many", max_separation_days=1)
    graph = build_coupling_graph(a, m, spec, window=days_window(6), overlap=overlap,
                                 tolerance=0.0)
    graph.check_invariants()
    ds = graph.dataset
    got = [float(ds[f"edge_area_time_{k}_a"].values[0])
           for k in ("numerator", "denominator", "native")]
    got += [float(ds[f"edge_volume_time_{k}_m"].values[0])
            for k in ("numerator", "denominator", "native")]
    e = COL_5B_MEASURES
    want = [e.n_a, e.q_a, e.qn_a + sphere(0, 1, 1.5, 2.5), e.n_m, e.q_m, e.qn_m]
    assert ds.sizes["edge"] == 1
    assert all(math.isclose(x, y, rel_tol=REAL_RTOL, abs_tol=REAL_ATOL)
               for x, y in zip(got, want)), (got, want)


@pytest.mark.parametrize("strategy", ["event_first", "mask_first"])
def test_a_layer_thickness_that_is_not_1d_is_refused_by_the_column(strategy):
    """VerticalSpec rejects time-dependent geometry. Column projection rejects a 3-D static
    thickness array, including partial bottom cells, for compound phases and coupling graphs."""
    with pytest.raises(xhw.NotSupportedError, match="time-dependent vertical geometry"):
        xhw.VerticalSpec(coordinate="z", thickness="dz", thickness_units="m",
                         time_dependent=True)
    case = COLUMN["real-c-base"]
    mask = case.m.mask
    g, v = mask.grid, mask.grid.vertical
    ds = mask.dataset.copy()
    ds[v.thickness] = ds[v.thickness].broadcast_like(ds[g.domain_mask]).copy()
    partial = xhw.XMask.from_dataset(ds, grid=g, definition=mask.definition,
                                     baseline=mask.baseline, provenance=mask.provenance)
    build_ = build_coupling_graph if strategy == "event_first" else xhw.build_compound_phases
    with pytest.raises(xhw.NotSupportedError, match="1-D layer thickness"):
        build_((case.a.mask, case.a.catalog), (partial, case.m.catalog),
               col_spec(case, strategy=strategy), window=grid_window(case),
               overlap=case.overlap, tolerance=case.epsilon)



# --- six configurations of the public CouplingGraph schema 0.1 -------------------------------


def _six_configurations():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", xhw.XHWDataQualityWarning)
        return {
            "core_same_support": build(CASES["f1-s1"]),
            "coastal_pairs": build(CASES["f3"]),
            "coupling_grid": grid_build(next(iter(GRID.values()))),
            "column_projection": col_build(COLUMN["real-c-base"]),
            "column_projection_5b": col_build(COLUMN["real-c5b-remapped"]),
            "tracked_side": build_3b(TRACKED_3B["x3b-mixed-sea"]),
            "phase_links": build(CASES["f8-membership"],
                                 phases=twin_phases(CASES["f8-membership"])),
        }


@pytest.mark.parametrize("config", ["core_same_support", "coastal_pairs", "coupling_grid",
                                    "column_projection", "column_projection_5b", "tracked_side",
                                    "phase_links"])
@pytest.mark.parametrize("decode_timedelta", [None, True])
def test_the_public_graph_round_trips_through_netcdf_in_every_configuration(
        config, decode_timedelta, tmp_path):
    """Write, read with the public ``xhw.CouplingGraph`` and compare the whole Dataset (tables,
    coordinates, variable and global attributes), schema 0.1, invariants checked. Also read with
    ``decode_timedelta=True``, the default of older xarray versions: the ``units: days``
    variables come back as timedeltas and are read as the integer days written."""
    graph = _six_configurations()[config]
    assert isinstance(graph, xhw.CouplingGraph)
    path = tmp_path / f"{config}.nc"
    graph.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf", decode_timedelta=decode_timedelta) as ds:
        if decode_timedelta and config == "tracked_side":
            assert ds["node_bridged_days"].dtype.kind == "m"
        back = xhw.CouplingGraph.from_dataset(ds.load())
    back.check_invariants()
    assert back.schema_version == "0.1" and back.to_dataset().attrs["xhw_schema_version"] == "0.1"
    same_tables(graph, back)
    xr.testing.assert_identical(graph.to_dataset(), back.to_dataset())
    if config == "tracked_side":
        assert "node_tracked_reason" in back.dataset
    if config == "phase_links":
        assert back.dataset.sizes["edge_phase"] > 0 and back.phase_link_status != "not_evaluated"
    if config == "column_projection":
        assert "edge_volume_time_numerator_m" in back.dataset


#: Frozen schema 0.1 of the public CouplingGraph. Variables as
#: 'name dims dtype-kind units [attribute names]' (core: same_support, cells on both
#: sides) and, per configuration, the entries it adds to and removes from the core,
#: and the global attributes it adds.
FROZEN_CORE_VARIABLES = (
    'edge_active_days_a edge i - []',
    'edge_active_days_a_joint_valid edge i - []',
    'edge_active_days_m edge i - []',
    'edge_active_days_m_joint_valid edge i - []',
    'edge_active_intersection_days edge i - []',
    'edge_active_intersection_days_joint_valid edge i - []',
    'edge_active_union_days edge i - []',
    'edge_active_union_days_joint_valid edge i - []',
    'edge_area_time_denominator_a edge f m2 day [units]',
    'edge_area_time_denominator_m edge f m2 day [units]',
    'edge_area_time_native_a edge f m2 day [units]',
    'edge_area_time_native_m edge f m2 day [units]',
    'edge_area_time_numerator_a edge f m2 day [units]',
    'edge_area_time_numerator_m edge f m2 day [units]',
    'edge_association_type edge i - [flag_meanings flag_values]',
    'edge_cell_area_a edge f m2 [units]',
    'edge_contact_days edge i - []',
    'edge_contact_days_joint_valid edge i - []',
    'edge_contact_gap_missing_days edge i - []',
    'edge_extent_provisional edge b - []',
    'edge_gap_missing_days_a edge i - []',
    'edge_gap_missing_days_m edge i - []',
    'edge_interval_intersection_days edge i - []',
    'edge_interval_union_days edge i - []',
    'edge_lag_in_window edge i - [flag_meanings flag_values]',
    'edge_lag_start_days edge i - []',
    'edge_lag_uncertain edge b - []',
    'edge_n_phases edge i - []',
    'edge_n_witnesses edge i - []',
    'edge_node_a edge i - []',
    'edge_node_m edge i - []',
    'edge_number edge i - []',
    'edge_pending_reason edge u - [flag_masks flag_meanings]',
    'edge_phase_contribution_days edge_phase i - []',
    'edge_phase_edge edge_phase i - []',
    'edge_phase_number edge_phase i - []',
    'edge_phase_relation_lag_in_window edge_phase b - []',
    'edge_phase_relation_lag_uncertain edge_phase b - []',
    'edge_phase_relation_status edge_phase i - [flag_meanings flag_values]',
    'edge_phase_status edge_phase i - [flag_meanings flag_values]',
    'edge_piece_area_a edge f m2 [units]',
    'edge_separation_days edge i - []',
    'edge_status edge i - [flag_meanings flag_values]',
    'edge_temporal_subtype edge i - [flag_meanings flag_values]',
    'edge_unit_area edge f m2 [units]',
    'edge_volume_native_m edge f m3 [units]',
    'edge_volume_time_denominator_m edge f m3 day [units]',
    'edge_volume_time_native_m edge f m3 day [units]',
    'edge_volume_time_numerator_m edge f m3 day [units]',
    'edge_weight_m edge f m3 [units]',
    'node_catalog_run_id node U - []',
    'node_censor_reason node u - []',
    'node_clipped_after_days node i - []',
    'node_clipped_before_days node i - []',
    'node_end node M - []',
    'node_event_id node i - []',
    'node_index_a_x node i - []',
    'node_index_a_y node i - []',
    'node_index_m_x node i - []',
    'node_index_m_y node i - []',
    'node_left_censored node b - []',
    'node_n_units node i - []',
    'node_number node i - []',
    'node_qualified node b - []',
    'node_right_censored node b - []',
    'node_search_evaluable_days node i - []',
    'node_search_pending_days node i - []',
    'node_search_reason node u - [flag_masks flag_meanings]',
    'node_search_required_days node i - []',
    'node_search_status node i - [flag_meanings flag_values]',
    'node_search_uncovered_days node i - []',
    'node_search_unknown_days node i - []',
    'node_side node i - [flag_meanings flag_values]',
    'node_start node M - []',
    'union_area_time_denominator_m  f m2 day [units]',
    'union_area_time_numerator_a  f m2 day [units]',
    'union_area_time_numerator_m  f m2 day [units]',
    'union_volume_time_denominator_m  f m3 day [units]',
    'union_volume_time_numerator_m  f m3 day [units]',
    'witness_day_a witness M - []',
    'witness_day_m witness M - []',
    'witness_edge witness i - []',
    'witness_filled_a witness b - []',
    'witness_filled_m witness b - []',
    'witness_fraction_a witness f 1 [long_name units]',
    'witness_fraction_m witness f 1 [long_name units]',
    'witness_joined_gap_a witness b - []',
    'witness_joined_gap_m witness b - []',
    'witness_unit witness i - []',
    'witness_valid_a witness b - []',
    'witness_valid_m witness b - []',
)
FROZEN_CORE_ATTRS = (
    'Conventions', 'analysis_mode', 'baseline_id_a', 'baseline_id_m', 'coupling_id',
    'day_definition_a', 'day_definition_m', 'day_shift_days', 'definition_id_a', 'definition_id_m',
    'execution_summary', 'geometry_evidence', 'granularity_a', 'granularity_m', 'graph_run_id',
    'grid_id_a', 'grid_id_m', 'location_shape_a', 'location_shape_m', 'max_separation_days',
    'membership_basis', 'min_phase_days', 'on_day_definition_mismatch', 'phase_link_status',
    'phenomenon_a', 'phenomenon_m', 'source_catalog_run_id_a', 'source_catalog_run_id_m',
    'source_mask_run_id_a', 'source_mask_run_id_m', 'source_window_end_a', 'source_window_end_m',
    'source_window_start_a', 'source_window_start_m', 'time_matching', 'window_end',
    'window_start', 'xhw_baseline_a', 'xhw_baseline_m', 'xhw_coupling', 'xhw_definition_a',
    'xhw_definition_m', 'xhw_grid_a', 'xhw_grid_m', 'xhw_provenance', 'xhw_schema',
    'xhw_schema_version',
)
FROZEN_CONFIGURATIONS = {
    'core_same_support': {
        "adds": (),
        "removes": (),
        "attrs": (),
    },
    'coastal_pairs': {
        "adds": (),
        "removes": (),
        "attrs": (
            'pairs_checksum', 'pairs_schema_version',
        ),
    },
    'coupling_grid': {
        "adds": (
            'edge_area_time_denominator_a edge f km2 day [units]',
            'edge_area_time_denominator_m edge f km2 day [units]',
            'edge_area_time_native_a edge f km2 day [units]',
            'edge_area_time_native_m edge f km2 day [units]',
            'edge_area_time_numerator_a edge f km2 day [units]',
            'edge_area_time_numerator_m edge f km2 day [units]',
            'edge_cell_area_a edge f km2 [units]', 'edge_piece_area_a edge f km2 [units]',
            'edge_unit_area edge f km2 [units]',
            'union_area_time_denominator_m  f km2 day [units]',
            'union_area_time_numerator_a  f km2 day [units]',
            'union_area_time_numerator_m  f km2 day [units]',
        ),
        "removes": (
            'edge_area_time_denominator_a edge f m2 day [units]',
            'edge_area_time_denominator_m edge f m2 day [units]',
            'edge_area_time_native_a edge f m2 day [units]',
            'edge_area_time_native_m edge f m2 day [units]',
            'edge_area_time_numerator_a edge f m2 day [units]',
            'edge_area_time_numerator_m edge f m2 day [units]',
            'edge_cell_area_a edge f m2 [units]', 'edge_piece_area_a edge f m2 [units]',
            'edge_unit_area edge f m2 [units]', 'union_area_time_denominator_m  f m2 day [units]',
            'union_area_time_numerator_a  f m2 day [units]',
            'union_area_time_numerator_m  f m2 day [units]',
        ),
        "attrs": (
            'grid_binarization_threshold', 'grid_checksum', 'grid_n_units', 'grid_schema_version',
            'grid_tolerance',
        ),
    },
    'column_projection': {
        "adds": (
            'node_index_m_z node i - []',
        ),
        "removes": (),
        "attrs": (
            'column_depth_range_m', 'column_layer_bottom_m', 'column_layer_top_m',
            'column_min_vertical_coverage', 'column_n_units', 'column_threshold',
            'column_tolerance',
        ),
    },
    'column_projection_5b': {
        "adds": (
            'edge_area_time_denominator_a edge f km2 day [units]',
            'edge_area_time_denominator_m edge f km2 day [units]',
            'edge_area_time_native_a edge f km2 day [units]',
            'edge_area_time_native_m edge f km2 day [units]',
            'edge_area_time_numerator_a edge f km2 day [units]',
            'edge_area_time_numerator_m edge f km2 day [units]',
            'edge_cell_area_a edge f km2 [units]', 'edge_piece_area_a edge f km2 [units]',
            'edge_unit_area edge f km2 [units]', 'node_index_m_z node i - []',
            'union_area_time_denominator_m  f km2 day [units]',
            'union_area_time_numerator_a  f km2 day [units]',
            'union_area_time_numerator_m  f km2 day [units]',
        ),
        "removes": (
            'edge_area_time_denominator_a edge f m2 day [units]',
            'edge_area_time_denominator_m edge f m2 day [units]',
            'edge_area_time_native_a edge f m2 day [units]',
            'edge_area_time_native_m edge f m2 day [units]',
            'edge_area_time_numerator_a edge f m2 day [units]',
            'edge_area_time_numerator_m edge f m2 day [units]',
            'edge_cell_area_a edge f m2 [units]', 'edge_piece_area_a edge f m2 [units]',
            'edge_unit_area edge f m2 [units]', 'union_area_time_denominator_m  f m2 day [units]',
            'union_area_time_numerator_a  f m2 day [units]',
            'union_area_time_numerator_m  f m2 day [units]',
        ),
        "attrs": (
            'column_depth_range_m', 'column_layer_bottom_m', 'column_layer_top_m',
            'column_min_vertical_coverage', 'column_n_units', 'column_threshold',
            'column_tolerance', 'grid_binarization_threshold', 'grid_checksum', 'grid_n_units',
            'grid_schema_version', 'grid_tolerance',
        ),
    },
    'tracked_side': {
        "adds": (
            'edge_n_units edge i - []', 'node_bridged_days node i days [long_name units]',
            'node_member_cell_days node i 1 [long_name units]',
            'node_morphology_cell_days node i 1 [long_name units]',
            'node_open_days_left node i days [long_name units]',
            'node_open_days_right node i days [long_name units]',
            'node_tracked_reason node u - [flag_masks flag_meanings]',
            'node_unqualified_cell_days node i 1 [long_name units]',
            'witness_measure_a witness f m2 [units]', 'witness_measure_m witness f m2 [units]',
            'witness_unit_measure witness f m2 [units]',
        ),
        "removes": (),
        "attrs": (
            'lineage_merge_rule_m', 'n_frozen_events_m', 'n_unqualified_events_m',
            'presence_without_node_unit_days_m', 'source_lineage_run_id_m',
            'source_local_catalog_run_id_m', 'source_objects_run_id_m',
        ),
    },
    'phase_links': {
        "adds": (),
        "removes": (),
        "attrs": (
            'phase_day_policy_evidence', 'source_phase_coupling_id', 'source_phase_run_id',
            'source_phase_schema_version',
        ),
    },
}
#: the flag attributes (codes) of every coded variable, as (name, value) pairs
FROZEN_FLAGS = {
    'edge_association_type': (('flag_meanings', 'concurrent a_precedes_m m_precedes_a'), ('flag_values', [0, 1, 2])),  # noqa: E501
    'edge_lag_in_window': (('flag_meanings', 'outside_window inside_window undetermined'), ('flag_values', [0, 1, 2])),  # noqa: E501
    'edge_pending_reason': (('flag_masks', [1, 2]), ('flag_meanings', 'first_end_censored second_start_censored')),  # noqa: E501
    'edge_phase_relation_status': (('flag_meanings', 'not_eligible eligible pending_uncertain_lag'), ('flag_values', [0, 1, 2])),  # noqa: E501
    'edge_phase_status': (('flag_meanings', 'confirmed provisional pending'), ('flag_values', [0, 1, 2])),  # noqa: E501
    'edge_status': (('flag_meanings', 'accepted pending'), ('flag_values', [0, 1])),
    'edge_temporal_subtype': (('flag_meanings', 'not_applicable partial_overlap a_in_m m_in_a equal_interval undetermined'), ('flag_values', [0, 1, 2, 3, 4, 5])),  # noqa: E501
    'node_search_reason': (('flag_masks', [1, 2, 4, 8, 16, 32, 64, 128, 256]), ('flag_meanings', 'no_support unknown_day window_limit source_limit censored_endpoint unqualified_candidate qualification_context complete_no_match monitoring_cutoff')),  # noqa: E501
    'node_search_status': (('flag_meanings', 'accepted undetermined pending known_unmatched'), ('flag_values', [0, 1, 2, 3])),  # noqa: E501
    'node_side': (('flag_meanings', 'atmospheric marine'), ('flag_values', [0, 1])),
    'node_tracked_reason': (('flag_masks', [1, 2, 4, 8]), ('flag_meanings', 'no_thermal_evidence endpoint_without_evidence_start endpoint_without_evidence_end presence_without_node')),  # noqa: E501
}


def _schema_signature(obj) -> tuple:
    """Variables as 'name dims dtype-kind units [attribute names]', the global attribute names
    and the values of the flag attributes of every coded variable."""
    ds = obj.to_dataset()
    variables, flags = set(), {}
    for n in ds.variables:
        a = ds[n].attrs
        variables.add(f"{n} {','.join(ds[n].dims)} {ds[n].dtype.kind} {a.get('units') or '-'} "
                      f"[{' '.join(sorted(a))}]")
        coded = sorted(k for k in a if k.startswith("flag_"))
        if coded:
            flags[n] = tuple((k, a[k] if isinstance(a[k], str) else np.asarray(a[k]).tolist())
                             for k in coded)
    return variables, set(ds.attrs), flags


@pytest.mark.parametrize("config", list(FROZEN_CONFIGURATIONS))
def test_the_schema_of_each_configuration_is_frozen(config):
    """Names, dimensions, dtype kinds and units of every variable and the names of
    every attribute of the six configurations are those of the public schema 0.1. A change here
    raises the schema version and updates this snapshot on purpose."""
    variables, attrs, flags = _schema_signature(_six_configurations()[config])
    frozen = FROZEN_CONFIGURATIONS[config]
    want = (set(FROZEN_CORE_VARIABLES) | set(frozen["adds"])) - set(frozen["removes"])
    assert variables == want, (sorted(variables - want), sorted(want - variables))
    want_attrs = set(FROZEN_CORE_ATTRS) | set(frozen["attrs"])
    assert attrs == want_attrs, sorted(attrs ^ want_attrs)
    assert {n: FROZEN_FLAGS.get(n) for n in flags} == flags, sorted(
        n for n in flags if FROZEN_FLAGS.get(n) != flags[n])


@pytest.mark.parametrize("excess,fails", [(3e-16, False), (1e-9, True)])
def test_invariant_11_tolerates_the_last_bit_of_the_area_sums(excess, fails):
    """When a target cell is fully covered, summing its pieces can give a Q slightly greater
    than Q native, the whole-cell measure. Relative slack of 1e-12 allows rounding error
    while rejecting a relative excess of 1e-9."""
    graph = grid_build(GRID["real-g-base"])
    ds = edited(graph, edge_area_time_denominator_m=lambda q: graph.dataset[
        "edge_area_time_native_m"].values * (1 + excess))
    back = CouplingGraph.from_dataset(ds)
    if fails:
        with pytest.raises(InvariantError, match="0 <= N <= Q <= Q native fails on side m"):
            back.check_invariants()
    else:
        back.check_invariants()


def test_invariant_11_has_no_absolute_slack_on_tiny_areas():
    """A positive Q of the sea of 6e-11 with a zero Q native must still
    fail; an absolute slack of 1e-9 would have accepted it."""
    graph = grid_build(GRID["real-g-base"])
    assert not np.isnan(graph.dataset["edge_area_time_native_m"].values).all()
    ds = edited(graph, edge_area_time_denominator_m=lambda q: np.where(np.isnan(q), q, 6e-11),
                edge_area_time_numerator_m=lambda n: np.where(np.isnan(n), n, 0.0),
                edge_area_time_native_m=lambda q: np.where(np.isnan(q), q, 0.0))
    with pytest.raises(InvariantError, match="0 <= N <= Q <= Q native fails on side m"):
        CouplingGraph.from_dataset(ds).check_invariants()


def test_two_witnesses_with_the_same_keys_are_an_internal_error():
    """(edge, unit, day A, day M) is unique by construction; a repeat
    would leave the order to the other fields (and to NaN), so it is refused."""
    from xhw._coupling import _WITNESS_FIELDS, _sorted_witnesses

    nan = float("nan")
    dtype = np.dtype(list(_WITNESS_FIELDS[:11]))
    late = (0, 4, 4, True, True, False, False, False, False, nan, nan)
    soon = (0, 3, 3, True, True, False, False, False, False, nan, nan)
    with pytest.raises(InvariantError, match="share unit and days"):
        _sorted_witnesses(np.array([soon, late, soon], dtype), np.array([3]))
    # the same keys in two edges are two witnesses; each edge is sorted on its own
    out = _sorted_witnesses(np.array([late, soon, soon], dtype), np.array([2, 1]))
    assert out["day_a"].tolist() == [3, 4, 3]


def test_the_graph_does_not_depend_on_the_block_of_the_edge_store(monkeypatch):
    """The edges are stored by blocks (memory); order, witnesses and float sums must not see
    where a block ends."""
    import xhw._coupling as module

    def built(case):
        """The graph with the counts of its summary: the estimate does depend on the block."""
        graph = grid_build(case)
        counts = {k: v for k, v in summary(graph).items() if not k.startswith("estimated_bytes")}
        return graph.dataset.assign_attrs(execution_summary=json.dumps(counts))

    whole = {name: built(case) for name, case in GRID.items()}
    assert max(ds.sizes["edge"] for ds in whole.values()) > 2
    for size in (1, 2):
        monkeypatch.setattr(module, "_EDGE_BLOCK", size)
        for name, case in GRID.items():
            xr.testing.assert_identical(built(case), whole[name])


@pytest.mark.parametrize("size", [1, 7, 4096])
def test_the_edge_store_keeps_the_order_of_the_sums_and_of_the_witnesses(size, monkeypatch):
    """Against the plain definition: a dict ``(key, day) -> value``
    over the edges in the order of the graph (first place, last value) and Python's ``sum``;
    sorted tuples for the witnesses. The edges arrive in another order, the first one without
    witnesses (no builder gives one today), and the sum depends on the order."""
    import xhw._coupling as module

    monkeypatch.setattr(module, "_EDGE_BLOCK", size)
    rng = np.random.default_rng(5)
    n = 60
    id_a, id_m = rng.permutation(n) + 1, rng.permutation(n) + 1
    rows = []
    for k in range(n):
        days = rng.permutation(12)[:rng.integers(0, 9)].astype(np.int64)
        wit = [] if k == 0 else [
            (int(u), int(d), int(d), True, bool(d % 2), False, False, False, False, 0.5,
             float("nan"), float(k), float(d), 1.0)
            for u in rng.permutation(3) for d in rng.permutation(5)[:2]]
        value = float(rng.normal() * 10.0 ** rng.integers(-12, 12))
        rows.append({
            "a": k, "m": n - 1 - k, "kind": 0, "subtype": 0, "lag": -k, "uncertain": False,
            "in_window": 1, "sep": -1, "status": 0, "pending": 0, "provisional": False, "i": 1,
            "u": 1, "counts": list(range(k, k + 13)), "constants": (value,) * 5,
            "areas": [value] * 6, "volumes": [-0.0] * 3, "n_units": 3, "witnesses": wit,
            "union": [("air", ((k % 4, 0),), value, days), ("sea_n", (k % 4, 0), value, days),
                      ("sea_q", (k % 3,), value / 3, np.arange(k % 5)),
                      # they cancel: even the compensated sum of Python depends on the order
                      ("vol_q", (k, 0), (1e32, 1e16, 1.0, -1e32, -1e16)[k % 5], np.arange(1))]})
    graph_order = sorted(rows, key=lambda r: (id_a[r["a"]], id_m[r["m"]]))
    want = {}
    for kind in ("air", "sea_n", "sea_q", "vol_n", "vol_q"):
        found = {}
        for r in graph_order:
            for kind_, key, value, days in r["union"]:
                if kind_ == kind:
                    found.update({(key, d): value for d in days.tolist()})
        want[kind] = float(sum(found.values()))
        if kind == "vol_q":              # the case can tell the order of arrival
            assert want[kind] != float(sum(r["union"][3][2] for r in rows))
    table = [(e, *w) for e, r in enumerate(graph_order, 1) for w in sorted(r["witnesses"])]
    lags = [r["lag"] for r in graph_order]

    store = module._EdgeStore(n, n, tracked=True)
    store.extend(rows)
    store.finish(id_a, id_m)
    assert store.column("lag").tolist() == lags
    assert np.signbit(store.column("volumes", 2)).all()
    got = store.take_unions()
    assert {k: v.hex() for k, v in got.items()} == {k: v.hex() for k, v in want.items()}
    wit = store.take_witnesses()
    names = ("edge", *(name for name, _t in module._WITNESS_FIELDS))
    assert set(wit) == set(names)
    for j, name in enumerate(names):
        np.testing.assert_array_equal(wit[name], [row[j] for row in table])


# --- check_invariants by blocks -------------------------------------------------------------------

@pytest.mark.parametrize("size", [1, 3, 8, 1 << 16])
def test_the_block_helpers_follow_their_plain_definitions(size, monkeypatch):
    """Against sets, dicts and sorted tuples, with rows in and out of order, repeated rows,
    edges without rows and an edge longer than the block."""
    import xhw._coupling as module

    monkeypatch.setattr(module, "_CHECK_BLOCK", size)
    rng = np.random.default_rng(11)
    n = 9
    verdicts = set()
    for trial in range(60):
        k = int(rng.integers(0, 40))
        edge = rng.choice([1, 3, 3, 3, 3, 4, 8], k).astype(np.int64)
        unit = rng.integers(0, 3, k)
        stamp = np.datetime64("2001-01-01T00", "ns") + rng.integers(0, 96, k).astype(
            "timedelta64[h]")
        rows = sorted(zip(edge.tolist(), unit.tolist(), stamp.tolist()))
        if trial % 3:                            # sorted; then also without repeated days
            if trial % 3 == 2:
                rows = list({(e, u, s // (86400 * 10**9)): (e, u, s) for e, u, s in rows}.values())
            edge, unit = (np.array([r[j] for r in rows], np.int64) for j in (0, 1))
            stamp = np.array([r[2] for r in rows], "datetime64[ns]")
        day = stamp.astype("datetime64[D]").astype(np.int64)
        keys = list(zip(edge.tolist(), unit.tolist(), day.tolist()))
        verdict = keys == sorted(set(keys))
        verdicts.add(verdict)
        assert module._strictly_increasing(edge, unit, stamp) == verdict

        days, seen, stops = np.zeros(n, np.int64), [], [0]
        for at, first, stop in module._edge_blocks(edge, n):
            index = np.arange(edge.size)[at]
            assert first >= stops[-1] and stop > first
            stops.append(stop)
            e = edge[at] - 1 - first
            assert e.min() >= 0 and e.max() < stop - first
            assert index.size <= size or np.unique(e).size == 1
            seen += index.tolist()
            order, start, of = module._distinct(e, day[at])
            assert sorted(order.tolist()) == list(range(e.size)) and start.size == of.size
            days[first:stop] = np.bincount(of, minlength=stop - first)
        assert seen == sorted(range(edge.size), key=lambda r: edge[r])     # stable: table order
        assert days.tolist() == [len({d for e, _u, d in keys if e == x}) for x in range(1, n + 1)]
    assert verdicts == {True, False}

    numbers = np.array([4, 2, 9, 2], np.int64)                    # 2 is repeated: the last row
    assert module._node_rows(numbers, np.array([2, 9, 0, 5, 10, 4])).tolist() == [
        3, 2, -1, -1, -1, 0]
    assert module._node_rows(numbers[:0], np.array([1])).tolist() == [-1]


@pytest.mark.parametrize("column,edit,match", [
    ("witness_day_a", lambda v: v[::-1].copy(), "not unique and sorted"),
    ("witness_valid_a", lambda v: np.r_[v[:-1], ~v[-1:]], "invariant 10: contact days with joint"),
    ("edge_contact_days", lambda v: v + 1, "invariant 9: contact days differ"),
    ("witness_unit", lambda v: v + 1, r"witness rows \[0, 1, 2, 3, 4\] lie in a unit"),
])
def test_the_verdict_does_not_depend_on_the_block_of_the_check(column, edit, match, monkeypatch):
    """The whole message, with the first rows it names, for an error in any block."""
    import xhw._coupling as module

    graph = build(CASES["f8-membership"])
    assert graph.dataset.sizes["witness"] > 5
    broken = CouplingGraph.from_dataset(edited(graph, **{column: edit}))
    with pytest.raises(InvariantError, match=match) as whole:
        broken.check_invariants()
    for size in (1, 2, 5):
        monkeypatch.setattr(module, "_CHECK_BLOCK", size)
        graph.check_invariants()
        with pytest.raises(InvariantError) as found:
            broken.check_invariants()
        assert str(found.value) == str(whole.value)


@pytest.mark.parametrize("number", [0, 100])
def test_a_tracked_witness_of_a_missing_edge_is_only_that_error(number):
    """It was an IndexError of the measures check (100) or brought derived errors (0)."""
    graph = tracked_build(TRACKED_REAL["f9r-split"])
    ds = edited(graph, witness_edge=lambda v: np.r_[v[:-1], v[-1:] * 0 + number])
    with pytest.raises(InvariantError) as found:
        CouplingGraph.from_dataset(ds).check_invariants()
    assert str(found.value) == "invariant 9: a witness refers to a missing edge"


@pytest.mark.parametrize("size", [1, 4, 1 << 16])
def test_the_measures_of_each_edge_are_added_in_table_order(size, monkeypatch):
    """Two edges with interleaved rows, a NaN and values that cancel: the sum depends on the
    order, and the expected ones are written by hand."""
    import xhw._coupling as module

    monkeypatch.setattr(module, "_CHECK_BLOCK", size)
    measure = np.array([1e16, 1.0, 1.0, 1e16, -1e16, -1e16, np.nan, 3.0])
    on = np.ones(8, bool)
    v = {"edge_number": np.array([1, 2]), "edge_n_units": np.array([2, 1]),
         "edge_association_type": np.full(2, module.CONCURRENT),
         "witness_edge": np.array([1, 2, 1, 2, 1, 2, 1, 2]),
         "witness_unit": np.array([0, 5, 1, 5, 0, 5, 1, 5]),
         "witness_valid_a": on, "witness_valid_m": on, "witness_unit_measure": on * 1.0,
         "witness_measure_a": measure, "witness_measure_m": on * 1.0,
         "edge_area_time_numerator_m": np.array([4.0, 4.0])}
    graph = SimpleNamespace(coupling=SimpleNamespace(spatial_rule="same_support"))

    def problems(numerator):
        found = []
        module._check_tracked_witnesses(
            graph, v | {"edge_area_time_numerator_a": np.array(numerator)},
            lambda ok, number, text: None if np.all(ok) else found.append(text))
        return found

    # (1e16 + 1) - 1e16 = 0 and (1 + 1e16) - 1e16 + 3 = 3; the exact sums are 1 and 4
    negative = "witness_measure_a is negative"                  # the price of cancelling
    assert problems([0.0, 3.0]) == [negative]
    for other in ([1.0, 3.0], [0.0, 4.0]):
        assert problems(other) == [negative, "edge_area_time_numerator_a != the measures of its "
                                   "contact witnesses valid on both sides"]


# --- the budget against the measured allocation ---------------------------------------------------

def _every(n, step, length, first=1):
    return tuple((first + step * k, first + step * k + length - 1) for k in range(n))


def _measured(build_):
    """(peak allocated by `build_`, its execution summary); the inputs already exist."""
    import gc
    import tracemalloc

    gc.collect()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        graph = build_()
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()
    return peak, summary(graph)


@pytest.mark.parametrize("air,sea,cells,last,invalid,linked", [
    pytest.param(((1, 3),), (), 1500, 5, (), False, id="nodes-without-edges"),
    pytest.param(((1, 3),), ((1, 5),), 1500, 8, (), True, id="short-contacts-and-links"),
    pytest.param(_every(40, 8, 5), _every(40, 8, 5), 40, 325, (), True, id="several-per-cell"),
    pytest.param(((1, 498),), ((1, 498),), 150, 500, (), False, id="many-witnesses"),
    # 12 000 witnesses, but 4 million days of the marine parents (the estimate was a fifth of it)
    pytest.param(_every(200, 5, 3), ((1, 1003),), 20, 1005, (), False, id="long-marine-event"),
    pytest.param(((1, 3),), ((6, 10),), 1500, 12, (4,), False, id="pending"),
    pytest.param(((3, 5),), ((3, 8),), 1, 16000, (), False, id="one-cell-and-a-long-axis"),
])
def test_the_estimate_covers_the_measured_allocation(air, sea, cells, last, invalid, linked):
    """Conservative in the cases that stress each part, and not by an order of magnitude."""
    def side(name, runs, domain, bad=()):
        specs = tuple(CellSpec(f"c{k}", runs, lat=0.0, lon=0.001 * k, invalid=bad)
                      for k in range(cells))
        made = make_side(name, specs, last=last, run_id=f"mem-{name}", domain=domain).fixture
        return made.mask, made.catalog

    sides = side("a", air, "air_over_ocean", invalid), side("m", sea, "ocean")
    spec = xhw.CouplingSpec(strategy="event_first", phenomena=("ahw", "mhw"),
                            spatial_rule="same_support", spatial_params=(),
                            lag_window_days=(-10, 10), membership_basis="event_membership",
                            min_phase_days=1, matching="many_to_many", max_separation_days=3)
    phases = xhw.build_compound_phases(*sides, dataclasses.replace(
        spec, strategy="mask_first", max_separation_days=None)) if linked else None
    peak, s = _measured(lambda: build_coupling_graph(*sides, spec, phases=phases))
    assert (s["counts"]["P"] > 0) == linked
    assert (s["outcomes"].get("precedence_pending", 0) > 0) == bool(invalid)
    assert peak <= s["estimated_bytes"] <= 6 * peak, (peak, s["estimated_bytes_by_part"])


@pytest.mark.parametrize("n_air,n_sea,layers,last,event", [
    pytest.param((32, 32), (32, 32), None, 511, (3, 5), id="grid-one-piece-per-unit"),
    pytest.param((31, 31), (32, 32), None, 300, (3, 5), id="grid-several-pieces"),
    # 100 000 (unit, air cell, voxel) tuples and one edge
    pytest.param((25, 40), (1, 1), 100, 4, (1, 3), id="column-with-many-pieces"),
    pytest.param((12, 12), (12, 12), 12, 200, (3, 5), id="column-on-a-table"),
])
def test_the_estimate_covers_the_states_and_the_geometry(n_air, n_sea, layers, last, event):
    """One event per side, so that only the dense arrays and the table
    count."""
    def edges(n):
        return np.linspace(0.0, 8.0, n + 1)

    def side(name, shape, **kw):
        index = (0,) * (3 if "z_edges" in kw else 2)
        fixture, _ = real_side(name, (GCell(index, (event,), ("E",)),), lat_edges=edges(shape[0]),
                               lon_edges=edges(shape[1]), last=last, run_id=f"dense-{name}", **kw)
        return fixture.mask, fixture.catalog

    sea = {} if layers is None else {"z_edges": np.arange(layers + 1.0), "area_m2": 100.0}
    sides = side("a", n_air), side("m", n_sea, **sea)
    table = xhw.build_overlap_table(sides[0][0], sides[1][0])
    params = [("grid", table.checksum), ("remap", "fractional_coverage"),
              ("binarization_threshold", 0.5)]
    if layers is not None:
        params += [("depth_min_m", 0.0), ("depth_max_m", float(layers)),
                   ("column_threshold", 0.5), ("min_vertical_coverage", 0.5)]
    spec = xhw.CouplingSpec(
        strategy="event_first", phenomena=("ahw", "mhw"),
        spatial_rule="coupling_grid" if layers is None else "column_projection",
        spatial_params=tuple(params), lag_window_days=(-10, 10),
        membership_basis="event_membership", min_phase_days=1, matching="many_to_many",
        max_separation_days=1)
    peak, s = _measured(lambda: build_coupling_graph(
        *sides, spec, overlap=table, tolerance=0.0, max_working_bytes=1 << 40))
    assert peak <= s["estimated_bytes"] <= 6 * peak, (peak, s["estimated_bytes_by_part"])


def test_the_estimate_of_a_narrow_window_counts_the_whole_catalogs():
    """W has no event, the catalogs hold 2000 each; and the published estimate is
    a budget that the same build accepts."""
    cells = (CellSpec("c", _every(1000, 4, 1)), CellSpec("d", _every(1000, 4, 1), lon=-77.0))
    sides = tuple((f.mask, f.catalog) for f in (
        make_side(name, cells, last=4001, run_id=f"narrow-{name}", domain=domain,
                  min_days=1).fixture for name, domain in (("a", "air_over_ocean"),
                                                           ("m", "ocean"))))
    spec = xhw.CouplingSpec(strategy="event_first", phenomena=("ahw", "mhw"),
                            spatial_rule="same_support", spatial_params=(),
                            lag_window_days=(-10, 10), membership_basis="event_membership",
                            min_phase_days=1, matching="many_to_many", max_separation_days=0)
    day = (ORIGIN + np.timedelta64(3, "D")).astype("datetime64[ns]")

    def run(**kw):
        return build_coupling_graph(*sides, spec, window=(day, day), **kw)

    peak, s = _measured(run)
    assert s["counts"]["N"] == 0 and s["counts"]["N_max"] == 4000
    assert peak <= s["estimated_bytes"]
    run(max_working_bytes=s["estimated_bytes"])


@pytest.mark.parametrize("pieces", [1, 4])
def test_the_remap_estimate_covers_one_block(pieces):
    """``remap_states`` alone, while the previous band (state, validity
    and fraction, 6 B per unit-day) is alive; with one piece per unit the temporaries per unit
    weigh the most."""
    import gc
    import tracemalloc

    import xhw._coupling as module

    T, U = 512, 1024
    P = U * pieces
    state, valid = np.zeros((T, P), np.int8), np.ones((T, P), bool)
    gc.collect()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        module.remap_states(state, valid, np.arange(P), np.arange(0, P, pieces), np.ones(P),
                            np.full(U, float(pieces)), 0.5, (0, 1, 2, 3))
        peak = tracemalloc.get_traced_memory()[1] - before + 6 * T * U
    finally:
        tracemalloc.stop()
    assert peak <= module._REMAP_UNIT_DAY_BYTES * T * U + module._REMAP_BLOCK_BYTES * T * P
