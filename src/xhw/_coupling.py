# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""CouplingGraph, TrackedSide and `build_coupling_graph`: event-first association.

A node is one atmospheric or marine event: either a catalog row for a single cell or a tracked
spacetime event (`TrackedSide`). An edge is one pair of events with a
concurrence witnessed on a common (day, unit) or a precedence witnessed on the two end days in
the same unit. The units are the cells of ``same_support``, the pairs of a ``coastal_pairs``
table, the target cells of ``coupling_grid`` or the columns of ``column_projection``. Four
tables in one Dataset: ``node``, ``edge``, ``witness`` and ``edge_phase`` (links with the phases
of an optional ``CompoundPhase``).

Descriptive only: an association or a precedence is not a dependence or a cause, and the number
of edges has no reference without a null model. Missing data is never read as absence: an event
whose horizon cannot be looked at entirely keeps ``undetermined`` or ``pending``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from itertools import chain
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import xarray as xr

from ._catalog import EventCatalog, index_var
from ._compound import (
    ABSENT,
    CANDIDATE,
    CELL_DIM,
    PRESENT,
    UNKNOWN,
    CompoundPhase,
    _check_coastal_domains,
    _check_column_support,
    _check_grid_domains,
    _check_pair,
    _check_pair_times,
    _check_same_support,
    _side,
    _unit_pieces,
    _warn_differences,
    _window_positions,
)
from ._compound_column import column_geometry, project
from ._compound_grid import CHECKSUM_ATTR as GRID_CHECKSUM_ATTR
from ._compound_grid import SCHEMA_VERSION_ATTR as GRID_VERSION_ATTR
from ._compound_grid import OverlapTable, _geometry, _rect_area, remap_states, unit_sums
from ._compound_pairs import CHECKSUM_ATTR as PAIRS_CHECKSUM_ATTR
from ._compound_pairs import PAIR_DIM, PairsTable
from ._errors import InvariantError, SchemaError, held_warnings, warn_once
from ._lineage import LineageGraph, field_arrays
from ._mask import (
    XMask,
    check_entity,
    check_stored_id,
    load_attr_json,
    read_only,
    runs,
    strip_xhw_attrs,
)
from ._objects import ObjectField
from ._schema import (
    CONVENTIONS,
    SCHEMA_VERSIONS,
    canonical_json,
    check_choice,
    check_serializable_attrs,
    integer_days,
    is_int,
    is_number,
    parse_version,
    require,
)
from ._specs import (
    BaselineSpec,
    CouplingSpec,
    DefinitionSpec,
    GridSpec,
    ProcessingStep,
    Provenance,
)

NODE_DIM, EDGE_DIM, WITNESS_DIM, LINK_DIM = "node", "edge", "witness", "edge_phase"
ONE_DAY = np.timedelta64(1, "D")

SEARCH_MEANINGS = "accepted undetermined pending known_unmatched"
S_ACCEPTED, S_UNDETERMINED, S_PENDING, S_KNOWN_UNMATCHED = 0, 1, 2, 3
REASON_MEANINGS = ("no_support unknown_day window_limit source_limit censored_endpoint "
                   "unqualified_candidate qualification_context complete_no_match "
                   "monitoring_cutoff")
(R_NO_SUPPORT, R_UNKNOWN_DAY, R_WINDOW_LIMIT, R_SOURCE_LIMIT, R_CENSORED, R_CANDIDATE,
 R_CONTEXT, R_COMPLETE, R_CUTOFF) = (1 << k for k in range(9))
TYPE_MEANINGS = "concurrent a_precedes_m m_precedes_a"
CONCURRENT, A_PRECEDES_M, M_PRECEDES_A = 0, 1, 2
SUBTYPE_MEANINGS = "not_applicable partial_overlap a_in_m m_in_a equal_interval undetermined"
SUB_NONE, SUB_PARTIAL, SUB_A_IN_M, SUB_M_IN_A, SUB_EQUAL, SUB_UNDETERMINED = range(6)
LAG_MEANINGS = "outside_window inside_window undetermined"
EDGE_STATUS_MEANINGS = "accepted pending"
PENDING_MEANINGS = "first_end_censored second_start_censored"
P_FIRST_END, P_SECOND_START = 1, 2
WINDOW_END_BIT = 2                  # censor_reason bit of the catalog (window_end)
_CHECK_BLOCK = 1 << 16               # rows of a block of check_invariants
_UNBOUNDED = 1 << 40                # slack of a censored end at the edge of the source


#: int64 day counts (``units: days``) of the schema, which older xarray decodes as timedeltas
_DAY_COUNTS = ("node_bridged_days", "node_open_days_left", "node_open_days_right")
_FIELD_ATTRS = (
    "Conventions", "xhw_schema", "xhw_schema_version", "xhw_coupling", "xhw_grid_a", "xhw_grid_m",
    "xhw_definition_a", "xhw_definition_m", "xhw_baseline_a", "xhw_baseline_m", "xhw_provenance",
    "coupling_id", "definition_id_a", "definition_id_m", "baseline_id_a", "baseline_id_m",
    "source_mask_run_id_a", "source_mask_run_id_m", "source_catalog_run_id_a",
    "source_catalog_run_id_m", "analysis_mode", "window_start", "window_end", "graph_run_id",
    "grid_id_a", "grid_id_m")
_OTHER_ATTRS = ("membership_basis", "min_phase_days", "max_separation_days", "time_matching",
                "day_shift_days", "day_definition_a", "day_definition_m",
                "on_day_definition_mismatch", "geometry_evidence", "phase_link_status",
                "location_shape_a", "location_shape_m", "execution_summary",
                "source_window_start_a", "source_window_end_a", "source_window_start_m",
                "source_window_end_m", "granularity_a", "granularity_m", "phenomenon_a",
                "phenomenon_m")
_PHASE_ATTRS = ("source_phase_run_id", "source_phase_schema_version", "source_phase_coupling_id")
#: scientific attributes compared by `check_against` (execution options are not)
_SCIENCE_ATTRS = ("membership_basis", "min_phase_days", "max_separation_days", "time_matching",
                  "day_shift_days", "day_definition_a", "day_definition_m",
                  "on_day_definition_mismatch", "geometry_evidence", "phase_link_status",
                  "location_shape_a", "location_shape_m", "source_window_start_a",
                  "source_window_end_a", "source_window_start_m", "source_window_end_m",
                  "analysis_cutoff", "pairs_checksum", "pairs_schema_version",
                  "granularity_a", "granularity_m", "phenomenon_a", "phenomenon_m",
                  "phase_day_policy_evidence", *_PHASE_ATTRS, *(
                      "grid_checksum", "grid_schema_version", "grid_binarization_threshold",
                      "grid_tolerance", "grid_n_units", "column_threshold",
                      "column_min_vertical_coverage", "column_depth_range_m",
                      "column_tolerance", "column_layer_top_m", "column_layer_bottom_m",
                      "column_n_units"))


def _coded(meanings: str, n: int, dtype) -> dict:
    return {"flag_values": np.arange(n, dtype=dtype), "flag_meanings": meanings}


#: column name -> dtype code ("U": string, "M8": datetime64) of every fixed column
_NODE_COLS = {
    "node_number": "i8", "node_side": "i1", "node_event_id": "i8", "node_catalog_run_id": "U",
    "node_start": "M8", "node_end": "M8", "node_left_censored": "b1",
    "node_right_censored": "b1", "node_qualified": "b1", "node_censor_reason": "u1",
    "node_clipped_before_days": "i8", "node_clipped_after_days": "i8",
    "node_search_status": "i1", "node_search_reason": "u2", "node_n_units": "i8",
    "node_search_required_days": "i8", "node_search_evaluable_days": "i8",
    "node_search_unknown_days": "i8", "node_search_pending_days": "i8",
    "node_search_uncovered_days": "i8"}
_EDGE_COUNTS = (
    "edge_interval_intersection_days", "edge_interval_union_days", "edge_active_days_a",
    "edge_active_days_m", "edge_active_intersection_days", "edge_active_union_days",
    "edge_contact_days", "edge_active_days_a_joint_valid", "edge_active_days_m_joint_valid",
    "edge_active_intersection_days_joint_valid", "edge_active_union_days_joint_valid",
    "edge_contact_days_joint_valid", "edge_gap_missing_days_a", "edge_gap_missing_days_m",
    "edge_contact_gap_missing_days")
_EDGE_AREAS = tuple(f"edge_area_time_{k}_{x}" for k in ("numerator", "denominator", "native")
                    for x in ("a", "m"))
_EDGE_COLS = {
    "edge_number": "i8", "edge_node_a": "i8", "edge_node_m": "i8",
    "edge_association_type": "i1", "edge_temporal_subtype": "i1", "edge_lag_start_days": "i8",
    "edge_lag_uncertain": "b1", "edge_lag_in_window": "i1", "edge_separation_days": "i8",
    "edge_status": "i1", "edge_pending_reason": "u1", "edge_extent_provisional": "b1",
    "edge_n_witnesses": "i8", "edge_n_phases": "i8", "edge_piece_area_a": "f8",
    "edge_cell_area_a": "f8", "edge_unit_area": "f8", "edge_weight_m": "f8",
    "edge_volume_native_m": "f8", "edge_volume_time_numerator_m": "f8",
    "edge_volume_time_denominator_m": "f8", "edge_volume_time_native_m": "f8",
    **{name: "i8" for name in _EDGE_COUNTS}, **{name: "f8" for name in _EDGE_AREAS}}
_WITNESS_COLS = {
    "witness_edge": "i8", "witness_unit": "i8", "witness_day_a": "M8", "witness_day_m": "M8",
    "witness_valid_a": "b1", "witness_valid_m": "b1", "witness_joined_gap_a": "b1",
    "witness_joined_gap_m": "b1", "witness_filled_a": "b1", "witness_filled_m": "b1",
    "witness_fraction_a": "f4", "witness_fraction_m": "f4"}
#: totals of the graph, deduplicated: air by (piece, day); sea numerator by (piece, day) in
#: the grid, (cell, day) otherwise; sea denominator by (unit, day)
_UNIONS = ("union_area_time_numerator_a", "union_area_time_numerator_m",
           "union_area_time_denominator_m")
_GRID_ATTRS = ("grid_checksum", "grid_schema_version", "grid_binarization_threshold",
               "grid_tolerance", "grid_n_units")
#: volume-time of the marine voxels of a column (m3 day), never added to an area-time
_EDGE_VOLUMES = ("edge_volume_time_numerator_m", "edge_volume_time_denominator_m",
                 "edge_volume_time_native_m")
_VOLUME_UNIONS = ("union_volume_time_numerator_m", "union_volume_time_denominator_m")
_COLUMN_ATTRS = ("column_threshold", "column_min_vertical_coverage", "column_depth_range_m",
                 "column_tolerance", "column_layer_top_m", "column_layer_bottom_m",
                 "column_n_units")
#: float32 representation tolerance of a stored fraction against its threshold
F32_TOL = 1e-6
_LINK_COLS = {
    "edge_phase_edge": "i8", "edge_phase_number": "i4", "edge_phase_contribution_days": "i8",
    "edge_phase_status": "i1", "edge_phase_relation_status": "i1",
    "edge_phase_relation_lag_in_window": "b1", "edge_phase_relation_lag_uncertain": "b1"}
_TABLES = ((NODE_DIM, _NODE_COLS), (EDGE_DIM, _EDGE_COLS), (WITNESS_DIM, _WITNESS_COLS),
           (LINK_DIM, _LINK_COLS))
_CODES = {"node_side": (2, "atmospheric marine"), "node_search_status": (4, SEARCH_MEANINGS),
          "edge_association_type": (3, TYPE_MEANINGS),
          "edge_temporal_subtype": (6, SUBTYPE_MEANINGS), "edge_lag_in_window": (3, LAG_MEANINGS),
          "edge_status": (2, EDGE_STATUS_MEANINGS),
          "edge_phase_status": (3, "confirmed provisional pending"),
          "edge_phase_relation_status": (3, "not_eligible eligible pending_uncertain_lag")}
_MASKS = {"node_search_reason": (np.array([1 << k for k in range(9)]), REASON_MEANINGS),
          "edge_pending_reason": (np.array([1, 2]), PENDING_MEANINGS)}
#: (name, numerator, denominator) of the ratios of the edge view
_RATIOS = (
    ("ratio_interval_iou", "edge_interval_intersection_days", "edge_interval_union_days"),
    ("ratio_active_iou", "edge_active_intersection_days", "edge_active_union_days"),
    ("ratio_contact_a", "edge_contact_days", "edge_active_days_a"),
    ("ratio_contact_m", "edge_contact_days", "edge_active_days_m"),
    ("ratio_contact_a_joint_valid", "edge_contact_days_joint_valid",
     "edge_active_days_a_joint_valid"),
    ("ratio_contact_m_joint_valid", "edge_contact_days_joint_valid",
     "edge_active_days_m_joint_valid"),
    ("ratio_area_n_q_a", "edge_area_time_numerator_a", "edge_area_time_denominator_a"),
    ("ratio_area_n_q_m", "edge_area_time_numerator_m", "edge_area_time_denominator_m"),
    ("ratio_area_q_native_a", "edge_area_time_denominator_a", "edge_area_time_native_a"),
    ("ratio_area_q_native_m", "edge_area_time_denominator_m", "edge_area_time_native_m"))


# --- inputs ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Data:
    """Arrays of one side over (time, cell) in the cell order of ``dims`` and its catalog rows
    (all of them, candidates included) with day positions on the common axis."""

    times: np.ndarray
    present: np.ndarray       # qualified presence under the basis (T, C)
    exc: np.ndarray
    mem: np.ndarray
    valid: np.ndarray
    gap: np.ndarray
    filled: np.ndarray        # fill flag of the mask, False without a fill layer
    domain: np.ndarray        # (C,)
    area: np.ndarray | None   # (C,) m2, None without an area cell measure
    dims: tuple
    shape: tuple
    run_id: str
    monitoring: bool
    ev: SimpleNamespace       # id, s, e, left, right, reason, qual, cell, s_lo, e_hi
    #: the rows of the local catalog when `ev` holds tracked nodes: the candidates
    #: and qualification context of a cell are read there
    local: SimpleNamespace | None = None


def _layers(mask: XMask, dims: tuple) -> tuple:
    g, ds = mask.grid, mask.dataset
    T = ds.sizes[g.time_dim]

    def layer(name):
        return np.asarray(ds[name].transpose(g.time_dim, *dims).values, bool).reshape(T, -1)

    domain = np.asarray(ds[g.domain_mask].transpose(*dims).values, bool).reshape(-1)
    area = None
    if g.cell_measure.kind == "area":
        # a horizontal measure of a volume is repeated on every layer (its voxel footprint)
        measure = ds[g.cell_measure.var].broadcast_like(ds[g.domain_mask])
        area = np.asarray(measure.transpose(*dims).values, float).reshape(-1)
    return (layer("exceedance"), layer("event_membership"), layer("valid"),
            layer("joined_gap"), domain, area,
            layer("filled") if "filled" in ds.data_vars else np.zeros((T, domain.size), bool))


def _open_days(valid: np.ndarray, day: int, step: int) -> int:
    """Unobservable days next to `day` in direction `step`; unbounded at the source edge."""
    n, d = 0, day + step
    while 0 <= d < valid.size and not valid[d]:
        n, d = n + 1, d + step
    return _UNBOUNDED if not 0 <= d < valid.size else n


def _load(name: str, mask: XMask, cat: EventCatalog, dims: tuple, basis: str) -> _Data:
    g, ds = mask.grid, mask.dataset
    times = np.asarray(ds[g.time_dim].values).astype("datetime64[ns]")
    dates = times.astype("datetime64[D]")
    require(bool(np.all(np.diff(dates) == ONE_DAY)),
            f"the {name} mask needs consecutive daily labels (expected consecutive daily labels)")
    exc, mem, valid, gap, domain, area, filled = _layers(mask, dims)
    present = mem & exc if basis == "exceedance" else mem.copy()
    shape = tuple(int(ds.sizes[d]) for d in dims)
    c = cat.dataset
    n = c.sizes["event"]

    def pos(col):
        stamps = np.asarray(c[col].values).astype("datetime64[ns]")
        p = np.searchsorted(times, stamps)
        ok = (p < times.size) & (times[np.minimum(p, times.size - 1)] == stamps)
        require(bool(np.all(ok)), f"the {name} catalog event dates are not on the mask time axis")
        return p.astype(np.int64)

    s, e = pos("start"), pos("end")
    if dims:
        idx = [np.asarray(c[index_var(d)].values, np.int64) for d in dims]
        inside = np.ones(n, bool)
        for k, d in enumerate(dims):
            inside &= (idx[k] >= 0) & (idx[k] < shape[k])
        require(bool(np.all(inside)), f"the {name} catalog location is outside its mask grid")
        cell = (np.ravel_multi_index(tuple(idx), shape) if n else np.zeros(0)).astype(np.int64)
    else:
        cell = np.zeros(n, np.int64)
    left = np.asarray(c["left_censored"].values, bool)
    right = np.asarray(c["right_censored"].values, bool)
    qual = np.asarray(c["qualified"].values, bool)
    s_lo = np.array([s[k] - _open_days(valid[:, cell[k]], int(s[k]), -1) if left[k] else s[k]
                     for k in range(n)], np.int64)
    e_hi = np.array([e[k] + _open_days(valid[:, cell[k]], int(e[k]), 1) if right[k] else e[k]
                     for k in range(n)], np.int64)
    ev = SimpleNamespace(id=np.asarray(c["event_id"].values, np.int64), s=s, e=e, left=left,
                         right=right, reason=np.asarray(c["censor_reason"].values, np.int64),
                         qual=qual, cell=cell, s_lo=s_lo, e_hi=e_hi)
    return _Data(times, present, exc, mem, valid, gap, filled, domain, area, dims, shape,
                 cat.provenance.run_id, cat.analysis_mode == "monitoring", ev)


def _check_inputs(coupling, pairs, overlap, tolerance, phases, provenance, time_matching,
                  on_mismatch, max_working_bytes, tile_cells=None) -> tuple[int, str, str]:
    """Arguments and recipe only: the content of a pairs or overlap table is checked after the
    initial memory estimate."""
    require(isinstance(coupling, CouplingSpec), "coupling must be a CouplingSpec")
    require(coupling.strategy == "event_first",
            "build_coupling_graph needs strategy='event_first'")
    S = coupling.max_separation_days
    require(is_int(S) and S >= 0,
            "event_first requires max_separation_days to be an integer >= 0")
    rule = coupling.spatial_rule
    check_choice("spatial_rule", rule, ("same_support", "coastal_pairs", "coupling_grid",
                                        "column_projection"))
    require(rule == "coupling_grid" or tile_cells is None,
            "`tile_cells` belongs to the coupling_grid rule (the column has no bands)")
    require(tile_cells is None or (is_int(tile_cells) and tile_cells >= 1),
            "tile_cells must be None or an integer >= 1")
    check_choice("on_day_definition_mismatch", on_mismatch, ("warn", "error"))
    require(is_int(max_working_bytes) and max_working_bytes > 0,
            "max_working_bytes must be a positive integer")
    require(provenance is None or isinstance(provenance, Provenance),
            "provenance must be a Provenance")
    require(phases is None or isinstance(phases, CompoundPhase),
            "phases must be a CompoundPhase")
    params = dict(coupling.spatial_params)
    column_grid = rule == "column_projection" and "grid" in params
    require(rule in ("coupling_grid", "column_projection") or tolerance is None,
            "`overlap` and `tolerance` belong to the coupling_grid and column_projection rules")
    require(rule == "coupling_grid" or column_grid or overlap is None,
            "`overlap` belongs to the coupling_grid rule and to a column projection over a "
            "different grid")
    require(rule == "coastal_pairs" or pairs is None, "pairs is only valid for coastal_pairs")
    if rule == "same_support":
        require(time_matching in (None, "exact"), "same_support requires time_matching='exact'")
        return int(S), "exact", rule
    if rule == "column_projection":
        require("column_threshold" in params and "min_vertical_coverage" in params,
                "column_projection needs column_threshold (phi) and min_vertical_coverage "
                "declared in the CouplingSpec: they have no default")
        phi = float(params["column_threshold"])
        require(is_number(tolerance) and not isinstance(tolerance, bool)
                and 0.0 <= float(tolerance) < phi,
                "column_projection needs `tolerance`, the declared epsilon of the comparison "
                f"f >= phi - epsilon, with 0 <= tolerance < phi = {phi} (no default)")
        if not column_grid:
            require(time_matching in (None, "exact"),
                    "time_matching='date' needs a different horizontal grid")
            return int(S), "exact", rule
        theta = float(params["binarization_threshold"])
        require(float(tolerance) < theta, "column_projection over a different grid needs "
                f"0 <= tolerance < binarization_threshold = {theta}")
        require(isinstance(overlap, OverlapTable),
                "column_projection over a different grid needs `overlap`, an OverlapTable")
        require(params["grid"] == overlap.checksum,
                f"the grid checksum of the CouplingSpec ({params['grid']!r}) does not match "
                f"the overlap table ({overlap.checksum!r})")
    time_matching = "date" if time_matching is None else time_matching
    check_choice("time_matching", time_matching, ("date", "exact"))
    if rule in ("coupling_grid", "column_projection"):
        if rule == "column_projection":
            return int(S), time_matching, rule
        require(isinstance(overlap, OverlapTable),
                "coupling_grid needs `overlap`, an OverlapTable (build_overlap_table)")
        theta = float(params["binarization_threshold"])
        require(is_number(tolerance) and not isinstance(tolerance, bool)
                and 0.0 <= float(tolerance) < theta,
                "coupling_grid needs `tolerance`, the declared epsilon of the comparison "
                f"f >= theta - epsilon, with 0 <= tolerance < theta = {theta} (no default)")
        require(params["grid"] == overlap.checksum,
                f"the grid checksum of the CouplingSpec ({params['grid']!r}) does not match the "
                f"overlap table ({overlap.checksum!r})")
        return int(S), time_matching, rule
    require(isinstance(pairs, PairsTable), "coastal_pairs needs pairs, a PairsTable")
    require(params["pairs_table"] == pairs.checksum, "pairs_table checksum differs from the table")
    require(float(params["max_distance_km"]) == pairs.max_distance_km,
            "max_distance_km of the CouplingSpec differs from that of the pairs table")
    return int(S), time_matching, rule


def _budget(need: int, part: str, limit: int, counts: dict) -> None:
    if need > limit:
        raise MemoryError(f"CouplingGraph needs {need} bytes for {part}; budget is {limit} "
                          f"(counts {counts})")


# --- one pair of events ------------------------------------------------------------------------


def _signs(lo: int, hi: int) -> set:
    return {s for s in (-1, 0, 1) if (s < 0 and lo < 0) or (s == 0 and lo <= 0 <= hi)
            or (s > 0 and hi > 0)}


def _class(ds: int, de: int) -> int:
    if ds == 0 and de == 0:
        return SUB_EQUAL
    if ds >= 0 and de <= 0:
        return SUB_A_IN_M
    if ds <= 0 and de >= 0:
        return SUB_M_IN_A
    return SUB_PARTIAL


def _subtype(a, ia, m, im) -> int:
    """Temporal subtype that holds over every feasible order of the starts and of the ends (a
    censored start may be earlier and a censored end later)."""
    starts = _signs(int(a.s_lo[ia] - m.s[im]), int(a.s[ia] - m.s_lo[im]))
    ends = _signs(int(a.e[ia] - m.e_hi[im]), int(a.e_hi[ia] - m.e[im]))
    found = {_class(x, y) for x in starts for y in ends}
    return found.pop() if len(found) == 1 else SUB_UNDETERMINED


def _evaluate(ctx, ia: int, im: int, unit: int, ca: int, cm: int, count_only: bool = False,
              outcomes: dict | None = None):
    """The edge of one pair of events in one unit, or None.

    With `count_only` it returns ``(witness rows, phase links, days of the marine event in W)``
    without building witnesses or measures (first pass of the memory estimate) and tallies the
    outcome of the pair in `outcomes`. Every array is taken on the span of the two events clipped
    to W, never on the whole time axis."""
    A, M, w0, w1, S = ctx.A, ctx.M, ctx.w0, ctx.w1, ctx.S
    a, m = A.ev, M.ev

    def outcome(name):
        if outcomes is not None:
            outcomes[name] = outcomes.get(name, 0) + 1

    if not (a.qual[ia] and m.qual[im]):
        outcome("candidate_parent")
        return None                      # a candidate holds no qualified evidence
    sa, ea, sm, em = int(a.s[ia]), int(a.e[ia]), int(m.s[im]), int(m.e[im])
    pa, pm = A.present[:, ca], M.present[:, cm]           # views, no copy
    g, col = ctx.grid, ctx.column
    if g is not None:            # remapped air state (theta - epsilon)
        air_on = g.state[:, unit] == PRESENT
        pa = pa & air_on                         # a contribution counts only if the unit is on
    if col is not None:          # projected column state (phi - epsilon)
        pm = pm & (col.state[:, unit] == PRESENT)
    lo, hi = max(sa, sm, w0), min(ea, em, w1)
    both = pa[lo:hi + 1] & pm[lo:hi + 1] if lo <= hi else np.zeros(0, bool)
    n_contact = int(np.count_nonzero(both))
    pending = 0
    if not n_contact:
        if ea < sm:
            kind, f_end, f_right, f_hi, s_start, s_left, s_lo = (
                A_PRECEDES_M, ea, a.right[ia], a.e_hi[ia], sm, m.left[im], m.s_lo[im])
            ends_present = bool(pa[ea] and pm[sm])
        elif em < sa:
            kind, f_end, f_right, f_hi, s_start, s_left, s_lo = (
                M_PRECEDES_A, em, m.right[im], m.e_hi[im], sa, a.left[ia], a.s_lo[ia])
            ends_present = bool(pm[em] and pa[sa])
        else:
            outcome("overlap_without_contact")
            return None                  # overlapping intervals without a common day
        sep = s_start - f_end - 1
        if sep > S and (not (f_right or s_left) or int(s_lo) - int(f_hi) - 1 > S):
            outcome("beyond_separation")
            return None                  # only the unobservable days may move an end
        if not (w0 <= f_end <= w1 and w0 <= s_start <= w1 and ends_present):
            outcome("endpoint_outside_window_or_absent")
            return None
        subtype = SUB_NONE
        pending = (P_FIRST_END if f_right else 0) | (P_SECOND_START if s_left else 0)
    if count_only:
        links = 0
        if n_contact and ctx.field is not None:
            ph = ctx.field[lo - w0 + np.flatnonzero(both), unit]
            links = int(np.unique(ph[ph > 0]).size)
        outcome("concurrent" if n_contact else
                "precedence_pending" if pending else "precedence_accepted")
        return n_contact or 1, links, min(em, w1) - max(sm, w0) + 1
    if not n_contact:
        contact = []
        wit = [(ea, sm)] if kind == A_PRECEDES_M else [(sa, em)]
    else:
        contact = (lo + np.flatnonzero(both)).tolist()
        kind, subtype, sep = CONCURRENT, _subtype(a, ia, m, im), -1
        wit = [(d, d) for d in contact]
    g0, g1 = max(min(sa, sm), w0), min(max(ea, em), w1)
    seg = slice(g0, max(g0, g1 + 1))
    days = np.arange(seg.start, seg.stop)
    ta = A.present[seg, ca] & (days >= sa) & (days <= ea)
    tm = M.present[seg, cm] & (days >= sm) & (days <= em)
    va, vm = A.valid[seg, ca], M.valid[seg, cm]
    jv = ((g.valid[seg, unit] if g is not None else va)
          & (col.valid[seg, unit] if col is not None else vm))
    d_mask = np.zeros(days.size, bool)
    d_mask[np.asarray(contact, np.int64) - g0] = True
    lost_a = A.gap[seg, ca] & ~va
    lost_m = M.gap[seg, cm] & ~vm
    lag = sm - sa
    uncertain = bool(a.left[ia] or m.left[im])
    low, high = ctx.lag_window
    row = {
        "a": ia, "m": im, "unit": unit, "kind": kind, "subtype": subtype, "lag": lag,
        "uncertain": uncertain, "in_window": 2 if uncertain else int(low <= lag <= high),
        "sep": sep, "status": 1 if pending else 0, "pending": pending,
        "provisional": bool(a.left[ia] or a.right[ia] or m.left[im] or m.right[im]),
        "i": max(0, min(ea, em, w1) - max(sa, sm, w0) + 1),
        "u": (max(0, min(ea, w1) - max(sa, w0) + 1) + max(0, min(em, w1) - max(sm, w0) + 1)
              - max(0, min(ea, em, w1) - max(sa, sm, w0) + 1)),
        "counts": [int(np.count_nonzero(x)) for x in (
            ta, tm, ta & tm, ta | tm, d_mask, ta & jv, tm & jv, ta & tm & jv, (ta | tm) & jv,
            d_mask & jv, ta & lost_a, tm & lost_m, d_mask & (lost_a | lost_m))],
        "witnesses": [
            (unit, da, dm, bool(A.valid[da, ca]), bool(M.valid[dm, cm]), bool(A.gap[da, ca]),
             bool(M.gap[dm, cm]), bool(A.filled[da, ca]), bool(M.filled[dm, cm]),
             float(g.fraction[da, unit]) if g is not None else np.nan,
             float(col.fraction[dm, unit]) if col is not None else np.nan)
            for da, dm in wit]}
    # the constants of the edge and its measures: N on contact days with joint
    # validity; Q on active days with joint validity; Q native on valid active days
    if g is not None:
        piece, whole = g.pieces[unit][ca]
        sea_piece, sea_q, sea_whole = piece, float(g.E[unit]), float(g.A_dst[unit])
    elif col is not None:      # air and column share the cell area (m2)
        piece = whole = sea_piece = sea_q = sea_whole = float(col.area[unit])
    else:
        piece = whole = float(A.area[ca]) if A.area is not None else np.nan
        sea_piece = sea_q = sea_whole = float(M.area[cm]) if M.area is not None else np.nan
    n_d = int(np.count_nonzero(d_mask & jv))
    t_a, t_m = int(np.count_nonzero(ta & jv)), int(np.count_nonzero(tm & jv))
    t_mv = int(np.count_nonzero(tm & vm))
    # Store voxel indices and weights in NumPy arrays to reduce memory use.
    d_days = days[d_mask & jv].astype(np.int64)
    t_days = days[tm & jv].astype(np.int64)
    air_key = (ca, unit)
    nan = np.nan
    if col is not None:
        # the voxel weight w = A h and its whole volume; with remapping, the share of the pieces
        w, whole_vox = col.voxels[unit][cm]
        r_n, r_q = (piece / sea_whole, sea_q / sea_whole) if g is not None else (1.0, 1.0)
        row["constants"] = (piece, whole, sea_q, w, whole_vox)
        row["areas"] = [piece * n_d, nan, piece * t_a, nan,
                        whole * int(np.count_nonzero(ta & va)), nan]
        row["volumes"] = [w * r_n * n_d, w * r_q * t_m, whole_vox * t_mv]
        row["union"] = [("air", (air_key,), piece, d_days),
                        ("vol_n", (cm, air_key), w * r_n, d_days),
                        ("vol_q", (cm, unit), w * r_q, t_days)]
        return row
    row["constants"] = (piece, whole, sea_q, nan, nan)
    row["areas"] = [piece * n_d, sea_piece * n_d, piece * t_a, sea_q * t_m,
                    whole * int(np.count_nonzero(ta & va)), sea_whole * t_mv]
    row["volumes"] = [nan, nan, nan]
    # in the grid use the air piece (cell, unit) and the target cell (= unit); otherwise
    # the native cells, once per cell-day even when a cell lies in two coastal pairs
    row["union"] = [("air", (air_key,) if g is not None else ((ca,),), piece, d_days),
                    ("sea_n", (air_key if g is not None else (cm,)), sea_piece, d_days),
                    ("sea_q", (unit,) if g is not None else (cm,), sea_q, t_days)]
    return row


# --- search state of the nodes -------------------------------------------------------


def _context(data: _Data, cell: int, w0: int, w1: int, cache: dict) -> tuple:
    """(candidate bits, qualification-context bits) per day of one cell, int16.

    A candidate day gets ``unqualified_candidate``; if an end of the candidate is open on a day
    of the source that has no data (or before the source), it cannot be resolved by waiting, so
    it also gets ``qualification_context`` plus ``unknown_day`` (or ``source_limit``); an end at
    the cut of the prefix is the future (no extra bit). A day of an exceedance run without
    membership and without a catalog row gets ``qualification_context`` plus the cause of each
    open flank: ``unknown_day`` (invalid), ``window_limit`` (outside W) or ``source_limit``
    (outside the source); a run closed by valid days inside W on both sides gets 0."""
    key = (id(data), cell)
    if key not in cache:
        ev, T = data.local if data.local is not None else data.ev, data.times.size
        valid = data.valid[:, cell]
        cand = np.zeros(T, np.int16)
        for k in np.flatnonzero((ev.cell == cell) & ~ev.qual):
            cause = R_CANDIDATE
            for flank in (int(ev.s[k]) - 1, int(ev.e[k]) + 1):
                if flank < 0:
                    cause |= R_CONTEXT | R_SOURCE_LIMIT
                elif flank < T and not valid[flank]:
                    cause |= R_CONTEXT | R_UNKNOWN_DAY
            cand[ev.s[k]:ev.e[k] + 1] |= cause
        loose = data.exc[:, cell] & ~data.mem[:, cell] & (cand == 0)
        bits = np.zeros(T, np.int16)
        for lo, hi in runs(loose):
            cause = 0
            for flank in (lo - 1, hi + 1):
                if flank < 0 or flank >= T:
                    cause |= R_SOURCE_LIMIT
                elif flank < w0 or flank > w1:
                    cause |= R_WINDOW_LIMIT
                elif not valid[flank]:
                    cause |= R_UNKNOWN_DAY
            if cause:
                bits[lo:hi + 1] = cause | R_CONTEXT
        cache[key] = (cand, bits)
    return cache[key]


def _other_view(ctx, side: str, unit: int, oc: int, seg: slice, cache: dict) -> tuple:
    """The other side of a unit over ``seg``, for the search of a node: (present, unknown,
    candidate bits, qualification-context bits). Use native cell `oc` for cell events on a
    common support and the marine side of the grid. For the air side of a grid unit, use the
    remapped state (unknown if any in-domain piece is unknown, candidate in monitoring) and the
    qualification-context bits of every source cell that feeds the unit."""
    other = ctx.M if side == "a" else ctx.A
    agg = ctx.column if side == "a" else ctx.grid
    if agg is None:
        cand, cbits = _context(other, oc, ctx.w0, ctx.w1, cache)
        present = other.present[seg, oc]
        return present, ~present & ~other.valid[seg, oc], cand[seg], cbits[seg]
    state = agg.state[seg, unit]
    cand = np.where(state == CANDIDATE, R_CANDIDATE, 0).astype(np.int16)
    cbits = np.zeros(state.size, np.int16)
    for k in agg.feed[unit]:
        c_k, b_k = _context(other, k, ctx.w0, ctx.w1, cache)
        cbits |= b_k[seg] | (c_k[seg] & ~np.int16(R_CANDIDATE))
    return state == PRESENT, state == UNKNOWN, cand, cbits


def _outside(lo: int, hi: int, w0: int, w1: int, T: int, future_ok: bool) -> tuple:
    """Unit-days of [lo, hi] outside W, counted by interval length (no loop over S), and the
    reasons: before W in the source or after W in the source -> window_limit; before the source
    -> source_limit; after the source -> the future of the prefix (``future_ok``: monitoring with
    W reaching the cut) or source_limit."""
    def span(a, b):
        return max(0, min(hi, b) - max(lo, a) + 1)

    before_source, before_w = span(lo, -1), span(0, w0 - 1)
    after_w, after_source = span(w1 + 1, T - 1), span(T, hi)
    reason, und, pen = 0, False, False
    if before_source or (after_source and not future_ok):
        reason, und = reason | R_SOURCE_LIMIT, True
    if before_w or after_w:
        reason, und = reason | R_WINDOW_LIMIT, True
    if after_source and future_ok:
        reason, pen = reason | R_CUTOFF, True
    return before_source + before_w + after_w + after_source, reason, und, pen


def _search(ctx, side: str, k: int, has_accepted: bool, endpoints: dict, cache: dict) -> tuple:
    """Search status, reasons and unit-day counters of one node.

    Every required unit-day is classified once: uncovered (outside W or the source), unknown
    (no valid data on the other side and no qualified presence there; under ``exceedance`` also
    a day of the node without valid data, or an open qualification context), pending (a
    candidate of the other side or the contrary end of a pending precedence) or evaluable.
    `endpoints` maps a unit to the contrary end days of the pending edges of the node."""
    units = ctx.units_of[side].get(int(ctx.A.ev.cell[k] if side == "a" else ctx.M.ev.cell[k]),
                                   [])
    parts = [_search_unit(ctx, side, k, unit, oc, endpoints.get(unit, ()), cache)
             for unit, oc in units]
    return _search_finish(ctx, side, k, has_accepted, bool(endpoints), parts)


def _search_finish(ctx, side: str, k: int, has_accepted: bool, has_pending: bool,
                   parts: list, n_units: int | None = None,
                   required: int | None = None) -> tuple:
    """The node part of the search and the reduction of its per-unit parts, whatever band each
    unit was searched in: reasons by union, counters by sum, the status at the end.
    `n_units` and `required` replace the units and horizon of a cell event for a node
    of a graph with a tracked side."""
    own, other = (ctx.A, ctx.M) if side == "a" else (ctx.M, ctx.A)
    ev, S, w1 = own.ev, ctx.S, ctx.w1
    T = own.times.size
    units = (ctx.units_of[side].get(int(ev.cell[k]), []) if n_units is None
             else [None] * n_units)
    reason, und, pen = 0, False, False
    if not ev.qual[k]:
        reason, pen = reason | R_CANDIDATE, True
    if has_pending:
        reason, pen = reason | R_CENSORED, True
    if not units:
        reason, und = reason | R_NO_SUPPORT, True
    if ev.left[k] or ev.right[k]:
        reason |= R_CENSORED
        if (ev.right[k] and not ev.left[k] and own.monitoring and ev.reason[k] & WINDOW_END_BIT
                and w1 == T - 1):
            reason, pen = reason | R_CUTOFF, True
        else:
            und = True
    tally = [0, 0, 0, 0]                      # evaluable, unknown, pending, uncovered
    for why, u_, p_, t_ in parts:
        reason, und, pen = reason | why, und or u_, pen or p_
        tally = [x + y for x, y in zip(tally, t_)]
    if has_accepted:
        status = S_ACCEPTED
    elif und:
        status = S_UNDETERMINED
    elif pen:
        status = S_PENDING
    else:
        status, reason = S_KNOWN_UNMATCHED, reason | R_COMPLETE
    if required is None:
        span = int(ev.e[k]) - int(ev.s[k]) + 2 * S + 3
        required = span * len(units)
    return status, reason, len(units), required, tally


def _search_unit(ctx, side: str, k: int, unit: int, oc: int, ends_days, cache: dict) -> tuple:
    """(reasons, undetermined, pending, counters) of one node of cell events in one of its
    units: its horizon ``[s - S - 1, e + S + 1]``."""
    ev, S = (ctx.A if side == "a" else ctx.M).ev, ctx.S
    s, e = int(ev.s[k]), int(ev.e[k])
    return _search_spans(ctx, side, k, unit, oc, [(s - S - 1, e + S + 1)], ends_days, cache,
                         int(ev.cell[k]))


def _search_spans(ctx, side: str, k: int, unit: int, oc: int, spans, ends_days, cache: dict,
                  own_cell: int | None) -> tuple:
    """(reasons, undetermined, pending, counters) of one node in one unit over disjoint
    inclusive day spans. `own_cell` is the
    cell of a node of cell events (its own validity under ``exceedance``); None for a tracked
    node, whose own contribution days are present by construction."""
    own, other = (ctx.A, ctx.M) if side == "a" else (ctx.M, ctx.A)
    ev, w0, w1 = own.ev, ctx.w0, ctx.w1
    T = own.times.size
    future_ok = other.monitoring and w1 == T - 1      # W reaches the last day of the prefix
    s, e = int(ev.s[k]), int(ev.e[k])
    tally = [0, 0, 0, 0]
    reason, und, pen = 0, False, False
    for lo, hi in spans:
        a0, a1 = max(lo, w0), min(hi, w1)
        n_out, why, u_, p_ = _outside(lo, hi, w0, w1, T, future_ok)
        tally[3] += n_out
        reason, und, pen = reason | why, und or u_, pen or p_
        if a0 > a1:
            continue
        seg = slice(a0, a1 + 1)
        days = np.arange(a0, a1 + 1)
        present, missing, cand, cbits = _other_view(ctx, side, unit, oc, seg, cache)
        mine = (days >= s) & (days <= e)
        if ctx.basis == "exceedance" and own_cell is not None:
            missing = missing | (mine & ~own.valid[seg, own_cell])   # own state unknown
        own_agg = ctx.grid if side == "a" else ctx.column
        if own_agg is not None:
            # another piece or layer leaves the own side of the unit unknown on a day of
            # the node
            missing = missing | (mine & (own_agg.state[seg, unit] == UNKNOWN))
        ends = np.isin(days, ends_days)
        # every cause present on a day is a reason; the counters then take one class per
        # unit-day, unknown before pending (undetermined prevails)
        day_bits = (np.where(missing, R_UNKNOWN_DAY, 0) | cand
                    | np.where(present, 0, cbits) | np.where(ends, R_CENSORED, 0))
        unknown = missing | ((day_bits & R_CONTEXT) != 0)
        pend = ~unknown & ((cand != 0) | ends)
        n_unknown, n_pend = int(np.count_nonzero(unknown)), int(np.count_nonzero(pend))
        tally[0] += days.size - n_unknown - n_pend
        tally[1] += n_unknown
        tally[2] += n_pend
        reason |= int(np.bitwise_or.reduce(day_bits)) if days.size else 0
        und, pen = und or n_unknown > 0, pen or n_pend > 0
    return reason, und, pen, tally


# --- tracked sides ---------------------------------------------------------------------------


class TrackedSide(NamedTuple):
    """One side given by tracked spacetime events, for `build_coupling_graph`.

    ``mask`` and ``local`` (its ``point_temporal`` catalog, the source of the thermal
    evidence and state of each cell), ``objects`` (the ObjectField), ``lineage``
    (the LineageGraph, with open days of events and branches) and ``tracked``
    (its ``object_tracked`` catalog, whose active rows are the nodes). The five products must
    form one provenance chain."""

    mask: XMask
    local: EventCatalog
    objects: ObjectField
    lineage: LineageGraph
    tracked: EventCatalog


#: bits of ``node_tracked_reason`` (only in a graph with a tracked side)
TRACKED_REASON_MEANINGS = ("no_thermal_evidence endpoint_without_evidence_start "
                           "endpoint_without_evidence_end presence_without_node")
TR_NO_EVIDENCE, TR_NO_START, TR_NO_END, TR_PRESENCE = 1, 2, 4, 8
#: optional columns of a graph with a tracked side (absent in a graph of cell events)
_TRACKED_NODE_COLS = {
    "node_member_cell_days": "i8", "node_morphology_cell_days": "i8",
    "node_unqualified_cell_days": "i8", "node_bridged_days": "i8",
    "node_open_days_left": "i8", "node_open_days_right": "i8", "node_tracked_reason": "u1"}
_TRACKED_EDGE_COLS = {"edge_n_units": "i8"}
_TRACKED_WITNESS_COLS = {"witness_measure_a": "f8", "witness_measure_m": "f8",
                         "witness_unit_measure": "f8"}
_TRACKED_TABLES = ((NODE_DIM, _TRACKED_NODE_COLS), (EDGE_DIM, _TRACKED_EDGE_COLS),
                   (WITNESS_DIM, _TRACKED_WITNESS_COLS))
#: graph attribute of a graph with a tracked side linked to a phase product
_RELATIONS_WITHOUT_NODES = "phase_relations_without_nodes"
#: attributes of a tracked side x (compared by check_against)
_TRACKED_SIDE_ATTRS = ("source_local_catalog_run_id", "source_objects_run_id",
                       "source_lineage_run_id", "lineage_merge_rule", "n_frozen_events",
                       "n_unqualified_events",
                       "presence_without_node_unit_days")
#: per cell-day of a tracked side: flat labels (int32) and a copy, added and covered layers,
#: and up to one evidence triple (three int64) per labelled cell-day
_TRACKED_CELL_DAY_BYTES = 34


def _check_side(name: str, side, basis: str, volume: bool = False):
    """``(mask, node catalog, TrackedSide or None)`` of one input: an ``(XMask, EventCatalog)``
    pair of cell events, or a `TrackedSide` whose chain of run ids is verified with the checks
    of their local catalogs, object fields and lineage graphs."""
    if not isinstance(side, TrackedSide):
        mask, cat = _check_pair(name, side, volume)
        return mask, cat, None
    mask, local = _check_pair(name, (side.mask, side.local), volume)
    obj, lin, cat = side.objects, side.lineage, side.tracked
    require(isinstance(obj, ObjectField) and isinstance(lin, LineageGraph)
            and isinstance(cat, EventCatalog),
            f"the {name} TrackedSide needs an ObjectField, a LineageGraph and an EventCatalog")
    run = mask.provenance.run_id
    require(cat.granularity == "object_tracked",
            f"the {name} tracked catalog must be object_tracked (LineageGraph.to_event_catalog)")
    require(obj.source_mask_run_id == run,
            f"the {name} objects do not come from the {name} mask (source mask run id differs)")
    require(lin.source_objects_run_id == obj.provenance.run_id and lin.source_mask_run_id == run,
            f"the {name} lineage does not come from the {name} objects and mask")
    require(cat.source_mask_run_id == run,
            f"the {name} tracked catalog does not come from the {name} mask")
    require(cat.definition_id == mask.definition_id and cat.baseline_id == mask.baseline_id,
            f"the {name} tracked catalog and mask have different definition or baseline")
    require(obj.analysis_mode == lin.analysis_mode == cat.analysis_mode == local.analysis_mode,
            f"the {name} objects, lineage and catalogs must share one analysis_mode")
    require(obj.source_layer == basis,
            f"the {name} objects were built on {obj.source_layer!r}, but the membership_basis "
            f"of the coupling is {basis!r}: they must be the same")
    require(all(n in lin.dataset for n in ("event_open_days_left", "event_open_days_right"))
            and all(n in cat.dataset for n in ("open_days_left", "open_days_right")),
            f"the {name} lineage has no censoring by missing data (LineageGraph schema 0.1): "
            "rebuild it with build_lineage and its tracked catalog with to_event_catalog")
    lin.check_catalog(cat)            # rows, ids and censoring against the graph that made them
    return mask, cat, side


def _tracked_load(name: str, side: TrackedSide, data: _Data):
    """The nodes of a tracked side and their thermal evidence.

    Nodes: the active rows of the tracked catalog (``merged_into == 0``); a frozen row is no
    node, its objects belong to the active event that absorbed it. Evidence: a cell-day with
    the label of an object of the node, not added by morphology and present under the basis (a
    qualified event of the local catalog), whatever unit it may feed: the projection on the
    units is `_contrib`. Returns ``(ev, info)``."""
    obj, lin, cat = side.objects, side.lineage, side.tracked
    labels, _w, _u, table = field_arrays(obj)
    T = labels.shape[0]
    labels = labels.reshape(T, -1)
    g = obj.grid
    added = np.asarray(obj.dataset["added"].transpose(g.time_dim, *g.spatial_dims).values,
                       bool).reshape(T, -1)
    lds = lin.dataset
    event = np.asarray(lds["object_spacetime_event"].values, np.int64)
    merged = np.concatenate(([0], np.asarray(lds["event_merged_into"].values, np.int64)))
    root = np.arange(merged.size)
    while True:                                 # follow merged_into up to the active event
        step = np.where(merged[root] > 0, merged[root], root)
        if np.array_equal(step, root):
            break
        root = step
    c = cat.dataset
    ids = np.asarray(c["event_id"].values, np.int64)
    vigent = np.asarray(c["merged_into"].values) == 0
    n = int(vigent.sum())
    node_of_event = np.full(merged.size, -1, np.int64)
    node_of_event[ids[vigent]] = np.arange(n)
    node_of_row = node_of_event[root[event]] if event.size else np.zeros(0, np.int64)
    # An event shorter than the minimum duration of the
    # track step stays in the graph but not in the tracked catalog. The evidence of an object
    # belongs to its active root (merged_into resolved over the whole graph): if that root is
    # not a row of the catalog, the object is the evidence of no node (-1), not an error; its
    # cells stay in the state of the unit (presence_without_node). Absorptions: the active
    # root covers the days of every event it absorbed (its start, end and duration are taken
    # over the merge forest, _lineage.py `build_lineage`, group_tables(..., par) and
    # event_qualified = event_duration_days >= m), so a root is never shorter than an event it
    # absorbed. A short event absorbed by a qualified root gives its evidence to that root; a
    # qualified event absorbed by a short root cannot happen.
    member = np.zeros(n, np.int64)
    morph = np.zeros(n, np.int64)
    unq = np.zeros(n, np.int64)
    # The label field and `added` are flat in the native order of the objects; the
    # arrays of `data` (presence, units) are flat in `data.dims` (the atmospheric horizontal
    # order on a common horizontal grid and in same_support): re-express every member cell
    native = tuple(g.spatial_dims)
    if g.support == "line" or native == tuple(data.dims):
        to_data = None
    else:
        sizes = [int(obj.dataset.sizes[d]) for d in native]
        pos = np.arange(int(np.prod(sizes))).reshape(sizes).transpose(
            [native.index(d) for d in data.dims]).ravel()
        to_data = np.empty(pos.size, np.int64)
        to_data[pos] = np.arange(pos.size)
    covered = np.zeros(labels.shape, bool)
    trip = []
    for t in range(T):
        idx = np.flatnonzero(labels[t] > 0)
        if not idx.size:
            continue
        nd = node_of_row[table.base[t] + labels[t, idx] - 1]
        mine = nd >= 0                       # objects of a catalogued root only
        idx, nd = idx[mine], nd[mine]
        if not idx.size:
            continue
        ad = added[t, idx]
        if to_data is not None:
            idx = to_data[idx]               # from here on, cells in the order of data.dims
        pr = data.present[t, idx]
        member += np.bincount(nd, minlength=n)
        morph += np.bincount(nd[ad], minlength=n)
        unq += np.bincount(nd[~ad & ~pr], minlength=n)
        keep = ~ad & pr
        covered[t, idx[keep]] = True
        trip.append(np.stack([nd[keep], np.full(int(keep.sum()), t), idx[keep]]))
    trip = np.concatenate(trip, axis=1) if trip else np.zeros((3, 0), np.int64)
    order = np.lexsort((trip[2], trip[1], trip[0]))
    trip = trip[:, order]
    bounds = np.searchsorted(trip[0], np.arange(n + 1))
    by_node = [(trip[1, bounds[k]:bounds[k + 1]], trip[2, bounds[k]:bounds[k + 1]])
               for k in range(n)]
    times = data.times

    def pos(col):
        p = np.searchsorted(times, np.asarray(c[col].values).astype("datetime64[ns]")[vigent])
        return p.astype(np.int64)

    s, e = pos("start"), pos("end")
    left = np.asarray(c["left_censored"].values, bool)[vigent]
    right = np.asarray(c["right_censored"].values, bool)[vigent]
    open_l = np.asarray(c["open_days_left"].values, np.int64)[vigent]
    open_r = np.asarray(c["open_days_right"].values, np.int64)[vigent]
    # An end moves across its open days; at the edge of the source, it can move without bound.
    s_lo = np.where(left & (s - open_l <= 0), s - _UNBOUNDED, s - open_l)
    e_hi = np.where(right & (e + open_r >= T - 1), e + _UNBOUNDED, e + open_r)
    ev = SimpleNamespace(id=ids[vigent], s=s, e=e, left=left, right=right,
                         reason=np.asarray(c["censor_reason"].values, np.int64)[vigent],
                         qual=np.ones(n, bool), cell=np.full(n, -1, np.int64), s_lo=s_lo,
                         e_hi=e_hi)
    info = SimpleNamespace(
        by_node=by_node, member=member, morph=morph, unq=unq,
        bridged=np.asarray(c["n_joined_gap_days"].values, np.int64)[vigent], open_l=open_l,
        open_r=open_r, covered=covered, n_frozen=int((~vigent).sum()),
        # events of the graph left out of the catalog (shorter than the track minimum, schema
        # 0.4; none in a graph of 0.3, whose catalog holds every event)
        n_unqualified=int(lds.sizes["spacetime_event"]) - int(c.sizes["event"]),
        local_run=side.local.provenance.run_id, objects_run=obj.provenance.run_id,
        lineage_run=lin.provenance.run_id, merge_rule=lin.merge_rule)
    return ev, info


def _unit_maps(ctx, n_units: int) -> None:
    """Per unit: its native air cell (-1 when the air is aggregated), its marine cell and, per
    side, the key of the other side that `_other_view` reads (``units_of`` for cell events)."""
    ctx.n_units = n_units
    ctx.unit_air = np.full(n_units, -1, np.int64)
    ctx.unit_sea = np.full(n_units, -1, np.int64)
    ctx.unit_other = {"a": {}, "m": {}}
    for side in ("a", "m"):
        for cell, units in ctx.units_of[side].items():
            for unit, oc in units:
                ctx.unit_other[side][unit] = oc
                if side == "a" and ctx.grid is None:
                    ctx.unit_air[unit] = cell
                if side == "m":
                    ctx.unit_sea[unit] = cell


def _contrib(ctx, side: str, k: int) -> tuple:
    """``(days, units, cells, on)`` of node `k`, sorted by (day, unit, cell): one row per piece
    of the node, that is, a tracked evidence cell-day or a present day of its cell
    (a node of cell events) times every unit its cell feeds; ``on`` marks the pieces whose side
    of the unit is present that day. For remapped air, presence is checked against
    theta - epsilon. Only the pieces with ``on`` contribute."""
    key = (side, k)
    if key not in ctx.contrib_cache:
        info = ctx.trk[side]
        if info is not None:
            days, cells = info.by_node[k]
        else:
            data = ctx.A if side == "a" else ctx.M
            s, e, cell = int(data.ev.s[k]), int(data.ev.e[k]), int(data.ev.cell[k])
            days = (s + np.flatnonzero(data.present[s:e + 1, cell])).astype(np.int64)
            cells = np.full(days.size, cell, np.int64)
        rows = [(d, u, c) for d, c in zip(days.tolist(), cells.tolist())
                for u, _oc in ctx.units_of[side].get(c, ())]
        rows.sort()
        arr = np.array(rows, np.int64).reshape(-1, 3)
        d_, u_, c_ = arr[:, 0], arr[:, 1], arr[:, 2]
        if side == "a" and ctx.grid is not None:
            on = ctx.grid.state[d_, u_] == PRESENT
        elif side == "m" and ctx.column is not None:
            on = ctx.column.state[d_, u_] == PRESENT      # the column against phi - epsilon
        else:
            on = np.ones(d_.size, bool)
        ctx.contrib_cache[key] = (d_, u_, c_, on)
    return ctx.contrib_cache[key]


def _native_cells(ctx, side: str, k: int) -> tuple:
    """``(days, cells)`` of the intrinsic evidence of node `k`, whatever unit they feed: the
    member cell-days of a tracked node or the present days of the cell of a node of cell
    events."""
    info = ctx.trk[side]
    if info is not None:
        return info.by_node[k]
    data = ctx.A if side == "a" else ctx.M
    s, e, cell = int(data.ev.s[k]), int(data.ev.e[k]), int(data.ev.cell[k])
    days = (s + np.flatnonzero(data.present[s:e + 1, cell])).astype(np.int64)
    return days, np.full(days.size, cell, np.int64)


def _whole(ctx, side: str, c: int) -> float:
    """Whole native measure of a cell or voxel of one side (Q native): that of its unit
    pieces when it feeds a unit, else its own geometry (`ctx.whole`)."""
    units = ctx.units_of[side].get(c)
    g, col = ctx.grid, ctx.column
    if units:
        u = units[0][0]
        if side == "a":
            if g is not None:
                return float(g.pieces[u][c][1])
            if col is not None:
                return float(col.area[u])
        else:
            if col is not None:
                return float(col.voxels[u][c][1])
            if g is not None:
                return float(g.A_dst[u])
    return float(ctx.whole[side][c])


def _whole_measures(ctx, mask_a, mask_m) -> None:
    """Per side, the whole measure of every cell or voxel in the order of its data, for the
    cells that feed no unit: the spherical area (km2) of a remapped grid (the formula of the
    OverlapTable), the cell measure times the layer thickness of a voxel (m3), the cell measure
    (m2) otherwise; NaN when the source declares none."""
    ctx.whole = {}
    for side, mask, data in (("a", mask_a, ctx.A), ("m", mask_m, ctx.M)):
        n = data.valid.shape[1]
        if (side == "a" and ctx.grid is not None) or (
                side == "m" and ctx.grid is not None and ctx.column is None):
            geo = _geometry(mask, "source" if side == "a" else "target")
            i, j = geo.index(np.arange(n))
            ctx.whole[side] = np.asarray(_rect_area(geo.lat.lo[i], geo.lat.hi[i],
                                                    geo.lon.lo[j], geo.lon.hi[j]), float)
        elif data.area is None:
            ctx.whole[side] = np.full(n, np.nan)
        elif side == "m" and ctx.column is not None:
            v = mask.grid.vertical
            thick = mask.dataset[v.thickness] if v is not None and v.thickness else None
            if thick is None or set(thick.dims) != {mask.grid.spatial_dims[0]}:
                ctx.whole[side] = np.full(n, np.nan)
            else:
                layers = np.asarray(thick.values, float)
                ctx.whole[side] = data.area * np.repeat(layers, n // layers.size)
        else:
            ctx.whole[side] = np.asarray(data.area, float)


def _units_on(ctx, side: str, k: int, day: int, contributing: bool = True) -> np.ndarray:
    """Units where node `k` has a piece on `day` (contributing ones only by default)."""
    d_, u_, _c, on = _contrib(ctx, side, k)
    lo, hi = np.searchsorted(d_, day, "left"), np.searchsorted(d_, day, "right")
    units = u_[lo:hi][on[lo:hi]] if contributing else u_[lo:hi]
    return np.unique(units)


def _tracked_bounds(ctx, sel_a, sel_m) -> tuple:
    """Upper bounds of the pairs and witnesses before any index is built: concurrence
    rows ``sum over (day, unit) of n_A x n_M`` of the contributing pieces inside W, precedence
    rows ``sum over units of (ends there) x (starts there)`` in both directions; and the number
    of contributing pieces inside W (the size of the index)."""
    w0, w1, U = ctx.w0, ctx.w1, max(ctx.n_units, 1)
    keys, ends, starts = {}, {}, {}
    n_index = 0
    for side, sel in (("a", sel_a), ("m", sel_m)):
        ev = (ctx.A if side == "a" else ctx.M).ev
        parts, e_u, s_u = [], [], []
        for k in sel.tolist():
            d_, u_, _c, on = _contrib(ctx, side, k)
            inside = on & (d_ >= w0) & (d_ <= w1)
            parts.append(np.unique((d_[inside] - w0) * U + u_[inside]))
            e_u.append(_units_on(ctx, side, k, int(ev.e[k])))
            s_u.append(_units_on(ctx, side, k, int(ev.s[k])))
        keys[side] = np.concatenate(parts) if parts else np.zeros(0, np.int64)
        ends[side] = np.concatenate(e_u) if e_u else np.zeros(0, np.int64)
        starts[side] = np.concatenate(s_u) if s_u else np.zeros(0, np.int64)
        n_index += int(keys[side].size)

    def product(x, y):
        if not (x.size and y.size):
            return 0
        vx, cx = np.unique(x, return_counts=True)
        vy, cy = np.unique(y, return_counts=True)
        common, ix, iy = np.intersect1d(vx, vy, return_indices=True)
        return int(np.sum(cx[ix].astype(object) * cy[iy].astype(object)))

    conc = product(keys["a"], keys["m"])
    prec = product(ends["a"], starts["m"]) + product(ends["m"], starts["a"])
    return conc + prec, conc + prec, n_index


def _tracked_pairs(ctx, sel_a, sel_m) -> list:
    """Pairs with a common contributing (day, unit) inside W, or a contributing end of one and
    start of the other in a common unit. The other rules decide in `_evaluate_tracked`."""
    w0, w1 = ctx.w0, ctx.w1
    a, m = ctx.A.ev, ctx.M.ev
    at: dict = {}
    for k in sel_a.tolist():
        d_, u_, _c, on = _contrib(ctx, "a", k)
        inside = on & (d_ >= w0) & (d_ <= w1)
        for d, u in zip(d_[inside].tolist(), u_[inside].tolist()):
            at.setdefault((d, u), set()).add(k)
    found = set()
    for k in sel_m.tolist():
        d_, u_, _c, on = _contrib(ctx, "m", k)
        inside = on & (d_ >= w0) & (d_ <= w1)
        for d, u in zip(d_[inside].tolist(), u_[inside].tolist()):
            found.update((ia, k) for ia in at.get((d, u), ()))
    for first, second, f_sel, s_sel in (("a", "m", sel_a, sel_m), ("m", "a", sel_m, sel_a)):
        f_ev, s_ev = (a, m) if first == "a" else (m, a)
        ends: dict = {}
        for k in f_sel.tolist():
            for u in _units_on(ctx, first, k, int(f_ev.e[k])).tolist():
                ends.setdefault(u, []).append(k)
        for k in s_sel.tolist():
            for u in _units_on(ctx, second, k, int(s_ev.s[k])).tolist():
                for j in ends.get(u, ()):
                    if f_ev.e[j] < s_ev.s[k]:
                        found.add((j, k) if first == "a" else (k, j))
    return sorted(found)


def _evaluate_tracked(ctx, ia: int, im: int, outcomes: dict):
    """The edge of one pair when a side is tracked, or None: the rules of `_evaluate` over the
    pieces of the two nodes. A pair may hold several units: the
    witnesses carry the measure of each node in each unit; the constants of the edge are
    NaN. T_X are the days with a piece of the node in the support. A day of T_A or T_M is
    jointly valid if every unit of the pair that day has data on both sides (the remapped
    validity of the air in the grid, the native cell otherwise). Measures: N and Q
    count each piece-day once, with joint validity of its unit (a land cell in two coastal
    pairs once per day, a grid piece per unit), Q native each piece-day with data on its own
    side; in the grid N of the sea is the shared air piece, Q of the sea E_j and Q native the
    whole target cell."""
    A, M, w0, w1, S, g = ctx.A, ctx.M, ctx.w0, ctx.w1, ctx.S, ctx.grid
    col = ctx.column
    a, m = A.ev, M.ev

    def outcome(name):
        outcomes[name] = outcomes.get(name, 0) + 1

    if not (a.qual[ia] and m.qual[im]):
        outcome("candidate_parent")
        return None
    sa, ea, sm, em = int(a.s[ia]), int(a.e[ia]), int(m.s[im]), int(m.e[im])
    pa, pm = _contrib(ctx, "a", ia), _contrib(ctx, "m", im)
    lo, hi = max(sa, sm, w0), min(ea, em, w1)

    def contributing(p):
        d_, u_, _c, on = p
        keep = on & (d_ >= lo) & (d_ <= hi)
        return set(zip(d_[keep].tolist(), u_[keep].tolist()))

    contact = sorted(contributing(pa) & contributing(pm))
    pending = 0
    if not contact:
        if ea < sm:
            kind, f_end, f_right, f_hi, s_start, s_left, s_lo = (
                A_PRECEDES_M, ea, a.right[ia], a.e_hi[ia], sm, m.left[im], m.s_lo[im])
            units = np.intersect1d(_units_on(ctx, "a", ia, ea), _units_on(ctx, "m", im, sm))
        elif em < sa:
            kind, f_end, f_right, f_hi, s_start, s_left, s_lo = (
                M_PRECEDES_A, em, m.right[im], m.e_hi[im], sa, a.left[ia], a.s_lo[ia])
            units = np.intersect1d(_units_on(ctx, "m", im, em), _units_on(ctx, "a", ia, sa))
        else:
            outcome("overlap_without_contact")
            return None
        sep = s_start - f_end - 1
        if sep > S and (not (f_right or s_left) or int(s_lo) - int(f_hi) - 1 > S):
            outcome("beyond_separation")
            return None
        if not (w0 <= f_end <= w1 and w0 <= s_start <= w1 and units.size):
            outcome("endpoint_outside_window_or_without_unit")
            return None
        subtype = SUB_NONE
        pending = (P_FIRST_END if f_right else 0) | (P_SECOND_START if s_left else 0)
        if kind == A_PRECEDES_M:
            wit_days = [(int(u), ea, sm) for u in units.tolist()]
        else:
            wit_days = [(int(u), sa, em) for u in units.tolist()]
        outcome("precedence_pending" if pending else "precedence_accepted")
    else:
        kind, subtype, sep = CONCURRENT, _subtype(a, ia, m, im), -1
        wit_days = [(u, d, d) for d, u in contact]
        outcome("concurrent")
    g0, g1 = max(min(sa, sm), w0), min(max(ea, em), w1)
    days = np.arange(g0, max(g0, g1 + 1))
    nan = np.nan

    def by_day(p, first, last):
        """day -> list of (unit, cell) of every piece of the node in its interval and seg."""
        out: dict = {}
        d_, u_, c_, _on = p
        for d, u, c in zip(d_.tolist(), u_.tolist(), c_.tolist()):
            if first <= d <= last and g0 <= d <= g1:
                out.setdefault(d, []).append((u, c))
        return out

    on_a, on_m = by_day(pa, sa, ea), by_day(pm, sm, em)

    def cells_in(on, d, u):
        return [c for u_, c in on.get(d, ()) if u_ == u]

    def unit_ok(d, u):
        air = bool(g.valid[d, u]) if g is not None else bool(A.valid[d, ctx.unit_air[u]])
        sea = bool(col.valid[d, u]) if col is not None else bool(M.valid[d, ctx.unit_sea[u]])
        return air and sea

    contact_days = {d for d, _u in contact}
    day_list = days.tolist()
    ta = np.array([d in on_a for d in day_list], bool)
    tm = np.array([d in on_m for d in day_list], bool)
    d_mask = np.array([d in contact_days for d in day_list], bool)
    # Each piece or witness is restricted first to the unit-days
    # with joint validity, the dates are taken afterwards
    ta_jv = np.array([any(unit_ok(d, u) for u, _c in on_a.get(d, ())) for d in day_list], bool)
    tm_jv = np.array([any(unit_ok(d, u) for u, _c in on_m.get(d, ())) for d in day_list], bool)
    contact_jv = {d for d, u in contact if unit_ok(d, u)}
    d_jv = np.array([d in contact_jv for d in day_list], bool)
    lost_a = np.array([any(A.gap[d, c] and not A.valid[d, c] for _u, c in on_a.get(d, ()))
                       for d in day_list], bool)
    lost_m = np.array([any(M.gap[d, c] and not M.valid[d, c] for _u, c in on_m.get(d, ()))
                       for d in day_list], bool)

    def air_piece(u, c):
        """(piece of the air cell in the unit, whole air cell) in the unit of the rule."""
        if g is not None:
            return g.pieces[u][c]
        if col is not None:                   # the shared cell area is in m2
            return float(col.area[u]), float(col.area[u])
        x = float(A.area[c]) if A.area is not None else nan
        return x, x

    def sea_measure(u, c):
        """(numerator piece, eligible measure E, whole marine cell) of a marine cell."""
        if g is not None:
            return nan, float(g.E[u]), float(g.A_dst[u])
        x = float(M.area[c]) if M.area is not None else nan
        return x, x, x

    def piece_key(u, c):
        return (c, u) if g is not None else (c,)

    lag = sm - sa
    uncertain = bool(a.left[ia] or m.left[im])
    low, high = ctx.lag_window

    def witness(u, d1, d2):
        ca_, cm_ = cells_in(on_a, d1, u), cells_in(on_m, d2, u)
        if not ca_:                       # the end day lies outside seg only if W cuts it
            ca_ = [c for uu, c in by_day(pa, d1, d1).get(d1, ()) if uu == u]
        if not cm_:
            cm_ = [c for uu, c in by_day(pm, d2, d2).get(d2, ()) if uu == u]
        if col is not None:          # m3: the weights of the voxels, of the whole column
            sea_whole = sum(col.voxels[u][c][0] for c in cm_) if cm_ else nan
            unit_measure = float(sum(w_ for w_, _v in col.voxels[u].values()))
        else:
            sea_whole = sum(sea_measure(u, c)[2] for c in cm_) if cm_ else nan
            unit_measure = (float(g.E[u]) if g is not None
                            else sea_measure(u, ctx.unit_sea[u])[1])
        return (u, d1, d2, all(bool(A.valid[d1, c]) for c in ca_),
                all(bool(M.valid[d2, c]) for c in cm_),
                any(bool(A.gap[d1, c]) for c in ca_), any(bool(M.gap[d2, c]) for c in cm_),
                any(bool(A.filled[d1, c]) for c in ca_),
                any(bool(M.filled[d2, c]) for c in cm_),
                float(g.fraction[d1, u]) if g is not None else nan,
                float(col.fraction[d2, u]) if col is not None else nan,
                sum(air_piece(u, c)[0] for c in ca_) if ca_ else nan, sea_whole, unit_measure)

    row = {
        "a": ia, "m": im, "kind": kind, "subtype": subtype, "lag": lag,
        "uncertain": uncertain, "in_window": 2 if uncertain else int(low <= lag <= high),
        "sep": sep, "status": 1 if pending else 0, "pending": pending,
        "provisional": bool(a.left[ia] or a.right[ia] or m.left[im] or m.right[im]),
        "i": max(0, min(ea, em, w1) - max(sa, sm, w0) + 1),
        "u": (max(0, min(ea, w1) - max(sa, w0) + 1) + max(0, min(em, w1) - max(sm, w0) + 1)
              - max(0, min(ea, em, w1) - max(sa, sm, w0) + 1)),
        "counts": [int(np.count_nonzero(x)) for x in (
            ta, tm, ta & tm, ta | tm, d_mask, ta_jv, tm_jv, ta_jv & tm_jv, ta_jv | tm_jv,
            d_jv, ta & lost_a, tm & lost_m)],
        "witnesses": [witness(u, d1, d2) for u, d1, d2 in wit_days],
        "n_units": len({u for u, _d1, _d2 in wit_days}),
        "constants": (nan, nan, nan, nan, nan), "volumes": [nan, nan, nan]}
    # a contact day is in a joined gap without data only through the pieces of the contact
    # (its witnesses), never through another piece of the node elsewhere that day
    lost_contact = {w[1] for w in row["witnesses"] if kind == CONCURRENT
                    and ((w[5] and not w[3]) or (w[6] and not w[4]))}
    row["counts"].append(len(lost_contact))
    n_air, n_sea, q_air, q_sea, qn_air, qn_sea = {}, {}, {}, {}, {}, {}
    if kind == CONCURRENT:
        for d, u in contact:
            if not unit_ok(d, u):
                continue
            for c in cells_in(on_a, d, u):
                n_air[(d, piece_key(u, c))] = air_piece(u, c)[0]
            for c in cells_in(on_m, d, u):
                if g is None:
                    n_sea[(d, (c,))] = sea_measure(u, c)[0]
    if g is not None:
        n_sea = dict(n_air)                # the shared air piece in each grid unit
    for d, pieces in on_a.items():
        for u, c in pieces:
            if unit_ok(d, u):
                q_air[(d, piece_key(u, c))] = air_piece(u, c)[0]
    for d, pieces in on_m.items():
        for u, c in pieces:
            if unit_ok(d, u):
                q_sea[(d, (u,) if g is not None else (c,))] = sea_measure(u, c)[1]
    # Q native is the whole measure of every member cell
    # or voxel with valid evidence of the parent inside W, before the support cuts it
    for side, k, data, first, last, out in (("a", ia, A, sa, ea, qn_air),
                                            ("m", im, M, sm, em, qn_sea)):
        n_days, n_cells = _native_cells(ctx, side, k)
        for d, c in zip(n_days.tolist(), n_cells.tolist()):
            if first <= d <= last and g0 <= d <= g1 and data.valid[d, c]:
                out[(d, c)] = _whole(ctx, side, c)
    if col is not None:
        # the column: volume per voxel w = A h, weighted on different grids by the air piece over
        # the target cell (N) and by E_j over it (Q); areas of the sea are never computed
        n_vol, q_vol, qn_vol = {}, {}, {}
        for d, u in (contact if kind == CONCURRENT else ()):
            if not unit_ok(d, u):
                continue
            for v_ in cells_in(on_m, d, u):
                w_ = col.voxels[u][v_][0]
                for c in cells_in(on_a, d, u):
                    r_n = air_piece(u, c)[0] / float(g.A_dst[u]) if g is not None else 1.0
                    n_vol[(d, (v_, piece_key(u, c)))] = w_ * r_n
        r_q = (lambda u: float(g.E[u]) / float(g.A_dst[u])) if g is not None else (
            lambda u: 1.0)
        for d, pieces in on_m.items():
            for u, v_ in pieces:
                w_ = col.voxels[u][v_][0]
                if unit_ok(d, u):
                    q_vol[(d, (v_, u))] = w_ * r_q(u)
        qn_vol = dict(qn_sea)                 # whole voxels of the native evidence
        n_sea, q_sea, qn_sea = {}, {}, {}
        row["volumes"] = [float(sum(x.values())) for x in (n_vol, q_vol, qn_vol)]
    totals = [float(sum(x.values())) for x in (n_air, n_sea, q_air, q_sea, qn_air, qn_sea)]
    if g is None and col is None and A.area is None:     # no area cell measure: NaN
        totals[0] = totals[2] = totals[4] = nan
    if col is not None or (g is None and M.area is None):
        totals[1] = totals[3] = totals[5] = nan
    row["areas"] = [totals[0], totals[1], totals[2], totals[3], totals[4], totals[5]]

    def union(kind_, found):
        out: dict = {}
        for (d, key), value in found.items():
            out.setdefault(key, (value, []))[1].append(d)
        return [(kind_, key, value, np.asarray(ds_, np.int64)) for key, (value, ds_) in
                out.items()]

    if col is not None:
        row["union"] = union("air", n_air) + union("vol_n", n_vol) + union("vol_q", q_vol)
    else:
        row["union"] = union("air", n_air) + union("sea_n", n_sea) + union("sea_q", q_sea)
    return row


def _spans(points: list) -> list:
    """Sorted, merged inclusive spans of a list of (lo, hi)."""
    out: list = []
    for lo, hi in sorted(points):
        if out and lo <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def _tracked_search(ctx, side: str, k: int, has_accepted: bool, ends: dict, cache: dict):
    """Search state of a node of a graph with a tracked side: one
    search (`_search_spans`) over the unit-days of its horizon. A node of cell events keeps the
    horizon of a single cell. A tracked node searches the unit-days of its pieces, including
    unknown states of its own side, the end-day units over ``[e + 1, e + S + 1]`` and the
    start-day units over ``[s - S - 1, s - 1]``. It searches from an end only where that
    end day has evidence. Returns the search tuple and the bits of
    ``node_tracked_reason``."""
    own = ctx.A if side == "a" else ctx.M
    other = "m" if side == "a" else "a"
    ev, S = own.ev, ctx.S
    s, e = int(ev.s[k]), int(ev.e[k])
    bits = 0
    if ctx.trk[side] is None:
        cell = int(ev.cell[k])
        units = ctx.units_of[side].get(cell, [])
        spans = {unit: [(s - S - 1, e + S + 1)] for unit, _oc in units}
        own_cell = cell
    else:
        d_, u_, _c, _on = _contrib(ctx, side, k)
        points: dict = {}
        for d, u in zip(d_.tolist(), u_.tolist()):
            points.setdefault(u, []).append((d, d))
        # The precedence windows open only from the units of an end that hold the
        # end condition (a contribution and the presence of the side); the evidence days
        # of every piece stay in the horizon, including days with unknown states on the same side.
        end_units = _units_on(ctx, side, k, e)
        start_units = _units_on(ctx, side, k, s)
        info = ctx.trk[side]
        own_days = info.by_node[k][0]          # intrinsic evidence, units aside
        for u in end_units.tolist():
            points.setdefault(u, []).append((e + 1, e + S + 1))
        for u in start_units.tolist():
            points.setdefault(u, []).append((s - S - 1, s - 1))
        spans = {u: _spans(p) for u, p in points.items()}
        units = [(u, ctx.unit_other[side][u]) for u in sorted(spans)]
        own_cell = None
        if not own_days.size:
            bits |= TR_NO_EVIDENCE             # a node with evidence but no unit: no_support
        if not np.any(own_days == s):
            bits |= TR_NO_START
        if not np.any(own_days == e):
            bits |= TR_NO_END
    parts = [_search_spans(ctx, side, k, unit, oc, spans[unit], ends.get(unit, ()), cache,
                           own_cell) for unit, oc in units]
    required = sum(hi - lo + 1 for p in spans.values() for lo, hi in p)
    seen = ctx.unit_present[other]
    if ctx.trk[other] is not None:
        covered, T = ctx.unit_covered[other], seen.shape[0]
        for unit, _oc in units:
            for lo, hi in spans[unit]:
                a0, a1 = max(lo, ctx.w0, 0), min(hi, ctx.w1, T - 1)
                if a0 <= a1 and bool(np.any(seen[a0:a1 + 1, unit]
                                            & ~covered[a0:a1 + 1, unit])):
                    bits |= TR_PRESENCE
    return _search_finish(ctx, side, k, has_accepted, bool(ends), parts, len(units),
                          required), bits


def _tracked_graph(ctx, sel_a, sel_m, outcomes: dict) -> tuple:
    """Edges and node searches of a graph with a tracked side."""
    pairs = _tracked_pairs(ctx, sel_a, sel_m)
    edges = _EdgeStore(ctx.A.ev.id.size, ctx.M.ev.id.size, tracked=True)
    edges.extend(r for r in (_evaluate_tracked(ctx, ia, im, outcomes) for ia, im in pairs)
                 if r is not None)
    cache: dict = {}
    searched, bits = _NodeSearch(ctx.A.ev.id.size, ctx.M.ev.id.size), {}
    for side, sel in (("a", sel_a), ("m", sel_m)):
        for k in sel.tolist():
            found, bits[(side, k)] = _tracked_search(
                ctx, side, k, bool(edges.accepted[side][k]), edges.ends[side].get(k, {}), cache)
            searched.put(side, k, found)
    return edges, searched, bits, len(pairs)


def _unit_presence(ctx, sel: dict) -> None:
    """Per side, (T, unit) presence in each unit (every qualified cell or the remapped grid
    state) and, on a tracked side, the unit-days where an active node contributes."""
    T = (ctx.A.times.size)
    U = max(ctx.n_units, 1)
    ctx.unit_present, ctx.unit_covered = {}, {}
    for side in ("a", "m"):
        data = ctx.A if side == "a" else ctx.M
        if side == "a" and ctx.grid is not None:
            present = ctx.grid.state == PRESENT
        elif side == "m" and ctx.column is not None:
            present = ctx.column.state == PRESENT
        else:
            cells = ctx.unit_air if side == "a" else ctx.unit_sea
            present = np.zeros((T, U), bool)
            ok = cells >= 0
            present[:, np.flatnonzero(ok)] = data.present[:, cells[ok]]
        ctx.unit_present[side] = present
        if ctx.trk[side] is not None:
            covered = np.zeros((T, U), bool)
            for k in range(ctx.trk[side].member.size):     # every active node, inside W or not
                d_, u_, _c, on = _contrib(ctx, side, k)
                covered[d_[on], u_[on]] = True
            ctx.unit_covered[side] = covered


def _phase_links_tracked(index, edges: _EdgeStore, ctx) -> list:
    """Links of a graph with a tracked side: each concurrence is linked to the phases that
    hold its contact witnesses, crossed by day AND unit, with the number of distinct
    witness days as contribution. Phase relations hold local catalog IDs. The relation columns
    of a link carry the eligibility of the edge itself, based on its lag window."""
    field, status, _relations = index
    out = []
    for k, e in enumerate(edges.order.tolist()):
        row, witnesses = edges.edge(e)
        if row["kind"] != CONCURRENT:
            continue
        days: dict = {}
        for unit, da in zip(witnesses["unit"].tolist(), witnesses["day_a"].tolist()):
            p = int(field[da - ctx.w0, unit])
            if p:
                days.setdefault(p, set()).add(da)
        for p in sorted(days):
            out.append((k, p, len(days[p]), int(status[p]), int(row["in_window"]),
                        row["in_window"] == 1, bool(row["uncertain"])))
    return out


def _relations_without_nodes(index, ctx) -> int:
    """Count phase relations with a parent that provides no evidence to any node on the days
    and units of its phase. A parent on a side of cell events is a node."""
    field, _status, relations = index
    days_of: dict = {}
    for t, u in zip(*np.nonzero(field)):
        days_of.setdefault(int(field[t, u]), []).append((int(t) + ctx.w0, int(u)))
    count = 0
    for p, ida, idm in relations:
        for side, event in (("a", ida), ("m", idm)):
            info = ctx.trk[side]
            if info is None:
                continue
            data = ctx.A if side == "a" else ctx.M
            rows = np.flatnonzero(data.local.id == event)
            if not rows.size:
                count += 1
                break
            r = int(rows[0])
            cell, s, e = int(data.local.cell[r]), int(data.local.s[r]), int(data.local.e[r])
            feeds = {u for u, _oc in ctx.units_of[side].get(cell, ())}
            if not any(s <= d <= e and u in feeds and info.covered[d, cell]
                       for d, u in days_of.get(p, ())):
                count += 1
                break
    return count


# --- the container -----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CouplingGraph:
    """Event-first association graph of an atmospheric and a marine side.

    Build it with `build_coupling_graph`; read a serialized one with ``from_dataset(ds)``. The
    Dataset holds four tables along ``node``, ``edge``, ``witness`` and ``edge_phase``; the
    suffixes ``_a`` and ``_m`` mean the atmospheric and the marine side. Edges are stored as
    (A, M) pairs; the direction of a precedence is in ``edge_association_type``.
    `check_invariants` checks the internal rules; `check_against` rebuilds the graph from its
    sources and compares every table and the scientific metadata. A dataset of a newer MINOR
    schema is read with a warning; its version and its extra fields are kept when it is written
    again, and only the known requirements are checked.
    """

    _dataset: xr.Dataset
    coupling: CouplingSpec
    grid_a: GridSpec
    grid_m: GridSpec
    definition_a: DefinitionSpec
    definition_m: DefinitionSpec
    baseline_a: BaselineSpec
    baseline_m: BaselineSpec
    provenance: Provenance
    analysis_mode: str
    source_mask_run_id_a: str
    source_mask_run_id_m: str
    source_catalog_run_id_a: str
    source_catalog_run_id_m: str
    window_start: str
    window_end: str
    schema_version: str = SCHEMA_VERSIONS["CouplingGraph"]

    @classmethod
    def _make(cls, ds: xr.Dataset, **fields) -> CouplingGraph:
        ds = strip_xhw_attrs(ds)
        ds.attrs = {k: v for k, v in ds.attrs.items() if k not in _FIELD_ATTRS}
        graph = cls(read_only(ds), **fields)
        graph._validate()
        return graph

    @classmethod
    def from_dataset(cls, ds: xr.Dataset, *, copy: bool = False) -> CouplingGraph:
        """Read a dataset produced by `to_dataset` (schema policy, ids and the scalar copies of
        the Specs are enforced)."""
        require(isinstance(ds, xr.Dataset), "expected an xarray.Dataset")
        check_entity(ds, "CouplingGraph")
        ds = integer_days(ds, _DAY_COUNTS)
        for name in (*_FIELD_ATTRS[3:], *_OTHER_ATTRS):
            require(name in ds.attrs, f"serialized attribute {name!r} is missing", SchemaError)
        coupling = CouplingSpec.from_dict(load_attr_json(ds, "xhw_coupling"))
        specs = {}
        for side in ("a", "m"):
            grid = GridSpec.from_dict(load_attr_json(ds, f"xhw_grid_{side}"))
            definition = DefinitionSpec.from_dict(load_attr_json(ds, f"xhw_definition_{side}"))
            baseline = BaselineSpec.from_dict(load_attr_json(ds, f"xhw_baseline_{side}"))
            check_stored_id(ds, f"grid_id_{side}", grid)
            check_stored_id(ds, f"definition_id_{side}", definition)
            check_stored_id(ds, f"baseline_id_{side}", baseline)
            specs[f"grid_{side}"] = grid
            specs[f"definition_{side}"], specs[f"baseline_{side}"] = definition, baseline
        check_stored_id(ds, "coupling_id", coupling)
        provenance = Provenance.from_dict(load_attr_json(ds, "xhw_provenance"))
        require(ds.attrs["graph_run_id"] == provenance.run_id,
                "graph_run_id does not match the serialized provenance", SchemaError)
        return cls._make(
            ds.copy(deep=True) if copy else ds, coupling=coupling, provenance=provenance,
            analysis_mode=ds.attrs["analysis_mode"],
            source_mask_run_id_a=ds.attrs["source_mask_run_id_a"],
            source_mask_run_id_m=ds.attrs["source_mask_run_id_m"],
            source_catalog_run_id_a=ds.attrs["source_catalog_run_id_a"],
            source_catalog_run_id_m=ds.attrs["source_catalog_run_id_m"],
            window_start=ds.attrs["window_start"], window_end=ds.attrs["window_end"],
            schema_version=str(ds.attrs["xhw_schema_version"]), **specs)

    @property
    def dataset(self) -> xr.Dataset:
        return self._dataset.copy(deep=False)

    @property
    def phase_link_status(self) -> str:
        return str(self._dataset.attrs["phase_link_status"])

    @property
    def _tracked_sides(self) -> tuple:
        """Sides given by tracked events (granularity ``object_tracked``)."""
        return tuple(side for side in ("a", "m") if self._dataset.attrs.get(
            f"granularity_{side}") == "object_tracked")

    @property
    def _newer_minor(self) -> bool:
        return parse_version(self.schema_version) != parse_version(
            SCHEMA_VERSIONS["CouplingGraph"])

    def to_dataset(self) -> xr.Dataset:
        """Dataset with the Specs as canonical JSON attributes (NetCDF-ready)."""
        ds = self._dataset.copy(deep=False)
        ds.attrs.update({
            "Conventions": CONVENTIONS, "xhw_schema": "CouplingGraph",
            "xhw_schema_version": self.schema_version,
            "xhw_coupling": self.coupling.to_json(),
            "xhw_grid_a": self.grid_a.to_json(), "xhw_grid_m": self.grid_m.to_json(),
            "xhw_definition_a": self.definition_a.to_json(),
            "xhw_definition_m": self.definition_m.to_json(),
            "xhw_baseline_a": self.baseline_a.to_json(),
            "xhw_baseline_m": self.baseline_m.to_json(),
            "xhw_provenance": self.provenance.to_json(),
            "graph_run_id": self.provenance.run_id,
            "coupling_id": self.coupling.spec_id,
            "grid_id_a": self.grid_a.spec_id, "grid_id_m": self.grid_m.spec_id,
            "definition_id_a": self.definition_a.spec_id,
            "definition_id_m": self.definition_m.spec_id,
            "baseline_id_a": self.baseline_a.spec_id, "baseline_id_m": self.baseline_m.spec_id,
            "source_mask_run_id_a": self.source_mask_run_id_a,
            "source_mask_run_id_m": self.source_mask_run_id_m,
            "source_catalog_run_id_a": self.source_catalog_run_id_a,
            "source_catalog_run_id_m": self.source_catalog_run_id_m,
            "analysis_mode": self.analysis_mode,
            "window_start": self.window_start, "window_end": self.window_end})
        return ds

    def edge_view(self, edge_number: int) -> xr.Dataset:
        """The ``CoupledHeatwave`` of one accepted edge: its edge row, its two nodes, its
        witnesses, its phase links and the ratios derived from the stored numerators and
        denominators (``ratio_*``; NaN when the denominator is zero or the area is missing)."""
        ds = self._dataset
        rows = np.flatnonzero(np.asarray(ds["edge_number"].values) == edge_number)
        require(rows.size == 1, f"edge {edge_number} does not exist")
        k = int(rows[0])
        require(int(ds["edge_status"].values[k]) == 0,
                "only an accepted edge defines a CoupledHeatwave")
        nodes = np.flatnonzero(np.isin(ds["node_number"].values, [
            int(ds["edge_node_a"].values[k]), int(ds["edge_node_m"].values[k])]))
        wit = np.flatnonzero(np.asarray(ds["witness_edge"].values) == edge_number)
        links = np.flatnonzero(np.asarray(ds["edge_phase_edge"].values) == edge_number)
        view = ds.isel({EDGE_DIM: [k], NODE_DIM: nodes, WITNESS_DIM: wit, LINK_DIM: links})

        def ratio(top, bottom):
            t, b = float(ds[top].values[k]), float(ds[bottom].values[k])
            return float("nan") if not np.isfinite(b) or b == 0 else t / b

        for name, top, bottom in _RATIOS:
            view[name] = ((), ratio(top, bottom), {"long_name": f"{top} / {bottom}"})
        view.attrs = {"graph_run_id": self.provenance.run_id, "edge_number": int(edge_number)}
        return view

    # -- validation -----------------------------------------------------------------------

    def _validate(self) -> None:
        """Structure (invariant 1): tables, dimensions, dtypes, codes, units and the scalar
        copies of the Specs."""
        ds = self._dataset
        for dim, cols in _TABLES:
            require(dim in ds.dims, f"invariant 1: dimension {dim!r} is missing", SchemaError)
            for name, kind in cols.items():
                require(name in ds.data_vars and ds[name].dims == (dim,),
                        f"invariant 1: column {name!r} is missing or not along {dim!r}",
                        SchemaError)
                _check_dtype(name, ds[name], kind)
        for side, grid in (("a", self.grid_a), ("m", self.grid_m)):
            shape = json.loads(ds.attrs["location_shape_" + side])
            require(isinstance(shape, list) and len(shape) == len(grid.spatial_dims),
                    f"invariant 1: location_shape_{side} does not match grid_{side}", SchemaError)
            for d in grid.spatial_dims:
                name = f"node_index_{side}_{d}"
                require(name in ds.data_vars and ds[name].dims == (NODE_DIM,)
                        and ds[name].dtype == np.int64,
                        f"invariant 1: {name} must be an int64 column along node", SchemaError)
        for name, (n, meanings) in _CODES.items():
            values = np.asarray(ds[name].values)
            require(bool(np.all((values >= 0) & (values < n))),
                    f"invariant 1: {name} holds an unknown code", SchemaError)
            attrs = ds[name].attrs
            require(attrs.get("flag_meanings") == meanings and np.array_equal(
                np.asarray(attrs.get("flag_values", [])), np.arange(n)),
                f"invariant 1: flag_values/flag_meanings of {name} differ from the schema",
                SchemaError)
        for name, (masks, meanings) in _MASKS.items():
            attrs = ds[name].attrs
            require(attrs.get("flag_meanings") == meanings and np.array_equal(
                np.asarray(attrs.get("flag_masks", [])), masks),
                f"invariant 1: flag_masks/flag_meanings of {name} differ from the schema",
                SchemaError)
        c = self.coupling
        params = dict(c.spatial_params)
        columned = c.spatial_rule == "column_projection"
        gridded = c.spatial_rule == "coupling_grid" or (columned and "grid" in params)
        unit = "km2" if gridded else "m2"
        for name in (*_EDGE_AREAS, *_UNIONS):
            require(name in ds.data_vars and ds[name].attrs.get("units") == f"{unit} day",
                    f"invariant 1: {name} must be in '{unit} day'", SchemaError)
        for name in ("edge_piece_area_a", "edge_cell_area_a", "edge_unit_area"):
            require(ds[name].attrs.get("units") == unit,
                    f"invariant 1: {name} must be in '{unit}'", SchemaError)
        for name, units in (*((n, "m3 day") for n in (*_EDGE_VOLUMES, *_VOLUME_UNIONS)),
                            ("edge_weight_m", "m3"), ("edge_volume_native_m", "m3")):
            require(name in ds.data_vars and ds[name].attrs.get("units") == units,
                    f"invariant 1: {name} must be in '{units}'", SchemaError)
        for name in (*_UNIONS, *_VOLUME_UNIONS):
            require(ds[name].dims == () and ds[name].dtype == np.float64,
                    f"invariant 1: {name} must be a float64 scalar", SchemaError)
        a = ds.attrs
        for name in _COLUMN_ATTRS:
            require((name in a) == columned,
                    f"invariant 1: attribute {name} goes with column_projection only",
                    SchemaError)
        if columned:
            phi = float(params["column_threshold"])
            require(float(a["column_threshold"]) == phi
                    and float(a["column_min_vertical_coverage"]) == float(
                        params["min_vertical_coverage"])
                    and json.loads(a["column_depth_range_m"]) == [
                        float(params["depth_min_m"]), float(params["depth_max_m"])],
                    "invariant 1: column_threshold, column_min_vertical_coverage or "
                    "column_depth_range_m differ from the coupling", SchemaError)
            require(0.0 <= float(a["column_tolerance"]) < phi,
                    "invariant 1: column_tolerance must be in [0, phi)", SchemaError)
            top, bottom = (json.loads(a[n]) for n in ("column_layer_top_m",
                                                      "column_layer_bottom_m"))
            require(len(top) == len(bottom) and all(t < b for t, b in zip(top, bottom)),
                    "invariant 1: the layer edges of the column are not layers", SchemaError)
        for name in _GRID_ATTRS:
            require((name in a) == gridded,
                    f"invariant 1: attribute {name} goes with coupling_grid only", SchemaError)
        if gridded:
            params = dict(c.spatial_params)
            require(a["grid_checksum"] == params["grid"],
                    "invariant 1: grid_checksum must be the grid of the coupling", SchemaError)
            require(float(a["grid_binarization_threshold"]) == float(
                params["binarization_threshold"]),
                "invariant 1: grid_binarization_threshold differs from the coupling", SchemaError)
            require(0.0 <= float(a["grid_tolerance"]) < float(params["binarization_threshold"]),
                    "invariant 1: grid_tolerance must be in [0, theta)", SchemaError)
        copies = {"membership_basis": c.membership_basis, "min_phase_days": c.min_phase_days,
                  "max_separation_days": c.max_separation_days, "day_shift_days": 0,
                  "day_definition_a": self.definition_a.day_definition,
                  "day_definition_m": self.definition_m.day_definition}
        for name, value in copies.items():
            require(_scalar(a.get(name)) == value,
                    f"invariant 1: attribute {name}={a.get(name)!r} differs from the Specs "
                    f"({value!r})", SchemaError)
        check_choice("phase_link_status", a.get("phase_link_status"),
                     ("not_evaluated", "evaluated"))
        check_choice("time_matching", a.get("time_matching"), ("exact", "date"))
        require(c.spatial_rule != "same_support" or a.get("time_matching") == "exact",
                "invariant 1: same_support needs time_matching='exact'", SchemaError)
        for side, definition in (("a", self.definition_a), ("m", self.definition_m)):
            require(a.get(f"phenomenon_{side}") == definition.phenomenon,
                    f"invariant 1: phenomenon_{side} differs from definition_{side}", SchemaError)
            granularity = a.get(f"granularity_{side}")
            require(granularity in ("point_temporal", "object_tracked"),
                    f"invariant 1: granularity_{side} must be point_temporal or object_tracked",
                    SchemaError)
            tracked_side = granularity == "object_tracked"
            for name in _TRACKED_SIDE_ATTRS:
                require((f"{name}_{side}" in a) == tracked_side,
                        f"invariant 1: attribute {name}_{side} goes with a tracked side only",
                        SchemaError)
        tracked = self._tracked_sides != ()
        evaluated = a.get("phase_link_status") == "evaluated"
        require((_RELATIONS_WITHOUT_NODES in a) == (tracked and evaluated),
                f"invariant 1: attribute {_RELATIONS_WITHOUT_NODES} goes with a tracked side "
                "linked to a phase product", SchemaError)
        for dim, cols in _TRACKED_TABLES:
            for name, kind in cols.items():
                require((name in ds.data_vars) == tracked,
                        f"invariant 1: column {name!r} goes with a tracked side only",
                        SchemaError)
                if tracked:
                    require(ds[name].dims == (dim,),
                            f"invariant 1: column {name!r} is not along {dim!r}", SchemaError)
                    _check_dtype(name, ds[name], kind)
        if tracked:
            attrs_ = ds["node_tracked_reason"].attrs
            require(attrs_.get("flag_meanings") == TRACKED_REASON_MEANINGS and np.array_equal(
                np.asarray(attrs_.get("flag_masks", [])), [1, 2, 4, 8]),
                "invariant 1: flag_masks/flag_meanings of node_tracked_reason differ from the "
                "schema", SchemaError)
        require((c.spatial_rule == "coastal_pairs") == ("pairs_schema_version" in a),
                "invariant 1: pairs_schema_version goes with the pairs checksum", SchemaError)
        require((c.spatial_rule == "coastal_pairs") == ("pairs_checksum" in a)
                and (c.spatial_rule != "coastal_pairs"
                     or a["pairs_checksum"] == dict(c.spatial_params)["pairs_table"]),
                "invariant 1: pairs_checksum must be the pairs_table of the coupling",
                SchemaError)
        for side in ("a", "m"):
            for edge in ("start", "end"):
                require(f"source_window_{edge}_{side}" in a,
                        f"invariant 1: source_window_{edge}_{side} is missing", SchemaError)
        require(_stamp(a["source_window_start_a"]) <= _stamp(self.window_start)
                <= _stamp(self.window_end) <= _stamp(a["source_window_end_a"]),
                "invariant 1: the window is not inside the atmospheric source window",
                SchemaError)
        monitoring = self.analysis_mode == "monitoring"
        require(("analysis_cutoff" in a) == monitoring
                and (not monitoring or a["analysis_cutoff"] == a["source_window_end_a"]),
                "invariant 1: analysis_cutoff is the last source day in monitoring only",
                SchemaError)
        check_serializable_attrs("CouplingGraph", a)

    def check_invariants(self) -> None:
        """Check invariants 2-14 of the four tables."""
        problems: list[str] = []

        def check(ok, number: int, text: str) -> None:
            if not bool(np.all(ok)):
                problems.append(f"invariant {number}: {text}")

        v = {name: np.asarray(self._dataset[name].values) for name in self._dataset.data_vars}
        _check_nodes(self, v, check)
        if _check_edges(self, v, check):        # the rest needs valid node references
            _check_witnesses(self, v, check)
            _check_links(self, v, check)
            if self._tracked_sides:
                _check_tracked(self, v, check)
        if problems:
            raise InvariantError("; ".join(dict.fromkeys(problems)))

    def check_against(self, ahw, mhw, *, pairs: PairsTable | None = None,
                      overlap: OverlapTable | None = None,
                      phases: CompoundPhase | None = None,
                      max_working_bytes: int = 4294967296,
                      tile_cells: int | None = None) -> None:
        """Rebuild the graph from its sources and compare every table and the scientific
        metadata. This check verifies whether a day
        was really active or an unmatched search was evaluable. Loads both masks, as the build
        does; `max_working_bytes` is the budget of that rebuild (default: the one of the
        constructor) and `tile_cells` its bands in ``coupling_grid`` (the result does not
        depend on them; default: one band)."""
        def fail(text):
            raise InvariantError(f"invariant 15: {text}")

        self.check_invariants()                  # valid references before any indexing

        basis = self.coupling.membership_basis
        mask_a, cat_a, trk_a = _check_side("ahw", ahw, basis)
        mask_m, cat_m, trk_m = _check_side(
            "mhw", mhw, basis, volume=self.coupling.spatial_rule == "column_projection")
        for side, trk in (("a", trk_a), ("m", trk_m)):
            if (trk is not None) != (side in self._tracked_sides):
                fail(f"side {side} must be given as it was built (tracked or by cells)")
            if trk is not None:
                # the members come from the lineage: it must be the one of its objects
                trk.lineage.check_against(trk.objects)
        expected = {"source_mask_run_id_a": mask_a.provenance.run_id,
                    "source_mask_run_id_m": mask_m.provenance.run_id,
                    "source_catalog_run_id_a": cat_a.provenance.run_id,
                    "source_catalog_run_id_m": cat_m.provenance.run_id,
                    "grid_a": mask_a.grid, "grid_m": mask_m.grid,
                    "definition_a": mask_a.definition, "definition_m": mask_m.definition,
                    "baseline_a": mask_a.baseline, "baseline_m": mask_m.baseline,
                    "analysis_mode": cat_a.analysis_mode}
        for name, got in expected.items():
            if getattr(self, name) != got:
                fail(f"{name} differs from the source")
        attrs = self._dataset.attrs
        if pairs is not None and pairs.checksum != attrs.get("pairs_checksum"):
            fail("the pairs table is not the one of the graph")
        if overlap is not None and overlap.checksum != attrs.get("grid_checksum"):
            fail("the overlap table is not the one of the graph")
        if (phases is None) != (self.phase_link_status == "not_evaluated"):
            fail("the phase product must be given exactly when the graph was linked to one")
        if phases is not None:
            for name, got in (("source_phase_run_id", phases.provenance.run_id),
                              ("source_phase_coupling_id", phases.coupling.spec_id),
                              ("source_phase_schema_version", phases.schema_version)):
                if attrs.get(name) != got:
                    fail(f"{name} differs from the phase product given ({got!r})")
        # the witnesses of a tracked node are checked by the rebuild (it has no cell)
        if pairs is not None and not self._tracked_sides:
            _check_witness_pairs(self._dataset, pairs)
        if overlap is not None and "a" not in self._tracked_sides:
            _check_witness_pieces(self._dataset, overlap, mask_a)
        times = mask_a.dataset[mask_a.grid.time_dim].values.astype("datetime64[ns]")
        window = tuple(_stamp(w) for w in (self.window_start, self.window_end))
        for name, stamp in zip(("window_start", "window_end"), window):
            if not bool(np.any(times == stamp)):
                fail(f"{name} {stamp} is not a day of the atmospheric source axis")
        if window[0] > window[1]:
            fail("window_start is after window_end")
        with held_warnings() as held:  # the rebuild's warnings, each given once below
            again = build_coupling_graph(
                ahw, mhw, self.coupling, window=window, pairs=pairs, phases=phases,
                overlap=overlap,
                tolerance=(float(attrs["column_tolerance"]) if "column_tolerance" in attrs
                           else float(attrs["grid_tolerance"]) if "grid_tolerance" in attrs
                           else None),
                time_matching=attrs["time_matching"],
                on_day_definition_mismatch=attrs["on_day_definition_mismatch"],
                provenance=self.provenance, max_working_bytes=max_working_bytes,
                tile_cells=tile_cells)
        warn_once(held, stacklevel=2)
        mine, theirs = self._dataset, again._dataset
        names = set(theirs.data_vars) if self._newer_minor else (
            set(mine.data_vars) | set(theirs.data_vars))
        for name in sorted(names):
            if name not in mine or name not in theirs or not _same_column(mine[name],
                                                                          theirs[name]):
                fail(f"{name} differs from the graph rebuilt from the sources")
        tracked_attrs = [f"{name}_{side}" for side in self._tracked_sides
                         for name in _TRACKED_SIDE_ATTRS]
        if self._tracked_sides:
            tracked_attrs.append(_RELATIONS_WITHOUT_NODES)
        for name in (*_SCIENCE_ATTRS, *tracked_attrs):
            if _scalar(mine.attrs.get(name)) != _scalar(theirs.attrs.get(name)):
                fail(f"attribute {name} differs from the graph rebuilt from the sources")
        if phases is not None and self.coupling.spatial_rule in (
                "coupling_grid", "column_projection") and not self._tracked_sides:
            _check_phase_days(mine, phases)  # link by local event IDs


def _check_phase_days(ds: xr.Dataset, phases: CompoundPhase) -> None:
    """In the grid the contribution of an edge to a phase is the number of days of the
    phase on which both parents are active together, as counted by the phase relation."""
    pds = phases.dataset
    concurrent = {(int(p), int(a), int(m)): int(c) for p, a, m, c in zip(
        pds["relation_phase"].values, pds["relation_event_id_a"].values,
        pds["relation_event_id_m"].values, pds["relation_concurrent_days"].values)}
    ids = dict(zip(ds["node_number"].values.tolist(), ds["node_event_id"].values.tolist()))
    for k, (edge, number, days) in enumerate(zip(
            ds["edge_phase_edge"].values.tolist(), ds["edge_phase_number"].values.tolist(),
            ds["edge_phase_contribution_days"].values.tolist())):
        key = (number, ids[int(ds["edge_node_a"].values[edge - 1])],
               ids[int(ds["edge_node_m"].values[edge - 1])])
        require(concurrent.get(key) == days,
                f"invariant 15: phase link {k} (edge {edge}, phase {number}) contributes {days} "
                f"days, the phase relation counts {concurrent.get(key)}", InvariantError)


def _check_witness_pieces(ds: xr.Dataset, overlap: OverlapTable, mask_a) -> None:
    """In coupling_grid, the unit of every witness is a target cell with an in-domain piece of
    the source cell of its atmospheric parent (invariant 9 against the table)."""
    tab = overlap.dataset
    dims = overlap.source_dims
    shape = tuple(int(mask_a.dataset.sizes[d]) for d in dims)
    src = np.ravel_multi_index(tuple(tab[f"piece_src_{index_var(d)}"].values for d in dims),
                               shape) if overlap.n_pieces else np.zeros(0, np.int64)
    inside = np.asarray(tab["piece_in_domain"].values).astype(bool)
    fed = set(zip(src[inside].tolist(), overlap.cell_ids()[inside].tolist()))
    numbers = {int(n): k for k, n in enumerate(ds["node_number"].values.tolist())}
    for row, (edge, unit) in enumerate(zip(ds["witness_edge"].values.tolist(),
                                           ds["witness_unit"].values.tolist())):
        node = numbers[int(ds["edge_node_a"].values[edge - 1])]
        cell = int(np.ravel_multi_index(
            tuple(int(ds[f"node_index_a_{d}"].values[node]) for d in dims), shape))
        require((cell, unit) in fed, f"invariant 9: witness row {row} (edge {edge}) lies in unit "
                f"{unit}, which has no piece of the source cell of its parent", InvariantError)


def _check_witness_pairs(ds: xr.Dataset, pairs: PairsTable) -> None:
    """In coastal_pairs, the unit of every witness is a pair whose land and sea cells are the
    cells of the two parents of its edge (invariant 9 against the table)."""
    tab = pairs.dataset
    numbers = {int(n): k for k, n in enumerate(ds["node_number"].values.tolist())}
    for row, (edge, unit) in enumerate(zip(ds["witness_edge"].values.tolist(),
                                           ds["witness_unit"].values.tolist())):
        k = edge - 1
        ok = 0 <= unit < pairs.n_pairs
        for side, kind, dims in (("a", "land", pairs.land_dims), ("m", "sea", pairs.sea_dims)):
            if not ok:
                break
            node = numbers[int(ds[f"edge_node_{side}"].values[k])]
            ok = all(int(ds[f"node_index_{side}_{d}"].values[node])
                     == int(tab[f"pair_{kind}_{index_var(d)}"].values[unit]) for d in dims)
        require(ok, f"invariant 9: witness row {row} (edge {edge}) lies in unit {unit}, which is "
                "not the pair of the cells of its parents", InvariantError)


# --- invariants ------------------------------------------------------------------------------


def _scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


def _stamp(text) -> np.datetime64:
    return np.datetime64(str(text), "ns")


def _check_dtype(name: str, da: xr.DataArray, kind: str) -> None:
    dtype = da.dtype
    if kind == "U":
        ok = dtype.kind == "U" or (dtype.kind == "O" and all(
            isinstance(x, str) for x in np.asarray(da.values).ravel()))
    elif kind == "M8":
        ok = dtype.kind == "M"
    else:
        ok = dtype == np.dtype(kind)
    require(ok, f"invariant 1: column {name!r} has dtype {dtype} (or non-text values), expected "
            f"{kind}", SchemaError)


def _same_column(a: xr.DataArray, b: xr.DataArray) -> bool:
    x, y = np.asarray(a.values), np.asarray(b.values)
    if x.shape != y.shape:
        return False
    if x.dtype.kind in "UO" or y.dtype.kind in "UO":
        return x.dtype.kind in "UO" and y.dtype.kind in "UO" and [str(e) for e in x.ravel()] == [
            str(e) for e in y.ravel()]
    if x.dtype.kind != y.dtype.kind:
        return False
    return bool(np.array_equal(x, y, equal_nan=x.dtype.kind == "f"))


def _days(stamps: np.ndarray) -> np.ndarray:
    return stamps.astype("datetime64[D]").astype(np.int64)


def _row_blocks(n: int):
    """Slices of `_CHECK_BLOCK` rows: the checks of the large tables never hold more at once."""
    return (slice(i, min(i + _CHECK_BLOCK, n)) for i in range(0, n, _CHECK_BLOCK))


def _refer_to_edges(edge: np.ndarray, n_edges: int) -> bool:
    return edge.size == 0 or bool(edge.min() >= 1 and edge.max() <= n_edges)


def _edge_blocks(edge: np.ndarray, n_edges: int):
    """(rows, first edge, stop edge), zero-based, with every row of each edge in one block and in
    table order, also if the table is not sorted: what is counted or summed per edge does not
    depend on the block. An edge longer than `_CHECK_BLOCK` is a block of its own. Only a table
    out of order, which is already an error, needs an index of all its rows."""
    in_order = all(np.all(edge[b.start + 1:b.stop + 1] >= edge[b.start:b.stop])
                   for b in _row_blocks(edge.size - 1))
    order = None if in_order else np.argsort(edge, kind="stable")
    ends = np.cumsum(np.bincount(edge, minlength=n_edges + 1)[1:])
    row = first = 0
    while row < edge.size:
        stop = max(int(np.searchsorted(ends, row + _CHECK_BLOCK, side="right")), first + 1)
        end = int(ends[stop - 1])
        if end > row:
            yield slice(row, end) if order is None else order[row:end], first, stop
        row, first = end, stop


def _distinct(edge: np.ndarray, value: np.ndarray) -> tuple:
    """Distinct (edge, value) of a block that is not empty: the order that groups the rows, the
    first row of each group in that order, and the edge of each group."""
    order = np.lexsort((value, edge))
    e, x = edge[order], value[order]
    first = np.flatnonzero(np.concatenate(([True], (e[1:] != e[:-1]) | (x[1:] != x[:-1]))))
    return order, first, e[first]


def _strictly_increasing(*columns) -> bool:
    """Rows unique and sorted by the columns, in that order (stamps compared by day)."""
    n = columns[0].size
    for i in range(0, n - 1, _CHECK_BLOCK):
        stop = min(i + _CHECK_BLOCK, n - 1)
        greater, equal = np.zeros(stop - i, bool), np.ones(stop - i, bool)
        for column in columns:
            x = column[i:stop + 1]                  # one row shared with the next block
            x = _days(x) if x.dtype.kind == "M" else x
            greater |= equal & (x[1:] > x[:-1])
            equal &= x[1:] == x[:-1]
        if not greater.all():
            return False
    return True


def _node_rows(numbers: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Row of each wanted node number, -1 if missing (the last row if a number is repeated)."""
    if numbers.size == 0:
        return np.full(wanted.size, -1, np.int64)
    order = np.argsort(numbers, kind="stable")
    ranked = numbers[order]
    at = np.searchsorted(ranked, wanted, side="right") - 1
    return np.where((at >= 0) & (ranked[at] == wanted), order[at], -1)


def _window_days(g: CouplingGraph) -> tuple[int, int]:
    return tuple(int(_days(np.array([_stamp(w)]))[0]) for w in (g.window_start, g.window_end))


def _check_nodes(g: CouplingGraph, v: dict, check) -> None:
    attrs = g._dataset.attrs
    n = v["node_number"].size
    check(v["node_number"] == np.arange(1, n + 1), 2, "node numbers are not 1..N")
    run = np.unique(v["node_catalog_run_id"].astype(str), return_inverse=True)[1]
    order = np.lexsort((v["node_event_id"], run, v["node_side"]))
    check(_strictly_increasing(v["node_side"][order], run[order], v["node_event_id"][order]), 2,
          "duplicate node keys (side, catalog run, event id)")
    runs_ = np.where(v["node_side"] == 0, g.source_catalog_run_id_a, g.source_catalog_run_id_m)
    check(v["node_catalog_run_id"].astype(str) == runs_, 2,
          "a node catalog run id is not the one of its side")
    for side, code, grid in (("a", 0, g.grid_a), ("m", 1, g.grid_m)):
        shape = json.loads(attrs[f"location_shape_{side}"])
        own = v["node_side"] == code
        for d, size in zip(grid.spatial_dims, shape):
            idx = v[f"node_index_{side}_{d}"]
            if side in g._tracked_sides:
                check(np.all(idx == -1), 2, f"node_index_{side}_{d} must be -1: a tracked node "
                      "has no cell")
                continue
            bad = v["node_number"][own & ((idx < 0) | (idx >= size))]
            check(bad.size == 0, 2, f"node_index_{side}_{d} must be in [0, {size}) on its side "
                  f"(nodes {bad[:5].tolist()})")
            check(np.all(idx[~own] == -1), 2, f"node_index_{side}_{d} must be -1 on the other side")
    start, end = _days(v["node_start"]), _days(v["node_end"])
    check(start <= end, 3, "node start after node end")
    w0, w1 = _window_days(g)
    check((start <= w1) & (end >= w0), 3, "a node does not intersect the window")
    left, right = v["node_left_censored"], v["node_right_censored"]
    reason = v["node_censor_reason"].astype(np.int64)
    check((reason & ~np.int64(7)) == 0, 3, "censor_reason holds a bit not allowed for cell events")
    check((left | right) == (reason != 0), 3, "censored flags differ from censor_reason")
    check(~left | ((reason & 5) != 0), 3, "a left censoring needs window_start or missing_data")
    check(~right | ((reason & 6) != 0), 3, "a right censoring needs window_end or missing_data")
    for side, code in (("a", 0), ("m", 1)):
        mine = v["node_side"] == code
        s0 = _days(np.array([_stamp(attrs[f"source_window_start_{side}"])]))[0]
        s1 = _days(np.array([_stamp(attrs[f"source_window_end_{side}"])]))[0]
        check(~mine | ((reason & 1) == 0) | (left & (start == s0)), 3,
              f"window_start censoring of side {side} needs the start of its source")
        check(~mine | ((reason & 2) == 0) | (right & (end == s1)), 3,
              f"window_end censoring of side {side} needs the end of its source")
        check(~mine | ((start >= s0) & (end <= s1)), 3, f"a node of side {side} leaves its source")
    check(v["node_clipped_before_days"] == np.maximum(0, np.minimum(end, w0 - 1) - start + 1), 3,
          "node_clipped_before_days is not the observed part before W")
    check(v["node_clipped_after_days"] == np.maximum(0, end - np.maximum(start, w1 + 1) + 1), 3,
          "node_clipped_after_days is not the observed part after W")
    _check_search(g, v, check, start, end, left, right, reason)


def _check_search(g, v, check, start, end, left, right, reason) -> None:
    """Invariant 12: search status, reasons and counters of every node."""
    attrs = g._dataset.attrs
    status, why = v["node_search_status"], v["node_search_reason"].astype(np.int64)
    n_edges = v["edge_number"].size
    accepted = v["edge_status"] == 0 if n_edges else np.zeros(0, bool)

    def ends_of(edges):
        return (np.isin(v["node_number"], v["edge_node_a"][edges])
                | np.isin(v["node_number"], v["edge_node_m"][edges]))

    has = ends_of(accepted)
    check((status == S_ACCEPTED) == has, 12, "accepted search status differs from the edges")
    counters = {name: v[f"node_search_{name}_days"] for name in
                ("evaluable", "unknown", "pending", "uncovered")}
    for name, values in counters.items():
        check(values >= 0, 12, f"node_search_{name}_days is negative")
    units = v["node_n_units"]
    check(units >= 0, 12, "node_n_units is negative")
    S = int(attrs["max_separation_days"])
    tracked = np.isin(v["node_side"], [0 if s_ == "a" else 1 for s_ in g._tracked_sides])
    same = np.zeros(units.size, bool)
    for b in _row_blocks(units.size):
        horizon = (end[b] - start[b]).astype(object) + (2 * S + 3)     # Python ints: no overflow
        same[b] = (v["node_search_required_days"][b].astype(object)
                   == horizon * units[b].astype(object))
    check(same | tracked, 12, "node_search_required_days != horizon length x units")
    check(sum(counters.values()) == v["node_search_required_days"], 12,
          "search day counters do not add up")
    check(((why & R_NO_SUPPORT) != 0) == (units == 0), 12, "no_support must mean no unit")
    check((counters["unknown"] == 0) | ((why & (R_UNKNOWN_DAY | R_CONTEXT)) != 0), 12,
          "unknown days without unknown_day or qualification_context")
    check((counters["pending"] == 0) | ((why & (R_CANDIDATE | R_CENSORED)) != 0), 12,
          "pending days without a candidate or a pending end")
    check((counters["uncovered"] == 0) | ((why & (R_WINDOW_LIMIT | R_SOURCE_LIMIT | R_CUTOFF))
                                         != 0), 12, "uncovered days without a limit")
    monitoring = g.analysis_mode == "monitoring"
    reaches_cut = _stamp(g.window_end) == _stamp(attrs["source_window_end_a"])
    own_future = (right & ~left & monitoring & reaches_cut & ((reason & WINDOW_END_BIT) != 0))
    own_open = left | right
    undetermined = (((why & (R_NO_SUPPORT | R_UNKNOWN_DAY | R_WINDOW_LIMIT | R_SOURCE_LIMIT
                             | R_CONTEXT)) != 0) | (counters["unknown"] > 0)
                    | (own_open & ~own_future))
    pending = (~v["node_qualified"] | ends_of(~accepted)
               | (counters["pending"] > 0) | ((why & (R_CANDIDATE | R_CUTOFF)) != 0)
               | own_future)
    expected = np.where(undetermined, S_UNDETERMINED,
                        np.where(pending, S_PENDING, S_KNOWN_UNMATCHED))
    check(has | (status == expected), 12,
          "the search status does not follow its reasons and counters (undetermined prevails "
           "over pending)")
    check((status == S_KNOWN_UNMATCHED) == ((why & R_COMPLETE) != 0), 12,
          "complete_no_match if and only if known_unmatched")


def _feasible_subtypes(sa, ea, sm, em, la, ra, lm, rm) -> set:
    """Classes reachable when every censored end may move without limit (the bounded slack of
    the build may narrow them; only the sources can tell)."""
    def signs(lo_open, hi_open, diff):
        lo = -np.inf if lo_open else diff
        hi = np.inf if hi_open else diff
        return {s for s in (-1, 0, 1) if (s < 0 and lo < 0) or (s == 0 and lo <= 0 <= hi)
                or (s > 0 and hi > 0)}

    starts = signs(la, lm, sa - sm)          # a censored start of A may be earlier
    ends = signs(rm, ra, ea - em)            # a censored end of M may be later
    return {_class(x, y) for x in starts for y in ends}


def _check_edges(g: CouplingGraph, v: dict, check) -> bool:
    """Invariants 4-8, 10 and 11; returns False when an edge refers to a missing node."""
    n_edges = v["edge_number"].size
    check(v["edge_number"] == np.arange(1, n_edges + 1), 4, "edge numbers are not 1..E")
    ia = _node_rows(v["node_number"], v["edge_node_a"])
    im = _node_rows(v["node_number"], v["edge_node_m"])
    bad = np.flatnonzero((ia < 0) | (im < 0))
    if bad.size:
        missing = sorted(set(v["edge_node_a"][bad].tolist()) | set(v["edge_node_m"][bad].tolist()))
        check(False, 4, f"edges {(bad + 1).tolist()} refer to missing nodes {missing}")
        return False
    check((v["node_side"][ia] == 0) & (v["node_side"][im] == 1), 4,
          "edge_node_a must be atmospheric and edge_node_m marine")
    check(_strictly_increasing(v["edge_node_a"], v["edge_node_m"]), 4,
          "edges are not unique pairs sorted by (node_a, node_m)")
    accepted = v["edge_status"] == 0
    check(v["node_qualified"][ia] & v["node_qualified"][im], 4,
          "an edge (accepted or pending) has an unqualified parent")
    sa, ea = _days(v["node_start"][ia]), _days(v["node_end"][ia])
    sm, em = _days(v["node_start"][im]), _days(v["node_end"][im])
    la, ra = v["node_left_censored"][ia], v["node_right_censored"][ia]
    lm, rm = v["node_left_censored"][im], v["node_right_censored"][im]
    check(v["edge_lag_start_days"] == sm - sa, 5, "lag != start_M - start_A")
    check(v["edge_lag_uncertain"] == (la | lm), 5, "lag_uncertain != a censored start")
    low, high = g.coupling.lag_window_days
    lag = v["edge_lag_start_days"]
    code = np.where(la | lm, 2, ((lag >= low) & (lag <= high)).astype(np.int64))
    check(v["edge_lag_in_window"] == code, 5, "lag_in_window is not reproducible")
    kind = v["edge_association_type"]
    conc = kind == CONCURRENT
    check(~conc | ((v["edge_contact_days"] > 0) & (np.maximum(sa, sm) <= np.minimum(ea, em))
                   & (v["edge_separation_days"] == -1) & (v["edge_temporal_subtype"] > 0)), 6,
          "a concurrence needs contact days, intersecting intervals, separation -1 and a "
          "subtype")
    for k in np.flatnonzero(conc):
        feasible = _feasible_subtypes(sa[k], ea[k], sm[k], em[k], la[k], ra[k], lm[k], rm[k])
        allowed = feasible if len(feasible) == 1 else feasible | {SUB_UNDETERMINED}
        check(int(v["edge_temporal_subtype"][k]) in allowed, 6,
              f"edge {k + 1}: the subtype is not reachable from its known ends")
    first_end = np.where(kind == A_PRECEDES_M, ea, em)
    second_start = np.where(kind == A_PRECEDES_M, sm, sa)
    sep = v["edge_separation_days"]
    S = int(g.coupling.max_separation_days)
    check(conc | ((v["edge_temporal_subtype"] == 0) & (v["edge_contact_days"] == 0)
                  & (v["edge_interval_intersection_days"] == 0)
                  & (sep == second_start - first_end - 1) & (sep >= 0)), 7,
          "a precedence needs no subtype, no contact, i = 0 and the separation of its ends")
    check(conc | ~accepted | (sep <= S), 7, "an accepted precedence exceeds max_separation_days")
    first_right = np.where(kind == A_PRECEDES_M, ra, rm)
    second_left = np.where(kind == A_PRECEDES_M, lm, la)
    bits = np.where(first_right, P_FIRST_END, 0) | np.where(second_left, P_SECOND_START, 0)
    check(np.where(conc, 0, bits) == v["edge_pending_reason"], 8,
          "pending reason differs from the censored decisive ends")
    check(accepted == (v["edge_pending_reason"] == 0), 8, "pending status differs from reasons")
    check(v["edge_extent_provisional"] == (la | ra | lm | rm), 8,
          "extent_provisional differs from the censored ends")
    check(v["edge_n_witnesses"] >= 1, 9, "every edge needs at least one witness")
    _check_constants(g, v, check)
    _check_counts(g, v, check, (sa, ea, sm, em))
    for x in ("a", "m"):
        num, den, nat = (v[f"edge_area_time_{k}_{x}"] for k in ("numerator", "denominator",
                                                                "native"))
        nan = np.isnan(num)
        check((nan == np.isnan(den)) & (nan == np.isnan(nat)), 11,
              f"area columns of side {x} are NaN together or not at all")
        # a relative slack only: Q sums the areas of the pieces of a cell and Q native takes the
        # whole cell, so with full coverage they may differ in the last bit. Absolute slack
        # would accept a positive Q with a zero Q native on tiny areas.
        check(nan | ((num >= 0) & (num <= den * (1 + 1e-12)) & (den <= nat * (1 + 1e-12))), 11,
              f"0 <= N <= Q <= Q native fails on side {x}")
    return True


def n_d_all(v) -> np.ndarray:
    return v["edge_contact_days_joint_valid"]


def _check_constants(g, v, check) -> None:
    """Invariant 11 with the constants of the edge: piece <= whole cell; in the grid a piece
    of positive area inside its unit; N and Q reproduced from the constants and the counts; the
    totals deduplicated, never above the sum of the edges."""
    piece, cell, unit = v["edge_piece_area_a"], v["edge_cell_area_a"], v["edge_unit_area"]
    known = ~np.isnan(piece)
    check(~known | (piece <= cell), 11, "edge_piece_area_a exceeds edge_cell_area_a")
    columned = g.coupling.spatial_rule == "column_projection"
    w, whole = v["edge_weight_m"], v["edge_volume_native_m"]
    volumes = [v[n] for n in _EDGE_VOLUMES]
    if g._tracked_sides:
        # a pair may hold several units; the measures are in the witnesses
        check(np.isnan(piece) & np.isnan(cell) & np.isnan(unit) & np.isnan(w) & np.isnan(whole),
              11, "the constants of an edge are NaN with a tracked end")
        num, den, nat = volumes
        if columned:
            for name in ("edge_area_time_numerator_m", "edge_area_time_denominator_m",
                         "edge_area_time_native_m"):
                check(np.isnan(v[name]), 11, f"{name} is NaN in a column (area and volume "
                      "are never mixed)")
            check((num >= 0) & (num <= den * (1 + 1e-12) + 1e-9)
                  & (den <= nat * (1 + 1e-12) + 1e-9), 11,
                  "0 <= N <= Q <= Q native (volume) fails")
        else:
            for name, values in zip(_EDGE_VOLUMES, volumes):
                check(np.isnan(values), 11, f"{name} is NaN outside a column")
        _check_unions(v, check)
        return
    if columned:
        check(~np.isnan(w) & (w > 0) & (w <= whole * (1 + 1e-12)), 11,
              "the voxel weight must be in (0, whole voxel volume] (effective thickness)")
        for name in ("edge_area_time_numerator_m", "edge_area_time_denominator_m",
                     "edge_area_time_native_m"):
            check(np.isnan(v[name]), 11, f"{name} is NaN in a column (area and volume are "
                  "never mixed)")
        num, den, nat = volumes
        check((num >= 0) & (num <= den * (1 + 1e-12) + 1e-9)
              & (den <= nat * (1 + 1e-12) + 1e-9), 11, "0 <= N <= Q <= Q native (volume) fails")
        check(num <= w * n_d_all(v) * (1 + 1e-12) + 1e-9, 11,
              "edge_volume_time_numerator_m exceeds weight x contact days with joint validity")
        if "grid" not in dict(g.coupling.spatial_params):
            check(np.isclose(num, w * v["edge_contact_days_joint_valid"], rtol=1e-12, atol=0)
                  & np.isclose(den, w * v["edge_active_days_m_joint_valid"], rtol=1e-12, atol=0),
                  11, "volume N and Q != weight x days with joint validity on a common grid")
    else:
        check(np.isnan(w) & np.isnan(whole), 11, "the voxel constants are NaN outside a column")
        for name, values in zip(_EDGE_VOLUMES, volumes):
            check(np.isnan(values), 11, f"{name} is NaN outside a column")
    gridded = g.coupling.spatial_rule == "coupling_grid"
    if gridded:
        check(known & (piece > 0) & (piece <= unit * (1 + 1e-12)), 11,
              "a grid edge needs a piece of positive area inside its unit")
    n_d = v["edge_contact_days_joint_valid"]

    def close(x, y):
        return np.isclose(x, y, rtol=1e-12, atol=0.0) | (np.isnan(x) & np.isnan(y))

    check(close(v["edge_area_time_numerator_a"], piece * n_d), 11,
          "edge_area_time_numerator_a != piece x contact days with joint validity")
    check(close(v["edge_area_time_denominator_a"],
                piece * v["edge_active_days_a_joint_valid"]), 11,
          "edge_area_time_denominator_a != piece x active days with joint validity")
    if gridded:
        check(close(v["edge_area_time_numerator_m"], piece * n_d), 11,
              "edge_area_time_numerator_m != shared piece x contact days with joint validity")
        check(close(v["edge_area_time_denominator_m"],
                    unit * v["edge_active_days_m_joint_valid"]), 11,
              "edge_area_time_denominator_m != E_j x active days with joint validity")
    _check_unions(v, check)


def _check_unions(v, check) -> None:
    for name, column in zip((*_UNIONS, *_VOLUME_UNIONS), (
            "edge_area_time_numerator_a", "edge_area_time_numerator_m",
            "edge_area_time_denominator_m", "edge_volume_time_numerator_m",
            "edge_volume_time_denominator_m")):
        total = float(v[name])
        sums = v[column][~np.isnan(v[column])]
        check(np.isnan(total) or (0 <= total <= float(sums.sum()) * (1 + 1e-12) + 1e-9), 11,
              f"{name} must be in [0, sum of the edges] (deduplicated)")


def _check_tracked(g: CouplingGraph, v: dict, check) -> None:
    """Invariant 16: the evidence counters, open days and reasons of the tracked
    nodes, the units of each edge and the measures of its witnesses."""
    attrs = g._dataset.attrs
    tracked = np.isin(v["node_side"], [0 if s_ == "a" else 1 for s_ in g._tracked_sides])
    member, morph, unq = (v[f"node_{n}_cell_days"] for n in ("member", "morphology",
                                                               "unqualified"))
    bridged, o_left, o_right = (v["node_bridged_days"], v["node_open_days_left"],
                                v["node_open_days_right"])
    for name, values in (("member", member), ("morphology", morph), ("unqualified", unq),
                         ("bridged", bridged), ("open_days_left", o_left),
                         ("open_days_right", o_right)):
        check(np.where(tracked, values >= 0, values == -1), 16,
              f"{name} must be >= 0 on a tracked node and -1 on a node of cell events")
    check(~tracked | (morph + unq <= member), 16, "morphology + unqualified exceed the members")
    start, end = _days(v["node_start"]), _days(v["node_end"])
    check(~tracked | (bridged <= end - start), 16, "bridged days exceed the duration")
    reason = v["node_censor_reason"].astype(np.int64)
    left, right = v["node_left_censored"], v["node_right_censored"]
    for side in g._tracked_sides:
        mine = tracked & (v["node_side"] == (0 if side == "a" else 1))
        s0 = _days(np.array([_stamp(attrs[f"source_window_start_{side}"])]))[0]
        s1 = _days(np.array([_stamp(attrs[f"source_window_end_{side}"])]))[0]
        check(~mine | (left == ((start == s0) | (o_left > 0))), 16,
              "left censoring of a tracked node != window start or open days")
        check(~mine | (right == ((end == s1) | (o_right > 0))), 16,
              "right censoring of a tracked node != window end or open days")
        check(~mine | (((reason & 4) != 0) == ((o_left > 0) | (o_right > 0))), 16,
              "missing_data censoring of a tracked node != open days")
        check(int(attrs[f"n_frozen_events_{side}"]) >= 0
              and int(attrs[f"n_unqualified_events_{side}"]) >= 0
              and int(attrs[f"presence_without_node_unit_days_{side}"]) >= 0, 16,
              f"frozen and unqualified events and presence without node of side {side} must "
              "be >= 0")
    bits = v["node_tracked_reason"].astype(np.int64)
    check(bits < 16, 16, "node_tracked_reason holds an unknown bit")
    evidence = member - morph - unq
    check(~tracked | (((bits & TR_NO_EVIDENCE) != 0) == (evidence == 0)), 16,
          "no_thermal_evidence if and only if no evidence cell-day")
    check(tracked | ((bits & (TR_NO_EVIDENCE | TR_NO_START | TR_NO_END)) == 0), 16,
          "evidence reasons on a node of cell events")
    check(((bits & TR_NO_EVIDENCE) == 0) | (v["node_n_units"] == 0), 16,
          "a node without evidence has no unit")
    if _refer_to_edges(v["witness_edge"], v["edge_number"].size):   # else invariant 9 says it
        _check_tracked_witnesses(g, v, check)
    if _RELATIONS_WITHOUT_NODES in attrs:
        check(int(attrs[_RELATIONS_WITHOUT_NODES]) >= 0, 16,
              f"{_RELATIONS_WITHOUT_NODES} must be >= 0")


def _check_tracked_witnesses(g: CouplingGraph, v: dict, check) -> None:
    """Invariant 16, units and measures of the witnesses of each edge, by blocks of edges."""
    n_edges = v["edge_number"].size
    measures = {name: v[f"witness_{name}"] for name in ("measure_a", "measure_m", "unit_measure")}
    same = g.coupling.spatial_rule == "same_support"
    n_units = np.zeros(n_edges, np.int64)
    positive = dict.fromkeys(measures, True)
    got = {x: np.zeros(n_edges) for x in (("a", "m") if same else ("a",))}
    for rows, first, stop in _edge_blocks(v["witness_edge"], n_edges):
        e = v["witness_edge"][rows] - 1 - first
        n_units[first:stop] = np.bincount(_distinct(e, v["witness_unit"][rows])[2],
                                          minlength=stop - first)
        for name, values in measures.items():
            values = values[rows]
            positive[name] &= bool(np.all(np.isnan(values) | (values >= 0)))
        used = v["edge_association_type"][first:stop][e] == CONCURRENT
        if same:
            used &= v["witness_valid_a"][rows] & v["witness_valid_m"][rows]
        for x, total in got.items():
            values = measures[f"measure_{x}"][rows][used]
            total[first:stop] = np.bincount(e[used], weights=np.where(
                np.isnan(values), 0.0, values), minlength=stop - first)
    check(v["edge_n_units"] == n_units, 16, "edge_n_units differs from the witness units")
    for name, ok in positive.items():
        check(ok, 16, f"witness_{name} is negative")
    if same:
        # one piece per unit and day: N is the sum of the contact witnesses valid on both sides
        for x, total in got.items():
            num = v[f"edge_area_time_numerator_{x}"]
            known = ~np.isnan(num)
            check(~known | np.isclose(num, total, rtol=1e-12, atol=0.0), 16,
                  f"edge_area_time_numerator_{x} != the measures of its contact witnesses "
                  "valid on both sides")
        return
    # a land cell of two coastal pairs counts once per day; the remapped validity of a
    # grid unit may exclude a witness: N is at most the sum of the contact witnesses
    num = v["edge_area_time_numerator_a"]
    check(np.isnan(num) | (num <= got["a"] * (1 + 1e-12) + 1e-9), 16,
          "edge_area_time_numerator_a exceeds the measures of its contact witnesses")
    if g.coupling.spatial_rule == "coupling_grid":
        check(np.isclose(v["edge_area_time_numerator_m"], num, rtol=1e-12, atol=0.0)
              | np.isnan(num), 16, "in the grid N of the sea is the shared air piece")


def _check_counts(g, v, check, ends) -> None:
    """Invariant 10: calendar and activity cardinals, plain and with joint validity."""
    sa, ea, sm, em = ends
    w0, w1 = _window_days(g)
    len_a = np.maximum(0, np.minimum(ea, w1) - np.maximum(sa, w0) + 1)
    len_m = np.maximum(0, np.minimum(em, w1) - np.maximum(sm, w0) + 1)
    i = np.maximum(0, np.minimum(np.minimum(ea, em), w1) - np.maximum(np.maximum(sa, sm), w0) + 1)
    c = {name: v[name] for name in _EDGE_COUNTS}
    check(c["edge_interval_intersection_days"] == i, 10, "i is not the intersection in W")
    check(c["edge_interval_union_days"] == len_a + len_m - i, 10, "u is not the union in W")
    for name, values in c.items():
        check(values >= 0, 10, f"{name} is negative")
    for suffix in ("", "_joint_valid"):
        ta, tm = c[f"edge_active_days_a{suffix}"], c[f"edge_active_days_m{suffix}"]
        inter, union = (c[f"edge_active_intersection_days{suffix}"],
                        c[f"edge_active_union_days{suffix}"])
        d = c[f"edge_contact_days{suffix}"]
        check((d <= inter) & (inter <= np.minimum(ta, tm)), 10,
              f"0 <= D <= |TA & TM| <= min(TA, TM) fails{suffix}")
        check(union == ta + tm - inter, 10, f"active union{suffix} != TA + TM - intersection")
    check((c["edge_active_days_a"] <= len_a) & (c["edge_active_days_m"] <= len_m)
          & (c["edge_active_intersection_days"] <= i), 10,
          "active days exceed the clipped intervals")
    for name in ("edge_active_days_a", "edge_active_days_m", "edge_active_intersection_days",
                 "edge_active_union_days", "edge_contact_days"):
        check(c[f"{name}_joint_valid"] <= c[name], 10, f"{name}_joint_valid exceeds {name}")
    check((c["edge_active_days_a"] >= 1) & (c["edge_active_days_m"] >= 1), 10,
          "every edge has activity of both parents in W (its witness days)")
    if g._dataset.attrs.get("membership_basis") == "exceedance":
        for name in ("edge_gap_missing_days_a", "edge_gap_missing_days_m",
                     "edge_contact_gap_missing_days"):
            check(c[name] == 0, 10, f"{name} must be 0 under the exceedance basis")
    check((c["edge_gap_missing_days_a"] <= c["edge_active_days_a"])
          & (c["edge_gap_missing_days_m"] <= c["edge_active_days_m"])
          & (c["edge_contact_gap_missing_days"] <= c["edge_contact_days"]), 10,
          "joined-gap missing days exceed their sets")


def _check_witnesses(g: CouplingGraph, v: dict, check) -> None:
    """Invariants 9 and 10 of the witnesses, the largest table: by blocks of rows, and by blocks
    of edges for the days counted per edge. Each rule is reported once, in a fixed order."""
    n_edges = v["edge_number"].size
    edge = v["witness_edge"]
    refer = _refer_to_edges(edge, n_edges)
    check(refer, 9, "a witness refers to a missing edge")
    if not refer:
        return
    check(_strictly_increasing(edge, v["witness_unit"], v["witness_day_a"], v["witness_day_m"]),
          9, "witness rows are not unique and sorted by (edge, unit, day A, day M)")
    check(np.bincount(edge, minlength=n_edges + 1)[1:] == v["edge_n_witnesses"], 9,
          "edge_n_witnesses differs from its rows")
    attrs = g._dataset.attrs
    rule = g.coupling.spatial_rule
    cells = int(np.prod(json.loads(attrs["location_shape_a"]))) if (
        g._tracked_sides and rule == "same_support") else None
    column = grid = None                            # (units, lowest fraction of a contact)
    if "column_n_units" in attrs:
        column = (int(attrs["column_n_units"]), float(attrs["column_threshold"])
                  - float(attrs["column_tolerance"]) - F32_TOL)
    if "grid_n_units" in attrs:
        grid = (int(attrs["grid_n_units"]), float(attrs["grid_binarization_threshold"])
                - float(attrs["grid_tolerance"]) - F32_TOL)
    node_a = _node_rows(v["node_number"], v["edge_node_a"])
    node_m = _node_rows(v["node_number"], v["edge_node_m"])
    w0, w1 = _window_days(g)
    failed: set = set()
    bad_units: list = []                            # the first rows, for the message
    bad_stamps: list = []

    def rows_ok(name, ok):
        if not np.all(ok):
            failed.add(name)

    for b in _row_blocks(edge.size):
        k = edge[b] - 1
        ia, im = node_a[k], node_m[k]
        unit = v["witness_unit"][b]
        if rule == "same_support" and not g._tracked_sides:
            wrong = _wrong_units(g, v, unit, ia, im)
            bad_units += (b.start + wrong[:5 - len(bad_units)]).tolist()
        elif cells is not None:
            rows_ok("cells", (unit >= 0) & (unit < cells))
        stamp_a, stamp_m = v["witness_day_a"][b], v["witness_day_m"][b]
        da, dm = _days(stamp_a), _days(stamp_m)
        sa, ea = _days(v["node_start"][ia]), _days(v["node_end"][ia])
        sm, em = _days(v["node_start"][im]), _days(v["node_end"][im])
        kind = v["edge_association_type"][k]
        conc, a_first = kind == CONCURRENT, kind == A_PRECEDES_M
        rows_ok("contact", ~conc | ((da == dm) & (da >= np.maximum(sa, sm))
                                    & (da <= np.minimum(ea, em)) & (da >= w0) & (da <= w1)))
        rows_ok("endpoint", conc | np.where(a_first, (da == ea) & (dm == sm),
                                            (da == sa) & (dm == em)))
        end_a = np.where(a_first, v["node_end"][ia], v["node_start"][ia])
        end_m = np.where(a_first, v["node_start"][im], v["node_end"][im])
        wrong = np.flatnonzero(~conc & ((stamp_a != end_a) | (stamp_m != end_m)))
        bad_stamps += (b.start + wrong[:5 - len(bad_stamps)]).tolist()
        for name, limits, fraction in (("column", column, v["witness_fraction_m"][b]),
                                       ("grid", grid, v["witness_fraction_a"][b])):
            if limits is None:
                rows_ok(f"{name} fraction", np.isnan(fraction))
            else:
                rows_ok(f"{name} units", (unit >= 0) & (unit < limits[0]))
                rows_ok(f"{name} fraction", ~conc | (fraction >= limits[1]))
    gap, contact, contact_jv = (np.zeros(n_edges, np.int64) for _ in range(3))
    for rows, first, stop in _edge_blocks(edge, n_edges):
        e = edge[rows] - 1 - first
        conc = v["edge_association_type"][first:stop][e] == CONCURRENT
        if not conc.any():
            continue
        valid_a, valid_m = v["witness_valid_a"][rows], v["witness_valid_m"][rows]
        lost = ((v["witness_joined_gap_a"][rows] & ~valid_a)
                | (v["witness_joined_gap_m"][rows] & ~valid_m))
        order, start, of = _distinct(e[conc], _days(v["witness_day_a"][rows])[conc])
        contact[first:stop] = np.bincount(of, minlength=stop - first)
        for days, flag in ((gap, lost), (contact_jv, valid_a & valid_m)):
            some = np.logical_or.reduceat(flag[conc][order], start)    # any witness of the day
            days[first:stop] = np.bincount(of[some], minlength=stop - first)

    check(not bad_units, 9, f"witness rows {bad_units} lie in a unit that is not the cell "
          "of their parents" if g.grid_a.spatial_dims else "the unit of a point support is 0")
    check("cells" not in failed, 9, "a witness unit is outside the cells")
    check("contact" not in failed, 9,
          "a contact witness is not a common day of both intervals inside W")
    check("endpoint" not in failed, 9,
          "an endpoint witness is not on the end of the first and the start of the second")
    check(not bad_stamps, 9, f"endpoint witness rows {bad_stamps} are not the exact stamps "
          "of the ends of their parents")
    check(gap == v["edge_contact_gap_missing_days"], 10,
          "edge_contact_gap_missing_days differs from the witnesses in a joined gap without data")
    check("column units" not in failed, 9, "a witness unit is outside the columns")
    check("column fraction" not in failed, 9, "witness_fraction_m is NaN while the sea is native"
          if column is None else "a contact witness has a column fraction below phi - "
          "epsilon (float32 tolerance)")
    check("grid units" not in failed, 9,
          "a witness unit is outside the units of the overlap table")
    check("grid fraction" not in failed, 9, "witness_fraction_a is NaN while the air is native"
          if grid is None else "a contact witness has an air fraction below theta - epsilon "
          "(float32 tolerance)")
    check(contact == v["edge_contact_days"], 9, "contact days differ from the witness days")
    if g._tracked_sides:
        # a day of a tracked pair is jointly valid only if every unit of the pair has data
        check(contact_jv >= v["edge_contact_days_joint_valid"], 10, "contact days with joint "
              "valid data exceed the witnesses valid on both sides")
    else:
        check(contact_jv == v["edge_contact_days_joint_valid"], 10,
              "contact days with joint valid data differ from the witnesses valid on both sides")


def _wrong_units(g, v, unit, ia, im) -> np.ndarray:
    """Rows whose unit is not the cell of both parents: in same_support the unit is the flat
    position of the cell in the atmospheric dims (0 in a point support)."""
    dims = g.grid_a.spatial_dims
    shape = tuple(json.loads(g._dataset.attrs["location_shape_a"]))
    if not dims:
        return np.flatnonzero(unit != 0)
    index_a = np.stack([v[f"node_index_a_{d}"][ia] for d in dims])
    index_m = np.stack([v[f"node_index_m_{d}"][im] for d in dims])
    size = np.asarray(shape)[:, None]
    inside = (np.all((index_a >= 0) & (index_a < size), axis=0)
              & np.all((index_m >= 0) & (index_m < size), axis=0))
    rows = np.flatnonzero(inside)                 # rows out of range are invariant 2 already
    cell_a = np.ravel_multi_index(tuple(index_a[:, rows]), shape)
    cell_m = np.ravel_multi_index(tuple(index_m[:, rows]), shape)
    return rows[(unit[rows] != cell_a) | (unit[rows] != cell_m)]


def _check_links(g: CouplingGraph, v: dict, check) -> None:
    n_edges = v["edge_number"].size
    edge = v["edge_phase_edge"]
    evaluated = g.phase_link_status == "evaluated"
    if not evaluated:
        check(edge.size == 0, 14, "phase links without an evaluated phase product")
        check(v["edge_n_phases"] == -1, 14, "edge_n_phases must be -1 when not evaluated")
        check(not any(k in g._dataset.attrs for k in _PHASE_ATTRS), 14,
              "source phase attributes without an evaluated phase product")
        return
    check(all(k in g._dataset.attrs for k in _PHASE_ATTRS), 14,
          "an evaluated link needs its source phase attributes")
    check((edge >= 1) & (edge <= n_edges), 13, "a phase link refers to a missing edge")
    check(v["edge_phase_number"] >= 1, 13, "CompoundPhase numbers its phases from 1")
    if not np.all((edge >= 1) & (edge <= n_edges)):
        return
    check(_strictly_increasing(edge, v["edge_phase_number"]), 13,
          "phase links are not unique and sorted by (edge, phase number)")
    check((v["edge_association_type"][edge - 1] == CONCURRENT)
          & (v["edge_status"][edge - 1] == 0), 13, "a phase link needs an accepted concurrence")
    check((v["edge_phase_contribution_days"] > 0)
          & (v["edge_phase_contribution_days"] <= v["edge_contact_days"][edge - 1]), 13,
          "a phase contribution must be in [1, contact days]")
    if not g._tracked_sides:
        # an edge of cell events lives in one unit, where the phases are disjoint in time; a
        # tracked edge may meet two phases of two units on one day: each link is bounded
        total = np.bincount(edge, weights=v["edge_phase_contribution_days"],
                            minlength=n_edges + 1)[1:]
        check(total <= v["edge_contact_days"], 13,
              "the phase contributions of an edge exceed its contact days (phases are "
              "disjoint)")
    counts = np.bincount(edge, minlength=n_edges + 1)[1:]
    check(counts == v["edge_n_phases"], 14, "edge_n_phases differs from its links")


# --- compound phases -------------------------------------------------------------------------


def _check_phases(phases: CompoundPhase, coupling: CouplingSpec, ids: dict, masks, pairs,
                  overlap, epsilon, time_matching: str, on_mismatch: str,
                  layers=None) -> str:
    """Check phase compatibility before using its positions: sources, specs, rule, window on
    both clocks and units in the same order. Returns the
    evidence of the day policy (``recorded`` in coastal_pairs, ``not_recorded`` otherwise)."""
    def same(field, expected, got):
        require(expected == got,
                f"incompatible CompoundPhase: {field} (expected {expected!r}, got {got!r})")

    def same_array(field, expected, got):
        expected, got = np.asarray(expected), np.asarray(got)
        require(expected.shape == got.shape and bool(np.array_equal(expected, got)),
                f"incompatible CompoundPhase: {field} differs from the sources")

    mask_a, mask_m, times_a, times_m, (w0, w1) = masks
    pc = phases.coupling
    same("strategy", "mask_first", pc.strategy)
    for name in ("phenomena", "spatial_rule", "spatial_params", "membership_basis",
                 "min_phase_days", "lag_window_days", "matching"):
        same(name, getattr(coupling, name), getattr(pc, name))
    for name, value in ids.items():
        same(name, value, getattr(phases, name))
    same("grid_a", mask_a.grid, phases.grid_a)
    same("grid_m", mask_m.grid, phases.grid_m)
    # CompoundPhase writes its window to the second; compare the exact axis below.
    same("window_start", str(np.datetime_as_string(times_a[w0], unit="s")), phases.window_start)
    same("window_end", str(np.datetime_as_string(times_a[w1], unit="s")), phases.window_end)
    ds = phases.dataset
    same_array("time axis of W", times_a[w0:w1 + 1],
               np.asarray(ds[phases.grid_a.time_dim].values).astype("datetime64[ns]"))
    attrs = ds.attrs
    if layers is not None:
        same("column_tolerance", epsilon, _scalar(attrs.get("column_tolerance")))
        for name, values in zip(("layer_top_m", "layer_bottom_m"), layers):
            require(name in ds.data_vars,
                    f"incompatible CompoundPhase: {name} of the column is missing")
            same_array(name, np.asarray(values, float), np.asarray(ds[name].values, float))
    if overlap is not None:
        same("grid_checksum", overlap.checksum, attrs.get(GRID_CHECKSUM_ATTR))
        same("grid_tolerance", epsilon, _scalar(attrs.get("grid_tolerance")))
        same("time_matching", time_matching, attrs.get("time_matching"))
        same("day_shift_days", 0, int(attrs.get("day_shift_days", 0)))
        same("on_day_definition_mismatch", on_mismatch, attrs.get("on_day_definition_mismatch"))
        for side, times in (("a", times_a), ("m", times_m)):
            same_array(f"time_stamp_{side}", times[w0:w1 + 1],
                       np.asarray(ds[f"time_stamp_{side}"].values).astype("datetime64[ns]"))
        same_array("unit order (cell_ids)", overlap.cell_ids(), phases.overlap.cell_ids())
        return "recorded"
    if pairs is None:
        dims = mask_a.grid.spatial_dims
        same("unit dims", tuple(mask_a.dataset.sizes[d] for d in dims),
             tuple(ds.sizes.get(d, -1) for d in dims))
        source = mask_a.dataset
        kept = [getattr(mask_a.grid.coords, r) for r in ("lat", "lon", "along")]
        kept += [d for d in dims if d in source.coords]          # labels of the spatial axes
        for name in [n for n in kept if n is not None]:
            require(name in ds.coords,
                    f"incompatible CompoundPhase: coordinate {name!r} of the source is missing")
            same("dims of coordinate " + name, source[name].dims, ds[name].dims)
            same_array(f"coordinate {name}", source[name].values, ds[name].values)
        return "not_recorded"
    same("pairs_checksum", pairs.checksum, attrs.get(PAIRS_CHECKSUM_ATTR))
    same("time_matching", time_matching, attrs.get("time_matching"))
    same("day_shift_days", 0, int(attrs.get("day_shift_days", 0)))
    same("on_day_definition_mismatch", on_mismatch, attrs.get("on_day_definition_mismatch"))
    for side, times in (("a", times_a), ("m", times_m)):        # both clocks of the coast
        same_array(f"time_stamp_{side}", times[w0:w1 + 1],
                   np.asarray(ds[f"time_stamp_{side}"].values).astype("datetime64[ns]"))
    table = phases.pairs
    for name in pairs.dataset.data_vars:
        if name.startswith(("pair_land_index_", "pair_sea_index_", "pair_id")):
            same_array(f"pairs column {name}", pairs.dataset[name].values,
                       table.dataset[name].values)
    return "recorded"


def _phase_index(phases: CompoundPhase, ctx) -> tuple:
    """The phase field over (W day, unit), the status of each phase and the relation index
    ``(phase, id_a, id_m) -> (status, lag in window, lag uncertain)``, after checking the starts
    of every relation against the catalogs."""
    ds = phases.dataset
    unit_dims = (PAIR_DIM,) if ctx.coastal else (CELL_DIM,) if ctx.gridded else ctx.A.dims
    tdim = phases.grid_a.time_dim
    field = np.asarray(ds["phase_id"].transpose(tdim, *unit_dims).values).reshape(
        ds.sizes[tdim], -1)
    status = dict(zip(np.asarray(ds["phase_number"].values).tolist(),
                      np.asarray(ds["phase_status"].values).tolist()))
    starts = {}
    for side, data in (("a", ctx.A), ("m", ctx.M)):
        ev = data.local if data.local is not None else data.ev  # use local event IDs
        starts[side] = dict(zip(ev.id.tolist(), list(data.times[ev.s])))
    relations = {}
    columns = [np.asarray(ds[name].values) for name in (
        "relation_phase", "relation_event_id_a", "relation_event_id_m", "relation_status",
        "relation_lag_in_window", "relation_lag_uncertain", "relation_start_a",
        "relation_start_m")]
    for p, ida, idm, st, inw, unc, sa, sm in zip(*columns):
        for side, event, stamp in (("a", int(ida), sa), ("m", int(idm), sm)):
            native = starts[side].get(event)
            require(native is not None and np.datetime64(native, "ns")
                    == np.datetime64(stamp, "ns"),
                    f"incompatible CompoundPhase: relation_start_{side} of event {event} "
                    f"(expected {native!r}, got {stamp!r})")
        relations[(int(p), int(ida), int(idm))] = (int(st), bool(inw), bool(unc))
    return field, status, relations


def _phase_links(index, edges: _EdgeStore, ctx) -> list:
    """Rows (edge index, phase number, contribution, phase status, relation status, lag in
    window, lag uncertain): the contact witnesses of each concurrence crossed with the phase
    field by day AND unit; a witness inside a phase needs the relation of its parents."""
    field, status, relations = index
    used, out = set(), []
    for k, e in enumerate(edges.order.tolist()):
        row, witnesses = edges.edge(e)
        if row["kind"] != CONCURRENT:
            continue
        days: dict = {}
        for unit, da in zip(witnesses["unit"].tolist(), witnesses["day_a"].tolist()):
            p = int(field[da - ctx.w0, unit])
            if p:
                days.setdefault(p, set()).add(da)
        ida, idm = int(ctx.A.ev.id[row["a"]]), int(ctx.M.ev.id[row["m"]])
        for p in sorted(days):
            rel = relations.get((p, ida, idm))
            require(rel is not None, f"a witness of the pair ({ida}, {idm}) lies in compound "
                    f"phase {p} without a relation of its parents", InvariantError)
            used.add((p, ida, idm))
            out.append((k, p, len(days[p]), int(status[p]), *rel))
    missing = set(relations) - used
    require(not missing, f"phase relation has no matching concurrent edge: {sorted(missing)[:3]}",
            InvariantError)
    return out


# --- the build ---------------------------------------------------------------------------------

#: conservative estimates of the budget, in bytes per element and above what was measured
#: with tracemalloc; strings add 4 bytes per character of their NumPy width.
#: Nodes: 500-1080 B (the index of their cell and the columns).
#: Edges: 790 B of records, union entries and columns, up to 1 kB more for the ends of a pending
#: one and, only in the open block of _EdgeStore, a row of Python objects. Witnesses: 38 B stored
#: and 54 B of the table; in the edge being evaluated, tuples of some 300 B. Union days: 30 B for
#: each day of the marine parent of an edge (the contact days are among them). Links: 325 B
_NODE_ROW_BYTES, _EDGE_ROW_BYTES, _WITNESS_ROW_BYTES, _LINK_ROW_BYTES = 1280, 896, 96, 384
_PENDING_EDGE_BYTES, _OPEN_EDGE_BYTES, _OPEN_WITNESS_BYTES, _UNION_DAY_BYTES = 1024, 4096, 400, 40
#: with a tracked side an edge may gather most witnesses and is evaluated with Python objects per
#: cell-day: larger estimates, not measured
_TRACKED_NODE_BYTES, _TRACKED_EDGE_BYTES, _TRACKED_WITNESS_BYTES = 2048, 2048, 640
#: unit index (lists of tuples and adjacency dicts, ~405 B measured per unit) and table
#: rows checked or located
_UNIT_BYTES, _GEOMETRY_BYTES, _RELATION_BYTES, _TABLE_ROW_BYTES = 1024, 64, 240, 512
#: an (unit, air cell, voxel) tuple of a column with a table (83 B measured), and a day of the
#: axis: copies of the time coordinate and daily columns (44-50 B measured with one cell)
_TRIPLE_BYTES, _DAY_BYTES = 128, 64
#: _side keeps int8 state, two bools and an int32 row per source cell-day (8 B) and its peak
#: reading adds the temperature and the reference (float64; 27 B measured); remap_states gives
#: 14 B per unit-day while 6 B of the previous band are alive, with blocks of about 4e6 (day,
#: piece) values of temporaries (44 B each with one piece per unit, less with more); the check of
#: a CompoundPhase walks several (day, unit) arrays at once
_SIDE_CELL_DAY_BYTES, _SIDE_KEPT_BYTES, _REMAP_UNIT_DAY_BYTES = 32, 8, 24
_REMAP_BLOCK_BYTES, _COLUMN_BLOCK_BYTES, _BLOCK_VALUES = 48, 64, 4_000_000
#: per column-day: project keeps an int8 state, a bool, a float64 volume and a float32 fraction
#: over every horizontal cell, besides the voxel states of _side (_SIDE_CELL_DAY_BYTES per
#: voxel-day) and its blocks of (day, layer piece) temporaries; no bands in the column
_COLUMN_DAY_BYTES = 32
_PHASE_CHECK_UNIT_DAY_BYTES = 64
_INT64_MAX = (1 << 63) - 1
_INDEX_LIMIT = 1 << 62                  # bounds of a temporal query, clipped (Python ints)


def _by_cell(sel: np.ndarray, ev) -> dict:
    """Selected rows of one side grouped once by cell, each group sorted by start."""
    order = sel[np.lexsort((ev.s[sel], ev.cell[sel]))]
    cells = ev.cell[order]
    uniq, first = np.unique(cells, return_index=True)
    bounds = np.append(first, order.size)
    return {int(c): order[bounds[i]:bounds[i + 1]] for i, c in enumerate(uniq.tolist())}


def _feasible(m_lo: np.ndarray, m_hi: np.ndarray, sorted_: bool, lo: int,
              hi: int) -> slice | np.ndarray:
    """Marine rows of one unit whose feasible interval [s_lo, e_hi] meets [lo, hi]. The rows of
    a cell do not overlap, so both ends are sorted and two binary searches suffice; the boolean
    filter is kept for an unsorted input (never expected)."""
    lo, hi = max(-_INDEX_LIMIT, lo), min(_INDEX_LIMIT, hi)
    if sorted_:
        i0 = int(np.searchsorted(m_hi, lo, "left"))
        return slice(i0, max(i0, int(np.searchsorted(m_lo, hi, "right"))))
    return (m_hi >= lo) & (m_lo <= hi)


def build_coupling_graph(ahw, mhw, coupling: CouplingSpec, *, window=None,
                         pairs: PairsTable | None = None, overlap: OverlapTable | None = None,
                         tolerance: float | None = None, phases: CompoundPhase | None = None,
                         provenance: Provenance | None = None, time_matching: str | None = None,
                         on_day_definition_mismatch: str = "warn",
                         max_working_bytes: int = 4294967296,
                         tile_cells: int | None = None) -> CouplingGraph:
    """Event-first association graph of an atmospheric and a marine side.

    `ahw` and `mhw` are each either an ``(XMask, EventCatalog)`` tuple with a ``point_temporal``
    catalog (one node per event of one cell) or a `TrackedSide` (one node per active tracked
    event; the objects must be built on the layer named by ``membership_basis``).
    `coupling` must be ``event_first`` with ``max_separation_days`` S an integer >= 0.
    Rules: ``same_support`` (air over the ocean on the same
    cells; ``time_matching`` exact); ``coastal_pairs`` (`pairs`, the PairsTable of `coupling`;
    ``time_matching`` ``date`` by default); ``coupling_grid`` (`overlap`, the OverlapTable built
    with the atmospheric mask as source and the marine one as target, whose checksum is the
    ``grid`` of `coupling`; `tolerance` epsilon with ``0 <= epsilon < theta``, no default, as in
    ``build_compound_phases``; ``time_matching`` ``date`` by default); and
    ``column_projection`` (a marine volume reduced to columns, as in ``build_compound_phases``:
    `tolerance` epsilon required, ``0 <= epsilon < phi``, the ``column_threshold``; on the
    common horizontal support ``time_matching`` exact; on another grid, with `overlap`, also
    ``epsilon < theta`` and ``time_matching`` ``date`` by default). In the grid a unit is a
    target cell (order of ``OverlapTable.cell_ids``): an atmospheric node takes part in every unit
    its cells feed, and the air side of a unit is the remapped state (``remap_states``
    against theta - epsilon, unknown if any in-domain piece is unknown) with the validity of all
    its pieces. `window` W is an inclusive pair of days of the atmospheric axis (default: the
    whole axis); the event dates and their censoring stay the original ones.

    Nodes: every catalog row whose observed interval meets W, candidates and isolated events
    included. Edges: a concurrence needs one (day, unit) where both parents contribute
    (an active piece of positive weight, the event of the target cell present) and both sides of
    the unit are present; a precedence needs each parent contributing on its own end day with its
    side of the unit present, with ``0 <= start_2 - end_1 - 1 <= S``. A precedence with a
    censored decisive end is ``pending``: a censored end may only move across the unobservable
    days next to it, so S is checked against the separations that move makes possible, and
    a pending precedence may show an observed separation larger than S. The lag window only
    sets ``edge_lag_in_window`` (three values).
    A candidate never makes an edge. Every node gets a search status: ``known_unmatched``
    only when its whole horizon ``[s - S - 1, e + S + 1]`` was observed in every unit, with no
    candidate, no exceedance run that may still qualify, no unknown state of its own side of
    the unit and no open end of its own; missing data gives ``undetermined``, the future
    of a monitoring prefix ``pending``. Measures: N only on contact days with joint
    validity; in the grid N = a_kj x days, Q = a_kj (air) or E_j (sea) x active days with joint
    validity, Q native = whole source cell (air) or target cell (sea) x valid active days, in
    km2 day; the totals of the graph deduplicate by (piece, day) and (unit, day).

    `phases` (optional) is a compatible ``CompoundPhase`` (same sources, Specs, window on
    both clocks, units, rule and options, ``mask_first``; its invariants are checked once): each
    concurrence is linked to the phases that hold its contact witnesses, with its contribution
    and the eligibility of the local phase relation. An incompatible product names the field.
    Without it the links are ``not_evaluated``.

    Cost: on a coastal Peru box (1991-2025, 67 coastal pairs) a graph took about 3 s with both
    sides by cells, about 4 min with the sea tracked and the air by cells (some 80 times more), and
    about 15 s with both sides tracked. With cells on both sides the time follows the number of
    witnesses (about 20 us each): one year of the North Pacific on ``coupling_grid`` (12.1 million
    target cell-days, 3.6 million witnesses; a shifted copy of a marine field stood in for the air)
    reached a resident peak of 1.7 GiB with both masks, 0.8 GiB of them allocated by the build;
    build times between 80 s and 270 s were measured, depending on the load of the machine.

    Memory: the data of both masks are loaded into boolean (time, cell) arrays for the eager
    result. Dask-backed inputs give the same graph. `max_working_bytes` bounds a conservative
    estimate, not a measured peak (``execution_summary``): the input arrays, the catalog checks,
    the geometry, the unit index, remapped grid states and the check of a phase product, from
    metadata sizes, before any content is validated or loaded; then, after a first pass that only
    counts nodes, edges, witnesses, links and the days of the marine parent of each edge, the
    search context, the rows and the tables. With cells on both sides it was 1.4 to 4.4 times the
    measured allocation, masks aside. It leaves out the masks themselves and what Dask allocates to
    compute them, which depends on their chunks and tasks. The build stops with ``MemoryError``
    before the allocation that would exceed it, saying how many bytes it needs: raise
    `max_working_bytes` (default 4 GiB) if the machine has them. On the Peru box, with the air
    tracked and the sea by cells, the estimate was 1.65e9 bytes. With a `TrackedSide`, its lineage
    and tracked catalog are checked against each other (reading their values) before the first
    estimate, and the estimate then reserves the pieces of the tracked sides, the presence of each
    side per unit-day and an upper bound of the edges and witnesses instead of a counting pass.

    `tile_cells` (``coupling_grid`` only): the units are processed in bands of at most
    that many consecutive target cells; the remapped air states of a band are released before
    the next one. The result is identical to that of a single band (the default, ``None``):
    pairs live in one unit, the search of a node is reduced over all its units whatever band
    each one falls in, the totals deduplicate across bands and the numbering is sorted after
    concatenation. What stays global: the native arrays of both masks, the source states of
    the air, the geometry of the table, the unit index, the phase field and the rows of the
    tables; the estimate counts one band of remapped states. Each band is remapped twice
    (counting pass and building pass). With a tracked side, a tracked node crosses bands: the
    bands only bound the temporaries of the remapping, and the remapped states of every band are
    gathered for the whole grid before the graph is built. The column has no bands.
    Descriptive only: association and precedence are not causation.
    """
    S, time_matching, rule = _check_inputs(
        coupling, pairs, overlap, tolerance, phases, provenance, time_matching,
        on_day_definition_mismatch, max_working_bytes, tile_cells)
    mask_a, cat_a, trk_a = _check_side("ahw", ahw, coupling.membership_basis)
    mask_m, cat_m, trk_m = _check_side("mhw", mhw, coupling.membership_basis,
                                       volume=rule == "column_projection")
    tracked = trk_a is not None or trk_m is not None
    coupling.check_catalogs(cat_a, cat_m)
    require(cat_a.analysis_mode == cat_m.analysis_mode,
            "both catalogs must share the same analysis_mode")
    coastal, columned = rule == "coastal_pairs", rule == "column_projection"
    params = dict(coupling.spatial_params)
    column_grid = columned and "grid" in params
    gridded = rule == "coupling_grid" or column_grid          # the air is remapped by a table
    sources = (mask_a.provenance.run_id, mask_m.provenance.run_id, cat_a.provenance.run_id,
               cat_m.provenance.run_id)
    if provenance is not None:
        require(set(sources[:2]) <= set(provenance.parents),
                "provenance must list both mask run ids as parents")
        taken = set(sources) | ({phases.provenance.run_id} if phases is not None else set())
        require(provenance.run_id not in taken, "graph run id collides with a source run id")
    # first gate: metadata sizes only, before any table content is checked or any axis copied
    T = int(mask_a.dataset.sizes[mask_a.grid.time_dim])
    dims_a = mask_a.grid.spatial_dims
    if columned:
        zdim = mask_m.grid.spatial_dims[0]
        hdims = mask_m.grid.spatial_dims[1:] if column_grid else dims_a
        dims_m = (zdim, *hdims)
    else:
        dims_m = dims_a if rule == "same_support" else mask_m.grid.spatial_dims
    cells_a = int(np.prod([mask_a.dataset.sizes[d] for d in dims_a]))
    # its own dims: that both masks share theirs is only checked below
    cells_m = int(np.prod([mask_m.dataset.sizes[d] for d in mask_m.grid.spatial_dims]))
    n_pieces = int(overlap.dataset.sizes.get("piece", 0)) if gridded else 0
    n_units_max = (int(pairs.dataset.sizes.get("pair", 0)) if coastal
                   else cells_a)
    if gridded:       # a unit is a target cell with at least one piece
        n_units_max = min(n_pieces, int(np.prod([mask_m.dataset.sizes[d] for d in (
            mask_m.grid.spatial_dims[1:] if columned else mask_m.grid.spatial_dims)])))
    n_max = int(cat_a.dataset.sizes["event"] + cat_m.dataset.sizes["event"])
    run_width = max(len(sources[2]), len(sources[3]))
    node_bytes = _TRACKED_NODE_BYTES if tracked else _NODE_ROW_BYTES
    parts = {"axis": _DAY_BYTES * T,
             "inputs": 6 * T * (cells_a + cells_m),
             "catalog_check": 6 * T * max(cells_a, cells_m),
             "geometry": _GEOMETRY_BYTES * (cells_a + cells_m)
             + _TABLE_ROW_BYTES * (n_units_max if coastal else n_pieces),
             "units": _UNIT_BYTES * (n_units_max + n_pieces),
             "nodes": (node_bytes + 4 * run_width) * n_max}
    if tracked:       # labels, added and covered layers and the evidence of a tracked side
        parts["tracked"] = _TRACKED_CELL_DAY_BYTES * T * (
            (cells_a if trk_a is not None else 0) + (cells_m if trk_m is not None else 0))
    if gridded:       # air states (_side, its peak temporaries) and remap_states
        band_units = n_units_max if tile_cells is None else min(int(tile_cells), n_units_max)
        # one after the other: the temporaries of _side are gone when the bands are remapped
        parts["grid_states"] = max(
            _SIDE_CELL_DAY_BYTES * T * cells_a,
            _SIDE_KEPT_BYTES * T * cells_a + _REMAP_UNIT_DAY_BYTES * T * band_units
            + _REMAP_BLOCK_BYTES * min(T * n_pieces, max(_BLOCK_VALUES, n_pieces)))
    if columned:      # voxel states (_side) and projected states for every column
        columns = int(np.prod([mask_m.dataset.sizes[d] for d in mask_m.grid.spatial_dims[1:]]))
        parts["column_states"] = (_SIDE_CELL_DAY_BYTES * T * cells_m
                                  + _COLUMN_DAY_BYTES * T * columns
                                  + _COLUMN_BLOCK_BYTES * min(T * cells_m,
                                                              max(_BLOCK_VALUES, cells_m))
                                  + _UNIT_BYTES * cells_m
                                  + _TRIPLE_BYTES * n_pieces * (cells_m // max(columns, 1)))
    if phases is not None:
        pds = phases.dataset
        tdim = phases.grid_a.time_dim
        p_units = int(np.prod([s for d, s in pds["phase_id"].sizes.items() if d != tdim]))
        p_days = int(pds.sizes[tdim])
        parts["phase_field"] = 4 * p_days * p_units + _RELATION_BYTES * int(
            pds.sizes.get("relation", 0))
        parts["phase_check"] = _PHASE_CHECK_UNIT_DAY_BYTES * p_days * p_units
    counts = {"T": T, "cells": cells_a + cells_m, "N_max": n_max}
    _budget(sum(parts.values()), "the input arrays, geometry, units and nodes",
            max_working_bytes, counts)
    if coastal:
        pairs.check_invariants()
    elif gridded:
        overlap.check_invariants()
    times = mask_a.dataset[mask_a.grid.time_dim].values.astype("datetime64[ns]")
    w0, w1 = _window_positions(times, window)
    epsilon = float(tolerance) if (gridded or columned) else None
    if coastal:
        _check_coastal_domains(mask_a, mask_m)
        _check_pair_times(mask_a, mask_m, time_matching)
        land, sea = pairs.locate(mask_a, mask_m)
        evidence = "coastal_pairs: land cell and sea cell of each pair, centres only"
    elif gridded:
        if column_grid:
            require(mask_a.grid.support == "surface" and mask_m.grid.support == "volume",
                    "column_projection needs a surface atmospheric mask and a volume marine mask")
        _check_grid_domains(mask_a, mask_m)
        _check_pair_times(mask_a, mask_m, time_matching)
        src_flat, dst_flat = overlap.locate(mask_a, mask_m)
        evidence = ("coupling_grid: exact overlap areas of regular latitude-longitude cells, "
                    "no regridding of temperatures")
        if column_grid:
            evidence = ("column_projection over coupling_grid: exact overlap areas of regular "
                        "latitude-longitude cells and the layers of each column")
    elif columned:
        evidence = _check_column_support(mask_a, mask_m)
    else:
        evidence = _check_same_support(mask_a, mask_m)
    _warn_differences(mask_a.definition, mask_m.definition, on_day_definition_mismatch)
    basis = coupling.membership_basis
    # both directions: every membership run of the mask has its qualified row and every row
    # its run (a missing row would hide a contact); loads the layers of each mask once more
    cat_a.check_against(mask_a)
    cat_m.check_against(mask_m)
    for trk, mask in ((trk_a, mask_a), (trk_m, mask_m)):
        if trk is not None:
            trk.local.check_against(mask)        # the local catalog of a tracked side
    A = _load("ahw", mask_a, cat_a if trk_a is None else trk_a.local, dims_a, basis)
    M = _load("mhw", mask_m, cat_m if trk_m is None else trk_m.local, dims_m, basis)
    grid_ns = col_ns = None
    theta = float(params["binarization_threshold"]) if gridded else None
    banded = rule == "coupling_grid"
    if gridded:
        # Air states use the local catalog when the air side is tracked.
        grid_ns = _grid_states(overlap, mask_a, cat_a if trk_a is None else trk_a.local,
                               basis, src_flat, dst_flat, theta,
                               epsilon, whole=not banded)
    if columned:
        # Voxel states use the local catalog when the marine side is tracked.
        col_ns = _column_states(mask_m, cat_m if trk_m is None else trk_m.local,
                                basis, zdim, hdims, params, epsilon, T,
                                grid_ns, A.domain)
    units_of = {"a": {}, "m": {}}
    if coastal:
        unit_cells = [(k, int(land[k]), int(sea[k])) for k in range(pairs.n_pairs)]
    elif columned:
        unit_cells = [(u, k, v) for u in col_ns.units
                      for k in (grid_ns.feed[u] if grid_ns is not None else [u])
                      for v in col_ns.feed[u]]
    elif gridded:
        unit_cells = [(u, k, int(grid_ns.unit_cell[u])) for u in range(grid_ns.n_units)
                      for k in grid_ns.feed[u]]
    else:
        unit_cells = [(c, c, c) for c in np.flatnonzero(A.domain & M.domain).tolist()]
    for unit, ca, cm in unit_cells:
        # the other key: the native cell of the other side, or the unit when it is aggregated
        key_a = unit if columned else cm
        key_m = unit if gridded else ca
        if (unit, key_a) not in units_of["a"].get(ca, []):
            units_of["a"].setdefault(ca, []).append((unit, key_a))
        if (unit, key_m) not in units_of["m"].get(cm, []):
            units_of["m"].setdefault(cm, []).append((unit, key_m))
    ctx = SimpleNamespace(A=A, M=M, w0=w0, w1=w1, S=S, lag_window=coupling.lag_window_days,
                          units_of=units_of, coastal=coastal, gridded=gridded, basis=basis,
                          field=None, grid=grid_ns, column=col_ns, theta=theta,
                          epsilon=epsilon)
    ids = {"source_mask_run_id_a": sources[0], "source_mask_run_id_m": sources[1],
           "source_catalog_run_id_a": sources[2], "source_catalog_run_id_m": sources[3]}
    ctx.trk = {"a": None, "m": None}
    if tracked:
        n_units_all = (pairs.n_pairs if coastal else col_ns.n_units if columned
                       else grid_ns.n_units if gridded else cells_a)
        widest = max([len(x) for x in (*units_of["a"].values(), *units_of["m"].values())]
                     or [1])
        # second gate, before any piece of a tracked side is materialized: its pieces
        # (four int64 per evidence cell-day and unit) and the presence of each side per unit-day
        parts["tracked_pieces"] = 33 * T * widest * (
            (cells_a if trk_a is not None else 0) + (cells_m if trk_m is not None else 0))
        parts["unit_presence"] = 4 * T * max(n_units_all, 1) + (
            6 * T * grid_ns.n_units if gridded else 0)     # gathered bands of the air
        _budget(sum(parts.values()), "the pieces of the tracked sides", max_working_bytes,
                counts)
        if gridded:
            # a tracked node crosses bands: the bands bound the temporaries of remap_states,
            # and the remapped states of every band (int8, bool, float32: 6 B per unit-day)
            # are gathered before any piece, witness, measure or search is computed
            _gather_grid_bands(grid_ns, None if not banded else tile_cells)
        # nodes of a tracked side: the active rows of its tracked catalog; the local rows
        # stay for the candidates and the qualification context of each cell
        for side, trk, name in (("a", trk_a, "ahw"), ("m", trk_m, "mhw")):
            if trk is None:
                continue
            data = ctx.A if side == "a" else ctx.M
            ev, info = _tracked_load(name, trk, data)
            data = replace(data, ev=ev, run_id=trk.tracked.provenance.run_id, local=data.ev)
            ctx.trk[side] = info
            if side == "a":
                A = ctx.A = data
            else:
                M = ctx.M = data
        ctx.contrib_cache = {}
        _unit_maps(ctx, n_units_all)
        _whole_measures(ctx, mask_a, mask_m)
        # Compound phases use the local catalogs.
        ids_phase = dict(ids)
        for side, trk in (("a", trk_a), ("m", trk_m)):
            if trk is not None:
                ids_phase[f"source_catalog_run_id_{side}"] = trk.local.provenance.run_id
    else:
        ids_phase = ids
    index = None
    policy = None
    if phases is not None:
        policy = _check_phases(
            phases, coupling, {**ids_phase, "analysis_mode": cat_a.analysis_mode,
                               "definition_a": mask_a.definition,
                               "definition_m": mask_m.definition,
                               "baseline_a": mask_a.baseline, "baseline_m": mask_m.baseline},
            (mask_a, mask_m, times, M.times, (w0, w1)), pairs if coastal else None,
            overlap if gridded else None, epsilon, time_matching, on_day_definition_mismatch,
            (col_ns.top, col_ns.bottom) if columned else None)
        phases.check_invariants()
        if coastal:
            phases.pairs.check_invariants()     # the embedded table against its checksum
        index = _phase_index(phases, ctx)
        ctx.field = index[0]
    sel_a = np.flatnonzero((A.ev.s <= w1) & (A.ev.e >= w0))
    sel_m = np.flatnonzero((M.ev.s <= w1) & (M.ev.e >= w0))
    # each published counter must fit in int64 before anything is traversed (Python ints)
    for side, data, sel in (("a", A, sel_a), ("m", M, sel_m)):
        for k in sel.tolist():
            n_units = len(units_of[side].get(int(data.ev.cell[k]), ()))
            span = int(data.ev.e[k]) - int(data.ev.s[k]) + 2 * S + 3
            require(span * n_units <= _INT64_MAX,
                    f"node_search_required_days would exceed int64 with max_separation_days={S}: "
                    "the horizon does not fit in the schema")
    if banded:
        size = grid_ns.n_units if tile_cells is None else int(tile_cells)
        bands = [(u0, min(u0 + size, grid_ns.n_units))
                 for u0 in range(0, max(grid_ns.n_units, 1), max(size, 1))]
    else:
        bands = [None]
    rows_a, rows_m = _by_cell(sel_a, A.ev), _by_cell(sel_m, M.ev)
    index_m = {}
    for cm, rows in rows_m.items():
        lo_, hi_ = M.ev.s_lo[rows], M.ev.e_hi[rows]
        index_m[cm] = (lo_, hi_, bool(np.all(np.diff(lo_) >= 0) and np.all(np.diff(hi_) >= 0)))
    stats = {"pairs_examined": 0, "pairs_excluded_by_index": 0}
    outcomes: dict = {}

    def band_cells(band):
        if band is None:
            return unit_cells
        return [x for x in unit_cells if band[0] <= x[0] < band[1]]

    def enter(band):
        if band is not None and band[1] > band[0]:
            _grid_band(grid_ns, *band)

    def scan(count_only: bool, cells):
        for unit, ca, cm in cells:
            ia_all, im_all = rows_a.get(ca, ()), rows_m.get(cm, ())
            if len(ia_all) == 0 or len(im_all) == 0:
                continue
            m_lo, m_hi, sorted_ = index_m[cm]
            for ia in ia_all.tolist():
                near = im_all[_feasible(m_lo, m_hi, sorted_, int(A.ev.s_lo[ia]) - S - 1,
                                        int(A.ev.e_hi[ia]) + S + 1)]
                if count_only:
                    stats["pairs_examined"] += int(near.size)
                    stats["pairs_excluded_by_index"] += int(im_all.size - near.size)
                for im in near.tolist():
                    row = _evaluate(ctx, ia, im, unit, ca, cm, count_only,
                                    outcomes if count_only else None)
                    if row is not None:
                        yield row

    n_edges = n_wit = n_links = n_days = longest = 0
    tracked_bits = None
    if tracked:
        # an upper bound of the pairs, witnesses and index before they are built
        _unit_presence(ctx, {"a": sel_a, "m": sel_m})
        e_bound, w_bound, n_index = _tracked_bounds(ctx, sel_a, sel_m)
        bound = {**parts, "tracked_index": 160 * n_index,
                 "edges_bound": _TRACKED_EDGE_BYTES * e_bound,
                 "witnesses_bound": _TRACKED_WITNESS_BYTES * w_bound}
        _budget(sum(bound.values()), "the pair index and an upper bound of the edges",
                max_working_bytes, {**counts, "E_bound": e_bound, "K_bound": w_bound})
        edges, searched, tracked_bits, stats["pairs_examined"] = _tracked_graph(
            ctx, sel_a, sel_m, outcomes)
        n_edges, n_wit = edges.n_edges, edges.n_witnesses
    for band in ([] if tracked else bands):  # first pass: counts only, band by band
        enter(band)
        for rows, links_, days in scan(True, band_cells(band)):
            n_edges, n_wit, n_links = n_edges + 1, n_wit + rows, n_links + links_
            n_days, longest = n_days + days, max(longest, rows)
    n_nodes = int(sel_a.size + sel_m.size)
    context_cells = (len({cm for _u, _ca, cm in unit_cells})
                     + len({ca for _u, ca, _cm in unit_cells}))
    counts.update(N=n_nodes, E=n_edges, K=n_wit, P=n_links)
    # "nodes" stays at N_max: the rows of both whole catalogs are loaded, whatever W is
    parts.update(search_context=4 * T * context_cells, links=_LINK_ROW_BYTES * n_links)
    if tracked:
        parts.update(edges=_TRACKED_EDGE_BYTES * n_edges, witnesses=_TRACKED_WITNESS_BYTES * n_wit)
    else:
        parts.update(
            edges=_EDGE_ROW_BYTES * n_edges + _OPEN_EDGE_BYTES * min(n_edges, _EDGE_BLOCK)
            + _PENDING_EDGE_BYTES * outcomes.get("precedence_pending", 0),
            witnesses=_WITNESS_ROW_BYTES * n_wit + _OPEN_WITNESS_BYTES * longest,
            union_days=_UNION_DAY_BYTES * n_days)
    need = sum(parts.values())
    _budget(need, "the search context and the four tables", max_working_bytes, counts)
    if tracked:
        pass
    elif banded:
        edges = _EdgeStore(A.ev.id.size, M.ev.id.size)
        found = _SearchParts(A.ev.id.size, M.ev.id.size)
        for band in bands:
            enter(band)
            edges.extend(scan(False, band_cells(band)))
            _search_band(ctx, band, edges.ends, rows_a, rows_m, found)
        if grid_ns is not None:
            grid_ns.side = grid_ns.state = grid_ns.valid = grid_ns.fraction = None
        searched = _NodeSearch(A.ev.id.size, M.ev.id.size)
        for side, sel in (("a", sel_a), ("m", sel_m)):
            for k in sel.tolist():
                searched.put(side, k, _search_finish(
                    ctx, side, k, bool(edges.accepted[side][k]), k in edges.ends[side],
                    [found.get(side, k)]))
        del found
    else:
        edges, searched = _EdgeStore(A.ev.id.size, M.ev.id.size), None
        edges.extend(scan(False, unit_cells))
    edges.finish(A.ev.id, M.ev.id)
    window_str = tuple(_stamp_text(times[p]) for p in (w0, w1))
    links = (None if index is None else _phase_links_tracked(index, edges, ctx) if tracked
             else _phase_links(index, edges, ctx))
    ds = _assemble(ctx, sel_a, sel_m, edges, links, searched, tracked_bits)
    ds.attrs.update({
        "membership_basis": basis, "min_phase_days": int(coupling.min_phase_days),
        "max_separation_days": int(S), "time_matching": time_matching, "day_shift_days": 0,
        "day_definition_a": mask_a.definition.day_definition,
        "day_definition_m": mask_m.definition.day_definition,
        "on_day_definition_mismatch": on_day_definition_mismatch,
        "geometry_evidence": evidence,
        "phase_link_status": "not_evaluated" if phases is None else "evaluated",
        "granularity_a": cat_a.granularity, "granularity_m": cat_m.granularity,
        "phenomenon_a": mask_a.definition.phenomenon,
        "phenomenon_m": mask_m.definition.phenomenon,
        "location_shape_a": json.dumps([int(mask_a.dataset.sizes[d]) for d in dims_a]),
        # by name, in the order of the marine grid (its node_index columns are named likewise)
        "location_shape_m": json.dumps([int(mask_m.dataset.sizes[d])
                                        for d in mask_m.grid.spatial_dims]),
        **{f"source_window_{edge}_{side}": _stamp_text(data.times[pos])
           for side, data in (("a", A), ("m", M)) for edge, pos in (("start", 0), ("end", -1))},
        "execution_summary": canonical_json({
            "counts": counts, "estimated_bytes": int(need),
            "estimated_bytes_by_part": {k: int(v) for k, v in parts.items()},
            "max_working_bytes": int(max_working_bytes), "bands": len(bands),
            "tile_cells": None if tile_cells is None else int(tile_cells), "index": stats,
            "outcomes": dict(sorted(outcomes.items()))})})
    if cat_a.analysis_mode == "monitoring":
        ds.attrs["analysis_cutoff"] = ds.attrs["source_window_end_a"]
    for side, info in ctx.trk.items():
        if info is None:
            continue
        live = (ctx.unit_present[side][w0:w1 + 1, :ctx.n_units]
                & ~ctx.unit_covered[side][w0:w1 + 1, :ctx.n_units])
        ds.attrs.update({
            f"source_local_catalog_run_id_{side}": info.local_run,
            f"source_objects_run_id_{side}": info.objects_run,
            f"source_lineage_run_id_{side}": info.lineage_run,
            f"lineage_merge_rule_{side}": info.merge_rule,
            f"n_frozen_events_{side}": info.n_frozen,
            # events of the lineage shorter than the track minimum: no node, no row (0.4)
            f"n_unqualified_events_{side}": info.n_unqualified,
            # unit-days of W where the side is present and no node of it contributes
            f"presence_without_node_unit_days_{side}": int(np.count_nonzero(live))})
    if tracked and index is not None:
        ds.attrs[_RELATIONS_WITHOUT_NODES] = _relations_without_nodes(index, ctx)
    if coastal:
        ds.attrs.update({"pairs_checksum": pairs.checksum,
                         "pairs_schema_version": str(pairs.dataset.attrs.get(
                             "pairs_schema_version", SCHEMA_VERSIONS["PairsTable"]))})
    if gridded:
        ds.attrs.update({"grid_checksum": overlap.checksum,
                         "grid_schema_version": str(overlap.dataset.attrs.get(
                             GRID_VERSION_ATTR, SCHEMA_VERSIONS["OverlapTable"])),
                         "grid_binarization_threshold": theta, "grid_tolerance": epsilon,
                         "grid_n_units": int(grid_ns.n_units)})
    if columned:
        ds.attrs.update({
            "column_threshold": float(params["column_threshold"]),
            "column_min_vertical_coverage": float(params["min_vertical_coverage"]),
            "column_depth_range_m": json.dumps([float(params["depth_min_m"]),
                                                float(params["depth_max_m"])]),
            "column_tolerance": epsilon,
            # the physical layer edges read from the CF bounds of the source
            "column_layer_top_m": json.dumps([float(x) for x in col_ns.top]),
            "column_layer_bottom_m": json.dumps([float(x) for x in col_ns.bottom]),
            "column_n_units": int(col_ns.n_units)})
    if phases is not None:
        ds.attrs.update({"source_phase_run_id": phases.provenance.run_id,
                         # the version of the phase product itself (kept from its file)
                         "source_phase_schema_version": phases.schema_version,
                         "source_phase_coupling_id": phases.coupling.spec_id,
                         "phase_day_policy_evidence": policy})
    if provenance is None:
        steps = [("coupling_id", coupling.spec_id), ("max_separation_days", int(S)),
                 ("analysis_mode", cat_a.analysis_mode), ("time_matching", time_matching),
                 ("source_catalog_run_id_a", sources[2]), ("source_catalog_run_id_m", sources[3])]
        if coastal:
            steps.append(("pairs_checksum", pairs.checksum))
        if gridded:
            steps += [("grid_checksum", overlap.checksum), ("grid_tolerance", epsilon)]
        if columned:
            steps += [("column_tolerance", epsilon)]
        if phases is not None:
            steps.append(("source_phase_run_id", phases.provenance.run_id))
        for side, info in ctx.trk.items():
            if info is not None:
                steps += [(f"source_lineage_run_id_{side}", info.lineage_run),
                          (f"source_local_catalog_run_id_{side}", info.local_run)]
        provenance = Provenance.new(parents=sources[:2], steps=(
            ProcessingStep(name="build_coupling_graph", params=tuple(steps)),))
    return CouplingGraph._make(
        ds, coupling=coupling, grid_a=mask_a.grid, grid_m=mask_m.grid,
        definition_a=mask_a.definition, definition_m=mask_m.definition,
        baseline_a=mask_a.baseline, baseline_m=mask_m.baseline, provenance=provenance,
        analysis_mode=cat_a.analysis_mode, window_start=window_str[0], window_end=window_str[1],
        **ids)


def _column_states(mask_m, cat_m, basis, zdim, hdims, params, epsilon, T, grid_ns,
                   air_domain):
    """The projected marine side of each column: ``column_geometry``
    (weights A h, coverage against its declared minimum) and ``project`` against phi - epsilon
    on ``_side`` of the voxels. Units are the common horizontal cells (flat over `hdims` in
    atmospheric order) or the target cells of the overlap table (``grid_ns``). A unit is
    evaluated when its column reaches minimum coverage and, on a common grid, its air cell is
    in the domain. Use the projection for the aggregated states and validity."""
    depth = (float(params["depth_min_m"]), float(params["depth_max_m"]))
    phi, cmin = float(params["column_threshold"]), float(params["min_vertical_coverage"])
    geo = column_geometry(mask_m, hdims, depth, cmin)
    C = geo.area.size
    vox = _side(mask_m, cat_m, basis, (zdim, *hdims))
    state, valid, _conf, fraction = project(vox, geo, phi - epsilon, T, C)
    del vox, _conf
    if grid_ns is not None:
        cols = np.asarray(grid_ns.unit_cell, np.int64)
        units = [u for u in range(cols.size) if geo.evaluated[cols[u]]]
    else:
        cols = np.arange(C, dtype=np.int64)
        units = [u for u in range(C) if geo.evaluated[u] and air_domain[u]]
    voxels: dict = {}
    for v, c, w, whole in zip(geo.piece_voxel.tolist(), geo.piece_column.tolist(),
                              geo.piece_weight.tolist(), geo.piece_volume.tolist()):
        voxels.setdefault(int(c), {})[int(v)] = (float(w), float(whole))
    by_unit = {u: voxels.get(int(cols[u]), {}) for u in units}
    return SimpleNamespace(
        n_units=int(cols.size), units=units, state=state[:, cols], valid=valid[:, cols],
        fraction=fraction[:, cols], area=geo.area[cols], voxels=by_unit,
        feed={u: sorted(by_unit[u]) for u in units}, top=geo.top, bottom=geo.bottom)


class _Band:
    """A (time, unit) array of one band of consecutive units, indexed by the global unit."""

    def __init__(self, values: np.ndarray, first: int):
        self.values, self.first = values, first

    def __getitem__(self, key):
        rows, unit = key
        local = unit - self.first
        require(0 <= local < self.values.shape[1], f"unit {unit} is not in the current band",
                InvariantError)
        return self.values[rows, local]


def _gather_grid_bands(ns, tile_cells) -> None:
    """Remap the air of the grid band by band (`tile_cells` consecutive units, None: one band)
    and keep the (day, unit) states, validity and fractions of every unit as plain arrays: a
    tracked node takes part in units of several bands."""
    if ns.side is None:                       # already remapped using the overlap table
        ns.state, ns.valid, ns.fraction = (getattr(x, "values", x)
                                           for x in (ns.state, ns.valid, ns.fraction))
        return
    size = ns.n_units if tile_cells is None else int(tile_cells)
    out = None
    for u0 in range(0, max(ns.n_units, 1), max(size, 1)):
        u1 = min(u0 + size, ns.n_units)
        if u1 <= u0:
            break
        _grid_band(ns, u0, u1)
        band = (ns.state.values, ns.valid.values, ns.fraction.values)
        if out is None:
            out = tuple(np.empty((x.shape[0], ns.n_units), x.dtype) for x in band)
        for full, x in zip(out, band):
            full[:, u0:u1] = x
    ns.side = None
    ns.state, ns.valid, ns.fraction = out


def _grid_band(ns, u0: int, u1: int) -> None:
    """Remap the air side onto units [u0, u1), whose pieces are contiguous, and
    keep only that band; the band of a previous call is released."""
    p0, p1 = int(ns.bounds[u0]), int(ns.bounds[u1])
    _conf, state, valid, fraction = remap_states(
        ns.side.state, ns.side.valid, ns.piece_src[p0:p1], ns.starts[u0:u1] - p0,
        ns.area[p0:p1], ns.E[u0:u1], ns.limit, (ABSENT, PRESENT, UNKNOWN, CANDIDATE))
    del _conf
    ns.state, ns.valid, ns.fraction = (_Band(state, u0), _Band(valid, u0),
                                       _Band(fraction, u0))


def _grid_states(overlap, mask_a, cat_a, basis, src_flat, dst_flat, theta, epsilon,
                 whole: bool = True):
    """The remapped air side of each ``coupling_grid`` unit:
    ``_side`` on the source cells and ``remap_states`` against theta - epsilon; plus the pieces
    of each unit (source cell -> (piece area, whole source cell area), km2), E_j and the target
    cell area. Remapping provides the aggregated states and validity; every node keeps the
    native data of ``_load``. With `whole` the states of all units are remapped at once; else
    ``_grid_band`` remaps one band at a time."""
    tab = overlap.dataset
    cell_of = overlap.cell_ids()
    first = overlap.first_pieces()
    in_domain = np.asarray(tab["piece_in_domain"].values).astype(bool)
    pieces, ip, starts = _unit_pieces(overlap, cell_of, src_flat, in_domain)
    require(starts.size == first.size, "every target cell of the table needs an in-domain piece",
            InvariantError)
    area = np.asarray(tab["piece_area_km2"].values, float)[ip]
    eligible = unit_sums(area, starts)
    side = _side(mask_a, cat_a, basis, mask_a.grid.spatial_dims)
    by_unit = [{int(k): (float(a), float(w)) for k, a, w in zip(*p)} for p in pieces]
    ns = SimpleNamespace(
        n_units=int(first.size), state=None, valid=None, fraction=None,
        E=np.asarray(eligible, float),
        A_dst=np.asarray(tab["piece_dst_area_km2"].values, float)[first],
        unit_cell=np.asarray(dst_flat[first], np.int64), pieces=by_unit,
        feed=[sorted(p) for p in by_unit], side=side, piece_src=src_flat[ip], area=area,
        starts=starts, bounds=np.append(starts, ip.size), limit=theta - epsilon)
    if whole:
        _grid_band(ns, 0, ns.n_units)
        ns.side = None                       # no further band: release the source states
    return ns


def _search_band(ctx, band, ends: dict, rows_a, rows_m, found: _SearchParts) -> None:
    """The per-unit search parts of every selected node in the units of one band, added to
    `found`. `ends` holds the contrary ends of the pending edges up to this band, by unit (an
    edge lives in one unit, so in one band)."""
    cache: dict = {}
    for side, rows in (("a", rows_a), ("m", rows_m)):
        for cell, units in ctx.units_of[side].items():
            mine = [(u, oc) for u, oc in units if band[0] <= u < band[1]]
            if not mine:
                continue
            for k in rows.get(cell, np.zeros(0, np.int64)).tolist():
                for unit, oc in mine:
                    part = _search_unit(ctx, side, k, unit, oc,
                                        ends[side].get(k, {}).get(unit, ()), cache)
                    found.add(side, k, part)


class _SearchParts:
    """The per-unit search parts of every node, reduced as they come (reasons by union, flags by
    "or", counters by sum: the reduction of `_search_finish`) instead of a list per node."""

    def __init__(self, n_a: int, n_m: int):
        self._of = {side: (np.zeros(n, np.int64), np.zeros(n, bool), np.zeros(n, bool),
                           np.zeros((n, 4), np.int64)) for side, n in (("a", n_a), ("m", n_m))}

    def add(self, side: str, k: int, part: tuple) -> None:
        reason, und, pen, tally = self._of[side]
        reason[k] |= part[0]
        und[k] |= part[1]
        pen[k] |= part[2]
        tally[k] += part[3]

    def get(self, side: str, k: int) -> tuple:
        reason, und, pen, tally = self._of[side]
        return int(reason[k]), bool(und[k]), bool(pen[k]), tally[k].tolist()


class _NodeSearch:
    """The search result of every node as columns, indexed by the event row of its side."""

    def __init__(self, n_a: int, n_m: int):
        dtype = np.dtype([("status", np.int8), ("reason", np.uint16), ("n_units", np.int64),
                          ("required", np.int64), ("tally", np.int64, (4,))])
        self.of = {"a": np.zeros(n_a, dtype), "m": np.zeros(n_m, dtype)}

    def put(self, side: str, k: int, result: tuple) -> None:
        self.of[side][k] = result[:4] + (tuple(result[4]),)


#: the fields of a witness, in the order of its tuple: unit, day of A, day of M, valid A, valid
#: M, joined gap A, joined gap M, filled A, filled M, fraction A, fraction M and, with a tracked
#: side, the measure of A, of M and of the unit
_WITNESS_FIELDS = (("unit", np.int64), ("day_a", np.int64), ("day_m", np.int64),
                   ("valid_a", np.bool_), ("valid_m", np.bool_), ("gap_a", np.bool_),
                   ("gap_m", np.bool_), ("filled_a", np.bool_), ("filled_m", np.bool_),
                   ("fraction_a", np.float32), ("fraction_m", np.float32),
                   ("measure_a", np.float64), ("measure_m", np.float64),
                   ("unit_measure", np.float64))
#: the scalars of an edge row, by its keys in `_evaluate` and `_evaluate_tracked`
_EDGE_RECORD = np.dtype([
    ("a", np.int64), ("m", np.int64), ("kind", np.int8), ("subtype", np.int8),
    ("lag", np.int64), ("uncertain", np.bool_), ("in_window", np.int8), ("sep", np.int64),
    ("status", np.int8), ("pending", np.uint8), ("provisional", np.bool_), ("i", np.int64),
    ("u", np.int64), ("counts", np.int64, (13,)), ("constants", np.float64, (5,)),
    ("areas", np.float64, (6,)), ("volumes", np.float64, (3,)), ("n_units", np.int64)])
_UNION_KINDS = ("air", "sea_n", "sea_q", "vol_n", "vol_q")
#: one entry of the unions: edge, key number, value and its days (a run of the pool of days)
_UNION_RECORD = np.dtype([("edge", np.int64), ("key", np.int64), ("value", np.float64),
                          ("start", np.int64), ("n", np.int64)])
_EDGE_BLOCK = 4096


class _EdgeStore:
    """The edges of a graph as columns, filled by blocks of `_EDGE_BLOCK` rows.

    A row of `_evaluate` is a dict of Python objects of up to 3.4 kB; only the rows of the
    current block are alive. Edges are numbered in the
    order they arrive; `finish` gives `order`, the arrival number of each edge of the graph, and
    `rank`, its inverse. `accepted` and `ends` (node -> unit -> contrary end days of its pending
    edges) are up to date after every `extend`."""

    def __init__(self, n_a: int, n_m: int, tracked: bool = False):
        self._fields = np.dtype(list(_WITNESS_FIELDS if tracked else _WITNESS_FIELDS[:11]))
        self.accepted = {"a": np.zeros(n_a, bool), "m": np.zeros(n_m, bool)}
        self.ends: dict = {"a": {}, "m": {}}
        self.n_edges = self.n_witnesses = self._n_days = 0
        self.order = self.rank = None
        self._rows: list = []
        self._edges: list = []           # one structured array per block
        self._witnesses: list = []       # (records sorted by edge and key, offsets) per block
        self._days: list = []            # the pool of days of the unions, per block
        self._unions: dict = {kind: [] for kind in _UNION_KINDS}
        self._keys: dict = {kind: {} for kind in _UNION_KINDS}

    def extend(self, rows) -> None:
        for row in rows:
            if row["status"] == 0:
                self.accepted["a"][row["a"]] = self.accepted["m"][row["m"]] = True
            else:
                for unit, da, dm, *_ in row["witnesses"]:
                    self.ends["a"].setdefault(row["a"], {}).setdefault(unit, []).append(dm)
                    self.ends["m"].setdefault(row["m"], {}).setdefault(unit, []).append(da)
            # compact at once: one edge of long events may hold very many witnesses
            row["witnesses"] = np.array(row["witnesses"], self._fields)
            self._rows.append(row)
            self.n_edges += 1            # counted on arrival: the budget reads them before finish
            self.n_witnesses += len(row["witnesses"])
            if len(self._rows) == _EDGE_BLOCK:
                self._store()

    def _store(self) -> None:
        rows, self._rows = self._rows, []
        if not rows:
            return
        edges = np.empty(len(rows), _EDGE_RECORD)
        for name in _EDGE_RECORD.names:
            edges[name] = [r.get(name, 0) for r in rows] if name == "n_units" else [
                r[name] for r in rows]
        self._edges.append(edges)
        n = np.array([len(r["witnesses"]) for r in rows], np.int64)
        records = np.concatenate([r.pop("witnesses") for r in rows])
        self._witnesses.append((_sorted_witnesses(records, n), np.append(0, np.cumsum(n))))
        pool, items = [], {kind: [] for kind in _UNION_KINDS}
        for e, r in enumerate(rows, self.n_edges - len(rows)):
            at: dict = {}                # the air and the sea of an edge may share their days
            for kind, key, value, days in r["union"]:
                if len(days) == 0:
                    continue
                if id(days) not in at:
                    at[id(days)] = self._n_days
                    self._n_days += len(days)
                    pool.append(days)
                keys = self._keys[kind]
                items[kind].append((e, keys.setdefault(key, len(keys)), value, at[id(days)],
                                    len(days)))
        if pool:
            self._days.append(np.concatenate(pool).astype(np.int32))
        for kind, found in items.items():
            if found:
                self._unions[kind].append(np.array(found, _UNION_RECORD))

    def finish(self, id_a: np.ndarray, id_m: np.ndarray) -> None:
        """Store the last block and order the edges by the event ids of their two parents."""
        self._store()
        self._keys = {}
        self.order = np.lexsort((id_m[self._arrived("m")], id_a[self._arrived("a")]))
        self.rank = np.empty(self.n_edges, np.int64)
        self.rank[self.order] = np.arange(self.n_edges)

    def _arrived(self, name: str, j: int | None = None) -> np.ndarray:
        if not self._edges:
            return np.zeros(0, _EDGE_RECORD[name].base)
        return np.concatenate([b[name] if j is None else b[name][:, j] for b in self._edges])

    def column(self, name: str, j: int | None = None) -> np.ndarray:
        """One scalar of every edge (the `j`-th of a vector), in the order of the graph."""
        return self._arrived(name, j)[self.order]

    def edge(self, e: int) -> tuple:
        """The scalars and the witness records of the edge that arrived in place `e`."""
        block, i = divmod(e, _EDGE_BLOCK)
        records, offsets = self._witnesses[block]
        return self._edges[block][i], records[offsets[i]:offsets[i + 1]]

    def witness_counts(self) -> np.ndarray:
        if not self._witnesses:
            return np.zeros(0, np.int64)
        return np.concatenate([np.diff(offsets) for _r, offsets in self._witnesses])[self.order]

    def take_witnesses(self) -> dict:
        """The witness table sorted by (edge, unit, day of A, day of M): ``"edge"`` (1-based) and
        one array per field. Each block is released once written, so this can be called once."""
        counts = self.witness_counts()
        first = np.cumsum(counts) - counts               # first row of each edge of the graph
        names = self._fields.names
        out = {name: np.empty(self.n_witnesses, self._fields[name]) for name in names}
        out["edge"] = np.repeat(np.arange(1, self.n_edges + 1, dtype=np.int64), counts)
        blocks, self._witnesses = self._witnesses[::-1], None
        e = 0
        while blocks:
            records, offsets = blocks.pop()
            n = np.diff(offsets)
            to = (np.repeat(first[self.rank[e:e + n.size]] - offsets[:-1], n)
                  + np.arange(len(records)))
            for name in names:
                out[name][to] = records[name]
            e += n.size
        return out

    def take_unions(self) -> dict:
        """The deduplicated totals of the graph: each (key, day) of a kind counts once, with
        the value it was given last, summed in the order of its first appearance over the edges
        of the graph. The float sum depends on that order, so it is part of the result. It
        releases the entries: call it once."""
        pool = np.concatenate(self._days) if self._days else np.zeros(0, np.int32)
        self._days = None
        return {kind: self._union_total(self._unions.pop(kind), pool) for kind in _UNION_KINDS}

    def _union_total(self, blocks: list, pool: np.ndarray) -> float:
        if not blocks:
            return 0.0
        items = np.concatenate(blocks)
        items = items[np.argsort(self.rank[items["edge"]], kind="stable")]
        stop = np.cumsum(items["n"])
        day = pool[np.repeat(items["start"] - (stop - items["n"]), items["n"])
                   + np.arange(stop[-1])]
        low = int(day.min())
        code = np.repeat(items["key"] * (int(day.max()) - low + 1) - low, items["n"])
        code += day
        del day
        by_code = np.argsort(code, kind="stable")        # equal codes stay in their order
        code = code[by_code]
        new = np.flatnonzero(code[1:] != code[:-1]) + 1
        del code
        first = by_code[np.append(0, new)]
        last = by_code[np.append(new, by_code.size) - 1]
        del by_code
        value = items["value"][np.searchsorted(stop, last, side="right")]
        value = value[np.argsort(first, kind="stable")]
        # Python's own sum: it compensates the rounding (Python 3.12+), np.cumsum does not, and
        # the totals must stay bit for bit the same; by blocks, without a list of every value
        return float(sum(chain.from_iterable(
            value[i:i + 65536].tolist() for i in range(0, value.size, 65536))))


def _sorted_witnesses(records: np.ndarray, n: np.ndarray) -> np.ndarray:
    """The witnesses of consecutive edges (`n` of each) sorted inside each edge by (unit, day of
    A, day of M). The keys are unique by construction (one witness per unit and contact days of
    an edge); two witnesses sharing them would make the order depend on the other fields, so
    that is an internal error, not a fallback."""
    edge = np.repeat(np.arange(n.size), n)
    order = np.lexsort((records["day_m"], records["day_a"], records["unit"], edge))
    records = records[order]               # `edge` is already sorted: the order keeps it
    same = edge[1:] == edge[:-1]
    for name in ("unit", "day_a", "day_m"):
        same &= records[name][1:] == records[name][:-1]
    if np.any(same):
        raise InvariantError("two witnesses of one edge share unit and days: their order would "
                             "depend on the other fields")
    return records


def _stamp_text(stamp) -> str:
    """A time stamp at its native nanosecond precision."""
    return str(np.datetime_as_string(np.datetime64(stamp, "ns"), unit="ns"))


def _assemble(ctx, sel_a: np.ndarray, sel_m: np.ndarray, edges: _EdgeStore, links,
              searched: _NodeSearch | None = None, tracked_bits: dict | None = None) -> xr.Dataset:
    A, M, w0, w1 = ctx.A, ctx.M, ctx.w0, ctx.w1
    order_a = sel_a[np.argsort(A.ev.id[sel_a], kind="stable")]
    order_m = sel_m[np.argsort(M.ev.id[sel_m], kind="stable")]
    sides = (("a", A, order_a), ("m", M, order_m))
    if searched is None:
        searched, cache = _NodeSearch(A.ev.id.size, M.ev.id.size), {}
        for side, _data, order in sides:
            for k in order.tolist():
                searched.put(side, k, _search(ctx, side, k, bool(edges.accepted[side][k]),
                                              edges.ends[side].get(k, {}), cache))
    ds = xr.Dataset()

    def put(dim, name, values, dtype, attrs=None):
        ds[name] = (dim, np.asarray(values, dtype=dtype), attrs or {})

    def both(of):
        """One column of the nodes: `of(side, data, rows)` on A and then on M."""
        return np.concatenate([np.asarray(of(*x)) for x in sides])

    n_nodes = int(order_a.size + order_m.size)
    put(NODE_DIM, "node_number", np.arange(1, n_nodes + 1), np.int64)
    put(NODE_DIM, "node_side", np.repeat([0, 1], [order_a.size, order_m.size]), np.int8)
    put(NODE_DIM, "node_event_id", both(lambda _s, d, k: d.ev.id[k]), np.int64)
    put(NODE_DIM, "node_catalog_run_id",
        [A.run_id] * order_a.size + [M.run_id] * order_m.size, str)
    cell = both(lambda _s, d, k: d.ev.cell[k])
    for side, data in (("a", A), ("m", M)):
        code = 0 if side == "a" else 1
        if data.dims:
            # a tracked node has no cell (-1 in every index column)
            mine = (ds["node_side"].values == code) & (cell >= 0)
            flat = np.where(mine, cell, 0).astype(np.int64)
            idx = np.unravel_index(flat, data.shape) if n_nodes else [np.zeros(0, np.int64)] * len(
                data.dims)
            for j, d in enumerate(data.dims):
                put(NODE_DIM, f"node_index_{side}_{d}", np.where(mine, idx[j], -1), np.int64)
    start, end = (both(lambda _s, d, k, f=f: getattr(d.ev, f)[k]).astype(np.int64)
                  for f in ("s", "e"))
    put(NODE_DIM, "node_start", both(lambda _s, d, k: d.times[d.ev.s[k]]), "datetime64[ns]")
    put(NODE_DIM, "node_end", both(lambda _s, d, k: d.times[d.ev.e[k]]), "datetime64[ns]")
    put(NODE_DIM, "node_left_censored", both(lambda _s, d, k: d.ev.left[k]), bool)
    put(NODE_DIM, "node_right_censored", both(lambda _s, d, k: d.ev.right[k]), bool)
    put(NODE_DIM, "node_qualified", both(lambda _s, d, k: d.ev.qual[k]), bool)
    put(NODE_DIM, "node_censor_reason", both(lambda _s, d, k: d.ev.reason[k]), np.uint8)
    put(NODE_DIM, "node_clipped_before_days",
        np.maximum(0, np.minimum(end, w0 - 1) - start + 1), np.int64)
    put(NODE_DIM, "node_clipped_after_days",
        np.maximum(0, end - np.maximum(start, w1 + 1) + 1), np.int64)
    found = both(lambda s_, _d, k: searched.of[s_][k])
    put(NODE_DIM, "node_search_status", found["status"].copy(), np.int8)
    put(NODE_DIM, "node_search_reason", found["reason"].copy(), np.uint16,
        {"flag_masks": np.array([1 << k for k in range(9)], np.uint16),
         "flag_meanings": REASON_MEANINGS})
    put(NODE_DIM, "node_n_units", found["n_units"].copy(), np.int64)
    put(NODE_DIM, "node_search_required_days", found["required"].copy(), np.int64)
    for j, name in enumerate(("evaluable", "unknown", "pending", "uncovered")):
        put(NODE_DIM, f"node_search_{name}_days", found["tally"][:, j].copy(), np.int64)
    del found
    n_edges = edges.n_edges
    n_phases = {}
    for k, *_ in links or ():
        n_phases[k] = n_phases.get(k, 0) + 1
    put(EDGE_DIM, "edge_number", np.arange(1, n_edges + 1), np.int64)
    for side, data, order, before in (("a", A, order_a, 0), ("m", M, order_m, order_a.size)):
        number = np.zeros(data.ev.id.size, np.int64)
        number[order] = np.arange(1, order.size + 1) + before
        put(EDGE_DIM, f"edge_node_{side}", number[edges.column(side)], np.int64)
    for name, key, dtype in (("edge_association_type", "kind", np.int8),
                             ("edge_temporal_subtype", "subtype", np.int8),
                             ("edge_lag_start_days", "lag", np.int64),
                             ("edge_lag_uncertain", "uncertain", bool),
                             ("edge_lag_in_window", "in_window", np.int8),
                             ("edge_separation_days", "sep", np.int64),
                             ("edge_status", "status", np.int8),
                             ("edge_pending_reason", "pending", np.uint8),
                             ("edge_extent_provisional", "provisional", bool)):
        put(EDGE_DIM, name, edges.column(key), dtype)
    put(EDGE_DIM, "edge_n_witnesses", edges.witness_counts(), np.int64)
    put(EDGE_DIM, "edge_n_phases",
        [-1 if links is None else n_phases.get(k, 0) for k in range(n_edges)], np.int64)
    put(EDGE_DIM, "edge_interval_intersection_days", edges.column("i"), np.int64)
    put(EDGE_DIM, "edge_interval_union_days", edges.column("u"), np.int64)
    for j, name in enumerate(_EDGE_COUNTS[2:]):
        put(EDGE_DIM, name, edges.column("counts", j), np.int64)
    area_unit = "km2" if ctx.grid is not None else "m2"
    for j, name in enumerate(_EDGE_AREAS):
        put(EDGE_DIM, name, edges.column("areas", j), np.float64,
            {"units": f"{area_unit} day"})
    for j, name in enumerate(("edge_piece_area_a", "edge_cell_area_a", "edge_unit_area")):
        put(EDGE_DIM, name, edges.column("constants", j), np.float64, {"units": area_unit})
    for j, name in enumerate(("edge_weight_m", "edge_volume_native_m")):
        put(EDGE_DIM, name, edges.column("constants", 3 + j), np.float64, {"units": "m3"})
    for j, name in enumerate(_EDGE_VOLUMES):
        put(EDGE_DIM, name, edges.column("volumes", j), np.float64, {"units": "m3 day"})
    # totals deduplicated: each (key, day) counts once, whatever edges share it
    found = edges.take_unions()
    column = ctx.column is not None
    for name, kind, unit_, applies in (
            (_UNIONS[0], "air", f"{area_unit} day", True),
            (_UNIONS[1], "sea_n", f"{area_unit} day", not column),
            (_UNIONS[2], "sea_q", f"{area_unit} day", not column),
            (_VOLUME_UNIONS[0], "vol_n", "m3 day", column),
            (_VOLUME_UNIONS[1], "vol_q", "m3 day", column)):
        total = found[kind] if applies else np.nan
        ds[name] = ((), np.float64(total), {"units": unit_})
    wit = edges.take_witnesses()
    put(WITNESS_DIM, "witness_edge", wit["edge"], np.int64)
    put(WITNESS_DIM, "witness_unit", wit["unit"], np.int64)
    put(WITNESS_DIM, "witness_day_a", np.asarray(A.times)[wit.pop("day_a")], "datetime64[ns]")
    put(WITNESS_DIM, "witness_day_m", np.asarray(M.times)[wit.pop("day_m")], "datetime64[ns]")
    for name, key in (("witness_valid_a", "valid_a"), ("witness_valid_m", "valid_m"),
                      ("witness_joined_gap_a", "gap_a"), ("witness_joined_gap_m", "gap_m"),
                      ("witness_filled_a", "filled_a"), ("witness_filled_m", "filled_m")):
        put(WITNESS_DIM, name, wit[key], bool)
    for x in ("a", "m"):
        put(WITNESS_DIM, f"witness_fraction_{x}", wit[f"fraction_{x}"],
            np.float32, {"units": "1", "long_name": "fraction of the unit with the side present "
                                                     "(NaN: native side)"})
    rows = sorted((k + 1, *rest) for k, *rest in (links or ()))
    for j, (name, dtype) in enumerate((
            ("edge_phase_edge", np.int64), ("edge_phase_number", np.int32),
            ("edge_phase_contribution_days", np.int64), ("edge_phase_status", np.int8),
            ("edge_phase_relation_status", np.int8),
            ("edge_phase_relation_lag_in_window", bool),
            ("edge_phase_relation_lag_uncertain", bool))):
        put(LINK_DIM, name, [r[j] for r in rows], dtype)
    trk = getattr(ctx, "trk", {"a": None, "m": None})
    if any(info is not None for info in trk.values()):
        # the evidence of every tracked node (-1 on a node of cell events), the units
        # of each edge and the measure of each node in each witness unit
        def per_node(field):
            return both(lambda s_, _d, k: np.full(k.size, -1) if trk[s_] is None
                        else np.asarray(getattr(trk[s_], field))[k])

        for name, field in (("node_member_cell_days", "member"),
                            ("node_morphology_cell_days", "morph"),
                            ("node_unqualified_cell_days", "unq"),
                            ("node_bridged_days", "bridged"), ("node_open_days_left", "open_l"),
                            ("node_open_days_right", "open_r")):
            put(NODE_DIM, name, per_node(field), np.int64,
                {"units": "1", "long_name": "cell-days of the node (-1: node of cell events)"}
                if "cell_days" in name else
                {"units": "days", "long_name": "days (-1: node of cell events)"})
        put(NODE_DIM, "node_tracked_reason",
            [(tracked_bits or {}).get((s_, k), 0) for s_, _d, order in sides
             for k in order.tolist()], np.uint8,
            {"flag_masks": np.array([1, 2, 4, 8], np.uint8),
             "flag_meanings": TRACKED_REASON_MEANINGS})
        put(EDGE_DIM, "edge_n_units", edges.column("n_units"), np.int64)
        for j, key in enumerate(("measure_a", "measure_m", "unit_measure")):
            unit_ = "m3" if (ctx.column is not None and j > 0) else area_unit
            put(WITNESS_DIM, f"witness_{key}", wit[key], np.float64, {"units": unit_})
    for name, (n, meanings) in _CODES.items():
        ds[name].attrs.update(_coded(meanings, n, np.int8))
    ds["edge_pending_reason"].attrs.update({"flag_masks": np.array([1, 2], np.uint8),
                                            "flag_meanings": PENDING_MEANINGS})
    return ds
