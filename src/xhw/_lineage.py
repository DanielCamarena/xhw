# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""LineageGraph and `build_lineage`: genealogy of the daily patches of an ObjectField.

The node of the graph is the daily patch of object tracking. The edges are every pair of
patches of consecutive days that share cells, with four overlap measures, plus the links
across empty days that the gap rule of object tracking chooses; ``linked`` says which edges
count under a `LinkPolicy`. Edges below the threshold stay in the table. Everything else is
derived from the linked edges:

- node type by life cycle (``isolated``, ``birth``, ``death``, ``continuation``, ``complex``)
  and the flags ``is_split`` (two or more linked children) and ``is_merge`` (two or more linked
  parents);
- branches: maximal chains of 1 -> 1 links; a split ends the parent branch and starts one branch
  per child, a merge ends the incoming branches and starts one ("terminate and create");
- the dominance annotation of every linked edge, with the rule of object tracking in
  monitoring (largest ``dominance_measure``, ties by ``tie_rule``), and ``dominant_tied`` when a
  tie decided;
- spacetime events: in ``retrospective`` the connected components of the linked edges,
  numbered like the ``track_id`` of object tracking (by first day, then first cell); in
  ``monitoring`` events are assigned forward and never rewritten: when events join, by default
  both are frozen with ``merged_into`` pointing to a new event (``merge_rule="new_event"``),
  or the dominant one survives as in object tracking (``merge_rule="survivor"``). The metrics
  of the event they join are computed over the union of their nodes;
- censoring of the events: an event is censored on one side if it touches that edge of
  the window or if days without data next to that end could hide its continuation
  (``event_open_days_left`` / ``event_open_days_right``). The free ends of the branches
  (no parent or no child branch) are censored by the same rule
  (``branch_open_days_left`` / ``branch_open_days_right``); an end fixed by a split or a
  merge is structural and stays known;
- ``event_qualified``: whether each event lasts the minimum duration of the track step of
  the objects; the tracked catalog holds only the qualified events, as object tracking
  gives no ``track_id`` to a shorter track, and the graph keeps every event.

Works on lines, surfaces and volumes of structured objects: the edges are computed on the flat
view of object tracking, so they do not depend on the support; the measures are in the cell
measure of the grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from os import PathLike
from typing import Any, ClassVar, Literal

import numpy as np
import xarray as xr

from . import _lineage_metrics as lm
from . import _morph, _track
from ._errors import InvariantError, SchemaError
from ._maps import Days, Store, blocks, in_memory, load, open_store, reads_by_days
from ._mask import check_entity, check_stored_id, load_attr_json, read_only, strip_xhw_attrs
from ._objects import OBJECT_DIM, ObjectField, TableParts, build_geometry, cell_weights
from ._recipe import DOMINANCE_MEASURES, LINK_MEASURES, TIE_RULES, check_shift_km
from ._schema import (
    CONVENTIONS,
    SCHEMA_VERSIONS,
    SpecBase,
    check_choice,
    check_serializable_attrs,
    is_int,
    is_number,
    parse_version,
    require,
)
from ._specs import GridSpec, ProcessingStep, Provenance, _spec

TRANSITION_DIM, BRANCH_DIM, BRANCH_LINK_DIM, EVENT_DIM = (
    "transition", "branch", "branch_link", "spacetime_event")
NODE_TYPES = ("isolated", "birth", "death", "continuation", "complex")
MERGE_RULES = ("new_event", "survivor")
MEASURES = ("overlap_smaller", "iou", "source_fraction", "target_fraction")
_TRANSITION_VARS = ("source_object", "target_object", "source_time", "target_time", "gap_days",
                    "shared", *MEASURES, "linked", "is_dominant_for_source",
                    "is_dominant_for_target", "dominant_tied")
_NODE_VARS = ("object_time", "object_label", "in_degree", "out_degree", "node_type", "is_split",
              "is_merge", "object_branch", "object_spacetime_event", "provisional", "backend_id")
_GROUP_METRICS = ("area_max", "peak_area_day", "area_days", "footprint", "net_displacement",
                  "path_length", "left_censored", "right_censored", "provisional")
_BRANCH_VARS = ("branch_number", "branch_start", "branch_end", "branch_duration_days",
                "branch_active_days", "branch_bridged_days", "branch_spacetime_event",
                *(f"branch_{name}" for name in _GROUP_METRICS))
_LINK_VARS = ("branch_link_parent", "branch_link_child")
_EVENT_VARS = ("event_number", "event_start", "event_end", "event_duration_days",
               "event_active_days", "event_bridged_days", "event_n_objects", "event_n_branches",
               "event_n_splits", "event_n_merges", "event_merged_into",
               *(f"event_{name}" for name in _GROUP_METRICS))
#: days open for missing data next to each end of an event (schema 0.2); a graph of
#: schema 0.1 has none of them and its events are censored by the window only
_OPEN_VARS = ("event_open_days_left", "event_open_days_right")
_OPEN_LONG_NAMES = {
    "event_open_days_left": "days before the first day of the event up to the earliest day "
                            "without data in its first-day cells (0: start known)",
    "event_open_days_right": "days after the last day of the event up to the latest day "
                             "without data in its last-day cells (0: end known)"}
#: also schema 0.2: open days of the free ends of the branches
#: (an end with no parent or no child branch; an end fixed by a split or a merge is structural)
#: and whether each event lasts the minimum duration of the track step of the objects
_BRANCH_OPEN_VARS = ("branch_open_days_left", "branch_open_days_right")
_QUALIFIED_VARS = (*_BRANCH_OPEN_VARS, "event_qualified")
#: the variables that schema 0.2 adds; they go together
_V02_VARS = (*_OPEN_VARS, *_QUALIFIED_VARS)
#: schema 0.3: only when the policy links by distance (``max_shift_km`` > 0); they go together
_SHIFT_VARS = {"shift_km": TRANSITION_DIM, "event_n_shifted_links": EVENT_DIM}
_BRANCH_OPEN_LONG_NAMES = {
    "branch_open_days_left": "days before the first day of a branch without a parent up to the "
                             "earliest day without data in its first-day cells",
    "branch_open_days_right": "days after the last day of a branch without a child up to the "
                              "latest day without data in its last-day cells"}
_ATTRS = ("Conventions", "xhw_schema", "xhw_schema_version", "xhw_grid", "xhw_policy",
          "policy_id", "xhw_provenance", "definition_id", "baseline_id", "source_objects_run_id",
          "source_mask_run_id", "analysis_mode", "merge_rule", "final_after_days",
          "window_start", "window_end")
_TIE = 1e-12          # relative tolerance under which two dominance scores are equal


# --- policy ----------------------------------------------------------------------------------


@_spec
class LinkPolicy(SpecBase):
    """Which edges of the transition table count as links (genealogy, ).

    ``measure`` is thresholded by ``threshold`` with ``>=`` (the comparator of object
    tracking): ``overlap_smaller`` (shared / area of the smaller patch, the rule of object
    tracking, marEx and Ocetrac), ``iou`` (shared / union), ``source_fraction`` (shared / area
    of the earlier patch) or ``target_fraction`` (shared / area of the later patch). The
    default, ``overlap_smaller >= 0`` with a positive shared area, links any shared cell.
    ``max_gap_days``: empty days a patch may be away and still be linked (the gap rule of
    object tracking: one candidate per reappearing patch). ``dominance_measure`` and
    ``tie_rule``: the dominance annotation and the bridged candidate (as in the object
    tracking track step). `from_track` builds the policy of an object tracking track step.
    ``join_rule`` and ``min_duration_days``: with ``qualify_then_join`` a gap is bridged only
    between runs that last ``min_duration_days`` by themselves (retrospective only); with
    ``join_then_qualify`` (default) every run may be bridged.
    """

    measure: Literal["overlap_smaller", "iou", "source_fraction",
                     "target_fraction"] = "overlap_smaller"
    threshold: float = 0.0
    max_gap_days: int = 0
    dominance_measure: Literal["overlap_smaller", "iou", "source_fraction", "target_fraction",
                               "shared"] = "overlap_smaller"
    tie_rule: Literal["lowest_id", "largest_area"] = "lowest_id"
    join_rule: Literal["join_then_qualify", "qualify_then_join"] = "join_then_qualify"
    min_duration_days: int = 1
    max_shift_km: float = 0.0

    _minor_added: ClassVar[dict[str, Any]] = {"join_rule": "join_then_qualify",
                                              "min_duration_days": 1, "max_shift_km": 0.0}

    def __post_init__(self) -> None:
        check_choice("measure", self.measure, LINK_MEASURES)
        check_choice("dominance_measure", self.dominance_measure, DOMINANCE_MEASURES)
        check_choice("tie_rule", self.tie_rule, TIE_RULES)
        require(is_number(self.threshold) and 0.0 <= self.threshold <= 1.0,
                "threshold must be in [0, 1] (the measures are fractions)")
        require(is_int(self.max_gap_days) and self.max_gap_days >= 0,
                "max_gap_days must be an integer >= 0")
        check_choice("join_rule", self.join_rule, ("join_then_qualify", "qualify_then_join"))
        require(is_int(self.min_duration_days) and self.min_duration_days >= 1,
                "min_duration_days must be an integer >= 1")
        object.__setattr__(self, "max_shift_km",
                           check_shift_km(self.max_shift_km, self.max_gap_days))
        require(self.min_duration_days == 1 or self.join_rule == "qualify_then_join",
                "min_duration_days is only used with join_rule='qualify_then_join' (otherwise the "
                "minimum duration is the one of the track step of the objects)")

    @classmethod
    def from_track(cls, step) -> LinkPolicy:
        """The policy of an object tracking track step (its threshold, gap and rules)."""
        require(step.op == "track", "from_track needs a track step")
        return cls(measure=step.rule("link_measure"), threshold=float(step.min_overlap),
                   max_gap_days=int(step.max_gap_days),
                   dominance_measure=step.rule("dominance_measure"),
                   tie_rule=step.rule("tie_rule"), join_rule=step.rule("join_rule"),
                   min_duration_days=_track.qualify_days(step.rule("join_rule"),
                                                         step.min_duration_days),
                   max_shift_km=step.max_shift_km or 0.0)


# --- inputs ----------------------------------------------------------------------------------


def field_arrays(objects: ObjectField, label: np.ndarray | None = None):
    """``(labels, weights, unit, table)`` of an ObjectField: the flat view (time, z*y, x) of
    object tracking (a line is one row) and its object table. `label` holds the values of its
    label map; by default they are read, to memory if they are lazy."""
    g, ds = objects.grid, objects.dataset
    weights, unit = cell_weights(ds, g)
    weights = weights.reshape(-1, weights.shape[-1])
    if label is None:
        label, = load([ds["label"].variable], Store())
    labels = label.reshape(-1, *weights.shape)
    parts = TableParts(weights)
    for a, b in blocks(labels.shape):
        parts.add(labels[a:b])
    table = parts.result()[0]
    require(table.n == ds.sizes[OBJECT_DIM], "label field and object table disagree")
    return labels, weights, unit, table


def _components(table, src, dst, cells_per_day: int) -> np.ndarray:
    """Connected components of the edges, numbered 1.. by first day then first cell (the
    numbering of the retrospective tracks of object tracking).
    """
    z = np.zeros(src.size)
    return _track.retrospective_tracks(table, _track.Links(src, dst, z, z.astype(int), z, z),
                                       cells_per_day)


def _edges(labels, weights, table, policy: LinkPolicy, xyz=None):
    """All consecutive-day pairs that share cells, plus the bridges of the gap rule and the
    links by distance (no shared cells); sorted by (source, target).
    """
    src, dst, shared = [], [], []
    counts = np.diff(table.base)
    for t in range(labels.shape[0] - 1):
        if counts[t] and counts[t + 1]:
            a, b, sh = _track.overlap_pairs(labels[t], labels[t + 1], weights)
            keep = sh > 0
            src.append(table.base[t] + a[keep] - 1)
            dst.append(table.base[t + 1] + b[keep] - 1)
            shared.append(sh[keep])
    links = _track.build_links(labels, weights, table, min_overlap=policy.threshold,
                               max_gap_days=policy.max_gap_days, link_measure=policy.measure,
                               dominance_measure=policy.dominance_measure,
                               tie_rule=policy.tie_rule,
                               qualify_days=policy.min_duration_days,
                               max_shift_km=policy.max_shift_km, xyz=xyz)
    bridge = (links.gap > 0) | (links.shared == 0)    # chosen links not in the pairs above
    n_cons = sum(x.size for x in src)
    src = np.concatenate(src + [links.src[bridge]]).astype(np.int64)
    dst = np.concatenate(dst + [links.dst[bridge]]).astype(np.int64)
    shared = np.concatenate(shared + [links.shared[bridge]]).astype(float)
    gap = np.concatenate([np.zeros(n_cons, np.int64), links.gap[bridge].astype(np.int64)])
    shift = np.concatenate([np.zeros(n_cons), links.shift[bridge]])
    a_src, a_dst = table.area[src], table.area[dst]
    values = {name: _track.measure(name, shared, a_src, a_dst) for name in MEASURES}
    linked = np.concatenate([values[policy.measure][:n_cons] >= policy.threshold,
                             np.ones(int(bridge.sum()), bool)])
    order = np.lexsort((dst, src))
    out = {"src": src, "dst": dst, "shared": shared, "gap": gap, "linked": linked,
           "shift": shift, **values}
    return {k: v[order] for k, v in out.items()}, links


def _dominance(group, other, score, area_other, n, by_area: bool):
    """For each node of `group`, its dominant edge among the given (linked) edges: the largest
    `score`, ties by the tie rule. Returns (is dominant, won by a tie) per edge.
    """
    m = group.size
    dominant, tied = np.zeros(m, bool), np.zeros(m, bool)
    if m == 0:
        return dominant, tied
    keys = (other, -area_other, -score, group) if by_area else (other, -score, group)
    order = np.lexsort(keys)
    g_sorted = group[order]
    first = np.ones(m, bool)
    first[1:] = g_sorted[1:] != g_sorted[:-1]
    winners = order[first]
    dominant[winners] = True
    best = np.full(n, -np.inf)
    np.maximum.at(best, group, score)
    near = np.isclose(score, best[group], rtol=_TIE, atol=0.0)
    n_best = np.bincount(group, weights=near, minlength=n)
    tied[winners] = n_best[group[winners]] > 1
    return dominant, tied


def _node_types(in_deg, out_deg) -> np.ndarray:
    kind = np.full(in_deg.size, NODE_TYPES.index("continuation"), np.int8)
    kind[(in_deg == 0) & (out_deg > 0)] = NODE_TYPES.index("birth")
    kind[(in_deg > 0) & (out_deg == 0)] = NODE_TYPES.index("death")
    kind[(in_deg == 0) & (out_deg == 0)] = NODE_TYPES.index("isolated")
    kind[(in_deg >= 2) & (out_deg >= 2)] = NODE_TYPES.index("complex")
    return kind


def _monitoring_events(n, src, dst, score, area, merge_rule: str, by_area: bool):
    """Forward event ids that are never rewritten. Returns (event per node, merged_into per
    event, 1-based with a leading 0).
    """
    event = np.zeros(n, np.int32)
    merged = [0]
    order = np.lexsort((src, dst))
    d_sorted, s_sorted, sc_sorted = dst[order], src[order], score[order]
    start = np.searchsorted(d_sorted, np.arange(n + 1))

    def live(e: int) -> int:
        while merged[e]:
            e = merged[e]
        return e

    def new() -> int:
        merged.append(0)
        return len(merged) - 1

    for obj in range(n):
        lo, hi = start[obj], start[obj + 1]
        preds = list(zip(sc_sorted[lo:hi].tolist(), s_sorted[lo:hi].tolist()))
        if not preds:
            event[obj] = new()
            continue
        joined = sorted({live(int(event[p])) for _, p in preds})
        if len(joined) == 1:
            event[obj] = joined[0]
        elif merge_rule == "new_event":
            c = new()
            for e in joined:
                merged[e] = c
            event[obj] = c
        # the dominant parent's event survives (the rule of object tracking)
        else:
            key = ((lambda ro: (-ro[0], -area[ro[1]], live(int(event[ro[1]])), ro[1])) if by_area
                   else (lambda ro: (-ro[0], live(int(event[ro[1]])), ro[1])))
            keep = live(int(event[min(preds, key=key)[1]]))
            for e in joined:
                if e != keep:
                    merged[e] = keep
            event[obj] = keep
    return event, np.array(merged, np.int32)


def pd_isnull(a) -> np.ndarray:
    """NaN or NaT, elementwise (False for integers and booleans)."""
    a = np.asarray(a)
    if a.dtype.kind in "fc":
        return np.isnan(a)
    if a.dtype.kind in "mM":
        return np.isnat(a)
    return np.zeros(a.shape, bool)


def _shifted_links(event, target, merged) -> np.ndarray:
    """Links by distance of every event, those of the events it absorbed included. `target` are
    the later objects of the links: each one has a single link by distance."""
    return lm.union_counts(np.asarray(event)[target].astype(np.int64) - 1, target,
                           len(merged) - 1, np.asarray(merged[1:], np.int64) - 1)


def _is_forest(into: np.ndarray) -> bool:
    """Whether every event is merged into none (0) or another one, without cycles."""
    k = into.size
    if not np.all((into >= 0) & (into <= k)):
        return False
    jump = np.concatenate(([0], into)).astype(np.int64)
    for _ in range(k.bit_length()):          # 1, 2, 4... steps up: more than k reach the root
        jump = jump[jump]
    return not jump.any()


def _with_none(into) -> np.ndarray:
    """``event_merged_into`` indexed by event number: a 0 (none) in front, of the same type
    (NumPy joins a plain 0 and ``uint64`` as reals)."""
    into = np.asarray(into)
    return np.concatenate((np.zeros(1, into.dtype), into))


def _families(merged) -> tuple[np.ndarray, np.ndarray]:
    """Places of the events in an order where every event is followed by those it absorbed,
    directly or through others: following ``merged_into`` from event x reaches event e exactly
    when ``first[e] <= first[x] < after[e]``. Both arrays go by event number (0, none, first)."""
    into = np.asarray(merged)
    first, size = np.arange(into.size), np.ones(into.size, np.int64)
    if into.any():
        require(into.dtype.kind in "iu" and _is_forest(into[1:]), "event_merged_into is not a "
                "valid event number, or the events are merged in a cycle", InvariantError)
        up, size, free = into.tolist(), [1] * into.size, [1] * into.size
        inner = (lm._depth_order(into[1:].astype(np.int64) - 1) + 1).tolist()
        for e in inner:                      # every event before the one that absorbed it
            size[up[e]] += size[e]
        for e in reversed(inner):            # and after; `free`: the next place inside each one
            first[e] = place = free[up[e]]
            free[up[e]], free[e] = place + size[e], place + 1
    return first, first + size


def _reaches(start, goal, merged) -> np.ndarray:
    """Whether following ``merged_into`` from each event of `start` reaches the event `goal`. A
    value that is not the number of an event (0, NaN, outside the table) neither reaches one nor
    is reached."""
    first, after = _families(merged)
    events = np.arange(1, first.size)
    known = np.isin(start, events) & np.isin(goal, events)
    start, goal = (np.where(known, x, 0).astype(np.int64) for x in (start, goal))
    return known & (first[goal] <= first[start]) & (first[start] < after[goal])


# --- the container ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class LineageGraph:
    """Genealogy of the daily patches of one ObjectField under one `LinkPolicy` (genealogy).

    Dimensions: ``transition`` (edges), ``object`` (nodes, the rows of the ObjectField's
    object table), ``branch``, ``branch_link`` (parent -> child branch relations) and
    ``spacetime_event``. The transition table is the view `transitions`. Build it with
    `build_lineage`; read a serialized one with ``from_dataset(ds)``.
    """

    _dataset: xr.Dataset
    grid: GridSpec
    policy: LinkPolicy
    analysis_mode: str
    merge_rule: str
    provenance: Provenance
    definition_id: str
    baseline_id: str
    source_objects_run_id: str
    source_mask_run_id: str
    final_after_days: int
    window_start: str
    window_end: str
    #: schema version: the current one for a built graph, the file's for one read from a file
    schema_version: str = SCHEMA_VERSIONS["LineageGraph"]

    @classmethod
    def _make(cls, ds: xr.Dataset, **fields) -> LineageGraph:
        ds = strip_xhw_attrs(ds)
        ds.attrs = {k: v for k, v in ds.attrs.items() if k not in _ATTRS}
        graph = cls(read_only(ds), **fields)
        graph._validate()
        return graph

    @classmethod
    def from_dataset(cls, ds: xr.Dataset, *, copy: bool = False) -> LineageGraph:
        """Read a dataset produced by `to_dataset` (schema policy and ids are enforced)."""
        require(isinstance(ds, xr.Dataset), "expected an xarray.Dataset")
        check_entity(ds, "LineageGraph")
        for name in _ATTRS[3:]:
            require(name in ds.attrs, f"serialized attribute {name!r} is missing", SchemaError)
        policy = LinkPolicy.from_dict(load_attr_json(ds, "xhw_policy"))
        check_stored_id(ds, "policy_id", policy)
        version = str(ds.attrs["xhw_schema_version"])
        ds = _open_days_as_integers(_as_declared(ds, version))
        return cls._make(
            ds.copy(deep=True) if copy else ds,
            grid=GridSpec.from_dict(load_attr_json(ds, "xhw_grid")), policy=policy,
            analysis_mode=ds.attrs["analysis_mode"], merge_rule=ds.attrs["merge_rule"],
            provenance=Provenance.from_dict(load_attr_json(ds, "xhw_provenance")),
            definition_id=ds.attrs["definition_id"], baseline_id=ds.attrs["baseline_id"],
            source_objects_run_id=ds.attrs["source_objects_run_id"],
            source_mask_run_id=ds.attrs["source_mask_run_id"],
            final_after_days=int(ds.attrs["final_after_days"]),
            window_start=ds.attrs["window_start"], window_end=ds.attrs["window_end"],
            schema_version=version)

    # -- access -------------------------------------------------------------------------

    @property
    def dataset(self) -> xr.Dataset:
        return self._dataset.copy(deep=False)

    def transitions(self) -> xr.Dataset:
        """The transition table: the edges, one row per pair of patches."""
        names = [*_TRANSITION_VARS, *(("shift_km",) if "shift_km" in self._dataset else ())]
        return self._dataset[names].copy(deep=False)

    def members(self, *, spacetime_event: int | None = None,
                branch: int | None = None) -> np.ndarray:
        """Nodes (object rows) of one branch or one spacetime event. The nodes of an event
        include those of the events it absorbed (monitoring).
        """
        require((spacetime_event is None) != (branch is None),
                "give exactly one of spacetime_event or branch")
        ds = self._dataset
        if branch is not None:
            require(1 <= branch <= ds.sizes[BRANCH_DIM], f"no branch {branch}")
            return np.flatnonzero(np.asarray(ds["object_branch"].values) == branch)
        require(1 <= spacetime_event <= ds.sizes[EVENT_DIM],
                f"no spacetime event {spacetime_event}")
        event = np.asarray(ds["object_spacetime_event"].values)
        merged = _with_none(ds["event_merged_into"].values)
        return np.flatnonzero(_reaches(event, np.full(event.size, spacetime_event), merged))

    def series(self, *, spacetime_event: int | None = None,
               branch: int | None = None) -> xr.Dataset:
        """Level-2 series of one branch or event: per day with a patch, the size, the number of
        patches, the size-weighted centroid and, when the graph has intensity, the daily
        maximum and mean. A view of the node table; nothing is stored.
        """
        ds = self._dataset
        nodes = self.members(spacetime_event=spacetime_event, branch=branch)
        times = np.asarray(ds["object_time"].values)[nodes]
        days, inv = np.unique(times, return_inverse=True)
        area = np.asarray(ds["object_area"].values, float)[nodes]
        total = np.bincount(inv, weights=area, minlength=days.size)
        safe = np.where(total > 0, total, 1.0)
        out = xr.Dataset(coords={"time": days})
        out["area"] = ("time", total, dict(ds["object_area"].attrs))
        out["n_objects"] = ("time", np.bincount(inv, minlength=days.size))
        if "object_lat" in ds:
            phi = np.deg2rad(np.asarray(ds["object_lat"].values)[nodes])
            lam = np.deg2rad(np.asarray(ds["object_lon"].values)[nodes])
            vec = [np.bincount(inv, weights=area * f, minlength=days.size) for f in (
                np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi))]
            out["centroid_lat"] = ("time", np.rad2deg(np.arctan2(vec[2], np.hypot(vec[0], vec[1]))),
                                   {"units": "degrees_north"})
            out["centroid_lon"] = ("time", np.rad2deg(np.arctan2(vec[1], vec[0])),
                                   {"units": "degrees_east"})
        for name in ("object_depth", "object_along"):
            if name in ds:
                values = np.asarray(ds[name].values, float)[nodes]
                out["centroid_" + name.split("_", 1)[1]] = (
                    "time", np.bincount(inv, weights=area * values, minlength=days.size) / safe,
                    dict(ds[name].attrs))
        if "object_intensity_max" in ds:
            peak = np.full(days.size, np.nan)
            np.fmax.at(peak, inv, np.asarray(ds["object_intensity_max"].values)[nodes])
            out["intensity_max"] = ("time", peak, dict(ds["object_intensity_max"].attrs))
            weighted = "unweighted" not in ds["object_intensity_mean"].attrs.get("cell_methods", "")
            name = "object_intensity_valid_measure" if weighted else "object_intensity_valid_cells"
            w = np.asarray(ds[name].values, float)[nodes]
            mean = np.asarray(ds["object_intensity_mean"].values)[nodes]
            den = np.bincount(inv, weights=w, minlength=days.size)
            num = np.bincount(inv, weights=w * np.where(np.isfinite(mean), mean, 0.0),
                              minlength=days.size)
            out["intensity_mean"] = ("time", np.where(den > 0, num / np.where(den > 0, den, 1.0),
                                                     np.nan),
                                     dict(ds["object_intensity_mean"].attrs))
        return out

    def maps(self, objects: ObjectField, *, spacetime_event: int | None = None,
             branch: int | None = None, field: xr.DataArray | None = None) -> xr.Dataset:
        """Level-3 maps of one branch or event, computed on demand from the label field of
        `objects` (the ObjectField the graph was built from): ``frequency`` (days each cell
        was occupied; the footprint is ``frequency > 0``), ``first_day``, ``last_day`` and
        ``peak_area`` (the cells on the day of the largest size). With `field` (off by
        default): ``intensity_mean`` and ``intensity_max`` over the occupied days of each
        cell, ``intensity_cumulative`` (sum over those days, value x day),
        ``day_of_max_intensity`` and ``peak_intensity`` (the field on the day of the largest
        intensity, NaN elsewhere).
        """
        require(objects.provenance.run_id == self.source_objects_run_id,
                "the maps need the ObjectField the graph was built from")
        nodes = self.members(spacetime_event=spacetime_event, branch=branch)
        g, ods = objects.grid, objects.dataset
        var = _field_variable(field, objects) if field is not None else None
        if var is not None and not reads_by_days(var):
            var = xr.Variable(var.dims, *load([var], Store()))
        labels, flat_w, _, table = field_arrays(objects)
        T, rows, nx = labels.shape
        times = ods[g.time_dim].values
        member = np.zeros(table.n, bool)
        member[nodes] = True
        freq = np.zeros((rows, nx), np.int64)
        first = np.full((rows, nx), -1, np.int64)
        last = np.full((rows, nx), -1, np.int64)
        size = np.zeros(T)
        values = Days(var, rows) if var is not None else None
        vsum, vmax = np.zeros((rows, nx)), np.full((rows, nx), np.nan)
        valid_days = np.zeros((rows, nx), np.int64)
        vday = np.full((rows, nx), -1, np.int64)
        daily_max = np.full(T, np.nan)
        for t in np.unique(table.day[nodes]):
            lab = labels[t]
            on = (lab > 0) & member[np.where(lab > 0, table.base[t] + lab - 1, 0)]
            freq += on
            first[on & (first < 0)] = t
            last[on] = t
            size[t] = float(flat_w[on].sum())
            if values is not None:
                v = np.where(on, values[t].astype(float), np.nan)
                finite = np.isfinite(v)
                valid_days += finite
                vsum += np.where(finite, v, 0.0)
                better = on & ~(v <= vmax) & np.isfinite(v)
                vmax = np.where(better, v, vmax)
                vday[better] = t
                daily_max[t] = np.nanmax(v) if np.isfinite(v).any() else np.nan
        peak_t = int(np.argmax(size))
        shape = tuple(ods.sizes[d] for d in g.spatial_dims)

        def back(a):
            return a.reshape(shape)

        def stamp(index):
            out = np.full(index.shape, np.datetime64("NaT", "ns"))
            out[index >= 0] = times[index[index >= 0]]
            return back(out)

        lab_peak = labels[peak_t]
        on_peak = (lab_peak > 0) & member[np.where(lab_peak > 0,
                                                   table.base[peak_t] + lab_peak - 1, 0)]
        out = xr.Dataset({"frequency": (g.spatial_dims, back(freq)),
                          "first_day": (g.spatial_dims, stamp(first)),
                          "last_day": (g.spatial_dims, stamp(last)),
                          "peak_area": (g.spatial_dims, back(on_peak))},
                         coords={k: v for k, v in ods["valid"].isel({g.time_dim: 0}).coords.items()
                                 if k != g.time_dim})
        out["frequency"].attrs["units"] = "day"
        out.attrs["peak_area_day"] = str(np.datetime_as_string(times[peak_t], unit="D"))
        if values is not None:
            out["intensity_mean"] = (
                g.spatial_dims,
                back(np.where(valid_days > 0, vsum / np.maximum(valid_days, 1), np.nan)),
                {"units": field.attrs.get("units", "")},
            )
            out["intensity_max"] = (g.spatial_dims, back(vmax), {"units": field.attrs.get(
                "units", "")})
            out["intensity_cumulative"] = (
                g.spatial_dims,
                back(np.where(valid_days > 0, vsum, np.nan)),
                {"units": f"{field.attrs.get('units', '')} day"},
            )
            out["day_of_max_intensity"] = (g.spatial_dims, stamp(vday))
            ok = np.isfinite(daily_max)
            if ok.any():
                tp = int(np.nanargmax(np.where(ok, daily_max, -np.inf)))
                lab = labels[tp]
                on = (lab > 0) & member[np.where(lab > 0, table.base[tp] + lab - 1, 0)]
                out["peak_intensity"] = (g.spatial_dims, back(np.where(on, values[tp], np.nan)),
                                         {"units": field.attrs.get("units", "")})
                out.attrs["peak_intensity_day"] = str(np.datetime_as_string(times[tp], unit="D"))
        return out

    def to_event_catalog(self, mask, *, provenance: Provenance | None = None):
        """The spacetime events as an `EventCatalog` with ``granularity="object_tracked"``: one
        row per event, no location dims. `mask` is the XMask of the objects (it gives the
        definition and the baseline). ``n_exceedance_days`` and ``n_joined_gap_days`` are the
        days with a patch and the bridged days; the metrics of the graph follow without the
        ``event_`` prefix. In monitoring the rows include the events frozen by a join
        (``merged_into`` > 0). Censoring: ``censor_reason`` holds the window bits
        and ``missing_data`` when the event has open days on some side (schema 0.2; a graph of
        schema 0.1 gives the window bits only)."""
        from ._catalog import EventCatalog
        from ._mask import XMask

        require(isinstance(mask, XMask), "mask must be an XMask")
        require(mask.provenance.run_id == self.source_mask_run_id,
                "the mask is not the source of the objects of this graph")
        require(mask.definition_id == self.definition_id and mask.baseline_id == self.baseline_id,
                "definition or baseline differs from the mask")
        ds = self._dataset
        k = ds.sizes[EVENT_DIM]
        start, end = ds["event_start"].values, ds["event_end"].values
        left, right, reason = self._censoring()
        rows = xr.Dataset({
            "event_id": ("event", ds["event_number"].values.astype(np.int64)),
            "start": ("event", start), "end": ("event", end),
            "duration_days": ("event", ds["event_duration_days"].values.astype(np.int64)),
            "n_exceedance_days": ("event", ds["event_active_days"].values.astype(np.int64)),
            "n_joined_gap_days": ("event", ds["event_bridged_days"].values.astype(np.int64)),
            "left_censored": ("event", left), "right_censored": ("event", right),
            "qualified": ("event", np.ones(k, bool)),
            "contains_forecast": ("event", np.zeros(k, bool)),
            "censor_reason": ("event", reason),
        })
        skip = {"event_number", "event_start", "event_end", "event_duration_days",
                "event_active_days", "event_bridged_days", "event_left_censored",
                "event_right_censored", "event_qualified",
                "event_n_shifted_links"}              # it stays in the graph
        for name, var in ds.data_vars.items():
            if var.dims == (EVENT_DIM,) and name not in skip:
                rows[name.split("_", 1)[1]] = ("event", var.values, dict(var.attrs))
        # an event shorter than the minimum duration of the track step is not catalogued, as
        # object tracking gives it no track_id; the graph keeps it, marked
        rows = rows.isel(event=self._catalogued())
        if provenance is None:
            provenance = Provenance.new(
                parents=(mask.provenance.run_id, self.provenance.run_id),
                steps=(ProcessingStep(name="to_event_catalog",
                                      params=(("granularity", "object_tracked"),)),))
        return EventCatalog.from_dataset(rows, mask=mask, granularity="object_tracked",
                                         analysis_mode=self.analysis_mode,
                                         provenance=provenance)

    def _censoring(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(left, right, censor_reason)`` of the events for the tracked catalog."""
        from ._catalog import MISSING_DATA, WINDOW_END, WINDOW_START

        ds = self._dataset
        start, end = ds["event_start"].values, ds["event_end"].values
        exact = self._has_open_days               # schema 0.1: the precision of 0.0.1
        at_start = _at_window_edge(start, self.window_start, exact=exact)
        at_end = _at_window_edge(end, self.window_end, exact=exact)
        reason = (at_start * WINDOW_START + at_end * WINDOW_END).astype(np.uint8)
        if not self._has_open_days:
            return at_start, at_end, reason
        open_left = np.asarray(ds["event_open_days_left"].values) > 0
        open_right = np.asarray(ds["event_open_days_right"].values) > 0
        reason |= np.where(open_left | open_right, MISSING_DATA, 0).astype(np.uint8)
        return (np.asarray(ds["event_left_censored"].values, bool),
                np.asarray(ds["event_right_censored"].values, bool), reason)

    @property
    def _has_open_days(self) -> bool:
        """Whether the graph holds the censoring by missing data of events and branches and
        the qualified events (schema 0.2)."""
        return all(name in self._dataset.data_vars for name in _V02_VARS)

    def _catalogued(self) -> np.ndarray:
        """Events of the tracked catalog: those that last the minimum duration of the track
        step (``event_qualified``, schema 0.2); every event in an earlier graph."""
        ds = self._dataset
        if self._has_open_days:
            return np.flatnonzero(np.asarray(ds["event_qualified"].values, bool))
        return np.arange(ds.sizes[EVENT_DIM])

    def check_catalog(self, catalog) -> None:
        """Check an ``object_tracked`` EventCatalog against this graph (ids, rows and metrics)."""
        require(catalog.granularity == "object_tracked", "not an object_tracked catalog")
        require(catalog.source_mask_run_id == self.source_mask_run_id,
                "catalog and graph come from different masks")
        require(self.provenance.run_id in catalog.provenance.parents,
                "the catalog does not list this graph as a parent")
        rows, ds = catalog.dataset, self._dataset.isel({EVENT_DIM: self._catalogued()})
        pairs = [("event_id", "event_number"), ("start", "event_start"), ("end", "event_end"),
                 ("n_exceedance_days", "event_active_days"),
                 ("n_joined_gap_days", "event_bridged_days")]
        pairs += [(n.split("_", 1)[1], n) for n, v in ds.data_vars.items()
                  if v.dims == (EVENT_DIM,) and n.split("_", 1)[1] in rows]
        for row_name, graph_name in pairs:
            a, b = np.asarray(rows[row_name].values), np.asarray(ds[graph_name].values)
            same = (a.shape == b.shape) and bool(np.all((a == b) | (pd_isnull(a) & pd_isnull(b))))
            if not same:
                raise InvariantError(f"catalog {row_name!r} differs from the graph")
        keep = self._catalogued()
        left, right, reason = (a[keep] for a in self._censoring())
        for row_name, want in (("left_censored", left), ("right_censored", right),
                               ("censor_reason", reason)):
            if not np.array_equal(np.asarray(rows[row_name].values), want):
                raise InvariantError(f"catalog {row_name!r} differs from the graph")

    def node_type_names(self) -> np.ndarray:
        """Node types as strings (the dataset stores int8 codes)."""
        return np.asarray(NODE_TYPES, dtype=object)[np.asarray(self._dataset["node_type"].values)]

    # -- serialization ------------------------------------------------------------------

    def to_dataset(self) -> xr.Dataset:
        ds = self._dataset.copy(deep=False)
        ds.attrs.update({
            "Conventions": CONVENTIONS,
            "xhw_schema": "LineageGraph",
            # a graph read from a file is written back with the version of that file
            "xhw_schema_version": self.schema_version,
            "xhw_grid": self.grid.to_json(),
            "xhw_policy": self.policy.to_json(),
            "policy_id": self.policy.spec_id,
            "xhw_provenance": self.provenance.to_json(),
            "definition_id": self.definition_id,
            "baseline_id": self.baseline_id,
            "source_objects_run_id": self.source_objects_run_id,
            "source_mask_run_id": self.source_mask_run_id,
            "analysis_mode": self.analysis_mode,
            "merge_rule": self.merge_rule,
            "final_after_days": int(self.final_after_days),
            "window_start": self.window_start,
            "window_end": self.window_end,
        })
        for name in ("linked", "is_dominant_for_source", "is_dominant_for_target",
                     "dominant_tied", "is_split", "is_merge", "provisional",
                     "event_left_censored", "event_right_censored"):
            ds[name].attrs.update({"flag_values": np.array([0, 1], dtype=np.int8),
                                   "flag_meanings": "false true"})
        ds["node_type"].attrs.update({"flag_values": np.arange(len(NODE_TYPES), dtype=np.int8),
                                      "flag_meanings": " ".join(NODE_TYPES)})
        return ds

    # -- validation ---------------------------------------------------------------------

    def _validate(self) -> None:
        ds = self._dataset
        check_choice("analysis_mode", self.analysis_mode, ("retrospective", "monitoring"))
        check_choice("merge_rule", self.merge_rule, MERGE_RULES)
        require(isinstance(self.policy, LinkPolicy), "policy must be a LinkPolicy")
        _track.check_join_rule(self.policy.join_rule, self.policy.max_gap_days,
                               self.analysis_mode, self.policy.max_shift_km)
        _track.check_shift(self.policy.max_shift_km, self.grid.support)
        for names, dim in ((_TRANSITION_VARS, TRANSITION_DIM), (_NODE_VARS, OBJECT_DIM),
                           (_BRANCH_VARS, BRANCH_DIM), (_LINK_VARS, BRANCH_LINK_DIM),
                           (_EVENT_VARS, EVENT_DIM)):
            for name in names:
                require(name in ds.data_vars and ds[name].dims == (dim,),
                        f"variable {name!r} is missing or not along {dim!r}")
        # the variables of schema 0.2 go together and follow the declared version
        if parse_version(self.schema_version)[1] < 2:
            held = [name for name in _V02_VARS if name in ds.variables]
            require(not held, f"a LineageGraph of schema {self.schema_version} cannot hold "
                    f"{held}", SchemaError)
        else:
            missing = [name for name in _V02_VARS if name not in ds.data_vars]
            require(not missing, f"a LineageGraph of schema {self.schema_version} needs "
                    f"{missing}", SchemaError)
        shifts = self.policy.max_shift_km > 0
        require(not shifts or parse_version(self.schema_version)[1] >= 3,
                f"a LineageGraph of schema {self.schema_version} cannot link by distance",
                SchemaError)
        for name, dim in _SHIFT_VARS.items():
            require((name in ds.data_vars) == shifts and (shifts or name not in ds.variables),
                    f"{name!r} is a data variable exactly when the policy has max_shift_km > 0",
                    SchemaError)
            kinds = "f" if name == "shift_km" else "iu"
            require(not shifts or (ds[name].dims == (dim,) and ds[name].dtype.kind in kinds),
                    f"{name!r} must be {'real' if kinds == 'f' else 'integer'} along {dim!r}",
                    SchemaError)
        require(not shifts or ds["shift_km"].attrs.get("units") == "km",
                "'shift_km' must have units 'km'", SchemaError)
        for name in _OPEN_VARS:
            if name in ds.data_vars:
                require(ds[name].dims == (EVENT_DIM,) and ds[name].dtype.kind in "iu",
                        f"{name!r} must be integer along {EVENT_DIM!r}", SchemaError)
        for name in _BRANCH_OPEN_VARS:
            if name in ds.data_vars:
                require(ds[name].dims == (BRANCH_DIM,) and ds[name].dtype.kind in "iu",
                        f"{name!r} must be integer along {BRANCH_DIM!r}", SchemaError)
        if "event_qualified" in ds.data_vars:
            require(ds["event_qualified"].dims == (EVENT_DIM,)
                    and ds["event_qualified"].dtype == bool
                    and is_int(ds["event_qualified"].attrs.get("min_duration_days"))
                    and ds["event_qualified"].attrs["min_duration_days"] >= 1,
                    "'event_qualified' must be boolean along the events and record "
                    "min_duration_days", SchemaError)
        if "object_intensity_mean" in ds:
            for name in ("object_intensity_valid_cells", "object_intensity_valid_measure"):
                require(name in ds and ds[name].dims == (OBJECT_DIM,),
                        f"missing required intensity support variable {name!r} "
                        "(LineageGraph schema 0.1)", SchemaError)
        if not self._has_open_days:
            _check_window_censoring(ds, self.window_start, self.window_end)
        check_serializable_attrs("dataset", ds.attrs)
        for name, var in ds.variables.items():
            check_serializable_attrs(f"variable {name!r}", var.attrs)

    def check_invariants(self) -> None:
        """Rules of the graph: degrees, types, dominance, branches and events agree with the
        linked edges (1-D tables, cheap).
        """
        ds, problems = self._dataset, []

        def check(ok, message):
            if not bool(np.all(ok)):
                problems.append(message)

        v = {name: np.asarray(ds[name].values) for name in ds.data_vars}
        n = v["in_degree"].size
        src, dst, linked = v["source_object"], v["target_object"], v["linked"]
        check((src >= 0) & (src < n) & (dst >= 0) & (dst < n), "edge ends outside the nodes")
        check(v["source_time"] < v["target_time"], "edges must go forward in time")
        order = np.lexsort((dst, src))
        check(order == np.arange(src.size), "edges not sorted by (source, target)")
        reach = self.policy.max_shift_km
        moved = v["shared"] == 0 if reach else np.zeros(src.size, bool)
        check((v["shared"] > 0) | moved, "edges without shared cells")
        days = (v["target_time"] - v["source_time"]) // np.timedelta64(1, "D")
        check(v["gap_days"] == days - 1, "gap_days != target day - source day - 1")
        check((v["gap_days"] == 0) | linked, "a bridge across empty days must be linked")
        cons = (v["gap_days"] == 0) & ~moved
        check(linked[cons] == (v[self.policy.measure][cons] >= self.policy.threshold),
              "linked != the policy on consecutive days")
        check(v["gap_days"] <= self.policy.max_gap_days, "bridge longer than max_gap_days")
        if self.policy.min_duration_days > 1 and not cons.all():
            number = ((v["object_time"] - v["object_time"].min())
                      // np.timedelta64(1, "D")).astype(np.int64)
            whole = (_track.run_days(number, src[linked & cons], dst[linked & cons])
                     >= self.policy.min_duration_days)
            check(whole[src[~cons]] & whole[dst[~cons]],
                  "a bridge or a link by distance joins a run shorter than the minimum duration")
        in_deg = np.bincount(dst[linked], minlength=n)
        out_deg = np.bincount(src[linked], minlength=n)
        if reach:
            km = v["shift_km"]
            check(km[~moved] == 0, "shift_km on an edge with shared cells")
            check((km[moved] >= 0) & (km[moved] <= reach * (1 + _track._TIE)),
                  "a link by distance longer than max_shift_km")
            for name in MEASURES:
                check(v[name][moved] == 0, f"{name} > 0 on a link by distance")
            check(linked[moved] & (v["gap_days"][moved] == 0),
                  "a link by distance must be linked and join consecutive days")
            check((out_deg[src[moved]] == 1) & (in_deg[dst[moved]] == 1),
                  "a link by distance joins an object that has another link")
        check(v["in_degree"] == in_deg, "in_degree != linked edges into the node")
        check(v["out_degree"] == out_deg, "out_degree != linked edges out of the node")
        check(v["node_type"] == _node_types(in_deg, out_deg), "node_type != degrees")
        check(v["is_split"] == (out_deg >= 2), "is_split != two or more children")
        check(v["is_merge"] == (in_deg >= 2), "is_merge != two or more parents")
        for flag, group, deg in (("is_dominant_for_source", src, out_deg),
                                 ("is_dominant_for_target", dst, in_deg)):
            check(~v[flag] | linked, f"{flag} on an edge that is not linked")
            per = np.bincount(group[v[flag]], minlength=n)
            check(per == (deg > 0), f"{flag}: one dominant edge per node with linked edges")
        check(~v["dominant_tied"] | v["is_dominant_for_source"] | v["is_dominant_for_target"],
              "dominant_tied on an edge that is not dominant")
        branch = v["object_branch"]
        cont = linked & (out_deg[src] == 1) & (in_deg[dst] == 1)
        check(branch[src[cont]] == branch[dst[cont]], "a 1 -> 1 link changes branch")
        check(branch[src[linked & ~cont]] != branch[dst[linked & ~cont]],
              "a split or merge link stays in one branch")
        pairs = set(zip(v["branch_link_parent"].tolist(), v["branch_link_child"].tolist()))
        cut = linked & ~cont
        expect = set(zip(branch[src[cut]].tolist(), branch[dst[cut]].tolist()))
        check(pairs == expect, "branch links != the split and merge links")
        k = v["event_number"].size
        event = v["object_spacetime_event"]
        check((event >= 1) & (event <= k), "object_spacetime_event outside the event table")
        check(v["event_number"] == np.arange(1, k + 1), "event numbers must be 1..k")
        into = v["event_merged_into"]
        if into.dtype.kind not in "iu" or not _is_forest(into) or not np.all(
                (event >= 1) & (event <= k)):    # the checks below follow these numbers
            raise InvariantError("; ".join(dict.fromkeys(problems + [
                "event_merged_into or object_spacetime_event is not a valid event number, or the "
                "events are merged in a cycle"])))
        merged = _with_none(into)
        if self.analysis_mode == "retrospective":
            check(merged == 0, "retrospective events are never merged into others")
            check(event[src[linked]] == event[dst[linked]], "a link joins two events")
            check(v["branch_spacetime_event"][branch - 1] == event,
                  "a branch spans two spacetime events")
        else:
            check(_reaches(event[src[linked]], event[dst[linked]], merged),
                  "a link leads to an event that did not absorb the source event")
            check(_reaches(event, v["branch_spacetime_event"][branch - 1], merged),
                  "the event of a branch did not absorb the events of its nodes")
        # censoring of the events: window edge or open days; 0.1 graphs: window only
        w0, w1 = np.datetime64(self.window_start, "ns"), np.datetime64(self.window_end, "ns")
        e_start, e_end = v["event_start"], v["event_end"]
        if self._has_open_days:
            o_left, o_right = v["event_open_days_left"], v["event_open_days_right"]
            check((o_left >= 0) & (o_right >= 0), "negative open days")
            day = np.timedelta64(1, "D")
            check(e_start - o_left * day >= w0, "open days before the window start")
            check(e_end + o_right * day <= w1, "open days after the window end")
        else:
            o_left = o_right = np.zeros(k, np.int64)
        at_w0 = partial(_at_window_edge, bound=self.window_start, exact=self._has_open_days)
        at_w1 = partial(_at_window_edge, bound=self.window_end, exact=self._has_open_days)
        check(v["event_left_censored"] == (at_w0(e_start) | (o_left > 0)),
              "event_left_censored != window start or open days")
        check(v["event_right_censored"] == (at_w1(e_end) | (o_right > 0)),
              "event_right_censored != window end or open days")
        nb = v["branch_number"].size
        check(v["branch_number"] == np.arange(1, nb + 1), "branch_number is not 1..n in order")
        for name in ("branch_link_parent", "branch_link_child", "object_branch"):
            check((v[name] >= 1) & (v[name] <= nb), f"{name} outside the branches")
        if self._has_open_days:    # free ends of the branches and qualified events
            b_start, b_end = v["branch_start"], v["branch_end"]
            bl, br = v["branch_open_days_left"], v["branch_open_days_right"]
            numbers = v["branch_number"]
            has_parent = np.isin(numbers, v["branch_link_child"])
            has_child = np.isin(numbers, v["branch_link_parent"])
            day = np.timedelta64(1, "D")
            check((bl >= 0) & (br >= 0), "negative branch open days")
            check(~has_parent | (bl == 0), "open days at a branch start fixed by a split/merge")
            check(~has_child | (br == 0), "open days at a branch end fixed by a split/merge")
            check(b_start - bl * day >= w0, "branch open days before the window start")
            check(b_end + br * day <= w1, "branch open days after the window end")
            check(v["branch_left_censored"] == (at_w0(b_start) | (bl > 0)),
                  "branch_left_censored != window start or open days")
            check(v["branch_right_censored"] == (at_w1(b_end) | (br > 0)),
                  "branch_right_censored != window end or open days")
            minimum = int(self._dataset["event_qualified"].attrs["min_duration_days"])
            check(v["event_qualified"] == (v["event_duration_days"] >= minimum),
                  "event_qualified != event_duration_days >= the track minimum")
        if "object_intensity_mean" in v:
            count, weight = v["object_intensity_valid_cells"], v["object_intensity_valid_measure"]
            check(np.isfinite(count) & (count >= 0) & (count <= v["object_cells"])
                  & (count == np.floor(count)), "invalid intensity cell count")
            check(np.isfinite(weight) & (weight >= 0)
                  & (weight <= v["object_area"] * (1 + 1e-12)),
                  "invalid intensity valid measure")
            check((count == 0) == (weight == 0), "intensity denominators disagree")
            for name in ("object_intensity_mean", "object_intensity_max",
                         "object_intensity_cumulative"):
                check(np.isfinite(v[name]) == (count > 0), f"{name}: missing support mismatch")
        if reach and not problems:       # the count follows the merges, checked above
            check(v["event_n_shifted_links"] == _shifted_links(event, dst[moved], merged),
                  "event_n_shifted_links != the links by distance of the event")
        if problems:
            raise InvariantError("; ".join(dict.fromkeys(problems)))

    def check_against(self, objects: ObjectField, *, scratch_dir: str | PathLike | None = None,
                      max_working_bytes: int | None = None) -> None:
        """Compare with the ObjectField: run ids, nodes and the edges recomputed from its label
        field. It builds the graph again: `scratch_dir` and `max_working_bytes` are those of
        `build_lineage`."""
        require(objects.provenance.run_id == self.source_objects_run_id,
                "source objects run id differs")
        require(objects.grid == self.grid, "grid differs from the objects")
        expected = build_lineage(objects, policy=self.policy, analysis_mode=self.analysis_mode,
                                 merge_rule=self.merge_rule, provenance=self.provenance,
                                 scratch_dir=scratch_dir, max_working_bytes=max_working_bytes)
        a, b = self._dataset, expected._dataset
        names = [*_TRANSITION_VARS, *_NODE_VARS, *(_SHIFT_VARS if self.policy.max_shift_km else ())]
        if self._has_open_days:          # a 0.1 graph keeps the window censoring only
            names += [*_V02_VARS, "event_left_censored", "event_right_censored",
                      "branch_left_censored", "branch_right_censored"]
            stored = int(a["event_qualified"].attrs["min_duration_days"])
            if stored != _track_min_days(objects):
                raise InvariantError(f"event_qualified records a minimum of {stored} days, not "
                                     "the one of the track step of the objects")
        for name in names:
            if not np.array_equal(np.asarray(a[name].values), np.asarray(b[name].values)):
                raise InvariantError(f"{name!r} differs from the graph rebuilt from the objects")


# --- build -----------------------------------------------------------------------------------


def _open_days_as_integers(ds: xr.Dataset) -> xr.Dataset:
    """`ds` with its open-days variables as integer days, as written."""
    # xarray before 2025 decodes ``units: days`` as timedelta on reading; the open days are
    # integer counts of days
    decoded = [name for name in (*_OPEN_VARS, *_BRANCH_OPEN_VARS)
               if name in ds.data_vars and ds[name].dtype.kind == "m"]
    day = np.timedelta64(1, "D")
    for name in decoded:
        values = np.asarray(ds[name].values)
        whole = ~np.isnat(values)
        whole[whole] = values[whole] % day == np.timedelta64(0, "ns")
        require(bool(whole.all()), f"{name!r} must hold whole days", SchemaError)
    return ds.assign({name: (ds[name].dims, (ds[name].values // day).astype(np.int64),
                             {"units": "days", **ds[name].attrs}) for name in decoded})


def _at_window_edge(times, bound: str, *, exact: bool = True) -> np.ndarray:
    """Whether each of `times` is the window edge `bound`. Exact by default; with
    ``exact=False`` it compares at the precision the edge was written with (to the second),
    for graphs of schema 0.1 only: xHW 0.0.1 accepted a daily axis with a fraction of a second
    and marked the window censoring by position; since 0.1.0 a daily axis holds whole
    seconds."""
    if exact:
        return np.asarray(times) == np.datetime64(bound, "ns")
    edge = np.datetime64(bound)
    return np.asarray(times).astype(edge.dtype) == edge


def _check_window_censoring(ds: xr.Dataset, window_start: str, window_end: str) -> None:
    """A graph without open days (schema 0.1) is censored by the window only: the flags of its
    events and branches must say exactly that, or its catalog would contradict them."""
    bounds = (("left", "start", window_start), ("right", "end", window_end))
    for kind in ("event", "branch"):
        for side, edge, bound in bounds:
            flags = np.asarray(ds[f"{kind}_{side}_censored"].values, bool)
            edges = _at_window_edge(ds[f"{kind}_{edge}"].values, bound, exact=False)
            require(np.array_equal(flags, edges),
                    f"{kind}_{side}_censored of a LineageGraph without open days must mark "
                    "the window edge only", SchemaError)


def _as_declared(ds: xr.Dataset, version: str) -> xr.Dataset:
    """The graph with the variables of its declared schema version: those of that version are
    required, those of later versions are not part of it and are left out, so the version, the
    censoring and the tracked catalog follow what the file declares (0.1: window censoring;
    0.2: open days of events and branches, and qualified events)."""
    if parse_version(version)[1] < 2:      # also when they come as coordinates
        return ds.drop_vars([name for name in _V02_VARS if name in ds.variables])
    missing = [name for name in _V02_VARS if name not in ds.data_vars]
    require(not missing, f"a LineageGraph of schema {version} needs {missing}", SchemaError)
    return ds


def _track_min_days(objects: ObjectField) -> int:
    """Minimum duration (days) of the track step of the recipe of `objects`; 1 when the
    objects were not tracked (ingested, or a recipe without a track step)."""
    recipe = objects.recipe
    if recipe is None or not recipe.has_track:
        return 1
    return int(recipe.steps[-1].min_duration_days or 1)


def _days_with_holes(labels: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Whether, each day, some cell that has a patch at some time has no data."""
    used = labels.max(axis=0) > 0
    return np.concatenate([(~valid[a:b] & used).any(axis=(1, 2)) for a, b in blocks(valid.shape)])


def _open_days(labels: np.ndarray, valid: np.ndarray, holes: np.ndarray, table,
               event: np.ndarray, merged: np.ndarray, start: np.ndarray, end: np.ndarray,
               gap: int):
    """Days open for missing data next to the ends of every event.

    For the last day e of event i, C_e are the cells of the objects of the event that day (in
    monitoring, those of the events it absorbed too). Walking e+1, e+2, ...: a day is open if
    some cell of C_e has no data (``valid`` of the objects is False); the walk stops after more
    than `gap` days in a row without an open day, or at the end of the source (in monitoring,
    the cut). The result is the distance from e to the last open day (0 if none). The same
    backwards from the first day. The walks of all the events advance together, in one pass over
    the days each way, and look at ``valid`` on the days `holes` (`_days_with_holes`) only."""
    T, k = labels.shape[0], start.size
    left, right = np.zeros(k, np.int64), np.zeros(k, np.int64)
    first, after = _families(merged)
    for origin, step, out in ((end, 1, right), (start, -1, left)):
        order = np.argsort(origin, kind="stable")
        at = np.searchsorted(origin[order], np.arange(T + 1))
        walks: list[list] = []          # event, its cells, last open day, days since then
        for d in range(T)[::step]:
            if walks:
                has_data, going = valid[d].ravel() if holes[d] else None, []
                for walk in walks:
                    if has_data is not None and not has_data[walk[1]].all():
                        walk[2:] = d, 0
                    else:
                        walk[3] += 1
                    if walk[3] <= gap:
                        going.append(walk)
                    else:
                        out[walk[0]] = abs(walk[2] - origin[walk[0]])
                walks = going
            here = order[at[d]:at[d + 1]]
            if not here.size:
                continue
            day = labels[d].ravel()
            cells = np.flatnonzero(day)
            # the cells of an event and of those it absorbed are together in this order
            own = first[event[table.base[d]:table.base[d + 1]]][day[cells] - 1]
            by = np.argsort(own, kind="stable")
            cells, own = cells[by], own[by]
            # copies: a view would keep the cells of every patch of the day
            groups = [cells[a:b].copy() for a, b in zip(np.searchsorted(own, first[here + 1]),
                                                        np.searchsorted(own, after[here + 1]))]
            walks += [[i, mine, d, 0] for i, mine in zip(here.tolist(), groups)]
        for walk in walks:
            out[walk[0]] = abs(walk[2] - origin[walk[0]])
    return left, right


def _field_variable(field, objects: ObjectField) -> xr.Variable:
    """The intensity field with the dims in the order of the objects, once checked that its
    cells and days are theirs. Its values are not read, unless they are not numbers: those are
    all converted here."""
    g, ods = objects.grid, objects.dataset
    require(isinstance(field, xr.DataArray), "field must be an xarray.DataArray")
    dims = (g.time_dim, *g.spatial_dims)
    require(set(field.dims) == set(dims), f"field must have the dims {dims}")
    for dim in dims:
        require(field.sizes[dim] == ods.sizes[dim],
                f"field dimension {dim!r} must have the size of the objects")
    names = {g.time_dim, *(d for d in g.spatial_dims if d in ods.coords)}
    names.update(n for n in (g.coords.lat, g.coords.lon, g.coords.depth, g.coords.along)
                 if n is not None)
    for name in sorted(names):
        require(name in field.coords, f"field coordinate {name!r} is missing; supply the "
                "objects' coordinates after explicitly aligning the field")
        a, b = field[name], ods[name]
        require(set(a.dims) == set(b.dims) and all(a.sizes[d] == b.sizes[d] for d in a.dims),
                f"field coordinate {name!r} has incompatible dimensions")
        require(a.transpose(*b.dims).variable.equals(b.variable),
                f"field coordinate {name!r} differs from the objects; explicitly align "
                "the field before calling build_lineage or maps (no automatic reordering)")
    var = field.transpose(*dims).variable
    if var.dtype.kind in "biuf":
        return var
    return xr.Variable(var.dims, np.asarray(var.values, dtype=float))


def _volume_extras(objects: ObjectField) -> dict:
    """Column of every cell of the flat view, the horizontal area of each column (object
    tracking, or 1 per column without an area measure) and the depth of every cell.
    """
    g, ods = objects.grid, objects.dataset
    nz, ny, nx = (ods.sizes[d] for d in g.spatial_dims)
    rows = np.arange(nz * ny)
    columns = ((rows % ny)[:, None] * nx + np.arange(nx)[None, :]).ravel()
    if g.cell_measure.kind == "area":
        column_weight = np.asarray(ods[g.cell_measure.var].transpose(*g.spatial_dims[1:]).values,
                                   float).ravel()
        column_unit = "m2"
    else:
        column_weight, column_unit = np.ones(ny * nx), "1"
    depth = build_geometry(ods, g)[2]["depth"].ravel()
    return {"columns": columns, "column_weight": column_weight, "column_unit": column_unit,
            "depth": depth, "depth_units": ods[g.vertical.coordinate].attrs.get("units", "m")}


def _group_vars(ds, prefix, dim, own, k, m, parent, labels, weights, table, times, unit,
                support, along_units, extra, with_intensity, weighted, field_units):
    """Level-1 variables of the branches or the events  from the metrics of their daily tables
    (`m`); the footprint is propagated through the merge forest (`parent`).
    """
    T = labels.shape[0]
    stamp = (lambda i: times[i]) if k else (lambda i: times[:0])
    ds[f"{prefix}_number"] = (dim, np.arange(1, k + 1, dtype=np.int32))
    ds[f"{prefix}_start"] = (dim, stamp(m["start"]))
    ds[f"{prefix}_end"] = (dim, stamp(m["end"]))
    duration = (m["end"] - m["start"] + 1).astype(np.int64)
    ds[f"{prefix}_duration_days"] = (dim, duration)
    ds[f"{prefix}_active_days"] = (dim, m["active"].astype(np.int64))
    ds[f"{prefix}_bridged_days"] = (dim, duration - m["active"].astype(np.int64))
    if prefix == "event":
        ds["event_n_objects"] = (dim, m["n"].astype(np.int64))
        ds["event_n_splits"] = (dim, m["split"].astype(np.int64))
        ds["event_n_merges"] = (dim, m["merge"].astype(np.int64))
    ds[f"{prefix}_left_censored"] = (dim, m["start"] == 0)
    ds[f"{prefix}_right_censored"] = (dim, m["end"] == T - 1)
    foot = lm.footprint_metrics(labels, weights, table, own, k,
                                parent=parent, columns=extra.get("columns"),
                                column_weight=extra.get("column_weight"),
                                depth=extra.get("depth"))
    ds[f"{prefix}_area_max"] = (dim, m["size_max"], {
        "units": unit, "long_name": "largest daily size (length, area or volume)"})
    ds[f"{prefix}_peak_area_day"] = (dim, stamp(m["peak_day"]))
    ds[f"{prefix}_area_days"] = (dim, m["size_days"], {
        "units": f"{unit} day", "long_name": "daily sizes summed over days (not the footprint)"})
    ds[f"{prefix}_footprint"] = (dim, foot["footprint"], {
        "units": unit, "long_name": "union of the cells occupied at some time"})
    ds[f"{prefix}_net_displacement"] = (dim, m["net_displacement"], {
        "units": along_units, "long_name": "distance between the first and the last daily "
                                           "centroid (horizontal; along the line on a line)"})
    ds[f"{prefix}_path_length"] = (dim, m["path_length"], {
        "units": along_units, "long_name": "summed distance between consecutive daily "
                                           "centroids (horizontal; along the line on a line)"})
    ds[f"{prefix}_provisional"] = (dim, m["provisional"] > 0)
    if support == "volume":
        ds[f"{prefix}_net_vertical_displacement"] = (dim, m["net_vertical_displacement"], {
            "units": extra["depth_units"], "long_name": "depth of the last daily centroid minus "
                                                        "that of the first (positive = deeper)"})
        ds[f"{prefix}_vertical_path_length"] = (dim, m["vertical_path_length"], {
            "units": extra["depth_units"]})
        ds[f"{prefix}_footprint_horizontal"] = (dim, foot["footprint_horizontal"], {
            "units": extra["column_unit"],
            "long_name": "union of the columns occupied at some level"})
        ds[f"{prefix}_depth_min"] = (dim, foot["depth_min"], {"units": extra["depth_units"]})
        ds[f"{prefix}_depth_max"] = (dim, foot["depth_max"], {"units": extra["depth_units"]})
    if with_intensity:
        method = ("cell measure x day: mean (weighted)" if weighted
                  else "cell-days: mean (unweighted, an approximation)")
        ds[f"{prefix}_intensity_max"] = (dim, m["intensity_max"], {"units": field_units})
        ds[f"{prefix}_intensity_mean"] = (dim, m["intensity_mean"],
                                          {"units": field_units, "cell_methods": method})
        ds[f"{prefix}_intensity_cumulative"] = (dim, m["intensity_cumulative"],
                                                {"units": f"{field_units} {unit} day"})
        peak = m["peak_intensity_day"]
        out = np.full(k, np.datetime64("NaT", "ns"))
        out[peak >= 0] = times[peak[peak >= 0]]
        ds[f"{prefix}_peak_intensity_day"] = (dim, out)


def build_lineage(objects: ObjectField, *, policy: LinkPolicy | None = None,
                  analysis_mode: str | None = None, merge_rule: str = "new_event",
                  field: xr.DataArray | None = None, weighted: bool = True,
                  provenance: Provenance | None = None, scratch_dir: str | PathLike | None = None,
                  max_working_bytes: int | None = None) -> LineageGraph:
    """Genealogy of the daily patches of `objects` (genealogy).

    `policy` defaults to the policy of the recipe's track step (`LinkPolicy.from_track`), so
    the retrospective spacetime events are the ``track_id`` of object tracking (when its
    minimum duration is 1), or to `LinkPolicy` when the objects were not tracked.
    `analysis_mode` defaults to that of the objects. `merge_rule` (monitoring):
    ``"new_event"`` (default) freezes the events that join and opens a new one; ``"survivor"``
    keeps the dominant one, as object tracking does with tracks. `field` (off by default) adds
    intensity metrics: a DataArray on the grid and days of the objects, for example
    ``mask.intensity``; the daily spatial mean is weighted by the cell measure unless
    ``weighted=False``.

    It goes over the maps of the objects by blocks of days. Lazy ones (the objects were opened
    from a file with ``chunks``) are copied, 5 bytes per cell and day, and so is a lazy `field`
    whose chunks hold too many days to be read by days. `scratch_dir` and `max_working_bytes`
    say where to and how much, as in `build_objects`.
    """
    require(isinstance(objects, ObjectField), "objects must be an ObjectField")
    require(objects.has_label, "the ObjectField has no patches (no segment step)")
    if policy is None:
        recipe = objects.recipe
        policy = (LinkPolicy.from_track(recipe.steps[-1]) if recipe is not None
                  and recipe.has_track else LinkPolicy())
    require(isinstance(policy, LinkPolicy), "policy must be a LinkPolicy")
    mode = objects.analysis_mode if analysis_mode is None else analysis_mode
    check_choice("analysis_mode", mode, ("retrospective", "monitoring"))
    # the objects carry no BaselineSpec: only monitoring objects (whose baseline was checked
    # when they were built or ingested) may feed a monitoring graph
    require(mode == "retrospective" or objects.analysis_mode == "monitoring",
            "a monitoring lineage needs objects built in monitoring mode")
    check_choice("merge_rule", merge_rule, MERGE_RULES)
    _track.check_join_rule(policy.join_rule, policy.max_gap_days, mode, policy.max_shift_km)
    _track.check_shift(policy.max_shift_km, objects.grid.support)
    g, ods = objects.grid, objects.dataset
    field_var = _field_variable(field, objects) if field is not None else None
    maps = [ods["label"].variable, ods["valid"].variable]
    if field is not None and not reads_by_days(field_var):
        maps.append(field_var)
    store = open_store(sum(v.size * v.dtype.itemsize for v in maps if not in_memory(v)),
                       scratch_dir, max_working_bytes, "the maps of the objects")
    label, valid, *field_values = load(maps, store)
    if field_values:
        field_var = xr.Variable(field_var.dims, *field_values)
    labels, weights, unit, table = field_arrays(objects, label)
    valid = valid.reshape(labels.shape)
    node_int = (lm.node_intensity(labels, weights, table, Days(field_var, labels.shape[1]),
                                  weighted) if field is not None else None)
    n, T = table.n, labels.shape[0]
    times = ods[g.time_dim].values
    cells_per_day = labels.shape[1] * labels.shape[2]
    xyz = (_track.shift_points(labels, *_morph.cell_coords(*_morph.axes(ods, g)))
           if policy.max_shift_km else None)
    e, _ = _edges(labels, weights, table, policy, xyz)
    src, dst, linked = e["src"], e["dst"], e["linked"]
    by_area = policy.tie_rule == "largest_area"

    in_deg = np.bincount(dst[linked], minlength=n)
    out_deg = np.bincount(src[linked], minlength=n)
    node_type = _node_types(in_deg, out_deg)
    score = _track.measure(policy.dominance_measure, e["shared"], table.area[src],
                           table.area[dst])
    idx = np.flatnonzero(linked)
    dom_src, tie_src = _dominance(src[idx], dst[idx], score[idx], table.area[dst[idx]], n, by_area)
    dom_dst, tie_dst = _dominance(dst[idx], src[idx], score[idx], table.area[src[idx]], n, by_area)
    flags = {name: np.zeros(src.size, bool) for name in
             ("is_dominant_for_source", "is_dominant_for_target", "dominant_tied")}
    flags["is_dominant_for_source"][idx] = dom_src
    flags["is_dominant_for_target"][idx] = dom_dst
    flags["dominant_tied"][idx] = (dom_src & tie_src) | (dom_dst & tie_dst)

    cont = linked & (out_deg[src] == 1) & (in_deg[dst] == 1)
    branch = (_components(table, src[cont], dst[cont], cells_per_day) if n
              else np.zeros(0, np.int32))
    split_merge = linked & ~cont
    link_pairs = np.unique(np.stack([branch[src[split_merge]], branch[dst[split_merge]]], 1)
                           .reshape(-1, 2), axis=0) if n else np.zeros((0, 2), np.int32)

    if mode == "retrospective":
        event = (_components(table, src[linked], dst[linked], cells_per_day) if n
                 else np.zeros(0, np.int32))
        merged = np.zeros(int(event.max()) + 1 if n else 1, np.int32)
    else:
        event, merged = _monitoring_events(n, src[linked], dst[linked], score[linked],
                                           table.area, merge_rule, by_area)
    k = merged.size - 1
    nb = int(branch.max()) if n else 0
    day = table.day

    # provisional (monitoring): the result of the last days can still change
    delay = max(int(objects.final_after_days), int(policy.max_gap_days))
    provisional = (day >= T - 1 - delay) if mode == "monitoring" else np.zeros(n, bool)

    ds = xr.Dataset()
    ds["source_object"] = (TRANSITION_DIM, src)
    ds["target_object"] = (TRANSITION_DIM, dst)
    ds["source_time"] = (TRANSITION_DIM, times[day[src]])
    ds["target_time"] = (TRANSITION_DIM, times[day[dst]])
    ds["gap_days"] = (TRANSITION_DIM, e["gap"])
    ds["shared"] = (TRANSITION_DIM, e["shared"], {"units": unit,
                                                   "long_name": "shared cell measure"})
    for name in MEASURES:
        ds[name] = (TRANSITION_DIM, e[name], {"units": "1"})
    ds["linked"] = (TRANSITION_DIM, linked)
    if policy.max_shift_km:
        ds["shift_km"] = (TRANSITION_DIM, e["shift"], {
            "units": "km", "long_name": "distance between the nearest cells of a link by "
                                        "distance (shared = 0); 0 on an edge with shared cells"})
        ds["event_n_shifted_links"] = (
            EVENT_DIM, _shifted_links(event, dst[e["shared"] == 0], merged).astype(np.int64),
            {"long_name": "links by distance (no shared cells) of the event"})
    for name, values in flags.items():
        ds[name] = (TRANSITION_DIM, values)

    ds["object_time"] = (OBJECT_DIM, times[day])
    ds["object_label"] = (OBJECT_DIM, table.label.astype(np.int32))
    ds["in_degree"] = (OBJECT_DIM, in_deg.astype(np.int64))
    ds["out_degree"] = (OBJECT_DIM, out_deg.astype(np.int64))
    ds["node_type"] = (OBJECT_DIM, node_type)
    ds["is_split"] = (OBJECT_DIM, out_deg >= 2)
    ds["is_merge"] = (OBJECT_DIM, in_deg >= 2)
    ds["object_branch"] = (OBJECT_DIM, branch.astype(np.int32))
    ds["object_spacetime_event"] = (OBJECT_DIM, event.astype(np.int32))
    ds["provisional"] = (OBJECT_DIM, provisional)
    backend = (np.asarray(ods["object_external_id"].values, np.int64)
               if "object_external_id" in ods else np.full(n, -1, np.int64))
    ds["backend_id"] = (OBJECT_DIM, backend, {"long_name": "identifier of the external method "
                                              "(object_external_id), -1 when built by xHW"})

    # node attributes the series and the metrics use (copied from the ObjectField)
    ds["object_area"] = ods["object_area"].variable
    ds["object_cells"] = ods["object_cells"].variable
    names = {"line": ("object_along",), "surface": ("object_lat", "object_lon"),
             "volume": ("object_lat", "object_lon", "object_depth")}[g.support]
    for name in names:
        ds[name] = ods[name].variable
    coords = {name.split("_", 1)[1]: np.asarray(ods[name].values, float) for name in names}
    field_units = field.attrs.get("units", "") if field is not None else ""
    if node_int is not None:
        method = ("cell measure: mean (weighted)" if weighted
                  else "cells: mean (unweighted, an approximation)")
        ds["object_intensity_valid_cells"] = (
            OBJECT_DIM,
            node_int["count"].astype(np.int64),
            {"units": "1", "long_name": "cells with finite field"},
        )
        ds["object_intensity_valid_measure"] = (
            OBJECT_DIM,
            node_int["weight"],
            {"units": unit, "long_name": "finite field support"},
        )
        ds["object_intensity_max"] = (OBJECT_DIM, node_int["max"], {"units": field_units})
        ds["object_intensity_mean"] = (OBJECT_DIM, node_int["mean"],
                                       {"units": field_units, "cell_methods": method})
        ds["object_intensity_cumulative"] = (OBJECT_DIM, np.where(
            node_int["count"] > 0, node_int["cumulative"], np.nan),
                                             {"units": f"{field_units} {unit} day"})

    # branches and events: every node in its own group; in monitoring an event also covers the
    # events merged into it, through daily tables propagated up the merge forest
    columns = lm.node_columns(table, g.support, coords, node_int, weighted, flags={
        "split": out_deg >= 2, "merge": in_deg >= 2, "provisional": provisional})
    extra = _volume_extras(objects) if g.support == "volume" else {}
    along_units = ods["object_along"].attrs.get("units", "") if g.support == "line" else "m"
    b0 = (branch - 1).astype(np.int64)
    e0 = (event - 1).astype(np.int64)
    parent = merged[1:].astype(np.int64) - 1
    for prefix, dim, own, kk, par in (("branch", BRANCH_DIM, b0, nb, None),
                                      ("event", EVENT_DIM, e0, k, parent)):
        tables = lm.group_tables(own, day, columns, kk, T, par)
        metrics = lm.table_metrics(*tables, kk, g.support)
        _group_vars(ds, prefix, dim, own, kk, metrics, par, labels, weights, table, times,
                    unit, g.support, along_units, extra, node_int is not None, weighted,
                    field_units)
    bevent = np.zeros(nb, np.int32)
    bevent[b0] = event              # nodes are in time order: the event of the last node wins
    ds["branch_spacetime_event"] = (BRANCH_DIM, bevent)
    ds["branch_link_parent"] = (BRANCH_LINK_DIM, link_pairs[:, 0].astype(np.int32))
    ds["branch_link_child"] = (BRANCH_LINK_DIM, link_pairs[:, 1].astype(np.int32))
    ds["event_n_branches"] = (EVENT_DIM, lm.union_counts(e0, branch, k, parent))
    ds["event_merged_into"] = (EVENT_DIM, merged[1:].astype(np.int32))
    # censoring by missing data next to the ends of the events; branches unchanged
    first = np.searchsorted(times, ds["event_start"].values)
    last = np.searchsorted(times, ds["event_end"].values)
    holes = _days_with_holes(labels, valid)
    open_left, open_right = _open_days(labels, valid, holes, table, event, merged, first, last,
                                       int(policy.max_gap_days))
    for name, values in zip(_OPEN_VARS, (open_left, open_right)):
        ds[name] = (EVENT_DIM, values, {"units": "days", "long_name": _OPEN_LONG_NAMES[name]})
    ds["event_left_censored"] = (EVENT_DIM, np.asarray(ds["event_left_censored"].values)
                                 | (open_left > 0))
    ds["event_right_censored"] = (EVENT_DIM, np.asarray(ds["event_right_censored"].values)
                                  | (open_right > 0))
    # the free ends of the branches (no parent branch at the start, no child at the end) are
    # censored by missing data like the ends of an event; an end fixed by a split or a merge is
    # structural and stays known
    b_first = np.searchsorted(times, ds["branch_start"].values)
    b_last = np.searchsorted(times, ds["branch_end"].values)
    b_left, b_right = _open_days(labels, valid, holes, table, branch, np.zeros(nb + 1, np.int64),
                                 b_first, b_last, int(policy.max_gap_days))
    numbers = np.arange(1, nb + 1)
    b_left = np.where(np.isin(numbers, link_pairs[:, 1]), 0, b_left)
    b_right = np.where(np.isin(numbers, link_pairs[:, 0]), 0, b_right)
    for name, values in zip(_BRANCH_OPEN_VARS, (b_left, b_right)):
        ds[name] = (BRANCH_DIM, values,
                    {"units": "days", "long_name": _BRANCH_OPEN_LONG_NAMES[name]})
    ds["branch_left_censored"] = (BRANCH_DIM, np.asarray(ds["branch_left_censored"].values)
                                  | (b_left > 0))
    ds["branch_right_censored"] = (BRANCH_DIM, np.asarray(ds["branch_right_censored"].values)
                                   | (b_right > 0))
    # an event shorter than the minimum duration of the recipe's track step is marked, not
    # removed: object tracking keeps its patches without a track_id, and the tracked catalog
    # leaves it out
    minimum = _track_min_days(objects)
    ds["event_qualified"] = (EVENT_DIM, np.asarray(ds["event_duration_days"].values) >= minimum,
                             {"long_name": "event lasts the minimum duration of the track step",
                              "min_duration_days": minimum})

    if provenance is None:
        provenance = Provenance.new(parents=(objects.provenance.run_id,), steps=(ProcessingStep(
            name="build_lineage", params=(("analysis_mode", mode), ("merge_rule", merge_rule),
                                          ("policy_id", policy.spec_id))),))
    return LineageGraph._make(
        ds, grid=g, policy=policy, analysis_mode=mode, merge_rule=merge_rule,
        provenance=provenance, definition_id=objects.definition_id,
        baseline_id=objects.baseline_id, source_objects_run_id=objects.provenance.run_id,
        source_mask_run_id=objects.source_mask_run_id,
        final_after_days=int(objects.final_after_days) if mode == "monitoring" else 0,
        window_start=str(np.datetime_as_string(times[0], unit="s")),
        window_end=str(np.datetime_as_string(times[-1], unit="s")))
