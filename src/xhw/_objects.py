# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""ObjectField and `build_objects`: segmentation and overlap tracking of an XMask (object
tracking).

A recipe (`SpatialRecipe`) runs over a boolean working field that starts as ``exceedance`` or
``event_membership`` restricted to valid cells. The XMask is never modified : everything the
recipe adds or removes is recorded in ``added`` and ``removed`` of the resulting ObjectField,
and cells that are not valid never enter a patch.

Lines (x), surfaces (y, x) and volumes (z, y, x) on structured grids are supported; the
neighbours are those of the index grid, so curvilinear (2-D latitude and longitude) and static
sigma grids (3-D thickness and depth) need nothing more than their weights and coordinates. In
a volume the cell measure is the cell volume (m3, from ``area x thickness`` or a volume measure)
and the tables add the depth of the centroid; on a line it is a length and the tables hold the
along-line coordinate of the centroid. Tracking works on the flattened view (time, z*y, x): two
cells overlap when they are the same cell on two days.

Result variables (dimensions ``(time, *spatial_dims)`` unless stated): ``processed_mask``,
``added``, ``removed``, ``valid``; ``label`` (daily patches, 0 = background, present if the
recipe segments); ``track_id`` (present if it tracks); tables along ``object`` (one row per
daily patch) and ``track`` (one row per tracked object). The maps are
computed by blocks of days, once, and are NumPy arrays in memory or in temporary files (see
`_maps`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from os import PathLike

import numpy as np
import xarray as xr

from . import _morph, _track
from ._detect import persist_array
from ._errors import InvariantError, NotSupportedError, SchemaError, XHWDataQualityWarning, warn
from ._maps import blocks, open_store, pieces
from ._mask import (
    MISSING_DATA,
    NEVER,
    UNKNOWN,
    XMask,
    baseline_available_from,
    check_entity,
    check_monitoring_inputs,
    check_stored_id,
    instant_key,
    latest,
    load_attr_json,
    mask_inputs_end,
    read_only,
    strip_xhw_attrs,
)
from ._recipe import MinArea, SpatialRecipe
from ._schema import CONVENTIONS, SCHEMA_VERSIONS, check_choice, check_serializable_attrs, require
from ._specs import GridSpec, ProcessingStep, Provenance

OBJECT_DIM, TRACK_DIM = "object", "track"
_DISCARD_WARNING = 0.9      # fraction of patches a minimum area may discard before it warns
_OBJECT_VARS = ("object_time", "object_label", "object_track", "object_area", "object_cells")
_SUPPORT_OBJECT_VARS = {"line": ("object_along",), "surface": ("object_lat", "object_lon"),
                        "volume": ("object_lat", "object_lon", "object_depth")}
_TRACK_VARS = ("track_number", "track_start", "track_end", "track_duration_days",
               "track_active_days", "track_bridged_days", "track_area_max", "track_area_mean",
               "track_area_days", "track_n_multi_overlap_days", "track_left_censored",
               "track_right_censored", "track_qualified", "track_parent", "track_merged_into")
_MAP_VARS = ("label", "track_id", "valid", "processed_mask", "added", "removed")
_FIELD_ATTRS = ("Conventions", "xhw_schema", "xhw_schema_version", "xhw_grid", "xhw_recipe",
                "xhw_provenance", "definition_id", "baseline_id", "source_mask_run_id",
                "analysis_mode", "origin", "final_after_days", "window_start", "window_end",
                "recipe_id", "source_layer")


# --- weights, tables -------------------------------------------------------------------------


def cell_weights(ds: xr.Dataset, grid: GridSpec) -> tuple[np.ndarray, str]:
    """Cell measure over the spatial dims and its unit: m (length of a line), object tracking
    (surface area), genealogy (volume of a volume grid: area x thickness or a volume measure)
    or '1' (cell count).
    """
    measure = grid.cell_measure
    if grid.support == "line":
        if measure.kind == "length":
            return np.asarray(ds[measure.var].transpose(*grid.spatial_dims).values,
                              dtype=float), "m"
        require(measure.kind == "unit", "a line needs a length or a unit measure",
                NotSupportedError)
        return np.ones(tuple(ds.sizes[d] for d in grid.spatial_dims)), "1"
    if grid.support == "volume":
        shape = tuple(ds.sizes[d] for d in grid.spatial_dims)
        if measure.kind == "unit":
            return np.ones(shape), "1"
        if measure.kind == "volume":
            w = ds[measure.var]
        else:
            require(measure.kind == "area", "a volume needs an area, a volume or a unit measure",
                    NotSupportedError)
            w = ds[measure.var] * ds[grid.vertical.thickness]
        w = (w * xr.ones_like(ds[grid.domain_mask], dtype=float)).transpose(*grid.spatial_dims)
        return np.asarray(w.values, dtype=float), "m3"
    if measure.kind == "area":
        w = np.asarray(ds[measure.var].transpose(*grid.spatial_dims).values, dtype=float)
        return w, "m2"
    require(measure.kind == "unit", "objects need an area or a unit cell measure",
            NotSupportedError)
    return np.ones(tuple(ds.sizes[d] for d in grid.spatial_dims)), "1"


def flat(a: np.ndarray) -> np.ndarray:
    """(time, [z,] y, x) -> (time, z*y, x); a surface is unchanged. Volume cells keep their
    raster order (z, y, x), so the first cell of an object is the same in both views.
    """
    return a.reshape(a.shape[0], -1, a.shape[-1])


def make_table(labels: np.ndarray, weights: np.ndarray, lat: np.ndarray, lon: np.ndarray,
               counts: np.ndarray | None = None):
    """Object table of a label field plus per-object centroid (area-weighted spherical mean).
    `labels` and `weights` are the flat view. `lat` and `lon` are the coordinates of every
    cell of that view, shaped like the weights, or 1-D (one per row and one per column);
    ``None`` skips the centroid (lines).
    """
    days, ny, nx = labels.shape
    if counts is None:
        counts = labels.reshape(days, -1).max(axis=1).astype(np.int64)
    base = np.concatenate(([0], np.cumsum(counts)))
    n = int(base[-1])
    tt, yy, xx = np.nonzero(labels)
    gid = base[tt] + labels[tt, yy, xx] - 1
    w = weights[yy, xx]
    cells = np.bincount(gid, minlength=n)
    area = np.bincount(gid, weights=w, minlength=n)
    if lat is None:
        clat = clon = None
    else:
        phi = np.deg2rad(lat[yy] if lat.ndim == 1 else lat[yy, xx])
        lam = np.deg2rad(lon[xx] if lon.ndim == 1 else lon[yy, xx])
        vec = [np.bincount(gid, weights=w * f, minlength=n) for f in (
            np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi))]
        clat = np.rad2deg(np.arctan2(vec[2], np.hypot(vec[0], vec[1])))
        clon = np.rad2deg(np.arctan2(vec[1], vec[0]))
        clon = clon % 360.0 if float(lon.min()) >= 0.0 else clon
    first = np.zeros(n, dtype=np.int64)
    if gid.size:
        unique, index = np.unique(gid, return_index=True)
        first[unique] = (yy * nx + xx)[index]
    day = np.repeat(np.arange(days, dtype=np.int64), counts)
    label = np.arange(n, dtype=np.int64) - base[day] + 1
    table = _track.Table(day=day, label=label, area=area, cells=cells, first_cell=first,
                         base=base)
    return table, clat, clon, (tt, yy, xx, gid)


class TableParts:
    """The object table of a label field and the coordinates of its objects, made one block of
    days after another. `weights` and `geometry` are those of the flat view (see `flat` and
    `build_geometry`); without `geometry` there are no coordinates."""

    def __init__(self, weights: np.ndarray, geometry: dict | None = None) -> None:
        self._weights, self._geometry = weights, geometry or {}
        self._tables: list[_track.Table] = []
        self._columns: list[dict[str, np.ndarray]] = []

    def add(self, labels: np.ndarray):
        """Add the objects of the next days. Returns ``(day, row, column, object)`` of every cell
        of a patch, days and objects numbered within `labels`."""
        weights, geometry = self._weights, self._geometry
        table, lat, lon, cells = make_table(labels, weights, geometry.get("lat"),
                                            geometry.get("lon"))
        columns = {} if lat is None else {"lat": lat, "lon": lon}
        _, yy, xx, gid = cells
        for name in ("along", "depth"):
            if name in geometry:
                at = geometry[name][xx] if name == "along" else geometry[name][yy, xx]
                columns[name] = (np.bincount(gid, weights=weights[yy, xx] * at, minlength=table.n)
                                 / np.maximum(table.area, np.finfo(float).tiny))
        self._tables.append(table)
        self._columns.append(columns)
        return cells

    def result(self) -> tuple[_track.Table, dict[str, np.ndarray]]:
        """The table of all the days and the coordinates of its objects by name."""
        tables = self._tables
        first_day = np.cumsum([0, *(t.base.size - 1 for t in tables)])
        joined = {name: np.concatenate([getattr(t, name) for t in tables])
                  for name in ("label", "area", "cells", "first_cell")}
        table = _track.Table(
            day=np.concatenate([t.day + a for t, a in zip(tables, first_day)]),
            base=np.concatenate(([0], np.cumsum(np.concatenate([np.diff(t.base)
                                                                for t in tables])))), **joined)
        return table, {name: np.concatenate([c[name] for c in self._columns])
                       for name in self._columns[0]}


#: attributes of ``object_area`` that bound the inputs of the areas
AREA_BOUNDS = ("inputs_end", "baseline_available_from")
#: version of the rules that computed them (attribute ``bounds_version``): bounds of an earlier
#: version may hide later inputs (an ingested calibration was dated by its mask), so a monitoring
#: calibration must carry this one and a nested calibration of another version is undated
BOUNDS_VERSION = "2"


def area_bounds(mask: XMask, calibration=None) -> dict[str, str]:
    """Bounds of every input the areas of an ObjectField built on `mask` may depend on
   : ``inputs_end``, the last instant of data (the mask, its interpolation and any
    calibration sample), and ``baseline_available_from``, the first instant at which the
    baselines involved use no later data, plus ``bounds_version``. A calibration array has no
    dates (UNKNOWN), and so has an ObjectField whose bounds are missing or of another version."""
    bounds = {"inputs_end": mask_inputs_end(mask),
              "baseline_available_from": baseline_available_from(mask.baseline)}
    other = dict.fromkeys(AREA_BOUNDS, UNKNOWN)
    if calibration is None:
        other = bounds
    elif isinstance(calibration, ObjectField) and "object_area" in calibration.dataset:
        nested = calibration.dataset["object_area"].attrs
        if nested.get("bounds_version") == BOUNDS_VERSION:
            other = {k: nested.get(k, UNKNOWN) for k in AREA_BOUNDS}
        if calibration.origin != "xhw":         # labels made elsewhere: their days unknown
            other["inputs_end"] = UNKNOWN
    return {**{k: latest(bounds[k], other[k]) for k in AREA_BOUNDS},
            "bounds_version": BOUNDS_VERSION}


def check_calibration(calibration, start) -> None:
    """In monitoring, a calibration ObjectField may only depend on data before the window
    start `start` and on baselines available by then."""
    require(calibration.origin == "xhw",
            "in monitoring, the `calibration` ObjectField must be built by xHW: the labels of "
            "ingested objects were made elsewhere and xHW cannot tell which days they used")
    ds = calibration.dataset
    attrs = ds["object_area"].attrs if "object_area" in ds else {}
    current = attrs.get("bounds_version") == BOUNDS_VERSION
    end = attrs.get("inputs_end", UNKNOWN) if current else UNKNOWN
    since = attrs.get("baseline_available_from", UNKNOWN) if current else UNKNOWN
    require(UNKNOWN not in (end, since),
            "in monitoring, the `calibration` ObjectField must record the dates of its inputs; "
            "this one was built before they were recorded (or with an earlier version of them) "
            "or from an array of areas: run build_objects again on its mask")
    require(since != NEVER and instant_key(since) <= instant_key(start),
            "in monitoring, the `calibration` ObjectField depends on a baseline that uses data "
            f"after the window start (available from {since})")
    require(instant_key(end) < instant_key(start),
            "in monitoring, the `calibration` ObjectField must end before the window, "
            "including its interpolation and the sample it was calibrated with (its inputs end "
            f"{end})")


def _calibration_areas(calibration, unit: str) -> np.ndarray:
    """Patch areas of a frozen calibration sample: an ObjectField or an array of areas."""
    if isinstance(calibration, ObjectField):
        require("object_area" in calibration.dataset,
                "the calibration ObjectField has no patches (no segment step)")
        found = calibration.dataset["object_area"].attrs.get("units")
        require(found == unit, f"calibration areas are in {found!r}, the field uses {unit!r}")
        return np.asarray(calibration.dataset["object_area"].values, dtype=float)
    return np.asarray(calibration, dtype=float).ravel()


def _cut(spec: MinArea, domain_weight: float, unit: str, sample: np.ndarray | None) -> float:
    """Minimum area (in cell-measure units) of a patch; the patches below it are discarded.
    `sample` holds the areas a percentile refers to (0 if there are none)."""
    if spec.kind == "none":
        return 0.0
    if spec.kind == "cells":            # compared with the cell count, not the measure
        return float(spec.value)
    if spec.kind == "domain_fraction":
        return spec.value / 100.0 * domain_weight
    want = {"absolute_km": "m", "absolute_km3": "m3"}.get(spec.kind, "m2")
    require(unit == want or spec.kind == "percentile" and spec.floor_km2 is None,
            f"min_area {spec.kind!r} needs a cell measure in {want} (the grid has {unit!r})")
    if spec.kind == "absolute_km":
        return spec.value * 1e3
    if spec.kind == "absolute_km2":
        return spec.value * 1e6
    if spec.kind == "absolute_km3":
        return spec.value * 1e9
    if sample.size == 0:
        return 0.0
    cut = float(np.percentile(sample, spec.value))
    return max(cut, spec.floor_km2 * 1e6) if spec.floor_km2 is not None else cut


def _apply_cut(labels, table, keep):
    """Drop the patches where `keep` is False and renumber each day 1..n_t."""
    cum = np.cumsum(keep)
    before = np.concatenate(([0], cum))[table.base[:-1]]
    new = (cum - before[table.day]).astype(np.int32)
    out = np.zeros_like(labels)
    tt, yy, xx = np.nonzero(labels)
    gid = table.base[tt] + labels[tt, yy, xx] - 1
    ok = keep[gid]
    out[tt[ok], yy[ok], xx[ok]] = new[gid[ok]]
    return out


# --- the container ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ObjectField:
    """Segmentation (and tracking) result of one XMask under one recipe.

    Build it with `build_objects`; read a serialized one with ``from_dataset(ds)``.
    ``origin="external"`` marks objects produced elsewhere and ingested with `ingest_objects`
    (their ``recipe`` is None). Cells and areas are in the cell measure of the grid.
    """

    _dataset: xr.Dataset
    grid: GridSpec
    recipe: SpatialRecipe | None
    analysis_mode: str
    provenance: Provenance
    definition_id: str
    baseline_id: str
    source_mask_run_id: str
    origin: str
    final_after_days: int
    source_layer: str
    #: schema version of the product: the one of this package for a built result, the one of
    #: the file for a read one (rewriting it keeps that label)
    schema_version: str = SCHEMA_VERSIONS["ObjectField"]

    @classmethod
    def _make(cls, ds: xr.Dataset, **fields) -> ObjectField:
        ds = strip_xhw_attrs(ds)
        ds.attrs = {k: v for k, v in ds.attrs.items() if k not in _FIELD_ATTRS}
        field = cls(read_only(ds), **fields)
        field._validate()
        return field

    @classmethod
    def from_dataset(cls, ds: xr.Dataset, *, copy: bool = False) -> ObjectField:
        """Read a dataset produced by `to_dataset` (schema policy and ids are enforced).

        The maps of a dataset opened from a file are read now. With ``chunks`` they stay in the
        file until they are used: it must then remain as it is."""
        require(isinstance(ds, xr.Dataset), "expected an xarray.Dataset")
        check_entity(ds, "ObjectField")
        for name in _FIELD_ATTRS[3:]:
            if name in ("xhw_recipe", "recipe_id"):      # absent for externally produced objects
                continue
            require(name in ds.attrs, f"serialized attribute {name!r} is missing", SchemaError)
        grid = GridSpec.from_dict(load_attr_json(ds, "xhw_grid"))
        recipe = (SpatialRecipe.from_dict(load_attr_json(ds, "xhw_recipe"))
                  if ds.attrs.get("xhw_recipe") else None)
        provenance = Provenance.from_dict(load_attr_json(ds, "xhw_provenance"))
        if recipe is not None:
            check_stored_id(ds, "recipe_id", recipe)
        return cls._make(
            ds.copy(deep=True) if copy else ds, grid=grid, recipe=recipe,
            analysis_mode=ds.attrs["analysis_mode"], provenance=provenance,
            definition_id=ds.attrs["definition_id"], baseline_id=ds.attrs["baseline_id"],
            source_mask_run_id=ds.attrs["source_mask_run_id"], origin=ds.attrs["origin"],
            final_after_days=int(ds.attrs["final_after_days"]),
            source_layer=ds.attrs["source_layer"],
            schema_version=str(ds.attrs["xhw_schema_version"]))

    # -- access -------------------------------------------------------------------------

    @property
    def dataset(self) -> xr.Dataset:
        return self._dataset.copy(deep=False)

    @property
    def has_label(self) -> bool:
        return "label" in self._dataset

    @property
    def has_track(self) -> bool:
        return "track_id" in self._dataset

    # -- serialization ------------------------------------------------------------------

    def to_dataset(self) -> xr.Dataset:
        ds = self._dataset.copy(deep=False)
        times = ds[self.grid.time_dim].values
        ds.attrs.update({
            "Conventions": CONVENTIONS,
            "xhw_schema": "ObjectField",
            "xhw_schema_version": self.schema_version,
            "xhw_grid": self.grid.to_json(),
            "xhw_recipe": self.recipe.to_json() if self.recipe is not None else "",
            "xhw_provenance": self.provenance.to_json(),
            "definition_id": self.definition_id,
            "baseline_id": self.baseline_id,
            "source_mask_run_id": self.source_mask_run_id,
            "analysis_mode": self.analysis_mode,
            "origin": self.origin,
            "source_layer": self.source_layer,
            "final_after_days": int(self.final_after_days),
            "window_start": str(np.datetime_as_string(times[0], unit="s")),
            "window_end": str(np.datetime_as_string(times[-1], unit="s")),
        })
        if self.recipe is not None:
            ds.attrs["recipe_id"] = self.recipe.spec_id
        for name in ("processed_mask", "added", "removed", "valid", "track_qualified",
                     "track_left_censored", "track_right_censored"):
            if name in ds:
                ds[name].attrs.update({"flag_values": np.array([0, 1], dtype=np.int8),
                                       "flag_meanings": "false true"})
        ds[self.grid.time_dim].encoding["calendar"] = self.grid.calendar
        return ds

    # -- validation ---------------------------------------------------------------------

    def _validate(self) -> None:
        ds, g = self._dataset, self.grid
        check_choice("analysis_mode", self.analysis_mode, ("retrospective", "monitoring"))
        check_choice("origin", self.origin, ("xhw", "external"))
        check_choice("source_layer", self.source_layer, ("exceedance", "event_membership"))
        require((self.recipe is None) == (self.origin == "external"),
                "a recipe is present exactly when the objects were built by xHW")
        g.check(ds)
        dims = (g.time_dim, *g.spatial_dims)
        for name in ("processed_mask", "added", "removed", "valid"):
            require(name in ds.data_vars, f"required variable {name!r} is missing")
            require(ds[name].dims == dims and ds[name].dtype == bool,
                    f"{name!r} must be boolean with dims {dims}")
        for name in ("label", "track_id"):
            if name in ds.data_vars:
                require(ds[name].dims == dims and ds[name].dtype == np.int32,
                        f"{name!r} must be int32 with dims {dims}")
        require(not self.has_track or self.has_label, "track_id needs label")
        if self.recipe is not None and self.recipe.has_track:
            step = self.recipe.steps[-1]
            _track.check_join_rule(step.rule("join_rule"), step.max_gap_days, self.analysis_mode,
                                   step.max_shift_km or 0.0)
            _track.check_shift(step.max_shift_km or 0.0, g.support)
        if self.has_label:
            for name in _OBJECT_VARS + _SUPPORT_OBJECT_VARS[g.support]:
                require(name in ds.data_vars and ds[name].dims == (OBJECT_DIM,),
                        f"object variable {name!r} is missing or not along {OBJECT_DIM!r}")
        if self.has_track:
            for name in _TRACK_VARS:
                require(name in ds.data_vars and ds[name].dims == (TRACK_DIM,),
                        f"track variable {name!r} is missing or not along {TRACK_DIM!r}")
        check_serializable_attrs("dataset", ds.attrs)
        for name, var in ds.variables.items():
            check_serializable_attrs(f"variable {name!r}", var.attrs)

    def check_invariants(self) -> None:
        """Value rules of the field, the tables and their consistency (one pass over the maps, by
        blocks of days)."""
        ds, g = self._dataset, self.grid
        T = ds.sizes[g.time_dim]
        rules: dict[str, bool] = {}     # in the order they are first checked, broken or not

        def check(ok, message):
            rules[message] = bool(np.all(ok)) and rules.get(message, True)

        largest, cells = self._check_cells(ds, g, T, check)
        if self.has_label:
            self._check_objects(ds, g, T, largest, cells, check)
        if self.has_track:
            self._check_tracks(ds, g, T, check)
        if not all(rules.values()):
            raise InvariantError("; ".join(message for message, ok in rules.items() if not ok))

    def _check_cells(self, ds, g, T, check):
        """The rules of every cell. Returns the largest label of each day and the number of cells
        of each row of the object table."""
        last = self.recipe.steps[-1].op if self.recipe is not None else None
        largest, cells = np.zeros(T, np.int64), np.zeros(0, np.int64)
        if self.has_label:
            day = np.searchsorted(ds[g.time_dim].values, ds["object_time"].values)
            base = np.concatenate(([0], np.cumsum(np.bincount(day, minlength=T))))
            cells = np.zeros(day.size, np.int64)
        if self.has_track:
            qualified = np.concatenate(([False], ds["track_qualified"].values))

        def piece(days, v):
            processed = v["processed_mask"]
            check(~processed | v["valid"], "processed cells outside the valid cells")
            check(~(v["added"] & v["removed"]), "a cell is both added and removed")
            check(~v["added"] | processed, "added cells not in the processed mask")
            check(~v["removed"] | ~processed, "removed cells in the processed mask")
            if not self.has_label:
                return
            label, patch = v["label"], v["label"] > 0
            check(label >= 0, "negative labels")
            check((label == 0) | v["valid"], "patches on invalid cells")
            largest[days] = np.maximum(largest[days], label.reshape(label.shape[0], -1).max(axis=1))
            row = base[days.start + np.nonzero(patch)[0]] + label[patch] - 1
            known = row < cells.size
            check(known, "object_cells != cells of the label field")
            cells[:] += np.bincount(row[known], minlength=cells.size)
            if last in ("segment", "fill_holes"):
                check(patch == processed, "processed_mask != patches")
            if self.has_track:
                check((v["track_id"] == 0) | patch, "tracked cells without a patch")
                if last in (None, "track"):
                    check(processed == qualified[v["track_id"]],
                          "processed_mask != cells of qualified tracks")

        for (days, *_), v in pieces({name: ds[name].variable for name in _MAP_VARS if name in ds}):
            piece(days, v)
        return largest, cells

    def _check_objects(self, ds, g, T, largest, cells, check):
        day = np.searchsorted(ds[g.time_dim].values, ds["object_time"].values)
        number = np.asarray(ds["object_label"].values)
        counts = np.bincount(day, minlength=T)
        check(np.bincount(day, weights=(number > 0), minlength=T) == counts,
              "object labels must be >= 1")
        check(largest == counts, "labels of a day are not 1..n_t (object table disagrees)")
        order = np.lexsort((number, day))
        check(order == np.arange(order.size), "object table not ordered by (day, label)")
        check(cells == ds["object_cells"].values, "object_cells != cells of the label field")
        check(np.asarray(ds["object_area"].values) > 0, "non-positive object areas")

    def _check_tracks(self, ds, g, T, check):
        number = np.asarray(ds["track_number"].values)
        k = number.size
        check(number == np.arange(1, k + 1), "track numbers must be 1..k")
        obj_track = np.asarray(ds["object_track"].values)
        check((obj_track >= 0) & (obj_track <= k), "object_track outside the track table")
        day = np.searchsorted(ds[g.time_dim].values, ds["object_time"].values)
        start, end = np.asarray(ds["track_start"].values), np.asarray(ds["track_end"].values)
        times = ds[g.time_dim].values
        s, e = np.searchsorted(times, start), np.searchsorted(times, end)
        check(s <= e, "track start after end")
        duration = np.asarray(ds["track_duration_days"].values)
        check(duration == e - s + 1, "track_duration_days != end - start + 1")
        active = np.asarray(ds["track_active_days"].values)
        check((active >= 1) & (active <= duration), "track_active_days outside [1, duration]")
        check(np.asarray(ds["track_bridged_days"].values) == duration - active,
              "track_bridged_days != duration - active days")
        member = obj_track > 0
        if member.any():
            t0 = np.full(k, T)
            t1 = np.full(k, -1)
            np.minimum.at(t0, obj_track[member] - 1, day[member])
            np.maximum.at(t1, obj_track[member] - 1, day[member])
            check((t0 == s) & (t1 == e), "track span != span of its objects")
            keys = np.unique(((obj_track[member] - 1).astype(np.int64) * T + day[member]))
            check(np.bincount(keys // T, minlength=k) == active,
                  "track_active_days != days with an object")
        check(np.asarray(ds["track_left_censored"].values) == (s == 0),
              "left censoring != track starting on the first day")
        check(np.asarray(ds["track_right_censored"].values) == (e == T - 1),
              "right censoring != track ending on the last day")
        qualified = np.asarray(ds["track_qualified"].values)
        if self.recipe is not None:
            minimum = self.recipe.steps[-1].min_duration_days
            check(qualified == (duration >= minimum), "track_qualified != duration >= minimum")
        if self.analysis_mode == "retrospective":
            check(qualified, "retrospective objects hold qualified tracks only")
        check(np.asarray(ds["track_parent"].values) >= 0, "negative track_parent")

    def check_against(self, mask: XMask) -> None:
        """Compare with the source mask: ids, grid and ``processed == (source + added) -
        removed`` (computes the mask's data once, in parts). A full rebuild comparison is
        `build_objects` + equality.
        """
        require(mask.definition_id == self.definition_id, "definition_id differs from the mask")
        require(mask.baseline_id == self.baseline_id, "baseline_id differs from the mask")
        require(mask.provenance.run_id == self.source_mask_run_id, "source mask run id differs")
        require(mask.grid == self.grid, "grid differs from the mask")
        ds, md = self._dataset, mask.dataset
        order = (self.grid.time_dim, *self.grid.spatial_dims)
        maps = {"mask_valid": md["valid"], "source": md[self.source_layer],
                **{name: ds[name] for name in ("valid", "added", "removed", "processed_mask")}}
        same = balanced = clean = True
        for _, v in pieces({name: x.transpose(*order).variable for name, x in maps.items()}):
            source = v["source"] & v["mask_valid"]
            same &= bool((v["valid"] == v["mask_valid"]).all())
            balanced &= bool((v["processed_mask"] == ((source | v["added"]) & ~v["removed"])).all())
            clean &= not bool(((v["added"] & source) | (v["removed"] & ~source)).any())
        require(same, "valid differs from the mask")
        if not balanced:
            raise InvariantError("processed_mask != (source | added) & ~removed")
        if not clean:
            raise InvariantError("added cells in the source or removed cells outside it")


# --- build -----------------------------------------------------------------------------------


def _delay(recipe: SpatialRecipe, mask: XMask) -> int:
    """Days after which the result of a day cannot change any more (monitoring)."""
    d = mask.definition
    late = d.min_duration_days + d.max_gap_days - 1
    total = late if recipe.input_layer == "event_membership" else 0
    for step in recipe.steps:
        if step.op == "persist":
            m = step.min_duration_days or d.min_duration_days
            g = step.max_gap_days if step.max_gap_days is not None else d.max_gap_days
            total += m + g - 1
        elif step.op == "track":
            total += step.max_gap_days
    return int(total)


def _check_steps(recipe: SpatialRecipe, g, mode: str) -> None:
    """What the grid and the mode allow in a recipe."""
    segment = None
    for step in recipe.steps:
        if step.op == "segment":
            segment = step.footprint
        elif step.op == "fill_holes":
            require(g.support == "surface" and segment.kind == "connectivity",
                    "fill_holes works on surfaces, after a segment step with a connectivity "
                    "footprint (4 or 8 neighbours)", NotSupportedError)
        elif step.op == "track":
            _track.check_join_rule(step.rule("join_rule"), step.max_gap_days, mode,
                                   step.max_shift_km or 0.0)
            _track.check_shift(step.max_shift_km or 0.0, g.support)
    _morph.check_support(g)


class NewMaps:
    """The maps of an ObjectField while it is built, in the flat view (see `flat`): 12 bytes per
    cell and day with tracks, 8 without them and 4 without patches.

    Until `assemble` writes the final ones, `added` holds the source cells and `removed` the days
    that a `persist` step may bridge, so that no other array of their size is needed."""

    def __init__(self, mask: XMask, recipe: SpatialRecipe, scratch_dir, max_working_bytes) -> None:
        g, md = mask.grid, mask.dataset
        self.order = (g.time_dim, *g.spatial_dims)
        self.shape = tuple(md.sizes[d] for d in self.order)
        days, *rows, nx = self.shape
        shape = (days, math.prod(rows), nx)
        each = 4 + 4 * recipe.has_segment + 4 * recipe.has_track
        store = open_store(math.prod(shape) * each, scratch_dir, max_working_bytes)
        self.valid, self.added, self.removed, self.processed = (
            store.new(shape, bool) for _ in range(4))
        self.label = store.new(shape, np.int32) if recipe.has_segment else None
        self.track_id = store.new(shape, np.int32) if recipe.has_track else None

    def read(self, mask: XMask, layer: str, *, bridge: bool = False) -> None:
        """Evaluate the mask, once: the valid cells, the source cells (`layer`) and, with
        `bridge`, the missing days that count as days without an exceedance."""
        md = mask.dataset
        layers = {"valid": md["valid"], "source": md[layer]}
        if bridge:
            layers["reason"] = md["invalid_reason"]
        valid, added, removed = (x.reshape(self.shape)
                                 for x in (self.valid, self.added, self.removed))
        for cut, v in pieces({name: x.transpose(*self.order).variable
                              for name, x in layers.items()}):
            valid[cut] = v["valid"]
            added[cut] = v["source"] & v["valid"]
            if bridge:
                removed[cut] = v["valid"] | (v["reason"] == MISSING_DATA)


class _Steps:
    """The steps of a recipe on one block of days after another.

    Every step looks at one day at a time except `persist`, which is given
    ``min_duration_days + max_gap_days`` more days at each side (the halo of `detect`), and a
    percentile minimum area without a calibration sample, which takes a pass of its own."""

    def __init__(self, mask: XMask, recipe: SpatialRecipe, weights: np.ndarray, unit: str,
                 domain_weight: float, mode: str, calibration) -> None:
        g, md = mask.grid, mask.dataset
        self._steps, self._definition, self._periodic = recipe.steps, mask.definition, g.periodic_x
        self._weights, self._unit, self._domain_weight = weights, unit, domain_weight
        self.bridges = (mask.definition.missing_policy == "as_non_exceedance"
                        and any(step.op == "persist" for step in recipe.steps))
        lat, lon = _morph.axes(md, g)
        volume, line, thickness = _morph.is_volume(g), _morph.is_line(g), vertical_thickness(md, g)
        self._shape = ((md.sizes[g.time_dim], 1, md.sizes[g.spatial_dims[0]]) if line else
                       tuple(md.sizes[d] for d in (g.time_dim, *g.spatial_dims)))
        self._offsets = [
            _morph.build_offsets(step.footprint, lat, lon, self._periodic, volume, line, thickness)
            if step.op in ("open", "close", "segment") else None for step in recipe.steps]
        self._cuts: dict[int, float | None] = {}     # minimum area by step; None: to be found
        self._tally: dict[int, tuple] = {}           # patches, those kept, the largest one
        self.used = None            # the calibration sample used, if any (its bounds are recorded)
        for i, step in enumerate(recipe.steps):
            if step.op != "segment":
                continue
            sample = None
            if step.min_area.kind == "percentile":
                require(calibration is not None or mode == "retrospective",
                        "a percentile minimum area in monitoring mode needs a frozen "
                        "`calibration` sample (it cannot use later days)")
                _cut(step.min_area, domain_weight, unit, np.zeros(0))    # its unit is checked now
                if calibration is None:
                    self._cuts[i] = None
                    continue
                sample, self.used = _calibration_areas(calibration, unit), calibration
            self._set_cut(i, sample)

    def _set_cut(self, i: int, sample) -> None:
        self._cuts[i] = _cut(self._steps[i].min_area, self._domain_weight, self._unit, sample)
        self._tally[i] = (0, 0, 0.0) if sample is None or sample.size else None

    def start(self, maps: NewMaps) -> None:
        """Take the evaluated mask and find the minimum areas that depend on it."""
        self._valid, self._source = maps.valid.reshape(self._shape), maps.added.reshape(self._shape)
        self._eligible = maps.removed.reshape(self._shape) if self.bridges else self._valid
        for i in [i for i, cut in self._cuts.items() if cut is None]:
            areas = []
            for a, b in blocks(maps.valid.shape):
                labels, counts = self._patches(i, self.run(a, b, i)[0])
                areas.append(make_table(labels, self._weights, None, None, counts)[0].area)
            self._set_cut(i, np.concatenate(areas))

    def _patches(self, i: int, field: np.ndarray):
        """Daily patches of `field` under the neighbourhood of the segment step `i`, in the flat
        view, and their number each day."""
        labels, counts = _morph.label_field(field, self._steps[i].footprint, self._offsets[i],
                                            self._periodic)
        return flat(labels), counts

    def _segment(self, i: int, field: np.ndarray, counted: slice | None) -> np.ndarray:
        """The patches that reach the minimum area; those of the days `counted` are tallied."""
        labels, counts = self._patches(i, field)
        if not self._cuts[i] > 0.0:
            return labels
        table = make_table(labels, self._weights, None, None, counts)[0]
        size = table.cells if self._steps[i].min_area.kind == "cells" else table.area
        keep = size >= self._cuts[i]
        if counted is not None:
            own = slice(table.base[counted.start], table.base[counted.stop])
            n, kept, largest = self._tally[i]
            self._tally[i] = (n + size[own].size, kept + int(keep[own].sum()),
                              max(largest, size[own].max(initial=0)))
        return _apply_cut(labels, table, keep)

    def run(self, a: int, b: int, before: int | None = None):
        """``(field, labels)`` of the days ``[a, b)`` after the recipe, or before its step
        `before`; the labels are those of the flat view, None without a segment step."""
        steps = self._steps[:before]
        spans = [(a, b)]                    # days that each step gives, from the last one back
        for step in reversed(steps):
            lo, hi = spans[0]
            if step.op == "persist":
                halo = sum(self._persistence(step))
                lo, hi = max(0, lo - halo), min(self._shape[0], hi + halo)
            spans.insert(0, (lo, hi))
        field, labels, segment = self._source[slice(*spans[0])], None, None
        for i, (step, (lo, hi), (first, end)) in enumerate(zip(steps, spans, spans[1:])):
            valid = self._valid[lo:hi]
            if step.op == "persist":
                days, gap = self._persistence(step)
                member, _ = persist_array(field, self._eligible[lo:hi], min_days=days, max_gap=gap,
                                          rule=step.join_rule or self._definition.join_rule)
                field, labels = (member & valid)[first - lo:end - lo], None
            elif step.op in ("open", "close"):
                field = _morph.morphology(step.op, field, valid, self._offsets[i], self._periodic)
                labels = None
            elif step.op == "segment":
                labels = self._segment(i, field, slice(a - lo, b - lo) if before is None else None)
                field, segment = (labels > 0).reshape(field.shape), i
            elif step.op == "fill_holes":
                labels = _morph.fill_holes(labels, valid, steps[segment].footprint.connectivity,
                                           step.max_cells, self._periodic)
                field = labels > 0
        if labels is None and segment is not None:
            # a step after the last segment changed the field: its patches are the components of
            # the final field under that segment's neighbourhood (the area cut was already applied)
            labels = self._patches(segment, field)[0]
        return field, labels

    def _persistence(self, step) -> tuple[int, int]:
        # ``int``: an unsigned NumPy integer would wrap in the halo
        return (int(step.min_duration_days or self._definition.min_duration_days),
                int(step.max_gap_days if step.max_gap_days is not None
                    else self._definition.max_gap_days))

    def messages(self) -> list[str]:
        """Warnings about the minimum areas, once every block has run."""
        out = []
        for i, tally in sorted(self._tally.items()):
            spec, cut = self._steps[i].min_area, self._cuts[i]
            unit = "cells" if spec.kind == "cells" else self._unit
            if tally is None:
                out.append("min_area percentile: no patches in the reference sample; nothing is "
                           "discarded")
                continue
            n, kept, largest = tally
            if n and not kept:
                out.append(f"min_area: the cut ({cut:.6g} {unit}) is larger than every patch "
                           f"(largest {largest:.6g}); no patch survives")
            elif n and n - kept > _DISCARD_WARNING * n:
                out.append(
                    f"min_area ({spec.kind} {spec.value:g}) discards {n - kept} of {n} patches "
                    f"({100.0 * (1 - kept / n):.0f} %): the cut ({cut:.6g} {unit}) may not suit "
                    "the size of this domain; check `MinArea` (a cell count, a percentile or a "
                    "smaller fraction scale better to large domains)")
        return out


def build_objects(mask: XMask, *, recipe: SpatialRecipe | None = None,
                  analysis_mode: str = "retrospective", calibration=None,
                  provenance: Provenance | None = None, scratch_dir: str | PathLike | None = None,
                  max_working_bytes: int | None = None) -> ObjectField:
    """Run `recipe` (default: ``SpatialRecipe.default()``) on `mask` and return the ObjectField.

    ``retrospective``: tracks are the connected components of the overlap graph and a percentile
    minimum area uses every patch of the period. ``monitoring``: identities are assigned forward
    and never rewritten, tracks shorter than the minimum duration are kept as candidates
    (``track_qualified`` False) and ``final_after_days`` says after how many days a day's result
    is definitive. A percentile minimum area must not use days that come later, and the mask of
    a monitoring run starts after the baseline reference period, so it needs a frozen
    `calibration` sample: an ObjectField (typically a retrospective run over the reference
    period without area filter) whose inputs, as recorded in ``object_area``, end before the
    window. In retrospective mode it may also be an array of patch areas in the
    cell-measure units, and it replaces the patches of the run; an array has no dates, so
    monitoring rejects it.

    The mask is evaluated once, in parts, and the maps of the result are arrays: 12 bytes per
    cell and day (8 without a track step, 4 without a segment step). They are kept in memory
    unless `scratch_dir` names an existing folder: then they go to uncompressed temporary files
    there, which are deleted when nothing uses the result any more (save it to keep it), and it
    is an error if they do not fit. In memory, more than 4 GiB of maps give a warning before
    starting; with `max_working_bytes` there is no warning and maps that take more are a
    ``MemoryError``. The result is the same in every case.
    """
    require(isinstance(mask, XMask), "mask must be an XMask")
    recipe = recipe if recipe is not None else SpatialRecipe.default()
    require(isinstance(recipe, SpatialRecipe), "recipe must be a SpatialRecipe")
    check_choice("analysis_mode", analysis_mode, ("retrospective", "monitoring"))
    g, md = mask.grid, mask.dataset
    require(g.time_axes == "single", "objects of forecast masks are not supported yet",
            NotSupportedError)
    _check_steps(recipe, g, analysis_mode)
    if analysis_mode == "monitoring":
        check_monitoring_inputs(mask)
        if calibration is not None:                  # a frozen sample must precede the window
            require(isinstance(calibration, ObjectField),
                    "in monitoring, `calibration` must be an ObjectField (e.g. a retrospective "
                    "run over the reference period): an array of areas has no dates, so it "
                    "cannot be checked against the window; for a fixed cut use MinArea "
                    "'cells', 'absolute_km2' or 'domain_fraction'")
            check_calibration(calibration, md[g.time_dim].values[0])
    maps = NewMaps(mask, recipe, scratch_dir, max_working_bytes)    # before computing anything
    geometry = build_geometry(md, g)[2]
    weights, unit = cell_weights(md, g)
    domain = np.asarray(md[g.domain_mask].transpose(*g.spatial_dims).values, dtype=bool)
    domain_weight = float(weights[domain].sum())
    weights = weights.reshape(-1, weights.shape[-1])
    steps = _Steps(mask, recipe, weights, unit, domain_weight, analysis_mode, calibration)
    maps.read(mask, recipe.input_layer, bridge=steps.bridges)
    steps.start(maps)
    parts = TableParts(weights, geometry)
    for a, b in blocks(maps.valid.shape):
        field, labels = steps.run(a, b)
        maps.processed[a:b] = flat(field)
        if labels is not None:
            maps.label[a:b] = labels
            parts.add(labels)
    for message in steps.messages():
        warn(message, XHWDataQualityWarning, stacklevel=2)
    return assemble(mask, recipe, analysis_mode, provenance, maps, parts, weights, unit, geometry,
                    bounds=area_bounds(mask, steps.used))


def set_coordinate_vars(ds, g, geometry: dict, columns: dict) -> None:
    """Coordinate variables of the objects of a line, a surface or a volume (`TableParts`)."""
    if g.support == "line":
        ds["object_along"] = (OBJECT_DIM, columns["along"], {
            "units": geometry["along_units"],
            "long_name": "length-weighted mean along-line coordinate of the object"})
    else:
        ds["object_lat"] = (OBJECT_DIM, columns["lat"], {"units": "degrees_north"})
        ds["object_lon"] = (OBJECT_DIM, columns["lon"], {"units": "degrees_east"})
    if g.support == "volume":
        ds["object_depth"] = (OBJECT_DIM, columns["depth"], {
            "units": geometry["depth_units"],
            "long_name": "volume-weighted mean depth of the object"})


def vertical_thickness(md, g) -> np.ndarray | None:
    """Thickness (m) of every cell of a volume over (z, y, x), from `VerticalSpec.thickness` (1-D
    or static 3-D); None for lines and surfaces. Used by the physical vertical connectivity
    (``Footprint.vertical_gap_m``, physical vertical connectivity).
    """
    if g.support != "volume":
        return None
    thick = (xr.zeros_like(md[g.domain_mask], dtype=float) + md[g.vertical.thickness])
    return np.asarray(thick.transpose(*g.spatial_dims).values, dtype=float)


def written_names(g, *, labels: bool, tracks: bool, external: bool = False) -> set:
    """Names (variables and dimensions) an ObjectField writes on the grid `g`: with daily
    labels, the object table; with tracks, the track table; `external` adds the identifiers of
    ingested labels."""
    names = {"valid", "processed_mask", "added", "removed"}
    if labels:
        names |= {"label", OBJECT_DIM, *_OBJECT_VARS, *_SUPPORT_OBJECT_VARS.get(g.support, ())}
        if external:
            names.add("object_external_id")
    if tracks:
        names |= {"track_id", TRACK_DIM, *_TRACK_VARS}
        if external:
            names.add("track_external_id")
    return names


def static_names(g, written: set = frozenset()) -> list:
    """Static variables of the mask that the object dataset keeps (domain, measure, domain
    fraction, thickness): every static variable the grid names, so that the objects pass the
    same grid check as their mask. `written` are the names the object dataset writes itself
    (`written_names`): a static variable with one of them is refused."""
    names = [g.domain_mask, g.cell_measure.var]
    if g.domain_fraction is not None:
        names.append(g.domain_fraction)
    if g.vertical is not None:
        names.append(g.vertical.thickness)
    # a static variable of the grid named like a variable or a dimension the object dataset
    # writes would be overwritten or clash (for example a domain fraction called "label")
    taken = [name for name in names if name is not None and name in written]
    require(not taken, f"grid variable(s) {taken} clash with the names of an ObjectField; "
            "rename them in the dataset and the grid before building objects")
    return names


def build_geometry(md, g):
    """``(lat, lon, geometry)``: the axes of the grid and the per-cell coordinates of the flat
    view used by the object tables.
    """
    lat, lon = _morph.axes(md, g)
    nz = md.sizes[g.spatial_dims[0]] if _morph.is_volume(g) else 1
    cells = (None, None) if _morph.is_line(g) else _morph.cell_coords(lat, lon, nz)
    return lat, lon, _geometry(md, g, *cells)


def _geometry(md, g, cells_lat, cells_lon) -> dict:
    """Coordinates of every cell of the flat view for the object tables."""
    out = {"lat": cells_lat, "lon": cells_lon}
    shape = tuple(md.sizes[d] for d in g.spatial_dims)
    if g.support == "volume":
        coordinate = md[g.vertical.coordinate]
        broadcast = (xr.zeros_like(md[g.domain_mask], dtype=float) + coordinate).transpose(
            *g.spatial_dims)
        out["depth"] = np.asarray(broadcast.values, dtype=float).reshape(-1, shape[-1])
        out["depth_units"] = coordinate.attrs.get("units", "m")
    if g.support == "line":
        out["along"] = np.asarray(md[g.coords.along].values, dtype=float)
        out["along_units"] = md[g.coords.along].attrs.get("units", "")
    return out


def assemble(mask: XMask, recipe: SpatialRecipe, mode: str, provenance: Provenance | None,
             maps: NewMaps, parts: TableParts, weights, unit: str, geometry: dict,
             bounds: dict[str, str] | None = None) -> ObjectField:
    """The ObjectField of `maps` whose patches are ready: `label` is written, its table is in
    `parts` and `processed` holds the final field of a recipe without tracks. It links the
    patches into tracks and goes over the maps once more to write what depends on them."""
    g, md = mask.grid, mask.dataset
    times, T, order, shape = md[g.time_dim].values, maps.shape[0], maps.order, maps.shape
    if recipe.has_segment:
        table, columns = parts.result()
        obj_track = np.zeros(table.n, dtype=np.int32)
        summary = parent = merged = qualified = None
    if recipe.has_track:
        step, labels = recipe.steps[-1], maps.label
        reach = step.max_shift_km or 0.0
        links = _track.build_links(
            labels, weights, table, min_overlap=step.min_overlap, max_gap_days=step.max_gap_days,
            link_measure=step.rule("link_measure"),
            dominance_measure=step.rule("dominance_measure"), tie_rule=step.rule("tie_rule"),
            qualify_days=_track.qualify_days(step.rule("join_rule"), step.min_duration_days),
            max_shift_km=reach, xyz=(_track.shift_points(labels, geometry["lat"], geometry["lon"])
                                     if reach else None))
        if mode == "monitoring":
            obj_track, parent_all, merged_all = _track.monitoring_tracks(
                table, links, dominance_measure=step.rule("dominance_measure"),
                tie_rule=step.rule("tie_rule"), branch_rule=step.rule("branch_rule"))
        else:
            obj_track = _track.retrospective_tracks(table, links, weights.size)
        flagged = _track.multi_overlap(table, links)
        summary = _track.track_summary(table, obj_track, flagged, T, step.min_duration_days)
        k = summary["start"].size
        qualified = summary["duration"] >= step.min_duration_days
        if mode == "monitoring":
            parent, merged = parent_all[1:], merged_all[1:]
        else:    # unqualified tracks are dropped and the rest renumbered 1..k'
            lut = np.zeros(k + 1, dtype=np.int32)
            lut[1:][qualified] = np.arange(1, int(qualified.sum()) + 1, dtype=np.int32)
            obj_track = lut[obj_track]
            summary = {name: values[qualified] for name, values in summary.items()}
            parent = merged = np.zeros(int(qualified.sum()), dtype=np.int32)
            qualified = np.ones(int(qualified.sum()), dtype=bool)
        track_of = np.concatenate(([0], obj_track)).astype(np.int32)      # row 0: not in a patch
        in_event = np.concatenate(([False], qualified))
    for a, b in blocks(maps.valid.shape):
        if recipe.has_track:
            row = maps.label[a:b] + table.base[a:b, None, None]
            row[maps.label[a:b] == 0] = 0
            maps.track_id[a:b] = track_of[row]
            maps.processed[a:b] = in_event[maps.track_id[a:b]]
        source, now = maps.added[a:b], maps.processed[a:b]
        maps.removed[a:b] = source & ~now
        maps.added[a:b] = now & ~source

    ds = xr.Dataset({"valid": md["valid"].transpose(*order).copy(
        deep=False, data=maps.valid.reshape(shape))})
    roles = (g.coords.lat, g.coords.lon, g.coords.depth, g.coords.along)
    ds = ds.assign_coords({name: md[name] for name in roles if name is not None})
    written = written_names(g, labels=recipe.has_segment, tracks=recipe.has_track)
    for name in static_names(g, written):
        if name is not None and name in md.data_vars:
            ds[name] = md[name]
    if recipe.has_track:
        ds["track_id"] = (order, maps.track_id.reshape(shape))
    if recipe.has_segment:
        ds["label"] = (order, maps.label.reshape(shape))
        area_attrs = {"units": unit, "long_name": "summed cell measure of the patch"}
        area_attrs.update(bounds or {})     # inputs a monitoring calibration checks
        ds["object_time"] = (OBJECT_DIM, times[table.day])
        ds["object_label"] = (OBJECT_DIM, table.label.astype(np.int32))
        ds["object_track"] = (OBJECT_DIM, obj_track)
        ds["object_area"] = (OBJECT_DIM, table.area, area_attrs)
        ds["object_cells"] = (OBJECT_DIM, table.cells.astype(np.int64))
        set_coordinate_vars(ds, g, geometry, columns)
        if summary is not None:
            m = summary["start"].size
            ds["track_number"] = (TRACK_DIM, np.arange(1, m + 1, dtype=np.int32))
            ds["track_start"] = (TRACK_DIM, times[summary["start"].astype(int)])
            ds["track_end"] = (TRACK_DIM, times[summary["end"].astype(int)])
            ds["track_duration_days"] = (TRACK_DIM, summary["duration"].astype(np.int64))
            ds["track_active_days"] = (TRACK_DIM, summary["active"].astype(np.int64))
            ds["track_bridged_days"] = (TRACK_DIM, summary["bridged"].astype(np.int64))
            ds["track_area_max"] = (TRACK_DIM, summary["area_max"], area_attrs)
            ds["track_area_mean"] = (TRACK_DIM, summary["area_mean"], area_attrs)
            ds["track_area_days"] = (TRACK_DIM, summary["area_days"],
                                     {"units": f"{unit} day", "long_name": "area summed over days"})
            ds["track_n_multi_overlap_days"] = (TRACK_DIM,
                                                summary["n_multi_overlap_days"].astype(np.int64))
            ds["track_left_censored"] = (TRACK_DIM, summary["start"] == 0)
            ds["track_right_censored"] = (TRACK_DIM, summary["end"] == T - 1)
            ds["track_qualified"] = (TRACK_DIM, np.asarray(qualified, bool))
            ds["track_parent"] = (TRACK_DIM, np.asarray(parent, np.int32))
            ds["track_merged_into"] = (TRACK_DIM, np.asarray(merged, np.int32))
    ds["processed_mask"] = (order, maps.processed.reshape(shape))
    ds["added"] = (order, maps.added.reshape(shape))
    ds["removed"] = (order, maps.removed.reshape(shape))
    if provenance is None:
        provenance = Provenance.new(parents=(mask.provenance.run_id,), steps=(ProcessingStep(
            name="build_objects", params=(("analysis_mode", mode),
                                          ("recipe_id", recipe.spec_id))),))
    return ObjectField._make(
        ds, grid=g, recipe=recipe, analysis_mode=mode, provenance=provenance,
        definition_id=mask.definition_id, baseline_id=mask.baseline_id,
        source_mask_run_id=mask.provenance.run_id, origin="xhw",
        final_after_days=_delay(recipe, mask) if mode == "monitoring" else 0,
        source_layer=recipe.input_layer)
