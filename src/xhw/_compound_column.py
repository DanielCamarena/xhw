# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Column projection of a volume marine mask onto its horizontal cells.

The volume MHW is reduced to one daily state per horizontal cell (a column), then compared
with a surface AHW on shared horizontal cells or on a different grid using an overlap table.

Projection, for the column of horizontal area A (m2):

- layer k spans [t_k, b_k] (m, positive down), from the CF bounds of the vertical coordinate,
  required (never guessed from the thickness of `VerticalSpec`);
- effective thickness inside the declared range, for voxels inside the domain (a voxel below the
  floor is outside the domain, never an absence): h_k = max(0, min(b_k, z_max) - max(t_k, z_min));
- weight w_k = A h_k (m3); coverage c = sum h_k / (z_max - z_min); a column with c below the
  declared minimum is outside the domain of the projection;
- daily active fraction f = sum w_k a_k / sum w_k, with the conservative remapping rule
  (`remap_states`): ``unknown`` if any weighted layer is unknown, ``present`` if
  f >= phi - tolerance, ``candidate`` in monitoring if only the candidates reach it.

The marine parents are the voxel events (one point_temporal event per layer and cell); the
column creates no events and Hobday is not applied again. Area-time (m2 day) and volume-time
(m3 day) are kept in separate columns and never added.

Materialization: the voxel states of the whole time axis are held in memory, about 7 bytes per
voxel-day (int8 state, two booleans, int32 event row), besides the arrays of the surface rule.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xarray as xr

from ._catalog import index_var
from ._compound import (
    ABSENT,
    CANDIDATE,
    CELL_DIM,
    CONTAINED,
    ELIGIBLE,
    J_BOTH,
    J_OUTSIDE,
    J_PENDING,
    J_UNKNOWN,
    NOT_ELIGIBLE,
    ONE_DAY,
    OUTSIDE,
    PENDING,
    PENDING_CLASS,
    PRESENT,
    UNKNOWN,
    _assemble,
    _classify,
    _columns,
    _joint,
    _phases,
    _relation_row,
    _side,
    _unit_pieces,
)
from ._compound_grid import remap_states, unit_sums
from ._errors import InvariantError, NotSupportedError
from ._schema import require

#: absolute tolerance (in coverage units) of the vertical coverage against its declared minimum
COVERAGE_TOL = 1e-9
#: relative tolerance of the layer geometry checks (bounds against thickness and centres)
LAYER_RTOL = 1e-6
#: relative tolerance of the invariant checks on float sums (areas and volumes)
SUM_RTOL = 1e-9
#: float32 fraction against the thresholds
F32_TOL = 1e-6
_METRES = ("m", "meter", "meters", "metre", "metres")
#: attributes only a ``column_projection`` result carries
COLUMN_ATTRS = ("column_threshold", "column_min_vertical_coverage", "column_tolerance",
                "column_layer_bounds")
#: grid attributes a ``column_projection`` result over a different horizontal grid carries
COLUMN_GRID_ATTRS = ("grid_checksum", "grid_binarization_threshold", "grid_tolerance",
                     "grid_remapped_side", "grid_target_side", "time_matching", "day_shift_days",
                     "on_day_definition_mismatch")
#: variables along the vertical dimension of the marine grid
COLUMN_LAYERS = ("layer_top_m", "layer_bottom_m")
#: variable over the vertical and the horizontal dimensions
COLUMN_WEIGHTED = "column_weighted_layer"
COLUMN_UNITS = ("cell_area_m2", "column_coverage", "column_thickness_m", "column_volume_m3",
                "column_evaluated", "column_n_layers")
GRID_UNITS = ("cell_lat", "cell_lon", "cell_area_km2", "cell_eligible_area_km2", "cell_coverage")
SOURCE_VARS = ("source_side", "source_event_id", "source_start", "source_end", "source_n_cells",
               "source_active_days", "source_concurrent_days", "source_censored")
FRACTION_BASIS = (
    "temporal, area-time and volume-time, never added: an atmospheric parent uses the piece of "
    "its cell in the unit times its concurrent days over its whole cell times its active days "
    "(m2 day on a common grid, km2 day over the overlap table); a voxel parent uses the weight of "
    "its layer inside the range times its concurrent days over the whole voxel volume times its "
    "active days (m3 day)")


def area_unit(grid: bool) -> str:
    """Use the cell measure (m2) on a common grid and the overlap table areas (km2) when the
    grids differ."""
    return "km2" if grid else "m2"


def column_names(grid: bool) -> dict[str, tuple[str, ...]]:
    """Variables of a ``column_projection`` result, by table."""
    u = area_unit(grid)
    return {
        "phase": (f"phase_area_time_{u}_day", "phase_volume_time_m3_day"),
        "relation": ("relation_layer_index", f"relation_piece_area_{u}",
                     "relation_piece_volume_m3", "relation_concurrent_days"),
        "parent": ("parent_layer_index", f"parent_piece_area_{u}", f"parent_source_area_{u}",
                   "parent_piece_volume_m3", "parent_voxel_volume_m3",
                   f"parent_area_time_numerator_{u}_day", f"parent_area_time_denominator_{u}_day",
                   "parent_volume_time_numerator_m3_day",
                   "parent_volume_time_denominator_m3_day", "parent_fraction_temporal",
                   "parent_fraction_area_time", "parent_fraction_volume_time"),
        "totals": ("total_cell_days_both", f"total_area_time_both_{u}_day",
                   "total_volume_time_both_m3_day", f"total_area_time_evaluable_{u}_day",
                   f"total_area_time_not_evaluable_{u}_day",
                   *(("total_area_time_both_exact_km2_day",) if grid else ())),
        "units": COLUMN_UNITS + (GRID_UNITS if grid else ()),
    }


_REL_KEYS = {"layer": np.int64, "area": np.float64, "volume": np.float64,
             "concurrent": np.int64}
_PAR_KEYS = {"layer": np.int64, "area": np.float64, "src_area": np.float64,
             "volume": np.float64, "whole": np.float64, "num": np.float64, "den": np.float64,
             "src_cell": np.int64}


# --- vertical geometry -------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnGeometry:
    """Weighted layers of the columns of a volume mask. Columns are the horizontal
    cells flattened in the order of the atmospheric spatial dims; a voxel is ``z * C + c``."""

    top: np.ndarray            # (Z,) m
    bottom: np.ndarray         # (Z,) m
    area: np.ndarray           # (C,) m2
    thickness: np.ndarray      # (C,) sum of the effective thicknesses h (m)
    coverage: np.ndarray       # (C,)
    evaluated: np.ndarray      # (C,) bool: coverage reached (the domain of the projection)
    columns: np.ndarray        # int64 flat column of each evaluated column (remap unit order)
    starts: np.ndarray         # int64 first piece of each evaluated column
    piece_voxel: np.ndarray    # int64 voxel of each piece (layer with h > 0), by column then z
    piece_column: np.ndarray   # int64
    piece_layer: np.ndarray    # int64
    piece_weight: np.ndarray   # float64 m3: A h
    piece_volume: np.ndarray   # float64 m3: A (b - t), the whole voxel
    source: str                # 'cf_bounds'

    def bounds(self) -> np.ndarray:
        return np.append(self.starts, self.piece_voxel.size)


def layer_bounds(mask) -> tuple[np.ndarray, np.ndarray, str]:
    """Top and bottom (m, positive down) of every layer of a volume mask: the CF bounds of the
    vertical coordinate, required and checked against the thickness. A depth level is not the
    centre of its layer on a stretched grid (GLORYS12V1: about 48 % down the layer), so the bounds
    are never guessed as centre +- half the thickness. Column projection
    needs a 1-D coordinate and a 1-D thickness (no sigma, no partial cells)."""
    g, ds = mask.grid, mask.dataset
    zdim = g.spatial_dims[0]
    coord, thick = ds[g.vertical.coordinate], ds[g.vertical.thickness]
    require(coord.dims == (zdim,) and thick.dims == (zdim,),
            "column_projection needs a 1-D vertical coordinate and a 1-D layer "
            "thickness. Static sigma grids and partial bottom cells are unsupported.",
            NotSupportedError)
    units = coord.attrs.get("units")
    require(units is None or units in _METRES,
            f"the vertical coordinate must be a depth in metres, got units {units!r}")
    require(coord.attrs.get("positive", "down") == "down",
            "the vertical coordinate must be a depth, positive down")
    centre = np.asarray(coord.values, float)
    h = np.asarray(thick.values, float)
    name = coord.attrs.get("bounds")
    require(name is not None and name in ds.variables,
            "column_projection needs the CF bounds of the vertical coordinate (attribute "
            f"'bounds' of {g.vertical.coordinate!r} naming a (layer, 2) variable): a depth level "
            "is not the centre of its layer on a stretched grid, so the layer edges are never "
            "guessed from the thickness")
    b = ds[name]
    b = np.asarray(b.transpose(zdim, *[d for d in b.dims if d != zdim]).values, float)
    require(b.shape == (centre.size, 2), "the vertical bounds must be (layer, 2)")
    top, bottom, source = b.min(axis=1), b.max(axis=1), "cf_bounds"
    scale = max(1.0, float(np.nanmax(np.abs(bottom))))
    require(bool(np.all(np.abs((bottom - top) - h) <= LAYER_RTOL * scale)),
            "the vertical bounds and the layer thickness disagree")
    require(bool(np.all(np.isfinite(top) & np.isfinite(bottom) & (bottom > top))),
            "every layer needs finite bounds with bottom > top")
    tol = LAYER_RTOL * max(1.0, float(np.max(np.abs(bottom))))
    require(bool(np.all(top >= -tol)), "layer tops must be depths >= 0 m (positive down)")
    require(bool(np.all((centre >= top - tol) & (centre <= bottom + tol))),
            "each layer centre must lie within its bounds")
    order = np.argsort(centre)
    require(bool(np.all(bottom[order][:-1] <= top[order][1:] + tol)), "the layers overlap")
    return top, bottom, source


def column_geometry(mask_m, ref_dims: tuple[str, ...], depth_range: tuple[float, float],
                    min_coverage: float) -> ColumnGeometry:
    """Effective thickness, weights and coverage of every column."""
    g, ds = mask_m.grid, mask_m.dataset
    require(g.cell_measure.kind == "area",
            "column_projection needs an area cell measure (m2) on the volume grid: "
            "the volume-time is A x h", NotSupportedError)
    zdim = g.spatial_dims[0]
    top, bottom, source = layer_bounds(mask_m)
    zmin, zmax = depth_range
    Z = top.size
    C = int(np.prod([ds.sizes[d] for d in ref_dims], dtype=np.int64))
    domain = np.asarray(ds[g.domain_mask].transpose(zdim, *ref_dims).values, bool).reshape(Z, C)
    surface = ds[g.domain_mask].isel({zdim: 0}, drop=True)
    area = np.asarray(ds[g.cell_measure.var].broadcast_like(surface).transpose(*ref_dims).values,
                      float).reshape(C)
    require(bool(np.all(np.isfinite(area) & (area > 0))), "cell areas must be finite and > 0")
    inside = np.maximum(0.0, np.minimum(bottom, zmax) - np.maximum(top, zmin))
    h = np.where(domain, inside[:, None], 0.0)
    total = h.sum(axis=0)
    coverage = total / (zmax - zmin)
    evaluated = (total > 0) & (coverage >= min_coverage - COVERAGE_TOL)
    cc, zz = np.nonzero((h > 0).T)             # by column, then layer
    keep = evaluated[cc]
    cc, zz = cc[keep].astype(np.int64), zz[keep].astype(np.int64)
    columns = np.flatnonzero(evaluated).astype(np.int64)
    starts = np.searchsorted(cc, columns).astype(np.int64)
    return ColumnGeometry(
        top=top, bottom=bottom, area=area, thickness=total, coverage=coverage,
        evaluated=evaluated, columns=columns, starts=starts, piece_voxel=zz * C + cc,
        piece_column=cc, piece_layer=zz, piece_weight=area[cc] * h[zz, cc],
        piece_volume=area[cc] * (bottom[zz] - top[zz]), source=source)


# --- the build ------------------------------------------------------------------------


def _container(options, s: int, e: int) -> int:
    return min((i for cs, ce, i in options if cs <= s and e <= ce), default=0)


def _active_events(side, cells_weights, window):
    """Events of `side` active on some day of `window` in the given cells: ``(cell, weight, event
    row, boolean days)``."""
    out = []
    for k, weight in cells_weights:
        act = side.flag[window, k]
        if not act.any():
            continue
        rows = side.row[window, k]
        out += [(k, weight, int(r), (rows == r) & act) for r in np.unique(rows[act])]
    return out


def _relations(phases, src, vox, apieces, geo: ColumnGeometry, gunit, coupling,
               w0: int) -> list[dict]:
    """One relation per (phase, atmospheric event, voxel event) active together on at least one
    day of the phase; its concurrent days are those days. With a single atmospheric event per
    unit on a common grid this is (phase, voxel event active in the phase). With a single
    layer, the relation follows the coupling grid rule."""
    low, high = coupling.lag_window_days
    bounds = geo.bounds()
    out = []
    for number, (u, s, e, *_) in enumerate(phases, start=1):
        window = slice(w0 + s, w0 + e + 1)
        cells, areas, _ = apieces[u]
        atm = _active_events(src, zip(cells.tolist(), areas.tolist()), window)
        g = int(gunit[u])
        p0, p1 = int(bounds[g]), int(bounds[g + 1])
        layers = dict(zip(geo.piece_voxel[p0:p1].tolist(), geo.piece_layer[p0:p1].tolist()))
        sea = _active_events(vox, zip(geo.piece_voxel[p0:p1].tolist(),
                                      geo.piece_weight[p0:p1].tolist()), window)
        atm.sort(key=lambda t: int(src.ev_id[t[2]]))
        sea.sort(key=lambda t: (layers[t[0]], int(vox.ev_id[t[2]])))
        found = 0
        for _, area, ra, days_a in atm:
            for v, weight, rm, days_m in sea:
                concurrent = int((days_a & days_m).sum())
                if concurrent:
                    out.append(_relation_row(number, ra, rm, src, vox, s, e, w0, low, high, 0)
                               | {"unit": u, "layer": layers[v], "area": area,
                                  "volume": weight, "concurrent": concurrent})
                    found += 1
        assert found    # a 'both' day has an atmospheric piece and a layer present
    return out


def _parents(src, vox, joint, eligible, apieces, geo: ColumnGeometry, gunit, w0: int, w1: int,
             relations) -> list[dict]:
    """The parents of a ``column_projection`` result, one row per (side, event, unit): every
    atmospheric event of a piece of the unit (its instance there) and every voxel
    event of a weighted layer of the column. Classes: a voxel parent is
    ``contained`` only when every active day is concurrent and a single atmospheric cell feeds
    the unit with an event that contains its interval; an atmospheric parent only when a single
    layer feeds the column with an event that contains its interval."""
    phases_a: dict[tuple[int, int], set] = {}
    phases_m: dict[int, set] = {}
    for r in relations:
        phases_a.setdefault((r["ra"], r["unit"]), set()).add(r["phase"])
        phases_m.setdefault(r["rm"], set()).add(r["phase"])
    by_cell: dict[int, list[int]] = {}
    for k in range(src.ev_id.size):
        by_cell.setdefault(int(src.ev_cell[k]), []).append(k)
    by_voxel: dict[int, list[int]] = {}
    for k in range(vox.ev_id.size):
        by_voxel.setdefault(int(vox.ev_cell[k]), []).append(k)
    bounds = geo.bounds()
    out = []

    def counts(own, days, qualified):
        active = int((own == (PRESENT if qualified else CANDIDATE)).sum())
        concurrent = int(((own == PRESENT) & (days == J_BOTH)).sum())
        return active, concurrent, int((days == J_UNKNOWN).sum()), int((days == J_PENDING).sum())

    def boxes(side, events):
        return [(int(side.ev_start[i]), int(side.ev_end[i]), int(side.ev_id[i]))
                for i in events if side.ev_qual[i]]

    for u in np.flatnonzero(eligible).tolist():
        cells, areas, src_areas = apieces[u]
        g = int(gunit[u])
        p0, p1 = int(bounds[g]), int(bounds[g + 1])
        sea_box = boxes(vox, by_voxel.get(int(geo.piece_voxel[p0]), ())) if p1 - p0 == 1 else []
        air_box = boxes(src, by_cell.get(int(cells[0]), ())) if cells.size == 1 else []
        days_u = joint[:, u]
        for k, area, src_area in zip(cells.tolist(), areas.tolist(), src_areas.tolist()):
            for ev in by_cell.get(k, ()):
                s, e = int(src.ev_start[ev]), int(src.ev_end[ev])
                lo, hi = max(s, w0), min(e, w1)
                if lo > hi:
                    continue
                qualified = bool(src.ev_qual[ev])
                active, concurrent, unknown, pending = counts(src.state[lo:hi + 1, k],
                                                              days_u[lo:hi + 1], qualified)
                censored = bool(src.ev_left[ev] or src.ev_right[ev] or s < w0 or e > w1)
                box = _container(sea_box, s, e) if concurrent == active else 0
                klass = (_classify(concurrent, active, censored or unknown > 0 or pending > 0,
                                   box) if qualified else PENDING_CLASS)
                out.append({
                    "side": 0, "cell": u, "layer": -1, "id": int(src.ev_id[ev]), "start": s,
                    "end": e, "active": active, "concurrent": concurrent, "unknown": unknown,
                    "pending": pending, "qualified": qualified, "censored": censored,
                    "n_phases": len(phases_a.get((ev, u), ())), "class": klass,
                    "container": box if klass == CONTAINED else 0, "area": area,
                    "src_area": src_area, "volume": np.nan, "whole": np.nan,
                    "num": area * concurrent, "den": src_area * active, "src_cell": k})
        for p in range(p0, p1):
            v = int(geo.piece_voxel[p])
            weight, whole = float(geo.piece_weight[p]), float(geo.piece_volume[p])
            for ev in by_voxel.get(v, ()):
                s, e = int(vox.ev_start[ev]), int(vox.ev_end[ev])
                lo, hi = max(s, w0), min(e, w1)
                if lo > hi:
                    continue
                qualified = bool(vox.ev_qual[ev])
                active, concurrent, unknown, pending = counts(vox.state[lo:hi + 1, v],
                                                              days_u[lo:hi + 1], qualified)
                censored = bool(vox.ev_left[ev] or vox.ev_right[ev] or s < w0 or e > w1)
                box = _container(air_box, s, e) if concurrent == active else 0
                klass = (_classify(concurrent, active, censored or unknown > 0 or pending > 0,
                                   box) if qualified else PENDING_CLASS)
                out.append({
                    "side": 1, "cell": u, "layer": int(geo.piece_layer[p]),
                    "id": int(vox.ev_id[ev]), "start": s, "end": e, "active": active,
                    "concurrent": concurrent, "unknown": unknown, "pending": pending,
                    "qualified": qualified, "censored": censored,
                    "n_phases": len(phases_m.get(ev, ())), "class": klass,
                    "container": box if klass == CONTAINED else 0, "area": np.nan,
                    "src_area": np.nan, "volume": weight, "whole": whole,
                    "num": weight * concurrent, "den": whole * active, "src_cell": -1})
    out.sort(key=lambda r: (r["side"], r["cell"], r["layer"], r["start"], r["id"]))
    return out


def _ratio(top, bottom) -> np.ndarray:
    top, bottom = np.asarray(top, np.float64), np.asarray(bottom, np.float64)
    out = np.full(top.size, np.nan)
    ok = np.isfinite(bottom) & (bottom > 0)
    out[ok] = top[ok] / bottom[ok]
    return out


def project(vox, geo: ColumnGeometry, limit: float, T: int, C: int):
    """Daily state of every column: ``(state, valid, weighted active volume m3, float32
    fraction)``, all ``(time, column)``; columns that are not evaluated are ``outside_domain``
    (state), not valid, 0 m3 and NaN."""
    state = np.full((T, C), OUTSIDE, dtype=np.int8)
    valid = np.zeros((T, C), dtype=bool)
    conf = np.zeros((T, C))
    fraction = np.full((T, C), np.nan, dtype=np.float32)
    if geo.columns.size:
        c_u, s_u, v_u, f_u = remap_states(
            vox.state, vox.valid, geo.piece_voxel, geo.starts, geo.piece_weight,
            unit_sums(geo.piece_weight, geo.starts), limit, (ABSENT, PRESENT, UNKNOWN, CANDIDATE))
        state[:, geo.columns], valid[:, geo.columns] = s_u, v_u
        conf[:, geo.columns], fraction[:, geo.columns] = c_u, f_u
    return state, valid, conf, fraction


def column_build(masks, cats, coupling, window, options, monitoring: bool, overlap=None,
                 stamps=None) -> xr.Dataset:
    """The dataset of a ``column_projection`` run. Without `overlap` the units are
    the horizontal cells shared by the surface atmospheric mask and the volume marine one; with
    an `OverlapTable` (source = atmospheric mask, target = marine volume) they are the
    columns of the table and the atmospheric side of a unit is remapped as in ``coupling_grid``
    (fraction of its eligible area, against theta - tolerance). `options` is ``(phi, tolerance,
    min_coverage, (depth_min, depth_max), theta)``, theta None without a table."""
    mask_a, mask_m = masks
    cat_a, cat_m = cats
    w0, w1 = window
    phi, tolerance, min_coverage, depth_range, theta = options
    grid = overlap is not None
    unit = area_unit(grid)
    ga, gm = mask_a.grid, mask_m.grid
    zdim = gm.spatial_dims[0]
    basis = coupling.membership_basis
    times = mask_a.dataset[ga.time_dim].values.astype("datetime64[ns]")
    times_m = times if stamps is None else stamps[1]
    T, Tw, win = times.size, w1 - w0 + 1, slice(w0, w1 + 1)
    src = _side(mask_a, cat_a, basis, ga.spatial_dims)
    if grid:
        hdims = gm.spatial_dims[1:]
        src_flat, dst_flat = overlap.locate(mask_a, mask_m)
        first = overlap.first_pieces()
        in_domain = np.asarray(overlap.dataset["piece_in_domain"].values).astype(bool)
        pieces, ip, starts = _unit_pieces(overlap, overlap.cell_ids(), src_flat, in_domain)
        require(starts.size == first.size,
                "every target cell of the table needs an in-domain piece", InvariantError)
        U = int(first.size)
        cols = dst_flat[first].astype(np.int64)
        piece_area = np.asarray(overlap.dataset["piece_area_km2"].values, float)[ip]
        eligible_area = unit_sums(piece_area, starts)
        conf_a, state_a, valid_a, fraction_a = remap_states(
            src.state, src.valid, src_flat[ip], starts, piece_area, eligible_area,
            theta - tolerance, (ABSENT, PRESENT, UNKNOWN, CANDIDATE))
        domain_a = np.ones(U, dtype=bool)
        apieces = pieces
        unit_dims, unit_shape = (CELL_DIM,), (U,)
        area_u = eligible_area
    else:
        hdims = ga.spatial_dims
        unit_shape = tuple(mask_a.dataset.sizes[d] for d in hdims)
        U = int(np.prod(unit_shape, dtype=np.int64))
        cols = np.arange(U, dtype=np.int64)
        state_a, valid_a, domain_a = src.state, src.valid, src.domain
        unit_dims = hdims
    C = int(np.prod([mask_m.dataset.sizes[d] for d in hdims], dtype=np.int64))
    geo = column_geometry(mask_m, hdims, depth_range, min_coverage)
    if not grid:
        area_u = geo.area
        apieces = [(np.array([c]), geo.area[c:c + 1], geo.area[c:c + 1]) for c in range(U)]
    vox = _side(mask_m, cat_m, basis, (zdim, *hdims))
    unit_of = np.full(C, -1, dtype=np.int64)
    unit_of[geo.columns] = np.arange(geo.columns.size)
    gunit = unit_of[cols]
    state_c, valid_c, conf_c, frac_c = project(vox, geo, phi - tolerance, T, C)
    state_m, valid_m, conf, fraction = (x[:, cols] for x in (state_c, valid_c, conf_c, frac_c))
    del state_c, valid_c, conf_c, frac_c
    joint = _joint(state_a, state_m)
    eligible = domain_a & geo.evaluated[cols]
    jw = joint[win]
    phases = _phases(jw, valid_a[win] & valid_m[win], coupling.min_phase_days, monitoring)
    phase_id = np.zeros(jw.shape, dtype=np.int32)
    for number, phase in enumerate(phases, start=1):
        phase_id[phase[1]:phase[2] + 1, phase[0]] = number
    relations = _relations(phases, src, vox, apieces, geo, gunit, coupling, w0)
    parents = _parents(src, vox, joint, eligible, apieces, geo, gunit, w0, w1, relations)
    ds = _assemble(mask_a, unit_shape, times, w0, w1, Tw, src, vox,
                   (state_a[win], state_m[win], jw), phase_id, eligible, phases, relations,
                   parents, unit_dims, times_m, 0, grid)
    conf_w = conf[win]

    def over_units(values):
        return np.asarray(values).reshape(unit_shape)

    n_layers = np.diff(np.searchsorted(geo.piece_column, np.arange(C + 1))).astype(np.int64)
    for name, values, attrs in (
            ("cell_area_m2", geo.area[cols], {"units": "m2", "long_name": "cell measure of the "
                                              "column (the A of the weights A h)"}),
            ("column_coverage", geo.coverage[cols], {
                "units": "1", "long_name": "effective thickness inside the range and the domain "
                                           "over the range (depth_max - depth_min)"}),
            ("column_thickness_m", geo.thickness[cols], {
                "units": "m", "long_name": "sum of the effective layer thicknesses"}),
            ("column_volume_m3", (geo.area * geo.thickness)[cols], {
                "units": "m3", "long_name": "cell area x column_thickness_m (the weights)"}),
            ("column_n_layers", n_layers[cols], {
                "long_name": "layers with weight in an evaluated column (0 outside)"}),
            ("column_evaluated", geo.evaluated[cols], {
                "long_name": "coverage reaches the declared minimum: inside the domain of the "
                             "projection"})):
        ds[name] = (unit_dims, over_units(values), attrs)
    ds["fraction_m"] = ((ga.time_dim, *unit_dims), fraction[win].reshape(Tw, *unit_shape), {
        "units": "1", "long_name": "weighted fraction of the column with the marine phenomenon "
                                   "present (confirmed), NaN on unknown days and outside"})
    R = _columns(relations, _REL_KEYS)
    for name, values, dtype, attrs in (
            ("relation_layer_index", R["layer"], np.int64, {
                "long_name": f"index along {zdim!r} of the voxel event"}),
            (f"relation_piece_area_{unit}", R["area"], np.float64, {
                "units": unit, "long_name": "piece of the atmospheric event's cell in the unit"}),
            ("relation_piece_volume_m3", R["volume"], np.float64, {
                "units": "m3", "long_name": "weight of the layer in the column (A h)"}),
            ("relation_concurrent_days", R["concurrent"], np.int64, {
                "units": "days", "long_name": "days of the phase on which both events are "
                                              "active"})):
        ds[name] = ("relation", np.asarray(values, dtype=dtype), attrs)
    P = _columns(parents, {"side": np.int8, "id": np.int64, "start": np.int64,
                           "end": np.int64, "concurrent": np.int64, "active": np.int64,
                           "censored": bool, "cell": np.int64, **_PAR_KEYS})
    atm = P["side"] == 0
    nan = np.full(atm.size, np.nan)
    for name, values, dtype, attrs in (
            ("parent_layer_index", P["layer"], np.int64, {
                "long_name": f"index along {zdim!r} of a voxel parent, -1 = atmospheric"}),
            (f"parent_piece_area_{unit}", P["area"], np.float64, {
                "units": unit, "long_name": "piece of the atmospheric parent's cell in the unit "
                                            "(NaN for voxel parents)"}),
            (f"parent_source_area_{unit}", P["src_area"], np.float64, {
                "units": unit, "long_name": "whole cell of the atmospheric parent (NaN for voxel "
                                            "parents)"}),
            ("parent_piece_volume_m3", P["volume"], np.float64, {
                "units": "m3", "long_name": "weight of the voxel's layer in its column (NaN for "
                                            "atmospheric parents)"}),
            ("parent_voxel_volume_m3", P["whole"], np.float64, {
                "units": "m3", "long_name": "whole volume of the voxel, cell area x layer "
                                            "thickness (NaN for atmospheric parents)"}),
            (f"parent_area_time_numerator_{unit}_day", np.where(atm, P["num"], nan),
             np.float64, {"units": f"{unit} day", "long_name": "piece area x concurrent days "
                                                               "(atmospheric)"}),
            (f"parent_area_time_denominator_{unit}_day", np.where(atm, P["den"], nan),
             np.float64, {"units": f"{unit} day", "long_name": "cell area x active days "
                                                               "(atmospheric)"}),
            ("parent_volume_time_numerator_m3_day", np.where(atm, nan, P["num"]), np.float64, {
                "units": "m3 day", "long_name": "layer weight x concurrent days (voxel)"}),
            ("parent_volume_time_denominator_m3_day", np.where(atm, nan, P["den"]), np.float64,
             {"units": "m3 day", "long_name": "whole voxel volume x active days (voxel)"}),
            ("parent_fraction_temporal", _ratio(P["concurrent"], P["active"]), np.float64, {}),
            ("parent_fraction_area_time", np.where(atm, _ratio(P["num"], P["den"]), nan),
             np.float64, {}),
            ("parent_fraction_volume_time", np.where(atm, nan, _ratio(P["num"], P["den"])),
             np.float64, {})):
        ds[name] = ("parent", np.asarray(values, dtype=dtype), attrs)
    cells = np.array([p[0] for p in phases], dtype=np.int64)
    first_day = np.array([p[1] for p in phases], dtype=np.int64)
    last_day = np.array([p[2] for p in phases], dtype=np.int64)
    ds[f"phase_area_time_{unit}_day"] = ("phase", area_u[cells] * (last_day - first_day + 1), {
        "units": f"{unit} day", "long_name": "unit area x phase days (concurrence)"})
    ds["phase_volume_time_m3_day"] = ("phase", np.array(
        [conf_w[s:e + 1, c].sum() for c, s, e in zip(cells, first_day, last_day)],
        dtype=np.float64), {
        "units": "m3 day", "long_name": "weighted volume of the active layers summed over the "
                                        "phase days (associated volume)"})
    both = jw == J_BOTH
    evaluable = (jw != J_UNKNOWN) & (jw != J_PENDING) & (jw != J_OUTSIDE)
    known = jw != J_OUTSIDE
    # per unit first (a contiguous row per unit), then over units
    volume_cells = np.ascontiguousarray(np.where(both, conf_w, 0.0).T).sum(axis=1)
    ds["total_cell_days_both"] = ((), np.int64(both.sum()), {
        "units": "1", "long_name": "unit-days in 'both'"})
    totals = [
        (f"total_area_time_both_{unit}_day", (both.sum(axis=0) * area_u).sum(),
         f"{unit} day", "unit area x days in 'both' (binarized)"),
        ("total_volume_time_both_m3_day", volume_cells.sum(), "m3 day",
         "weighted volume of the active layers over the days in 'both' (never added to the "
         "area-time)"),
        (f"total_area_time_evaluable_{unit}_day", (evaluable.sum(axis=0) * area_u).sum(),
         f"{unit} day", "unit area x days with both sides known and no pending candidate"),
        (f"total_area_time_not_evaluable_{unit}_day",
         ((known & ~evaluable).sum(axis=0) * area_u).sum(), f"{unit} day",
         "unit area x unknown or pending days")]
    if grid:
        exact = np.ascontiguousarray(np.where(both, conf_a[win], 0.0).T).sum(axis=1)
        totals.append(("total_area_time_both_exact_km2_day", exact.sum(), "km2 day",
                       "exact overlap area of the active atmospheric pieces over the days in "
                       "'both'"))
    for name, value, units, long_name in totals:
        ds[name] = ((), np.float64(value), {"units": units, "long_name": long_name})
    weighted = np.zeros((geo.top.size, C), dtype=bool)
    weighted[geo.piece_layer, geo.piece_column] = True
    ds[COLUMN_WEIGHTED] = ((zdim, *unit_dims), weighted[:, cols].reshape(-1, *unit_shape), {
        "long_name": "layer with weight in an evaluated column (inside the range and the "
                     "domain)"})
    ds["layer_top_m"] = (zdim, geo.top, {"units": "m", "positive": "down"})
    ds["layer_bottom_m"] = (zdim, geo.bottom, {"units": "m", "positive": "down"})
    ds.attrs.update({"column_threshold": float(phi), "column_min_vertical_coverage":
                     float(min_coverage), "column_tolerance": float(tolerance),
                     "column_layer_bounds": geo.source})
    if grid:
        _add_grid_blocks(ds, overlap, ga.time_dim, (times, times_m), (w0, w1), fraction_a[win],
                         (theta, tolerance), P, src, both)
    return ds


def _add_grid_blocks(ds, overlap, time_dim, stamps, window, fraction_a, options, P, src,
                     both) -> None:
    """For different grids, check the overlap table, stamps, target-cell variables,
    ``fraction_a`` and per-source-event summaries. The summary counts the union of concurrent
    days across the units the event reaches. Each voxel event belongs to one column."""
    times, times_m = stamps
    w0, w1 = window
    theta, tolerance = options
    for name, var in overlap.dataset.data_vars.items():
        ds[name] = var.variable
    ds.attrs.update(overlap.dataset.attrs)
    ds["time_stamp_a"] = (time_dim, times[w0:w1 + 1],
                          {"long_name": "original stamp of the atmospheric day"})
    ds["time_stamp_m"] = (time_dim, times_m[w0:w1 + 1],
                          {"long_name": "original stamp of the marine day of each row"})
    first = overlap.first_pieces()
    tds = overlap.dataset
    for name, column, units in (("cell_lat", "piece_dst_lat", "degrees_north"),
                                ("cell_lon", "piece_dst_lon", "degrees_east"),
                                ("cell_area_km2", "piece_dst_area_km2", "km2"),
                                ("cell_eligible_area_km2", "piece_dst_eligible_area_km2", "km2"),
                                ("cell_coverage", "piece_dst_coverage", "1")):
        ds[name] = (CELL_DIM, np.asarray(tds[column].values)[first], {"units": units})
    for d in overlap.target_dims:
        ds[f"cell_{index_var(d)}"] = (CELL_DIM, np.asarray(
            tds[f"piece_dst_{index_var(d)}"].values)[first])
    ds["fraction_a"] = ((time_dim, CELL_DIM), fraction_a, {
        "units": "1", "long_name": "fraction of the eligible area of the unit covered by the "
                                   "atmospheric events (confirmed), NaN on unknown days"})
    ds.attrs.update({"grid_binarization_threshold": float(theta),
                     "grid_tolerance": float(tolerance), "grid_remapped_side": "atmospheric",
                     "grid_target_side": "marine (columns)"})
    atm = np.flatnonzero(P["side"] == 0)
    order = atm[np.argsort(P["id"][atm], kind="stable")]
    cut = np.flatnonzero(np.diff(P["id"][order]) != 0) + 1
    bounds = np.concatenate(([0], cut, [order.size])) if order.size else np.zeros(1, np.int64)
    heads = order[bounds[:-1]]
    concurrent = np.zeros(heads.size, dtype=np.int64)
    for g, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        h = heads[g]
        lo, hi = max(int(P["start"][h]), w0), min(int(P["end"][h]), w1)
        own = src.flag[lo:hi + 1, int(P["src_cell"][h])]
        reached = both[lo - w0:hi - w0 + 1][:, P["cell"][order[a:b]]].any(axis=1)
        concurrent[g] = int((own & reached).sum())
    ds["source_side"] = ("source", np.zeros(heads.size, dtype=np.int8), {
        "flag_values": np.arange(2, dtype=np.int8), "flag_meanings": "atmospheric marine"})
    ds["source_event_id"] = ("source", P["id"][heads].astype(np.int64))
    ds["source_start"] = ("source", times[P["start"][heads]])
    ds["source_end"] = ("source", times[P["end"][heads]])
    ds["source_n_cells"] = ("source", np.diff(bounds).astype(np.int64), {
        "long_name": "units (columns) in which the atmospheric event is listed"})
    ds["source_active_days"] = ("source", P["active"][heads].astype(np.int64), {
        "units": "days", "long_name": "fraction denominator (the event, in the window)"})
    ds["source_concurrent_days"] = ("source", concurrent, {
        "units": "days", "long_name": "days of the event, active in its own cell, with 'both' in "
                                      "some unit it reaches (union, not a sum)"})
    ds["source_censored"] = ("source", P["censored"][heads].astype(bool))


# --- invariants -------------------------------------------------------------------------------


def check_column(result, ds, check, states, phase_cell, times) -> None:
    """Value rules shared by both forms of ``column_projection``: the column variables, the
    binarization of ``fraction_m`` (and of ``fraction_a`` over a table), the phase and total
    area-time and volume-time, the relations and the parents (the voxel states and, over a table,
    the atmospheric source states are not stored, so those parents are checked against their
    unit)."""
    A, M, J = states
    T = A.shape[0]
    sp = result._unit_dims
    flat = (T, -1)
    Af, Mf, Jf = A.reshape(flat), M.reshape(flat), J.reshape(flat)
    params = dict(result.coupling.spatial_params)
    grid = "grid" in params
    u = area_unit(grid)
    zmin, zmax = float(params["depth_min_m"]), float(params["depth_max_m"])
    phi = float(ds.attrs["column_threshold"])
    eps = float(ds.attrs["column_tolerance"])
    cmin = float(ds.attrs["column_min_vertical_coverage"])
    check(phi == float(params["column_threshold"])
          and cmin == float(params["min_vertical_coverage"]),
          "column threshold or minimum coverage differ from the CouplingSpec")
    check(0.0 <= eps < phi, "column_tolerance outside [0, column_threshold)")

    def units(name):
        return np.asarray(ds[name].transpose(*sp).values).reshape(-1)

    def window_values(name):
        return np.asarray(ds[name].transpose(result.grid_a.time_dim, *sp).values,
                          np.float64).reshape(flat)

    area, cov, thick = units("cell_area_m2"), units("column_coverage"), units("column_thickness_m")
    volume, evaluated = units("column_volume_m3"), units("column_evaluated").astype(bool)
    area_u = units("cell_eligible_area_km2") if grid else area
    check(np.isclose(cov, thick / (zmax - zmin), rtol=SUM_RTOL, atol=0.0),
          "column_coverage != column_thickness_m / (depth_max - depth_min)")
    check(np.isclose(volume, area * thick, rtol=SUM_RTOL, atol=0.0),
          "column_volume_m3 != cell area x column thickness")
    check(evaluated == ((thick > 0) & (cov >= cmin - COVERAGE_TOL)),
          "column_evaluated != coverage reaching the declared minimum")
    check((Mf == OUTSIDE) == ~evaluated[None, :], "state_m outside != column not evaluated")

    def binarized(values, states_, limit, label):
        nan = np.isnan(values)
        check(nan == ((states_ == UNKNOWN) | (states_ == OUTSIDE)),
              f"{label} NaN != unknown or outside")
        f = np.where(nan, 0.0, values)
        check(nan | ((f >= -F32_TOL) & (f <= 1 + F32_TOL)), f"{label} outside [0, 1]")
        check((states_ != PRESENT) | (f >= limit - F32_TOL), f"present {label} below the limit")
        check(~np.isin(states_, (ABSENT, CANDIDATE)) | (f < limit + F32_TOL),
              f"absent or candidate {label} at or above the limit")
        return f

    limit = phi - eps
    f = binarized(window_values("fraction_m"), Mf, limit, "fraction_m")
    both = Jf == J_BOTH
    if grid:
        theta = float(ds.attrs["grid_binarization_threshold"])
        check(theta == float(params["binarization_threshold"])
              and float(ds.attrs["grid_tolerance"]) == eps,
              "grid threshold or tolerance differ from the CouplingSpec or the column tolerance")
        fa = binarized(window_values("fraction_a"), Af, theta - eps, "fraction_a")
        check(np.isclose(float(ds["total_area_time_both_exact_km2_day"]),
                         np.where(both, fa * area_u[None, :], 0.0).sum(), rtol=F32_TOL, atol=0.0),
              "total_area_time_both_exact != fraction_a x eligible area over the 'both' days")
    # phases: area-time = unit area x duration; volume-time between the binarized bounds and
    # equal to the stored daily fraction x column volume (fraction_m is float32)
    n = ds.sizes["phase"]
    duration = np.asarray(ds["phase_duration_days"].values)
    at = np.asarray(ds[f"phase_area_time_{u}_day"].values)
    vt = np.asarray(ds["phase_volume_time_m3_day"].values)
    check(at == area_u[phase_cell] * duration, "phase_area_time != unit area x duration")
    top = volume[phase_cell] * duration
    check((vt <= top * (1 + SUM_RTOL)) & (vt >= (limit - F32_TOL) * top * (1 - SUM_RTOL)),
          "phase_volume_time outside [(phi - tolerance) x column volume, column volume] x days")
    fv = f * volume[None, :]
    first = np.searchsorted(times, ds["phase_start"].values)
    for k in range(n):
        expected = fv[first[k]:first[k] + duration[k], phase_cell[k]].sum()
        check(np.isclose(vt[k], expected, rtol=F32_TOL, atol=0.0),
              "phase_volume_time != fraction_m x column volume summed over the phase days")
    # layers: stored bounds, weighted layers per column (they rebuild the thickness and the
    # layer count exactly)
    zdim = result.grid_m.spatial_dims[0]
    top_m = np.asarray(ds["layer_top_m"].transpose(zdim).values, float)
    bottom_m = np.asarray(ds["layer_bottom_m"].transpose(zdim).values, float)
    inside = np.maximum(0.0, np.minimum(bottom_m, zmax) - np.maximum(top_m, zmin))
    n_layers = units("column_n_layers")
    check(bottom_m > top_m, "layer_bottom_m <= layer_top_m")
    check((n_layers > 0) == evaluated, "column_n_layers > 0 != column evaluated")
    weighted = np.asarray(ds[COLUMN_WEIGHTED].transpose(zdim, *sp).values, bool).reshape(
        top_m.size, -1)
    check(weighted.sum(axis=0) == n_layers, "column_n_layers != weighted layers of the column")
    check(~weighted | (inside[:, None] > 0), "a weighted layer outside the range")
    check(np.isclose(np.where(weighted, inside[:, None], 0.0).sum(axis=0), thick,
                     rtol=SUM_RTOL, atol=0.0) | ~evaluated,
          "column_thickness_m != sum of the weighted layers inside the range")
    # totals
    known = Jf != J_OUTSIDE
    evaluable = known & (Jf != J_UNKNOWN) & (Jf != J_PENDING)
    check(int(ds["total_cell_days_both"]) == both.sum(), "total_cell_days_both != 'both' days")
    for name, expected in ((f"total_area_time_both_{u}_day", (both.sum(axis=0) * area_u).sum()),
                           (f"total_area_time_evaluable_{u}_day",
                            (evaluable.sum(axis=0) * area_u).sum()),
                           (f"total_area_time_not_evaluable_{u}_day",
                            ((known & ~evaluable).sum(axis=0) * area_u).sum())):
        check(np.isclose(float(ds[name]), expected, rtol=SUM_RTOL, atol=0.0), f"{name} != sum")
    check(np.isclose(float(ds["total_volume_time_both_m3_day"]), np.where(both, fv, 0.0).sum(),
                     rtol=F32_TOL, atol=0.0),
          "total_volume_time_both != fraction_m x column volume over the 'both' days")
    layer_h = (inside, top_m, bottom_m, weighted)
    _check_relations(result, ds, check, n, phase_cell, (grid, u, area, area_u, layer_h))
    _check_parents(result, ds, check, (Af, Mf, Jf), times, phase_cell,
                   (grid, u, area, n_layers, layer_h))
    if grid:
        _check_sources(ds, check)


def _check_relations(result, ds, check, n: int, phase_cell, geometry) -> None:
    grid, u, area, area_u, (inside, _, _, weighted) = geometry
    m = ds.sizes["relation"]
    phase = np.asarray(ds["relation_phase"].values)
    check(np.isin(phase, np.arange(1, n + 1)), "a relation points to no phase")
    check(np.unique(phase).size == n, "every phase needs at least one relation")
    if not grid:
        ev_a = np.asarray(ds["relation_event_id_a"].values)
        for k in range(1, n + 1):
            check(np.unique(ev_a[phase == k]).size <= 1,
                  "the relations of a phase must share the atmospheric event of the cell")
    if m:
        unit = phase_cell[phase - 1]
        conc = np.asarray(ds["relation_concurrent_days"].values)
        duration = np.asarray(ds["phase_duration_days"].values)
        check((conc >= 1) & (conc <= duration[phase - 1]),
              "relation concurrent days outside [1, phase duration]")
        layer = np.asarray(ds["relation_layer_index"].values)
        check(weighted[layer, unit], "a relation to a layer without weight in its column")
        check(np.isclose(np.asarray(ds["relation_piece_volume_m3"].values),
                         area[unit] * inside[layer], rtol=SUM_RTOL, atol=0.0),
              "relation_piece_volume != cell area x effective thickness of the layer")
        piece = np.asarray(ds[f"relation_piece_area_{u}"].values)
        check((piece > 0) & (piece <= area_u[unit] * (1 + SUM_RTOL)) if grid
              else piece == area[unit], "relation_piece_area outside the unit")
        _check_relation_parents(result, ds, check, (unit, layer, conc, piece), u)
    lag = np.asarray(ds["relation_lag_start_days"].values)
    start_a = ds["relation_start_a"].values.astype("datetime64[D]")
    start_m = ds["relation_start_m"].values.astype("datetime64[D]")
    check(lag == (start_m - start_a) // ONE_DAY, "lag != start_M - start_A")
    status = np.asarray(ds["relation_status"].values)
    uncertain = np.asarray(ds["relation_lag_uncertain"].values)
    in_window = np.asarray(ds["relation_lag_in_window"].values)
    low, high = result.coupling.lag_window_days
    check(in_window == ((lag >= low) & (lag <= high)), "lag_in_window != lag in the window")
    check((status == PENDING) == uncertain, "pending status != uncertain lag")
    check(uncertain | (status == np.where(in_window, ELIGIBLE, NOT_ELIGIBLE)),
          "eligibility != lag in the window")


def _check_relation_parents(result, ds, check, relation, u: str) -> None:
    """Every relation points to a qualified parent of each side in its unit, with the layer and
    the area and volume pieces of those parents, and no more concurrent days than either; with
    ``min_phase_days = 1`` every 'both' day is in a phase, so the relations of a parent cover
    its concurrent days. The completeness of the list of pairs needs
    the daily voxel and source states, which are not stored: the tests check it against a hand
    oracle."""
    unit, layer, conc, piece = relation
    n = ds.sizes["parent"]
    side = np.asarray(ds["parent_side"].values)
    pid = np.asarray(ds["parent_event_id"].values)
    cell = result._cells(ds, "parent", n)
    qualified = np.asarray(ds["parent_qualified"].values)
    p_conc = np.asarray(ds["parent_concurrent_days"].values)
    p_layer = np.asarray(ds["parent_layer_index"].values)
    p_area = np.asarray(ds[f"parent_piece_area_{u}"].values)
    p_volume = np.asarray(ds["parent_piece_volume_m3"].values)
    volume = np.asarray(ds["relation_piece_volume_m3"].values)
    rows = {(int(s), int(i), int(c)): r for r, (s, i, c) in enumerate(zip(side, pid, cell))}
    ev = (np.asarray(ds["relation_event_id_a"].values),
          np.asarray(ds["relation_event_id_m"].values))
    covered = np.zeros(n, dtype=np.int64)
    for r in range(unit.size):
        ra = rows.get((0, int(ev[0][r]), int(unit[r])))
        rm = rows.get((1, int(ev[1][r]), int(unit[r])))
        ok = ra is not None and rm is not None and bool(qualified[ra]) and bool(qualified[rm])
        check(ok, "a relation without its two qualified parents in its unit")
        if not ok:
            continue
        check(layer[r] == p_layer[rm] and piece[r] == p_area[ra] and volume[r] == p_volume[rm],
              "relation layer or pieces differ from those of its parents")
        check(conc[r] <= min(p_conc[ra], p_conc[rm]),
              "relation concurrent days above those of one of its parents")
        covered[ra] += conc[r]
        covered[rm] += conc[r]
    if result.coupling.min_phase_days == 1:
        check(covered >= p_conc, "the relations of a parent do not cover its concurrent days")


def _check_parents(result, ds, check, states, times, phase_cell, geometry) -> None:
    from ._compound import COVERED, PARTIAL, STAND_ALONE, UNDETERMINED

    Af, Mf, Jf = states
    grid, u, area, n_layers, (inside, top_m, bottom_m, weighted) = geometry
    n = ds.sizes["parent"]
    side = np.asarray(ds["parent_side"].values)
    pid = np.asarray(ds["parent_event_id"].values)
    cell = result._cells(ds, "parent", n)
    layer = np.asarray(ds["parent_layer_index"].values)
    qualified = np.asarray(ds["parent_qualified"].values)
    active = np.asarray(ds["parent_active_days"].values)
    conc = np.asarray(ds["parent_concurrent_days"].values)
    unknown = np.asarray(ds["parent_n_unknown_days"].values)
    pending = np.asarray(ds["parent_n_pending_days"].values)
    censored = np.asarray(ds["parent_censored"].values)
    klass = np.asarray(ds["parent_class"].values)
    container = np.asarray(ds["parent_container_event_id"].values)
    atm = side == 0
    check(np.isin(side, (0, 1)) & np.isin(klass, range(6)), "unknown parent side or class")
    check(atm == (layer == -1), "parent_layer_index must be -1 exactly for atmospheric parents")
    check((klass == PENDING_CLASS) == ~qualified, "pending class != unqualified candidate")
    check((conc >= 0) & (conc <= active), "concurrent days outside [0, active days]")
    undetermined = klass == UNDETERMINED
    check(undetermined == (qualified & (censored | (unknown > 0) | (pending > 0))),
          "undetermined != (censored, with unknown or pending days)")
    check(qualified | (conc == 0), "a candidate with concurrent days")
    check((klass != STAND_ALONE) | (conc == 0), "stand_alone parent with concurrent days")
    check(~qualified | undetermined | (conc > 0) | (klass == STAND_ALONE),
          "a parent without concurrent days must be stand_alone")
    check((klass == CONTAINED) == (container > 0), "container id != class contained")
    check((klass != CONTAINED) | (conc == active), "contained parent with non-concurrent days")
    check((klass != COVERED) | (conc == active), "covered parent with non-concurrent days")
    check((klass != PARTIAL) | (conc < active), "partial parent covered on every active day")
    check(len({(int(s), int(i), int(c)) for s, i, c in zip(side, pid, cell)}) == n,
          "parent rows are not unique per (side, event, cell)")
    days = times.astype("datetime64[D]")
    lo = np.searchsorted(days, ds["parent_start"].values.astype("datetime64[D]"), side="left")
    hi = np.searchsorted(days, ds["parent_end"].values.astype("datetime64[D]"), side="right") - 1
    for r in range(n):
        c, s, e = int(cell[r]), int(lo[r]), int(hi[r])
        joint_days = Jf[s:e + 1, c]
        check(unknown[r] == (joint_days == J_UNKNOWN).sum(), "parent_n_unknown_days != unknown")
        check(pending[r] == (joint_days == J_PENDING).sum(), "parent_n_pending_days != pending")
        if atm[r] and not grid:
            own = Af[s:e + 1, c]
            check(active[r] == (own == (PRESENT if qualified[r] else CANDIDATE)).sum(),
                  "parent_active_days != days of the atmospheric parent in its cell")
            check(conc[r] == (joint_days == J_BOTH).sum(), "parent_concurrent_days != 'both'")
        else:
            check(conc[r] <= (joint_days == J_BOTH).sum(),
                  "a parent concurrent on days that are not 'both' in its unit")
    # The container is a qualified parent on the other side of the same unit. Its interval
    # holds the contained parent, which on the atmospheric side is
    # contained only when a single layer feeds the column, a voxel one only when a single
    # atmospheric cell feeds the unit
    if grid:
        table = result.overlap
        in_domain = np.asarray(table.dataset["piece_in_domain"].values).astype(bool)
        n_air = np.bincount(table.cell_ids()[in_domain], minlength=n_layers.size)
    else:
        n_air = np.ones(n_layers.size, dtype=np.int64)
    p_start = ds["parent_start"].values
    p_end = ds["parent_end"].values
    rows = {(int(side[r]), int(pid[r]), int(cell[r])): r for r in range(n)}
    for r in np.flatnonzero(klass == CONTAINED):
        other = rows.get((1 - int(side[r]), int(container[r]), int(cell[r])))
        check(other is not None and qualified[other] and p_start[other] <= p_start[r]
              and p_end[r] <= p_end[other],
              "the container of a contained parent is not a qualified parent of the other side, "
              "in its unit, holding its interval")
        check(n_layers[cell[r]] == 1 if atm[r] else n_air[cell[r]] == 1,
              "a parent is contained while several cells or layers feed the other side")
    # fractions: area-time for the atmospheric parents, volume-time for the voxel ones, never
    # both. Every stored fraction is its numerator over its denominator.
    an = np.asarray(ds[f"parent_area_time_numerator_{u}_day"].values)
    ad = np.asarray(ds[f"parent_area_time_denominator_{u}_day"].values)
    piece_a = np.asarray(ds[f"parent_piece_area_{u}"].values)
    src_a = np.asarray(ds[f"parent_source_area_{u}"].values)
    vn = np.asarray(ds["parent_volume_time_numerator_m3_day"].values)
    vd = np.asarray(ds["parent_volume_time_denominator_m3_day"].values)
    w = np.asarray(ds["parent_piece_volume_m3"].values)
    whole = np.asarray(ds["parent_voxel_volume_m3"].values)
    for name, values, defined in (("area-time", an, atm), ("piece area", piece_a, atm),
                                  ("volume-time", vn, ~atm), ("piece volume", w, ~atm),
                                  ("voxel volume", whole, ~atm)):
        check(np.isnan(values) == ~defined, f"{name} defined on the wrong side of the parents")
    check(~atm | ((an == piece_a * conc) & (ad == src_a * active)),
          "atmospheric area-time != piece area x concurrent days over cell area x active days")
    check(~atm | ((piece_a > 0) & (piece_a <= src_a * (1 + SUM_RTOL))),
          "atmospheric piece outside (0, its cell]")
    if not grid:
        check(~atm | ((piece_a == area[cell]) & (src_a == area[cell])),
              "on a common grid the atmospheric piece is the whole cell")
    check(atm | ((vn == w * conc) & (vd == whole * active)),
          "voxel volume-time != layer weight x concurrent days over whole voxel x active days")
    if (~atm).any():
        k = layer[~atm]
        a_ = area[cell[~atm]]
        check(np.isclose(whole[~atm], a_ * (bottom_m[k] - top_m[k]), rtol=SUM_RTOL, atol=0.0),
              "parent_voxel_volume != cell area x layer thickness")
        check(np.isclose(w[~atm], a_ * inside[k], rtol=SUM_RTOL, atol=0.0) & (inside[k] > 0),
              "parent_piece_volume != cell area x effective thickness inside the range")
        check(weighted[k, cell[~atm]], "a voxel parent in a layer without weight in its column")
    for name, top, bottom, defined in (
            ("parent_fraction_temporal", conc, active, np.ones(n, bool)),
            ("parent_fraction_area_time", an, ad, atm),
            ("parent_fraction_volume_time", vn, vd, ~atm)):
        stored = np.asarray(ds[name].values, np.float64)
        expected = _ratio(np.where(defined, top, np.nan), np.where(defined, bottom, np.nan))
        check((np.isnan(stored) & np.isnan(expected)) | (stored == expected),
              f"{name} != numerator / denominator (NaN where not defined)")
    # phases of a parent: those of its unit with a relation to it
    rel_phase = np.asarray(ds["relation_phase"].values)
    rel_unit = phase_cell[rel_phase - 1] if rel_phase.size else rel_phase
    rel_ev = (np.asarray(ds["relation_event_id_a"].values),
              np.asarray(ds["relation_event_id_m"].values))
    n_phases = np.asarray(ds["parent_n_phases"].values)
    expected = [np.unique(rel_phase[(rel_ev[int(side[r])] == pid[r]) & (rel_unit == cell[r])]).size
                for r in range(n)]
    check(n_phases == np.asarray(expected, dtype=np.int64),
          "parent_n_phases != the phases of its unit related to it")


def _check_sources(ds, check) -> None:
    """Check the summary per atmospheric source event against its instances (the union of
    their concurrent days is at least the largest and at most their sum and the active days)."""
    side = np.asarray(ds["parent_side"].values)
    pid = np.asarray(ds["parent_event_id"].values)[side == 0]
    active = np.asarray(ds["parent_active_days"].values)[side == 0]
    conc = np.asarray(ds["parent_concurrent_days"].values)[side == 0]
    ident = np.asarray(ds["source_event_id"].values)
    check(np.asarray(ds["source_side"].values) == 0, "a source row that is not atmospheric")
    check(np.array_equal(np.sort(ident), np.unique(pid)),
          "the source rows are not the atmospheric parents, once each")
    n_cells = np.asarray(ds["source_n_cells"].values)
    s_active = np.asarray(ds["source_active_days"].values)
    s_conc = np.asarray(ds["source_concurrent_days"].values)
    for k, i in enumerate(ident.tolist()):
        mine = pid == i
        check(n_cells[k] == mine.sum(), "source_n_cells != the units listing the event")
        check(np.all(active[mine] == s_active[k]), "source_active_days != its instances")
        if mine.any():
            check(conc[mine].max() <= s_conc[k] <= min(conc[mine].sum(), s_active[k]),
                  "source_concurrent_days outside [max, min(sum, active)] of its instances")
