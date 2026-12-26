# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Optional partition of merged patches by their nearest parent cell.

The default genealogy behavior is not to partition: a merged patch is one node with several
parents. This operation, off unless called, returns a **new** ObjectField in which every patch
with two or more linked parents on the previous day is split into one part per parent: each
cell goes to the parent with the nearest cell on the previous day (Euclidean distance on the
index grid, periodic in x when the grid is; in a volume over (z, y, x)), as marEx's
``nn_partitioning`` does on structured grids. The first parent in raster order keeps the
patch. Days are processed in order, so the parents of a day are the parts of the previous one.
A part may be split in pieces.

Two optional variants, off unless asked for (``method`` and ``metric``):

- ``method="geodesic"``: each cell goes to the parent whose overlap with the patch (the cells
  of the patch that the parent held the day before) is nearest along a path that stays inside
  the patch, with the neighbourhood of the recipe's last segment step. Every piece of a part
  then contains cells of its parent: no piece is reached across a gap. The patches of a
  recipe are connected; only objects already partitioned with ``nearest`` can hold a piece
  that no parent overlaps, and it goes to the nearest parent cell in a straight line.
- ``metric="km"`` (surfaces only): great-circle distances between cell centres instead of
  distances on the index grid. With ``method="geodesic"`` each step of a path weighs the
  distance between its two cell centres.

In both variants a cell at the same distance from several parents (a relative difference below
1e-9, so that rounding does not decide) goes to the one with the lowest label; a cell that a
parent overlaps is always that parent's. On paths the tie is judged at each step and passed on
to the cells behind it, so that a part stays in one piece with its parent.

The default (``nearest`` on the ``index`` grid) is the one compared with marEx; the variants
have not been compared with any other tool.

It changes the objects (their number, areas and merges, and how events connect), not the cells
of the daily patches: `label` covers the same cells, and `check_against` still holds. With a
track step the tracks are computed again on the parts, so a part that no longer lasts the
minimum duration by itself loses its track and its cells leave `processed_mask`. It is not
equivalent to the partition of marEx: marEx consolidates identities as it goes, so who is a
parent can differ; no equivalence is claimed without a comparison with marEx itself.
"""

from __future__ import annotations

from os import PathLike

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from . import _morph, _track
from ._errors import NotSupportedError
from ._lineage import LinkPolicy
from ._maps import blocks, fill
from ._mask import XMask
from ._objects import (
    AREA_BOUNDS,
    OBJECT_DIM,
    NewMaps,
    ObjectField,
    TableParts,
    assemble,
    build_geometry,
    cell_weights,
    vertical_thickness,
)
from ._schema import check_choice, require
from ._specs import ProcessingStep, Provenance


def _relabel(day: np.ndarray) -> np.ndarray:
    """Labels 1..n of one day in order of first cell (raster order)."""
    flat_day = day.ravel()
    values, first = np.unique(flat_day, return_index=True)
    keep = values > 0
    values, first = values[keep], first[keep]
    lut = np.zeros(int(flat_day.max()) + 1 if flat_day.size else 1, np.int32)
    lut[values[np.argsort(first)]] = np.arange(1, values.size + 1, dtype=np.int32)
    return lut[day]


def _nearest(parents: np.ndarray, spatial_shape, periodic: bool) -> np.ndarray:
    """For every cell, the label of the nearest cell of `parents` (labels > 0) on the index grid."""
    grid = parents.reshape(spatial_shape)
    if periodic:
        grid = np.concatenate([grid, grid, grid], axis=-1)
    _, index = distance_transform_edt(grid == 0, return_indices=True)
    nearest = grid[tuple(index)]
    if periodic:
        nx = spatial_shape[-1]
        nearest = nearest[..., nx:2 * nx]
    return nearest.reshape(parents.shape)


_EARTH_KM = 6371.0
_TIE = 1e-9         # relative difference below which two distances are the same


def _unit_vectors(lat, lon) -> np.ndarray:
    """Cell centres on the unit sphere (chord distance is monotonic in great-circle distance)."""
    p, q = np.deg2rad(lat), np.deg2rad(lon)
    return np.stack([np.cos(p) * np.cos(q), np.cos(p) * np.sin(q), np.sin(p)], axis=-1)


def _nearest_km(parents: np.ndarray, cells: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """Label of the nearest parent cell (great-circle) for every cell of `cells` (flat view);
    the lowest label among the parents at the same distance.
    """
    where = np.flatnonzero(parents.ravel() > 0)
    names, points = parents.ravel()[where], xyz.reshape(-1, 3)
    target = np.flatnonzero(cells.ravel())
    tree = cKDTree(points[where])
    distance, k = tree.query(points[target], k=2)          # a missing second one is at infinity
    label = names[k[:, 0]]
    # the tolerance is on the angle, not on the chord, which hardly grows near the antipode
    angle = 2 * np.arcsin(np.clip(distance[:, 0] / 2, 0, 1)) * (1 + _TIE)
    reach = 2 * np.sin(np.minimum(angle, np.pi) / 2)
    for i in np.flatnonzero(distance[:, 1] <= reach):
        label[i] = names[tree.query_ball_point(points[target[i]], reach[i])].min()
    out = np.zeros(parents.size, parents.dtype)
    out[target] = label
    out = out.reshape(parents.shape)
    return np.where(cells & (parents > 0), parents, out)


def _geodesic(parents: np.ndarray, cells: np.ndarray, spatial_shape, offsets, periodic: bool,
              xyz: np.ndarray | None) -> np.ndarray:
    """Label of the parent whose overlap with `cells` is nearest inside `cells` (Dijkstra).

    `parents` and `cells` are one day of the flat view; `offsets` are those of the segment step
    that made the patch. A step weighs its length on the index grid or, with `xyz`, the
    great-circle distance between the two cell centres. Among parents at the same distance the
    lowest label wins. A cell that no overlap reaches inside
    the patch (a loose piece of objects partitioned before with `nearest`) stays 0 and is
    filled by the caller.
    """
    grid = cells.reshape(spatial_shape)
    volume = grid.ndim == 3
    ny, nx = grid.shape[-2:]
    nz = grid.shape[0] if volume else 1
    coords = np.nonzero(grid)
    zs = coords[0] if volume else np.zeros(coords[0].size, dtype=np.int64)
    ys, xs = coords[-2], coords[-1]
    m = ys.size
    index = np.full((nz, ny, nx), -1, dtype=np.int64)
    index[zs, ys, xs] = np.arange(m)
    src, dst, length = [], [], []
    for offset in _morph.forward(offsets):
        dz, dy, dx, rows = _morph.unpack(offset)
        tz, ty, tx = zs + dz, ys + dy, xs + dx
        ok = (ty >= 0) & (ty < ny) & (tz >= 0) & (tz < nz)
        if periodic:
            tx = tx % nx
        else:
            ok &= (tx >= 0) & (tx < nx)
        if rows is not None:
            ok &= (rows[ys] if rows.ndim == 1 else rows[ys, xs] if rows.ndim == 2
                   else rows[zs, ys, xs])
        sel = np.flatnonzero(ok)
        other = index[tz[sel], ty[sel], tx[sel]]
        hit = other >= 0
        a, b = sel[hit], other[hit]
        if xyz is None:
            w = np.full(a.size, float(np.sqrt(dz * dz + dy * dy + dx * dx)))
        else:
            pa, pb = xyz[ys[a], xs[a]], xyz[ys[b], xs[b]]
            chord = np.linalg.norm(pa - pb, axis=-1)
            w = 2 * _EARTH_KM * np.arcsin(np.clip(chord / 2, 0, 1))
        src.append(a), dst.append(b), length.append(np.maximum(w, 1e-12))
    src = np.concatenate(src) if src else np.zeros(0, dtype=np.int64)
    dst = np.concatenate(dst) if dst else np.zeros(0, dtype=np.int64)
    length = np.concatenate(length) if length else np.zeros(0)
    # one edge per pair of cells: on a narrow periodic grid two offsets can join the same two
    # cells, and a sparse matrix would add their lengths
    low, high = np.minimum(src, dst), np.maximum(src, dst)
    order = np.lexsort((length, high, low))
    low, high, length = low[order], high[order], length[order]
    keep = low != high
    keep[1:] &= (low[1:] != low[:-1]) | (high[1:] != high[:-1])
    low, high, length = low[keep], high[keep], length[keep]
    graph = coo_matrix((length, (low, high)), shape=(m, m)).tocsr()
    flat_label = parents.reshape(spatial_shape)[coords]
    markers = np.flatnonzero(flat_label > 0)
    dist, _, origin = dijkstra(graph, directed=False, indices=markers, min_only=True,
                               return_predecessors=True)
    label = np.zeros(m, parents.dtype)
    label[origin >= 0] = flat_label[origin[origin >= 0]]
    # ties: the lowest label among the parents of every shortest path, passed on along the edges
    # that belong to one
    before, after = np.concatenate([low, high]), np.concatenate([high, low])
    step = np.concatenate([length, length])
    on_path = np.isfinite(dist[before]) & (dist[after] > 0)
    before, after, step = before[on_path], after[on_path], step[on_path]
    shortest = dist[before] + step <= dist[after] * (1 + _TIE)
    before, after = before[shortest], after[shortest]
    while True:
        lower = label[before] < label[after]
        if not lower.any():
            break
        np.minimum.at(label, after[lower], label[before[lower]])
    out = np.zeros(grid.shape, parents.dtype)
    out[coords] = label
    return out.reshape(parents.shape)


def partition_merges(objects: ObjectField, mask: XMask, *,
                     policy: LinkPolicy | None = None, method: str = "nearest",
                     metric: str = "index",
                     provenance: Provenance | None = None,
                     scratch_dir: str | PathLike | None = None,
                     max_working_bytes: int | None = None) -> ObjectField:
    """Split every merged patch of `objects` among its parents (see the module for marEx).

    `mask` is the XMask the objects were built from; `policy` decides which overlaps are links
    (default: that of the track step, as in `build_lineage`). Only gap-free links of
    consecutive days are partitioned. ``method``: ``"nearest"`` (default, the nearest parent
    cell in a straight line) or ``"geodesic"`` (the nearest parent overlap along paths inside
    the patch). ``metric``: ``"index"`` (default, the index grid) or ``"km"`` (great-circle
    distance between cell centres, surfaces only). Returns a new ObjectField with the same
    recipe and analysis mode, tables and tracks recomputed, and a provenance step
    ``partition_merges``. Its maps are new ones: `scratch_dir` and `max_working_bytes` say where
    they are kept and how much they may take, as in `build_objects`.
    """
    check_choice("method", method, ("nearest", "geodesic"))
    check_choice("metric", metric, ("index", "km"))
    require(isinstance(objects, ObjectField), "objects must be an ObjectField")
    require(isinstance(mask, XMask), "mask must be an XMask")
    require(objects.has_label, "the ObjectField has no patches (no segment step)")
    require(objects.recipe is not None, "partition_merges needs objects built by xHW "
            "(external objects can be partitioned by their own method and ingested)",
            NotSupportedError)
    require(mask.provenance.run_id == objects.source_mask_run_id,
            "mask is not the source of the objects")
    if policy is None:
        policy = (LinkPolicy.from_track(objects.recipe.steps[-1]) if objects.recipe.has_track
                  else LinkPolicy())
    g, md = mask.grid, mask.dataset
    require(metric == "index" or g.support == "surface",
            "metric='km' needs a surface (a line has no horizontal coordinates and a volume "
            "would mix depth with horizontal distance)", NotSupportedError)
    maps = NewMaps(mask, objects.recipe, scratch_dir, max_working_bytes)
    maps.read(mask, objects.source_layer)
    # the cells do not change: the processed mask of the objects is passed as it is (with a
    # track step `assemble` derives it again from the recomputed tracks)
    old, out = objects.dataset, maps.label
    weights, unit = cell_weights(old, g)
    weights = weights.reshape(-1, weights.shape[-1])
    fill(out.reshape(maps.shape), old["label"].variable)
    fill(maps.processed.reshape(maps.shape), old["processed_mask"].variable)
    require(out.max(axis=(1, 2)).sum() == old.sizes[OBJECT_DIM],
            "label field and object table disagree")
    lat = lon = xyz = offsets = None
    if metric == "km" or method == "geodesic":
        lat, lon = _morph.axes(md, g)
    if metric == "km":
        xyz = _unit_vectors(*_morph.cell_coords(lat, lon))
        require(bool(np.isfinite(xyz[out.max(axis=0) > 0]).all()),
                "metric='km' needs the latitude and longitude of every cell of a patch; some "
                "are missing or not finite")
    if method == "geodesic":
        segment = [s for s in objects.recipe.steps if s.op == "segment"][-1]
        offsets = _morph.build_offsets(segment.footprint, lat, lon, g.periodic_x,
                                       _morph.is_volume(g), _morph.is_line(g),
                                       vertical_thickness(md, g))
    rows, nx = out.shape[1:]
    spatial_shape = ((md.sizes[g.spatial_dims[0]], rows // md.sizes[g.spatial_dims[0]], nx)
                     if g.support == "volume" else (rows, nx))
    n_split = 0
    for t in range(1, out.shape[0]):
        a, b = out[t - 1], out[t]
        if not a.any() or not b.any():
            continue
        la, lb, shared = _track.overlap_pairs(a, b, weights)
        area_a = np.bincount(a.ravel(), weights=weights.ravel(), minlength=int(a.max()) + 1)
        area_b = np.bincount(b.ravel(), weights=weights.ravel(), minlength=int(b.max()) + 1)
        value = _track.measure(policy.measure, shared, area_a[la], area_b[lb])
        linked = (shared > 0) & (value >= policy.threshold)
        la, lb = la[linked], lb[linked]
        day = b.copy()
        next_label = int(b.max()) + 1
        for child in np.unique(lb):
            parents = np.sort(la[lb == child])
            if parents.size < 2:
                continue
            n_split += 1
            cells = b == child
            candidates = np.where(np.isin(a, parents), a, 0)
            if method == "geodesic":
                nearest = _geodesic(np.where(cells, candidates, 0), cells, spatial_shape,
                                    offsets, g.periodic_x, xyz)
                lost = cells & (nearest == 0)
                if lost.any():                        # no path: the straight-line nearest
                    straight = (_nearest_km(candidates, lost, xyz) if xyz is not None
                                else _nearest(candidates, spatial_shape, g.periodic_x))
                    nearest = np.where(lost, straight, nearest)
            elif metric == "km":
                nearest = _nearest_km(candidates, cells, xyz)
            else:
                nearest = _nearest(candidates, spatial_shape, g.periodic_x)
            for i, parent in enumerate(parents):
                if i == 0:
                    continue                          # the first parent keeps the patch
                day[cells & (nearest == parent)] = next_label
                next_label += 1
        out[t] = _relabel(day)
    geometry = build_geometry(md, g)[2]
    parts = TableParts(weights, geometry)
    for first, stop in blocks(out.shape):
        parts.add(out[first:stop])
    if provenance is None:
        provenance = Provenance.new(parents=(objects.provenance.run_id, mask.provenance.run_id),
                                    steps=(ProcessingStep(
                                        name="partition_merges",
                                        params=(("policy_id", policy.spec_id),
                                                ("method", {
                                                    "nearest": "nearest_parent_cell",
                                                    "geodesic": "geodesic_parent_overlap",
                                                }[method]),
                                                *((("metric", metric),)
                                                  if metric != "index" else ()),
                                                ("n_partitioned", n_split))),))
    # the areas keep the calibration sample of the objects they come from
    area = old["object_area"].attrs
    return assemble(mask, objects.recipe, objects.analysis_mode, provenance, maps, parts, weights,
                    unit, geometry, bounds={k: area[k] for k in (*AREA_BOUNDS, "bounds_version")
                                            if k in area})
