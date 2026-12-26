# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Metrics of branches and spacetime events (genealogy, and of declared numerical rules).

Level 1 (scalars, stored): size maximum and the day of that peak, size-days (the sum of daily
sizes, which is **not** the footprint), the footprint (union of occupied cells, computed on
the label field, never by adding branches), the net displacement and the path length of the
daily centroid (horizontal great-circle distance on surfaces and volumes, kept apart from the
vertical one in volumes; along-line distance on lines), and in volumes the horizontal
footprint (columns occupied at some level) and the depth range. "Size" is a length, an area or
a volume according to the support. Level 2 (series) is the node table grouped by branch or
event. Level 3 (maps) is computed on demand. Intensity (mean, maximum, cumulative, the day of
its peak) needs a `field` and is off by default; the daily spatial mean is weighted by the
cell measure unless ``weighted=False`` (the plain mean of cells, an approximation).

A group is given by ``(node, group)`` pairs (0-based group), so a node may count in several
groups: in monitoring an event covers the nodes of the events it absorbed.
"""

from __future__ import annotations

import numpy as np

from ._maps import Days, blocks

EARTH_RADIUS = 6_371_000.0      # m, as in the object fixtures and the object tracking areas


def great_circle(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Distance (m) between points in degrees (haversine)."""
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dp, dl = p2 - p1, np.deg2rad(np.asarray(lon2) - np.asarray(lon1))
    h = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def _depth_order(parent: np.ndarray) -> np.ndarray:
    """Groups ordered so that every group comes after the groups merged into it (deepest first)."""
    k = parent.size
    depth = np.full(k, -1, np.int64)
    up = parent.tolist()
    for g in range(k):                          # each group is walked once (memoised)
        path, e = [], g
        while e >= 0 and depth[e] < 0:
            path.append(e)
            e = up[e]
        d = depth[e] if e >= 0 else -1
        for node in reversed(path):
            d += 1
            depth[node] = d
    return np.argsort(-depth, kind="stable")


def _distinct(keys: np.ndarray) -> np.ndarray:
    """Sorted distinct values of `keys`, which is sorted in place. It sorts: the hashing of
    ``np.unique`` in recent NumPy versions is slower on these keys."""
    keys.sort(kind="stable")
    first = np.ones(keys.size, bool)
    np.not_equal(keys[1:], keys[:-1], out=first[1:])
    return keys if first.all() else keys[first]


class _Union:
    """Union of the cells of each group, which arrive in passes: a set of keys
    ``group * number of cells + cell``.

    A pass waits until those waiting are together half as large as the merged set, so a long
    record does not go over the whole set again in every pass. When they are merged, the groups
    that have ended are measured and their cells leave the set."""

    def __init__(self, weight: np.ndarray, last: np.ndarray) -> None:
        self.weight = weight                              # of the cells
        self.size = np.zeros(last.size, np.int64)         # of the groups (real sums, if any)
        self._last = last                                 # last day of each group
        self._merged, self._waiting, self._n_waiting = np.zeros(0, np.int64), [], 0

    def add(self, group: np.ndarray, cell: np.ndarray, end: int) -> None:
        """Add the cells of one more pass; the next ones start on the day `end`."""
        if group.size:
            self._waiting.append(_distinct(group * self.weight.size + cell))
            self._n_waiting += self._waiting[-1].size
            if 2 * self._n_waiting >= self._merged.size:
                self.close(end)

    def keys(self) -> np.ndarray:
        """The keys in the set, strictly increasing."""
        if self._waiting:
            parts = [self._merged, *self._waiting]
            self._merged, self._waiting, self._n_waiting = None, [], 0
            keys = np.concatenate(parts)
            del parts                               # only one copy while sorting
            self._merged = _distinct(keys)
        return self._merged

    def close(self, end: int) -> None:
        """Measure the groups whose last day is before `end` and drop their cells."""
        keys, n = self.keys(), self.weight.size
        ended = self._last[keys // n] < end
        if ended.any():
            done = keys[ended]
            self.size = self.size + np.bincount(done // n, weights=self.weight[done % n],
                                                minlength=self.size.size)
            self._merged = keys[~ended]


def footprint_metrics(labels, weights, table, group, k, *, parent=None, columns=None,
                      column_weight=None, depth=None) -> dict:
    """Footprint (union of cells, in the cell measure) of each group; in volumes also the
    horizontal footprint (union of columns) and the depth range of the occupied cells.

    `group` is the group of each node. The cells of a group are held until its last day.
    `parent` (0-based, -1 for none) is the group each group was merged into (monitoring): the
    footprint of a group is then the union of its own cells and of the footprints of the groups
    merged into it, propagated up the merge forest so that a node is never expanded once per
    absorbing group (each set has at most the spatial cells of the grid), and all of them are
    held until the end."""
    nx = labels.shape[2]
    merges = parent is not None and bool((np.asarray(parent) >= 0).any())
    last = np.full(k, labels.shape[0] if merges else 0)
    if not merges:
        np.maximum.at(last, group, table.day)
    unions = {"footprint": _Union(weights.ravel(), last)}
    if columns is not None:
        unions["footprint_horizontal"] = _Union(column_weight, last)
    dmin, dmax = np.full(k, np.inf), np.full(k, -np.inf)
    for a, b in blocks(labels.shape):
        part = labels[a:b]
        tt, yy, xx = np.nonzero(part)
        own = group[table.base[a + tt] + part[tt, yy, xx] - 1].astype(np.int64)
        cell = yy * nx + xx
        unions["footprint"].add(own, cell, b)
        if columns is not None:
            unions["footprint_horizontal"].add(own, columns[cell], b)
        if depth is not None and own.size:
            np.minimum.at(dmin, own, depth[cell])
            np.maximum.at(dmax, own, depth[cell])
    if merges:
        parent = np.asarray(parent)
        out, held, pending = {}, {}, {}
        for name, union in unions.items():
            keys, n = union.keys(), union.weight.size
            out[name], pending[name] = np.zeros(k), {}
            held[name] = np.split(keys % n, np.searchsorted(keys // n, np.arange(1, k)))
        for g in _depth_order(parent).tolist():
            p = int(parent[g])
            for name, union in unions.items():
                cells = np.unique(np.concatenate([held[name][g], *pending[name].pop(g, [])]))
                out[name][g] = float(union.weight[cells].sum())
                if p >= 0:
                    pending[name].setdefault(p, []).append(cells)
            if p >= 0:
                dmin[p] = min(dmin[p], dmin[g])
                dmax[p] = max(dmax[p], dmax[g])
    else:
        for union in unions.values():
            union.close(labels.shape[0])
        out = {name: union.size for name, union in unions.items()}
    if depth is not None:
        out["depth_min"] = np.where(np.isfinite(dmin), dmin, np.nan)
        out["depth_max"] = np.where(np.isfinite(dmax), dmax, np.nan)
    return out


def node_intensity(labels, weights, table, values: Days, weighted: bool) -> dict:
    """Intensity of every node: maximum, spatial mean (weighted by the cell measure or not) and
    cumulative (sum of value x cell measure, one day). Cells with a missing value are skipped.
    """
    n = table.n
    out = {"max": np.full(n, np.nan), "mean": np.full(n, np.nan), "cumulative": np.zeros(n),
           "weight": np.zeros(n), "count": np.zeros(n)}
    nx = labels.shape[2]
    flat_w = weights.ravel()
    total = np.zeros(n)
    for a, field in values.blocks():
        b = a + field.shape[0]
        part, nodes = labels[a:b], slice(table.base[a], table.base[b])
        tt, yy, xx = np.nonzero(part)
        v = field[tt, yy, xx].astype(float)
        del field                                   # free it before the next one is read
        ok = np.isfinite(v)
        gid = (table.base[a + tt] - nodes.start + part[tt, yy, xx] - 1)[ok]
        v, w, size = v[ok], flat_w[(yy * nx + xx)[ok]], nodes.stop - nodes.start
        np.fmax.at(out["max"][nodes], gid, v)
        out["cumulative"][nodes] = np.bincount(gid, weights=v * w, minlength=size)
        out["weight"][nodes] = np.bincount(gid, weights=w, minlength=size)
        out["count"][nodes] = np.bincount(gid, minlength=size)
        total[nodes] = np.bincount(gid, minlength=size, weights=v)
    if weighted:
        out["mean"] = np.where(out["weight"] > 0, out["cumulative"]
                               / np.where(out["weight"] > 0, out["weight"], 1), np.nan)
    else:
        out["mean"] = np.where(out["count"] > 0, total / np.where(out["count"] > 0,
                                                                  out["count"], 1), np.nan)
    return out


# --- daily tables propagated through the merge forest ------------------------------------------
#
# Every metric of a group comes from its daily table: one row per day with a patch, holding sums
# over the nodes of that day (size, the size-weighted centroid vector, counts and, with a field,
# intensity sums and the daily maximum). A group's table is built from its own nodes and, in
# monitoring, the tables of the groups merged into it are added day by day, deepest first. Each
# table has at most one row per day, so nothing grows with the length of a merge chain (the first
# version expanded every node once per absorbing event: 31 million pairs in a large domain like
# the North Pacific).

_MAX_COLUMNS = ("imax",)


def _reduce(g, d, cols: dict, T: int):
    """Rows with the same (group, day) summed (maxima for `_MAX_COLUMNS`), sorted by both."""
    key = g.astype(np.int64) * T + d
    rows, inv = np.unique(key, return_inverse=True)
    out = {}
    for name, v in cols.items():
        if name in _MAX_COLUMNS:
            m = np.full(rows.size, np.nan)
            np.fmax.at(m, inv, v)
            out[name] = m
        else:
            out[name] = np.bincount(inv, weights=v, minlength=rows.size)
    return rows // T, rows % T, out


def node_columns(table, support, coords, node_int=None, weighted=True, flags=None) -> dict:
    """Per-node columns of the daily tables."""
    size = table.area
    cols = {"size": size.astype(float), "n": np.ones(table.n)}
    if support == "line":
        cols["along"] = size * coords["along"]
    else:
        phi, lam = np.deg2rad(coords["lat"]), np.deg2rad(coords["lon"])
        cols["vx"] = size * np.cos(phi) * np.cos(lam)
        cols["vy"] = size * np.cos(phi) * np.sin(lam)
        cols["vz"] = size * np.sin(phi)
    if support == "volume":
        cols["depth"] = size * coords["depth"]
    for name, values in (flags or {}).items():
        cols[name] = np.asarray(values, float)
    if node_int is not None:
        w = node_int["weight"] if weighted else node_int["count"]
        cols["imax"] = node_int["max"]
        cols["icum"] = node_int["cumulative"]
        cols["inum"] = np.nan_to_num(node_int["mean"]) * w
        cols["iden"] = w
    return cols


def group_tables(group, day, cols: dict, k: int, T: int, parent=None):
    """Final daily tables of the groups: (group, day, columns), sorted by group then day."""
    g, d, c = _reduce(group, day, cols, T)
    if parent is None or not (np.asarray(parent) >= 0).any():
        return g, d, c
    parent = np.asarray(parent)
    bounds = np.searchsorted(g, np.arange(k + 1))
    pending: dict[int, list] = {}
    final: list = [None] * k
    names = list(c)
    for e in _depth_order(parent).tolist():
        lo, hi = bounds[e], bounds[e + 1]
        parts = [(d[lo:hi], {n: c[n][lo:hi] for n in names})] + pending.pop(e, [])
        if len(parts) == 1:
            dd, cc = parts[0]
        else:
            days = np.concatenate([p[0] for p in parts])
            merged = {n: np.concatenate([p[1][n] for p in parts]) for n in names}
            _, dd, cc = _reduce(np.zeros(days.size, np.int64), days, merged, T)
        final[e] = (dd, cc)
        if parent[e] >= 0:
            pending.setdefault(int(parent[e]), []).append((dd, cc))
    g_out = np.concatenate([np.full(f[0].size, e, np.int64) for e, f in enumerate(final)]
                           + [np.zeros(0, np.int64)])
    d_out = np.concatenate([f[0] for f in final] + [np.zeros(0, np.int64)])
    c_out = {n: np.concatenate([f[1][n] for f in final] + [np.zeros(0)]) for n in names}
    return g_out, d_out, c_out


def union_counts(group, item, k: int, parent=None) -> np.ndarray:
    """Number of distinct items of each group, the items of merged groups included."""
    pairs = np.unique(np.stack([np.asarray(group, np.int64), np.asarray(item, np.int64)], 1)
                      .reshape(-1, 2), axis=0)
    if parent is None or not (np.asarray(parent) >= 0).any():
        return np.bincount(pairs[:, 0], minlength=k)
    bounds = np.searchsorted(pairs[:, 0], np.arange(k + 1))
    pending: dict[int, list] = {}
    out = np.zeros(k, np.int64)
    for e in _depth_order(np.asarray(parent)).tolist():
        items = np.unique(np.concatenate([pairs[bounds[e]:bounds[e + 1], 1],
                                          *pending.pop(e, [])]))
        out[e] = items.size
        if parent[e] >= 0:
            pending.setdefault(int(parent[e]), []).append(items)
    return out


def table_metrics(g, d, c: dict, k: int, support: str) -> dict:
    """Level-1 metrics of each group from its final daily table."""
    out = {"start": np.zeros(k, np.int64), "end": np.zeros(k, np.int64),
           "active": np.bincount(g, minlength=k), "size_max": np.zeros(k),
           "peak_day": np.zeros(k, np.int64),
           "size_days": np.bincount(g, weights=c["size"], minlength=k)}
    for name in ("n", "split", "merge", "provisional"):
        if name in c:
            out[name] = np.bincount(g, weights=c[name], minlength=k)
    if g.size:
        first = np.ones(g.size, bool)
        first[1:] = g[1:] != g[:-1]
        last = np.ones(g.size, bool)
        last[:-1] = g[:-1] != g[1:]
        out["start"][g[first]] = d[first]
        out["end"][g[last]] = d[last]
        order = np.lexsort((d, -c["size"], g))
        win = order[np.concatenate(([True], g[order][1:] != g[order][:-1]))]
        out["size_max"][g[win]] = c["size"][win]
        out["peak_day"][g[win]] = d[win]
    else:
        first = last = np.zeros(0, bool)
    weight = np.where(c["size"] > 0, c["size"], 1.0)
    same = g[1:] == g[:-1]
    if support == "line":
        along = c["along"] / weight
        step = np.abs(np.diff(along))
        net = np.abs(along[last] - along[first])
    else:
        lat = np.rad2deg(np.arctan2(c["vz"], np.hypot(c["vx"], c["vy"])))
        lon = np.rad2deg(np.arctan2(c["vy"], c["vx"]))
        step = great_circle(lat[:-1], lon[:-1], lat[1:], lon[1:])
        net = great_circle(lat[first], lon[first], lat[last], lon[last])
    out["path_length"] = np.bincount(g[1:][same], weights=step[same], minlength=k)
    out["net_displacement"] = np.zeros(k)
    out["net_displacement"][g[first]] = net
    if support == "volume":
        depth = c["depth"] / weight
        dstep = np.abs(np.diff(depth))
        out["vertical_path_length"] = np.bincount(g[1:][same], weights=dstep[same], minlength=k)
        out["net_vertical_displacement"] = np.zeros(k)
        out["net_vertical_displacement"][g[first]] = depth[last] - depth[first]
    if "imax" in c:
        out["intensity_max"] = np.full(k, np.nan)
        np.fmax.at(out["intensity_max"], g, c["imax"])
        out["intensity_cumulative"] = np.bincount(g, weights=c["icum"], minlength=k)
        num = np.bincount(g, weights=c["inum"], minlength=k)
        den = np.bincount(g, weights=c["iden"], minlength=k)
        out["intensity_mean"] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
        out["intensity_cumulative"] = np.where(den > 0, out["intensity_cumulative"], np.nan)
        out["peak_intensity_day"] = np.full(k, -1, np.int64)
        ok = np.isfinite(c["imax"])
        if ok.any():
            gi, di, vi = g[ok], d[ok], c["imax"][ok]
            order = np.lexsort((di, -vi, gi))
            win = order[np.concatenate(([True], gi[order][1:] != gi[order][:-1]))]
            out["peak_intensity_day"][gi[win]] = di[win]
    return out
