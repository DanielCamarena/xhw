# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Overlap tracking of daily patches: links, object gaps and track identities.

Objects are the daily patches of `label_field`, numbered globally in raster order (day,
label). Two objects of consecutive days are linked when their overlap area is positive and
their ``link_measure`` (default: shared area over the area of the *smaller* object) is at
least ``min_overlap`` (``>=``). With ``max_gap_days = g`` an object that has no continuation
may reappear up to ``g`` empty days later and still be the same object, if the reappearing
object overlaps the last footprint it had; each reappearing object is bridged to one
candidate, the one with the largest ``dominance_measure`` (ties: ``tie_rule``).

With ``max_shift_km = R`` (surfaces, without object gaps) an object with no link to the next
day and an object with no link to the previous day are linked when their nearest cell centres
are at most R kilometres apart (great circle), one to one, the nearest pair first (equal
distance: the lowest numbers). Two objects that share a cell never use this rule: only
``min_overlap`` decides them. It states that they are near, not that one is the other displaced.

``retrospective``: the connected components of the link graph are the tracks (a merge gives A
and B the same identity from their first day: later data rewrite the past). ``monitoring``:
identities are assigned forward in time and never rewritten. With ``branch_rule="inherit"``
(the object tracking default) on a merge the object keeps the identity of the dominant parent
(ties: lowest identity) and the other track ends, on a split the dominant child inherits and
the others are born as new tracks; with ``"terminate_and_create"`` no child inherits on a
split and a merge opens a new identity. Splits and merges are recorded, not resolved: the
lineage graph records their genealogy.
"""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ._errors import NotSupportedError
from ._morph import EARTH_RADIUS_KM
from ._schema import require

_TIE = 1e-9         # relative difference below which two distances are the same
_SAME_KM = 1e-9     # a micrometre: rounding of one place written as -180 and 180 degrees


@dataclass(frozen=True)
class Table:
    """Objects (daily patches) in raster order (day, label)."""

    day: np.ndarray        # (n,) time index
    label: np.ndarray      # (n,) label within the day
    area: np.ndarray       # (n,) summed cell measure
    cells: np.ndarray      # (n,) number of cells
    first_cell: np.ndarray  # (n,) flat index (y * nx + x) of the first cell of the day
    base: np.ndarray       # (T + 1,) global id of the first object of each day

    @property
    def n(self) -> int:
        return int(self.day.size)


@dataclass(frozen=True)
class Links:
    src: np.ndarray     # earlier object
    dst: np.ndarray     # later object
    ratio: np.ndarray   # value of the link measure (default: shared / area of the smaller)
    gap: np.ndarray     # empty days between the two (0 = consecutive days)
    shared: np.ndarray  # shared cell measure (0 only on a link by distance)
    shift: np.ndarray   # km between the nearest cells of a link by distance (0 on the others)


def measure(name: str, shared, area_src, area_dst):
    """Overlap measure of pairs: ``overlap_smaller``, ``iou``, ``source_fraction``,
    ``target_fraction`` or ``shared``.
    """
    shared = np.asarray(shared, dtype=float)
    if name == "shared":
        return shared
    if name == "overlap_smaller":
        return shared / np.minimum(area_src, area_dst)
    if name == "iou":
        return shared / (area_src + area_dst - shared)
    if name == "source_fraction":
        return shared / area_src
    if name == "target_fraction":
        return shared / area_dst
    raise ValueError(f"unknown overlap measure {name!r}")


def dominance(links: Links, table: Table, name: str) -> np.ndarray:
    """Dominance score of every link (larger = more dominant)."""
    return measure(name, links.shared, table.area[links.src], table.area[links.dst])


def overlap_pairs(la: np.ndarray, lb: np.ndarray, weights: np.ndarray):
    """Labels of `la` and `lb` that share cells and the shared weight of each pair."""
    both = (la > 0) & (lb > 0)
    if not both.any():
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, np.zeros(0)
    nb = int(lb.max()) + 1
    key = la[both].astype(np.int64) * nb + lb[both]
    unique, inverse = np.unique(key, return_inverse=True)
    return unique // nb, unique % nb, np.bincount(inverse, weights=weights[both])


def _pairs(labels, weights, table: Table, s: int, d: int, min_overlap: float,
           link_measure: str = "overlap_smaller"):
    a, b, shared = overlap_pairs(labels[s], labels[d], weights)
    if not a.size:
        return a, b, shared, shared
    ga, gb = table.base[s] + a - 1, table.base[d] + b - 1
    value = measure(link_measure, shared, table.area[ga], table.area[gb])
    keep = (shared > 0) & (value >= min_overlap)
    return ga[keep], gb[keep], value[keep], shared[keep]


def qualify_days(join_rule: str, min_duration_days: int) -> int:
    """`qualify_days` of `build_links` for a join rule (1: nothing to qualify)."""
    return int(min_duration_days) if join_rule == "qualify_then_join" else 1


def check_join_rule(join_rule: str, max_gap_days: int, mode: str,
                    max_shift_km: float = 0.0) -> None:
    """``qualify_then_join`` across gaps or by distance needs to know how long each run lasts,
    which on the day an object (re)appears is still unknown; monitoring never rewrites an
    identity."""
    require(join_rule != "qualify_then_join" or max_shift_km == 0 or mode == "retrospective",
            "join_rule='qualify_then_join' with max_shift_km > 0 is not available in monitoring: "
            "when an object appears it is not known yet whether its run will last the minimum "
            "duration, and monitoring does not rewrite identities; use max_shift_km=0, "
            "join_rule='join_then_qualify' or analysis_mode='retrospective'", NotSupportedError)
    require(join_rule != "qualify_then_join" or max_gap_days == 0 or mode == "retrospective",
            "join_rule='qualify_then_join' with max_gap_days > 0 is not available in monitoring: "
            "when an object reappears it is not known yet whether the new run will last the "
            "minimum duration, and monitoring does not rewrite identities; use max_gap_days=0, "
            "join_rule='join_then_qualify' or analysis_mode='retrospective'", NotSupportedError)


def check_shift(max_shift_km: float, support: str) -> None:
    """The link by distance is defined on surfaces."""
    require(max_shift_km == 0 or support == "surface",
            "max_shift_km needs a surface (a line has no horizontal coordinates and a volume "
            "would mix depth with horizontal distance)", NotSupportedError)


def shift_points(labels: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Cell centres of the flat view on the unit sphere, for the links by distance."""
    p, q = np.deg2rad(lat).ravel(), np.deg2rad(lon).ravel()
    across = np.where(np.abs(np.ravel(lat)) == 90, 0.0, np.cos(p))   # a pole is one point
    xyz = np.stack([across * np.cos(q), across * np.sin(q), np.sin(p)], axis=-1)
    used = labels.max(axis=0).ravel() > 0
    require(bool(np.isfinite(xyz[used]).all()),
            "max_shift_km needs the latitude and longitude of every cell of a patch; some are "
            "missing or not finite")
    return xyz


def _shift_pairs(la: np.ndarray, lb: np.ndarray, a_labels: np.ndarray, b_labels: np.ndarray,
                 xyz: np.ndarray, max_shift_km: float):
    """One-to-one pairs ``(label of la, label of lb, km)`` among the candidate labels of two
    consecutive days: nearest cells at most `max_shift_km` apart, the nearest pair first."""
    la, lb = la.ravel(), lb.ravel()
    is_a = np.zeros(int(la.max()) + 1, bool)
    is_b = np.zeros(int(lb.max()) + 1, bool)
    is_a[a_labels], is_b[b_labels] = True, True
    both = is_a[la] & is_b[lb]                      # pairs that share a cell: not candidates
    names = is_b.size                               # a pair as one number: a * names + b
    touching = np.unique(la[both].astype(np.int64) * names + lb[both])
    cells_a, cells_b = np.flatnonzero(is_a[la]), np.flatnonzero(is_b[lb])
    cells_a = cells_a[np.argsort(la[cells_a], kind="stable")]
    groups = np.split(cells_a, np.flatnonzero(np.diff(la[cells_a])) + 1)
    owner_b, points_b = lb[cells_b], xyz[cells_b]
    tree_b = cKDTree(points_b)
    # the chord only selects candidates (with a margin); the arc decides
    limit = max_shift_km * (1 + _TIE)
    reach = 2 * np.sin(min(limit / EARTH_RADIUS_KM, np.pi) / 2) + 1e-9
    found = [(np.zeros(0), np.zeros(0, np.int64))]
    for cells in groups:
        a, points = int(la[cells[0]]), xyz[cells]
        centre = points.mean(axis=0)
        radius = np.linalg.norm(points - centre, axis=1).max()
        around = np.array(tree_b.query_ball_point(centre, radius + reach), dtype=np.int64)
        if not around.size:
            continue
        chord, k = cKDTree(points).query(points_b[around], distance_upper_bound=reach)
        hit = np.isfinite(chord)
        around, k = around[hit], k[hit]
        p, q = points[k], points_b[around]
        km = EARTH_RADIUS_KM * np.arctan2(np.linalg.norm(np.cross(p, q), axis=1),
                                          (p * q).sum(axis=1))
        order = np.lexsort((km, owner_b[around]))
        b, first = np.unique(owner_b[around][order], return_index=True)
        d, pair = km[order][first], a * names + b.astype(np.int64)
        keep = (d <= limit) & ~np.isin(pair, touching)
        found.append((d[keep], pair[keep]))
    dist, pairs = (np.concatenate(x) for x in zip(*found))
    order = np.lexsort((pairs, dist))
    dist, pairs = dist[order], pairs[order]
    free_a, free_b, out = np.ones(is_a.size, bool), np.ones(names, bool), []

    def free(start, stop):
        """The pairs of dist[start:stop] with both patches still free."""
        part = pairs[start:stop]
        return start + np.flatnonzero(free_a[part // names] & free_b[part % names])

    tied, j, block = [], 0, 1 << 16      # pairs within the tolerance, lowest numbers first
    for start in range(0, dist.size, block):
        for i in free(start, start + block).tolist():
            # the nearest free pair, or the lowest numbers among those at the same distance:
            # when that pair is not the i-th one, the i-th may still be free, so look again
            while free_a[pairs[i] // names] and free_b[pairs[i] % names]:
                last = np.searchsorted(dist, dist[i] * (1 + _TIE) + _SAME_KM, side="right")
                for m in free(max(i, j), last).tolist():
                    heappush(tied, (int(pairs[m]), float(dist[m])))
                j = max(j, last)
                pair, d = heappop(tied)
                a, b = divmod(pair, names)
                if free_a[a] and free_b[b]:
                    free_a[a] = free_b[b] = False
                    out.append((a, b, d))
    return out


def run_days(day: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Per object (its time index `day`), the days spanned by its connected component under the
    links `src`, `dst`."""
    n = day.size
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    graph = coo_matrix((np.ones(src.size), (src, dst)), shape=(n, n))
    k, component = connected_components(graph, directed=False)
    first = np.full(k, np.iinfo(np.int64).max)
    last = np.full(k, -1, dtype=np.int64)
    np.minimum.at(first, component, day)
    np.maximum.at(last, component, day)
    return (last - first + 1)[component]


def build_links(labels: np.ndarray, weights: np.ndarray, table: Table, *, min_overlap: float,
                max_gap_days: int, link_measure: str = "overlap_smaller",
                dominance_measure: str = "overlap_smaller", tie_rule: str = "lowest_id",
                qualify_days: int = 1, max_shift_km: float = 0.0,
                xyz: np.ndarray | None = None) -> Links:
    """Consecutive-day links plus, if `max_gap_days` > 0, the links across empty days. With
    `qualify_days` > 1 (``join_rule="qualify_then_join"``) a gap is bridged only between two
    objects whose own gap-free runs last at least that many days, and the same holds for the
    links by distance (`max_shift_km` > 0, which needs the cell centres `xyz` of
    `shift_points`). Gaps and links by distance are not combined."""
    days = labels.shape[0]
    counts = np.diff(table.base)
    src, dst, ratio, gap, shared = [], [], [], [], []
    for t in range(days - 1):
        if counts[t] and counts[t + 1]:
            ga, gb, r, sh = _pairs(labels, weights, table, t, t + 1, min_overlap, link_measure)
            src.append(ga), dst.append(gb), ratio.append(r), shared.append(sh)
            gap.append(np.zeros(ga.size, int))
    s_all = np.concatenate(src) if src else np.zeros(0, dtype=np.int64)
    d_all = np.concatenate(dst) if dst else np.zeros(0, dtype=np.int64)
    n_overlap = s_all.size
    shift: list[float] = []
    if max_shift_km > 0:
        ends, starts = np.ones(table.n, bool), np.ones(table.n, bool)
        ends[s_all], starts[d_all] = False, False
        if qualify_days > 1:
            whole = run_days(table.day, s_all, d_all) >= qualify_days
            ends, starts = ends & whole, starts & whole
        moved = []
        for t in range(days - 1):
            a, b = table.base[t], table.base[t + 1]
            la = np.flatnonzero(ends[a:b]) + 1
            lb = np.flatnonzero(starts[b:table.base[t + 2]]) + 1
            if la.size and lb.size:
                moved += [(a + i - 1, b + j - 1, km) for i, j, km in _shift_pairs(
                    labels[t], labels[t + 1], la, lb, xyz, max_shift_km)]
        if moved:
            shift = [m[2] for m in moved]
            none = np.zeros(len(moved))
            src.append(np.array([m[0] for m in moved], np.int64))
            dst.append(np.array([m[1] for m in moved], np.int64))
            ratio.append(none), gap.append(none.astype(int)), shared.append(none)
    if max_gap_days > 0:
        forward_linked = np.zeros(table.n, bool)
        backward_linked = np.zeros(table.n, bool)
        forward_linked[s_all], backward_linked[d_all] = True, True
        used = np.zeros(table.n, bool)
        whole = (run_days(table.day, s_all, d_all) >= qualify_days if qualify_days > 1
                 else np.ones(table.n, bool))
        for d in range(2, days):
            if not counts[d] or backward_linked[table.base[d]:table.base[d + 1]].all():
                continue
            found = []
            for k in range(2, min(max_gap_days + 1, d) + 1):
                s = d - k
                if not counts[s]:
                    continue
                ga, gb, r, sh = _pairs(labels, weights, table, s, d, min_overlap, link_measure)
                ok = (~forward_linked[ga] & ~used[ga] & ~backward_linked[gb]
                      & whole[ga] & whole[gb])
                found.append((r[ok], ga[ok], gb[ok], np.full(int(ok.sum()), k - 1), sh[ok]))
            if not found:
                continue
            r, ga, gb, gp, sh = (np.concatenate(x) for x in zip(*found))
            score = measure(dominance_measure, sh, table.area[ga], table.area[gb])
            keys = (ga, gb, -score)                       # best first; ties: lowest ids
            if tie_rule == "largest_area":
                keys = (ga, gb, -(table.area[ga] + table.area[gb]), -score)
            for i in np.lexsort(keys):
                if not used[ga[i]] and not backward_linked[gb[i]]:
                    used[ga[i]], backward_linked[gb[i]] = True, True
                    src.append(ga[i:i + 1]), dst.append(gb[i:i + 1])
                    ratio.append(r[i:i + 1]), gap.append(gp[i:i + 1])
                    shared.append(sh[i:i + 1])
    if not src:
        z = np.zeros(0, dtype=np.int64)
        return Links(z, z, np.zeros(0), z, np.zeros(0), np.zeros(0))
    columns = [np.concatenate(x) for x in (src, dst, ratio, gap, shared)]
    distance = np.zeros(columns[0].size)
    distance[n_overlap:n_overlap + len(shift)] = shift
    return Links(*columns, distance)


def retrospective_tracks(table: Table, links: Links, cells_per_day: int) -> np.ndarray:
    """Track number (1-based) of every object: connected components of the link graph, numbered
    by first day and then by the position of the first cell (deterministic).
    """
    n = table.n
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    graph = coo_matrix((np.ones(links.src.size), (links.src, links.dst)), shape=(n, n))
    components = connected_components(graph, directed=False)[1]
    key = table.day.astype(np.int64) * cells_per_day + table.first_cell
    best = np.full(components.max() + 1, np.iinfo(np.int64).max)
    np.minimum.at(best, components, key)
    number = np.empty(best.size, dtype=np.int32)
    number[np.argsort(best, kind="stable")] = np.arange(1, best.size + 1, dtype=np.int32)
    return number[components]


def monitoring_tracks(table: Table, links: Links, *, dominance_measure: str = "overlap_smaller",
                      tie_rule: str = "lowest_id", branch_rule: str = "inherit"):
    """Forward identities that are never rewritten. Returns (track per object, parent track by
    split per track, track it merged into per track), 1-based, 0 = none.
    """
    n = table.n
    area = table.area
    track = np.zeros(n, dtype=np.int32)
    parents: list[int] = [0]
    merged: list[int] = [0]
    score_all = dominance(links, table, dominance_measure)
    order = np.lexsort((links.src, links.dst))
    dst_sorted, src_sorted, score_sorted = links.dst[order], links.src[order], score_all[order]
    start = np.searchsorted(dst_sorted, np.arange(n + 1))
    children: dict[int, list[tuple[float, int]]] = {}
    for s, d, r in zip(links.src.tolist(), links.dst.tolist(), score_all.tolist()):
        children.setdefault(s, []).append((r, d))
    by_area = tie_rule == "largest_area"

    def child_key(kd):                      # dominant child of a parent
        return (-kd[0], -area[kd[1]], kd[1]) if by_area else (-kd[0], kd[1])

    def parent_key(ro):                     # dominant parent of a child: (score, object)
        return ((-ro[0], -area[ro[1]], track[ro[1]], ro[1]) if by_area
                else (-ro[0], track[ro[1]], ro[1]))

    heir = {s: min(kids, key=child_key)[1] for s, kids in children.items()}

    def new_track(parent: int) -> int:
        parents.append(parent)
        merged.append(0)
        return len(parents) - 1

    for obj in range(n):
        lo, hi = start[obj], start[obj + 1]
        preds = list(zip(score_sorted[lo:hi].tolist(), src_sorted[lo:hi].tolist()))
        if branch_rule == "terminate_and_create":
            if len(preds) == 1 and len(children[preds[0][1]]) == 1:
                track[obj] = track[preds[0][1]]            # 1 -> 1 keeps the identity
            elif len(preds) == 1:                          # a child of a split: new identity
                track[obj] = new_track(int(track[preds[0][1]]))
            else:                                          # birth, merge or 2 -> 2
                track[obj] = new_track(0)
                for _, o in preds:
                    if merged[track[o]] == 0:
                        merged[track[o]] = int(track[obj])
            continue
        chosen = [(r, o) for r, o in preds if heir[o] == obj]
        if chosen:
            best = min(chosen, key=parent_key)
            track[obj] = track[best[1]]
            for _, o in chosen:
                if track[o] != track[obj] and merged[track[o]] == 0:
                    merged[track[o]] = int(track[obj])
        else:
            track[obj] = new_track(int(track[min(preds, key=parent_key)[1]]) if preds else 0)
    return track, np.array(parents, dtype=np.int32), np.array(merged, dtype=np.int32)


def multi_overlap(table: Table, links: Links) -> np.ndarray:
    """Objects linked to more than one object of an adjacent day (a split or a merge)."""
    n = table.n
    return (np.bincount(links.src, minlength=n) > 1) | (np.bincount(links.dst, minlength=n) > 1)


def track_summary(table: Table, track: np.ndarray, flagged: np.ndarray, days: int,
                  min_duration_days: int) -> dict[str, np.ndarray]:
    """Per-track figures for the tracks 1..max(track), indexed by track number - 1."""
    k = int(track.max()) if track.size else 0
    out: dict[str, np.ndarray] = {}
    if not k:
        return {name: np.zeros(0) for name in (
            "start", "end", "duration", "active", "bridged", "area_max", "area_mean",
            "area_days", "n_multi_overlap_days", "n_objects")}
    sel = track > 0
    t, day, area = track[sel] - 1, table.day[sel], table.area[sel]
    start = np.full(k, days, dtype=np.int64)
    end = np.full(k, -1, dtype=np.int64)
    np.minimum.at(start, t, day)
    np.maximum.at(end, t, day)
    per_day = np.unique(t.astype(np.int64) * days + day, return_inverse=True)
    day_area = np.bincount(per_day[1], weights=area)
    day_track = per_day[0] // days
    active = np.bincount(day_track, minlength=k)
    area_max = np.zeros(k)
    np.maximum.at(area_max, day_track, day_area)
    area_days = np.bincount(day_track, weights=day_area, minlength=k)
    flagged_days = np.unique(t[flagged[sel]].astype(np.int64) * days + day[flagged[sel]])
    out["start"], out["end"] = start, end
    out["duration"] = end - start + 1
    out["active"] = active
    out["bridged"] = out["duration"] - active
    out["area_max"] = area_max
    out["area_mean"] = area_days / active
    out["area_days"] = area_days
    out["n_multi_overlap_days"] = np.bincount(flagged_days // days, minlength=k)
    out["n_objects"] = np.bincount(t, minlength=k)
    return out
