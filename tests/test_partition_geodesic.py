# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""genealogy: the optional variants of `partition_merges` (``method="geodesic"`` and
``metric="km"``), off unless asked for.

The geodesic variant assigns each cell of a merged patch to the parent whose overlap with the
patch is nearest along paths inside the patch; no piece of a part is reached across a gap.
"""

import heapq

import numpy as np
import pytest
from _lineage_fixtures import lay
from _object_fixtures import make_mask, make_volume_mask, recipe, seg
from scipy import ndimage as ndi

import xhw
from xhw._partition import _geodesic, _nearest_km, _unit_vectors

pytestmark = pytest.mark.filterwarnings("ignore::xhw.XHWDataQualityWarning")

MERGE = lay(3, {0: [(1, 0, 2), (1, 4, 6)], 1: [(1, 0, 6)], 2: [(1, 0, 6)]}, nx=8)


def u_case() -> np.ndarray:
    """Day 0: P2 a bar on row 1 (cols 0-4) and P1 on row 6 (cols 4-6). Day 1: a U (col 0, row
    6, col 6) that both overlap. The straight-line nearest gives the top of the right arm
    (rows 1-3 of col 6) to P2 across the gap; inside the U it is nearer P1.
    """
    exc = np.zeros((2, 8, 8), bool)
    exc[0, 1, 0:5] = True
    exc[0, 6, 4:7] = True
    exc[1, 1:7, 0] = exc[1, 6, 0:7] = exc[1, 1:7, 6] = True
    return exc


def built(mask, track=True):
    steps = [seg()] + ([xhw.RecipeStep.track()] if track else [])
    obj = xhw.build_objects(mask, recipe=recipe(*steps), analysis_mode="retrospective")
    obj.check_invariants()
    return obj


def split(mask, **kw):
    obj = built(mask)
    parts = xhw.partition_merges(obj, mask, **kw)
    parts.check_invariants()
    parts.check_against(mask)
    return obj, parts


def day_labels(parts, t):
    return parts.dataset["label"].transpose("time", "y", "x").values[t]


def test_the_default_is_unchanged():
    mask = make_mask(MERGE, unit_measure=True)
    obj = built(mask)
    default = xhw.partition_merges(obj, mask)
    explicit = xhw.partition_merges(obj, mask, method="nearest", metric="index")
    np.testing.assert_array_equal(default.dataset["label"].values,
                                  explicit.dataset["label"].values)
    params = dict(default.provenance.steps[0].params)
    assert params["method"] == "nearest_parent_cell" and "metric" not in params


def test_geodesic_equals_nearest_on_a_convex_patch():
    mask = make_mask(MERGE, unit_measure=True)
    _, near = split(mask)
    _, geo = split(mask, method="geodesic")
    np.testing.assert_array_equal(near.dataset["label"].values, geo.dataset["label"].values)
    assert dict(geo.provenance.steps[0].params)["method"] == "geodesic_parent_overlap"


def test_the_u_case_has_an_orphan_piece_only_with_the_nearest_cell():
    mask = make_mask(u_case(), unit_measure=True)
    _, near = split(mask)
    _, geo = split(mask, method="geodesic")
    n, g = day_labels(near, 1), day_labels(geo, 1)
    # the straight line: the top of the right arm goes to the part of the top bar (P2)
    top_bar = n[1, 0]
    assert (n[1:4, 6] == top_bar).all()
    assert ndi.label(n == top_bar)[1] == 2                      # the part is in two pieces
    # inside the patch: the whole right arm goes with the bottom-right parent
    bottom = g[6, 6]
    assert (g[1:7, 6] == bottom).all() and g[1, 0] != bottom
    for lab in np.unique(g[g > 0]):
        assert ndi.label(g == lab)[1] == 1                      # every part is one piece
    assert (g > 0).sum() == (n > 0).sum()                       # the cells do not change


def test_geodesic_leaves_no_piece_without_its_parent():
    exc = u_case()
    mask = make_mask(exc, unit_measure=True)
    obj = built(mask, track=False)
    before = obj.dataset["label"].transpose("time", "y", "x").values[0]
    geo = xhw.partition_merges(obj, mask, method="geodesic")
    after = day_labels(geo, 1)
    for lab in np.unique(after[after > 0]):
        pieces, k = ndi.label(after == lab)
        for i in range(1, k + 1):
            assert (before[pieces == i] > 0).any()             # each piece holds an overlap


def test_the_km_metric_on_a_surface():
    mask = make_mask(MERGE, unit_measure=True)
    _, near = split(mask)
    _, km = split(mask, metric="km")
    _, geo_km = split(mask, method="geodesic", metric="km")
    # a row at one latitude: the km and the index orders agree
    np.testing.assert_array_equal(near.dataset["label"].values, km.dataset["label"].values)
    np.testing.assert_array_equal(near.dataset["label"].values, geo_km.dataset["label"].values)
    assert dict(km.provenance.steps[0].params)["metric"] == "km"


def test_the_km_metric_needs_a_surface():
    exc = np.zeros((2, 4, 1, 3), bool)
    exc[0, 0, 0, :] = exc[0, 3, 0, :] = True
    exc[1, :, 0, :] = True
    mask = make_volume_mask(exc, dz=(10.0,) * 4, depth=(5.0, 15.0, 25.0, 35.0))
    obj = built(mask)
    with pytest.raises(xhw.NotSupportedError, match="surface"):
        xhw.partition_merges(obj, mask, metric="km")
    geo = xhw.partition_merges(obj, mask, method="geodesic")     # geodesic works on a volume
    label = geo.dataset["label"].transpose("time", "z", "y", "x").values[1, :, 0, 0]
    assert label[0] == label[1] != label[2] == label[3]


def test_unknown_choices_are_refused():
    mask = make_mask(MERGE, unit_measure=True)
    obj = built(mask)
    with pytest.raises(xhw.ValidationError):
        xhw.partition_merges(obj, mask, method="watershed")
    with pytest.raises(xhw.ValidationError):
        xhw.partition_merges(obj, mask, metric="miles")


def test_the_periodic_edge_with_geodesic():
    exc = np.zeros((2, 3, 12), bool)
    exc[0, 1, [11, 0]] = True
    exc[0, 1, [5, 6]] = True
    exc[1, 1, [10, 11, 0, 1, 2, 3, 4, 5, 6]] = True
    _, parts = split(make_mask(exc, periodic=True, unit_measure=True), method="geodesic")
    label = day_labels(parts, 1)[1]
    assert label[10] == label[11] == label[0] != label[6]


def oracle(cells, parents, offsets, periodic, length):
    """Distance from every cell of `cells` to each parent along paths inside `cells`: a plain
    Dijkstra per parent, cell by cell, without SciPy or the package's neighbour code.
    """
    ny, nx = cells.shape
    out = {}
    for p in np.unique(parents[cells & (parents > 0)]):
        dist = {(int(y), int(x)): 0.0 for y, x in np.argwhere(cells & (parents == p))}
        heap = [(0.0, c) for c in dist]
        heapq.heapify(heap)
        while heap:
            d, (y, x) = heapq.heappop(heap)
            if d > dist[y, x]:
                continue
            for dy, dx in offsets:
                v, u = y + dy, x + dx
                u = u % nx if periodic else u
                if not (0 <= v < ny and 0 <= u < nx and cells[v, u]):
                    continue
                new = d + length((y, x), (v, u), (dy, dx))
                if new < dist.get((v, u), np.inf):
                    dist[v, u] = new
                    heapq.heappush(heap, (new, (v, u)))
        out[int(p)] = dist
    return out


@pytest.mark.parametrize("rank", [1, 2])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("metric", ["index", "km"])
def test_every_cell_goes_to_a_nearest_parent_of_an_independent_search(rank, periodic, metric):
    steps = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
             if 0 < abs(dy) + abs(dx) <= rank]
    rng = np.random.default_rng(20261222)
    checked = 0
    for _ in range(12):
        exc = rng.random((2, 9, 12)) < np.array([0.25, 0.68])[:, None, None]
        mask = make_mask(exc, periodic=periodic, unit_measure=True, lat0=55.0)
        obj = xhw.build_objects(mask, recipe=recipe(seg(rank)), analysis_mode="retrospective")
        parts = xhw.partition_merges(obj, mask, method="geodesic", metric=metric)
        lat, lon = (np.deg2rad(mask.dataset[k].values) for k in ("lat", "lon"))

        def length(a, b, step, lat=lat, lon=lon):
            if metric == "index":
                return float(np.hypot(*step))
            h = (np.sin((lat[a[0]] - lat[b[0]]) / 2) ** 2 + np.cos(lat[a[0]])
                 * np.cos(lat[b[0]]) * np.sin((lon[a[1]] - lon[b[1]]) / 2) ** 2)
            return 2 * 6371.0 * float(np.arcsin(np.sqrt(h)))

        before, whole = day_labels(obj, 0), day_labels(obj, 1)
        after = day_labels(parts, 1)
        for patch in np.unique(whole[whole > 0]):
            cells = whole == patch
            dist = oracle(cells, before, steps, periodic, length)
            if len(dist) < 2:
                continue
            # the parent of a part is the only parent whose overlap the part holds
            for lab in np.unique(after[cells]):
                part = after == lab
                own = np.unique(before[part & (before > 0)])
                assert own.size == 1
                for cell in map(tuple, np.argwhere(part).tolist()):
                    nearest = min(d.get(cell, np.inf) for d in dist.values())
                    assert dist[int(own[0])][cell] == pytest.approx(nearest, rel=1e-9, abs=1e-6)
                    checked += 1
    assert checked > 300


def test_km_and_index_differ_away_from_the_equator():
    # at 60 N a degree of longitude is half a degree of latitude: the corner cell is 3 columns
    # from one parent and 2 rows from the other
    exc = np.zeros((2, 3, 4), bool)
    exc[0, 0, 0] = exc[0, 2, 3] = True
    exc[1, 0, :] = exc[1, :, 3] = True
    mask = make_mask(exc, lat0=59.0, unit_measure=True)
    corner = {}
    for method in ("nearest", "geodesic"):
        for metric in ("index", "km"):
            label = day_labels(split(mask, method=method, metric=metric)[1], 1)
            assert label[0, 0] != label[2, 3]
            corner[method, metric] = "row" if label[0, 3] == label[0, 0] else "column"
    assert corner == {("nearest", "index"): "column", ("nearest", "km"): "row",
                      ("geodesic", "index"): "column", ("geodesic", "km"): "row"}


def test_a_loose_piece_of_an_earlier_partition_goes_to_the_nearest_parent():
    exc = u_case()
    exc[0, 2, 0] = exc[0, 4, 0] = True           # a taller top parent, and a third of one cell
    mask = make_mask(exc, unit_measure=True)
    obj = built(mask, track=False)
    # the first partition ignores the small parent and leaves the right arm loose
    strict = xhw.LinkPolicy(measure="iou", threshold=0.08)
    first = xhw.partition_merges(obj, mask, policy=strict)
    label = day_labels(first, 1)
    assert label[1, 0] == label[4, 0] == label[1, 6] != label[6, 6]
    # the second one splits that part: no path reaches the loose piece (rows 1-3, column 6)
    for metric in ("index", "km"):
        second = xhw.partition_merges(first, mask, method="geodesic", metric=metric)
        second.check_invariants()
        label = day_labels(second, 1)
        assert label[1, 0] != label[4, 0]
        assert (label[1:4, 6] == label[1, 0]).all()


def test_two_offsets_that_join_the_same_cells_count_once():
    # two periodic columns: (1, 1) and (1, -1) join the same two cells
    cells = np.array([[1, 0], [0, 1], [0, 1], [0, 1]], bool)
    parents = np.array([[1, 0], [0, 0], [0, 0], [0, 2]])
    offsets = [(dy, dx, None) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]
    out = _geodesic(parents, cells, cells.shape, offsets, True, None)
    assert out[1, 1] == 1                                       # 1.41 steps against 2


@pytest.mark.parametrize("method, metric", [("nearest", "km"), ("geodesic", "index"),
                                            ("geodesic", "km")])
def test_equal_distances_go_to_the_lowest_label(method, metric):
    exc = np.zeros((2, 5, 7), bool)
    exc[0, :, 0] = exc[0, :, 6] = True                          # column 3 is halfway
    exc[1] = True
    for mirrored in (False, True):
        mask = make_mask(exc[..., ::-1] if mirrored else exc, unit_measure=True, lat0=50.0)
        label = day_labels(split(mask, method=method, metric=metric)[1], 1)
        assert (label[:, :4] == 1).all() and (label[:, 4:] == 2).all()


def test_rounding_does_not_decide():
    lat, lon = np.meshgrid(np.arange(-9.875, 0, 0.25), np.arange(200.125, 220, 0.25),
                           indexing="ij")
    xyz = _unit_vectors(lat, lon)
    offsets = [(dy, dx, None) for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0))]
    rng = np.random.default_rng(7)
    for _ in range(20):
        parents = np.zeros(lat.shape, int)
        for label in range(1, 7):
            y, x = rng.integers(0, lat.shape[0] - 3), rng.integers(0, lat.shape[1] - 6)
            parents[y:y + 3, x:x + 6] = label
        cells = (rng.random(lat.shape) < 0.85) | (parents > 0)
        noisy = xyz * (1 + 2.2e-16 * rng.integers(-1, 2, xyz.shape))
        np.testing.assert_array_equal(_nearest_km(parents, cells, xyz),
                                      _nearest_km(parents, cells, noisy))
        np.testing.assert_array_equal(
            _geodesic(parents, cells, lat.shape, offsets, False, xyz),
            _geodesic(parents, cells, lat.shape, offsets, False, noisy))


def test_nearly_opposite_parents_are_not_a_tie():
    lat, lon = np.zeros((1, 3)), np.array([[180.0, 0.0, 179.999]])
    out = _nearest_km(np.array([[1, 0, 2]]), np.ones((1, 3), bool), _unit_vectors(lat, lon))
    assert out.tolist() == [[1, 2, 2]]


def curvilinear_row(lon):
    exc = np.zeros((2, 1, 3), bool)
    exc[0, 0, [0, 2]] = exc[1] = True
    return make_mask(exc, unit_measure=True, coords2d=(np.zeros((1, 3)), np.array([lon])))


@pytest.mark.parametrize("method", ["nearest", "geodesic"])
def test_a_cell_that_a_parent_overlaps_is_its_own_even_with_equal_centres(method):
    mask = curvilinear_row([0.0, 1.0, 0.0])
    label = day_labels(split(mask, method=method, metric="km")[1], 1)[0]
    assert label.tolist() == [1, 1, 2]


@pytest.mark.parametrize("method", ["nearest", "geodesic"])
def test_km_refuses_a_patch_with_missing_coordinates(method):
    mask = curvilinear_row([0.0, np.nan, 2.0])
    with pytest.raises(xhw.ValidationError, match="latitude and longitude"):
        xhw.partition_merges(built(mask), mask, method=method, metric="km")
