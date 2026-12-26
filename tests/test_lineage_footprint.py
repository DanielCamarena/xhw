"""Footprints of groups that last many passes over the label field, against sets of cells kept day
by day in plain Python."""

from __future__ import annotations

import numpy as np
import pytest

from xhw import _lineage_metrics as lm
from xhw import _maps
from xhw._objects import make_table

DAYS, NZ, NY, NX = 400, 3, 4, 5
FOREVER = 10**9


@pytest.fixture(autouse=True, params=[64, 1, 7])
def _days_per_pass(request, monkeypatch):
    monkeypatch.setattr(_maps, "_BLOCK_CELLS", 1)
    monkeypatch.setattr(_maps, "_BLOCK_DAYS", request.param)


def _case(seed: int):
    """Labels of the flat view (day, z*y, x), one label per level; groups of nodes and a merge
    forest in which group g joins a later one or none."""
    rng = np.random.default_rng(seed)
    level = np.repeat(np.arange(NZ), NY)[None, :, None]
    labels = np.where(rng.random((DAYS, NZ * NY, NX)) < 0.12, level + 1, 0)
    for t in range(DAYS):                                 # labels 1..n without gaps
        used = np.unique(labels[t][labels[t] > 0])
        for new, old in enumerate(used, 1):
            labels[t][labels[t] == old] = new
    labels[64:192] = 0                                    # whole passes with no patch at all
    weights = rng.integers(1, 9, (NZ * NY, NX)).astype(float)
    table = make_table(labels, weights, None, None)[0]
    k = 6
    # groups 0-1 live in the first passes, 2-3 everywhere, 4 only at the end, 5 has no node
    group = np.where(table.day < 90, rng.integers(0, 4, table.n), rng.integers(2, 4, table.n))
    group = np.where(table.day > 390, 4, group)
    return labels, weights, table, group, k, np.array([2, 2, 5, 5, -1, -1])


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("merged", [False, True])
def test_footprint_is_the_union_of_the_cells_of_every_day(seed, merged):
    labels, weights, table, group, k, parent = _case(seed)
    cells: list[set] = [set() for _ in range(k)]
    for node in range(table.n):
        here = np.flatnonzero(labels[table.day[node]].ravel() == table.label[node])
        cells[group[node]].update(here.tolist())
    if merged:
        for g in range(k):                                # parents have larger numbers
            if parent[g] >= 0:
                cells[parent[g]] |= cells[g]
    columns = np.tile(np.arange(NY * NX), NZ)
    column_weight = np.arange(1.0, NY * NX + 1)
    depth = np.repeat([5.0, 20.0, 60.0], NY * NX)
    out = lm.footprint_metrics(labels, weights, table, group, k,
                               parent=parent if merged else None, columns=columns,
                               column_weight=column_weight, depth=depth)
    flat = weights.ravel()
    assert out["footprint"].tolist() == [sum(flat[c] for c in s) for s in cells]
    assert out["footprint_horizontal"].tolist() == [
        sum(column_weight[c] for c in {columns[c] for c in s}) for s in cells]
    np.testing.assert_array_equal(out["depth_min"], [min((depth[c] for c in s), default=np.nan)
                                                     for s in cells])
    np.testing.assert_array_equal(out["depth_max"], [max((depth[c] for c in s), default=np.nan)
                                                     for s in cells])
    assert len(cells[5]) == 0 or merged


def test_cells_are_added_in_the_order_of_their_number():
    """With these weights the last bits of the sum change with the order, and the days find the
    cells in another one."""
    def added(cells):
        total = 0.0
        for c in cells:
            total += weights[0, c].item()
        return total.hex()

    found = [5, 3, 4, 0, 1, 2]
    labels = np.zeros((200, 1, 6), int)
    labels[[0, 1, 70, 71, 198, 199], 0, found] = 1
    weights = np.array([[2.3, 0.1, 4.9, 0.2, 4.9, 0.3]])
    table = make_table(labels, weights, None, None)[0]
    out = lm.footprint_metrics(labels, weights, table, np.zeros(6, int), 1)
    assert out["footprint"][0].item().hex() == added(range(6)) != added(found)


def test_union_is_sorted_and_distinct():
    """Passes larger and smaller than what is kept, repeated cells and empty passes; read after
    every pass or only at the end. The keys are beyond the integers a float can tell apart."""
    rng = np.random.default_rng(0)
    group, last = 2**53 // 3000 + 1, np.broadcast_to(FOREVER, 2**42)
    often, once = (lm._Union(np.ones(3000), last[:0]) for _ in range(2))
    for union in (often, once):
        union._last = last                                # a group number that needs 53 bits
    expected: set = set()
    for size in (0, 500, 3, 0, 40, 40, 1, 700, 0, 5, 2000, 10, 0):
        cell = rng.integers(0, 3000, size)
        expected |= set((group * 3000 + cell).tolist())
        for union in (often, once):
            union.add(np.full(size, group), cell, 0)
        assert often.keys().tolist() == sorted(expected)
    assert once.keys().tolist() == sorted(expected)
    assert once.keys().dtype == np.int64


def test_a_group_is_measured_once_and_leaves_when_it_ends():
    union = lm._Union(np.array([1.0, 2.0, 4.0]), last=np.array([5, 9]))
    union.add(np.array([0, 1, 0]), np.array([0, 0, 2]), 5)      # the group 0 may still grow
    assert union.size.tolist() == [0, 0] and union.keys().size == 3
    union.add(np.array([0, 1, 0]), np.array([0, 2, 2]), 6)      # days before 6: it has ended
    assert union.size.tolist() == [5, 0] and union.keys().tolist() == [3, 5]
    union.close(10)
    assert union.size.tolist() == [5, 5] and union.keys().size == 0


def test_cost_follows_the_keys_and_not_the_passes(monkeypatch):
    """400 passes of 100 new keys: going over the whole set in each one would sort 8 million."""
    sizes, distinct = [], lm._distinct
    monkeypatch.setattr(lm, "_distinct", lambda keys: sizes.append(keys.size) or distinct(keys))
    union = lm._Union(np.ones(40_000), np.array([FOREVER]))
    for p in range(400):
        union.add(np.zeros(100, np.int64), np.arange(100) + 100 * p, p)
    assert union.keys().size == 40_000
    assert sum(sizes) < 6 * 40_000


def test_empty_field():
    labels = np.zeros((130, 2, 2), int)
    table = make_table(labels, np.ones((2, 2)), None, None)[0]
    none = np.zeros(0, np.int64)
    assert lm.footprint_metrics(labels, np.ones((2, 2)), table, none, 0)[
        "footprint"].size == 0
