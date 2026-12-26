# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Monitoring: an event also holds the patches of the events it absorbed, directly or through
others. The order that keeps them together is compared with a walk up ``merged_into``, one step
at a time, and the open days next to the ends of every event with their definition."""

from __future__ import annotations

import numpy as np
import pytest
from _lineage_fixtures import objects, with_missing
from _object_fixtures import make_mask
from scipy import ndimage as ndi

import xhw
from xhw import _lineage

pytestmark = pytest.mark.filterwarnings("ignore::xhw.XHWDataQualityWarning")

DAYS = 40


def path(into, event: int) -> list[int]:
    """`event`, the one that absorbed it, the one that absorbed that one..."""
    steps = []
    while event:
        steps.append(event)
        event = int(into[event])
    return steps


@pytest.mark.parametrize("seed", range(4))
def test_an_event_reaches_itself_and_those_that_absorbed_it(seed):
    rng, k = np.random.default_rng(seed), 40
    number = rng.permutation(k) + 1               # absorbed by smaller and by larger numbers
    into = np.zeros(k + 1, np.int64)
    for i in range(1, k):
        if rng.random() < 0.9:
            into[number[i]] = number[rng.integers(max(i - 3, 0), i)]
    assert max(len(path(into, e)) for e in range(1, k + 1)) > 5
    start, goal = (a.ravel() for a in np.meshgrid(np.arange(1, k + 1), np.arange(-1, k + 3)))
    # 0 (none) and the numbers outside the table are not events
    expected = [g in path(into, e) for e, g in zip(start.tolist(), goal.tolist())]
    assert _lineage._reaches(start, goal, into).tolist() == expected


def test_a_long_chain_of_merges():
    into = np.concatenate(([0], np.arange(2, 5001), [0]))         # 1 into 2, 2 into 3...
    reached = _lineage._reaches(np.arange(1, 5001), np.full(5000, 2500), into)
    assert reached[:2500].all() and not reached[2500:].any()


def monitored(seed: int, gap: int, merge_rule: str):
    """Objects and graph of a random field where patches merge and some cells have no data."""
    rng = np.random.default_rng(seed)
    field = ndi.gaussian_filter(rng.normal(size=(DAYS, 8, 14)), 1.0)
    exc = field > np.quantile(field, 0.7)
    lost = np.argwhere(rng.random(exc.shape) < 0.06).tolist()
    obj = objects(exc, mask=with_missing(make_mask(exc, unit_measure=True), lost),
                  mode="monitoring", gap=gap)
    return obj, xhw.build_lineage(obj, merge_rule=merge_rule)


@pytest.mark.parametrize("merge_rule", ["new_event", "survivor"])
@pytest.mark.parametrize("gap", [0, 2])
def test_open_days_look_at_the_cells_of_the_absorbed_events(gap, merge_rule):
    through_others = 0
    for seed in range(5):
        obj, graph = monitored(seed, gap, merge_rule)
        graph.check_invariants()
        ds, maps = graph.dataset, obj.dataset
        label = maps["label"].values.reshape(DAYS, -1)
        valid = maps["valid"].values.reshape(DAYS, -1)
        day = np.searchsorted(maps["time"].values, ds["object_time"].values)
        number, event = ds["object_label"].values, ds["object_spacetime_event"].values
        into = np.concatenate(([0], ds["event_merged_into"].values))
        for e in range(1, into.size):
            mine = np.array([e in path(into, int(own)) for own in event])
            assert graph.members(spacetime_event=e).tolist() == np.flatnonzero(mine).tolist()
            for side, end, step in (("right", day[mine].max(), 1), ("left", day[mine].min(), -1)):
                cells = np.isin(label[end], number[mine & (day == end)])
                open_days, closed, d = 0, 0, end + step
                while closed <= gap and 0 <= d < DAYS:
                    if valid[d][cells].all():
                        closed += 1
                    else:
                        open_days, closed = abs(d - end), 0
                    d += step
                assert ds[f"event_open_days_{side}"].values[e - 1] == open_days, (seed, e, side)
                far = [own for own in event[mine & (day == end)] if len(path(into, own)) > 2]
                through_others += bool(open_days and far)
    assert through_others                         # events absorbed through others do count here


def altered(graph, name, row, value, dtype=None):
    """The graph read back with one value of one variable changed."""
    ds = graph.to_dataset()
    values = ds[name].values.astype(dtype or ds[name].dtype)
    values[row] = value
    ds[name] = (ds[name].dims, values, ds[name].attrs)
    return xhw.LineageGraph.from_dataset(ds)


def test_altered_merges_are_reported():
    _, graph = monitored(0, 0, "new_event")
    into = graph.dataset["event_merged_into"].values
    absorbed, absorber = np.argmax(into > 0) + 1, into.max()
    for row, value, dtype in ((absorber - 1, absorbed, None), (0, into.size + 1, None),
                              (0, -1, None), (0, np.nan, float)):
        with pytest.raises(xhw.InvariantError, match="merged in a cycle"):
            altered(graph, "event_merged_into", row, value, dtype).members(spacetime_event=1)


@pytest.mark.parametrize("value", [0, -1, 10**6, np.nan, 1.5])
def test_the_event_of_a_branch_must_be_one_that_holds_its_patches(value):
    _, graph = monitored(0, 0, "new_event")
    bad = altered(graph, "branch_spacetime_event", 0, value, float if value != value // 1 else None)
    with pytest.raises(xhw.InvariantError, match="did not absorb"):
        bad.check_invariants()


def test_a_patch_with_an_impossible_event_belongs_to_none():
    _, graph = monitored(0, 0, "new_event")
    for value in (0, -1, 10**6, np.nan, 1.5):
        bad = altered(graph, "object_spacetime_event", 0, value,
                      float if value != value // 1 else None)
        for e in range(1, bad.dataset.sizes["spacetime_event"] + 1):
            assert 0 not in bad.members(spacetime_event=e)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint64, np.int64])
def test_any_integer_type_gives_the_same_merges(dtype):
    _, graph = monitored(0, 0, "new_event")
    into = graph.dataset["event_merged_into"].values
    same = altered(graph, "event_merged_into", 0, into[0], dtype)
    assert same.dataset["event_merged_into"].dtype == dtype
    same.check_invariants()
    for e in range(1, into.size + 1):
        assert np.array_equal(same.members(spacetime_event=e), graph.members(spacetime_event=e))


def test_whole_numbers_stored_as_reals_are_the_same_events():
    _, graph = monitored(0, 0, "new_event")
    for name in ("object_spacetime_event", "branch_spacetime_event"):
        first = graph.dataset[name].values[0]
        same = altered(graph, name, 0, first, float)
        same.check_invariants()
        assert np.array_equal(same.members(spacetime_event=1), graph.members(spacetime_event=1))
