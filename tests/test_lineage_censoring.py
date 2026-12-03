# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Censoring of the lineage events and branches by missing data next to their ends.

Every expected value is written by hand from the drawing next to it. One row of 10 unit cells,
days 0..14 (the window), 4-neighbour patches without area filter; ``g`` is the ``max_gap_days``
of the track step (and so of the link policy). ``?`` marks a day without data in a cell of the
patch, ``·`` a valid day without the event, ``███`` a day of the event.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from _lineage_fixtures import lay, objects, with_missing
from _object_fixtures import make_line_mask, make_mask, make_volume_mask

import xhw
from xhw import InvariantError, SchemaError

pytestmark = pytest.mark.filterwarnings("ignore::xhw.XHWDataQualityWarning")

T, NX = 15, 10


def row(spec) -> np.ndarray:
    """``{day: [(first, stop), ...]}`` half-open runs of cells on the single row."""
    return lay(T, {t: [(0, a, b) for a, b in runs] for t, runs in spec.items()}, ny=1, nx=NX)


def built(exc, missing=(), *, gap=0, mode="retrospective", merge_rule="new_event"):
    """(mask, objects, graph); `missing` are ``(day, cell)`` of the row without data."""
    mask = make_mask(exc, unit_measure=True, run_id="censor")
    if missing:
        mask = with_missing(mask, [(t, 0, x) for t, x in missing])
    obj = objects(exc, mask=mask, gap=gap, mode=mode)
    graph = xhw.build_lineage(obj, merge_rule=merge_rule)
    graph.check_invariants()
    graph.check_against(obj)
    return mask, obj, graph


def graph_of(exc, missing=(), **kw):
    """(objects, graph)."""
    return built(exc, missing, **kw)[1:]


def ev(graph, name):
    return graph.dataset[f"event_{name}"].values.tolist()


#: one event on cells 2-4, days 8-10
EVENT = row({8: [(2, 5)], 9: [(2, 5)], 10: [(2, 5)]})


# --- three drawn cases -------------------------------------------------------------

def test_g0_two_open_days_after_the_end():
    #   g = 0   day:  8    9    10   11   12   13
    #           A:    ███  ███  ███  ?    ?    ·      open_days_right = 2 (days 11 and 12)
    _, g = graph_of(EVENT, [(11, 3), (12, 3)])
    assert ev(g, "open_days_right") == [2] and ev(g, "open_days_left") == [0]
    assert ev(g, "right_censored") == [True] and ev(g, "left_censored") == [False]


def test_g1_reaches_the_open_day_12():
    #   g = 1   A:    ███  ███  ███  ·    ?    ·      open_days_right = 2 (day 12 still reached)
    _, g = graph_of(EVENT, [(12, 4)], gap=1)
    assert ev(g, "open_days_right") == [2] and ev(g, "right_censored") == [True]


def test_g0_does_not_reach_day_12():
    #   g = 0   A:    ███  ███  ███  ·    ?    ·      open_days_right = 0 (day 11 was seen)
    _, g = graph_of(EVENT, [(12, 4)])
    assert ev(g, "open_days_right") == [0] and ev(g, "right_censored") == [False]


# --- cells, sides, edges -----------------------------------------------------------------------

def test_missing_data_outside_the_patch_does_not_censor():
    #   cell 7 (never in the patch) has no data on day 11: the end is known
    _, g = graph_of(EVENT, [(11, 7)])
    assert ev(g, "open_days_right") == [0] and ev(g, "right_censored") == [False]


def test_left_side_is_symmetric():
    #   g = 0   day:  5    6    7    8    9    10
    #           A:    ·    ?    ?    ███  ███  ███     open_days_left = 2 (days 7 and 6)
    _, g = graph_of(EVENT, [(7, 2), (6, 2)])
    assert ev(g, "open_days_left") == [2] and ev(g, "left_censored") == [True]
    assert ev(g, "open_days_right") == [0] and ev(g, "right_censored") == [False]


def test_event_on_the_window_edges_with_and_without_open_days():
    #   E1 cells 2-4 days 0-2 (window start); cell 3 without data on days 3 and 4: open 2
    #   E2 cells 7-8 days 12-14 (window end): no day after it, open 0, censored by the window
    exc = row({0: [(2, 5)], 1: [(2, 5)], 2: [(2, 5)], 12: [(7, 9)], 13: [(7, 9)],
               14: [(7, 9)]})
    _, g = graph_of(exc, [(3, 3), (4, 3)])
    assert ev(g, "open_days_left") == [0, 0] and ev(g, "open_days_right") == [2, 0]
    assert ev(g, "left_censored") == [True, False]
    assert ev(g, "right_censored") == [True, True]


def test_the_walk_stops_at_the_end_of_the_source():
    #   g = 1   day:  9..12  13   14 (last day of the source)
    #           A:    ███    ·    ?          open_days_right = 2; the source ends there
    exc = row({d: [(2, 5)] for d in range(9, 13)})
    _, g = graph_of(exc, [(14, 2)], gap=1)
    assert ev(g, "open_days_right") == [2] and ev(g, "right_censored") == [True]


def test_last_day_cells_are_the_union_of_the_objects_of_the_event():
    #   day 8: one patch on cells 2-6; day 9: split into {2,3} and {5,6} (cell 4 empty)
    #   day 10 without data on cell 6 (last-day object 2): open 1
    #   day 10 without data on cell 4 only (in the event, not on its last day): open 0
    exc = row({8: [(2, 7)], 9: [(2, 4), (5, 7)]})
    _, g = graph_of(exc, [(10, 6)])
    assert ev(g, "n_splits") == [1] and ev(g, "open_days_right") == [1]
    _, g = graph_of(exc, [(10, 4)])
    assert ev(g, "open_days_right") == [0] and ev(g, "right_censored") == [False]


def test_first_day_cells_of_a_merge():
    #   day 3: {0,1} and {3,4}; day 4: one patch 0-4 (merge, one event 3-4)
    #   day 2 without data on cell 4 (first-day object 2): open_days_left 1
    exc = row({3: [(0, 2), (3, 5)], 4: [(0, 5)]})
    _, g = graph_of(exc, [(2, 4)])
    assert ev(g, "n_merges") == [1] and ev(g, "open_days_left") == [1]


@pytest.mark.parametrize("support", ["line", "volume"])
def test_line_and_volume_supports(support):
    #   the drawing of the first test (g = 0, days 11 and 12 open) on a line and on a column
    runs = EVENT[:, 0, :]
    if support == "line":
        mask = make_line_mask(runs)
        cells = [(11, 3), (12, 3)]
    else:
        mask = make_volume_mask(runs[:, :, None, None], dz=(10.0,) * NX,
                                depth=tuple(5.0 + 10.0 * np.arange(NX)))
        cells = [(11, 3, 0, 0), (12, 3, 0, 0)]
    mask = with_missing(mask, cells)
    step = xhw.RecipeStep.segment(footprint=xhw.Footprint.connected(1),
                                  min_area=xhw.MinArea.none())
    obj = xhw.build_objects(mask, recipe=xhw.SpatialRecipe(
        input_layer="exceedance", steps=(step, xhw.RecipeStep.track(max_gap_days=0))))
    g = xhw.build_lineage(obj)
    g.check_invariants()
    g.check_against(obj)
    assert ev(g, "open_days_right") == [2] and ev(g, "right_censored") == [True]


def test_monitoring_vigent_and_frozen_rows():
    #   monitoring, new_event. A = E1 on {0,1} days 1-3; B = E2 on {3,4} days 2-3; day 4-5 one
    #   patch 0-4: E1 and E2 frozen into E3 (start 1, end 5).
    #   cell 1 without data on day 0, cell 4 without data on day 6:
    #   E1: left 1 (cell 1 is a first-day cell), right 0 (day 4 is valid: the patch is there)
    #   E2: left 0 (its first-day cells 3, 4 valid on day 1), right 0
    #   E3: left 1 (its first-day cells include E1's), right 1 (cell 4 on day 6)
    exc = row({1: [(0, 2)], 2: [(0, 2), (3, 5)], 3: [(0, 2), (3, 5)], 4: [(0, 5)],
               5: [(0, 5)]})
    _, g = graph_of(exc, [(0, 1), (6, 4)], mode="monitoring")
    assert ev(g, "merged_into") == [3, 3, 0]
    assert ev(g, "open_days_left") == [1, 0, 1]
    assert ev(g, "open_days_right") == [0, 0, 1]
    assert ev(g, "left_censored") == [True, False, True]
    assert ev(g, "right_censored") == [False, False, True]


# --- what does not change ----------------------------------------------------------------------

def test_missing_data_away_from_the_patches_changes_nothing():
    exc = row({3: [(0, 2), (3, 5)], 4: [(0, 5)], 8: [(2, 5)], 9: [(2, 5)]})
    _, a = graph_of(exc)
    _, b = graph_of(exc, [(11, 8), (0, 9), (6, 9)])
    xr_a, xr_b = a.dataset, b.dataset
    assert set(xr_a.data_vars) == set(xr_b.data_vars)
    for name in xr_a.data_vars:
        assert np.array_equal(xr_a[name].values, xr_b[name].values), name


def test_missing_data_at_an_end_changes_only_the_censoring_variables():
    _, a = graph_of(EVENT)
    _, b = graph_of(EVENT, [(11, 3), (7, 2)])
    changed = {name for name in a.dataset.data_vars
               if not np.array_equal(a.dataset[name].values, b.dataset[name].values)}
    assert changed == {"event_open_days_left", "event_open_days_right", "event_left_censored",
                       "event_right_censored", "branch_open_days_left", "branch_open_days_right",
                       "branch_left_censored", "branch_right_censored"}
    # the single branch has two free ends: it is censored as its event (resolution of 28-11)
    for side in ("left", "right"):
        assert (b.dataset[f"branch_open_days_{side}"].values.tolist()
                == b.dataset[f"event_open_days_{side}"].values.tolist() == [1])
    assert b.dataset["branch_right_censored"].values.tolist() == [True]


# --- container: attributes, invariants, check_against, NetCDF, schema 0.1 ----------------------

def test_variables_carry_units_and_long_name():
    _, g = graph_of(EVENT, [(11, 3)])
    for side in ("left", "right"):
        attrs = g.dataset[f"event_open_days_{side}"].attrs
        assert attrs["units"] == "days" and attrs["long_name"]


def tampered(graph, **values):
    ds = graph.to_dataset()
    for name, value in values.items():
        ds[name] = (ds[name].dims, np.asarray(value, dtype=ds[name].dtype), ds[name].attrs)
    return xhw.LineageGraph.from_dataset(ds)


def test_invariants_reject_incoherent_censoring():
    _, g = graph_of(EVENT, [(11, 3)])
    with pytest.raises(InvariantError, match="event_right_censored"):
        tampered(g, event_right_censored=[False]).check_invariants()
    with pytest.raises(InvariantError, match="negative open days"):
        tampered(g, event_open_days_left=[-1], event_left_censored=[True]).check_invariants()
    with pytest.raises(InvariantError, match="after the window end"):
        tampered(g, event_open_days_right=[5]).check_invariants()


def test_check_against_reproduces_the_open_days():
    obj, g = graph_of(EVENT, [(11, 3)])
    bad = tampered(g, event_open_days_right=[2])     # coherent censoring, wrong distance
    bad.check_invariants()
    with pytest.raises(InvariantError, match="event_open_days_right"):
        bad.check_against(obj)


def test_open_days_read_back_as_timedeltas_are_integer_days(tmp_path):
    """xarray before 2025 decodes ``units: days`` as timedelta by default; forced here so
    that any version exercises it."""
    _, g = graph_of(SPLIT, [(8, 1), (11, 3)])
    path = tmp_path / "lineage.nc"
    g.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf", decode_timedelta=True) as ds:
        assert ds["event_open_days_left"].dtype.kind == "m"
        back = xhw.LineageGraph.from_dataset(ds.load())
    back.check_invariants()
    for name in ("event_open_days_left", "event_open_days_right", "branch_open_days_left",
                 "branch_open_days_right"):
        assert back.dataset[name].dtype == np.int64
        assert back.dataset[name].values.tolist() == g.dataset[name].values.tolist()
        assert back.dataset[name].attrs["units"] == "days"


def test_netcdf_round_trip(tmp_path):
    _, g = graph_of(EVENT, [(11, 3), (12, 3), (7, 2)])     # left: day 7 open, 1 day
    path = tmp_path / "lineage.nc"
    g.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        assert ds.attrs["xhw_schema_version"] == "0.2"
        back = xhw.LineageGraph.from_dataset(ds.load())
    back.check_invariants()
    assert ev(back, "open_days_left") == [1] and ev(back, "open_days_right") == [2]
    assert ev(back, "left_censored") == [True] and ev(back, "right_censored") == [True]


def schema_01(graph):
    """A serialized graph of schema 0.1: no open days, events and branches censored by the
    window only, no qualified events (what `build_lineage` of xHW 0.0.1 wrote)."""
    ds = graph.to_dataset().drop_vars([
        "event_open_days_left", "event_open_days_right", "branch_open_days_left",
        "branch_open_days_right", "event_qualified"])
    w0, w1 = (np.datetime64(ds.attrs[f"window_{e}"], "ns") for e in ("start", "end"))
    for kind in ("event", "branch"):
        for side, edge, bound in (("left", "start", w0), ("right", "end", w1)):
            name = f"{kind}_{side}_censored"
            ds[name] = (ds[name].dims, ds[f"{kind}_{edge}"].values == bound, ds[name].attrs)
    ds.attrs["xhw_schema_version"] = "0.1"
    return ds


def test_a_schema_01_graph_is_read_with_window_censoring_only():
    mask, obj, g = built(EVENT, [(11, 3), (12, 3)])
    old = xhw.LineageGraph.from_dataset(schema_01(g))
    old.check_invariants()
    old.check_against(obj)                       # the open days are not compared
    assert ev(old, "right_censored") == [False]
    assert old.to_dataset().attrs["xhw_schema_version"] == "0.1"
    cat = old.to_event_catalog(mask)
    old.check_catalog(cat)
    assert cat.dataset["censor_reason"].values.tolist() == [0]
    assert "open_days_right" not in cat.dataset
    # the current graph of the same objects: missing data bit, right censored
    cat3 = g.to_event_catalog(mask)
    g.check_catalog(cat3)
    assert cat3.dataset["censor_reason"].values.tolist() == [4]
    assert cat3.dataset["right_censored"].values.tolist() == [True]
    assert cat3.dataset["open_days_right"].values.tolist() == [2]


def test_one_open_variable_alone_is_a_schema_error():
    _, g = graph_of(EVENT)
    ds = g.to_dataset().drop_vars("event_open_days_left")
    with pytest.raises(SchemaError, match=r"needs \['event_open_days_left'\]"):
        xhw.LineageGraph.from_dataset(ds)


def test_catalog_bits_with_window_and_missing_data():
    #   E1 at the window start with two open days after it: window_start | missing_data = 5
    exc = row({0: [(2, 5)], 1: [(2, 5)], 2: [(2, 5)]})
    mask, obj, g = built(exc, [(3, 3), (4, 3)])
    cat = g.to_event_catalog(mask)
    g.check_catalog(cat)
    cat.check_invariants()
    assert cat.dataset["censor_reason"].values.tolist() == [5]
    assert cat.dataset["left_censored"].values.tolist() == [True]
    assert cat.dataset["right_censored"].values.tolist() == [True]
    wrong = cat.dataset.copy()
    wrong["censor_reason"] = ("event", np.array([1], np.uint8), wrong["censor_reason"].attrs)
    wrong["right_censored"] = ("event", np.array([False]))
    with pytest.raises(InvariantError, match="censor"):
        g.check_catalog(xhw.EventCatalog.from_dataset(
            wrong, mask=mask, granularity="object_tracked",
            analysis_mode="retrospective", provenance=cat.provenance))



# --- branch censoring and qualified events (schema 0.2) ----------------------------------

#: P on cells 2-6 days 1-4 splits on day 5 into A (cells 1-2, days 5-7) and B (cells 5-7,
#: days 5-12): P ends at the split, A ends free on day 7, B is the end of the event
SPLIT = row({**{d: [(2, 7)] for d in range(1, 5)},
             **{d: [(1, 3), (5, 8)] for d in range(5, 8)},
             **{d: [(5, 8)] for d in range(8, 13)}})


def branches(graph) -> dict:
    """{(start day, end day): (open left, open right, left censored, right censored)}."""
    ds, day0 = graph.dataset, np.datetime64("2000-01-01", "D")
    out = {}
    for i in range(ds.sizes["branch"]):
        key = tuple(int((ds[f"branch_{e}"].values[i].astype("datetime64[D]") - day0)
                        / np.timedelta64(1, "D")) for e in ("start", "end"))
        out[key] = tuple(ds[name].values[i].item() for name in (
            "branch_open_days_left", "branch_open_days_right", "branch_left_censored",
            "branch_right_censored"))
    return out


def test_a_free_branch_end_beside_missing_data_is_censored():
    """A ends on day 7 with no child; day 8 has no data in its cells: one open day (g = 0)."""
    _, g = graph_of(SPLIT, [(8, 1)])
    got = branches(g)
    assert got[(5, 7)] == (0, 1, False, True)              # A: free end, censored
    assert got[(5, 12)] == (0, 0, False, False)            # B: known
    assert ev(g, "right_censored") == [False]              # the event ends with B, observed


def test_a_branch_end_fixed_by_a_split_stays_known():
    """P ends because it splits on day 5: structural, even with a missing cell of its last-day
    footprint on day 5 (cell 4, between A and B)."""
    _, g = graph_of(SPLIT, [(5, 4)])
    assert branches(g)[(1, 4)] == (0, 0, False, False)


def test_the_bridge_reaches_a_later_missing_day_of_a_free_branch_end():
    """g = 1: day 8 observed but day 9 missing in A's cells is still within a bridge."""
    _, g0 = graph_of(SPLIT, [(9, 1)])
    _, g1 = graph_of(SPLIT, [(9, 1)], gap=1)
    assert branches(g0)[(5, 7)][1] == 0
    assert branches(g1)[(5, 7)][1] == 2


#: a 6-day event (cells 1-3, days 1-6) and a 2-day one (cells 6-8, days 9-10)
LONG_AND_SHORT = row({**{d: [(1, 4)] for d in range(1, 7)}, 9: [(6, 9)], 10: [(6, 9)]})


@pytest.mark.parametrize("minimum, expected", [(1, [True, True]), (3, [True, False]),
                                               (7, [False, False])])
def test_events_shorter_than_the_track_minimum_are_marked_and_not_catalogued(minimum, expected):
    """Object tracking gives no track_id to a track shorter than its minimum duration; the
    lineage keeps the event in the graph, marked, and leaves it out of the tracked catalog."""
    mask = make_mask(LONG_AND_SHORT, unit_measure=True, run_id="qualified")
    obj = objects(LONG_AND_SHORT, mask=mask, min_duration_days=minimum)
    graph = xhw.build_lineage(obj)
    graph.check_invariants()
    graph.check_against(obj)
    assert ev(graph, "duration_days") == [6, 2] and ev(graph, "qualified") == expected
    assert graph.dataset["event_qualified"].attrs["min_duration_days"] == minimum
    tracks = np.unique(obj.dataset["track_id"].values)
    assert int((tracks > 0).sum()) == sum(expected)        # as many as tracks
    catalog = graph.to_event_catalog(mask)
    graph.check_catalog(catalog)
    assert catalog.dataset.sizes["event"] == sum(expected)
    assert catalog.dataset["duration_days"].values.tolist() == [6, 2][:sum(expected)]



# --- versions, recorded minimum, branch numbering and more cases ----------------------------

def test_earlier_graphs_keep_their_version_and_catalogue_every_event():
    """a 0.1 graph is read and written with its own version, and its tracked catalog holds
    every event, also when the graph was built with a track minimum above 1."""
    mask = make_mask(LONG_AND_SHORT, unit_measure=True, run_id="qualified")
    graph = xhw.build_lineage(objects(LONG_AND_SHORT, mask=mask, min_duration_days=3))
    assert graph.to_event_catalog(mask).dataset.sizes["event"] == 1
    old = xhw.LineageGraph.from_dataset(schema_01(graph))
    old.check_invariants()
    assert old.to_dataset().attrs["xhw_schema_version"] == "0.1"
    assert "event_qualified" not in old.dataset
    cat = old.to_event_catalog(mask)
    old.check_catalog(cat)
    assert cat.dataset.sizes["event"] == 2


def test_variables_of_a_later_version_are_not_read_into_an_earlier_one():
    """a file declared 0.1 that still holds later variables is read as 0.1."""
    mask = make_mask(LONG_AND_SHORT, unit_measure=True, run_id="qualified")
    graph = xhw.build_lineage(objects(LONG_AND_SHORT, mask=mask, min_duration_days=3))
    ds = graph.to_dataset().assign_attrs(xhw_schema_version="0.1")
    old = xhw.LineageGraph.from_dataset(ds)
    assert not any(name in old.dataset for name in (
        "event_open_days_left", "branch_open_days_left", "event_qualified"))
    assert old.to_event_catalog(mask).dataset.sizes["event"] == 2


def test_a_02_graph_without_its_variables_is_a_schema_error():
    _, g = graph_of(EVENT)
    ds = g.to_dataset().drop_vars(["event_qualified"])
    with pytest.raises(SchemaError, match=r"needs \['event_qualified'\]"):
        xhw.LineageGraph.from_dataset(ds)


def test_the_recorded_minimum_must_be_the_one_of_the_track_step():
    """a minimum of 4 keeps the same marks as 3 here (6 and 2 days), so only check_against
    sees it; a minimum below 1 is not a minimum."""
    obj = objects(LONG_AND_SHORT, min_duration_days=3)
    graph = xhw.build_lineage(obj)
    ds = graph.to_dataset()
    ds["event_qualified"].attrs["min_duration_days"] = 4
    tampered4 = xhw.LineageGraph.from_dataset(ds)
    tampered4.check_invariants()
    with pytest.raises(InvariantError, match="minimum of 4 days"):
        tampered4.check_against(obj)
    ds["event_qualified"].attrs["min_duration_days"] = 0
    with pytest.raises(SchemaError, match="min_duration_days"):
        xhw.LineageGraph.from_dataset(ds)


def test_branch_numbers_follow_the_rows():
    """the structural ends are found by the branch numbers of the links; swapping two
    numbers would let an open day sit on an end fixed by the split."""
    _, g = graph_of(SPLIT)
    ds = g.to_dataset()
    numbers = ds["branch_number"].values.copy()
    numbers[[0, 1]] = numbers[[1, 0]]
    ds["branch_number"] = (ds["branch_number"].dims, numbers, ds["branch_number"].attrs)
    with pytest.raises(InvariantError, match="branch_number is not 1..n"):
        xhw.LineageGraph.from_dataset(ds).check_invariants()


#: A (cells 1-2) and B (cells 5-6) on days 1-4 merge on day 5 into C (cells 1-6, days 5-9)
MERGE = row({**{d: [(1, 3), (5, 7)] for d in range(1, 5)}, **{d: [(1, 7)] for d in range(5, 10)}})


def test_a_branch_start_fixed_by_a_merge_stays_known():
    """C starts because A and B merge; a missing cell of its first-day footprint the day
    before (cell 3 on day 4, between A and B) does not open that start."""
    _, g = graph_of(MERGE, [(4, 3)])
    got = branches(g)
    assert got[(5, 9)][0] == 0 and got[(5, 9)][2] is False
    assert got[(1, 4)] == (0, 0, False, False)               # the two parents: known starts


def test_a_short_event_first_keeps_its_place_and_number():
    """the excluded event comes first; the catalogued one keeps its own event_id."""
    exc = row({1: [(6, 9)], 2: [(6, 9)], **{d: [(1, 4)] for d in range(4, 10)}})
    mask = make_mask(exc, unit_measure=True, run_id="order")
    graph = xhw.build_lineage(objects(exc, mask=mask, min_duration_days=3))
    assert ev(graph, "duration_days") == [2, 6] and ev(graph, "qualified") == [False, True]
    cat = graph.to_event_catalog(mask)
    graph.check_catalog(cat)
    assert cat.dataset["event_id"].values.tolist() == ev(graph, "number")[1:]


def test_in_monitoring_a_short_event_enters_the_catalog_when_it_reaches_the_minimum():
    """two consecutive cuts; on the second the event reaches 3 days, enters the tracked
    catalog, and keeps its number in the graph."""
    exc = row({d: [(1, 4)] for d in range(10, 15)})            # days 10-14
    numbers, sizes = [], []
    for cut in (12, 13):                                       # event of 2, then 3 days
        part = exc[:cut]
        mask = make_mask(part, unit_measure=True, run_id=f"cut{cut}")
        obj = objects(part, mask=mask, mode="monitoring", min_duration_days=3)
        graph = xhw.build_lineage(obj)
        graph.check_invariants()
        numbers.append(ev(graph, "number"))
        sizes.append(graph.to_event_catalog(mask).dataset.sizes["event"])
    assert numbers[0] == numbers[1] == [1]
    assert sizes == [0, 1]


# --- reader of the two published schemas (0.1 of xHW 0.0.1, 0.2) ----------------------------

V02 = ("event_open_days_left", "event_open_days_right", "branch_open_days_left",
       "branch_open_days_right", "event_qualified")


def test_a_built_graph_declares_the_current_schema_and_a_read_one_its_file():
    _, g = graph_of(EVENT)
    assert g.schema_version == "0.2" and g.to_dataset().attrs["xhw_schema_version"] == "0.2"
    old = xhw.LineageGraph.from_dataset(schema_01(g))
    assert old.schema_version == "0.1"


@pytest.mark.parametrize("name", V02)
def test_a_02_graph_needs_each_of_its_five_variables(name):
    _, g = graph_of(EVENT, [(11, 3)])
    with pytest.raises(SchemaError, match=rf"needs \['{name}'\]"):
        xhw.LineageGraph.from_dataset(g.to_dataset().drop_vars(name))


def test_event_open_days_without_the_branch_ones_are_not_a_schema():
    """the layout with the event open days only was never published: 0.2 needs the five
    variables, and 0.1 does not hold the event ones."""
    _, g = graph_of(EVENT, [(11, 3)])
    ds = g.to_dataset().drop_vars(["branch_open_days_left", "branch_open_days_right",
                                   "event_qualified"])
    with pytest.raises(SchemaError, match="needs"):
        xhw.LineageGraph.from_dataset(ds)
    with pytest.raises(SchemaError, match="window edge only"):     # its flags hold the open days
        xhw.LineageGraph.from_dataset(ds.assign_attrs(xhw_schema_version="0.1"))


def test_a_newer_minor_is_read_with_a_warning_and_keeps_its_version():
    _, g = graph_of(EVENT, [(11, 3)])
    ds = g.to_dataset().assign_attrs(xhw_schema_version="0.3")
    with pytest.warns(xhw.XHWSchemaWarning, match="newer"):
        newer = xhw.LineageGraph.from_dataset(ds)
    newer.check_invariants()
    assert newer.schema_version == "0.3"
    assert newer.to_dataset().attrs["xhw_schema_version"] == "0.3"
    assert ev(newer, "open_days_right") == [1]
    with pytest.warns(xhw.XHWSchemaWarning), pytest.raises(SchemaError, match="needs"):
        xhw.LineageGraph.from_dataset(ds.drop_vars("event_qualified"))


def test_a_01_file_with_the_new_names_as_coordinates_is_read_as_01():
    mask = make_mask(LONG_AND_SHORT, unit_measure=True, run_id="qualified")
    graph = xhw.build_lineage(objects(LONG_AND_SHORT, mask=mask, min_duration_days=3))
    ds = schema_01(graph)
    n = ds.sizes["spacetime_event"]
    ds = ds.assign_coords(event_qualified=("spacetime_event", np.zeros(n, bool)))
    old = xhw.LineageGraph.from_dataset(ds)
    old.check_invariants()
    assert "event_qualified" not in old.dataset.variables
    assert old.to_event_catalog(mask).dataset.sizes["event"] == 2      # every event
    assert old.to_dataset().attrs["xhw_schema_version"] == "0.1"
    # the five as coordinates are not the variables of 0.2
    full = graph.to_dataset()
    with pytest.raises(SchemaError, match="needs"):
        xhw.LineageGraph.from_dataset(full.set_coords(list(V02)))


def test_a_file_declared_01_with_censoring_by_missing_data_is_rejected():
    """the flags of a 0.2 graph censored by missing data are not those of the window: relabelled
    0.1, its catalog (window only) would contradict them."""
    _, g = graph_of(EVENT, [(11, 3), (12, 3)])
    assert ev(g, "right_censored") == [True]
    with pytest.raises(SchemaError, match="event_right_censored .* window edge only"):
        xhw.LineageGraph.from_dataset(g.to_dataset().assign_attrs(xhw_schema_version="0.1"))
    _, g = graph_of(SPLIT, [(8, 1)])                       # a free branch end beside missing data
    flags = [g.dataset[f"branch_{s}_censored"].values.any() for s in ("left", "right")]
    assert any(flags)
    ds = schema_01(g)
    for side in ("left", "right"):                         # the branch flags of the 0.2 graph
        name = f"branch_{side}_censored"
        ds[name] = (ds[name].dims, g.dataset[name].values, ds[name].attrs)
    with pytest.raises(SchemaError, match="branch_.*_censored .* window edge only"):
        xhw.LineageGraph.from_dataset(ds)


@pytest.mark.parametrize("value", [np.timedelta64(12, "h"), np.timedelta64("NaT", "ns")])
def test_open_days_decoded_as_timedeltas_must_be_whole_days(value):
    _, g = graph_of(EVENT, [(11, 3)])
    ds = g.to_dataset()
    name = "event_open_days_right"
    ds[name] = (ds[name].dims, np.array([value], "timedelta64[ns]"), ds[name].attrs)
    with pytest.raises(SchemaError, match="whole days"):
        xhw.LineageGraph.from_dataset(ds)


def test_a_graph_and_the_specs_written_by_xhw_001_are_read():
    """files written by the code of xHW 0.0.1 (tests/reference/xhw_0_0_1, see its manifest)."""
    import json
    from pathlib import Path
    ref = Path(__file__).parent / "reference" / "xhw_0_0_1"
    manifest = json.loads((ref / "manifest.json").read_text())["lineage"]
    with xr.open_dataset(ref / "lineage.nc", engine="h5netcdf") as f:
        ds = f.load()
    assert ds.attrs["xhw_schema_version"] == manifest["schema_version"] == "0.1"
    graph = xhw.LineageGraph.from_dataset(ds)
    graph.check_invariants()
    assert graph.schema_version == "0.1"
    assert graph.to_dataset().attrs["xhw_schema_version"] == "0.1"
    assert not any(name in graph.dataset.variables for name in V02)
    assert graph.dataset.sizes["spacetime_event"] == manifest["events"]
    assert graph.dataset.sizes["branch"] == manifest["branches"]
    for name in ("left_censored", "right_censored", "duration_days"):
        assert ev(graph, name) == manifest[f"event_{name}"]
    specs = json.loads((ref / "specs.json").read_text())
    for kind, stored in specs.items():
        spec = getattr(xhw, kind).from_json(stored["json"])
        assert spec.spec_id == stored["spec_id"], kind


def test_a_01_file_drops_a_later_variable_before_reading_its_values():
    """a variable that schema 0.1 does not hold is left out whatever it contains."""
    _, g = graph_of(EVENT)
    ds = schema_01(g)
    ds["event_open_days_right"] = (ds["event_start"].dims,
                                   np.array([np.timedelta64(12, "h")], "timedelta64[ns]"))
    old = xhw.LineageGraph.from_dataset(ds)
    old.check_invariants()
    assert "event_open_days_right" not in old.dataset.variables


def test_a_01_graph_on_a_daily_axis_with_a_fraction_of_a_second_is_read():
    """xHW 0.0.1 wrote the window to the second and marked the censoring by position."""
    from xhw._catalog import WINDOW_END, WINDOW_START

    exc = row({0: [(2, 5)], 1: [(2, 5)], 7: [(2, 5)], 8: [(2, 5)], 13: [(2, 5)], 14: [(2, 5)]})
    _, g = graph_of(exc)
    ds = schema_01(g)
    for name in list(ds.data_vars):
        if ds[name].dtype.kind == "M":
            ds[name] = (ds[name].dims, ds[name].values + np.timedelta64(100, "ms"),
                        ds[name].attrs)
    old = xhw.LineageGraph.from_dataset(ds)
    assert ev(old, "left_censored") == [True, False, False]
    assert ev(old, "right_censored") == [False, False, True]
    old.check_invariants()            # the same comparison as the reader, at the window precision
    left, right, reason = old._censoring()          # what the tracked catalog would carry
    assert left.tolist() == [True, False, False] and right.tolist() == [False, False, True]
    assert reason.tolist() == [WINDOW_START, 0, WINDOW_END]
    wrong = ds.copy()
    wrong["event_left_censored"] = (ds["event_left_censored"].dims,
                                    np.array([False, False, False]),
                                    ds["event_left_censored"].attrs)
    with pytest.raises(SchemaError, match="window edge only"):
        xhw.LineageGraph.from_dataset(wrong)


def test_negative_open_days_are_read_as_written_and_rejected_by_the_invariants():
    """reading converts whole days without judging them: the value rules of a graph are those of
    `check_invariants`."""
    _, g = graph_of(EVENT, [(7, 2)])
    ds = g.to_dataset()
    name = "event_open_days_left"
    ds[name] = (ds[name].dims, np.array([np.timedelta64(-24, "h")], "timedelta64[ns]"),
                ds[name].attrs)
    back = xhw.LineageGraph.from_dataset(ds)
    assert back.dataset[name].values.tolist() == [-1]
    with pytest.raises(InvariantError, match="negative open days"):
        back.check_invariants()


def test_a_02_graph_compares_its_window_edges_exactly():
    """the tolerance to the second is only for graphs of schema 0.1: a graph with open days
    whose stamps moved 100 ms off its window no longer touches the window edge."""
    _, g = graph_of(row({0: [(2, 5)], 1: [(2, 5)]}))
    assert ev(g, "left_censored") == [True]
    ds = g.to_dataset()
    for name in list(ds.data_vars):
        if ds[name].dtype.kind == "M":
            ds[name] = (ds[name].dims, ds[name].values + np.timedelta64(100, "ms"),
                        ds[name].attrs)
    moved = xhw.LineageGraph.from_dataset(ds)
    with pytest.raises(InvariantError, match="event_left_censored"):
        moved.check_invariants()
    from xhw._catalog import WINDOW_START

    _, _, reason = moved._censoring()               # the window bit is computed exactly
    assert not reason[0] & WINDOW_START
