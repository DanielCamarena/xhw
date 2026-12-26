# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Links by distance (``max_shift_km``): loose ends only, one to one, the nearest first.

The expected links come from drawings or from a reference written here from the rule itself
(haversine distance between every two cells, plain loops), not from the functions under test.
"""

import math

import numpy as np
import pytest
from _fixtures import hobday
from _object_fixtures import make_mask, recipe, rotated_coordinates, seg

import xhw

pytestmark = pytest.mark.filterwarnings("ignore::xhw.XHWDataQualityWarning")

DEGREE = 6371.0 * math.pi / 180          # km of one degree of a great circle
EQUATOR = {"lat0": 0.0}                  # the first row of the grid is the equator
QUALIFY = "qualify_then_join"
# identifiers of xHW 0.1.1, computed with that version
LINK_POLICY_011 = "sha256:72daba35df4daed5972832de2e191586eae5d515901e196019667a37923f5cf0"
RECIPE_011 = "sha256:8384584c7f0b23ee6233a799f16354f9ff9665bbd3a31d413186b5f3ca9f5e64"


def draw(*days):
    """(T, y, x) from drawings: # = above the threshold; rows separated by /."""
    return np.array([[[c == "#" for c in row] for row in day.split("/")] for day in days])


def build(exc, km, *, mode="retrospective", days=1, overlap=0.0, rule=None, mask=None, **grid):
    mask = make_mask(exc, **{**EQUATOR, **grid}) if mask is None else mask
    objects = xhw.build_objects(mask, analysis_mode=mode, recipe=recipe(
        seg(), xhw.RecipeStep.track(min_overlap=overlap, min_duration_days=days, join_rule=rule,
                                    max_shift_km=km)))
    objects.check_invariants()
    objects.check_against(mask)
    graph = xhw.build_lineage(objects)
    graph.check_invariants()
    graph.check_against(objects)
    return objects, graph


def shifted(graph):
    """{(source, target): km} of the links by distance."""
    t = graph.transitions()
    if "shift_km" not in t:
        return {}
    return {(int(a), int(b)): float(d) for a, b, d, s in zip(
        t.source_object.values, t.target_object.values, t.shift_km.values, t.shared.values)
        if s == 0}


# --- the rule -----------------------------------------------------------------------------------


def test_a_patch_that_jumps_is_linked_from_its_exact_distance_on():
    # the nearest cells are 3 columns apart on the equator: 3 degrees
    exc = draw("##......", "....##..")
    for km, joined in ((3 * DEGREE - 0.01, False), (3 * DEGREE, True), (3 * DEGREE + 1, True)):
        objects, graph = build(exc, km)
        assert objects.dataset.sizes["track"] == (1 if joined else 2)
        assert graph.dataset.sizes["spacetime_event"] == (1 if joined else 2)
        assert shifted(graph) == ({(0, 1): pytest.approx(3 * DEGREE, rel=1e-12)} if joined
                                  else {})
    assert graph.dataset.event_n_shifted_links.values.tolist() == [1]
    assert graph.dataset.overlap_smaller.values.tolist() == [0.0]
    assert bool(graph.dataset.linked.values[0])


@pytest.mark.parametrize("width", [1, 2, 3, 4])
@pytest.mark.parametrize("speed", range(1, 8))
def test_a_steady_patch_is_one_wave_exactly_while_its_speed_allows_it(width, speed):
    exc = np.zeros((4, 1, 4 * 8 + 6), bool)
    for t in range(4):
        exc[t, 0, speed * t:speed * t + width] = True
    for reach in range(5):
        objects, _ = build(exc, reach * DEGREE)
        # overlap up to width - 1 cells per day; the reach adds whole cells to it
        expected = 1 if speed <= width - 1 + reach else 4
        assert objects.dataset.sizes["track"] == expected


def test_only_loose_ends_are_linked():
    # A continues in B by overlap; C is born next to A but A already has a continuation
    objects, graph = build(draw("###.....", "###.##.."), 5 * DEGREE)
    assert shifted(graph) == {} and objects.dataset.sizes["track"] == 2
    # and a patch with a parent takes no second one by distance
    objects, graph = build(draw("###.##..", "###....."), 5 * DEGREE)
    assert shifted(graph) == {} and objects.dataset.sizes["track"] == 2


def test_the_nearest_pair_goes_first_and_each_patch_links_once():
    # objects 0 and 1 end; 2 is born 2 cells from 0 and 1 cell from 1; nothing is left for 0
    _, graph = build(draw("##.....##.", "....##...."), 9 * DEGREE)
    assert set(shifted(graph)) == {(1, 2)}
    assert not graph.dataset.is_merge.values.any() and not graph.dataset.is_split.values.any()
    # two patches that advance together keep apart
    _, graph = build(draw("##..##........", ".......##..##."), 12 * DEGREE)
    assert set(shifted(graph)) == {(1, 2), (0, 3)}


@pytest.mark.parametrize("tie_rule", ["lowest_id", "largest_area"])
def test_at_the_same_distance_the_lowest_numbers_win(tie_rule):
    # one ends in the middle, two are born at 2 cells; the second one is larger
    mask = make_mask(draw("....##....", ".##....###"), **EQUATOR)
    objects = xhw.build_objects(mask, recipe=recipe(seg()))
    policy = xhw.LinkPolicy(max_shift_km=5 * DEGREE, tie_rule=tie_rule)
    assert set(shifted(xhw.build_lineage(objects, policy=policy))) == {(0, 1)}
    # two end, one is born in the middle
    objects = xhw.build_objects(make_mask(draw(".##....###", "....##...."), **EQUATOR),
                                recipe=recipe(seg()))
    assert set(shifted(xhw.build_lineage(objects, policy=policy))) == {(0, 2)}


def test_a_rejected_overlap_is_not_rescued_but_another_patch_may_be_linked():
    # 1 shared cell of 4: below 0.5
    exc = draw("####......", "...####...")
    objects, graph = build(exc, 9 * DEGREE, overlap=0.5)
    assert shifted(graph) == {} and objects.dataset.sizes["track"] == 2
    exc = draw("####.......", "...####.##.")
    _, graph = build(exc, 9 * DEGREE, overlap=0.5)
    assert set(shifted(graph)) == {(0, 2)}
    assert graph.dataset.linked.values.tolist() == [False, True]


def test_the_distance_is_great_circle_crosses_the_periodic_edge_and_shrinks_with_latitude():
    # on a global grid the last and the first column are neighbours
    exc = np.zeros((2, 1, 36), bool)
    exc[0, 0, 34], exc[1, 0, 1] = True, True
    _, graph = build(exc, 31 * DEGREE, step=10.0, periodic=True)
    assert shifted(graph) == {(0, 1): pytest.approx(30 * DEGREE)}
    exc = np.zeros((2, 61, 6), bool)
    exc[0, 60, 0], exc[1, 60, 4] = True, True
    _, graph = build(exc, 5 * DEGREE)
    chord = math.cos(math.radians(60)) * math.sin(math.radians(2))
    assert shifted(graph) == {(0, 1): pytest.approx(2 * 6371.0 * math.asin(chord), rel=1e-12)}


def cells(lat, lon, first, second):
    """Mask of one row of separate cells with the given coordinates (one cell per patch)."""
    n = len(lat)
    exc = np.zeros((2, 1, 2 * n), bool)
    exc[0, 0, [2 * i for i in first]] = True
    exc[1, 0, [2 * i for i in second]] = True
    return exc, (np.repeat(np.asarray(lat, float), 2)[None],
                 np.repeat(np.asarray(lon, float), 2)[None])


def test_a_pole_is_one_point_whatever_its_longitude():
    exc, coords = cells([90, 90, 90], [0, 180, 45], [0], [1, 2])
    _, graph = build(exc, 1.0, coords2d=coords)
    assert shifted(graph) == {(0, 1): 0.0}


def test_ties_are_measured_from_the_nearest_pair_and_do_not_chain():
    # each distance is within 1e-9 of the next one, the first is not within it of the last
    exc, coords = cells([0, 0, 0, 0], [0, 1 + 1.5e-9, 1 + 0.75e-9, 1], [0], [1, 2, 3])
    _, graph = build(exc, 2 * DEGREE, coords2d=coords)
    assert set(shifted(graph)) == {(0, 2)}


def test_one_place_written_with_two_longitudes_is_a_tie():
    for lon in ([-180, 180, -180], [180, -180, 180], [0, 360, 0], [-0.1, 359.9, -0.1]):
        exc, coords = cells([0, 0, 0], lon, [0], [1, 2])
        _, graph = build(exc, 1.0, coords2d=coords)
        assert list(shifted(graph)) == [(0, 1)] and shifted(graph)[0, 1] < 1e-9


def test_the_reach_is_at_most_a_quarter_of_the_circumference():
    exc, coords = cells([0, 0], [0, 89], [0], [1])
    _, graph = build(exc, 10_000, coords2d=coords)
    assert shifted(graph)[0, 1] == pytest.approx(89 * DEGREE, rel=1e-12)
    for make in (xhw.RecipeStep.track, xhw.LinkPolicy):
        with pytest.raises(xhw.XHWError, match="10000"):
            make(max_shift_km=10_000.1)


# --- files that do not hold what they say ---


def test_shift_km_is_in_kilometres():
    _, graph = build(draw("##......", "...##..."), 300.0)
    for units in ("m", None):
        ds = graph.to_dataset()
        ds["shift_km"].attrs = {"units": units} if units else {}
        with pytest.raises(xhw.SchemaError, match="km"):
            xhw.LineageGraph.from_dataset(ds)


def test_the_file_check_uses_the_reach_of_the_links():
    _, graph = build(draw("##......", "...##..."), 300.0)
    for km, fine in ((300 * (1 + 0.9e-9), True), (300 * (1 + 1.5e-9), False)):
        ds = graph.to_dataset()
        ds["shift_km"] = ds["shift_km"].copy(data=np.full(ds["shift_km"].shape, km))
        changed = xhw.LineageGraph.from_dataset(ds)
        if fine:
            changed.check_invariants()
        else:
            with pytest.raises(xhw.InvariantError, match="longer"):
                changed.check_invariants()


@pytest.mark.parametrize("km", [0.0, 300.0])
@pytest.mark.parametrize("into", [[-1, 0], [3, 0], [1, 0], [2, 1]],
                         ids=["negative", "outside", "itself", "cycle"])
def test_events_merged_in_an_impossible_way_are_rejected(km, into):
    exc = draw("##..........##", "##..........##")
    _, graph = build(exc, km, mode="monitoring")
    graph.check_invariants()
    ds = graph.to_dataset()
    assert ds["event_merged_into"].size == 2
    ds["event_merged_into"] = ds["event_merged_into"].copy(data=np.array(into, np.int32))
    with pytest.raises(xhw.InvariantError, match="cycle"):
        xhw.LineageGraph.from_dataset(ds).check_invariants()


# --- short runs ------------------------------------------------------------------------------


@pytest.mark.parametrize("first, second, joined, qualified", [
    (3, 3, [6], []),           # two short pieces make a wave only if they are joined first
    (3, 5, [8], [5]),
    (5, 5, [10], [10]),
])
def test_join_rule_decides_whether_short_pieces_may_be_joined(first, second, joined, qualified):
    exc = draw(*["##......"] * first, *["....##.."] * second)
    for rule, expected in ((None, joined), (QUALIFY, qualified)):
        objects, graph = build(exc, 4 * DEGREE, days=5, rule=rule)
        assert objects.dataset.track_duration_days.values.tolist() == expected
        kept = graph.dataset.event_qualified.values
        assert graph.dataset.event_duration_days.values[kept].tolist() == expected


def test_a_short_neighbour_does_not_take_the_place_of_a_long_one():
    # the nearest birth lasts 1 day; under the order of Hobday the next one is linked
    exc = draw(*["##........"] * 3, "...#.##...", *[".....##..."] * 2)
    _, graph = build(exc, 6 * DEGREE, days=3)
    assert list(shifted(graph)) == [(2, 3)]
    _, graph = build(exc, 6 * DEGREE, days=3, rule=QUALIFY)
    assert list(shifted(graph)) == [(2, 4)]


# --- against the rule written again ---------------------------------------------------------


def nearest_km(here, there, lat, lon):
    """Smallest haversine distance between two lists of (y, x) cells."""
    p, q = np.radians(lat[tuple(here.T)])[:, None], np.radians(lat[tuple(there.T)])[None, :]
    d = np.radians(lon[tuple(there.T)])[None, :] - np.radians(lon[tuple(here.T)])[:, None]
    h = np.sin((q - p) / 2) ** 2 + np.cos(p) * np.cos(q) * np.sin(d / 2) ** 2
    return float((2 * 6371.0 * np.arcsin(np.sqrt(h))).min())


def reference_links(label, lat, lon, km, minimum):
    """Links of the rule on (T, y, x) daily labels: {(day, a, b): distance or None (overlap)}."""
    T = label.shape[0]
    cells = {(t, int(k)): np.argwhere(label[t] == k) for t in range(T)
             for k in np.unique(label[t]) if k}
    links = {}
    for t in range(T - 1):
        for (s, a), here in cells.items():
            if s == t:
                for b in {int(label[t + 1][y, x]) for y, x in here} - {0}:
                    links[t, a, b] = None
    sources = {(t, a) for t, a, _ in links}
    targets = {(t + 1, b) for t, _, b in links}

    def lasts(node):
        seen, todo = {node}, [node]
        while todo:
            t, k = todo.pop()
            for s, a, b in links:
                for one, other in (((s, a), (s + 1, b)), ((s + 1, b), (s, a))):
                    if one == (t, k) and other not in seen:
                        seen.add(other), todo.append(other)
        return max(t for t, _ in seen) - min(t for t, _ in seen) + 1

    ends = [n for n in cells if n not in sources and lasts(n) >= minimum]
    starts = [n for n in cells if n not in targets and lasts(n) >= minimum]
    new = {}
    for t in range(T - 1):
        free_a = [k for s, k in ends if s == t]
        free_b = [k for s, k in starts if s == t + 1]
        while True:
            options = sorted((round(nearest_km(cells[t, a], cells[t + 1, b], lat, lon), 6), a, b)
                             for a in free_a for b in free_b)
            if not options or options[0][0] > km:
                break
            distance, a, b = options[0]
            new[t, a, b] = distance
            free_a.remove(a), free_b.remove(b)
    return {**links, **new}


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("curvilinear", [False, True])
@pytest.mark.parametrize("rule", [None, QUALIFY])
def test_the_links_are_those_of_the_rule_written_again(seed, curvilinear, rule):
    rng = np.random.default_rng(seed)
    exc = rng.random((7, 8, 10)) < 0.13
    grid = {"coords2d": rotated_coordinates(8, 10)} if curvilinear else {"lat0": 40.0}
    km = float(rng.choice([150.0, 230.0, 400.0]))
    objects, graph = build(exc, km, days=2, rule=rule, **grid)
    ds = objects.dataset
    lat, lon = ds["lat"].values, ds["lon"].values
    if lat.ndim == 1:
        lat, lon = np.meshgrid(lat, lon, indexing="ij")
    expected = reference_links(ds.label.values, lat, lon, km, 2 if rule else 1)
    assert any(v is not None for v in expected.values()) or rule
    days = ((ds.object_time.values - ds["time"].values[0]) / np.timedelta64(1, "D")).astype(int)
    number = ds.object_label.values
    t = graph.transitions()
    got = {(int(days[a]), int(number[a]), int(number[b])): float(d) for a, b, d in zip(
        t.source_object.values, t.target_object.values, t.shift_km.values)}
    assert set(got) == set(expected)
    for key, distance in expected.items():
        assert got[key] == pytest.approx(distance or 0.0, abs=2e-6)
    # tracking and genealogy group the patches in the same way
    event = graph.dataset.object_spacetime_event.values
    track = ds.object_track.values
    kept = track > 0
    assert len(set(zip(event[kept], track[kept]))) == len(set(track[kept])) == len(
        set(event[kept]))
    assert np.array_equal(kept, graph.dataset.event_qualified.values[event - 1])


# --- off by default, specs and files ----------------------------------------------------------


def test_zero_changes_nothing_in_the_results_the_identifiers_or_the_variables():
    step = xhw.RecipeStep.track(min_duration_days=2)
    assert xhw.RecipeStep.track(min_duration_days=2, max_shift_km=0) == step
    assert step.max_shift_km is None
    assert xhw.LinkPolicy(max_shift_km=0) == xhw.LinkPolicy()
    assert xhw.LinkPolicy().spec_id == LINK_POLICY_011
    assert recipe(seg(), step).spec_id == RECIPE_011
    rng = np.random.default_rng(1)
    objects, graph = build(rng.random((6, 8, 8)) < 0.3, 0.0)
    assert "shift_km" not in graph.dataset and "event_n_shifted_links" not in graph.dataset
    assert "shift_km" not in graph.transitions()


def test_the_reach_enters_the_identifiers_and_the_policy_of_the_step():
    step = xhw.RecipeStep.track(max_shift_km=60)
    assert step.max_shift_km == 60.0 and isinstance(step.max_shift_km, float)
    assert step == xhw.RecipeStep.track(max_shift_km=60.0)
    assert xhw.LinkPolicy.from_track(step) == xhw.LinkPolicy(max_shift_km=60)
    assert xhw.LinkPolicy(max_shift_km=60).spec_id == xhw.LinkPolicy(max_shift_km=60.0).spec_id
    assert len({xhw.LinkPolicy(max_shift_km=k).spec_id for k in (0, 60, 100)}) == 3
    for spec in (step, recipe(seg(), step), xhw.LinkPolicy(max_shift_km=60)):
        assert type(spec).from_json(spec.to_json()) == spec


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf"), "60", True])
def test_the_reach_must_be_a_finite_number_not_below_zero(bad):
    for make in (xhw.RecipeStep.track, xhw.LinkPolicy):
        with pytest.raises(xhw.ValidationError, match="max_shift_km"):
            make(max_shift_km=bad)


def test_what_it_cannot_be_combined_with():
    for make in (xhw.RecipeStep.track, xhw.LinkPolicy):
        with pytest.raises(xhw.ValidationError, match="max_gap_days=0"):
            make(max_shift_km=10, max_gap_days=1)
        make(max_shift_km=0, max_gap_days=1)
    with pytest.raises(xhw.ValidationError, match="does not use max_shift_km"):
        xhw.RecipeStep(op="fill_holes", max_cells=1, max_shift_km=10.0)


def test_only_surfaces():
    from _object_fixtures import make_line_mask, make_volume_mask
    for mask in (make_line_mask(np.ones((3, 5), bool)),
                 make_volume_mask(np.ones((3, 3, 4, 4), bool))):
        with pytest.raises(xhw.NotSupportedError, match="surface"):
            xhw.build_objects(mask, recipe=recipe(seg(), xhw.RecipeStep.track(max_shift_km=9)))
        objects = xhw.build_objects(mask, recipe=recipe(seg()))
        with pytest.raises(xhw.NotSupportedError, match="surface"):
            xhw.build_lineage(objects, policy=xhw.LinkPolicy(max_shift_km=9))


def test_files_keep_the_links_and_an_altered_one_is_refused():
    exc = draw("##......", "....##..", "....##..")
    objects, graph = build(exc, 4 * DEGREE)
    assert graph.schema_version == "0.3"
    stored = graph.to_dataset()
    again = xhw.LineageGraph.from_dataset(stored)
    assert again.dataset.equals(graph.dataset) and again.policy == graph.policy
    again.check_invariants()
    again.check_against(objects)
    field = xhw.ObjectField.from_dataset(objects.to_dataset())
    assert field.dataset.equals(objects.dataset) and field.recipe == objects.recipe
    for name in ("shift_km", "event_n_shifted_links"):
        with pytest.raises(xhw.SchemaError, match=name):
            xhw.LineageGraph.from_dataset(stored.drop_vars(name))
        with pytest.raises(xhw.SchemaError, match=name):
            xhw.LineageGraph.from_dataset(stored.set_coords(name))
    old = stored.copy()
    old.attrs["xhw_schema_version"] = "0.2"
    with pytest.raises(xhw.SchemaError, match="cannot link by distance"):
        xhw.LineageGraph.from_dataset(old)
    for name, value in (("shift_km", 9 * DEGREE), ("shift_km", float("nan")),
                        ("event_n_shifted_links", 5), ("overlap_smaller", 0.75),
                        ("event_merged_into", 2)):
        bad = stored.copy(deep=True)
        bad[name].values[0] = value
        with pytest.raises(xhw.InvariantError):
            xhw.LineageGraph.from_dataset(bad).check_invariants()


def test_a_graph_file_of_schema_02_reads_and_writes_the_same():
    _, graph = build(draw("##......", ".##....."), 0.0)
    old = graph.to_dataset().assign_attrs(xhw_schema_version="0.2")
    again = xhw.LineageGraph.from_dataset(old)
    again.check_invariants()
    assert again.schema_version == "0.2" and again.to_dataset().identical(old)


def test_missing_coordinates_in_a_patch_are_refused_and_elsewhere_do_not_matter():
    lat, lon = (np.array(c) for c in rotated_coordinates(3, 8))
    lat[2, 7] = np.nan
    exc = np.zeros((2, 3, 8), bool)
    exc[0, 0, 0], exc[1, 0, 3] = True, True
    build(exc, 9 * DEGREE, coords2d=(lat, lon))
    exc[1, 2, 7] = True
    with pytest.raises(xhw.ValidationError, match="latitude and longitude"):
        build(exc, 9 * DEGREE, coords2d=(lat, lon))


# --- monitoring and partition --------------------------------------------------------------------


def test_monitoring_continues_the_identity_and_never_rewrites_it():
    rng = np.random.default_rng(5)
    exc = rng.random((14, 8, 10)) < 0.12
    mask = make_mask(exc, **EQUATOR)
    full, graph = build(exc, 3 * DEGREE, mode="monitoring", mask=mask)
    assert len(shifted(graph)) > 3
    for stop in range(2, 14):
        objects, cut = build(exc[:stop], 3 * DEGREE, mode="monitoring")
        n = objects.dataset.sizes["object"]
        assert np.array_equal(objects.dataset.object_track.values,
                              full.dataset.object_track.values[:n])
        assert np.array_equal(cut.dataset.object_spacetime_event.values,
                              graph.dataset.object_spacetime_event.values[:n])
    with pytest.raises(xhw.NotSupportedError, match="max_shift_km"):
        build(exc, 3 * DEGREE, mode="monitoring", mask=mask, days=3, rule=QUALIFY)
    with pytest.raises(xhw.NotSupportedError, match="max_shift_km"):
        xhw.build_lineage(full, policy=xhw.LinkPolicy(max_shift_km=9, join_rule=QUALIFY,
                                                      min_duration_days=3))


@pytest.mark.parametrize("merge_rule", ["new_event", "survivor"])
def test_an_event_counts_the_links_of_the_events_it_absorbs(merge_rule):
    # two waves that jump one day and meet two days later
    exc = draw("##...........##", "...##.....##...", "...#########...")
    objects, _ = build(exc, 3 * DEGREE, mode="monitoring")
    graph = xhw.build_lineage(objects, merge_rule=merge_rule)
    graph.check_invariants()
    last = graph.dataset.object_spacetime_event.values[-1]
    assert graph.dataset.event_n_shifted_links.values[last - 1] == 2


def test_partitioned_objects_keep_the_links_by_distance():
    exc = draw("##.......##..", "##.......##..", "###########..", ".............")
    exc[3, 0, 12] = True
    mask = make_mask(exc, **EQUATOR)
    objects, _ = build(exc, 3 * DEGREE, mask=mask)
    parts = xhw.partition_merges(objects, mask)
    parts.check_invariants()
    graph = xhw.build_lineage(parts)
    graph.check_invariants()
    # the part of the right-hand wave is the nearest one to the last patch
    assert graph.dataset.event_n_shifted_links.values.tolist() == [0, 1]
    assert parts.dataset.track_duration_days.values.tolist() == [3, 4]


def test_the_catalog_of_the_graph_holds_the_joined_wave():
    definition = hobday(min_duration_days=5, max_gap_days=0)
    exc = draw(*["##......"] * 5, *["....##.."] * 5)
    mask = make_mask(exc, definition=definition, **EQUATOR)
    _, graph = build(exc, 4 * DEGREE, days=5, rule=QUALIFY, mask=mask)
    catalog = graph.to_event_catalog(mask)
    graph.check_catalog(catalog)
    assert catalog.dataset.duration_days.values.tolist() == [10]
    assert "n_shifted_links" not in catalog.dataset          # the count stays in the graph
