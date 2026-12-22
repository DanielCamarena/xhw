# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""The default recipe, the order of duration and gap of tracked objects and the filling of
holes. The expected fields are drawn by hand or come from an independent construction (a flood
fill cell by cell; two separate runs), not from the functions under test.
"""

import json

import numpy as np
import pytest
from _fixtures import hobday
from _object_fixtures import make_mask, recipe, seg
from scipy import ndimage as ndi

import xhw

pytestmark = pytest.mark.filterwarnings("ignore::xhw.XHWDataQualityWarning")

FACES = [(0, 1), (0, -1), (1, 0), (-1, 0)]
ALL = FACES + [(1, 1), (1, -1), (-1, 1), (-1, -1)]
HOBDAY = "qualify_then_join"


def field(*days):
    """(T, y, x) from drawings: # = above the threshold."""
    return np.array([[[c == "#" for c in row] for row in day.split("/")] for day in days])


def values(obj, name="processed_mask"):
    return obj.dataset[name].values


def drawn(obj, name="processed_mask", day=0):
    return "/".join("".join("#" if v else "." for v in row) for row in values(obj, name)[day])


def fill(exc, max_cells, *, rank=1, mode="retrospective", after=(), **mask):
    source = make_mask(exc, unit_measure=True, **mask)
    segment = xhw.RecipeStep.segment(footprint=xhw.Footprint.connected(rank))
    obj = xhw.build_objects(source, analysis_mode=mode, recipe=recipe(
        segment, xhw.RecipeStep.fill_holes(max_cells=max_cells), *after))
    obj.check_invariants()
    obj.check_against(source)
    return obj


def bars(pattern, width=2):
    """One 2 x `width` object, present on the days marked 1."""
    exc = np.zeros((len(pattern), 2, width), bool)
    exc[[c == "1" for c in pattern]] = True
    return exc


def tracked(exc, rule, *, days=5, gap=2, mode="retrospective"):
    mask = make_mask(exc, unit_measure=True)
    obj = xhw.build_objects(mask, analysis_mode=mode, recipe=recipe(seg(), xhw.RecipeStep.track(
        min_duration_days=days, max_gap_days=gap, join_rule=rule)))
    obj.check_invariants()
    obj.check_against(mask)
    return obj


def present(obj):
    return "".join("1" if day.any() else "0" for day in values(obj))


# --- default ----------------------------------------------------------------------------------


def test_the_default_keeps_whole_patches_of_each_day_whatever_the_persistence_of_the_mask():
    # a 2 x 2 patch that moves one cell per day: no cell lasts more than 2 days
    exc = np.zeros((6, 4, 9), bool)
    for t in range(6):
        exc[t, 1:3, t:t + 2] = True
    mask = make_mask(exc, unit_measure=True, definition=hobday())       # 5 days, gaps of 2
    obj = xhw.build_objects(mask)
    assert np.array_equal(values(obj), exc) and (obj.dataset.object_cells == 4).all()
    # the per-cell persistence of the former default removes it
    former = xhw.build_objects(mask, recipe=recipe(xhw.RecipeStep.segment(),
                                                   xhw.RecipeStep.persist()))
    assert not values(former).any()
    # and the duration of the object keeps it
    by_object = xhw.build_objects(mask, recipe=recipe(
        xhw.RecipeStep.segment(), xhw.RecipeStep.track(min_duration_days=5)))
    assert np.array_equal(values(by_object), exc)


@pytest.mark.parametrize("steps", [
    (xhw.RecipeStep.segment(),),
    (xhw.RecipeStep.segment(), xhw.RecipeStep.fill_holes(max_cells=3)),
    (xhw.RecipeStep.segment(), xhw.RecipeStep.track(min_duration_days=2, max_gap_days=1)),
])
@pytest.mark.parametrize("layer", ["exceedance", "event_membership"])
def test_the_minimum_area_holds_in_the_result_of_the_documented_recipes(layer, steps):
    rng = np.random.default_rng(3)
    exc = rng.random((12, 14, 14)) < 0.55
    mask = make_mask(exc, unit_measure=True)
    obj = xhw.build_objects(mask, recipe=recipe(*steps, layer=layer))
    for day in values(obj):
        labels, n = ndi.label(day)
        assert n == 0 or np.bincount(labels.ravel())[1:].min() >= 4


# --- order of duration and gap -----------------------------------------------------------------


@pytest.mark.parametrize("pattern, joined, qualified", [
    ("1110111", "1110111", "0000000"),
    ("1110011111", "1110011111", "0000011111"),
    ("111110111", "111110111", "111110000"),
    ("11111011111", "11111011111", "11111011111"),
    ("111110001111100", "111110001111100", "111110001111100"),        # 3 empty days: 2 objects
])
def test_the_join_rule_decides_whether_short_runs_can_be_joined(pattern, joined, qualified):
    exc = bars(pattern)
    assert present(tracked(exc, "join_then_qualify")) == joined
    assert present(tracked(exc, None)) == joined                       # the default
    assert present(tracked(exc, HOBDAY)) == qualified


def test_two_qualified_runs_make_one_track_that_records_the_bridge():
    ds = tracked(bars("11111011111"), HOBDAY).dataset
    assert ds.track_duration_days.values.tolist() == [11]
    assert ds.track_bridged_days.values.tolist() == [1]


def test_the_join_rule_changes_nothing_without_gaps():
    rng = np.random.default_rng(5)
    exc = rng.random((20, 6, 6)) < 0.5
    a, b = (tracked(exc, rule, days=3, gap=0) for rule in ("join_then_qualify", HOBDAY))
    assert np.array_equal(values(a, "track_id"), values(b, "track_id"))


def partition(ids):
    """Membership of the marked cells, independent of the numbers used."""
    _, first, inverse = np.unique(ids[ids > 0], return_index=True, return_inverse=True)
    return first[inverse]


def moving_patches(seed):
    rng = np.random.default_rng(seed)
    exc = np.zeros((40, 8, 8), bool)
    for _ in range(14):
        start, length = rng.integers(0, 36), rng.integers(1, 9)
        y, x = rng.integers(0, 6, 2)
        for t in range(start, min(40, start + length)):
            exc[t, y:y + 3, x:x + 3] = True
            x = int(np.clip(x + rng.integers(-1, 2), 0, 5))
    return exc


@pytest.mark.parametrize("seed", range(12))
def test_hobday_order_equals_dropping_the_short_runs_first_and_joining_the_rest(seed):
    exc = moving_patches(seed)
    direct = tracked(exc, HOBDAY, days=4, gap=2)
    long_runs = values(tracked(exc, None, days=4, gap=0))              # first run: qualify
    second = tracked(long_runs, None, days=1, gap=2)                   # second run: join
    assert np.array_equal(values(direct), long_runs)
    assert np.array_equal(partition(values(direct, "track_id")),
                          partition(values(second, "track_id")))
    # the genealogy, which sees every patch, forms the same events
    graph = xhw.build_lineage(direct)
    graph.check_invariants()
    graph.check_against(direct)
    ds = graph.dataset
    event = ds.object_spacetime_event.values
    keep = ds.event_qualified.values[event - 1]
    track = direct.dataset.object_track.values
    assert np.array_equal(keep, track > 0)
    assert np.array_equal(partition(np.where(keep, event, 0)), partition(track))


def test_the_seeds_exercise_the_difference_between_the_two_orders():
    fields = [moving_patches(seed) for seed in range(12)]
    differ = [not np.array_equal(values(tracked(f, None, days=4)), values(tracked(f, HOBDAY,
                                                                                  days=4)))
              for f in fields]
    bridged = [tracked(f, HOBDAY, days=4).dataset.track_bridged_days.values.any() for f in fields]
    assert any(differ) and any(bridged)


def test_hobday_order_across_gaps_is_refused_in_monitoring():
    exc = bars("11111011111")
    with pytest.raises(xhw.NotSupportedError, match="monitoring"):
        tracked(exc, HOBDAY, mode="monitoring")
    assert present(tracked(exc, HOBDAY, gap=0, mode="monitoring")) == "11111011111"
    live = tracked(exc, None, gap=0, mode="monitoring")
    policy = xhw.LinkPolicy(max_gap_days=2, join_rule=HOBDAY, min_duration_days=5)
    with pytest.raises(xhw.NotSupportedError, match="monitoring"):
        xhw.build_lineage(live, policy=policy)



def test_the_readers_refuse_hobday_order_across_gaps_in_monitoring():
    live = tracked(bars("11111011111"), None, mode="monitoring")
    ds = live.to_dataset()
    changed = xhw.SpatialRecipe(input_layer="exceedance", steps=(
        seg(), xhw.RecipeStep.track(min_duration_days=5, max_gap_days=2, join_rule=HOBDAY)))
    ds.attrs.update(xhw_recipe=changed.to_json(), recipe_id=changed.spec_id)
    with pytest.raises(xhw.NotSupportedError, match="monitoring"):
        xhw.ObjectField.from_dataset(ds)
    ds = xhw.build_lineage(live).to_dataset()
    policy = xhw.LinkPolicy.from_track(changed.steps[-1])
    ds.attrs.update(xhw_policy=policy.to_json(), policy_id=policy.spec_id)
    with pytest.raises(xhw.NotSupportedError, match="monitoring"):
        xhw.LineageGraph.from_dataset(ds)


def test_a_graph_whose_bridge_joins_a_short_run_is_refused():
    graph = xhw.build_lineage(tracked(bars("1110011111"), None))
    ds = graph.to_dataset()
    policy = json.loads(ds.attrs["xhw_policy"])
    policy["fields"].update(join_rule=HOBDAY, min_duration_days=5)
    changed = xhw.LinkPolicy.from_dict(policy)
    ds.attrs.update(xhw_policy=changed.to_json(), policy_id=changed.spec_id)
    with pytest.raises(xhw.InvariantError, match="shorter than the minimum duration"):
        xhw.LineageGraph.from_dataset(ds).check_invariants()


def test_join_rule_of_a_track_step_round_trips_and_keeps_the_identifier_of_the_default():
    plain = xhw.RecipeStep.track(min_duration_days=5, max_gap_days=2)
    explicit = xhw.RecipeStep.track(min_duration_days=5, max_gap_days=2,
                                    join_rule="join_then_qualify")
    other = xhw.RecipeStep.track(min_duration_days=5, max_gap_days=2, join_rule=HOBDAY)
    assert explicit == plain and explicit.join_rule is None
    assert plain.rule("join_rule") == "join_then_qualify" and other.rule("join_rule") == HOBDAY
    assert other.spec_id != plain.spec_id
    assert xhw.RecipeStep.from_json(other.to_json()) == other
    policy = xhw.LinkPolicy.from_track(other)
    assert (policy.join_rule, policy.min_duration_days) == (HOBDAY, 5)
    assert xhw.LinkPolicy.from_json(policy.to_json()) == policy
    assert xhw.LinkPolicy.from_track(plain) == xhw.LinkPolicy(max_gap_days=2)
    with pytest.raises(xhw.ValidationError, match="min_duration_days"):
        xhw.LinkPolicy(min_duration_days=5)


def test_identifiers_of_policies_and_steps_written_before_the_new_fields():
    # payload of the previous schema, without the new fields
    from xhw._schema import canonical_json
    fields = {"measure": "overlap_smaller", "threshold": 0.0, "max_gap_days": 2,
              "dominance_measure": "overlap_smaller", "tie_rule": "lowest_id"}
    import hashlib
    payload = {"type": "LinkPolicy", "schema_major": 0, "fields": fields}
    expected = "sha256:" + hashlib.sha256(canonical_json(payload).encode()).hexdigest()
    assert xhw.LinkPolicy(max_gap_days=2).spec_id == expected
    old = {"type": "LinkPolicy", "schema_version": "0.1", "fields": fields}
    assert xhw.LinkPolicy.from_dict(old) == xhw.LinkPolicy(max_gap_days=2)



def test_partition_recomputes_the_duration_of_the_parts():
    # one object of 5 days whose two parts last 3 and 4: the patches stay, the tracks do not
    exc = field("##....", "##..##", "######", "....##", "....##")
    mask = make_mask(exc, unit_measure=True)
    obj = xhw.build_objects(mask, recipe=recipe(seg(), xhw.RecipeStep.track(min_duration_days=5)))
    parts = xhw.partition_merges(obj, mask)
    parts.check_invariants()
    parts.check_against(mask)
    assert np.array_equal(values(obj), exc) and np.array_equal(values(parts, "label") > 0, exc)
    assert parts.dataset.sizes["track"] == 0 and not values(parts).any()


# --- holes --------------------------------------------------------------------------------------


@pytest.mark.parametrize("before, max_cells, after", [
    # a hole of one cell, and the limit of the size
    (".....#####.../.....##.##.../.....#####...", 1, ".....#####.../.....#####.../.....#####..."),
    ("........./.######../.##..##../.######../.........", 1,
     "........./.######../.##..##../.######../........."),
    ("........./.######../.##..##../.######../.........", 2,
     "........./.######../.######../.######../........."),
    # two patches one cell apart, and an open bay: not holes
    (".......-.##.##.-.##.##.-.......", 9, ".......-.##.##.-.##.##.-......."),
    (".......-.#####.-.##.##.-.##.##.-.......", 9, ".......-.#####.-.##.##.-.##.##.-......."),
    # another patch inside the ring: filling it would join both
    ("########-#......#-#.####.#-#......#-########", 99,
     "########-#......#-#.####.#-#......#-########"),
    # the hole reaches the edge of the grid
    ("##.##-##.##-#####", 9, "##.##-##.##-#####"),
])
def test_only_what_one_patch_encloses_is_filled(before, max_cells, after):
    exc = field(before.replace("-", "/"))
    obj = fill(exc, max_cells)
    assert drawn(obj) == after.replace("-", "/")
    assert np.array_equal(values(obj, "added"), values(obj) & ~exc)
    assert not values(obj, "removed").any()


def test_a_hole_with_land_or_missing_cells_is_left():
    exc = field("......./.#####./.#..##./.#####./.......")
    assert values(fill(exc, 5))[0, 2, 1:6].all()
    land = np.ones(exc.shape[1:], bool)
    land[2, 2] = False
    assert drawn(fill(exc, 5, domain=land)) == "......./.#####./.#..##./.#####./......."



@pytest.mark.parametrize("rank", [1, 2])
@pytest.mark.parametrize("corner", [(1, 1), (1, 3), (3, 1), (3, 3)])
def test_a_corner_of_land_keeps_the_hole_open(rank, corner):
    exc = field("...../.###./.#.#./.###./.....")
    assert values(fill(exc, 1, rank=rank))[0, 2, 2]
    land = np.ones(exc.shape[1:], bool)
    land[corner] = False
    assert not values(fill(exc, 1, rank=rank, domain=land))[0, 2, 2]


def test_a_diagonal_opening_leaves_the_hole_open_only_with_four_neighbours():
    # the corner of the ring is missing: closed for 8 neighbours, open for 4
    exc = field("....../..###./.#..#./.####./......")
    assert not values(fill(exc, 5), "added").any()
    assert int(values(fill(exc, 5, rank=2), "added").sum()) == 2


def test_a_small_patch_dropped_by_the_segment_counts_as_background():
    exc = field("#####/#...#/#.#.#/#...#/#####")
    obj = fill(exc, 9)
    assert values(obj).all() and int(values(obj, "added").sum()) == 8


def flood_fill(day, valid, rank, max_cells):
    """Reference: visit every background group cell by cell."""
    near, across = (ALL, FACES) if rank == 2 else (FACES, ALL)
    ny, nx = day.shape
    label = ndi.label(day, np.ones((3, 3)) if rank == 2 else None)[0]
    out, seen = day.copy(), day.copy()
    for y0, x0 in zip(*np.nonzero(~day)):
        if seen[y0, x0]:
            continue
        group, stack, closed, owners = [], [(y0, x0)], True, set()
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            group.append((y, x))
            closed &= 0 < y < ny - 1 and 0 < x < nx - 1
            closed = closed and bool(valid[y - 1:y + 2, x - 1:x + 2].all())
            for dy, dx in near:
                if 0 <= y + dy < ny and 0 <= x + dx < nx and day[y + dy, x + dx]:
                    owners.add(int(label[y + dy, x + dx]))
            for dy, dx in across:
                a, b = y + dy, x + dx
                if 0 <= a < ny and 0 <= b < nx and not seen[a, b]:
                    seen[a, b] = True
                    stack.append((a, b))
        if closed and len(owners) == 1 and len(group) <= max_cells:
            for cell in group:
                out[cell] = True
    return out


@pytest.mark.parametrize("rank", [1, 2])
@pytest.mark.parametrize("max_cells", [1, 4, 50])
def test_random_fields_match_a_flood_fill_and_keep_the_patches(rank, max_cells):
    rng = np.random.default_rng(10 * rank + max_cells)
    level = rng.uniform(0.45 if rank == 2 else 0.6, 0.9, 60)[:, None, None]
    exc = rng.random((60, 12, 14)) < level
    domain = rng.random((12, 14)) > 0.03
    mask = make_mask(exc, unit_measure=True, domain=domain)
    segment = xhw.RecipeStep.segment(footprint=xhw.Footprint.connected(rank))
    before = xhw.build_objects(mask, recipe=recipe(segment))
    after = fill(exc, max_cells, rank=rank, domain=domain)
    expected = np.array([flood_fill(d, domain, rank, max_cells) for d in values(before)])
    assert np.array_equal(values(after), expected)
    assert values(after, "added").any()
    # the same patches with the same numbers, plus the filled cells
    inside = values(before)
    assert np.array_equal(values(before, "label")[inside], values(after, "label")[inside])
    assert before.dataset.sizes["object"] == after.dataset.sizes["object"]
    structure = np.ones((3, 3)) if rank == 2 else None
    for day, label in zip(values(after), values(after, "label")):
        assert ndi.label(day, structure)[1] == label.max()


@pytest.mark.parametrize("rank", [1, 2])
def test_a_periodic_longitude_has_no_edge(rank):
    exc = field("............/...#####..../...#...#..../...#####..../............")
    for shift in range(12):
        obj = fill(np.roll(exc, shift, axis=2), 3, rank=rank, periodic=True)
        assert int(values(obj, "added").sum()) == 3, shift
        flat = fill(np.roll(exc, shift, axis=2), 3, rank=rank)
        assert (int(values(flat, "added").sum()) == 3) == (shift <= 4 or shift >= 9), shift


def test_filling_works_day_by_day_and_therefore_in_monitoring():
    ring = "......./.#####./.##.##./.#####./......."
    exc = field(ring, ring, ring)
    track = xhw.RecipeStep.track(min_duration_days=3)
    whole = fill(exc, 1, mode="monitoring", after=(track,))
    first = fill(exc[:1], 1, mode="monitoring", after=(track,))
    assert np.array_equal(values(whole, "label")[:1], values(first, "label"))
    assert whole.final_after_days == 0
    assert whole.dataset.object_cells.values.tolist() == [15, 15, 15]


def test_where_fill_holes_can_go():
    step = xhw.RecipeStep.fill_holes(max_cells=4)
    assert xhw.RecipeStep.from_json(step.to_json()) == step
    for bad in (0, -1, 1.5, True, None):
        with pytest.raises(xhw.ValidationError, match="max_cells"):
            xhw.RecipeStep.fill_holes(max_cells=bad)
    with pytest.raises(TypeError):
        xhw.RecipeStep.fill_holes()                                    # no default size
    with pytest.raises(xhw.ValidationError, match="does not use max_cells"):
        xhw.RecipeStep(op="persist", max_cells=4)
    for steps in ((step,), (step, seg()), (seg(), xhw.RecipeStep.persist(), step)):
        with pytest.raises(xhw.ValidationError, match="directly follow a segment"):
            recipe(*steps)
    mask = make_mask(np.ones((1, 5, 5), bool), unit_measure=True)
    radius = xhw.RecipeStep.segment(footprint=xhw.Footprint.disc(200.0))
    with pytest.raises(xhw.NotSupportedError, match="connectivity"):
        xhw.build_objects(mask, recipe=recipe(radius, step))
