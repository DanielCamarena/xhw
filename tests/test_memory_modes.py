# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""The maps of the objects and of the genealogy in memory or in temporary files.

The result is the same whatever the blocks of days, the chunks of the mask and the place of the
maps. The calls warn or stop before computing. The temporary files go away by themselves. No other
array of the size of the maps is made.
"""

import errno
import gc
import io
import os
import shutil
import subprocess
import sys
import tracemalloc
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from _fixtures import hobday
from _lineage_fixtures import with_missing
from _object_fixtures import make_line_mask, make_mask, make_volume_mask, recipe, seg
from scipy import ndimage as ndi

import xhw
from xhw import _maps, _track

da = pytest.importorskip("dask.array")  # dask is in the `dev` extra; a skip here is a setup error
dask = pytest.importorskip("dask")

pytestmark = pytest.mark.filterwarnings("ignore::xhw.XHWDataQualityWarning")

STEP = xhw.RecipeStep
EACH = 12           # bytes per cell and day of the maps of objects with tracks


def noise(seed, shape, share=0.3, smooth=1.0):
    """Patches of random shapes that last several days, merge and split."""
    x = ndi.gaussian_filter(np.random.default_rng(seed).normal(size=shape), smooth, mode="wrap")
    return x > np.quantile(x, 1.0 - share)


def chunked(mask, **chunks):
    """The same mask with its variables as Dask arrays."""
    ds = mask.dataset
    lazy = {name: v.chunk({d: n for d, n in chunks.items() if d in v.dims})
            for name, v in ds.data_vars.items()}
    return xhw.XMask.from_dataset(ds.assign(lazy), grid=mask.grid, definition=mask.definition,
                                  baseline=mask.baseline, provenance=mask.provenance)


def with_gaps(shape, seed):
    """A field of patches whose cells miss a day now and then, for the rules with gaps."""
    lost = np.random.default_rng(seed + 100).random(shape) < 0.15
    return noise(seed, shape, 0.35) & ~lost


def missing_days(exc):
    """The mask of `exc` without data on some cells and days, which count as no exceedance."""
    mask = make_mask(exc, definition=hobday(min_duration_days=2, max_gap_days=1,
                                            missing_policy="as_non_exceedance"))
    cells = np.argwhere(np.random.default_rng(5).random(exc.shape) < 0.05)
    return with_missing(mask, cells.tolist())


SHAPE = (47, 7, 9)
PERSIST = STEP.persist(min_duration_days=3, max_gap_days=2)
CROSS = xhw.Footprint.connected(1)
#: name: mask, recipe (None: the default one), analysis mode, whether merges are partitioned
CASES = {
    "default recipe": (lambda: make_mask(noise(0, SHAPE)), None, "retrospective", True),
    "tracks with gaps, periodic, holes": (
        lambda: make_mask(with_gaps(SHAPE, 1), periodic=True),
        recipe(seg(2), STEP.fill_holes(max_cells=2),
               STEP.track(min_overlap=0.2, max_gap_days=2, min_duration_days=3)),
        "retrospective", True),
    "duration before the gap, from the events": (
        lambda: make_mask(noise(2, SHAPE), mem=noise(2, SHAPE, 0.4)),
        recipe(seg(), STEP.track(max_gap_days=2, min_duration_days=3,
                                 join_rule="qualify_then_join"), layer="event_membership"),
        "retrospective", False),
    "links by distance": (
        lambda: make_mask(noise(3, SHAPE, 0.12, 0.8)),
        recipe(seg(), STEP.track(min_duration_days=2, max_shift_km=250.0)),
        "retrospective", False),
    "persistence, missing days, patches": (
        lambda: missing_days(with_gaps(SHAPE, 4)),
        recipe(STEP.persist(), seg(), STEP.track()), "retrospective", False),
    "patches cut by a later persistence": (
        lambda: make_mask(with_gaps(SHAPE, 5)),
        recipe(seg(), PERSIST), "retrospective", False),
    "two persistences and a percentile": (
        lambda: make_mask(with_gaps(SHAPE, 6)),
        recipe(PERSIST, STEP.morph("close", CROSS),
               seg(1, xhw.MinArea(kind="percentile", value=40)),
               STEP.persist(min_duration_days=2, max_gap_days=0), seg(1), STEP.track()),
        "retrospective", False),
    "no patches": (
        lambda: make_mask(with_gaps(SHAPE, 7)),
        recipe(STEP.morph("open", CROSS), PERSIST), "retrospective", False),
    "monitoring": (
        lambda: make_mask(with_gaps(SHAPE, 8)),
        recipe(seg(), STEP.track(max_gap_days=1, min_duration_days=3)), "monitoring", False),
    "monitoring, new identities": (
        lambda: make_mask(noise(9, SHAPE)),
        recipe(seg(), STEP.track(branch_rule="terminate_and_create", tie_rule="largest_area")),
        "monitoring", True),
    "line": (
        lambda: make_line_mask(noise(10, (47, 25)), length=np.linspace(500.0, 1500.0, 25)),
        recipe(seg(), STEP.track(min_duration_days=2)), "retrospective", True),
    "volume": (
        lambda: make_volume_mask(noise(11, (47, 3, 6, 7), 0.25), periodic=True),
        recipe(seg(1, xhw.MinArea(kind="cells", value=2)),
               STEP.track(max_gap_days=1, min_duration_days=2)), "retrospective", True),
}
#: days of a block, cell-days evaluated at once, chunks of the mask, maps in files
VARIANTS = {
    "blocks of one day": (1, 40, None, False),
    "blocks of three days, chunks of days": (3, 200, {"time": 4}, False),
    "one day, chunks of cells and days": (1, 150, {"time": 11, "x": 4, "along": 7}, True),
    "seven days, chunks with every day": (7, 10**9, {"time": -1, "y": 3, "along": 10}, True),
    "one block in files": (10**6, 10**9, None, True),
}


def results(mask, rule, mode, partition, folder=None):
    """Everything xHW derives from one mask, checked and as datasets."""
    where = {} if folder is None else {"scratch_dir": folder}
    objects = xhw.build_objects(mask, recipe=rule, analysis_mode=mode, **where)
    objects.check_invariants()
    objects.check_against(mask)
    out = {"objects": objects.dataset}
    steps = [objects.provenance.steps]
    if objects.has_label:
        assert objects.dataset.sizes["object"] > 20
        field = mask.intensity()
        graph = xhw.build_lineage(objects, field=field, **where)
        graph.check_invariants()
        graph.check_against(objects, **where)
        steps.append(graph.provenance.steps)
        largest = int(np.argmax(graph.dataset["event_footprint"].values)) + 1
        out |= {"lineage": graph.dataset,
                "maps": graph.maps(objects, spacetime_event=largest, field=field)}
    if partition:
        split = xhw.partition_merges(objects, mask, **where)
        split.check_against(mask)
        assert split.dataset.sizes["object"] > objects.dataset.sizes["object"]
        steps.append(split.provenance.steps)
        out |= {"partition": split.dataset, "its lineage": xhw.build_lineage(split).dataset}
    return out, steps


@pytest.fixture(scope="module")
def reference():
    """The results with one block, arrays and memory, made once per case."""
    made = {}

    def get(case):
        if case not in made:
            factory, *rest = CASES[case]
            mask = factory()
            made[case] = mask, results(mask, *rest)
        return made[case]

    return get


def set_blocks(monkeypatch, days, request=10**9):
    monkeypatch.setattr(_maps, "_BLOCK_CELLS", 1)
    monkeypatch.setattr(_maps, "_BLOCK_DAYS", days)
    monkeypatch.setattr(_maps, "_REQUEST_CELLS", request)


# --- the same result ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("case", CASES)
def test_same_result(case, variant, reference, monkeypatch, tmp_path):
    days, request, chunks, files = VARIANTS[variant]
    mask, (expected, steps) = reference(case)
    set_blocks(monkeypatch, days, request)
    if chunks is not None:
        mask = chunked(mask, **chunks)
    found, found_steps = results(mask, *CASES[case][1:], folder=tmp_path if files else None)
    assert list(found) == list(expected)
    for name, ds in expected.items():
        assert found[name].identical(ds), name
        assert all(found[name][v].dtype == ds[v].dtype for v in ds.variables), name
    assert found_steps == steps                       # neither the mode nor the folder is stored


@pytest.mark.parametrize("integer", [np.uint8, np.uint64, np.int64])
def test_parameters_may_be_numpy_integers(integer, monkeypatch):
    set_blocks(monkeypatch, 3)
    mask = make_mask(with_gaps(SHAPE, 9))
    a, b = (xhw.build_objects(mask, recipe=recipe(
        STEP.persist(min_duration_days=kind(3), max_gap_days=kind(1)), seg(),
        STEP.track(min_duration_days=kind(2), max_gap_days=kind(1)))) for kind in (int, integer))
    assert a.dataset.sizes["object"] > 5
    for name in a.dataset.variables:
        assert a.dataset[name].identical(b.dataset[name]), name


def test_events_that_cross_the_blocks_are_one(monkeypatch):
    """One patch on every day: one track and one event, counted by hand."""
    exc = np.zeros((10, 3, 4), bool)
    exc[:, 1, 1:3] = True
    mask = make_mask(exc, unit_measure=True)
    set_blocks(monkeypatch, 3)
    objects = xhw.build_objects(mask, recipe=recipe(seg(), STEP.track(min_duration_days=10)))
    graph = xhw.build_lineage(objects)
    assert objects.dataset["track_duration_days"].values.tolist() == [10]
    assert objects.dataset["track_area_days"].values.tolist() == [20.0]
    assert objects.dataset["object_label"].values.tolist() == [1] * 10
    assert graph.dataset["event_duration_days"].values.tolist() == [10]
    assert graph.dataset["event_footprint"].values.tolist() == [2.0]
    assert np.array_equal(objects.dataset["processed_mask"].values, exc)


# --- how the mask is read ----------------------------------------------------------------------


@pytest.mark.parametrize("request_cells", [1, 500, 10**9])
@pytest.mark.parametrize("chunks", [{"time": 5}, {"time": 20, "x": 2}, {"time": -1, "y": 3}])
def test_the_mask_is_evaluated_once(chunks, request_cells, monkeypatch):
    """Every chunk that the recipe needs, once, also with a halo and a pass for the percentile."""
    mask = chunked(missing_days(with_gaps(SHAPE, 4)), **chunks)
    counts = Counter()

    def counting(name):
        def seen(values, block_info=None):
            counts[name, block_info[0]["chunk-location"]] += 1
            return values
        return seen

    ds = mask.dataset
    for name in ("valid", "exceedance", "event_membership", "invalid_reason", "temperature"):
        x = ds[name].data
        ds[name] = (ds[name].dims, x.map_blocks(counting(name), dtype=x.dtype, meta=x._meta),
                    ds[name].attrs)
    counted = xhw.XMask.from_dataset(ds, grid=mask.grid, definition=mask.definition,
                                     baseline=mask.baseline, provenance=mask.provenance)
    set_blocks(monkeypatch, 3, request_cells)
    objects = xhw.build_objects(counted, recipe=recipe(
        STEP.persist(), seg(1, xhw.MinArea(kind="percentile", value=30)), STEP.track()))
    needed = {"valid", "exceedance", "invalid_reason"}
    assert {name for name, _ in counts} == needed
    assert set(counts.values()) == {1}
    assert len(counts) == len(needed) * ds["valid"].data.npartitions
    counts.clear()
    objects.check_against(counted)
    assert set(counts.values()) == {1} and {name for name, _ in counts} == {"valid", "exceedance"}


@pytest.mark.parametrize("request_cells", [1, 7, 60, 300, 10**9])
@pytest.mark.parametrize("chunks", [((9,), (4,), (5,)), ((2, 3, 4), (4,), (5,)),
                                    ((1,) * 9, (1, 3), (2, 2, 1)), ((9,), (2, 2), (4, 1))])
def test_pieces_cover_every_cell_and_day_once(chunks, request_cells, monkeypatch):
    values = np.arange(9 * 4 * 5).reshape(9, 4, 5)
    set_blocks(monkeypatch, 2, request_cells)
    lazy = xr.Variable(("t", "y", "x"), da.from_array(values, chunks=chunks))
    seen = np.zeros(values.shape, int)
    for cut, v in _maps.pieces({"lazy": lazy, "array": xr.Variable(lazy.dims, values)}):
        assert v["lazy"].shape[0] <= 2                          # never more than a block of days
        assert np.array_equal(v["lazy"], values[cut]) and np.array_equal(v["array"], values[cut])
        seen[cut] += 1
    assert np.all(seen == 1)
    for request in _maps._requests(chunks, request_cells):      # what is in memory at once
        cells = [np.prod([s.stop - s.start for s in cut]) for cut in request]
        assert sum(cells) <= request_cells or len(cells) == 1 and (
            cells[0] <= max(chunks[0]) * max(chunks[1]) * max(chunks[2]))


OTHER_CHUNKS = {"one chunk": ((9,), 4, 5), "chunks of whole ones": ((4, 5), 4, 5),
                "crossed": ((9,), 1, 5)}


@pytest.mark.parametrize("request_cells", [1, 60, 10**9])
@pytest.mark.parametrize("other", OTHER_CHUNKS)
def test_layers_with_different_chunks(other, request_cells, monkeypatch):
    """No chunk of any layer is computed twice, unless their edges cross and all of them do not
    fit at once."""
    set_blocks(monkeypatch, 2, request_cells)
    values = np.arange(9 * 4 * 5).reshape(9, 4, 5)
    computed = {name: Counter() for name in "ab"}

    def layer(name, chunks):
        def note(x, block_info=None):
            computed[name][block_info[0]["chunk-location"]] += 1
            return x

        return xr.Variable(("t", "y", "x"), da.from_array(values, chunks=chunks).map_blocks(
            note, dtype=int, meta=np.zeros((0, 0, 0), int)))

    layers = {"a": layer("a", ((2, 2, 2, 3), 4, 5)), "b": layer("b", OTHER_CHUNKS[other])}
    seen = np.zeros(values.shape, int)
    for cut, v in _maps.pieces(layers):
        assert np.array_equal(v["a"], values[cut]) and np.array_equal(v["b"], values[cut])
        seen[cut] += 1
    assert np.all(seen == 1)
    assert set(computed["a"].values()) == {1} and len(computed["a"]) == 4
    assert set(computed["b"].values()) == {4 if other == "crossed" and request_cells < 180 else 1}


def test_a_field_with_its_axes_moved_is_not_copied_whole(monkeypatch):
    set_blocks(monkeypatch, 5)
    values = np.random.default_rng(0).random((200, 20, 10, 25)).swapaxes(1, 2)      # 8 MB
    days = _maps.Days(xr.Variable(("t", "z", "y", "x"), values), 200)
    expected = values.reshape(200, 200, 25)
    tracemalloc.start()
    try:
        assert all(np.array_equal(v, expected[a:a + 5]) for a, v in days.blocks())
        assert all(np.array_equal(days[t], expected[t]) for t in range(200))
        assert tracemalloc.get_traced_memory()[1] < values.nbytes / 10
    finally:
        tracemalloc.stop()


def test_days_of_a_lazy_field_are_read_by_ranges(monkeypatch):
    set_blocks(monkeypatch, 2, 3 * 20)
    values = np.arange(9.0 * 20).reshape(9, 4, 5)
    computed = Counter()

    def seen(x, block_info=None):
        computed[block_info[0]["chunk-location"][0]] += 1
        return x

    data = da.from_array(values, chunks=((1, 2, 3, 3), 4, 5)).map_blocks(
        seen, dtype=float, meta=np.zeros((0, 0, 0)))
    days = _maps.Days(xr.Variable(("t", "y", "x"), data), 4)
    assert all(np.array_equal(days[t], values[t]) for t in range(9))
    assert computed == {0: 1, 1: 1, 2: 1, 3: 1}
    assert np.array_equal(np.concatenate([v for _, v in days.blocks()]), values)


# --- a saved result ----------------------------------------------------------------------------


@pytest.fixture
def saved(tmp_path):
    mask = make_mask(noise(20, (40, 8, 9)))
    objects = xhw.build_objects(mask, recipe=recipe(seg(), STEP.track(min_duration_days=2)))
    path = tmp_path / "objects.nc"
    maps = ("label", "track_id", "valid", "processed_mask", "added", "removed")
    objects.to_dataset().to_netcdf(path, engine="h5netcdf", encoding={
        name: {"zlib": True, "chunksizes": (7, 8, 9)} for name in maps})
    return mask, objects, path, maps


@pytest.mark.parametrize("chunks", [{}, {"time": 9}])
def test_the_maps_of_a_file_opened_with_chunks_stay_there(saved, chunks):
    """They are read by blocks when they are needed, also after the file is closed."""
    mask, objects, path, maps = saved
    expected = xhw.build_lineage(objects, field=mask.intensity())
    with xr.open_dataset(path, engine="h5netcdf", chunks=chunks) as ds:
        opened = xhw.ObjectField.from_dataset(ds)
    assert not any(_maps.in_memory(opened.dataset[name].variable) for name in maps)
    opened.check_invariants()
    opened.check_against(mask)
    graph = xhw.build_lineage(opened, field=mask.intensity())
    assert graph.dataset.identical(expected.dataset)
    expected.check_against(opened)
    assert not any(_maps.in_memory(opened.dataset[name].variable) for name in maps)
    split = xhw.partition_merges(opened, mask)
    assert split.dataset.identical(xhw.partition_merges(objects, mask).dataset)
    assert opened.to_dataset().load().identical(objects.to_dataset())


@pytest.mark.parametrize("copy", [False, True])
def test_the_maps_of_a_file_opened_without_chunks_are_read_now(saved, copy):
    """The result does not change if the file is then replaced or deleted."""
    mask, objects, path, maps = saved
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        opened = xhw.ObjectField.from_dataset(ds, copy=copy)
    xhw.build_objects(mask).to_dataset().to_netcdf(path, engine="h5netcdf")
    assert opened.to_dataset().identical(objects.to_dataset())
    path.unlink()
    assert all(_maps.in_memory(opened.dataset[name].variable) for name in maps)


# --- the warning, the limit and the folder -----------------------------------------------------


def test_exact_four_gibibytes():
    """358 million cell-days with tracks: at 4 GiB there is no warning, one byte more warns."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _maps.open_store(4 * 2**30, None, None)
        _maps.open_store(9 * 2**30, None, 9 * 2**30)           # a limit silences the warning
    with pytest.warns(UserWarning, match=r"^the maps of this result take 4\.0 GiB of memory\. If "
                      r"they do not fit, pass scratch_dir, a folder with 4\.0 GiB free\. To "
                      r"silence this warning, pass max_working_bytes \(at least 4294967297\)\.$"):
        _maps.open_store(4 * 2**30 + 1, None, None)
    with pytest.raises(MemoryError, match=r"^The maps of this result take 9\.0 GiB and "
                       r"max_working_bytes allows 4\.0 GiB\. Either raise max_working_bytes "
                       r"\(at least 9663676416\) or pass scratch_dir, a folder with 9\.0 GiB "
                       r"free\.$"):
        _maps.open_store(9 * 2**30, None, 4 * 2**30)


@pytest.fixture
def calls(saved):
    """The four functions on a lazy mask and on objects whose maps are lazy:
    ``name: (function, bytes of new maps)``."""
    mask, objects, _, maps = saved
    size = mask.dataset["valid"].size
    ds = objects.to_dataset()
    opened = xhw.ObjectField.from_dataset(
        ds.assign({name: ds[name].chunk({"time": 8}) for name in maps}))
    graph = xhw.build_lineage(objects)
    lazy = chunked(mask, time=8)
    rule = objects.recipe
    segment = recipe(seg())
    persist = recipe(PERSIST)
    field = mask.intensity()
    long = field.copy(data=da.from_array(field.values, chunks=-1))     # a field to be read whole
    return {
        "build_objects": (lambda **kw: xhw.build_objects(lazy, recipe=rule, **kw), EACH * size),
        "build_objects, no tracks": (
            lambda **kw: xhw.build_objects(lazy, recipe=segment, **kw), 8 * size),
        "build_objects, no patches": (
            lambda **kw: xhw.build_objects(lazy, recipe=persist, **kw), 4 * size),
        "partition_merges": (lambda **kw: xhw.partition_merges(objects, lazy, **kw), EACH * size),
        "build_lineage": (lambda **kw: xhw.build_lineage(opened, **kw), 5 * size),
        "build_lineage, field": (
            lambda **kw: xhw.build_lineage(opened, field=long, **kw), 5 * size + long.nbytes),
        "check_against": (lambda **kw: graph.check_against(opened, **kw), 5 * size),
    }


CALLS = ("build_objects", "build_objects, no tracks", "build_objects, no patches",
         "partition_merges", "build_lineage", "build_lineage, field", "check_against")


@pytest.mark.parametrize("name", CALLS)
def test_warning_limit_and_folder(name, calls, monkeypatch, tmp_path):
    """They count the new maps only; the warning comes once and points to the caller."""
    call, need = calls[name]
    monkeypatch.setattr(_maps, "_REQUEST_CELLS", 1000)
    monkeypatch.setattr(_maps, "WARN_BYTES", need)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("ignore", xhw.XHWDataQualityWarning)
        call()                                                 # exactly the limit: no warning
        monkeypatch.setattr(_maps, "WARN_BYTES", need - 1)
        call(max_working_bytes=need)
        call(scratch_dir=str(tmp_path))
        call(scratch_dir=tmp_path, max_working_bytes=1)        # a folder has no limit
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    found = [w for w in caught if w.category is UserWarning]
    assert [Path(w.filename).name for w in found] == ["test_memory_modes.py"]
    assert "pass scratch_dir" in str(found[0].message) and str(need) in str(found[0].message)

    def forbidden(*args, **kwargs):
        raise AssertionError("something was computed before the check")

    with dask.config.set(scheduler=forbidden):
        with pytest.raises(MemoryError, match=f"at least {need}"):
            call(max_working_bytes=need - 1)
        monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(
            10 * need, 9 * need + 1, need - 1))
        with pytest.raises(OSError, match="free in scratch_dir") as full:
            call(scratch_dir=tmp_path)
    assert full.value.errno == errno.ENOSPC
    assert sorted(p.name for p in tmp_path.iterdir()) == ["objects.nc"]


@pytest.mark.parametrize("name", CALLS)
def test_all_the_room_is_taken_before_computing(name, calls, monkeypatch, tmp_path):
    """The folder has room at first, but not when the last map is made."""
    call, _ = calls[name]
    made = []
    monkeypatch.setattr(_maps, "_reserve", lambda file, size: made.append(size))
    call(scratch_dir=tmp_path)
    n = len(made)

    def full(file, size):
        made.append(size)
        if len(made) == n:
            raise OSError(errno.ENOSPC, "no space left")

    def forbidden(*args, **kwargs):
        raise AssertionError("something was computed before all the maps had their room")

    made.clear()
    monkeypatch.setattr(_maps, "_reserve", full)
    with dask.config.set(scheduler=forbidden), pytest.raises(OSError, match="no space left"):
        call(scratch_dir=tmp_path)
    assert len(made) == n > 1 and left(tmp_path) == ["objects.nc"]


def test_maps_in_memory_need_nothing_more(saved):
    _, objects, _, _ = saved
    graph = xhw.build_lineage(objects, max_working_bytes=1)
    graph.check_against(objects, max_working_bytes=1)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "4 GB"])
def test_limit_must_be_a_positive_integer(bad, saved):
    mask, objects, *_ = saved
    for call in (lambda: xhw.build_objects(mask, max_working_bytes=bad),
                 lambda: xhw.build_lineage(objects, max_working_bytes=bad)):
        with pytest.raises(xhw.ValidationError, match="max_working_bytes"):
            call()


def test_folder_must_exist(saved, tmp_path):
    mask, _, path, _ = saved
    for bad in (tmp_path / "missing", path, "", 3):
        with pytest.raises(xhw.ValidationError, match="scratch_dir must be an existing folder"):
            xhw.build_objects(mask, scratch_dir=bad)
    assert not (tmp_path / "missing").exists()


# --- the temporary files -----------------------------------------------------------------------


def left(folder):
    gc.collect()
    return [p.name for p in folder.iterdir()]


def test_files_go_away_with_the_result(tmp_path):
    mask = make_mask(noise(21, (40, 8, 9)))
    objects = xhw.build_objects(mask, scratch_dir=tmp_path)
    label = objects.dataset["label"]
    expected = label.values.copy()
    base = label.values
    while base is not None and not isinstance(base, np.memmap):
        base = base.base
    assert base is not None                                    # it is a file, not memory
    del objects, base
    assert np.array_equal(label.values, expected)              # one map in use keeps its file
    del label
    assert left(tmp_path) == []


def test_files_go_away_after_an_error(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("in the middle")

    monkeypatch.setattr(_track, "build_links", broken)
    with pytest.raises(RuntimeError, match="in the middle"):
        xhw.build_objects(make_mask(noise(22, (40, 8, 9))), recipe=recipe(seg(), STEP.track()),
                          scratch_dir=tmp_path)
    assert left(tmp_path) == []


STOPPED = """
import os, signal, sys
import numpy as np
from xhw import _maps
maps = [_maps.Store(sys.argv[1]).new((50, 100, 200), np.int32) for _ in range(3)]
maps[0][:] = 7
print(len(os.listdir(sys.argv[1])), int(maps[0].sum()), flush=True)
os.kill(os.getpid(), signal.SIGTERM if os.name == "nt" else signal.SIGKILL)
"""


def test_files_go_away_when_the_program_is_stopped(tmp_path):
    done = subprocess.run([sys.executable, "-c", STOPPED, str(tmp_path)], capture_output=True,
                          text=True, timeout=120)
    assert done.returncode != 0 and done.stdout.split()[1] == str(7 * 50 * 100 * 200), done.stderr
    assert left(tmp_path) == []


def test_the_file_is_written_where_its_room_cannot_be_reserved(tmp_path, monkeypatch):
    class Disk(io.BytesIO):
        def fileno(self):
            return 3

        def write(self, data):
            if self.tell() + len(data) > 3 * 2**20:
                raise OSError(errno.ENOSPC, "no space left")
            return super().write(data)

    def fails(code):
        def posix_fallocate(fd, start, size):
            raise OSError(code, os.strerror(code))

        monkeypatch.setattr(os, "posix_fallocate", posix_fallocate, raising=False)

    monkeypatch.setattr(_maps, "_ROOM_WITH_SIZE", False)
    fails(errno.EOPNOTSUPP)
    disk = Disk()
    _maps._reserve(disk, 2_500_000)
    assert disk.getvalue() == bytes(2_500_000)
    with pytest.raises(OSError, match="no space left"):
        _maps._reserve(Disk(), 4 * 2**20)
    values = _maps.Store(tmp_path).new((3, 700, 1000), np.int32)
    assert not values.any()
    values[2] = 1
    assert values.sum() == 700_000
    fails(errno.ENOSPC)                                        # it can be reserved: it is full
    disk = Disk()
    with pytest.raises(OSError) as full:
        _maps._reserve(disk, 10)
    assert full.value.errno == errno.ENOSPC and disk.getvalue() == b""


def test_a_map_in_a_file_is_an_ordinary_array(tmp_path):
    store = _maps.Store(tmp_path)
    a = store.new((3, 4, 5), np.int32)
    assert type(a) is np.ndarray and a.shape == (3, 4, 5) and not a.any()
    a[1] = 4
    assert a.sum() == 80
    assert store.new((0, 4), bool).shape == (0, 4)             # nothing to map


@pytest.mark.parametrize("request_cells", [80, 10**9])
@pytest.mark.parametrize("lazy", [False, True])
def test_a_field_that_is_not_numeric_is_checked_whole(lazy, request_cells, monkeypatch):
    """One value that is not a number is an error, also on a day and a cell without patches."""
    set_blocks(monkeypatch, 2, request_cells)
    exc = np.zeros((9, 8, 10), bool)
    exc[1:3, 2:5, 2:5] = True
    mask = make_mask(exc)
    objects = xhw.build_objects(mask)
    graph = xhw.build_lineage(objects)
    field = mask.intensity()
    values = field.values.astype(object)

    def as_field(x):
        return field.copy(data=da.from_array(x, chunks=(1, 8, 10)) if lazy else x)

    plain = graph.maps(objects, spacetime_event=1, field=field)
    assert graph.maps(objects, spacetime_event=1, field=as_field(values)).identical(plain)
    values[8, 0, 0] = "bad"
    for call in (lambda: graph.maps(objects, spacetime_event=1, field=as_field(values)),
                 lambda: xhw.build_lineage(objects, field=as_field(values))):
        with pytest.raises(ValueError, match="bad"):
            call()


# --- memory ------------------------------------------------------------------------------------


def long_mask(repeats=16, days=64, side=100):
    """A long record (10 million cell-days) of a few large patches, made while it is read."""
    small = make_mask(noise(30, (days, side, side), 0.2, (3.0, 9.0, 9.0)), unit_measure=True)
    ds, T = small.dataset, repeats * days
    out = {name: v if "time" not in v.dims else (
        v.dims, da.concatenate([da.from_array(v.values, chunks=(16, side, side))] * repeats),
        v.attrs) for name, v in ds.data_vars.items()}
    time = ds["time"].values[0] + np.arange(T).astype("timedelta64[D]")
    coords = {name: c for name, c in ds.coords.items() if name != "time"}
    return xhw.XMask.from_dataset(
        xr.Dataset(out, coords={**coords, "time": ("time", time, ds["time"].attrs)}),
        grid=small.grid, definition=small.definition, baseline=small.baseline,
        provenance=small.provenance)


@pytest.mark.parametrize("files", [False, True], ids=["memory", "files"])
def test_no_other_array_of_the_size_of_the_maps(files, monkeypatch, tmp_path):
    """The smallest extra copy, a boolean map, takes 10 MB: every step must stay below that,
    apart from its new maps, which are not in memory at all in the light mode."""
    monkeypatch.setattr(_maps, "_BLOCK_CELLS", 80_000)
    monkeypatch.setattr(_maps, "_BLOCK_DAYS", 8)
    monkeypatch.setattr(_maps, "_REQUEST_CELLS", 160_000)
    where = {"scratch_dir": tmp_path} if files else {"max_working_bytes": 2**30}
    mask = long_mask()
    size = mask.dataset["valid"].size
    rule = recipe(seg(), STEP.track(min_duration_days=5, max_gap_days=1))
    kept = 0 if files else EACH * size

    def step(call, new=0):
        gc.collect()
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        out = call()
        extra = tracemalloc.get_traced_memory()[1] - before - new
        assert extra < 0.8 * size, f"{extra / size:.2f} bytes more per cell and day"
        return out

    tracemalloc.start()
    try:
        objects = step(lambda: xhw.build_objects(mask, recipe=rule, **where), kept)
        step(objects.check_invariants)
        step(lambda: objects.check_against(mask))
        step(lambda: xhw.build_lineage(objects, field=mask.intensity(), **where))
        split = step(lambda: xhw.partition_merges(objects, mask, **where), kept)
    finally:
        tracemalloc.stop()
    assert split.dataset.sizes["object"] > objects.dataset.sizes["object"] > 1000


def test_open_days_keep_the_cells_of_their_event_only(monkeypatch):
    """A large patch that never ends and, every day, a new patch of one cell that has no data any
    more: the search for the end of each keeps its cell, not all those of the day."""
    set_blocks(monkeypatch, 4)
    T = 200
    exc = np.zeros((T, 22, 500), bool)
    exc[:, :20] = True
    exc[np.arange(T), 21, 2 * np.arange(T)] = True
    lost = [(t, 21, 2 * day) for day in range(T) for t in range(day + 1, T)]
    objects = xhw.build_objects(with_missing(make_mask(exc), lost), recipe=recipe(seg()))
    tracemalloc.start()
    try:
        graph = xhw.build_lineage(objects)
        extra = tracemalloc.get_traced_memory()[1] / exc.size
    finally:
        tracemalloc.stop()
    assert sorted(graph.dataset["event_open_days_right"].values) == sorted([0, *range(T)])
    assert extra < 3.0, f"{extra:.2f} bytes per cell and day"   # 7.6 if it kept them all
