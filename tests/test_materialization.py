# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""build_catalog evaluates a lazy mask once.

The catalog is eager: it materialises the boolean layers and the temperature, reference and
threshold series of the mask. They must be evaluated together, so a lazy source runs once and
not once per variable.
"""

import numpy as np
import pytest
import xarray as xr
from _fixtures import constant_baseline, hobday, point_mask

import xhw

dask = pytest.importorskip("dask")
da = pytest.importorskip("dask.array")
pytestmark = pytest.mark.filterwarnings("ignore::xhw.XHWDataQualityWarning")

TEMPS = [10.0, 13.0, 13.0, 13.0, 13.0, 13.0, 10.0, 10.0, 10.0, 10.0]   # one 5-day event


def detect_from(source):
    n = len(TEMPS)
    flag = np.zeros(n, bool)
    definition = hobday()
    template = point_mask(TEMPS, flag, flag, flag, definition=definition)
    base = constant_baseline(template, threshold=12.0, reference=10.0, definition=definition)
    ds = template.dataset.copy(deep=True)
    ds["temperature"] = ("time", source, ds["temperature"].attrs)
    return xhw.detect(ds, variable="temperature", grid=template.grid, definition=definition,
                      baseline_result=base)


def counted_source():
    calls = []

    def load():
        calls.append(1)
        return np.array(TEMPS)

    lazy = da.from_delayed(dask.delayed(load)(), shape=(len(TEMPS),), dtype=float)
    return lazy, calls


def test_build_catalog_runs_the_lazy_source_once_and_equals_eager():
    lazy_source, calls = counted_source()
    lazy_mask = detect_from(lazy_source)
    eager_mask = detect_from(np.array(TEMPS))
    assert calls == []                                    # detect is lazy
    with dask.config.set(scheduler="synchronous"):
        lazy_catalog = xhw.build_catalog(lazy_mask, analysis_mode="monitoring")
    assert len(calls) == 1
    eager_catalog = xhw.build_catalog(eager_mask, analysis_mode="monitoring")
    assert eager_catalog.dataset["duration_days"].values.tolist() == [5]
    xr.testing.assert_equal(lazy_catalog.dataset, eager_catalog.dataset)
    for name in eager_catalog.dataset.data_vars:
        assert lazy_catalog.dataset[name].dtype == eager_catalog.dataset[name].dtype, name


def test_event_rows_run_the_lazy_source_once():
    lazy_source, calls = counted_source()
    lazy_mask = detect_from(lazy_source)
    eager_catalog = xhw.build_catalog(detect_from(np.array(TEMPS)), analysis_mode="monitoring")
    with dask.config.set(scheduler="synchronous"):
        # same definition and baseline, different run id: compare rows against the lazy mask
        rows = xhw._catalog.event_rows(lazy_mask, "monitoring")
    assert len(calls) == 1
    assert len(rows) == len(eager_catalog.dataset["event_id"])


def test_catalog_memory_layers_versus_extra_peak_is_recorded():
    """Fixed small case: 20 000 days, one 5-day event, eager mask. Records (print, visible with
    ``-s``) the bytes of the layers `build_catalog` reads and the extra tracemalloc peak of the
    call. For an eager mask the layers already exist, so the extra peak is the temporary
    buffers of `_metrics` and the catalog; for a lazy mask the layers are added to it. No
    factor is asserted, only the loose upper bound extra peak <= 50 * layers (documentation of
    the order of magnitude, not a contract)."""
    import tracemalloc

    n = 20_000
    temps = np.full(n, 10.0)
    temps[1_000:1_005] = 13.0
    flag = np.zeros(n, bool)
    definition = hobday()
    template = point_mask(temps, flag, flag, flag, definition=definition)
    base = constant_baseline(template, threshold=12.0, reference=10.0, definition=definition)
    ds = template.dataset.copy(deep=True)
    mask = xhw.detect(ds, variable="temperature", grid=template.grid, definition=definition,
                      baseline_result=base)
    names = ("exceedance", "event_membership", "joined_gap", "valid", "temperature",
             "reference", "threshold")
    layers = sum(mask.dataset[k].values.nbytes for k in names)
    tracemalloc.start()
    try:
        xhw.build_catalog(mask, analysis_mode="retrospective")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    print(f"catalog memory: layers={layers} B, extra tracemalloc peak={peak} B, "
          f"ratio={peak / layers:.2f}")
    assert 0 < peak <= 50 * layers
