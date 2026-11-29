# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Eager and Dask agree on windows shorter than the temporal halo.

`detect` asks for a halo h = min_duration_days + max_gap_days (7 for the Hobday profile) and
`interpolate_gaps` for max_days + 1. dask's map_overlap rejects a halo larger than the whole
time axis; the operator must still return the exact result (the whole series in one block).
Expected values are written by hand.
"""

import numpy as np
import pytest
import xarray as xr
from _fixtures import constant_baseline, grid, hobday, point_mask

import xhw

pytest.importorskip("dask")
pytestmark = pytest.mark.filterwarnings("ignore::xhw.XHWDataQualityWarning")
MASK_VARS = ("exceedance", "event_membership", "joined_gap", "valid", "invalid_reason")
H = 7   # min_duration_days (5) + max_gap_days (2) of the Hobday definition


def run(temps, definition, chunk=None):
    n = len(temps)
    flag = np.zeros(n, bool)
    template = point_mask([13.0] * n, flag, flag, flag, definition=definition)
    base = constant_baseline(template, threshold=12.0, reference=10.0, definition=definition)
    ds = template.dataset.copy(deep=True)
    ds["temperature"] = ds["temperature"].copy(data=np.asarray(temps, dtype=float))
    if chunk is not None:
        ds["temperature"] = ds["temperature"].chunk({"time": chunk})
    return xhw.detect(ds, variable="temperature", grid=template.grid, definition=definition,
                      baseline_result=base)


@pytest.mark.parametrize("n, expected", [
    (1, [False]),
    (3, [False] * 3),                       # audit table: 3 days < min 5
    (5, [True] * 5),                        # audit table: 5 days = min 5
    (H - 1, [True] * 6),
    (H, [True] * 7),
    (H + 1, [True] * 8),
    (12, [True] * 12),
])
@pytest.mark.parametrize("chunk", [1, 2, 3])
@pytest.mark.parametrize("rule", ["qualify_then_join", "join_then_qualify"])
def test_constant_exceedance_windows_eager_equals_dask(n, expected, chunk, rule):
    definition = hobday(join_rule=rule)
    eager = run([13.0] * n, definition)
    lazy = run([13.0] * n, definition, chunk=chunk)
    assert eager.dataset["event_membership"].values.tolist() == expected
    assert lazy.dataset["event_membership"].chunks is not None      # still lazy
    for name in MASK_VARS:
        np.testing.assert_array_equal(lazy.dataset[name].values, eager.dataset[name].values,
                                      err_msg=name)


@pytest.mark.parametrize("n", [3, 5, H - 1, H, H + 1, 10])
@pytest.mark.parametrize("chunk", [1, 2, 3])
@pytest.mark.parametrize("policy, rule", [("break", "qualify_then_join"),
                                          ("as_non_exceedance", "join_then_qualify"),
                                          ("as_non_exceedance", "qualify_then_join")])
def test_window_with_a_missing_day_eager_equals_dask(n, chunk, policy, rule):
    definition = hobday(missing_policy=policy, join_rule=rule)
    temps = [13.0] * n
    temps[n // 2] = np.nan
    eager = run(temps, definition)
    lazy = run(temps, definition, chunk=chunk)
    for name in MASK_VARS:
        np.testing.assert_array_equal(lazy.dataset[name].values, eager.dataset[name].values,
                                      err_msg=name)


def test_hand_checked_missing_day_in_a_short_window():
    # 8 days, day 3 missing: with 'break' the runs of 3 and 4 days do not qualify;
    # joined (Oliver) and re-qualified they form one 8-day event.
    temps = [13, 13, 13, np.nan, 13, 13, 13, 13]
    for chunk in (None, 2):
        broken = run(temps, hobday(), chunk).dataset["event_membership"].values
        joined = run(temps, hobday(missing_policy="as_non_exceedance",
                                   join_rule="join_then_qualify"), chunk
                     ).dataset["event_membership"].values
        assert broken.tolist() == [False] * 8
        assert joined.tolist() == [True] * 8


def series_dataset(values):
    first = np.datetime64("2000-01-01", "D")
    times = np.arange(first, first + np.timedelta64(len(values), "D")).astype("datetime64[ns]")
    return xr.Dataset({"sst": ("time", np.array(values, dtype=float), {"units": "degC"}),
                       "domain_mask": ((), True)},
                      coords={"time": times, "lat": -12.0, "lon": -77.5})


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("chunk", [1, 2, 3])
def test_interpolate_gaps_short_series_eager_equals_dask(n, chunk):
    values = [1.0, np.nan, 3.0, np.nan, 5.0, 6.0][:n]
    eager = xhw.interpolate_gaps(series_dataset(values), variable="sst", grid=grid(),
                                 max_days=2, max_filled_fraction=1.0)
    ds = series_dataset(values)
    ds["sst"] = ds["sst"].chunk({"time": chunk})
    lazy = xhw.interpolate_gaps(ds, variable="sst", grid=grid(), max_days=2,
                                max_filled_fraction=1.0)
    for name in ("sst", "filled", "low_data_quality"):
        np.testing.assert_array_equal(lazy[name].values, eager[name].values, err_msg=name)
    nan = np.nan
    expected = {1: [1.0], 2: [1.0, nan], 3: [1.0, 2.0, 3.0], 4: [1.0, 2.0, 3.0, nan],
                5: [1.0, 2.0, 3.0, 4.0, 5.0], 6: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}[n]
    np.testing.assert_array_equal(eager["sst"].values, expected)   # edge NaN never filled
