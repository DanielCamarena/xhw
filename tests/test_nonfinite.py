# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Non-finite values (+-inf) are missing data, like NaN (decision D-A).

Policy under test: a non-finite temperature is a missing day with reason MISSING_DATA (bit 2);
``missing_policy`` decides whether it splits or bridges. ``valid`` implies a finite value.
Expected results are written by hand.
"""

import numpy as np
import pytest
import xarray as xr
from _fixtures import baseline, constant_baseline, grid, hobday, point_mask

import xhw
from xhw._baseline import _stats, doy_positions

pytestmark = pytest.mark.filterwarnings("ignore::xhw.XHWDataQualityWarning")
MASK_VARS = ("exceedance", "event_membership", "joined_gap", "valid", "invalid_reason")
MISSING = 2


def detect_with(temps, *, definition, threshold=12.0, reference=10.0, chunk=None):
    """Detect on `temps` (list of floats) with a constant baseline; returns the XMask."""
    n = len(temps)
    flag = np.zeros(n, bool)
    template = point_mask([13.0] * n, flag, flag, flag, definition=definition,
                          threshold=threshold, reference=reference)
    base = constant_baseline(template, threshold=threshold, reference=reference,
                             definition=definition)
    ds = template.dataset.copy(deep=True)
    ds["temperature"] = ds["temperature"].copy(data=np.asarray(temps, dtype=float))
    if chunk is not None:
        ds["temperature"] = ds["temperature"].chunk({"time": chunk})
    return xhw.detect(ds, variable="temperature", grid=template.grid, definition=definition,
                      baseline_result=base)


def test_audit_reproduction_infinite_day_is_missing_not_valid():
    temps = [13.0] * 10
    temps[5] = np.inf
    result = detect_with(temps, definition=hobday())
    ds = result.dataset
    assert ds["valid"].values.tolist() == [True] * 5 + [False] + [True] * 4
    assert ds["invalid_reason"].values.tolist() == [0] * 5 + [MISSING] + [0] * 4
    assert ds["exceedance"].values.tolist() == [True] * 5 + [False] + [True] * 4
    # break: a run of 5 qualifies (min 5 days); the run of 4 after the missing day does not
    assert ds["event_membership"].values.tolist() == [True] * 5 + [False] * 5
    result.check_invariants()


@pytest.mark.parametrize("rule", ["join_then_qualify", "qualify_then_join"])
def test_didactic_case_break_keeps_no_event(rule):
    definition = hobday(missing_policy="break", join_rule=rule)
    result = detect_with([13, 13, 13, np.inf, 13, 13, 13], definition=definition)
    assert not result.dataset["event_membership"].values.any()
    result.check_invariants()


def test_didactic_case_as_non_exceedance_joins_into_one_event_of_seven_days():
    definition = hobday(missing_policy="as_non_exceedance", join_rule="join_then_qualify")
    result = detect_with([13, 13, 13, np.inf, 13, 13, 13], definition=definition)
    ds = result.dataset
    assert ds["event_membership"].values.tolist() == [True] * 7
    assert ds["joined_gap"].values.tolist() == [False] * 3 + [True] + [False] * 3
    assert ds["valid"].values.tolist() == [True] * 3 + [False] + [True] * 3
    result.check_invariants()
    catalog = xhw.build_catalog(result, analysis_mode="retrospective")
    cds = catalog.dataset
    assert cds["duration_days"].values.tolist() == [7]
    assert cds["n_missing_days"].values.tolist() == [1]
    # missing day excluded from intensities: anomalies are 3 on the six observed days
    assert cds["intensity_mean"].values.tolist() == [3.0]
    assert cds["intensity_max"].values.tolist() == [3.0]
    assert cds["temperature_max"].values.tolist() == [13.0]


@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan])
def test_upper_tail_nonfinite_is_missing_never_exceedance(value):
    definition = hobday(min_duration_days=1, max_gap_days=0)
    result = detect_with([13.0, value, 13.0], definition=definition)
    ds = result.dataset
    assert ds["invalid_reason"].values.tolist() == [0, MISSING, 0]
    assert ds["valid"].values.tolist() == [True, False, True]
    assert ds["exceedance"].values.tolist() == [True, False, True]
    result.check_invariants()


def test_upper_tail_finite_zero_is_valid_and_not_exceedance():
    definition = hobday(min_duration_days=1, max_gap_days=0)
    result = detect_with([13.0, 0.0, 13.0], definition=definition)
    ds = result.dataset
    assert ds["valid"].values.tolist() == [True, True, True]
    assert ds["exceedance"].values.tolist() == [True, False, True]


def cold(**overrides):
    return hobday(phenomenon="mcs", tail="lower", comparator="<", percentile=10.0,
                  category_scheme=None, min_duration_days=1, max_gap_days=0, **overrides)


@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan])
def test_lower_tail_nonfinite_is_missing_never_exceedance(value):
    """-inf < Q is True numerically; it must not become a valid cold exceedance."""
    result = detect_with([7.0, value, 7.0], definition=cold(), threshold=8.0)
    ds = result.dataset
    assert ds["invalid_reason"].values.tolist() == [0, MISSING, 0]
    assert ds["valid"].values.tolist() == [True, False, True]
    assert ds["exceedance"].values.tolist() == [True, False, True]
    result.check_invariants()


def test_lower_tail_finite_zero_is_valid_exceedance():
    result = detect_with([7.0, 0.0, 9.0], definition=cold(), threshold=8.0)
    ds = result.dataset
    assert ds["valid"].values.tolist() == [True, True, True]
    assert ds["exceedance"].values.tolist() == [True, True, False]


@pytest.mark.parametrize("policy", ["break", "as_non_exceedance"])
@pytest.mark.parametrize("rule", ["join_then_qualify", "qualify_then_join"])
def test_eager_and_dask_agree_with_nonfinite_days(policy, rule):
    pytest.importorskip("dask")
    temps = [10, 13, 13, 13, np.inf, 13, 13, 13, 13, 10, -np.inf, 13, 13, 13, 13, 13, 10, 10]
    definition = hobday(missing_policy=policy, join_rule=rule)
    eager = detect_with(temps, definition=definition)
    for chunk in (3, 5):
        lazy = detect_with(temps, definition=definition, chunk=chunk)
        assert lazy.dataset["event_membership"].chunks is not None
        for name in MASK_VARS:
            np.testing.assert_array_equal(lazy.dataset[name].values, eager.dataset[name].values,
                                          err_msg=f"{name} chunk={chunk}")
    eager.check_invariants()
    assert eager.dataset["invalid_reason"].values[[4, 10]].tolist() == [MISSING, MISSING]


# --- interpolation, aggregation and baseline --------------------------------------------------

def series_dataset(values):
    first = np.datetime64("2000-01-01", "D")
    times = np.arange(first, first + np.timedelta64(len(values), "D")).astype("datetime64[ns]")
    return xr.Dataset({"sst": ("time", np.array(values, dtype=float), {"units": "degC"}),
                       "domain_mask": ((), True)},
                      coords={"time": times, "lat": -12.0, "lon": -77.5})


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_interpolate_gaps_fills_nonfinite_interior_days_like_nan(bad):
    ds = series_dataset([1.0, bad, 3.0, np.nan, bad, 6.0, bad, bad, bad, 10.0])
    out = xhw.interpolate_gaps(ds, variable="sst", grid=grid(), max_days=2,
                               max_filled_fraction=1.0)
    # mixed NaN/inf block of 2 days is one gap: 3 -> 6 in thirds; the block of 3 is too long
    np.testing.assert_allclose(out["sst"].values[:6], [1, 2, 3, 4, 5, 6])
    assert np.isinf(out["sst"].values[6:9]).all()
    assert np.flatnonzero(out["filled"].values).tolist() == [1, 3, 4]


def test_interpolated_series_no_longer_contains_infinity_inside_short_gaps():
    ds = series_dataset([1.0, np.inf, 3.0])
    out = xhw.interpolate_gaps(ds, variable="sst", grid=grid(), max_days=1,
                               max_filled_fraction=1.0)
    assert out["sst"].values.tolist() == [1.0, 2.0, 3.0]
    assert out["filled"].values.tolist() == [False, True, False]


def hourly(values):
    first = np.datetime64("2000-01-01T00:00", "ns")
    times = first + np.arange(len(values)) * np.timedelta64(1, "h")
    return xr.Dataset({"t2m": ("time", np.array(values, dtype=float), {"units": "degC"})},
                      coords={"time": times})


@pytest.mark.parametrize("statistic, bad, expected", [("max", np.inf, 20.0),
                                                      ("min", -np.inf, 10.0)])
def test_daily_aggregation_excludes_nonfinite_samples(statistic, bad, expected):
    values = [10.0 + (k % 2) * 10.0 for k in range(24)]      # alternates 10, 20
    values[4] = bad                                          # one non-finite sample
    out = xhw.aggregate_daily(hourly(values), variable="t2m", statistic=statistic,
                              sampling="instantaneous", input_clock="UTC",
                              day_definition="UTC", min_samples_per_day=23)
    assert out["t2m"].values.tolist() == [expected]
    assert out["t2m_n_samples"].values.tolist() == [23]


def test_daily_aggregation_requires_enough_finite_samples():
    values = [20.0] * 24
    values[3] = values[9] = np.inf
    out = xhw.aggregate_daily(hourly(values), variable="t2m", statistic="max",
                              sampling="instantaneous", input_clock="UTC",
                              day_definition="UTC", min_samples_per_day=23)
    assert np.isnan(out["t2m"].values).all()
    assert out["t2m_n_samples"].values.tolist() == [22]


def test_baseline_sample_excludes_nonfinite_values():
    sample = np.array([[1.0], [np.inf], [3.0], [2.0]])
    thr, ref, count = _stats(sample, 50.0, "linear")
    assert count.tolist() == [3]
    assert ref.tolist() == [2.0]            # mean of 1, 3, 2
    assert thr.tolist() == [2.0]            # median of 1, 3, 2
    thr, ref, count = _stats(np.array([[-np.inf], [4.0], [2.0]]), 50.0, "linear")
    assert (thr.tolist(), ref.tolist(), count.tolist()) == ([3.0], [3.0], [2])


def test_fit_baseline_ignores_an_infinite_day_in_the_reference_sample():
    first = np.datetime64("2000-01-01", "D")
    times = np.arange(first, np.datetime64("2003-01-01", "D")).astype("datetime64[ns]")
    years = times.astype("datetime64[Y]").astype(int) + 1970 - 1999        # 1, 2, 3
    values = years.astype(float)
    pos = int(doy_positions(np.array(["2000-07-01"], dtype="datetime64[D]"),
                            "hobday_366_interp")[0])
    values[np.flatnonzero(times == np.datetime64("2000-07-01", "ns"))[0]] = np.inf
    ds = xr.Dataset({"sst": ("time", values, {"units": "degC"}), "domain_mask": ((), True)},
                    coords={"time": times, "lat": -12.0, "lon": -77.5})
    spec = baseline(reference_period=("2000-01-01", "2002-12-31"), doy_window_days=1,
                    smoothing_window_days=None, min_samples=2)
    result = xhw.fit_baseline(ds, variable="sst", grid=grid(), baseline=spec,
                              definition=hobday())
    # sample of that day is [inf, 2, 3] -> [2, 3]: P90 type 7 = 2.9, mean 2.5, count 2
    assert result.dataset["sample_count"].values[pos - 1] == 2
    np.testing.assert_allclose(result.dataset["threshold"].values[pos - 1], 2.9)
    np.testing.assert_allclose(result.dataset["reference"].values[pos - 1], 2.5)
