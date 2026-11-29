# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Monitoring must not depend on data after the window.

A point series 1970-2002 with a warm pulse on 5-12 June 2000; the monitoring window is
1-20 June 2000. The perturbation adds 8 degC to every day from 1 January 2001 only: an issued
diagnostic of June 2000 must not change. A retrospective dynamic baseline uses those days (its
threshold moves), so monitoring rejects it; a causal one and a fixed climatology do not.
"""

import numpy as np
import pytest
import xarray as xr
from _fixtures import baseline, grid, hobday

import xhw

pytestmark = pytest.mark.filterwarnings("ignore::xhw.XHWDataQualityWarning")

TIME = np.arange(np.datetime64("1970-01-01"), np.datetime64("2003-01-01"))
WINDOW = slice("2000-06-01", "2000-06-20")
DETRENDED = (("trend_degree", 1), ("n_harmonics", 3))


def series(delta: float) -> xr.Dataset:
    n = np.arange(TIME.size)
    v = 20.0 + np.sin(2 * np.pi * n / 365.25) + 0.4 * np.sin(2 * np.pi * n / 13)
    v[(TIME >= np.datetime64("2000-06-05")) & (TIME <= np.datetime64("2000-06-12"))] += 1.5
    v = v + delta * (TIME >= np.datetime64("2001-01-01"))
    return xr.Dataset({"sst": ("time", v, {"units": "degC"}), "domain_mask": ((), True)},
                      coords={"time": TIME.astype("datetime64[ns]"), "lat": -12.0,
                              "lon": -77.5})


def window_mask(spec: xhw.BaselineSpec, delta: float) -> xhw.XMask:
    raw = series(delta)
    fitted = xhw.fit_baseline(raw, variable="sst", grid=grid(), baseline=spec,
                              definition=hobday())
    return xhw.detect(raw.sel(time=WINDOW), variable="sst", grid=grid(), definition=hobday(),
                      baseline_result=fitted)


def test_retrospective_dynamic_baseline_uses_later_data_and_is_rejected_in_monitoring():
    spec = baseline(method="detrended", min_samples=264, params=DETRENDED)
    before, after = window_mask(spec, 0.0), window_mask(spec, 8.0)
    # a leak to rule out: data of 2001 move the threshold of June 2000
    assert not np.array_equal(before.dataset["threshold"].values,
                              after.dataset["threshold"].values)
    assert not spec.available_before(np.datetime64("2000-06-01"))
    with pytest.raises(xhw.ValidationError, match="fit_mode='causal'"):
        xhw.build_catalog(before, analysis_mode="monitoring")
    # characterising the past with it stays allowed
    assert xhw.build_catalog(before, analysis_mode="retrospective").dataset.sizes["event"] == 1


@pytest.mark.parametrize("spec", [
    baseline(method="detrended", fit_mode="causal", available_until="1999-12-31",
             min_samples=264, params=(*DETRENDED, ("max_extrapolation_days", 200))),
    baseline(),
], ids=["detrended_causal", "fixed_retrospective"])
def test_issued_monitoring_diagnostic_ignores_data_after_the_window(spec):
    before, after = window_mask(spec, 0.0), window_mask(spec, 8.0)
    for name in ("threshold", "reference", "exceedance", "event_membership", "joined_gap",
                 "valid", "invalid_reason"):
        np.testing.assert_array_equal(before.dataset[name].values, after.dataset[name].values,
                                      err_msg=name)
    assert int(before.dataset["event_membership"].sum()) == 8
    a = xhw.build_catalog(before, analysis_mode="monitoring").dataset
    b = xhw.build_catalog(after, analysis_mode="monitoring").dataset
    assert a.sizes["event"] == b.sizes["event"] == 1
    assert int(a["qualified"].sum()) == int(b["qualified"].sum()) == 1


# --- interpolation must not fill a gap with a value after the window ---------------

def with_gap(delta: float) -> xr.Dataset:
    raw = series(delta)
    sst = raw["sst"].values.copy()
    sst[(TIME >= np.datetime64("2000-06-19")) & (TIME <= np.datetime64("2000-06-20"))] = np.nan
    sst[TIME == np.datetime64("2000-06-21")] += delta           # the anchor after the window
    return raw.assign(sst=("time", sst, {"units": "degC"}))


def monitoring_mask(filled_input: xr.Dataset) -> xhw.XMask:
    fitted = xhw.fit_baseline(series(0.0), variable="sst", grid=grid(), baseline=baseline(),
                              definition=hobday())
    return xhw.detect(filled_input.sel(time=WINDOW), variable="sst", grid=grid(),
                      definition=hobday(), baseline_result=fitted)


def test_gap_filled_with_a_later_value_is_rejected_in_monitoring():
    filled = xhw.interpolate_gaps(with_gap(0.0), variable="sst", grid=grid(), max_days=2,
                                  max_filled_fraction=0.05)
    assert np.datetime64(filled["filled"].attrs["input_end"]) == np.datetime64("2002-12-31")
    mask = monitoring_mask(filled)
    assert bool(mask.dataset["filled"].sel(time="2000-06-20"))  # filled from 21 June
    with pytest.raises(xhw.ValidationError, match="interpolate only the data available"):
        xhw.build_catalog(mask, analysis_mode="monitoring")
    xhw.build_catalog(mask, analysis_mode="retrospective")      # characterising the past: fine


@pytest.mark.parametrize("delta", [0.0, 8.0])
def test_interpolating_only_the_available_data_ignores_later_values(delta):
    available = with_gap(delta).sel(time=slice(None, "2000-06-20"))
    filled = xhw.interpolate_gaps(available, variable="sst", grid=grid(), max_days=2,
                                  max_filled_fraction=0.05)
    mask = monitoring_mask(filled)
    assert not mask.dataset["filled"].sel(time="2000-06-20")     # an edge: never filled
    cat = xhw.build_catalog(mask, analysis_mode="monitoring").dataset
    assert cat.sizes["event"] == 1 and int(cat["qualified"].sum()) == 1


def test_interpolation_without_its_data_end_is_rejected_in_monitoring():
    filled = xhw.interpolate_gaps(with_gap(0.0).sel(time=slice(None, "2000-06-20")),
                                  variable="sst", grid=grid(), max_days=2,
                                  max_filled_fraction=0.05)
    attrs = dict(filled["filled"].attrs)
    del attrs["input_end"]                                       # made by xHW 0.0.1
    filled["filled"].attrs = attrs
    with pytest.raises(xhw.ValidationError, match="without recording the end"):
        xhw.build_catalog(monitoring_mask(filled), analysis_mode="monitoring")
