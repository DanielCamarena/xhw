# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Selections of days, monitoring without later data, locations and season views."""

import warnings

import numpy as np
import pytest
import xarray as xr
from _fixtures import (
    ALL,
    baseline,
    constant_baseline,
    grid,
    hobday,
    point_mask,
)
from _object_fixtures import make_mask, recipe, seg

import xhw

pytestmark = pytest.mark.filterwarnings("ignore::xhw.XHWDataQualityWarning")
SOURCE = xhw.SourceRef(dataset_id="external:demo", variable="mask", accessed="2026-11-27",
                       product_status="final", version="0.1")
DETRENDED = baseline(method="detrended", min_samples=264,
                     params=(("trend_degree", 1), ("n_harmonics", 3)))


# --- differences within the tolerance never reach the alignment ------------------

def test_coordinates_within_tolerance_take_the_data_values():
    mask = ALL["F5"]().mask
    ds = mask.dataset.assign_coords(x=("x", np.arange(7.0)))
    template = xhw.XMask.from_dataset(ds, grid=mask.grid, definition=mask.definition,
                                      baseline=mask.baseline, provenance=mask.provenance)
    base = constant_baseline(template, threshold=12.0, reference=10.0)
    moved = ds.assign_coords(x=("x", ds["x"].values + 5e-7),
                             lon=("x", ds["lon"].values + 5e-7))
    out = xhw.detect(moved, variable="temperature", grid=mask.grid,
                     definition=mask.definition, baseline_result=base)
    np.testing.assert_array_equal(out.dataset["x"].values, moved["x"].values)
    np.testing.assert_array_equal(out.dataset["lon"].values, moved["lon"].values)
    np.testing.assert_array_equal(out.dataset["event_membership"].values,
                                  mask.dataset["event_membership"].values)


# --- a location stored as a data variable is recorded and checked -----------------

def point_series(values, start, lon=-77.5):
    time = np.datetime64(start, "D") + np.arange(len(values))
    return xr.Dataset({"sst": ("time", np.asarray(values, float), {"units": "degC"}),
                       "domain_mask": ((), True), "lat": ((), -12.0), "lon": ((), lon)},
                      coords={"time": time.astype("datetime64[ns]")})


def test_location_stored_as_a_variable_is_kept_by_the_fit_and_checked():
    history = point_series(np.full(10957, 20.0), "1970-01-01")
    fitted = xhw.fit_baseline(history, variable="sst", grid=grid(), baseline=baseline(),
                              definition=hobday())
    assert float(fitted.dataset["lon"]) == -77.5
    window = point_series([20, 23, 23, 23, 23, 23, 20], "2000-06-01")
    ok = xhw.detect(window, variable="sst", grid=grid(), definition=hobday(),
                    baseline_result=fitted)
    assert int(ok.dataset["event_membership"].sum()) == 5
    with pytest.raises(xhw.ValidationError, match="coordinate 'lon'"):
        xhw.detect(point_series([20, 23, 23, 23, 23, 23, 20], "2000-06-01", lon=-80.0),
                   variable="sst", grid=grid(), definition=hobday(), baseline_result=fitted)


def test_baseline_without_the_data_coordinate_is_matched_by_position():
    mask = point_mask([10, 13, 13, 13, 13, 13, 10], np.zeros(7, bool), np.zeros(7, bool),
                      np.zeros(7, bool), definition=hobday())
    base = constant_baseline(mask, threshold=12.0, reference=10.0)
    stripped = xhw.BaselineResult.from_dataset(
        base.dataset.drop_vars("lon"), grid=base.grid, baseline=base.baseline,
        definition=hobday(), provenance=base.provenance)
    # a baseline built elsewhere without its location cannot be checked: positions only
    out = xhw.detect(mask.dataset, variable="temperature", grid=mask.grid, definition=hobday(),
                     baseline_result=stripped)
    assert int(out.dataset["event_membership"].sum()) == 5


# --- the last reference day is inclusive at any time of day -----------------------

@pytest.mark.parametrize("spec", [
    baseline(),                                                  # reference ends 1999-12-31
    baseline(method="detrended", fit_mode="causal", available_until="1999-12-31",
             min_samples=264, params=(("trend_degree", 1), ("n_harmonics", 3))),
], ids=["fixed_retrospective", "dynamic_causal"])
def test_available_before_counts_the_whole_last_day(spec):
    assert not spec.available_before(np.datetime64("1999-12-31T00:00", "ns"))
    assert not spec.available_before(np.datetime64("1999-12-31T12:00", "ns"))
    assert spec.available_before(np.datetime64("2000-01-01T00:00", "ns"))


# --- objects and lineage cannot bypass the monitoring check -----------------------

def test_ingested_monitoring_objects_need_an_available_baseline():
    exc = np.zeros((3, 4, 4), bool)
    exc[0:2, 1, 1:3] = True
    mask = make_mask(exc, unit_measure=True, base=DETRENDED)
    labels = xr.DataArray(exc.astype(int), dims=("time", "y", "x"),
                          coords={"time": mask.dataset["time"].values})
    with pytest.raises(xhw.ValidationError, match="fit_mode='causal'"):
        xhw.ingest_objects(labels, mask=mask, kind="patches", source=SOURCE, method="demo",
                           analysis_mode="monitoring")
    retro = xhw.ingest_objects(labels, mask=mask, kind="patches", source=SOURCE,
                               method="demo")
    assert retro.analysis_mode == "retrospective"


def test_monitoring_lineage_needs_monitoring_objects():
    exc = np.zeros((3, 4, 4), bool)
    exc[0:2, 1, 1:3] = True
    retro = xhw.build_objects(make_mask(exc, unit_measure=True, base=DETRENDED),
                              analysis_mode="retrospective")
    with pytest.raises(xhw.ValidationError, match="objects built in monitoring mode"):
        xhw.build_lineage(retro, analysis_mode="monitoring")
    with pytest.raises(xhw.ValidationError, match="fit_mode='causal'"):
        xhw.build_objects(make_mask(exc, unit_measure=True, base=DETRENDED),
                          analysis_mode="monitoring")
    live = xhw.build_objects(make_mask(exc, unit_measure=True), analysis_mode="monitoring")
    assert xhw.build_lineage(live).analysis_mode == "monitoring"


# --- the season view holds events only and is not a catalog ----------------

def monitoring_catalog():
    # window from 2000-01-01: a 2-day run at the window start is a censored candidate, a 6-day
    # run later in January is a qualified event (minimum 5 days)
    temp = [13, 13, 10, 10, 13, 13, 13, 13, 13, 13, 10, 10]
    zeros = np.zeros(len(temp), bool)
    template = point_mask(temp, zeros, zeros, zeros, definition=hobday())
    base = constant_baseline(template, threshold=12.0, reference=10.0)
    mask = xhw.detect(template.dataset, variable="temperature", grid=template.grid,
                      definition=hobday(), baseline_result=base)
    return xhw.build_catalog(mask, analysis_mode="monitoring")


def test_season_view_leaves_out_monitoring_candidates():
    cat = monitoring_catalog()
    assert cat.dataset["qualified"].values.tolist() == [False, True]
    view = cat.select_months((1,))
    assert view["qualified"].values.tolist() == [True]
    assert view["n_season_days"].values.tolist() == [6]


def test_season_view_is_not_read_back_as_a_catalog():
    cat = monitoring_catalog()
    view = cat.select_months((1,))
    assert view.attrs["xhw_schema"] == "EventCatalogSeasonView"
    assert view.attrs["source_catalog_run_id"] == cat.provenance.run_id
    with pytest.raises(xhw.XHWError):
        xhw.EventCatalog.from_dataset(view)


# --- residual cases: alignment, stored locations, reference end, season view --------------

def test_mask_publishes_the_data_location_stored_as_a_variable():
    history = point_series(np.full(10957, 20.0), "1970-01-01")
    fitted = xhw.fit_baseline(history, variable="sst", grid=grid(), baseline=baseline(),
                              definition=hobday())
    window = point_series([20, 23, 23, 23, 23, 23, 20], "2000-06-01", lon=-77.5 + 5e-7)
    out = xhw.detect(window, variable="sst", grid=grid(), definition=hobday(),
                     baseline_result=fitted)
    assert float(out.dataset["lon"]) == -77.5 + 5e-7


def test_external_baseline_without_location_and_data_location_as_a_variable():
    history = point_series(np.full(10957, 20.0), "1970-01-01")
    fitted = xhw.fit_baseline(history, variable="sst", grid=grid(), baseline=baseline(),
                              definition=hobday())
    external = xhw.BaselineResult.from_dataset(
        fitted.dataset.drop_vars(["lat", "lon"]), grid=fitted.grid, baseline=fitted.baseline,
        definition=hobday(), provenance=fitted.provenance)
    window = point_series([20, 23, 23, 23, 23, 23, 20], "2000-06-01", lon=-80.0)
    out = xhw.detect(window, variable="sst", grid=grid(), definition=hobday(),
                     baseline_result=external)                 # positions only, documented
    assert float(out.dataset["lon"]) == -80.0
    assert int(out.dataset["event_membership"].sum()) == 5


def test_reference_end_with_a_time_of_day_shares_the_fit_bound():
    spec = baseline(reference_period=("1970-01-01", "1999-12-31T12:00:00"))
    assert not spec.available_before(np.datetime64("2000-01-01T06:00", "ns"))
    assert spec.available_before(np.datetime64("2000-01-01T12:00", "ns"))
    # the fit reads the first window time stamp, so changing it moves the reference
    t = np.datetime64("1970-01-01T06:00") + np.arange(10958) * np.timedelta64(1, "D")
    values = np.full(t.size, 20.0)
    hot = values.copy()
    hot[-1] = 50.0                                             # 2000-01-01T06:00
    refs = []
    for v in (values, hot):
        ds = xr.Dataset({"sst": ("time", v, {"units": "degC"}), "domain_mask": ((), True)},
                        coords={"time": t.astype("datetime64[ns]"), "lat": -12.0,
                                "lon": -77.5})
        fit = xhw.fit_baseline(ds, variable="sst", grid=grid(), baseline=spec,
                               definition=hobday())
        refs.append(fit.dataset["reference"].sel(dayofyear=1).item())
    assert refs[0] != refs[1]


def test_season_view_is_refused_with_explicit_arguments():
    cat = monitoring_catalog()
    view = cat.select_months((1,))
    with pytest.raises(xhw.ValidationError, match="season view"):
        xhw.EventCatalog.from_dataset(view, granularity="point_temporal",
                                      analysis_mode="monitoring", provenance=cat.provenance)


# --- monitoring calibration ------------------------------------------------

def percentile_recipe():
    return recipe(seg(area=xhw.MinArea(kind="percentile", value=50.0)))


def test_calibration_that_was_itself_calibrated_with_later_data_is_rejected():
    exc = np.zeros((2, 6, 6), bool)
    exc[:, 0, 0:3] = True
    exc[:, 4, 4] = True
    later = xhw.build_objects(make_mask(exc, unit_measure=True, start="2000-02-01"),
                              recipe=recipe(seg()))
    earlier = xhw.build_objects(make_mask(exc, unit_measure=True, start="1999-11-01"),
                                recipe=recipe(seg()))
    december = make_mask(exc, unit_measure=True, start="1999-12-01")
    live = make_mask(exc, unit_measure=True, start="2000-01-01")
    leaky = xhw.build_objects(december, recipe=percentile_recipe(), calibration=later)
    assert leaky.dataset["object_area"].attrs["inputs_end"].startswith("2000-02-02")
    with pytest.raises(xhw.ValidationError, match="the sample it was calibrated with"):
        xhw.build_objects(live, recipe=percentile_recipe(), analysis_mode="monitoring",
                          calibration=leaky)
    clean = xhw.build_objects(december, recipe=percentile_recipe(), calibration=earlier)
    xhw.build_objects(live, recipe=percentile_recipe(), analysis_mode="monitoring",
                      calibration=clean)
    from_array = xhw.build_objects(december, recipe=percentile_recipe(),
                                   calibration=np.array([1.0, 3.0]))
    assert from_array.dataset["object_area"].attrs["inputs_end"] == "unknown"
    with pytest.raises(xhw.ValidationError, match="must record the dates of its inputs"):
        xhw.build_objects(live, recipe=percentile_recipe(), analysis_mode="monitoring",
                          calibration=from_array)


def test_instants_compare_exactly_in_any_unit():
    from xhw._mask import instant_key
    assert instant_key("2262-04-12T00:00:00") > instant_key(np.datetime64("2000-06-20", "ns"))
    assert instant_key("2000-06-20T00:00:00.5") > instant_key(
        np.datetime64("2000-06-20T00:00:00", "ns"))
    assert instant_key("2000-06-20") == instant_key(np.datetime64("2000-06-20T00:00", "ns"))


def test_interpolation_end_after_2262_is_still_after_the_window():
    mask = point_mask([10, 13, 13, 13, 13, 13, 10], np.zeros(7, bool), np.zeros(7, bool),
                      np.zeros(7, bool), definition=hobday())
    ds = mask.dataset
    ds["filled"] = ("time", np.zeros(7, bool), {
        "xhw_step": "interpolate_gaps", "method": "linear", "max_days": 2,
        "max_filled_fraction": 0.05, "input_end": "2262-04-12T00:00:00"})
    base = constant_baseline(mask, threshold=12.0, reference=10.0)
    detected = xhw.detect(ds, variable="temperature", grid=mask.grid, definition=hobday(),
                          baseline_result=base)
    with pytest.raises(xhw.ValidationError, match="interpolate only the data available"):
        xhw.build_catalog(detected, analysis_mode="monitoring")


# --- every input of a calibration's areas is bounded ---------------------------------------

def test_calibration_mask_interpolated_or_fitted_with_later_data_is_rejected():
    exc = np.zeros((2, 6, 6), bool)
    exc[:, 0, 0:3] = True
    exc[:, 4, 4] = True
    live = make_mask(exc, unit_measure=True, start="2000-01-01")
    december = make_mask(exc, unit_measure=True, start="1999-12-01")
    # its gaps were interpolated with data that ended on the first day of the window
    ds = december.dataset
    ds["filled"] = (("time", "y", "x"), np.zeros(exc.shape, bool), {
        "xhw_step": "interpolate_gaps", "method": "linear", "max_days": 2,
        "max_filled_fraction": 0.05, "input_end": "2000-01-01T00:00:00"})
    interpolated = xhw.XMask.from_dataset(ds, grid=december.grid,
                                          definition=december.definition,
                                          baseline=december.baseline,
                                          provenance=december.provenance)
    cal = xhw.build_objects(interpolated, recipe=recipe(seg()))
    assert cal.dataset["object_area"].attrs["inputs_end"] == "2000-01-01T00:00:00"
    with pytest.raises(xhw.ValidationError, match="its interpolation"):
        xhw.build_objects(live, recipe=percentile_recipe(), analysis_mode="monitoring",
                          calibration=cal)
    # its mask used a retrospective dynamic baseline
    dynamic = xhw.build_objects(make_mask(exc, unit_measure=True, start="1999-12-01",
                                          base=DETRENDED), recipe=recipe(seg()))
    assert dynamic.dataset["object_area"].attrs["baseline_available_from"] == "never"
    with pytest.raises(xhw.ValidationError, match="depends on a baseline"):
        xhw.build_objects(live, recipe=percentile_recipe(), analysis_mode="monitoring",
                          calibration=dynamic)
    # an ObjectField without the recorded bounds (older files) is not a monitoring calibration
    clean = xhw.build_objects(december, recipe=recipe(seg()))
    old = clean.to_dataset()
    for key in ("inputs_end", "baseline_available_from"):
        del old["object_area"].attrs[key]
    with pytest.raises(xhw.ValidationError, match="must record the dates of its inputs"):
        xhw.build_objects(live, recipe=percentile_recipe(), analysis_mode="monitoring",
                          calibration=xhw.ObjectField.from_dataset(old))
    xhw.build_objects(live, recipe=percentile_recipe(), analysis_mode="monitoring",
                      calibration=clean)


# --- ingested objects: their labels were made elsewhere, so they are never a calibration ------

def test_ingested_objects_are_undated_and_not_a_monitoring_calibration():
    exc = np.zeros((2, 6, 6), bool)
    exc[:, 0, 0:3] = True
    exc[:, 4, 4] = True
    december = make_mask(exc, unit_measure=True, start="1999-12-01")
    live = make_mask(exc, unit_measure=True, start="2000-01-01")
    labels = xr.DataArray(exc.astype(int), dims=("time", "y", "x"),
                          coords={"time": december.dataset["time"].values})
    external = xhw.ingest_objects(labels, mask=december, kind="patches", source=SOURCE,
                                  method="demo")
    # the mask ends in December, but the external labels may have used any later day
    assert external.dataset["object_area"].attrs["inputs_end"] == "unknown"
    with pytest.raises(xhw.ValidationError, match="must be built by xHW"):
        xhw.build_objects(live, recipe=percentile_recipe(), analysis_mode="monitoring",
                          calibration=external)
    # the same patches built by xHW on the same December mask are a valid calibration
    xhw.build_objects(live, recipe=percentile_recipe(), analysis_mode="monitoring",
                      calibration=xhw.build_objects(december, recipe=recipe(seg())))
    # retrospective use of the external areas stays allowed
    xhw.build_objects(live, recipe=percentile_recipe(), calibration=external)


# --- calibration from an ObjectField with dated bounds ----------------------------------

def two_patches():
    exc = np.zeros((2, 6, 6), bool)
    exc[:, 0, 0:3] = True
    exc[:, 4, 4] = True
    return exc


def monitor(calibration):
    live = make_mask(two_patches(), unit_measure=True, start="2000-01-01")
    return xhw.build_objects(live, recipe=percentile_recipe(), analysis_mode="monitoring",
                             calibration=calibration)


def with_attrs(mask, name, **attrs):
    ds = mask.dataset
    ds[name].attrs.update(attrs)
    return xhw.XMask.from_dataset(ds, grid=mask.grid, definition=mask.definition,
                                  baseline=mask.baseline, provenance=mask.provenance)


def test_nested_external_calibration_of_the_former_format_is_undated():
    december = make_mask(two_patches(), unit_measure=True, start="1999-12-01")
    labels = xr.DataArray(two_patches().astype(int), dims=("time", "y", "x"),
                          coords={"time": december.dataset["time"].values})
    old = xhw.ingest_objects(labels, mask=december, kind="patches", source=SOURCE,
                             method="demo").to_dataset()
    old["object_area"].attrs["inputs_end"] = "1999-12-02T00:00:00"   # what it used to record
    external = xhw.ObjectField.from_dataset(old)
    nested = xhw.build_objects(december, recipe=percentile_recipe(), calibration=external)
    assert nested.origin == "xhw"
    assert nested.dataset["object_area"].attrs["inputs_end"] == "unknown"
    with pytest.raises(xhw.ValidationError, match="must record the dates of its inputs"):
        monitor(nested)


def detected_series(end: str) -> xhw.XMask:
    time = np.arange(np.datetime64("1970-01-01"), np.datetime64(end) + np.timedelta64(1, "D"))
    n = np.arange(time.size)
    v = 20.0 + np.sin(2 * np.pi * n / 365.25)
    v[(time >= np.datetime64("2000-06-17")) & (time <= np.datetime64("2000-06-21"))] += 3.0
    ds = xr.Dataset({"sst": ("time", v, {"units": "degC"}), "domain_mask": ((), True)},
                    coords={"time": time.astype("datetime64[ns]"), "lat": -12.0, "lon": -77.5})
    fitted = xhw.fit_baseline(ds, variable="sst", grid=grid(), baseline=baseline(),
                              definition=hobday())
    return xhw.detect(ds.sel(time=slice("2000-06-01", None)), variable="sst", grid=grid(),
                      definition=hobday(), baseline_result=fitted)


def test_selecting_the_window_after_detecting_is_rejected_in_monitoring():
    longer = detected_series("2000-06-25")
    window = longer.dataset.sel(time=slice(None, "2000-06-20"))
    # the 5-day event of 17-21 June: its first four days are members only because of the 21st
    assert int(window["event_membership"].sum()) == 4
    cropped = xhw.XMask.from_dataset(window, grid=longer.grid, definition=longer.definition,
                                     baseline=longer.baseline, provenance=longer.provenance)
    with pytest.raises(xhw.ValidationError, match="do not select the window afterwards"):
        xhw.build_catalog(cropped, analysis_mode="monitoring")
    exact = detected_series("2000-06-20")
    assert int(exact.dataset["event_membership"].sum()) == 0      # undecided at the window end
    xhw.build_catalog(exact, analysis_mode="monitoring")
    # a mask detected before the end was recorded
    ds = exact.dataset
    del ds["event_membership"].attrs["input_end"]
    legacy = xhw.XMask.from_dataset(ds, grid=exact.grid, definition=exact.definition,
                                    baseline=exact.baseline, provenance=exact.provenance)
    with pytest.raises(xhw.ValidationError, match="run detect again"):
        xhw.build_catalog(legacy, analysis_mode="monitoring")


def test_calibration_whose_membership_was_decided_by_later_days_is_rejected():
    december = make_mask(two_patches(), unit_measure=True, start="1999-12-01")
    late = xhw.build_objects(with_attrs(december, "event_membership",
                                        input_end="2000-01-01T00:00:00"), recipe=recipe(seg()))
    assert late.dataset["object_area"].attrs["inputs_end"] == "2000-01-01T00:00:00"
    with pytest.raises(xhw.ValidationError, match="must end before the window"):
        monitor(late)


def test_availability_bounds_after_2262_are_not_cast_to_nanoseconds():
    from xhw._mask import baseline_available_from
    far = baseline(reference_period=("1970-01-01", "2262-04-12"))
    assert baseline_available_from(far) == "2262-04-13T00:00:00"
    assert not far.available_before(np.datetime64("2000-01-01", "ns"))
    assert far.available_before(np.datetime64("2262-04-13", "D"))
    near = baseline()                                        # reference ends 1999-12-31
    assert near.available_before(np.datetime64("2000-01-01T00:00", "ns"))
    assert not near.available_before(np.datetime64("1999-12-31T23:00", "ns"))
    december = make_mask(two_patches(), unit_measure=True, start="1999-12-01", base=far)
    with pytest.raises(xhw.ValidationError, match="depends on a baseline"):
        monitor(xhw.build_objects(december, recipe=recipe(seg())))


@pytest.mark.parametrize("key", ["inputs_end", "baseline_available_from"])
def test_each_missing_bound_is_rejected_on_its_own(key):
    clean = xhw.build_objects(make_mask(two_patches(), unit_measure=True, start="1999-12-01"),
                              recipe=recipe(seg()))
    old = clean.to_dataset()
    del old["object_area"].attrs[key]
    with pytest.raises(xhw.ValidationError, match="must record the dates of its inputs"):
        monitor(xhw.ObjectField.from_dataset(old))


def test_finite_baseline_bound_after_the_window_start_is_rejected():
    later = baseline(reference_period=("1970-01-01", "2000-06-30"))
    december = make_mask(two_patches(), unit_measure=True, start="1999-12-01", base=later)
    cal = xhw.build_objects(december, recipe=recipe(seg()))
    assert cal.dataset["object_area"].attrs["baseline_available_from"] == "2000-07-01T00:00:00"
    with pytest.raises(xhw.ValidationError, match="depends on a baseline"):
        monitor(cal)


def test_partitioned_calibration_keeps_its_bounds():
    december = make_mask(two_patches(), unit_measure=True, start="1999-12-01")
    monitor(xhw.partition_merges(xhw.build_objects(december, recipe=recipe(seg())), december))
    late_mask = with_attrs(december, "event_membership", input_end="2000-01-05T00:00:00")
    parts = xhw.partition_merges(xhw.build_objects(late_mask, recipe=recipe(seg())), late_mask)
    assert parts.dataset["object_area"].attrs["inputs_end"] == "2000-01-05T00:00:00"
    with pytest.raises(xhw.ValidationError, match="must end before the window"):
        monitor(parts)


# --- calibration bounds: residual cases ---------------------

def test_calibration_bounds_of_an_earlier_version_are_undated():
    december = make_mask(two_patches(), unit_measure=True, start="1999-12-01")
    current = xhw.build_objects(december, recipe=recipe(seg()))
    assert current.dataset["object_area"].attrs["bounds_version"] == "2"
    old = current.to_dataset()
    del old["object_area"].attrs["bounds_version"]       # the format of f5299ac, before this fix
    earlier = xhw.ObjectField.from_dataset(old)
    with pytest.raises(xhw.ValidationError, match="earlier version"):
        monitor(earlier)
    # a derivative calibrated with it inherits no dates either
    nested = xhw.build_objects(december, recipe=percentile_recipe(), calibration=earlier)
    assert nested.dataset["object_area"].attrs["inputs_end"] == "unknown"
    with pytest.raises(xhw.ValidationError, match="must record the dates of its inputs"):
        monitor(nested)
    # partition keeps the version
    parts = xhw.partition_merges(current, december)
    assert parts.dataset["object_area"].attrs["bounds_version"] == "2"
    monitor(parts)


def test_detect_with_a_supplied_provenance_still_records_its_end():
    time = np.arange(np.datetime64("1970-01-01"), np.datetime64("2000-06-26"))
    n = np.arange(time.size)
    v = 20.0 + np.sin(2 * np.pi * n / 365.25)
    v[(time >= np.datetime64("2000-06-15")) & (time <= np.datetime64("2000-06-19"))] += 3.0
    v[(time >= np.datetime64("2000-06-21")) & (time <= np.datetime64("2000-06-25"))] += 3.0
    ds = xr.Dataset({"sst": ("time", v, {"units": "degC"}), "domain_mask": ((), True)},
                    coords={"time": time.astype("datetime64[ns]"), "lat": -12.0, "lon": -77.5})
    fitted = xhw.fit_baseline(ds, variable="sst", grid=grid(), baseline=baseline(),
                              definition=hobday())
    mask = xhw.detect(ds.sel(time=slice("2000-06-01", None)), variable="sst", grid=grid(),
                      definition=hobday(max_gap_days=2), baseline_result=fitted,
                      provenance=xhw.Provenance.new())
    assert mask.dataset["event_membership"].attrs["input_end"].startswith("2000-06-25")
    window = mask.dataset.sel(time=slice(None, "2000-06-20"))
    assert bool(window["joined_gap"].sel(time="2000-06-20"))   # joined because of the 21st on
    cropped = xhw.XMask.from_dataset(window, grid=mask.grid, definition=mask.definition,
                                     baseline=mask.baseline, provenance=mask.provenance)
    with pytest.raises(xhw.ValidationError, match="do not select the window afterwards"):
        xhw.build_catalog(cropped, analysis_mode="monitoring")
    # without the record, whatever its provenance, the mask is undated
    del window["event_membership"].attrs["input_end"]
    undated = xhw.XMask.from_dataset(window, grid=mask.grid, definition=mask.definition,
                                     baseline=mask.baseline, provenance=xhw.Provenance.new())
    with pytest.raises(xhw.ValidationError, match="declare it on a mask built by hand"):
        xhw.build_catalog(undated, analysis_mode="monitoring")


def test_reference_window_outside_the_nanosecond_range_does_not_wrap():
    from xhw._baseline import _reference_mask
    times = np.arange(np.datetime64("1984-01-01"), np.datetime64("2036-01-01"),
                      np.timedelta64(30, "D")).astype("datetime64[ns]")
    old = baseline(reference_period=("1400-01-01", "1450-12-31"))
    assert not _reference_mask(times, old).any()
    inside = _reference_mask(times, baseline())                 # 1970-1999
    assert inside.any() and (times[inside] < np.datetime64("2000-01-01", "ns")).all()


def test_available_before_accepts_year_and_month_dates():
    spec = baseline()                                           # reference ends 1999-12-31
    assert spec.available_before(np.datetime64("2000", "Y"))
    assert spec.available_before(np.datetime64("2000-01", "M"))
    assert not spec.available_before(np.datetime64("1999-12", "M"))


# --- a mask built by hand declares the end of its data ------------------------------

def hand_mask_dataset():
    exc = np.array([0, 1, 1, 1, 1, 1, 0, 0], bool)
    mask = point_mask(np.where(exc, 13.0, 10.0), exc, exc, np.zeros(8, bool),
                      definition=hobday())
    ds = mask.dataset
    for name in ("event_membership", "joined_gap"):
        del ds[name].attrs["input_end"]            # as a caller would build it
    return mask, ds


def test_a_hand_mask_without_the_declaration_is_rejected_in_monitoring():
    mask, ds = hand_mask_dataset()
    undeclared = xhw.XMask.from_dataset(ds, grid=mask.grid, definition=mask.definition,
                                        baseline=mask.baseline, provenance=mask.provenance)
    with pytest.raises(xhw.ValidationError, match=r"from_dataset\(\.\.\., input_end=\.\.\.\)"):
        xhw.build_catalog(undeclared, analysis_mode="monitoring")
    xhw.build_catalog(undeclared, analysis_mode="retrospective")


def test_input_end_declares_the_end_on_both_layers_and_monitoring_accepts_it(tmp_path):
    mask, ds = hand_mask_dataset()
    declared = xhw.XMask.from_dataset(ds, grid=mask.grid, definition=mask.definition,
                                      baseline=mask.baseline, provenance=mask.provenance,
                                      input_end="2000-01-08")
    for name in ("event_membership", "joined_gap"):
        assert declared.dataset[name].attrs["input_end"] == "2000-01-08"
        assert "input_end" not in ds[name].attrs                # the caller's data untouched
    cat = xhw.build_catalog(declared, analysis_mode="monitoring").dataset
    assert int(cat["qualified"].sum()) == 1
    # it survives a netCDF round trip
    path = tmp_path / "mask.nc"
    declared.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf") as opened:
        again = xhw.XMask.from_dataset(opened.load())
    assert again.dataset["event_membership"].attrs["input_end"] == "2000-01-08"
    xhw.build_catalog(again, analysis_mode="monitoring")


def test_declaring_the_end_of_a_mask_file_of_schema_01_makes_it_02():
    """`input_end` is an attribute of schema 0.2: a 0.1 file that gains it is no longer 0.1."""
    mask, _ = hand_mask_dataset()
    ds = mask.to_dataset().assign_attrs(xhw_schema_version="0.1")
    for name in ("event_membership", "joined_gap"):     # as a mask file of 0.0.1
        ds[name].attrs = {k: v for k, v in ds[name].attrs.items()
                          if k not in ("input_start", "input_end")}
    assert xhw.XMask.from_dataset(ds).schema_version == "0.1"
    declared = xhw.XMask.from_dataset(ds, input_end="2000-01-08")
    assert declared.schema_version == "0.2"
    assert declared.to_dataset().attrs["xhw_schema_version"] == "0.2"


def test_a_declared_end_after_the_window_is_rejected_in_monitoring():
    mask, ds = hand_mask_dataset()
    later = xhw.XMask.from_dataset(ds, grid=mask.grid, definition=mask.definition,
                                   baseline=mask.baseline, provenance=mask.provenance,
                                   input_end=np.datetime64("2000-01-12"))
    with pytest.raises(xhw.ValidationError, match="do not select the window afterwards"):
        xhw.build_catalog(later, analysis_mode="monitoring")


@pytest.mark.parametrize("value, match", [
    ("2000-01-07", "before the last day"),
    ("not a date", "is not a date"),
    (20000108, "ISO string or a numpy datetime64"),
])
def test_input_end_must_be_a_date_not_before_the_last_day(value, match):
    mask, ds = hand_mask_dataset()
    with pytest.raises(xhw.ValidationError, match=match):
        xhw.XMask.from_dataset(ds, grid=mask.grid, definition=mask.definition,
                               baseline=mask.baseline, provenance=mask.provenance,
                               input_end=value)


def test_a_recorded_end_cannot_be_declared_again_with_another_value():
    mask = detected_series("2000-06-25")
    ds = mask.dataset
    kwargs = dict(grid=mask.grid, definition=mask.definition, baseline=mask.baseline,
                  provenance=mask.provenance)
    with pytest.raises(xhw.ValidationError, match="already records input_end"):
        xhw.XMask.from_dataset(ds, **kwargs, input_end="2000-06-30")
    xhw.XMask.from_dataset(ds, **kwargs, input_end="2000-06-25")   # the same value is fine


# --- a mask selected after detect: its edge events are cut, not wrong ---------------

def two_runs_mask(missing_gap: bool = False) -> xhw.XMask:
    """Runs on 15-19 and 21-25 June 2000 joined over the 20th (max gap 2), detected 1-30 June.
    With `missing_gap` the 20th is missing data, joined as a non-exceedance."""
    time = np.arange(np.datetime64("1970-01-01"), np.datetime64("2000-07-01"))
    n = np.arange(time.size)
    v = 20.0 + np.sin(2 * np.pi * n / 365.25)
    for a, b in (("2000-06-15", "2000-06-19"), ("2000-06-21", "2000-06-25")):
        v[(time >= np.datetime64(a)) & (time <= np.datetime64(b))] += 3.0
    if missing_gap:
        v[time == np.datetime64("2000-06-20")] = np.nan
    ds = xr.Dataset({"sst": ("time", v, {"units": "degC"}), "domain_mask": ((), True)},
                    coords={"time": time.astype("datetime64[ns]"), "lat": -12.0, "lon": -77.5})
    policy = {"missing_policy": "as_non_exceedance"} if missing_gap else {}
    fitted = xhw.fit_baseline(ds, variable="sst", grid=grid(), baseline=baseline(),
                              definition=hobday(**policy))
    return xhw.detect(ds.sel(time=slice("2000-06-01", None)), variable="sst", grid=grid(),
                      definition=hobday(max_gap_days=2, **policy), baseline_result=fitted)


def selected(mask: xhw.XMask, start: str, end: str) -> xhw.XMask:
    return xhw.XMask.from_dataset(mask.dataset.sel(time=slice(start, end)), grid=mask.grid,
                                  definition=mask.definition, baseline=mask.baseline,
                                  provenance=mask.provenance)


@pytest.mark.parametrize("start, end, first, last, side", [
    ("2000-06-01", "2000-06-17", "2000-06-15", "2000-06-17", "right"),   # 3 days, cut at the end
    ("2000-06-01", "2000-06-20", "2000-06-15", "2000-06-20", "right"),   # ends on the joined gap
    ("2000-06-24", "2000-06-30", "2000-06-24", "2000-06-25", "left"),    # 2 days, cut at the start
    ("2000-06-20", "2000-06-20", "2000-06-20", "2000-06-20", "both"),    # only the gap day
])
def test_selected_mask_keeps_cut_events_censored(start, end, first, last, side):
    mask = two_runs_mask()
    assert mask.dataset["event_membership"].attrs["input_start"].startswith("2000-06-01")
    cut = selected(mask, start, end)
    cut.check_invariants()                               # cut runs are not invariant errors
    cat = xhw.build_catalog(cut, analysis_mode="retrospective").dataset
    assert cat.sizes["event"] == 1 and bool(cat["qualified"].item())
    assert str(cat["start"].values[0])[:10] == first and str(cat["end"].values[0])[:10] == last
    assert bool(cat["left_censored"].item()) == (side in ("left", "both"))
    assert bool(cat["right_censored"].item()) == (side in ("right", "both"))


def test_a_selection_holding_only_missing_days_gives_an_event_without_values():
    """The window keeps only the missing day joined into the event: the event exists (cut on
    both sides) but has no observed day, so its metrics are NaN/NaT instead of NumPy's
    "All-NaN slice" error (np.nanargmax) or warnings (np.nanmean)."""
    mask = two_runs_mask(missing_gap=True)
    cut = selected(mask, "2000-06-20", "2000-06-20")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        cat = xhw.build_catalog(cut, analysis_mode="retrospective").dataset
    assert cat.sizes["event"] == 1 and int(cat["n_missing_days"].item()) == 1
    assert bool(cat["left_censored"].item()) and bool(cat["right_censored"].item())
    assert np.isnat(cat["peak_date"].values[0])
    for name in ("intensity_max", "intensity_mean", "intensity_std", "intensity_cumulative",
                 "intensity_cumulative_rel_threshold", "temperature_max", "temperature_mean",
                 "rate_onset", "rate_decline"):
        assert np.isnan(cat[name].item()), name
    whole = xhw.build_catalog(mask, analysis_mode="retrospective").dataset  # 15-25 June
    assert int(whole["n_missing_days"].item()) == 1
    assert np.isfinite(whole["intensity_max"].item())


def test_a_short_membership_run_not_cut_by_a_selection_is_still_an_error():
    exc = np.array([0, 0, 0, 0, 0, 1, 1, 1], bool)           # 3 days at the end, min 5
    mask = point_mask(np.where(exc, 13.0, 10.0), exc, exc, np.zeros(8, bool),
                      definition=hobday())                   # declares input_end = last day
    with pytest.raises(xhw.InvariantError, match="shorter than min_duration"):
        mask.check_invariants()



# --- selections that cut events, warnings and numeric edge cases ----------------------------

def declared(mask, ds, **kwargs) -> xhw.XMask:
    return xhw.XMask.from_dataset(ds, grid=mask.grid, definition=mask.definition,
                                  baseline=mask.baseline, provenance=mask.provenance, **kwargs)


def test_input_end_cannot_hide_a_later_end_recorded_on_the_joined_gaps():
    """the bridge layer may record a later end than the membership; declaring the
    membership's end must not overwrite it, and monitoring reads the later one."""
    mask, ds = hand_mask_dataset()
    ds["joined_gap"].attrs["input_end"] = "2000-01-12T00:00:00"
    with pytest.raises(xhw.ValidationError, match="joined_gap already records input_end"):
        declared(mask, ds, input_end="2000-01-08")
    ds["event_membership"].attrs["input_end"] = "2000-01-08T00:00:00"
    with pytest.raises(xhw.ValidationError, match="detected with data up to 2000-01-12"):
        xhw.build_catalog(declared(mask, ds), analysis_mode="monitoring")


@pytest.mark.parametrize("end", ["2262-04-12T00:00:00.000000000",
                                 "2262-04-12T00:00:00.000000000Z",
                                 "2262-04-12 00:00:00.000000000",
                                 "2262-04-12T05:00:00.000000000+05:00"])
def test_an_input_end_beyond_2262_with_nanoseconds_is_read_exactly(end):
    """NumPy reads nine fraction digits as nanoseconds and wraps to 1677; the end must
    stay after the window, so monitoring refuses it."""
    mask, ds = hand_mask_dataset()
    late = declared(mask, ds, input_end=end)
    assert late.dataset["event_membership"].attrs["input_end"].startswith("2262")
    with pytest.raises(xhw.ValidationError, match="detected with data up to 2262"):
        xhw.build_catalog(late, analysis_mode="monitoring")


def test_a_short_membership_without_a_recorded_cut_is_not_catalogued():
    """a window edge alone is no proof that a selection cut the event."""
    exc = np.array([0, 0, 0, 0, 0, 1, 1, 1], bool)        # 3 days at the end, min 5
    mask = point_mask(np.where(exc, 13.0, 10.0), exc, exc, np.zeros(8, bool),
                      definition=hobday())                  # input_end = last day: no cut
    for mode in ("retrospective", "monitoring"):
        with pytest.raises(xhw.InvariantError, match="does not record that a selection cut"):
            xhw.build_catalog(mask, analysis_mode=mode)


def test_catalog_counts_are_never_negative():
    """a cut event may have no exceedance day, but never a negative count."""
    cut = selected(two_runs_mask(), "2000-06-20", "2000-06-20")   # only the joined gap day
    ds = xhw.build_catalog(cut, analysis_mode="retrospective").to_dataset()
    assert int(ds["n_exceedance_days"].item()) == 0 and int(ds["n_joined_gap_days"].item()) == 1
    ds["n_exceedance_days"] = ds["n_exceedance_days"] - 1
    ds["n_joined_gap_days"] = ds["n_joined_gap_days"] + 1      # the duration still adds up
    with pytest.raises(xhw.InvariantError, match="negative counts"):
        xhw.EventCatalog.from_dataset(ds).check_invariants()


def test_a_forecast_mask_selected_before_its_forecast_days_ends_on_the_window():
    """the right edge of the selection is an observed day: window_end, not the horizon."""
    f8 = ALL["F8"]().mask                               # forecast from 2026-09-21
    cut = selected(f8, "2026-09-17", "2026-09-20")
    cut.check_invariants()
    cat = xhw.build_catalog(cut, analysis_mode="retrospective").dataset
    assert int(cat["censor_reason"].item()) == 2 and not bool(cat["contains_forecast"].item())


def test_categories_of_a_low_precision_input_do_not_overflow():
    """in float16 the ratio 10 / 1e-5 overflowed (and warned); the category is extreme."""
    exc = np.array([0, 1, 1, 1, 1, 1, 0], bool)
    base = point_mask(np.where(exc, 10.0, 0.0), exc, exc, np.zeros(7, bool),
                      definition=hobday(), threshold=1e-5, reference=0.0)
    ds = base.dataset
    for name in ("temperature", "threshold", "reference"):
        ds[name] = ds[name].astype(np.float16)
    mask = declared(base, ds)
    assert mask.dataset["threshold"].dtype == np.float16
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        cat = xhw.build_catalog(mask, analysis_mode="retrospective").dataset
    assert int(cat["category_max"].item()) == 4 and int(cat["days_category_4"].item()) == 5
