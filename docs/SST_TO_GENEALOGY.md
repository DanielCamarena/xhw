# From SST to genealogy in one session

[Index](README.md) · [Next: objects and genealogy →](OBJECTS.md)

This guide builds every stage on one synthetic dataset: 34 years of daily SST on an
8 × 8 grid, a baseline and threshold, detection, the per-cell event catalog, daily
patches, overlap tracking and the lineage graph. The snippets form a single Python
session that runs top to bottom, as is, from a source checkout; they need no data files.
The core install of the quick start runs every block except the plot, which also needs
Matplotlib (`python -m pip install matplotlib`, or the `.[dev]` extra); skip that block if you
do not want it.
The [quick start](../README.md#quick-start) and [getting started](GETTING_STARTED.md)
come first; the [processing guide](PIPELINE.md) explains each stage in depth.

## The complete worked example

This extends the [quick start](../README.md#quick-start) to every stage. The block below runs as is. It
builds 34 years of daily SST on an 8 × 8 grid and injects a warm patch in June 2015 whose middle
row cools for a week, so the patch splits in two and merges again. To use your own data, follow
[the recipe for your own daily file](../examples/README.md#your-own-daily-file): it opens your
file, adds a `domain_mask` and a `cell_area`, and declares your own source and reference period.

```python
import numpy as np
import xarray as xr

import xhw

# --- 1. Daily temperature on a small surface grid --------------------------------------
time = np.arange(np.datetime64("1982-01-01"), np.datetime64("2016-01-01"))
lat, lon = np.arange(-12.0, -4.0), np.arange(-82.0, -74.0)
day_of_year = (time - time.astype("datetime64[Y]")).astype(int)
season = 20 + 3 * np.sin(2 * np.pi * day_of_year / 365.25)
rng = np.random.default_rng(0)
sst = season[:, None, None] + rng.normal(0, 0.5, (time.size, lat.size, lon.size))
start = int(np.flatnonzero(time == np.datetime64("2015-06-01"))[0])
sst[start:start + 20, 2:5, 2:7] += 4.0       # a 3 x 5 warm patch for 20 days ...
sst[start + 7:start + 14, 3, 2:7] -= 4.0     # ... whose middle row cools for a week

area = (6_371_000.0**2 * np.deg2rad(1.0)
        * np.abs(np.sin(np.deg2rad(lat + 0.5)) - np.sin(np.deg2rad(lat - 0.5))))
ds = xr.Dataset(
    {"sst": (("time", "lat", "lon"), sst, {"units": "degC"}),
     "domain_mask": (("lat", "lon"), np.ones((lat.size, lon.size), bool)),
     "cell_area": (("lat", "lon"), np.repeat(area[:, None], lon.size, 1), {"units": "m2"})},
    coords={"time": time.astype("datetime64[ns]"), "lat": lat, "lon": lon},
)

# --- 2. Declare the grid, the data source and the scientific choices ------------------
grid = xhw.GridSpec(
    support="surface", topology="structured", time_dim="time", spatial_dims=("lat", "lon"),
    coords=xhw.CoordRoles(lat="lat", lon="lon"), calendar="standard", frequency="1D",
    time_axes="single", periodic_x=False,
    cell_measure=xhw.CellMeasure(kind="area", var="cell_area", units="m2"),
    vertical=None, domain="ocean", domain_mask="domain_mask", domain_fraction=None,
    native=xhw.NativeGrid(product="synthetic", resolution="1 degree", is_native=True))
grid.check(ds)

source = xhw.SourceRef(dataset_id="synthetic:readme", variable="sst",
                       accessed="2026-10-11", product_status="final")
baseline = xhw.BaselineSpec(               # Hobday et al. (2016) fixed climatology
    method="fixed_climatology", computed_on="temperature",
    reference_period=("1983-01-01", "2012-12-31"), source=source,
    doy_window_days=11, smoothing_window_days=31, percentile_estimator="hyndman_fan_7",
    leap_day_policy="hobday_366_interp", min_samples=264,
    fit_mode="retrospective", available_until=None)
definition = xhw.DefinitionSpec(           # MHW: > P90 for >= 5 days, gaps <= 2 days joined
    profile="hobday2016", phenomenon="mhw", variable="sea_surface_temperature",
    combination="single", daily_statistic="native", day_definition="native",
    tail="upper", comparator=">", threshold_kind="percentile", percentile=90.0,
    absolute_threshold=None, min_duration_days=5, max_gap_days=2,
    join_rule="qualify_then_join", missing_policy="as_non_exceedance",
    season_months=None, category_scheme="hobday2018")

# --- 3. Baseline and threshold -> detection -> per-cell event catalog ----------------
fitted = xhw.fit_baseline(ds, variable="sst", grid=grid, baseline=baseline,
                          definition=definition)
mask = xhw.detect(ds, variable="sst", grid=grid, definition=definition,
                  baseline_result=fitted)
catalog = xhw.build_catalog(mask, analysis_mode="retrospective")

# --- 4. Daily patches -> overlap tracking -> genealogy --------------------------------
recipe = xhw.SpatialRecipe(input_layer="event_membership", steps=(
    xhw.RecipeStep.segment(footprint=xhw.Footprint.connected(1),
                           min_area=xhw.MinArea.none()),
    xhw.RecipeStep.track(min_overlap=0.1, max_gap_days=0, min_duration_days=5),
))
objects = xhw.build_objects(mask, recipe=recipe)
graph = xhw.build_lineage(objects, field=mask.intensity(), weighted=True)

largest = int(np.argmax(graph.dataset.event_area_days.values))     # by area x days
event = int(graph.dataset.event_number.values[largest])
series = graph.series(spacetime_event=event)         # daily area, intensity, ...
print(catalog.dataset.sizes["event"], "per-cell events;",
      graph.dataset.sizes["spacetime_event"], "spacetime events;",
      f"largest lasts {int(graph.dataset.event_duration_days.values[largest])} days")
```

Plot the products with xarray and Matplotlib (optional: install it first, as said above). xHW
has no plotting API of its own; the
[plotting guide](PLOTTING.md) collects ready-made recipes.

```python
import matplotlib.pyplot as plt

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
valid_days = mask.dataset.valid.sum("time")
frequency = 100 * (mask.dataset.event_membership & mask.dataset.valid).sum("time")
(frequency / valid_days.where(valid_days > 0)).plot(ax=left, cbar_kwargs={"label": "% of valid days"})
left.set_title("MHW frequency")
(series.area / 1e6).plot(ax=right)
right.set(title=f"Spacetime event {event}", ylabel="Occupied area (km²)")
plt.show()
```

---

## Stage by stage

These snippets continue the session of the [complete worked example](#the-complete-worked-example).

### 1. Baseline and threshold

`fit_baseline` returns a `BaselineResult`, not events. The fixed climatology pools an
11-day window around each day of the year over the reference period, takes the
90th percentile, and smooths it with a 31-day moving average:

```python
clim = fitted.dataset
print(clim.reference.dims)                  # ('dayofyear', 'lat', 'lon') for a fixed baseline
print(float(clim.threshold.isel(dayofyear=180, lat=3, lon=3)), "degC on day 181")
fitted.check_invariants()
```

Dynamic baselines model a trend and a seasonal cycle, then add a percentile of the
residual:

```text
temperature = trend + seasonal + residual
reference(t) = trend(t) + seasonal(t)
threshold(t) = reference(t) + percentile_p(residual | day of year)
```

```python
from dataclasses import replace

detrended = replace(baseline, method="detrended",
                    params=(("trend_degree", 1), ("n_harmonics", 3)))
fitted_dynamic = xhw.fit_baseline(ds, variable="sst", grid=grid,
                                  baseline=detrended, definition=definition)
print(fitted_dynamic.dataset.threshold.dims)   # ('time', 'lat', 'lon'): varies in time
```

See [Baseline types](../README.md#baseline-types) for the seven methods and their engines.

### 2. Detection

`detect` compares each valid day with its threshold, keeps runs of at least
`min_duration_days`, and joins runs separated by up to `max_gap_days`. The result is
an `XMask` whose layers stay separate:

| Variable | Meaning |
|---|---|
| `exceedance` | The temperature is beyond the threshold on that day |
| `event_membership` | The day belongs to a qualifying event, including joined gap days |
| `joined_gap` | Membership without exceedance (a short cool or missing day inside an event) |
| `valid` | Temperature, baseline and data quality allow interpretation |
| `invalid_reason` | Bit flags: 1 outside domain, 2 missing, 4 undefined baseline, 8 few samples, 16 low quality |

```python
cell = mask.dataset.isel(lat=3, lon=3).sel(time=slice("2015-06-01", "2015-06-25"))
print({name: int(cell[name].sum()) for name in ("exceedance", "event_membership", "joined_gap")})
intensity = mask.intensity()                # temperature − reference, signed
```

### 3. Temporal catalog

```python
table = catalog.dataset[["start", "end", "duration_days", "intensity_max", "category_max"]]
print(table.sortby("duration_days", ascending=False).isel(event=slice(0, 3)))
catalog.check_against(mask)
```

One row per event **and cell**: counting rows is not the same as counting distinct
spatial heatwaves. That is what the object and genealogy stages do.

### 4. Objects, tracking and genealogy

The default recipe (`SpatialRecipe.default()`) segments exceedances into face-connected
patches of at least 4 grid cells, day by day. It requires no duration and does **not** track.
Tracking is an explicit last step. In this example it links patches on consecutive days
(`max_gap_days=0`) when they share at least 10% of the area of the smaller patch
(`min_overlap=0.1`):

```python
print(objects.dataset[["object_time", "object_area", "object_cells"]].to_dataframe().head())
print(graph.dataset.sizes["branch"], "branches;",
      int(graph.dataset.is_split.sum()), "splits;", int(graph.dataset.is_merge.sum()), "merges")
edges = graph.transitions()                 # the links kept, with their overlap measures
maps = graph.maps(objects, spacetime_event=event)    # footprint and occupied days per cell
```

A branch is a chain of one-to-one links; a split or merge ends a branch and starts new
ones. A spacetime event is a connected group of linked patches. See
[objects and genealogy](OBJECTS.md) and [metrics](METRICS.md).

---

## Other event types

`DefinitionSpec.phenomenon` selects what is detected; the table of phenomena is in the
[README](../README.md#event-types). These definitions build on `definition` and `replace`
from the session above. The other fields state the rule explicitly, because a profile name
alone does not fill in scientific choices.

```python
mcs = replace(definition, profile="schlegel2021", phenomenon="mcs", tail="lower",
              comparator="<", percentile=10.0, category_scheme="schlegel2021")
above_28 = replace(definition, profile="absolute_28C", threshold_kind="absolute",
                   percentile=None, absolute_threshold=(28.0, "degC"), category_scheme=None)

ahw_common = dict(phenomenon="ahw", day_definition="offset:-05:00", tail="upper",
                  comparator=">", threshold_kind="percentile", absolute_threshold=None,
                  min_duration_days=3, max_gap_days=0, join_rule="qualify_then_join",
                  missing_policy="as_non_exceedance", season_months=None,
                  category_scheme=None)
tx90 = xhw.DefinitionSpec(profile="perkins2013_tx90", variable="tx_daily",
                          combination="single", daily_statistic="max", percentile=90.0,
                          **ahw_common)
tx_and_tn90 = xhw.DefinitionSpec(
    profile="xhw_txtn90", variable="tx_daily&tn_daily", combination="and_daily",
    daily_statistic="native", percentile=None,
    components=(xhw.DailyComponent(variable="tx_daily", daily_statistic="max",
                                   percentile=90.0, lag_days=0),
                xhw.DailyComponent(variable="tn_daily", daily_statistic="min",
                                   percentile=90.0, lag_days=0)),
    **ahw_common)
```

For AHW, hourly data is first reduced to local days with `aggregate_daily`. It records
which clock the timestamps use and how many samples each day had. The
[ERA5 tutorial](https://github.com/DanielCamarena/xhw-benchmark/blob/main/docs/TUTORIALS.md#era5) in xhw-benchmark runs all four AHW
profiles over land and ocean air.

## Other baselines

`BaselineSpec.method` selects the reference; the seven methods, their defaults and engines are
tabulated in the [README](../README.md#baseline-types). Method parameters go in the `params`
tuple, and unknown parameters raise `ValidationError` when fitting. These variants use
`baseline` and `detrended` from the session above.

```python
robust_stl = replace(baseline, method="stl",
                     params=(("engine", "statsmodels"), ("robust", 1)))
causal = replace(detrended, fit_mode="causal", available_until="2012-12-31",
                 params=(("causal_scheme", "cutoff"), ("max_extrapolation_days", 30)))
corrected = replace(baseline, in_base_correction="leave_one_year_out")
```

The [baseline guide](BASELINES.md) covers memory cost, causal limits and the measured
differences between engines.

---

## Where to go next

- [Objects and genealogy](OBJECTS.md): recipes, tracking policies and how to read the lineage graph.
- [Metrics](METRICS.md): sizes, intensities and frequencies for each branch and spacetime event.
- [Plotting](PLOTTING.md): maps, series and genealogy diagrams.
- [Examples by task](../examples/README.md): the recipe for your own daily file and every tutorial.
