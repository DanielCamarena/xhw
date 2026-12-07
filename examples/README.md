# Examples

These files are for reading, running and adapting. They are not installed with xHW
(`pip install xhw` brings only the library): run them from a checkout of this repository. Every
example generates its own input, so none of them needs a data file, credentials or a network
connection. The real-data cases (OISST, OSTIA, ERA5, GLORYS) are in the companion project
[xhw-benchmark](https://github.com/DanielCamarena/xhw-benchmark).

## What each file is for

```
 ENTRY POINTS: run them                            SUPPORT: imported by the entry points
 ┌──────────────────────────────────────────┐     ┌──────────────────────────────────────────┐
 │ 1 quickstart.py                          │     │ profiles.py      the four contracts:      │
 │   one point, one known 10-day event      │◄────│   surface_grid, point_grid,               │
 │                                          │     │   marine_definition, fixed_baseline,      │
 │ 2 your own file: the recipe below        │◄────│   example_profiles (MCS, TX90, TN90...)   │
 │                                          │     │                                           │
 │ 3 synthetic.py + .ipynb                  │◄────│ synthetic_data.py  generated fields and   │
 │   every stage, hand-checkable            │     │   their contracts (seeded, no files)      │
 │   synthetic_peru.py + .ipynb             │     │ plotting.py      Matplotlib recipes       │
 │   a realistic field: MHW/MCS, baselines, │     │ exploration.py   animations, HTML views   │
 │   objects and genealogy                  │     │ _report.py       run report (JSON)        │
 │                                          │     │ provenance.py    code fingerprints        │
 │ 4 api_walkthrough.py                     │     └──────────────────────────────────────────┘
 │   inspection, ingestion, serialization   │     INFRASTRUCTURE: execute_notebooks.py,
 └──────────────────────────────────────────┘     requirements*.txt
```

| Your question | File |
|---|---|
| Does the installation work? | [quickstart.py](quickstart.py) |
| How do I run it on my own file? | [The recipe below](#your-own-daily-file) |
| What does each stage produce, from the mask to the genealogy? | [synthetic.py](synthetic.py), [synthetic.ipynb](synthetic.ipynb) |
| What does it look like on a field like a real one? | [synthetic_peru.py](synthetic_peru.py), [synthetic_peru.ipynb](synthetic_peru.ipynb) |
| Which functions are there, and how are products saved and read? | [api_walkthrough.py](api_walkthrough.py) |
| Where are the contracts written out in full? | [profiles.py](profiles.py) |

## You decide a few things; the profile fixes the rest

xHW needs no profile file: an analysis declares four contracts (grid, source, definition and
baseline) in full, and every product records them. [profiles.py](profiles.py) groups the ones the
tutorials use so that they are not typed out every time. It is example code, not a library
default; its values do not change with xHW releases. Read it, adapt it in your own code, or write
the contracts yourself as the [API reference](../docs/API.md) describes.

A marine heatwave in the sense of Hobday et al. (2016) is defined, for each cell, by a threshold
for each day of the year $d$ and a daily exceedance:

$$\theta(d) = \text{smooth}_{31}\Big[\,Q_{0.90}\big(\{T(t) : t \in \text{reference},\ |t - t_y(d)| \le 5 \text{ days},\ t_y(d) \in \text{reference}\}\big)\Big],
\qquad E(t) = \big[\,T(t) > \theta(\text{doy}(t))\,\big]$$

where $t_y(d)$ is day $d$ of year $y$. Both the centre $t_y(d)$ and the values $t$ lie inside the
reference period, and the window counts calendar days, so around 1 January it takes the end of
December of the previous year; only valid values enter. The 29 February threshold is interpolated
from 28 February and 1 March, and the 31-day smoothing wraps around the year. Runs of exceedance
$E$ lasting at least $D = 5$ days are events, and events separated by at most $G = 2$ days are
joined (qualify first, then join). Of all these choices, only a few are yours:

| Choice | Value in `profiles.py` | Who decides |
|---|---|---|
| Your file: variable, units, `lat`/`lon` names, ocean mask, cell area | — | You, always (`surface_grid`) |
| Where the data come from: product, version, access date | — | You, always (`SourceRef`) |
| Reference period | your choice; the tutorials use 30-year periods, as Hobday et al. recommend when possible | You, always (`fixed_baseline`) |
| Percentile, minimum duration $D$, maximum gap $G$ | 90, 5, 2 (Hobday et al. 2016) | You, when your question needs it (`marine_definition`) |
| Minimum valid samples per window | 264, a choice of xHW's examples: 80 % of the 330 values of a complete 11-day window over 30 years | You, any time; set it again when the reference is not 30 years (`fixed_baseline(..., min_samples=...)`) |
| ±5-day window, 31-day smoothing, percentile estimator, 29 February rule, join order | as in Hobday et al. (2016) | The profile |

For cold spells, `marine_definition(cold=True)` uses the 10th percentile and the lower tail
(Schlegel et al. 2021).

## Your own daily file

**[Before adapting this recipe, check which values you must supply](#you-decide-a-few-things-the-profile-fixes-the-rest)**:
the grid (variable names, domain mask, cell area), the source (product, version, access date), the
reference period, and `min_samples` when the reference is not 30 years. The 0.25° spacing, OISST
source and 1991–2020 reference below are examples, not defaults.

The recipe below fits a regular daily grid with `lat` and `lon` as dimensions, such as NOAA
OISST v2.1: `sst(time, lat, lon)` in °C. A grid with `y`/`x` dimensions and 2-D latitude and
longitude needs a `GridSpec` written out (see the [API](../docs/API.md#gridspec)). Run it from this
folder, or put `profiles.py` where Python can import it. Opening a NetCDF-4 file needs
`h5netcdf[h5py]` or `netCDF4`, which the core installation does not include.

```python
import numpy as np
import xarray as xr
from profiles import fixed_baseline, marine_definition, surface_grid

import xhw

ds = xr.open_dataset("my_sst.nc")                   # daily sst(time, lat, lon), units degC

# The grid needs a static boolean domain mask and the cell area in m2. Here the ocean is every
# cell with at least one value, and the area follows from a regular 0.25-degree spacing.
ds["domain_mask"] = ds["sst"].notnull().any("time")
step, radius = np.deg2rad(0.25), 6_371_000.0
lat = np.deg2rad(ds["lat"])
area = radius**2 * step * np.abs(np.sin(lat + step / 2) - np.sin(lat - step / 2))
ds["cell_area"] = area.broadcast_like(ds["domain_mask"]).assign_attrs(units="m2")

grid = surface_grid(product="NOAA OISST v2.1", resolution="0.25 degree")
grid.check(ds)                                      # names, daily axis, mask and area
source = xhw.SourceRef(dataset_id="noaa:oisst-v2.1", variable="sst",
                       accessed="2026-11-29", product_status="final")
definition = marine_definition()                    # > P90 for >= 5 days, gaps <= 2 joined
baseline = fixed_baseline(source, "1991-01-01", "2020-12-31")   # needs these years in ds

fitted = xhw.fit_baseline(ds, variable="sst", grid=grid, baseline=baseline,
                          definition=definition)
mask = xhw.detect(ds, variable="sst", grid=grid, definition=definition, baseline_result=fitted)
catalog = xhw.build_catalog(mask, analysis_mode="retrospective")

# The events of the cell nearest to 9.1 S, 78.6 W (longitudes in -180..180 or 0..360)
i = int(np.abs(ds["lat"].values + 9.1).argmin())
j = int(np.abs((ds["lon"].values + 78.6 + 180) % 360 - 180).argmin())
here = (catalog.dataset["index_lat"] == i) & (catalog.dataset["index_lon"] == j)
rows = catalog.dataset.isel(event=np.flatnonzero(here.values))
print(rows[["start", "end", "duration_days", "intensity_max"]].to_dataframe())
```

Each catalog row is one event at one cell. Keep the `SourceRef` truthful: product, version,
query and checksum are what a reader of your results will rely on (see
[data and provenance](../docs/DATA.md)). For the months of a season, select detected events with
`catalog.select_months((1, 2, 12))`. For patches, tracks and splits and merges, continue with
[objects and genealogy](../docs/OBJECTS.md).

## Run the tutorials

```bash
python -m pip install -r examples/requirements-interactive.txt
python examples/quickstart.py
python examples/synthetic.py --output-dir results/synthetic
python examples/synthetic_peru.py --output-dir results/synthetic_peru
python examples/execute_notebooks.py --output-dir results/notebooks
```

The [tutorials page](../docs/TUTORIALS.md) shows their results; the run records in
[docs/run_records](../docs/run_records) hold the exact specs, versions and checksums.
