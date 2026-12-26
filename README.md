# xHW: thermal extremes, spatial objects and their genealogy

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/DanielCamarena/xhw/blob/main/LICENSE)
![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue.svg)
![Version 0.2.0](https://img.shields.io/badge/version-0.2.0-informational.svg)

**Detect marine heatwaves (MHW), marine cold spells (MCS) and atmospheric heatwaves
(AHW) on the grid you already have, then follow them as connected objects that split
and merge through time.**

xHW is a Python library built on NumPy, xarray and SciPy. It turns daily temperature
into a fitted reference and threshold, a per-cell event mask, an event catalog, daily
spatial patches, optional overlap tracking and a genealogy of branches and spacetime
events. Each product keeps its own evidence: an exceedance, a day joined across a short
gap, and a cell added by spatial processing are stored separately and never confused.

![A constructed event splits into two branches and merges again](https://raw.githubusercontent.com/DanielCamarena/xhw/main/docs/assets/synthetic/genealogy.png)

![Percentage of valid days in MHW and MCS events in a synthetic reconstruction of the SST field off Peru](https://raw.githubusercontent.com/DanielCamarena/xhw/main/docs/assets/synthetic_peru/frequency.png)

*Top: executed synthetic example. One patch splits on day 6 and merges on day 11, giving
four branches and one 15-day spacetime event. Arrows mean overlap, not causation.
Bottom: percentage of valid days inside MHW (P90) and MCS (P10) events in a seeded
synthetic reconstruction of the SST field off Peru, 1991–2025, generated in a second;
it is not an observation. Both figures come from the [tutorials](https://github.com/DanielCamarena/xhw/blob/main/docs/TUTORIALS.md).*

---

## Key features

- **Three phenomena, one model.** MHW and MCS (Hobday et al. 2016 thresholds and
  persistence) and AHW (TX90, TN90 and a joint daily TX+TN profile).
- **Seven baselines.** A fixed seasonal climatology and six dynamic references:
  detrended, shifting, STL, state space, GAM and SSA. All can be fitted retrospectively
  or causally, with optional within-reference correction.
- **Native grids.** Points, lines, surfaces and volumes on structured or curvilinear
  grids, with physical cell measures (m, m², m³). No regridding is required.
- **Explicit evidence.** `exceedance`, `event_membership`, `joined_gap`, `valid` and
  bit-coded `invalid_reason` are separate layers. Missing data is never read as "no event".
- **Objects, tracking and genealogy.** Ordered spatial recipes (morphology, connectivity,
  area filters), overlap tracking, and a lineage graph that keeps every parent and child.
- **Compound events.** Concurrent AHW and MHW/MCS phases per cell, coastal land-sea pair,
  overlapping grids or water column, and a graph of events that meet or follow each other,
  with tracked events on either side. Descriptive: association is not causation. See the
  [compound guide](https://github.com/DanielCamarena/xhw/blob/main/docs/COMPOUND.md).
- **Weighted metrics.** Area- or volume-weighted size, size-time, footprint,
  displacement and signed intensity, for each branch and spacetime event.
- **Reproducible.** Every spec is an immutable, serializable dataclass, and the test suite
  (about 2900 tests) and every tutorial here run offline. Real-data cases, with checksums, live in
  [xhw-benchmark](https://github.com/DanielCamarena/xhw-benchmark).

---

## Quick start

Python 3.13 or newer. Get a source checkout and run the commands from its root:

```bash
git clone https://github.com/DanielCamarena/xhw.git
cd xhw
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install .
python examples/quickstart.py
```

The first line should read:

```text
xHW <version>: known 10-day synthetic event detected
```

`<version>` is the installed version of xHW. A table of events follows. The example generates daily temperature at one point, injects a
10-day warm event and checks that every injected day is detected. Then choose what to do next:

| Next | Go to |
|---|---|
| **My daily SST → a first event catalog** | [The recipe for your own daily file](https://github.com/DanielCamarena/xhw/blob/main/examples/README.md#your-own-daily-file), after checking [which values you must supply](https://github.com/DanielCamarena/xhw/blob/main/examples/README.md#you-decide-a-few-things-the-profile-fixes-the-rest) |
| **See a split and a merge** | [The synthetic tutorial](https://github.com/DanielCamarena/xhw/blob/main/docs/TUTORIALS.md#synthetic) and its [executed notebook](https://github.com/DanielCamarena/xhw/blob/main/examples/synthetic.ipynb) |
| **Every stage in one session, from SST to genealogy** | [SST to genealogy](https://github.com/DanielCamarena/xhw/blob/main/docs/SST_TO_GENEALOGY.md) |
| **Real data, from download to genealogy** | [xhw-benchmark](https://github.com/DanielCamarena/xhw-benchmark): six reproducible cases (OISST, OSTIA, ERA5, GLORYS) with executed notebooks |
| **Any other task** | [All examples and which file to use](https://github.com/DanielCamarena/xhw/blob/main/examples/README.md) |

### Installation options

The quick start installs the core library. Extras add optional engines and the tools the
examples use:

| Extra | Adds | Needed for |
|---|---|---|
| (core) | NumPy, SciPy, xarray, pandas | Everything below, including the vectorized STL, GAM and SSA engines |
| `.[dynamic]` | statsmodels, pygam (not on Python 3.15) | `state_space` baselines and the `statsmodels`/`pygam` reference engines |
| `.[parallel]` | Dask | Lazy temporal operations on chunked data |
| `.[dev]` | pytest, Ruff, numerical test engines, Matplotlib, Plotly and widgets | Complete test suite |
| `examples/requirements-interactive.txt` | Plotly, ipywidgets, Pillow and example tools | GIF and interactive examples |
| `examples/requirements.txt` | Matplotlib, h5netcdf, Jupyter | Tutorials, notebooks and figures |

---

## First detection with a prepared configuration

The core calls from Python, run from the source checkout with the synthetic tutorial's ready
temperature, grid, baseline and event definition (`mhw` is an ordinary variable name):

```python
import sys
sys.path.insert(0, "examples")
from synthetic_data import synthetic_inputs
import xhw

ds, grid, baseline, mhw = synthetic_inputs()
fitted = xhw.fit_baseline(ds, variable="sst", grid=grid, baseline=baseline, definition=mhw)
mask = xhw.detect(ds, variable="sst", grid=grid, definition=mhw, baseline_result=fitted)
mask.check_invariants()
```

`mhw.to_dict()` and `baseline.to_dict()` expose the scientific choices; with a compatible
fitted baseline already prepared, only the final `detect` call is needed. The examples'
`profiles.example_profiles()` also returns MCS, TX90, TN90 and TX+TN configurations; these are
example code, not defaults of the installed API (see
[which values you decide](https://github.com/DanielCamarena/xhw/blob/main/examples/README.md#you-decide-a-few-things-the-profile-fixes-the-rest)).
---

## Core workflow

```text
 daily temperature (xarray)
        │  aggregate_daily()      hourly → daily, with sample counts      (optional)
        │  interpolate_gaps()     short interior gaps, flagged "filled"   (optional)
        ▼
 1. BASELINE      fit_baseline()   ──► BaselineResult  reference + threshold
        ▼
 2. DETECT        detect()         ──► XMask           exceedance, membership, validity
        ├──────────────► build_catalog()  ──► EventCatalog   one row per event and cell
        ▼
 3. OBJECTS       build_objects()  ──► ObjectField     daily patches (+ track IDs if asked)
        ▼
 4. GENEALOGY     build_lineage()  ──► LineageGraph    branches, splits, merges, events
        ▼
 5. ANALYSE       graph.series() / graph.maps() / xarray + Matplotlib (examples/plotting.py)
```

You can stop at any stage: a temporal study ends at the catalog, and a spatial study
can skip tracking because `build_lineage` also works on untracked patches.

| Stage | Function | Input → output | Main choices |
|---|---|---|---|
| Prepare | `aggregate_daily`, `interpolate_gaps`, `GridSpec.check` | Raw samples → regular daily dataset | Units, calendar, day clock, statistic, gap length |
| Baseline | `fit_baseline` | Daily temperature + `BaselineSpec` → `BaselineResult` | Method, reference period, window, estimator, leap days |
| Detect | `detect` | Temperature + baseline + `DefinitionSpec` → `XMask` | Tail, percentile, minimum duration, gaps, missing policy |
| Catalog | `build_catalog` | `XMask` → `EventCatalog` | Retrospective or monitoring mode, censoring |
| Objects | `build_objects` | `XMask` + `SpatialRecipe` → `ObjectField` | Input layer, connectivity, area filter, morphology, order |
| Tracking | `RecipeStep.track` | Daily patches → track IDs | Overlap measure and threshold, object gaps, duration |
| Genealogy | `build_lineage` | `ObjectField` → `LineageGraph` | `LinkPolicy`, merge rule, intensity weighting |
| Compound | `build_compound_phases`, `build_coupling_graph` | Two `XMask` + `EventCatalog` → `CompoundPhase` or `CouplingGraph` | `CouplingSpec`: strategy, spatial rule, membership layer, separation |

Details: [processing guide](https://github.com/DanielCamarena/xhw/blob/main/docs/PIPELINE.md).

---

## Every stage in one session

A runnable session builds 34 years of synthetic daily SST, then walks through baseline and
threshold, detection, the temporal catalog, objects, tracking and genealogy, with plotting and
variants for other event types and baselines. Every stage in one session, from synthetic SST to
genealogy: [SST to genealogy](https://github.com/DanielCamarena/xhw/blob/main/docs/SST_TO_GENEALOGY.md).

---

## Event types

`DefinitionSpec.phenomenon` selects what is detected. The other fields state the rule
explicitly, because a profile name alone does not fill in scientific choices.

| Phenomenon | Typical definition | `tail` / `comparator` | Daily input | Categories |
|---|---|---|---|---|
| **MHW**: marine heatwave | SST > P90, ≥ 5 days, gaps ≤ 2 days | `upper` / `>` | Native daily SST | `hobday2018` (moderate to extreme) |
| **MCS**: marine cold spell | SST < P10, ≥ 5 days, gaps ≤ 2 days | `lower` / `<` | Native daily SST | `schlegel2021` |
| **AHW**: atmospheric heatwave, TX90 | TX > P90, ≥ 3 days | `upper` / `>` | Daily max (`daily_statistic="max"`) | none |
| **AHW**: TN90 | TN > P90, ≥ 3 days | `upper` / `>` | Daily min (`daily_statistic="min"`) | none |
| **AHW**: joint TX+TN | TX and TN both > P90 on the same day (or TN lagged), ≥ 3 days | `upper` / `>` | Two components, `combination="and_daily"` | none |

The threshold can be a percentile (`threshold_kind="percentile"`) or a fixed value
(`threshold_kind="absolute"`, for example `(28.0, "degC")`). Detection always uses the
whole year; `catalog.select_months((1, 2, 12))` selects the events that touch some months (sorted,
unique).

Ready-to-run `DefinitionSpec` variants for MCS, a fixed threshold, TX90 and joint TX+TN are in
[SST to genealogy: other event types](https://github.com/DanielCamarena/xhw/blob/main/docs/SST_TO_GENEALOGY.md#other-event-types).

For AHW, hourly data is first reduced to local days with `aggregate_daily`. It records
which clock the timestamps use and how many samples each day had. The
[ERA5 tutorial](https://github.com/DanielCamarena/xhw-benchmark/blob/main/docs/TUTORIALS.md#era5) in xhw-benchmark runs all four AHW
profiles over land and ocean air.

---

## Baseline types

`BaselineSpec.method` selects the reference. Method parameters go in the `params` tuple.
Unknown parameters raise `ValidationError` when fitting.

| `method` | What it models | Default parameters (0.1.0) | Engines |
|---|---|---|---|
| `fixed_climatology` | Day-of-year percentile over a fixed reference period (Hobday et al. 2016) | Window and smoothing from the spec | core |
| `detrended` | Polynomial trend + annual harmonics (or a climatology of the detrended series) | `trend_degree=1`, `n_harmonics=3`, `seasonal="harmonic"` | core |
| `shifting` | Seasonal mean over a moving window of years: centred on each year when retrospective, only earlier years when causal | `window_years=30`, `min_years=10` | core |
| `stl` | Seasonal-trend decomposition by LOESS (Cleveland et al. 1990) | `trend_window_days=7305`, `seasonal_window="periodic"`, `robust=0` | `engine="vectorized"` (default) or `"statsmodels"` (needed for `robust=1`; cell by cell, slow) |
| `state_space` | Local linear trend + trigonometric seasonality (Kalman smoother) | `n_harmonics=3`, `trend_timescale_days=5600` | statsmodels (`.[dynamic]`) |
| `gam` | Penalized spline trend + cyclic seasonal spline | `trend_splines_per_decade=1.5`, `seasonal_splines=20`, `trend_lam=seasonal_lam=0.6` | `engine="vectorized"` (default) or `"pygam"` |
| `ssa` | Singular spectrum analysis: low-frequency components form the trend | `window_days=5479`, `n_components=12`, `trend_period_days=10958` | core |

Choices that apply to every method:

| Field | Options | Meaning |
|---|---|---|
| `fit_mode` | `retrospective`, `causal` | Causal fitting uses only data available by `available_until` (`causal_scheme="cutoff"` or `"expanding"`); only the days after that date have a threshold free of later data |
| `in_base_correction` | `none`, `leave_one_year_out`, `mean_threshold` | Stops reference years from being judged against a threshold they helped estimate (Zhang et al. 2005); `in_base_rates` gives bootstrap rates |
| `percentile_estimator` | `hyndman_fan_1` … `hyndman_fan_9` | Explicit sample-quantile definition (Hyndman & Fan 1996) |
| `leap_day_policy` | `hobday_366_interp`, `calendar_doy`, `not_applicable` | How February 29 enters the day-of-year climatology |

Examples of robust STL, causal fitting and leave-one-year-out correction with `replace(...)` are in
[SST to genealogy: other baselines](https://github.com/DanielCamarena/xhw/blob/main/docs/SST_TO_GENEALOGY.md#other-baselines).

These defaults reproduce the validated configurations; they are not universally optimal.
The [baseline guide](https://github.com/DanielCamarena/xhw/blob/main/docs/BASELINES.md) covers memory cost, causal limits and the
measured differences between engines.

---

## Spatial and tracking options

| Step | Options |
|---|---|
| Default | `exceedance → segment`: connected patches of each day, at least 4 cells, no duration rule |
| Input layer | `exceedance` (daily evidence) or `event_membership` (after temporal persistence) |
| Connectivity | `Footprint.connected(rank)`: rank 1 = faces (4 on surfaces, 6 in volumes), rank 2/3 add edges and corners; `Footprint.disc(radius_km)`; `Footprint.explicit(offsets)`; `vertical_gap_m` for physical vertical links |
| Morphology | `RecipeStep.morph("open" or "close", footprint)`; changed cells are kept in `added`/`removed` |
| Holes | `RecipeStep.fill_holes(max_cells=...)`: fills what a single patch encloses, without joining patches |
| Area filter | `MinArea.default()` (at least 4 grid cells, `kind="cells"`), `none()`, `percentile`, `domain_fraction`, `absolute_km`/`km2`/`km3` |
| Persistence | `RecipeStep.persist(...)` per cell on the processed geometry |
| Tracking | `RecipeStep.track(min_overlap, max_gap_days, min_duration_days, link_measure=..., join_rule=..., max_shift_km=...)`; `link_measure` is `overlap_smaller`, `iou`, `source_fraction` or `target_fraction`; `analysis_mode` is `retrospective` or `monitoring` |
| Genealogy | `LinkPolicy(measure, threshold, max_gap_days, join_rule, max_shift_km)`; `merge_rule` is `new_event` or `survivor` |
| Other tools | `partition_merges`, `ingest_objects` / `compare_objects` (external labels), `neighbor_fraction` |
| Memory | `scratch_dir=...` keeps the maps of the result in temporary files; `max_working_bytes=...` limits those in memory. Same result ([guide](https://github.com/DanielCamarena/xhw/blob/main/docs/OBJECTS.md#large-domains-memory-or-temporary-files)) |

---

## Data and real-data cases

xHW analyses files you open with xarray; it never downloads data. Everything in this repository
runs offline on synthetic data, in minutes: the tutorials generate their input and the tests need
no files. The real cases live in a companion project, **[xhw-benchmark](https://github.com/DanielCamarena/xhw-benchmark)**:

| Case | Data | What it shows |
|---|---|---|
| OISST Peru | NOAA OISST v2.1, 0.25° | MHW/MCS, fixed versus detrended baseline, objects, genealogy |
| OSTIA versus OISST | Met Office OSTIA at 0.05° and 0.25°, and OISST | Product and resolution effects, in three arms |
| OISST equatorial Pacific | NOAA OISST, Niño 3.4 box (5°S–5°N, 170°W–120°W), 8 000 ocean cells | MHW/MCS and the 2015–16 El Niño as one large object, with its genealogy |
| ERA5 Peru | ERA5 TX/TN, local days | Hourly aggregation, TX90, TN90 and joint TX+TN over land and ocean air |
| GLORYS volume | GLORYS12V1 `thetao` | Voxel detection, vertical connectivity, volumetric genealogy |

That project holds the compressed NetCDF datasets (about 300 MB, as release assets) with two hashes
each, so a copy can be verified even after recompression; their downloaders; the processed products;
and the notebooks. Your own data go through the same stages: see [data and provenance](https://github.com/DanielCamarena/xhw/blob/main/docs/DATA.md).

---

## Examples

**[Choose an example by task](https://github.com/DanielCamarena/xhw/blob/main/examples/README.md)**: which file answers
your question, from checking the installation to running xHW on your own daily file, and which
values you decide yourself. The tutorials:

| Tutorial | Shows | Notebook / script |
|---|---|---|
| **Synthetic** (no data) | Every stage on a hand-checkable field: gaps, morphology, connectivity, one split and one merge | [notebook](https://github.com/DanielCamarena/xhw/blob/main/examples/synthetic.ipynb) · [script](https://github.com/DanielCamarena/xhw/blob/main/examples/synthetic.py) |
| **Synthetic Peru** (no data) | A seeded reconstruction of the OISST case off Peru: MHW and MCS, fixed versus detrended baselines, daily patches, tracking, genealogy | [notebook](https://github.com/DanielCamarena/xhw/blob/main/examples/synthetic_peru.ipynb) · [script](https://github.com/DanielCamarena/xhw/blob/main/examples/synthetic_peru.py) |
| API walkthrough | Ingestion, comparison, partition, in-base rates, serialization | [script](https://github.com/DanielCamarena/xhw/blob/main/examples/api_walkthrough.py) |

The notebooks are saved with their outputs, so they can be read on GitHub. The real-data tutorials
(OISST over Peru and the equatorial Pacific, OSTIA, ERA5, GLORYS) are in [xhw-benchmark](https://github.com/DanielCamarena/xhw-benchmark/blob/main/docs/TUTORIALS.md).

![Area, intensity and occupied days of the largest spacetime event of the synthetic Peru field](https://raw.githubusercontent.com/DanielCamarena/xhw/main/docs/assets/synthetic_peru/metrics.png)

*Largest spacetime event of the synthetic Peru field: occupied area, area-weighted intensity and occupied days per cell.*

---

## Documentation

**[Documentation index](https://github.com/DanielCamarena/xhw/blob/main/docs/README.md)**: routes through the guides and a
page for each task. The main guides:

| Read | To |
|---|---|
| [Getting started](https://github.com/DanielCamarena/xhw/blob/main/docs/GETTING_STARTED.md) | Install and run a first detection |
| [SST to genealogy](https://github.com/DanielCamarena/xhw/blob/main/docs/SST_TO_GENEALOGY.md) | Run every stage in one session, from synthetic SST to the lineage graph |
| [Processing guide](https://github.com/DanielCamarena/xhw/blob/main/docs/PIPELINE.md) | Follow each stage, its inputs, outputs and quality checks |
| [Baselines](https://github.com/DanielCamarena/xhw/blob/main/docs/BASELINES.md) | Choose and configure a reference and threshold |
| [Objects and genealogy](https://github.com/DanielCamarena/xhw/blob/main/docs/OBJECTS.md) | Build patches, track them and read the lineage graph |
| [Metrics](https://github.com/DanielCamarena/xhw/blob/main/docs/METRICS.md) · [Plotting](https://github.com/DanielCamarena/xhw/blob/main/docs/PLOTTING.md) | Compute tables and draw figures |
| [Data](https://github.com/DanielCamarena/xhw/blob/main/docs/DATA.md) · [Tutorials](https://github.com/DanielCamarena/xhw/blob/main/docs/TUTORIALS.md) | Prepare your inputs and run the two synthetic tutorials |
| [API reference](https://github.com/DanielCamarena/xhw/blob/main/docs/API.md) | Look up all 53 public names |
| [Changelog](https://github.com/DanielCamarena/xhw/blob/main/CHANGELOG.md) | See what changed between versions before upgrading |
| [Scientific contract](https://github.com/DanielCamarena/xhw/blob/main/docs/SCIENTIFIC_CONTRACT.md) · [Validation](https://github.com/DanielCamarena/xhw/blob/main/docs/VALIDATION.md) · [Reproducibility](https://github.com/DanielCamarena/xhw/blob/main/docs/REPRODUCIBILITY.md) | Check limits, evidence and recorded runs |

---

## Tests and validation

```bash
python -m pip install ".[dev]"
python -m pytest
python -m ruff check .
```

Tests run offline. They include analytical cases and stored comparisons with
marineHeatWaves, climdex, R and statsmodels STL, ssalib, Ocetrac and marEx; none of
those packages is needed to run them. Reproducing a result is not the same as a
scientific review: each real example states its review status. See
[validation](https://github.com/DanielCamarena/xhw/blob/main/docs/VALIDATION.md) and [capabilities and evidence](https://github.com/DanielCamarena/xhw/blob/main/docs/CAPABILITIES.md).

---

## Citation

Please cite the methods your configuration uses, for example:

- Hobday, A. J. et al. (2016). A hierarchical approach to defining marine heatwaves.
  *Progress in Oceanography* 141, 227–238. [doi:10.1016/j.pocean.2015.12.014](https://doi.org/10.1016/j.pocean.2015.12.014)
- Hobday, A. J. et al. (2018). Categorizing and naming marine heatwaves.
  *Oceanography* 31(2), 162–173. [doi:10.5670/oceanog.2018.205](https://doi.org/10.5670/oceanog.2018.205)
- Perkins, S. E. and Alexander, L. V. (2013). On the measurement of heat waves.
  *Journal of Climate* 26, 4500–4517. [doi:10.1175/JCLI-D-12-00383.1](https://doi.org/10.1175/JCLI-D-12-00383.1)

Complete method references and verified identifiers, including Bonino STL attribution
and Schlegel cold categories, are in the [methodological bibliography](https://github.com/DanielCamarena/xhw/blob/main/docs/REFERENCES.md).
Software and data credit remain in [sources and attribution](https://github.com/DanielCamarena/xhw/blob/main/docs/THIRD_PARTY.md).

---

## License and contact

Copyright 2026 Daniel Camarena. Licensed under [Apache-2.0](https://github.com/DanielCamarena/xhw/blob/main/LICENSE).
Questions, bug reports and feature requests: [GitHub issues](https://github.com/DanielCamarena/xhw/issues).
