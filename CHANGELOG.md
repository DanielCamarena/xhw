# Changelog

All notable changes to xHW are listed here. Versions follow
[semantic versioning](https://semver.org/) for 0.x: a change of the minor number may break
existing code, so read the entries before upgrading.

## 0.2.0

Adds compound events and the coupling of atmospheric and marine events, and raises the
minimum versions of Python and of the libraries. It also **changes the default recipe of
`build_objects`** (see [Changed](#changed)): a call without `recipe` gives a different result.
Files written by 0.1.x read the same, with the same identifiers.

### Added

- **Concurrent phases.** `build_compound_phases` returns a `CompoundPhase`: the daily state
  of each side, the runs of days where both are present (phases), and the relations of every
  phase, one per pair of parent events, with the lag. Four spatial rules: the same cells
  (`same_support`), coastal land-sea pairs (`coastal_pairs`), two different regular grids
  (`coupling_grid`) and water columns of a marine volume (`column_projection`).
- **Association graph.** `build_coupling_graph` returns a `CouplingGraph` with one node per
  event and edges for concurrences and precedences, the unit-days that prove each edge, a
  search status for every node and, optionally, the link of each concurrence to the phases
  of a `CompoundPhase`. Either side may be given by tracked spacetime events (`TrackedSide`).
- **Tables for the spatial rules.** `build_nearest_sea_pairs` (`PairsTable`) and
  `build_overlap_table` (`OverlapTable`), each with a deterministic checksum that the
  `CouplingSpec` names.
- `CouplingSpec` is now read by these builders; `max_separation_days` is required with
  `strategy="event_first"`.
- [Compound events and coupling](docs/COMPOUND.md), a new guide, and nine new entries in the
  [API reference](docs/API.md#compound-events-and-coupling).

- **Filling holes.** `RecipeStep.fill_holes(max_cells=...)`, right after `segment`, fills the
  cells that a single patch encloses, up to the size given. Unlike `close`, it never joins
  patches or moves an outer edge. Surfaces with 4 or 8 neighbours.
- **Order of duration and gap of tracked objects.** `RecipeStep.track` and `LinkPolicy` take
  `join_rule`. `"join_then_qualify"` is what they did and stays the default;
  `"qualify_then_join"` joins only the runs that last the minimum duration by themselves, the
  order of Hobday et al. (2016). With a gap it is retrospective only.
- **Partition of merges inside the patch and in kilometres.** `partition_merges` takes
  `method="geodesic"`, which gives each cell to the parent that is nearest along paths inside
  the patch and leaves no piece away from its parent, and `metric="km"` (surfaces), which
  measures great-circle distances. The defaults (`"nearest"`, `"index"`) give the same result
  as before.
- **Links by distance between days.** `RecipeStep.track` and `LinkPolicy` take `max_shift_km`
  (surfaces; 0, off, by default): a patch that ends and a patch that starts the next day without
  sharing a cell are linked if they are at most that many kilometres apart, one to one, the nearest
  first. The graph records the distance of each such link (`shift_km`) and how many each
  event has (`event_n_shifted_links`). See
  [Links by distance](docs/OBJECTS.md#links-by-distance).
- **Large domains with little memory.** `build_objects`, `build_lineage`, `partition_merges` and
  `LineageGraph.check_against` take `scratch_dir`, a folder: the maps of the result (12 bytes per
  cell and day) are then kept in temporary files that go away by themselves, not in memory.
  Without it they stay in memory, as before, with a warning above 4 GiB; `max_working_bytes`
  sets a limit instead. The result is the same, bit by bit. See
  [memory or temporary files](docs/OBJECTS.md#large-domains-memory-or-temporary-files).

The compound and coupling results are descriptive: they test no significance and imply no causation.

### Changed

- **Default recipe of `build_objects`.** `SpatialRecipe.default()` is now
  `exceedance → segment`: the connected areas of each day above the threshold, of at least 4
  cells, without a duration rule. Up to 0.1.1 it was `exceedance → segment → persist`, whose
  per-cell persistence removes a patch that moves even if it lasts many days, and can leave
  patches smaller than 4 cells. To get the former result, pass
  `recipe=xhw.SpatialRecipe(input_layer="exceedance", steps=(xhw.RecipeStep.segment(),
  xhw.RecipeStep.persist()))`; its `spec_id` is unchanged. For heatwaves of at least 5 days see
  [the recipes by question](docs/OBJECTS.md#a-spatial-recipe-changes-the-representation).
- **Minimum versions.** Python 3.13, NumPy 2.2, SciPy 1.16, xarray 2025.1 and pandas 2.3
  (pandas is now declared; xHW imports it directly). Extras: Dask 2025.1; for the tests,
  Matplotlib 3.10, h5netcdf 1.5 and Plotly 6.0. The rule follows the SPEC 0 recommendation of
  Scientific Python: Python versions released in the last three years and library versions
  released in the last two.
- **pygam on Python 3.15.** pygam does not install on Python 3.15, so the `dynamic` and
  `dev` extras leave it out there. The `gam` baseline keeps working with its default
  `engine="vectorized"`; only `engine="pygam"` needs pygam.

### Fixes

- `LineageGraph.check_invariants` rejects a file whose `event_merged_into` is out of range or
  forms a cycle, with an `InvariantError`; before, it could pass, fail with an `IndexError` or
  never end. In `monitoring` it also rejects a branch without an event. `LineageGraph.members`
  gives the same error for such merges.
- `CouplingSpec` stores `min_phase_days` and `lag_window_days` as Python integers when it
  receives NumPy integers; the `spec_id` does not change.
- **`detect` no longer modifies its input with older xarray.** With xarray versions before
  2026, merging coordinates could rewrite the attributes of a coordinate the result shared
  with the input, so `detect` cleared, for example, the CF `bounds` of the input's depth and
  the mask lost the layer edges. `detect` now works on a shallow copy and keeps the bounds.
- **`EventCatalog.check_against` no longer leaks memory with NumPy 2.2.0 to 2.3.0.** Those
  versions do not free 160 bytes for every date used as a dictionary key. The check now
  searches the dates in the time axis, and it uses less memory with every NumPy version.
- **`build_lineage` is faster on long records.** The footprints of branches and events were
  recomputed over all the cells found so far every 64 days. On five years of a large land
  domain (17,906 cells) it went from 52 to 5 seconds. Results do not change.
- **Objects and genealogy take less memory and time.** They go over the days in blocks and
  evaluate the mask once (with Dask, it was evaluated several times). On 35 years of that domain,
  after the change above, both together went from 66 seconds and 6.5 GiB to 33 seconds and
  5.0 GiB, or 1.5 GiB with `scratch_dir`. Results do not change. With a Dask mask, `valid` of the
  result is now computed with the rest, not every time it is read.
- **`build_lineage` in `monitoring` is faster when many events merge.** To find the days without
  data next to an event, it followed the merges of every patch of the day, once per event. On five
  years of the North Pacific (33,540 sea cells, 11,089 events) it went from 99 to 16 seconds.
  Results do not change.
- `ObjectField.check_invariants` gives an `InvariantError`, not a `ValueError` of NumPy, when the
  `label` map of a file holds a patch that its table does not have.
- **Saving products: write NetCDF-4.** The [API reference](docs/API.md) now says to pass
  `engine="h5netcdf"` (or `"netcdf4"`). Without an engine, xarray may write NETCDF3 through
  SciPy, which has no `uint8` or `int64`, and `from_dataset` then rejects the file. This
  applies to every product, not only to the new ones; the code does not change.
- **The sampling warning says when thresholds are empty.** `fit_baseline` reported that
  thresholds "rest on" too few samples also when they had fewer than `min_samples` and did not
  exist. It now gives the share of empty thresholds and says that nothing can be detected there.
  Results do not change.
- **Causal fitting explained.** The [baseline guide](docs/BASELINES.md) now states that only the
  days after `available_until` have a threshold free of later data, that causal `shifting`
  needs years before the reference period, and that retrospective `shifting` uses a centred
  window (it was described as using only the preceding years).
- The source distribution includes this changelog, and the package metadata the project links.

### Schema versions

The four new products start at schema 0.1: `CompoundPhase`, `CouplingGraph`, `PairsTable` and
`OverlapTable`. These others rise, because 0.1.x does not know their new values:

| Entity | Schema | What it may hold that 0.1.1 does not know |
| --- | --- | --- |
| `RecipeStep`, `SpatialRecipe` | 0.3 | `op="fill_holes"` with `max_cells`; `join_rule` and `max_shift_km` on a track step |
| `LinkPolicy` | 0.2 | fields `join_rule`, `min_duration_days` and `max_shift_km` |
| `LineageGraph` | 0.3 | `shift_km` and `event_n_shifted_links`, only with `max_shift_km > 0` |

xHW 0.1.x warns about the newer number and refuses a recipe that uses the new values. Every
other entity keeps the version it had in 0.1.0, listed in [its table](#schema-versions-1).

## 0.1.1

Corrections of 0.1.0; no change of API or schema versions. Files written by 0.1.0 read the same.

### Fixes

- **Objects on grids that declare a domain fraction.** `build_objects` and `ingest_objects` failed
  with `domain fraction ... not found` when the grid declared `domain_fraction` (for example the
  land fraction of an atmospheric grid): the object dataset did not keep that variable. It now
  does, and the labels and tracks are those of the same mask without the fraction. The failure
  existed since 0.0.1.
- **Grid variables named like object variables.** A static variable of the grid (domain mask,
  cell measure, domain fraction, layer thickness) named like a variable or a dimension that the
  `ObjectField` being built writes (for example `label`, `object`, or `track_id` when tracking)
  was overwritten or clashed. `build_objects` and `ingest_objects` now refuse it and name the
  variable to rename; names the route does not write (for example `track_start` without
  tracking) are kept as before.
- **Graphs of 0.0.1 on a daily axis with a fraction of a second.** 0.0.1 accepted such an axis
  and wrote the window to the second; reading those graphs (schema 0.1) passed, but
  `check_invariants` compared their window edges at nanoseconds and failed. Reading and
  `check_invariants` now compare at the precision of the window for schema 0.1; graphs of
  schema 0.2 keep the exact comparison. Their tracked catalog still cannot be exported: since
  0.1.0 a mask on such an axis is refused, so rebuild the mask from the data with its time
  rounded to the second.
- **Whole-seconds error message.** The remedy it suggests uses the name of the grid's time
  dimension, so it runs as written whatever that name is.

## 0.1.0

This release keeps the scope of 0.0.1: contracts, temporal detection (marine and atmospheric),
daily aggregation, in-base correction, dynamic baselines, spatial objects and their genealogy.
It does not add compound-event builders.

### Breaking changes

- **Default minimum patch area.** `MinArea.default()` is now at least 4 grid cells
  (`kind="cells"`, a new kind) instead of 5% of the domain, so the cut no longer depends on the
  size of the domain. `RecipeStep.segment()` and `SpatialRecipe.default()` use it, and the
  `spec_id` of `SpatialRecipe.default()` changes. To reproduce 0.0.1, pass
  `MinArea(kind="domain_fraction", value=5.0)`; its `spec_id` is the one of 0.0.1.
- **Seasons.** `DefinitionSpec.season_months` must be `None`: detection always uses the whole
  year. Select the events of some months with the new `EventCatalog.select_months(months)`
  (months sorted and unique, for example `(1, 2, 12)`), which keeps the events that touch
  those months and reports `n_season_days`. A Spec, or a product that embeds one, written by
  0.0.1 with `season_months` set can no longer be read: rebuild the definition with `None`
  (its `spec_id` changes), detect again and select the months afterwards.
- **Monitoring checks the inputs xHW computed.** The baseline is checked at the window
  start; the detection and the filled days at the window end. In
  `analysis_mode="monitoring"`, xHW now rejects:
  - a dynamic baseline fitted with `fit_mode="retrospective"`, in `build_catalog`,
    `build_objects` and `ingest_objects`;
  - a window that starts before the baseline is available: the declared limit plus one day,
    that is, after the last day of the reference period for a retrospective fixed
    climatology and after the instant `available_until` for any causal fit (a limit at noon
    also excludes the next day at 06:00);
  - a lineage built from retrospective objects. `build_lineage` relies on the mode recorded
    in the objects, which store the identity of their baseline but not the baseline itself:
    rebuild monitoring objects made by 0.0.1 with `build_objects` before building a
    monitoring graph from them;
  - days filled by `interpolate_gaps` with data after the window, or filled days that do not
    record the end of the data used (`input_end`);
  - a mask that does not record the end of the data it was detected with (attribute
    `input_end`, written by `detect`), or a mask whose end was cut after detection, leaving
    out days that `detect` read (a cut at the start keeping the last day is accepted);
  - an object calibration other than an `ObjectField` built by xHW whose areas record dated
    input bounds (`bounds_version` 2, `inputs_end` before the window start,
    `baseline_available_from` not after it): arrays of patch areas, ingested objects and
    objects built by 0.0.1, which lack the bounds, are rejected; rebuild the calibration
    with `build_objects`.

  Monitoring catalogs written by 0.0.1 are checked again when read: one whose baseline is a
  retrospective dynamic fit, or whose window starts before the baseline is available, fails.

  xHW cannot date what it did not compute: days filled outside `interpolate_gaps`, the labels
  of ingested objects and an external intensity field passed to `build_lineage` remain the
  user's responsibility.

  Masks detected by 0.0.1 have no `input_end`: detect them again for monitoring, or declare it
  on a mask built by hand with `XMask.from_dataset(..., input_end=...)`.
- **Locations.** `detect` checks that the spatial coordinates shared by the baseline and the
  data (the index coordinates of the spatial dimensions and the lat, lon, depth and along
  roles, as coordinates or data variables) hold the same values, within an absolute
  tolerance of 1e-6 for numbers. `fit_baseline` records them; a coordinate missing on either
  side is matched by position.
- **Non-finite values.** `+inf` and `-inf` are missing data, exactly like NaN (bit
  `MISSING_DATA`), in `detect`, `interpolate_gaps`, `aggregate_daily`, the baseline sample and
  `n_missing_days`. A valid day always has a finite temperature.
- **Time of day in whole seconds.** A daily time axis whose time of day has a fraction of a
  second (for example `00:00:00.100`) is rejected with a message that gives the remedy
  (`ds.assign_coords(time=ds.time.dt.floor("s"))`). Catalog and graph windows are written to
  the second, so such an axis did not match them: in 0.0.1 `build_catalog` failed with
  "events outside the catalog window", and a tracked catalog could lose its window
  censoring. Any whole time of day (00:00, 12:00, ...) is accepted as before. Graphs written
  by 0.0.1 on such an axis are still read.

### Changed results

- **Bridged gaps.** Inside a joined gap the whole gap belongs to the event, but only its days
  without exceedance are `joined_gap`. This changes `joined_gap` only for gaps of 3 days or more
  with an exceedance inside (`qualify_then_join`); before, such masks failed
  `check_invariants`.
- **Genealogy (`LineageGraph` schema 0.2).**
  - `event_qualified` marks the events of the graph that last the minimum duration of the
    track step of the objects (1 day when the objects were not tracked);
    `graph.to_event_catalog(mask)` exports only those. When both the tracking and the graph
    are retrospective and use the link policy of the track step, they are the tracks that
    keep a `track_id`. Graphs written before 0.1.0 try to export every event. The graph keeps
    every event. The export still fails with `qualified events shorter than
    min_duration_days` when a qualified event is shorter than the mask definition's minimum
    and not cut by the window, for example with the default track minimum of 1 day and a
    definition of 5 days; in 0.0.1 it failed for every short component.
  - An end of an event is censored when days without data next to it could hide its
    continuation, not only at the window edges: from the day after the last day (or before
    the first), a day is open if a cell of the event's footprint on that end day is not
    `valid` (in monitoring the footprint includes the objects of the events it absorbed
    through `merged_into`), and the walk goes on until more than `max_gap_days` consecutive
    days are not open, or the data end. `event_open_days_left` and `event_open_days_right`
    hold the distance to the farthest open day reached; 0 means no open day was reached, and
    `event_left_censored`/`event_right_censored` still report the window edges.
  - The free ends of the branches (no parent or no child branch) follow the same rule
    (`branch_open_days_left` and `branch_open_days_right`); an end fixed by a split or a merge
    stays known.
  - A graph is read with the variables of the schema version it declares
    (`LineageGraph.schema_version`, a new field). Graphs written by 0.0.1 (schema 0.1) are
    still read, keep the window censoring only and stay 0.1 when written again; a file
    declared 0.1 whose censoring flags mark more than the window edges is rejected.
- **Cut events.** A mask selected to a window after `detect` keeps the attributes that record
  the data `detect` read (`input_start`, `input_end`); with them, a run cut at the window edge
  is an event censored at that edge, also when it is shorter than the minimum or has no
  exceedance. At the end of a forecast mask the censoring reason is `window_end` for an
  observed last day and `forecast_horizon` only for a forecast one. An event whose days in
  the selection are all missing has NaN intensities, a NaT `peak_date`, its counts (such as
  `n_missing_days`) and, with a category scheme, category 0, instead of an error. A lagged TX+TN mask whose end was
  cut is rejected, because the component values that decided its last days are gone.
- **Categories.** The category ratio is computed in float64; an overflow (for example a
  float16 input) gives the extreme category, where 0.0.1 could report `category_max` 0 while
  counting category-4 days.

### Fixes

- A Spec built with a NumPy integer (for example `np.int64(5)`) computes its `spec_id`, the same
  as with a Python integer; before it raised `TypeError`.
- `XMask`, `EventCatalog`, `ObjectField` and `BaselineResult` read from a file keep the schema
  version of that file (new field `schema_version`) when written again.
- With Dask, a time axis shorter than the temporal halo of `detect` or `interpolate_gaps` gives
  the same result as without Dask.
- `build_catalog` evaluates all lazy inputs in one computation.
- `detect` keeps the CF bounds of the spatial coordinates.
- Cells without data no longer raise NumPy `RuntimeWarning`s in baselines and catalogs, and
  xHW no longer silences warnings with `warnings.catch_warnings`, which is not thread-safe under
  Dask. `in_base_rates` gives each of its warnings once.
- `fit_baseline` warns (`XHWDataQualityWarning`) when `gam` is used with `fit_mode="causal"`.
- `calendar_doy` positions use `DatetimeIndex.day_of_year`, which pandas 3 does not deprecate.

### Additions

- Examples: `examples/README.md` explains what each file is for and gives a recipe for your
  own daily file. The contract factories (`surface_grid`, the new `point_grid`,
  `marine_definition`, `fixed_baseline`) moved to `examples/profiles.py`, with their choices as
  arguments and no synthetic default for the product; `examples/_data.py` became
  `examples/synthetic_data.py`. `quickstart.py` uses the factories. Example code, not
  installed and not part of the API.
- `EventCatalog.select_months`, `XMask.from_dataset(..., input_end=...)` and the
  `schema_version` field of the four containers above.
- `CouplingSpec.max_separation_days` (optional, `event_first` only) and, for
  `spatial_rule="column_projection"`, the optional parameters `column_threshold` and
  `min_vertical_coverage` (in (0, 1]) and the triple `grid`, `remap`,
  `binarization_threshold` (all three or none). Absent, the `spec_id` is unchanged. They are
  declarative: this release has no association builder.

### Schema versions

Each serialized entity has its own schema version, independent of the package version. A
schema minor rises once per release, only when a file written by the new release may hold a
variable, attribute, field or field value that the previous release does not know. A Spec
that nests another one rises with it: nested Specs are serialized without a version of their
own. Every schema of 0.0.1 was 0.1; this release raises nine to 0.2 and leaves the others at
0.1:

| Entity | Schema | What a 0.2 file may hold that 0.0.1 does not know |
| --- | --- | --- |
| `BaselineResult` | 0.2 | the location coordinates of the fit (latitude, longitude, depth, along), also when the input gave them as data variables |
| `XMask` | 0.2 | attributes `input_start` and `input_end` of `event_membership` and `joined_gap`, and `input_end` of `filled`; CF bounds variables of the spatial coordinates |
| `EventCatalog` | 0.2 | variables `open_days_left` and `open_days_right` of a tracked catalog exported from a graph |
| `ObjectField` | 0.2 | dated input bounds of `object_area`, `track_area_max` and `track_area_mean`: `inputs_end`, `baseline_available_from`, `bounds_version`; a recipe with `MinArea(kind="cells")` |
| `LineageGraph` | 0.2 | `event_open_days_left/right`, `branch_open_days_left/right`, `event_qualified` |
| `MinArea` | 0.2 | `kind="cells"`, which 0.0.1 rejects |
| `RecipeStep`, `SpatialRecipe` | 0.2 | a nested `MinArea(kind="cells")`, the default since this release |
| `CouplingSpec` | 0.2 | field `max_separation_days`; `column_projection` keys in `spatial_params` |

The schema major stays 0: it is part of every `spec_id`. A change that makes an earlier file
unreadable is listed under breaking changes, not in the schema number. Products and Specs
written by 0.0.1 are still read, with the same `spec_id`, except those listed there (a
`season_months` other than `None`, and monitoring catalogs that fail the new checks). A
product read from a file keeps the version of that file when written again, also when the
file declares a newer minor; an `XMask` file of schema 0.1 whose `input_end` is declared with
`from_dataset` becomes 0.2. The season view of `EventCatalog.select_months` is an analysis Dataset, not a
serialized entity: no reader accepts it, and its version attribute is that of the catalog
it was selected from.

## 0.0.1

Initial public source release.
