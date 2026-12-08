# Compound events and coupling

[Index](README.md) · [Objects and genealogy](OBJECTS.md) · [Public API](API.md#compound-events-and-coupling)

This guide covers how xHW relates an atmospheric heatwave (AHW) to a marine heatwave or
cold spell (MHW/MCS) that were detected separately. It answers two different questions:

| Question | Strategy | Builder | Product |
|---|---|---|---|
| On which days and cells are both phenomena present, and for how long in a row? | `mask_first` | `build_compound_phases` | `CompoundPhase` |
| Which atmospheric events meet or precede which marine events? | `event_first` | `build_coupling_graph` | `CouplingGraph` |

Both products are **descriptive**. They record concurrence and precedence; they test no
significance and do not imply causation. An edge or a phase is not an attribution.

## Inputs

Each side is the result of the usual pipeline: an `XMask` and its `EventCatalog`, passed as
a tuple `(mask, catalog)`. The two sides are detected independently, with their own
definition and baseline. Nothing is regridded or realigned before detection: the coupling
works on the native grids of the two products, through one of four spatial rules.

The declared domains of the grids matter. The atmospheric mask declares `air_over_ocean`
or `air_over_land` and the marine mask declares `ocean`; each rule asks for one pair of
domains (table below). A cell outside the domain of either side is outside the eligible
support and counts in no tally.

Validity and membership are separate. A side is present on a day when the layer chosen by
`membership_basis` is active and the day belongs to a qualified event, even if that day has
no data but the detection joined it into the event (count such days in a phase with
`phase_n_missing_days`). A day that is not present and has no valid data is **unknown**,
never an absence: a phase next to an unknown day is censored, and a search that meets one
stays open (see [search status](#association-graph-event_first)).

The builders warn (`XHWDataQualityWarning`) when the two masks use a different
`day_definition` or `max_gap_days`. `on_day_definition_mismatch="error"` turns the
`day_definition` difference into an error; a `max_gap_days` difference always stays a
warning.

## The coupling rule

`CouplingSpec` declares the rule. It is a frozen spec with its own `spec_id`, stored in the
product.

```python
coupling = xhw.CouplingSpec(
    strategy="mask_first",             # or "event_first"
    phenomena=("ahw", "mhw"),
    spatial_rule="same_support",       # see the table of rules
    spatial_params=(),                 # keys required by the rule
    lag_window_days=(-10, 10),         # start_M - start_A, inclusive
    membership_basis="event_membership",
    min_phase_days=1,
    matching="many_to_many",
)
```

| Field | Meaning |
|---|---|
| `membership_basis` | The mask layer that makes a side present on a day: `exceedance` (the threshold is crossed) or `event_membership` (the day belongs to a qualified event, gap days included). |
| `min_phase_days` | `mask_first`: the shortest run of joint days published as a phase. |
| `lag_window_days` | Inclusive window for the lag `start_M - start_A`. It **never removes** a phase or an edge: it only marks the relation or edge as inside or outside the window (or undetermined when a start is censored). |
| `max_separation_days` | `event_first` only, and required there (an integer S >= 0). A precedence is admitted when the days strictly between the end of the first event and the start of the second are at most S. With `mask_first` it must stay `None`. |
| `matching` | `many_to_many`: an event may relate to several events of the other side. |

## Spatial rules

| Rule | Domains (air, sea) | Extra input | `spatial_params` | Unit of comparison |
|---|---|---|---|---|
| `same_support` | `air_over_ocean`, `ocean` | none: the two masks share identical time stamps and spatial dimensions, and coordinates equal within 1e-6 (equivalent longitudes accepted); shared cell measures and bounds must agree | none | one cell |
| `coastal_pairs` | `air_over_land`, `ocean` | `pairs`, a `PairsTable` from `build_nearest_sea_pairs` | `pairs_table` (the table checksum), `max_distance_km` | one (land cell, sea cell) pair |
| `coupling_grid` | `air_over_ocean`, `ocean` | `overlap`, an `OverlapTable` from `build_overlap_table` (air as source, sea as target), and `tolerance` | `grid` (the table checksum), `remap="fractional_coverage"`, `binarization_threshold` | one marine (target) cell |
| `column_projection` | `air_over_ocean` (a surface), `ocean` (a volume) | `tolerance`; for another horizontal grid also `overlap` (air as source, volume as target) | `depth_min_m`, `depth_max_m`, `column_threshold`, `min_vertical_coverage` (all four needed to build; with `overlap`, also the three grid keys) | one water column |

The rule checksums tie the coupling to one exact table: a product built with another table is
refused. With `time_matching="date"` both whole time axes must hold the same days; `window`
does not reconcile series with different coverage. Grids for `coupling_grid` and for
`column_projection` with `overlap` must be regular latitude-longitude grids with 1-D
coordinates, one longitude convention and no cell crossing the antimeridian; an axis of a
single cell needs explicit CF bounds.

### Coastal pairs

`build_nearest_sea_pairs` pairs every land cell of the atmospheric mask with its nearest sea
cell of the marine mask, by great-circle distance between cell centres, up to
`max_distance_km`. A sea cell may serve several land cells. Ties are resolved with
`ties="first"` (one pair per land cell) or kept with `ties="all"`. `band_km=(lo, hi)` keeps
only land cells whose nearest sea cell lies in `(lo, hi]`, and `min_land_fraction` drops
cells with less land (it needs a `domain_fraction` variable in the atmospheric grid).

```python
pairs = xhw.build_nearest_sea_pairs(ahw_mask, mhw_mask, max_distance_km=50.0)
coupling = xhw.CouplingSpec(
    strategy="mask_first", phenomena=("ahw", "mhw"), spatial_rule="coastal_pairs",
    spatial_params=(("pairs_table", pairs.checksum), ("max_distance_km", 50.0)),
    lag_window_days=(-10, 10), membership_basis="event_membership",
    min_phase_days=1, matching="many_to_many")
phases = xhw.build_compound_phases((ahw_mask, ahw_catalog), (mhw_mask, mhw_catalog),
                                   coupling, pairs=pairs)
```

Days are matched by calendar date by default (`time_matching="date"`: 00:00 and 12:00 of
one day are the same day); `time_matching="exact"` compares the time stamps. An event is
repeated in every pair that uses its cell; the totals per side count each (cell, day) once.

### Different grids

`build_overlap_table(source, target)` computes the exact overlap of the cells of two regular
latitude-longitude grids on the sphere. With `coupling_grid`, the atmospheric mask is the
source and the marine mask the target, and the result lives on the marine cells. The
atmospheric side of a marine cell is the fraction `f` of its eligible area under active
atmospheric cells. It is present when `f >= binarization_threshold - tolerance`, and
unknown when any of its source cells is unknown (no renormalisation). `tolerance` has no
default: declare it, with `0 <= tolerance < binarization_threshold`.

```python
overlap = xhw.build_overlap_table(ahw_mask, mhw_mask)
coupling = xhw.CouplingSpec(
    strategy="mask_first", phenomena=("ahw", "mhw"), spatial_rule="coupling_grid",
    spatial_params=(("grid", overlap.checksum), ("remap", "fractional_coverage"),
                    ("binarization_threshold", 0.5)),
    lag_window_days=(-10, 10), membership_basis="event_membership",
    min_phase_days=1, matching="many_to_many")
phases = xhw.build_compound_phases((ahw_mask, ahw_catalog), (mhw_mask, mhw_catalog),
                                   coupling, overlap=overlap, tolerance=0.0)
```

`min_coverage` in `build_overlap_table` keeps only target cells whose eligible area covers
at least that fraction of the cell.

### Water columns

With `column_projection`, the marine mask is a volume and each water column is reduced to
one daily state: the weighted fraction of its layers between `depth_min_m` and
`depth_max_m` where the marine phenomenon is present (weight: cell area times effective
layer thickness). The column is present when that fraction reaches
`column_threshold - tolerance`, unknown when any weighted layer is unknown, and outside the
domain when its covered fraction is below `min_vertical_coverage`. The volume needs CF
vertical bounds. The marine parents are the voxel events. Area-time and volume-time are kept
in separate variables, and their units differ by variant: volume-time is in m3 day;
area-time is in m2 day on the common horizontal cells and in km2 day with `overlap`. The
variable names carry the unit (for example `total_area_time_both_km2_day`); convert before
comparing variants.

## Concurrent phases (`mask_first`)

`build_compound_phases` gives each unit a daily state for each side: `present`, `absent`,
`unknown` (not present and the day is invalid) or `outside_domain`; in monitoring also
`candidate`. The joint state is conservative: both present gives `both`; otherwise any
unknown gives `unknown`, even when the other side is absent.

A **phase** is a maximal run of `both` days in one unit, at least `min_phase_days` long. It
is never joined across a gap, and it is censored when it touches an edge of the evaluation
window or an unknown day. In monitoring, a run that reaches the last window day is published
as `provisional` if it already meets `min_phase_days` and as `pending`, with its observed
duration, if it does not yet; other phases are `confirmed` (`phase_status`). Count the
three apart. In the daily joint state, a candidate next to an absent side gives `pending`
and next to an unknown side gives `unknown`.

```text
Day          1  2  3  4  5  6  7
AHW          0  1  1  1  0  0  0
MHW          0  0  1  1  1  1  0
joint        .  A  B  B  M  M  .     one phase: days 3-4 (2 days)
lag = start_M - start_A = 3 - 2 = 1 day
```

The product holds the daily states (`state_a`, `state_m`, `state_joint`), the phase field
`phase_id`, per-unit tallies (`n_days_both`, `n_days_only_a`, ...) and three tables:
`phase_*` (one row per phase), `relation_*` (one row per pair of parent events that
contribute to a phase, with its lag) and `parent_*` (each event with its class:
`stand_alone`, `partial`, `covered`, `contained`, ...). A phase may have several relations,
for example when several atmospheric cells feed one marine cell, or several voxel events one
column: counting relations, or averaging their lags, weights the result differently from
counting phases. The states and `phase_id` are held in memory as time x units arrays.

## Association graph (`event_first`)

`build_coupling_graph` makes one node per event of each side and an edge for every pair of
events of the two sides that meet or follow each other in a unit:

- **Concurrence**: on at least one day, in one unit, both events contribute and both sides
  are present.
- **Precedence**: in the same unit, the first event contributes on its end day and the
  second on its start day, each with its side present, both days inside the window, and at
  most S days strictly between (S is `max_separation_days`). The direction is in
  `edge_association_type` (`a_precedes_m` or `m_precedes_a`).

```text
Day     1  2  3  4  5  6  7
AHW     1  1  1  .  .  .  .
MHW     .  .  .  .  1  1  1     separation = 5 - 3 - 1 = 1 day
                                 edge a_precedes_m when S >= 1; no edge when S = 0
```

The rows that prove an edge (unit and day) are kept in the `witness_*` table. When the end of
the first event or the start of the second is censored, it can only move across the
unobservable days next to it; a precedence that such a move can bring within S is published
as `pending`, so a pending edge may show an observed separation larger than S. An edge is
not censored because an event touches the window edge: event dates and censoring flags are
the original ones from the catalogs. A candidate event (monitoring) never makes an edge.

Every node in the window gets a search status (`node_search_status`), isolated events
included. Its horizon is `[start - S - 1, end + S + 1]` in every unit the event reaches.
The four values are checked in this order, and the first that applies wins:

1. `accepted`: the node has at least one accepted edge, even if the search is incomplete in
   another unit.
2. `undetermined`: the event has a censored end (other than the monitoring cut), or its
   horizon meets missing data, an unknown state of its own side or no unit of support.
3. `pending`: a candidate, a pending precedence or, in monitoring, a horizon that reaches
   past the last day.
4. `known_unmatched`: the whole horizon was observed in every unit and nothing was found.

Only `known_unmatched` says that no partner exists within S days; read the reason and the
day counts (`node_search_reason`, `node_search_*_days`) for the others.

```python
coupling = xhw.CouplingSpec(
    strategy="event_first", phenomena=("ahw", "mhw"), spatial_rule="same_support",
    spatial_params=(), lag_window_days=(-10, 10), membership_basis="event_membership",
    min_phase_days=1, matching="many_to_many", max_separation_days=3)
graph = xhw.build_coupling_graph((ahw_mask, ahw_catalog), (mhw_mask, mhw_catalog), coupling)
graph.check_invariants()
edges = graph.dataset[["edge_association_type", "edge_lag_start_days", "edge_separation_days"]]
accepted = graph.dataset.edge_number.values[graph.dataset.edge_status.values == 0]
if accepted.size:                  # a graph may have no edge, or only pending ones (status 1)
    first = graph.edge_view(int(accepted[0]))
```

Pass a compatible `CompoundPhase` as `phases=` to link each concurrence to the phases that
hold its witnesses (`edge_phase_*` table). It must come from the same sources, specs, window,
rule and options, with `day_shift=0`. Without it the links are `not_evaluated`
(`graph.phase_link_status`).

### Tracked events

A side can also be given by tracked spacetime events instead of single-cell events. A
`TrackedSide` bundles the five products of that side, which must form one provenance
chain: the `XMask`, its `point_temporal` catalog, the `ObjectField` (built on the layer named
by `membership_basis`), the `LineageGraph` and its `object_tracked` catalog. Each active
tracked event becomes one node.

```python
tracked_sea = xhw.TrackedSide(mhw_mask, mhw_catalog, objects, lineage, tracked_catalog)
coupling = xhw.CouplingSpec(
    strategy="event_first", phenomena=("ahw", "mhw"), spatial_rule="coastal_pairs",
    spatial_params=(("pairs_table", pairs.checksum), ("max_distance_km", 50.0)),
    lag_window_days=(-10, 10), membership_basis="event_membership",
    min_phase_days=1, matching="many_to_many", max_separation_days=3)
coastal_graph = xhw.build_coupling_graph((ahw_mask, ahw_catalog), tracked_sea, coupling,
                                         pairs=pairs)
coastal_graph.check_against((ahw_mask, ahw_catalog), tracked_sea, pairs=pairs)
```

## Aligning daily labels

Two products may stamp the same physical day differently. With `coastal_pairs` and
`coupling_grid`, `build_compound_phases` accepts `day_shift` of -1, 0 or +1: the
atmospheric day d is compared with the marine day d + `day_shift`. It is a **sensitivity
trial** of the label alignment. It does not measure the uncertainty of the physical onset
and does not correct an error. The shift is stored in the product (`day_shift_days`), not in
the `CouplingSpec`. The evaluable window is cut to the days that have a partner: with +1 the
last day of the axis has none, with -1 the first; a window already inside the axis may keep
all its days. Event dates stay the original ones.

```text
Day                          1  2  3  4
AHW                          0  1  1  0
MHW, as labelled             0  0  1  1   -> 1 concurrent day
MHW read with day_shift=+1   0  1  1  .   -> 2 concurrent days (day 4 leaves the window)
MHW read with day_shift=-1   .  0  0  1   -> 0 concurrent days (day 1 leaves the window)
```

Each relation keeps two lags: `relation_lag_start_days`, from the original dates, and
`relation_lag_start_aligned_days`, equal to the original lag minus `day_shift`. In the
example the original lag is 1 day and the aligned lag with +1 is 0. The window mark
`relation_lag_in_window` is computed on the **original** lag. When a parent starts censored
the lag is uncertain: `relation_lag_uncertain` is set and `relation_status` is
`pending_uncertain_lag` (in the graph, `edge_lag_in_window` has a third value,
`undetermined`). Compare the three runs to see how much a result depends on the labels;
report the shift used.

## Windows, censoring and monitoring

`window=(first_day, last_day)` restricts the evaluation to an inclusive window of the
atmospheric axis; by default the whole axis. Event dates, qualification, peaks and catalog
censoring stay those of the source events. A phase that touches a window edge is censored;
an edge of the graph is not (see above).

The analysis mode comes from the masks and catalogs. In `monitoring`, unqualified candidate
events are kept as `candidate` or `pending`, and runs that reach the last day are
`provisional` or `pending`. A window that ends early is **not** an information cut: the
catalogs were built with the data up to their own end. To reproduce what was known on a
date, build both sides in monitoring mode with data up to that date.

## Memory

Both builders load the data of both masks: the results are eager. `CompoundPhase` keeps
time x units state arrays over the whole window. `build_overlap_table` builds, besides its
per-piece arrays, intersection matrices of size source cells x target cells along each
axis.

For `coupling_grid`, `tile_cells` processes the target cells in bands of consecutive cells,
with a result identical to a single band. It bounds the temporaries of the remapping: the
native arrays of both masks, the tables and the output stay global. In `build_coupling_graph`
with a `TrackedSide`, the remapped states of every band are gathered for the whole grid
before the graph is built. The column has no bands.

`build_coupling_graph` estimates its working memory in stages, before allocating, and stops
with `MemoryError` when an estimate exceeds `max_working_bytes` (default 4 GiB); the message
says how many bytes are needed. It is a threshold on an estimate, not a cap on resident
memory: it leaves out the masks themselves and what Dask allocates to compute them. With cell
events on both sides the estimate was 1.4 to 4.4 times the measured allocation; with a
`TrackedSide` it can be much larger than the memory used. The estimates and the counts are
recorded in the `execution_summary` attribute. As a reference, one year of a North Pacific
grid with `coupling_grid` (12.1 million target cell-days, 3.6 million witnesses, a shifted
copy of a marine field standing in for the atmospheric side) reached a resident peak of 1.7
GiB with both masks, for an estimate of 2.4 GB; build times between 80 s and 270 s were
measured, depending on machine load.

## Save, read and check

Products are saved as NetCDF-4, which needs a package that the core installation does not
include: `python -m pip install "h5netcdf[h5py]"`, or `netCDF4` with `engine="netcdf4"` (see
the [API reference](API.md)).

```python
import xarray as xr
import xhw

phases.to_dataset().to_netcdf("phases.nc", engine="h5netcdf")
graph.to_dataset().to_netcdf("graph.nc", engine="h5netcdf")
restored = xhw.CouplingGraph.from_dataset(xr.open_dataset("graph.nc", engine="h5netcdf"))
restored.check_invariants()
restored.check_against((ahw_mask, ahw_catalog), (mhw_mask, mhw_catalog))
```

`check_against` needs the same inputs that built the graph: the same representation of each
side (cells or `TrackedSide`), the same table (`pairs=`, `overlap=`) and, if phases were
linked, the same `phases=`.

`PairsTable` and `OverlapTable` are saved the same way and keep their checksum.
`check_against` rebuilds the graph from its sources and compares every table. The four
products start at schema version 0.1.

## What a result does not say

- A phase or an edge shows that two detected events share days, or follow each other, in a
  unit. It does not show that one caused the other.
- The lag is a difference of detected start dates. Its sign depends on the two detections
  and on the daily labels (see [aligning daily labels](#aligning-daily-labels)).
- An unknown day is unknown: a censored or `undetermined` result is not an absence.
- The spatial rule is part of the result: the same events can relate differently with
  another rule, table or threshold.
