# Connected objects, tracking and genealogy

[← Baselines](BASELINES.md) · [Index](README.md) · [Metrics →](METRICS.md)

## A spatial recipe changes the representation

`build_objects(mask, recipe=...)` receives an immutable `XMask`. It starts from
`exceedance` or `event_membership`, restricted to valid cells, and applies an
**ordered** `SpatialRecipe`. The result is an `ObjectField`, with:

- `processed_mask`, `added`, `removed` and `valid`: geometry and its relation to
  the chosen original layer;
- `label`: consecutive daily patch labels, zero for background;
- an `object` table: day, daily label, size, cell count and centroid;
- `track_id` and a `track` table only when the recipe includes tracking.

The original mask keeps its evidence. An added spatial cell does not become an
original thermal exceedance. Missing cells remain barriers. `added`/`removed`
refer to the chosen input layer, not a freely selected comparison layer.

```python
default = xhw.SpatialRecipe.default()
# exceedance -> segment (faces, size >= 4 grid cells)
patches = xhw.build_objects(mask, recipe=default)
assert patches.has_label and not patches.has_track
```

The default has **no duration rule and no track step**: a patch may last a single day, so
it is a connected area above the threshold, not yet a heatwave. The question decides what to
add:

| Question | Recipe | What must last |
|---|---|---|
| Which connected areas are above the threshold each day? | `exceedance → segment` (default) | Nothing |
| Which areas do cells already in an event form? | `event_membership → segment` | Each cell, with the duration and gap of the mask's definition |
| Which connected heatwaves lasted at least 5 days? | `exceedance → segment → track(min_duration_days=5)` | The connected object; its cells may last less |

The second and the third differ when a heatwave moves: a patch 3 cells wide that advances
one cell per day exists for as long as it moves, but no cell stays above the threshold more
than 3 days. The second recipe removes it and the third keeps it.

```python
by_cell = xhw.SpatialRecipe(input_layer="event_membership", steps=(xhw.RecipeStep.segment(),))
by_object = xhw.SpatialRecipe(input_layer="exceedance", steps=(
    xhw.RecipeStep.segment(), xhw.RecipeStep.track(min_duration_days=5)))
```

In the three, every daily patch keeps the minimum size. A `persist` step after `segment`
(the default up to xHW 0.1) applies per-cell persistence to the patches and can leave patches
smaller than the minimum. Order is part of the scientific configuration.

## Connectivity and filters

| Support | Rank 1 | Rank 2 | Rank 3 |
|---|---|---|---|
| Line | Adjacent cells | Same two neighbours | Same two neighbours |
| Surface | 4 face neighbours | 8 face/diagonal neighbours | 8 neighbours |
| Volume | 6 face neighbours | 18 face/edge neighbours | 26 neighbours |

Use `Footprint.connected(rank)`, a surface physical disk via
`Footprint.disc(radius_km)`, or symmetric explicit index offsets. A physical
horizontal disk is not a general 3-D distance neighbourhood.

`MinArea.default()` means **at least 4 grid cells** (`kind="cells"`, `value=4.0`); it
does not depend on the size of the domain, only on the resolution. 0.0.1 used 5 percent of
the declared physical domain, still available as `MinArea(kind="domain_fraction",
value=5.0)`. It is a configurable choice. A regional
absolute minimum or `MinArea.none()` may better fit the question. A percentile
minimum is calibrated from patch sizes; monitoring requires a separate frozen
calibration: an ObjectField built by xHW that ends before the window and whose areas
record dated input bounds (ingested objects and arrays of areas are rejected). A warning reports when more than 90% of patches are discarded.
Line sizes are lengths, surface sizes areas and volume sizes volumes; choose
`absolute_km`, `absolute_km2` or `absolute_km3` accordingly.

![The same mask under two neighbourhood definitions](assets/synthetic/connectivity.png)

*Executed synthetic field on January 7. The two upper-right hot cells touch only
diagonally: rank 1 keeps them separate, rank 2 joins them. The two large bars remain
separate. No temperature or temporal evidence changes.*

![Spatial closing preserves the original layer](assets/synthetic/morphology.png)

*January 7, `event_membership → close(rank 1) → segment(no size cut)`. Closing
bridges part of the spatial gap; the removal panel is empty in this example. Yellow means true.
The first panel remains the original membership, while changes are recorded in
`added` and `removed`. The recipe is illustrative, not a recommended morphology
for every ocean region.*

`close` also smooths edges and can join two patches. To fill only what a patch encloses, add
`fill_holes` right after `segment`:

```python
filled = xhw.SpatialRecipe(input_layer="exceedance", steps=(
    xhw.RecipeStep.segment(), xhw.RecipeStep.fill_holes(max_cells=4)))
```

A hole is a group of valid cells outside the patches that **one** patch encloses completely.
It is left as it is when it reaches land, a missing value or the edge of the grid, when it
also touches another patch, or when it has more than `max_cells` cells. Filling never joins
patches, moves an outer edge or removes a cell. With 4-neighbour patches a diagonal opening
connects the inside with the outside; with 8-neighbour patches it does not. `max_cells` has no
default: it depends on the resolution, and a large hole can be a real structure such as a cold
eddy. The filled cells were not above the threshold; `added` records them. Surfaces with a
connectivity footprint only.

For volumes, `vertical_gap_m` connects cells if the intervening layer thickness
fits the physical limit in both columns. Adjacent layers touch at gap zero.
Decimated levels and approximate thickness can change which voxels connect;
see the [GLORYS tutorial](https://github.com/DanielCamarena/xhw-benchmark/blob/main/docs/TUTORIALS.md#glorys) in xhw-benchmark. `periodic_x=True` permits longitude wrapping;
regional borders do not wrap by default.

## Add tracking explicitly

The [complete synthetic tutorial](TUTORIALS.md#synthetic) uses:

```python
recipe = xhw.SpatialRecipe(input_layer="event_membership", steps=(
    xhw.RecipeStep.segment(footprint=xhw.Footprint.connected(1),
                          min_area=xhw.MinArea.none()),
    xhw.RecipeStep.track(min_overlap=0.1, max_gap_days=0, min_duration_days=5),
))
objects = xhw.build_objects(mask, recipe=recipe, analysis_mode="retrospective")
objects.check_invariants()
objects.check_against(mask)
```

The track step must be last and directly follow segmentation (or its `fill_holes`). Overlap uses the
**same grid cells**; it does not advect a patch. Linking by distance is a separate option, off by
default ([Links by distance](#links-by-distance)).

| `link_measure` | Formula, with shared measure I and source/target sizes A/B |
|---|---|
| `overlap_smaller` (default) | I / min(A, B) |
| `iou` | I / (A + B − I) |
| `source_fraction` | I / A |
| `target_fraction` | I / B |

The comparator is inclusive `>=`. Threshold zero still requires positive shared
measure. `max_gap_days` permits object disappearance and reappearance; this is
independent of the detector's temporal gap at a cell. With a gap, `join_rule` sets what
comes first (# = the object is present, 5 days of minimum duration and gaps of 2):

| Days | `join_then_qualify` (default) | `qualify_then_join` (order of Hobday et al. 2016) |
|---|---|---|
| `###·###` | One track of 7 days | None |
| `###··#####` | One track of 10 days | One track of 5 days |
| `#####·#####` | One track of 11 days | One track of 11 days |

The first suits gaps that are failures of observation; the second requires every joined run
to last the minimum duration by itself. `qualify_then_join` with a gap is retrospective only:
in monitoring, the day an object reappears its new run has no known duration yet. State the
track duration filter separately from temporal persistence. Retrospective IDs use the complete
analysis window; monitoring assigns IDs forward under dominance/tie/branch rules.
Successive calls are complete-window computations, not a persistent tracker service.

### Links by distance

A small patch that moves farther than its own width in one day no longer shares a cell with
itself, and its track is cut in two. `max_shift_km` links those loose ends:

```python
step = xhw.RecipeStep.track(min_duration_days=5, max_shift_km=60,
                            join_rule="qualify_then_join")
```

- Only a patch with **no** link to the next day and a patch with **no** link to the previous day
  are linked, one to one, the nearest pair first (equal distance: the lowest numbers). It creates
  no split and no merge.
- The distance is the great circle between the centres of their two nearest cells. Two patches
  that share a cell are decided by `min_overlap` only.
- It needs a surface and `max_gap_days=0`. The default, 0, is off; the maximum is 10000 km.
- Memory: about 60 bytes per pair of loose ends within reach on the same two days. 2000 × 2000
  loose ends, all within reach of each other, take about 0.25 GB and 10 s.
- In the graph, such a link has `shared = 0` and its distance in `shift_km`;
  `event_n_shifted_links` counts them per event. Use them to inspect the links, or to repeat
  the analysis without them.

The value is a speed: 100 km per day is about 1.2 m/s. There is no recommended one. Justify it
with the speed of the phenomenon and compare at least two values. The link states that the
patches are **near**, not that one is the other displaced.

`join_rule` matters here. With `join_then_qualify` (the default), pieces too short to count
can add up to a track; `qualify_then_join` links only runs that last the minimum duration by
themselves, and is retrospective only. Number of tracks in five tested cases, with 100 km:

| Case (P90, minimum duration) | Off | `join_then_qualify` | `qualify_then_join` |
|---|---|---|---|
| Sea, Peru (5 days) | 239 | 236 | 233 |
| Sea, North Pacific (5 days) | 1654 | 1656 | 1616 |
| Air, Peruvian land (3 days) | 1026 | 1111 | 989 |
| Air, Queensland (3 days) | 537 | 552 | 530 |
| Air, Red Sea (3 days) | 969 | 981 | 952 |

The air domains are small for systems that travel hundreds of kilometres per day.

The open days next to the ends of an event (`event_open_days_left`/`right`) look at missing
data in the cells the event occupied, not in those within `max_shift_km`: missing data around
an end can hide a link by distance without being reported there.

![Daily labels and retrospective track identifiers](assets/synthetic/objects.png)

*Face connectivity, no size cut, smaller-object overlap ≥0.1, no object gap,
minimum track duration 5 days. Numbers are actual IDs; palettes may repeat for
large ID sets. Daily labels restart each day. The central split and merged pieces
share one retrospective connected-component track ID.*

## Genealogy retains the transitions

```python
graph = xhw.build_lineage(objects, field=mask.intensity(), weighted=True)
graph.check_invariants()
graph.check_against(objects)
edges = graph.transitions()
nodes = graph.members(spacetime_event=3)  # object-row indices, not a Dataset
```

The event number in this snippet refers to the constructed tutorial; in another
case obtain it from `graph.dataset.event_number`. The default `LinkPolicy` is
inferred from the recipe's track step (its `join_rule` included), or uses any-positive-overlap linking for
objects without tracking. Explicitly changing policy can change the genealogy.

| Element | Meaning |
|---|---|
| Node | One daily patch in the object table |
| Transition | Candidate shared-cell pair; `linked` identifies edges passing policy; below-threshold edges remain inspectable |
| Branch | Maximal chain of 1-to-1 links; split/merge ends incoming branches and creates outgoing ones |
| Retrospective spacetime event | Connected component of qualifying links, including its branches |
| Monitoring event | Forward identity under `merge_rule="new_event"` or `"survivor"`; provisional/window information remains explicit |

```mermaid
flowchart LR
    A[Branch A: days 1-5] -->|split| B[Branch B: days 6-10]
    A -->|split| C[Branch C: days 6-10]
    B -->|merge| D[Branch D: days 11-15]
    C -->|merge| D
```

*Conceptual diagram of the executed central synthetic event: four branches,
20 daily patches, one split and one merge in a single 15-day spacetime event.*
**[Open the executed notebook](../examples/synthetic.ipynb)** to compare it with the run.

Dominance is an annotation, not permission to delete the other parent or child.
Tracker identity, a branch and a spacetime event are different concepts, even
when some IDs coincide in a particular retrospective configuration. Genealogy
records association/precedence under overlap rules; it does not attribute causes.
Optional `partition_merges` creates a new partitioned ObjectField rather than
rewriting the source labels; it answers a different geometry question.
By default each merged cell goes to the nearest parent cell on the index grid, so a
part can hold a piece that touches no cell of its parent when the patch is not
convex. `method="geodesic"` measures distance along paths inside the patch, with
the neighbourhood of the last segment step, so every piece of a part holds cells of
its parent. `metric="km"` (surfaces) measures in kilometres, which matters away from
the equator; it does not avoid those loose pieces by itself. Both are optional.

Partitioning, with any method, changes the events and not only the borders. Without it,
waves that touch once stay in the same event, and on a large domain over several years
one event can gather most of the wave cells. With it, each parent keeps its own part:
the largest event shrinks and the number of events grows, often several times. Choose it
for the question, not to repair a result: keep the merges to study how waves join and
separate; partition them to follow each wave as its own object. State the choice with the
result.

## Large domains: memory or temporary files

What grows with the length of the record is the maps of the result. `build_objects` makes six:
`label` and `track_id` take 4 bytes per cell and day each, and `valid`, `processed_mask`, `added`
and `removed` 1 byte each. That is **12 bytes per cell and day** (8 without a track step, 4
without a segment step). You choose where they are kept:

| | In memory (default) | In temporary files |
|---|---|---|
| How to ask for it | Nothing to add | `scratch_dir="D:/scratch"`, an existing folder |
| Memory of the program | The maps plus 1 to 2 GiB | 1 to 2 GiB in the cases measured |
| Disk | None | The size of the maps, while the result is in use |
| Time | | Nearly the same while the system has free memory to hold the files; longer without it |
| Result | The same, bit by bit | The same, bit by bit |

```python
objects = xhw.build_objects(mask, recipe=recipe, scratch_dir="D:/scratch")
graph = xhw.build_lineage(objects)      # reads the maps where they are
```

**Which one.** Multiply before starting. The North Pacific at 0.25°, 35 years: 12,784 days × 120 × 280
cells × 12 bytes = 4.8 GiB of maps, and 6.6 GiB with the rest of the program. If that fits in the
free memory, keep the default; if not, use `scratch_dir`, which takes 1.9 GiB there.

- **Warning and limit.** More than 4 GiB of maps in memory give a warning before starting, and
  the calculation goes on. With `max_working_bytes` there is no warning: if the maps take more,
  it stops with a `MemoryError` before computing anything. Only the new maps count, not the
  rest of the program.
- **Temporary files.** Their room is reserved before starting: if there is not enough, it is an
  error then and not halfway. They go away by themselves when nothing uses the result any more,
  also if the program is interrupted, so save the result to keep it. Use a local disk, not a
  folder that is synchronised (Dropbox, OneDrive).
- **The input.** Open it with `chunks`, of less than 100 MB each: data already in memory stay
  there in both modes.
- **The other functions.** `partition_merges` makes new maps and takes the same two arguments.
  `build_lineage` and `graph.check_against` take them too, but need new maps only when the objects
  were opened from a file with `chunks` (5 bytes per cell and day). `compare_objects`, `graph.maps`,
  `build_compound_phases` and `build_coupling_graph` read whole maps into memory.

To save a result without loading its maps at once, write them one by one, in chunks of days:

```python
ds = objects.to_dataset()
maps = [name for name in ds.data_vars if ds[name].dims == ds["label"].dims]
chunks = (min(64, ds["label"].shape[0]), *ds["label"].shape[1:])      # 64 days of the whole grid
ds.drop_vars(maps).to_netcdf("objects.nc", engine="h5netcdf")
for name in maps:
    ds[[name]].to_netcdf("objects.nc", engine="h5netcdf", mode="a", encoding={
        name: {"zlib": True, "complevel": 1, "chunksizes": chunks}})
```

To use it without loading them, open it with `chunks`:

```python
ds = xr.open_dataset("objects.nc", engine="h5netcdf", chunks={})
objects = xhw.ObjectField.from_dataset(ds)
graph = xhw.build_lineage(objects, scratch_dir="D:/scratch")
```

The maps then stay in the file until they are used, so do not replace or delete it meanwhile.
Without `chunks`, `from_dataset` reads them into memory.

## Catalog export qualification

The track duration filter suppresses IDs of short components but retains their
daily **patch labels**. `build_lineage` uses all daily labels, so its valid graph
can contain short components that have no retained tracker ID. This is visible
in the synthetic Peru tutorial (359 spacetime components versus 341 retained tracks).

The graph keeps every component and marks with `event_qualified` those that last the
minimum duration of the track step (the minimum is in its `min_duration_days` attribute).
`graph.to_event_catalog(mask)` exports only the qualified events; the short components stay
in `graph.dataset`, `.series()` and `.maps()`. When both tracking and graph are retrospective
and use the link policy of the track step, the exported rows are the retained tracks; in monitoring, tracking keeps
short IDs flagged `track_qualified=False`, and a short component that grows in a later cut
enters the catalog with the same event number. Objects without a track step give a minimum
of 1 day, and graphs written before 0.1.0 try to export every event. If the track minimum is
shorter than the mask definition's `min_duration_days`, a qualified component that is not
cut by the window can still be shorter than the definition allows, and the export raises
`InvariantError: qualified events shorter than min_duration_days (and not cut by the
window)`; use a track minimum at least as long as the definition's. Check the export with
`graph.check_catalog(...)`.
