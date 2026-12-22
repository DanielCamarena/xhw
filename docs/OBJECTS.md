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
**same grid cells**; it does not advect a patch or link by distance alone.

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
