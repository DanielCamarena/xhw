# Public API reference

[Index](README.md) · [Processing guide](PIPELINE.md) · [Worked tutorials](TUTORIALS.md)

This reference covers all **53** exports in `xhw.__all__`, inspected against the publication candidate **0.2.0**. Signatures below are real signatures, including defaults and keyword-only arguments. Private storage constructors are shown for completeness; create scientific products using factories or `from_dataset`.

## Shared conventions

Examples assume `import xhw` (and `import inspect` for signature inspection) and the named inputs from the synthetic tutorial, unless the example is a self-contained metadata constructor. Run [the API walkthrough](../examples/api_walkthrough.py) for a compact executable inspection/serialization example. Snippets using `hourly` refer to the ERA5 tutorial. No hidden automatic profile configuration, downloading or plotting is implied.

Metadata specs are frozen dataclasses. All provide `to_dict()`, `to_json()`, `from_dict(data)`, `from_json(text)` and `spec_id`; `spec_id` hashes canonical scientific configuration. Keyword constructor errors raise `ValidationError` or a more specific subclass. `Spec.from_json(Spec.to_json())` preserves identity.

Scientific products provide `.dataset`, `.to_dataset()` and `.from_dataset(...)`; use the public `.check_invariants()` / `.check_against(...)` methods available below. Structural validation does not substitute for full numerical checking. `.dataset` is a shallow view with read-only NumPy arrays. Modifications require a new product; serialized specs, identities, flags and provenance stay attached.

For NetCDF persistence use `product.to_dataset().to_netcdf(path, engine="h5netcdf")`, then read the Dataset with `xr.open_dataset(path, engine="h5netcdf")` and use the matching `from_dataset`. Products must be written as NetCDF-4: `h5netcdf` (in the `dev` extra) or `netCDF4` must be installed; with `netCDF4` only, use `engine="netcdf4"` in both calls. Without an explicit engine, xarray may fall back to SciPy, which writes NETCDF3. That format has no `uint8` or `int64`, so `from_dataset` rejects the file it reads back. Some older xarray versions decode integer variables with `units: days` as timedeltas when reading. `from_dataset` converts the product's day counts back to whole days; `decode_timedelta=False` in `open_dataset` keeps them as written. Entity schema and package versions are independent. A newer schema minor may warn, whereas an incompatible major is rejected. Field-dependent graph maps after reading can use an explicitly supplied aligned field; see `LineageGraph.maps` below.

Known limitation: tracking duration filtering does not delete short daily patch labels, so the graph keeps components shorter than the track minimum. `to_event_catalog` exports only the qualified events (`event_qualified`, at least the track minimum) and still rejects a qualified event shorter than the mask definition's minimum and not cut by the window, for example with the default track minimum of 1 day and a definition of 5 days. Graph analysis remains available; see [the observed export constraint](OBJECTS.md#catalog-export-qualification).

## Subdaily preparation

### aggregate_daily

```python
xhw.aggregate_daily(ds: 'xr.Dataset', *, variable: 'str', statistic: 'str', sampling: 'str', input_clock: 'str', day_definition: 'str', time_dim: 'str' = 'time', min_samples_per_day: 'int | None' = None, name: 'str | None' = None) -> 'xr.Dataset'
```

Aggregate a regularly sampled variable to max/min/mean on a declared UTC or fixed-offset day. Returns a Dataset with daily temperature, valid sample counts and aggregation metadata; a day with fewer finite samples than `min_samples_per_day` (by default, every sample of the day) is NaN. Period-ending stamps belong to the preceding interval. Units are preserved. Raises ValidationError for irregular sampling, absent variables, bad clocks or incompatible options.

```python
daily = xhw.aggregate_daily(hourly, variable="mx2t", statistic="max",
    sampling="period_ending", input_clock="UTC", day_definition="offset:-05:00", name="tx")
```

### interpolate_gaps

```python
xhw.interpolate_gaps(ds: 'xr.Dataset', *, variable: 'str', grid: 'GridSpec', max_days: 'int', max_filled_fraction: 'float') -> 'xr.Dataset'
```

Fill only interior runs of non-finite temperature (NaN, `+inf`, `-inf`) up to max_days. Returns a new Dataset with filled evidence and low-data-quality flags when max_filled_fraction is exceeded. These are preprocessing limits, not detector event gaps. Observed-only baseline quantiles exclude filled values. Each temporal series is materialized for interpolation.

```python
prepared = xhw.interpolate_gaps(ds, variable="sst", grid=grid,
    max_days=2, max_filled_fraction=0.05)
```

## Baseline and detection

### fit_baseline

```python
xhw.fit_baseline(ds: 'xr.Dataset', *, variable: 'str | tuple[str, ...]', grid: 'GridSpec', baseline: 'BaselineSpec', definition: 'DefinitionSpec', provenance: 'Provenance | None' = None) -> 'BaselineResult'
```

Fit a fixed seasonal or one of six dynamic references and thresholds on explicit scientific specs. Returns BaselineResult with reference, threshold, sample diagnostics and decomposition/per-year fields where configured. Raises UnitsError, CalendarNotSupportedError, ValidationError or NotSupportedError for incompatible data/specs/methods; optional engines can require extra dependencies. Exact quantiles require complete temporal chunks; dynamic decomposition and validation can be eager. See BASELINES.md for all methods and defaults.

```python
fitted = xhw.fit_baseline(prepared, variable="sst", grid=grid,
    baseline=baseline, definition=definition)
fitted.check_invariants()
```

### detect

```python
xhw.detect(ds: 'xr.Dataset', *, variable: 'str | tuple[str, ...]', grid: 'GridSpec', definition: 'DefinitionSpec', baseline_result: 'BaselineResult', provenance: 'Provenance | None' = None) -> 'XMask'
```

Compare daily temperature with a compatible fitted baseline, apply component lags/AND if present, qualify runs then join gaps under the declared rule. Returns XMask preserving exceedance, membership, joined gaps, validity, invalid_reason and optional filled. Identity, unit, grid and aggregation mismatches raise validation errors. Detection needs complete temporal series per processed spatial chunk.

```python
mask = xhw.detect(prepared, variable="sst", grid=grid,
    definition=definition, baseline_result=fitted)
mask.check_invariants()
```

### build_catalog

```python
xhw.build_catalog(mask: 'XMask', *, analysis_mode: 'str', provenance: 'Provenance | None' = None) -> 'EventCatalog'
```

Enumerate temporal events independently at each cell. Returns EventCatalog with dates, counts, intensities, categories if configured, location indices and boundary censoring. analysis_mode declares retrospective or monitoring; context can provide additional mask context. The event table is materialized. It is not a distinct spatial-event census.

```python
catalog = xhw.build_catalog(mask, analysis_mode="retrospective")
catalog.check_against(mask)
```

### in_base_rates

```python
xhw.in_base_rates(ds: 'xr.Dataset', *, variable: 'str | tuple[str, ...]', grid: 'GridSpec', baseline_result: 'BaselineResult', provenance: 'Provenance | None' = None) -> 'xr.Dataset'
```

Average annual exceedance/event-day rates across year-substitution bootstrap replicas. Returns xarray Dataset with exceedance_frequency, event_day_frequency and valid_days on a year axis. It needs a BaselineResult from these data and a compatible percentile definition; ValidationError rejects a mismatched baseline or unsupported configuration. It is not a daily binary mask and can require many complete fits.

```python
rates = xhw.in_base_rates(prepared, variable="sst", grid=grid,
    baseline_result=fitted)
```

## Objects and genealogy

### build_objects

```python
xhw.build_objects(mask: 'XMask', *, recipe: 'SpatialRecipe | None' = None, analysis_mode: 'str' = 'retrospective', calibration=None, provenance: 'Provenance | None' = None, scratch_dir: 'str | PathLike | None' = None, max_working_bytes: 'int | None' = None) -> 'ObjectField'
```

Execute an ordered SpatialRecipe on the selected XMask layer restricted to valid cells. Returns ObjectField with processed_mask/added/removed, daily labels/table when segmented, and tracker IDs only with an explicit track step. Default is exceedance → segment, without a duration rule or tracking. Point support, unsupported geometry and unfrozen monitoring percentile calibration are rejected.

The mask is evaluated once, in parts, when the function is called. The maps of the result take 12 bytes per cell and day (8 without tracks, 4 without patches), in memory or, with `scratch_dir`, in temporary files; `max_working_bytes` limits those kept in memory. See [memory or temporary files](OBJECTS.md#large-domains-memory-or-temporary-files).

```python
objects = xhw.build_objects(mask, recipe=recipe, analysis_mode="retrospective")
objects.check_invariants()
objects.check_against(mask)
```

### build_lineage

```python
xhw.build_lineage(objects: 'ObjectField', *, policy: 'LinkPolicy | None' = None, analysis_mode: 'str | None' = None, merge_rule: 'str' = 'new_event', field: 'xr.DataArray | None' = None, weighted: 'bool' = True, provenance: 'Provenance | None' = None, scratch_dir: 'str | PathLike | None' = None, max_working_bytes: 'int | None' = None) -> 'LineageGraph'
```

Create daily-node transitions, branches and spacetime-event metrics from an ObjectField containing labels. policy defaults to the track step or any-positive-overlap policy. Every shared candidate remains in transitions; linked selects the policy-qualified edges. field is optional and must align to the object grid/time; weighted uses cell measures for spatial means. Returns LineageGraph; it is a complete-window analysis, not persistent incremental state. It reads the maps of the objects where they are. If they were opened from a file with `chunks`, two are copied first (5 bytes per cell and day), to memory or to `scratch_dir`; `max_working_bytes` limits the copies in memory.

```python
graph = xhw.build_lineage(objects, field=mask.intensity(), weighted=True)
graph.check_against(objects)
```

### neighbor_fraction

```python
xhw.neighbor_fraction(mask: 'XMask', *, footprint: 'Footprint', layer: 'str' = 'exceedance') -> 'xr.DataArray'
```

Return the fraction of valid neighbours in the requested mask layer under the footprint. The denominator is valid neighbours, not all geometric neighbours; inspect missing/no-neighbour output before thresholding. Returns DataArray; supported line/surface/volume grids only. It does not train a classifier or change XMask.

```python
fractions = xhw.neighbor_fraction(mask, footprint=xhw.Footprint.connected(1),
    layer="event_membership")
```

### ingest_objects

```python
xhw.ingest_objects(labels: 'xr.DataArray', *, mask: 'XMask', kind: 'str', source: 'SourceRef', method: 'str', source_layer: 'str' = 'exceedance', analysis_mode: 'str' = 'retrospective', provenance: 'Provenance | None' = None, connectivity: 'Footprint | None' = None, on_violation: 'str' = 'error') -> 'ObjectField'
```

Read external daily patches or tracks as a new ObjectField with declared source provenance. Data must align to the mask grid/time, use nonnegative integer labels and respect validity. kind selects patches/tracks; background is zero. It does not run upstream algorithms or rewrite original detection. Raises ValidationError for malformed labels and NotSupportedError for unsupported grids.

```python
external = xhw.ingest_objects(objects.dataset.label, mask=mask, kind="patches",
    method="tutorial-copy", source_layer="event_membership",
    source=xhw.SourceRef(dataset_id="example:external-labels", variable="label",
        accessed="2026-10-10", product_status="unknown"))
```

### compare_objects

```python
xhw.compare_objects(a: 'ObjectField', b: 'ObjectField') -> 'xr.Dataset'
```

Compare compatible ObjectFields derived from the same mask. Returns a Dataset of processed-mask overlap and object-comparison metrics. It does not infer which method is physically better. Identity/geometry incompatibilities raise ValidationError; comparisons are eager.

```python
comparison = xhw.compare_objects(objects, external)
```

### partition_merges

```python
xhw.partition_merges(objects: 'ObjectField', mask: 'XMask', *, policy: 'LinkPolicy | None' = None, method: 'str' = 'nearest', metric: 'str' = 'index', provenance: 'Provenance | None' = None, scratch_dir: 'str | PathLike | None' = None, max_working_bytes: 'int | None' = None) -> 'ObjectField'
```

Optionally partition merge geometry into branches using the mask and a declared LinkPolicy. Returns a new ObjectField, preserving the source field. This is a different geometry analysis from retaining all parents in genealogy. Requires compatible labels, mask identity and supported geometry; validation errors explain failures. Its maps are new ones: `scratch_dir` and `max_working_bytes` work as in `build_objects`. `method="nearest"` (default) gives each merged cell to the nearest parent cell in a straight line; `method="geodesic"` gives it to the parent whose overlap is nearest along paths inside the patch, so no piece of a part is reached across a gap. `metric="index"` (default) measures on the index grid; `metric="km"` (surfaces only) uses great-circle distances between cell centres. With either option, a cell at the same distance from several parents goes to the one with the lowest label.

```python
partitioned = xhw.partition_merges(objects, mask)
partitioned.check_against(mask)
```

## Compound events and coupling

Builders and products that relate an atmospheric and a marine side detected separately; see the [compound guide](COMPOUND.md). Results are descriptive: no significance test and no causal attribution.

### build_compound_phases

```python
xhw.build_compound_phases(ahw, mhw, coupling: 'CouplingSpec', *, window=None, provenance: 'Provenance | None' = None, pairs: 'PairsTable | None' = None, time_matching: 'str | None' = None, on_day_definition_mismatch: 'str' = 'warn', day_shift: 'int' = 0, overlap: 'OverlapTable | None' = None, tolerance: 'float | None' = None, tile_cells: 'int | None' = None) -> 'CompoundPhase'
```

Concurrent phases (`mask_first`) of an atmospheric and a marine side, each an `(XMask, EventCatalog)` tuple, under one of the four spatial rules of `coupling`. `pairs` (coastal_pairs) and `overlap` (coupling_grid, or column_projection on another horizontal grid) must be the tables whose checksums `coupling` names; `tolerance` is required by coupling_grid and column_projection. `time_matching` pairs days by `date` or `exact` stamps; `day_shift` (-1, 0, +1; coastal_pairs and coupling_grid) is a declared sensitivity trial of the label alignment, stored as an attribute. `window` is an inclusive evaluation window of the atmospheric axis. Eager: computes both masks; states are time x units arrays. Descriptive only. See the [compound guide](COMPOUND.md).

```python
phases = xhw.build_compound_phases((ahw_mask, ahw_catalog), (mhw_mask, mhw_catalog), coupling)
phases.check_invariants()
```

### build_coupling_graph

```python
xhw.build_coupling_graph(ahw, mhw, coupling: 'CouplingSpec', *, window=None, pairs: 'PairsTable | None' = None, overlap: 'OverlapTable | None' = None, tolerance: 'float | None' = None, phases: 'CompoundPhase | None' = None, provenance: 'Provenance | None' = None, time_matching: 'str | None' = None, on_day_definition_mismatch: 'str' = 'warn', max_working_bytes: 'int' = 4294967296, tile_cells: 'int | None' = None) -> 'CouplingGraph'
```

Event-first association graph (`event_first`, `max_separation_days` required). Each side is an `(XMask, EventCatalog)` tuple with a `point_temporal` catalog or a `TrackedSide`. Edges are concurrences and precedences with at most `max_separation_days` days strictly between; `lag_window_days` only sets `edge_lag_in_window`. A precedence that a censored start or end leaves open is `pending`: the limit then applies to the separations still possible, so its observed `edge_separation_days` may be larger; every node gets a search status. `phases` optionally links concurrences to a compatible CompoundPhase. Stops with `MemoryError` before exceeding `max_working_bytes` (an estimate); `tile_cells` bands the coupling_grid build with an identical result. Eager. Descriptive only: association and precedence are not causation.

```python
graph = xhw.build_coupling_graph((ahw_mask, ahw_catalog), (mhw_mask, mhw_catalog), coupling)
graph.check_invariants()
```

### build_nearest_sea_pairs

```python
xhw.build_nearest_sea_pairs(ahw: 'XMask', mhw: 'XMask', *, max_distance_km: 'float', tie_tolerance_km: 'float' = 1e-09, ties: 'str' = 'first', band_km: 'tuple[float, float] | None' = None, min_land_fraction: 'float | None' = None) -> 'PairsTable'
```

Pair each land cell of the AHW mask (`air_over_land`) with its nearest sea cell of the MHW mask (`ocean`) by great-circle distance between cell centres, up to `max_distance_km`. `ties` is `first` or `all`; `band_km` keeps land cells whose nearest sea cell is in `(lo, hi]`; `min_land_fraction` needs a `domain_fraction` grid variable. Returns a PairsTable with a deterministic checksum.

```python
pairs = xhw.build_nearest_sea_pairs(ahw_mask, mhw_mask, max_distance_km=50.0)
print(pairs.n_pairs, pairs.checksum)
```

### build_overlap_table

```python
xhw.build_overlap_table(source: 'XMask', target: 'XMask', *, min_coverage: 'float | None' = None) -> 'OverlapTable'
```

Exact overlap on the sphere of the cells of two regular latitude-longitude grids: `source` is the remapped side and `target` the grid of the result. Only grids and domain masks are read. `min_coverage` in (0, 1] keeps target cells whose eligible area covers at least that fraction. Builds O(pieces) arrays in memory. Returns an OverlapTable with a deterministic checksum.

```python
overlap = xhw.build_overlap_table(ahw_mask, mhw_mask)
print(overlap.n_cells, overlap.n_pieces)
```

### CompoundPhase

```python
xhw.CompoundPhase(_dataset: 'xr.Dataset', coupling: 'CouplingSpec', grid_a: 'GridSpec', grid_m: 'GridSpec', definition_a: 'DefinitionSpec', definition_m: 'DefinitionSpec', baseline_a: 'BaselineSpec', baseline_m: 'BaselineSpec', provenance: 'Provenance', analysis_mode: 'str', source_mask_run_id_a: 'str', source_mask_run_id_m: 'str', source_catalog_run_id_a: 'str', source_catalog_run_id_m: 'str', window_start: 'str', window_end: 'str', geometry_evidence: 'str', schema_version: 'str' = '0.1') -> None
```

Result of `build_compound_phases`: daily states `state_a`, `state_m`, `state_joint`, the phase field `phase_id`, per-unit tallies and the `phase`, `relation` and `parent` tables; with coastal_pairs also the pairs, per-source-event summaries and union totals. Schema 0.1. Build it with the factory; read a saved one with `from_dataset`.

```python
restored = xhw.CompoundPhase.from_dataset(phases.to_dataset())
restored.check_invariants()
```

Public fields: `coupling`, `grid_a`, `grid_m`, `definition_a`, `definition_m`, `baseline_a`, `baseline_m`, `provenance`, `analysis_mode`, `source_mask_run_id_a`, `source_mask_run_id_m`, `source_catalog_run_id_a`, `source_catalog_run_id_m`, `window_start`, `window_end`, `geometry_evidence`, `schema_version`.

Inspection properties: `dataset`, `overlap`, `pairs`.

Public methods (inherited serialization methods included):

```python
check_invariants(self) -> 'None'
from_dataset(ds: 'xr.Dataset', *, copy: 'bool' = False) -> 'CompoundPhase'
to_dataset(self) -> 'xr.Dataset'
```

### CouplingGraph

```python
xhw.CouplingGraph(_dataset: 'xr.Dataset', coupling: 'CouplingSpec', grid_a: 'GridSpec', grid_m: 'GridSpec', definition_a: 'DefinitionSpec', definition_m: 'DefinitionSpec', baseline_a: 'BaselineSpec', baseline_m: 'BaselineSpec', provenance: 'Provenance', analysis_mode: 'str', source_mask_run_id_a: 'str', source_mask_run_id_m: 'str', source_catalog_run_id_a: 'str', source_catalog_run_id_m: 'str', window_start: 'str', window_end: 'str', schema_version: 'str' = '0.1') -> None
```

Result of `build_coupling_graph`: tables along `node`, `edge`, `witness` and `edge_phase`. Edges are stored as (A, M) pairs; the direction of a precedence is in `edge_association_type`. `check_against` rebuilds the graph from its sources and compares every table. `edge_view` returns one edge with its nodes, witnesses and phase links. Schema 0.1.

```python
accepted = graph.dataset.edge_number.values[graph.dataset.edge_status.values == 0]
if accepted.size:                            # a pending or missing edge raises ValidationError
    edge = graph.edge_view(int(accepted[0]))
graph.check_against((ahw_mask, ahw_catalog), (mhw_mask, mhw_catalog))
```

Public fields: `coupling`, `grid_a`, `grid_m`, `definition_a`, `definition_m`, `baseline_a`, `baseline_m`, `provenance`, `analysis_mode`, `source_mask_run_id_a`, `source_mask_run_id_m`, `source_catalog_run_id_a`, `source_catalog_run_id_m`, `window_start`, `window_end`, `schema_version`.

Inspection properties: `dataset`, `phase_link_status`.

Public methods (inherited serialization methods included):

```python
check_against(self, ahw, mhw, *, pairs: 'PairsTable | None' = None, overlap: 'OverlapTable | None' = None, phases: 'CompoundPhase | None' = None, max_working_bytes: 'int' = 4294967296, tile_cells: 'int | None' = None) -> 'None'
check_invariants(self) -> 'None'
edge_view(self, edge_number: 'int') -> 'xr.Dataset'
from_dataset(ds: 'xr.Dataset', *, copy: 'bool' = False) -> 'CouplingGraph'
to_dataset(self) -> 'xr.Dataset'
```

### PairsTable

```python
xhw.PairsTable(_dataset: 'xr.Dataset') -> None
```

Saved coastal pairs along dimension `pair`: indices and coordinates of both cells, unrounded distance, number of ties, declared band and land fraction (NaN when not checked). `checksum` is the value to put in `spatial_params` as `pairs_table`.

```python
restored = xhw.PairsTable.from_dataset(pairs.to_dataset())
assert restored.checksum == pairs.checksum
```

Inspection properties: `checksum`, `dataset`, `land_dims`, `max_distance_km`, `n_pairs`, `sea_dims`.

Public methods (inherited serialization methods included):

```python
cell_keys(self) -> 'tuple[np.ndarray, np.ndarray]'
check_invariants(self) -> 'None'
from_dataset(ds: 'xr.Dataset') -> 'PairsTable'
locate(self, ahw: 'XMask', mhw: 'XMask') -> 'tuple[np.ndarray, np.ndarray]'
to_dataset(self) -> 'xr.Dataset'
```

### OverlapTable

```python
xhw.OverlapTable(_dataset: 'xr.Dataset') -> None
```

Saved overlap pieces along dimension `piece`: indices and centres of both cells, exact intersection area, geometric areas, eligible area and coverage of the target cell, and declared cell measures (informative). `checksum` is the value to put in `spatial_params` as `grid`.

```python
restored = xhw.OverlapTable.from_dataset(overlap.to_dataset())
assert restored.checksum == overlap.checksum
```

Inspection properties: `checksum`, `dataset`, `min_coverage`, `n_cells`, `n_pieces`, `source_dims`, `target_dims`.

Public methods (inherited serialization methods included):

```python
cell_ids(self) -> 'np.ndarray'
check_invariants(self) -> 'None'
first_pieces(self) -> 'np.ndarray'
from_dataset(ds: 'xr.Dataset') -> 'OverlapTable'
locate(self, source: 'XMask', target: 'XMask') -> 'tuple[np.ndarray, np.ndarray]'
to_dataset(self) -> 'xr.Dataset'
```

### TrackedSide

```python
xhw.TrackedSide(mask: 'XMask', local: 'EventCatalog', objects: 'ObjectField', lineage: 'LineageGraph', tracked: 'EventCatalog')
```

One side of `build_coupling_graph` given by tracked spacetime events: the XMask, its `point_temporal` catalog (`local`), the ObjectField, the LineageGraph and its `object_tracked` catalog (`tracked`). The five products must form one provenance chain; each active tracked event is one node. A named tuple.

```python
side = xhw.TrackedSide(mhw_mask, mhw_catalog, objects, lineage, tracked_catalog)
```

Public fields: `mask`, `local`, `objects`, `lineage`, `tracked`.

## Metadata contracts

### SourceRef

```python
xhw.SourceRef(*, dataset_id: 'str', variable: 'str', accessed: 'str', product_status: "Literal['final', 'preliminary', 'unknown']", version: 'str | None' = None, query: 'str | None' = None, checksum: 'str | None' = None) -> None
```

Dataset identity, variable, accessed date, final/preliminary/unknown status, optional product version/query/checksum. Validates metadata shape, not remote existence or scientific quality. A hash identifies bytes; retain the physical selection too.

```python
source = xhw.SourceRef(dataset_id="synthetic:demo", variable="sst",
    accessed="2026-10-10", product_status="final")
```

Public fields: `dataset_id`, `variable`, `accessed`, `product_status`, `version`, `query`, `checksum`.

Inspection properties: `short_id`, `spec_id`.

Public methods (inherited serialization methods included):

```python
from_dict(data: 'dict[str, Any]')
from_json(text: 'str')
to_dict(self) -> 'dict[str, Any]'
to_json(self) -> 'str'
```

### ProcessingStep

```python
xhw.ProcessingStep(*, name: 'str', params: 'tuple[tuple[str, str | int | float | bool | None], ...]' = ()) -> None
```

Named serializable operation with scalar parameter pairs. Used in provenance and aggregation metadata. Parameters cannot contain arbitrary Python objects or secrets.

```python
step = xhw.ProcessingStep(name="subset", params=(("latitude_min", -12.0),))
```

Public fields: `name`, `params`.

Inspection properties: `short_id`, `spec_id`.

Public methods (inherited serialization methods included):

```python
from_dict(data: 'dict[str, Any]')
from_json(text: 'str')
to_dict(self) -> 'dict[str, Any]'
to_json(self) -> 'str'
```

### Provenance

```python
xhw.Provenance(*, run_id: 'str', created_utc: 'str', software: 'tuple[tuple[str, str], ...]', inputs: 'tuple[SourceRef, ...]' = (), parents: 'tuple[str, ...]' = (), steps: 'tuple[ProcessingStep, ...]' = ()) -> None
```

Run identity, UTC creation time, software versions, input SourceRefs, parent runs and ordered ProcessingSteps. new() captures versions and generates a run UUID. Execution provenance is separate from scientific review status.

```python
provenance = xhw.Provenance.new(inputs=(source,), steps=(step,))
```

Public fields: `run_id`, `created_utc`, `software`, `inputs`, `parents`, `steps`.

Inspection properties: `short_id`, `spec_id`.

Public methods (inherited serialization methods included):

```python
from_dict(data: 'dict[str, Any]')
from_json(text: 'str')
new(*, inputs: 'tuple[SourceRef, ...]' = (), parents: 'tuple[str, ...]' = (), steps: 'tuple[ProcessingStep, ...]' = ()) -> 'Provenance'
to_dict(self) -> 'dict[str, Any]'
to_json(self) -> 'str'
```

### CoordRoles

```python
xhw.CoordRoles(*, lat: 'str | None' = None, lon: 'str | None' = None, depth: 'str | None' = None, along: 'str | None' = None) -> None
```

Names of latitude/longitude/depth/along coordinates, including supported 2-D horizontal coordinates. Names refer to variables in the Dataset; this does not create coordinates.

```python
coords = xhw.CoordRoles(lat="lat", lon="lon")
```

Public fields: `lat`, `lon`, `depth`, `along`.

Inspection properties: `short_id`, `spec_id`.

Public methods (inherited serialization methods included):

```python
from_dict(data: 'dict[str, Any]')
from_json(text: 'str')
to_dict(self) -> 'dict[str, Any]'
to_json(self) -> 'str'
```

### CellMeasure

```python
xhw.CellMeasure(*, kind: "Literal['none', 'unit', 'length', 'area', 'volume']", var: 'str | None' = None, units: 'str | None' = None) -> None
```

Declared none/unit/length/area/volume measure; physical weights name a variable and units. unit is an explicit cell-count approximation. A volume can be constructed from area times VerticalSpec thickness. grid.check verifies compatibility.

```python
measure = xhw.CellMeasure(kind="area", var="cell_area", units="m2")
```

Public fields: `kind`, `var`, `units`.

Inspection properties: `short_id`, `spec_id`.

Public methods (inherited serialization methods included):

```python
from_dict(data: 'dict[str, Any]')
from_json(text: 'str')
to_dict(self) -> 'dict[str, Any]'
to_json(self) -> 'str'
```

### VerticalSpec

```python
xhw.VerticalSpec(*, coordinate: 'str', thickness: 'str', thickness_units: 'str', time_dependent: 'bool') -> None
```

Vertical coordinate, thickness variable/units, geometry and optional bounds/static conventions. Time-dependent geometry is representable as metadata but rejected by current object processing. Physical vertical gaps depend on these thicknesses.

```python
vertical = xhw.VerticalSpec(coordinate="depth", thickness="dz",
    thickness_units="m", time_dependent=False)
```

Public fields: `coordinate`, `thickness`, `thickness_units`, `time_dependent`.

Inspection properties: `short_id`, `spec_id`.

Public methods (inherited serialization methods included):

```python
from_dict(data: 'dict[str, Any]')
from_json(text: 'str')
to_dict(self) -> 'dict[str, Any]'
to_json(self) -> 'str'
```

### NativeGrid

```python
xhw.NativeGrid(*, product: 'str', resolution: 'str', is_native: 'bool', regridded_from: 'SourceRef | None' = None) -> None
```

Product, resolution, native-grid declaration and optional metadata. A native declaration does not erase a documented selection or decimation; the GLORYS case in xhw-benchmark records both.

```python
native = xhw.NativeGrid(product="my product", resolution="0.25 degree", is_native=True)
```

Public fields: `product`, `resolution`, `is_native`, `regridded_from`.

Inspection properties: `short_id`, `spec_id`.

Public methods (inherited serialization methods included):

```python
from_dict(data: 'dict[str, Any]')
from_json(text: 'str')
to_dict(self) -> 'dict[str, Any]'
to_json(self) -> 'str'
```

### GridSpec

```python
xhw.GridSpec(*, support: "Literal['point', 'line', 'surface', 'volume']", topology: "Literal['none', 'transect', 'structured', 'unstructured']", time_dim: 'str', spatial_dims: 'tuple[str, ...]', coords: 'CoordRoles', calendar: 'str', frequency: "Literal['1D']", time_axes: "Literal['single', 'forecast']", periodic_x: 'bool', cell_measure: 'CellMeasure', vertical: 'VerticalSpec | None', domain: "Literal['ocean', 'land', 'air_over_ocean', 'air_over_land']", domain_mask: 'str', domain_fraction: 'str | None', native: 'NativeGrid') -> None
```

Temperature support/topology, dimension names, coordinate roles, daily frequency/calendar, time axes, periodic longitude, physical weights and domain. check(ds) validates names, axes, geometry and relevant metadata; no mandatory regridding is performed. See [profiles.py](../examples/profiles.py) for complete surface and point constructors.

```python
grid.check(ds)
roundtrip = xhw.GridSpec.from_json(grid.to_json())
assert roundtrip.spec_id == grid.spec_id
```

Public fields: `support`, `topology`, `time_dim`, `spatial_dims`, `coords`, `calendar`, `frequency`, `time_axes`, `periodic_x`, `cell_measure`, `vertical`, `domain`, `domain_mask`, `domain_fraction`, `native`.

Inspection properties: `short_id`, `spec_id`.

Public methods (inherited serialization methods included):

```python
check(self, ds: 'xr.Dataset') -> 'None'
from_dict(data: 'dict[str, Any]')
from_json(text: 'str')
to_dict(self) -> 'dict[str, Any]'
to_json(self) -> 'str'
```

### DailyComponent

```python
xhw.DailyComponent(*, variable: 'str', daily_statistic: "Literal['native', 'mean', 'max', 'min']", percentile: 'float', lag_days: 'int') -> None
```

One daily variable/statistic/percentile/lag in an AND AHW definition. Lag 1 means component temperature on D+1 is tested relative to reference day D. Each component has its own fitted threshold.

```python
component = xhw.DailyComponent(variable="tn_daily", daily_statistic="min",
    percentile=90.0, lag_days=1)
```

Public fields: `variable`, `daily_statistic`, `percentile`, `lag_days`.

Inspection properties: `short_id`, `spec_id`.

Public methods (inherited serialization methods included):

```python
from_dict(data: 'dict[str, Any]')
from_json(text: 'str')
to_dict(self) -> 'dict[str, Any]'
to_json(self) -> 'str'
```

### DefinitionSpec

```python
xhw.DefinitionSpec(*, profile: 'str', phenomenon: "Literal['mhw', 'mcs', 'ahw']", variable: 'str', combination: "Literal['single', 'and_daily']", daily_statistic: "Literal['native', 'mean', 'max', 'min']", day_definition: 'str', tail: "Literal['upper', 'lower']", comparator: "Literal['>', '>=', '<', '<=']", threshold_kind: "Literal['percentile', 'absolute']", percentile: 'float | None', absolute_threshold: 'tuple[float, str] | None', min_duration_days: 'int', max_gap_days: 'int', join_rule: "Literal['qualify_then_join', 'join_then_qualify']", missing_policy: "Literal['break', 'as_non_exceedance']", season_months: 'tuple[int, ...] | None', category_scheme: "Literal['hobday2018', 'schlegel2021'] | None", components: 'tuple[DailyComponent, ...] | None' = None) -> None
```

The complete detection definition: phenomenon, variable meaning, tail/comparator, percentile or absolute threshold, daily clock/statistic, duration/gaps/join order, missing policy, categories and optional joint components. Profile strings label rather than auto-configure this contract. `season_months` must be `None`: select a season after detection with `EventCatalog.select_months`. Bad combinations raise ValidationError. See the executed tutorials for complete constructors.

```python
print(definition.to_dict())
assert xhw.DefinitionSpec.from_json(definition.to_json()).spec_id == definition.spec_id
```

Public fields: `profile`, `phenomenon`, `variable`, `combination`, `daily_statistic`, `day_definition`, `tail`, `comparator`, `threshold_kind`, `percentile`, `absolute_threshold`, `min_duration_days`, `max_gap_days`, `join_rule`, `missing_policy`, `season_months`, `category_scheme`, `components`.

Inspection properties: `short_id`, `spec_id`.

Public methods (inherited serialization methods included):

```python
from_dict(data: 'dict[str, Any]')
from_json(text: 'str')
to_dict(self) -> 'dict[str, Any]'
to_json(self) -> 'str'
```

### BaselineSpec

```python
xhw.BaselineSpec(*, method: "Literal['fixed_climatology', 'shifting', 'detrended', 'stl', 'gam', 'ssa', 'state_space']", computed_on: "Literal['temperature', 'anomaly']", reference_period: 'tuple[str, str]', source: 'SourceRef', doy_window_days: 'int | None', smoothing_window_days: 'int | None', percentile_estimator: 'str', leap_day_policy: "Literal['hobday_366_interp', 'calendar_doy', 'not_applicable']", min_samples: 'int', fit_mode: "Literal['retrospective', 'causal']", available_until: 'str | None', params: 'tuple[tuple[str, str | int | float], ...]' = (), in_base_correction: "Literal['none', 'mean_threshold', 'leave_one_year_out']" = 'none') -> None
```

Baseline method, observed reference period, source, seasonal windows/estimator/leap policy, sample minimum, retrospective/causal availability, parameters and in-base correction. Scientific defaults of dynamic method parameters are validated during fit. reference_years exposes the declared year set. See BASELINES.md.

```python
from dataclasses import replace
dynamic = replace(baseline, method="detrended", params=(("trend_degree", 1),))
```

Public fields: `method`, `computed_on`, `reference_period`, `source`, `doy_window_days`, `smoothing_window_days`, `percentile_estimator`, `leap_day_policy`, `min_samples`, `fit_mode`, `available_until`, `params`, `in_base_correction`.

Inspection properties: `reference_years`, `short_id`, `spec_id`.

Public methods (inherited serialization methods included):

```python
available_before(self, instant: 'np.datetime64') -> 'bool'
from_dict(data: 'dict[str, Any]')
from_json(text: 'str')
to_dict(self) -> 'dict[str, Any]'
to_json(self) -> 'str'
```

### CouplingSpec

```python
xhw.CouplingSpec(*, strategy: "Literal['event_first', 'mask_first']", phenomena: 'tuple[str, str]', spatial_rule: "Literal['same_support', 'coupling_grid', 'coastal_pairs', 'column_projection']", spatial_params: 'tuple[tuple[str, str | float], ...]', lag_window_days: 'tuple[int, int]', membership_basis: "Literal['exceedance', 'event_membership']", min_phase_days: 'int', matching: "Literal['many_to_many']", max_separation_days: 'int | None' = None) -> None
```

The association rule read by `build_compound_phases` (`strategy="mask_first"`) and `build_coupling_graph` (`strategy="event_first"`). The spec itself validates metadata, spatial rule, lag window, membership basis and participating catalog identities (`check_catalogs`); the builders compute the association. Required `spatial_params` per rule: none for `same_support`; `pairs_table` (a PairsTable checksum) and `max_distance_km` for `coastal_pairs`; `grid` (an OverlapTable checksum), `remap` (only `"fractional_coverage"`) and `binarization_threshold` (in (0, 1]) for `coupling_grid`; `depth_min_m` and `depth_max_m` for `column_projection`. The spec accepts `column_projection` with those two keys, but both builders also need `column_threshold` and `min_vertical_coverage` (no default) and a `tolerance` with `0 <= tolerance < column_threshold`. `lag_window_days` only marks relations and edges as inside or outside the window; it never removes them. See the [compound guide](COMPOUND.md#the-coupling-rule).

```python
coupling = xhw.CouplingSpec(strategy="event_first", phenomena=("ahw", "mhw"),
                            spatial_rule="same_support", spatial_params=(),
                            lag_window_days=(-10, 10), membership_basis="event_membership",
                            min_phase_days=1, matching="many_to_many", max_separation_days=3)
```

With `spatial_rule="column_projection"`, `spatial_params` also accepts `column_threshold` and `min_vertical_coverage`, each in (0, 1], and the horizontal grid keys `grid`, `remap` (only `"fractional_coverage"`) and `binarization_threshold` (in (0, 1]), all three or none. `max_separation_days` is `None` or an integer >= 0 and applies only to `strategy="event_first"`, where `build_coupling_graph` requires it. Absent, these leave the `spec_id` unchanged. NumPy integers are accepted and stored as Python `int`.

Public fields: `strategy`, `phenomena`, `spatial_rule`, `spatial_params`, `lag_window_days`, `membership_basis`, `min_phase_days`, `matching`, `max_separation_days`.

Inspection properties: `short_id`, `spec_id`.

Public methods (inherited serialization methods included):

```python
check_catalogs(self, atmospheric, marine) -> 'None'
from_dict(data: 'dict[str, Any]')
from_json(text: 'str')
to_dict(self) -> 'dict[str, Any]'
to_json(self) -> 'str'
```

## Recipe contracts

### Footprint

```python
xhw.Footprint(*, kind: "Literal['connectivity', 'radius', 'offsets']", connectivity: 'int | None' = None, radius_km: 'float | None' = None, offsets: 'tuple[tuple[int, ...], ...] | None' = None, vertical_gap_m: 'float | None' = None) -> None
```

Neighbourhood: connected rank 1/2/3, physical surface disk or symmetric explicit index offsets. Optional vertical_gap_m uses intervening thickness on volumes; adjacent layers touch at gap zero. Different footprints change patches, never original evidence.

```python
faces = xhw.Footprint.connected(1)
diagonals = xhw.Footprint.connected(2)
physical = xhw.Footprint.connected(1, vertical_gap_m=5.0)
```

Public fields: `kind`, `connectivity`, `radius_km`, `offsets`, `vertical_gap_m`.

Inspection properties: `physical_vertical`, `short_id`, `spec_id`.

Public methods (inherited serialization methods included):

```python
connected(rank: 'int' = 1, vertical_gap_m: 'float | None' = None) -> 'Footprint'
disc(radius_km: 'float') -> 'Footprint'
explicit(offsets) -> 'Footprint'
from_dict(data: 'dict[str, Any]')
from_json(text: 'str')
to_dict(self) -> 'dict[str, Any]'
to_json(self) -> 'str'
```

### MinArea

```python
xhw.MinArea(*, kind: "Literal['none', 'percentile', 'domain_fraction', 'absolute_km', 'absolute_km2', 'absolute_km3', 'cells']", value: 'float | None' = None, floor_km2: 'float | None' = None) -> None
```

Minimum physical patch size: none, domain_fraction in percent, retrospective/frozen-calibration percentile, or absolute km/km2/km3. default() is at least 4 grid cells (`cells`, independent of the domain size; 0.0.1 used 5% of the domain). percentile optional floor_km2 applies only to the supported area convention.

```python
cut = xhw.MinArea.default()
assert cut.value == 5.0
no_cut = xhw.MinArea.none()
```

Public fields: `kind`, `value`, `floor_km2`.

Inspection properties: `short_id`, `spec_id`.

Public methods (inherited serialization methods included):

```python
default() -> 'MinArea'
from_dict(data: 'dict[str, Any]')
from_json(text: 'str')
none() -> 'MinArea'
to_dict(self) -> 'dict[str, Any]'
to_json(self) -> 'str'
```

### RecipeStep

```python
xhw.RecipeStep(*, op: "Literal['persist', 'open', 'close', 'segment', 'fill_holes', 'track']", footprint: 'Footprint | None' = None, min_area: 'MinArea | None' = None, min_duration_days: 'int | None' = None, max_gap_days: 'int | None' = None, join_rule: "Literal['qualify_then_join', 'join_then_qualify'] | None" = None, min_overlap: 'float | None' = None, link_measure: "Literal['overlap_smaller', 'iou', 'source_fraction', 'target_fraction'] | None" = None, dominance_measure: "Literal['overlap_smaller', 'iou', 'source_fraction', 'target_fraction', 'shared'] | None" = None, tie_rule: "Literal['lowest_id', 'largest_area'] | None" = None, branch_rule: "Literal['inherit', 'terminate_and_create'] | None" = None, max_cells: 'int | None' = None, max_shift_km: 'float | None' = None) -> None
```

One validated recipe operation. Factories persist(), morph("open"/"close", footprint), segment(), fill_holes(), track(). fill_holes must directly follow segment; track must directly follow segment or its fill_holes and be last. On a track step, join_rule is the order of duration and gap: None is join_then_qualify; qualify_then_join joins only runs that last min_duration_days by themselves and, with a gap, is rejected in monitoring. rule(name) exposes an effective link/dominance/tie/branch/join default when stored value is None. max_shift_km (track, surfaces, needs max_gap_days=0; off by default) also links, one to one, a patch that ends to a patch that starts the next day at most that many kilometres away; see [Links by distance](OBJECTS.md#links-by-distance). Temporal persistence, morphology and tracker gap limits have separate meanings.

```python
tracking = xhw.RecipeStep.track(min_overlap=0.1, max_gap_days=0,
    min_duration_days=5, link_measure="overlap_smaller")
closing = xhw.RecipeStep.morph("close", xhw.Footprint.connected(1))
```

Public fields: `op`, `footprint`, `min_area`, `min_duration_days`, `max_gap_days`, `join_rule`, `min_overlap`, `link_measure`, `dominance_measure`, `tie_rule`, `branch_rule`, `max_cells`, `max_shift_km`.

Inspection properties: `short_id`, `spec_id`.

Public methods (inherited serialization methods included):

```python
from_dict(data: 'dict[str, Any]')
from_json(text: 'str')
morph(op: 'str', footprint: 'Footprint') -> 'RecipeStep'
fill_holes(*, max_cells: 'int') -> 'RecipeStep'
persist(*, min_duration_days: 'int | None' = None, max_gap_days: 'int | None' = None, join_rule: 'str | None' = None) -> 'RecipeStep'
rule(self, name: 'str') -> 'str'
segment(*, footprint: 'Footprint | None' = None, min_area: 'MinArea | None' = None) -> 'RecipeStep'
to_dict(self) -> 'dict[str, Any]'
to_json(self) -> 'str'
track(*, min_overlap: 'float' = 0.0, max_gap_days: 'int' = 0, min_duration_days: 'int' = 1, link_measure: 'str | None' = None, dominance_measure: 'str | None' = None, tie_rule: 'str | None' = None, branch_rule: 'str | None' = None, join_rule: 'str | None' = None, max_shift_km: 'float' = 0.0) -> 'RecipeStep'
```

### SpatialRecipe

```python
xhw.SpatialRecipe(*, input_layer: "Literal['exceedance', 'event_membership']", steps: 'tuple[RecipeStep, ...]') -> None
```

Chosen original layer plus ordered steps. default() is exceedance → segment, without a duration rule or tracking. has_segment/has_track are inspection properties. Identity includes ordering because operations do not commute.

```python
recipe = xhw.SpatialRecipe(input_layer="event_membership", steps=(
    xhw.RecipeStep.segment(min_area=xhw.MinArea.none()),
    xhw.RecipeStep.track(min_overlap=0.1, max_gap_days=0, min_duration_days=5)))
```

Public fields: `input_layer`, `steps`.

Inspection properties: `has_segment`, `has_track`, `short_id`, `spec_id`.

Public methods (inherited serialization methods included):

```python
default() -> 'SpatialRecipe'
from_dict(data: 'dict[str, Any]')
from_json(text: 'str')
to_dict(self) -> 'dict[str, Any]'
to_json(self) -> 'str'
```

### LinkPolicy

```python
xhw.LinkPolicy(*, measure: "Literal['overlap_smaller', 'iou', 'source_fraction', 'target_fraction']" = 'overlap_smaller', threshold: 'float' = 0.0, max_gap_days: 'int' = 0, dominance_measure: "Literal['overlap_smaller', 'iou', 'source_fraction', 'target_fraction', 'shared']" = 'overlap_smaller', tie_rule: "Literal['lowest_id', 'largest_area']" = 'lowest_id', join_rule: "Literal['join_then_qualify', 'qualify_then_join']" = 'join_then_qualify', min_duration_days: 'int' = 1, max_shift_km: 'float' = 0.0) -> None
```

Genealogy overlap denominator, threshold, permitted empty object days, dominance and tie rules, and the order of duration and gap (join_rule; min_duration_days only with qualify_then_join, which with a gap is rejected in monitoring). Inclusive >= requires positive shared measure even at zero threshold. max_shift_km > 0 (surfaces, max_gap_days=0) adds one-to-one links by distance between loose ends. from_track() makes an explicit policy from the recipe step; changing policy can change graph components.

```python
policy = xhw.LinkPolicy.from_track(recipe.steps[-1])
assert policy.measure == "overlap_smaller"
```

Public fields: `measure`, `threshold`, `max_gap_days`, `dominance_measure`, `tie_rule`, `join_rule`, `min_duration_days`, `max_shift_km`.

Inspection properties: `short_id`, `spec_id`.

Public methods (inherited serialization methods included):

```python
from_dict(data: 'dict[str, Any]')
from_json(text: 'str')
from_track(step) -> 'LinkPolicy'
to_dict(self) -> 'dict[str, Any]'
to_json(self) -> 'str'
```

## Scientific products

### BaselineResult

```python
xhw.BaselineResult(_dataset: 'xr.Dataset', grid: 'GridSpec', baseline: 'BaselineSpec', definition: 'DefinitionSpec', provenance: 'Provenance', schema_version: 'str' = '0.2') -> None
```

Fit output. Use fit_baseline or from_dataset, not the dataclass storage constructor. dataset is a shallow immutable-data view; to_dataset serializes specs/IDs. Contains compatible grid/baseline/definition/provenance. Fixed versus dynamic layouts differ. check_invariants computes data; check_against validates association with supplied contracts/data according to its signature.

```python
restored = xhw.BaselineResult.from_dataset(fitted.to_dataset())
restored.check_invariants()
```

Public fields: `grid`, `baseline`, `definition`, `provenance`, `schema_version`.

Inspection properties: `baseline_id`, `dataset`, `definition_id`, `doy_mode`.

Public methods (inherited serialization methods included):

```python
check_invariants(self) -> 'None'
expand(self, times) -> 'xr.Dataset'
from_dataset(ds: 'xr.Dataset', *, grid: 'GridSpec | None' = None, baseline: 'BaselineSpec | None' = None, definition: 'DefinitionSpec | None' = None, provenance: 'Provenance | None' = None, copy: 'bool' = False) -> 'BaselineResult'
to_dataset(self) -> 'xr.Dataset'
```

### XMask

```python
xhw.XMask(_dataset: 'xr.Dataset', grid: 'GridSpec', definition: 'DefinitionSpec', baseline: 'BaselineSpec', provenance: 'Provenance', schema_version: 'str' = '0.2') -> None
```

Detection evidence: separate exceedance, event_membership, joined_gap, valid and invalid_reason, plus optional filled. intensity() returns signed temperature minus reference, with difference-unit metadata. dataset uses read-only arrays; from_dataset validates structure/serialized identity; check_invariants materializes numerical checks.

```python
mask.check_invariants()
intensity = mask.intensity()
restored_mask = xhw.XMask.from_dataset(mask.to_dataset())
```

Public fields: `grid`, `definition`, `baseline`, `provenance`, `schema_version`.

Inspection properties: `baseline_id`, `dataset`, `definition_id`.

Public methods (inherited serialization methods included):

```python
check_invariants(self) -> 'None'
from_dataset(ds: 'xr.Dataset', *, grid: 'GridSpec | None' = None, definition: 'DefinitionSpec | None' = None, baseline: 'BaselineSpec | None' = None, provenance: 'Provenance | None' = None, copy: 'bool' = False, input_end: 'str | np.datetime64 | None' = None) -> 'XMask'
intensity(self) -> 'xr.DataArray'
to_dataset(self) -> 'xr.Dataset'
```

### EventCatalog

```python
xhw.EventCatalog(_dataset: 'xr.Dataset', definition: 'DefinitionSpec', baseline: 'BaselineSpec', provenance: 'Provenance', granularity: 'str', analysis_mode: 'str', location_dims: 'tuple[str, ...]', source_mask_run_id: 'str', window_start: 'str', window_end: 'str', schema_version: 'str' = '0.2') -> None
```

Temporal per-cell or graph-derived object_tracked rows with specs, source mask identity, window and censoring. Inspect granularity and location_dims. from_dataset handles structure and invariants; check_against(mask) checks correspondence. For object_tracked graph catalogs use graph.check_catalog; the graph export holds only the events that last the track minimum (`event_qualified`), see OBJECTS.md. `select_months(months)` (a non-empty tuple of months 1..12, sorted and unique, for example `(1, 2, 12)`) returns a season view, a Dataset and not an EventCatalog, with the qualified events that touch those calendar months, unchanged, and `n_season_days`; detection itself always uses the whole year.

```python
catalog.check_against(mask)
restored_catalog = xhw.EventCatalog.from_dataset(catalog.to_dataset())
```

Public fields: `definition`, `baseline`, `provenance`, `granularity`, `analysis_mode`, `location_dims`, `source_mask_run_id`, `window_start`, `window_end`, `schema_version`.

Inspection properties: `baseline_id`, `dataset`, `definition_id`, `phenomenon`.

`schema_version` (also on `XMask`, `BaselineResult`, `ObjectField` and `LineageGraph`) is the current version for a built product and the file's version for a product read with `from_dataset`, which `to_dataset` writes back. A `LineageGraph` of schema 0.1 holds no open days and no `event_qualified`; from 0.2 it holds all of them. From 0.3, a graph whose policy has `max_shift_km > 0` also holds `shift_km` (per transition) and `event_n_shifted_links` (per event). `XMask.from_dataset(..., input_end=...)` on a 0.1 file gives a 0.2 mask.

Public methods (inherited serialization methods included):

```python
check_against(self, mask: 'XMask') -> 'None'
check_invariants(self) -> 'None'
from_dataset(ds: 'xr.Dataset', *, mask: 'XMask | None' = None, granularity: 'str | None' = None, analysis_mode: 'str | None' = None, provenance: 'Provenance | None' = None, copy: 'bool' = False) -> 'EventCatalog'
select_months(self, months: 'tuple[int, ...]') -> 'xr.Dataset'
to_dataset(self) -> 'xr.Dataset'
```

### ObjectField

```python
xhw.ObjectField(_dataset: 'xr.Dataset', grid: 'GridSpec', recipe: 'SpatialRecipe | None', analysis_mode: 'str', provenance: 'Provenance', definition_id: 'str', baseline_id: 'str', source_mask_run_id: 'str', origin: 'str', final_after_days: 'int', source_layer: 'str', schema_version: 'str' = '0.2') -> None
```

Processed geometry, original-layer deltas, daily patch labels/table and optional tracking. Inspect has_label/has_track, recipe, analysis_mode and origin. check_against(mask) verifies provenance and original evidence. Track duration filtering can leave short patch labels with zero track IDs. to_dataset/from_dataset retain serializable configuration and identities. from_dataset reads the maps of a file opened without chunks; with chunks they stay in the file until they are used, so it must remain as it is.

```python
objects.check_against(mask)
restored_objects = xhw.ObjectField.from_dataset(objects.to_dataset())
```

Public fields: `grid`, `recipe`, `analysis_mode`, `provenance`, `definition_id`, `baseline_id`, `source_mask_run_id`, `origin`, `final_after_days`, `source_layer`, `schema_version`.

Inspection properties: `dataset`, `has_label`, `has_track`.

Public methods (inherited serialization methods included):

```python
check_against(self, mask: 'XMask') -> 'None'
check_invariants(self) -> 'None'
from_dataset(ds: 'xr.Dataset', *, copy: 'bool' = False) -> 'ObjectField'
to_dataset(self) -> 'xr.Dataset'
```

### LineageGraph

```python
xhw.LineageGraph(_dataset: 'xr.Dataset', grid: 'GridSpec', policy: 'LinkPolicy', analysis_mode: 'str', merge_rule: 'str', provenance: 'Provenance', definition_id: 'str', baseline_id: 'str', source_objects_run_id: 'str', source_mask_run_id: 'str', final_after_days: 'int', window_start: 'str', window_end: 'str', schema_version: 'str' = '0.3') -> None
```

Transitions, node types/flags, branch DAG, spacetime groups and physical metrics. members returns row indices; transitions returns Dataset; series/maps accept exactly one event/branch selector. maps requires the original ObjectField; optional field intensity survives in-memory graph inspection but field-dependent maps after serialization require attention to the listed signature. to_event_catalog exports the qualified graph rows (`event_qualified`) and rejects a qualified event shorter than the mask minimum that the window does not cut; do not silently requalify them. check_catalog validates a successful export.

```python
event = int(graph.dataset.event_number.values[0])
indices = graph.members(spacetime_event=event)
series = graph.series(spacetime_event=event)
maps = graph.maps(objects, spacetime_event=event)
graph.check_against(objects)
```

Public fields: `grid`, `policy`, `analysis_mode`, `merge_rule`, `provenance`, `definition_id`, `baseline_id`, `source_objects_run_id`, `source_mask_run_id`, `final_after_days`, `window_start`, `window_end`.

Inspection properties: `dataset`.

Public methods (inherited serialization methods included):

```python
check_against(self, objects: 'ObjectField', *, scratch_dir: 'str | PathLike | None' = None, max_working_bytes: 'int | None' = None) -> 'None'
check_catalog(self, catalog) -> 'None'
check_invariants(self) -> 'None'
from_dataset(ds: 'xr.Dataset', *, copy: 'bool' = False) -> 'LineageGraph'
maps(self, objects: 'ObjectField', *, spacetime_event: 'int | None' = None, branch: 'int | None' = None, field: 'xr.DataArray | None' = None) -> 'xr.Dataset'
members(self, *, spacetime_event: 'int | None' = None, branch: 'int | None' = None) -> 'np.ndarray'
node_type_names(self) -> 'np.ndarray'
series(self, *, spacetime_event: 'int | None' = None, branch: 'int | None' = None) -> 'xr.Dataset'
to_dataset(self) -> 'xr.Dataset'
to_event_catalog(self, mask, *, provenance: 'Provenance | None' = None)
transitions(self) -> 'xr.Dataset'
```

## Version and diagnostics

### __version__

```python
xhw.__version__ = '0.2.0'
```

Installed distribution version, distinct from the schema versions of each serialized entity. This reference was inspected against the publication candidate 0.2.0.

```python
print(xhw.__version__)
```

### XHWError

```python
xhw.XHWError(message)
```

Base class for xHW errors; catch only when a workflow can respond meaningfully.

```python
try:
    grid.check(ds)
except xhw.XHWError as error:
    print(str(error))
```

### ValidationError

```python
xhw.ValidationError(message)
```

Invalid specs, missing names, irregular frequency, incompatible clocks or unsupported combinations.

```python
try:
    grid.check(ds)
except xhw.ValidationError as error:
    print(str(error))
```

### SchemaError

```python
xhw.SchemaError(message)
```

Malformed serialized entity, incompatible schema major or identity mismatch.

```python
try:
    grid.check(ds)
except xhw.SchemaError as error:
    print(str(error))
```

### UnitsError

```python
xhw.UnitsError(message)
```

Missing/incompatible temperature or measure units. xHW does not perform implicit conversions.

```python
try:
    grid.check(ds)
except xhw.UnitsError as error:
    print(str(error))
```

### CalendarNotSupportedError

```python
xhw.CalendarNotSupportedError(message)
```

Calendar or date representation is outside the supported daily contract.

```python
try:
    grid.check(ds)
except xhw.CalendarNotSupportedError as error:
    print(str(error))
```

### NotSupportedError

```python
xhw.NotSupportedError(message)
```

Metadata can describe a topology/geometry/operation that the current implementation rejects.

```python
try:
    grid.check(ds)
except xhw.NotSupportedError as error:
    print(str(error))
```

### InvariantError

```python
xhw.InvariantError(message)
```

A numerical product violates its scientific invariants. Do not suppress it as successful validation.

```python
try:
    grid.check(ds)
except xhw.InvariantError as error:
    print(str(error))
```

### XHWSchemaWarning

```python
xhw.XHWSchemaWarning(message)
```

Newer compatible schema minor or other schema-reading advisory; inspect its context.

```python
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("error", xhw.XHWSchemaWarning)
    grid.check(ds)
```

### XHWDataQualityWarning

```python
xhw.XHWDataQualityWarning(message)
```

Insufficient reference/history, interpolation quality or overaggressive size cuts; investigate rather than hiding it.

```python
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("error", xhw.XHWDataQualityWarning)
    grid.check(ds)
```

## Error handling

Treat missing data, units and frequency failures as input repairs. Do not catch an `InvariantError` and continue as if validation passed. Tutorial error checks cover irregular sampling, invalid units and an absent plotting dependency; checks of absent or modified registered files belong to xhw-benchmark. Acquisition client errors remain separate from the xHW scientific contract.

## Intensity fields and observation support

`build_lineage` and `graph.maps` require matching time, dimension sizes and physical
coordinates. Dimension transposition is allowed; reordering cells requires explicit
preparation. Coordinates are interpreted in the declared `GridSpec` system; coordinate
attributes do not trigger unit conversion.

`LineageGraph` stores `object_intensity_valid_cells` and
`object_intensity_valid_measure` with its optional intensity attributes. Both support
variables are required when intensity is present and survive Dataset/NetCDF round trips.
Missing or inconsistent support raises `SchemaError` or `InvariantError`.

`check_against(objects)` checks geometry and topology; it cannot validate an original
intensity field that is not stored. Invariants check stored support consistency.
See [intensity metrics](METRICS.md#intensity-and-observation-support) for the reductions,
missing-value rules and cold-severity convention.

Missing required serialized Spec fields raise `SchemaError` naming the entity and
nested field path. Optional defaults and direct Python constructor errors retain
their normal meaning.
