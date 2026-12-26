# Scientific contract and limits

## Data and identity

Inputs are xarray datasets with explicit variable names, temperature units, calendar,
daily clock, grid topology, domain mask and physical cell measures. Detection operates
on the supplied native analysis grid. Days must be ordered, unique and regularly
spaced, at a time of day in whole seconds; missing observations and missing timestamps have different meanings. A non-finite value
(NaN, `+inf` or `-inf`) is a missing observation; a valid day always has a finite temperature.
Supported calendars are `standard`, `gregorian` and `proleptic_gregorian`, represented
by `datetime64`, for dates on or after 1582-10-15. Temperature aliases cover Celsius
and Kelvin; users must maintain consistent units across components and thresholds.

The public API is `xhw.__all__`. Specs are immutable metadata contracts. Their
`spec_id` is a full SHA-256 of canonical JSON including entity type and schema major
version. Designated optional fields are omitted from the identity payload when they hold
their default values, including in nested Specs. Package and entity-schema versions are
independent. Serialized products store complete Specs, units, flags and provenance.
Readers recalculate identifiers and reject incompatible schema majors. A schema minor
rises only when a file may hold something the previous release does not know, and a
product read from a file keeps its schema version when written again. A
baseline serves only the locations it was fitted on: `detect` compares the spatial
coordinates shared by baseline and data (absolute tolerance 1e-6 for numbers) and matches
by position a coordinate that either side lacks.

`CouplingSpec` declares an association rule; `build_compound_phases` and
`build_coupling_graph` compute it on the native supports of the two sides, through an
explicit spatial rule, without regridding before detection. Their results describe
concurrence and precedence of detected events: they test no significance and imply no
causation. A missing day stays unknown and censors what it touches. See the
[compound guide](COMPOUND.md).

## Temporal extremes

MHW and MCS use the upper and lower thermal tails of a common detector. The
`hobday2016` configuration uses P90/P10, an 11-day pooling window, 31-day circular
smoothing, Hyndman-Fan type 7, strict comparison, minimum duration 5 days and gaps
up to 2 days. Qualify runs before joining them: two subminimum runs cannot become
an event merely by joining. Baseline samples stay strictly inside the declared
reference period. The `hobday_366_interp` policy interpolates 29 February between
28 February and 1 March without discarding that day from detection.

`interpolate_gaps` is an explicit preprocessing operation: only interior gaps up
to its declared limit are interpolated, and filled days are flagged. A series
exceeding the declared filled fraction is invalid. Baseline estimation and detection
record their preprocessing separately. `missing_policy="break"` breaks a run;
`"as_non_exceedance"` can include a missing day as a joined gap between qualified
runs. Such a day remains invalid and is excluded from intensity averages. Inside a joined
gap the whole gap belongs to the event, but only its days without exceedance are
`joined_gap`. Detection always uses the whole year: a season is a selection of detected
events (`EventCatalog.select_months`), which keeps every event that touches the months
unchanged, never a detection parameter (`season_months` must be `None`).

`XMask` preserves `exceedance`, `event_membership`, `valid`, `joined_gap`,
`invalid_reason` and, when present, `filled`. Invalid-reason bits distinguish outside
domain, missing data, undefined baseline, insufficient samples and low data quality.
A joined gap is event membership without exceedance, never a new thermal observation.
Intensity is temperature minus reference; threshold-relative excess is separate.
Cold anomalies remain signed. Heat categories use `hobday2018`; cold categories
use the explicitly named `schlegel2021` convention.

AHW profiles `perkins2013_tx90` and `perkins2013_tn90` use a 15-day window, type 8,
no threshold smoothing, strict P90 exceedance, minimum duration 3 days and gap 0.
TX90/TN90 runs differ from annual percentage indices. Joint `and_daily` detection
combines daily exceedances before applying joint persistence. Each DailyComponent
has its own variable, statistic, percentile and lag (0 or 1 day). Invalid components
make the combined day invalid; a shifted final day is censored by missing context.

`aggregate_daily` declares statistic, instantaneous or period-ending sampling,
input clock and target day. UTC or a fixed `offset:±HH:MM` is supported. The default
requires complete sampling per day, outputs NaN for incomplete days and records
`<name>_n_samples`. A period ending at midnight belongs to the previous interval.
Downstream checks reject conflicting aggregation metadata; absent metadata is a
declared, unverified convention. ERA5 air temperature over ocean remains an
atmospheric variable. Its analysis `t2m` and forecast-derived `mx2t`/`mn2t` need
not bound each other; sampled hourly extrema are not continuous true extrema.

## Reference-period correction and dynamic baselines

`in_base_correction="none"` is the default. Years contributing to
their own threshold can produce an artificial in-base/out-of-base step.
`"leave_one_year_out"` removes the target year's dates from each sample window;
`"mean_threshold"` substitutes other years and averages their thresholds.
These produce binary masks with year-specific thresholds. `in_base_rates` implements
the original Zhang bootstrap by averaging annual rates across replicas, and returns
fractions and valid-day counts. It does not produce a daily mask. LOO has one fewer
reference year and can violate `min_samples`; per-year thresholds multiply storage
by the number of reference years. The reference climatology itself is not corrected.
Events crossing the reference boundary can change membership just beyond it.

Dynamic methods are `detrended`, `shifting`, `stl`, `state_space`, `gam` and `ssa`:
`X = trend + seasonal + residual`, `reference = trend + seasonal`, and
`threshold = reference + residual_percentile(day_of_year)`. Percentiles exclude
filled days. Correction applies to residual thresholds; trend and seasonality still
use the configured fitting data. Seasonal phase follows the calendar date, including
leap years. A dynamic baseline answers a different scientific question from a fixed
historical reference.

Retrospective decomposition may use later information. Causal mode records
`available_until`, `lag_days`, history and extrapolation limits. `cutoff` fits once;
`expanding` uses earlier data, with method-specific refitting. The reference period
must end no later than availability, and only the days after `available_until` have a
threshold free of later data: the residual percentile pools the whole reference period. STL and SSA need complete decomposition series;
other methods tolerate observed gaps subject to sampling rules. `shifting` requires
sufficient prior complete years when causal; years before the reference period can provide them.
Use GAM causal extrapolation with care: observed end effects are documented in
[validation](VALIDATION.md). The state-space implementation uses fixed relative
variances and an explicit trend timescale; it does not estimate an arbitrary new model.

## Objects, tracking and genealogy

`build_objects` executes an ordered SpatialRecipe over `exceedance` or
`event_membership`, restricted to valid cells. It preserves the original XMask and
records `processed_mask`, `added` and `removed`. Operations do not commute.
The default is `exceedance → segment`: face-connected daily patches of at least 4 grid
cells, without a duration rule. Duration is required either of each cell
(`event_membership → segment`, the detector's rule) or of the connected object
(`exceedance → segment → track` with `min_duration_days`); the three keep the minimum size
in every daily patch of the result. The 4 cells are a
configurable choice, not a measured property: the cut depends on the resolution, not on
the size of the domain (0.0.1 used 5% of the domain, which removed nearly all patches of
large domains). A warning reports removal above 90%. Use an explicit MinArea appropriate
to the question.

Structured lines `(x)`, surfaces `(y,x)` and volumes `(z,y,x)` are supported, including
curvilinear horizontal coordinates and static sigma geometry. Measures are length,
area and volume with their declared units. Volume connectivity includes 6/18/26
neighbours. `vertical_gap_m` links across layers only if intervening thickness fits
the limit in both columns. Time-dependent geometry and unstructured topology are
rejected by this implementation. Longitude wraps only with `periodic_x`; regional
borders and invalid cells are barriers. Binary morphology uses integer operations
and validity-aware boundaries. Physical horizontal disks do not imply a 3-D radius.

Tracking overlaps the same cells on consecutive days. Link measures are shared
measure, source fraction, target fraction, intersection-over-union and overlap
relative to the smaller object. The default uses the smaller-object denominator
with inclusive `>=`; zero threshold still needs positive shared cells. Gap links
choose a single candidate under declared overlap and tie rules. `join_rule` states whether
duration is measured after joining (`join_then_qualify`, default) or required of each run
before joining (`qualify_then_join`, retrospective only). `max_shift_km` (off by default;
surfaces, no gaps) also links a patch without a link to the next day to one without a link to
the previous day when their nearest cell centres are at most that far apart (great circle), one
to one, the nearest first; it records proximity, not displacement. `fill_holes` fills valid cells that
a single patch encloses, up to `max_cells`, without joining patches; land, missing cells and
the grid edge keep a hole open. A monitoring area
percentile requires a separate frozen calibration: an ObjectField built by xHW that ends
before the window and whose areas record dated input bounds.

Retrospective track IDs identify connected components. Monitoring assigns IDs
forward without rewriting earlier IDs and records parents and merges; identities
can fragment at splits and merges. Repeated calls are complete-window analyses,
not persistent incremental state. Edge and window censoring is explicit; unqualified
border candidates are included only in monitoring catalogs. In monitoring, xHW checks the
inputs it computed: at the window start, a causal or fixed baseline available before it (the
declared limit plus one day) and an object calibration built by xHW with dated bounds; at
the window end, a mask that records the end of the data it was detected with (`input_end`)
and whose end was not cut after detection, and days filled by `interpolate_gaps` with no
later data. `build_lineage` relies on the monitoring mode recorded in the objects. Days
filled elsewhere, ingested labels and external intensity fields cannot be dated by xHW and
remain the user's responsibility. A mask selected to a window after detection keeps the record of the data
`detect` read, and a run cut at the window edge is an event censored at that edge.

`build_lineage` uses daily patches as nodes, stores positive-overlap edges and the
chosen gap bridges and links by distance (`shared = 0`, with `shift_km`), and records which
edges satisfy LinkPolicy. Splits terminate a
parent branch and create child branches; merges terminate parents and create one
branch. Dominance annotates inheritance without deleting secondary parents.
Spacetime events are weakly connected components in retrospective mode. Monitoring
unions create a new event by default (`new_event`) or retain one (`survivor`), with
`merged_into` and provisional metrics. An event is censored on one side when it touches
that edge of the window or when days without data next to that end could hide its
continuation: from the day after the end (or before the start), a day is open if a cell of
the event's footprint on the end day is not `valid` (in monitoring, with the objects of the
events it absorbed through `merged_into`), and the walk continues until more than
`max_gap_days` consecutive days are not open or the data end; cells within `max_shift_km` but
outside that footprint are not examined; `event_open_days_left/right`
hold the distance to the farthest open day reached (0: none reached; the censoring flags
also report the window edges). The free ends of the branches
(no parent or no child branch) follow the same rule, and an end fixed by a split or a merge
stays known. `event_qualified` marks the events that last the minimum duration of the
track step (1 day without one): the tracked catalog exports only those, and the graph
keeps every event. When tracking and graph are both retrospective and use the track step's
link policy, they are the tracks that keep an ID. `partition_merges` optionally returns a new
ObjectField assigning merged cells to nearby parents; it preserves the input and the cells of
the daily patches, but tracks are computed again: a part shorter than the minimum duration of
the track step loses its track and leaves `processed_mask`.

Metrics distinguish calendar duration, occupied days, bridged days, instantaneous
size, footprint union, area/volume-time, path length and net displacement. Volumetric
paths separate horizontal and vertical distance. Intensity is optional and can be
weighted by physical cell measure. Graph series and maps are computed on demand.
Genealogy describes geometric connection; it establishes no physical attribution.

An optional intensity field must preserve the object's time and physical cell
coordinates; dimension transposition is allowed, implicit cell reordering is not.
Only finite observations enter intensity denominators. A day with missing field
can still be occupied; it contributes to frequency but not an intensity average.
All-missing intensity is NaN, including cumulative intensity. LineageGraph stores valid
count and measure per node so these reductions survive serialization.
See [intensity and observation support](METRICS.md#intensity-and-observation-support).
Maximum is algebraic maximum of the supplied field; positive cold severity must
be supplied and labelled explicitly.

## Computation and memory

Container construction is structural and lazy where possible; explicit invariant
checks evaluate values. Baseline fitting requires a whole time series per spatial
chunk and does not silently rechunk it. Detection uses bounded temporal halos; a time
axis shorter than the halo is processed as one block, with the same result as without
Dask.
Catalog construction is eager. Objects and genealogy evaluate the mask once and go over
the days in blocks; what grows with the record is the maps of the result, 12 bytes per cell
and day with tracks, kept in memory or, with `scratch_dir`, in temporary files. Neither the
blocks nor the place of the maps changes a result
([memory or temporary files](OBJECTS.md#large-domains-memory-or-temporary-files)). Compound
phases, the coupling graph, `compare_objects` and `graph.maps` read whole maps: budget them
before processing large domains.
SSA limits spectral batches but still has method-specific temporary arrays. Dynamic
baselines store several dense time-space fields, unlike the smaller fixed DOY fields.
An expanding decomposition can require a fit per cutoff. Dask input alone does not
guarantee bounded memory or distributed object tracking.
