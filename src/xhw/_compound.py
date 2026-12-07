# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""CompoundPhase and `build_compound_phases`: concurrent AHW-MHW/MCS phases from two masks.

With the ``same_support`` spatial rule of a ``mask_first`` CouplingSpec, each phenomenon enters
as ``(XMask, EventCatalog)`` and both must describe the same physical cells (same times, same
coordinates, no regridding, no realignment). With ``coastal_pairs``, the support units are pairs
of land and sea cells read from a `PairsTable`. The states, phases, censoring, lag and classes
are computed for each pair. Each event is repeated in every pair that uses its cell
(``parent_shared_by``). Totals per side and the fraction of a source event use the union of
(cell, day) across pairs. Days are paired by calendar date (``time_matching``), and a declared
``day_shift`` of -1/0/+1 compares the air day d with the sea day d+k (never silent: it is stored
and the evaluable window loses |k| days). ``coupling_grid`` compares two regular
latitude-longitude grids by exact overlap of areas: the units are the cells of the marine (target)
grid, the atmospheric side of a cell is the fraction of its eligible area under active atmospheric
cells (binarized against a declared threshold and tolerance, with the exact overlap area kept
besides), and a source event is related to a phase in every cell it reaches (relation, instance
per cell, summary per source event).
It only describes concurrence; it does not test significance or imply causation.

Daily state of a phenomenon in a cell: ``present`` when the layer of
``coupling.membership_basis`` is active that day and the day belongs to a *qualified* catalog
event (a day without data already included in an event counts as present); ``unknown``
when not present and the day is invalid; ``absent`` when not present and valid; ``outside_domain``
for cells outside the domain of that phenomenon. Joint state (conservative logic): both present
-> ``both``; else any ``unknown`` -> ``unknown`` (even if the other is absent); else only A, only
M or neither. In ``monitoring`` a day of an unqualified candidate event is ``candidate``
(neither present nor absent). A candidate makes the joint state ``pending`` unless either
side is ``unknown``. A cell outside the domain of either phenomenon is outside the
eligible support and counts in no tally.

A phase is a maximal run of ``both`` days in one cell of at least ``min_phase_days``, ends
inclusive, never joined across gaps; it is censored if it touches the first or last day of the
evaluation window or if the day before (after) it is ``unknown``. In ``monitoring`` a run
that touches the last window day is published as ``provisional`` if it meets ``min_phase_days``
and as ``pending`` (with its observed duration) if not; otherwise phases are ``confirmed``.

The relation of a phase with its two parents records the lag
``start_M - start_A`` and whether it falls in ``lag_window_days`` (inclusive): the lag never
deletes a phase, it only marks the relation not eligible, or pending if a parent starts censored.

Result variables (dimensions ``(time, *spatial_dims)`` of the window unless stated):
``state_a``, ``state_m``, ``state_joint`` (int8 codes with ``flag_values``/``flag_meanings``),
``phase_id`` (int32, 0 = no phase); per-cell tallies ``n_days_both``, ``n_days_only_a``,
``n_days_only_m``, ``n_days_neither``, ``n_days_unknown``, ``n_days_pending`` and ``eligible`` over
``spatial_dims`` (the index coordinates of the spatial dimensions of A are kept);
tables along ``phase``, ``relation`` and ``parent``. With ``same_support``, each parent is an
event in one cell, so its area-time fraction equals its temporal fraction.

Materialization: the states and ``phase_id`` are time x cells arrays held in memory, and building
computes the data of both masks. The catalog rows are eager.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import xarray as xr

from ._catalog import EventCatalog, index_var
from ._compound_grid import SCHEMA_VERSION_ATTR as GRID_VERSION_ATTR
from ._compound_grid import OverlapTable, remap_states, unit_sums
from ._compound_pairs import PAIR_DIM, PairsTable, source_summary, union_days
from ._compound_pairs import SCHEMA_VERSION_ATTR as PAIRS_VERSION_ATTR
from ._errors import InvariantError, NotSupportedError, SchemaError, XHWDataQualityWarning, warn
from ._mask import (
    XMask,
    check_entity,
    check_stored_id,
    load_attr_json,
    read_only,
    runs,
    strip_xhw_attrs,
)
from ._schema import (
    CONVENTIONS,
    SCHEMA_VERSIONS,
    check_choice,
    check_serializable_attrs,
    integer_days,
    is_number,
    require,
)
from ._specs import (
    BaselineSpec,
    CouplingSpec,
    DefinitionSpec,
    GridSpec,
    ProcessingStep,
    Provenance,
)

PHASE_DIM, RELATION_DIM, PARENT_DIM, SOURCE_DIM = "phase", "relation", "parent", "source"
#: dimension of the target cells of a ``coupling_grid`` result
CELL_DIM = "cell"
#: tolerance (degrees, or metres along a line) when comparing the physical coordinates of cells
COORD_TOLERANCE = 1e-6

#: daily state of one phenomenon in a cell
OUTSIDE, ABSENT, PRESENT, UNKNOWN, CANDIDATE = 0, 1, 2, 3, 4
STATE_MEANINGS = "outside_domain absent present unknown candidate"
#: joint daily state
J_OUTSIDE, J_NEITHER, J_ONLY_A, J_ONLY_M, J_BOTH, J_UNKNOWN, J_PENDING = 0, 1, 2, 3, 4, 5, 6
JOINT_MEANINGS = "outside_domain neither only_a only_m both unknown pending"
#: class of a parent; ``pending`` is an unqualified monitoring candidate
STAND_ALONE, PARTIAL, COVERED, CONTAINED, UNDETERMINED, PENDING_CLASS = 0, 1, 2, 3, 4, 5
CLASS_MEANINGS = "stand_alone partial covered contained undetermined pending"
#: status of a phase
CONFIRMED, PROVISIONAL, PENDING_PHASE = 0, 1, 2
PHASE_STATUS_MEANINGS = "confirmed provisional pending"
#: relative tolerance when comparing the cell measures of the two masks
MEASURE_RTOL = 1e-6
#: eligibility of a phase-parent relation
NOT_ELIGIBLE, ELIGIBLE, PENDING = 0, 1, 2
STATUS_MEANINGS = "not_eligible eligible pending_uncertain_lag"
#: position of a phase relative to the anomaly peak of a parent
BEFORE_PEAK, SPANS_PEAK, AFTER_PEAK, NO_PEAK = 0, 1, 2, 3
POSITION_MEANINGS = "before_anomaly_peak spans_anomaly_peak after_anomaly_peak unavailable"
SIDE_MEANINGS = "atmospheric marine"
#: event peak position when the catalog and the mask give none (a shifted peak may be -1)
NO_PEAK_POS = np.iinfo(np.int64).min
#: int64 day counts (``units: days``) of the schema, which older xarray decodes as timedeltas
_DAY_COUNTS = ("phase_duration_days", "relation_lag_start_days", "relation_lag_start_aligned_days",
               "relation_concurrent_days", "parent_active_days", "parent_concurrent_days",
               "source_active_days", "source_concurrent_days")
#: attributes specific to a ``coastal_pairs`` result
_PAIR_ATTRS = ("pairs_checksum", "time_matching", "day_shift_days", "on_day_definition_mismatch")
#: attributes specific to a ``coupling_grid`` result
_GRID_ATTRS = ("grid_checksum", "grid_binarization_threshold", "grid_tolerance",
               "grid_remapped_side", "grid_target_side", "time_matching", "day_shift_days",
               "on_day_definition_mismatch")
#: extra columns of a ``coupling_grid`` result (areas in km2, area-time in km2 day)
_GRID_RELATION = ("relation_piece_area_km2", "relation_concurrent_days",
                  "relation_area_time_km2_day")
_GRID_PARENT = ("parent_piece_area_km2", "parent_area_time_numerator_km2_day",
                "parent_area_time_denominator_km2_day", "parent_fraction_temporal",
                "parent_fraction_area_time")
_GRID_TOTALS = ("total_cell_days_both", "total_area_days_both_binarized_km2_day",
                "total_area_days_both_exact_km2_day", "total_area_time_evaluable_km2_day",
                "total_area_time_not_evaluable_km2_day")
#: dtypes of the table columns that are not int64 (nor an area, a volume or a fraction: float64)
_COLUMN_DTYPES = {
    **dict.fromkeys(("phase_number", "relation_phase"), "int32"),
    **dict.fromkeys(("phase_status", "relation_status", "relation_peak_position_a",
                     "relation_peak_position_m", "parent_side", "parent_class", "source_side"),
                    "int8"),
    **dict.fromkeys(("phase_left_censored", "phase_right_censored", "relation_lag_in_window",
                     "relation_lag_uncertain", "parent_censored", "parent_qualified",
                     "source_censored"), "bool"),
    **dict.fromkeys(("phase_start", "phase_end", "relation_start_a", "relation_start_m",
                     "parent_start", "parent_end", "source_start", "source_end"), "datetime64")}
#: tolerance of the float32 fraction against the thresholds, and of the saved areas
_F32_TOL = 1e-6
ONE_DAY = np.timedelta64(1, "D")

_FIELD_ATTRS = (
    "Conventions", "xhw_schema", "xhw_schema_version", "xhw_coupling", "xhw_grid_a", "xhw_grid_m",
    "xhw_definition_a", "xhw_definition_m", "xhw_baseline_a", "xhw_baseline_m", "xhw_provenance",
    "coupling_id", "definition_id_a", "definition_id_m", "baseline_id_a", "baseline_id_m",
    "source_mask_run_id_a", "source_mask_run_id_m", "source_catalog_run_id_a",
    "source_catalog_run_id_m", "analysis_mode", "window_start", "window_end", "membership_basis",
    "min_phase_days", "parent_fraction_basis", "geometry_evidence")
_COUNT_VARS = {"n_days_both": J_BOTH, "n_days_only_a": J_ONLY_A, "n_days_only_m": J_ONLY_M,
               "n_days_neither": J_NEITHER, "n_days_unknown": J_UNKNOWN,
               "n_days_pending": J_PENDING}
_FRACTION_BASIS = ("temporal; same_support parents are single-cell events, so the area-time "
                   "fraction equals the temporal fraction")
_FRACTION_BASIS_GRID = (
    "temporal and area-time; a source parent in a target cell contributes the piece of its cell "
    "(area-time numerator: piece area x concurrent days; denominator: source cell area x active "
    "days); a target-cell parent uses the eligible area over the cell area")


# --- inputs ----------------------------------------------------------------------------------


def _with_table_version(ds: xr.Dataset, coupling: CouplingSpec) -> xr.Dataset:
    """Read an unversioned embedded pairs or overlap table as schema 0.1. Check its checksum
    and record the version in a shallow copy of the dataset."""
    rule, params = coupling.spatial_rule, dict(coupling.spatial_params)
    if rule == "coastal_pairs":
        table, attr = PairsTable, PAIRS_VERSION_ATTR
    elif rule == "coupling_grid" or (rule == "column_projection" and "grid" in params):
        table, attr = OverlapTable, GRID_VERSION_ATTR
    else:
        return ds
    if attr in ds.attrs:
        return ds
    version = table.from_dataset(ds).dataset.attrs[attr]
    ds = ds.copy(deep=False)
    ds.attrs = {**ds.attrs, attr: version}
    return ds


def _check_pair(name: str, pair, volume: bool = False) -> tuple[XMask, EventCatalog]:
    require(isinstance(pair, tuple) and len(pair) == 2 and isinstance(pair[0], XMask)
            and isinstance(pair[1], EventCatalog),
            f"{name} must be a (XMask, EventCatalog) tuple")
    mask, catalog = pair
    require(catalog.source_mask_run_id == mask.provenance.run_id,
            f"the {name} catalog does not come from the {name} mask (source mask run id differs)")
    require(catalog.definition_id == mask.definition_id and catalog.baseline_id == mask.baseline_id,
            f"the {name} catalog and mask have different definition or baseline")
    require(catalog.granularity == "point_temporal",
            f"the {name} catalog must be point_temporal (one event per cell); "
             "compound phases require local event catalogs", NotSupportedError)
    require(catalog.location_dims == mask.grid.spatial_dims,
            f"the {name} catalog location dims differ from its mask")
    g = mask.grid
    require(g.time_axes == "single", "forecast masks are not supported for compound phases",
            NotSupportedError)
    require(volume or g.support != "volume",
            "volume support needs the column_projection rule", NotSupportedError)
    times = mask.dataset[g.time_dim].values
    require(np.datetime64(catalog.window_start, "ns") == times[0]
            and np.datetime64(catalog.window_end, "ns") == times[-1],
            f"the {name} catalog window differs from its mask time range")
    return mask, catalog


def _same_values(a: xr.DataArray, b: xr.DataArray, *, wrap: bool, rtol: float = 0.0,
                 atol: float = COORD_TOLERANCE) -> bool:
    if set(a.dims) != set(b.dims):
        return False
    b = b.transpose(*a.dims)
    if a.shape != b.shape:
        return False
    va, vb = np.asarray(a.values, dtype=float), np.asarray(b.values, dtype=float)
    diff = va - vb
    if wrap:
        diff = (diff + 180.0) % 360.0 - 180.0
    both_nan = np.isnan(va) & np.isnan(vb)
    return bool(np.all(both_nan | (np.abs(diff) <= atol + rtol * np.abs(vb))))


def _bounds_values(ds: xr.Dataset, name: str, order: tuple[str, ...]) -> np.ndarray | None:
    """Values of the CF ``bounds`` variable of coordinate `name` (spatial dims first)."""
    bounds = ds[name].attrs.get("bounds")
    if bounds is None or bounds not in ds.variables:
        return None
    da = ds[bounds]
    spatial = [d for d in order if d in da.dims]
    extra = [d for d in da.dims if d not in order]
    return np.asarray(da.transpose(*spatial, *extra).values, dtype=float)


def _check_geometry(a: XMask, b: XMask) -> str:
    """Compare the cell measures and, if both masks give them, the bounds; return the
    evidence used: ``centres_only`` or ``centres+cell_measure[+bounds]``."""
    ga, gb, da, db = a.grid, b.grid, a.dataset, b.dataset
    used = ["centres"]
    one_sided = []          # geometry declared by only one input: not comparable
    ma, mb = ga.cell_measure, gb.cell_measure
    physical = ("length", "area", "volume")
    if (ma.kind in physical) != (mb.kind in physical):
        one_sided.append("cell measure")
    if ma.kind in physical and mb.kind in physical:
        require(ma.kind == mb.kind and ma.units == mb.units,
                f"cell measures are incompatible ({ma.kind} in {ma.units} vs {mb.kind} in "
                f"{mb.units}): the cells are not the same support")
        require(_same_values(da[ma.var], db[mb.var], wrap=False, rtol=MEASURE_RTOL, atol=0.0),
                f"cell measures differ (relative tolerance {MEASURE_RTOL}): same centres do not "
                "prove the same cells")
        used.append("cell_measure")
    compared = False
    for role in ("lat", "lon", "along"):
        na, nb = getattr(ga.coords, role), getattr(gb.coords, role)
        if na is None:
            continue
        ba = _bounds_values(da, na, ga.spatial_dims)
        bb = _bounds_values(db, nb, ga.spatial_dims)
        if (ba is None) != (bb is None):
            one_sided.append(f"{role} bounds")
        if ba is None or bb is None:
            continue
        compared = True
        same = ba.shape == bb.shape
        if same:
            diff = ba - bb
            if role == "lon":
                diff = (diff + 180.0) % 360.0 - 180.0
            close = np.abs(diff) <= COORD_TOLERANCE
            same = bool(np.all((np.isnan(ba) & np.isnan(bb)) | close))
        require(same, f"the cell bounds of {role!r} differ: not the same support")
    if compared:
        used.append("bounds")
    if one_sided:
        # Record and warn when geometry declared by only one input could not be compared.
        warn(
            "same_support: " + ", ".join(one_sided) + " declared by only one input, so the cells"
            " could not be compared on it; equal centres do not prove equal footprints. "
            "The evidence actually used is recorded in geometry_evidence.",
            XHWDataQualityWarning, stacklevel=4)
    return "centres_only" if len(used) == 1 else "+".join(used)


def _column_dtype(name: str) -> str:
    """Dtype of a table column of the schema (the index of a dimension may have any name)."""
    if name in _COLUMN_DTYPES or "_index_" in name:
        return _COLUMN_DTYPES.get(name, "int64")
    measure = any(part in name for part in ("_area_", "_volume_", "_fraction_"))
    return "float64" if measure else "int64"


def _check_same_support(a: XMask, b: XMask) -> str:
    ga, gb = a.grid, b.grid
    require(ga.support == gb.support, f"supports differ: {ga.support!r} vs {gb.support!r}")
    da, db = a.dataset, b.dataset
    require(np.array_equal(da[ga.time_dim].values, db[gb.time_dim].values),
            "the two masks must have identical daily times (no realignment)")
    require(set(ga.spatial_dims) == set(gb.spatial_dims)
            and all(da.sizes[d] == db.sizes[d] for d in ga.spatial_dims),
            "the two masks must have the same spatial dimensions and sizes (no regridding)")
    require(gb.domain == "ocean" and ga.domain == "air_over_ocean",
            f"same_support needs the atmospheric phenomenon over the ocean "
            f"(air_over_ocean) and the marine one in the ocean; got {ga.domain!r} and "
            f"{gb.domain!r}: for land-sea pairs use the coastal_pairs rule")
    compared = 0
    for role in ("lat", "lon", "along"):
        na, nb = getattr(ga.coords, role), getattr(gb.coords, role)
        require((na is None) == (nb is None),
                f"coordinate role {role!r} is declared in only one of the masks")
        if na is None:
            continue
        compared += 1
        require(_same_values(da[na], db[nb], wrap=role == "lon"),
                f"physical {role!r} coordinates differ (tolerance {COORD_TOLERANCE}): the cells "
                "are not the same support; nothing is regridded or realigned")
    require(compared > 0, "no physical coordinates declared: cannot verify the same support")
    return _check_geometry(a, b)


def _check_column_support(a: XMask, m: XMask) -> str:
    """Check that the surface atmospheric mask and the volume marine mask share horizontal
    cells. Compare their times, dimensions, sizes, coordinates and any shared areas or bounds."""
    ga, gm = a.grid, m.grid
    require(ga.support == "surface" and gm.support == "volume",
            "column_projection needs a surface atmospheric mask and a volume marine mask; got "
            f"{ga.support!r} and {gm.support!r}")
    require(ga.domain == "air_over_ocean" and gm.domain == "ocean",
            "column_projection needs the atmospheric phenomenon over the ocean (air_over_ocean) "
            f"and the marine one in the ocean (ocean); got {ga.domain!r} and {gm.domain!r}")
    da, dm = a.dataset, m.dataset
    require(np.array_equal(da[ga.time_dim].values, dm[gm.time_dim].values),
            "the two masks must have identical daily times (no realignment)")
    horizontal = gm.spatial_dims[1:]
    require(set(ga.spatial_dims) == set(horizontal)
            and all(da.sizes[d] == dm.sizes[d] for d in horizontal),
            "the horizontal dimensions and sizes of the volume must be those of the surface "
            "(no regridding; for a different horizontal grid declare the grid keys of "
            "column_projection and pass the OverlapTable as `overlap`)")
    for role in ("lat", "lon"):
        na, nm = getattr(ga.coords, role), getattr(gm.coords, role)
        require(_same_values(da[na], dm[nm], wrap=role == "lon"),
                f"physical {role!r} coordinates differ (tolerance {COORD_TOLERANCE}): the "
                "columns are not the surface cells; nothing is regridded or realigned")
    return "column_projection: " + _check_geometry(a, m)


def _warn_differences(a: DefinitionSpec, b: DefinitionSpec, on_mismatch: str = "warn") -> None:
    if a.day_definition != b.day_definition:
        require(on_mismatch != "error",
                f"day_definition differs ({a.day_definition!r} vs {b.day_definition!r}) and "
                "on_day_definition_mismatch='error'")
        warn(
            f"day_definition differs ({a.day_definition!r} vs {b.day_definition!r}): days are "
            "paired by their daily label, so phases and lags may shift by +-1 day",
            XHWDataQualityWarning, stacklevel=3)
    if a.max_gap_days != b.max_gap_days:
        warn(
            f"the gap rule differs (max_gap_days {a.max_gap_days} vs {b.max_gap_days}): the "
            "parents were detected with different rules for joining runs",
            XHWDataQualityWarning, stacklevel=3)


def _check_pair_times(a: XMask, b: XMask, time_matching: str) -> None:
    """Pair axes covering the same days by calendar date (``date``) or by
    identical stamps (``exact``); nothing is shifted or filled here."""
    ta, tb = a.dataset[a.grid.time_dim].values, b.dataset[b.grid.time_dim].values
    if time_matching == "exact":
        require(np.array_equal(ta, tb),
                "time_matching='exact' needs identical time stamps on both masks (use "
                "time_matching='date' to pair the days by calendar date)")
        return
    da, db = ta.astype("datetime64[D]"), tb.astype("datetime64[D]")
    require(da.size == db.size and np.array_equal(da, db),
            "the two masks must cover the same dates, with no gaps and no extra days "
            "(nothing is realigned or filled)")


def _check_grid_domains(a: XMask, b: XMask) -> None:
    require(a.grid.domain == "air_over_ocean" and b.grid.domain == "ocean",
            "coupling_grid needs the atmospheric phenomenon over the ocean (air_over_ocean) and "
            f"the marine one in the ocean (ocean); got {a.grid.domain!r} and {b.grid.domain!r}")


def _check_coastal_domains(a: XMask, b: XMask) -> None:
    require(a.grid.domain == "air_over_land" and b.grid.domain == "ocean",
            "coastal_pairs needs the atmospheric phenomenon over land (air_over_land) and the "
            f"marine one in the ocean (ocean); got {a.grid.domain!r} and {b.grid.domain!r}: for "
            "air over the ocean use the same_support rule")


# --- daily state of one phenomenon -------------------------------------------------------------


@dataclass(frozen=True)
class _Side:
    """Full-axis arrays of one phenomenon over (time, cells) and its events (all of them: the
    unqualified candidates of ``monitoring`` too)."""

    state: np.ndarray       # int8 (T, N)
    flag: np.ndarray        # bool (T, N): present
    valid: np.ndarray       # bool (T, N)
    domain: np.ndarray      # bool (N,)
    row: np.ndarray         # int32 (T, N): index of the event covering the day, -1
    ev_id: np.ndarray       # int64
    ev_cell: np.ndarray     # int64
    ev_start: np.ndarray    # int64 positions on the time axis
    ev_end: np.ndarray
    ev_left: np.ndarray     # bool: left censored
    ev_right: np.ndarray    # bool: right censored
    ev_qual: np.ndarray     # bool: qualified (False: candidate)
    ev_peak: np.ndarray     # int64 position of the anomaly peak, NO_PEAK_POS if unavailable


def _peaks(mask: XMask, cat, cells, start, end, times, order) -> np.ndarray:
    n = start.size
    peak = np.full(n, NO_PEAK_POS, dtype=np.int64)
    ds, d = mask.dataset, mask.definition
    if "peak_date" in cat and cat["peak_date"].dims == ("event",):
        dates = np.asarray(cat["peak_date"].values)
        pos = np.searchsorted(times, dates)
        ok = (pos < times.size) & (times[np.minimum(pos, times.size - 1)] == dates)
        return np.where(ok, pos, NO_PEAK_POS).astype(np.int64)
    if "temperature" not in ds or d.combination == "and_daily" or n == 0:
        return peak
    sign = 1.0 if d.tail == "upper" else -1.0
    temp = np.asarray(ds["temperature"].transpose(*order).values, float).reshape(times.size, -1)
    ref = np.asarray(ds["reference"].transpose(*order).values, float).reshape(times.size, -1)
    for k in range(n):
        anomaly = sign * (temp[start[k]:end[k] + 1, cells[k]] - ref[start[k]:end[k] + 1, cells[k]])
        if not np.all(np.isnan(anomaly)):
            peak[k] = start[k] + int(np.nanargmax(anomaly))
    return peak


def _side(mask: XMask, catalog: EventCatalog, basis: str, ref_dims: tuple[str, ...]) -> _Side:
    g, ds = mask.grid, mask.dataset
    times = ds[g.time_dim].values
    order = (g.time_dim, *ref_dims)
    shape = tuple(ds.sizes[d] for d in ref_dims)
    T, N = times.size, int(np.prod(shape, dtype=np.int64))

    def cols(name):
        return np.asarray(ds[name].transpose(*order).values).reshape(T, N)

    cat = catalog.dataset
    qual = np.asarray(cat["qualified"].values, bool)
    if ref_dims:
        index = tuple(np.asarray(cat[index_var(d)].values) for d in ref_dims)
        cell = np.ravel_multi_index(index, shape).astype(np.int64)
    else:
        cell = np.zeros(qual.size, dtype=np.int64)
    first = np.asarray(cat["start"].values)
    last = np.asarray(cat["end"].values)
    start, end = np.searchsorted(times, first), np.searchsorted(times, last)
    require(bool(np.all(times[np.minimum(start, T - 1)] == first)
                 and np.all(times[np.minimum(end, T - 1)] == last)),
            "catalog event dates are not on the mask time axis")
    ev_id = np.asarray(cat["event_id"].values).astype(np.int64)
    left = np.asarray(cat["left_censored"].values, bool)
    right = np.asarray(cat["right_censored"].values, bool)
    row = np.full((T, N), -1, dtype=np.int32)
    for k in range(start.size):
        row[start[k]:end[k] + 1, cell[k]] = k
    covered = row >= 0
    is_qualified = covered & np.concatenate((qual, [False]))[row]    # row -1 -> the last entry
    layer = cols("event_membership")
    if basis == "exceedance":
        layer = cols("exceedance") & layer
    domain = np.asarray(ds[g.domain_mask].transpose(*ref_dims).values, bool).reshape(N)
    valid = cols("valid")
    flag = layer & is_qualified & domain[None, :]
    candidate = covered & ~is_qualified & domain[None, :]
    state = np.where(~domain[None, :], OUTSIDE, np.where(flag, PRESENT, np.where(
        ~valid, UNKNOWN, np.where(candidate, CANDIDATE, ABSENT)))).astype(np.int8)
    peak = _peaks(mask, cat, cell, start, end, times, order)
    return _Side(state, flag, valid, domain, row, ev_id, cell, start.astype(np.int64),
                 end.astype(np.int64), left, right, qual, peak)


def _expand_side(side: _Side, cells: np.ndarray) -> _Side:
    """The side seen through pairs: unit ``p`` is cell ``cells[p]`` and every event of that
    cell is repeated in each unit that uses it (a cell may serve several pairs)."""
    T = side.state.shape[0]
    order = np.argsort(side.ev_cell, kind="stable")
    sorted_cells = side.ev_cell[order]
    lo = np.searchsorted(sorted_cells, cells, "left")
    hi = np.searchsorted(sorted_cells, cells, "right")
    src = np.concatenate([order[a:b] for a, b in zip(lo, hi)] + [np.zeros(0, np.int64)])
    unit = np.repeat(np.arange(cells.size, dtype=np.int64), hi - lo)
    row = np.full((T, cells.size), -1, dtype=np.int32)
    for j in range(src.size):
        row[side.ev_start[src[j]]:side.ev_end[src[j]] + 1, unit[j]] = j
    return _Side(side.state[:, cells], side.flag[:, cells], side.valid[:, cells],
                 side.domain[cells], row, side.ev_id[src], unit, side.ev_start[src],
                 side.ev_end[src], side.ev_left[src], side.ev_right[src], side.ev_qual[src],
                 side.ev_peak[src])


def _shift_side(side: _Side, k: int) -> _Side:
    """The side on the axis of the other phenomenon under a declared shift: the state of day d
    is that of its day d+k. Days without a partner (|k| at one end) are ``unknown`` and
    not valid; they lie outside the evaluable window."""
    if k == 0:
        return side
    T = side.state.shape[0]

    def move(values, fill):
        out = np.full_like(values, fill)
        if k > 0:
            out[:T - k] = values[k:]
        else:
            out[-k:] = values[:T + k]
        return out

    peak = np.where(side.ev_peak == NO_PEAK_POS, NO_PEAK_POS, side.ev_peak - k)
    return replace(side, state=move(side.state, UNKNOWN), flag=move(side.flag, False),
                   valid=move(side.valid, False), row=move(side.row, -1),
                   ev_start=side.ev_start - k, ev_end=side.ev_end - k, ev_peak=peak)


def _joint(a: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Conservative joint state: unknown prevails; any candidate day is pending: a
    candidate is neither present nor a confirmed absence, so ``neither`` is reserved for two
    known absences, even when the partner's absence already rules out a phase."""
    outside = (a == OUTSIDE) | (m == OUTSIDE)
    unknown = (a == UNKNOWN) | (m == UNKNOWN)
    pending = (a == CANDIDATE) | (m == CANDIDATE)
    return np.select(
        [outside, unknown, (a == PRESENT) & (m == PRESENT), pending, a == PRESENT, m == PRESENT],
        [J_OUTSIDE, J_UNKNOWN, J_BOTH, J_PENDING, J_ONLY_A, J_ONLY_M],
        default=J_NEITHER).astype(np.int8)


def _window_positions(times: np.ndarray, window) -> tuple[int, int]:
    if window is None:
        return 0, times.size - 1
    require(isinstance(window, tuple) and len(window) == 2,
            "window must be a (first_day, last_day) tuple, inclusive")
    w0, w1 = (np.datetime64(w, "ns") for w in window)
    p0, p1 = int(np.searchsorted(times, w0)), int(np.searchsorted(times, w1))
    require(p0 < times.size and p1 < times.size and times[p0] == w0 and times[p1] == w1,
            "the window days must be days of the common time axis")
    require(p0 <= p1, "window start is after window end")
    return p0, p1


# --- the container ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CompoundPhase:
    """Concurrent phases of two phenomena on common or coupled spatial supports.

    Build it with `build_compound_phases`; read a serialized one with ``from_dataset(ds)``.
    The suffixes ``_a`` and ``_m`` mean the atmospheric and the marine phenomenon. The Dataset
    holds the daily states (time x cells, in memory), the phase field and per-cell tallies over
    the evaluation window, and three eager tables: ``phase``, ``relation`` (phase-parent) and
    ``parent`` (class and temporal fraction of every parent, as numerator and denominator).
    With ``coastal_pairs`` the support units are the pairs (dimension ``pair``) and the Dataset
    also holds the pairs table (``pair_*`` along ``pair``), the per-source-event summary
    (``source_*``), the union totals per side (``total_*``) and the day options as attributes.
    """

    _dataset: xr.Dataset
    coupling: CouplingSpec
    grid_a: GridSpec
    grid_m: GridSpec
    definition_a: DefinitionSpec
    definition_m: DefinitionSpec
    baseline_a: BaselineSpec
    baseline_m: BaselineSpec
    provenance: Provenance
    analysis_mode: str
    source_mask_run_id_a: str
    source_mask_run_id_m: str
    source_catalog_run_id_a: str
    source_catalog_run_id_m: str
    window_start: str
    window_end: str
    geometry_evidence: str
    #: schema version of the product: the one of this package for a built result, the one of
    #: the file for a read result (a newer MINOR is kept, not relabelled)
    schema_version: str = SCHEMA_VERSIONS["CompoundPhase"]

    @classmethod
    def _make(cls, ds: xr.Dataset, **fields) -> CompoundPhase:
        ds = strip_xhw_attrs(ds)
        ds.attrs = {k: v for k, v in ds.attrs.items() if k not in _FIELD_ATTRS}
        phase = cls(read_only(ds), **fields)
        phase._validate()
        return phase

    @classmethod
    def from_dataset(cls, ds: xr.Dataset, *, copy: bool = False) -> CompoundPhase:
        """Read a dataset produced by `to_dataset` (schema policy and ids are enforced)."""
        require(isinstance(ds, xr.Dataset), "expected an xarray.Dataset")
        check_entity(ds, "CompoundPhase")
        ds = integer_days(ds, _DAY_COUNTS)
        for name in _FIELD_ATTRS[3:]:
            require(name in ds.attrs, f"serialized attribute {name!r} is missing", SchemaError)
        coupling = CouplingSpec.from_dict(load_attr_json(ds, "xhw_coupling"))
        if coupling.spatial_rule in ("coastal_pairs", "coupling_grid", "column_projection"):
            from ._compound_column import COLUMN_ATTRS, COLUMN_GRID_ATTRS

            names = {"coastal_pairs": _PAIR_ATTRS, "coupling_grid": _GRID_ATTRS,
                     "column_projection": COLUMN_ATTRS}[coupling.spatial_rule]
            if "grid" in dict(coupling.spatial_params):
                names = names + COLUMN_GRID_ATTRS
            for name in names:
                require(name in ds.attrs, f"serialized attribute {name!r} is missing",
                        SchemaError)
        specs = {}
        for side in ("a", "m"):
            specs[f"grid_{side}"] = GridSpec.from_dict(load_attr_json(ds, f"xhw_grid_{side}"))
            definition = DefinitionSpec.from_dict(load_attr_json(ds, f"xhw_definition_{side}"))
            baseline = BaselineSpec.from_dict(load_attr_json(ds, f"xhw_baseline_{side}"))
            check_stored_id(ds, f"definition_id_{side}", definition)
            check_stored_id(ds, f"baseline_id_{side}", baseline)
            specs[f"definition_{side}"], specs[f"baseline_{side}"] = definition, baseline
        check_stored_id(ds, "coupling_id", coupling)
        for name in ("membership_basis", "min_phase_days"):      # copies of CouplingSpec fields
            require(np.array_equal(ds.attrs[name], getattr(coupling, name)),
                    f"serialized attribute {name!r} ({ds.attrs[name]!r}) contradicts the "
                    f"CouplingSpec ({getattr(coupling, name)!r})", SchemaError)
        provenance = Provenance.from_dict(load_attr_json(ds, "xhw_provenance"))
        ds = _with_table_version(ds, coupling)
        return cls._make(
            ds.copy(deep=True) if copy else ds, coupling=coupling, provenance=provenance,
            analysis_mode=ds.attrs["analysis_mode"],
            source_mask_run_id_a=ds.attrs["source_mask_run_id_a"],
            source_mask_run_id_m=ds.attrs["source_mask_run_id_m"],
            source_catalog_run_id_a=ds.attrs["source_catalog_run_id_a"],
            source_catalog_run_id_m=ds.attrs["source_catalog_run_id_m"],
            window_start=ds.attrs["window_start"], window_end=ds.attrs["window_end"],
            geometry_evidence=ds.attrs["geometry_evidence"],
            schema_version=str(ds.attrs["xhw_schema_version"]), **specs)

    @property
    def dataset(self) -> xr.Dataset:
        return self._dataset.copy(deep=False)

    @property
    def _is_pairs(self) -> bool:
        return self.coupling.spatial_rule == "coastal_pairs"

    @property
    def _is_grid(self) -> bool:
        return self.coupling.spatial_rule == "coupling_grid"

    @property
    def _is_column(self) -> bool:
        return self.coupling.spatial_rule == "column_projection"

    @property
    def _is_column_grid(self) -> bool:
        """A column projection over a different horizontal grid."""
        return self._is_column and "grid" in dict(self.coupling.spatial_params)

    @property
    def _unit_dims(self) -> tuple[str, ...]:
        """Dimensions of the support units: the pairs, the target cells of ``coupling_grid`` (or
        the columns of a column projection over a table), or the spatial dims of the grid."""
        if self._is_grid or self._is_column_grid:
            return (CELL_DIM,)
        return (PAIR_DIM,) if self._is_pairs else self.grid_a.spatial_dims

    @property
    def _shift(self) -> int:
        return (int(self._dataset.attrs["day_shift_days"])
                if self._is_pairs or self._is_grid or self._is_column_grid else 0)

    @property
    def overlap(self) -> OverlapTable | None:
        """The overlap table of a ``coupling_grid`` result or of a column projection over a
        different grid (None for the other rules)."""
        return (OverlapTable.from_dataset(self._dataset)
                if self._is_grid or self._is_column_grid else None)

    @property
    def pairs(self) -> PairsTable | None:
        """The pairs table of a ``coastal_pairs`` result (None for ``same_support``)."""
        return PairsTable.from_dataset(self._dataset) if self._is_pairs else None

    @property
    def _fraction_basis(self) -> str:
        if self._is_column:
            from ._compound_column import FRACTION_BASIS

            return FRACTION_BASIS
        return _FRACTION_BASIS_GRID if self._is_grid else _FRACTION_BASIS

    def to_dataset(self) -> xr.Dataset:
        """Dataset with the Specs as canonical JSON attributes (NetCDF-ready)."""
        ds = self._dataset.copy(deep=False)
        ds.attrs.update({
            "Conventions": CONVENTIONS,
            "xhw_schema": "CompoundPhase",
            "xhw_schema_version": self.schema_version,
            "xhw_coupling": self.coupling.to_json(),
            "xhw_grid_a": self.grid_a.to_json(), "xhw_grid_m": self.grid_m.to_json(),
            "xhw_definition_a": self.definition_a.to_json(),
            "xhw_definition_m": self.definition_m.to_json(),
            "xhw_baseline_a": self.baseline_a.to_json(),
            "xhw_baseline_m": self.baseline_m.to_json(),
            "xhw_provenance": self.provenance.to_json(),
            "coupling_id": self.coupling.spec_id,
            "definition_id_a": self.definition_a.spec_id,
            "definition_id_m": self.definition_m.spec_id,
            "baseline_id_a": self.baseline_a.spec_id, "baseline_id_m": self.baseline_m.spec_id,
            "source_mask_run_id_a": self.source_mask_run_id_a,
            "source_mask_run_id_m": self.source_mask_run_id_m,
            "source_catalog_run_id_a": self.source_catalog_run_id_a,
            "source_catalog_run_id_m": self.source_catalog_run_id_m,
            "analysis_mode": self.analysis_mode,
            "window_start": self.window_start, "window_end": self.window_end,
            "membership_basis": self.coupling.membership_basis,
            "min_phase_days": int(self.coupling.min_phase_days),
            "parent_fraction_basis": self._fraction_basis,
            "geometry_evidence": self.geometry_evidence,
        })
        ds[self.grid_a.time_dim].encoding["calendar"] = self.grid_a.calendar
        return ds

    # -- validation ---------------------------------------------------------------------

    def _validate(self) -> None:
        ds, g = self._dataset, self.grid_a
        check_choice("analysis_mode", self.analysis_mode, ("retrospective", "monitoring"))
        require(self.coupling.strategy == "mask_first",
                "CompoundPhase holds mask_first couplings")
        sp = self._unit_dims
        dims = (g.time_dim, *sp)
        for name in ("state_a", "state_m", "state_joint"):
            require(name in ds.data_vars and ds[name].dims == dims and ds[name].dtype == np.int8,
                    f"{name!r} must be int8 with dims {dims}")
        require("phase_id" in ds.data_vars and ds["phase_id"].dims == dims
                and ds["phase_id"].dtype == np.int32,
                f"'phase_id' must be int32 with dims {dims}")
        times = ds[g.time_dim].values
        require(times.size > 0 and times.dtype.kind == "M" and not np.isnat(times).any(),
                f"{g.time_dim!r} must hold dates", SchemaError)
        for name, value, day in (("window_start", self.window_start, times[0]),
                                 ("window_end", self.window_end, times[-1])):
            expected = str(np.datetime_as_string(day, unit="s"))
            require(isinstance(value, str) and value == expected,
                    f"{name} is {value!r}, but the time axis gives {expected!r}", SchemaError)
        for name in _COUNT_VARS:
            require(name in ds.data_vars and ds[name].dims == sp
                    and ds[name].dtype == np.int64,
                    f"{name!r} must be int64 with dims {sp}")
        require("eligible" in ds.data_vars and ds["eligible"].dims == sp
                and ds["eligible"].dtype == bool, "'eligible' must be boolean over the units")
        tables = {
            PHASE_DIM: ("phase_number", "phase_start", "phase_end", "phase_duration_days",
                        "phase_n_missing_days", "phase_left_censored", "phase_right_censored",
                        "phase_status",
                        *(f"phase_{index_var(d)}" for d in sp)),
            RELATION_DIM: ("relation_phase", "relation_event_id_a", "relation_event_id_m",
                           "relation_start_a", "relation_start_m", "relation_lag_start_days",
                           "relation_lag_in_window", "relation_lag_uncertain", "relation_status",
                           "relation_days_from_parent_start_a",
                           "relation_days_from_parent_start_m", "relation_peak_position_a",
                           "relation_peak_position_m"),
            PARENT_DIM: ("parent_side", "parent_event_id", "parent_start", "parent_end",
                         "parent_active_days", "parent_concurrent_days", "parent_n_unknown_days",
                         "parent_n_phases", "parent_censored", "parent_class",
                         "parent_container_event_id", "parent_qualified",
                         "parent_n_pending_days",
                         *(f"parent_{index_var(d)}" for d in sp)),
        }
        if self._is_pairs:
            tables[RELATION_DIM] += ("relation_lag_start_aligned_days",)
            tables[PARENT_DIM] += ("parent_shared_by",)
            tables[SOURCE_DIM] = ("source_side", "source_event_id", "source_start", "source_end",
                                  "source_n_pairs", "source_active_days",
                                  "source_concurrent_days", "source_censored")
            for name in _PAIR_ATTRS:
                require(name in ds.attrs, f"attribute {name!r} is missing", SchemaError)
            require("total_cell_days_both_a" in ds and "total_cell_days_both_m" in ds,
                    "the union totals per side are missing")
            for name in ("time_stamp_a", "time_stamp_m"):
                require(name in ds.data_vars and ds[name].dims == (g.time_dim,),
                        f"{name!r} must be along {g.time_dim!r}")
            self.pairs   # structure of the pairs table
        if self._is_grid:
            tables[RELATION_DIM] += ("relation_lag_start_aligned_days", *_GRID_RELATION)
            tables[PARENT_DIM] += _GRID_PARENT
            tables[SOURCE_DIM] = ("source_side", "source_event_id", "source_start", "source_end",
                                  "source_n_cells", "source_active_days",
                                  "source_concurrent_days", "source_censored")
            for name in _GRID_ATTRS:
                require(name in ds.attrs, f"attribute {name!r} is missing", SchemaError)
            for name in (*_GRID_TOTALS,):
                require(name in ds.data_vars and ds[name].dims == (), f"{name!r} is missing")
            require("fraction_a" in ds.data_vars and ds["fraction_a"].dims == dims
                    and ds["fraction_a"].dtype == np.float32,
                    f"'fraction_a' must be float32 with dims {dims}")
            for name in ("time_stamp_a", "time_stamp_m"):
                require(name in ds.data_vars and ds[name].dims == (g.time_dim,),
                        f"{name!r} must be along {g.time_dim!r}")
            self.overlap   # structure of the overlap table
        if self._is_column:
            from ._compound_column import (
                COLUMN_ATTRS,
                COLUMN_GRID_ATTRS,
                COLUMN_LAYERS,
                COLUMN_WEIGHTED,
                SOURCE_VARS,
                column_names,
            )

            grid = self._is_column_grid
            names = column_names(grid)
            tables[PHASE_DIM] += names["phase"]
            tables[RELATION_DIM] += names["relation"]
            tables[PARENT_DIM] += names["parent"]
            for name in COLUMN_ATTRS + (COLUMN_GRID_ATTRS if grid else ()):
                require(name in ds.attrs, f"attribute {name!r} is missing", SchemaError)
            for name in names["totals"]:
                require(name in ds.data_vars and ds[name].dims == (), f"{name!r} is missing")
            if grid:
                tables[RELATION_DIM] += ("relation_lag_start_aligned_days",)
                tables[SOURCE_DIM] = SOURCE_VARS
                for name in ("fraction_a", "time_stamp_a", "time_stamp_m"):
                    require(name in ds.data_vars, f"{name!r} is missing")
                self.overlap   # structure of the overlap table
            for name in names["units"]:
                require(name in ds.data_vars and ds[name].dims == sp,
                        f"{name!r} must be along {sp}")
            zdim = self.grid_m.spatial_dims[0]
            for name in COLUMN_LAYERS:
                require(name in ds.data_vars and ds[name].dims == (zdim,),
                        f"{name!r} must be along {zdim!r}")
            require(COLUMN_WEIGHTED in ds.data_vars
                    and ds[COLUMN_WEIGHTED].dims == (zdim, *sp)
                    and ds[COLUMN_WEIGHTED].dtype == bool,
                    f"{COLUMN_WEIGHTED!r} must be boolean along {(zdim, *sp)}")
            require("fraction_m" in ds.data_vars and ds["fraction_m"].dims == dims
                    and ds["fraction_m"].dtype == np.float32,
                    f"'fraction_m' must be float32 with dims {dims}")
        for dim, names in tables.items():
            for name in names:
                require(name in ds.data_vars and ds[name].dims == (dim,),
                        f"table variable {name!r} is missing or not along {dim!r}")
                expected, dtype = _column_dtype(name), ds[name].dtype
                require(dtype.kind == "M" if expected == "datetime64" else dtype == expected,
                        f"table variable {name!r} has dtype {dtype}, expected {expected}",
                        SchemaError)
        check_serializable_attrs("dataset", ds.attrs)
        for name, var in ds.variables.items():
            check_serializable_attrs(f"variable {name!r}", var.attrs)

    def check_invariants(self) -> None:
        """Value rules of the states, tallies, phases, relations and parents (one pass)."""
        ds, g = self._dataset, self.grid_a
        sp = self._unit_dims
        order = (g.time_dim, *sp)
        problems: list[str] = []

        def check(ok, message):
            if not bool(np.all(ok)):
                problems.append(message)

        A, M, J, P = (np.asarray(ds[n].transpose(*order).values)
                      for n in ("state_a", "state_m", "state_joint", "phase_id"))
        T = A.shape[0]
        N = int(np.prod(A.shape[1:], dtype=np.int64))
        eligible = np.asarray(ds["eligible"].transpose(*sp).values)
        times = ds[g.time_dim].values
        monitoring = self.analysis_mode == "monitoring"
        outside = (A == OUTSIDE) | (M == OUTSIDE)
        codes = (OUTSIDE, ABSENT, PRESENT, UNKNOWN, CANDIDATE)
        check(np.isin(A, codes) & np.isin(M, codes), "unknown state codes")
        check(monitoring | ((A != CANDIDATE) & (M != CANDIDATE)),
              "candidate states in a retrospective result")
        check(J == _joint(A, M), "state_joint != the combination of the two states")
        check(eligible[None, ...] == ~outside, "eligible != cells inside both domains")
        for name, code in _COUNT_VARS.items():
            check(np.asarray(ds[name].transpose(*sp).values) == (J == code).sum(axis=0),
                  f"{name} != days of that joint state")
        check(sum(np.asarray(ds[n].transpose(*sp).values) for n in _COUNT_VARS)
              == T * eligible.astype(np.int64), "tallies do not add up to the window days")
        check((P == 0) | (J == J_BOTH), "phase_id > 0 on a day that is not 'both'")
        # phases are exactly the maximal runs of 'both' (at least min_phase_days; in monitoring
        # also those touching the last window day, which are provisional or pending)
        jf, pf = J.reshape(T, N), P.reshape(T, N)
        minimum = self.coupling.min_phase_days
        expected = {(int(c), s, e) for c in np.flatnonzero((jf == J_BOTH).any(axis=0))
                    for s, e in runs(jf[:, c] == J_BOTH)
                    if e - s + 1 >= minimum or (monitoring and e == T - 1)}
        n = ds.sizes[PHASE_DIM]
        number = np.asarray(ds["phase_number"].values)
        check(number == np.arange(1, n + 1), "phase numbers must be 1..n")
        cell = self._cells(ds, "phase", n)
        start = np.searchsorted(times, ds["phase_start"].values)
        end = np.searchsorted(times, ds["phase_end"].values)
        check(set(zip(cell.tolist(), start.tolist(), end.tolist())) == expected,
              "phase table != maximal runs of 'both'")
        duration = np.asarray(ds["phase_duration_days"].values)
        check(duration == end - start + 1, "phase_duration_days != end - start + 1")
        for i in range(n):
            check(pf[start[i]:end[i] + 1, cell[i]] == number[i],
                  f"phase_id of phase {number[i]} does not cover its days")
        check((pf > 0).sum() == duration.sum(), "phase_id marks days outside the phase table")
        check(np.asarray(ds["phase_n_missing_days"].values) <= duration, "n_missing_days > days")
        before = np.array([start[i] > 0 and jf[start[i] - 1, cell[i]] == J_UNKNOWN
                           for i in range(n)], dtype=bool)
        after = np.array([end[i] < T - 1 and jf[end[i] + 1, cell[i]] == J_UNKNOWN
                          for i in range(n)], dtype=bool)
        check(np.asarray(ds["phase_left_censored"].values) == ((start == 0) | before),
              "left censoring != window start or an unknown day just before the phase")
        check(np.asarray(ds["phase_right_censored"].values) == ((end == T - 1) | after),
              "right censoring != window end or an unknown day just after the phase")
        open_run = monitoring & (end == T - 1)
        status = np.where(open_run, np.where(duration >= minimum, PROVISIONAL, PENDING_PHASE),
                          CONFIRMED)
        check(np.asarray(ds["phase_status"].values) == status,
              "phase_status != confirmed / provisional / pending rule")
        if self._is_grid:
            self._check_grid_parents(ds, check, (A, M, J), cell, times)
            self._check_grid(ds, check, (A, M, J), times)
        elif self._is_column:
            from ._compound_column import check_column

            check_column(self, ds, check, (A, M, J), cell, times)
        else:
            self._check_parents(ds, check, (A, M, J), cell, times)
        if self._is_pairs:
            self._check_pairs(ds, check, J, times)
        if problems:
            raise InvariantError("; ".join(dict.fromkeys(problems)))

    def _cells(self, ds, prefix: str, n: int) -> np.ndarray:
        """Flat cell index of the rows of a table, from its ``<prefix>_index_<dim>`` columns."""
        sp = self._unit_dims
        if not sp or n == 0:
            return np.zeros(n, dtype=np.int64)
        shape = tuple(ds.sizes[d] for d in sp)
        index = tuple(np.asarray(ds[f"{prefix}_{index_var(d)}"].values) for d in sp)
        return np.ravel_multi_index(index, shape).astype(np.int64)

    def _check_parents(self, ds, check, states, phase_cell, times) -> None:
        A, M, J = states
        T = A.shape[0]
        n = ds.sizes[PARENT_DIM]
        side = np.asarray(ds["parent_side"].values)
        pid = np.asarray(ds["parent_event_id"].values)
        cell = self._cells(ds, "parent", n)
        qualified = np.asarray(ds["parent_qualified"].values)
        active = np.asarray(ds["parent_active_days"].values)
        conc = np.asarray(ds["parent_concurrent_days"].values)
        unknown = np.asarray(ds["parent_n_unknown_days"].values)
        pending = np.asarray(ds["parent_n_pending_days"].values)
        censored = np.asarray(ds["parent_censored"].values)
        klass = np.asarray(ds["parent_class"].values)
        container = np.asarray(ds["parent_container_event_id"].values)
        n_phases = np.asarray(ds["parent_n_phases"].values)
        check(np.isin(side, (0, 1)) & np.isin(klass, range(6)), "unknown parent side or class")
        check((klass == PENDING_CLASS) == ~qualified, "pending class != unqualified candidate")
        check((conc >= 0) & (conc <= active), "concurrent days outside [0, active days]")
        undetermined = klass == UNDETERMINED
        check(undetermined == (qualified & (censored | (unknown > 0) | (pending > 0))),
              "undetermined != (censored, with unknown or pending days)")
        check(qualified | (conc == 0), "a candidate with concurrent days")
        check((klass != STAND_ALONE) | (conc == 0), "stand_alone parent with concurrent days")
        check(~qualified | undetermined | (conc > 0) | (klass == STAND_ALONE),
              "a parent without concurrent days must be stand_alone")
        check((klass == CONTAINED) == (container > 0), "container id != class contained")
        check((klass != COVERED) | (conc == active), "covered parent with non-concurrent days")
        check((klass != PARTIAL) | (conc < active), "partial parent covered on every active day")
        key = {(int(side[r]), int(pid[r]), int(cell[r])): r for r in range(n)}
        check(len(key) == n, "parent rows are not unique per (side, event, cell)")
        # counts must agree with the daily states of the cell, side and interval in the window;
        # dates are compared as days, and the dates of the marine parents (kept as in their
        # catalog) are moved to the axis of the result by the declared shift
        shift = self._shift * ONE_DAY
        axis = np.where(side == 1, shift, 0 * ONE_DAY)
        p_start = ds["parent_start"].values.astype("datetime64[D]") - axis
        p_end = ds["parent_end"].values.astype("datetime64[D]") - axis
        days = times.astype("datetime64[D]")
        lo = np.searchsorted(days, p_start, side="left")
        hi = np.searchsorted(days, p_end, side="right") - 1
        flat = {0: A.reshape(T, -1), 1: M.reshape(T, -1)}
        jf = J.reshape(T, -1)
        for r in range(n):
            c, s, e = int(cell[r]), int(lo[r]), int(hi[r])
            own = flat[int(side[r])][s:e + 1, c]
            joint_days = jf[s:e + 1, c]
            check(active[r] == (own == (PRESENT if qualified[r] else CANDIDATE)).sum(),
                  "parent_active_days != days of the parent in the states of its cell")
            check(conc[r] == (joint_days == J_BOTH).sum(), "parent_concurrent_days != 'both' days")
            check(unknown[r] == (joint_days == J_UNKNOWN).sum(),
                  "parent_n_unknown_days != unknown days")
            check(pending[r] == (joint_days == J_PENDING).sum(),
                  "parent_n_pending_days != pending days")
    # With same_support, every phase has one relation to one qualified parent on each side.
        m = ds.sizes[RELATION_DIM]
        phase = np.asarray(ds["relation_phase"].values)
        check(np.array_equal(np.sort(phase), np.asarray(ds["phase_number"].values)),
              "each phase must have exactly one relation (none missing, none repeated)")
        ev = {0: np.asarray(ds["relation_event_id_a"].values),
              1: np.asarray(ds["relation_event_id_m"].values)}
        ph = {int(num): k for k, num in enumerate(ds["phase_number"].values)}
        phase_first = ds["phase_start"].values.astype("datetime64[D]")
        phase_last = ds["phase_end"].values.astype("datetime64[D]")
        counted = np.zeros(n, dtype=np.int64)
        for r in range(m):
            k = ph.get(int(phase[r]))
            if k is None:
                continue
            for code in (0, 1):
                row = key.get((code, int(ev[code][r]), int(phase_cell[k])))
                check(row is not None and qualified[row]
                      and p_start[row] <= phase_first[k] and phase_last[k] <= p_end[row],
                      "a phase is not inside one qualified parent of each side")
                if row is not None:
                    counted[row] += 1
        check(n_phases == counted, "parent_n_phases != the relations of the parent")
        if m == 0:
            return
        lag = np.asarray(ds["relation_lag_start_days"].values)
        start_a = ds["relation_start_a"].values.astype("datetime64[D]")
        start_m = ds["relation_start_m"].values.astype("datetime64[D]")
        check(lag == (start_m - start_a) // ONE_DAY, "lag != start_M - start_A")
        if self._is_pairs:
            check(np.asarray(ds["relation_lag_start_aligned_days"].values) == lag - self._shift,
                  "lag_start_aligned != lag_start - day_shift")
        status = np.asarray(ds["relation_status"].values)
        uncertain = np.asarray(ds["relation_lag_uncertain"].values)
        in_window = np.asarray(ds["relation_lag_in_window"].values)
        low, high = self.coupling.lag_window_days
        check(in_window == ((lag >= low) & (lag <= high)), "lag_in_window != lag in the window")
        check((status == PENDING) == uncertain, "pending status != uncertain lag")
        check(uncertain | ((status == ELIGIBLE) == in_window), "eligibility != lag in the window")


    def _check_pairs(self, ds, check, J, times) -> None:
        """Rules of a ``coastal_pairs`` result: the table, its checksum against the CouplingSpec,
        the day options, the shared-event counts, the union totals and the source summary."""
        table = PairsTable.from_dataset(ds)
        for message in table._problems():
            check(False, message)
        params = dict(self.coupling.spatial_params)
        check(params["pairs_table"] == table.checksum,
              "the pairs_table checksum of the CouplingSpec != the checksum of the table")
        check(float(params["max_distance_km"]) == table.max_distance_km,
              "max_distance_km of the CouplingSpec != that of the table")
        attrs = ds.attrs
        shift = self._shift
        check(shift in (-1, 0, 1), "day_shift_days not in (-1, 0, 1)")
        check(attrs["time_matching"] in ("date", "exact"), "unknown time_matching")
        check(attrs["on_day_definition_mismatch"] in ("warn", "error"),
              "unknown on_day_definition_mismatch")
        check(np.asarray(ds["time_stamp_a"].values) == times, "time_stamp_a != the result axis")
        check(ds["time_stamp_m"].values.astype("datetime64[D]")
              == times.astype("datetime64[D]") + shift * ONE_DAY,
              "time_stamp_m != the air days moved by day_shift_days")
        # events shared by several pairs and the union totals (never a sum over pairs)
        land_key, sea_key = table.cell_keys()
        share = (np.bincount(land_key)[land_key] if land_key.size else land_key,
                 np.bincount(sea_key)[sea_key] if sea_key.size else sea_key)
        side = np.asarray(ds["parent_side"].values)
        unit = self._cells(ds, "parent", side.size)
        expected_share = np.array([share[int(c)][int(u)] for c, u in zip(side, unit)],
                                  dtype=np.int64)
        check(np.asarray(ds["parent_shared_by"].values) == expected_share,
              "parent_shared_by != the pairs that use the source cell")
        both = np.asarray(J) == J_BOTH
        for code, name, key in ((0, "a", land_key), (1, "m", sea_key)):
            area = ds.get(f"pair_cell_area_{name}")
            n_days, area_days = union_days(both, key, None if area is None
                                           else np.asarray(area.values, float))
            check(int(ds[f"total_cell_days_both_{name}"].values) == n_days,
                  f"total_cell_days_both_{name} != distinct (cell, day) in 'both'")
            if area is not None:
                total = ds[f"total_area_days_both_{name}"].values
                check(abs(float(total) - area_days) <= 1e-9 * max(1.0, abs(area_days)),
                      f"total_area_days_both_{name} != area x distinct days in 'both'")
        # the source summary from the parent rows
        pdays = ds["parent_start"].values.astype("datetime64[D]")
        axis = np.where(side == 1, shift * ONE_DAY, 0 * ONE_DAY)
        days = times.astype("datetime64[D]")
        lo = np.searchsorted(days, pdays - axis, side="left")
        hi = np.searchsorted(days, ds["parent_end"].values.astype("datetime64[D]") - axis,
                             side="right") - 1
        expected = source_summary(side, np.asarray(ds["parent_event_id"].values), unit, lo, hi,
                                  np.asarray(ds["parent_active_days"].values),
                                  np.asarray(ds["parent_censored"].values), both)
        for column, key in (("source_side", "side"), ("source_event_id", "event_id"),
                            ("source_n_pairs", "n_pairs"), ("source_active_days", "active"),
                            ("source_concurrent_days", "concurrent"),
                            ("source_censored", "censored")):
            check(np.array_equal(np.asarray(ds[column].values), expected[key]),
                  f"{column} != the summary of the parent rows")

    def _check_grid_parents(self, ds, check, states, phase_cell, times) -> None:
        """Parents, relations and phases of a ``coupling_grid`` result. A source parent is
        counted in a target cell through the pieces of its cell, so its numerators cannot be
        recomputed from the states of the result: those are checked by bounds and by the
        definitions of the saved fractions; the target-side parents are recomputed exactly."""
        A, M, J = states
        T = A.shape[0]
        n = ds.sizes[PARENT_DIM]
        side = np.asarray(ds["parent_side"].values)
        pid = np.asarray(ds["parent_event_id"].values)
        cell = self._cells(ds, "parent", n)
        qualified = np.asarray(ds["parent_qualified"].values)
        active = np.asarray(ds["parent_active_days"].values)
        conc = np.asarray(ds["parent_concurrent_days"].values)
        unknown = np.asarray(ds["parent_n_unknown_days"].values)
        pending = np.asarray(ds["parent_n_pending_days"].values)
        censored = np.asarray(ds["parent_censored"].values)
        klass = np.asarray(ds["parent_class"].values)
        container = np.asarray(ds["parent_container_event_id"].values)
        n_phases = np.asarray(ds["parent_n_phases"].values)
        check(np.isin(side, (0, 1)) & np.isin(klass, range(6)), "unknown parent side or class")
        check((klass == PENDING_CLASS) == ~qualified, "pending class != unqualified candidate")
        check((conc >= 0) & (conc <= active), "concurrent days outside [0, active days]")
        undetermined = klass == UNDETERMINED
        check(undetermined == (qualified & (censored | (unknown > 0) | (pending > 0))),
              "undetermined != (censored, with unknown or pending days)")
        check(qualified | (conc == 0), "a candidate with concurrent days")
        check((klass != STAND_ALONE) | (conc == 0), "stand_alone parent with concurrent days")
        check(~qualified | undetermined | (conc > 0) | (klass == STAND_ALONE),
              "a parent without concurrent days must be stand_alone")
        check((klass == CONTAINED) == (container > 0), "container id != class contained")
        check((klass != COVERED) | (conc == active), "covered parent with non-concurrent days")
        check((klass != PARTIAL) | (conc < active), "partial parent covered on every active day")
        check((klass != CONTAINED) | (conc == active), "contained parent with non-concurrent days")
        key = {(int(side[r]), int(pid[r]), int(cell[r])): r for r in range(n)}
        check(len(key) == n, "parent rows are not unique per (side, event, target cell)")
        shift = self._shift * ONE_DAY
        axis = np.where(side == 1, shift, 0 * ONE_DAY)
        p_start = ds["parent_start"].values.astype("datetime64[D]") - axis
        p_end = ds["parent_end"].values.astype("datetime64[D]") - axis
        days = times.astype("datetime64[D]")
        lo = np.searchsorted(days, p_start, side="left")
        hi = np.searchsorted(days, p_end, side="right") - 1
        jf, mf = J.reshape(T, -1), M.reshape(T, -1)
        for r in range(n):
            c, s, e = int(cell[r]), int(lo[r]), int(hi[r])
            joint_days = jf[s:e + 1, c]
            check(unknown[r] == (joint_days == J_UNKNOWN).sum(),
                  "parent_n_unknown_days != unknown days")
            check(pending[r] == (joint_days == J_PENDING).sum(),
                  "parent_n_pending_days != pending days")
            check(conc[r] <= (joint_days == J_BOTH).sum(),
                  "parent_concurrent_days > 'both' days of its target cell")
            check(active[r] <= e - s + 1, "parent_active_days > the days of the parent")
            if side[r] == 1:       # the target side keeps its native state: recomputed exactly
                own = mf[s:e + 1, c]
                check(active[r] == (own == (PRESENT if qualified[r] else CANDIDATE)).sum(),
                      "parent_active_days != days of the parent in the states of its cell")
                check(conc[r] == (joint_days == J_BOTH).sum(), "parent_concurrent_days != "
                      "'both' days of the target-side parent")
        # the saved fractions are the numerators over the denominators
        area = np.asarray(ds["parent_piece_area_km2"].values, float)
        num = np.asarray(ds["parent_area_time_numerator_km2_day"].values, float)
        den = np.asarray(ds["parent_area_time_denominator_km2_day"].values, float)
        ft = np.asarray(ds["parent_fraction_temporal"].values, float)
        fa = np.asarray(ds["parent_fraction_area_time"].values, float)
        check(area > 0, "parent_piece_area_km2 must be positive")
        check(np.isclose(num, area * conc, rtol=1e-9, atol=0.0),
              "parent area-time numerator != piece area x concurrent days")
        check(den >= 0, "parent area-time denominator < 0")
        with np.errstate(divide="ignore", invalid="ignore"):
            check(np.isclose(ft, np.where(active > 0, conc / np.maximum(active, 1), np.nan),
                             rtol=1e-12, atol=0.0, equal_nan=True),
                  "parent_fraction_temporal != concurrent / active days")
            check(np.isclose(fa, np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan),
                             rtol=1e-12, atol=0.0, equal_nan=True),
                  "parent_fraction_area_time != numerator / denominator")
        # phases and relations: one relation per (phase, active source event)
        m = ds.sizes[RELATION_DIM]
        phase = np.asarray(ds["relation_phase"].values)
        numbers = np.asarray(ds["phase_number"].values)
        check(set(phase.tolist()) == set(numbers.tolist()),
              "each phase must have at least one relation, and no relation without a phase")
        ev = {0: np.asarray(ds["relation_event_id_a"].values),
              1: np.asarray(ds["relation_event_id_m"].values)}
        check(len(set(zip(phase.tolist(), ev[0].tolist()))) == m,
              "a (phase, source event) relation is repeated")
        ph = {int(num_): k for k, num_ in enumerate(numbers)}
        phase_first = ds["phase_start"].values.astype("datetime64[D]")
        phase_last = ds["phase_end"].values.astype("datetime64[D]")
        duration = np.asarray(ds["phase_duration_days"].values)
        rel_area = np.asarray(ds["relation_piece_area_km2"].values, float)
        rel_conc = np.asarray(ds["relation_concurrent_days"].values)
        rel_time = np.asarray(ds["relation_area_time_km2_day"].values, float)
        counted = np.zeros(n, dtype=np.int64)
        counted_m: set[tuple[int, int]] = set()
        related_days = np.zeros(n, dtype=np.int64)
        for r in range(m):
            k = ph.get(int(phase[r]))
            if k is None:
                continue
            for code in (0, 1):
                row = key.get((code, int(ev[code][r]), int(phase_cell[k])))
                # the marine parent contains the phase; a source parent only has to overlap it
                # (the phase may be carried by several source events in turn)
                check(row is not None and qualified[row]
                      and p_start[row] <= (phase_last[k] if code == 0 else phase_first[k])
                      and (phase_first[k] <= p_end[row] if code == 0
                           else phase_last[k] <= p_end[row]),
                      "a phase is not inside the marine parent or does not meet its source "
                      "parent")
                if row is None:
                    continue
                if code == 0:
                    counted[row] += 1
                    related_days[row] += rel_conc[r]
                    check(np.isclose(rel_area[r], area[row], rtol=1e-12, atol=0.0),
                          "relation_piece_area_km2 != the area of its parent piece")
                else:
                    counted_m.add((int(phase[r]), row))
            check((rel_conc[r] >= 1) & (rel_conc[r] <= duration[k]),
                  "relation_concurrent_days outside [1, phase duration]")
        for _, row in counted_m:
            counted[row] += 1
        check(n_phases == counted, "parent_n_phases != the phases related to the parent")
        check(related_days <= conc, "relations count more concurrent days than their parent")
        check(np.isclose(rel_time, rel_area * rel_conc, rtol=1e-9, atol=0.0),
              "relation_area_time_km2_day != piece area x concurrent days")
        if m == 0:
            return
        lag = np.asarray(ds["relation_lag_start_days"].values)
        start_a = ds["relation_start_a"].values.astype("datetime64[D]")
        start_m = ds["relation_start_m"].values.astype("datetime64[D]")
        check(lag == (start_m - start_a) // ONE_DAY, "lag != start_M - start_A")
        check(np.asarray(ds["relation_lag_start_aligned_days"].values) == lag - self._shift,
              "lag_start_aligned != lag_start - day_shift")
        status = np.asarray(ds["relation_status"].values)
        uncertain = np.asarray(ds["relation_lag_uncertain"].values)
        in_window = np.asarray(ds["relation_lag_in_window"].values)
        low, high = self.coupling.lag_window_days
        check(in_window == ((lag >= low) & (lag <= high)), "lag_in_window != lag in the window")
        check((status == PENDING) == uncertain, "pending status != uncertain lag")
        check(uncertain | ((status == ELIGIBLE) == in_window), "eligibility != lag in the window")

    def _check_grid(self, ds, check, states, times) -> None:
        """Rules of a ``coupling_grid`` result: the table and its checksum against the
        CouplingSpec, the declared options, the saved fraction against the states and the
        threshold, the totals (recomputed) and the bounds of the source summary."""
        A, M, J = states
        table = OverlapTable.from_dataset(ds)
        for message in table._problems():
            check(False, message)
        params = dict(self.coupling.spatial_params)
        attrs = ds.attrs
        theta = float(params["binarization_threshold"])
        check(params["grid"] == table.checksum,
              "the grid checksum of the CouplingSpec != the checksum of the table")
        eps = float(attrs["grid_tolerance"])
        check(float(attrs["grid_binarization_threshold"]) == theta,
              "grid_binarization_threshold != the one of the CouplingSpec")
        check((eps >= 0) & (eps < theta), "grid_tolerance outside [0, binarization_threshold)")
        check((attrs["grid_remapped_side"], attrs["grid_target_side"])
              == ("atmospheric", "marine"), "unknown remapped or target side")
        shift = self._shift
        check(shift in (-1, 0, 1), "day_shift_days not in (-1, 0, 1)")
        check(attrs["time_matching"] in ("date", "exact"), "unknown time_matching")
        check(attrs["on_day_definition_mismatch"] in ("warn", "error"),
              "unknown on_day_definition_mismatch")
        check(np.asarray(ds["time_stamp_a"].values) == times, "time_stamp_a != the result axis")
        check(ds["time_stamp_m"].values.astype("datetime64[D]")
              == times.astype("datetime64[D]") + shift * ONE_DAY,
              "time_stamp_m != the air days moved by day_shift_days")
        first = table.first_pieces()
        columns = (("cell_lat", "piece_dst_lat"), ("cell_lon", "piece_dst_lon"),
                   ("cell_area_km2", "piece_dst_area_km2"),
                   ("cell_eligible_area_km2", "piece_dst_eligible_area_km2"),
                   ("cell_coverage", "piece_dst_coverage"))
        check(ds.sizes[CELL_DIM] == first.size, "cell dimension != the target cells of the table")
        if ds.sizes[CELL_DIM] == first.size:
            for name, source in columns:
                check(np.asarray(ds[name].values)
                      == np.asarray(table.dataset[source].values)[first], f"{name} != the table")
        eligible = np.asarray(ds["cell_eligible_area_km2"].values, float)
        fraction = np.asarray(ds["fraction_a"].values, float)
        check(np.isnan(fraction) == (A == UNKNOWN), "fraction_a is NaN exactly on unknown days")
        known = ~np.isnan(fraction)
        limit = theta - eps
        check(~known | ((fraction >= 0.0) & (fraction <= 1.0 + _F32_TOL)),
              "fraction_a outside [0, 1]")
        check(~(known & (A == PRESENT)) | (fraction >= limit - _F32_TOL),
              "fraction_a: a present day below theta - tolerance")
        check(~(known & ((A == ABSENT) | (A == CANDIDATE))) | (fraction < limit + _F32_TOL),
              "fraction_a: an absent or candidate day at or above theta - tolerance")
        both = J == J_BOTH
        evaluable = (J != J_UNKNOWN) & (J != J_PENDING)

        def close(name, expected, rtol=1e-9):
            total = float(ds[name].values)
            check(abs(total - expected) <= rtol * max(1.0, abs(expected)), f"{name} != the "
                  "value recomputed from the states")

        check(int(ds["total_cell_days_both"].values) == int(both.sum()),
              "total_cell_days_both != 'both' cell-days")
        close("total_area_days_both_binarized_km2_day", float((both.sum(axis=0) * eligible).sum()))
        close("total_area_time_evaluable_km2_day", float((evaluable.sum(axis=0) * eligible).sum()))
        close("total_area_time_not_evaluable_km2_day",
              float(((~evaluable).sum(axis=0) * eligible).sum()))
        exact = np.where(evaluable & known & (M == PRESENT), np.nan_to_num(fraction), 0.0)
        close("total_area_days_both_exact_km2_day", float((exact * eligible[None, :]).sum()),
              rtol=1e-5)
        # source summary: one row per (side, event) of the parent rows, with bounds on the union
        side = np.asarray(ds["parent_side"].values)
        pid = np.asarray(ds["parent_event_id"].values)
        s_side = np.asarray(ds["source_side"].values)
        s_id = np.asarray(ds["source_event_id"].values)
        check(set(zip(s_side.tolist(), s_id.tolist())) == set(zip(side.tolist(), pid.tolist())),
              "the source summary does not list the events of the parent rows")
        if side.size == 0 and s_side.size == 0:
            return
        # group the parent rows by (side, event) once: n log n, not one pass per source event
        keys = np.stack((np.concatenate((side, s_side)).astype(np.int64),
                         np.concatenate((pid, s_id)).astype(np.int64)), axis=1)
        groups, inverse = np.unique(keys, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        g_rows, g_src = inverse[:side.size], inverse[side.size:]
        conc = np.asarray(ds["parent_concurrent_days"].values).astype(np.int64)
        count = np.bincount(g_rows, minlength=len(groups))
        first = np.full(len(groups), side.size, dtype=np.int64)    # first parent row of a group
        np.minimum.at(first, g_rows, np.arange(side.size, dtype=np.int64))
        largest = np.full(len(groups), np.iinfo(np.int64).min)
        np.maximum.at(largest, g_rows, conc)
        total = np.zeros(len(groups), dtype=np.int64)
        np.add.at(total, g_rows, conc)
        listed = count[g_src] > 0       # source rows with parent rows (the others: no rule)
        g, head = g_src[listed], first[g_src[listed]]
        active = np.asarray(ds["parent_active_days"].values).astype(np.int64)[head]
        censored = np.asarray(ds["parent_censored"].values).astype(bool)[head]
        check(np.asarray(ds["source_n_cells"].values)[listed] == count[g],
              "source_n_cells != the target cells of the event")
        check(np.asarray(ds["source_active_days"].values)[listed] == active,
              "source_active_days != the active days of the event")
        check(np.asarray(ds["source_censored"].values).astype(bool)[listed] == censored,
              "source_censored != the censoring of the event")
        union = np.asarray(ds["source_concurrent_days"].values).astype(np.int64)[listed]
        check((union >= largest[g]) & (union <= np.minimum(active, total[g])),
              "source_concurrent_days outside the bounds given by its target cells")


# --- build -----------------------------------------------------------------------------------


def build_compound_phases(ahw, mhw, coupling: CouplingSpec, *, window=None,
                          provenance: Provenance | None = None, pairs: PairsTable | None = None,
                          time_matching: str | None = None,
                          on_day_definition_mismatch: str = "warn",
                          day_shift: int = 0, overlap: OverlapTable | None = None,
                          tolerance: float | None = None,
                          tile_cells: int | None = None) -> CompoundPhase:
    """Concurrent phases of an atmospheric and a marine phenomenon.

    `ahw` and `mhw` are ``(XMask, EventCatalog)`` tuples; `coupling` must be ``mask_first``.

    ``same_support``: the two masks must share their daily times, spatial dimensions
    and physical coordinates exactly (no regridding or realignment), and their cell measures and
    bounds must agree when both give them (the evidence used is saved in ``geometry_evidence``);
    the atmospheric domain must be ``air_over_ocean`` and the marine one ``ocean``.

    ``coastal_pairs``: the atmospheric domain must be ``air_over_land`` and the marine
    one ``ocean``; `pairs` is the `PairsTable` (from ``build_nearest_sea_pairs``) whose checksum
    is the ``pairs_table`` of `coupling`, and each support unit is a (land cell, sea cell) pair.
    `time_matching` pairs the days by calendar ``date`` (default; 00:00 and 12:00 of one day are
    the same day; same dates required, no gaps or extra days) or ``exact`` stamps (the default of
    ``same_support``, where ``date`` is not offered). `day_shift` (-1, 0, +1; coastal_pairs only)
    is a declared trial: the marine state of the air day d is that of the marine day d+k; the
    result axis is the air one, the evaluable window loses |k| days at the end without partner
    (a phase touching it is censored), the original dates of every event are kept,
    ``lag_start`` keeps its definition and ``lag_start_aligned = lag_start - k`` is added. These
    options are stored as attributes, not in the CouplingSpec (so they do not change its id).

    ``coupling_grid``: the two masks live on different
    regular latitude-longitude grids; `overlap` is the `OverlapTable` (from ``build_overlap_table``
    with the atmospheric mask as source and the marine one as target) whose checksum is the
    ``grid`` of `coupling`. The atmospheric domain must be ``air_over_ocean`` and the marine one
    ``ocean``; the result lives on the target (marine) cells, one unit per cell of the table. The
    atmospheric side of a cell is the fraction ``f`` of its eligible area under active atmospheric
    cells (confirmed ones), ``present`` if ``f >= theta - tolerance`` (theta is the
    ``binarization_threshold`` of `coupling`), ``unknown`` if any of its source cells is unknown
    (no renormalisation) and, in monitoring, ``candidate`` when only the candidates take ``f``
    over the threshold. `tolerance` has no default: it is the declared epsilon of the comparison
    (``0 <= tolerance < theta``) and is stored as an attribute with theta and the minimum
    coverage of the table. `time_matching` and `day_shift` act as in ``coastal_pairs``. Extra
    memory: a ``(day, target cell)`` float64 array of areas and one of fractions, and bounded blocks
    of ``(day, piece)`` values while remapping. `tile_cells` builds the result in bands
    of at most that many consecutive target cells, one after another; the result is identical
    to that of a single band (the default, ``None``), and the working memory of the build scales
    with the band. The window arrays of the result are allocated for the whole grid.
    This execution option is recorded in provenance and does not affect the CouplingSpec.

    ``column_projection``: the marine mask is a
    volume and the atmospheric one a surface on the same horizontal cells. Each column is reduced
    to one daily state: the weighted fraction f of its layers inside ``[depth_min_m,
    depth_max_m]`` (weight = cell area x effective thickness; a layer below the floor is outside
    the domain) with the marine phenomenon present, ``present`` if ``f >= column_threshold -
    tolerance``, ``unknown`` if any weighted layer is unknown; a column whose coverage is below
    ``min_vertical_coverage`` is outside the domain. Both values must be declared in `coupling`
    (no default) and `tolerance` is required as in ``coupling_grid``. The marine parents are the
    voxel events; area-time (m2 day) and volume-time (m3 day) are kept apart. A different
    horizontal grid requires `overlap`, an OverlapTable built with
    the atmospheric mask as source and the volume as target, and `tolerance` below both phi and
    theta; the atmospheric side of each column is then remapped as in ``coupling_grid``.

    Volumes are rejected by the other rules. `window` is an inclusive
    ``(first_day, last_day)`` evaluation window of the labels of the atmospheric axis (default:
    the whole axis, cut by the shift):
    day tallies, phases and parent denominators are taken inside it, and a phase or parent
    touching its edges is censored. In ``monitoring`` the unqualified candidates of the catalogs
    are kept as ``candidate`` / ``pending`` and the runs open at the last window day are
    provisional or pending. Warns (`XHWDataQualityWarning`) if the two ``day_definition``
    (an error with ``on_day_definition_mismatch="error"``) or ``max_gap_days`` differ. Computes
    the data of both masks (the result is eager); descriptive only (no significance).
    """
    require(isinstance(coupling, CouplingSpec), "coupling must be a CouplingSpec")
    require(coupling.strategy == "mask_first", "build_compound_phases needs strategy='mask_first'")
    check_choice("on_day_definition_mismatch", on_day_definition_mismatch, ("warn", "error"))
    pairs_mode = coupling.spatial_rule == "coastal_pairs"
    grid_mode = coupling.spatial_rule == "coupling_grid"
    column_mode = coupling.spatial_rule == "column_projection"
    require(grid_mode or column_mode or tolerance is None,
            "`tolerance` belongs to the coupling_grid and column_projection rules")
    column_grid = column_mode and "grid" in dict(coupling.spatial_params)
    require(grid_mode or column_grid or overlap is None,
            "`overlap` belongs to the coupling_grid rule and to a column projection over a "
            "different grid")
    require(grid_mode or tile_cells is None, "`tile_cells` belongs to the coupling_grid rule")
    if column_mode:
        params = dict(coupling.spatial_params)
        require("column_threshold" in params and "min_vertical_coverage" in params,
                "column_projection needs column_threshold (phi) and min_vertical_coverage "
                "declared in the CouplingSpec: they have no default")
        phi = float(params["column_threshold"])
        require(is_number(tolerance) and 0.0 <= tolerance < phi,
                "column_projection needs `tolerance`, the declared epsilon of the comparison "
                f"f >= phi - epsilon, with 0 <= tolerance < phi = {phi} (no default)")
        require(pairs is None and day_shift == 0,
                "`pairs` and `day_shift` do not apply to column_projection")
        if column_grid:
            time_matching = "date" if time_matching is None else time_matching
            check_choice("time_matching", time_matching, ("date", "exact"))
            require(isinstance(overlap, OverlapTable),
                    "column_projection over a different grid needs `overlap`, an OverlapTable "
                    "(build_overlap_table with the atmospheric mask as source and the volume "
                    "as target)")
            theta = float(params["binarization_threshold"])
            require(tolerance < theta, "column_projection over a different grid needs "
                    f"0 <= tolerance < binarization_threshold = {theta}")
            require(params["grid"] == overlap.checksum,
                    f"the grid checksum of the CouplingSpec ({params['grid']!r}) does not match "
                    f"the overlap table ({overlap.checksum!r})")
            overlap.check_invariants()
        else:
            require(time_matching in (None, "exact"),
                    "time_matching='date' needs a different horizontal grid")
    require(tile_cells is None or (isinstance(tile_cells, (int, np.integer))
                                   and not isinstance(tile_cells, bool) and tile_cells >= 1),
            "tile_cells must be None or an integer >= 1")
    if pairs_mode or grid_mode:
        time_matching = "date" if time_matching is None else time_matching
        check_choice("time_matching", time_matching, ("date", "exact"))
        check_choice("day_shift", day_shift, (-1, 0, 1))
    if grid_mode:
        require(isinstance(overlap, OverlapTable),
                "coupling_grid needs `overlap`, an OverlapTable (build_overlap_table)")
        require(pairs is None, "`pairs` belongs to the coastal_pairs rule")
        params = dict(coupling.spatial_params)
        theta = float(params["binarization_threshold"])
        require(is_number(tolerance) and 0.0 <= tolerance < theta,
                "coupling_grid needs `tolerance`, the declared epsilon of the comparison "
                f"f >= theta - epsilon, with 0 <= tolerance < theta = {theta} (no default)")
        require(params["grid"] == overlap.checksum,
                f"the grid checksum of the CouplingSpec ({params['grid']!r}) does not match the "
                f"overlap table ({overlap.checksum!r})")
        overlap.check_invariants()
    elif pairs_mode:
        require(isinstance(pairs, PairsTable),
                "coastal_pairs needs `pairs`, a PairsTable (build_nearest_sea_pairs)")
        params = dict(coupling.spatial_params)
        require(params["pairs_table"] == pairs.checksum,
                f"the pairs_table checksum of the CouplingSpec ({params['pairs_table']!r}) does "
                f"not match the table ({pairs.checksum!r})")
        require(float(params["max_distance_km"]) == pairs.max_distance_km,
                "max_distance_km of the CouplingSpec differs from that of the pairs table")
        pairs.check_invariants()
    elif not column_mode:
        require(pairs is None and day_shift == 0 and time_matching in (None, "exact"),
                "`pairs`, `day_shift` and time_matching='date' belong to the coastal_pairs rule")
    mask_a, cat_a = _check_pair("ahw", ahw)
    mask_m, cat_m = _check_pair("mhw", mhw, volume=column_mode)
    coupling.check_catalogs(cat_a, cat_m)
    require(cat_a.analysis_mode == cat_m.analysis_mode,
            "both catalogs must share the same analysis_mode")
    if grid_mode:
        _check_grid_domains(mask_a, mask_m)
        _check_pair_times(mask_a, mask_m, time_matching)
        evidence = ("coupling_grid: exact overlap areas of regular latitude-longitude cells, "
                    "no regridding of temperatures")
    elif pairs_mode:
        _check_coastal_domains(mask_a, mask_m)
        _check_pair_times(mask_a, mask_m, time_matching)
        evidence = "coastal_pairs: land cell and sea cell of each pair, centres only"
    elif column_grid:
        require(mask_a.grid.support == "surface" and mask_m.grid.support == "volume",
                "column_projection needs a surface atmospheric mask and a volume marine mask")
        _check_grid_domains(mask_a, mask_m)
        _check_pair_times(mask_a, mask_m, time_matching)
        evidence = ("column_projection over coupling_grid: exact overlap areas of regular "
                    "latitude-longitude cells and the layers of each column, no regridding of "
                    "temperatures")
    elif column_mode:
        evidence = _check_column_support(mask_a, mask_m)
    else:
        evidence = _check_same_support(mask_a, mask_m)
    _warn_differences(mask_a.definition, mask_m.definition, on_day_definition_mismatch)
    require(provenance is None or {mask_a.provenance.run_id, mask_m.provenance.run_id}
            <= set(provenance.parents), "provenance must list both mask run ids as parents")

    g = mask_a.grid
    basis = coupling.membership_basis
    monitoring = cat_a.analysis_mode == "monitoring"
    times = mask_a.dataset[g.time_dim].values.astype("datetime64[ns]")
    times_m = mask_m.dataset[mask_m.grid.time_dim].values.astype("datetime64[ns]")
    w0, w1 = _window_positions(times, window)
    w0, w1 = max(w0, -day_shift), min(w1, times.size - 1 - day_shift)
    require(w0 <= w1, "the evaluation window is empty after the day_shift trims it")
    Tw = w1 - w0 + 1
    win = slice(w0, w1 + 1)
    if grid_mode:
        ds = _grid_build(overlap, (mask_a, mask_m), (cat_a, cat_m), coupling, (w0, w1),
                         (times, times_m), day_shift,
                         (float(params["binarization_threshold"]), float(tolerance)), monitoring,
                         tile_cells)
    elif column_mode:
        from ._compound_column import column_build

        ds = column_build((mask_a, mask_m), (cat_a, cat_m), coupling, (w0, w1),
                          (phi, float(tolerance), float(params["min_vertical_coverage"]),
                           (float(params["depth_min_m"]), float(params["depth_max_m"])),
                           theta if column_grid else None),
                          monitoring, overlap if column_grid else None, (times, times_m))
        if column_grid:
            ds.attrs.update({
                "time_matching": time_matching, "day_shift_days": 0,
                "on_day_definition_mismatch": on_day_definition_mismatch})
    else:
        if pairs_mode:
            land, sea = pairs.locate(mask_a, mask_m)
            side_a = _expand_side(_side(mask_a, cat_a, basis, g.spatial_dims), land)
            side_m = _shift_side(_expand_side(
                _side(mask_m, cat_m, basis, mask_m.grid.spatial_dims), sea), day_shift)
            ref_dims, shape = (PAIR_DIM,), (pairs.n_pairs,)
        else:
            ref_dims = g.spatial_dims
            shape = tuple(mask_a.dataset.sizes[d] for d in ref_dims)
            side_a = _side(mask_a, cat_a, basis, ref_dims)
            side_m = _side(mask_m, cat_m, basis, ref_dims)
        joint = _joint(side_a.state, side_m.state)
        eligible = side_a.domain & side_m.domain
        jw = joint[win]
        phases = _phases(jw, side_a.valid[win] & side_m.valid[win], coupling.min_phase_days,
                         monitoring)
        phase_id = np.zeros(jw.shape, dtype=np.int32)
        for number, phase in enumerate(phases, start=1):
            phase_id[phase[1]:phase[2] + 1, phase[0]] = number
        relations = _relations(phases, side_a, side_m, coupling, w0, day_shift)
        parents = _parents(side_a, side_m, joint, eligible, w0, w1, relations)
        ds = _assemble(mask_a, shape, times, w0, w1, Tw, side_a, side_m,
                       (side_a.state[win], side_m.state[win], jw), phase_id, eligible, phases,
                       relations, parents, ref_dims, times_m, day_shift, pairs_mode)
    if grid_mode:
        ds.attrs.update({
            "time_matching": time_matching, "day_shift_days": int(day_shift),
            "on_day_definition_mismatch": on_day_definition_mismatch,
            "day_definition_a": mask_a.definition.day_definition,
            "day_definition_m": mask_m.definition.day_definition})
    elif pairs_mode:
        _add_pair_blocks(ds, pairs, (land, sea), (mask_a, mask_m), (side_a, side_m), parents,
                         jw == J_BOTH, (w0, w1), (times, times_m), day_shift)
        ds.attrs.update({
            "time_matching": time_matching, "day_shift_days": int(day_shift),
            "on_day_definition_mismatch": on_day_definition_mismatch,
            "day_definition_a": mask_a.definition.day_definition,
            "day_definition_m": mask_m.definition.day_definition})
    if provenance is None:
        steps = [("coupling_id", coupling.spec_id), ("membership_basis", basis),
                 ("min_phase_days", int(coupling.min_phase_days)),
                 ("analysis_mode", cat_a.analysis_mode)]
        if pairs_mode:
            steps += [("pairs_checksum", pairs.checksum), ("time_matching", time_matching),
                      ("day_shift_days", int(day_shift))]
        if grid_mode:
            steps += [("grid_checksum", overlap.checksum), ("time_matching", time_matching),
                      ("day_shift_days", int(day_shift)), ("grid_tolerance", float(tolerance))]
            if tile_cells is not None:      # execution option: informative only
                steps += [("grid_tile_cells", int(tile_cells))]
        if column_mode:
            steps += [("column_tolerance", float(tolerance))]
            if column_grid:
                steps += [("grid_checksum", overlap.checksum), ("time_matching", time_matching)]
        provenance = Provenance.new(
            parents=(mask_a.provenance.run_id, mask_m.provenance.run_id),
            steps=(ProcessingStep(name="build_compound_phases", params=tuple(steps)),))
    return CompoundPhase._make(
        ds, coupling=coupling, grid_a=mask_a.grid, grid_m=mask_m.grid,
        definition_a=mask_a.definition, definition_m=mask_m.definition,
        baseline_a=mask_a.baseline, baseline_m=mask_m.baseline, provenance=provenance,
        analysis_mode=cat_a.analysis_mode, source_mask_run_id_a=mask_a.provenance.run_id,
        source_mask_run_id_m=mask_m.provenance.run_id,
        source_catalog_run_id_a=cat_a.provenance.run_id,
        source_catalog_run_id_m=cat_m.provenance.run_id,
        window_start=str(np.datetime_as_string(times[w0], unit="s")),
        window_end=str(np.datetime_as_string(times[w1], unit="s")),
        geometry_evidence=evidence)


def _cell_areas(mask: XMask, cells: np.ndarray) -> np.ndarray | None:
    """Area of the cell of every pair, or None if the grid has no ``area`` cell measure."""
    g = mask.grid
    if g.cell_measure.kind != "area":
        return None
    ref = mask.dataset[g.domain_mask]
    area = mask.dataset[g.cell_measure.var].broadcast_like(ref).transpose(*g.spatial_dims)
    return np.asarray(area.values, float).reshape(-1)[cells]


def _add_pair_blocks(ds, table: PairsTable, cells, masks, sides, parents, both, window, stamps,
                     shift: int) -> None:
    """Add to the result of a ``coastal_pairs`` run the pairs table, the stamps of both axes,
    the shared-event count of every parent, the summary per SOURCE event and the totals per side
    over the union of (cell, day), never summing pairs."""
    w0, w1 = window
    times, times_m = stamps
    land_key, sea_key = table.cell_keys()
    for name, var in table.dataset.data_vars.items():
        ds[name] = var.variable
    ds.attrs.update(table.dataset.attrs)
    time_dim = masks[0].grid.time_dim
    ds["time_stamp_a"] = (time_dim, times[w0:w1 + 1],
                          {"long_name": "original stamp of the atmospheric day"})
    ds["time_stamp_m"] = (time_dim, times_m[w0 + shift:w1 + shift + 1],
                          {"long_name": "original stamp of the marine day paired with each "
                                        "result row (day d + day_shift_days)"})
    share = (np.bincount(land_key)[land_key] if land_key.size else land_key,
             np.bincount(sea_key)[sea_key] if sea_key.size else sea_key)
    ds["parent_shared_by"] = (PARENT_DIM, np.array(
        [share[p["side"]][p["cell"]] for p in parents], dtype=np.int64),
        {"long_name": "pairs that use the source cell of this parent (the event repeats in each)"})
    for code, name, key, cell_ids in ((0, "a", land_key, cells[0]), (1, "m", sea_key, cells[1])):
        area = _cell_areas(masks[code], cell_ids)
        n_days, area_days = union_days(both, key, area)
        units = masks[code].grid.cell_measure.units
        ds[f"total_cell_days_both_{name}"] = ((), np.int64(n_days), {
            "units": "1", "long_name": "distinct (cell, day) in 'both' in some pair"})
        if area is not None:
            ds[f"pair_cell_area_{name}"] = (PAIR_DIM, area, {"units": units})
            ds[f"total_area_days_both_{name}"] = ((), np.float64(area_days), {
                "units": f"{units} day", "long_name": "cell area x distinct days in 'both'"})
    pdata = {k: np.array([p[k] for p in parents]) for k in ("side", "id", "cell", "start", "end",
                                                            "active", "censored")}
    lo = np.maximum(pdata["start"], w0) - w0
    hi = np.minimum(pdata["end"], w1) - w0
    summary = source_summary(pdata["side"], pdata["id"], pdata["cell"], lo, hi, pdata["active"],
                             pdata["censored"], both)
    first = summary["first"]
    stamp = (times, times_m)
    offset = (0, shift)
    dates = [[stamp[int(pdata["side"][r])][int(pdata[k][r]) + offset[int(pdata["side"][r])]]
              for r in first] for k in ("start", "end")]
    ds["source_side"] = (SOURCE_DIM, summary["side"].astype(np.int8), {
        "flag_values": np.arange(2, dtype=np.int8), "flag_meanings": SIDE_MEANINGS})
    ds["source_event_id"] = (SOURCE_DIM, summary["event_id"])
    ds["source_start"] = (SOURCE_DIM, np.array(dates[0], dtype="datetime64[ns]"))
    ds["source_end"] = (SOURCE_DIM, np.array(dates[1], dtype="datetime64[ns]"))
    ds["source_n_pairs"] = (SOURCE_DIM, summary["n_pairs"])
    ds["source_active_days"] = (SOURCE_DIM, summary["active"], {
        "units": "days", "long_name": "fraction denominator (the event, in the window)"})
    ds["source_concurrent_days"] = (SOURCE_DIM, summary["concurrent"], {
        "units": "days", "long_name": "fraction numerator: days of the event in 'both' in the "
                                      "union of its pairs"})
    ds["source_censored"] = (SOURCE_DIM, summary["censored"])


def _phases(jw: np.ndarray, both_valid: np.ndarray, minimum: int, monitoring: bool) -> list[tuple]:
    """Phases as (cell, start, end, n_missing_days, status, left_censored, right_censored),
    window-relative, ordered by cell then start.

    A run of ``both`` days shorter than `minimum` is dropped, except in monitoring when it
    touches the last window day: then it is kept as ``pending`` (observed duration); a run that
    touches it and meets the minimum is ``provisional``. A phase is censored by the window edge
    or by an ``unknown`` joint day just before (after) it."""
    found = []
    last = jw.shape[0] - 1
    is_both = jw == J_BOTH
    for cell in np.flatnonzero(is_both.any(axis=0)):
        for s, e in runs(is_both[:, cell]):
            open_run = monitoring and e == last
            if e - s + 1 < minimum and not open_run:
                continue
            status = (PROVISIONAL if e - s + 1 >= minimum else PENDING_PHASE) if open_run \
                else CONFIRMED
            left = s == 0 or bool(jw[s - 1, cell] == J_UNKNOWN)
            right = e == last or bool(jw[e + 1, cell] == J_UNKNOWN)
            found.append((int(cell), s, e, int((~both_valid[s:e + 1, cell]).sum()), status,
                          left, right))
    return found


def _position(phase_start: int, phase_end: int, peak: int) -> int:
    if peak == NO_PEAK_POS:
        return NO_PEAK
    return BEFORE_PEAK if phase_end < peak else AFTER_PEAK if phase_start > peak else SPANS_PEAK


def _relation_row(number: int, ra: int, rm: int, a: _Side, m: _Side, s: int, e: int, w0: int,
                  low: int, high: int, shift: int) -> dict:
    """One phase-parent relation: lag, eligibility and peak positions."""
    aligned = int(m.ev_start[rm] - a.ev_start[ra])    # both starts on the shifted axis
    lag = aligned + shift                              # start_M - start_A, original dates
    uncertain = bool(a.ev_left[ra] or m.ev_left[rm])
    in_window = low <= lag <= high
    return {
        "phase": number, "ra": ra, "rm": rm, "lag": lag, "aligned": aligned,
        "in_window": in_window,
        "uncertain": uncertain,
        "status": PENDING if uncertain else ELIGIBLE if in_window else NOT_ELIGIBLE,
        "from_a": w0 + s - int(a.ev_start[ra]), "from_m": w0 + s - int(m.ev_start[rm]),
        "pos_a": _position(w0 + s, w0 + e, int(a.ev_peak[ra])),
        "pos_m": _position(w0 + s, w0 + e, int(m.ev_peak[rm]))}


def _relations(phases, a: _Side, m: _Side, coupling: CouplingSpec, w0: int,
               shift: int = 0) -> list[dict]:
    low, high = coupling.lag_window_days
    out = []
    for number, (cell, s, e, *_) in enumerate(phases, start=1):
        ra, rm = int(a.row[w0 + s, cell]), int(m.row[w0 + s, cell])
        assert ra >= 0 and rm >= 0
        assert bool(np.all(a.row[w0 + s:w0 + e + 1, cell] == ra)
                    and np.all(m.row[w0 + s:w0 + e + 1, cell] == rm))
        out.append(_relation_row(number, ra, rm, a, m, s, e, w0, low, high, shift))
    return out


def _parents(a: _Side, m: _Side, joint: np.ndarray, eligible: np.ndarray, w0: int, w1: int,
             relations) -> list[dict]:
    """One row per event of each side (qualified or candidate) inside the window and the
    eligible support. A candidate (monitoring) has class ``pending``; its active days are its
    candidate days."""
    n_phases: dict[tuple[int, int], int] = {}
    for r in relations:
        for key in ((0, r["ra"]), (1, r["rm"])):
            n_phases[key] = n_phases.get(key, 0) + 1
    out = []
    for code, own, opp in ((0, a, m), (1, m, a)):
        by_cell: dict[int, list[tuple[int, int, int]]] = {}
        for k in range(opp.ev_id.size):
            if opp.ev_qual[k]:
                by_cell.setdefault(int(opp.ev_cell[k]), []).append(
                    (int(opp.ev_start[k]), int(opp.ev_end[k]), int(opp.ev_id[k])))
        for k in range(own.ev_id.size):
            cell, s, e = int(own.ev_cell[k]), int(own.ev_start[k]), int(own.ev_end[k])
            lo, hi = max(s, w0), min(e, w1)
            if lo > hi or not eligible[cell]:
                continue
            qualified = bool(own.ev_qual[k])
            days = joint[lo:hi + 1, cell]
            own_days = own.state[lo:hi + 1, cell]
            active = int((own_days == (PRESENT if qualified else CANDIDATE)).sum())
            concurrent, unknown = int((days == J_BOTH).sum()), int((days == J_UNKNOWN).sum())
            pending = int((days == J_PENDING).sum())
            censored = bool(own.ev_left[k] or own.ev_right[k] or s < w0 or e > w1)
            container = next((i for cs, ce, i in by_cell.get(cell, ()) if cs <= s and e <= ce), 0)
            klass = (_classify(concurrent, active, censored or unknown > 0 or pending > 0,
                               container) if qualified else PENDING_CLASS)
            out.append({
                "side": code, "cell": cell, "id": int(own.ev_id[k]), "start": s, "end": e,
                "active": active, "concurrent": concurrent, "unknown": unknown,
                "pending": pending, "qualified": qualified, "censored": censored,
                "n_phases": n_phases.get((code, k), 0), "class": klass,
                "container": container if klass == CONTAINED else 0})
    out.sort(key=lambda r: (r["side"], r["cell"], r["start"]))
    return out


# --- coupling_grid ---------------------------------------------------------------------------


def _unit_pieces(table: OverlapTable, cell_of: np.ndarray, src_flat: np.ndarray,
                 in_domain: np.ndarray):
    """For every target cell (unit), its in-domain pieces as ``(source cells, piece areas,
    source cell areas)`` and the first in-domain piece of each cell (``starts``)."""
    ds = table.dataset
    ip = np.flatnonzero(in_domain)
    starts = np.concatenate(([0], np.flatnonzero(np.diff(cell_of[ip])) + 1)).astype(np.int64)
    bounds = np.append(starts, ip.size)
    cells = src_flat[ip]
    area = np.asarray(ds["piece_area_km2"].values, float)[ip]
    src_area = np.asarray(ds["piece_src_area_km2"].values, float)[ip]
    pieces = [(cells[a:b], area[a:b], src_area[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]
    return pieces, ip, starts


def _grid_relations(phases, src: _Side, m: _Side, unit_pieces, coupling: CouplingSpec, w0: int,
                    shift: int) -> list[dict]:
    """One relation per (phase, source event that is active in at least one day of the phase),
    with the days of the phase in which that event is active and the area of its piece."""
    low, high = coupling.lag_window_days
    out = []
    for number, (cell, s, e, *_) in enumerate(phases, start=1):
        rm = int(m.row[w0 + s, cell])
        assert rm >= 0 and bool(np.all(m.row[w0 + s:w0 + e + 1, cell] == rm))
        window = slice(w0 + s, w0 + e + 1)
        found = []
        for k, area, _ in zip(*unit_pieces[cell]):
            active = src.flag[window, k]
            if not active.any():
                continue
            rows, counts = np.unique(src.row[window, k][active], return_counts=True)
            found += [(int(src.ev_id[ra]), int(ra), int(c), float(area))
                      for ra, c in zip(rows, counts)]
        assert found
        for _, ra, concurrent, area in sorted(found):
            out.append(_relation_row(number, ra, rm, src, m, s, e, w0, low, high, shift)
                       | {"cell": int(cell), "area": area, "concurrent": concurrent})
    return out


def _grid_parents(src: _Side, m: _Side, joint: np.ndarray, w0: int, w1: int, relations,
                  unit_pieces, unit_area: tuple[np.ndarray, np.ndarray],
                  by_cell: dict[int, list[int]] | None = None) -> list[dict]:
    """The parents of a ``coupling_grid`` result, one row per (side, event, target cell).

    A source event is listed in every target cell that has a piece of the event's cell (the
    instance of the event in that cell): its concurrent days are the days on which the event is
    active and the target cell is ``both``. A target-side event is listed in its own cell and its
    concurrent days are those of ``both``. Area-time: for a source event the numerator is
    the area of its piece times the concurrent days and the denominator the area of its source
    cell times its active days; for a target event, the eligible area of its cell and the area of
    the cell, over the same days. A source instance is ``contained`` only when every active day
    is concurrent and the marine event of its target cell contains its interval (at most one
    marine event per cell and day). A target-side event is ``contained`` only when a single
    in-domain source cell feeds
    its cell (identical grids, as in ``same_support``): with several, the other side of the cell
    is an area aggregate of their events, so it is ``covered`` or ``partial``."""
    eligible, cell_area = unit_area
    n_phases_a: dict[tuple[int, int], int] = {}
    n_phases_m: dict[int, int] = {}
    for r in relations:
        key = (r["ra"], r["cell"])
        n_phases_a[key] = n_phases_a.get(key, 0) + 1
    for phase in {r["phase"]: r for r in relations}.values():
        n_phases_m[phase["rm"]] = n_phases_m.get(phase["rm"], 0) + 1
    if by_cell is None:                 # source events per source cell (shared by the bands)
        by_cell = {}
        for k in range(src.ev_id.size):
            by_cell.setdefault(int(src.ev_cell[k]), []).append(k)
    m_by_unit: dict[int, list[tuple[int, int, int]]] = {}
    for k in range(m.ev_id.size):
        if m.ev_qual[k]:
            m_by_unit.setdefault(int(m.ev_cell[k]), []).append(
                (int(m.ev_start[k]), int(m.ev_end[k]), int(m.ev_id[k])))
    out = []

    def container(options, s, e):
        return min((i for cs, ce, i in options if cs <= s and e <= ce), default=0)

    for unit, (cells, areas, src_areas) in enumerate(unit_pieces):
        for k, area, src_area in zip(cells, areas, src_areas):
            for ev in by_cell.get(int(k), ()):
                s, e = int(src.ev_start[ev]), int(src.ev_end[ev])
                lo, hi = max(s, w0), min(e, w1)
                if lo > hi:
                    continue
                qualified = bool(src.ev_qual[ev])
                own = src.state[lo:hi + 1, int(k)]
                days = joint[lo:hi + 1, unit]
                active = int((own == (PRESENT if qualified else CANDIDATE)).sum())
                concurrent = int(((own == PRESENT) & (days == J_BOTH)).sum())
                unknown, pending = int((days == J_UNKNOWN).sum()), int((days == J_PENDING).sum())
                censored = bool(src.ev_left[ev] or src.ev_right[ev] or s < w0 or e > w1)
                # contained needs full concurrency: the cell may miss the threshold on some days
                box = (container(m_by_unit.get(unit, ()), s, e)
                       if concurrent == active else 0)
                klass = (_classify(concurrent, active, censored or unknown > 0 or pending > 0,
                                   box) if qualified else PENDING_CLASS)
                out.append({
                    "side": 0, "cell": unit, "id": int(src.ev_id[ev]), "start": s, "end": e,
                    "active": active, "concurrent": concurrent, "unknown": unknown,
                    "pending": pending, "qualified": qualified, "censored": censored,
                    "n_phases": n_phases_a.get((ev, unit), 0), "class": klass,
                    "container": box if klass == CONTAINED else 0, "area": float(area),
                    "num": float(area) * concurrent, "den": float(src_area) * active,
                    "src_cell": int(k), "ev": ev})
    for ev in range(m.ev_id.size):
        unit, s, e = int(m.ev_cell[ev]), int(m.ev_start[ev]), int(m.ev_end[ev])
        lo, hi = max(s, w0), min(e, w1)
        if lo > hi:
            continue
        qualified = bool(m.ev_qual[ev])
        days = joint[lo:hi + 1, unit]
        active = int((m.state[lo:hi + 1, unit] == (PRESENT if qualified else CANDIDATE)).sum())
        concurrent, unknown = int((days == J_BOTH).sum()), int((days == J_UNKNOWN).sum())
        pending = int((days == J_PENDING).sum())
        censored = bool(m.ev_left[ev] or m.ev_right[ev] or s < w0 or e > w1)
        # contained only when one source cell feeds the target cell: with several, the other
        # side is an area aggregate of their events and the parent is covered or partial
        feeding = unit_pieces[unit][0]
        box = 0
        if concurrent == active and len(feeding) == 1:
            k = int(feeding[0])
            box = container([(int(src.ev_start[i]), int(src.ev_end[i]), int(src.ev_id[i]))
                             for i in by_cell.get(k, ()) if src.ev_qual[i]], s, e)
        klass = (_classify(concurrent, active, censored or unknown > 0 or pending > 0, box)
                 if qualified else PENDING_CLASS)
        out.append({
            "side": 1, "cell": unit, "id": int(m.ev_id[ev]), "start": s, "end": e,
            "active": active, "concurrent": concurrent, "unknown": unknown, "pending": pending,
            "qualified": qualified, "censored": censored, "n_phases": n_phases_m.get(ev, 0),
            "class": klass, "container": box if klass == CONTAINED else 0,
            "area": float(eligible[unit]), "num": float(eligible[unit]) * concurrent,
            "den": float(cell_area[unit]) * active, "src_cell": unit, "ev": ev})
    out.sort(key=lambda r: (r["side"], r["cell"], r["start"], r["id"]))
    return out


def _add_grid_blocks(ds, table: OverlapTable, masks, src_flag: np.ndarray, state_m_w: np.ndarray,
                     remapped, parents: dict, jw, window, stamps, shift: int,
                     options: tuple[float, float]) -> None:
    """Add to the result of a ``coupling_grid`` run the overlap table, the stamps of both axes,
    the unit variables, the saved fraction, the summary per SOURCE event (the union of the days of
    the units it reaches, never their sum) and the totals: binarized, exact and evaluable
    area-time (km2 and km2 day), without counting any piece twice.

    Everything comes from whole-grid arrays of the window (`state_m_w`, `jw`, the fraction) and
    per-cell sums (`remapped[0]`: exact area-time of each target cell), so the result does not
    depend on the bands of the build."""
    w0, w1 = window
    times, times_m = stamps
    theta, eps = options
    exact_cells, fraction_w = remapped  # fraction: float32, NaN on unknown days (remap_states)
    for name, var in table.dataset.data_vars.items():
        ds[name] = var.variable
    ds.attrs.update(table.dataset.attrs)
    time_dim = masks[0].grid.time_dim
    ds["time_stamp_a"] = (time_dim, times[w0:w1 + 1],
                          {"long_name": "original stamp of the atmospheric day"})
    ds["time_stamp_m"] = (time_dim, times_m[w0 + shift:w1 + shift + 1],
                          {"long_name": "original stamp of the marine day paired with each "
                                        "result row (day d + day_shift_days)"})
    first = table.first_pieces()
    tds = table.dataset
    for name, column, units in (("cell_lat", "piece_dst_lat", "degrees_north"),
                                ("cell_lon", "piece_dst_lon", "degrees_east"),
                                ("cell_area_km2", "piece_dst_area_km2", "km2"),
                                ("cell_eligible_area_km2", "piece_dst_eligible_area_km2", "km2"),
                                ("cell_coverage", "piece_dst_coverage", "1")):
        ds[name] = (CELL_DIM, np.asarray(tds[column].values)[first], {"units": units})
    for d in table.target_dims:
        ds[f"cell_{index_var(d)}"] = (CELL_DIM, np.asarray(
            tds[f"piece_dst_{index_var(d)}"].values)[first])
    eligible = np.asarray(tds["piece_dst_eligible_area_km2"].values, float)[first]
    ds["fraction_a"] = ((time_dim, CELL_DIM), fraction_w, {
        "units": "1", "long_name": "fraction of the eligible area of the target cell covered by "
                                   "the atmospheric events (confirmed), NaN on unknown days"})
    both = jw == J_BOTH
    evaluable = (jw != J_UNKNOWN) & (jw != J_PENDING)
    exact = exact_cells.sum()           # per cell first, then over cells
    ds["total_cell_days_both"] = ((), np.int64(both.sum()), {
        "units": "1", "long_name": "target cell-days in 'both' (binarized)"})
    for name, value, long_name in (
            ("total_area_days_both_binarized_km2_day", float((both.sum(axis=0) * eligible).sum()),
             "eligible area x days in 'both' (binarized)"),
            ("total_area_days_both_exact_km2_day", float(exact),
             "exact overlap area of the active atmospheric pieces over the days with the marine "
             "phenomenon present, on evaluable days"),
            ("total_area_time_evaluable_km2_day", float((evaluable.sum(axis=0) * eligible).sum()),
             "eligible area x days with both sides known and no pending candidate"),
            ("total_area_time_not_evaluable_km2_day",
             float(((~evaluable).sum(axis=0) * eligible).sum()),
             "eligible area x unknown or pending days")):
        ds[name] = ((), np.float64(value), {"units": "km2 day", "long_name": long_name})
    ds.attrs.update({
        "grid_binarization_threshold": float(theta), "grid_tolerance": float(eps),
        "grid_remapped_side": "atmospheric", "grid_target_side": "marine"})
    # the summary per SOURCE event: days of the event in 'both' of any unit it reaches, from the
    # whole-grid 'both' of the window, so an event split between bands is exact.
    # Groups by (side, id), in that order; the stable sort keeps the parent order inside a group,
    # so its head is its first parent row.
    side, ident, cell = parents["side"], parents["id"], parents["cell"]
    order = np.lexsort((ident, side))
    cut = np.flatnonzero((np.diff(side[order]) != 0) | (np.diff(ident[order]) != 0)) + 1
    bounds = np.concatenate(([0], cut, [order.size])) if order.size else np.zeros(1, np.int64)
    heads = order[bounds[:-1]]
    concurrent = np.zeros(heads.size, dtype=np.int64)
    for g_, (a_, b_) in enumerate(zip(bounds[:-1], bounds[1:])):
        h = heads[g_]
        lo = max(int(parents["start"][h]), w0) - w0
        hi = min(int(parents["end"][h]), w1) - w0
        if lo > hi:
            continue
        # the marine own flag is its state == present (see _side), on the window
        own = (src_flag[w0 + lo:w0 + hi + 1, parents["src_cell"][h]] if side[h] == 0
               else state_m_w[lo:hi + 1, cell[h]] == PRESENT)
        reached = both[lo:hi + 1][:, cell[order[a_:b_]]].any(axis=1)
        concurrent[g_] = int((own & reached).sum())
    head_side = side[heads]
    ds["source_side"] = (SOURCE_DIM, head_side.astype(np.int8), {
        "flag_values": np.arange(2, dtype=np.int8), "flag_meanings": SIDE_MEANINGS})
    ds["source_event_id"] = (SOURCE_DIM, ident[heads].astype(np.int64))
    ds["source_start"] = (SOURCE_DIM, _side_stamps(head_side, parents["start"][heads], times,
                                                   times_m, shift))
    ds["source_end"] = (SOURCE_DIM, _side_stamps(head_side, parents["end"][heads], times,
                                                 times_m, shift))
    ds["source_n_cells"] = (SOURCE_DIM, np.diff(bounds).astype(np.int64), {
        "long_name": "target cells in which the event is listed"})
    ds["source_active_days"] = (SOURCE_DIM, parents["active"][heads].astype(np.int64), {
        "units": "days", "long_name": "fraction denominator (the event, in the window)"})
    ds["source_concurrent_days"] = (SOURCE_DIM, concurrent, {
        "units": "days", "long_name": "days of the event, active in its own cell, with 'both' in "
                                      "some target cell it reaches (union, not a sum)"})
    ds["source_censored"] = (SOURCE_DIM, parents["censored"][heads].astype(bool))


def _side_stamps(side: np.ndarray, position: np.ndarray, times: np.ndarray, times_m: np.ndarray,
                 shift: int) -> np.ndarray:
    """Original stamps of event days: atmospheric positions on `times`, marine ones (on the
    shifted axis) on `times_m` at position + shift."""
    out = np.empty(side.size, dtype="datetime64[ns]")
    marine = side == 1
    out[~marine] = times[position[~marine]]
    out[marine] = times_m[position[marine] + shift]
    return out


def _grid_build(overlap: OverlapTable, masks, cats, coupling: CouplingSpec, window, stamps,
                shift: int, options: tuple[float, float], monitoring: bool,
                tile_cells: int | None) -> xr.Dataset:
    """The dataset of a ``coupling_grid`` run, built in bands of consecutive target cells (the
    units).

    The atmospheric side on its own source cells and the marine side on its grid are built once.
    Each band remaps the source states onto its units, expands the marine side to them and finds
    its phases, relations and parents; these are local to the band (units, phase numbers, marine
    event rows) and are shifted to the whole grid. Since bands are consecutive and every step is
    per unit, the window arrays, the phase order (unit, then start) and the parent order (side,
    unit, start, id) are those of a single band. The summary per source event and the totals are
    computed once at the end from whole-grid arrays."""
    mask_a, mask_m = masks
    cat_a, cat_m = cats
    w0, w1 = window
    times, times_m = stamps
    theta, tolerance = options
    basis = coupling.membership_basis
    win = slice(w0, w1 + 1)
    Tw = w1 - w0 + 1
    src_flat, dst_flat = overlap.locate(mask_a, mask_m)
    cell_of = overlap.cell_ids()
    first = overlap.first_pieces()
    n_units = int(first.size)
    in_domain = np.asarray(overlap.dataset["piece_in_domain"].values).astype(bool)
    pieces, ip, starts = _unit_pieces(overlap, cell_of, src_flat, in_domain)
    require(starts.size == n_units, "every target cell of the table needs an in-domain piece",
            InvariantError)
    side_src = _side(mask_a, cat_a, basis, mask_a.grid.spatial_dims)
    base_m = _side(mask_m, cat_m, basis, mask_m.grid.spatial_dims)
    area = np.asarray(overlap.dataset["piece_area_km2"].values, float)[ip]
    piece_src = src_flat[ip]
    eligible = unit_sums(area, starts)
    tds = overlap.dataset
    unit_area = (np.asarray(tds["piece_dst_eligible_area_km2"].values, float)[first],
                 np.asarray(tds["piece_dst_area_km2"].values, float)[first])
    unit_cells = dst_flat[first]
    by_cell: dict[int, list[int]] = {}
    for k in range(side_src.ev_id.size):
        by_cell.setdefault(int(side_src.ev_cell[k]), []).append(k)
    bounds = np.append(starts, ip.size)

    # whole-grid arrays of the window, written band by band
    state_a_w = np.empty((Tw, n_units), dtype=np.int8)
    state_m_w = np.empty((Tw, n_units), dtype=np.int8)
    jw = np.empty((Tw, n_units), dtype=np.int8)
    phase_id = np.zeros((Tw, n_units), dtype=np.int32)
    fraction_w = np.empty((Tw, n_units), dtype=np.float32)
    exact_cells = np.zeros(n_units, dtype=np.float64)
    phases: list[tuple] = []
    relations: list[dict] = []          # one dict of columns per band
    parents_by_side: tuple[list[dict], list[dict]] = ([], [])
    m_ev_id: list[np.ndarray] = []
    m_ev_start: list[np.ndarray] = []
    n_m_events = 0
    size = n_units if tile_cells is None else int(tile_cells)
    for u0 in range(0, n_units, size):
        u1 = min(u0 + size, n_units)
        p0, p1 = int(bounds[u0]), int(bounds[u1])
        # side_src.flag is side_src.state == PRESENT (see _side), so the states alone suffice
        conf, state, valid, fraction = remap_states(
            side_src.state, side_src.valid, piece_src[p0:p1], starts[u0:u1] - p0, area[p0:p1],
            eligible[u0:u1], theta - tolerance, (ABSENT, PRESENT, UNKNOWN, CANDIDATE))
        side_a = replace(side_src, state=state, flag=state == PRESENT, valid=valid,
                         domain=np.ones(u1 - u0, dtype=bool), row=np.zeros((0, 0), np.int32))
        side_m = _shift_side(_expand_side(base_m, unit_cells[u0:u1]), shift)
        joint = _joint(side_a.state, side_m.state)
        band_jw = joint[win]
        band_phases = _phases(band_jw, side_a.valid[win] & side_m.valid[win],
                              coupling.min_phase_days, monitoring)
        band_pieces = pieces[u0:u1]
        band_relations = _grid_relations(band_phases, side_src, side_m, band_pieces, coupling,
                                         w0, shift)
        band_parents = _grid_parents(side_src, side_m, joint, w0, w1, band_relations,
                                     band_pieces, (unit_area[0][u0:u1], unit_area[1][u0:u1]),
                                     by_cell)
        sea_w = side_m.state[win]
        state_a_w[:, u0:u1] = state[win]
        state_m_w[:, u0:u1] = sea_w
        jw[:, u0:u1] = band_jw
        fraction_w[:, u0:u1] = fraction[win]
        evaluable = (band_jw != J_UNKNOWN) & (band_jw != J_PENDING)
        # exact area-time per cell, summed along a contiguous row per cell: NumPy then adds the
        # days of each cell in the same order whatever the width of the band (a column sum
        # changes its order with the width)
        exact_cells[u0:u1] = np.ascontiguousarray(
            np.where(evaluable & (sea_w == PRESENT), conf[win], 0.0).T).sum(axis=1)
        del conf, state, valid, fraction, side_a, joint, evaluable
        offset = len(phases)
        for number, (cell, s, e, *rest) in enumerate(band_phases, start=offset + 1):
            phase_id[s:e + 1, u0 + cell] = number
            phases.append((u0 + cell, s, e, *rest))
        # relations and parents leave the band as NumPy columns
        rel = _columns(band_relations, {**_RELATION_KEYS, **_GRID_RELATION_KEYS})
        rel["phase"] += offset
        rel["rm"] += n_m_events
        rel["cell"] += u0
        relations.append(rel)
        par = _columns(band_parents, {**_PARENT_KEYS, **_GRID_PARENT_KEYS})
        par["cell"] += u0
        for code in (0, 1):
            keep = par["side"] == code
            parents_by_side[code].append({k: v[keep] for k, v in par.items()})
        del band_relations, band_parents, rel, par
        m_ev_id.append(side_m.ev_id)
        m_ev_start.append(side_m.ev_start)
        n_m_events += side_m.ev_id.size
    rel_keys = {**_RELATION_KEYS, **_GRID_RELATION_KEYS}
    par_keys = {**_PARENT_KEYS, **_GRID_PARENT_KEYS}
    relations_ = _concat_columns(relations, rel_keys)
    parents = _concat_columns(parents_by_side[0] + parents_by_side[1], par_keys)
    del relations, parents_by_side
    marine_events = SimpleNamespace(
        ev_id=np.concatenate(m_ev_id + [np.zeros(0, np.int64)]),
        ev_start=np.concatenate(m_ev_start + [np.zeros(0, np.int64)]))
    ds = _assemble(mask_a, (n_units,), times, w0, w1, Tw, side_src, marine_events,
                   (state_a_w, state_m_w, jw), phase_id, base_m.domain[unit_cells], phases,
                   relations_, parents, (CELL_DIM,), times_m, shift, True, True)
    _add_grid_blocks(ds, overlap, (mask_a, mask_m), side_src.flag, state_m_w,
                     (exact_cells, fraction_w), parents, jw, (w0, w1), (times, times_m), shift,
                     (theta, tolerance))
    return ds


def _classify(concurrent: int, active: int, undetermined: bool, container: int) -> int:
    if undetermined:
        return UNDETERMINED
    if concurrent == 0:
        return STAND_ALONE
    if container > 0:
        return CONTAINED
    return COVERED if concurrent == active else PARTIAL


#: columns of the relation and parent rows, with a dtype that holds every value exactly
_RELATION_KEYS = {"phase": np.int64, "ra": np.int64, "rm": np.int64, "lag": np.int64,
                  "aligned": np.int64, "in_window": bool, "uncertain": bool, "status": np.int8,
                  "from_a": np.int64, "from_m": np.int64, "pos_a": np.int8, "pos_m": np.int8}
_GRID_RELATION_KEYS = {"cell": np.int64, "area": np.float64, "concurrent": np.int64}
_PARENT_KEYS = {"side": np.int8, "cell": np.int64, "id": np.int64, "start": np.int64,
                "end": np.int64, "active": np.int64, "concurrent": np.int64, "unknown": np.int64,
                "pending": np.int64, "qualified": bool, "censored": bool, "n_phases": np.int64,
                "class": np.int8, "container": np.int64}
_GRID_PARENT_KEYS = {"area": np.float64, "num": np.float64, "den": np.float64,
                     "src_cell": np.int64}


def _columns(rows, keys: dict) -> dict:
    """Rows (a list of dicts) as NumPy columns; a dict of columns is returned as it is."""
    if isinstance(rows, dict):
        return rows
    return {k: np.fromiter((r[k] for r in rows), dtype=dt, count=len(rows))
            for k, dt in keys.items()}


def _concat_columns(parts: list[dict], keys: dict) -> dict:
    return {k: np.concatenate([p[k] for p in parts] + [np.zeros(0, dtype=dt)])
            for k, dt in keys.items()}


def _assemble(mask, shape, times, w0, w1, Tw, a, m, states, phase_id, eligible, phases, relations,
              parents, ref_dims, times_m=None, shift=0, pairs_mode=False,
              grid_mode=False) -> xr.Dataset:
    """The common dataset of a result. `states` are the window arrays (state_a, state_m, joint);
    `a` and `m` give the events (``ev_id``, ``ev_start``) the relation rows point to; relations
    and parents are lists of rows or dicts of columns."""
    g, md = mask.grid, mask.dataset
    times_m = times if times_m is None else times_m     # stamps of the marine events as saved
    full = (Tw, *shape)
    dims = (g.time_dim, *ref_dims)
    state_a_w, state_m_w, jw = states

    def coded(values, meanings, codes):
        return (dims, values.reshape(full), {"flag_values": np.array(codes, dtype=np.int8),
                                             "flag_meanings": meanings})

    ds = xr.Dataset(
        {"state_a": coded(state_a_w, STATE_MEANINGS, range(5)),
         "state_m": coded(state_m_w, STATE_MEANINGS, range(5)),
         "state_joint": coded(jw, JOINT_MEANINGS, range(7)),
         "phase_id": (dims, phase_id.reshape(full),
                      {"long_name": "concurrent phase number, 0 = no phase"})},
        coords={g.time_dim: times[w0:w1 + 1]})
    roles = (g.coords.lat, g.coords.lon, g.coords.along)
    if not pairs_mode:
        # coordinates are small: load them, so no variable of the result stays Dask-backed
        ds = ds.assign_coords({name: md[name].variable.load() for name in roles
                               if name is not None})
        # index coordinates of the spatial dimensions of A (labels such as y=10..16), no
        # realignment
        ds = ds.assign_coords({d: md[d].variable.load() for d in ref_dims if d in md.coords})
    for name, code in _COUNT_VARS.items():
        ds[name] = (ref_dims, (jw == code).sum(axis=0).reshape(shape).astype(np.int64),
                    {"units": "1", "long_name": f"days of the window, joint state {name[7:]}"})
    ds["eligible"] = (ref_dims, eligible.reshape(shape))

    def table(dim, columns_):
        for name, (values, dtype, *attrs) in columns_.items():
            ds[name] = (dim, np.asarray(values, dtype=dtype), attrs[0] if attrs else {})

    def index_columns(prefix, cells):
        if not ref_dims:
            return {}
        idx = np.unravel_index(np.asarray(cells, dtype=np.int64), shape) if len(cells) else \
            tuple(np.zeros(0, np.int64) for _ in ref_dims)
        return {f"{prefix}_{index_var(d)}": (idx[k], np.int64) for k, d in enumerate(ref_dims)}

    table(PHASE_DIM, {
        "phase_number": (range(1, len(phases) + 1), np.int32),
        "phase_start": ([times[w0 + p[1]] for p in phases], "datetime64[ns]"),
        "phase_end": ([times[w0 + p[2]] for p in phases], "datetime64[ns]"),
        "phase_duration_days": ([p[2] - p[1] + 1 for p in phases], np.int64, {"units": "days"}),
        "phase_n_missing_days": ([p[3] for p in phases], np.int64,
                                 {"long_name": "days of the phase with a side without data"}),
        "phase_left_censored": ([p[5] for p in phases], bool),
        "phase_right_censored": ([p[6] for p in phases], bool),
        "phase_status": ([p[4] for p in phases], np.int8,
                         {"flag_values": np.arange(3, dtype=np.int8),
                          "flag_meanings": PHASE_STATUS_MEANINGS}),
        **index_columns("phase", [p[0] for p in phases])})

    def pos_attrs():
        return {"flag_values": np.arange(4, dtype=np.int8), "flag_meanings": POSITION_MEANINGS}

    R = _columns(relations, {**_RELATION_KEYS, **(_GRID_RELATION_KEYS if grid_mode else {})})
    ra, rm = R["ra"], R["rm"]
    table(RELATION_DIM, {
        "relation_phase": (R["phase"], np.int32),
        "relation_event_id_a": (a.ev_id[ra], np.int64),
        "relation_event_id_m": (m.ev_id[rm], np.int64),
        "relation_start_a": (times[a.ev_start[ra]], "datetime64[ns]"),
        "relation_start_m": (times_m[m.ev_start[rm] + shift], "datetime64[ns]"),
        "relation_lag_start_days": (R["lag"], np.int64,
                                    {"units": "days", "long_name": "start_M - start_A"}),
        "relation_lag_in_window": (R["in_window"], bool),
        "relation_lag_uncertain": (R["uncertain"], bool),
        "relation_status": (R["status"], np.int8,
                            {"flag_values": np.arange(3, dtype=np.int8),
                             "flag_meanings": STATUS_MEANINGS}),
        "relation_days_from_parent_start_a": (R["from_a"], np.int64),
        "relation_days_from_parent_start_m": (R["from_m"], np.int64),
        "relation_peak_position_a": (R["pos_a"], np.int8, pos_attrs()),
        "relation_peak_position_m": (R["pos_m"], np.int8, pos_attrs()),
        **({"relation_lag_start_aligned_days": (R["aligned"], np.int64, {
            "units": "days", "long_name": "lag_start - day_shift_days (starts on the shifted "
                                          "axis)"})} if pairs_mode else {}),
        **({"relation_piece_area_km2": (R["area"], np.float64,
                                        {"units": "km2", "long_name": "area of the piece of the "
                                                                      "source event's cell"}),
            "relation_concurrent_days": (R["concurrent"], np.int64, {
                "units": "days", "long_name": "days of the phase on which the source event is "
                                              "active"}),
            "relation_area_time_km2_day": (
                R["area"] * R["concurrent"], np.float64,
                {"units": "km2 day", "long_name": "piece area x concurrent days"})}
           if grid_mode else {})})
    P = _columns(parents, {**_PARENT_KEYS, **(_GRID_PARENT_KEYS if grid_mode else {})})
    table(PARENT_DIM, {
        "parent_side": (P["side"], np.int8,
                        {"flag_values": np.arange(2, dtype=np.int8),
                         "flag_meanings": SIDE_MEANINGS}),
        "parent_event_id": (P["id"], np.int64),
        "parent_start": (_side_stamps(P["side"], P["start"], times, times_m, shift),
                         "datetime64[ns]"),
        "parent_end": (_side_stamps(P["side"], P["end"], times, times_m, shift),
                       "datetime64[ns]"),
        "parent_active_days": (P["active"], np.int64,
                               {"units": "days", "long_name": "fraction denominator"}),
        "parent_concurrent_days": (P["concurrent"], np.int64,
                                   {"units": "days", "long_name": "fraction numerator"}),
        "parent_n_unknown_days": (P["unknown"], np.int64),
        "parent_n_pending_days": (P["pending"], np.int64),
        "parent_n_phases": (P["n_phases"], np.int64),
        "parent_censored": (P["censored"], bool),
        "parent_qualified": (P["qualified"], bool),
        "parent_class": (P["class"], np.int8,
                         {"flag_values": np.arange(6, dtype=np.int8),
                          "flag_meanings": CLASS_MEANINGS}),
        "parent_container_event_id": (P["container"], np.int64,
                                      {"long_name": "event id of the single contrary parent that "
                                                    "contains it, 0 = none"}),
        **index_columns("parent", P["cell"]),
        **(_grid_parent_columns(P) if grid_mode else {})})
    return ds


def _grid_parent_columns(parents: dict) -> dict:
    """Area-time numerators and denominators of the parents of a ``coupling_grid`` result and the
    temporal and area-time fractions (NaN if their denominator is 0)."""
    def ratio(top, bottom):
        top, bottom = np.asarray(top, np.float64), np.asarray(bottom, np.float64)
        out = np.full(top.size, np.nan)
        ok = bottom > 0
        out[ok] = top[ok] / bottom[ok]      # integers below 2**53: the same rounding as int / int
        return out

    num, den = parents["num"], parents["den"]
    return {
        "parent_piece_area_km2": (parents["area"], np.float64, {
            "units": "km2", "long_name": "area of the piece of the source cell in the target "
                                         "cell (target-side parents: eligible area of the cell)"}),
        "parent_area_time_numerator_km2_day": (num, np.float64, {
            "units": "km2 day", "long_name": "piece area x concurrent days"}),
        "parent_area_time_denominator_km2_day": (den, np.float64, {
            "units": "km2 day", "long_name": "area of the parent's own cell x active days"}),
        "parent_fraction_temporal": (ratio(parents["concurrent"], parents["active"]),
                                     np.float64),
        "parent_fraction_area_time": (ratio(num, den), np.float64)}
