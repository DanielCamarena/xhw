# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Frozen public API: any change here needs a conscious update and possibly an.

Incompatible ( + 0.MINOR bump): removing/renaming a class, field or method; changing a field's
type or making it required; tightening validation; changing how spec_id is computed.
"""

import dataclasses
import inspect

import xhw

EXPECTED_ALL = [
    "BaselineResult", "BaselineSpec", "CalendarNotSupportedError", "CellMeasure",
    "CompoundPhase", "CoordRoles", "CouplingGraph", "CouplingSpec", "DailyComponent",
    "DefinitionSpec",
    "EventCatalog",
    "Footprint", "GridSpec",
    "InvariantError", "LineageGraph", "LinkPolicy", "MinArea", "NativeGrid",
    "NotSupportedError", "ObjectField", "OverlapTable", "PairsTable",
    "ProcessingStep", "Provenance", "RecipeStep",
    "SchemaError", "SourceRef", "SpatialRecipe", "TrackedSide", "UnitsError", "ValidationError",
    "VerticalSpec",
    "XHWDataQualityWarning", "XHWError", "XHWSchemaWarning", "XMask", "__version__",
    "aggregate_daily", "build_catalog", "build_compound_phases", "build_coupling_graph",
    "build_lineage",
    "build_nearest_sea_pairs", "build_objects", "build_overlap_table", "compare_objects",
    "detect",
    "fit_baseline", "in_base_rates", "ingest_objects", "interpolate_gaps", "neighbor_fraction",
    "partition_merges",
]  # temporal detection additions: BaselineResult, fit_baseline, XHWDataQualityWarning,
# interpolate_gaps, detect, build_catalog. atmospheric detection additions:
# DailyComponent, aggregate_daily. atmospheric detection: in_base_rates.
# object tracking additions: Footprint, MinArea, RecipeStep, SpatialRecipe,
# ObjectField, build_objects, ingest_objects, compare_objects, neighbor_fraction.
# genealogy additions: LinkPolicy, LineageGraph, build_lineage,
# partition_merges
# compound event additions: CompoundPhase, PairsTable, OverlapTable,
# build_compound_phases, build_nearest_sea_pairs, build_overlap_table, CouplingGraph,
# TrackedSide, build_coupling_graph

# (field name, annotation, required)
EXPECTED_FIELDS = {
    "CompoundPhase": [('_dataset', 'xr.Dataset', True), ('coupling', 'CouplingSpec', True),
        ('grid_a', 'GridSpec', True), ('grid_m', 'GridSpec', True), ('definition_a',
        'DefinitionSpec', True), ('definition_m', 'DefinitionSpec', True), ('baseline_a',
        'BaselineSpec', True), ('baseline_m', 'BaselineSpec', True), ('provenance', 'Provenance',
        True), ('analysis_mode', 'str', True), ('source_mask_run_id_a', 'str', True),
        ('source_mask_run_id_m', 'str', True), ('source_catalog_run_id_a', 'str', True),
        ('source_catalog_run_id_m', 'str', True), ('window_start', 'str', True), ('window_end',
        'str', True), ('geometry_evidence', 'str', True), ('schema_version', 'str', False)],
    "CouplingGraph": [('_dataset', 'xr.Dataset', True), ('coupling', 'CouplingSpec', True),
        ('grid_a', 'GridSpec', True), ('grid_m', 'GridSpec', True), ('definition_a',
        'DefinitionSpec', True), ('definition_m', 'DefinitionSpec', True), ('baseline_a',
        'BaselineSpec', True), ('baseline_m', 'BaselineSpec', True), ('provenance', 'Provenance',
        True), ('analysis_mode', 'str', True), ('source_mask_run_id_a', 'str', True),
        ('source_mask_run_id_m', 'str', True), ('source_catalog_run_id_a', 'str', True),
        ('source_catalog_run_id_m', 'str', True), ('window_start', 'str', True), ('window_end',
        'str', True), ('schema_version', 'str', False)],
    "OverlapTable": [('_dataset', 'xr.Dataset', True)],
    "PairsTable": [('_dataset', 'xr.Dataset', True)],
    "SourceRef": [
        ("dataset_id", "str", True), ("variable", "str", True), ("accessed", "str", True),
        ("product_status", "Literal['final', 'preliminary', 'unknown']", True),
        ("version", "str | None", False), ("query", "str | None", False),
        ("checksum", "str | None", False),
    ],
    "ProcessingStep": [
        ("name", "str", True),
        ("params", "tuple[tuple[str, str | int | float | bool | None], ...]", False),
    ],
    "Provenance": [
        ("run_id", "str", True), ("created_utc", "str", True),
        ("software", "tuple[tuple[str, str], ...]", True),
        ("inputs", "tuple[SourceRef, ...]", False), ("parents", "tuple[str, ...]", False),
        ("steps", "tuple[ProcessingStep, ...]", False),
    ],
    "CoordRoles": [
        ("lat", "str | None", False), ("lon", "str | None", False),
        ("depth", "str | None", False), ("along", "str | None", False),
    ],
    "CellMeasure": [
        ("kind", "Literal['none', 'unit', 'length', 'area', 'volume']", True),
        ("var", "str | None", False), ("units", "str | None", False),
    ],
    "VerticalSpec": [
        ("coordinate", "str", True), ("thickness", "str", True),
        ("thickness_units", "str", True), ("time_dependent", "bool", True),
    ],
    "NativeGrid": [
        ("product", "str", True), ("resolution", "str", True), ("is_native", "bool", True),
        ("regridded_from", "SourceRef | None", False),
    ],
    "GridSpec": [
        ("support", "Literal['point', 'line', 'surface', 'volume']", True),
        ("topology", "Literal['none', 'transect', 'structured', 'unstructured']", True),
        ("time_dim", "str", True), ("spatial_dims", "tuple[str, ...]", True),
        ("coords", "CoordRoles", True), ("calendar", "str", True),
        ("frequency", "Literal['1D']", True), ("time_axes", "Literal['single', 'forecast']", True),
        ("periodic_x", "bool", True), ("cell_measure", "CellMeasure", True),
        ("vertical", "VerticalSpec | None", True),
        ("domain", "Literal['ocean', 'land', 'air_over_ocean', 'air_over_land']", True),
        ("domain_mask", "str", True), ("domain_fraction", "str | None", True),
        ("native", "NativeGrid", True),
    ],
    "DefinitionSpec": [
        ("profile", "str", True), ("phenomenon", "Literal['mhw', 'mcs', 'ahw']", True),
        ("variable", "str", True),
        ("combination", "Literal['single', 'and_daily']", True),  #
        ("daily_statistic", "Literal['native', 'mean', 'max', 'min']", True),
        ("day_definition", "str", True), ("tail", "Literal['upper', 'lower']", True),
        ("comparator", "Literal['>', '>=', '<', '<=']", True),
        ("threshold_kind", "Literal['percentile', 'absolute']", True),
        ("percentile", "float | None", True),
        ("absolute_threshold", "tuple[float, str] | None", True),
        ("min_duration_days", "int", True), ("max_gap_days", "int", True),
        ("join_rule", "Literal['qualify_then_join', 'join_then_qualify']", True),
        ("missing_policy", "Literal['break', 'as_non_exceedance']", True),  #
        ("season_months", "tuple[int, ...] | None", True),
        ("category_scheme", "Literal['hobday2018', 'schlegel2021'] | None", True),  #
        ("components", "tuple[DailyComponent, ...] | None", False),  #
    ],
    "DailyComponent": [
        ("variable", "str", True),
        ("daily_statistic", "Literal['native', 'mean', 'max', 'min']", True),
        ("percentile", "float", True), ("lag_days", "int", True),
    ],
    "BaselineSpec": [
        ("method", "Literal['fixed_climatology', 'shifting', 'detrended', 'stl', 'gam', 'ssa', "
                   "'state_space']", True),  #: values added (compatible)
        ("computed_on", "Literal['temperature', 'anomaly']", True),
        ("reference_period", "tuple[str, str]", True), ("source", "SourceRef", True),
        ("doy_window_days", "int | None", True), ("smoothing_window_days", "int | None", True),
        ("percentile_estimator", "str", True),
        ("leap_day_policy", "Literal['hobday_366_interp', 'calendar_doy', 'not_applicable']",
         True),
        ("min_samples", "int", True),
        ("fit_mode", "Literal['retrospective', 'causal']", True),
        ("available_until", "str | None", True),
        ("params", "tuple[tuple[str, str | int | float], ...]", False),
        ("in_base_correction", "Literal['none', 'mean_threshold', 'leave_one_year_out']",
         False),  #
    ],
    "CouplingSpec": [
        ("strategy", "Literal['event_first', 'mask_first']", True),
        ("phenomena", "tuple[str, str]", True),
        ("spatial_rule",
         "Literal['same_support', 'coupling_grid', 'coastal_pairs', 'column_projection']", True),
        ("spatial_params", "tuple[tuple[str, str | float], ...]", True),
        ("lag_window_days", "tuple[int, int]", True),
        ("membership_basis", "Literal['exceedance', 'event_membership']", True),
        ("min_phase_days", "int", True), ("matching", "Literal['many_to_many']", True),
        ("max_separation_days", "int | None", False),
    ],
    "XMask": [
        ("_dataset", "xr.Dataset", True), ("grid", "GridSpec", True),
        ("definition", "DefinitionSpec", True), ("baseline", "BaselineSpec", True),
        ("provenance", "Provenance", True), ("schema_version", "str", False),
    ],
    "BaselineResult": [
        ("_dataset", "xr.Dataset", True), ("grid", "GridSpec", True),
        ("baseline", "BaselineSpec", True), ("definition", "DefinitionSpec", True),
        ("provenance", "Provenance", True), ("schema_version", "str", False),
    ],
    "EventCatalog": [
        ("_dataset", "xr.Dataset", True), ("definition", "DefinitionSpec", True),
        ("baseline", "BaselineSpec", True), ("provenance", "Provenance", True),
        ("granularity", "str", True), ("analysis_mode", "str", True),
        ("location_dims", "tuple[str, ...]", True), ("source_mask_run_id", "str", True),
        ("window_start", "str", True), ("window_end", "str", True),
        ("schema_version", "str", False),
    ],
    "Footprint": [
        ("kind", "Literal['connectivity', 'radius', 'offsets']", True),
        ("connectivity", "int | None", False),
        ("radius_km", "float | None", False),
        ("offsets", "tuple[tuple[int, ...], ...] | None", False),
        ("vertical_gap_m", "float | None", False),
    ],
    "MinArea": [
        ("kind", "Literal['none', 'percentile', 'domain_fraction', 'absolute_km', "
                 "'absolute_km2', 'absolute_km3', 'cells']", True),
        ("value", "float | None", False),
        ("floor_km2", "float | None", False),
    ],
    "RecipeStep": [
        ("op", "Literal['persist', 'open', 'close', 'segment', 'fill_holes', 'track']", True),
        ("footprint", "Footprint | None", False),
        ("min_area", "MinArea | None", False),
        ("min_duration_days", "int | None", False),
        ("max_gap_days", "int | None", False),
        ("join_rule", "Literal['qualify_then_join', 'join_then_qualify'] | None", False),
        ("min_overlap", "float | None", False),
        # genealogy: track rules, None = object tracking behaviour
        ("link_measure",
         "Literal['overlap_smaller', 'iou', 'source_fraction', 'target_fraction'] | None", False),
        ("dominance_measure", "Literal['overlap_smaller', 'iou', 'source_fraction', "
                              "'target_fraction', 'shared'] | None", False),
        ("tie_rule", "Literal['lowest_id', 'largest_area'] | None", False),
        ("branch_rule", "Literal['inherit', 'terminate_and_create'] | None", False),
        ("max_cells", "int | None", False),
        ("max_shift_km", "float | None", False),
    ],
    "SpatialRecipe": [
        ("input_layer", "Literal['exceedance', 'event_membership']", True),
        ("steps", "tuple[RecipeStep, ...]", True),
    ],
    "LinkPolicy": [
        ("measure", "Literal['overlap_smaller', 'iou', 'source_fraction', 'target_fraction']",
         False),
        ("threshold", "float", False), ("max_gap_days", "int", False),
        ("dominance_measure", "Literal['overlap_smaller', 'iou', 'source_fraction', "
                              "'target_fraction', 'shared']", False),
        ("tie_rule", "Literal['lowest_id', 'largest_area']", False),
        ("join_rule", "Literal['join_then_qualify', 'qualify_then_join']", False),
        ("min_duration_days", "int", False), ("max_shift_km", "float", False),
    ],
    "LineageGraph": [
        ("_dataset", "xr.Dataset", True), ("grid", "GridSpec", True),
        ("policy", "LinkPolicy", True), ("analysis_mode", "str", True),
        ("merge_rule", "str", True), ("provenance", "Provenance", True),
        ("definition_id", "str", True), ("baseline_id", "str", True),
        ("source_objects_run_id", "str", True), ("source_mask_run_id", "str", True),
        ("final_after_days", "int", True), ("window_start", "str", True),
        ("window_end", "str", True), ("schema_version", "str", False),
    ],
    "ObjectField": [
        ("_dataset", "xr.Dataset", True), ("grid", "GridSpec", True),
        ("recipe", "SpatialRecipe | None", True), ("analysis_mode", "str", True),
        ("provenance", "Provenance", True), ("definition_id", "str", True),
        ("baseline_id", "str", True), ("source_mask_run_id", "str", True),
        ("origin", "str", True), ("final_after_days", "int", True),
        ("source_layer", "str", True), ("schema_version", "str", False),
    ],
}

EXPECTED_METHODS = {
    "BaselineResult": {"from_dataset", "to_dataset", "check_invariants", "expand", "dataset",
                       "baseline_id", "definition_id", "doy_mode"},
    "XMask": {"from_dataset", "to_dataset", "check_invariants", "intensity", "dataset",
                    "definition_id", "baseline_id"},
    "EventCatalog": {"from_dataset", "to_dataset", "check_invariants", "check_against",
                     "dataset", "phenomenon", "definition_id", "baseline_id"},
    "ObjectField": {"from_dataset", "to_dataset", "check_invariants", "check_against", "dataset",
                    "has_label", "has_track"},
    "CompoundPhase": {"from_dataset", "to_dataset", "check_invariants", "dataset", "pairs",
                      "overlap"},
    "CouplingGraph": {"from_dataset", "to_dataset", "check_invariants", "check_against",
                      "dataset", "edge_view", "phase_link_status"},
    "PairsTable": {"from_dataset", "to_dataset", "check_invariants", "dataset", "checksum"},
    "OverlapTable": {"from_dataset", "to_dataset", "check_invariants", "dataset", "checksum"},
    "LineageGraph": {"from_dataset", "to_dataset", "check_invariants", "check_against",
                     "dataset", "transitions", "members", "series", "maps", "node_type_names",
                     "to_event_catalog", "check_catalog"},
}


def normalize(annotation: str) -> str:
    return annotation.replace('"', "'")


def test_public_names():
    assert sorted(xhw.__all__) == sorted(EXPECTED_ALL)


def test_dataclass_fields():
    for name, expected in EXPECTED_FIELDS.items():
        cls = getattr(xhw, name)
        actual = [
            (f.name, normalize(f.type),
             f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING)
            for f in dataclasses.fields(cls)
        ]
        assert actual == expected, name


def test_container_methods():
    for name, expected in EXPECTED_METHODS.items():
        public = {m for m in vars(getattr(xhw, name)) if not m.startswith("_")}
        assert expected <= public, name


# Signatures of the public functions (canonical text of inspect.signature).
EXPECTED_SIGNATURES = {
    "aggregate_daily": "(ds: 'xr.Dataset', *, variable: 'str', statistic: 'str', "
                       "sampling: 'str', input_clock: 'str', day_definition: 'str', "
                       "time_dim: 'str' = 'time', min_samples_per_day: 'int | None' = None, "
                       "name: 'str | None' = None) -> 'xr.Dataset'",
    "build_catalog": "(mask: 'XMask', *, analysis_mode: 'str', "
                     "provenance: 'Provenance | None' = None) -> 'EventCatalog'",
    "build_compound_phases": "(ahw, mhw, coupling: 'CouplingSpec', *, window=None, provenance: "
                             "'Provenance | None' = None, pairs: 'PairsTable | None' = None, "
                             "time_matching: 'str | None' = None, on_day_definition_mismatch: "
                             "'str' = 'warn', day_shift: 'int' = 0, overlap: 'OverlapTable | None' "
                             "= None, tolerance: 'float | None' = None, tile_cells: 'int | None' = "
                             "None) -> 'CompoundPhase'",
    "build_coupling_graph": "(ahw, mhw, coupling: 'CouplingSpec', *, window=None, pairs: "
                            "'PairsTable | None' = None, overlap: 'OverlapTable | None' = None, "
                            "tolerance: 'float | None' = None, phases: 'CompoundPhase | None' = "
                            "None, provenance: 'Provenance | None' = None, time_matching: 'str | "
                            "None' = None, on_day_definition_mismatch: 'str' = 'warn', "
                            "max_working_bytes: 'int' = 4294967296, tile_cells: 'int | None' = "
                            "None) -> 'CouplingGraph'",
    "build_nearest_sea_pairs": "(ahw: 'XMask', mhw: 'XMask', *, max_distance_km: 'float', "
                               "tie_tolerance_km: 'float' = 1e-09, ties: 'str' = 'first', band_km: "
                               "'tuple[float, float] | None' = None, min_land_fraction: 'float | "
                               "None' = None) -> 'PairsTable'",
    "build_overlap_table": "(source: 'XMask', target: 'XMask', *, min_coverage: 'float | None' = "
                           "None) -> 'OverlapTable'",
    "build_lineage": "(objects: 'ObjectField', *, policy: 'LinkPolicy | None' = None, "
                     "analysis_mode: 'str | None' = None, merge_rule: 'str' = 'new_event', "
                     "field: 'xr.DataArray | None' = None, weighted: 'bool' = True, "
                     "provenance: 'Provenance | None' = None, "
                     "scratch_dir: 'str | PathLike | None' = None, "
                     "max_working_bytes: 'int | None' = None) -> 'LineageGraph'",
    "build_objects": "(mask: 'XMask', *, recipe: 'SpatialRecipe | None' = None, "
                     "analysis_mode: 'str' = 'retrospective', calibration=None, "
                     "provenance: 'Provenance | None' = None, "
                     "scratch_dir: 'str | PathLike | None' = None, "
                     "max_working_bytes: 'int | None' = None) -> 'ObjectField'",
    "compare_objects": "(a: 'ObjectField', b: 'ObjectField') -> 'xr.Dataset'",
    "detect": "(ds: 'xr.Dataset', *, variable: 'str | tuple[str, ...]', grid: 'GridSpec', "
              "definition: 'DefinitionSpec', baseline_result: 'BaselineResult', "
              "provenance: 'Provenance | None' = None) -> 'XMask'",
    "fit_baseline": "(ds: 'xr.Dataset', *, variable: 'str | tuple[str, ...]', grid: 'GridSpec', "
                    "baseline: 'BaselineSpec', definition: 'DefinitionSpec', "
                    "provenance: 'Provenance | None' = None) -> 'BaselineResult'",
    "in_base_rates": "(ds: 'xr.Dataset', *, variable: 'str | tuple[str, ...]', "
                     "grid: 'GridSpec', baseline_result: 'BaselineResult', "
                     "provenance: 'Provenance | None' = None) -> 'xr.Dataset'",
    "ingest_objects": "(labels: 'xr.DataArray', *, mask: 'XMask', kind: 'str', "
                      "source: 'SourceRef', method: 'str', source_layer: 'str' = 'exceedance', "
                      "analysis_mode: 'str' = 'retrospective', "
                      "provenance: 'Provenance | None' = None, "
                      "connectivity: 'Footprint | None' = None, "
                      "on_violation: 'str' = 'error') -> 'ObjectField'",
    "interpolate_gaps": "(ds: 'xr.Dataset', *, variable: 'str', grid: 'GridSpec', "
                        "max_days: 'int', max_filled_fraction: 'float') -> 'xr.Dataset'",
    "neighbor_fraction": "(mask: 'XMask', *, footprint: 'Footprint', "
                         "layer: 'str' = 'exceedance') -> 'xr.DataArray'",
    "partition_merges": "(objects: 'ObjectField', mask: 'XMask', *, "
                        "policy: 'LinkPolicy | None' = None, method: 'str' = 'nearest', "
                        "metric: 'str' = 'index', "
                        "provenance: 'Provenance | None' = None, "
                        "scratch_dir: 'str | PathLike | None' = None, "
                        "max_working_bytes: 'int | None' = None) -> 'ObjectField'",
}

# Fields with a default value (their repr); required fields are covered by EXPECTED_FIELDS.
EXPECTED_DEFAULTS = {
    "BaselineResult": {"schema_version": "'0.2'"},
    "BaselineSpec": {"params": "()", "in_base_correction": "'none'"},
    "CellMeasure": {"var": "None", "units": "None"},
    "CompoundPhase": {"schema_version": "'0.1'"},
    "CoordRoles": {"lat": "None", "lon": "None", "depth": "None", "along": "None"},
    "CouplingGraph": {"schema_version": "'0.1'"},
    "CouplingSpec": {"max_separation_days": "None"},
    "DefinitionSpec": {"components": "None"},
    "EventCatalog": {"schema_version": "'0.2'"},
    "Footprint": {"connectivity": "None", "radius_km": "None", "offsets": "None",
                  "vertical_gap_m": "None"},
    "LineageGraph": {"schema_version": "'0.3'"},
    "LinkPolicy": {"measure": "'overlap_smaller'", "threshold": "0.0", "max_gap_days": "0",
                   "dominance_measure": "'overlap_smaller'", "tie_rule": "'lowest_id'",
                   "join_rule": "'join_then_qualify'", "min_duration_days": "1",
                   "max_shift_km": "0.0"},
    "MinArea": {"value": "None", "floor_km2": "None"},
    "NativeGrid": {"regridded_from": "None"},
    "ObjectField": {"schema_version": "'0.2'"},
    "ProcessingStep": {"params": "()"},
    "Provenance": {"inputs": "()", "parents": "()", "steps": "()"},
    "RecipeStep": {"footprint": "None", "min_area": "None", "min_duration_days": "None",
                   "max_gap_days": "None", "join_rule": "None", "min_overlap": "None",
                   "link_measure": "None", "dominance_measure": "None", "tie_rule": "None",
                   "branch_rule": "None", "max_cells": "None",
                   "max_shift_km": "None"},
    "SourceRef": {"version": "None", "query": "None", "checksum": "None"},
    "XMask": {"schema_version": "'0.2'"},
}


def test_function_signatures():
    functions = {n for n in xhw.__all__ if inspect.isfunction(getattr(xhw, n))}
    assert functions == set(EXPECTED_SIGNATURES)
    for name, expected in EXPECTED_SIGNATURES.items():
        assert str(inspect.signature(getattr(xhw, name))) == expected, name


def test_dataclass_defaults():
    actual = {}
    for name in xhw.__all__:
        cls = getattr(xhw, name)
        if not dataclasses.is_dataclass(cls):
            continue
        defaults = {f.name: repr(f.default) for f in dataclasses.fields(cls)
                    if f.default is not dataclasses.MISSING}
        defaults.update({f.name: "factory:" + repr(f.default_factory())
                         for f in dataclasses.fields(cls)
                         if f.default_factory is not dataclasses.MISSING})
        if defaults:
            actual[name] = defaults
    assert actual == EXPECTED_DEFAULTS


def test_spatial_defaults():
    """Default minimum area: 4 grid cells."""
    area = xhw.MinArea.default()
    assert (area.kind, area.value, area.floor_km2) == ("cells", 4.0, None)
    segment = xhw.RecipeStep.segment()
    assert segment.op == "segment"
    assert segment.footprint == xhw.Footprint(kind="connectivity", connectivity=1)
    assert segment.min_area == area
    recipe = xhw.SpatialRecipe.default()
    assert recipe.input_layer == "exceedance"
    assert recipe.steps == (xhw.RecipeStep.segment(),)
    assert xhw.MinArea.none() == xhw.MinArea(kind="none")


def test_private_import_does_not_leak_into_the_namespace():
    assert not hasattr(xhw, "version")
    assert isinstance(xhw.__version__, str)


def test_the_compound_phase_names_are_the_implementation():
    """The public names are the private implementation, not wrappers."""
    from xhw import _compound, _compound_grid, _compound_pairs

    assert xhw.build_compound_phases is _compound.build_compound_phases
    assert xhw.CompoundPhase is _compound.CompoundPhase
    assert xhw.build_nearest_sea_pairs is _compound_pairs.build_nearest_sea_pairs
    assert xhw.PairsTable is _compound_pairs.PairsTable
    assert xhw.build_overlap_table is _compound_grid.build_overlap_table
    assert xhw.OverlapTable is _compound_grid.OverlapTable
    assert not hasattr(xhw, "layer_bounds")


def test_the_coupling_names_are_the_implementation():
    """The public names are the private implementation, not wrappers; the codes
    of the graph stay private (they travel as flag_values / flag_meanings)."""
    from xhw import _coupling

    assert xhw.build_coupling_graph is _coupling.build_coupling_graph
    assert xhw.CouplingGraph is _coupling.CouplingGraph
    assert xhw.TrackedSide is _coupling.TrackedSide
    assert not hasattr(xhw, "TYPE_MEANINGS")


def test_tracked_side_fields():
    """TrackedSide is a NamedTuple of the five products of a tracked side."""
    assert xhw.TrackedSide._fields == ("mask", "local", "objects", "lineage", "tracked")
    names = {k: getattr(v, "__forward_arg__", v) for k, v in
             xhw.TrackedSide.__annotations__.items()}
    assert names == {
        "mask": "XMask", "local": "EventCatalog", "objects": "ObjectField",
        "lineage": "LineageGraph", "tracked": "EventCatalog"}


# Public methods of the classes in __all__ defined in the class body (own, not inherited):
# (kind, canonical signature as text; properties have none).
EXPECTED_METHOD_SIGNATURES = {
    'BaselineResult.from_dataset': ('classmethod',
        "(cls, ds: 'xr.Dataset', *, grid: 'GridSpec | None' = None, "
        "baseline: 'BaselineSpec | None' = None, "
        "definition: 'DefinitionSpec | None' = None, "
        "provenance: 'Provenance | None' = None, "
        "copy: 'bool' = False) -> 'BaselineResult'"),
    'BaselineResult.dataset': ('property', ''),
    'BaselineResult.baseline_id': ('property', ''),
    'BaselineResult.definition_id': ('property', ''),
    'BaselineResult.doy_mode': ('property', ''),
    'BaselineResult.expand': ('method', "(self, times) -> 'xr.Dataset'"),
    'BaselineResult.to_dataset': ('method', "(self) -> 'xr.Dataset'"),
    'BaselineResult.check_invariants': ('method', "(self) -> 'None'"),
    'BaselineSpec.reference_years': ('property', ''),
    'BaselineSpec.available_before': ('method', "(self, instant: 'np.datetime64') -> 'bool'"),
    'CouplingSpec.check_catalogs': ('method', "(self, atmospheric, marine) -> 'None'"),
    'EventCatalog.from_dataset': ('classmethod',
        "(cls, ds: 'xr.Dataset', *, mask: 'XMask | None' = None, "
        "granularity: 'str | None' = None, analysis_mode: 'str | None' = None, "
        "provenance: 'Provenance | None' = None, "
        "copy: 'bool' = False) -> 'EventCatalog'"),
    'EventCatalog.dataset': ('property', ''),
    'EventCatalog.phenomenon': ('property', ''),
    'EventCatalog.definition_id': ('property', ''),
    'EventCatalog.baseline_id': ('property', ''),
    # seasons select events by intersection (compatible addition)
    'EventCatalog.select_months': ('method',
                                   "(self, months: 'tuple[int, ...]') -> 'xr.Dataset'"),
    'EventCatalog.to_dataset': ('method', "(self) -> 'xr.Dataset'"),
    'EventCatalog.check_invariants': ('method', "(self) -> 'None'"),
    'EventCatalog.check_against': ('method', "(self, mask: 'XMask') -> 'None'"),
    'Footprint.connected': ('classmethod',
        "(cls, rank: 'int' = 1, "
        "vertical_gap_m: 'float | None' = None) -> 'Footprint'"),
    'Footprint.physical_vertical': ('property', ''),
    'Footprint.disc': ('classmethod', "(cls, radius_km: 'float') -> 'Footprint'"),
    'Footprint.explicit': ('classmethod', "(cls, offsets) -> 'Footprint'"),
    'GridSpec.check': ('method', "(self, ds: 'xr.Dataset') -> 'None'"),
    'LineageGraph.from_dataset': ('classmethod',
        "(cls, ds: 'xr.Dataset', *, copy: 'bool' = False) -> 'LineageGraph'"),
    'LineageGraph.dataset': ('property', ''),
    'LineageGraph.transitions': ('method', "(self) -> 'xr.Dataset'"),
    'LineageGraph.members': ('method',
        "(self, *, spacetime_event: 'int | None' = None, "
        "branch: 'int | None' = None) -> 'np.ndarray'"),
    'LineageGraph.series': ('method',
        "(self, *, spacetime_event: 'int | None' = None, "
        "branch: 'int | None' = None) -> 'xr.Dataset'"),
    'LineageGraph.maps': ('method',
        "(self, objects: 'ObjectField', *, "
        "spacetime_event: 'int | None' = None, branch: 'int | None' = None, "
        "field: 'xr.DataArray | None' = None) -> 'xr.Dataset'"),
    'LineageGraph.to_event_catalog': ('method',
        "(self, mask, *, provenance: 'Provenance | None' = None)"),
    'LineageGraph.check_catalog': ('method', "(self, catalog) -> 'None'"),
    'LineageGraph.node_type_names': ('method', "(self) -> 'np.ndarray'"),
    'LineageGraph.to_dataset': ('method', "(self) -> 'xr.Dataset'"),
    'LineageGraph.check_invariants': ('method', "(self) -> 'None'"),
    'LineageGraph.check_against': ('method',
        "(self, objects: 'ObjectField', *, "
        "scratch_dir: 'str | PathLike | None' = None, "
        "max_working_bytes: 'int | None' = None) -> 'None'"),
    'LinkPolicy.from_track': ('classmethod', "(cls, step) -> 'LinkPolicy'"),
    'MinArea.default': ('classmethod', "(cls) -> 'MinArea'"),
    'MinArea.none': ('classmethod', "(cls) -> 'MinArea'"),
    'ObjectField.from_dataset': ('classmethod',
        "(cls, ds: 'xr.Dataset', *, copy: 'bool' = False) -> 'ObjectField'"),
    'ObjectField.dataset': ('property', ''),
    'ObjectField.has_label': ('property', ''),
    'ObjectField.has_track': ('property', ''),
    'ObjectField.to_dataset': ('method', "(self) -> 'xr.Dataset'"),
    'ObjectField.check_invariants': ('method', "(self) -> 'None'"),
    'ObjectField.check_against': ('method', "(self, mask: 'XMask') -> 'None'"),
    'Provenance.new': ('classmethod',
        "(cls, *, inputs: 'tuple[SourceRef, ...]' = (), parents: 'tuple[str, "
        "...]' = (), steps: 'tuple[ProcessingStep, ...]' = ()) -> 'Provenance'"),
    'RecipeStep.persist': ('classmethod',
        "(cls, *, min_duration_days: 'int | None' = None, "
        "max_gap_days: 'int | None' = None, "
        "join_rule: 'str | None' = None) -> 'RecipeStep'"),
    'RecipeStep.morph': ('classmethod', "(cls, op: 'str', footprint: 'Footprint') -> 'RecipeStep'"),
    'RecipeStep.segment': ('classmethod',
        "(cls, *, footprint: 'Footprint | None' = None, "
        "min_area: 'MinArea | None' = None) -> 'RecipeStep'"),
    'RecipeStep.fill_holes': ('classmethod', "(cls, *, max_cells: 'int') -> 'RecipeStep'"),
    'RecipeStep.track': ('classmethod',
        "(cls, *, min_overlap: 'float' = 0.0, max_gap_days: 'int' = 0, "
        "min_duration_days: 'int' = 1, link_measure: 'str | None' = None, "
        "dominance_measure: 'str | None' = None, "
        "tie_rule: 'str | None' = None, "
        "branch_rule: 'str | None' = None, "
        "join_rule: 'str | None' = None, max_shift_km: 'float' = 0.0) -> 'RecipeStep'"),
    'RecipeStep.rule': ('method', "(self, name: 'str') -> 'str'"),
    'SpatialRecipe.default': ('classmethod', "(cls) -> 'SpatialRecipe'"),
    'SpatialRecipe.has_segment': ('property', ''),
    'SpatialRecipe.has_track': ('property', ''),
    'XMask.from_dataset': ('classmethod',
        "(cls, ds: 'xr.Dataset', *, grid: 'GridSpec | None' = None, "
        "definition: 'DefinitionSpec | None' = None, "
        "baseline: 'BaselineSpec | None' = None, "
        "provenance: 'Provenance | None' = None, "
        "copy: 'bool' = False, "
        "input_end: 'str | np.datetime64 | None' = None) -> 'XMask'"),
    'XMask.dataset': ('property', ''),
    'XMask.definition_id': ('property', ''),
    'XMask.baseline_id': ('property', ''),
    'XMask.intensity': ('method', "(self) -> 'xr.DataArray'"),
    'XMask.to_dataset': ('method', "(self) -> 'xr.Dataset'"),
    'XMask.check_invariants': ('method', "(self) -> 'None'"),
    'CompoundPhase.check_invariants': ('method', "(self) -> 'None'"),
    'CompoundPhase.dataset': ('property', ''),
    'CompoundPhase.from_dataset': ('classmethod',
        "(cls, ds: 'xr.Dataset', *, copy: 'bool' = False) -> 'CompoundPhase'"),
    'CompoundPhase.overlap': ('property', ''),
    'CompoundPhase.pairs': ('property', ''),
    'CompoundPhase.to_dataset': ('method', "(self) -> 'xr.Dataset'"),
    'CouplingGraph.check_against': ('method',
        "(self, ahw, mhw, *, pairs: 'PairsTable | None' = None, overlap: 'OverlapTable | None' "
        "= None, phases: 'CompoundPhase | None' = None, max_working_bytes: 'int' = 4294967296, "
        "tile_cells: 'int | None' = None) -> 'None'"),
    'CouplingGraph.check_invariants': ('method', "(self) -> 'None'"),
    'CouplingGraph.dataset': ('property', ''),
    'CouplingGraph.edge_view': ('method', "(self, edge_number: 'int') -> 'xr.Dataset'"),
    'CouplingGraph.from_dataset': ('classmethod',
        "(cls, ds: 'xr.Dataset', *, copy: 'bool' = False) -> 'CouplingGraph'"),
    'CouplingGraph.phase_link_status': ('property', ''),
    'CouplingGraph.to_dataset': ('method', "(self) -> 'xr.Dataset'"),
    'OverlapTable.cell_ids': ('method', "(self) -> 'np.ndarray'"),
    'OverlapTable.check_invariants': ('method', "(self) -> 'None'"),
    'OverlapTable.checksum': ('property', ''),
    'OverlapTable.dataset': ('property', ''),
    'OverlapTable.first_pieces': ('method', "(self) -> 'np.ndarray'"),
    'OverlapTable.from_dataset': ('classmethod', "(cls, ds: 'xr.Dataset') -> 'OverlapTable'"),
    'OverlapTable.locate': ('method',
        "(self, source: 'XMask', target: 'XMask') -> 'tuple[np.ndarray, np.ndarray]'"),
    'OverlapTable.min_coverage': ('property', ''),
    'OverlapTable.n_cells': ('property', ''),
    'OverlapTable.n_pieces': ('property', ''),
    'OverlapTable.source_dims': ('property', ''),
    'OverlapTable.target_dims': ('property', ''),
    'OverlapTable.to_dataset': ('method', "(self) -> 'xr.Dataset'"),
    'PairsTable.cell_keys': ('method', "(self) -> 'tuple[np.ndarray, np.ndarray]'"),
    'PairsTable.check_invariants': ('method', "(self) -> 'None'"),
    'PairsTable.checksum': ('property', ''),
    'PairsTable.dataset': ('property', ''),
    'PairsTable.from_dataset': ('classmethod', "(cls, ds: 'xr.Dataset') -> 'PairsTable'"),
    'PairsTable.land_dims': ('property', ''),
    'PairsTable.locate': ('method',
        "(self, ahw: 'XMask', mhw: 'XMask') -> 'tuple[np.ndarray, np.ndarray]'"),
    'PairsTable.max_distance_km': ('property', ''),
    'PairsTable.n_pairs': ('property', ''),
    'PairsTable.sea_dims': ('property', ''),
    'PairsTable.to_dataset': ('method', "(self) -> 'xr.Dataset'"),
}


def method_snapshot():
    actual = {}
    for name in xhw.__all__:
        cls = getattr(xhw, name)
        if not inspect.isclass(cls):
            continue
        for member, value in vars(cls).items():
            if member.startswith("_"):
                continue
            if isinstance(value, property):
                actual[f"{name}.{member}"] = ("property", "")
                continue
            kind = ("classmethod" if isinstance(value, classmethod)
                    else "staticmethod" if isinstance(value, staticmethod) else "method")
            func = value if kind == "method" else value.__func__
            if callable(func):
                actual[f"{name}.{member}"] = (kind, str(inspect.signature(func)))
    return actual


def test_method_signatures():
    assert method_snapshot() == EXPECTED_METHOD_SIGNATURES
