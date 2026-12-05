# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Thermal extremes, baselines, spatial objects and their genealogy on native grids.

The public API is exactly xhw.__all__; internal modules are private.
"""

from importlib.metadata import version as _version

from ._aggregate import aggregate_daily
from ._baseline import BaselineResult, fit_baseline
from ._catalog import EventCatalog
from ._compound import CompoundPhase, build_compound_phases
from ._compound_grid import OverlapTable, build_overlap_table
from ._compound_pairs import PairsTable, build_nearest_sea_pairs
from ._coupling import CouplingGraph, TrackedSide, build_coupling_graph
from ._detect import detect, interpolate_gaps
from ._errors import (
    CalendarNotSupportedError,
    InvariantError,
    NotSupportedError,
    SchemaError,
    UnitsError,
    ValidationError,
    XHWDataQualityWarning,
    XHWError,
    XHWSchemaWarning,
)
from ._events import build_catalog
from ._ingest import compare_objects, ingest_objects, neighbor_fraction
from ._lineage import LineageGraph, LinkPolicy, build_lineage
from ._mask import XMask
from ._objects import ObjectField, build_objects
from ._partition import partition_merges
from ._rates import in_base_rates
from ._recipe import Footprint, MinArea, RecipeStep, SpatialRecipe
from ._specs import (
    BaselineSpec,
    CellMeasure,
    CoordRoles,
    CouplingSpec,
    DailyComponent,
    DefinitionSpec,
    GridSpec,
    NativeGrid,
    ProcessingStep,
    Provenance,
    SourceRef,
    VerticalSpec,
)

__version__ = _version("xhw")

__all__ = [
    "BaselineResult",
    "BaselineSpec",
    "CalendarNotSupportedError",
    "CellMeasure",
    "CompoundPhase",
    "CoordRoles",
    "CouplingGraph",
    "CouplingSpec",
    "DailyComponent",
    "DefinitionSpec",
    "EventCatalog",
    "Footprint",
    "GridSpec",
    "InvariantError",
    "LineageGraph",
    "LinkPolicy",
    "MinArea",
    "NativeGrid",
    "NotSupportedError",
    "ObjectField",
    "OverlapTable",
    "PairsTable",
    "ProcessingStep",
    "Provenance",
    "RecipeStep",
    "SchemaError",
    "SourceRef",
    "SpatialRecipe",
    "TrackedSide",
    "UnitsError",
    "ValidationError",
    "VerticalSpec",
    "XHWDataQualityWarning",
    "XHWError",
    "XHWSchemaWarning",
    "XMask",
    "__version__",
    "aggregate_daily",
    "build_catalog",
    "build_compound_phases",
    "build_coupling_graph",
    "build_lineage",
    "build_nearest_sea_pairs",
    "build_objects",
    "build_overlap_table",
    "compare_objects",
    "detect",
    "fit_baseline",
    "in_base_rates",
    "ingest_objects",
    "interpolate_gaps",
    "neighbor_fraction",
    "partition_merges",
]
