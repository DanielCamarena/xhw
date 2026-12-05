# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Overlap table for the ``coupling_grid``
spatial rule.

Two *different* regular latitude-longitude grids are compared by exact overlap of areas, never
by regridding temperatures: the table lists the intersections between the cells of the *source*
grid (the remapped side, the atmospheric one in case B) and the cells of the *target* grid (the
marine one), one row per piece (source cell, target cell) with a positive area. The result of
the phase computation lives on the target cells (``build_compound_phases`` with ``coupling_grid``).

Geometry: coordinates must be 1-D ``lat`` and ``lon`` along two different spatial
dimensions, equally spaced (tolerance 1e-6 degrees); the cell edges are the centre +- half a step,
or the CF ``bounds`` variable when the coordinate declares one. The area of a latitude-longitude
rectangle is exact, ``R^2 * dlon * (sin lat1 - sin lat0)`` with ``R = 6371 km``, and the
intersection of two such rectangles is another one, so no geometry library is needed. Longitudes
of the two grids must share one convention (-180..180 or 0..360) and no cell may cross the
antimeridian: anything else is an error, nothing is converted silently. The declared
``cell_measure`` is stored next to the geometric area but never used for the pieces.

The table keeps, for every target cell it contains, *all* its pieces, those of source cells
inside the source domain mask (``piece_in_domain = 1``) and the others, so the sum of the
pieces of a cell is its area (inside the extent of the source grid). The eligible area ``E_j`` of
a target cell is the sum of its in-domain pieces and its coverage is ``E_j / area_j``. Target
cells outside their own domain mask or with no in-domain piece are not in the table; a minimum
coverage ``min_coverage`` (default: any coverage above 0) is a declared parameter.

The table is a saved object with a deterministic sha256 checksum over its parameters (attributes)
and its geometric columns. The integer index columns are *not* in the checksum: the same
geometry gives the same checksum if a latitude axis is stored in the opposite order or the
spatial dimensions are transposed (the dimension names are attributes, not in the checksum).
``OverlapTable.locate`` checks the stored indices against the coordinates of the masks. Rows are
ordered by (target latitude, target longitude, source
latitude, source longitude), which makes the table independent of the memory layout.

Memory and cost: the construction holds O(pieces) arrays (about four per target cell) and builds
two latitude-by-latitude and longitude-by-longitude overlap matrices of
``n_target x n_source`` per axis; nothing here is Dask-backed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import xarray as xr

from ._catalog import index_var
from ._errors import InvariantError, SchemaError
from ._mask import XMask, read_only
from ._morph import EARTH_RADIUS_KM
from ._schema import (
    SCHEMA_VERSIONS,
    check_schema_version,
    check_serializable_attrs,
    is_number,
    require,
)

PIECE_DIM = "piece"
RULE = "fractional_coverage_overlap"
CHECKSUM_ATTR = "grid_checksum"
#: schema version of the table, outside the checksum
SCHEMA_VERSION_ATTR = "grid_schema_version"
#: tolerance (degrees) on the uniformity of an axis and when comparing stored coordinates
STEP_TOLERANCE = 1e-6
#: overlaps of a latitude or longitude interval shorter than this (degrees) are floating point
#: noise of touching edges, not a piece (relative to a 0.25 degree cell it is 4e-10)
SLIVER_DEGREES = 1e-10
#: relative tolerance of the area conservation and of the coverage
REL_TOL = 1e-9
_FLOAT_COLUMNS = ("piece_src_lat", "piece_src_lon", "piece_dst_lat", "piece_dst_lon",
                  "piece_area_km2", "piece_src_area_km2", "piece_dst_area_km2",
                  "piece_dst_eligible_area_km2", "piece_dst_coverage", "piece_src_cell_measure",
                  "piece_dst_cell_measure")
_ATTRS = ("grid_rule", "grid_earth_radius_km", "grid_min_coverage", "grid_source_dims",
          "grid_target_dims", "grid_source_extent")


def _names(source_dims: tuple[str, ...], target_dims: tuple[str, ...]):
    """(index columns, other integer columns, float columns) of a table."""
    index = ([f"piece_src_{index_var(d)}" for d in source_dims]
             + [f"piece_dst_{index_var(d)}" for d in target_dims])
    return index, ["piece_id", "piece_in_domain"], list(_FLOAT_COLUMNS)


def _attr_text(value) -> str:
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def table_checksum(ds: xr.Dataset) -> str:
    """``sha256:<hex>`` of the content of an overlap table: its parameters (attributes) and its
    geometric columns (not the index columns, see the module docstring), in a fixed order, as
    little-endian int64 / float64 (NaN written canonically)."""
    digest = hashlib.sha256()
    for key in sorted(set(_ATTRS) - {"grid_source_dims", "grid_target_dims"}):
        digest.update(f"{key}={_attr_text(ds.attrs[key])}\n".encode())
    _, ints, floats = _names((), ())
    for name in (*ints, *floats):
        values = np.asarray(ds[name].values).astype("<f8" if name in floats else "<i8")
        if name in floats:
            values = np.where(np.isnan(values), np.nan, values)
        digest.update(f"{name}:{values.dtype.str}:{values.shape}\n".encode())
        digest.update(np.ascontiguousarray(values).tobytes())
    return "sha256:" + digest.hexdigest()


# --- geometry ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Axis:
    centre: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    dim: str


def _axis(ds: xr.Dataset, name: str, spatial_dims: tuple[str, ...], label: str) -> _Axis:
    var = ds[name]
    require(var.ndim == 1 and var.dims[0] in spatial_dims,
            f"{label}: coupling_grid needs 1-D latitude and longitude coordinates along the "
            "spatial dimensions (regular latitude-longitude grids only); "
            f"{name!r} has dims {var.dims}. Curvilinear grids are unsupported.")
    values = np.asarray(var.values, dtype=float)
    n = values.size
    require(bool(np.all(np.isfinite(values))), f"{label}: {name!r} has non-finite values")
    step = (values[-1] - values[0]) / (n - 1) if n >= 2 else 0.0
    if n >= 2:
        require(step != 0.0 and bool(np.all(np.abs(np.diff(values) - step) <= STEP_TOLERANCE)),
                f"{label}: the {name!r} centres are not equally spaced (tolerance "
                f"{STEP_TOLERANCE} degrees); regular latitude-longitude grids only")
    bounds = var.attrs.get("bounds")
    if bounds is not None and bounds in ds.variables:
        raw = np.asarray(ds[bounds].transpose(var.dims[0], ...).values, dtype=float)
        require(raw.shape == (n, 2) and bool(np.all(np.isfinite(raw))),
                f"{label}: the bounds variable {bounds!r} must be finite with shape (n, 2)")
        lo, hi = raw.min(axis=1), raw.max(axis=1)
    else:
        require(n >= 2, f"{label}: the {name!r} axis has one cell and no CF bounds: its cell "
                "size is unknown; declare the bounds attribute")
        half = abs(step) / 2.0
        lo, hi = values - half, values + half
    require(bool(np.all(hi > lo)), f"{label}: {name!r} cells have no positive width")
    return _Axis(values, lo, hi, var.dims[0])


def _convention(lon: _Axis, label: str) -> str:
    low, high = float(lon.lo.min()), float(lon.hi.max())
    require(low >= -180.0 - 1e-9 and high <= 360.0 + 1e-9
            and not (low < -1e-9 and high > 180.0 + 1e-9),
            f"{label}: the longitude cells span {low}..{high}: they cross the antimeridian or "
            "mix the -180..180 and 0..360 conventions; nothing is converted or wrapped")
    return "-180..180" if low < -1e-9 else "0..360" if high > 180.0 + 1e-9 else "either"


@dataclass(frozen=True)
class _Geometry:
    """Cells of a mask: both axes, domain (lat, lon order), cell measure and dimension names."""

    lat: _Axis
    lon: _Axis
    domain: np.ndarray
    measure: np.ndarray | None
    spatial_dims: tuple[str, ...]
    shape: tuple[int, ...]
    convention: str

    def area(self) -> np.ndarray:
        """Geometric area (km2) of every cell, ``(lat, lon)`` order."""
        return _rect_area(self.lat.lo[:, None], self.lat.hi[:, None],
                          self.lon.lo[None, :], self.lon.hi[None, :])

    def index(self, flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(lat index, lon index) of flat cells in C order over the spatial dimensions."""
        idx = np.unravel_index(flat, self.shape)
        by_dim = dict(zip(self.spatial_dims, idx, strict=True))
        return by_dim[self.lat.dim], by_dim[self.lon.dim]


def _rect_area(lat0, lat1, lon0, lon1):
    """Area (km2) of latitude-longitude rectangles on the sphere (degrees in)."""
    return (EARTH_RADIUS_KM ** 2 * np.radians(lon1 - lon0)
            * (np.sin(np.radians(lat1)) - np.sin(np.radians(lat0))))


def _geometry(mask: XMask, label: str) -> _Geometry:
    require(isinstance(mask, XMask), f"{label} must be an XMask")
    g, ds = mask.grid, mask.dataset
    # For a volume, the horizontal grid cells are the columns and a
    # column is inside the domain if any of its layers is
    volume = g.support == "volume"
    spatial = g.spatial_dims[1:] if volume else g.spatial_dims
    require(len(spatial) == 2 and g.coords.lat is not None and g.coords.lon is not None,
            f"{label}: coupling_grid needs a gridded mask with two horizontal dimensions and "
            "latitude and longitude coordinates (regular latitude-longitude grids only)")
    lat = _axis(ds, g.coords.lat, spatial, label)
    lon = _axis(ds, g.coords.lon, spatial, label)
    require(lat.dim != lon.dim, f"{label}: latitude and longitude must run along different "
            "spatial dimensions (regular latitude-longitude grids only)")
    require(float(lat.lo.min()) >= -90.0 - 1e-9 and float(lat.hi.max()) <= 90.0 + 1e-9,
            f"{label}: latitude cells outside -90..90")
    convention = _convention(lon, label)
    dom = ds[g.domain_mask]
    require(set(dom.dims) == set(g.spatial_dims),
            f"{label}: the domain mask must be defined over the spatial dimensions")
    if volume:
        dom = dom.any(g.spatial_dims[0])
    domain = np.asarray(dom.transpose(lat.dim, lon.dim).values, bool)
    measure = None
    if g.cell_measure.kind == "area":
        area = ds[g.cell_measure.var]
        require(set(area.dims) == set(spatial),
                f"{label}: the area cell measure must be over the two horizontal dimensions")
        measure = np.asarray(area.transpose(lat.dim, lon.dim).values, float)
    shape = tuple(int(ds.sizes[d]) for d in spatial)
    return _Geometry(lat, lon, domain, measure, spatial, shape, convention)


def _check_conventions(source: _Geometry, target: _Geometry) -> None:
    require({source.convention, target.convention} != {"-180..180", "0..360"},
            f"the longitude convention differs ({source.convention} in the source, "
            f"{target.convention} in the target): nothing is converted silently")


def _overlaps(t_lo, t_hi, s_lo, s_hi):
    """Pairs (target i, source j) of intervals with a positive overlap, and the overlap ends."""
    lo = np.maximum(t_lo[:, None], s_lo[None, :])
    hi = np.minimum(t_hi[:, None], s_hi[None, :])
    it, js = np.nonzero(hi - lo > SLIVER_DEGREES)
    return it, js, lo[it, js], hi[it, js]


def _extent_text(g: _Geometry) -> str:
    return " ".join(repr(float(v)) for v in (g.lat.lo.min(), g.lat.hi.max(), g.lon.lo.min(),
                                             g.lon.hi.max()))


# --- the table -----------------------------------------------------------------------------------


def read_version(table: xr.Dataset, attrs: dict) -> str:
    """Schema version of an overlap table being read. A declared version (any value
    of the attribute, even an empty one) follows the schema reading policy (another MAJOR:
    error; a newer MINOR: warning). For an unversioned table, load all columns and verify
    the checksum before reading it as schema 0.1."""
    if SCHEMA_VERSION_ATTR not in attrs:
        require(table_checksum(table) == table.attrs[CHECKSUM_ATTR],
                "the overlap table has no grid_schema_version and its checksum does not match its "
                "content: it cannot be read as an unversioned table", SchemaError)
        return SCHEMA_VERSIONS["OverlapTable"]
    found = str(attrs[SCHEMA_VERSION_ATTR])
    check_schema_version("OverlapTable", found)
    return found


@dataclass(frozen=True, eq=False)
class OverlapTable:
    """Saved table of overlaps between two regular grids, one row per piece (source cell, target
    cell), along dimension ``piece``.

    Columns: ``piece_id`` (0-based, equal to the position), ``piece_in_domain`` (the source cell
    is inside the domain mask of its grid), the indices (``piece_src_index_<dim>``,
    ``piece_dst_index_<dim>``) and centre coordinates (``*_lat``, ``*_lon``) of both cells,
    ``piece_area_km2`` (exact intersection), ``piece_src_area_km2`` / ``piece_dst_area_km2`` (the
    geometric areas of the two cells), ``piece_dst_eligible_area_km2`` (E_j, the in-domain pieces
    of the target cell), ``piece_dst_coverage`` (E_j / area) and the declared cell measures of
    both cells (NaN without an area measure; informative only). The rule and its parameters are
    attributes ``grid_*``; ``grid_checksum`` is the deterministic checksum of the content.
    Build one with `build_overlap_table`.
    """

    _dataset: xr.Dataset

    @classmethod
    def from_dataset(cls, ds: xr.Dataset) -> OverlapTable:
        """Read the table out of a dataset (also of a CompoundPhase dataset). Structure and
        schema version only: the content rules, including the checksum, are those of
        `check_invariants`. A table without ``grid_schema_version`` is
        the exception: its checksum is verified here, which loads all its columns."""
        require(isinstance(ds, xr.Dataset), "expected an xarray.Dataset")
        for name in (*_ATTRS, CHECKSUM_ATTR):
            require(name in ds.attrs, f"grid attribute {name!r} is missing", SchemaError)
        source_dims = tuple(str(ds.attrs["grid_source_dims"]).split())
        target_dims = tuple(str(ds.attrs["grid_target_dims"]).split())
        index, ints, floats = _names(source_dims, target_dims)
        for name in (*index, *ints, *floats):
            require(name in ds.data_vars and ds[name].dims == (PIECE_DIM,),
                    f"grid column {name!r} is missing or not along {PIECE_DIM!r}", SchemaError)
            kind = "f" if name in floats else "i"
            require(ds[name].dtype.kind == kind and ds[name].dtype.itemsize == 8,
                    f"grid column {name!r} must be {'float64' if kind == 'f' else 'int64'}",
                    SchemaError)
        table = xr.Dataset({name: ds[name].variable for name in (*index, *ints, *floats)})
        table.attrs = {k: ds.attrs[k] for k in (*_ATTRS, CHECKSUM_ATTR)}
        table.attrs[SCHEMA_VERSION_ATTR] = read_version(table, ds.attrs)
        check_serializable_attrs("overlap table", table.attrs)
        return cls(read_only(table))

    @property
    def dataset(self) -> xr.Dataset:
        return self._dataset.copy(deep=False)

    def to_dataset(self) -> xr.Dataset:
        return self._dataset.copy(deep=True)

    @property
    def checksum(self) -> str:
        return str(self._dataset.attrs[CHECKSUM_ATTR])

    @property
    def n_pieces(self) -> int:
        return int(self._dataset.sizes[PIECE_DIM])

    @property
    def source_dims(self) -> tuple[str, ...]:
        return tuple(str(self._dataset.attrs["grid_source_dims"]).split())

    @property
    def target_dims(self) -> tuple[str, ...]:
        return tuple(str(self._dataset.attrs["grid_target_dims"]).split())

    @property
    def min_coverage(self) -> float | None:
        text = str(self._dataset.attrs["grid_min_coverage"])
        return None if text == "none" else float(text)

    def _index_rows(self, kind: str) -> np.ndarray:
        dims = self.source_dims if kind == "src" else self.target_dims
        cols = [np.asarray(self._dataset[f"piece_{kind}_{index_var(d)}"].values) for d in dims]
        return np.stack(cols, axis=1) if self.n_pieces else np.zeros((0, len(dims)), np.int64)

    def cell_ids(self) -> np.ndarray:
        """Dense id (0..n_cells-1) of the target cell of every piece. The pieces of a cell are
        contiguous (checked by `check_invariants`) and the cells run in (latitude, longitude)
        order, which is the order of the units of a result."""
        rows = self._index_rows("dst")
        if rows.shape[0] == 0:
            return np.zeros(0, np.int64)
        new = np.concatenate(([False], np.any(rows[1:] != rows[:-1], axis=1)))
        return np.cumsum(new).astype(np.int64)

    @property
    def n_cells(self) -> int:
        ids = self.cell_ids()
        return int(ids[-1]) + 1 if ids.size else 0

    def first_pieces(self) -> np.ndarray:
        """Position of the first piece of every target cell."""
        ids = self.cell_ids()
        return (np.concatenate(([0], np.flatnonzero(np.diff(ids)) + 1)).astype(np.int64)
                if ids.size else ids)

    def locate(self, source: XMask, target: XMask) -> tuple[np.ndarray, np.ndarray]:
        """Flat indices (C order over the spatial dimensions of each mask) of the source and the
        target cell of every piece. Rejects a table that does not belong to those grids: other
        dimensions, indices out of range, centres, areas or domain flags that differ from the
        masks, a target cell outside its domain mask, or pieces that do not add up to the part of
        the cell inside the extent of the source grid (area conservation)."""
        geo = {"src": _geometry(source, "source"), "dst": _geometry(target, "target")}
        _check_conventions(geo["src"], geo["dst"])
        dims = {"src": self.source_dims, "dst": self.target_dims}
        flat = {}
        for kind, label in (("src", "source"), ("dst", "target")):
            g = geo[kind]
            require(dims[kind] == g.spatial_dims,
                    f"the overlap table was built on {label} dims {dims[kind]}, the mask has "
                    f"{g.spatial_dims}")
            rows = self._index_rows(kind)
            require(bool(np.all((rows >= 0) & (rows < np.asarray(g.shape)[None, :]))),
                    f"a {label} cell index of the overlap table is outside the mask grid")
            flat[kind] = (np.ravel_multi_index(tuple(rows.T), g.shape) if rows.shape[0]
                          else np.zeros(0, np.int64)).astype(np.int64)
            i, j = g.index(flat[kind])
            for role, stored, expected in (
                    ("lat", self._dataset[f"piece_{kind}_lat"].values, g.lat.centre[i]),
                    ("lon", self._dataset[f"piece_{kind}_lon"].values, g.lon.centre[j])):
                require(bool(np.all(np.abs(np.asarray(stored, float) - expected)
                                    <= STEP_TOLERANCE)),
                        f"the {label} {role} of the overlap table differs from the mask "
                        f"(tolerance {STEP_TOLERANCE}): the table belongs to other grids")
            area = g.area()[i, j]
            stored_area = np.asarray(self._dataset[f"piece_{kind}_area_km2"].values, float)
            require(bool(np.all(np.abs(stored_area - area) <= REL_TOL * area)),
                    f"the {label} cell areas of the overlap table differ from the mask cells: "
                    "the table belongs to other grids")
            if kind == "dst":
                require(bool(np.all(g.domain[i, j])),
                        "a target cell of the overlap table is outside the domain mask of its "
                        "phenomenon")
            else:
                stored = np.asarray(self._dataset["piece_in_domain"].values).astype(bool)
                require(bool(np.all(stored == g.domain[i, j])),
                        "the in-domain flags of the overlap table differ from the source "
                        "domain mask: the table belongs to other grids")
        self._check_conservation(geo["src"], geo["dst"], flat["dst"])
        return flat["src"], flat["dst"]

    def _check_conservation(self, src: _Geometry, dst: _Geometry, dst_flat: np.ndarray) -> None:
        """The pieces of every target cell add up to the cell intersected with the source extent."""
        first = self.first_pieces()
        if first.size == 0:
            return
        i, j = dst.index(dst_flat[first])
        lat_lo = np.maximum(dst.lat.lo[i], src.lat.lo.min())
        lat_hi = np.minimum(dst.lat.hi[i], src.lat.hi.max())
        lon_lo = np.maximum(dst.lon.lo[j], src.lon.lo.min())
        lon_hi = np.minimum(dst.lon.hi[j], src.lon.hi.max())
        inside = _rect_area(lat_lo, np.maximum(lat_hi, lat_lo), lon_lo, np.maximum(lon_hi, lon_lo))
        area = np.asarray(self._dataset["piece_area_km2"].values, float)
        total = np.add.reduceat(area, first)
        require(bool(np.all(np.abs(total - inside) <= REL_TOL * np.maximum(inside, 1e-30))),
                "the pieces of a target cell do not add up to its intersection with the source "
                "grid (area conservation): the table belongs to other grids")

    def _problems(self) -> list[str]:
        ds = self._dataset
        attrs = ds.attrs
        problems: list[str] = []
        n = self.n_pieces

        def check(ok, message):
            if not bool(np.all(ok)):
                problems.append(message)

        def column(name):
            return np.asarray(ds[name].values)

        check(table_checksum(ds) == attrs[CHECKSUM_ATTR], "grid checksum != the table content")
        check(attrs["grid_rule"] == RULE and float(attrs["grid_earth_radius_km"])
              == EARTH_RADIUS_KM, "grid rule parameters are not those of the overlap rule")
        check(column("piece_id") == np.arange(n), "piece_id != the piece position")
        area, src_area = column("piece_area_km2"), column("piece_src_area_km2")
        dst_area, eligible = column("piece_dst_area_km2"), column("piece_dst_eligible_area_km2")
        coverage = column("piece_dst_coverage")
        check((area > 0) & (src_area > 0) & (dst_area > 0) & (eligible > 0),
              "areas must be positive")
        check(area <= np.minimum(src_area, dst_area) * (1 + REL_TOL),
              "a piece is larger than its source or target cell")
        check((coverage > 0) & (coverage <= 1.0), "coverage outside (0, 1]")
        in_domain = column("piece_in_domain")
        check(np.isin(in_domain, (0, 1)), "piece_in_domain must be 0 or 1")
        rows = np.concatenate((self._index_rows("src"), self._index_rows("dst")), axis=1)
        check(np.unique(rows, axis=0).shape[0] == n if n else True, "duplicate pieces")
        if n == 0:
            return problems
        ids = self.cell_ids()
        dst_rows = self._index_rows("dst")
        check(np.unique(dst_rows, axis=0).shape[0] == ids[-1] + 1,
              "the pieces of a target cell are not contiguous")
        first = self.first_pieces()
        lat, lon = column("piece_dst_lat"), column("piece_dst_lon")
        order = np.lexsort((column("piece_src_lon"), column("piece_src_lat"), lon, lat))
        check(order == np.arange(n),
              "pieces not ordered by (target lat, target lon, source lat, source lon)")
        check(np.abs(np.add.reduceat(area * in_domain, first) - eligible[first])
              <= REL_TOL * eligible[first],
              "eligible area != the sum of the in-domain pieces of the cell")
        check(np.abs(eligible - np.repeat(eligible[first], np.diff(np.append(first, n))))
              <= 0, "eligible area not constant along a target cell")
        check(np.abs(coverage[first] - np.minimum(eligible[first] / dst_area[first], 1.0))
              <= REL_TOL, "coverage != eligible area / cell area")
        total = np.add.reduceat(area, first)
        check(total <= dst_area[first] * (1 + REL_TOL), "the pieces of a cell exceed its area")
        text = str(attrs["grid_min_coverage"])
        if text != "none":
            check(coverage[first] >= float(text) * (1 - REL_TOL), "coverage below min_coverage")
        return problems

    def check_invariants(self) -> None:
        """Checksum, positive areas, duplicates, ordering, eligible area, coverage and the upper
        bound of the area conservation (the equality with the intersection of the extents is
        checked by `locate`, which has the grids)."""
        problems = self._problems()
        if problems:
            raise InvariantError("; ".join(dict.fromkeys(problems)))


# --- construction --------------------------------------------------------------------------------


def build_overlap_table(source: XMask, target: XMask, *,
                        min_coverage: float | None = None) -> OverlapTable:
    """Overlap of the cells of `source` (the remapped side) with those of `target` (the grid on
    which the result lives).

    Both masks are gridded with two spatial dimensions and 1-D equally spaced ``lat`` and ``lon``
    coordinates (or CF bounds); only their grids and domain masks are read. A piece is the
    intersection of a source cell with a target cell (area > 0, exact on the sphere with
    R = 6371 km). The table holds the target cells inside their domain mask with at least one
    in-domain source piece and, if `min_coverage` (in (0, 1]) is given, an eligible-area coverage
    ``E_j / area_j`` of at least that (a cell is *fully covered* with ``min_coverage=1``, up to a
    relative 1e-9). Raises if the grids are not regular latitude-longitude grids, mix longitude
    conventions or share no eligible cell. Builds O(pieces) arrays in memory.
    """
    if min_coverage is not None:
        require(is_number(min_coverage) and 0.0 < min_coverage <= 1.0,
                "min_coverage must be in (0, 1]")
    src, dst = _geometry(source, "source"), _geometry(target, "target")
    _check_conventions(src, dst)
    lat_t, lat_s, lat_lo, lat_hi = _overlaps(dst.lat.lo, dst.lat.hi, src.lat.lo, src.lat.hi)
    lon_t, lon_s, lon_lo, lon_hi = _overlaps(dst.lon.lo, dst.lon.hi, src.lon.lo, src.lon.hi)
    d_sin = np.sin(np.radians(lat_hi)) - np.sin(np.radians(lat_lo))
    d_lon = np.radians(lon_hi - lon_lo)
    n_lat, n_lon = lat_t.size, lon_t.size
    dst_i, src_i = np.repeat(lat_t, n_lon), np.repeat(lat_s, n_lon)
    dst_j, src_j = np.tile(lon_t, n_lat), np.tile(lon_s, n_lat)
    area = EARTH_RADIUS_KM ** 2 * np.repeat(d_sin, n_lon) * np.tile(d_lon, n_lat)
    keep = dst.domain[dst_i, dst_j]
    dst_i, src_i, dst_j, src_j, area = (a[keep] for a in (dst_i, src_i, dst_j, src_j, area))
    order = np.lexsort((src.lon.centre[src_j], src.lat.centre[src_i],
                        dst.lon.centre[dst_j], dst.lat.centre[dst_i]))
    dst_i, src_i, dst_j, src_j, area = (a[order] for a in (dst_i, src_i, dst_j, src_j, area))
    require(area.size > 0, "the two grids share no cell inside the target domain mask")
    in_domain = src.domain[src_i, src_j]
    new = np.concatenate(([True], (dst_i[1:] != dst_i[:-1]) | (dst_j[1:] != dst_j[:-1])))
    first = np.flatnonzero(new)
    counts = np.diff(np.append(first, area.size))
    eligible = np.add.reduceat(area * in_domain, first)
    cell_area = dst.area()[dst_i[first], dst_j[first]]
    ratio = eligible / cell_area
    require(bool(np.all(ratio <= 1.0 + REL_TOL)),
            "the pieces of a target cell exceed its area: the geometry is inconsistent")
    coverage = np.minimum(ratio, 1.0)
    selected = eligible > 0
    if min_coverage is not None:
        selected &= coverage >= float(min_coverage) * (1.0 - REL_TOL)
    require(bool(selected.any()),
            "no target cell has an in-domain source cell under it"
            + ("" if min_coverage is None else f" with coverage >= {min_coverage}"))
    rows = np.repeat(selected, counts)
    dst_i, src_i, dst_j, src_j, area, in_domain = (
        a[rows] for a in (dst_i, src_i, dst_j, src_j, area, in_domain))
    n = area.size
    per = np.repeat(np.arange(selected.sum()), counts[selected])
    data: dict[str, tuple] = {"piece_id": (PIECE_DIM, np.arange(n, dtype=np.int64)),
                              "piece_in_domain": (PIECE_DIM, in_domain.astype(np.int64))}
    for kind, g, (ii, jj) in (("src", src, (src_i, src_j)), ("dst", dst, (dst_i, dst_j))):
        for d in g.spatial_dims:
            data[f"piece_{kind}_{index_var(d)}"] = (
                PIECE_DIM, (ii if d == g.lat.dim else jj).astype(np.int64))
        data[f"piece_{kind}_lat"] = (PIECE_DIM, g.lat.centre[ii])
        data[f"piece_{kind}_lon"] = (PIECE_DIM, g.lon.centre[jj])
        data[f"piece_{kind}_area_km2"] = (PIECE_DIM, g.area()[ii, jj])
        data[f"piece_{kind}_cell_measure"] = (
            PIECE_DIM, g.measure[ii, jj] if g.measure is not None else np.full(n, np.nan))
    data["piece_area_km2"] = (PIECE_DIM, area)
    data["piece_dst_eligible_area_km2"] = (PIECE_DIM, eligible[selected][per])
    data["piece_dst_coverage"] = (PIECE_DIM, coverage[selected][per])
    ds = xr.Dataset(data)
    ds.attrs = {
        "grid_rule": RULE, "grid_earth_radius_km": EARTH_RADIUS_KM,
        "grid_min_coverage": "none" if min_coverage is None else repr(float(min_coverage)),
        "grid_source_dims": " ".join(src.spatial_dims),
        "grid_target_dims": " ".join(dst.spatial_dims), "grid_source_extent": _extent_text(src)}
    ds.attrs[CHECKSUM_ATTR] = table_checksum(ds)
    ds.attrs[SCHEMA_VERSION_ATTR] = SCHEMA_VERSIONS["OverlapTable"]
    return OverlapTable(read_only(ds))


# --- the remapped side ---------------------------------------------------------------------------


def unit_sums(values: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Sum of `values` (pieces) over the contiguous groups starting at `starts`, with the same
    reduction as `remap_states` so that a fully active cell gives a fraction of exactly 1."""
    return np.add.reduceat(values[None, :], starts, axis=1)[0]


def remap_states(state: np.ndarray, valid: np.ndarray, src: np.ndarray, starts: np.ndarray,
                 area: np.ndarray, eligible: np.ndarray, limit: float,
                 codes: tuple[int, int, int, int], *, max_elements: int = 4_000_000):
    """Daily state of the remapped side over the target cells, from the per-source-cell states.

    `state` is the int8 ``(time, source cells)`` state of the source side and `valid` its boolean
    data flag; `src` the flat source cell of each in-domain piece, `area` its area, `starts` the
    first piece of each target cell (pieces of a cell are contiguous) and `eligible` the summed
    area of the pieces of each cell (`unit_sums`). `codes` are the (absent, present, unknown,
    candidate) state codes. A target cell-day is unknown if any of its pieces is unknown, present
    if the confirmed fraction reaches `limit` (theta - tolerance), candidate if the confirmed or
    candidate fraction does, absent otherwise. Returns, all ``(time, target cells)``: the area
    (km2, float64) of the confirmed active pieces, the binarized state (int8), whether every piece
    has data and the confirmed fraction stored as float32 (NaN on unknown days). Time is processed
    in blocks of about `max_elements` ``(day, piece)`` values, so only the four outputs take
    memory of the size of the result: the float64 fractions and the comparison live per block."""
    absent, present, unknown, candidate = codes
    T, U, P = state.shape[0], starts.size, src.size
    conf = np.empty((T, U))
    remapped = np.empty((T, U), np.int8)
    all_valid = np.empty((T, U), bool)
    fraction = np.empty((T, U), np.float32)
    step = max(1, max_elements // max(P, 1))
    for t0 in range(0, T, step):
        block = slice(t0, t0 + step)
        pieces = state[block][:, src]
        on = pieces == present
        c = np.add.reduceat(np.where(on, area, 0.0), starts, axis=1)
        cand = np.add.reduceat(np.where(on | (pieces == candidate), area, 0.0), starts, axis=1)
        any_unknown = np.logical_or.reduceat(pieces == unknown, starts, axis=1)
        all_valid[block] = np.logical_and.reduceat(valid[block][:, src], starts, axis=1)
        f_conf = c / eligible[None, :]
        remapped[block] = np.where(any_unknown, unknown, np.where(
            f_conf >= limit, present, np.where(cand / eligible[None, :] >= limit, candidate,
                                               absent)))
        conf[block] = c
        fraction[block] = np.where(any_unknown, np.nan, f_conf)
    return conf, remapped, all_valid, fraction
