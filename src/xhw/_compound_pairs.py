# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Coastal pairs: the pairs table and
the helpers that summarise concurrence over pairs.

A *pair* is (land cell, sea cell): the atmospheric phenomenon is read in the land cell and the
marine one in the sea cell. `build_nearest_sea_pairs` generates the table (land -> nearest sea
cell, great circle with R = 6371 km, cap ``max_distance_km`` applied with ``<=`` to the unrounded
distance); the phase computation (``build_compound_phases`` with ``coastal_pairs``) only reads
it. The table is a saved object with a deterministic sha256 checksum; the CouplingSpec stores
that checksum in its ``pairs_table`` parameter and the phase builder rejects a table that does
not match.

Tie rule: among the sea cells within ``tie_tolerance_km`` of the nearest one (default 1e-9 km,
which absorbs floating point error only) the one with the smallest latitude, then the smallest
longitude, is chosen (``ties="first"``); ``ties="all"`` keeps every tied cell. Four cells
around a cell are equidistant only on the equator, so a larger declared tolerance is how the
"four neighbours" variant is defined. An optional inland band keeps the land cells whose
distance to their nearest sea cell is in ``(lo, hi]`` km (lower end excluded, upper included).

Cost: the nearest-cell search is brute force, ``land cells x sea cells`` great-circle distances
in chunks of bounded memory (about 4 million distances at a time).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import xarray as xr

from ._catalog import index_var
from ._errors import InvariantError, SchemaError
from ._mask import XMask, read_only
from ._morph import EARTH_RADIUS_KM, haversine_km
from ._schema import (
    SCHEMA_VERSIONS,
    check_choice,
    check_schema_version,
    check_serializable_attrs,
    require,
)

PAIR_DIM = "pair"
RULE = "nearest_sea_cell"
DEFAULT_TIE_TOLERANCE_KM = 1e-9
#: tolerance (degrees) when comparing the stored coordinates of a table with those of a mask
COORD_TOLERANCE = 1e-6
_CHUNK_DISTANCES = 4_000_000
_FLOAT_COLUMNS = ("pair_land_lat", "pair_land_lon", "pair_sea_lat", "pair_sea_lon",
                  "pair_distance_km", "pair_band_lo_km", "pair_band_hi_km", "pair_land_fraction")
_ATTRS = ("pairs_rule", "pairs_direction", "pairs_distance", "pairs_earth_radius_km",
          "pairs_max_distance_km", "pairs_tie_tolerance_km", "pairs_ties", "pairs_band_declared",
          "pairs_min_land_fraction", "pairs_land_fraction_status", "pairs_land_dims",
          "pairs_sea_dims")
CHECKSUM_ATTR = "pairs_checksum"
#: schema version of the table, outside the checksum
SCHEMA_VERSION_ATTR = "pairs_schema_version"


def _names(land_dims: tuple[str, ...], sea_dims: tuple[str, ...]) -> tuple[list[str], list[str]]:
    """Names of the integer and the float columns of a table, in checksum order."""
    ints = (["pair_id"] + [f"pair_land_{index_var(d)}" for d in land_dims]
            + [f"pair_sea_{index_var(d)}" for d in sea_dims] + ["pair_n_ties"])
    return ints, list(_FLOAT_COLUMNS)


def _attr_text(value) -> str:
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def table_checksum(ds: xr.Dataset) -> str:
    """``sha256:<hex>`` of the content of a pairs table: its parameters (attributes) and every
    column, in a fixed order, as little-endian int64 / float64 (NaN written canonically)."""
    land_dims = tuple(str(ds.attrs["pairs_land_dims"]).split())
    sea_dims = tuple(str(ds.attrs["pairs_sea_dims"]).split())
    digest = hashlib.sha256()
    for key in sorted(_ATTRS):
        digest.update(f"{key}={_attr_text(ds.attrs[key])}\n".encode())
    ints, floats = _names(land_dims, sea_dims)
    for name in (*ints, *floats):
        values = np.asarray(ds[name].values)
        values = values.astype("<f8" if name in floats else "<i8")
        if name in floats:
            values = np.where(np.isnan(values), np.nan, values)
        digest.update(f"{name}:{values.dtype.str}:{values.shape}\n".encode())
        digest.update(np.ascontiguousarray(values).tobytes())
    return "sha256:" + digest.hexdigest()


def read_version(table: xr.Dataset, attrs: dict) -> str:
    """Schema version of a pairs table being read. A declared version (any value
    of the attribute, even an empty one) follows the schema reading policy (another MAJOR:
    error; a newer MINOR: warning). For an unversioned table, load all columns and verify
    the checksum before reading it as schema 0.1."""
    if SCHEMA_VERSION_ATTR not in attrs:
        require(table_checksum(table) == table.attrs[CHECKSUM_ATTR],
                "the pairs table has no pairs_schema_version and its checksum does not match its "
                "content: it cannot be read as an unversioned table", SchemaError)
        return SCHEMA_VERSIONS["PairsTable"]
    found = str(attrs[SCHEMA_VERSION_ATTR])
    check_schema_version("PairsTable", found)
    return found


@dataclass(frozen=True, eq=False)
class PairsTable:
    """Saved table of coastal pairs, one row per (land cell, sea cell), along dimension ``pair``.

    Columns: ``pair_id`` (0-based, equal to the position along ``pair``), the indices
    (``pair_land_index_<dim>``, ``pair_sea_index_<dim>``) and coordinates (``*_lat``, ``*_lon``)
    of both cells, ``pair_distance_km`` (unrounded great-circle distance), ``pair_n_ties`` (sea
    cells tied with the nearest one, including the chosen one), the declared band
    (``pair_band_lo_km`` / ``pair_band_hi_km``, NaN without a band) and ``pair_land_fraction``
    (NaN when the AHW grid has no ``domain_fraction``: not checked). The rule and its parameters
    are attributes ``pairs_*``; ``pairs_checksum`` is the deterministic checksum of the content.
    Build one with `build_nearest_sea_pairs`.
    """

    _dataset: xr.Dataset

    @classmethod
    def from_dataset(cls, ds: xr.Dataset) -> PairsTable:
        """Read the table out of a dataset (also of a CompoundPhase dataset). Structure and
        schema version only: the content rules, including the checksum, are those of
        `check_invariants`. A table without ``pairs_schema_version`` is
        the exception: its checksum is verified here, which loads all its columns."""
        require(isinstance(ds, xr.Dataset), "expected an xarray.Dataset")
        for name in (*_ATTRS, CHECKSUM_ATTR):
            require(name in ds.attrs, f"pairs attribute {name!r} is missing", SchemaError)
        land_dims = tuple(str(ds.attrs["pairs_land_dims"]).split())
        sea_dims = tuple(str(ds.attrs["pairs_sea_dims"]).split())
        ints, floats = _names(land_dims, sea_dims)
        for name in (*ints, *floats):
            require(name in ds.data_vars and ds[name].dims == (PAIR_DIM,),
                    f"pairs column {name!r} is missing or not along {PAIR_DIM!r}", SchemaError)
            kind = "f" if name in floats else "i"
            require(ds[name].dtype.kind == kind and ds[name].dtype.itemsize == 8,
                    f"pairs column {name!r} must be {'float64' if kind == 'f' else 'int64'}",
                    SchemaError)
        table = xr.Dataset({name: ds[name].variable for name in (*ints, *floats)})
        table.attrs = {k: ds.attrs[k] for k in (*_ATTRS, CHECKSUM_ATTR)}
        table.attrs[SCHEMA_VERSION_ATTR] = read_version(table, ds.attrs)
        check_serializable_attrs("pairs table", table.attrs)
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
    def n_pairs(self) -> int:
        return int(self._dataset.sizes[PAIR_DIM])

    @property
    def max_distance_km(self) -> float:
        return float(self._dataset.attrs["pairs_max_distance_km"])

    @property
    def land_dims(self) -> tuple[str, ...]:
        return tuple(str(self._dataset.attrs["pairs_land_dims"]).split())

    @property
    def sea_dims(self) -> tuple[str, ...]:
        return tuple(str(self._dataset.attrs["pairs_sea_dims"]).split())

    def _index_rows(self, kind: str) -> np.ndarray:
        dims = self.land_dims if kind == "land" else self.sea_dims
        cols = [np.asarray(self._dataset[f"pair_{kind}_{index_var(d)}"].values) for d in dims]
        return np.stack(cols, axis=1) if self.n_pairs else np.zeros((0, len(dims)), np.int64)

    def cell_keys(self) -> tuple[np.ndarray, np.ndarray]:
        """Dense integer id of the land cell and of the sea cell of every pair: pairs with the
        same id share that cell (a sea cell may serve several land cells)."""
        keys = []
        for kind in ("land", "sea"):
            rows = self._index_rows(kind)
            if rows.shape[0] == 0:
                keys.append(np.zeros(0, np.int64))
                continue
            keys.append(np.unique(rows, axis=0, return_inverse=True)[1].reshape(-1)
                        .astype(np.int64))
        return keys[0], keys[1]

    def locate(self, ahw: XMask, mhw: XMask) -> tuple[np.ndarray, np.ndarray]:
        """Flat indices of the land and the sea cell of every pair in the grids of the two
        masks. Rejects a table whose dimensions, indices or coordinates do not belong to those
        grids, or whose cells lie outside the domain mask of their phenomenon."""
        out = []
        for kind, mask in (("land", ahw), ("sea", mhw)):
            g = mask.grid
            dims = self.land_dims if kind == "land" else self.sea_dims
            require(dims == g.spatial_dims,
                    f"the pairs table was built on {kind} dims {dims}, the mask has "
                    f"{g.spatial_dims}")
            cells = _cells(mask)
            rows = self._index_rows(kind)
            shape = cells["shape"]
            require(bool(np.all((rows >= 0) & (rows < np.asarray(shape)[None, :]))),
                    f"a {kind} cell index of the pairs table is outside the mask grid")
            flat = (np.ravel_multi_index(tuple(rows.T), shape) if rows.shape[0]
                    else np.zeros(0, np.int64)).astype(np.int64)
            require(bool(np.all(cells["domain"][flat])),
                    f"a {kind} cell of the pairs table is outside the domain mask of its "
                    f"phenomenon ({'air_over_land' if kind == 'land' else 'ocean'})")
            for role, label in (("lat", "lat"), ("lon", "lon")):
                stored = np.asarray(self._dataset[f"pair_{kind}_{label}"].values, float)
                require(bool(np.all(np.abs(stored - cells[role][flat]) <= COORD_TOLERANCE)),
                        f"the {kind} {role} of the pairs table differs from the mask "
                        f"(tolerance {COORD_TOLERANCE}): the table belongs to other grids")
            out.append(flat)
        return out[0], out[1]

    def _problems(self) -> list[str]:
        ds = self._dataset
        attrs = ds.attrs
        problems: list[str] = []
        n = self.n_pairs

        def check(ok, message):
            if not bool(np.all(ok)):
                problems.append(message)

        check(table_checksum(ds) == attrs[CHECKSUM_ATTR], "pairs checksum != the table content")
        check(attrs["pairs_rule"] == RULE and attrs["pairs_direction"] == "land_to_sea"
              and attrs["pairs_distance"] == "great_circle_haversine"
              and float(attrs["pairs_earth_radius_km"]) == EARTH_RADIUS_KM,
              "pairs rule parameters are not those of nearest_sea_cell")
        check(np.asarray(ds["pair_id"].values) == np.arange(n), "pair_id != the pair position")
        land, sea = self._index_rows("land"), self._index_rows("sea")
        both = np.concatenate((land, sea), axis=1)
        check(np.unique(both, axis=0).shape[0] == n if n else True, "duplicate pairs")
        dist = np.asarray(ds["pair_distance_km"].values, float)
        cap = float(attrs["pairs_max_distance_km"])
        check((dist >= 0) & (dist <= cap), "pair distance outside [0, max_distance_km]")
        recomputed = haversine_km(
            np.asarray(ds["pair_land_lat"].values, float),
            np.asarray(ds["pair_land_lon"].values, float),
            np.asarray(ds["pair_sea_lat"].values, float),
            np.asarray(ds["pair_sea_lon"].values, float))
        check(np.abs(dist - recomputed) <= 1e-6, "pair distance != great circle of its cells")
        tol = float(attrs["pairs_tie_tolerance_km"])
        ties = np.asarray(ds["pair_n_ties"].values)
        check(ties >= 1, "pair_n_ties < 1")
        if n:
            land_key, _ = self.cell_keys()
            per_cell = np.bincount(land_key)[land_key]
            expected = ties if attrs["pairs_ties"] == "all" else np.ones(n, np.int64)
            check(per_cell == expected, "pairs per land cell != the declared tie rule")
            nearest = np.full(land_key.max() + 1, np.inf)
            np.minimum.at(nearest, land_key, dist)
            check(dist - nearest[land_key] <= tol, "a pair is farther than a tie of the nearest")
        lo, hi = (np.asarray(ds[c].values, float) for c in ("pair_band_lo_km", "pair_band_hi_km"))
        if int(attrs["pairs_band_declared"]):
            # lower end open: a tied pair is never nearer than the nearest, so no tolerance below
            check((dist > lo) & (dist <= hi + tol), "pair distance outside the band")
        else:
            check(np.isnan(lo) & np.isnan(hi), "band columns without a declared band")
        fraction = np.asarray(ds["pair_land_fraction"].values, float)
        if attrs["pairs_land_fraction_status"] == "not_checked":
            check(np.isnan(fraction), "land fraction values without a declared domain_fraction")
        else:
            check((fraction >= 0) & (fraction <= 1), "land fraction outside [0, 1]")
            if attrs["pairs_min_land_fraction"] != "none":
                check(fraction >= float(attrs["pairs_min_land_fraction"]),
                      "land fraction below min_land_fraction")
        return problems

    def check_invariants(self) -> None:
        """Checksum, duplicates, distances (cap, great circle), tie and band rules, fractions."""
        problems = self._problems()
        if problems:
            raise InvariantError("; ".join(dict.fromkeys(problems)))


# --- construction ------------------------------------------------------------------------------


def _cells(mask: XMask) -> dict:
    """Flat (C order over the spatial dims) latitude, longitude, domain and land fraction of a
    surface or line mask; rejects masks without latitude and longitude."""
    g, ds = mask.grid, mask.dataset
    require(len(g.spatial_dims) > 0 and g.coords.lat is not None and g.coords.lon is not None,
            "coastal pairs need latitude and longitude coordinates on a gridded support")
    ref = ds[g.domain_mask]
    out = {"shape": tuple(int(ds.sizes[d]) for d in g.spatial_dims)}

    def flat(name):
        da = ds[name].broadcast_like(ref).transpose(*g.spatial_dims)
        return np.asarray(da.values, float).reshape(-1)

    out["lat"], out["lon"] = flat(g.coords.lat), flat(g.coords.lon)
    out["domain"] = np.asarray(ref.transpose(*g.spatial_dims).values, bool).reshape(-1)
    out["fraction"] = flat(g.domain_fraction) if g.domain_fraction is not None else None
    return out


def build_nearest_sea_pairs(ahw: XMask, mhw: XMask, *, max_distance_km: float,
                            tie_tolerance_km: float = DEFAULT_TIE_TOLERANCE_KM,
                            ties: str = "first", band_km: tuple[float, float] | None = None,
                            min_land_fraction: float | None = None) -> PairsTable:
    """Pair every land cell with its nearest sea cell (land -> sea).

    Land cells are the ``domain_mask`` of the AHW mask (domain ``air_over_land``); sea cells are
    the ``domain_mask`` of the MHW mask (domain ``ocean``). Distance: great circle between cell
    centres (R = 6371 km); a pair exists only if its unrounded distance is ``<= max_distance_km``
    (a land cell with no sea cell inside the cap has no pair). A sea cell may serve several land
    cells. Ties: sea cells within `tie_tolerance_km` of the nearest are tied; ``ties="first"``
    keeps one pair per land cell (smallest latitude, then smallest longitude), ``ties="all"``
    keeps every tied cell. `band_km` ``(lo, hi)`` keeps the land cells whose distance to their
    nearest sea cell is in ``(lo, hi]`` (``0 <= lo < hi <= max_distance_km``). The land fraction
    of each land end is read from the AHW ``domain_fraction`` variable when the grid declares
    it (otherwise it is stored as NaN and marked ``not_checked``); `min_land_fraction` drops land
    cells below it and needs that variable. Returns the table with its checksum.
    """
    require(isinstance(ahw, XMask) and isinstance(mhw, XMask), "ahw and mhw must be XMask")
    require(ahw.grid.domain == "air_over_land" and mhw.grid.domain == "ocean",
            "coastal pairs need the atmospheric mask over land (domain air_over_land) and the "
            f"marine one in the ocean (domain ocean); got {ahw.grid.domain!r} and "
            f"{mhw.grid.domain!r}")
    require(np.isfinite(max_distance_km) and max_distance_km > 0, "max_distance_km must be > 0")
    require(np.isfinite(tie_tolerance_km) and tie_tolerance_km >= 0,
            "tie_tolerance_km must be >= 0")
    check_choice("ties", ties, ("first", "all"))
    if band_km is not None:
        require(isinstance(band_km, tuple) and len(band_km) == 2, "band_km must be (lo, hi)")
        lo, hi = float(band_km[0]), float(band_km[1])
        require(0.0 <= lo < hi <= max_distance_km,
                "band_km needs 0 <= lo < hi <= max_distance_km")
    if min_land_fraction is not None:
        require(0.0 <= min_land_fraction <= 1.0, "min_land_fraction must be in [0, 1]")
        require(ahw.grid.domain_fraction is not None,
                "min_land_fraction needs the AHW grid to declare a domain_fraction variable")
    land, sea = _cells(ahw), _cells(mhw)
    land_ok = land["domain"].copy()
    if min_land_fraction is not None:
        land_ok &= land["fraction"] >= min_land_fraction
    land_ids = np.flatnonzero(land_ok)
    sea_ids = np.flatnonzero(sea["domain"])
    order = np.lexsort((sea["lon"][sea_ids], sea["lat"][sea_ids]))     # (lat, lon) order
    sea_ids = sea_ids[order]
    rows: list[tuple[int, int, float, int]] = []
    if land_ids.size and sea_ids.size:
        # blocks of at most _CHUNK_DISTANCES distances along both axes: the sea axis is split too,
        # so the memory bound holds for any number of sea cells (minimum, then ties, per block)
        sea_step = min(sea_ids.size, _CHUNK_DISTANCES)
        land_step = max(1, _CHUNK_DISTANCES // sea_step)
        for first in range(0, land_ids.size, land_step):
            chunk = land_ids[first:first + land_step]
            llat, llon = land["lat"][chunk][:, None], land["lon"][chunk][:, None]

            def block(start):
                ids = sea_ids[start:start + sea_step]
                d = haversine_km(llat, llon, sea["lat"][ids][None, :], sea["lon"][ids][None, :])
                return np.where(d <= max_distance_km, d, np.inf)

            # one sea block (the usual case): computed once and reused by both passes; several
            # blocks: recomputed in the second pass, so only one block is held at a time
            single = block(0) if sea_ids.size <= sea_step else None
            nearest = np.full(chunk.size, np.inf)
            for start in range(0, sea_ids.size, sea_step):
                d = single if single is not None else block(start)
                nearest = np.minimum(nearest, d.min(axis=1))
            keep = np.isfinite(nearest)
            if band_km is not None:
                keep &= (nearest > lo) & (nearest <= hi)
            # ties: the count always, the cells only as many as the rule emits (one for "first")
            found: list[list[tuple[int, float]]] = [[] for _ in range(chunk.size)]
            n_ties = np.zeros(chunk.size, np.int64)
            for start in range(0, sea_ids.size, sea_step):   # ascending (lat, lon) order
                d = single if single is not None else block(start)
                with np.errstate(invalid="ignore"):          # inf - inf on rows without a pair
                    tied = (d - nearest[:, None] <= tie_tolerance_km) & keep[:, None]
                n_ties += tied.sum(axis=1)
                for r, j in zip(*np.nonzero(tied)):          # row-major: ascending sea order
                    if ties == "all" or not found[r]:
                        found[r].append((int(sea_ids[start + j]), float(d[r, j])))
            for r in np.flatnonzero(keep):
                for sea_cell, distance in found[r]:
                    rows.append((int(chunk[r]), sea_cell, distance, int(n_ties[r])))
    land_flat = np.array([r[0] for r in rows], dtype=np.int64)
    sea_flat = np.array([r[1] for r in rows], dtype=np.int64)
    n = len(rows)
    data: dict[str, tuple] = {"pair_id": (PAIR_DIM, np.arange(n, dtype=np.int64))}
    for kind, cells, flat, dims in (("land", land, land_flat, ahw.grid.spatial_dims),
                                    ("sea", sea, sea_flat, mhw.grid.spatial_dims)):
        index = np.unravel_index(flat, cells["shape"])
        for k, d in enumerate(dims):
            data[f"pair_{kind}_{index_var(d)}"] = (PAIR_DIM, index[k].astype(np.int64))
    data["pair_n_ties"] = (PAIR_DIM, np.array([r[3] for r in rows], dtype=np.int64))
    data["pair_land_lat"] = (PAIR_DIM, land["lat"][land_flat])
    data["pair_land_lon"] = (PAIR_DIM, land["lon"][land_flat])
    data["pair_sea_lat"] = (PAIR_DIM, sea["lat"][sea_flat])
    data["pair_sea_lon"] = (PAIR_DIM, sea["lon"][sea_flat])
    data["pair_distance_km"] = (PAIR_DIM, np.array([r[2] for r in rows], dtype=np.float64))
    declared = band_km is not None
    data["pair_band_lo_km"] = (PAIR_DIM, np.full(n, lo if declared else np.nan))
    data["pair_band_hi_km"] = (PAIR_DIM, np.full(n, hi if declared else np.nan))
    data["pair_land_fraction"] = (PAIR_DIM, land["fraction"][land_flat]
                                  if land["fraction"] is not None else np.full(n, np.nan))
    ds = xr.Dataset(data)
    ds.attrs = {
        "pairs_rule": RULE, "pairs_direction": "land_to_sea",
        "pairs_distance": "great_circle_haversine", "pairs_earth_radius_km": EARTH_RADIUS_KM,
        "pairs_max_distance_km": float(max_distance_km),
        "pairs_tie_tolerance_km": float(tie_tolerance_km), "pairs_ties": ties,
        "pairs_band_declared": int(declared),
        "pairs_min_land_fraction": "none" if min_land_fraction is None
        else repr(float(min_land_fraction)),
        "pairs_land_fraction_status": "from_domain_fraction" if land["fraction"] is not None
        else "not_checked",
        "pairs_land_dims": " ".join(ahw.grid.spatial_dims),
        "pairs_sea_dims": " ".join(mhw.grid.spatial_dims)}
    ds.attrs[CHECKSUM_ATTR] = table_checksum(ds)
    ds.attrs[SCHEMA_VERSION_ATTR] = SCHEMA_VERSIONS["PairsTable"]
    return PairsTable(read_only(ds))


# --- summaries over pairs -----------------------------------------------------------------


def union_days(both: np.ndarray, key: np.ndarray, area: np.ndarray | None = None
               ) -> tuple[int, float | None]:
    """Distinct (cell, day) with ``both`` in at least one pair of that cell, and their
    area-time (cell area x distinct days) when `area` (per pair) is given. Never a sum over
    pairs: a cell that serves several pairs counts once per day. `both` is (time, pair)."""
    if both.shape[1] == 0:
        return 0, (0.0 if area is not None else None)
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    starts = np.flatnonzero(np.concatenate(([True], sorted_key[1:] != sorted_key[:-1])))
    days = np.logical_or.reduceat(both[:, order], starts, axis=1).sum(axis=0)
    if area is None:
        return int(days.sum()), None
    return int(days.sum()), float((days * area[order][starts]).sum())


def source_summary(side: np.ndarray, event_id: np.ndarray, unit: np.ndarray, lo: np.ndarray,
                   hi: np.ndarray, active: np.ndarray, censored: np.ndarray,
                   both: np.ndarray) -> dict[str, np.ndarray]:
    """One row per SOURCE event (side, event id) from the per-pair parent rows.

    `unit` is the pair of each parent row; `lo`/`hi` the inclusive window-relative days of the
    event (``lo > hi``: none); `both` the (time, pair) concurrent-day array. The concurrent days
    of an event are the days of its interval with ``both`` in the union of its pairs; its active
    days and censoring do not depend on the pair. Returns ``first`` (index of a parent row of
    each event), ``side``, ``event_id``, ``n_pairs``, ``active``, ``concurrent``, ``censored``,
    ordered by (side, event id)."""
    n = side.size
    if n == 0:
        zero = np.zeros(0, np.int64)
        return {"first": zero, "side": zero, "event_id": zero, "n_pairs": zero, "active": zero,
                "concurrent": zero, "censored": np.zeros(0, bool)}
    keys = np.stack((side, event_id), axis=1)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    order = np.argsort(inverse, kind="stable")
    bounds = np.flatnonzero(np.concatenate(([True], np.diff(inverse[order]) != 0, [True])))
    first = np.zeros(unique.shape[0], np.int64)
    n_pairs = np.zeros(unique.shape[0], np.int64)
    concurrent = np.zeros(unique.shape[0], np.int64)
    for g in range(unique.shape[0]):
        rows = order[bounds[g]:bounds[g + 1]]
        first[g], n_pairs[g] = rows[0], rows.size
        if lo[rows[0]] <= hi[rows[0]]:
            concurrent[g] = int(both[lo[rows[0]]:hi[rows[0]] + 1][:, unit[rows]].any(axis=1).sum())
    return {"first": first, "side": unique[:, 0].astype(np.int64),
            "event_id": unique[:, 1].astype(np.int64), "n_pairs": n_pairs,
            "active": np.asarray(active)[first].astype(np.int64), "concurrent": concurrent,
            "censored": np.asarray(censored)[first].astype(bool)}
