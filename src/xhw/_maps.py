# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""The maps of the objects and of the genealogy (one value per cell and day): where they live
and how they are read.

They are the only arrays that grow with the whole record. The code goes over them by blocks of
days (`blocks`) and evaluates the lazy ones in pieces (`pieces`), so nothing else of that size is
needed. `Store` puts the new ones in memory or, with a ``scratch_dir``, in temporary files that
the system deletes when nothing uses them any more, also if the program is stopped. In both cases
they are NumPy arrays and the rest of the code is the same: neither the place nor the size of the
blocks changes a result.
"""

from __future__ import annotations

import errno
import itertools
import math
import os
import shutil
import sys
import tempfile

import numpy as np
import xarray as xr

from ._errors import warn
from ._schema import is_int, require

WARN_BYTES = 4 * 2**30      # maps in memory from which a call without a limit warns
_BLOCK_CELLS = 3_200_000    # cell-days of a block
_BLOCK_DAYS = 32            # days of a block, at least
_REQUEST_CELLS = 64_000_000  # cell-days evaluated at once (Dask keeps their inputs meanwhile)
_REQUEST_BYTES = 256_000_000  # and bytes of their values


# --- where the maps live -----------------------------------------------------------------------

_ROOM_WITH_SIZE = os.name == "nt"      # Windows gives a file its room when it gets its size


def _reserve(file, size: int) -> None:
    """Take the room of the whole file now: without it, a disk that fills up later ends the
    program with no message."""
    if _ROOM_WITH_SIZE:
        return
    if hasattr(os, "posix_fallocate"):
        try:
            os.posix_fallocate(file.fileno(), 0, size)
            return
        except OSError as exc:
            if exc.errno not in (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS):
                raise
    # a system that cannot reserve (macOS, some network disks): the file is written
    zeros = bytes(2**20)
    for start in range(0, size, len(zeros)):
        file.write(zeros[:size - start])
    file.flush()


class Store:
    """Allocates maps: in memory (`folder` None) or in temporary files of `folder`."""

    def __init__(self, folder=None) -> None:
        self._folder = folder

    def new(self, shape, dtype) -> np.ndarray:
        """A map of zeros. On disk it takes its room now, not when it is written."""
        size = math.prod(shape) * np.dtype(dtype).itemsize
        if self._folder is None or size == 0:
            return np.zeros(shape, dtype)
        # the map keeps the file open after the ``with``; the file has no other user
        with tempfile.TemporaryFile(dir=self._folder, prefix="xhw_") as file:
            _reserve(file, size)
            return np.asarray(np.memmap(file, dtype, "w+", shape=tuple(shape)))


def _size(n: int) -> str:
    return f"{n / 2**30:.1f} GiB" if n >= 2**30 else f"{n / 2**20:.1f} MiB"


def _caller() -> int:
    """``stacklevel`` of the first caller outside the package, seen from the calling function."""
    level, frame = 1, sys._getframe(1)
    while frame is not None and frame.f_globals.get("__name__", "").split(".")[0] == __package__:
        level, frame = level + 1, frame.f_back
    return level


def open_store(need: int, scratch_dir, max_working_bytes,
               what: str = "the maps of this result") -> Store:
    """The `Store` for `need` bytes of new maps, decided before anything is computed.

    With `scratch_dir`, that folder: it must exist and have room for them. Without it, memory:
    more than `max_working_bytes` is a ``MemoryError`` and, if no limit is given, more than
    4 GiB is a warning."""
    require(max_working_bytes is None or is_int(max_working_bytes) and max_working_bytes > 0,
            "max_working_bytes must be a positive integer")
    if scratch_dir is not None:
        require(isinstance(scratch_dir, str | os.PathLike) and os.path.isdir(scratch_dir),
                f"scratch_dir must be an existing folder, not {scratch_dir!r}")
        free = shutil.disk_usage(scratch_dir).free
        if need > free:
            raise OSError(errno.ENOSPC, f"{what} take {_size(need)} and only {_size(free)} are "
                          "free in scratch_dir", os.fspath(scratch_dir))
        return Store(scratch_dir)
    if max_working_bytes is not None:
        if need > max_working_bytes:
            raise MemoryError(
                f"{what[0].upper()}{what[1:]} take {_size(need)} and max_working_bytes allows "
                f"{_size(max_working_bytes)}. Either raise max_working_bytes (at least {need}) "
                f"or pass scratch_dir, a folder with {_size(need)} free.")
    elif need > WARN_BYTES:
        warn(f"{what} take {_size(need)} of memory. If they do not fit, pass scratch_dir, a "
             f"folder with {_size(need)} free. To silence this warning, pass max_working_bytes "
             f"(at least {need}).", UserWarning, stacklevel=_caller())
    return Store()


# --- how they are read -------------------------------------------------------------------------


def _block_days(shape) -> int:
    return max(_BLOCK_DAYS, _BLOCK_CELLS // max(1, math.prod(shape[1:])))


def blocks(shape):
    """Consecutive ranges of days ``(a, b)`` that cover an array of this shape (days first)."""
    step = _block_days(shape)
    for a in range(0, shape[0], step):
        yield a, min(a + step, shape[0])


def in_memory(var: xr.Variable) -> bool:
    """Whether the values of `var` are an array: neither Dask nor still in their file."""
    # without that attribute (another xarray) they count as loaded, and reading them loads them
    return var.chunks is None and getattr(var, "_in_memory", True)


def _chunks(var: xr.Variable):
    """Chunks of a lazy variable: those of Dask or those of its file (blocks of days if it has
    none)."""
    if var.chunks is not None:
        return var.chunks
    stored = var.encoding.get("preferred_chunks") or {}
    default = (_block_days(var.shape), *var.shape[1:])
    out = []
    for dim, n, whole in zip(var.dims, var.shape, default):
        size = stored.get(dim, whole)
        size = min(n, size) if is_int(size) and size > 0 else whole
        out.append(tuple(min(size, n - a) for a in range(0, n, size)) if n else (0,))
    return tuple(out)


def _most(*variables) -> int:
    """Cell-days of `variables` that are evaluated at once."""
    return min(_REQUEST_CELLS, _REQUEST_BYTES // sum(v.dtype.itemsize for v in variables))


def _day_spans(sizes, cells: int, most: int):
    """Ranges of whole chunks of days (`sizes`) with `cells` cells each day: as many as fit in
    `most` cell-days, one at least."""
    edges = np.concatenate(([0], np.cumsum(sizes, dtype=np.int64)))
    first = 0
    while first < edges.size - 1:
        fit = int(np.searchsorted((edges - edges[first]) * cells, most, "right")) - 1
        last = max(first + 1, fit)
        yield int(edges[first]), int(edges[last])
        first = last


def _requests(chunks, most: int):
    """Lists of cuts (one slice per dimension, days first) that cover an array with these
    `chunks`, to be evaluated list by list. Each cut is a chunk of cells with all its days, so
    that no chunk is evaluated twice whatever its length; the cell-days of a list add up to
    `most` at most. A chunk of cells that alone is more goes by chunks of days."""
    days = sum(chunks[0])
    axes = [[slice(end - n, end) for n, end in zip(sizes, itertools.accumulate(sizes))]
            for sizes in chunks[1:]]
    request, size = [], 0
    for block in itertools.product(*axes):
        cells = math.prod(s.stop - s.start for s in block)
        if cells * days > most:
            for a, b in _day_spans(chunks[0], cells, most):
                yield [(slice(a, b), *block)]
            continue
        if request and size + cells * days > most:
            yield request
            request, size = [], 0
        request.append((slice(0, days), *block))
        size += cells * days
    if request:
        yield request


def _common(grids, most: int):
    """Chunks made of whole ones of all the `grids`, so that each is evaluated once. If their
    edges agree so little that one would be larger than `most` and than any chunk, those of the
    grid with the largest ones: the others are then evaluated again where a request ends."""
    edges = [sorted(set.intersection(*(set(itertools.accumulate(sizes)) for sizes in axis)))
             for axis in zip(*grids)]
    common = tuple(tuple(b - a for a, b in zip([0, *ends], ends)) for ends in edges)
    largest = [math.prod(map(max, grid)) for grid in grids]
    if math.prod(map(max, common)) <= max(most, *largest):
        return common
    return grids[largest.index(max(largest))]


def pieces(variables: dict[str, xr.Variable]):
    """Yield ``(cut, {name: values})``, a block of days at most, until the maps are covered: each
    cell and day once, not in order of days if a variable is lazy.

    The variables have the same dims, days first. Arrays are not copied. The lazy ones are all
    evaluated together by their chunks (`_common`, `_requests`), so that what they are computed
    from is read once and never all at the same time. Use the values before asking for the next
    ones, and keep no name for them: they are dropped then, to make room."""
    lazy = {name: v.data for name, v in variables.items() if v.chunks is not None}
    grids = [_chunks(v) for name, v in variables.items()
             if name in lazy or not lazy and not in_memory(v)]
    whole = tuple(slice(0, n) for n in next(iter(variables.values())).shape)
    most = _most(*variables.values())
    for cuts in _requests(_common(grids, most), most) if grids else [[whole]]:
        ready = [{} for _ in cuts]
        if lazy:
            import dask

            ready = list(dask.compute(*[{name: d[cut] for name, d in lazy.items()}
                                        for cut in cuts]))
        for cut in cuts:
            values = ready.pop(0)
            for name, v in variables.items():
                if name not in lazy:
                    values[name] = v[cut].values
            first = cut[0].start
            for a, b in blocks([s.stop - s.start for s in cut]):
                piece = {name: x[a:b] for name, x in values.items()}
                yield (slice(first + a, first + b), *cut[1:]), piece
                piece.clear()           # the caller still holds it while the next one is made
            values.clear()


def fill(out: np.ndarray, var: xr.Variable) -> None:
    """Copy the values of `var` into the map `out`."""
    for cut, values in pieces({"": var}):
        out[cut] = values[""]


def load(variables, store: Store) -> list[np.ndarray]:
    """The values of some maps: their own arrays or, if they are lazy, copies in `store`. The room
    of all the copies is taken before any is evaluated."""
    out = [var.values if in_memory(var) else store.new(var.shape, var.dtype)
           for var in variables]
    for values, var in zip(out, variables):
        if not in_memory(var):
            fill(values, var)
    return out


def reads_by_days(var: xr.Variable) -> bool:
    """Whether `Days` can read a variable without holding more than one request: False if its
    chunks of days are longer than that. Such a one is to be copied (`load`): each chunk would be
    computed again and again."""
    return in_memory(var) or (max(_chunks(var)[0], default=0) * math.prod(var.shape[1:])
                              <= _most(var))


class Days:
    """The days of a variable, to be read in order, in the flat view (rows, x) of `rows` rows. An
    array is not copied; a lazy variable is evaluated by whole chunks of days, and only the last
    range is kept."""

    def __init__(self, var: xr.Variable, rows: int) -> None:
        self._var, self._day = var, (rows, var.shape[-1])
        self._spans = ([(0, var.shape[0])] if in_memory(var) else
                       list(_day_spans(_chunks(var)[0], math.prod(var.shape[1:]), _most(var))))
        self._kept, self._values = None, None

    def _read(self, span) -> np.ndarray:
        if span != self._kept:
            self._kept, self._values = None, None            # free it before reading the next
            self._kept, self._values = span, self._var[slice(*span)].values
        return self._values

    def __getitem__(self, day: int) -> np.ndarray:
        a, b = next(span for span in self._spans if day < span[1])
        return self._read((a, b))[day - a].reshape(self._day)

    def blocks(self):
        """Yield ``(first day, values)`` for consecutive blocks of days."""
        # the flat view of an array whose axes were moved is a copy: of the block only
        for a, b in self._spans:
            for i, j in blocks((b - a, *self._day)):
                yield a + i, self._read((a, b))[i:j].reshape(j - i, *self._day)
