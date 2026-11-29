# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Exception and warning types raised by xHW contracts, and how xHW emits its warnings."""

import contextlib
import contextvars
import warnings


class XHWError(Exception):
    """Base class for all xHW errors."""


class ValidationError(XHWError, ValueError):
    """A contract, specification or dataset violates an xHW rule."""


class CalendarNotSupportedError(ValidationError):
    """The calendar is valid CF but not supported yet."""


class UnitsError(ValidationError):
    """Units are missing, unknown or incompatible."""


class NotSupportedError(ValidationError):
    """The value is representable in the contract but rejected in this version."""


class SchemaError(ValidationError):
    """Serialized metadata is missing, inconsistent or from an unsupported schema version."""


class InvariantError(ValidationError):
    """Value-level invariants of a container do not hold."""


class XHWSchemaWarning(UserWarning):
    """Serialized metadata comes from a newer compatible schema version."""


class XHWDataQualityWarning(UserWarning):
    """Configuration or data fall below recommended sampling for a reliable estimate."""



# A call that repeats work (in_base_rates refits the baseline once per year; check_against
# rebuilds a graph) holds the warnings of the repetitions and gives each one once. The holder is
# a context variable, one per thread, not the process-wide filter list of
# warnings.catch_warnings: that one is not thread-safe, so a call silencing its own warnings
# also swallowed those of another thread, and it hid every warning of the block, new ones too.
_HELD: contextvars.ContextVar[list | None] = contextvars.ContextVar("xhw_held_warnings",
                                                                   default=None)


def warn(message: str, category: type[Warning] = UserWarning, stacklevel: int = 1) -> None:
    """`warnings.warn` for xHW's own warnings (`stacklevel` as there, counted from the caller);
    inside `held_warnings` the warning is kept instead."""
    held = _HELD.get()
    if held is None:
        warnings.warn(message, category, stacklevel=stacklevel + 1)
    else:
        held.append((category, str(message)))


@contextlib.contextmanager
def held_warnings():
    """Keep the xHW warnings emitted in this thread inside the block; yields their list."""
    held: list = []
    token = _HELD.set(held)
    try:
        yield held
    finally:
        _HELD.reset(token)


def warn_once(held: list, stacklevel: int = 1) -> None:
    """Emit each distinct warning of `held` once, in order (to an outer holder if any)."""
    for category, message in dict.fromkeys(held):
        warn(message, category, stacklevel=stacklevel + 1)
