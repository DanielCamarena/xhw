# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Persistence, closing and tracking against independent constructions with SciPy.

Along time, a minimum duration of D days is an opening by a D-day segment, and joining gaps of
up to G days is a closing by a (G + 1)-day segment that never crosses an ineligible day or the
edge of the series. The two rules apply them in opposite orders:

    qualify_then_join = closing(opening(E))      join_then_qualify = opening(closing(E))

A track without gaps is a body connected through faces in space and time.
"""

import numpy as np
import pytest
from _object_fixtures import make_mask, recipe, seg
from scipy import ndimage as ndi

import xhw
from xhw._detect import persist_array
from xhw._morph import build_offsets, morphology

RULES = ("qualify_then_join", "join_then_qualify")


def series(seed, n_series=2000):
    """Random exceedance series with ineligible days (exceedance only on eligible days)."""
    rng = np.random.default_rng(seed)
    for _ in range(n_series):
        n = int(rng.integers(5, 60))
        ok = rng.random(n) < rng.uniform(0.7, 1.0)
        exc = (rng.random(n) < rng.uniform(0.2, 0.9)) & ok
        yield exc, ok, int(rng.integers(1, 8)), int(rng.integers(0, 4))


def persist(exc, ok, min_days, max_gap, rule):
    member, joined = persist_array(exc[:, None], ok[:, None], min_days=min_days,
                                   max_gap=max_gap, rule=rule)
    return member[:, 0], joined[:, 0]


def opening(field, n):
    return ndi.binary_opening(field, structure=np.ones(n, bool)) if n > 1 else field.copy()


def closing(field, n, ok):
    """Fill interior background runs shorter than n that touch no edge and no ineligible day."""
    if n <= 1:
        return field.copy()
    background = ~field
    seeds = opening(background, n) | (background & ~ok)
    seeds[[0, -1]] |= background[[0, -1]]
    return ~ndi.binary_propagation(seeds, mask=background)


@pytest.mark.parametrize("rule", RULES)
def test_persistence_is_opening_and_closing_in_time(rule):
    for exc, ok, min_days, max_gap in series(0):
        member, _ = persist(exc, ok, min_days, max_gap, rule)
        if rule == "qualify_then_join":
            expected = closing(opening(exc, min_days), max_gap + 1, ok)
        else:
            expected = opening(closing(exc, max_gap + 1, ok), min_days)
        np.testing.assert_array_equal(member, expected)


def test_a_joined_gap_marks_only_the_days_without_exceedance():
    for exc, ok, min_days, max_gap in series(1):
        _, joined = persist(exc, ok, min_days, max_gap, "qualify_then_join")
        kept = opening(exc, min_days)
        np.testing.assert_array_equal(joined, closing(kept, max_gap + 1, ok) & ~kept & ~exc)


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("rank", [1, 2])
def test_closing_twice_adds_nothing_and_a_larger_patch_closes_to_a_larger_one(periodic, rank):
    rng = np.random.default_rng(8)
    shape = (3, 10, 12)
    offsets = build_offsets(xhw.Footprint.connected(rank), np.arange(10.0), np.arange(12.0),
                            periodic)
    for _ in range(150):
        valid = np.broadcast_to(rng.random(shape[1:]) >= 0.15, shape)
        large = (rng.random(shape) < rng.uniform(0.2, 0.7)) & valid
        small = large & (rng.random(shape) < 0.8)
        closed = morphology("close", large, valid, offsets, periodic)
        np.testing.assert_array_equal(
            morphology("close", closed, valid, offsets, periodic), closed)
        assert not (morphology("close", small, valid, offsets, periodic) & ~closed).any()


@pytest.mark.parametrize("min_days", [1, 4])
def test_tracks_without_gaps_are_the_bodies_connected_in_space_and_time(min_days):
    rng = np.random.default_rng(3)
    steps = recipe(seg(), xhw.RecipeStep.track(min_duration_days=min_days))
    for _ in range(40):
        exc = rng.random((8, 9, 10)) < rng.uniform(0.2, 0.5)
        tracks = xhw.build_objects(make_mask(exc, unit_measure=True),
                                   recipe=steps).dataset["track_id"].values
        bodies, _ = ndi.label(exc)                                    # 6 neighbours in (t, y, x)
        days = np.array([0] + [s[0].stop - s[0].start for s in ndi.find_objects(bodies)])
        expected = np.where(days[bodies] >= min_days, bodies, 0)
        np.testing.assert_array_equal(tracks > 0, expected > 0)
        inside = expected > 0                                          # same bodies, other numbers
        pairs = np.unique(np.c_[tracks[inside], expected[inside]], axis=0)
        assert len(pairs) == len(np.unique(pairs[:, 0])) == len(np.unique(pairs[:, 1]))
