# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Seasons select detected events by intersection.

Hand case, threshold 12 and reference 10 every day, series from 20 Dec 1999:
- event A: 29 Dec 1999 - 6 Jan 2000 (9 days; 6 in January);
- event B: 30 Jan - 5 Feb 2000 (7 days; 2 in January, 5 in February);
- event C: 5 - 9 Jun 2000 (5 days).
"""

import json

import numpy as np
import pytest
from _fixtures import constant_baseline, hobday, point_mask

import xhw

START = np.datetime64("1999-12-20")
EVENTS = {"A": ("1999-12-29", "2000-01-06"), "B": ("2000-01-30", "2000-02-05"),
          "C": ("2000-06-05", "2000-06-09")}


def catalog() -> xhw.EventCatalog:
    days = np.arange(START, np.datetime64("2000-06-20"))
    temp = np.full(days.size, 10.0)
    for first, last in EVENTS.values():
        temp[(days >= np.datetime64(first)) & (days <= np.datetime64(last))] = 13.0
    zeros = np.zeros(days.size, bool)
    template = point_mask(temp, zeros, zeros, zeros, definition=hobday(), start=str(START))
    base = constant_baseline(template, threshold=12.0, reference=10.0)
    mask = xhw.detect(template.dataset, variable="temperature", grid=template.grid,
                      definition=hobday(), baseline_result=base)
    return xhw.build_catalog(mask, analysis_mode="retrospective")


def spans(ds):
    return [(str(s)[:10], str(e)[:10]) for s, e in zip(ds["start"].values, ds["end"].values)]


def test_detection_keeps_the_whole_year():
    assert spans(catalog().dataset) == list(EVENTS.values())


@pytest.mark.parametrize("months, expected, season_days", [
    ((1,), ["A", "B"], [6, 2]),
    ((2,), ["B"], [5]),
    ((12,), ["A"], [3]),
    ((6,), ["C"], [5]),
    ((3, 4, 5), [], []),
    ((1, 2), ["A", "B"], [6, 7]),
])
def test_select_months_keeps_events_touching_the_months(months, expected, season_days):
    cat = catalog()
    view = cat.select_months(months)
    assert spans(view) == [EVENTS[k] for k in expected]
    assert view["n_season_days"].values.tolist() == season_days
    # rows are unchanged: duration and intensities describe the whole event
    whole = cat.dataset.set_index(event="event_id")
    for row in range(view.sizes["event"]):
        ref = whole.sel(event=int(view["event_id"].values[row]))
        assert int(view["duration_days"].values[row]) == int(ref["duration_days"])
        assert float(view["intensity_cumulative"].values[row]) == float(
            ref["intensity_cumulative"])
    assert json.loads(view.attrs["season_months"]) == list(months)


@pytest.mark.parametrize("months", [(), (0,), (13,), (2, 1), (1, 1), [1], (1.0,), (True,)])
def test_select_months_rejects_bad_months(months):
    with pytest.raises(xhw.ValidationError):
        catalog().select_months(months)


def test_season_months_is_not_a_detection_parameter():
    with pytest.raises(xhw.ValidationError, match="select_months"):
        hobday(season_months=(1,))
    assert hobday().season_months is None
