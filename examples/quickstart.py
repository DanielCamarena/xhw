# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Detect a known synthetic marine heatwave without files or optional dependencies.

The contracts come from the example factories of `profiles.py`, where they can be read in full;
`synthetic.py` walks through every stage.
"""

import numpy as np
import xarray as xr
from profiles import fixed_baseline, marine_definition, point_grid

import xhw


def main() -> None:
    # A daily series at one point, 1982-2014, with a 6 degC warm spell on 1-10 June 2012
    times = np.arange(np.datetime64("1982-01-01"), np.datetime64("2015-01-01"))
    phase = (times - times.astype("datetime64[Y]")).astype(int)
    temperature = 18 + 3 * np.sin(2 * np.pi * phase / 365.25)
    temperature += np.random.default_rng(23).normal(0, 0.4, times.size)
    temperature[(times >= np.datetime64("2012-06-01"))
                & (times <= np.datetime64("2012-06-10"))] += 6
    ds = xr.Dataset({"sst": ("time", temperature, {"units": "degC"}),
                     "domain_mask": ((), True)},
                    coords={"time": times.astype("datetime64[ns]"), "lat": -12.0, "lon": -77.5})

    # The four contracts: where the data come from, their grid, the event and its baseline
    source = xhw.SourceRef(dataset_id="synthetic:quickstart", variable="sst",
                           accessed="2026-10-07", product_status="final")
    grid = point_grid(product="synthetic")
    definition = marine_definition()                          # Hobday et al. (2016)
    baseline = fixed_baseline(source, "1982-01-01", "2011-12-31")

    # Threshold, daily mask, table of events
    result = xhw.fit_baseline(ds, variable="sst", grid=grid, baseline=baseline,
                              definition=definition)
    mask = xhw.detect(ds, variable="sst", grid=grid, definition=definition, baseline_result=result)
    mask.check_invariants()
    catalog = xhw.build_catalog(mask, analysis_mode="retrospective")
    catalog.check_against(mask)
    known = mask.dataset["event_membership"].sel(time=slice("2012-06-01", "2012-06-10"))
    assert bool(known.all())
    print(f"xHW {xhw.__version__}: known 10-day synthetic event detected")
    print(catalog.dataset[["start", "end", "duration_days", "intensity_max"]])


if __name__ == "__main__":
    main()
