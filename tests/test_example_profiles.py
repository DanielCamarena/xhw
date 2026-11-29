# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""The example contract factories (examples/profiles.py): self-contained, faithful to the
contracts the tutorials have always used, and responsive to every argument they expose."""

from __future__ import annotations

import shutil
import subprocess
import sys
import textwrap
from dataclasses import replace
from pathlib import Path

import pytest

import xhw

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))

#: spec_id of the contracts each entry point passed to xHW before the factories moved to
#: profiles.py (examples/_data.py and the hand-written quickstart of the 0.1.0 publication)
EXPECTED = {
    "quickstart.grid": "sha256:29cb6bf31aab617bdbcf0b1b11ee3fcf70df65bf706a384c58d06359c2c9b961",
    "quickstart.source": "sha256:1ed772e44b205c2eef264be50b290a01dbcc0615b91df27a3f275e5fe8af4006",
    "quickstart.baseline":
        "sha256:e06d6eeb3213de0b48b325527061727204608e4f1d96ae9136da2f22dc18912f",
    "quickstart.definition":
        "sha256:4afd5d9d912606ce3f1938cce7d3e2f8175d86b9979edf1b523d334a15eecd38",
    "synthetic.grid": "sha256:a89fc1b38a1470bf47ac24c92a9b542c40057d34ad93d8a0783dac232495800c",
    "synthetic.source": "sha256:8e195546766fc7ca85dcb73a52d7730862e2109c8fe049c50d624c89eb0828e9",
    "synthetic.baseline": "sha256:f8855acb06a78c401ae65215e124c8518f5e6a3013bad57e11f325dff0e47eb4",
    "synthetic.definition":
        "sha256:be72a62bbb06c252959da50b0d2bdb8cd169f1dd9605bf3af59f8009bd73af6f",
    "synthetic_peru.grid":
        "sha256:90c2771cffd6fcd7f08a9ef211716c05a4f838ff7f4c98f53f6f9a719f5441a2",
    "synthetic_peru.source":
        "sha256:45e54900055b9174e8a0c83c43f0d634f0c50feb80bebdca14a717f9e85a0ee0",
    "synthetic_peru.baseline":
        "sha256:32bc6dc9f24e6ca03fb5349221f8fa1c9b62fa287c463167e09a2228df1ca0f0",
    "synthetic_peru.definition":
        "sha256:4afd5d9d912606ce3f1938cce7d3e2f8175d86b9979edf1b523d334a15eecd38",
    "synthetic_peru.detrended_baseline":
        "sha256:b4f40cfb9d9f72bf378cb0ef1ed5d95f0715cc5f3cf63b1ea98a84ea86ff1baa",
    "synthetic_peru.cold_definition":
        "sha256:29c28db7d30741f0a8e88f8718db955eeac2bf275826dbd2515fea521fae1219",
    "example_profiles.mhw":
        "sha256:4afd5d9d912606ce3f1938cce7d3e2f8175d86b9979edf1b523d334a15eecd38",
    "example_profiles.mcs":
        "sha256:29c28db7d30741f0a8e88f8718db955eeac2bf275826dbd2515fea521fae1219",
    "example_profiles.ahw_tx90":
        "sha256:67583a7e3388b690fd9b2637d9e9232bdf2c3b6ec9287d6995651e2ba3e9b0e2",
    "example_profiles.ahw_tn90":
        "sha256:b82d0e01a1bc9a4503f14c5104285331d82df8917460765b8c897354323b8eb4",
    "example_profiles.ahw_txtn90":
        "sha256:3ee8380cf578bc3e97a53747b708f22b95bbbd81032adfa06ad7bc39874d7286",
    "example_profiles.ahw_tx_then_tn90":
        "sha256:2d208c4636648b6896a5d8dc292afea42b79b71e78a99a8dbb11667b722eb29f",
}


def contracts(prefix, grid, baseline, definition):
    return {f"{prefix}.grid": grid.spec_id, f"{prefix}.source": baseline.source.spec_id,
            f"{prefix}.baseline": baseline.spec_id, f"{prefix}.definition": definition.spec_id}


def test_quickstart_passes_the_same_contracts(monkeypatch, capsys):
    """the contracts the real entry point hands to fit_baseline, captured while it runs."""
    import quickstart

    captured = {}
    real = xhw.fit_baseline

    def spy(ds, **kwargs):
        captured.update(kwargs)
        return real(ds, **kwargs)

    monkeypatch.setattr(quickstart.xhw, "fit_baseline", spy)
    quickstart.main()
    assert "known 10-day synthetic event detected" in capsys.readouterr().out
    got = contracts("quickstart", captured["grid"], captured["baseline"], captured["definition"])
    assert got == {k: v for k, v in EXPECTED.items() if k.startswith("quickstart.")}


def test_the_synthetic_inputs_keep_their_contracts():
    from profiles import example_profiles, marine_definition
    from synthetic_data import synthetic_inputs, synthetic_peru_inputs

    _, grid, baseline, definition = synthetic_inputs()
    got = contracts("synthetic", grid, baseline, definition)
    assert definition.category_scheme is None            # the hand-checked case has no categories
    _, grid, baseline, definition = synthetic_peru_inputs()
    got |= contracts("synthetic_peru", grid, baseline, definition)
    got["synthetic_peru.detrended_baseline"] = replace(baseline, method="detrended").spec_id
    got["synthetic_peru.cold_definition"] = marine_definition(cold=True).spec_id
    got |= {f"example_profiles.{k}": v.spec_id for k, v in example_profiles().items()}
    assert got == {k: v for k, v in EXPECTED.items() if not k.startswith("quickstart.")}


def test_profiles_is_self_contained(tmp_path):
    """a copy of profiles.py alone, in a clean interpreter without the examples folder."""
    shutil.copy(EXAMPLES / "profiles.py", tmp_path / "profiles.py")
    code = textwrap.dedent(f"""
        import sys
        from pathlib import Path
        examples = Path({str(EXAMPLES)!r}).resolve()
        assert not any(Path(p or ".").resolve() == examples for p in sys.path), sys.path
        sys.path.insert(0, {str(tmp_path)!r})
        import profiles
        import xhw
        assert Path(profiles.__file__).resolve().parent == Path({str(tmp_path)!r}).resolve()
        source = xhw.SourceRef(dataset_id="x", variable="sst", accessed="2026-01-01",
                               product_status="final")
        profiles.surface_grid(product="p", resolution="r")
        profiles.point_grid(product="p")
        profiles.marine_definition(cold=True)
        profiles.fixed_baseline(source, atmospheric=True)
        assert len(profiles.example_profiles()) == 6
        assert "synthetic_data" not in sys.modules and "_report" not in sys.modules
        print("ok")
    """)
    done = subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


@pytest.mark.parametrize("missing", ["product", "resolution"])
def test_surface_grid_needs_the_product_and_its_resolution(missing):
    from profiles import surface_grid

    given = {"product": "p", "resolution": "r"}
    del given[missing]
    with pytest.raises(TypeError, match=missing):
        surface_grid(**given)


def test_every_factory_argument_reaches_its_contract():
    from profiles import fixed_baseline, marine_definition, point_grid, surface_grid

    grid = surface_grid(product="NOAA OISST v2.1", resolution="0.25 degree", lat="y", lon="x",
                        area="areacello", domain="air_over_ocean", domain_mask="sea")
    assert grid.spatial_dims == ("y", "x") and grid.coords.lat == "y" and grid.coords.lon == "x"
    assert grid.cell_measure.var == "areacello" and grid.domain_mask == "sea"
    assert grid.domain == "air_over_ocean"
    assert grid.native.product == "NOAA OISST v2.1" and grid.native.resolution == "0.25 degree"
    point = point_grid(product="buoy", resolution="1 site", lat="latitude", lon="longitude",
                       domain="land", domain_mask="valid_site")
    assert point.support == "point" and point.native.product == "buoy"
    assert point.native.resolution == "1 site" and point.domain == "land"
    assert (point.coords.lat, point.coords.lon) == ("latitude", "longitude")
    assert point.domain_mask == "valid_site"

    heat = marine_definition(percentile=95, min_duration_days=3, max_gap_days=0,
                             variable="sea_water_temperature")
    assert (heat.percentile, heat.min_duration_days, heat.max_gap_days) == (95.0, 3, 0)
    assert heat.variable == "sea_water_temperature"
    assert heat.tail == "upper" and marine_definition(cold=True).percentile == 10.0
    assert marine_definition().percentile == 90.0

    source = xhw.SourceRef(dataset_id="x", variable="sst", accessed="2026-01-01",
                           product_status="final")
    assert fixed_baseline(source).min_samples == 264
    assert fixed_baseline(source, atmospheric=True).min_samples == 360
    short = fixed_baseline(source, "2001-01-01", "2010-12-31", min_samples=88)
    assert short.min_samples == 88 and short.reference_period == ("2001-01-01", "2010-12-31")
