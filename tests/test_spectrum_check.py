"""Tests for ``scripts/spectrum_check.py``: the breakdown of RALSD by spatial scale.

The tests use small made-up maps for which the answer is known: identical maps,
maps that are simply louder, and maps with their fine detail removed.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import xarray as xr

from nzrain.benchmark import diagnostics

# The script's file. It is not part of the installed package, so it is loaded
# from its path.
SCRIPT = Path(__file__).parents[1] / "scripts" / "spectrum_check.py"


def load_script() -> ModuleType:
    """Load ``scripts/spectrum_check.py`` as a module, without running its ``main``.

    Returns
    -------
    types.ModuleType
        The script's module, whose functions can then be called.
    """
    spec = importlib.util.spec_from_file_location("spectrum_check", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def noise_maps() -> np.ndarray:
    """Make 6 days of random 128 x 128 maps, the same every time.

    Returns
    -------
    numpy.ndarray, shape (6, 128, 128)
        Random values with variation at every spatial scale.
    """
    return np.random.default_rng(0).normal(size=(6, 128, 128))


def test_identical_maps_have_no_difference_at_any_scale():
    """Check that a prediction equal to the truth differs by 0 dB in every ring."""
    script = load_script()
    truth = noise_maps()

    differences = script.ring_differences(truth, truth.copy())

    # One number per ring of the spectrum: 90 rings on a 128 x 128 grid.
    assert differences.shape == (90,)
    assert np.allclose(differences, 0.0)


def test_twice_the_amplitude_is_six_decibels_at_every_scale():
    """Check the sign and the size of the difference for a known case.

    Doubling every value multiplies the power at every scale by 4, which is
    +6.02 dB. The sign must be positive: the prediction varies more.
    """
    script = load_script()
    truth = noise_maps()

    differences = script.ring_differences(truth, 2.0 * truth)

    assert np.allclose(differences, 10.0 * np.log10(4.0))


def test_the_breakdown_adds_up_to_the_benchmark_ralsd():
    """Check that the breakdown is of the number the benchmark's function gives.

    The prediction here is the truth with its fine detail smoothed away: each
    2 x 2 block of cells is replaced by its mean. Its RALSD, computed from the
    ring-by-ring differences, must equal the benchmark's own `ralsd`, the
    bands' shares must add up to 1, and the smoothing must show up as less
    variation at the finest scales.
    """
    script = load_script()
    truth = noise_maps()

    # Average over 2 x 2 blocks, then repeat each mean over its block.
    blocks = truth.reshape(6, 64, 2, 64, 2).mean(axis=(2, 4))
    smooth = blocks.repeat(2, axis=1).repeat(2, axis=2)

    summary = script.band_summary(script.ring_differences(truth, smooth))

    # The benchmark's number for the same two sets of maps.
    days = np.arange(6)
    x0 = xr.Dataset({"pr": (("time", "lat", "lon"), truth)}, coords={"time": days})
    x1 = xr.Dataset({"pr": (("time", "lat", "lon"), smooth)}, coords={"time": days})
    expected = diagnostics.ralsd(*diagnostics.psd(x0, x1, var="pr"))
    assert summary["ralsd"] == pytest.approx(expected)

    # The bands cover every ring exactly once, so their shares add up to 1.
    names = [name for name, _, _ in script.BANDS]
    assert sum(summary[name]["share"] for name in names) == pytest.approx(1.0)

    # Smoothing removes variation at the finest scales and leaves the largest
    # scales almost untouched.
    assert summary["under 2 cells"]["mean_db"] < -3.0
    assert abs(summary["over 16 cells"]["mean_db"]) < 0.5


def test_report_keeps_maps_of_draws_apart_and_says_what_they_are():
    """Check that rows made from maps of single draws form a group of their own.

    Two runs of one network, each with a row for its mean prediction and a row
    for its map of draws. The report must give the predictions and the draws
    one mean row each, and add the note that explains what a map of draws is.
    """
    script = load_script()

    def row(name: str, db: float) -> dict:
        """Make a run's summary with the same difference at every ring."""
        return {"name": name, **script.band_summary(np.full(90, db))}

    rows = [
        row("net-bg-seed0", -2.0),
        row("net-bg-seed1", -4.0),
        row(script.draws_name("net-bg-seed0"), 6.0),
        row(script.draws_name("net-bg-seed1"), 8.0),
    ]
    text = script.report(rows, "1979 to 1980", "abc")

    # One bold row per group: RALSD is the mean of the squares, (4 + 16) / 2
    # and (36 + 64) / 2.
    assert "| **net-bg: mean of 2 runs** | 10.0 |" in text
    assert "| **net-bg-draws: mean of 2 runs** | 50.0 |" in text

    # The note on draws is there, and only when there are such rows.
    assert "the cells drawn independently" in text
    assert "the cells drawn independently" not in script.report(rows[:2], "1979 to 1980", "abc")
