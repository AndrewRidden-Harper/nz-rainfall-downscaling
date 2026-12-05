"""Tests for ``scripts/wet_bias_check.py``: how its table groups the runs.

Nothing is predicted here. The tests give the report made-up results, with
numbers chosen so that each group's mean can be worked out by hand.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
import torch

# The script's file. It is not part of the installed package, so it is loaded
# from its path.
SCRIPT = Path(__file__).parents[1] / "scripts" / "wet_bias_check.py"


def load_script() -> ModuleType:
    """Load ``scripts/wet_bias_check.py`` as a module, without running its ``main``.

    Returns
    -------
    types.ModuleType
        The script's module, whose functions can then be called.
    """
    spec = importlib.util.spec_from_file_location("wet_bias_check", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def made_up_row(name: str, raw_mean: float) -> dict:
    """Make one run's result as `output_means` would, from its raw mean.

    Parameters
    ----------
    name : str
        The run's name.
    raw_mean : float
        The mean of its raw outputs, in mm/day.

    Returns
    -------
    dict
        The result, for a true mean of 3 mm/day (0.25 of it in amounts of
        1 mm or less), with a tenth of the outputs negative and half a
        millimetre added by setting them to 0.
    """
    return {
        "name": name,
        "true_mean": 3.0,
        "raw_mean": raw_mean,
        "negative_share": 0.1,
        "clipped_mean": raw_mean + 0.5,
        "raw_bias": raw_mean - 3.0,
        "clipped_bias": raw_mean + 0.5 - 3.0,
        "added": 0.5,
        "true_mean_small": 0.25,
    }


def test_report_gives_each_network_its_own_mean_row():
    """Check that runs are grouped by network and averaged within their group.

    One mean over the runs of two different networks would describe neither.
    """
    script = load_script()

    # Two runs of one network, with raw means 2 and 4, and one of another, with 5.
    rows = [
        made_up_row("neta-mse-seed0", 2.0),
        made_up_row("neta-mse-seed1", 4.0),
        made_up_row("netb-mse-seed0", 5.0),
    ]
    lines = script.report(rows, "abc").splitlines()

    # The table's rows, in order: the lines that start a table row, after the
    # heading row and the row of dashes.
    table = [line for line in lines if line.startswith("| ")][1:]
    names = [line.split("|")[1].strip() for line in table]
    assert names == [
        "neta-mse-seed0",
        "neta-mse-seed1",
        "**neta-mse: mean of 2 runs**",
        "netb-mse-seed0",
        "**netb-mse: mean of 1 runs**",
    ]

    # The first network's mean row: raw mean 3.000, which is no bias at all.
    assert "| 3.000 | +0.000 |" in table[2]

    # The second network's mean row is its single run's.
    assert "| 5.000 | +2.000 |" in table[4]


def test_distribution_network_has_nothing_set_to_zero():
    """Check the rows of a network that predicts a distribution.

    Its "raw output" is the mean of each distribution, which cannot be
    negative. So no output is negative and setting negatives to 0 adds nothing.
    """
    script = load_script()

    # Three days on a 2 x 2 grid with a 40% chance of a wet day that averages
    # 1 + 0.8 x 10 = 9 mm: the mean is 3.6 mm everywhere.
    params = torch.tensor([0.4, 0.8, 10.0]).view(1, 3, 1, 1).expand(3, 3, 2, 2)
    raw = script.rain_before_clipping(params, "bg")
    assert raw.shape == (3, 2, 2)

    result = script.output_means(raw, torch.full((3, 2, 2), 3.0))

    assert result["raw_mean"] == pytest.approx(3.6)
    assert result["negative_share"] == 0.0
    assert result["added"] == 0.0
    assert result["raw_bias"] == pytest.approx(0.6)


def test_rain_in_small_amounts_is_measured_and_reported():
    """Check the part of the true mean that falls in amounts of 1 mm or less.

    A Bernoulli-gamma distribution counts such amounts as no rain, so its mean
    cannot include them. The check measures how much rain that is, and the
    document says so.
    """
    script = load_script()

    # Four values of true rain: 0.5 and 1.0 mm count as small, 2 and 4.5 do
    # not. Their mean is 2 mm, of which (0.5 + 1.0) / 4 = 0.375 is small.
    truth = torch.tensor([[[0.5, 1.0, 2.0, 4.5]]])
    result = script.output_means(torch.zeros(1, 1, 4), truth)
    assert result["true_mean"] == pytest.approx(2.0)
    assert result["true_mean_small"] == pytest.approx(0.375)

    # The document gives the amount, from the first row.
    text = script.report([made_up_row("net-bg-seed0", 2.9)], "abc")
    assert "0.250 mm/day falls in amounts of 1 mm or less" in text
