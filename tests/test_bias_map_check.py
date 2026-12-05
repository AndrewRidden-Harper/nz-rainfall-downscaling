"""Tests for ``scripts/bias_map_check.py``: what a network's runs share in their bias.

The functions are given made-up bias maps whose shared part and differing part
are known, so that every number can be worked out by hand.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
import torch

from nzrain.evaluate import score_point

from .test_evaluate import LAND, noisy_prediction, toy_period

# The script's file. It is not part of the installed package, so it is loaded
# from its path.
SCRIPT = Path(__file__).parents[1] / "scripts" / "bias_map_check.py"


def load_script() -> ModuleType:
    """Load ``scripts/bias_map_check.py`` as a module, without running its ``main``.

    Returns
    -------
    types.ModuleType
        The script's module, whose functions can then be called.
    """
    spec = importlib.util.spec_from_file_location("bias_map_check", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bias_map_from_yearly_sums_is_the_mean_error():
    """Check the map rebuilt from the saved yearly sums against the predictions.

    The script never sees the predictions, only each year's sum of errors. The
    map it builds from them must be the mean of the prediction minus the truth,
    and its mean absolute value must be the score that `score_point` reports.
    """
    script = load_script()
    period = toy_period(1979, 1981)
    pred = noisy_prediction(period)
    scores = score_point(pred, period.y, period, LAND)

    rebuilt = script.bias_map(scores["per_year"])

    assert torch.allclose(rebuilt.float(), (pred - period.y).mean(dim=0), atol=1e-5)
    assert rebuilt[LAND].abs().mean().item() == pytest.approx(
        scores["land"]["abs_bias_mean"], rel=1e-5
    )


def test_runs_that_disagree_cancel_in_the_mean_map():
    """Check the shared part and the differing part on maps made for the purpose.

    Four runs on the 8 x 8 grid. Every run is 0.5 mm/day too wet everywhere
    (the shared part). On top of that, at the land cells, two runs are 2 mm/day
    wetter and two are 2 mm/day drier (the part that differs). Then over land:

    - each run's own mean absolute bias is 2.5 or 1.5, so 2.0 on average;
    - the mean map is 0.5 everywhere, so its score is 0.5;
    - no cell of the mean map is off by more than 1 mm/day, although in every
      run all 24 land cells are.
    """
    script = load_script()

    maps = torch.full((4, 8, 8), 0.5)
    maps[:2, LAND] += 2.0
    maps[2:, LAND] -= 2.0

    # Count the top two rows of the land as high ground.
    high = LAND.clone()
    high[2:] = False

    out = script.compare_runs(maps, LAND, high)

    assert out["own"] == pytest.approx(2.0)
    assert out["of_mean_map"] == pytest.approx(0.5)
    assert out["of_mean_map_domain"] == pytest.approx(0.5)
    assert (out["too_wet"], out["too_dry"]) == (0, 0)
    assert out["too_wet_runs"] == [24, 24, 0, 0]
    assert out["too_dry_runs"] == [0, 0, 24, 24]

    # Over high ground the mean map is +0.5, and single runs are +2.5 or -1.5.
    assert out["high_mean"] == pytest.approx(0.5)
    assert out["high_runs"] == pytest.approx([2.5, 2.5, -1.5, -1.5])

    # Between the four runs, each land cell has the values 2.5, 2.5, -1.5 and
    # -1.5, whose standard deviation (dividing by N - 1) is 2.309.
    assert out["sd_between_runs"] == pytest.approx(2.3094, abs=1e-4)


def test_report_has_one_row_per_model_in_each_table():
    """Check that the document gives each model's numbers in both tables."""
    script = load_script()
    maps = torch.full((2, 8, 8), 0.5)
    rows = {"net": {"n_runs": 2, **script.compare_runs(maps, LAND, LAND)}}
    facts = {"years": "1981 to 2000", "n_land": 24, "n_high": 24, "height": 1000.0, "commit": "abc"}

    lines = script.report(rows, facts).splitlines()

    assert "| net | 2 | 0.500 | 0.500 | 0.000 | 0.500 | 0.500 |" in lines
    assert "| net | 0 | 0 to 0 | 0 | 0 to 0 | +0.50 | +0.50 to +0.50 |" in lines
