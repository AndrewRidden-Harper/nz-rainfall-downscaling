"""Tests of the loss study's script: the fixed-value case and the wet-day share.

They run on a few made-up numbers, without any data files.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch

from nzrain.data import Period

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "loss_study.py"


@pytest.fixture(scope="module")
def study() -> ModuleType:
    """Load the script as a module, so that its functions can be called."""
    spec = importlib.util.spec_from_file_location("loss_study", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_period(y: torch.Tensor, months: list[int]) -> Period:
    """Make a period that holds only rainfall and calendar months.

    Parameters
    ----------
    y : torch.Tensor, shape (T, H, W)
        Rainfall for T days.
    months : list of int
        The calendar month of each day.

    Returns
    -------
    Period
        A period whose other fields are empty placeholders.
    """
    n = len(months)
    return Period(
        x=torch.zeros(n, 1, 1, 1),
        y=y,
        time=np.arange(n),
        years=np.zeros(n, dtype=int),
        months=np.array(months),
        nan_days=np.zeros(n, dtype=bool),
    )


def test_wet_day_share_counts_days_of_one_mm_or_more(study):
    """Check the share of wet days on four values, with and without a mask.

    The values are 0, 1, 2.5 and 0.9 mm. Two of the four are 1 mm or more, so
    the share is 0.5. With only the first cell counted (0 and 2.5) it is also
    0.5; with only the second (1 and 0.9) it is 0.5 as well, because exactly
    1 mm counts as wet and 0.9 does not.
    """
    rain = torch.tensor([[[0.0, 1.0]], [[2.5, 0.9]]])
    assert study.wet_day_share(rain) == pytest.approx(0.5)
    assert study.wet_day_share(rain, torch.tensor([[True, False]])) == pytest.approx(0.5)
    assert study.wet_day_share(rain, torch.tensor([[False, True]])) == pytest.approx(0.5)

    # No rain anywhere: no wet days.
    assert study.wet_day_share(torch.zeros(3, 2, 2)) == 0.0


def test_fixed_values_are_the_mean_and_the_median_of_the_month(study):
    """Check the fixed-value case on one cell with skewed rain.

    The fitting days of January have 0, 0, 0, 0 and 10 mm at the one cell:
    mean 2, median 0. The early-stopping days of January have 0 and 10 mm.

    - Predicting the mean, 2: errors +2 and -8. MAE 5, RMSE sqrt((4 + 64) / 2),
      bias (2 + 2) / 2 - 5 = -3.
    - Predicting the median, 0: errors 0 and -10. MAE 5, RMSE sqrt(100 / 2),
      bias -5.

    The median's RMSE is the larger and its bias the more negative, which is
    the pattern the real data show. February's fitting days have other values,
    to check that months are kept apart.
    """
    fit = make_period(
        torch.tensor([0.0, 0.0, 0.0, 0.0, 10.0, 7.0, 7.0]).reshape(7, 1, 1),
        [1, 1, 1, 1, 1, 2, 2],
    )
    val = make_period(torch.tensor([0.0, 10.0]).reshape(2, 1, 1), [1, 1])
    land = torch.tensor([[True]])

    scores = study.fixed_value_scores(fit, val, land)

    mean = scores["mean"]["domain"]
    assert mean["mae"] == pytest.approx(5.0)
    assert mean["rmse"] == pytest.approx(np.sqrt(34.0))
    assert mean["bias_mean"] == pytest.approx(-3.0)

    median = scores["median"]["domain"]
    assert median["mae"] == pytest.approx(5.0)
    assert median["rmse"] == pytest.approx(np.sqrt(50.0))
    assert median["bias_mean"] == pytest.approx(-5.0)

    # The mean (2 mm) is a wet day every day; the median (0 mm) never is; the
    # truth is wet on one day of two.
    assert scores["mean"]["domain"]["wet_share"] == 1.0
    assert scores["median"]["domain"]["wet_share"] == 0.0
    assert scores["truth"]["domain"]["wet_share"] == pytest.approx(0.5)
    assert scores["truth"]["domain"]["mean_rain"] == pytest.approx(5.0)

    # With one cell, and that cell land, the land scores equal the domain's.
    assert scores["mean"]["land"] == pytest.approx(scores["mean"]["domain"])


def test_tables_have_a_column_per_loss_and_a_row_per_score(study):
    """Check the layout of the table of networks on made-up runs."""

    def run(kind: str, mae: float) -> dict:
        area = {
            "mae": mae,
            "rmse": 5.0,
            "bias_mean": -0.1,
            "bias_sdii": -2.0,
            "bias_rx1day": -20.0,
            "wet_share": 0.3,
            "wasserstein": 0.6,
            "ralsd": 70.0,
        }
        return {
            "kind": kind,
            "lr": 1e-3,
            "patience": 15,
            "epochs": 40,
            "domain": dict(area),
            "land": {k: v for k, v in area.items() if k != "ralsd"},
        }

    models = {"unet-mse": [run("mse", 2.0), run("mse", 2.2)], "unet-mae": [run("mae", 1.9)]}
    truth = {"domain": {"wet_share": 0.353}, "land": {"wet_share": 0.43}}

    lines = study.networks_table("domain", models, truth)
    # A heading, a rule, and one row for each of the eight scores.
    assert len(lines) == 2 + 8
    assert "Squared error (2 runs)" in lines[0] and "Absolute error (1 runs)" in lines[0]
    # The first row: the mean of 2.0 and 2.2 with their standard deviation.
    assert "2.100 (0.141)" in lines[2]
    # The wet-day row carries the truth's share.
    assert any("0.353" in line for line in lines)

    # Over land there is no RALSD row.
    assert len(study.networks_table("land", models, truth)) == 2 + 7
