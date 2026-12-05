"""Tests of the summary code: the mean over runs, bootstrap intervals, comparisons.

The tests score made-up predictions on a made-up period of five years on an
8 x 8 grid, in the same way as ``scripts/evaluate.py``, and then check the
summaries against values worked out directly.
"""

import statistics

import pytest
import torch

from nzrain.climatology import fit_climatology
from nzrain.data import Period
from nzrain.evaluate import climatology_crps, score_crps, score_point
from nzrain.summary import (
    bootstrap_model,
    bootstrap_run,
    compare_models,
    percentile_interval,
    summarise_model,
)

from .test_evaluate import LAND, noisy_prediction, toy_period


def scored(pred: torch.Tensor, period: Period) -> tuple[dict, dict, dict]:
    """Score a prediction the way ``scripts/evaluate.py`` does.

    Parameters
    ----------
    pred : torch.Tensor, shape (T, H, W)
        Predicted rainfall for every day of the period.
    period : Period
        The period, whose rainfall is the truth.

    Returns
    -------
    scores : dict
        The scores of each area, as saved in a run's ``scores.json``.
    per_day : dict
        The daily values, as saved for the bootstrap.
    per_year : dict
        The yearly maps, as saved for the bootstrap.
    """
    # The point scores, with their daily values and yearly maps.
    point = score_point(pred, period.y, period, LAND)

    # Climatology made from the period itself: good enough for a made-up test.
    clim = fit_climatology(period.y, period.months)
    crps_clim = climatology_crps(clim, period)

    # The CRPS of a single value is its absolute error.
    crps = score_crps((pred - period.y).abs(), crps_clim, period, LAND)

    # Put each area's point scores and CRPS scores together.
    scores = {area: {**point[area], **crps[area]} for area in ("domain", "land")}
    per_day = {
        "years": point["per_day"]["years"],
        "domain": {**point["per_day"]["domain"], **crps["per_day"]["domain"]},
        "land": {**point["per_day"]["land"], **crps["per_day"]["land"]},
    }
    return scores, per_day, point["per_year"]


def test_percentile_interval_holds_the_middle_of_the_replicates():
    """Check the interval on replicates whose percentiles are known."""
    # The numbers 0 to 1000 in a shuffled order: the 2.5th percentile is 25 and
    # the 97.5th is 975, whatever the order.
    replicates = torch.arange(1001.0)[torch.randperm(1001, generator=torch.Generator())]
    low, high = percentile_interval(replicates)

    assert low == pytest.approx(25.0)
    assert high == pytest.approx(975.0)


def test_bootstrap_run_centres_on_the_scores():
    """Check that the replicates of every score scatter around the real score.

    Each replicate is the score on a period of resampled years, so the
    replicates should lie around the score of the real period and differ from
    each other.
    """
    period = toy_period(1979, 1983)
    scores, per_day, per_year = scored(noisy_prediction(period), period)
    boot = bootstrap_run(per_day, per_year, LAND, n_boot=400, seed=0)

    for area in ("domain", "land"):
        for name in ("mae", "rmse", "crps", "crps_climatology", "bias_sdii", "bias_rx1day"):
            replicates = boot[area][name]

            # One value per replicate, and the real score inside their range.
            assert replicates.shape == (400,)
            assert replicates.min() < scores[area][name] < replicates.max(), (area, name)


def test_bootstrap_model_averages_the_runs_replicate_by_replicate():
    """Check the bootstrap of a model with two runs against its runs' own bootstraps."""
    period = toy_period(1979, 1983)

    # Two "runs": predictions with different random errors.
    _, per_day_a, per_year_a = scored(noisy_prediction(period, seed=1), period)
    _, per_day_b, per_year_b = scored(noisy_prediction(period, seed=2), period)

    # Each run alone, and the two together, on the same resampled years.
    boot_a = bootstrap_run(per_day_a, per_year_a, LAND, n_boot=50, seed=3)
    boot_b = bootstrap_run(per_day_b, per_year_b, LAND, n_boot=50, seed=3)
    runs = [(per_day_a, per_year_a), (per_day_b, per_year_b)]
    both = bootstrap_model(runs, LAND, n_boot=50, seed=3)

    for area in ("domain", "land"):
        for name in ("mae", "rmse", "bias_mean", "crps"):
            expected = (boot_a[area][name] + boot_b[area][name]) / 2
            assert torch.allclose(both[area][name], expected), (area, name)

        # The skill of each replicate comes from the mean CRPS of the runs.
        skill = 1 - both[area]["crps"] / both[area]["crps_climatology"]
        assert torch.allclose(both[area]["skill"], skill)


def test_bootstrap_without_daily_crps_leaves_the_crps_scores_out():
    """Check the bootstrap of values that have no CRPS, such as maps of single draws.

    A map of single random draws is scored with the point scores only. Its
    saved daily values hold the errors but no CRPS, so its bootstrap must give
    the point scores and leave out the CRPS and the skill.
    """
    period = toy_period(1979, 1983)
    _, per_day, per_year = scored(noisy_prediction(period), period)

    # Drop the daily CRPS values, as for a map of draws.
    for area in ("domain", "land"):
        del per_day[area]["crps"]
        del per_day[area]["crps_climatology"]

    boot = bootstrap_model([(per_day, per_year)], LAND, n_boot=50, seed=0)

    for area in ("domain", "land"):
        assert {"mae", "rmse", "bias_sdii", "bias_rx1day"} <= set(boot[area])
        assert not {"crps", "crps_climatology", "skill"} & set(boot[area])


def test_summarise_model_gives_mean_spread_and_interval():
    """Check the summary of three made-up runs against values worked out by hand."""
    # Three runs' scores. "wasserstein" has no bootstrap replicates.
    values = {"mae": [2.0, 2.5, 3.0], "wasserstein": [1.0, 1.0, 4.0]}
    run_scores = [
        {area: {name: runs[i] for name, runs in values.items()} for area in ("domain", "land")}
        for i in range(3)
    ]

    # Made-up replicates of the mean MAE: the numbers 0 to 1000.
    boot = {area: {"mae": torch.arange(1001.0)} for area in ("domain", "land")}
    summary = summarise_model(run_scores, boot)

    mae = summary["land"]["mae"]
    assert mae["runs"] == [2.0, 2.5, 3.0]
    assert mae["mean"] == pytest.approx(2.5)
    assert mae["sd"] == pytest.approx(statistics.stdev([2.0, 2.5, 3.0]))
    assert (mae["min"], mae["max"]) == (2.0, 3.0)
    assert mae["ci"] == pytest.approx([25.0, 975.0])

    # A score without replicates has a mean and a spread but no interval.
    assert summary["domain"]["wasserstein"]["mean"] == pytest.approx(2.0)
    assert summary["domain"]["wasserstein"]["ci"] is None


def test_summarise_model_with_one_run_has_no_spread():
    """Check that a single run, such as climatology, gets no standard deviation."""
    run_scores = [{area: {"mae": 4.0} for area in ("domain", "land")}]
    boot = {area: {"mae": torch.tensor([3.0, 4.0, 5.0])} for area in ("domain", "land")}
    summary = summarise_model(run_scores, boot)

    assert summary["domain"]["mae"]["mean"] == 4.0
    assert summary["domain"]["mae"]["sd"] is None


def test_paired_difference_removes_what_the_models_share():
    """Check the paired comparison on two models that differ by a known amount.

    Model B's prediction is model A's plus 1 mm in every cell on every day. Model
    A's bias of the mean changes from one resampled period to the next, but the
    difference between the two models is 1 mm in all of them. A paired interval
    shows that: both of its ends are 1 mm. Comparing the two models' separate
    intervals would hide it.
    """
    period = toy_period(1979, 1983)
    pred_a = noisy_prediction(period)
    scores_a, per_day_a, per_year_a = scored(pred_a, period)
    scores_b, per_day_b, per_year_b = scored(pred_a + 1.0, period)

    # Both models on the same resampled years.
    boot_a = bootstrap_model([(per_day_a, per_year_a)], LAND, n_boot=200, seed=5)
    boot_b = bootstrap_model([(per_day_b, per_year_b)], LAND, n_boot=200, seed=5)
    summary_a = summarise_model([scores_a], boot_a)
    summary_b = summarise_model([scores_b], boot_b)
    difference = compare_models(summary_b, boot_b, summary_a, boot_a)

    for area in ("domain", "land"):
        entry = difference[area]["bias_mean"]

        # B minus A is 1 mm, and so are both ends of the paired interval.
        assert entry["difference"] == pytest.approx(1.0, abs=1e-4)
        assert entry["ci"] == pytest.approx([1.0, 1.0], abs=1e-4)

        # Each model's own interval is much wider than that.
        low, high = summary_a[area]["bias_mean"]["ci"]
        assert high - low > 0.01

    # A score that is not bootstrapped has a difference but no interval.
    assert difference["domain"]["wasserstein"]["ci"] is None
