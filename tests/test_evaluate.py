"""Tests of the evaluation code: predicting a period and scoring the predictions.

Most tests use a made-up two-year period on an 8 x 8 grid, and predictions whose
right scores can be worked out by hand: a perfect forecast, the truth plus a
constant, or the truth plus a constant over land only.
"""

import numpy as np
import pytest
import torch
import xarray as xr
from scipy.stats import gamma
from torch import nn

from nzrain.benchmark import diagnostics
from nzrain.climatology import fit_climatology
from nzrain.data import Period, load_period, load_training_split
from nzrain.evaluate import (
    bg_crps,
    bg_draw,
    bootstrap_cell_scores,
    cell_scores_from_years,
    climatology_crps,
    climatology_draw,
    climatology_wet_probability,
    distribution_checks,
    load_evaluation_period,
    predict_period,
    score_crps,
    score_draws,
    score_point,
    wet_day_check,
)
from nzrain.losses import bg_mean, bg_sample
from nzrain.models import predict_rain
from nzrain.scores import bootstrap_years, crps_ensemble

from .conftest import days

# The "land" of the made-up grid: the 3 left-hand columns, so 24 of the 64 cells.
LAND = torch.zeros(8, 8, dtype=torch.bool)
LAND[:, :3] = True

# The names of the scores that `score_point` reports for both areas.
POINT_SCORES = [
    "mae",
    "rmse",
    "bias_mean",
    "abs_bias_mean",
    "bias_sdii",
    "abs_bias_sdii",
    "bias_rx1day",
    "abs_bias_rx1day",
    "wasserstein",
]


# The scores that are computed cell by cell, and so can be rebuilt from yearly maps.
CELL_SCORES = [
    "rmse",
    "bias_mean",
    "abs_bias_mean",
    "bias_sdii",
    "abs_bias_sdii",
    "bias_rx1day",
    "abs_bias_rx1day",
]


def toy_period(first_year: int = 1979, last_year: int = 1980, n_nan: int = 0, seed: int = 0):
    """Make a short period of random inputs and rainfall on an 8 x 8 grid.

    Parameters
    ----------
    first_year : int, default 1979
        First year of the period.
    last_year : int, default 1980
        Last year of the period.
    n_nan : int, default 0
        How many days, counted from the start, to flag as having a missing
        input value.
    seed : int, default 0
        Seed for the random numbers.

    Returns
    -------
    Period
        T days (365 per year) with inputs of shape (T, 15, 4, 4) and rainfall of
        shape (T, 8, 8).
    """
    # The dates, in the benchmark's calendar (no 29 February).
    time = np.array(days(first_year, last_year))

    # A random number generator started from the seed.
    rng = np.random.default_rng(seed)

    # Rainfall drawn from a gamma distribution: mostly small, sometimes large,
    # like real daily rain. About half of the values are above 1 mm.
    y = torch.from_numpy(rng.gamma(0.5, 6.0, size=(len(time), 8, 8)).astype(np.float32))

    # Inputs: plain random numbers, as if already scaled.
    x = torch.from_numpy(rng.normal(size=(len(time), 15, 4, 4)).astype(np.float32))

    # Flag the first `n_nan` days as days with a missing input.
    nan_days = np.zeros(len(time), dtype=bool)
    nan_days[:n_nan] = True

    return Period(
        x=x,
        y=y,
        time=time,
        years=np.array([t.year for t in time]),
        months=np.array([t.month for t in time]),
        nan_days=nan_days,
    )


class MeanOfInputs(nn.Module):
    """Stand in for a network: every cell's output is the mean of the day's inputs.

    The output differs from day to day, so a test can tell whether days were
    mixed up, and about half of the outputs are negative.

    Parameters
    ----------
    n_out : int
        Number of output channels: 1 for a single-value network, 3 for a
        distribution network.
    """

    def __init__(self, n_out: int):
        super().__init__()
        self.n_out = n_out

    def forward(self, x, terrain=None, terrain64=None):
        """Return the mean of each day's inputs, repeated over an 8 x 8 grid.

        Parameters
        ----------
        x : torch.Tensor, shape (B, 15, 4, 4)
            Inputs for B days.
        terrain : None
            Ignored. Present because every network is called with it.
        terrain64 : None
            Ignored, likewise.

        Returns
        -------
        torch.Tensor, shape (B, n_out, 8, 8)
            For one channel, the day's mean input in every cell. For three
            channels, valid Bernoulli-gamma parameters made from that mean: a
            probability between 0 and 1, and a shape and a scale above 0.
        """
        # One number per day: the mean over the variables and the coarse grid.
        m = x.mean(dim=(1, 2, 3))

        if self.n_out == 1:
            # One channel holding that number.
            out = m[:, None]
        else:
            # Three channels: a probability (sigmoid keeps it between 0 and 1),
            # a shape and a scale (both at least 1).
            out = torch.stack([torch.sigmoid(m), 1 + m**2, 2 + m**2], dim=1)

        # Add the two grid axes and repeat the values over the 8 x 8 grid.
        return out[:, :, None, None].expand(-1, -1, 8, 8)


def test_predict_period_joins_batches_in_day_order():
    """Check that predicting in batches gives the same maps, in the same order.

    A period is predicted a few hundred days at a time to limit memory use. The
    result must be exactly what one pass over all the days would give, or every
    score would compare a prediction with the wrong day's rainfall.
    """
    period = toy_period()
    model = MeanOfInputs(n_out=1)

    # Predict in batches of 100 days. 730 days is not a multiple of 100, so the
    # last batch is a short one.
    rain, params = predict_period(model, "mse", period, None, None, batch=100)

    # One map per day, and no distribution parameters from a single-value network.
    assert rain.shape == (730, 8, 8)
    assert params is None

    # The same as predicting all the days in one go.
    assert torch.equal(rain, predict_rain(model, "mse", period.x, None, None))

    # Rainfall is never negative, although half of the stub's outputs are.
    assert (rain >= 0).all()


def test_predict_period_returns_distribution_parameters():
    """Check that a distribution network's parameters come back with its rainfall.

    The parameters are needed later to draw random samples for the CRPS. The
    rainfall is the mean of each predicted distribution.
    """
    period = toy_period()
    model = MeanOfInputs(n_out=3)

    rain, params = predict_period(model, "bg", period, None, None, batch=100)

    # The parameters: three numbers for every day and cell, exactly as the
    # network gives them for all the days at once.
    assert params is not None
    assert params.shape == (730, 3, 8, 8)
    assert torch.equal(params, model(period.x))

    # The rainfall is the mean of the distribution those parameters describe.
    assert torch.allclose(rain, bg_mean(params))


def test_perfect_forecast_scores_zero():
    """Check that a forecast equal to the truth has zero error in every score.

    If a perfect forecast did not score zero, the scoring itself would be
    adding error, and no model's score could be trusted.
    """
    period = toy_period()

    # Score the truth against itself.
    scores = score_point(period.y, period.y, period, LAND)

    # Every error and every bias is zero, over the whole grid and over land.
    for area in ("domain", "land"):
        for name in POINT_SCORES:
            assert scores[area][name] == pytest.approx(0.0, abs=1e-6), (area, name)

    # The spectra of two identical datasets are identical too. This score exists
    # for the whole grid only.
    assert scores["domain"]["ralsd"] == pytest.approx(0.0, abs=1e-6)
    assert "ralsd" not in scores["land"]

    # The CRPS of a single-value forecast is its absolute error, here zero
    # everywhere. Climatology's CRPS is needed for the skill score.
    clim = fit_climatology(period.y, period.months)
    crps = score_crps(torch.zeros_like(period.y), climatology_crps(clim, period), period, LAND)

    # CRPS zero, and so a skill of exactly 1: all of climatology's error removed.
    for area in ("domain", "land"):
        assert crps[area]["crps"] == 0.0
        assert crps[area]["skill"] == 1.0


def test_constant_offset_gives_known_scores():
    """Check the scores of a forecast that is 2 mm too wet everywhere, every day.

    Every measure of error is then exactly 2 mm, which checks the units and that
    each score measures what its name says.
    """
    period = toy_period()

    # The truth plus 2 mm in every cell on every day.
    scores = score_point(period.y + 2.0, period.y, period, LAND)

    for area in ("domain", "land"):
        s = scores[area]

        # The typical error, by either measure, is the offset.
        assert s["mae"] == pytest.approx(2.0, abs=1e-4)
        assert s["rmse"] == pytest.approx(2.0, abs=1e-4)

        # The mean rainfall is 2 mm too high. The sign says "too wet".
        assert s["bias_mean"] == pytest.approx(2.0, abs=1e-4)
        assert s["abs_bias_mean"] == pytest.approx(2.0, abs=1e-4)

        # Each year's wettest day is 2 mm too wet as well.
        assert s["bias_rx1day"] == pytest.approx(2.0, abs=1e-4)

        # Shifting a whole distribution by 2 mm moves it a distance of 2 mm.
        assert s["wasserstein"] == pytest.approx(2.0, abs=1e-4)


def test_land_scores_use_only_land_cells():
    """Check that the land scores and the whole-grid scores differ as they should.

    The forecast is 2 mm too wet over land and perfect over the sea. Over land
    the error is 2 mm. Over the whole grid it is diluted by the 40 perfect sea
    cells: 2 mm x 24 / 64 = 0.75 mm. The same holds for the distance between the
    two distributions of values: over land every value has moved by 2 mm, and
    over the whole grid only 24 in every 64 values have.
    """
    period = toy_period()

    # Add 2 mm in the land cells only. `LAND` is turned into 0s and 1s, and its
    # (8, 8) shape is applied to every day ("broadcasting").
    pred = period.y + 2.0 * LAND.float()

    scores = score_point(pred, period.y, period, LAND)

    for name in ("mae", "rmse", "bias_mean", "wasserstein"):
        # Over land, the full 2 mm.
        assert scores["land"][name] == pytest.approx(2.0, abs=1e-4), name

        # Over the whole grid, the diluted 0.75 mm.
        assert scores["domain"][name] == pytest.approx(0.75, abs=1e-4), name


def test_wasserstein_matches_the_benchmark_function():
    """Check that the Wasserstein distance here equals the benchmark's own.

    This project computes the distance by sorting, because the benchmark's
    function needs too much memory on 20 years of maps. The two must give the
    same number, or the score could not be compared with the benchmark's.
    """
    period = toy_period()

    # A forecast with a different error in every cell and day.
    pred = toy_period(seed=1).y

    scores = score_point(pred, period.y, period, LAND)

    # The benchmark's function takes xarray Datasets with a variable named "pr".
    # First the whole grid: every value of the truth and of the forecast.
    x0 = xr.Dataset({"pr": (("time", "lat", "lon"), period.y.numpy())})
    x1 = xr.Dataset({"pr": (("time", "lat", "lon"), pred.numpy())})
    expected = diagnostics.wasserstein_distance(x0, x1, var="pr")
    assert scores["domain"]["wasserstein"] == pytest.approx(expected, rel=1e-5)

    # Then the land cells only: `[:, LAND]` lists each day's land cells along
    # one axis, here called "cell".
    x0 = xr.Dataset({"pr": (("time", "cell"), period.y[:, LAND].numpy())})
    x1 = xr.Dataset({"pr": (("time", "cell"), pred[:, LAND].numpy())})
    expected = diagnostics.wasserstein_distance(x0, x1, var="pr")
    assert scores["land"]["wasserstein"] == pytest.approx(expected, rel=1e-5)

    # The two areas differ, so the comparison above is not passing by accident.
    assert scores["land"]["wasserstein"] != pytest.approx(scores["domain"]["wasserstein"])


def test_days_with_missing_inputs_are_left_out():
    """Check that days flagged for missing inputs do not count towards any score.

    The benchmark leaves such days out. Here the forecast is perfect except on
    the 5 flagged days, where it is wrong by 1,000 mm. If those days were
    scored, no score could be zero.
    """
    # The first 5 days are flagged.
    period = toy_period(n_nan=5)

    # A perfect forecast, ruined on exactly the flagged days.
    pred = period.y.clone()
    pred[:5] += 1000.0

    scores = score_point(pred, period.y, period, LAND)

    # 730 - 5 days were scored, and the errors are all zero.
    assert scores["n_days"] == 725
    for area in ("domain", "land"):
        assert scores[area]["mae"] == pytest.approx(0.0, abs=1e-6)
        assert scores[area]["rmse"] == pytest.approx(0.0, abs=1e-6)

    # The values kept for each day cover the scored days only, and their years
    # line up with them: 360 days of 1979 and 365 of 1980.
    per_day = scores["per_day"]
    assert len(per_day["years"]) == 725
    assert len(per_day["domain"]["abs_error"]) == 725
    assert int((per_day["years"] == 1979).sum()) == 360

    # The same holds for the CRPS: a huge CRPS on the flagged days is ignored.
    field = torch.zeros_like(period.y)
    field[:5] = 1000.0
    crps = score_crps(field, torch.ones_like(period.y), period, LAND)
    assert crps["domain"]["crps"] == 0.0
    assert len(crps["per_day"]["land"]["crps"]) == 725


def test_per_day_values_average_to_the_scores():
    """Check that the values kept for each day reproduce the overall scores.

    The bootstrap by year recomputes a score from these daily values for many
    resampled sets of years. That is only right if their plain average is the
    score itself.
    """
    period = toy_period()

    # A forecast with a different error in every cell and day: the truth of a
    # second made-up period.
    pred = toy_period(seed=1).y

    scores = score_point(pred, period.y, period, LAND)
    per_day = scores["per_day"]

    for area in ("domain", "land"):
        # The mean over days of each day's mean absolute error is the MAE.
        assert per_day[area]["abs_error"].mean().item() == pytest.approx(
            scores[area]["mae"], rel=1e-5
        )

        # The mean over days of each day's mean error is the bias of the mean.
        assert per_day[area]["error"].mean().item() == pytest.approx(
            scores[area]["bias_mean"], abs=1e-5
        )

        # Squared errors are kept too, and are never negative.
        assert (per_day[area]["sq_error"] >= 0).all()

    # The daily values and their years go straight into the bootstrap, which
    # gives one mean score per resampled set of years. Those means scatter
    # around the score itself.
    boot = bootstrap_years(per_day["land"]["abs_error"], per_day["years"], n_boot=200, seed=0)
    assert boot.shape == (200,)
    assert boot.mean().item() == pytest.approx(scores["land"]["mae"], rel=0.05)


def test_single_value_crps_equals_mae():
    """Check that scoring absolute errors as CRPS gives the mean absolute error.

    The CRPS of a forecast with one value is its absolute error. This is what
    puts single-value models and distribution models on one scale.
    """
    period = toy_period()
    pred = toy_period(seed=1).y

    # The CRPS field of a single-value forecast: its absolute error in every
    # cell on every day.
    field = (pred - period.y).abs()

    crps = score_crps(field, torch.ones_like(period.y), period, LAND)
    scores = score_point(pred, period.y, period, LAND)

    for area in ("domain", "land"):
        assert crps[area]["crps"] == pytest.approx(scores[area]["mae"], rel=1e-5)


def test_climatology_scored_against_itself_has_zero_skill():
    """Check that climatology has a skill of exactly 0 against itself.

    The skill score is 1 - CRPS / (climatology's CRPS). Zero is its reference
    point: a model with skill 0 is no better than quoting the usual rain.
    """
    # Fit climatology on three earlier years, and score it on two later ones.
    fit = toy_period(1961, 1963, seed=1)
    period = toy_period()
    clim = fit_climatology(fit.y, fit.months)

    # Climatology's CRPS in every cell on every day.
    field = climatology_crps(clim, period, chunk=50)

    # Pass it as both the model and the baseline.
    crps = score_crps(field, field, period, LAND)

    for area in ("domain", "land"):
        # Its CRPS is above zero (it is not a perfect forecast)...
        assert crps[area]["crps"] > 0

        # ...it equals the baseline's, and so the skill is exactly 0.
        assert crps[area]["crps"] == crps[area]["crps_climatology"]
        assert crps[area]["skill"] == 0.0


def test_skill_is_the_share_of_climatology_error_removed():
    """Check the skill score for a model with half, and with twice, the baseline's CRPS.

    Half the CRPS is a skill of 0.5. Twice the CRPS is a skill of -1: negative
    skill means worse than climatology.
    """
    period = toy_period()

    # A made-up baseline CRPS that differs from cell to cell and day to day.
    baseline = toy_period(seed=1).y + 1.0

    # A model with half the baseline's CRPS everywhere, and one with twice it.
    better = score_crps(0.5 * baseline, baseline, period, LAND)
    worse = score_crps(2.0 * baseline, baseline, period, LAND)

    for area in ("domain", "land"):
        assert better[area]["skill"] == pytest.approx(0.5, abs=1e-6)
        assert worse[area]["skill"] == pytest.approx(-1.0, abs=1e-6)


def test_climatology_crps_in_chunks_matches_all_at_once():
    """Check that scoring climatology a few days at a time changes nothing.

    On the benchmark data the ensemble for a whole period would not fit in
    memory, so it is built and scored in chunks of days. Here the data is small
    enough to compare with doing it in one go.
    """
    fit = toy_period(1961, 1963, seed=1)
    period = toy_period()
    clim = fit_climatology(fit.y, fit.months)

    # In chunks of 7 days: 730 is not a multiple of 7, so the last chunk is short.
    chunked = climatology_crps(clim, period, chunk=7)

    # All at once: every day's ensemble of past days from its month, (M, T, H, W).
    direct = crps_ensemble(period.y, clim.ensemble(period.months))

    assert chunked.shape == (730, 8, 8)
    assert torch.allclose(chunked, direct)


def test_load_evaluation_period_scales_with_fitting_statistics(tiny_data_dir):
    """Check that each period comes back scaled by the fitting years' statistics.

    The test years must be prepared exactly as the fitting years were, using
    numbers measured on the fitting years only. Climatology, likewise, must be
    built from the fitting years only.
    """
    # What the training code loads: the split, and the scaler fitted on 1961 to 1978.
    fit, val, scaler = load_training_split(tiny_data_dir)

    # The early-stopping years are the same days, scaled the same way.
    period, clim = load_evaluation_period(tiny_data_dir, "val")
    assert set(period.years) == {1979, 1980}
    assert torch.equal(period.x, val.x)

    # Climatology holds the fitting years' days and no others: 18 years x 31
    # days of July, and the very same rainfall fields.
    assert clim.members[7].shape[0] == 18 * 31
    assert torch.equal(clim.members[7], fit.y[torch.from_numpy(fit.months == 7)])

    # The test years: read without scaling, then scaled with the same scaler.
    period, _ = load_evaluation_period(tiny_data_dir, "test_hist")
    raw = load_period(tiny_data_dir, "test_hist")
    assert set(period.years) == {1981, 1982}
    assert torch.equal(period.x, scaler.transform(raw.x))

    # The rainfall is never scaled.
    assert torch.equal(period.y, raw.y)


def noisy_prediction(period: Period, seed: int = 1) -> torch.Tensor:
    """Make a prediction with errors: the truth times random factors.

    Parameters
    ----------
    period : Period
        The period to predict.
    seed : int, default 1
        Seed for the random factors.

    Returns
    -------
    torch.Tensor, shape (T, H, W)
        The period's rainfall with each value multiplied by its own random
        factor between 0 and 2, so some values are too high and some too low.
    """
    generator = torch.Generator().manual_seed(seed)
    return period.y * 2 * torch.rand(period.y.shape, generator=generator)


def test_yearly_maps_reproduce_the_scores():
    """Check that the yearly maps are enough to recompute the cell-by-cell scores.

    The bootstrap rebuilds RMSE and the three biases from one map per year. With
    every year counted once, that must give what the benchmark's functions give
    on the whole period, or the bootstrap would be resampling a different score.
    """
    # Three years, with a few days left out for missing inputs.
    period = toy_period(1979, 1981, n_nan=7)
    pred = noisy_prediction(period)

    # Put values of exactly 1 mm into the truth and the prediction, on different
    # days and cells. The benchmark counts a day as wet at 1 mm or more, so
    # these days must count as wet in the yearly maps too.
    period.y[::3, :, 0] = 1.0
    pred[1::4, 0, :] = 1.0

    scores = score_point(pred, period.y, period, LAND)

    # One made-up period that counts each of the three years once.
    weights = torch.ones(1, 3)
    rebuilt = cell_scores_from_years(scores["per_year"], weights, LAND)

    # The benchmark's functions work in 32-bit and the yearly maps in 64-bit, so
    # allow for rounding: 1 part in 100,000, or 0.00001 mm for values near zero.
    for area in ("domain", "land"):
        for name in CELL_SCORES:
            expected = pytest.approx(scores[area][name], rel=1e-5, abs=1e-5)
            assert rebuilt[area][name].item() == expected, (area, name)


def test_year_weights_count_a_year_as_many_times_as_given():
    """Check a resampled period against the same days put together by hand.

    The weights (2, 0, 1) mean: the first year twice, the second not at all,
    the third once. The scores must equal those of that longer run of days.
    """
    period = toy_period(1979, 1981)
    pred = noisy_prediction(period)
    scores = score_point(pred, period.y, period, LAND)
    rebuilt = cell_scores_from_years(scores["per_year"], torch.tensor([[2, 0, 1]]), LAND)

    # The same period by hand: the days of 1979, of 1979 again, and of 1981.
    first = torch.from_numpy(period.years == 1979)
    third = torch.from_numpy(period.years == 1981)
    error = torch.cat([pred[first], pred[first], pred[third]]) - torch.cat(
        [period.y[first], period.y[first], period.y[third]]
    )

    # RMSE over the days at each cell, then the mean over the cells.
    rmse_map = error.double().square().mean(dim=0).sqrt()
    assert rebuilt["domain"]["rmse"].item() == pytest.approx(rmse_map.mean().item(), rel=1e-6)
    assert rebuilt["land"]["rmse"].item() == pytest.approx(rmse_map[LAND].mean().item(), rel=1e-6)

    # The bias of the mean: the mean error at each cell, then over the cells.
    bias_map = error.double().mean(dim=0)
    assert rebuilt["domain"]["bias_mean"].item() == pytest.approx(bias_map.mean().item(), abs=1e-9)
    assert rebuilt["land"]["abs_bias_mean"].item() == pytest.approx(
        bias_map[LAND].abs().mean().item(), rel=1e-6
    )


def test_bootstrap_of_cell_scores_draws_the_same_years_as_bootstrap_years():
    """Check that both bootstraps resample the same years for the same seed.

    Over the whole grid, the bias of the mean is also the mean of the daily mean
    errors, so it can be bootstrapped either way. Both ways must agree replicate
    by replicate. That shared choice of years is what allows two scores, or two
    models, to be compared on the same resampled periods.
    """
    period = toy_period(1979, 1983)
    scores = score_point(noisy_prediction(period), period.y, period, LAND)

    # The bootstrap from the yearly maps, in chunks that do not divide evenly.
    from_years = bootstrap_cell_scores(scores["per_year"], LAND, n_boot=25, seed=4, chunk=10)

    # The bootstrap from the daily values.
    from_days = bootstrap_years(
        scores["per_day"]["domain"]["error"], scores["per_day"]["years"].numpy(), n_boot=25, seed=4
    )

    # One value per replicate for every score, and the two ways agree.
    assert all(from_years[area][name].shape == (25,) for area in from_years for name in CELL_SCORES)
    assert torch.allclose(from_years["domain"]["bias_mean"].float(), from_days, atol=1e-5)

    # The replicates differ from each other: years really were resampled.
    assert from_years["domain"]["rmse"].std() > 0


def constant_params(p: float, alpha: float, beta: float, shape: tuple[int, int, int]):
    """Make the same Bernoulli-gamma parameters for every day and cell.

    Parameters
    ----------
    p : float
        Chance of a wet day.
    alpha : float
        Gamma shape.
    beta : float
        Gamma scale, in mm.
    shape : tuple of int
        ``(T, H, W)``: the number of days and the grid.

    Returns
    -------
    torch.Tensor, shape (T, 3, H, W)
        The three parameter maps for each day, as a network would output them.
    """
    n_days, height, width = shape
    return torch.tensor([p, alpha, beta]).view(1, 3, 1, 1).expand(n_days, 3, height, width)


def test_crps_from_draws_matches_the_integral_definition():
    """Check the CRPS from draws against the CRPS worked out by integration.

    The CRPS of a forecast with cumulative probability F, when y fell, is the
    area between F and the step that jumps from 0 to 1 at y, squared::

        CRPS = integral of (F(x) - [x >= y])^2 dx

    For one Bernoulli-gamma distribution F is known from SciPy, so the integral
    can be added up on a fine grid of x. The estimate from 400 draws at one
    cell is noisy, so it is averaged over 1,024 cells that share the same
    distribution and the same observation; the average must agree with the
    integral to within 2%.
    """
    p, alpha, beta = 0.4, 0.7, 6.0

    # The cumulative probability on a fine grid from 0 to 300 mm: the dry lump
    # of 0.6 up to the 1 mm threshold, then the gamma's share of the rest.
    step = 0.001
    x = np.arange(0.0, 300.0, step)
    cdf = (1 - p) + p * gamma.cdf(np.maximum(x - 1.0, 0.0), a=alpha, scale=beta)

    # Two days on a 32 x 32 grid: 0 mm fell everywhere on the first day and
    # 7.5 mm everywhere on the second.
    obs = torch.tensor([0.0, 7.5]).view(2, 1, 1).expand(2, 32, 32)
    expected = [float((((cdf - (x >= y)) ** 2) * step).sum()) for y in (0.0, 7.5)]

    # The same from 400 draws per day and cell.
    params = constant_params(p, alpha, beta, (2, 32, 32))
    crps, _ = bg_crps(params, obs, n_draws=400, seed=0)

    # One CRPS per day and cell; each day's mean over its cells against the integral.
    assert crps.shape == (2, 32, 32)
    assert crps.mean(dim=(1, 2)).tolist() == pytest.approx(expected, rel=2e-2)


def test_crps_from_draws_is_the_same_for_the_same_seed():
    """Check that the draws, and so the CRPS, are fixed by the seed.

    The same seed must give the same numbers again, so that a score can be
    reproduced. Another seed gives other draws and a slightly different score.
    """
    period = toy_period()
    params = constant_params(0.5, 0.8, 5.0, tuple(period.y.shape))

    first, spread = bg_crps(params, period.y, n_draws=20, seed=3)
    again, _ = bg_crps(params, period.y, n_draws=20, seed=3)
    other, _ = bg_crps(params, period.y, n_draws=20, seed=4)

    assert torch.equal(first, again)
    assert not torch.equal(first, other)

    # The spread term has the CRPS's shape and is positive wherever the draws
    # of a cell are not all equal.
    assert spread.shape == period.y.shape
    assert (spread >= 0).all() and spread.mean() > 0


def test_crps_from_draws_goes_through_the_days_in_blocks():
    """Check the CRPS in blocks of days against the draws made by hand.

    With blocks of 300 days, the 730 days are drawn in three goes from one
    generator. Drawing the same three blocks here with `bg_sample` and scoring
    them with `crps_ensemble` must give the same numbers.
    """
    period = toy_period()
    params = constant_params(0.5, 0.8, 5.0, tuple(period.y.shape))

    crps, _ = bg_crps(params, period.y, n_draws=10, seed=0, chunk=300)

    # The same draws: one generator, used block after block.
    generator = torch.Generator().manual_seed(0)
    by_hand = torch.cat(
        [
            crps_ensemble(period.y[a : a + 300], bg_sample(params[a : a + 300], 10, generator))
            for a in (0, 300, 600)
        ]
    )
    assert torch.equal(crps, by_hand)


def test_one_draw_per_cell_and_day_follows_the_distribution():
    """Check a map of single draws: one value per cell and day, dry 30% of the time."""
    params = constant_params(0.7, 0.8, 5.0, (400, 8, 8))

    draw = bg_draw(params, torch.Generator().manual_seed(0), chunk=150)
    again = bg_draw(params, torch.Generator().manual_seed(0), chunk=150)

    # One value for each day and cell, and the same values for the same seed.
    assert draw.shape == (400, 8, 8)
    assert torch.equal(draw, again)

    # 30% of the values are exactly 0, and the rest are above the threshold.
    assert (draw == 0).float().mean().item() == pytest.approx(0.3, abs=0.01)
    assert (draw[draw > 0] > 1.0).all()

    # The mean of the draws is the distribution's mean: 0.7 x (1 + 0.8 x 5) = 3.5.
    assert draw.mean().item() == pytest.approx(3.5, rel=0.03)


def test_climatology_draw_picks_each_cell_from_a_past_day_of_the_same_month():
    """Check that a draw from climatology takes each cell from its own past day.

    Every drawn value must be the rainfall of that cell on some fitting day of
    the same calendar month. The cells of one day must not all come from the
    same past day: cells are drawn independently, like the network's draws.
    """
    period = toy_period()
    clim = fit_climatology(period.y, period.months)

    draw = climatology_draw(clim, period, torch.Generator().manual_seed(0), chunk=50)
    assert draw.shape == period.y.shape

    # Day 40 is in February. Its drawn values against February's members, (D, 8, 8).
    assert period.months[40] == 2
    members = clim.ensemble(period.months[40:41])[:, 0]

    # At every cell the drawn value equals one of that cell's members.
    matches = members == draw[40]
    assert matches.any(dim=0).all()

    # No single past day supplies every cell of the map.
    assert not matches.all(dim=(1, 2)).any()


def test_scores_of_draws_give_the_mean_and_spread_over_realisations():
    """Check the scores of several drawn maps against values worked out by hand.

    Three made-up "realisations": the truth plus 0, 1 and 2 mm. Their biases of
    the mean are 0, 1 and 2 mm, so the mean over realisations is 1 and the
    standard deviation (dividing by N - 1) is 1.
    """
    period = toy_period()

    def draw(realisation: int) -> torch.Tensor:
        """Give the truth plus the realisation's number, in mm."""
        return period.y + float(realisation)

    out = score_draws(draw, period.y, period, LAND, n_realisations=3)

    assert out["n_realisations"] == 3
    for area in ("domain", "land"):
        assert out[area]["bias_mean"] == pytest.approx(1.0, abs=1e-5)
        assert out["sd"][area]["bias_mean"] == pytest.approx(1.0, abs=1e-5)
        assert out[area]["mae"] == pytest.approx(1.0, abs=1e-5)

    # The values kept for the bootstrap: one set per realisation.
    assert len(out["per_day"]) == len(out["per_year"]) == 3
    assert out["per_day"][2]["domain"]["error"].mean().item() == pytest.approx(2.0, abs=1e-5)


def test_wet_day_check_compares_probability_with_frequency():
    """Check the wet-day check on a case worked out by hand.

    The rain is over 1 mm on every day in the left half of the grid and never
    in the right half, so the frequency of a wet day is 0.5 over the grid. A
    predicted probability of 0.5 everywhere has the right mean, but is wrong by
    0.5 at every cell.
    """
    period = toy_period()

    # 5 mm in the 4 left-hand columns, 0 mm in the 4 right-hand columns.
    truth = torch.zeros_like(period.y)
    truth[:, :, :4] = 5.0
    prob = torch.full_like(period.y, 0.5)

    out = wet_day_check(prob, truth, period, LAND)

    assert out["domain"]["wet_prob"] == pytest.approx(0.5)
    assert out["domain"]["wet_freq"] == pytest.approx(0.5)
    assert out["domain"]["abs_bias_wet_prob"] == pytest.approx(0.5)

    # Land is the 3 left-hand columns, where every day is wet.
    assert out["land"]["wet_freq"] == pytest.approx(1.0)
    assert out["land"]["abs_bias_wet_prob"] == pytest.approx(0.5)


def test_climatology_wet_probability_is_the_share_of_wet_past_days():
    """Check climatology's wet-day probability against a count by hand."""
    period = toy_period()
    clim = fit_climatology(period.y, period.months)

    prob = climatology_wet_probability(clim, period)
    assert prob.shape == period.y.shape

    # Day 40 is in February: the share of February's members over 1 mm, per cell.
    members = clim.ensemble(period.months[40:41])[:, 0]
    assert torch.allclose(prob[40], (members > 1.0).float().mean(dim=0))


def test_distribution_checks_on_a_case_worked_out_by_hand():
    """Check the scores that need the distribution's parameters.

    Every cell and day has a 30% chance of a wet day. Then:

    - the median of every distribution is 0 (a dry day is more likely than
      not), so the median's mean absolute error is the mean rainfall;
    - where 1 mm or less fell, the forecast could only say "0 mm", and the
      CRPS is higher than it would be against exactly 0 mm by the amount that
      fell times (1 - 2 x 0.3).
    """
    period = toy_period()
    params = constant_params(0.3, 0.8, 5.0, tuple(period.y.shape))

    out = distribution_checks(params, period.y, period, LAND)

    for area, cells in (("domain", period.y), ("land", period.y[:, LAND])):
        # The median is 0 everywhere, so its absolute error is the rain itself.
        assert out[area]["mae_median"] == pytest.approx(cells.mean().item(), rel=1e-5)

        # The cost of amounts of 1 mm or less, averaged over all days and cells.
        small = torch.where(cells <= 1.0, cells, torch.zeros_like(cells))
        assert out[area]["crps_under_1mm"] == pytest.approx(0.4 * small.mean().item(), rel=1e-5)

        # The wet-day check is included, with the predicted probability of 0.3.
        assert out[area]["wet_prob"] == pytest.approx(0.3)


def test_cost_of_small_amounts_is_what_the_crps_gains_from_them():
    """Check the formula for the cost of amounts of 1 mm or less against the CRPS itself.

    Ten members, three of them wet: the forecast says "wet with probability
    0.3". When 0.6 mm fell, its CRPS is higher than when exactly 0 mm fell by
    0.6 x (1 - 2 x 0.3) = 0.24 mm, which is what `distribution_checks` adds up.
    """
    ens = torch.tensor([0.0] * 7 + [1.5, 4.0, 9.0])

    with_drizzle = crps_ensemble(torch.tensor(0.6), ens)
    with_zero = crps_ensemble(torch.tensor(0.0), ens)

    assert (with_drizzle - with_zero).item() == pytest.approx(0.24, abs=1e-6)


def test_year_weights_give_the_heavy_rain_scores_of_the_resampled_period():
    """Check SDII and Rx1day, too, for a period in which years are counted unevenly.

    The intervals in the results come from periods rebuilt out of yearly maps,
    with some years counted twice and some left out. SDII (a mean over wet
    days) and Rx1day (a mean of yearly maxima) are not plain means over days,
    so this test builds such a period day by day, gives its days new dates,
    scores it in the ordinary way, and compares.
    """
    # Five years, and a resample that uses three of them: 1979 twice, 1981
    # once, 1983 twice.
    period = toy_period(1979, 1983, seed=3)
    pred = noisy_prediction(period, seed=5)
    scores = score_point(pred, period.y, period, LAND)
    rebuilt = cell_scores_from_years(scores["per_year"], torch.tensor([[2, 0, 1, 0, 2]]), LAND)

    # The same period by hand. Take the days of the picked years in order, and
    # date them 2001 to 2005, so that a year counted twice becomes two years
    # with a yearly maximum each.
    picked = [1979, 1979, 1981, 1983, 1983]
    rows = np.concatenate([np.flatnonzero(period.years == year) for year in picked])
    time = np.array(days(2001, 2005))
    by_hand = Period(
        x=period.x[rows],
        y=period.y[rows],
        time=time,
        years=np.array([day.year for day in time]),
        months=np.array([day.month for day in time]),
        nan_days=np.zeros(len(time), dtype=bool),
    )
    expected = score_point(pred[rows], by_hand.y, by_hand, LAND)

    # Every cell-by-cell score, SDII and Rx1day among them. The same allowance
    # for rounding as in the test with weights of 1.
    assert {"bias_sdii", "abs_bias_sdii", "bias_rx1day", "abs_bias_rx1day"} <= set(CELL_SCORES)
    for area in ("domain", "land"):
        for name in CELL_SCORES:
            value = pytest.approx(expected[area][name], rel=1e-5, abs=1e-5)
            assert rebuilt[area][name].item() == value, (area, name)
