"""Tests of the Bernoulli-gamma loss, its mean and its random draws.

The loss is checked against SciPy's gamma distribution, which is independent
code. The mean and the draws are checked against each other and against the
probabilities they were built from.
"""

import numpy as np
import pytest
import torch
from scipy.stats import gamma

from nzrain.losses import bernoulli_gamma_nll, bg_mean, bg_sample


def make_params(p: float, alpha: float, beta: float, n: int = 1) -> torch.Tensor:
    """Build a parameter tensor that holds the same distribution for every day.

    Parameters
    ----------
    p : float
        Probability of a wet day.
    alpha : float
        Shape of the gamma distribution of the wet-day amount.
    beta : float
        Scale of that gamma distribution, in mm.
    n : int, default 1
        Number of days.

    Returns
    -------
    torch.Tensor, shape (n, 3, 1, 1)
        The three parameters as channels, for n days on a grid of one cell: the
        layout a network's output would have.
    """
    # Arrange the three numbers as (1, 3, 1, 1), then repeat along the day axis.
    return torch.tensor([p, alpha, beta]).view(1, 3, 1, 1).repeat(n, 1, 1, 1)


def test_nll_matches_scipy():
    """Check the loss against the same quantity worked out with SciPy.

    This is the main correctness test of the loss formula: one dry day and one
    wet day, computed by hand from the definition.
    """
    # Two days with the same forecast: 30% chance of a wet day, shape 0.8, scale 5.
    params = make_params(0.3, 0.8, 5.0, n=2)

    # What happened: 0.5 mm (a dry day, since it is not above 1 mm) and 6.0 mm (a
    # wet day, 5.0 mm above the threshold).
    rain = torch.tensor([0.5, 6.0]).view(2, 1, 1)

    # Dry day: minus the log of the probability of a dry day, 1 - p.
    dry = -np.log(1 - 0.3)

    # Wet day: minus the log of (the probability of a wet day, p, times the gamma
    # density at the 5.0 mm above the threshold). The log of a product is the sum
    # of the logs.
    wet = -(np.log(0.3) + gamma.logpdf(5.0, a=0.8, scale=5.0))

    # The loss is the average over the two days. `approx` allows a relative
    # difference of 1 in 10,000, for 32-bit rounding.
    assert bernoulli_gamma_nll(params, rain).item() == pytest.approx((dry + wet) / 2, rel=1e-4)


def test_exactly_threshold_is_dry():
    """Check that a day with exactly 1 mm counts as dry.

    Wet means strictly more than 1 mm. The boundary case is easy to get wrong
    (``>`` against ``>=``), so it has its own test.
    """
    # One day with a 30% chance of being wet, on which exactly 1.0 mm fell.
    params = make_params(0.3, 0.8, 5.0)
    rain = torch.tensor([1.0]).view(1, 1, 1)

    # A dry day's loss is minus the log of the dry probability, 0.7.
    assert bernoulli_gamma_nll(params, rain).item() == pytest.approx(-np.log(0.7), rel=1e-4)


# `parametrize` runs the test once for every combination of the listed values:
# 2 probabilities x 4 rainfall amounts = 8 runs.
@pytest.mark.parametrize("p", [1e-7, 1 - 1e-7])
@pytest.mark.parametrize("rain_mm", [0.0, 1.0, 1.0001, 500.0])
def test_nll_finite_at_extremes(p, rain_mm):
    """Check that the loss stays a finite number for extreme inputs.

    A network early in training can output almost anything. If the loss became
    infinite or NaN once (from the log of 0, say), every weight would be ruined
    by the next update. The cases: a wet probability of almost 0 or almost 1,
    tiny gamma parameters, and rain of nothing, the threshold exactly, just over
    it, and 500 mm.
    """
    # The smallest shape and scale the network can output (its floor of 1e-3).
    params = make_params(p, 1e-3, 1e-3)

    # One day with the given rainfall.
    rain = torch.tensor([rain_mm]).view(1, 1, 1)

    # The loss must be neither infinite nor NaN.
    assert torch.isfinite(bernoulli_gamma_nll(params, rain))


def test_mean_matches_sample_mean():
    """Check that the formula for the mean agrees with the average of many draws.

    The formula and the sampler are separate code, so each one tests the other.
    """
    # A 40% chance of a wet day; wet amounts with shape 0.7 and scale 6 mm.
    params = make_params(0.4, 0.7, 6.0)

    # Mean rain = P(wet) x (1 mm threshold + mean of the gamma, alpha x beta).
    expected = 0.4 * (1.0 + 0.7 * 6.0)

    # `bg_mean` gives that number.
    assert bg_mean(params).item() == pytest.approx(expected, rel=1e-6)

    # Draw 200,000 possible days from the distribution, with a fixed seed so the
    # test gives the same result on every run.
    g = torch.Generator().manual_seed(0)
    draws = bg_sample(params, 200_000, g)

    # The draws are stacked along a new first axis.
    assert draws.shape == (200_000, 1, 1, 1)

    # Their average is within 1% of the formula.
    assert draws.mean().item() == pytest.approx(expected, rel=1e-2)


def test_samples_nonnegative_and_dry_fraction():
    """Check that draws look like rain: never negative, dry 60% of the time.

    With a 40% chance of a wet day, 60% of the draws should be exactly 0, and
    every wet draw should be above the 1 mm threshold.
    """
    # 200,000 draws from the same distribution as above, with another seed.
    params = make_params(0.4, 0.7, 6.0)
    draws = bg_sample(params, 200_000, torch.Generator().manual_seed(1))

    # Rain cannot be negative.
    assert (draws >= 0).all()

    # The share of draws that are exactly 0 is 0.6, to within 0.005.
    assert (draws == 0).float().mean().item() == pytest.approx(0.6, abs=5e-3)

    # Every draw that is not 0 is above the threshold: a wet draw is 1 mm plus a
    # positive gamma amount.
    assert (draws[draws > 0] > 1.0).all()
