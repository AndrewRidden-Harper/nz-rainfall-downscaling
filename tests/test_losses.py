import numpy as np
import pytest
import torch
from scipy.stats import gamma

from nzrain.losses import bernoulli_gamma_nll, bg_mean, bg_sample


def make_params(p: float, alpha: float, beta: float, n: int = 1) -> torch.Tensor:
    """Parameters [n, 3, 1, 1] holding the same (p, alpha, beta) for every day."""
    return torch.tensor([p, alpha, beta]).view(1, 3, 1, 1).repeat(n, 1, 1, 1)


def test_nll_matches_scipy():
    # One dry day (0.5 mm) and one wet day (6.0 mm, so 5.0 mm above the threshold).
    params = make_params(0.3, 0.8, 5.0, n=2)
    rain = torch.tensor([0.5, 6.0]).view(2, 1, 1)
    dry = -np.log(1 - 0.3)
    wet = -(np.log(0.3) + gamma.logpdf(5.0, a=0.8, scale=5.0))
    assert bernoulli_gamma_nll(params, rain).item() == pytest.approx((dry + wet) / 2, rel=1e-4)


def test_exactly_threshold_is_dry():
    params = make_params(0.3, 0.8, 5.0)
    rain = torch.tensor([1.0]).view(1, 1, 1)
    assert bernoulli_gamma_nll(params, rain).item() == pytest.approx(-np.log(0.7), rel=1e-4)


@pytest.mark.parametrize("p", [1e-7, 1 - 1e-7])
@pytest.mark.parametrize("rain_mm", [0.0, 1.0, 1.0001, 500.0])
def test_nll_finite_at_extremes(p, rain_mm):
    params = make_params(p, 1e-3, 1e-3)
    rain = torch.tensor([rain_mm]).view(1, 1, 1)
    assert torch.isfinite(bernoulli_gamma_nll(params, rain))


def test_mean_matches_sample_mean():
    params = make_params(0.4, 0.7, 6.0)
    expected = 0.4 * (1.0 + 0.7 * 6.0)
    assert bg_mean(params).item() == pytest.approx(expected, rel=1e-6)
    g = torch.Generator().manual_seed(0)
    draws = bg_sample(params, 200_000, g)
    assert draws.shape == (200_000, 1, 1, 1)
    assert draws.mean().item() == pytest.approx(expected, rel=1e-2)


def test_samples_nonnegative_and_dry_fraction():
    params = make_params(0.4, 0.7, 6.0)
    draws = bg_sample(params, 200_000, torch.Generator().manual_seed(1))
    assert (draws >= 0).all()
    assert (draws == 0).float().mean().item() == pytest.approx(0.6, abs=5e-3)
    assert (draws[draws > 0] > 1.0).all()  # wet draws are above the threshold
