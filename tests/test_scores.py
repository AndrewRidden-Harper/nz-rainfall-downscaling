"""Tests of the scores: CRPS, area means and the bootstrap by year.

CRPS is checked on cases with a known answer and against the independent
``scoringrules`` package. The bootstrap is checked on cases where the right
answer can be worked out by hand.
"""

import numpy as np
import scoringrules
import torch

from nzrain.scores import area_mean, bootstrap_years, crps_ensemble, crps_ensemble_chunked


def test_crps_single_member_is_mae():
    """Check that CRPS of a one-member forecast is the absolute error.

    This is what lets single-value models (trained with MSE) and distribution
    models be compared on one scale.
    """
    # Three observed values, and a forecast with a single member for each.
    obs = torch.tensor([0.0, 2.0, 5.0])
    ens = torch.tensor([[1.0, 2.0, 1.5]])  # shape (1, 3): one member

    # CRPS equals |forecast - observed| at each of the three.
    assert torch.allclose(crps_ensemble(obs, ens), (ens[0] - obs).abs())


def test_crps_perfect_forecast_is_zero():
    """Check that CRPS is 0 when every member equals the observation.

    0 is the best possible score: all the probability sits on what happened.
    """
    # Three observed values.
    obs = torch.tensor([0.0, 3.0, 7.5])

    # A 20-member forecast in which every member repeats the observation.
    ens = obs.expand(20, 3)

    # The score is 0 at each of the three.
    assert torch.allclose(crps_ensemble(obs, ens), torch.zeros(3))


def test_crps_matches_scoringrules():
    """Check the CRPS code against the ``scoringrules`` package on random data.

    The package computes the same estimator with different code, so agreement on
    100 random cases shows that the sorted-members formula is right.
    """
    # A random number generator with a fixed seed, for a repeatable test.
    g = torch.Generator().manual_seed(0)

    # 100 random observations between 0 and 10, and 50 random members for each.
    obs = torch.rand(100, generator=g) * 10
    ens = torch.rand(50, 100, generator=g) * 10

    # The reference. `m_axis=0` says the members are along the first axis, and
    # "nrg" names the plain estimator that our code implements.
    ref = scoringrules.crps_ensemble(obs.numpy(), ens.numpy(), m_axis=0, estimator="nrg")

    # Equal to within 32-bit rounding.
    assert np.allclose(crps_ensemble(obs, ens).numpy(), ref, rtol=1e-5)


def test_chunked_equals_unchunked():
    """Check that scoring a few days at a time gives the same result as all at once.

    Chunking exists only to save memory on the graphics card. It must not change
    any number.
    """
    g = torch.Generator().manual_seed(1)

    # 10 days on a 4 x 4 grid, and 30 members for every day and cell.
    obs = torch.rand(10, 4, 4, generator=g)
    ens = torch.rand(30, 10, 4, 4, generator=g)

    # Score 3 days at a time. The function asks for each chunk's members through
    # the `lambda`, which cuts those days out of the full ensemble. 10 is not a
    # multiple of 3, so the shorter last chunk is tested too.
    chunked = crps_ensemble_chunked(obs, lambda days: ens[:, days], n_days=10, chunk=3)

    # The same as scoring all 10 days in one go.
    assert torch.allclose(chunked, crps_ensemble(obs, ens))


def test_area_mean_with_mask():
    """Check the spatial mean over all cells and over a chosen set of cells.

    Every score is reported twice, over the whole grid and over land only, so the
    masked mean must pick out exactly the masked cells.
    """
    # Two maps of 2 x 2 cells holding the numbers 0 to 7: shape (T=2, H=2, W=2).
    # Map 0 is [[0, 1], [2, 3]] and map 1 is [[4, 5], [6, 7]].
    field = torch.arange(8.0).view(2, 2, 2)

    # No mask: the mean of all four cells of each map.
    assert torch.allclose(area_mean(field, None), torch.tensor([1.5, 5.5]))

    # A mask that keeps the two cells on the diagonal: (0 + 3) / 2 and (4 + 7) / 2.
    mask = torch.tensor([[True, False], [False, True]])
    assert torch.allclose(area_mean(field, mask), torch.tensor([1.5, 5.5]))

    # A mask that keeps the top row: (0 + 1) / 2 and (4 + 5) / 2. Unlike the
    # diagonal, this gives a different answer from the mean of all cells.
    mask2 = torch.tensor([[True, True], [False, False]])
    assert torch.allclose(area_mean(field, mask2), torch.tensor([0.5, 4.5]))


def test_bootstrap_constant_series():
    """Check that resampling a constant score always gives that constant.

    If every day scores 2.5, then every alternative test period must average 2.5
    too, whichever years it draws.
    """
    # 40 days that all score 2.5: 4 years of 10 days each.
    per_day = torch.full((40,), 2.5)
    years = np.repeat(np.arange(2000, 2004), 10)

    # Build 200 alternative test periods.
    boot = bootstrap_years(per_day, years, n_boot=200, seed=0)

    # One mean per alternative period, and each one is 2.5.
    assert boot.shape == (200,)
    assert torch.allclose(boot, torch.full((200,), 2.5))


def test_bootstrap_resamples_whole_years():
    """Check that the bootstrap draws whole years, never single days.

    Every day's score is set to its year's number (0, 1 or 2), and the years have
    different lengths. A mean built from three whole years can then take only a
    few values, which the test lists. Mixing single days from different years
    would produce other values.
    """
    # Three years with 3, 5 and 2 days. Each day's score is its year's number.
    years = np.array([0] * 3 + [1] * 5 + [2] * 2)
    per_day = torch.tensor(years, dtype=torch.float32)

    # 500 alternative periods, each made of 3 years drawn with replacement.
    boot = bootstrap_years(per_day, years, n_boot=500, seed=0)

    # Work out every mean that three whole years can give. Try all 27 ordered
    # choices (a, b, c) of years.
    counts = {0: 3, 1: 5, 2: 2}  # days in each year
    possible = set()
    for a in range(3):
        for b in range(3):
            for c in range(3):
                picks = [a, b, c]

                # Total score of the chosen years: each contributes its number
                # once per day it has.
                total = sum(y * counts[y] for y in picks)

                # Total number of days in the chosen years.
                n = sum(counts[y] for y in picks)

                # The mean over those days, rounded so that it can be compared.
                possible.add(round(total / n, 5))

    # Every bootstrap mean is one of those values.
    assert {round(v, 5) for v in boot.tolist()} <= possible

    # And the means do vary: more than 3 different values appear among the 500.
    assert len({round(v, 5) for v in boot.tolist()}) > 3
