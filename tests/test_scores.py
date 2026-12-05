"""Tests of the scores: CRPS, area means and the bootstrap by year.

CRPS is checked on cases with a known answer and against the independent
``scoringrules`` package. The bootstrap is checked on cases where the right
answer can be worked out by hand.
"""

import numpy as np
import scoringrules
import torch

from nzrain.scores import (
    area_mean,
    bootstrap_years,
    crps_ensemble,
    crps_ensemble_chunked,
    ensemble_spread,
    year_picks,
)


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


def test_spread_term_is_half_the_mean_distance_between_members():
    """Check the spread term against the definition, every pair written out.

    The spread term is half the mean absolute difference between two members,
    over all M x M pairs (a member paired with itself counts as 0).
    """
    torch.manual_seed(0)
    ens = torch.rand(7, 5, 3) * 10  # 7 members for a 5 x 3 grid

    # Every pair of members: (7, 7, 5, 3), then the mean over the 49 pairs.
    pairs = (ens[:, None] - ens[None, :]).abs()
    expected = 0.5 * pairs.mean(dim=(0, 1))

    assert torch.allclose(ensemble_spread(ens), expected, atol=1e-5)


def test_spread_term_turns_the_crps_into_the_fair_estimate():
    """Check the size of the small-ensemble error against ``scoringrules``.

    The estimator used in this project treats the members as the whole
    forecast. When they are a few random draws from a wider distribution, the
    spread between them is a little too small on average, and the CRPS comes
    out a little too high. The "fair" estimator corrects for this. The two
    differ by exactly the spread term divided by M - 1.
    """
    rng = np.random.default_rng(0)
    obs = torch.from_numpy(rng.gamma(0.5, 6.0, size=(4, 6)).astype(np.float32))
    ens = torch.from_numpy(rng.gamma(0.5, 6.0, size=(10, 4, 6)).astype(np.float32))

    # This project's estimate, less the spread term over M - 1.
    ours = crps_ensemble(obs, ens) - ensemble_spread(ens) / (10 - 1)

    # The fair estimate from the reference package.
    fair = scoringrules.crps_ensemble(obs.numpy(), ens.numpy(), m_axis=0, estimator="fair")

    assert np.allclose(ours.numpy(), fair, atol=1e-5)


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


def test_year_picks_are_reproducible_and_stay_in_range():
    """Check the drawing of years: the same seed gives the same replicates.

    Every bootstrap draws its years with `year_picks`. Two scores, or two
    models, are compared on the same resampled periods only if the same seed
    always gives the same draws.
    """
    picks = year_picks(n_years=20, n_boot=100, seed=7)

    # One row per replicate, with as many picks as there are years.
    assert picks.shape == (100, 20)

    # Every pick is a valid position in the list of years.
    assert picks.min() >= 0 and picks.max() <= 19

    # The same seed gives the same draws; another seed gives different ones.
    assert (picks == year_picks(20, 100, seed=7)).all()
    assert (picks != year_picks(20, 100, seed=8)).any()

    # Drawing with replacement: some replicate has a year more than once.
    assert any(len(set(row)) < 20 for row in picks.tolist())


def test_bootstrap_years_uses_year_picks():
    """Check `bootstrap_years` against replicates built by hand from `year_picks`."""
    # Three years with 2, 3 and 1 days.
    years = np.array([2001, 2001, 2002, 2002, 2002, 2003])
    per_day = torch.tensor([1.0, 3.0, 2.0, 4.0, 6.0, 10.0])
    boot = bootstrap_years(per_day, years, n_boot=50, seed=3)

    # The days of each year, in the order of the sorted years.
    days_of_year = [per_day[:2], per_day[2:5], per_day[5:]]

    # By hand: put each replicate's years of days end to end and average them.
    picks = year_picks(n_years=3, n_boot=50, seed=3)
    by_hand = torch.stack([torch.cat([days_of_year[i] for i in row]).mean() for row in picks])

    assert torch.allclose(boot, by_hand, atol=1e-6)
