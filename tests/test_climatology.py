"""Tests of the climatology baseline, on made-up rainfall with obvious answers.

The made-up rainfall on a day equals its month number plus the index of its
year, so the right mean and the right members for any month can be read off by
hand.
"""

import numpy as np
import torch

from nzrain.climatology import fit_climatology


def toy(n_years: int = 3):
    """Make daily fields whose value is the month number plus the year index.

    For example, with three years every January day is 1, 2 or 3, and every July
    day is 7, 8 or 9.

    Parameters
    ----------
    n_years : int, default 3
        Number of 365-day years to make.

    Returns
    -------
    y : torch.Tensor, shape (365 * n_years, 2, 2)
        The made-up rainfall on a 2 x 2 grid, with the same value in all four cells.
    months : numpy.ndarray of int, shape (365 * n_years,)
        The calendar month of each day, 1 to 12.
    """
    # The month of each day of one year: 31 ones, 28 twos, 31 threes and so on.
    # `tile` then repeats that year `n_years` times.
    months = np.tile(
        np.repeat(np.arange(1, 13), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]), n_years
    )

    # The index of each day's year: 365 zeros, then 365 ones, and so on.
    year_idx = np.repeat(np.arange(n_years), 365)

    # Each day's value, month + year index, as a tensor of shape (T,). `[:, None,
    # None]` adds two grid axes, and `expand` repeats the value over a 2 x 2 grid.
    y = torch.from_numpy((months + year_idx).astype(np.float32))[:, None, None].expand(-1, 2, 2)

    # `expand` only pretends to copy the data. `contiguous` makes a real copy,
    # which behaves like ordinary data in every later operation.
    return y.contiguous(), months


def test_all_months_present():
    """Check that fitting gives one group of days for each of the 12 months."""
    y, months = toy()
    clim = fit_climatology(y, months)

    # The groups are keyed by exactly the month numbers 1 to 12.
    assert sorted(clim.members) == list(range(1, 13))


def test_mean_is_monthly_mean_of_training_days():
    """Check that the single-value prediction is the mean of the month's days.

    A January day must get the January mean, and a July day the July mean.
    """
    y, months = toy()
    clim = fit_climatology(y, months)

    # Ask for the prediction for two days: one in January and one in July.
    pred = clim.mean(np.array([1, 7]))

    # Two days, each a 2 x 2 map.
    assert pred.shape == (2, 2, 2)

    # January days are 1, 2 or 3 (one value per year, equally often): mean 2.
    assert torch.allclose(pred[0], torch.full((2, 2), 1 + 1.0))

    # July days are 7, 8 or 9: mean 8.
    assert torch.allclose(pred[1], torch.full((2, 2), 7 + 1.0))


def test_ensemble_shape_and_members():
    """Check that the distribution prediction is built from the right month's days.

    Every member for a February day must be a past February day, and every month
    must give the same number of members so the result fits in one tensor.
    """
    y, months = toy()
    clim = fit_climatology(y, months)

    # Ask for the ensemble for three days: two in February and one in December.
    ens = clim.ensemble(np.array([2, 2, 12]))

    # Every month uses the member count of the shortest month, February:
    # 3 years x 28 days = 84.
    n = 3 * 28

    # (members, days, rows, columns).
    assert ens.shape == (n, 3, 2, 2)

    # Day 0 is in February, so its members hold only February values: 2, 3 or 4.
    assert set(ens[:, 0, 0, 0].tolist()) <= {2.0, 3.0, 4.0}

    # Day 2 is in December, so its members hold only December values: 12, 13 or 14.
    assert set(ens[:, 2, 0, 0].tolist()) <= {12.0, 13.0, 14.0}
