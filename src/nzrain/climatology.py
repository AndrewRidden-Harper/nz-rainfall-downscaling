"""Climatology: the baseline that predicts the usual rain for the place and month.

Climatology ignores the day's weather entirely. For a day in July it says "the
rain here will look like past July days". It is the standard baseline in climate
and weather work: a model has skill only if it scores better than it.

It gives two kinds of prediction:

- a single value: the average rainfall of past days in that month, and
- a distribution: the rainfall of every past day in that month, used as an
  ensemble whose members are all equally likely.
"""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Climatology:
    """Hold the fitting years' rainfall fields, grouped by calendar month.

    Attributes
    ----------
    members : dict of int to torch.Tensor
        For each month 1 to 12, a tensor of shape (D, H, W) holding the rainfall
        of the D fitting-years days in that month: 18 years x 28 to 31 days, so
        504 to 558 fields.
    """

    members: dict[int, torch.Tensor]

    def mean(self, months: np.ndarray) -> torch.Tensor:
        """Give the single-value prediction: the usual rain for each day's month.

        Parameters
        ----------
        months : numpy.ndarray of int, shape (T,)
            The calendar month, 1 to 12, of each day to predict.

        Returns
        -------
        torch.Tensor, shape (T, H, W)
            For each day, the mean rainfall map of its month in the fitting years.
            Days in the same month get the identical map.
        """
        # Average each month's fields over its days: one (H, W) map per month.
        means = {m: v.mean(dim=0) for m, v in self.members.items()}

        # Look up the map of each requested day's month, and stack along a new day axis.
        return torch.stack([means[int(m)] for m in months])

    def ensemble(self, months: np.ndarray) -> torch.Tensor:
        """Give the distribution prediction: past days from each day's month.

        Parameters
        ----------
        months : numpy.ndarray of int, shape (T,)
            The calendar month, 1 to 12, of each day to predict.

        Returns
        -------
        torch.Tensor, shape (M, T, H, W)
            M ensemble members for each of the T days, on the H x W grid. Member k
            of day t is the real rainfall map of one fitting-years day in the
            same month as day t.

        Notes
        -----
        Months have different numbers of fitting days (504 in February, 558 in
        July), but one tensor needs the same number of members for every day. So
        every month uses M = 504, the smallest count, taking members evenly spaced
        through the fitting years so that no year is favoured.
        """
        # The smallest number of fitting days in any month (February's 504).
        m_members = min(len(v) for v in self.members.values())

        # For each month, pick that many of its days.
        picks = {}
        for m, v in self.members.items():
            # Positions evenly spaced from the month's first day to its last,
            # rounded to whole numbers: every k-th day, spanning all the years.
            idx = torch.linspace(0, len(v) - 1, m_members, device=v.device).round().long()

            # Keep those days' fields: (M, H, W).
            picks[m] = v[idx]

        # Look up each requested day's month and stack along a new axis 1 (the day
        # axis), giving (M, T, H, W).
        return torch.stack([picks[int(m)] for m in months], dim=1)


def fit_climatology(y: torch.Tensor, months: np.ndarray) -> Climatology:
    """Build a climatology by grouping rainfall fields by calendar month.

    Pass the fitting years only, so that climatology knows nothing about the
    early-stopping or test years.

    Parameters
    ----------
    y : torch.Tensor, shape (T, H, W)
        Rainfall of the fitting years, in mm/day.
    months : numpy.ndarray of int, shape (T,)
        The calendar month, 1 to 12, of each day in ``y``.

    Returns
    -------
    Climatology
        Holds, for each month, the rainfall fields of all its days.
    """
    members = {}
    for m in range(1, 13):
        # True for the days that fall in month m, as a tensor on the data's device.
        in_month = torch.from_numpy(months == m).to(y.device)

        # Keep those days' rainfall fields.
        members[m] = y[in_month]

    return Climatology(members=members)
