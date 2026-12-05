"""Scores that need no data files: CRPS, area means and the bootstrap by year.

- CRPS (continuous ranked probability score) measures the error of a whole
  predicted distribution, in the variable's own units (mm/day here).
- An area mean turns a map of scores into one number, over the whole grid or
  over land only.
- The bootstrap by year estimates how much a score would change with a different
  20 years of weather.
"""

from collections.abc import Callable

import numpy as np
import torch


def crps_ensemble(obs: torch.Tensor, ens: torch.Tensor) -> torch.Tensor:
    """Compute the CRPS of an ensemble forecast against what was observed.

    The forecast distribution is represented by M "members": M possible values of
    the rainfall. They can be random draws from a model, or past days for
    climatology.

    Parameters
    ----------
    obs : torch.Tensor, shape (...)
        Observed values. Any shape: a single number, a map, or many days of maps.
    ens : torch.Tensor, shape (M, ...)
        The M ensemble members, stacked along a new first axis. The remaining
        axes must match ``obs``.

    Returns
    -------
    torch.Tensor, shape (...)
        CRPS for every element of ``obs``, in the units of the data. 0 is a
        perfect forecast; larger is worse.

    Notes
    -----
    Definition, with X and X' two independent draws from the forecast and y the
    observation::

        CRPS = E|X - y| - 0.5 * E|X - X'|

    The first term is the average distance from the members to the truth. The
    second gives credit for spread, so that an honest, spread-out forecast is not
    beaten by an overconfident one. With one member the second term is 0, and
    CRPS is the absolute error ``|x - y|``.

    Averaging ``|X - X'|`` over every pair of members would need an M x M array.
    The same number can be computed from the members sorted in increasing order,
    ``x_(1) <= ... <= x_(M)``, using only M values::

        CRPS = (2 / M^2) * sum_i (x_(i) - y) * (M * [y < x_(i)] - i + 1/2)

    where ``[y < x_(i)]`` is 1 if that member is above the observation and 0
    otherwise. This is the plain ("nrg") estimator in the scoringrules package,
    not the "fair" one. A test checks that the two agree.

    Examples
    --------
    Three members (0, 2 and 4 mm) and 1 mm observed. The mean distance to the
    observation is (1 + 1 + 3) / 3 = 1.667. Half the mean distance between
    members is 0.889. So CRPS = 1.667 - 0.889 = 0.778 mm:

    >>> crps_ensemble(torch.tensor(1.0), torch.tensor([0.0, 2.0, 4.0]))
    tensor(0.7778)
    """
    # Number of ensemble members, M.
    m = ens.shape[0]

    # Sort the members from smallest to largest, separately for every cell and day.
    x = torch.sort(ens, dim=0).values

    # Each sorted member's rank i = 1, 2, ..., M, stored with the data's number type.
    i = torch.arange(1, m + 1, device=ens.device, dtype=ens.dtype)

    # Reshape the ranks to (M, 1, 1, ...), so they line up with the member axis of
    # `x` and are repeated ("broadcast") across all the other axes.
    i = i.view(m, *([1] * obs.dim()))

    # 1.0 where a member lies above the observation, 0.0 where it does not.
    above = (obs < x).to(ens.dtype)

    # The sorted-members formula from the Notes: weight each member's signed distance
    # to the observation by a factor that depends on its rank, then add up the members.
    return (2 / m**2) * ((x - obs) * (m * above - i + 0.5)).sum(dim=0)


def ensemble_spread(ens: torch.Tensor) -> torch.Tensor:
    """Compute the spread term of the CRPS: half the mean distance between members.

    Parameters
    ----------
    ens : torch.Tensor, shape (M, ...)
        The M ensemble members, stacked along the first axis.

    Returns
    -------
    torch.Tensor, shape (...)
        ``0.5 * mean |x_i - x_j|`` over all M x M pairs of members, in the
        units of the data. This is the second term of `crps_ensemble`.

    Notes
    -----
    The term matters for one question: how much does the CRPS change because
    the forecast is represented by only M random draws? `crps_ensemble` scores
    the members as if they were the whole forecast. Among the M x M pairs, the
    M pairs of a member with itself have distance 0, so the mean distance is
    too small by the factor (M - 1) / M compared with two independent draws
    from the distribution the members came from. The CRPS is therefore a
    little too high on average. The "fair" estimator divides by M (M - 1)
    instead of M squared, which removes the error on average::

        fair CRPS = CRPS - spread / (M - 1)

    So ``spread / (M - 1)`` is the amount by which a CRPS from M draws is too
    high. It shrinks in proportion to 1 / M.

    As in `crps_ensemble`, the M x M pairs are not formed. With the members
    sorted in increasing order, ``x_(1) <= ... <= x_(M)``::

        spread = (1 / M^2) * sum_i (2 i - M - 1) * x_(i)

    Examples
    --------
    Three members: 0, 2 and 4 mm. The six pairs of different members are 2, 2
    and 4 mm apart, each counted twice, and three pairs are a member with
    itself: the mean distance is 16 / 9, and half of it is 0.889:

    >>> ensemble_spread(torch.tensor([0.0, 2.0, 4.0]))
    tensor(0.8889)
    """
    # Number of ensemble members, M.
    m = ens.shape[0]

    # Sort the members from smallest to largest, separately for every cell and day.
    x = torch.sort(ens, dim=0).values

    # The weight of each sorted member: 2 i - M - 1 for i = 1, ..., M. It runs
    # from -(M - 1) for the smallest member to +(M - 1) for the largest.
    i = torch.arange(1, m + 1, device=ens.device, dtype=ens.dtype)
    weight = (2 * i - m - 1).view(m, *([1] * (ens.dim() - 1)))

    # The weighted sum over the members, divided by M squared.
    return (weight * x).sum(dim=0) / m**2


def crps_ensemble_chunked(
    obs: torch.Tensor,
    ens_fn: Callable[[slice], torch.Tensor],
    n_days: int,
    chunk: int,
) -> torch.Tensor:
    """Compute CRPS for a long period, a few days at a time.

    The ensemble for 7,300 days x 16,384 cells x hundreds of members would not
    fit in the graphics card's memory at once. So the ensemble is built, scored
    and thrown away one chunk of days at a time.

    Parameters
    ----------
    obs : torch.Tensor, shape (T, H, W)
        Observed rainfall for all T days.
    ens_fn : callable
        Function that builds the ensemble for some of the days. Called as
        ``ens_fn(days)`` with ``days`` a slice such as ``slice(0, 50)``, it must
        return a tensor of shape (M, t, H, W) for those t days.
    n_days : int
        Total number of days, T.
    chunk : int
        Number of days to score at a time. Smaller uses less memory.

    Returns
    -------
    torch.Tensor, shape (T, H, W)
        CRPS for every day and grid cell.
    """
    # Reserve space for the result: same shape, device and number type as `obs`.
    out = torch.empty_like(obs)

    # Step through the days in blocks: 0, chunk, 2 * chunk, ...
    for start in range(0, n_days, chunk):
        # The days in this block. The last block may be shorter than the others.
        days = slice(start, min(start + chunk, n_days))

        # Build this block's ensemble, score it, and store the scores. The ensemble
        # is released as soon as the next block replaces it.
        out[days] = crps_ensemble(obs[days], ens_fn(days))

    return out


def area_mean(field: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Average a map, or a stack of maps, over space.

    Parameters
    ----------
    field : torch.Tensor, shape (..., H, W)
        One map, or any stack of maps. The last two axes are the grid's rows and
        columns.
    mask : torch.Tensor of bool, shape (H, W), or None
        Cells to include, for example the land cells. ``None`` uses every cell.

    Returns
    -------
    torch.Tensor, shape (...)
        The spatial mean of each map: one number per map.

    Examples
    --------
    >>> field = torch.tensor([[1.0, 2.0], [3.0, 6.0]])
    >>> area_mean(field, None)
    tensor(3.)
    >>> land = torch.tensor([[True, False], [False, True]])
    >>> area_mean(field, land)
    tensor(3.5000)
    """
    # No mask: average over the last two axes, the grid's rows and columns.
    if mask is None:
        return field.mean(dim=(-2, -1))

    # With a mask: indexing with it keeps only the chosen cells, flattened into one
    # axis in place of the two grid axes. Average over that axis.
    return field[..., mask].mean(dim=-1)


def year_picks(n_years: int, n_boot: int, seed: int) -> np.ndarray:
    """Draw the years of every bootstrap replicate.

    Each replicate is an alternative test period: as many years as the real
    one, drawn at random with replacement, so a year can appear twice or not
    at all.

    Parameters
    ----------
    n_years : int
        Number of distinct years in the period.
    n_boot : int
        Number of replicates.
    seed : int
        Seed for the random draws.

    Returns
    -------
    numpy.ndarray of int, shape (n_boot, n_years)
        Each row lists one replicate's years, as positions 0 to n_years - 1 in
        the sorted list of the period's years.

    Notes
    -----
    Every bootstrap in this project draws its years here. The same seed and the
    same number of years therefore give the same replicates for every score and
    every model, which is what makes paired comparisons possible: two models
    are compared on exactly the same resampled periods.
    """
    # A random number generator with a fixed seed, for reproducible draws.
    rng = np.random.default_rng(seed)

    # For each replicate (row), pick as many years as there are, with replacement.
    return rng.integers(0, n_years, size=(n_boot, n_years))


def bootstrap_years(
    per_day: torch.Tensor,
    years: np.ndarray,
    n_boot: int,
    seed: int,
) -> torch.Tensor:
    """Estimate the uncertainty of a mean score by resampling whole years.

    The test period is one particular 20 years of weather. To see how much a
    score would differ with other weather, build many alternative test periods by
    drawing years at random *with replacement* from the ones we have, and
    recompute the mean score for each.

    Parameters
    ----------
    per_day : torch.Tensor, shape (T,)
        One score per day, for example the area-mean CRPS of each day. For a
        paired comparison of two models, pass model A's score minus model B's.
    years : numpy.ndarray of int, shape (T,)
        The year each day belongs to.
    n_boot : int
        Number of alternative test periods ("replicates") to build.
    seed : int
        Seed for the random choice of years, so the result is reproducible.

    Returns
    -------
    torch.Tensor, shape (n_boot,)
        The mean score of each replicate. Their spread estimates the uncertainty;
        for example, the 2.5th and 97.5th percentiles give a 95% interval.

    Notes
    -----
    Whole years are resampled, not single days, because neighbouring days are
    correlated: one weather system affects several days in a row. Shuffling days
    individually would treat them as independent and make the uncertainty look
    smaller than it is. Years are nearly independent of each other.
    """
    # `unique` lists the distinct years. `inverse` gives, for every day, the
    # position of its year in that list (0 for the first year, 1 for the next...).
    unique, inverse = np.unique(years, return_inverse=True)

    # Copy the daily scores to a 64-bit NumPy array on the processor. 64-bit avoids
    # rounding error when adding thousands of values.
    values = per_day.detach().double().cpu().numpy()

    # For every year: the sum of its daily scores, and how many days it has.
    year_sum = np.bincount(inverse, weights=values)
    year_count = np.bincount(inverse).astype(float)

    # The years of each replicate (row): as many as there are, drawn with
    # replacement. Each entry is a position in `unique`; a year can appear twice
    # or not at all.
    picks = year_picks(len(unique), n_boot, seed)

    # Mean score of each replicate: total score of its chosen years divided by their
    # total number of days. This equals the mean over all their days stacked together.
    means = year_sum[picks].sum(axis=1) / year_count[picks].sum(axis=1)

    # Back to a 32-bit PyTorch tensor, like the other scores.
    return torch.from_numpy(means).float()
