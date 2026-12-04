"""Scores that need no data: CRPS, area means and the bootstrap by year."""

from collections.abc import Callable

import numpy as np
import torch


def crps_ensemble(obs: torch.Tensor, ens: torch.Tensor) -> torch.Tensor:
    """CRPS of an ensemble `ens` [M, ...] against observations `obs` [...].

    CRPS = E|X - y| - 0.5 E|X - X'| for X, X' drawn from the ensemble. This is the
    plain ("nrg") estimator in scoringrules, not the "fair" one. It is computed
    from the sorted members x_(1) <= ... <= x_(M), which needs no M x M array:
        CRPS = (2 / M^2) * sum_i (x_(i) - y) * (M * [y < x_(i)] - i + 1/2)
    With one member it reduces to the absolute error |x - y|.
    """
    m = ens.shape[0]
    x = torch.sort(ens, dim=0).values
    i = torch.arange(1, m + 1, device=ens.device, dtype=ens.dtype)
    i = i.view(m, *([1] * obs.dim()))
    above = (obs < x).to(ens.dtype)
    return (2 / m**2) * ((x - obs) * (m * above - i + 0.5)).sum(dim=0)


def crps_ensemble_chunked(
    obs: torch.Tensor,
    ens_fn: Callable[[slice], torch.Tensor],
    n_days: int,
    chunk: int,
) -> torch.Tensor:
    """CRPS [T, H, W] for `obs` [T, H, W], building each chunk's ensemble on demand.

    `ens_fn(days)` returns the ensemble [M, t, H, W] for the days in the slice, so
    the draws for the whole period never have to fit in memory at once.
    """
    out = torch.empty_like(obs)
    for start in range(0, n_days, chunk):
        days = slice(start, min(start + chunk, n_days))
        out[days] = crps_ensemble(obs[days], ens_fn(days))
    return out


def area_mean(field: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Mean over the last two (spatial) dims, or over the cells where `mask` is True."""
    if mask is None:
        return field.mean(dim=(-2, -1))
    return field[..., mask].mean(dim=-1)


def bootstrap_years(
    per_day: torch.Tensor,
    years: np.ndarray,
    n_boot: int,
    seed: int,
) -> torch.Tensor:
    """Block bootstrap by year: [n_boot] means of `per_day` [T] over resampled years.

    Each replicate draws as many years as there are, with replacement, and takes
    the mean over all their days. Whole years are kept together so that the
    correlation between neighbouring days is preserved. For a paired comparison
    of two models, pass the per-day difference of their scores.
    """
    unique, inverse = np.unique(years, return_inverse=True)
    values = per_day.detach().double().cpu().numpy()
    year_sum = np.bincount(inverse, weights=values)
    year_count = np.bincount(inverse).astype(float)

    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(unique), size=(n_boot, len(unique)))
    means = year_sum[picks].sum(axis=1) / year_count[picks].sum(axis=1)
    return torch.from_numpy(means).float()
