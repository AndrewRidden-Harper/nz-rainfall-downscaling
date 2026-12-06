"""Summarise scored runs: the mean over seeds, bootstrap intervals, comparisons.

A model is trained several times from different random seeds, and every run is
scored on the same period. Two kinds of uncertainty are then reported side by
side, because they answer different questions:

- The spread across seeds: how much does the score change when the same model
  is trained again? It is the standard deviation of the runs' scores.
- The bootstrap interval: how much would the mean score change with a
  different 20 years of weather? Whole years are resampled with replacement and
  the score is recomputed for each resampled period.

When a model has several runs, the bootstrap is of the mean over its runs: for
each resampled period, every run's score is recomputed and the runs are
averaged. Two models are compared on the same resampled periods (a paired
comparison), which removes the part of the uncertainty they share: a hard year
is hard for both.
"""

import statistics

import torch

from nzrain.evaluate import bootstrap_cell_scores
from nzrain.scores import bootstrap_years

# The scores that are bootstrapped from one value per day, and the name of the
# daily value each is the mean of.
DAILY_SCORES = {"mae": "abs_error", "crps": "crps", "crps_climatology": "crps_climatology"}

# The two areas every score is reported for.
AREAS = ("domain", "land")


def bootstrap_run(
    per_day: dict, per_year: dict, land: torch.Tensor, n_boot: int, seed: int
) -> dict:
    """Bootstrap every score of one run by resampling whole years.

    Parameters
    ----------
    per_day : dict
        The run's daily values, as saved by ``scripts/evaluate.py``:
        ``"years"`` and, for each area, the day's mean ``abs_error``, ``crps``
        and ``crps_climatology``.
    per_year : dict
        The run's yearly maps, from `nzrain.evaluate.score_point`.
    land : torch.Tensor of bool, shape (H, W)
        True for land cells.
    n_boot : int
        Number of resampled periods ("replicates").
    seed : int
        Seed for the choice of years. The same seed gives the same resampled
        periods for every run, score and model.

    Returns
    -------
    dict
        For each area, a dict with one 64-bit tensor of shape (n_boot,) per
        score: the score's value in each replicate. The scores are ``mae``,
        ``crps``, ``crps_climatology``, and the cell-by-cell scores ``rmse``,
        ``bias_mean``, ``abs_bias_mean``, ``bias_sdii``, ``abs_bias_sdii``,
        ``bias_rx1day`` and ``abs_bias_rx1day``. A score whose daily values
        were not saved is left out: maps of single random draws have no CRPS.
    """
    # The year of each scored day.
    years = per_day["years"].numpy()

    # The cell-by-cell scores, recomputed from the yearly maps.
    out = bootstrap_cell_scores(per_year, land, n_boot, seed)

    # The scores that are a mean of daily values, recomputed from those.
    for area in AREAS:
        for score, daily_name in DAILY_SCORES.items():
            # Skip a score whose daily values this run does not have.
            if daily_name not in per_day[area]:
                continue
            replicates = bootstrap_years(per_day[area][daily_name], years, n_boot, seed)
            out[area][score] = replicates.double()

    return out


def bootstrap_model(
    runs: list[tuple[dict, dict]], land: torch.Tensor, n_boot: int, seed: int
) -> dict:
    """Bootstrap the mean score over a model's runs.

    Parameters
    ----------
    runs : list of (per_day, per_year)
        The saved daily values and yearly maps of each run of one model, for
        example its 10 seeds. Climatology has a single "run".
    land : torch.Tensor of bool, shape (H, W)
        True for land cells.
    n_boot : int
        Number of replicates.
    seed : int
        Seed for the choice of years.

    Returns
    -------
    dict
        As `bootstrap_run`, for the mean over the runs, with one more score
        where the runs have a CRPS, ``skill``: the CRPS skill score against
        climatology in each replicate.

    Notes
    -----
    For each replicate, every run's score is recomputed on the same resampled
    years and the runs are then averaged. The interval is therefore about the
    weather: it says how the model's mean score would move with different years,
    not how much one training run differs from another.
    """
    # Each run's replicates, all on the same resampled years.
    per_run = [bootstrap_run(per_day, per_year, land, n_boot, seed) for per_day, per_year in runs]

    out: dict = {}
    for area in AREAS:
        # Average each score over the runs, replicate by replicate.
        out[area] = {
            score: torch.stack([run[area][score] for run in per_run]).mean(dim=0)
            for score in per_run[0][area]
        }

        # The skill score of each replicate: the share of climatology's CRPS
        # that the model removes on that resampled period.
        if "crps" in out[area]:
            out[area]["skill"] = 1.0 - out[area]["crps"] / out[area]["crps_climatology"]

    return out


def percentile_interval(replicates: torch.Tensor, level: float = 0.95) -> tuple[float, float]:
    """Give the middle part of a set of bootstrap replicates as an interval.

    Parameters
    ----------
    replicates : torch.Tensor, shape (n_boot,)
        A score's value in each replicate.
    level : float, default 0.95
        The share of the replicates that the interval holds.

    Returns
    -------
    tuple of float
        The lower and upper ends. For 0.95, the 2.5th and 97.5th percentiles.

    Examples
    --------
    >>> percentile_interval(torch.arange(101.0), level=0.5)
    (25.0, 75.0)
    """
    # The share left out at each end.
    tail = (1.0 - level) / 2.0

    # The two percentiles, computed in 64-bit.
    shares = torch.tensor([tail, 1.0 - tail], dtype=torch.float64)
    ends = torch.quantile(replicates.double(), shares)
    return ends[0].item(), ends[1].item()


def summarise_model(run_scores: list[dict], boot: dict) -> dict:
    """Combine a model's runs into one summary per score and area.

    Parameters
    ----------
    run_scores : list of dict
        Each run's scores for the period, as saved in its ``scores.json``:
        a dict of numbers for each of ``"domain"`` and ``"land"``.
    boot : dict
        The model's bootstrap replicates, from `bootstrap_model`.

    Returns
    -------
    dict
        For each area and score, a dict with ``runs`` (each run's value),
        ``mean`` (over the runs), ``sd`` (their standard deviation, or ``None``
        with a single run), ``min``, ``max`` and ``ci`` (the 95% bootstrap
        interval for the mean, or ``None`` for a score that is not bootstrapped).
    """
    out: dict = {}
    for area in AREAS:
        out[area] = {}
        for score in run_scores[0][area]:
            # This score in every run.
            values = [scores[area][score] for scores in run_scores]

            # The bootstrap interval, where the score has replicates.
            ci = percentile_interval(boot[area][score]) if score in boot[area] else None

            out[area][score] = {
                "runs": values,
                "mean": statistics.fmean(values),
                # The spread across seeds needs at least two runs.
                "sd": statistics.stdev(values) if len(values) > 1 else None,
                "min": min(values),
                "max": max(values),
                "ci": list(ci) if ci is not None else None,
            }
    return out


def compare_models(summary_a: dict, boot_a: dict, summary_b: dict, boot_b: dict) -> dict:
    """Compare two models score by score: A minus B, with a paired interval.

    Parameters
    ----------
    summary_a : dict
        Model A's summary, from `summarise_model`.
    boot_a : dict
        Model A's bootstrap replicates, from `bootstrap_model`.
    summary_b : dict
        Model B's summary.
    boot_b : dict
        Model B's replicates, made with the same seed and number of replicates.

    Returns
    -------
    dict
        For each area and each score that both models have, ``difference``
        (A's mean minus B's) and ``ci``: the 95% interval of the difference
        over the replicates, or ``None`` for a score that is not bootstrapped.

    Notes
    -----
    Both models' replicates were computed on the same resampled years, so
    subtracting them replicate by replicate gives the difference on each
    resampled period. An interval that does not contain 0 means that resampling the
    test years rarely reverses the sign of the difference. It is computed for
    the trained networks as they are, and says nothing about training them
    again.
    """
    out: dict = {}
    for area in AREAS:
        out[area] = {}
        for score, entry in summary_a[area].items():
            # Skip a score the other model does not have.
            if score not in summary_b[area]:
                continue

            # The paired interval, where both have replicates.
            ci = None
            if score in boot_a[area] and score in boot_b[area]:
                ci = list(percentile_interval(boot_a[area][score] - boot_b[area][score]))

            out[area][score] = {
                "difference": entry["mean"] - summary_b[area][score]["mean"],
                "ci": ci,
            }
    return out
