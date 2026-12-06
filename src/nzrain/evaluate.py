"""Evaluate a model: predict a whole period, then score the predictions.

Every score is reported twice: over the whole 128 x 128 grid ("domain"), which
is mostly sea and is what the benchmark reports, and over the land cells only
("land").

Two groups of scores are computed:

- Point scores compare one predicted value per cell and day with the rainfall
  that fell. Most of them are the benchmark's own diagnostics, called from the
  copy of the benchmark's code in ``nzrain.benchmark``.
- The CRPS compares a predicted distribution with the rainfall that fell, and
  the CRPS skill score compares a model's CRPS with climatology's.

A third group is for models that predict a distribution (the network with the
Bernoulli-gamma output, and climatology's ensemble): their CRPS from random
draws, scores of maps made of one random draw per cell, and a comparison of the
predicted chance of a wet day with how often wet days occurred.

Days on which an input value is missing are left out of every score, as the
benchmark does.
"""

import statistics
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import xarray as xr
from torch import nn

from nzrain.benchmark import diagnostics, indices
from nzrain.climatology import Climatology, fit_climatology
from nzrain.data import Period, load_period, load_training_split
from nzrain.losses import WET_THRESHOLD, bg_quantile, bg_sample
from nzrain.models import Kind, predict_rain
from nzrain.scores import area_mean, crps_ensemble_chunked, ensemble_spread, year_picks

# The periods that can be scored. "val" is the early-stopping years, 1979 to
# 1980. The other two are the test periods, with the names used in `data.FILES`.
PERIODS = ("val", "test_hist", "test_future")

# How many random draws per day and cell a distribution network's CRPS is
# estimated from, and the seed of those draws. Both were fixed on the
# early-stopping years, before any test year was scored (docs/crps_draws.md):
# with 1,000 draws the estimate is too high by about 0.001 mm/day, a seventh
# of what training the network again changes, and the choice of seed moves it
# by less than 0.0001 mm/day.
CRPS_DRAWS = 1000
CRPS_DRAWS_SEED = 0

# How many maps of single random draws ("realisations") are scored for a model
# that predicts a distribution, and the seed of the first. Realisation k is
# drawn with the seed `DRAW_REALISATIONS_SEED + k`.
DRAW_REALISATIONS = 5
DRAW_REALISATIONS_SEED = 1000

# When a distribution network's CRPS is estimated from random draws, the draws
# of a block of days are made, scored and thrown away together. A block holds
# about this many maps (draws times days), which keeps the card's memory use
# the same whatever the number of draws: 4,000 maps of 128 x 128 cells take
# 0.26 GB, and a few times that while they are sorted.
MAPS_PER_BLOCK = 4000


def load_evaluation_period(
    data_dir: Path, which: Literal["val", "test_hist", "test_future"]
) -> tuple[Period, Climatology]:
    """Load a period to score, prepared exactly as the training data was.

    Parameters
    ----------
    data_dir : pathlib.Path
        The unpacked ``NZ_domain`` folder.
    which : {"val", "test_hist", "test_future"}
        The period: the early-stopping years (1979 to 1980), the test years
        (1981 to 2000) or the warmer climate (2080 to 2099).

    Returns
    -------
    period : Period
        The period's days, on the processor, with inputs scaled by the fitting
        years' statistics.
    clim : Climatology
        The climatology baseline, built from the fitting years' rainfall.

    Notes
    -----
    Nothing here is measured on the period being scored. The scaling statistics
    and the climatology both come from the fitting years (1961 to 1978) only,
    so no information about the scored days can leak into a prediction.
    """
    # The fitting and early-stopping years, already scaled, and the scaler that
    # holds the fitting years' means and standard deviations.
    fit, val, scaler = load_training_split(data_dir)

    # Climatology: the fitting years' rainfall, grouped by calendar month.
    clim = fit_climatology(fit.y, fit.months)

    # The early-stopping years are already loaded and scaled.
    if which == "val":
        return val, clim

    # A test period: read it from its own file, then scale its inputs with the
    # same scaler. `replace` copies the period, swapping in the scaled inputs.
    period = load_period(data_dir, which)
    return replace(period, x=scaler.transform(period.x)), clim


def years_label(period: Period) -> str:
    """Name a period by its first and last year, for use in file names.

    Parameters
    ----------
    period : Period
        Any period.

    Returns
    -------
    str
        For example ``"1981_2000"``.
    """
    return f"{period.years.min()}_{period.years.max()}"


def predict_period(
    model: nn.Module,
    kind: Kind,
    period: Period,
    terrain: torch.Tensor | None,
    terrain64: torch.Tensor | None,
    batch: int = 256,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Predict the rainfall of every day in a period.

    Parameters
    ----------
    model : torch.nn.Module
        A trained network.
    kind : {"mse", "mae", "logmse", "bg"}
        What the network outputs: one map (every kind but ``"bg"``) or the
        three parameters of a Bernoulli-gamma distribution (``"bg"``).
    period : Period
        The days to predict, with scaled inputs, on the same device as the
        network.
    terrain : torch.Tensor or None
        Terrain height, shape (1, 128, 128), for networks that use it.
    terrain64 : torch.Tensor or None
        Terrain height at half resolution, shape (1, 64, 64), likewise.
    batch : int, default 256
        Days to predict at a time. It only limits memory use.

    Returns
    -------
    rain : torch.Tensor, shape (T, 128, 128)
        Predicted rainfall in mm/day for each of the T days, in the period's
        order. Never negative. For ``"bg"`` it is the mean of each predicted
        distribution.
    params : torch.Tensor of shape (T, 3, 128, 128), or None
        For ``"bg"``, the predicted distribution parameters (wet-day
        probability, gamma shape, gamma scale), which are needed to draw random
        samples. ``None`` for the other kinds.
    """
    # Remember the network's mode, then switch to evaluation mode (see
    # `models.predict_rain`, which explains both this and `no_grad`).
    was_training = model.training
    model.eval()

    # The results of each batch, collected in order.
    rain_parts: list[torch.Tensor] = []
    param_parts: list[torch.Tensor] = []

    # No gradients are needed to predict, only to train.
    with torch.no_grad():
        # Go through the days in order, a block at a time.
        for start in range(0, len(period.x), batch):
            # This block's inputs. The last block may be shorter.
            x = period.x[start : start + batch]

            # The block's rainfall maps, (B, H, W).
            rain_parts.append(predict_rain(model, kind, x, terrain, terrain64))

            # For a distribution network, also keep its output as it is. This
            # runs the network a second time, which costs a fraction of a second
            # and keeps one place, `predict_rain`, in charge of what "rainfall" means.
            if kind == "bg":
                param_parts.append(model(x, terrain, terrain64))

    # Put the network back in the mode it was in.
    model.train(was_training)

    # Join the blocks along the day axis, in the order they were made.
    rain = torch.cat(rain_parts)
    params = torch.cat(param_parts) if kind == "bg" else None

    return rain, params


def _as_dataset(values: np.ndarray, time: np.ndarray) -> xr.Dataset:
    """Wrap an array of daily rainfall in the form the benchmark's code expects.

    The benchmark's functions take an xarray Dataset: an array with named axes
    and dates along the time axis, like the contents of a netCDF file.

    Parameters
    ----------
    values : numpy.ndarray, shape (T, H, W)
        Rainfall in mm/day: T days of maps.
    time : numpy.ndarray of cftime dates, shape (T,)
        The date of each day.

    Returns
    -------
    xarray.Dataset
        One variable named ``"pr"`` (the benchmark's name for precipitation),
        with the axes ``time``, ``lat`` and ``lon``.
    """
    return xr.Dataset({"pr": (("time", "lat", "lon"), values)}, coords={"time": time})


def _area_summary(field: np.ndarray, land: np.ndarray | None) -> float:
    """Average a map of per-cell values over the whole grid or over land.

    Parameters
    ----------
    field : numpy.ndarray, shape (H, W)
        One value per grid cell. Cells without a value hold NaN.
    land : numpy.ndarray of bool, shape (H, W), or None
        The land cells, to average over land. ``None`` uses every cell.

    Returns
    -------
    float
        The mean over the chosen cells, skipping cells that hold NaN.
    """
    # Keep the chosen cells: all of them, or the land cells only.
    chosen = field if land is None else field[land]

    # `nanmean` is a mean that skips NaN. A cell holds NaN when a score cannot
    # be computed there: the wet-day intensity where a dataset has no wet day.
    return float(np.nanmean(chosen))


def _bias_map(x0: xr.Dataset, x1: xr.Dataset, index_fn: Callable[..., xr.Dataset]) -> np.ndarray:
    """Compute the bias of an index at every cell, with the benchmark's code.

    An index is one number that describes a cell's rainfall over the whole
    period, such as its mean. The bias is the index of the prediction minus the
    index of the truth.

    Parameters
    ----------
    x0 : xarray.Dataset
        The truth, from `_as_dataset`.
    x1 : xarray.Dataset
        The prediction, likewise.
    index_fn : callable
        One of the functions in ``nzrain.benchmark.indices``.

    Returns
    -------
    numpy.ndarray, shape (H, W)
        The bias at each cell. Positive means the prediction's index is too
        high. NaN where the index cannot be computed for one of the datasets.
    """
    # `bias_index` computes the index for the truth and for the prediction and
    # subtracts. The note to the type checker is needed because the benchmark's
    # type hints say that index functions return a DataArray, while they return
    # a Dataset.
    bias = diagnostics.bias_index(x0, x1, index_fn=index_fn, var="pr")  # ty: ignore[invalid-argument-type]

    # Take the rainfall variable out of the Dataset as a plain array.
    return bias["pr"].values


def _wasserstein(pred: torch.Tensor, truth: torch.Tensor) -> float:
    """Compute the Wasserstein distance between predicted and true values.

    All the values of each tensor are pooled, whatever day or cell they belong
    to, and the two resulting distributions are compared. The distance is the
    average amount by which the predicted values would have to be moved to give
    them the distribution of the true values.

    Parameters
    ----------
    pred : torch.Tensor, any shape
        Predicted rainfall in mm/day.
    truth : torch.Tensor, same shape
        The rainfall that fell.

    Returns
    -------
    float
        The distance in mm/day. 0 means that both hold the same values equally
        often, wherever and whenever they occur.

    Notes
    -----
    When both sets hold the same number of values, the distance has a simple
    form. Sort each set from smallest to largest and pair the values by rank:
    the smallest with the smallest, the next with the next, and so on. The
    distance is the mean absolute difference between the paired values.

    The benchmark's ``wasserstein_distance`` function gives the same number,
    and a test checks that the two agree. It is not used here because of its
    memory use. Scoring a period the size of 20 years of 128 x 128 maps with it
    peaked at 22 GB of memory, on a machine that has 23 GB, and took 78 s. With
    the version here, the same scoring peaks at 9 GB and takes 10 s.
    """
    # Line each tensor's values up in one long row and sort them, smallest first.
    pred_sorted = torch.sort(pred.flatten()).values
    truth_sorted = torch.sort(truth.flatten()).values

    # The mean absolute difference between values of equal rank, added up in
    # 64-bit to avoid rounding error.
    return (pred_sorted - truth_sorted).abs().mean(dtype=torch.float64).item()


def score_point(
    pred: torch.Tensor,
    truth: torch.Tensor,
    period: Period,
    land: torch.Tensor,
) -> dict:
    """Score single-value predictions against the rainfall that fell.

    Parameters
    ----------
    pred : torch.Tensor, shape (T, H, W)
        Predicted rainfall in mm/day: one value per day and cell.
    truth : torch.Tensor, shape (T, H, W)
        The rainfall that fell, in mm/day.
    period : Period
        The period the T days belong to. Its dates are needed for the scores
        that work year by year, and its ``nan_days`` are left out.
    land : torch.Tensor of bool, shape (H, W)
        True for land cells.

    Returns
    -------
    dict
        ``"n_days"``: the number of days scored.

        ``"domain"`` and ``"land"``: the scores over the whole grid and over the
        land cells, each a dict of numbers (all in mm/day unless noted):

        - ``mae``: mean absolute error over all days and cells.
        - ``rmse``: root mean square error over the days at each cell, then
          averaged over the cells.
        - ``bias_mean`` and ``abs_bias_mean``: the bias (prediction minus truth)
          of the mean rainfall at each cell, then averaged over the cells, with
          its sign and as an absolute value.
        - ``bias_sdii`` and ``abs_bias_sdii``: the same for the wet-day
          intensity, the mean rainfall of days with at least 1 mm.
        - ``bias_rx1day`` and ``abs_bias_rx1day``: the same for the yearly
          maximum, the wettest day of each year, averaged over the years.
        - ``wasserstein``: the distance between the distribution of all
          predicted values and that of all true values, whatever day or cell
          they belong to.
        - ``ralsd`` (``"domain"`` only, in decibels squared): how different the
          spatial detail of the predicted maps is from that of the true maps.

        ``"per_day"``: values for the bootstrap by year. ``"years"`` is the
        year of each scored day, shape (T_scored,). ``"domain"`` and ``"land"``
        each hold three tensors of that shape, the day's mean over the area of
        the error (``error``), of its absolute value (``abs_error``) and of its
        square (``sq_error``).

        ``"per_year"``: values for the bootstrap of the scores that are computed
        cell by cell, from `_per_year_values`: one map per year of each quantity
        those scores are built from.

    Notes
    -----
    RMSE, the three biases and RALSD are computed by the benchmark's own
    functions. The Wasserstein distance is the same quantity as the
    benchmark's, computed here in a way that needs far less memory (see
    `_wasserstein`). Four things about these scores are worth knowing:

    - A signed bias averaged over cells can hide errors: too wet in some cells
      and too dry in others cancel. The benchmark's summary is the mean of the
      absolute values, which cannot cancel. Both are reported here.
    - The wet-day intensity counts a day as wet at 1 mm or more. The
      Bernoulli-gamma loss in this project uses more than 1 mm.
    - The Wasserstein distance pools all days and cells. A model can score
      well on it while putting the rain on the wrong days or in the wrong
      places, as long as it predicts each amount about as often as it occurs.
    - RALSD compares power spectra, which need a full rectangle of cells, so it
      is not computed over land. The benchmark's function returns the mean
      squared difference in decibels, without taking a square root.

    The yearly maximum needs whole years to mean much: on a period of two
    years it is an average of only two maxima per cell.
    """
    # ------------------------------------------------------------- which days

    # The days to score: all but those with a missing input value.
    keep = ~period.nan_days

    # The same choice as a tensor on the device that holds the predictions, to
    # pick those days out of them.
    keep_t = torch.from_numpy(keep).to(pred.device)
    pred, truth = pred[keep_t], truth[keep_t]

    # The dates and years of the scored days.
    time, years = period.time[keep], period.years[keep]

    # The land mask on the same device, and as a NumPy array for the map scores.
    land = land.to(pred.device)
    land_np = land.cpu().numpy()

    # The two areas: `None` stands for every cell.
    areas: dict[str, torch.Tensor | None] = {"domain": None, "land": land}

    # ----------------------------------------------- one value per scored day

    # The error in every cell on every day: positive where the prediction is
    # too wet, negative where it is too dry.
    error = pred - truth

    # For each area, average the error over its cells: one number per day.
    # These are kept for the bootstrap, which resamples whole years of days.
    per_day: dict = {"years": torch.from_numpy(years)}
    for area, mask in areas.items():
        per_day[area] = {
            # The day's mean error: its sign shows too wet or too dry.
            "error": area_mean(error, mask).cpu(),
            # The day's mean absolute error.
            "abs_error": area_mean(error.abs(), mask).cpu(),
            # The day's mean squared error.
            "sq_error": area_mean(error.square(), mask).cpu(),
        }

    # One map per year of what the cell-by-cell scores are built from, kept for
    # the bootstrap of those scores.
    per_year = _per_year_values(pred, truth, years)

    # ------------------------------------ the benchmark's scores at each cell

    # The benchmark's code works on xarray Datasets held on the processor.
    # `x0` is the truth and `x1` the prediction, as in the benchmark's own naming.
    x0 = _as_dataset(truth.cpu().numpy(), time)
    x1 = _as_dataset(pred.cpu().numpy(), time)

    # Root mean square error over the days, at each cell: a map, (H, W).
    rmse_map = diagnostics.rmse(x0, x1, var="pr", dim="time")["pr"].values

    # The bias of three "indices" at each cell: maps, (H, W). An index is one
    # number that describes a cell's rainfall over the whole period.
    bias_maps = {
        # The mean rainfall over all days.
        "mean": _bias_map(x0, x1, indices.mean),
        # The wet-day intensity (SDII): the mean rainfall of the days with at
        # least 1 mm. NaN where either dataset has no such day.
        "sdii": _bias_map(x0, x1, indices.sdii),
        # The yearly maximum (Rx1day): the wettest day of each year, averaged
        # over the years.
        "rx1day": _bias_map(x0, x1, indices.rx1day),
    }

    # ------------------------------------------------- the scores, area by area

    scores: dict = {"n_days": int(keep.sum())}
    for area, mask in areas.items():
        # The mask for the maps: `None` for the whole grid, or the land cells.
        mask_np = None if mask is None else land_np

        # Mean absolute error: the average over the days of each day's mean
        # absolute error. Every day has the same number of cells, so this is
        # the average over all days and cells. `double` adds the numbers up in
        # 64-bit to avoid rounding error.
        s = {"mae": per_day[area]["abs_error"].double().mean().item()}

        # The benchmark's summary of a map: its mean over the cells.
        s["rmse"] = _area_summary(rmse_map, mask_np)

        # Each bias twice: with its sign, and as an absolute value.
        for name, bias_map in bias_maps.items():
            s[f"bias_{name}"] = _area_summary(bias_map, mask_np)
            s[f"abs_bias_{name}"] = _area_summary(np.abs(bias_map), mask_np)

        # The Wasserstein distance between all predicted values and all true
        # values in the area. For land, `[:, mask]` picks the land cells out of
        # each day's map and lists them along one axis.
        if mask is None:
            s["wasserstein"] = _wasserstein(pred, truth)
        else:
            s["wasserstein"] = _wasserstein(pred[:, mask], truth[:, mask])

        scores[area] = s

    # RALSD, for the whole grid only. `psd` gives each dataset's power spectrum:
    # how much of the maps' variation is at each spatial scale, averaged over
    # the days. The scales run from the whole grid down to two cells along the
    # rows and columns, and to about 1.4 cells along the diagonals. `ralsd`
    # compares the two spectra. A prediction that is too smooth has too little
    # power at small scales; one with cell-to-cell noise has too much.
    psd_truth, psd_pred = diagnostics.psd(x0, x1, var="pr")
    scores["domain"]["ralsd"] = float(diagnostics.ralsd(psd_truth, psd_pred))

    scores["per_day"] = per_day
    scores["per_year"] = per_year
    return scores


def _per_year_values(pred: torch.Tensor, truth: torch.Tensor, years: np.ndarray) -> dict:
    """Reduce a period to one map per year of what the cell-by-cell scores need.

    RMSE, the bias of the mean, of the wet-day intensity and of the yearly
    maximum are each computed at every cell and then averaged over the cells.
    To recompute them for a resampled set of years, it is enough to keep a few
    sums for every year and cell. The whole predictions are not needed.

    Parameters
    ----------
    pred : torch.Tensor, shape (T, H, W)
        Predicted rainfall of the scored days, in mm/day.
    truth : torch.Tensor, shape (T, H, W)
        The rainfall that fell on those days.
    years : numpy.ndarray of int, shape (T,)
        The year of each day.

    Returns
    -------
    dict
        ``"years"``: the Y distinct years in order, shape (Y,). ``"n_days"``:
        the number of scored days in each, shape (Y,). Then eight tensors of
        shape (Y, H, W), in 64-bit, on the processor:

        - ``sq_error_sum`` and ``error_sum``: the year's sum of the squared
          error and of the error at each cell;
        - ``pred_wet_sum`` and ``pred_wet_days``: the year's total predicted
          rain on days with at least 1 mm, and the number of such days;
        - ``truth_wet_sum`` and ``truth_wet_days``: the same for the truth;
        - ``pred_max`` and ``truth_max``: the year's wettest day at each cell.
    """
    # The distinct years, in order.
    unique = np.unique(years)

    # One list per quantity, to which each year adds its map.
    names = [
        "sq_error_sum",
        "error_sum",
        "pred_wet_sum",
        "pred_wet_days",
        "truth_wet_sum",
        "truth_wet_days",
        "pred_max",
        "truth_max",
    ]
    parts: dict[str, list[torch.Tensor]] = {name: [] for name in names}
    n_days = []

    for year in unique:
        # This year's days, picked out of the predictions and the truth. The
        # values are turned to 64-bit so that the sums lose nothing to rounding.
        in_year = torch.from_numpy(years == year).to(pred.device)
        p, t = pred[in_year].double(), truth[in_year].double()
        n_days.append(int(in_year.sum()))

        # The error on each day at each cell, summed over the year's days.
        error = p - t
        parts["sq_error_sum"].append(error.square().sum(dim=0))
        parts["error_sum"].append(error.sum(dim=0))

        # Wet days as the benchmark's SDII counts them: at least 1 mm.
        for name, rain in (("pred", p), ("truth", t)):
            wet = rain >= 1.0
            # The rain of the wet days only (dry days count as 0 in the sum).
            parts[f"{name}_wet_sum"].append((rain * wet).sum(dim=0))
            parts[f"{name}_wet_days"].append(wet.sum(dim=0).double())
            # The year's wettest day at each cell.
            parts[f"{name}_max"].append(rain.max(dim=0).values)

    # Stack each quantity's yearly maps into (Y, H, W) and move them to the processor.
    out: dict = {name: torch.stack(maps).cpu() for name, maps in parts.items()}
    out["years"] = torch.from_numpy(unique)
    out["n_days"] = torch.tensor(n_days, dtype=torch.float64)
    return out


def cell_scores_from_years(per_year: dict, weights: torch.Tensor, land: torch.Tensor) -> dict:
    """Recompute the cell-by-cell scores for periods made of whole years.

    Parameters
    ----------
    per_year : dict
        The yearly maps from `score_point` (its ``"per_year"`` entry).
    weights : torch.Tensor, shape (R, Y)
        For each of R made-up periods, how many times each of the Y years is in
        it. A row of ones is the real period. A bootstrap replicate has whole
        numbers that add up to Y, with some years counted twice and some left out.
    land : torch.Tensor of bool, shape (H, W)
        True for land cells.

    Returns
    -------
    dict
        ``"domain"`` and ``"land"``, each a dict with one tensor of shape (R,)
        for each of ``rmse``, ``bias_mean``, ``abs_bias_mean``, ``bias_sdii``,
        ``abs_bias_sdii``, ``bias_rx1day`` and ``abs_bias_rx1day``, defined as
        in `score_point`.

    Notes
    -----
    A period made of years counted w_1, ..., w_Y times has, at each cell::

        mean squared error = sum_y w_y * sq_error_sum_y / sum_y w_y * n_days_y

    and likewise for the other scores: every one is a ratio of sums over the
    years, so the yearly sums are all that is needed. With every weight equal
    to 1 the results are those of the benchmark's functions on the whole
    period, which a test checks.
    """
    # 64-bit weights, and the number of years in each made-up period.
    w = weights.double()
    n_years = w.sum(dim=1, keepdim=True)

    def combine(name: str) -> torch.Tensor:
        """Add up one yearly quantity over each made-up period's years.

        Parameters
        ----------
        name : str
            The quantity's name in ``per_year``.

        Returns
        -------
        torch.Tensor, shape (R, H * W)
            For each period, the weighted sum of the yearly maps, with the grid
            flattened to one axis.
        """
        # Flatten each year's map to a row, (Y, H * W), then one matrix product
        # gives every period's weighted sum at every cell.
        maps = per_year[name]
        return w @ maps.reshape(maps.shape[0], -1)

    # The number of days in each period, (R, 1).
    n_days = (w @ per_year["n_days"])[:, None]

    # Root mean square error at each cell: (R, H * W).
    rmse = (combine("sq_error_sum") / n_days).sqrt()

    # Bias of the mean rainfall at each cell: the mean error.
    bias_mean = combine("error_sum") / n_days

    # Bias of the wet-day intensity: the mean rain of wet days, prediction minus
    # truth. Dividing by zero wet days gives NaN, as in the benchmark's function.
    sdii_pred = combine("pred_wet_sum") / combine("pred_wet_days")
    sdii_truth = combine("truth_wet_sum") / combine("truth_wet_days")
    bias_sdii = sdii_pred - sdii_truth

    # Bias of the yearly maximum: the mean over the period's years of each
    # year's wettest day, prediction minus truth.
    bias_rx1day = (combine("pred_max") - combine("truth_max")) / n_years

    # The land cells, flattened like the maps.
    land_flat = land.reshape(-1).cpu()

    out: dict = {}
    for area, cells in (("domain", slice(None)), ("land", land_flat)):
        out[area] = {
            # `nanmean` averages over the cells, skipping any that hold NaN.
            "rmse": rmse[:, cells].nanmean(dim=1),
            "bias_mean": bias_mean[:, cells].nanmean(dim=1),
            "abs_bias_mean": bias_mean[:, cells].abs().nanmean(dim=1),
            "bias_sdii": bias_sdii[:, cells].nanmean(dim=1),
            "abs_bias_sdii": bias_sdii[:, cells].abs().nanmean(dim=1),
            "bias_rx1day": bias_rx1day[:, cells].nanmean(dim=1),
            "abs_bias_rx1day": bias_rx1day[:, cells].abs().nanmean(dim=1),
        }
    return out


def bootstrap_cell_scores(
    per_year: dict,
    land: torch.Tensor,
    n_boot: int,
    seed: int,
    chunk: int = 500,
) -> dict:
    """Bootstrap the cell-by-cell scores by resampling whole years.

    Parameters
    ----------
    per_year : dict
        The yearly maps from `score_point` (its ``"per_year"`` entry).
    land : torch.Tensor of bool, shape (H, W)
        True for land cells.
    n_boot : int
        Number of replicates.
    seed : int
        Seed for the random choice of years. The same seed gives the same
        replicates as `nzrain.scores.bootstrap_years` on the same period.
    chunk : int, default 500
        Replicates to compute at a time. It only limits memory use.

    Returns
    -------
    dict
        As `cell_scores_from_years`, with tensors of shape (n_boot,): each
        score's value in every replicate.
    """
    # The years of every replicate, as positions in the list of years: (n_boot, Y).
    n_years = len(per_year["years"])
    picks = torch.from_numpy(year_picks(n_years, n_boot, seed))

    # Turn each replicate's list of years into counts: how many times each year
    # was picked. `one_hot` writes each pick as a row of zeros with a single 1,
    # and summing those rows counts the picks.
    weights = torch.nn.functional.one_hot(picks, n_years).sum(dim=1)

    # Compute the replicates a chunk at a time and collect the results.
    collected: dict = {}
    for start in range(0, n_boot, chunk):
        part = cell_scores_from_years(per_year, weights[start : start + chunk], land)
        for area, scores in part.items():
            for name, values in scores.items():
                collected.setdefault(area, {}).setdefault(name, []).append(values)

    # Join each score's chunks into one tensor of shape (n_boot,).
    return {
        area: {name: torch.cat(chunks) for name, chunks in scores.items()}
        for area, scores in collected.items()
    }


def climatology_crps(clim: Climatology, period: Period, chunk: int = 20) -> torch.Tensor:
    """Compute the CRPS of the climatology baseline in every cell on every day.

    Climatology's forecast for a day is a distribution: the rainfall of past
    days from the same calendar month, each treated as equally likely.

    Parameters
    ----------
    clim : Climatology
        The baseline, built from the fitting years.
    period : Period
        The days to score.
    chunk : int, default 20
        Days to score at a time. With 504 members, 20 days of 128 x 128 maps
        take about 0.7 GB, and a few times that while they are sorted.

    Returns
    -------
    torch.Tensor, shape (T, H, W)
        Climatology's CRPS in mm/day, on the device that holds the period's
        rainfall.
    """
    # Copy the climatology's fields to the device that holds the rainfall (the
    # graphics card, usually), so that the two can be compared there.
    device = period.y.device
    clim = Climatology(members={m: v.to(device) for m, v in clim.members.items()})

    def ensemble_for(days: slice) -> torch.Tensor:
        """Build climatology's ensemble for a run of days.

        Parameters
        ----------
        days : slice
            The positions of the days in the period, such as ``slice(0, 20)``.

        Returns
        -------
        torch.Tensor, shape (M, t, H, W)
            M past days from the calendar month of each of the t days.
        """
        return clim.ensemble(period.months[days])

    # Score the period a chunk of days at a time: each chunk's ensemble is
    # built, scored and thrown away before the next one.
    return crps_ensemble_chunked(period.y, ensemble_for, len(period.y), chunk)


def score_crps(
    crps: torch.Tensor,
    crps_climatology: torch.Tensor,
    period: Period,
    land: torch.Tensor,
) -> dict:
    """Average a model's CRPS and compare it with climatology's.

    Parameters
    ----------
    crps : torch.Tensor, shape (T, H, W)
        The model's CRPS in every cell on every day, in mm/day. For a
        single-value prediction this is its absolute error. For climatology
        itself, pass the same tensor as ``crps_climatology``.
    crps_climatology : torch.Tensor, shape (T, H, W)
        Climatology's CRPS, from `climatology_crps`.
    period : Period
        The period the T days belong to. Its ``nan_days`` are left out.
    land : torch.Tensor of bool, shape (H, W)
        True for land cells.

    Returns
    -------
    dict
        ``"n_days"``: the number of days scored.

        ``"domain"`` and ``"land"``: for each area, ``crps`` (the model's mean
        CRPS, mm/day), ``crps_climatology`` (climatology's) and ``skill``.

        ``"per_day"``: values for the bootstrap by year: ``"years"``, and for
        each area the day's mean ``crps`` and ``crps_climatology``.

    Notes
    -----
    The skill score is the share of climatology's error that the model removes::

        skill = 1 - (model's mean CRPS) / (climatology's mean CRPS)

    1 is a perfect forecast, 0 is no better than climatology, and a negative
    value is worse than climatology. Both CRPS values are averaged over all
    days and cells first. Averaging a skill computed day by day would instead
    let calm days, on which both CRPS values are tiny, dominate the result.
    """
    # The days to score, as in `score_point`.
    keep = ~period.nan_days
    keep_t = torch.from_numpy(keep).to(crps.device)
    land = land.to(crps.device)

    out: dict = {"n_days": int(keep.sum())}
    per_day: dict = {"years": torch.from_numpy(period.years[keep])}

    for area, mask in {"domain": None, "land": land}.items():
        # Each scored day's mean CRPS over the area, for the model and for
        # climatology: one number per day.
        model_days = area_mean(crps[keep_t], mask)
        clim_days = area_mean(crps_climatology[keep_t], mask)

        # The mean over the days, added up in 64-bit to avoid rounding error.
        model_mean = model_days.double().mean().item()
        clim_mean = clim_days.double().mean().item()

        out[area] = {
            "crps": model_mean,
            "crps_climatology": clim_mean,
            # The share of climatology's error that the model removes.
            "skill": 1.0 - model_mean / clim_mean,
        }

        # Keep the daily values for the bootstrap.
        per_day[area] = {"crps": model_days.cpu(), "crps_climatology": clim_days.cpu()}

    out["per_day"] = per_day
    return out


def bg_crps(
    params: torch.Tensor,
    obs: torch.Tensor,
    n_draws: int,
    seed: int,
    chunk: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate the CRPS of predicted Bernoulli-gamma distributions from random draws.

    For every day and cell, ``n_draws`` values are drawn from the predicted
    distribution and scored as an ensemble with `nzrain.scores.crps_ensemble`.

    Parameters
    ----------
    params : torch.Tensor, shape (T, 3, H, W)
        The predicted parameters for T days: wet-day probability, gamma shape
        and gamma scale.
    obs : torch.Tensor, shape (T, H, W)
        The rainfall that fell, in mm/day, on the same device.
    n_draws : int
        Number of draws per day and cell.
    seed : int
        Seed of the draws. The same seed, number of draws and block size give
        the same draws on the same device.
    chunk : int, optional
        Days per block. By default, as many as keep a block at about
        `MAPS_PER_BLOCK` maps: ``MAPS_PER_BLOCK // n_draws``, at least 1.

    Returns
    -------
    crps : torch.Tensor, shape (T, H, W)
        The estimated CRPS in every cell on every day, in mm/day.
    spread : torch.Tensor, shape (T, H, W)
        The spread term of each estimate (`nzrain.scores.ensemble_spread`).
        Divided by ``n_draws - 1`` it is the amount by which the estimate is
        too high, on average, because the draws are few.

    Notes
    -----
    The estimate has two kinds of error. It is noisy: other draws give a
    slightly different number. And it is a little too high on average, by the
    spread term divided by ``n_draws - 1`` (see `ensemble_spread`). Both shrink
    as the number of draws grows. ``docs/crps_draws.md`` measures them.
    """
    # Days per block, so that a block holds about `MAPS_PER_BLOCK` maps.
    if chunk is None:
        chunk = max(1, MAPS_PER_BLOCK // n_draws)

    # One generator for all the blocks, on the device that holds the parameters.
    generator = torch.Generator(device=params.device).manual_seed(seed)

    # Space for the spread term of every day and cell, filled block by block.
    spread = torch.empty_like(obs)

    def draws_for(days: slice) -> torch.Tensor:
        """Draw the ensemble for a block of days and note its spread term.

        Parameters
        ----------
        days : slice
            The positions of the block's days in the period.

        Returns
        -------
        torch.Tensor, shape (n_draws, t, H, W)
            The draws for those t days.
        """
        ens = bg_sample(params[days], n_draws, generator)
        spread[days] = ensemble_spread(ens)
        return ens

    # Score the period block by block: each block's draws are made, scored and
    # thrown away before the next block's.
    crps = crps_ensemble_chunked(obs, draws_for, len(obs), chunk)

    return crps, spread


def bg_draw(params: torch.Tensor, generator: torch.Generator, chunk: int = 256) -> torch.Tensor:
    """Draw one random value per day and cell from predicted Bernoulli-gamma distributions.

    Parameters
    ----------
    params : torch.Tensor, shape (T, 3, H, W)
        The predicted parameters for T days.
    generator : torch.Generator
        Source of randomness, on the same device as ``params``.
    chunk : int, default 256
        Days to draw at a time. It limits memory use. The same generator state
        and block size give the same draws.

    Returns
    -------
    torch.Tensor, shape (T, H, W)
        One draw for every day and cell, in mm/day.

    Notes
    -----
    Every cell is drawn on its own, from its own distribution. Over many days,
    the drawn values at a cell are spread like the cell's predicted rainfall:
    dry days, ordinary days and the rare very wet day each come up as often as
    the network says they should. That is what makes draws useful for scores
    of heavy rain, which a map of means cannot reach.

    A map of draws is not a rain field, however. The network gives no
    information on how neighbouring cells go together, so a wet draw can sit
    beside a dry one in the middle of a rain band. Such a map looks speckled
    and should not be shown or used as a picture of a day's rain.
    """
    # `bg_sample` gives (1, t, H, W) for one draw; `[0]` drops the first axis.
    parts = [
        bg_sample(params[start : start + chunk], 1, generator)[0]
        for start in range(0, len(params), chunk)
    ]
    return torch.cat(parts)


def climatology_draw(
    clim: Climatology,
    period: Period,
    generator: torch.Generator,
    chunk: int = 20,
) -> torch.Tensor:
    """Draw one random value per day and cell from climatology's ensemble.

    Climatology's forecast for a day is the rainfall of the past days of the
    same calendar month. A draw takes, at each cell separately, the rainfall of
    one of those days chosen at random.

    Parameters
    ----------
    clim : Climatology
        The baseline, built from the fitting years.
    period : Period
        The days to draw for.
    generator : torch.Generator
        Source of randomness, on the device that holds the period's rainfall.
    chunk : int, default 20
        Days to draw at a time, as in `climatology_crps`.

    Returns
    -------
    torch.Tensor, shape (T, H, W)
        One draw for every day and cell, in mm/day.

    Notes
    -----
    The cells are drawn independently, exactly as for the network's
    distributions (see `bg_draw`), so that the two kinds of draw can be
    compared. Taking one whole past day would give a real rain field, but that
    is not what is compared here.
    """
    # Copy the climatology's fields to the device that holds the rainfall.
    device = period.y.device
    clim = Climatology(members={m: v.to(device) for m, v in clim.members.items()})

    parts = []
    for start in range(0, len(period.y), chunk):
        # The block's ensemble: M past days for each of its t days, (M, t, H, W).
        ens = clim.ensemble(period.months[start : start + chunk])

        # For every day and cell, the position of a member chosen at random:
        # whole numbers from 0 to M - 1, shape (1, t, H, W).
        pick = torch.randint(ens.shape[0], (1, *ens.shape[1:]), generator=generator, device=device)

        # `gather` reads, at every day and cell, the member at that position.
        parts.append(torch.gather(ens, 0, pick)[0])

    return torch.cat(parts)


def score_draws(
    draw_fn: Callable[[int], torch.Tensor],
    truth: torch.Tensor,
    period: Period,
    land: torch.Tensor,
    n_realisations: int,
) -> dict:
    """Score several maps of single random draws with the point scores.

    A "realisation" is one draw for every day and cell of the period. Each
    realisation is scored like a single-value prediction, with `score_point`.
    The scores differ a little from one realisation to the next, so several
    are made, and their mean and spread are reported.

    Parameters
    ----------
    draw_fn : callable
        Called as ``draw_fn(k)`` for k = 0, 1, ..., it must return realisation
        k: a tensor of shape (T, H, W) on the device of ``truth``.
    truth : torch.Tensor, shape (T, H, W)
        The rainfall that fell, in mm/day.
    period : Period
        The period the T days belong to.
    land : torch.Tensor of bool, shape (H, W)
        True for land cells.
    n_realisations : int
        How many realisations to score. At least 2, for a spread.

    Returns
    -------
    dict
        ``"n_realisations"``. ``"domain"`` and ``"land"``: every score of
        `score_point`, averaged over the realisations. ``"sd"``: for each area,
        each score's standard deviation between realisations. ``"per_day"``
        and ``"per_year"``: lists with each realisation's values for the
        bootstrap by year, as `score_point` returns them.

    Notes
    -----
    What these scores can and cannot say follows from how a draw is made (see
    `bg_draw`). The wet-day intensity, the yearly maximum and the Wasserstein
    distance look at the amounts at each cell, whatever day they fall on, and
    are meaningful for draws. The mean absolute error and the RMSE of a draw
    are much worse than those of the distribution's mean, because a draw
    scatters around the mean by design. The spectrum score (RALSD) of a draw
    shows that its maps are speckled.
    """
    areas = ("domain", "land")

    # Each realisation's scores and its values for the bootstrap.
    scored: list[dict] = []
    for k in range(n_realisations):
        scored.append(score_point(draw_fn(k), truth, period, land))

    out: dict = {"n_realisations": n_realisations, "sd": {}}
    for area in areas:
        # Each score's value in every realisation, then their mean and spread.
        names = list(scored[0][area])
        values = {name: [one[area][name] for one in scored] for name in names}
        out[area] = {name: statistics.fmean(values[name]) for name in names}
        out["sd"][area] = {name: statistics.stdev(values[name]) for name in names}

    out["per_day"] = [one["per_day"] for one in scored]
    out["per_year"] = [one["per_year"] for one in scored]
    return out


def wet_day_check(
    prob: torch.Tensor,
    truth: torch.Tensor,
    period: Period,
    land: torch.Tensor,
) -> dict:
    """Compare the predicted chance of a wet day with how often wet days occurred.

    Parameters
    ----------
    prob : torch.Tensor, shape (T, H, W)
        The predicted probability of more than 1 mm, for every day and cell.
    truth : torch.Tensor, shape (T, H, W)
        The rainfall that fell, in mm/day.
    period : Period
        The period the T days belong to. Its ``nan_days`` are left out.
    land : torch.Tensor of bool, shape (H, W)
        True for land cells.

    Returns
    -------
    dict
        For each of ``"domain"`` and ``"land"``:

        - ``wet_prob``: the mean predicted probability over all days and cells;
        - ``wet_freq``: the share of days and cells with more than 1 mm;
        - ``abs_bias_wet_prob``: at each cell, the mean predicted probability
          minus the cell's share of wet days; then the mean over the cells of
          the absolute value.

    Notes
    -----
    This is one simple check and not a study of calibration. If the first two
    numbers agree, wet days are predicted about as often as they occur, over
    the area as a whole. The third number says whether that also holds cell by
    cell. Neither says whether a predicted 70% comes true 70% of the time,
    which would need the days sorted by their predicted probability.
    """
    # The days to score, as in `score_point`.
    keep = torch.from_numpy(~period.nan_days).to(prob.device)
    prob = prob[keep]

    # 1.0 where more than 1 mm fell, 0.0 elsewhere: the loss's definition of wet.
    wet = (truth[keep] > WET_THRESHOLD).to(prob.dtype)

    # At each cell: the mean predicted probability, and the share of wet days.
    # Added up in 64-bit to avoid rounding error.
    prob_map = prob.mean(dim=0, dtype=torch.float64)
    freq_map = wet.mean(dim=0, dtype=torch.float64)

    land = land.to(prob.device)
    out: dict = {}
    for area, mask in {"domain": None, "land": land}.items():
        # Every day has the same cells, so the mean over cells of a cell's
        # mean over days is the mean over all days and cells.
        out[area] = {
            "wet_prob": area_mean(prob_map, mask).item(),
            "wet_freq": area_mean(freq_map, mask).item(),
            "abs_bias_wet_prob": area_mean((prob_map - freq_map).abs(), mask).item(),
        }
    return out


def climatology_wet_probability(clim: Climatology, period: Period) -> torch.Tensor:
    """Give climatology's chance of a wet day for every day and cell.

    Parameters
    ----------
    clim : Climatology
        The baseline, built from the fitting years.
    period : Period
        The days to give it for.

    Returns
    -------
    torch.Tensor, shape (T, H, W)
        For each day, the share of the ensemble members of its calendar month
        with more than 1 mm at each cell, on the device of the period's
        rainfall. The members are those of `Climatology.ensemble`.
    """
    device = period.y.device

    # One map per calendar month: the share of that month's members over 1 mm.
    maps = {}
    for month in range(1, 13):
        members = clim.ensemble(np.array([month]))[:, 0]  # (M, H, W)
        maps[month] = (members > WET_THRESHOLD).float().mean(dim=0).to(device)

    # Look up each day's month and stack along the day axis.
    return torch.stack([maps[int(m)] for m in period.months])


def distribution_checks(
    params: torch.Tensor,
    truth: torch.Tensor,
    period: Period,
    land: torch.Tensor,
    chunk: int = 256,
) -> dict:
    """Compute the scores that need the Bernoulli-gamma parameters themselves.

    Parameters
    ----------
    params : torch.Tensor, shape (T, 3, H, W)
        The predicted parameters for T days.
    truth : torch.Tensor, shape (T, H, W)
        The rainfall that fell, in mm/day.
    period : Period
        The period the T days belong to. Its ``nan_days`` are left out.
    land : torch.Tensor of bool, shape (H, W)
        True for land cells.
    chunk : int, default 256
        Days to work on at a time when computing the median.

    Returns
    -------
    dict
        For each of ``"domain"`` and ``"land"``, the three numbers of
        `wet_day_check` and two more, in mm/day:

        - ``mae_median``: the mean absolute error of the distribution's median;
        - ``crps_under_1mm``: how much higher the CRPS is against the rainfall
          as it fell than against the same rainfall with every amount of 1 mm
          or less set to 0 (see Notes).

    Notes
    -----
    The median. Of all single values, the one that minimises the expected
    absolute error under a distribution is its median, not its mean. Daily
    rain is skewed, so the median lies below the mean, and at a cell that is
    more likely dry than wet it is 0. The median's error therefore shows what
    a single value chosen for the absolute error can reach, beside the mean's.

    Small amounts in the truth. The distribution puts a lump of probability
    1 - p on exactly 0 mm and none between 0 and the 1 mm threshold. When an
    amount y of 1 mm or less fell, the CRPS is ``y * (1 - 2 p)`` higher than if
    exactly 0 mm had fallen: writing the CRPS as the squared area between the
    forecast's cumulative probability (1 - p all the way from 0 to 1 mm) and
    the step at y, moving the step from 0 to y changes the area by
    ``y * ((1 - p)^2 - p^2)``. ``crps_under_1mm`` is this amount averaged over
    all days and cells (0 where more than 1 mm fell). It is the difference
    between the CRPS against the rainfall as it fell and the CRPS against
    rainfall with every amount of 1 mm or less set to 0. The forecast is the
    same in both. The number therefore says how much of the score depends on
    how small amounts are counted in the truth. It does not say what a
    distribution that covered small amounts would score, and at a cell where
    rain is likely (p above one half) it is negative.
    """
    # The wet-day check, on the predicted probability (the first parameter).
    out = wet_day_check(params[:, 0], truth, period, land)

    # The days to score, as in `score_point`.
    keep = torch.from_numpy(~period.nan_days).to(truth.device)
    truth_kept = truth[keep]
    p_kept = params[:, 0][keep]

    # The median of every distribution, a block of days at a time: (T, H, W).
    median = torch.cat(
        [bg_quantile(params[start : start + chunk], 0.5) for start in range(0, len(params), chunk)]
    )
    abs_error_median = (median[keep] - truth_kept).abs()

    # The cost of amounts at or under the threshold: y * (1 - 2 p) there, 0 elsewhere.
    small = truth_kept <= WET_THRESHOLD
    cost = torch.where(small, truth_kept * (1.0 - 2.0 * p_kept), torch.zeros_like(truth_kept))

    land = land.to(truth.device)
    for area, mask in {"domain": None, "land": land}.items():
        # The mean over cells of each day, then over the days in 64-bit.
        out[area]["mae_median"] = area_mean(abs_error_median, mask).double().mean().item()
        out[area]["crps_under_1mm"] = area_mean(cost, mask).double().mean().item()

    return out
