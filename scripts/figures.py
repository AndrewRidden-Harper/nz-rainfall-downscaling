"""Draw the evaluation figures for one period.

Two figures are written, as PNG files:

- ``example_day_<years>_<date>.png``: one day. The coarse weather that the
  networks are given, the rainfall that fell, and each model's prediction.
- ``score_maps_<years>.png``: maps over land of each model's bias of mean
  rainfall and of its root mean square error.

The models are the climatology baseline (its mean map) and the trained runs
named on the command line. A run's predictions must already have been saved by
``scripts/evaluate.py`` for the same period. For a network that predicts a
distribution, the saved prediction is the mean of each distribution.

With ``--distribution-run``, a third figure is written for that run, which must
be a network that predicts a Bernoulli-gamma distribution:

- ``distribution_day_<years>_<date>.png``: the same day. The predicted chance
  of more than 1 mm, the rainfall that fell, the mean of each cell's
  distribution, its 95th percentile, and one random draw per cell. The last
  panel is not a rain field: the cells are drawn independently.

With ``--suffix``, that text is added to the file names, so that figures with
a different set of models do not replace the ones already drawn.

Usage:
    uv run python scripts/figures.py --runs runs/deepesd-mse-seed0
    uv run python scripts/figures.py --runs runs/deepesd-mse-seed0 --date 1979-07-28
    uv run python scripts/figures.py --period test_hist --suffix rung2 \
        --runs runs/deepesd-mse-seed0 runs/unet-mse-seed0
    uv run python scripts/figures.py --period test_hist --suffix rung3 \
        --runs runs/deepesd-mse-p15-seed0 runs/unet-mse-seed0 runs/unet-bg-lr3e4-seed0 \
        --distribution-run runs/unet-bg-lr3e4-seed0
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

# Draw straight to files, without opening a window. This must be set before
# `pyplot` is imported.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Rectangle

from nzrain.data import FILES, TIME_CODER, load_static
from nzrain.evaluate import (
    DRAW_REALISATIONS_SEED,
    PERIODS,
    load_evaluation_period,
    years_label,
)
from nzrain.losses import bg_mean, bg_quantile, bg_sample
from nzrain.models import build_model
from nzrain.scores import area_mean

# Colours for text, axes and the page. Text is always in these inks, never in a
# data colour.
INK, INK_2, SURFACE = "#191919", "#666666", "#ffffff"

# Rainfall classes in mm/day, and one colour for each: a pale grey for "under
# 1 mm" (a dry day), then one blue hue from light to dark.
RAIN_BOUNDS = [0, 1, 2, 5, 10, 20, 50, 1000]
RAIN_COLOURS = ["#f1f3f5", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e"]

# Error classes in mm/day for the root mean square error, and seven steps of the
# same blue. The classes are narrow where most land cells lie and wide in the
# wet mountains. They are fixed, so a colour means the same in every figure.
RMSE_BOUNDS = [0, 3, 5, 7, 10, 15, 20]
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

# Seven steps from red through a neutral grey to blue, for a quantity with a
# sign (a bias): red for too dry, grey for about right, blue for too wet.
RED_GREY_BLUE = LinearSegmentedColormap.from_list(
    "red_grey_blue", ["#8f1d1e", "#ec4647", "#efefef", "#257de0", "#0e3d7e"]
)
DIVERGING = [RED_GREY_BLUE(k / 6) for k in range(7)]

# One orange hue from light to dark, for humidity. It is a second quantity in
# the same figure as rainfall, so it gets a hue of its own.
ORANGES = LinearSegmentedColormap.from_list("oranges", ["#fdebe0", "#f47230", "#7a2f0c"])

# Classes for a probability, and one step of the orange hue for each. In the
# figure of a day's predicted distribution the probability is the second
# quantity beside rainfall, so it takes the second hue.
PROBABILITY_BOUNDS = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
PROBABILITY_COLOURS = [ORANGES(k / 5) for k in range(6)]

# Text settings shared by all figures.
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
    }
)


def cell_edges(lat: np.ndarray, lon: np.ndarray) -> list[float]:
    """Give the outer edges of a grid, for placing an image on a map.

    The files store the coordinates of cell centres. An image covers whole
    cells, so its edges lie half a cell beyond the first and last centres.

    Parameters
    ----------
    lat : numpy.ndarray, shape (H,)
        Latitudes of the cell centres, in increasing order.
    lon : numpy.ndarray, shape (W,)
        Longitudes of the cell centres, in increasing order.

    Returns
    -------
    list of float
        ``[west, east, south, north]`` in degrees, as matplotlib's ``extent``.
    """
    # Half the spacing between neighbouring centres, in each direction.
    half_lat, half_lon = (lat[1] - lat[0]) / 2, (lon[1] - lon[0]) / 2

    return [lon[0] - half_lon, lon[-1] + half_lon, lat[0] - half_lat, lat[-1] + half_lat]


def nice_ceiling(value: float) -> float:
    """Round a positive number up to the next 1, 2 or 5 times a power of ten.

    Used to end a colour scale on a round number.

    Parameters
    ----------
    value : float
        A positive number.

    Returns
    -------
    float
        The smallest of ..., 0.5, 1, 2, 5, 10, 20, ... that is not below ``value``.

    Examples
    --------
    >>> nice_ceiling(3.2)
    5.0
    >>> nice_ceiling(0.13)
    0.2
    """
    # The power of ten just below the value: 1 for 3.2, 0.1 for 0.13.
    power = 10.0 ** math.floor(math.log10(value))

    # The first of 1, 2, 5 and 10 times that power to reach the value. The tiny
    # allowance keeps a value that is already round, such as 0.2, where it is.
    for step in (1, 2, 5, 10):
        if step * power >= value * (1 - 1e-9):
            return step * power

    return 10 * power


def style_map(ax, title: str, subtitle: str, show_lat: bool) -> None:
    """Give a map panel its title, its tick labels and a clean frame.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The panel.
    title : str
        Bold title, at the top left.
    subtitle : str
        A line under the title, in the secondary ink.
    show_lat : bool
        Whether to label the latitudes. Only a row's first panel needs them.
    """
    # Title and subtitle, left-aligned above the panel.
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=18)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK_2, fontsize=10)

    # One degree of longitude is shorter than one of latitude this far south.
    # Stretching the vertical axis by 1 / cos(latitude) gives the map its true shape.
    ax.set_aspect(1 / np.cos(np.deg2rad(41)))

    # A few tick labels in degrees, without tick marks or a box around the map.
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}°E")
    ax.yaxis.set_major_formatter(lambda v, _: f"{-v:.0f}°S")
    ax.locator_params(nbins=4)
    ax.tick_params(length=0, labelleft=show_lat)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_coast(ax, lat: np.ndarray, lon: np.ndarray, land: np.ndarray) -> None:
    """Draw the coastline as the boundary between land and sea cells.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The panel.
    lat : numpy.ndarray, shape (H,)
        Latitudes of the fine grid's cell centres.
    lon : numpy.ndarray, shape (W,)
        Longitudes of the fine grid's cell centres.
    land : numpy.ndarray of bool, shape (H, W)
        True for land cells.
    """
    # A contour at 0.5 of a field that is 1 on land and 0 at sea runs along the coast.
    ax.contour(lon, lat, land.astype(float), levels=[0.5], colors=INK_2, linewidths=0.6)


def figure_example_day(
    out_path: Path,
    date_text: str,
    inputs: xr.Dataset,
    truth: np.ndarray,
    predictions: dict[str, np.ndarray],
    lat: np.ndarray,
    lon: np.ndarray,
    land: np.ndarray,
) -> None:
    """Draw one day: the coarse inputs, the rainfall that fell, each prediction.

    Parameters
    ----------
    out_path : pathlib.Path
        Where to write the PNG file.
    date_text : str
        The day, for the titles, such as ``"1979-07-28"``.
    inputs : xarray.Dataset
        That day's coarse input fields in their original units, on the
        16 x 16 grid, with ``lat`` and ``lon`` coordinates.
    truth : numpy.ndarray, shape (H, W)
        The rainfall that fell, in mm/day.
    predictions : dict of str to numpy.ndarray
        Each model's predicted rainfall for the day, shape (H, W), by name.
    lat : numpy.ndarray, shape (H,)
        Latitudes of the fine grid.
    lon : numpy.ndarray, shape (W,)
        Longitudes of the fine grid.
    land : numpy.ndarray of bool, shape (H, W)
        True for land cells.
    """
    # One panel for the inputs, one for the truth and one per prediction.
    n_panels = 2 + len(predictions)
    fig, axes = plt.subplots(1, n_panels, figsize=(3.7 * n_panels, 4.9), constrained_layout=True)

    # ------------------------------------------------- panel 1: the inputs

    ax = axes[0]
    coarse_lat, coarse_lon = inputs["lat"].values, inputs["lon"].values

    # Humidity at 850 hPa (about 1.5 km up), converted from kg/kg to g/kg, as
    # colour. Moist air arriving from the sea is what rain is made from.
    humidity = ax.imshow(
        inputs["q_850"].values * 1000,
        origin="lower",
        extent=cell_edges(coarse_lat, coarse_lon),
        cmap=ORANGES,
        interpolation="nearest",
    )

    # The wind at the same level, as an arrow at each coarse grid point: `u` is
    # its eastward part and `v` its northward part, in m/s.
    u, v = inputs["u_850"].values, inputs["v_850"].values
    ax.quiver(coarse_lon, coarse_lat, u, v, color=INK, width=0.006)

    # The speed of the strongest wind, to give the arrows a scale in the caption.
    top_speed = float(np.hypot(u, v).max())

    # The coast, and a box around the area that the predictions cover. The
    # networks see a much wider area than the one they predict.
    draw_coast(ax, lat, lon, land)
    west, east, south, north = cell_edges(lat, lon)
    ax.add_patch(Rectangle((west, south), east - west, north - south, fill=False, ec=INK, lw=1.2))

    style_map(ax, "What the network is given", "humidity and wind at 850 hPa", show_lat=True)

    # The humidity scale, under its panel.
    bar = fig.colorbar(humidity, ax=ax, orientation="horizontal", shrink=0.9, pad=0.04)
    bar.set_label(
        f"Specific humidity, g/kg\nLongest arrow: {top_speed:.0f} m/s. Box: the area predicted."
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)

    # -------------------------------------- the other panels: rainfall maps

    # The rainfall classes and their colours, shared by all the rainfall panels.
    cmap, norm = ListedColormap(RAIN_COLOURS), BoundaryNorm(RAIN_BOUNDS, len(RAIN_COLOURS))

    # The truth first, then each prediction: (title, subtitle, field).
    panels = [("The rain that fell", date_text, truth)]
    panels += [(name, "predicted", field) for name, field in predictions.items()]

    for ax, (title, subtitle, field) in zip(axes[1:], panels, strict=True):
        rain = ax.imshow(
            field,
            origin="lower",
            extent=cell_edges(lat, lon),
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
        )
        draw_coast(ax, lat, lon, land)
        style_map(ax, title, subtitle, show_lat=ax is axes[1])

    # One rainfall scale under the rainfall panels. `spacing="uniform"` gives
    # every class the same width, although the classes are not equally wide in mm.
    bar = fig.colorbar(
        rain,
        ax=axes[1:],
        orientation="horizontal",
        shrink=0.6,
        aspect=38,
        pad=0.04,
        ticks=RAIN_BOUNDS[1:-1],
        spacing="uniform",
    )
    bar.set_label("Rain in the day, mm (lightest: under 1 mm; darkest: over 50 mm)")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def figure_distribution_day(
    out_path: Path,
    date_text: str,
    truth: np.ndarray,
    probability: np.ndarray,
    mean: np.ndarray,
    high: np.ndarray,
    draw: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    land: np.ndarray,
) -> None:
    """Draw one day as a network with a Bernoulli-gamma output predicts it.

    Parameters
    ----------
    out_path : pathlib.Path
        Where to write the PNG file.
    date_text : str
        The day, for the titles, such as ``"1979-07-28"``.
    truth : numpy.ndarray, shape (H, W)
        The rainfall that fell, in mm/day.
    probability : numpy.ndarray, shape (H, W)
        The predicted chance of more than 1 mm at each cell, between 0 and 1.
    mean : numpy.ndarray, shape (H, W)
        The mean of each cell's predicted distribution, in mm/day.
    high : numpy.ndarray, shape (H, W)
        The 95th percentile of each cell's predicted distribution, in mm/day.
    draw : numpy.ndarray, shape (H, W)
        One random draw from each cell's distribution, the cells drawn
        independently of each other.
    lat : numpy.ndarray, shape (H,)
        Latitudes of the fine grid.
    lon : numpy.ndarray, shape (W,)
        Longitudes of the fine grid.
    land : numpy.ndarray of bool, shape (H, W)
        True for land cells.

    Notes
    -----
    The 95th percentile is taken cell by cell: at each cell, the amount that
    the network gives a 5% chance of being exceeded. The map of these amounts
    is not a forecast of one possible day. The panel of random draws is not
    one either, because nothing makes neighbouring cells rain together; it is
    there to show what independent draws look like.
    """
    fig, axes = plt.subplots(1, 5, figsize=(3.7 * 5, 4.9), constrained_layout=True)

    # ------------------------------------------- panel 1: the chance of rain

    ax = axes[0]
    image = ax.imshow(
        probability,
        origin="lower",
        extent=cell_edges(lat, lon),
        cmap=ListedColormap(PROBABILITY_COLOURS),
        norm=BoundaryNorm(PROBABILITY_BOUNDS, len(PROBABILITY_COLOURS)),
        interpolation="nearest",
    )
    draw_coast(ax, lat, lon, land)
    style_map(ax, "Chance of more than 1 mm", "predicted", show_lat=True)

    # The probability scale, under its panel, with every class the same width.
    bar = fig.colorbar(
        image,
        ax=ax,
        orientation="horizontal",
        shrink=0.9,
        pad=0.04,
        ticks=PROBABILITY_BOUNDS[1:-1],
        spacing="uniform",
    )
    bar.set_label("Probability of a wet day\n(lightest: under 0.1; darkest: over 0.9)")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)

    # -------------------------------------- the other panels: rainfall maps

    # The rainfall classes and their colours, as in the figure of the example day.
    cmap, norm = ListedColormap(RAIN_COLOURS), BoundaryNorm(RAIN_BOUNDS, len(RAIN_COLOURS))

    # (title, subtitle, field) for each rainfall panel.
    panels = [
        ("The rain that fell", date_text, truth),
        ("Mean of the distribution", "predicted, cell by cell", mean),
        ("95th percentile", "a 5% chance of more, cell by cell", high),
        ("One random draw per cell", "cells drawn independently: not a rain field", draw),
    ]

    for ax, (title, subtitle, field) in zip(axes[1:], panels, strict=True):
        rain = ax.imshow(
            field,
            origin="lower",
            extent=cell_edges(lat, lon),
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
        )
        draw_coast(ax, lat, lon, land)
        style_map(ax, title, subtitle, show_lat=False)

    # One rainfall scale under the four rainfall panels.
    bar = fig.colorbar(
        rain,
        ax=axes[1:],
        orientation="horizontal",
        shrink=0.6,
        aspect=38,
        pad=0.04,
        ticks=RAIN_BOUNDS[1:-1],
        spacing="uniform",
    )
    bar.set_label("Rain in the day, mm (lightest: under 1 mm; darkest: over 50 mm)")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def figure_score_maps(
    out_path: Path,
    years_text: str,
    truth: torch.Tensor,
    predictions: dict[str, torch.Tensor],
    lat: np.ndarray,
    lon: np.ndarray,
    land: np.ndarray,
) -> None:
    """Draw maps over land of each model's bias of mean rainfall and its RMSE.

    Parameters
    ----------
    out_path : pathlib.Path
        Where to write the PNG file.
    years_text : str
        The period, for the title, such as ``"1979 to 1980"``.
    truth : torch.Tensor, shape (T, H, W)
        The rainfall that fell on the scored days, in mm/day.
    predictions : dict of str to torch.Tensor
        Each model's predictions for the same days, shape (T, H, W), by name.
    lat : numpy.ndarray, shape (H,)
        Latitudes of the fine grid.
    lon : numpy.ndarray, shape (W,)
        Longitudes of the fine grid.
    land : numpy.ndarray of bool, shape (H, W)
        True for land cells. The sea is left blank.
    """
    # The two maps for each model, with the sea cells set to NaN so that they
    # are left blank.
    bias, rmse = {}, {}
    for name, pred in predictions.items():
        # Bias of the mean: the model's mean rainfall minus the true mean, at
        # each cell. Positive is too wet.
        bias_map = (pred.mean(dim=0) - truth.mean(dim=0)).numpy()

        # Root mean square error over the days, at each cell.
        rmse_map = (pred - truth).square().mean(dim=0).sqrt().numpy()

        bias[name] = np.where(land, bias_map, np.nan)
        rmse[name] = np.where(land, rmse_map, np.nan)

    # Where the bias scale ends: a round number at or above the 98th percentile
    # of the land values of all models. The few cells beyond it take the end
    # colour, and one extreme cell cannot wash out the rest of the map.
    bias_top = nice_ceiling(np.nanpercentile(np.abs(np.stack(list(bias.values()))), 98))

    # Bias: seven classes, symmetric about zero. The middle class, shown in
    # grey, spans a fifth of the scale either side of zero. `extend="both"`
    # adds the two end classes for values beyond the scale.
    bias_bounds = bias_top * np.array([-1.0, -0.6, -0.2, 0.2, 0.6, 1.0])
    bias_cmap = ListedColormap(DIVERGING[1:-1]).with_extremes(
        under=DIVERGING[0], over=DIVERGING[-1], bad=SURFACE
    )
    bias_norm = BoundaryNorm(bias_bounds, bias_cmap.N)

    # RMSE: the fixed classes, with the darkest blue for values beyond the last.
    rmse_cmap = ListedColormap(BLUES[:-1]).with_extremes(over=BLUES[-1], bad=SURFACE)
    rmse_norm = BoundaryNorm(RMSE_BOUNDS, rmse_cmap.N)

    # A grid of panels: one column per model, a row of bias maps above a row of
    # RMSE maps. `squeeze=False` keeps `axes` two-dimensional even with one model.
    n = len(predictions)
    #
    # The layout leaves half an inch above and below every panel (`h_pad`).
    # Each panel's two-line title is written above it as plain text, which the
    # automatic layout does not make room for: with four models the maps are
    # as tall as their row, and without this space the titles run into the row
    # above or off the top.
    fig, axes = plt.subplots(
        2, n, figsize=(3.6 * n + 1.3, 9.4), constrained_layout={"h_pad": 0.5}, squeeze=False
    )

    # The two rows: (maps, colours, classes, what the row shows, scale label,
    # which ends of the scale are open).
    rows = [
        (bias, bias_cmap, bias_norm, "bias of mean rainfall", "mm/day (blue: too wet)", "both"),
        (rmse, rmse_cmap, rmse_norm, "root mean square error", "mm/day", "max"),
    ]

    for row, (maps, cmap, norm, what, unit, extend) in enumerate(rows):
        for col, (name, field) in enumerate(maps.items()):
            ax = axes[row, col]
            image = ax.imshow(
                field,
                origin="lower",
                extent=cell_edges(lat, lon),
                cmap=cmap,
                norm=norm,
                interpolation="nearest",
            )
            draw_coast(ax, lat, lon, land)
            style_map(ax, name, f"{what}, {years_text}", show_lat=col == 0)

        # One scale for the row, at its right-hand end. `spacing="uniform"`
        # gives every class the same height, whatever its width in mm/day.
        bar = fig.colorbar(
            image, ax=axes[row, :], shrink=0.7, pad=0.02, extend=extend, spacing="uniform"
        )
        bar.set_label(unit)
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0)

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def check_distribution_run(run_dir: Path, period: str) -> None:
    """Stop if a run's distribution cannot be drawn, or may not be, for a period.

    It cannot be drawn for a network that predicts one value per cell. And it
    may not be drawn for a test period the run was not scored on, because
    the distribution figure runs the network on one day of the period. For a
    test period that is a look at the test years, so it is allowed only for a
    run that has already been scored on that period, which takes the
    deliberate ``--final`` of ``scripts/evaluate.py``. The early-stopping
    years need no such check.

    Parameters
    ----------
    run_dir : pathlib.Path
        The run's folder.
    period : {"val", "test_hist", "test_future"}
        The period the figures are drawn for.

    Raises
    ------
    SystemExit
        If the run is not of kind ``bg``, or if the period is a test period
        and the run's scores file has no entry for it.
    """
    # The run's settings: it must be a network that predicts a distribution.
    config = json.loads((run_dir / "config.json").read_text())
    if config["kind"] != "bg":
        raise SystemExit(f"{run_dir.name} does not predict a distribution.")

    # The early-stopping years are open to every such run.
    if period == "val":
        return

    # The periods the run has been scored on: the keys of its scores file.
    path = run_dir / "scores.json"
    scored = json.loads(path.read_text()) if path.exists() else {}
    if period not in scored:
        raise SystemExit(
            f"{run_dir.name} has not been scored on {period}. The figure of its distribution "
            "would run it on a day of a test period, which is only done for a final model: "
            "score it first with scripts/evaluate.py --final, or draw the early-stopping years."
        )


def main() -> None:
    """Draw both figures for one period, as asked on the command line."""
    parser = argparse.ArgumentParser(description="Draw the evaluation figures for one period.")
    parser.add_argument("--runs", type=Path, nargs="*", default=[], help="run folders to include")
    parser.add_argument("--period", choices=PERIODS, default="val")
    parser.add_argument(
        "--date", default=None, help="example day as YYYY-MM-DD (default: the wettest over land)"
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/NZ_domain"
    )
    parser.add_argument(
        "--outputs-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/outputs"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    parser.add_argument(
        "--suffix", default=None, help="text added to the end of the file names, such as rung2"
    )
    parser.add_argument(
        "--distribution-run",
        type=Path,
        default=None,
        help="a run of kind bg, to draw its predicted distribution for the example day",
    )
    args = parser.parse_args()

    # A run's distribution is drawn only for a network that predicts one, and
    # for a test period only if the run was scored on it. Checked before
    # anything is loaded.
    if args.distribution_run is not None:
        check_distribution_run(args.distribution_run, args.period)

    # The end of the file names: nothing, or an underscore and the suffix.
    ending = "" if args.suffix is None else f"_{args.suffix}"

    # ---------------------------------------------------------------- load

    # The period (its rainfall is the truth) and climatology, on the processor.
    period, clim = load_evaluation_period(args.data_dir, args.period)
    label = years_label(period)

    # The terrain (for the distribution figure's network) and the land mask,
    # as a tensor and as a NumPy array.
    terrain, terrain64, land_t = load_static(args.data_dir)
    land = land_t.numpy()

    # The file that holds this period: the early-stopping years are part of the
    # training file. Its target file gives the fine grid's coordinates.
    file_key = "train" if args.period == "val" else args.period
    target = xr.open_dataset(args.data_dir / FILES[file_key][1], decode_times=TIME_CODER)
    lat, lon = target["lat"].values, target["lon"].values

    # Each model's predictions for the whole period, by name. Climatology's
    # single-value prediction is the mean map of each day's month.
    predictions = {"Climatology": clim.mean(period.months)}
    for run in args.runs:
        path = args.outputs_dir / run.name / f"pred_{label}.pt"
        if not path.exists():
            raise SystemExit(f"{path} not found: run scripts/evaluate.py for this run first.")
        predictions[run.name] = torch.load(path)

    # -------------------------------------------------------- example day

    if args.date is None:
        # The wettest day over land: the day whose mean rainfall over the land
        # cells is largest.
        k = int(area_mean(period.y, land_t).argmax())
    else:
        # The position of the requested day in the period.
        year, month, day = (int(part) for part in args.date.split("-"))
        matches = [
            i for i, t in enumerate(period.time) if (t.year, t.month, t.day) == (year, month, day)
        ]
        if not matches:
            raise SystemExit(f"{args.date} is not a day of the period {label}.")
        k = matches[0]

    # The day's date as text, such as "1979-07-28".
    t = period.time[k]
    date_text = f"{t.year}-{t.month:02d}-{t.day:02d}"

    # The day's coarse inputs in their original units, read from the inputs
    # file. `period.x` holds them scaled, which is harder to read on a map.
    inputs = xr.open_dataset(args.data_dir / FILES[file_key][0], decode_times=TIME_CODER)
    inputs_day = inputs.sel(time=period.time[k])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"example_day_{label}_{date_text}{ending}.png"
    figure_example_day(
        out_path,
        date_text,
        inputs_day,
        period.y[k].numpy(),
        {name: pred[k].numpy() for name, pred in predictions.items()},
        lat,
        lon,
        land,
    )
    print(f"wrote {out_path}")

    # ---------------------------------------- the day's predicted distribution

    if args.distribution_run is not None:
        # The run's settings. `check_distribution_run` has already made sure
        # that it is a network that predicts a distribution.
        config = json.loads((args.distribution_run / "config.json").read_text())

        # Build the network and fill it with the saved weights of its best
        # epoch. One day is quick to predict on the processor.
        model = build_model(config["model"], config["kind"])
        weights = torch.load(args.distribution_run / "checkpoints" / "best.pt", map_location="cpu")
        model.load_state_dict(weights)
        model.eval()

        # The three parameter maps for the example day: (1, 3, H, W).
        with torch.no_grad():
            params = model(period.x[k : k + 1], terrain, terrain64)

        # One random draw per cell, with the seed of the first map of draws
        # that `scripts/evaluate.py` scores. `[0, 0]` drops the draw axis and
        # the day axis.
        generator = torch.Generator().manual_seed(DRAW_REALISATIONS_SEED)
        one_draw = bg_sample(params, 1, generator)[0, 0]

        out_path = args.out_dir / f"distribution_day_{label}_{date_text}{ending}.png"
        figure_distribution_day(
            out_path,
            date_text,
            period.y[k].numpy(),
            params[0, 0].numpy(),
            bg_mean(params)[0].numpy(),
            bg_quantile(params, 0.95)[0].numpy(),
            one_draw.numpy(),
            lat,
            lon,
            land,
        )
        print(f"wrote {out_path}")

    # --------------------------------------------------------- score maps

    # Leave out the days with a missing input value, as the scores do.
    keep = torch.from_numpy(~period.nan_days)
    out_path = args.out_dir / f"score_maps_{label}{ending}.png"
    figure_score_maps(
        out_path,
        label.replace("_", " to "),
        period.y[keep],
        {name: pred[keep] for name, pred in predictions.items()},
        lat,
        lon,
        land,
    )
    print(f"wrote {out_path}")


# Run `main` only when this file is run as a program, not when it is imported.
if __name__ == "__main__":
    main()
