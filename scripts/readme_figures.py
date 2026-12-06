"""Draw the figures of the README's sections.

Four figures are written, as PNG files:

- ``baseline.png``: the rain that fell on three days of one month (the driest,
  the median and the wettest, by mean rain over land), and beside them the one
  map that climatology gives for every day of that month.
- ``networks.png``: a diagram of the four networks as two choices: the
  architecture, and what is predicted for each cell. The small pictures in it
  are drawn to show the idea and are not data; the counts of weights are those
  of the networks the package builds.
- ``distribution.png``: one day as one run of the U-Net with the Bernoulli-gamma
  output predicts it. A map of the chance of more than 1 mm, and along one line
  of cells the range between the 5th and the 95th percentile, the median, and
  the rain that fell. The day is the month's median day unless one is named.
- ``crps.png``: the mean CRPS of the five models on the test years, read from
  the summary that ``scripts/summarise.py`` saved.

Nothing is trained and nothing is scored. For ``distribution.png`` the network
is run on one day of the test years, which is done only for a run that was
already scored on them (see `check_run`).

Usage:
    uv run python scripts/readme_figures.py --run runs/unet-bg-seed0
"""

import argparse
import calendar
import json
from dataclasses import dataclass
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
from matplotlib.patches import FancyBboxPatch, Rectangle
from scipy.stats import gamma

from nzrain.data import FILES, TIME_CODER, load_static
from nzrain.evaluate import load_evaluation_period
from nzrain.losses import bg_quantile
from nzrain.models import Kind, build_model

# Colours for text and lines, the rainfall classes in mm/day with one blue for
# each, and the classes of a chance with one orange for each. They are the ones
# of `scripts/figures.py` (a test checks this), so that a colour means the same
# in every figure.
INK, INK_2 = "#191919", "#666666"
RAIN_BOUNDS = [0, 1, 2, 5, 10, 20, 50, 1000]
RAIN_COLOURS = ["#f1f3f5", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e"]
ORANGES = LinearSegmentedColormap.from_list("oranges", ["#fdebe0", "#f47230", "#7a2f0c"])
PROBABILITY_BOUNDS = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
PROBABILITY_COLOURS = [ORANGES(k / 5) for k in range(6)]

# Quiet greys: frames and rules, grid lines, and the fill of a box.
RULE, GRID, PANEL = "#c2c2c2", "#e3e3e3", "#f6f7f8"

# One colour for each kind of model: no network, one value per cell, a
# distribution per cell. Wherever a colour is used a heading says the same in
# words, so nothing is told apart by colour alone.
GREY, BLUE, ORANGE, ORANGE_LIGHT = "#9a9a9a", "#257de0", "#f47230", "#fbd3bd"

# The range of a distribution and its middle, in two blues of the rain scale.
BAND, LINE = "#cce3fd", "#1b64be"

# Every figure is 11 inches wide at 160 dots per inch. The README shows it
# about 880 pixels wide, so one point of text is about 1.1 pixels there.
WIDTH, DPI = 11.0, 160

# Text sizes in points: a heading, ordinary text, and small labels.
HEADING, TEXT, SMALL = 12.0, 11.5, 10.0

# On a map of New Zealand a degree of longitude is shorter than a degree of
# latitude, by the cosine of the latitude. Maps are stretched by this much
# from north to south so that distances look right near 41 S.
ASPECT = 1 / np.cos(np.deg2rad(41))

# The period the figures are drawn for: the test years, 1981 to 2000.
PERIOD = "test_hist"

# The ends of the range drawn for a distribution: the 5th and the 95th
# percentile, so the network gives the rain a 9 in 10 chance of falling inside.
LOW, HIGH = 0.05, 0.95

# The chart's rows from top to bottom, in groups by what the model predicts.
# Each group has a heading, a colour, and its models: the name in the summary
# file and the name for people.
GROUPS = [
    ("Ignores the day's weather", GREY, [("climatology", "Climatology")]),
    ("One value per cell", BLUE, [("deepesd-mse-p15", "DeepESD"), ("unet-mse", "U-Net")]),
    ("A distribution per cell", ORANGE, [("deepesd-bg", "DeepESD"), ("unet-bg", "U-Net")]),
]

# The two areas of the chart: the name in the summary file and the name for people.
AREAS = [("domain", "Whole area"), ("land", "Land only")]

# The diagram's two rows (the architectures) and two columns (what is predicted
# for each cell). Each has the name the package builds it by, a heading and a
# line of words; a column also has its colour.
ARCHITECTURES = [
    (
        "deepesd",
        "DeepESD",
        "three convolution layers,\nthen one layer that gives\nevery cell its own weights",
    ),
    (
        "unet",
        "U-Net",
        "convolutions throughout:\nthe same weights at every\nplace; it is given the terrain",
    ),
]
OUTPUTS: list[tuple[Kind, str, str, str]] = [
    ("mse", "One value per cell", "trained to make the squared error small", BLUE),
    ("bg", "A distribution per cell", "a chance of rain and a spread of amounts", ORANGE),
]

# The name of each of the four networks, by architecture and output.
NETWORK_NAMES: dict[tuple[str, Kind], str] = {
    ("deepesd", "mse"): "DeepESD",
    ("deepesd", "bg"): "Bernoulli-gamma DeepESD",
    ("unet", "mse"): "U-Net",
    ("unet", "bg"): "Bernoulli-gamma U-Net",
}


def apply_style() -> None:
    """Set the text and background settings that every figure shares.

    Each figure is drawn inside ``plt.rc_context()``, which puts the settings
    back as they were once the figure is written.
    """
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": TEXT,
            "text.color": INK,
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
        }
    )


@dataclass
class Month:
    """Three days of one month as they fell, and climatology's map for the month.

    Attributes
    ----------
    name : str
        The month's name, such as ``"January"``.
    year : int
        The year of the three days.
    days : list of tuple
        For each of the three days: its day of the month, words that say which
        day it is (``"the driest day"``), and the rain that fell, in mm, as an
        array of shape (H, W).
    climatology : numpy.ndarray, shape (H, W)
        The mean rain of the month in the fitting years, in mm/day.
    lat : numpy.ndarray, shape (H,)
        Latitudes of the cell centres.
    lon : numpy.ndarray, shape (W,)
        Longitudes of the cell centres.
    land : numpy.ndarray of bool, shape (H, W)
        True for land cells.
    """

    name: str
    year: int
    days: list[tuple[int, str, np.ndarray]]
    climatology: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    land: np.ndarray


@dataclass
class DistributionDay:
    """One day as a network with a Bernoulli-gamma output predicts it.

    Attributes
    ----------
    date_text : str
        The day, such as ``"9 January 1983"``.
    chance : numpy.ndarray, shape (H, W)
        The predicted chance of more than 1 mm at each cell, between 0 and 1.
    low : numpy.ndarray, shape (H, W)
        The 5th percentile of each cell's distribution, in mm.
    middle : numpy.ndarray, shape (H, W)
        The median of each cell's distribution, in mm.
    high : numpy.ndarray, shape (H, W)
        The 95th percentile of each cell's distribution, in mm.
    truth : numpy.ndarray, shape (H, W)
        The rain that fell, in mm.
    lat : numpy.ndarray, shape (H,)
        Latitudes of the cell centres.
    lon : numpy.ndarray, shape (W,)
        Longitudes of the cell centres.
    land : numpy.ndarray of bool, shape (H, W)
        True for land cells.
    """

    date_text: str
    chance: np.ndarray
    low: np.ndarray
    middle: np.ndarray
    high: np.ndarray
    truth: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    land: np.ndarray


def pick_days(
    dates: list, rain: np.ndarray, land: np.ndarray, year: int, month: int
) -> list[tuple[int, str]]:
    """Pick the driest, the median and the wettest day of a month.

    The days are ordered by their mean rain over the land cells. The rule looks
    only at the rain that fell, and not at how well any model predicted a day.

    Parameters
    ----------
    dates : list of tuple of int
        ``(year, month, day)`` of each day of the period.
    rain : numpy.ndarray, shape (T, H, W)
        The rain that fell on each day, in mm.
    land : numpy.ndarray of bool, shape (H, W)
        True for land cells.
    year : int
        The year of the month.
    month : int
        The month, from 1 to 12.

    Returns
    -------
    list of tuple
        For the three days, driest first: the day's position in the period and
        the words that say which day it is.

    Raises
    ------
    SystemExit
        If the period has no day of that month.
    """
    # The positions in the period of the month's days.
    in_month = [k for k, (y, m, _) in enumerate(dates) if (y, m) == (year, month)]
    if not in_month:
        raise SystemExit(f"The period has no days in {year}-{month:02d}.")

    # Each of those days' mean rain over land, and the days from driest to wettest.
    over_land = rain[in_month][:, land].mean(axis=1)
    order = np.argsort(over_land)

    # The first, the middle one and the last. With an even number of days the
    # middle one is the wetter of the two in the middle.
    chosen = [order[0], order[len(order) // 2], order[-1]]
    words = ["the driest day", "the median day", "the wettest day"]
    return [(in_month[int(k)], text) for k, text in zip(chosen, words, strict=True)]


def nearest_row(lat: np.ndarray, wanted: float) -> int:
    """Find the row of cells whose centres are nearest to a latitude.

    Parameters
    ----------
    lat : numpy.ndarray, shape (H,)
        Latitudes of the cell centres.
    wanted : float
        The latitude of the line to draw, in degrees (negative in the south).

    Returns
    -------
    int
        The row's position on the grid.
    """
    return int(np.argmin(np.abs(lat - wanted)))


def chart_groups(summary: dict, area: str) -> list[tuple[str, str, list[tuple[str, float]]]]:
    """Give the chart's rows for one area: each model's mean CRPS, in groups.

    Parameters
    ----------
    summary : dict
        The summary of a period's scores, as ``scripts/summarise.py`` saves it.
    area : {"domain", "land"}
        The area the scores are averaged over.

    Returns
    -------
    list of tuple
        For each group of `GROUPS`, from top to bottom: its heading, its
        colour, and for each of its models the name for people and the mean
        CRPS in mm/day. For a network that is the mean of its runs.

    Raises
    ------
    SystemExit
        If the summary has no scores for one of the chart's models.
    """
    groups = []
    for heading, colour, members in GROUPS:
        rows = []
        for name, label in members:
            if name not in summary["models"]:
                raise SystemExit(f"The summary has no model named {name}.")
            rows.append((label, summary["models"][name]["summary"][area]["crps"]["mean"]))
        groups.append((heading, colour, rows))
    return groups


def count_weights() -> dict[tuple[str, str], int]:
    """Count the weights of the four networks, as the package builds them.

    Returns
    -------
    dict
        The number of weights of each network, by ``(architecture, output)``:
        ``"deepesd"`` or ``"unet"``, and ``"mse"`` or ``"bg"``.
    """
    counts = {}
    for model, kind in NETWORK_NAMES:
        # Every tensor of weights of the network, and the numbers in each.
        counts[(model, kind)] = sum(p.numel() for p in build_model(model, kind).parameters())
    return counts


def weights_text(count: int) -> str:
    """Write a count of weights in millions.

    Parameters
    ----------
    count : int
        The number of weights.

    Returns
    -------
    str
        The count with one decimal place from a million up, and with two below.

    Examples
    --------
    >>> weights_text(4_228_989)
    '4.2 million weights'
    >>> weights_text(565_539)
    '0.57 million weights'
    """
    millions = count / 1e6
    return f"{millions:.1f} million weights" if millions >= 1 else f"{millions:.2f} million weights"


def check_run(run_dir: Path) -> None:
    """Stop unless a run predicts a distribution and was scored on the test years.

    The figure of a distribution runs the network on one day of the test years.
    That is a look at those years, so it is allowed only for a run that has
    already been scored on them, which takes the deliberate ``--final`` of
    ``scripts/evaluate.py``.

    Parameters
    ----------
    run_dir : pathlib.Path
        The run's folder.

    Raises
    ------
    SystemExit
        If the run is not of kind ``bg``, or if its scores file has no entry
        for the test years.
    """
    # The run's settings: it must be a network that predicts a distribution.
    config = json.loads((run_dir / "config.json").read_text())
    if config["kind"] != "bg":
        raise SystemExit(f"{run_dir.name} does not predict a distribution.")

    # The periods the run has been scored on: the keys of its scores file.
    path = run_dir / "scores.json"
    scored = json.loads(path.read_text()) if path.exists() else {}
    if PERIOD not in scored:
        raise SystemExit(
            f"{run_dir.name} has not been scored on the test years. Its distribution is drawn "
            "only for a final model: score it first with scripts/evaluate.py --final."
        )


def grid_extent(lat: np.ndarray, lon: np.ndarray) -> list[float]:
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
    half_lat, half_lon = (lat[1] - lat[0]) / 2, (lon[1] - lon[0]) / 2
    return [lon[0] - half_lon, lon[-1] + half_lon, lat[0] - half_lat, lat[-1] + half_lat]


def draw_map(
    ax,
    field: np.ndarray,
    colours: list,
    bounds: list,
    lat: np.ndarray,
    lon: np.ndarray,
    land: np.ndarray,
) -> None:
    """Draw one field on a panel as coloured cells, with the coast over it.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The panel.
    field : numpy.ndarray, shape (H, W)
        The values to draw.
    colours : list
        One colour for each class of values.
    bounds : list of float
        The edges of the classes: one more than there are colours.
    lat : numpy.ndarray, shape (H,)
        Latitudes of the cell centres.
    lon : numpy.ndarray, shape (W,)
        Longitudes of the cell centres.
    land : numpy.ndarray of bool, shape (H, W)
        True for land cells.
    """
    # Each cell as one block of its class's colour, with no blending between cells.
    ax.imshow(
        field,
        origin="lower",
        extent=grid_extent(lat, lon),
        cmap=ListedColormap(colours),
        norm=BoundaryNorm(bounds, len(colours)),
        interpolation="nearest",
    )

    # The coast: a contour at 0.5 of a field that is 1 on land and 0 at sea.
    ax.contour(lon, lat, land.astype(float), levels=[0.5], colors=INK_2, linewidths=0.6)

    # No ticks, and a thin grey frame.
    ax.set_aspect(ASPECT)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(RULE)
        spine.set_linewidth(0.8)


def draw_scale(ax, x0: float, y0: float, step: float, colours: list, labels: list[str]) -> None:
    """Draw a colour scale: a row of boxes with a number under each join.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        A panel whose coordinates are inches.
    x0 : float
        The left end of the row.
    y0 : float
        The bottom of the boxes.
    step : float
        The width of one box.
    colours : list
        The colour of each box, from the lowest class to the highest.
    labels : list of str
        The value at each join between two boxes: one fewer than the boxes.
    """
    for i, colour in enumerate(colours):
        box = Rectangle(
            (x0 + i * step, y0), step, 0.13, facecolor=colour, edgecolor="white", lw=0.8
        )
        ax.add_patch(box)
    for i, label in enumerate(labels):
        x = x0 + (i + 1) * step
        ax.text(x, y0 - 0.05, label, ha="center", va="top", fontsize=SMALL, color=INK_2)


def inches_panel(fig, height: float):
    """Add a panel over the whole figure whose coordinates are inches.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure.
    height : float
        The figure's height in inches.

    Returns
    -------
    matplotlib.axes.Axes
        A panel without a frame, from 0 to `WIDTH` across and 0 to ``height`` up.
    """
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, height)
    ax.axis("off")

    # A see-through background, so that panels added before it stay visible.
    ax.patch.set_alpha(0)
    return ax


def draw_baseline(out_path: Path, month: Month) -> None:
    """Draw three days of a month as they fell, and climatology's one map for them.

    Parameters
    ----------
    out_path : pathlib.Path
        Where to write the PNG file.
    month : Month
        The three days, climatology's map and the grid.
    """
    # Four maps in a row, with a wider gap before the last. All lengths in inches.
    side, gap, wide_gap = 0.10, 0.16, 0.50
    map_w = (WIDTH - 2 * side - 2 * gap - wide_gap) / 4
    map_h = map_w * ASPECT

    # Room under the maps (a line of numbers and the colour scale) and above
    # them (a line of words and the two headings).
    foot, head = 1.02, 1.08
    height = foot + map_h + head
    lefts = [side + i * (map_w + gap) for i in range(3)] + [side + 3 * map_w + 2 * gap + wide_gap]

    # What each map shows, the words over it, and its mean over land.
    fields = [rain for _, _, rain in month.days] + [month.climatology]
    notes = [f"{day} {month.name}, {words}" for day, words, _ in month.days]
    notes.append(f"average {month.name} day, 1961–78")

    # The figure's settings, put back as they were once it is drawn.
    with plt.rc_context():
        apply_style()
        fig = plt.figure(figsize=(WIDTH, height))
        for left, field, note in zip(lefts, fields, notes, strict=True):
            ax = fig.add_axes((left / WIDTH, foot / height, map_w / WIDTH, map_h / height))
            draw_map(ax, field, RAIN_COLOURS, RAIN_BOUNDS, month.lat, month.lon, month.land)
            ax.text(0, 1.03, note, transform=ax.transAxes, color=INK_2, va="bottom")
            ax.text(
                0,
                -0.035,
                f"{field[month.land].mean():.1f} mm on average over land",
                transform=ax.transAxes,
                fontsize=SMALL,
                va="top",
            )

        # A heading over the three days and one over climatology's map, each
        # with a thin rule under it.
        page = inches_panel(fig, height)
        y_rule = foot + map_h + 0.46
        headings = [
            (
                lefts[0],
                lefts[2] + map_w,
                f"The rain that fell on three days of {month.name} {month.year}",
            ),
            (lefts[3], lefts[3] + map_w, "Climatology's forecast\nfor each of them"),
        ]
        for x0, x1, words in headings:
            page.plot([x0, x1], [y_rule, y_rule], color=RULE, lw=0.8)
            page.text(
                x0,
                y_rule + 0.07,
                words,
                fontsize=HEADING,
                fontweight="bold",
                va="bottom",
                linespacing=1.2,
            )

        # The rain scale, centred under the maps.
        step = 0.52
        x0 = (WIDTH - step * len(RAIN_COLOURS)) / 2
        draw_scale(page, x0, 0.36, step, RAIN_COLOURS, [f"{b}" for b in RAIN_BOUNDS[1:-1]])
        page.text(x0 - 0.12, 0.425, "Rain in the day, mm", ha="right", va="center", fontsize=SMALL)

        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)


def sketch_one_value(ax, x: float, y: float, w: float, h: float) -> None:
    """Sketch one cell's forecast as a single amount on an axis of rain.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        A panel whose coordinates are inches.
    x : float
        The left end of the axis of rain.
    y : float
        The height of the axis of rain.
    w : float
        The length of the axis.
    h : float
        The height of the sketch above the axis.
    """
    # The axis of rain, with its zero marked.
    ax.plot([x, x + w], [y, y], color=INK_2, lw=1)
    ax.plot([x, x], [y, y - 0.04], color=INK_2, lw=1)
    ax.text(x, y - 0.14, "0", fontsize=SMALL - 1, color=INK_2, va="center", ha="center")

    # The one amount: a stem with a dot on top.
    at = x + 0.42 * w
    ax.plot([at, at], [y, y + 0.72 * h], color=BLUE, lw=2.2, solid_capstyle="butt")
    ax.plot([at], [y + 0.72 * h], "o", color=BLUE, ms=6, mew=0)
    ax.text(at + 0.09, y + 0.72 * h, "one amount", fontsize=SMALL, va="center")


def sketch_distribution(ax, x: float, y: float, w: float, h: float) -> None:
    """Sketch one cell's forecast as a chance of no rain and a spread of amounts.

    The curve starts at 1 mm and not at zero: the distribution counts a day
    with 1 mm or less as a day without rain, and describes the amount above
    1 mm. The sketch marks both places on its axis.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        A panel whose coordinates are inches.
    x : float
        The left end of the axis of rain.
    y : float
        The height of the axis of rain.
    w : float
        The length of the axis.
    h : float
        The height of the sketch above the axis.
    """
    # Where no rain and 1 mm sit on the axis of rain.
    at_zero, at_one = x + 0.03, x + 0.22 * w
    ax.plot([x, x + w], [y, y], color=INK_2, lw=1)
    for at, label in [(at_zero, "0"), (at_one, "1 mm")]:
        ax.plot([at, at], [y, y - 0.04], color=INK_2, lw=1)
        ax.text(at, y - 0.14, label, fontsize=SMALL - 1, color=INK_2, va="center", ha="center")

    # The chance of no rain: a bar at zero.
    ax.plot([at_zero, at_zero], [y, y + 0.62 * h], color=ORANGE, lw=5, solid_capstyle="butt")
    ax.text(
        x + 0.11,
        y + 0.86 * h,
        "chance of\nno rain",
        fontsize=SMALL - 1,
        va="center",
        linespacing=1.1,
    )

    # The amounts if it rains: a gamma curve from 1 mm, scaled to the sketch's height.
    t = np.linspace(0, 1, 120)
    curve = gamma.pdf(t * 9, 2.2)
    curve = curve / curve.max() * 0.80 * h
    xs = at_one + t * (x + w - at_one)
    ax.fill_between(xs, y, y + curve, color=ORANGE_LIGHT, lw=0)
    ax.plot(xs, y + curve, color=ORANGE, lw=1.8)
    ax.text(
        x + 0.66 * w,
        y + 0.62 * h,
        "amounts,\nif it rains",
        fontsize=SMALL - 1,
        va="center",
        linespacing=1.1,
    )


def draw_networks(out_path: Path, weights: dict[tuple[str, str], int]) -> None:
    """Draw the four networks as a two-by-two: architecture by what is predicted.

    The sketch in each box is drawn to show the idea, and is not data.

    Parameters
    ----------
    out_path : pathlib.Path
        Where to write the PNG file.
    weights : dict
        The number of weights of each network, by ``(architecture, output)``,
        as `count_weights` gives it.
    """
    # All lengths in inches: the room for the rows' headings on the left, a
    # box's width and height, the gaps between boxes, and the room under the
    # boxes for the note and over them for the columns' headings.
    left, box_w, box_h, gap = 3.05, 3.85, 1.6, 0.15
    foot, head = 0.66, 0.72
    height = foot + 2 * box_h + gap + head
    lefts = [left, left + box_w + gap]
    tops = [foot + 2 * box_h + gap, foot + box_h]

    # The figure's settings, put back as they were once it is drawn.
    with plt.rc_context():
        apply_style()
        fig = plt.figure(figsize=(WIDTH, height))
        ax = inches_panel(fig, height)

        # The columns' headings, each over a rule in the column's colour.
        for x, (_, heading, words, colour) in zip(lefts, OUTPUTS, strict=True):
            y = tops[0] + 0.14
            ax.plot([x, x + box_w], [y, y], color=colour, lw=2.5, solid_capstyle="butt")
            ax.text(x, y + 0.34, heading, fontsize=HEADING, fontweight="bold", va="bottom")
            ax.text(x, y + 0.08, words, fontsize=SMALL, color=INK_2, va="bottom")

        for top, (model, heading, words) in zip(tops, ARCHITECTURES, strict=True):
            # The row's heading, to the left of its two boxes.
            ax.text(0.13, top - 0.30, heading, fontsize=HEADING, fontweight="bold", va="center")
            ax.text(0.13, top - 0.52, words, fontsize=SMALL, color=INK_2, va="top", linespacing=1.3)

            for x, (kind, _, _, _) in zip(lefts, OUTPUTS, strict=True):
                # The box, with the network's name and its number of weights.
                box = FancyBboxPatch(
                    (x, top - box_h),
                    box_w,
                    box_h,
                    boxstyle="round,pad=0,rounding_size=0.08",
                    facecolor=PANEL,
                    edgecolor=GRID,
                    lw=0.8,
                )
                ax.add_patch(box)
                name = NETWORK_NAMES[(model, kind)]
                ax.text(x + 0.16, top - 0.24, name, fontweight="bold", va="center")
                count = weights_text(weights[(model, kind)])
                ax.text(x + 0.16, top - 0.47, count, fontsize=SMALL, color=INK_2, va="center")

                # The sketch of what the network gives for one cell.
                sketch = sketch_one_value if kind == "mse" else sketch_distribution
                sketch(ax, x + 0.28, top - box_h + 0.28, box_w - 0.56, 0.68)
                ax.text(
                    x + box_w - 0.28,
                    top - box_h + 0.14,
                    "more rain →",
                    fontsize=SMALL - 1,
                    color=INK_2,
                    va="center",
                    ha="right",
                )

        # Why the curve does not start at the bar, under the column it belongs to.
        ax.text(
            lefts[1],
            foot - 0.14,
            "A day with 1 mm or less counts as no rain,\nso the amounts start at 1 mm.",
            linespacing=1.3,
            fontsize=SMALL,
            color=INK_2,
            va="top",
        )

        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)


def draw_distribution(out_path: Path, day: DistributionDay, line_lat: float) -> None:
    """Draw one day's chance of rain as a map, and its range along a line of cells.

    Parameters
    ----------
    out_path : pathlib.Path
        Where to write the PNG file.
    day : DistributionDay
        The day's maps and the grid.
    line_lat : float
        The latitude of the line of cells, in degrees (negative in the south).
    """
    lat, lon, land = day.lat, day.lon, day.land
    row = nearest_row(lat, line_lat)

    # All lengths in inches. The map's width follows from its height and the
    # shape of the grid.
    height, foot, map_h, side = 4.55, 0.62, 3.3, 0.13
    west, east, south, north = grid_extent(lat, lon)
    map_w = map_h / ASPECT * (east - west) / (north - south)

    # The figure's settings, put back as they were once it is drawn.
    with plt.rc_context():
        apply_style()
        fig = plt.figure(figsize=(WIDTH, height))
        page = inches_panel(fig, height)
        page.text(
            side,
            height - 0.1,
            f"One run of the Bernoulli-gamma U-Net, {day.date_text}",
            color=INK_2,
            va="top",
        )

        # ---- left: the chance of rain at every cell, with the line of cells marked
        ax = fig.add_axes((side / WIDTH, foot / height, map_w / WIDTH, map_h / height))
        draw_map(ax, day.chance, PROBABILITY_COLOURS, PROBABILITY_BOUNDS, lat, lon, land)
        ax.plot([west, east], [lat[row], lat[row]], color=INK, lw=1.6)
        ax.text(
            0,
            1.03,
            "Chance of more than 1 mm",
            transform=ax.transAxes,
            fontsize=HEADING,
            fontweight="bold",
            va="bottom",
        )

        # The scale of the chance, under the map and as wide as it.
        labels = [f"{bound:.0%}" for bound in PROBABILITY_BOUNDS[1:-1]]
        draw_scale(page, side, 0.36, map_w / len(PROBABILITY_COLOURS), PROBABILITY_COLOURS, labels)

        # ---- right: along the line, the range, its middle and the rain that fell
        left = side + map_w + 0.83
        ax2 = fig.add_axes(
            (left / WIDTH, foot / height, (WIDTH - 0.17 - left) / WIDTH, map_h / height)
        )
        ax2.fill_between(lon, day.low[row], day.high[row], color=BAND, lw=0, zorder=1)
        ax2.plot(lon, day.middle[row], color=LINE, lw=2, zorder=2)
        ax2.plot(lon, day.truth[row], "o", color=INK, ms=3.2, mew=0, zorder=3)

        # Where the line crosses land: a grey bar along the bottom, one piece per cell.
        top = float(max(day.high[row].max(), day.truth[row].max())) * 1.06
        half = (lon[1] - lon[0]) / 2
        for x in lon[land[row]]:
            ax2.plot(
                [x - half, x + half], [-top * 0.035] * 2, color=GREY, lw=4, solid_capstyle="butt"
            )

        ax2.set_xlim(lon[0] - half, lon[-1] + half)
        ax2.set_ylim(-top * 0.06, top)
        ax2.set_ylabel("Rain in the day, mm", color=INK_2)
        ax2.set_xticks([])
        ax2.set_xlabel(
            f"West to east along the line on the map: {len(lon)} cells of about 10 km (grey: land)",
            color=INK_2,
            labelpad=8,
        )
        ax2.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax2.set_axisbelow(True)
        ax2.tick_params(length=0, colors=INK_2)
        for spine in ax2.spines.values():
            spine.set_visible(False)
        ax2.text(
            0,
            1.03,
            "Along the line: the range the network gives, and what fell",
            transform=ax2.transAxes,
            fontsize=HEADING,
            fontweight="bold",
            va="bottom",
        )

        # A small key in the top right corner: the band, the line and the dots.
        key = [
            (
                "band",
                "the range: the network gives the rain\na 9 in 10 chance of falling inside it",
            ),
            ("line", "the middle of the range"),
            ("dots", "the rain that fell"),
        ]
        y = 0.965
        for kind, words in key:
            lines = words.count("\n") + 1
            y_mid = y - 0.035 * lines
            if kind == "band":
                swatch = Rectangle(
                    (0.565, y_mid - 0.03),
                    0.035,
                    0.06,
                    transform=ax2.transAxes,
                    color=BAND,
                    zorder=4,
                )
                ax2.add_patch(swatch)
            elif kind == "line":
                ax2.plot(
                    [0.565, 0.600],
                    [y_mid, y_mid],
                    transform=ax2.transAxes,
                    color=LINE,
                    lw=2,
                    zorder=4,
                )
            else:
                ax2.plot(
                    [0.5825],
                    [y_mid],
                    "o",
                    transform=ax2.transAxes,
                    color=INK,
                    ms=3.6,
                    mew=0,
                    zorder=4,
                )
            ax2.text(
                0.612,
                y_mid,
                words,
                transform=ax2.transAxes,
                ha="left",
                va="center",
                fontsize=SMALL,
                linespacing=1.25,
            )
            y -= 0.07 * lines + 0.025

        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)


def draw_crps(out_path: Path, summary: dict) -> None:
    """Draw the mean CRPS of the five models as bars, for the whole area and for land.

    Parameters
    ----------
    out_path : pathlib.Path
        Where to write the PNG file.
    summary : dict
        The summary of the test years' scores, as ``scripts/summarise.py`` saves it.
    """
    # The rows of each area, and the longest bar of all: both panels share one scale.
    groups = {area: chart_groups(summary, area) for area, _ in AREAS}
    longest = max(value for area in groups.values() for _, _, rows in area for _, value in rows)

    # Where each row and each group's heading sits, counted in rows from the
    # top: a heading takes 0.72 of a row, and a group is followed by a gap of 0.3.
    places, headings, y = [], [], 0.0
    for heading, _, rows in groups["domain"]:
        headings.append((y, heading))
        y += 0.72
        for label, _ in rows:
            places.append((y, label))
            y += 1.0
        y += 0.3
    bottom = y - 0.3 - 0.45

    # All lengths in inches: the room on the left for the models' names, the
    # gap between the two panels, and the room under them (the axis and its
    # label) and over them (the area's name).
    height, left, gap, right, foot, head = 4.2, 2.06, 0.36, 0.1, 0.64, 0.34
    panel_w, panel_h = (WIDTH - left - gap - right) / 2, height - foot - head

    # The figure's settings, put back as they were once it is drawn.
    with plt.rc_context():
        apply_style()
        fig = plt.figure(figsize=(WIDTH, height))
        axes = [
            fig.add_axes((x / WIDTH, foot / height, panel_w / WIDTH, panel_h / height))
            for x in (left, left + panel_w + gap)
        ]

        for ax, (area, area_name) in zip(axes, AREAS, strict=True):
            # The bars of this area, in the order of `places`.
            bars = [(colour, value) for _, colour, rows in groups[area] for _, value in rows]
            for (y, _), (colour, value) in zip(places, bars, strict=True):
                # A thin bar from zero to the value, and the value just beyond its end.
                ax.barh(y, value, height=0.46, color=colour, zorder=2)
                ax.text(value + longest * 0.02, y, f"{value:.2f}", va="center")

            ax.set_xlim(0, longest * 1.16)
            ax.set_ylim(bottom, -0.75)
            ax.set_title(area_name, loc="left", fontsize=HEADING, fontweight="bold", pad=8)
            ax.set_xlabel("CRPS, mm/day (lower is better)", color=INK_2)
            ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, colors=INK_2)
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

        # The models' names beside the left panel's bars.
        axes[0].set_yticks([y for y, _ in places], [label for _, label in places], color=INK)

        # Each group's heading, above its rows and in line with the models' names.
        for y, heading in headings:
            axes[0].annotate(
                heading,
                xy=(0, y - 0.1),
                xycoords=("axes fraction", "data"),
                xytext=(-6, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                color=INK_2,
                fontsize=SMALL + 0.5,
                annotation_clip=False,
            )

        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)


def predict_distribution_day(
    run_dir: Path,
    x: torch.Tensor,
    terrain: torch.Tensor,
    terrain64: torch.Tensor,
) -> torch.Tensor:
    """Run a saved network on one day and give the day's three parameter maps.

    Parameters
    ----------
    run_dir : pathlib.Path
        The run's folder, with its settings and the weights of its best epoch.
    x : torch.Tensor, shape (1, 15, 16, 16)
        The day's inputs, scaled as the network receives them.
    terrain : torch.Tensor
        The terrain height on the fine grid, as ``load_static`` gives it.
    terrain64 : torch.Tensor
        The terrain height on the grid of half the resolution.

    Returns
    -------
    torch.Tensor, shape (1, 3, H, W)
        The chance of more than 1 mm, and the gamma's shape and scale.
    """
    # Build the network and fill it with the saved weights of its best epoch.
    # One day is quick to predict on the processor.
    config = json.loads((run_dir / "config.json").read_text())
    model = build_model(config["model"], config["kind"])
    model.load_state_dict(torch.load(run_dir / "checkpoints" / "best.pt", map_location="cpu"))
    model.eval()

    # No gradients are needed for a prediction.
    with torch.no_grad():
        return model(x, terrain, terrain64)


def main() -> None:
    """Draw the four figures, as asked on the command line."""
    parser = argparse.ArgumentParser(description="Draw the figures of the README's sections.")
    parser.add_argument(
        "--run",
        type=Path,
        default=Path("runs/unet-bg-seed0"),
        help="the run whose distribution is drawn for one day",
    )
    parser.add_argument(
        "--month", default="1983-01", help="the month of the three days, as YYYY-MM"
    )
    parser.add_argument(
        "--date",
        default=None,
        help="the day of the distribution as YYYY-MM-DD (default: the month's median day)",
    )
    parser.add_argument(
        "--line-lat",
        type=float,
        default=-43.5,
        help="latitude of the line of cells (default: across the South Island)",
    )
    parser.add_argument("--summary", type=Path, default=Path("runs/summary_test_hist.json"))
    parser.add_argument(
        "--data-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/NZ_domain"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()

    # The run must be one that may be run on a day of the test years. Checked
    # before anything is loaded.
    check_run(args.run)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- load

    # The test years (their rainfall is the truth) and climatology, on the processor.
    period, clim = load_evaluation_period(args.data_dir, PERIOD)
    truth = period.y.numpy()
    dates = [(t.year, t.month, t.day) for t in period.time]

    # The terrain (for the network), the land mask and the fine grid's coordinates.
    terrain, terrain64, land_t = load_static(args.data_dir)
    land = land_t.numpy().astype(bool)
    target = xr.open_dataset(args.data_dir / FILES[PERIOD][1], decode_times=TIME_CODER)
    lat, lon = target["lat"].values, target["lon"].values

    # ------------------------------------------------------- the baseline

    # The month's driest, median and wettest day, and climatology's map for
    # that month: one map, whatever the day.
    year, month_number = (int(part) for part in args.month.split("-"))
    picks = pick_days(dates, truth, land, year, month_number)
    month = Month(
        name=calendar.month_name[month_number],
        year=year,
        days=[(dates[k][2], words, truth[k]) for k, words in picks],
        climatology=clim.mean(np.array([month_number]))[0].numpy(),
        lat=lat,
        lon=lon,
        land=land,
    )
    draw_baseline(args.out_dir / "baseline.png", month)
    days_text = ", ".join(f"{day} {month.name} ({words})" for day, words, _ in month.days)
    print(f"wrote {args.out_dir / 'baseline.png'}: {days_text}")

    # ------------------------------------------------------- the networks

    draw_networks(args.out_dir / "networks.png", count_weights())
    print(f"wrote {args.out_dir / 'networks.png'}")

    # --------------------------------------------- one day's distribution

    # The day: the month's median day, or the one that is named.
    if args.date is None:
        k = picks[1][0]
    else:
        year_wanted, month_wanted, day_wanted = (int(part) for part in args.date.split("-"))
        wanted = (year_wanted, month_wanted, day_wanted)
        if wanted not in dates:
            raise SystemExit(f"{args.date} is not a day of the test years.")
        k = dates.index(wanted)

    # The day's three parameter maps, and from them the range and its middle.
    params = predict_distribution_day(args.run, period.x[k : k + 1], terrain, terrain64)
    y, m, d = dates[k]
    day = DistributionDay(
        date_text=f"{d} {calendar.month_name[m]} {y}",
        chance=params[0, 0].numpy(),
        low=bg_quantile(params, LOW)[0].numpy(),
        middle=bg_quantile(params, 0.5)[0].numpy(),
        high=bg_quantile(params, HIGH)[0].numpy(),
        truth=truth[k],
        lat=lat,
        lon=lon,
        land=land,
    )
    draw_distribution(args.out_dir / "distribution.png", day, args.line_lat)
    print(f"wrote {args.out_dir / 'distribution.png'}: {day.date_text}, {args.run.name}")

    # ------------------------------------------------------------ the chart

    draw_crps(args.out_dir / "crps.png", json.loads(args.summary.read_text()))
    print(f"wrote {args.out_dir / 'crps.png'}")


# Run `main` only when this file is run as a program, not when it is imported.
if __name__ == "__main__":
    main()
