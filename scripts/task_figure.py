"""Draw the README's opening figure: coarse weather maps in, a fine map of rain out.

The figure is a diagram of the task, drawn from one real day:

- left, the day's inputs as a pile of tilted sheets. The sheet on top is seen
  whole; the others show a strip at the front. Humidity, temperature and
  geopotential height are coloured by the value the network receives: how far
  the day is from the usual value at that cell. The two wind maps of each level
  are drawn as one sheet of arrows;
- right, the rain one run predicts for the area in the box, at the same size
  and tilt, with the input's grid drawn over it;
- under it, one cell of the input enlarged, to show the prediction's own cells.

The prediction is read from the file that ``scripts/evaluate.py`` saved when the
run was scored. No network is run here and nothing is scored.

Usage:
    uv run python scripts/task_figure.py --run runs/unet-bg-seed0 --period test_hist
"""

import argparse
import calendar
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib

# Draw straight to a file, without opening a window. This must be set before
# `pyplot` is imported.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle

from nzrain.data import FILES, TIME_CODER, VARIABLES, load_static
from nzrain.evaluate import PERIODS, load_evaluation_period, years_label

# Colours for text and lines, and the rainfall classes in mm/day with one blue
# for each. They are the ones of `scripts/figures.py` (a test checks this), so
# that a colour means the same in every figure.
INK, INK_2 = "#191919", "#666666"
RAIN_BOUNDS = [0, 1, 2, 5, 10, 20, 50, 1000]
RAIN_COLOURS = ["#f1f3f5", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e"]

# Classes for an input as the network receives it, in standard deviations from
# the usual value at the cell, and their colours: purple below the usual value,
# a neutral grey near it, orange above. Blue is kept for rain.
SCALED_BOUNDS = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
SCALED_COLOURS = ["#4a2c85", "#8a70c2", "#cdc2e6", "#e6e8eb", "#fbcfb6", "#f4925c", "#c4501a"]

# Lines: the outline of a sheet, and the cells of a sheet of arrows.
SHEET_EDGE, ARROW_SHEET_LINES = "#8f9296", "#d3d6da"

# The pressure levels of the inputs, in hPa, in the order of the files.
LEVELS = (850, 700, 500)

# The pile, from the top: each group's name, a line of small text under it, and
# its sheets. A sheet is the input variables it shows: one variable is drawn in
# colour, and two (the wind to the east and to the north) as arrows.
PILE = [
    ("Humidity", "", [(f"q_{level}",) for level in LEVELS]),
    ("Temperature", "", [(f"t_{level}",) for level in LEVELS]),
    ("Geopotential\nheight", "", [(f"z_{level}",) for level in LEVELS]),
    (
        "Wind",
        "two maps: eastward\nand northward",
        [(f"u_{level}", f"v_{level}") for level in LEVELS],
    ),
]

# The figure is 11 inches wide at 160 dots per inch. On a page that shows it
# about 880 pixels wide, a point of text is about 1.1 pixels.
FIG_WIDTH, DPI = 11.0, 160
TITLE_SIZE, TEXT_SIZE, SMALL_SIZE = 14, 11.5, 10

# Everything is placed in "units": a sheet is 1 unit wide before it is tilted.
# The tilt puts the point (a, b) of a sheet, with a to the east and b to the
# north, both from 0 to 1, at (a + SHEAR * b, SQUASH * b) from the sheet's
# front left corner.
SHEAR, SQUASH = 0.38, 0.46

# How far each sheet of the pile sits above the one below, and the extra space
# between two groups.
STEP, GROUP_GAP = 0.095, 0.04

# The front left corners of the pile (x and y) and of the rain sheet (x), the
# side of the enlarged cell, and the longest arrow as a share of a cell's width.
X_PILE, Y_PILE, X_RAIN = 0.66, 0.42, 2.36
ENLARGED = 0.54
LONGEST_ARROW = 1.5

# The width of the drawing, and the room above the pile for the headings and
# for the title.
WIDTH = X_RAIN + 1 + SHEAR + 0.05
HEADINGS, TITLE_ROOM = 0.30, 0.44


@dataclass
class Day:
    """Hold what the figure shows of one day.

    Attributes
    ----------
    date_text : str
        The date for people, such as ``"23 January 1983"``.
    scaled : numpy.ndarray, shape (15, n, n)
        The inputs as the network receives them: standard deviations from the
        usual value at each cell, in the order of ``nzrain.data.VARIABLES``.
    u, v : numpy.ndarray, shape (3, n, n)
        The wind to the east and to the north in m/s, at the levels of
        ``LEVELS``.
    coarse_lat, coarse_lon : numpy.ndarray, shape (n,)
        Centres of the input grid's cells, in degrees, in increasing order.
    rain : numpy.ndarray, shape (H, W)
        The predicted rain in mm, on the fine grid.
    lat, lon : numpy.ndarray, shapes (H,) and (W,)
        Centres of the fine grid's cells, in degrees, in increasing order.
    land : numpy.ndarray of bool, shape (H, W)
        True for land cells of the fine grid.
    """

    date_text: str
    scaled: np.ndarray
    u: np.ndarray
    v: np.ndarray
    coarse_lat: np.ndarray
    coarse_lon: np.ndarray
    rain: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    land: np.ndarray


def tilt(a, b, corner: tuple[float, float], size: float = 1.0) -> tuple:
    """Give the place in the drawing of a point of a tilted sheet.

    Parameters
    ----------
    a, b : float or numpy.ndarray
        The point on the sheet: ``a`` to the east and ``b`` to the north, both
        from 0 to 1 across the sheet.
    corner : tuple of float
        The place of the sheet's front left corner, ``(x, y)`` in units.
    size : float
        The sheet's width in units.

    Returns
    -------
    tuple
        ``(x, y)`` in units, each with the shape of ``a`` and ``b``.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)

    # East runs along x. North leans to the right and is squashed, which is
    # what makes the sheet look as if it lay flat and were seen from the front.
    return corner[0] + size * (a + SHEAR * b), corner[1] + size * SQUASH * b


def grid_extent(lat: np.ndarray, lon: np.ndarray) -> tuple[float, float, float, float]:
    """Give the outer edges of a grid whose cell centres are given.

    Parameters
    ----------
    lat, lon : numpy.ndarray
        Centres of the cells in degrees, in increasing order, evenly spaced.

    Returns
    -------
    tuple of float
        ``(west, east, south, north)`` in degrees: half a cell beyond the first
        and last centres.
    """
    half_lat, half_lon = (lat[1] - lat[0]) / 2, (lon[1] - lon[0]) / 2
    return lon[0] - half_lon, lon[-1] + half_lon, lat[0] - half_lat, lat[-1] + half_lat


def fine_cells_inside(day: Day, cell: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Find the fine grid's cells that lie in one cell of the input.

    Parameters
    ----------
    day : Day
        The day, for its two grids.
    cell : tuple of float
        The centre of a cell of the input, ``(latitude, longitude)`` in degrees.

    Returns
    -------
    rows, cols : numpy.ndarray of bool, shapes (H,) and (W,)
        True for the fine grid's rows and columns whose centres lie in the cell.

    Raises
    ------
    SystemExit
        If ``cell`` is not the centre of a cell of the input, or if that cell
        is not wholly inside the area of the fine grid.
    """
    lat0, lon0 = cell
    if not (np.isclose(day.coarse_lat, lat0).any() and np.isclose(day.coarse_lon, lon0).any()):
        raise SystemExit(f"{cell} is not the centre of a cell of the input.")

    # The cell's edges: half the input grid's spacing each way from its centre.
    half = (day.coarse_lon[1] - day.coarse_lon[0]) / 2
    west, east, south, north = lon0 - half, lon0 + half, lat0 - half, lat0 + half

    # The cell must not reach beyond the fine grid, or part of it would be
    # empty when enlarged. A small allowance covers rounding in the coordinates.
    fine_west, fine_east, fine_south, fine_north = grid_extent(day.lat, day.lon)
    slack = 1e-6
    if (
        west < fine_west - slack
        or east > fine_east + slack
        or south < fine_south - slack
        or north > fine_north + slack
    ):
        raise SystemExit(f"The input cell at {cell} is not wholly inside the predicted area.")

    return (day.lat > south) & (day.lat < north), (day.lon > west) & (day.lon < east)


def coast_segments(lat: np.ndarray, lon: np.ndarray, land: np.ndarray) -> np.ndarray:
    """Give the coastline as the cell edges between land cells and sea cells.

    Parameters
    ----------
    lat, lon : numpy.ndarray, shapes (H,) and (W,)
        Centres of the grid's cells in degrees, in increasing order.
    land : numpy.ndarray of bool, shape (H, W)
        True for land cells.

    Returns
    -------
    numpy.ndarray, shape (N, 2, 2)
        N straight pieces of coast, each as its two ends, each end as
        ``(longitude, latitude)``.
    """
    # The edges of the cells: one more than there are cells, each way.
    west, east, south, north = grid_extent(lat, lon)
    lon_edges = np.linspace(west, east, len(lon) + 1)
    lat_edges = np.linspace(south, north, len(lat) + 1)

    # Where a cell and its neighbour to the east differ, the edge between them
    # is coast: a piece that runs north along one line of longitude.
    i, j = np.nonzero(land[:, :-1] != land[:, 1:])
    upright = np.stack(
        [
            np.stack([lon_edges[j + 1], lat_edges[i]], axis=1),
            np.stack([lon_edges[j + 1], lat_edges[i + 1]], axis=1),
        ],
        axis=1,
    )

    # Likewise for a cell and its neighbour to the north: a piece that runs
    # east along one line of latitude.
    i, j = np.nonzero(land[:-1, :] != land[1:, :])
    level = np.stack(
        [
            np.stack([lon_edges[j], lat_edges[i + 1]], axis=1),
            np.stack([lon_edges[j + 1], lat_edges[i + 1]], axis=1),
        ],
        axis=1,
    )

    return np.concatenate([upright, level])


def find_day(dates: list, rain: np.ndarray, land: np.ndarray, date: str | None) -> int:
    """Find the day to draw: the wettest over land, or the one that is named.

    Parameters
    ----------
    dates : list of tuple of int
        ``(year, month, day)`` of each day of the period.
    rain : numpy.ndarray, shape (T, H, W)
        The rain that fell on each day, in mm.
    land : numpy.ndarray of bool, shape (H, W)
        True for land cells.
    date : str or None
        A day as ``YYYY-MM-DD``, or None for the wettest day over land.

    Returns
    -------
    int
        The day's position in the period.

    Raises
    ------
    SystemExit
        If ``date`` is not a day of the period.
    """
    if date is None:
        # The day whose mean rain over the land cells is largest: a rule that
        # does not look at how well any model predicted the day.
        return int(rain[:, land].mean(axis=1).argmax())

    wanted = tuple(int(part) for part in date.split("-"))
    if wanted not in dates:
        raise SystemExit(f"{date} is not a day of the period.")
    return dates.index(wanted)


def load_day(
    data_dir: Path,
    outputs_dir: Path,
    run_dir: Path,
    period_name: Literal["val", "test_hist", "test_future"],
    date: str | None,
) -> Day:
    """Read one day's inputs and one run's saved prediction for it.

    Parameters
    ----------
    data_dir : pathlib.Path
        The unpacked ``NZ_domain`` folder.
    outputs_dir : pathlib.Path
        The folder in which ``scripts/evaluate.py`` saved the predictions.
    run_dir : pathlib.Path
        The run whose prediction is drawn.
    period_name : {"val", "test_hist", "test_future"}
        The period the day is taken from, one of ``nzrain.evaluate.PERIODS``.
    date : str or None
        A day as ``YYYY-MM-DD``, or None for the period's wettest day over land.

    Returns
    -------
    Day
        The day's inputs, the prediction and the two grids.

    Raises
    ------
    SystemExit
        If the run has no saved predictions for the period.
    """
    # The period, with its inputs scaled as the network receives them.
    period, _ = load_evaluation_period(data_dir, period_name)
    label = years_label(period)

    # The run's predictions were saved when it was scored on this period.
    path = outputs_dir / run_dir.name / f"pred_{label}.pt"
    if not path.exists():
        raise SystemExit(f"{path} not found: run scripts/evaluate.py for this run first.")

    # The land mask, and the day's position in the period.
    land = load_static(data_dir)[2].numpy().astype(bool)
    dates = [(t.year, t.month, t.day) for t in period.time]
    k = find_day(dates, period.y.numpy(), land, date)
    year, month, day_of_month = dates[k]

    # The files of this period: the early-stopping years are part of the
    # training files. The inputs file gives the wind in m/s, and the two files
    # give the coordinates of the two grids.
    file_key = "train" if period_name == "val" else period_name
    inputs = xr.open_dataset(data_dir / FILES[file_key][0], decode_times=TIME_CODER)
    inputs_day = inputs.sel(time=period.time[k])
    target = xr.open_dataset(data_dir / FILES[file_key][1], decode_times=TIME_CODER)

    return Day(
        date_text=f"{day_of_month} {calendar.month_name[month]} {year}",
        scaled=period.x[k].numpy(),
        u=np.stack([inputs_day[f"u_{level}"].values for level in LEVELS]),
        v=np.stack([inputs_day[f"v_{level}"].values for level in LEVELS]),
        coarse_lat=inputs["lat"].values,
        coarse_lon=inputs["lon"].values,
        rain=torch.load(path)[k].numpy(),
        lat=target["lat"].values,
        lon=target["lon"].values,
        land=land,
    )


def draw_figure(out_path: Path, day: Day, cell: tuple[float, float]) -> tuple[int, int]:
    """Draw the figure of one day and save it.

    Parameters
    ----------
    out_path : pathlib.Path
        The picture file to write.
    day : Day
        The day's inputs, the prediction and the two grids.
    cell : tuple of float
        The centre of the input cell that is enlarged, ``(latitude, longitude)``.

    Returns
    -------
    tuple of int
        The numbers of rows and columns of fine cells in the enlarged cell, as
        written in the figure.
    """
    # The fine cells of the enlarged cell. This also checks the cell, before
    # anything is drawn.
    rows, cols = fine_cells_inside(day, cell)
    n_rows, n_cols = int(rows.sum()), int(cols.sum())

    # ------------------------------------------------------------ geometry

    n = len(day.coarse_lon)
    n_sheets = sum(len(sheets) for _, _, sheets in PILE)

    # Heights, in units: the pile from the front of its lowest sheet to the back
    # of its top sheet, and the whole drawing.
    pile_height = (n_sheets - 1) * STEP + (len(PILE) - 1) * GROUP_GAP + SQUASH
    height = Y_PILE + pile_height + HEADINGS + TITLE_ROOM

    # The rain sheet sits a little above the middle of the pile, which leaves
    # room for the enlarged cell under it.
    y_rain = Y_PILE + pile_height / 2 - SQUASH / 2 + 0.16
    rain_corner = (X_RAIN, y_rain)

    # The extents of the two grids, to turn degrees into places on a sheet.
    coarse_extent = grid_extent(day.coarse_lat, day.coarse_lon)
    fine_extent = grid_extent(day.lat, day.lon)

    def across(lon, lat, extent):
        """Turn longitudes and latitudes into places from 0 to 1 across a grid."""
        west, east, south, north = extent
        return (np.asarray(lon) - west) / (east - west), (np.asarray(lat) - south) / (north - south)

    def on_sheet(lon, lat, extent, corner):
        """Give the place in the drawing of longitudes and latitudes on a tilted sheet."""
        a, b = across(lon, lat, extent)
        return tilt(a, b, corner)

    def square_cells(count):
        """Give the four corners of every cell of a sheet of count x count cells."""
        e = np.linspace(0, 1, count + 1)
        j, i = np.meshgrid(np.arange(count), np.arange(count))
        corners = [(e[j], e[i]), (e[j + 1], e[i]), (e[j + 1], e[i + 1]), (e[j], e[i + 1])]
        # Shape (count * count, 4, 2): cells row by row from the south, then
        # the four corners, then the place (a, b).
        return np.stack([np.stack(c, axis=-1).reshape(-1, 2) for c in corners], axis=1)

    # The outline of a sheet, the box of the predicted area, the enlarged cell
    # and the coast, each as longitudes and latitudes or as places on a sheet.
    outline = ([0, 1, 1, 0, 0], [0, 0, 1, 1, 0])
    west, east, south, north = fine_extent
    box = ([west, east, east, west, west], [south, south, north, north, south])
    half = (day.coarse_lon[1] - day.coarse_lon[0]) / 2
    lat0, lon0 = cell
    cell_box = (
        [lon0 - half, lon0 + half, lon0 + half, lon0 - half, lon0 - half],
        [lat0 - half, lat0 - half, lat0 + half, lat0 + half, lat0 - half],
    )
    coast = coast_segments(day.lat, day.lon, day.land)

    # Colours: the classes of a scaled input and of rain.
    scaled_cmap = ListedColormap(SCALED_COLOURS)
    scaled_norm = BoundaryNorm(SCALED_BOUNDS, len(SCALED_COLOURS), extend="both")
    rain_cmap = ListedColormap(RAIN_COLOURS)
    rain_norm = BoundaryNorm(RAIN_BOUNDS, len(RAIN_COLOURS))

    # One length scale for the arrows of all three levels, so that they show
    # the wind strengthening with height: units of the drawing per m/s.
    per_speed = LONGEST_ARROW / n / np.hypot(day.u, day.v).max()

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": TEXT_SIZE}):
        fig = plt.figure(figsize=(FIG_WIDTH, FIG_WIDTH * height / WIDTH), facecolor="white")

        # One panel over the whole figure, measured in units, with no axes shown.
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_xlim(0, WIDTH)
        ax.set_ylim(0, height)
        ax.axis("off")

        # ------------------------------------------------------------ the pile

        # Drawn from the lowest sheet up, so that each sheet covers all but the
        # front strip of the one below it. `order` rises with every sheet.
        input_cells = square_cells(n)
        y, order = Y_PILE, 2
        for g, (name, note, sheets) in reversed(list(enumerate(PILE))):
            y_lowest = y
            for sheet in reversed(sheets):
                corner = (X_PILE, y)
                quads = np.stack(tilt(input_cells[..., 0], input_cells[..., 1], corner), axis=-1)
                if len(sheet) == 1:
                    # One variable: each cell in the colour of its scaled value.
                    values = day.scaled[VARIABLES.index(sheet[0])].ravel()
                    ax.add_collection(
                        PolyCollection(
                            list(quads),
                            facecolors=scaled_cmap(scaled_norm(values)),
                            edgecolors="white",
                            linewidths=0.4,
                            zorder=order,
                        )
                    )
                else:
                    # The wind: a white sheet with the grid's cells, and one
                    # arrow in every cell, tilted with the sheet.
                    ax.add_collection(
                        PolyCollection(
                            list(quads),
                            facecolors="white",
                            edgecolors=ARROW_SHEET_LINES,
                            linewidths=0.4,
                            zorder=order,
                        )
                    )
                    level = LEVELS.index(int(sheet[0].split("_")[1]))
                    u, v = day.u[level], day.v[level]
                    centres = (np.arange(n) + 0.5) / n
                    a, b = np.meshgrid(centres, centres)
                    ax.quiver(
                        *tilt(a, b, corner),
                        (u + SHEAR * v) * per_speed,
                        SQUASH * v * per_speed,
                        angles="xy",
                        scale_units="xy",
                        scale=1,
                        units="x",
                        pivot="middle",
                        color=INK,
                        zorder=order + 1,
                        width=0.0045,
                        headwidth=3.6,
                        headlength=4.2,
                        headaxislength=3.8,
                        minlength=0.5,
                    )
                ax.plot(
                    *tilt(outline[0], outline[1], corner),
                    color=SHEET_EDGE,
                    lw=0.7,
                    zorder=order + 2,
                )
                y_top, order = y, order + 3
                y += STEP

            # The group's name, left of the front edges of its sheets.
            y_text = (y_lowest + y_top) / 2 + 0.035
            ax.text(
                X_PILE - 0.07,
                y_text + (0.06 if note else 0),
                name,
                ha="right",
                va="center",
                fontweight="bold",
                color=INK,
                linespacing=1.1,
            )
            if note:
                ax.text(
                    X_PILE - 0.07,
                    y_text - 0.04,
                    note,
                    ha="right",
                    va="center",
                    fontsize=SMALL_SIZE,
                    color=INK_2,
                    linespacing=1.25,
                )

            # A little more space before the next group, except after the last.
            y += GROUP_GAP if g > 0 else 0

        # On the top sheet: the coast, the box of the predicted area and the
        # cell that is enlarged.
        top = (X_PILE, y_top)
        on_top = [np.column_stack(on_sheet(s[:, 0], s[:, 1], coarse_extent, top)) for s in coast]
        ax.add_collection(LineCollection(on_top, colors=INK, linewidths=0.7, zorder=order))
        ax.plot(*on_sheet(box[0], box[1], coarse_extent, top), color=INK, lw=1.3, zorder=order)
        ax.plot(
            *on_sheet(cell_box[0], cell_box[1], coarse_extent, top), color=INK, lw=1.3, zorder=order
        )

        # ------------------------------------- the bracket and the arrow

        # A bracket beside the whole pile, and an arrow from it to the middle
        # of the rain sheet's left edge: all the sheets go into one prediction.
        x_bracket = X_PILE + 1 + SHEAR + 0.035
        y_pile_top = Y_PILE + pile_height
        ax.plot(
            [x_bracket - 0.03, x_bracket, x_bracket, x_bracket - 0.03],
            [Y_PILE, Y_PILE, y_pile_top, y_pile_top],
            color=INK_2,
            lw=0.9,
        )
        y_arrow = y_rain + SQUASH / 2
        x_arrow_end = X_RAIN + SHEAR * 0.5 - 0.035
        ax.add_patch(
            FancyArrowPatch(
                (x_bracket, y_arrow),
                (x_arrow_end, y_arrow),
                arrowstyle="-|>",
                mutation_scale=16,
                color=INK,
                lw=1.6,
                shrinkA=0,
                shrinkB=0,
            )
        )
        ax.text(
            (x_bracket + x_arrow_end) / 2 - 0.01,
            y_arrow + 0.045,
            "network",
            ha="center",
            va="bottom",
            color=INK,
        )

        # ------------------------------------------------- the rain sheet

        # The prediction on its own cells. The corners of the cells are tilted
        # like everything else, so the map lies in the same plane as the pile.
        a_edges = np.linspace(0, 1, len(day.lon) + 1)
        b_edges = np.linspace(0, 1, len(day.lat) + 1)
        aa, bb = np.meshgrid(a_edges, b_edges)
        ax.pcolormesh(
            *tilt(aa, bb, rain_corner),
            day.rain,
            cmap=rain_cmap,
            norm=rain_norm,
            edgecolors="face",
            linewidth=0.1,
            zorder=2,
        )
        on_rain = [
            np.column_stack(on_sheet(s[:, 0], s[:, 1], fine_extent, rain_corner)) for s in coast
        ]
        ax.add_collection(LineCollection(on_rain, colors=INK, linewidths=0.7, zorder=4))

        # The input's grid over it: the edges of the input cells that cross the
        # predicted area.
        for edge in day.coarse_lon - half:
            if west < edge < east:
                line = on_sheet([edge, edge], [south, north], fine_extent, rain_corner)
                ax.plot(*line, color=INK, lw=0.6, alpha=0.5, zorder=3)
        for edge in day.coarse_lat - half:
            if south < edge < north:
                line = on_sheet([west, east], [edge, edge], fine_extent, rain_corner)
                ax.plot(*line, color=INK, lw=0.6, alpha=0.5, zorder=3)
        ax.plot(*tilt(outline[0], outline[1], rain_corner), color=INK, lw=1.3, zorder=5)
        cell_x, cell_y = on_sheet(cell_box[0], cell_box[1], fine_extent, rain_corner)
        ax.plot(cell_x, cell_y, color=INK, lw=1.6, zorder=6)

        # ------------------------------------------------ the enlarged cell

        # The same cell seen from above, so that its fine cells are squares:
        # under the rain sheet, with its right edge below the sheet's right end.
        x_cell = X_RAIN + 1 + SHEAR - ENLARGED
        y_cell = y_rain - 0.15 - ENLARGED

        def enlarged(a, b):
            """Give the place in the drawing of a point of the enlarged cell."""
            return x_cell + ENLARGED * np.asarray(a, dtype=float), y_cell + ENLARGED * np.asarray(
                b, dtype=float
            )

        # Its fine cells, row by row from the south, in the colours of their rain.
        a_edges, b_edges = np.linspace(0, 1, n_cols + 1), np.linspace(0, 1, n_rows + 1)
        aa, bb = np.meshgrid(a_edges, b_edges)
        ax.pcolormesh(
            *enlarged(aa, bb),
            day.rain[np.ix_(rows, cols)],
            cmap=rain_cmap,
            norm=rain_norm,
            edgecolors="white",
            linewidth=0.4,
            zorder=8,
        )

        # The coast inside it: the pieces whose two ends both lie in the cell.
        cell_extent = (lon0 - half, lon0 + half, lat0 - half, lat0 + half)
        ca, cb = across(coast[..., 0], coast[..., 1], cell_extent)
        inside = ((ca >= -1e-9) & (ca <= 1 + 1e-9) & (cb >= -1e-9) & (cb <= 1 + 1e-9)).all(axis=1)
        pieces = [np.column_stack(enlarged(ca[k], cb[k])) for k in np.flatnonzero(inside)]
        ax.add_collection(LineCollection(pieces, colors=INK, linewidths=0.9, zorder=9))
        box_x, box_y = enlarged(*outline)
        ax.plot(box_x, box_y, color=INK, lw=1.6, zorder=9)

        # Dashed lines from the front corners of the marked cell on the rain
        # sheet to the top corners of the enlargement.
        for marked, corner_of_box in ((0, 3), (1, 2)):
            ax.plot(
                [cell_x[marked], box_x[corner_of_box]],
                [cell_y[marked], box_y[corner_of_box]],
                color=INK,
                lw=0.8,
                ls=(0, (4, 3)),
                zorder=7,
            )
        ax.text(
            x_cell - 0.06,
            y_cell + ENLARGED / 2,
            f"One cell of the input\nholds {n_cols} × {n_rows} cells\nof the prediction",
            ha="right",
            va="center",
            fontsize=SMALL_SIZE,
            color=INK,
            linespacing=1.3,
        )

        # ----------------------------------------------------------- headings

        # The fine cells' size for the heading: the mean of their north-south
        # and east-west sizes, with 111.2 km to a degree of latitude.
        step = day.lat[1] - day.lat[0]
        shrink = np.cos(np.deg2rad(day.lat.mean()))
        cell_km = round(float(step * 111.2 * (1 + shrink) / 2))
        levels_text = ", ".join(str(level) for level in LEVELS[:-1]) + f" and {LEVELS[-1]} hPa"

        y_head = y_pile_top + 0.07
        x_head = X_PILE + 0.05
        ax.text(
            x_head,
            y_head + 0.115,
            "In: coarse maps of the day's weather",
            fontsize=TEXT_SIZE + 0.5,
            fontweight="bold",
            color=INK,
            va="bottom",
        )
        ax.text(
            x_head,
            y_head,
            f"{len(day.scaled)} maps on {n} × {n} cells: four quantities at {levels_text}",
            fontsize=SMALL_SIZE,
            color=INK_2,
            va="bottom",
        )
        y_out = y_rain + SQUASH + 0.07
        ax.text(
            X_RAIN + SHEAR,
            y_out + 0.115,
            "Out: rain in the boxed area",
            fontsize=TEXT_SIZE + 0.5,
            fontweight="bold",
            color=INK,
            va="bottom",
        )
        ax.text(
            X_RAIN + SHEAR,
            y_out,
            f"on {len(day.lat)} × {len(day.lon)} cells of about {cell_km} km",
            fontsize=SMALL_SIZE,
            color=INK_2,
            va="bottom",
        )
        ax.text(
            0.05,
            height - 0.07,
            "Coarse weather maps in, a fine map of rain out",
            fontsize=TITLE_SIZE,
            fontweight="bold",
            color=INK,
            va="top",
        )
        ax.text(
            0.05,
            height - 0.30,
            f"The inputs and the prediction of one day, {day.date_text}",
            color=INK_2,
            va="top",
        )

        # ------------------------------------------------------------ legends

        # Under the pile: the classes of a scaled input, named at the two ends.
        step_w, bar_h, y_bar = 0.105, 0.05, 0.20
        x_bar = X_PILE + 0.30
        for k, colour in enumerate(SCALED_COLOURS):
            ax.add_patch(
                Rectangle(
                    (x_bar + k * step_w, y_bar),
                    step_w,
                    bar_h,
                    facecolor=colour,
                    edgecolor="white",
                    lw=0.8,
                )
            )
        y_mid = y_bar + bar_h / 2
        ax.text(
            x_bar - 0.04,
            y_mid,
            "below usual",
            ha="right",
            va="center",
            fontsize=SMALL_SIZE,
            color=INK,
        )
        ax.text(
            x_bar + len(SCALED_COLOURS) * step_w + 0.04,
            y_mid,
            "above usual",
            ha="left",
            va="center",
            fontsize=SMALL_SIZE,
            color=INK,
        )
        ax.text(
            x_bar + len(SCALED_COLOURS) * step_w / 2,
            y_bar - 0.045,
            "for that cell; arrows: the wind",
            ha="center",
            va="top",
            fontsize=SMALL_SIZE,
            color=INK_2,
        )

        # Under the rain: the rain classes, with the amounts between them.
        x_bar = X_RAIN + 0.36
        for k, colour in enumerate(RAIN_COLOURS):
            ax.add_patch(
                Rectangle(
                    (x_bar + k * step_w, y_bar),
                    step_w,
                    bar_h,
                    facecolor=colour,
                    edgecolor="white",
                    lw=0.8,
                )
            )
        for k, bound in enumerate(RAIN_BOUNDS[1:-1]):
            ax.text(
                x_bar + (k + 1) * step_w,
                y_bar - 0.03,
                f"{bound}",
                ha="center",
                va="top",
                fontsize=SMALL_SIZE,
                color=INK_2,
            )
        ax.text(
            x_bar - 0.04, y_mid, "Rain, mm", ha="right", va="center", fontsize=SMALL_SIZE, color=INK
        )

        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)

    return n_rows, n_cols


def main() -> None:
    """Draw the figure for one run and one day, as asked on the command line."""
    parser = argparse.ArgumentParser(description="Draw the README's opening figure.")
    parser.add_argument("--run", type=Path, required=True, help="the run whose prediction is drawn")
    parser.add_argument("--period", choices=PERIODS, default="val")
    parser.add_argument(
        "--date", default=None, help="the day as YYYY-MM-DD (default: the wettest over land)"
    )
    parser.add_argument(
        "--cell",
        type=float,
        nargs=2,
        default=(-39.5, 177.5),
        metavar=("LAT", "LON"),
        help="centre of the input cell that is enlarged (default: the cell over Hawke Bay)",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/NZ_domain"
    )
    parser.add_argument(
        "--outputs-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/outputs"
    )
    parser.add_argument("--out", type=Path, default=Path("docs/figures/task.png"))
    args = parser.parse_args()

    day = load_day(args.data_dir, args.outputs_dir, args.run, args.period, args.date)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_rows, n_cols = draw_figure(args.out, day, tuple(args.cell))
    print(f"wrote {args.out}: {day.date_text}, {n_cols} x {n_rows} fine cells in the enlarged cell")


if __name__ == "__main__":
    main()
