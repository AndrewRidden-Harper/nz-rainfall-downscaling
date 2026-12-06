"""Draw the chart that sets this project's scores beside the benchmark paper's.

``docs/results.md`` has a table of five scores in the form of the paper's
scorecards: the New Zealand values of the paper's 40 entries, and the values
of this project's five models. This script draws the same numbers as one
chart, ``docs/figures/paper_scores.png``, with a panel for each score.

In each panel:

- the paper's 40 entries are summed up in a box-and-whisker plot: a box that
  holds the middle half of them, a line in it at their median, and whiskers
  to the lowest and the highest of them. Shading and a dashed line carry the
  same range and median down the panel, behind this project's bars;
- each of this project's models is a bar from zero to the mean of its runs,
  with a thin line at its end that spans one standard deviation over the runs
  either side.

For all five scores a lower value is closer to the truth, so a bar is a
distance from the truth. The chart ranks nothing: the paper's entries are not
named, and the reasons why the two sets of numbers cannot be compared closely
are listed under the table.

Nothing is computed here. The paper's values are read from
``docs/paper_nz_scores.csv`` and this project's from ``runs/paper_form.json``,
which ``scripts/paper_form.py`` writes when it makes the table.

Usage:
    uv run python scripts/paper_figure.py
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib

# Draw straight to files, without opening a window. This must be set before
# `pyplot` is imported.
matplotlib.use("Agg")

import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# The five scores in the order of the table's columns, and the heading of each.
# They are those of `scripts/paper_form.py` (a test checks this).
SCORES = ("rmse", "mean", "sdii", "rx1day", "ralsd")
TITLES = {
    "rmse": "RMSE",
    "mean": "Mean rainfall",
    "sdii": "SDII",
    "rx1day": "Rx1day",
    "ralsd": "RALSD",
}

# The unit of each score, and the decimal places of the number at a bar's end.
UNITS = {"rmse": "mm/day", "mean": "mm/day", "sdii": "mm/day", "rx1day": "mm", "ralsd": "dB²"}
DECIMALS = {"rmse": 2, "mean": 2, "sdii": 2, "rx1day": 1, "ralsd": 1}

# Colours for text and lines, and one colour for each kind of model: no
# network, one value per cell, a distribution per cell. They are the ones of
# `scripts/readme_figures.py` (a test checks this), so that a colour means the
# same in every chart.
INK, INK_2 = "#191919", "#666666"
GREY, BLUE, ORANGE = "#9a9a9a", "#257de0", "#f47230"
GRID = "#e3e3e3"

# The shading between the lowest and the highest of the paper's entries.
SHADE = "#eceef1"

# The figure is 11 inches wide at 160 dots per inch, as the README's figures are.
WIDTH, DPI = 11.0, 160

# Text sizes in points: a heading, ordinary text, and small labels.
HEADING, TEXT, SMALL = 12.0, 11.5, 10.0

# This project's rows from top to bottom, in groups by what the model
# predicts. Each group has a heading, a colour, and its models: the name in
# the saved file and the name for people. The scores here are of a single map,
# which for a network that predicts a distribution is the mean of each cell's
# distribution.
GROUPS = [
    ("Ignores the weather", GREY, [("climatology", "Climatology")]),
    ("One value per cell", BLUE, [("deepesd-mse-p15", "DeepESD"), ("unet-mse", "U-Net")]),
    ("A distribution's mean", ORANGE, [("deepesd-bg", "DeepESD"), ("unet-bg", "U-Net")]),
]

# The heading and the name of the row that holds the paper's entries.
PAPER_HEADING, PAPER_ROW = "The benchmark paper", "Its 40 entries"

# A row's bar takes this much of the row's height.
THICKNESS = 0.46


def read_paper_scores(path: Path) -> dict[str, dict[str, float]]:
    """Read the file of the paper's New Zealand scores.

    Parameters
    ----------
    path : pathlib.Path
        A comma-separated file. Lines that start with ``#`` are notes about
        the source. The first other line names the columns: ``model``, then
        the five names in `SCORES`.

    Returns
    -------
    dict
        For each entry's name, in the file's order, its five scores as floats.
    """
    # Drop the note lines, which a reader of comma-separated values would
    # otherwise take for data.
    lines = [line for line in path.read_text().splitlines() if not line.startswith("#")]

    # `DictReader` uses the first line as column names and gives each further
    # line as a dictionary from column name to text.
    rows = csv.DictReader(lines)

    # Turn the text of each score into a number.
    return {row["model"]: {score: float(row[score]) for score in SCORES} for row in rows}


def paper_values(paper: dict[str, dict[str, float]], score: str) -> list[float]:
    """Give one score of every entry of the paper, from the lowest to the highest.

    Parameters
    ----------
    paper : dict
        The paper's scores, from `read_paper_scores`.
    score : str
        One of `SCORES`.

    Returns
    -------
    list of float
        The values, sorted. The entries' names are left behind: the chart
        shows where the values lie and does not name them.

    Examples
    --------
    >>> paper_values({"a": {"rmse": 6.0}, "b": {"rmse": 5.0}}, "rmse")
    [5.0, 6.0]
    """
    return sorted(scores[score] for scores in paper.values())


def five_numbers(values: list[float]) -> tuple[float, float, float, float, float]:
    """Give the five numbers that a box-and-whisker plot of some values is drawn from.

    Parameters
    ----------
    values : list of float
        The values, in any order.

    Returns
    -------
    tuple of float
        The lowest value, the first quartile, the median, the third quartile
        and the highest value. A quarter of the values lie below the first
        quartile and a quarter above the third, so half lie between the two.
        Where a quartile falls between two values it is taken on the straight
        line between them, as `numpy.percentile` does; for the median of an
        even number of values that is the mean of the middle two.

    Examples
    --------
    >>> five_numbers([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    (1.0, 3.0, 5.0, 7.0, 9.0)
    """
    first, median, third = statistics.quantiles(values, n=4, method="inclusive")
    return min(values), first, median, third, max(values)


def draw_box(ax, y: float, numbers: tuple[float, float, float, float, float], half: float) -> None:
    """Draw a box-and-whisker plot that lies along a row.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The panel.
    y : float
        The height of the row's middle.
    numbers : tuple of float
        The five numbers, from `five_numbers`.
    half : float
        Half the height of the box.
    """
    lowest, first, median, third, highest = numbers

    # The whiskers: one line from the lowest value to the highest, with a
    # short stroke at each end. The box is drawn over its middle part.
    ax.hlines(y, lowest, highest, color=INK, lw=1.2, zorder=2)
    ax.vlines([lowest, highest], y - half * 0.55, y + half * 0.55, color=INK, lw=1.2, zorder=2)

    # The box: from the first quartile to the third, so that it holds the
    # middle half of the values.
    ax.add_patch(
        Rectangle(
            (first, y - half),
            third - first,
            2 * half,
            facecolor="#ffffff",
            edgecolor=INK,
            lw=1.2,
            zorder=3,
        )
    )

    # The median: a heavier line across the box.
    ax.vlines(median, y - half, y + half, color=INK, lw=2.2, zorder=4)


def project_rows(saved: dict, score: str) -> list[tuple[str, str, list[tuple[str, float, float]]]]:
    """Take one score of this project's models from the saved file, in the chart's groups.

    Parameters
    ----------
    saved : dict
        The content of ``runs/paper_form.json``: under ``"models"``, for each
        model and each score, the mean over its runs and their standard
        deviation.
    score : str
        One of `SCORES`.

    Returns
    -------
    list of tuple
        For each group of `GROUPS`: its heading, its colour, and its rows.
        A row is the model's name for people, the mean over its runs, and the
        standard deviation over its runs. Climatology has no runs, and its
        standard deviation is given as 0.

    Raises
    ------
    SystemExit
        If the saved file does not hold one of the models.
    """
    groups = []
    for heading, colour, models in GROUPS:
        rows = []
        for name, label in models:
            if name not in saved["models"]:
                raise SystemExit(
                    f"The saved file has no model named {name}. "
                    "Make it again with scripts/paper_form.py."
                )
            entry = saved["models"][name][score]

            # A model without runs is saved with no standard deviation.
            rows.append((label, entry["mean"], entry["sd"] or 0.0))
        groups.append((heading, colour, rows))
    return groups


def scale_end(paper: list[float], groups: list) -> float:
    """Give the value at which a panel's scale ends.

    Parameters
    ----------
    paper : list of float
        The paper's values of the panel's score, from `paper_values`.
    groups : list of tuple
        This project's rows of the same score, from `project_rows`.

    Returns
    -------
    float
        The largest value drawn, with a fifth more for the number written
        after the longest bar. The largest value is the paper's highest or the
        end of a bar's line of one standard deviation, whichever is larger.

    Examples
    --------
    >>> round(scale_end([5.0, 8.0], [("heading", "#000000", [("model", 9.0, 1.0)])]), 2)
    12.0
    """
    longest = max(mean + sd for _, _, rows in groups for _, mean, sd in rows)
    return max(max(paper), longest) * 1.2


def draw_panel(ax, score: str, paper: list[float], groups: list, names: bool) -> None:
    """Draw one score: a box plot of the paper's entries, and this project's models as bars.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The panel.
    score : str
        One of `SCORES`.
    paper : list of float
        The paper's values of the score, from `paper_values`.
    groups : list of tuple
        This project's rows of the score, from `project_rows`.
    names : bool
        Write the rows' names and the groups' headings to the left of the panel.
    """
    end = scale_end(paper, groups)

    # Where each row and each heading sits, counted in rows from the top: a
    # heading takes 0.72 of a row, and a group is followed by a gap of 0.3.
    # The paper's row comes first.
    headings, y = [(0.0, PAPER_HEADING)], 0.72
    paper_y = y
    y += 1.3
    places = []
    for heading, colour, rows in groups:
        headings.append((y, heading))
        y += 0.72
        for label, mean, sd in rows:
            places.append((y, label, colour, mean, sd))
            y += 1.0
        y += 0.3
    top, bottom = -0.75, places[-1][0] + 0.55

    # The scale, with the first row at the top. It is set before anything is
    # drawn, so that the width of a number can be measured on it.
    ax.set_xlim(0, end)
    ax.set_ylim(bottom, top)

    # The paper's entries, summed up in five numbers.
    numbers = five_numbers(paper)
    lowest, _, median, _, highest = numbers

    # Behind everything: the shading from the paper's lowest value to its
    # highest, down the whole panel, so that each bar's end can be read
    # against it.
    ax.axvspan(lowest, highest, color=SHADE, lw=0, zorder=0)

    # The median of the paper's entries, as a dashed line down the panel.
    ax.axvline(median, color=INK_2, lw=1.0, dashes=(4, 3), zorder=1)

    # The box-and-whisker plot of the paper's entries, in their row.
    draw_box(ax, paper_y, numbers, THICKNESS / 2 + 0.06)

    for y, _, colour, mean, sd in places:
        # A thin bar from zero to the mean of the runs.
        ax.barh(y, mean, height=THICKNESS, color=colour, zorder=2)

        # A line of one standard deviation over the runs either side of the
        # bar's end. A line long enough to be seen as one gets a short stroke
        # at each end; a shorter one would only be a blot with them.
        if sd > 0:
            ax.hlines(y, mean - sd, mean + sd, color=INK, lw=1.2, zorder=3)
        if 2 * sd > end * 0.02:
            ax.vlines([mean - sd, mean + sd], y - 0.13, y + 0.13, color=INK, lw=1.2, zorder=3)

        # The mean, written just beyond the line.
        x = mean + sd + end * 0.02
        number = ax.text(x, y, f"{mean:.{DECIMALS[score]}f}", va="center", zorder=4)

        # Where the number starts and ends on the scale.
        box = number.get_window_extent()
        (x0, _), (x1, _) = ax.transData.inverted().transform([(box.x0, box.y0), (box.x1, box.y0)])

        # Outline the number in the colour behind it, so that the dashed line
        # does not run through it. A number that lies across an edge of the
        # shading has two colours behind it and is left without an outline.
        inside = paper[0] <= x0 and x1 <= paper[-1]
        outside = x1 < paper[0] or x0 > paper[-1]
        if inside or outside:
            behind = SHADE if inside else "#ffffff"
            number.set_path_effects([patheffects.withStroke(linewidth=3.5, foreground=behind)])

    # No frame and no tick marks: the numbers under the panel are the scale.
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.tick_params(length=0, colors=INK_2, labelsize=SMALL)
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # A thin line at zero, where every bar starts.
    ax.axvline(0, color=GRID, lw=1.0, zorder=1)
    ax.set_title(
        f"{TITLES[score]} ({UNITS[score]})", loc="left", fontsize=HEADING, fontweight="bold", pad=8
    )
    if not names:
        return

    # The rows' names beside the panel.
    rows = [(paper_y, PAPER_ROW)] + [(y, label) for y, label, _, _, _ in places]
    ax.set_yticks([y for y, _ in rows], [label for _, label in rows], color=INK)
    ax.tick_params(axis="y", labelsize=TEXT)

    # Each group's heading, above its rows and in line with the rows' names.
    for y, heading in headings:
        ax.annotate(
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


def draw_key(ax) -> None:
    """Draw the key: a small sample of each mark, with what it stands for.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        An empty panel. Its frame and scales are removed, and it is used as a
        sheet that is 1 wide and 1 high.
    """
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # The samples are drawn between x = 0.02 and x = 0.2, and the words start
    # at x = 0.26. Each entry is given by the height of its first line.
    left, right, words = 0.02, 0.2, 0.26

    # A small box-and-whisker plot: the paper's entries.
    y = 0.86
    width = right - left
    sample = (left, left + 0.3 * width, left + 0.45 * width, left + 0.7 * width, right)
    draw_box(ax, y, sample, 0.04)
    ax.text(
        words,
        y,
        "Box: the middle half of the\npaper's 40 entries, with a\n"
        "line at their median.\nWhiskers: their lowest and\nhighest values.",
        va="center",
        fontsize=SMALL,
    )

    # The shading with the dashed line through it: the same range and median.
    y = 0.585
    ax.add_patch(Rectangle((left, y - 0.06), width, 0.12, color=SHADE, lw=0))
    ax.vlines(sample[2], y - 0.06, y + 0.06, color=INK_2, lw=1.0, linestyles=[(0, (4, 3))])
    ax.text(
        words,
        y,
        "Shading and dashed line:\nthe same range and median,\ndown the panel.",
        va="center",
        fontsize=SMALL,
    )

    # A bar with its line of one standard deviation: a model of this project.
    y = 0.31
    ax.add_patch(Rectangle((left, y - 0.03), width * 0.72, 0.06, color=BLUE, lw=0))
    start, stop = left + width * 0.52, left + width * 0.92
    ax.hlines(y, start, stop, color=INK, lw=1.2)
    ax.vlines([start, stop], y - 0.017, y + 0.017, color=INK, lw=1.2)
    ax.text(
        words,
        y,
        "Bar: a model of this project,\nthe mean of its 10 runs.\n"
        "The line at its end spans one\nstandard deviation over the\nruns either side.",
        va="center",
        fontsize=SMALL,
    )

    # How to read all five panels.
    ax.text(
        left,
        0.065,
        "For all five scores, a lower\nvalue is closer to the truth.",
        va="center",
        fontsize=SMALL,
        color=INK_2,
    )


def draw_figure(out_path: Path, paper: dict[str, dict[str, float]], saved: dict) -> None:
    """Draw the chart: a panel for each of the five scores, and the key.

    Parameters
    ----------
    out_path : pathlib.Path
        Where to write the PNG file.
    paper : dict
        The paper's scores, from `read_paper_scores`.
    saved : dict
        The content of ``runs/paper_form.json``.
    """
    # All lengths in inches. Three panels in a row, two rows: five scores and
    # the key. On the left is room for the rows' names, between the panels a
    # gap, under each panel room for the numbers of its scale and over each
    # room for its title.
    left, gap, right, foot, head, between = 2.06, 0.4, 0.12, 0.34, 0.4, 0.16
    panel_w, panel_h = (WIDTH - left - 2 * gap - right) / 3, 2.85
    height = 2 * (head + panel_h + foot) + between

    # The figure's settings, put back as they were once it is drawn.
    with plt.rc_context():
        plt.rcParams.update(
            {
                "font.family": "DejaVu Sans",
                "font.size": TEXT,
                "text.color": INK,
                "figure.facecolor": "#ffffff",
                "axes.facecolor": "#ffffff",
            }
        )
        fig = plt.figure(figsize=(WIDTH, height))

        # The panels from left to right and from the top row down: the five
        # scores, then the key in the last place.
        for k in range(6):
            row, column = divmod(k, 3)
            x = left + column * (panel_w + gap)
            y = height - (row + 1) * (head + panel_h) - row * (foot + between)
            ax = fig.add_axes((x / WIDTH, y / height, panel_w / WIDTH, panel_h / height))
            if k == len(SCORES):
                draw_key(ax)
                continue

            # The rows' names are written once in each row of panels, beside
            # its left panel.
            score = SCORES[k]
            draw_panel(
                ax, score, paper_values(paper, score), project_rows(saved, score), column == 0
            )

        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)


def main() -> None:
    """Draw the chart from the two saved files, as asked on the command line."""
    parser = argparse.ArgumentParser(
        description="Draw this project's scores beside the benchmark paper's New Zealand scores."
    )
    parser.add_argument(
        "--paper",
        type=Path,
        default=Path("docs/paper_nz_scores.csv"),
        help="the file of the paper's scores",
    )
    parser.add_argument(
        "--saved",
        type=Path,
        default=Path("runs/paper_form.json"),
        help="this project's scores in the paper's form, as scripts/paper_form.py saves them",
    )
    parser.add_argument("--out", type=Path, default=Path("docs/figures/paper_scores.png"))
    args = parser.parse_args()

    paper = read_paper_scores(args.paper)
    saved = json.loads(args.saved.read_text())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    draw_figure(args.out, paper, saved)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
