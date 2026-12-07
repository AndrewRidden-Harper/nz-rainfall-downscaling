"""Draw two tables of scores as charts: the short table, and the loss study's.

``docs/results.md`` opens with a table of seven scores of 1981 to 2000 for the
five models. This script draws the same numbers as one chart,
``docs/figures/scores.png``: a row of two panels for each score, the whole
area on the left and land only on the right.

``docs/loss_study.md`` has a table of eight scores of the early-stopping years
for the U-Net trained with three losses. It is drawn in the same form, as
``docs/figures/loss_study.png``, with the true share of wet days marked in
the panels of that score.

In each panel:

- each model is a bar from zero to the number in the table, which for a
  network is the mean of its 10 runs. The number is written at the bar's end
  as the table writes it;
- over the end of each network's bar lies a box-and-whisker plot of its 10
  runs: a box that holds the middle half of them, a line in it at their
  median, and whiskers to the lowest and the highest run. For several scores
  the runs lie so close together that the box is no wider than its own lines.

The two panels of a score share one scale, so a longer bar over land is a
larger value.

Nothing is scored here. The short table's values are read from
``runs/summary_test_hist.json``, the file that ``scripts/summarise.py`` writes
and that ``scripts/short_table.py`` makes the table from. The loss study's
are read from ``runs/loss_study.json``, which ``scripts/loss_study.py`` writes;
it holds each run's scores, and the means are taken here as that script takes
them.

Usage:
    uv run python scripts/scores_figure.py
"""

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

# Draw straight to files, without opening a window. This must be set before
# `pyplot` is imported.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# The models, in the order of the table's columns: each one's name in the
# summary file, and its name for people. They are those of
# `scripts/short_table.py` (a test checks this).
MODELS = [
    ("climatology", "Climatology"),
    ("deepesd-mse-p15", "DeepESD"),
    ("unet-mse", "U-Net"),
    ("deepesd-bg", "Bernoulli-gamma DeepESD"),
    ("unet-bg", "Bernoulli-gamma U-Net"),
]

# The rows of the table: each score's name in the summary file, its title on
# the chart, the decimal places to show, whether a positive value is written
# with a plus sign, and the areas it exists for. All but the titles are those
# of `scripts/short_table.py` (a test checks this). Two titles are shorter
# here, to fit over a panel.
ROWS = [
    ("crps", "CRPS (mm/day)", 2, False, ("domain", "land")),
    ("skill", "CRPS skill against climatology", 2, False, ("domain", "land")),
    ("mae", "MAE (mm/day)", 2, False, ("domain", "land")),
    ("rmse", "RMSE (mm/day)", 2, False, ("domain", "land")),
    ("bias_mean", "Bias of mean rainfall (mm/day)", 2, True, ("domain", "land")),
    ("bias_rx1day", "Bias of Rx1day (mm)", 0, True, ("domain", "land")),
    ("ralsd", "RALSD (dB²)", 1, False, ("domain",)),
]

# The rows of the loss study's table: as above, with the names, the titles and
# the decimal places of `scripts/loss_study.py` (a test checks this). Its
# biases are written without a plus sign.
STUDY_ROWS = [
    ("mae", "MAE (mm/day)", 3, False, ("domain", "land")),
    ("rmse", "RMSE (mm/day)", 3, False, ("domain", "land")),
    ("bias_mean", "Bias of mean rainfall (mm/day)", 3, False, ("domain", "land")),
    ("bias_sdii", "Bias of SDII (mm/day)", 2, False, ("domain", "land")),
    ("bias_rx1day", "Bias of Rx1day (mm)", 1, False, ("domain", "land")),
    ("wet_share", "Share of wet days (1 mm or more)", 3, False, ("domain", "land")),
    ("wasserstein", "Wasserstein distance (mm/day)", 3, False, ("domain", "land")),
    ("ralsd", "RALSD (dB²)", 1, False, ("domain",)),
]

# The three losses of the study, in the order of its table's columns: the name
# of each one's runs in the saved file, and the loss's name for people.
STUDY_MODELS = [
    ("unet-mse", "Squared error"),
    ("unet-mae", "Absolute error"),
    ("unet-logmse", "Squared error on log(1 + rain)"),
]

# The two areas, in the order of a row's panels, and each one's name on the chart.
AREAS = [("domain", "whole area"), ("land", "land only")]

# The inks and the colours of the README's charts (`scripts/readme_figures.py`;
# a test checks that they agree): text, secondary text, and the three colours
# of the models.
INK, INK_2 = "#191919", "#666666"
GREY, BLUE, ORANGE = "#9a9a9a", "#257de0", "#f47230"

# Grid lines.
GRID = "#e3e3e3"

# The colour of each model's bar: grey for the baseline, blue for a network
# that gives one value for every cell, orange for one that gives a distribution.
COLOURS = {
    "climatology": GREY,
    "deepesd-mse-p15": BLUE,
    "unet-mse": BLUE,
    "deepesd-bg": ORANGE,
    "unet-bg": ORANGE,
}

# The figure is 11 inches wide and saved at 160 dots per inch, like the
# README's figures.
WIDTH, DPI = 11.0, 160

# Text sizes in points: panel titles, the text of the rows, and small notes.
HEADING, TEXT, SMALL = 12.0, 11.5, 10.0

# A bar takes this much of its row's height, and a box a little more.
THICKNESS = 0.5
BOX_HALF = 0.32


def show(value: float, places: int, signed: bool) -> str:
    """Write one number as the short table shows it.

    Parameters
    ----------
    value : float
        The number.
    places : int
        Decimal places to keep.
    signed : bool
        Whether a positive number gets a plus sign.

    Returns
    -------
    str
        The number as text, with a true minus sign (−) in place of a hyphen.
        This is what `show` of ``scripts/short_table.py`` gives (a test
        checks this).

    Examples
    --------
    >>> show(-0.204, 2, True)
    '−0.20'
    >>> show(1.4673, 2, False)
    '1.47'
    """
    # "+" in the format asks for a sign on positive numbers as well.
    text = f"{value:+.{places}f}" if signed else f"{value:.{places}f}"

    # A number that rounds to zero is written without a sign.
    if float(text) == 0:
        text = f"{0:.{places}f}"

    # The documents use the minus sign, which is as wide as a plus sign.
    return text.replace("-", "−")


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
        line between them, as `numpy.percentile` does. This is the function
        of ``scripts/paper_figure.py`` (a test checks that the two agree).

    Examples
    --------
    >>> five_numbers([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    (1.0, 3.0, 5.0, 7.0, 9.0)
    """
    first, median, third = statistics.quantiles(values, n=4, method="inclusive")
    return min(values), first, median, third, max(values)


def panel_rows(summary: dict, score: str, area: str) -> list[tuple[str, str, float, list[float]]]:
    """Give one panel's rows: each model's mean of a score over an area, and its runs.

    Parameters
    ----------
    summary : dict
        The content of ``runs/summary_test_hist.json``:
        ``summary["models"][name]["summary"][area][score]`` holds ``"mean"``
        and ``"runs"``.
    score : str
        The score's name in the summary, one of `ROWS`.
    area : {"domain", "land"}
        The area the score is averaged over.

    Returns
    -------
    list of tuple
        For each model of `MODELS`, from top to bottom: its name for people,
        its colour, the mean over its runs and the runs' values. Climatology
        has one value.

    Raises
    ------
    SystemExit
        If the summary has no scores for one of the five models.
    """
    rows = []
    for name, label in MODELS:
        if name not in summary["models"]:
            raise SystemExit(f"The summary has no model named {name}.")
        saved = summary["models"][name]["summary"][area][score]
        rows.append((label, COLOURS[name], saved["mean"], list(saved["runs"])))
    return rows


def study_rows(saved: dict, score: str, area: str) -> list[tuple[str, str, float, list[float]]]:
    """Give one panel's rows of the loss study: each loss's mean of a score, and its runs.

    Parameters
    ----------
    saved : dict
        The content of ``runs/loss_study.json``: ``saved["models"][name]`` is
        a list with one entry for each run, and ``entry[area][score]`` is the
        run's score.
    score : str
        The score's name in the saved file, one of `STUDY_ROWS`.
    area : {"domain", "land"}
        The area the score is averaged over.

    Returns
    -------
    list of tuple
        For each loss of `STUDY_MODELS`, from top to bottom: its name for
        people, its colour, the mean over its runs and the runs' values. All
        three are the U-Net with one value for every cell, so all three bars
        have that colour.

    Raises
    ------
    SystemExit
        If the saved file has no runs for one of the three losses.
    """
    rows = []
    for name, label in STUDY_MODELS:
        if name not in saved["models"]:
            raise SystemExit(f"The saved file has no runs named {name}.")
        runs = [run[area][score] for run in saved["models"][name]]
        rows.append((label, BLUE, statistics.mean(runs), runs))
    return rows


def study_marks(saved: dict) -> dict[tuple[str, str], float]:
    """Give the true values that the chart of the loss study marks.

    Parameters
    ----------
    saved : dict
        The content of ``runs/loss_study.json``. Under ``saved["fixed"]["truth"]``
        is the true share of wet days over each area.

    Returns
    -------
    dict
        The true share of wet days, by ``("wet_share", area)``. It is the one
        score of the table that has a true value to set the bars beside.
    """
    truth = saved["fixed"]["truth"]
    return {("wet_share", area): truth[area]["wet_share"] for area, _ in AREAS}


def scale_ends(panels: list[list[tuple[str, str, float, list[float]]]]) -> tuple[float, float]:
    """Give the two ends of the scale that the panels of one score share.

    Parameters
    ----------
    panels : list of list of tuple
        The rows of each of the score's panels, from `panel_rows`.

    Returns
    -------
    tuple of float
        The scale's lower and upper end. The scale holds zero, where every
        bar starts, and every run. Beyond the furthest value on a side there
        is room for the number written after a bar: a sixth of the distance
        between the lowest and the highest thing drawn. A side on which
        nothing is drawn ends at zero.

    Examples
    --------
    >>> scale_ends([[("a", "#000000", 2.0, [1.0, 3.0])]])
    (0, 3.48)
    >>> scale_ends([[("a", "#000000", -2.0, [-3.0, -1.0])]])
    (-3.48, 0)
    """
    # Everything drawn: each row's mean and its runs.
    drawn = [value for rows in panels for _, _, mean, runs in rows for value in [mean, *runs]]
    lowest, highest = min(0.0, *drawn), max(0.0, *drawn)

    # Room for a number, on each side that has a bar.
    room = (highest - lowest) * 0.16
    return (lowest - room if lowest < 0 else 0), (highest + room if highest > 0 else 0)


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

    # The whiskers: a line from the lowest value to the box and one from the
    # box to the highest value, each with a short stroke at its outer end.
    ax.hlines([y, y], [lowest, third], [first, highest], color=INK, lw=1.0, zorder=3)
    ax.vlines([lowest, highest], y - half * 0.55, y + half * 0.55, color=INK, lw=1.0, zorder=3)

    # The box: from the first quartile to the third, so that it holds the
    # middle half of the values. It is an outline only, so that the end of
    # the bar under it can be seen.
    ax.add_patch(
        Rectangle(
            (first, y - half),
            third - first,
            2 * half,
            facecolor="none",
            edgecolor=INK,
            lw=1.0,
            zorder=4,
        )
    )

    # The median: a heavier line across the box.
    ax.vlines(median, y - half, y + half, color=INK, lw=1.8, zorder=5)


def draw_panel(
    ax,
    rows: list[tuple[str, str, float, list[float]]],
    ends: tuple[float, float],
    places: int,
    signed: bool,
    names: bool,
) -> None:
    """Draw one score over one area: a bar for each model, and a box plot of its runs.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The panel.
    rows : list of tuple
        The models from top to bottom, from `panel_rows`.
    ends : tuple of float
        The two ends of the scale, from `scale_ends`.
    places : int
        The decimal places of the number at a bar's end.
    signed : bool
        Whether a positive number is written with a plus sign.
    names : bool
        Write the models' names to the left of the panel.
    """
    # Where each row sits, counted in rows from the top. Models of another
    # colour are another kind of model, and are set a little apart.
    places_y, y = [], 0.0
    for k, (_, colour, _, _) in enumerate(rows):
        if k > 0 and colour != rows[k - 1][1]:
            y += 0.3
        places_y.append(y)
        y += 1.0

    low, high = ends
    span = high - low
    for y, (_, colour, mean, runs) in zip(places_y, rows, strict=True):
        # A bar from zero to the mean of the runs.
        ax.barh(y, mean, height=THICKNESS, color=colour, zorder=2)

        # The spread over the runs, as a box-and-whisker plot over the bar's
        # end. A model with one value has none.
        if len(runs) > 1:
            draw_box(ax, y, five_numbers(runs), BOX_HALF)

        # The number of the table, written beyond the bar and its whiskers:
        # to the right of a bar that points right, and to the left of one
        # that points left.
        text = show(mean, places, signed)
        if mean >= 0:
            ax.text(max(mean, *runs) + span * 0.015, y, text, va="center", ha="left", zorder=6)
        else:
            ax.text(min(mean, *runs) - span * 0.015, y, text, va="center", ha="right", zorder=6)

    # The first row at the top. No frame and no tick marks: light lines down
    # the panel carry the scale, and the numbers under it name them.
    ax.set_xlim(low, high)
    ax.set_ylim(places_y[-1] + 0.6, -0.6)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=INK_2, labelsize=SMALL)
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # A darker line at zero, where every bar starts.
    ax.axvline(0, color=INK_2, lw=0.8, zorder=1)

    # The models' names beside the bars.
    if names:
        ax.set_yticks(places_y, [label for label, _, _, _ in rows], color=INK, fontsize=TEXT)


def draw_key(ax, bar_words: str, direction_words: str) -> None:
    """Draw the key: a sample of a bar with its box, and how to read the scores.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        An empty panel. Its frame and scales are removed, and it is used as a
        sheet that is 1 wide and 1 high.
    bar_words : str
        What a bar and its number stand for, on two lines.
    direction_words : str
        Which way each score is better, on up to three lines.
    """
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # The samples are drawn between x = 0 and x = 0.13, and the words start at
    # x = 0.17. Each entry is given by the height of its middle.
    left, right, words = 0.0, 0.13, 0.17
    width = right - left

    # A bar: the number of the table.
    y = 0.9
    ax.add_patch(Rectangle((left, y - 0.04), width * 0.75, 0.08, color=BLUE, lw=0))
    ax.text(words, y, bar_words, va="center", fontsize=SMALL)

    # A bar with a box-and-whisker plot over its end: the spread over the runs.
    y = 0.56
    ax.add_patch(Rectangle((left, y - 0.04), width * 0.62, 0.08, color=BLUE, lw=0))
    sample = (
        left + 0.3 * width,
        left + 0.5 * width,
        left + 0.64 * width,
        left + 0.8 * width,
        left + 1.0 * width,
    )
    draw_box(ax, y, sample, 0.055)
    ax.text(
        words,
        y,
        "Box: the middle half of the runs, with a line\n"
        "at their median. Whiskers: the lowest and the\n"
        "highest run. Where no box can be seen, the\n"
        "runs differ by less than its lines are wide.",
        va="center",
        fontsize=SMALL,
    )

    # How to read the scores.
    ax.text(left, 0.14, direction_words, va="center", fontsize=SMALL, color=INK_2)


def draw_rows(
    out_path: Path,
    rows: list[tuple],
    rows_of,
    left: float,
    key_words: tuple[str, str],
    marks: dict[tuple[str, str], float] | None = None,
    title_left: float | None = None,
) -> None:
    """Draw a chart with a row of panels for each score, and the key.

    Parameters
    ----------
    out_path : pathlib.Path
        Where to write the PNG file.
    rows : list of tuple
        The scores from top to bottom, as `ROWS` and `STUDY_ROWS` give them.
        The last must exist for the whole area only: its second place holds
        the key.
    rows_of : callable
        Given a score's name and an area, the rows of that panel, as
        `panel_rows` gives them.
    left : float
        The room on the left for the rows' names, in inches.
    key_words : tuple of str
        The two texts of the key that differ between charts, for `draw_key`.
    marks : dict or None, default None
        True values to mark with a dashed line, by ``(score, area)``.
    title_left : float or None, default None
        Where a score's title starts, in inches from the left edge of the
        figure. ``None``: at the left edge of the left panel. A chart with
        long names on the left has narrow panels, and its titles start
        further left to stay clear of the area's name.
    """
    marks = marks or {}

    # All lengths in inches. Two panels in a row: the whole area and land
    # only. Between the two panels is a gap, under each panel room for the
    # numbers of its scale and over each room for its title. `between` is the
    # space from one row's numbers to the next row's title, and `edge` the
    # space above the first row and below the last.
    gap, right, foot, head, between, edge = 0.42, 0.24, 0.3, 0.36, 0.12, 0.04
    panel_w = (WIDTH - left - gap - right) / 2

    # A panel's height follows from its number of bars: each bar's row, the
    # gaps between kinds of model, and the room over the first and under the
    # last are counted in rows, and a panel of five bars of three kinds (5.8
    # rows) is 1.3 inches high. The key needs that height. Where the panels
    # are lower, the key reaches further down, and the figure is that much
    # higher.
    first = rows_of(rows[0][0], rows[0][4][0])
    kinds = len({colour for _, colour, _, _ in first})
    panel_h = (len(first) - 1 + 0.3 * (kinds - 1) + 1.2) * 1.3 / 5.8
    extra = max(0.0, 1.3 - panel_h)
    height = 2 * edge + len(rows) * (head + panel_h + foot) + (len(rows) - 1) * between + extra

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

        for k, (score, title, places, signed, areas) in enumerate(rows):
            # The bottom of this row's panels, counted up from the foot of the figure.
            y = height - edge - (k + 1) * (head + panel_h) - k * (foot + between)

            # The panels of this score share one scale.
            panels = [rows_of(score, area) for area in areas]
            ends = scale_ends(panels)

            for column, (area, area_name) in enumerate(AREAS):
                x = left + column * (panel_w + gap)

                # A score that exists for the whole area only leaves the
                # second place free. The last row's free place holds the key,
                # which also takes the room under the panel.
                if area not in areas:
                    draw_key(
                        fig.add_axes(
                            (
                                x / WIDTH,
                                (y - foot - extra) / height,
                                panel_w / WIDTH,
                                (panel_h + foot + extra) / height,
                            )
                        ),
                        *key_words,
                    )
                    continue
                ax = fig.add_axes((x / WIDTH, y / height, panel_w / WIDTH, panel_h / height))

                # The models' names are written beside the left panel. The
                # score's title is over the left panel, and each panel's area
                # is named at its top right corner.
                draw_panel(ax, panels[column], ends, places, signed, names=column == 0)
                if column == 0 and title_left is None:
                    ax.set_title(title, loc="left", fontsize=HEADING, fontweight="bold", pad=7)
                elif column == 0 and title_left is not None:
                    # The same height over the panel, further left: 72 points
                    # are an inch.
                    ax.annotate(
                        title,
                        (0, 1),
                        xycoords="axes fraction",
                        xytext=((title_left - left) * 72, 7),
                        textcoords="offset points",
                        fontsize=HEADING,
                        fontweight="bold",
                        va="baseline",
                    )
                ax.set_title(area_name, loc="right", fontsize=SMALL + 0.5, color=INK_2, pad=7)

                # A true value, as a dashed line down the panel with its name
                # over it.
                if (score, area) in marks:
                    truth = marks[(score, area)]
                    ax.axvline(truth, color=INK, lw=1.1, dashes=(4, 3), zorder=6)
                    ax.annotate(
                        "truth",
                        (truth, ax.get_ylim()[1]),
                        xytext=(0, 3),
                        textcoords="offset points",
                        fontsize=SMALL,
                        ha="center",
                        va="bottom",
                    )

        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)


def draw_figure(out_path: Path, summary: dict) -> None:
    """Draw the chart of the short table: a row of panels for each of its scores.

    Parameters
    ----------
    out_path : pathlib.Path
        Where to write the PNG file.
    summary : dict
        The content of ``runs/summary_test_hist.json``.
    """
    key_words = (
        "Bar and number: the value in the table. For a\nnetwork it is the mean of its 10 runs.",
        "Lower is better for CRPS, MAE, RMSE and RALSD,\n"
        "and higher for the skill. A bias is better the closer\n"
        "it is to zero.",
    )
    draw_rows(out_path, ROWS, lambda score, area: panel_rows(summary, score, area), 2.5, key_words)


def draw_loss_study(out_path: Path, saved: dict) -> None:
    """Draw the chart of the loss study: a row of panels for each score of its table.

    Parameters
    ----------
    out_path : pathlib.Path
        Where to write the PNG file.
    saved : dict
        The content of ``runs/loss_study.json``.
    """
    key_words = (
        "Bar and number: the mean of the runs\ntrained with that loss, as in the table.",
        "Lower is better for MAE, RMSE, the Wasserstein\n"
        "distance and RALSD. A bias is better nearer zero,\n"
        "and the share of wet days nearer the truth.",
    )
    draw_rows(
        out_path,
        STUDY_ROWS,
        lambda score, area: study_rows(saved, score, area),
        3.05,
        key_words,
        study_marks(saved),
        title_left=0.12,
    )


def main() -> None:
    """Draw the two charts from the saved files, as asked on the command line."""
    parser = argparse.ArgumentParser(
        description="Draw the short table of test-year scores and the loss study's table."
    )
    parser.add_argument("--summary", type=Path, default=Path("runs/summary_test_hist.json"))
    parser.add_argument("--study", type=Path, default=Path("runs/loss_study.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    draw_figure(args.out_dir / "scores.png", json.loads(args.summary.read_text()))
    print(f"wrote {args.out_dir / 'scores.png'}")
    draw_loss_study(args.out_dir / "loss_study.png", json.loads(args.study.read_text()))
    print(f"wrote {args.out_dir / 'loss_study.png'}")


if __name__ == "__main__":
    main()
