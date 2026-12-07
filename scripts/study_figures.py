"""Draw the charts of the side studies: training curves, timing, draws, and settings.

These figures are written, as PNG files:

- ``training_curves.png``: the early-stopping loss of each of the 40 final
  runs against the epoch, a panel for each network, with a dot at each run's
  lowest loss. Read from the runs' training records, ``runs/<run>/history.csv``.
- ``timing.png``: the seconds one epoch takes on the processor and on the
  graphics card, for the two architectures, at the batch size used for
  training. Read from the tables of ``docs/timing.md``, which
  ``scripts/time_training.py`` writes.
- ``crps_draws.png``: how far the CRPS estimated from random draws is too
  high, and how much it changes with the seed of the draws, against the
  number of draws; beside them, how much the score changes when the network
  is trained again. Read from ``runs/sweeps/crps_draws.json``, which
  ``scripts/draws_study.py`` writes.
- ``sweep_<name>.png``, one for each comparison of training settings: the
  lowest early-stopping loss of every run, a row for each setting, with the
  mean of the setting's runs. Read from ``runs/sweeps/<name>.json``, which
  ``scripts/settings_sweep.py`` writes.

Nothing is trained and nothing is scored: every value drawn is a saved one.

Usage:
    uv run python scripts/study_figures.py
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

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

# The four networks, in the order of the short table's columns: the name of
# each one's runs, and its name for people. They are those of
# `scripts/short_table.py` (a test checks this).
NETWORKS = [
    ("deepesd-mse-p15", "DeepESD"),
    ("unet-mse", "U-Net"),
    ("deepesd-bg", "Bernoulli-gamma DeepESD"),
    ("unet-bg", "Bernoulli-gamma U-Net"),
]

# The inks and the colours of the README's charts (`scripts/readme_figures.py`;
# a test checks that they agree): text, secondary text, and the three colours
# of the models.
INK, INK_2 = "#191919", "#666666"
GREY, BLUE, ORANGE = "#9a9a9a", "#257de0", "#f47230"

# Grid lines.
GRID = "#e3e3e3"

# What each network is trained to make small, and the colour of its lines:
# blue for a network that gives one value for every cell, orange for one that
# gives a distribution.
LOSSES = {
    "deepesd-mse-p15": ("squared error, mm²", BLUE),
    "unet-mse": ("squared error, mm²", BLUE),
    "deepesd-bg": ("negative log-likelihood", ORANGE),
    "unet-bg": ("negative log-likelihood", ORANGE),
}

# The figures are 11 inches wide and saved at 160 dots per inch, like the
# README's figures.
WIDTH, DPI = 11.0, 160

# Text sizes in points: panel titles, the text of the rows, and small notes.
HEADING, TEXT, SMALL = 12.0, 11.5, 10.0

# The two architectures of the timing page, by their names there, and the two
# devices in the order of the chart's rows.
ARCHITECTURES = [("deepesd", "DeepESD"), ("unet", "U-Net")]
DEVICES = ["Processor", "Graphics card"]

# The batch size the final runs were trained with (a test checks this against
# a run's saved settings). The timing chart shows this batch size.
TRAINING_BATCH = 32

# The two areas of the chart of the draws: the name in the saved file and the
# name for people.
AREAS = [("domain", "Whole area"), ("land", "Land only")]


# The comparisons of training settings: the name of each one's saved file
# under ``runs/sweeps/``, without ``.json``, and the page that holds its tables.
SWEEPS = [
    ("unet", "docs/unet_sweep.md"),
    ("deepesd", "docs/unet_sweep.md"),
    ("unet_bg", "docs/unet_bg_sweep.md"),
    ("deepesd_bg", "docs/deepesd_bg_sweep.md"),
    ("unet_mae", "docs/loss_study_mae_sweep.md"),
    ("unet_logmse", "docs/loss_study_logmse_sweep.md"),
]

# How a comparison's page names its network: the architecture, and what is
# added for a kind of output other than squared error. Then the decimal places
# of each kind of loss, and the output spread below which a run counts as
# dead: it gives the same map every day. All four are those of
# `scripts/settings_sweep.py` (a test checks the names and the decimal places).
MODEL_NAMES = {"deepesd": "DeepESD", "unet": "U-Net"}
KIND_TITLES = {
    "mae": "absolute error",
    "logmse": "squared error on log(1 + rain)",
    "bg": "Bernoulli-gamma",
}
LOSS_DIGITS = {"mse": 2, "mae": 4, "logmse": 4, "bg": 4}
DEAD_SPREAD = 0.01

# What the early-stopping loss of each kind is, for the label of a chart's scale.
LOSS_UNITS = {
    "mse": "squared error, mm²",
    "mae": "absolute error, mm/day",
    "logmse": "squared error on log(1 + rain)",
    "bg": "negative log-likelihood",
}


def apply_style() -> None:
    """Set the text and background settings that the figures share.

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


def plain_panel(ax) -> None:
    """Take the frame and the tick marks off a panel, and give it light grid lines.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The panel.
    """
    ax.grid(color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=INK_2, labelsize=SMALL)
    for spine in ax.spines.values():
        spine.set_visible(False)


# ------------------------------------------------------------ training curves


def run_folders(runs_dir: Path, name: str) -> list[Path]:
    """Find the folders of a network's runs, in the order of their seeds.

    Parameters
    ----------
    runs_dir : pathlib.Path
        The folder that holds every run's folder.
    name : str
        The name the network's runs share, such as ``"unet-bg"``. A run's
        folder is this name followed by ``-seed`` and the seed's number.

    Returns
    -------
    list of pathlib.Path
        The folders, from the lowest seed to the highest.

    Raises
    ------
    SystemExit
        If no run of this name is found.
    """
    found = []
    for folder in runs_dir.glob(f"{name}-seed*"):
        seed = folder.name.removeprefix(f"{name}-seed")
        # A longer name that starts the same way, such as a tagged run, is not
        # one of these runs.
        if seed.isdigit():
            found.append((int(seed), folder))
    if not found:
        raise SystemExit(f"No run named {name}-seed<number> in {runs_dir}.")
    return [folder for _, folder in sorted(found)]


def read_losses(run_dir: Path) -> list[float]:
    """Read a run's early-stopping loss after each epoch from its training record.

    Parameters
    ----------
    run_dir : pathlib.Path
        The run's folder. Its ``history.csv`` has a line for each epoch, and
        the column ``val_loss`` holds the loss on the early-stopping years.

    Returns
    -------
    list of float
        The loss after epoch 1, epoch 2 and so on.
    """
    with (run_dir / "history.csv").open(newline="") as file:
        return [float(row["val_loss"]) for row in csv.DictReader(file)]


def best_epoch(losses: list[float]) -> int:
    """Give the epoch whose weights a run keeps: the first with the lowest loss.

    Parameters
    ----------
    losses : list of float
        The early-stopping loss after each epoch, from `read_losses`.

    Returns
    -------
    int
        The epoch, counted from 1.

    Examples
    --------
    >>> best_epoch([5.0, 3.0, 4.0, 3.0])
    2
    """
    return losses.index(min(losses)) + 1


def draw_training_curves(out_path: Path, runs_dir: Path) -> None:
    """Draw the early-stopping loss of every final run against the epoch.

    Parameters
    ----------
    out_path : pathlib.Path
        Where to write the PNG file.
    runs_dir : pathlib.Path
        The folder that holds every run's folder.
    """
    # Each network's runs: the loss of each epoch, run by run.
    curves = {
        name: [read_losses(folder) for folder in run_folders(runs_dir, name)]
        for name, _ in NETWORKS
    }

    # All lengths in inches. Two rows of two panels: the networks that give
    # one value on top, those that give a distribution below. On the left is
    # room for the numbers of the loss, between the panels a gap, under each
    # panel room for the epochs and over each room for its title.
    left, gap, right, foot, head, between = 0.62, 0.62, 0.18, 0.56, 0.36, 0.18
    panel_w, panel_h = (WIDTH - left - gap - right) / 2, 2.1
    height = 2 * (head + panel_h + foot) + between

    # The figure's settings, put back as they were once it is drawn.
    with plt.rc_context():
        apply_style()
        fig = plt.figure(figsize=(WIDTH, height))
        for k, (name, title) in enumerate(NETWORKS):
            row, column = divmod(k, 2)
            x = left + column * (panel_w + gap)
            y = height - (row + 1) * (head + panel_h) - row * (foot + between)
            ax = fig.add_axes((x / WIDTH, y / height, panel_w / WIDTH, panel_h / height))
            loss_name, colour = LOSSES[name]

            for losses in curves[name]:
                # One thin line for the run, and a dot at its lowest loss.
                epochs = range(1, len(losses) + 1)
                ax.plot(epochs, losses, color=colour, lw=0.9, alpha=0.65, zorder=2)
                best = best_epoch(losses)
                ax.plot(
                    best,
                    losses[best - 1],
                    marker="o",
                    ms=4.5,
                    color=INK,
                    markeredgecolor="#ffffff",
                    markeredgewidth=0.7,
                    zorder=3,
                )

            # The two panels of a row are trained with the same loss, so they
            # share its scale: from just under the lowest value of either to
            # just over the highest.
            partner = NETWORKS[row * 2 + (1 - column)][0]
            values = [v for losses in curves[name] + curves[partner] for v in losses]
            margin = (max(values) - min(values)) * 0.05
            ax.set_ylim(min(values) - margin, max(values) + margin)
            ax.set_xlim(0, max(len(losses) for losses in curves[name]) * 1.03)

            plain_panel(ax)
            ax.set_title(title, loc="left", fontsize=HEADING, fontweight="bold", pad=7)
            ax.set_title(loss_name, loc="right", fontsize=SMALL + 0.5, color=INK_2, pad=7)
            ax.set_xlabel("epoch", color=INK_2, fontsize=SMALL + 0.5)

            # What a line and a dot are, once, in the first panel.
            if k == 0:
                ax.text(
                    0.97,
                    0.9,
                    "Each line is one run.\nThe dot is its lowest loss:\nthose weights are kept.",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=SMALL,
                    color=INK_2,
                    linespacing=1.3,
                )

        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)


# --------------------------------------------------------------------- timing


def read_timing(path: Path) -> dict[tuple[str, str, int], float]:
    """Read the seconds for an epoch from the tables of the timing page.

    Parameters
    ----------
    path : pathlib.Path
        ``docs/timing.md``. It has one part for each architecture, whose
        heading ends with the architecture's name in brackets, and in each
        part a table with a row for each device and batch size.

    Returns
    -------
    dict
        The seconds for one epoch, by ``(architecture, device, batch size)``:
        for example ``("unet", "Graphics card", 32)``.
    """
    times, model = {}, ""
    for line in path.read_text().splitlines():
        # A part's heading: "# Training time: ... (unet)".
        if line.startswith("# ") and line.rstrip().endswith(")"):
            model = line.rstrip()[:-1].rsplit("(", 1)[1]
            continue

        # A row of the table: device, batch size, updates, seconds, memory.
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if line.startswith("|") and cells[0] in DEVICES:
            times[(model, cells[0], int(cells[1]))] = float(cells[3])
    return times


def draw_timing(out_path: Path, times: dict[tuple[str, str, int], float]) -> None:
    """Draw the seconds for an epoch on the two devices, a panel for each architecture.

    Parameters
    ----------
    out_path : pathlib.Path
        Where to write the PNG file.
    times : dict
        The seconds for one epoch, from `read_timing`.
    """
    # All lengths in inches: the room on the left for the devices' names, the
    # gap between the two panels, and the room under them (the axis and its
    # label) and over them (the architecture's name).
    height, left, gap, right, foot, head = 1.98, 1.5, 0.5, 0.2, 0.66, 0.36
    panel_w, panel_h = (WIDTH - left - gap - right) / 2, height - foot - head

    # The figure's settings, put back as they were once it is drawn.
    with plt.rc_context():
        apply_style()
        fig = plt.figure(figsize=(WIDTH, height))
        for k, (model, title) in enumerate(ARCHITECTURES):
            x = left + k * (panel_w + gap)
            ax = fig.add_axes((x / WIDTH, foot / height, panel_w / WIDTH, panel_h / height))

            # A bar for each device, with its seconds at its end. Each panel
            # has its own scale: the two architectures differ too much in
            # time to share one.
            seconds = [times[(model, device, TRAINING_BATCH)] for device in DEVICES]
            longest = max(seconds)
            for row, value in enumerate(seconds):
                ax.barh(row, value, height=0.5, color=GREY, zorder=2)
                ax.text(value + longest * 0.02, row, f"{value:.2f} s", va="center")
            ax.set_xlim(0, longest * 1.2)
            ax.set_ylim(len(DEVICES) - 0.45, -0.55)

            plain_panel(ax)
            ax.grid(axis="y", visible=False)
            ax.xaxis.set_major_locator(plt.MaxNLocator(5))
            ax.set_yticks([])
            ax.set_title(title, loc="left", fontsize=HEADING, fontweight="bold", pad=7)
            ax.set_xlabel("Seconds for one epoch", color=INK_2, fontsize=SMALL + 0.5)

            # The devices' names are written once, beside the left panel.
            if k == 0:
                ax.set_yticks(range(len(DEVICES)), DEVICES, color=INK, fontsize=TEXT)

        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)


# ------------------------------------------------------------ number of draws


def seed_points(saved: dict, area: str) -> list[tuple[int, float, float]]:
    """Give the first run's error and noise for each number of draws.

    Parameters
    ----------
    saved : dict
        The content of ``runs/sweeps/crps_draws.json``. Under ``"by_seed"`` is
        a list with one entry for each number of draws and seed of the draws:
        ``entry[area]["crps"]`` is the estimate and ``entry[area]["gap"]`` how
        much higher it is than the fair estimate.
    area : {"domain", "land"}
        The area the CRPS is averaged over.

    Returns
    -------
    list of tuple
        For each number of draws, from the fewest to the most: the number,
        the mean over the seeds of how much too high the estimate is, and the
        standard deviation of the estimate over the seeds (in its sample
        form, as ``scripts/draws_study.py`` computes it). All in mm/day.
    """
    by_number: dict[int, list[dict]] = {}
    for entry in saved["by_seed"]:
        by_number.setdefault(entry["n_draws"], []).append(entry[area])
    return [
        (
            n,
            statistics.fmean(e["gap"] for e in entries),
            statistics.stdev(e["crps"] for e in entries),
        )
        for n, entries in sorted(by_number.items())
    ]


def run_points(saved: dict, area: str) -> list[tuple[int, float]]:
    """Give the spread of the estimate between training runs for each number of draws.

    Parameters
    ----------
    saved : dict
        The content of ``runs/sweeps/crps_draws.json``. Under ``"by_run"`` is,
        for each training run, a list of entries like those of ``"by_seed"``.
    area : {"domain", "land"}
        The area the CRPS is averaged over.

    Returns
    -------
    list of tuple
        For each number of draws that every run was scored with, from the
        fewest to the most: the number, and the standard deviation over the
        runs of the estimate made with the first seed of the draws, in mm/day.
    """
    # Each run's estimate with the first seed, by number of draws.
    estimates = [
        {entry["n_draws"]: entry[area]["crps"] for entry in entries if entry["seed"] == 0}
        for entries in saved["by_run"].values()
    ]

    # The numbers of draws that every run has.
    shared = set.intersection(*(set(run) for run in estimates))
    return [(n, statistics.stdev(run[n] for run in estimates)) for n in sorted(shared)]


def plain_number(value: float, _position: int = 0) -> str:
    """Write a number of a logarithmic scale without an exponent.

    Parameters
    ----------
    value : float
        The number, such as 0.001 or 1000.
    _position : int, default 0
        The tick's place, which matplotlib passes and which is not used.

    Returns
    -------
    str
        The number in full, with no zeros after its last digit.

    Examples
    --------
    >>> plain_number(0.001)
    '0.001'
    >>> plain_number(1000.0)
    '1000'
    """
    return f"{value:.6f}".rstrip("0").rstrip(".")


def draw_draws(out_path: Path, saved: dict) -> None:
    """Draw the two errors of the estimated CRPS against the number of draws.

    Both scales are logarithmic: each step along a scale is a multiplication.
    The error in one direction falls by half each time the number of draws
    doubles, which on such scales is a straight line.

    Parameters
    ----------
    out_path : pathlib.Path
        Where to write the PNG file.
    saved : dict
        The content of ``runs/sweeps/crps_draws.json``.
    """
    # All lengths in inches: the room on the left for the numbers of the
    # scale, the gap between the two panels, and the room under them (the
    # axis and its label) and over them (the area's name).
    height, left, gap, right, foot, head = 3.9, 0.95, 0.9, 0.25, 0.66, 0.36
    panel_w, panel_h = (WIDTH - left - gap - right) / 2, height - foot - head

    # The figure's settings, put back as they were once it is drawn.
    with plt.rc_context():
        apply_style()
        fig = plt.figure(figsize=(WIDTH, height))
        for k, (area, area_name) in enumerate(AREAS):
            x = left + k * (panel_w + gap)
            ax = fig.add_axes((x / WIDTH, foot / height, panel_w / WIDTH, panel_h / height))
            seeds, runs = seed_points(saved, area), run_points(saved, area)
            numbers = [n for n, _, _ in seeds]

            # How much too high the estimate is, and its noise between seeds.
            errors, noise = [e for _, e, _ in seeds], [s for _, _, s in seeds]
            ax.plot(numbers, errors, color=ORANGE, lw=2, marker="o", ms=6, zorder=3)
            ax.plot(numbers, noise, color=GREY, lw=2, marker="o", ms=6, zorder=3)

            # The spread between training runs, which the errors are set beside.
            run_numbers, spread = [n for n, _ in runs], [s for _, s in runs]
            ax.plot(run_numbers, spread, color=INK_2, lw=1.4, dashes=(4, 3), zorder=2)

            # Each line is named beside it: the first two at their first
            # point, the dashed one at its last.
            for words, point, shift in (
                ("the estimate is too high by", (numbers[0], errors[0]), (9, 3)),
                ("noise between seeds of the draws", (numbers[0], noise[0]), (9, 7)),
            ):
                ax.annotate(words, point, xytext=shift, textcoords="offset points", fontsize=SMALL)
            ax.annotate(
                "spread between runs",
                (run_numbers[-1], spread[-1]),
                xytext=(0, 6),
                textcoords="offset points",
                fontsize=SMALL,
                ha="right",
                color=INK_2,
            )

            # Logarithmic scales, with a tick at each number of draws that was tried.
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(numbers[0] * 0.8, numbers[-1] * 1.25)
            ax.set_ylim(0.00001, 1)
            ax.xaxis.set_major_locator(FixedLocator(numbers))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(FuncFormatter(plain_number))
            ax.yaxis.set_major_formatter(FuncFormatter(plain_number))

            plain_panel(ax)
            ax.set_title(area_name, loc="left", fontsize=HEADING, fontweight="bold", pad=7)
            ax.set_xlabel("Number of draws", color=INK_2, fontsize=SMALL + 0.5)
            ax.set_ylabel("mm/day", color=INK_2, fontsize=SMALL + 0.5)

        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)


# ---------------------------------------------------- comparisons of settings


def sweep_title(results: dict) -> str:
    """Name a comparison's network as its page names it.

    Parameters
    ----------
    results : dict
        The content of a file under ``runs/sweeps/``. ``model`` holds the
        architecture's name and ``kind`` what the network outputs; a file
        without ``kind`` is of kind ``"mse"``.

    Returns
    -------
    str
        The architecture's plain name, with its kind of output or its loss
        if that is not squared error.

    Examples
    --------
    >>> sweep_title({"model": "unet"})
    'U-Net'
    >>> sweep_title({"model": "deepesd", "kind": "bg"})
    'DeepESD, Bernoulli-gamma'
    """
    name = MODEL_NAMES[results["model"]]
    kind = results.get("kind", "mse")
    return f"{name}, {KIND_TITLES[kind]}" if kind in KIND_TITLES else name


def setting_words(lr: float, patience: int) -> str:
    """Write a setting as the name of a chart's row.

    Parameters
    ----------
    lr : float
        The learning rate.
    patience : int
        The number of epochs without a new lowest loss after which training stops.

    Returns
    -------
    str
        The learning rate as the page's tables write it, and the patience.

    Examples
    --------
    >>> setting_words(0.0003, 15)
    '3e-04, patience 15'
    """
    return f"{lr:.0e}, patience {patience}"


def sweep_rows(results: dict) -> list[tuple[float, int, float, list[tuple[float, bool]]]]:
    """Give a comparison's settings, each with its runs' lowest losses and their mean.

    Parameters
    ----------
    results : dict
        The content of a file under ``runs/sweeps/``. ``results["runs"]`` has
        an entry for each run, with its learning rate ``lr``, its
        ``patience``, its lowest early-stopping loss ``best_val`` and
        ``spread_between_days``: how much its predicted rainfall varies from
        day to day, in mm.

    Returns
    -------
    list of tuple
        For each setting, by learning rate and then by patience, as in the
        page's table: the learning rate, the patience, the mean of its runs'
        lowest losses, and for each run its lowest loss and whether it is
        dead. A run whose loss stopped being a finite number is left out,
        as the table leaves it out of its mean.
    """
    groups: dict[tuple[float, int], list[tuple[float, bool]]] = {}
    for run in results["runs"]:
        if run.get("failed", False):
            continue
        dead = run["spread_between_days"] < DEAD_SPREAD
        groups.setdefault((run["lr"], run["patience"]), []).append((run["best_val"], dead))
    return [
        (lr, patience, statistics.fmean(loss for loss, _ in runs), runs)
        for (lr, patience), runs in sorted(groups.items())
    ]


def draw_sweep(out_path: Path, results: dict) -> None:
    """Draw a comparison of settings: every run's lowest loss, a row for each setting.

    Parameters
    ----------
    out_path : pathlib.Path
        Where to write the PNG file.
    results : dict
        The content of a file under ``runs/sweeps/``.
    """
    rows = sweep_rows(results)
    kind = results.get("kind", "mse")
    digits = LOSS_DIGITS[kind]

    # Blue for a network that gives one value for every cell, orange for one
    # that gives a distribution.
    colour = ORANGE if kind == "bg" else BLUE

    # The height of each row's middle, counted down from the top in rows.
    # Where a learning rate was run with several patience values, a little
    # more room is left before the next learning rate, so that the rows of
    # one learning rate read as a group.
    grouped = len({lr for lr, _, _, _ in rows}) < len(rows)
    places, place = [], 0.0
    for k, (lr, _, _, _) in enumerate(rows):
        if k and grouped and lr != rows[k - 1][0]:
            place += 0.4
        places.append(place)
        place += 1.0

    # All lengths in inches: the room on the left for the settings, on the
    # right for the means, under the panel for the scale and its label, and
    # over it for the title and, on a line of its own under the title, the
    # key. A row is 0.3 inches high.
    left, right, foot, head = 2.3, 1.2, 0.66, 0.68
    panel_w, panel_h = WIDTH - left - right, (places[-1] + 1.0) * 0.3
    height = head + panel_h + foot

    # The figure's settings, put back as they were once it is drawn.
    with plt.rc_context():
        apply_style()
        fig = plt.figure(figsize=(WIDTH, height))
        ax = fig.add_axes((left / WIDTH, foot / height, panel_w / WIDTH, panel_h / height))

        any_dead = False
        for y, (_, _, mean, runs) in zip(places, rows, strict=True):
            # A dot for each run that responds to its inputs, with a white
            # edge so that dots that overlap stay apart; a cross for each
            # dead run.
            alive = [loss for loss, dead in runs if not dead]
            gone = [loss for loss, dead in runs if dead]
            ax.plot(
                alive,
                [y] * len(alive),
                "o",
                color=colour,
                ms=8,
                mec="#ffffff",
                mew=1.0,
                alpha=0.85,
                zorder=3,
                clip_on=False,
            )
            ax.plot(gone, [y] * len(gone), "x", color=INK_2, ms=7, mew=1.7, zorder=3)
            any_dead = any_dead or bool(gone)

            # Dead runs all end at nearly the same loss, so their crosses lie
            # on each other: their number is written beside them.
            if gone:
                ax.annotate(
                    f"{len(gone)} run{'s' if len(gone) > 1 else ''}",
                    (min(gone), y),
                    xytext=(-9, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=SMALL,
                    color=INK_2,
                )

            # The mean of the setting's runs: a line across the row, and the
            # number at the right of the panel, as the page's table writes it.
            ax.plot([mean, mean], [y - 0.36, y + 0.36], color=INK, lw=1.8, zorder=4)
            ax.text(
                1.025,
                y,
                f"{mean:.{digits}f}",
                transform=ax.get_yaxis_transform(),
                va="center",
            )

        # The scale holds every run, with a little room at both ends.
        losses = [loss for _, _, _, runs in rows for loss, _ in runs]
        room = (max(losses) - min(losses)) * 0.05
        ax.set_xlim(min(losses) - room, max(losses) + room)
        ax.set_ylim(places[-1] + 0.5, -0.5)

        plain_panel(ax)
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_locator(plt.MaxNLocator(6))
        ax.set_yticks(
            places,
            [setting_words(lr, patience) for lr, patience, _, _ in rows],
            color=INK,
            fontsize=TEXT,
        )
        ax.set_xlabel(
            f"Lowest early-stopping loss of each run ({LOSS_UNITS[kind]})",
            color=INK_2,
            fontsize=SMALL + 0.5,
        )
        ax.set_title(sweep_title(results), loc="left", fontsize=HEADING, fontweight="bold", pad=27)

        # The word over the column of numbers.
        ax.text(
            1.025, 1.0, "mean", transform=ax.transAxes, va="bottom", color=INK_2, fontsize=SMALL
        )

        # The key, over the left of the panel and under the title: a dot, the
        # line of the mean, and a cross where the comparison has a dead run.
        marks = [
            Line2D([], [], marker="o", ls="", color=colour, ms=8, mec="#ffffff", mew=1.0),
            Line2D([], [], marker="|", ls="", color=INK, ms=13, mew=1.8),
        ]
        words = ["one run", "mean of the setting's runs"]
        if any_dead:
            marks.append(Line2D([], [], marker="x", ls="", color=INK_2, ms=7, mew=1.7))
            words.append("a run that gives the same map every day")
        ax.legend(
            marks,
            words,
            loc="lower left",
            bbox_to_anchor=(-0.008, 1.0),
            ncols=len(marks),
            frameon=False,
            fontsize=SMALL,
            labelcolor=INK_2,
            handletextpad=0.3,
            columnspacing=1.4,
            borderaxespad=0.1,
            borderpad=0.0,
        )

        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)


def main() -> None:
    """Draw the charts from the saved files, as asked on the command line."""
    parser = argparse.ArgumentParser(description="Draw the charts of the side studies.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--timing", type=Path, default=Path("docs/timing.md"))
    parser.add_argument("--draws", type=Path, default=Path("runs/sweeps/crps_draws.json"))
    parser.add_argument("--sweeps-dir", type=Path, default=Path("runs/sweeps"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    draw_training_curves(args.out_dir / "training_curves.png", args.runs_dir)
    print(f"wrote {args.out_dir / 'training_curves.png'}")
    draw_timing(args.out_dir / "timing.png", read_timing(args.timing))
    print(f"wrote {args.out_dir / 'timing.png'}")
    draw_draws(args.out_dir / "crps_draws.png", json.loads(args.draws.read_text()))
    print(f"wrote {args.out_dir / 'crps_draws.png'}")
    for stem, _ in SWEEPS:
        out = args.out_dir / f"sweep_{stem}.png"
        draw_sweep(out, json.loads((args.sweeps_dir / f"{stem}.json").read_text()))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
