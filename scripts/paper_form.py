"""Put the final models' test-year scores in the form of the paper's scorecards.

The benchmark paper (Rampal et al., 2026, arXiv 2606.29172) shows one number
for each model, region and score in its scorecards. For four of the scores
that number is a root mean square over the grid cells of a map: the map of
each cell's root-mean-square error, and the maps of the bias of mean rainfall,
of the wet-day intensity (SDII) and of the yearly maximum (Rx1day). The main
tables of this project reduce the same maps in another way (the mean over
cells of the RMSE map, and the mean of the biases with their signs or of their
absolute values), so the two sets of numbers cannot be put side by side as
they are.

This script computes the paper's form from predictions that are already saved.
No network is run and no setting depends on the result. For each final run it
reads the saved predictions for 1981 to 2000, builds the maps with the
benchmark's own functions (copied into ``nzrain.benchmark``), reduces them as
described above, and takes the RALSD, which is already one number, from the
run's saved scores. It also reads the paper's New Zealand scores from
``docs/paper_nz_scores.csv`` and prints one Markdown table that holds both.

The reductions were rebuilt from the paper's Table 3 and from reading what the
paper's public evaluation scripts do. None of that code is used here.

Usage::

    uv run python scripts/paper_form.py --runs runs/deepesd-mse-p15-seed? \
        runs/unet-mse-seed? runs/deepesd-bg-seed? runs/unet-bg-lr3e4-seed? \
        --extra-runs runs/unet-bg-lr1e3-seed?

Runs given after ``--extra-runs`` are scored and saved like the others and are
left out of the printed table.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import torch

from nzrain.benchmark import diagnostics, indices
from nzrain.climatology import fit_climatology
from nzrain.data import load_period, load_training_split
from nzrain.evaluate import _as_dataset, _bias_map
from nzrain.runs import git_commit

# The five scores, in the order of the table's columns. The names are the
# column names of the file of the paper's scores.
SCORES = ("rmse", "mean", "sdii", "rx1day", "ralsd")

# The heading of each score's column in the table.
TITLES = {
    "rmse": "RMSE",
    "mean": "Mean rainfall",
    "sdii": "SDII",
    "rx1day": "Rx1day",
    "ralsd": "RALSD",
}

# How many decimal places to print for this project's values of each score.
DIGITS = {"rmse": 3, "mean": 3, "sdii": 3, "rx1day": 2, "ralsd": 1}

# The paper's entries that are closest in design to this project's networks,
# by the names printed in its figure: DeepESD with the layers used here,
# DeepESD trained with a Bernoulli-gamma loss, and a U-Net with a
# Bernoulli-gamma output.
CLOSEST = ("DeepESD-IFCAv1", "DeepESD_IDL", "ParamUNET")


def root_mean_square(field: np.ndarray) -> float:
    """Reduce a map to one number: the root of the mean of its squared values.

    Parameters
    ----------
    field : numpy.ndarray, shape (H, W)
        One value per grid cell. Cells without a value hold NaN.

    Returns
    -------
    float
        The root mean square over the cells that hold a value.
    """
    # Keep the cells that hold a number. A cell holds NaN when a score cannot
    # be computed there: the wet-day intensity where a dataset has no wet day.
    values = field[np.isfinite(field)]

    # Square, average over the cells, and take the root.
    return float(np.sqrt(np.mean(values**2)))


def paper_form_scores(pred: np.ndarray, truth: np.ndarray, time: np.ndarray) -> dict[str, float]:
    """Compute four scores in the form of the paper's scorecards.

    Each score starts from a map with one value per cell, built with the
    benchmark's functions exactly as for this project's main tables. The map
    is then reduced by a root mean square over the cells.

    Parameters
    ----------
    pred : numpy.ndarray, shape (T, H, W)
        Predicted rainfall in mm/day: one value per day and cell.
    truth : numpy.ndarray, shape (T, H, W)
        The rainfall that fell, in mm/day.
    time : numpy.ndarray of cftime dates, shape (T,)
        The date of each day. The yearly maximum needs the years.

    Returns
    -------
    dict
        ``"rmse"``: the root of the mean squared error over all days and cells
        together, in mm/day. ``"mean"``, ``"sdii"`` and ``"rx1day"``: the root
        mean square over cells of the bias of mean rainfall (mm/day), of the
        mean rainfall of days with 1 mm or more (mm/day) and of the mean yearly
        maximum (mm).

    Notes
    -----
    The RMSE here squares each cell's own RMSE again before averaging, which
    gives back the mean squared error pooled over days and cells. It is never
    smaller than the mean over cells of the per-cell RMSE, the form of the
    main tables.
    """
    # The benchmark's code works on xarray Datasets. `x0` is the truth and
    # `x1` the prediction, as in the benchmark's own naming.
    x0 = _as_dataset(truth, time)
    x1 = _as_dataset(pred, time)

    # Root-mean-square error over the days, at each cell: a map, (H, W).
    rmse_map = diagnostics.rmse(x0, x1, var="pr", dim="time")["pr"].values

    # Reduce that map over the cells.
    scores = {"rmse": root_mean_square(rmse_map)}

    # The three indices: one number per cell that describes its rainfall over
    # the whole period. For each, take the map of the bias (the prediction's
    # index minus the truth's) and reduce it over the cells.
    for name, index_fn in (
        ("mean", indices.mean),
        ("sdii", indices.sdii),
        ("rx1day", indices.rx1day),
    ):
        scores[name] = root_mean_square(_bias_map(x0, x1, index_fn))

    return scores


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


def paper_spread(paper: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """Give the lowest, the median and the highest of each score over the paper's entries.

    Parameters
    ----------
    paper : dict
        The paper's scores, from `read_paper_scores`.

    Returns
    -------
    dict
        For each score, ``"lowest"``, ``"median"`` and ``"highest"``. For all
        five scores a lower value means closer to the truth.
    """
    spread = {}
    for score in SCORES:
        # This score for every entry.
        values = np.array([scores[score] for scores in paper.values()])

        # With an even number of entries the median is the mean of the middle two.
        spread[score] = {
            "lowest": float(values.min()),
            "median": float(np.median(values)),
            "highest": float(values.max()),
        }
    return spread


def model_name(run: Path) -> str:
    """Give the name of the model a run belongs to: its folder name without the seed.

    Parameters
    ----------
    run : pathlib.Path
        A run folder, such as ``runs/unet-mse-seed3``.

    Returns
    -------
    str
        The folder's name with a trailing ``-seed<number>`` removed.
    """
    return re.sub(r"-seed\d+$", "", run.name)


def model_title(name: str) -> str:
    """Give the name a model has in the table.

    Parameters
    ----------
    name : str
        A model's name from `model_name`, or ``"climatology"``.

    Returns
    -------
    str
        ``"Climatology"``, ``"DeepESD"`` or ``"U-Net"``, with
        ``"Bernoulli-gamma"`` in front for a network whose name has ``-bg``.
    """
    # The baseline has no network.
    if name == "climatology":
        return "Climatology"

    # The network is the first part of the name.
    network = "DeepESD" if name.startswith("deepesd") else "U-Net"

    # Runs with the Bernoulli-gamma output have `-bg` in their name.
    return f"Bernoulli-gamma {network}" if "-bg" in name else network


def mean_sd(values: list[float]) -> tuple[float, float | None]:
    """Give the mean of some runs' values and their spread.

    Parameters
    ----------
    values : list of float
        One value per run.

    Returns
    -------
    mean : float
        The mean over the runs.
    sd : float or None
        The sample standard deviation over the runs (dividing by one less than
        their number). ``None`` when there is one value only.
    """
    array = np.array(values, dtype=float)

    # One value has no spread.
    if len(array) < 2:
        return float(array.mean()), None

    # `ddof=1` divides by the number of runs minus one.
    return float(array.mean()), float(array.std(ddof=1))


def table(
    paper: dict[str, dict[str, float]],
    ours: dict[str, dict[str, list[float]]],
    closest: tuple[str, ...] = CLOSEST,
) -> str:
    """Write the Markdown table of the paper's scores and this project's.

    Parameters
    ----------
    paper : dict
        The paper's scores, from `read_paper_scores`.
    ours : dict
        For each of this project's models, and each score, one value per run.
    closest : tuple of str, default `CLOSEST`
        The paper's entries to show in rows of their own.

    Returns
    -------
    str
        The table: the paper's lowest, median and highest, then the named
        entries, then this project's models as the mean over runs with the
        standard deviation over runs in brackets.
    """
    # The heading row, and the row of dashes that Markdown needs below it.
    lines = [
        "| | " + " | ".join(TITLES[score] for score in SCORES) + " |",
        "|---" * (len(SCORES) + 1) + "|",
    ]

    # The paper's values are printed to three significant figures, as in its
    # figure: `.3g` writes 5.42, 23.6 and 376 without padding.
    spread = paper_spread(paper)
    for which in ("lowest", "median", "highest"):
        cells = [f"{spread[score][which]:.3g}" for score in SCORES]
        lines.append(f"| The paper's {len(paper)} entries: {which} | " + " | ".join(cells) + " |")

    # The entries of the paper that are closest in design to the networks here.
    for entry in closest:
        cells = [f"{paper[entry][score]:.3g}" for score in SCORES]
        lines.append(f"| The paper's {entry} | " + " | ".join(cells) + " |")

    # This project's models.
    for name, scores in ours.items():
        cells = []
        for score in SCORES:
            mean, sd = mean_sd(scores[score])

            # The number of decimal places for this score.
            digits = DIGITS[score]

            # The mean, and the spread over runs in brackets when there is one.
            cell = f"{mean:.{digits}f}"
            if sd is not None:
                cell += f" ({sd:.{digits}f})"
            cells.append(cell)
        lines.append(f"| Here: {model_title(name)} | " + " | ".join(cells) + " |")

    return "\n".join(lines)


def main() -> None:
    """Compute the scores for the given runs, save them and print the table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--runs", type=Path, nargs="+", required=True, help="run folders of the final models"
    )
    parser.add_argument(
        "--extra-runs",
        type=Path,
        nargs="*",
        default=[],
        help="further run folders: scored and saved, and left out of the printed table",
    )
    parser.add_argument(
        "--paper",
        type=Path,
        default=Path("docs/paper_nz_scores.csv"),
        help="the file of the paper's New Zealand scores",
    )
    parser.add_argument(
        "--save", type=Path, default=Path("runs/paper_form.json"), help="where to save the scores"
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/NZ_domain"
    )
    parser.add_argument(
        "--outputs-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/outputs"
    )
    args = parser.parse_args()

    # The rain that fell in 1981 to 2000, with its dates.
    test = load_period(args.data_dir, "test_hist")

    # The days to score: all but those with a missing input value, as in
    # `nzrain.evaluate.score_point`.
    keep = ~test.nan_days
    truth = test.y.numpy()[keep]
    time = test.time[keep]

    # For each model, and each score, one value per run.
    ours: dict[str, dict[str, list[float]]] = {}

    # The baseline: each calendar month's mean map of the fitting years, given
    # for every day of that month. It is computed here; no file of it is saved.
    fit, _, _ = load_training_split(args.data_dir)
    clim = fit_climatology(fit.y, fit.months)
    scores = paper_form_scores(clim.mean(test.months).numpy()[keep], truth, time)

    # Its RALSD is in its saved scores.
    saved = json.loads(Path("runs/climatology/scores.json").read_text())["test_hist"]
    scores["ralsd"] = saved["domain"]["ralsd"]
    ours["climatology"] = {score: [scores[score]] for score in SCORES}

    # Every run is scored in the same way, whether or not its model is in the table.
    for run in [*args.runs, *args.extra_runs]:
        # The predictions saved when the run was scored on the test years:
        # one value per day and cell, the mean of the distribution for a
        # network with the Bernoulli-gamma output.
        pred = torch.load(args.outputs_dir / run.name / "pred_1981_2000.pt", map_location="cpu")
        scores = paper_form_scores(pred.numpy()[keep], truth, time)

        # RALSD is one number already, saved with the run's other scores.
        saved = json.loads((run / "scores.json").read_text())["test_hist"]
        scores["ralsd"] = saved["domain"]["ralsd"]

        # Add this run's values to its model's lists.
        model = ours.setdefault(model_name(run), {score: [] for score in SCORES})
        for score in SCORES:
            model[score].append(scores[score])
        print(f"{run.name}: " + ", ".join(f"{score} {scores[score]:.3f}" for score in SCORES))

    # The paper's scores, from the file made from its figure.
    paper = read_paper_scores(args.paper)

    # Save every run's values, the means and spreads, and the paper's spread.
    summary = {}
    for name, scores_by_run in ours.items():
        summary[name] = {}
        for score in SCORES:
            mean, sd = mean_sd(scores_by_run[score])
            summary[name][score] = {"mean": mean, "sd": sd, "runs": scores_by_run[score]}
    # The models that the printed table leaves out, by name.
    extra = sorted({model_name(run) for run in args.extra_runs})

    # What is saved: the scores, which models the table leaves out, the
    # paper's spread, and the version of the code that computed all this.
    record = {
        "git_commit": git_commit(),
        "models": summary,
        "not_in_table": extra,
        "paper_spread": paper_spread(paper),
    }
    args.save.write_text(json.dumps(record, indent=1) + "\n")

    # The table for docs/results.md.
    print()
    shown = {name: scores for name, scores in ours.items() if name not in extra}
    print(table(paper, shown))
    print(f"\nscores saved to {args.save}")


if __name__ == "__main__":
    main()
