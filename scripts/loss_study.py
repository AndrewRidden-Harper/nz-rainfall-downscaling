"""Compare the U-Net trained with three losses, on the early-stopping years.

The question: with the network fixed, what does the choice of loss change? The
U-Net with one output map is trained with squared error, with absolute error,
and with squared error on log(1 + rain). Everything else is the same.

This script trains nothing and scores nothing with a network. It reads what
``scripts/evaluate.py`` saved for each run on the early-stopping years, 1979 to
1980: the scores in the run's ``scores.json`` and the predicted maps under
``~/data/cordex-ml-bench/outputs/<run>/``. From the maps it adds one number the
scores do not hold, the share of wet days. It also works out the simplest case
of the same question, with no network at all: one fixed value per cell and
calendar month, the mean or the median of the fitting years.

The test years, 1981 to 2000, are never read.

Usage:
    uv run python scripts/loss_study.py \
        --runs runs/unet-mse-seed? runs/unet-mae-seed? runs/unet-logmse-seed?
"""

import argparse
import json
import re
import statistics
from pathlib import Path

import numpy as np
import torch

from nzrain.data import Period, load_static, load_training_split

# The heading of the hand-written part of the document. Writing the tables
# again keeps everything from this heading to the end.
KEPT_HEADING = "## What changed and what did not"

# A day counts as wet at 1 mm or more, as in the benchmark's SDII.
WET_AT = 1.0

# The rows of the table of networks: each score's name in `scores.json`, its
# name for people, and the decimal places to show.
ROWS = [
    ("mae", "MAE (mm/day)", 3),
    ("rmse", "RMSE (mm/day)", 3),
    ("bias_mean", "Bias of mean rainfall (mm/day)", 3),
    ("bias_sdii", "Bias of SDII (mm/day)", 2),
    ("bias_rx1day", "Bias of Rx1day (mm)", 1),
    ("wet_share", "Share of wet days (1 mm or more)", 3),
    ("wasserstein", "Wasserstein distance (mm/day)", 3),
    ("ralsd", "RALSD (dB²)", 1),
]

# Plain names for the losses, by the kind recorded with a run.
LOSS_NAMES = {
    "mse": "Squared error",
    "mae": "Absolute error",
    "logmse": "Squared error on log(1 + rain)",
}


def wet_day_share(rain: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    """Give the share of days and cells with 1 mm of rain or more.

    Parameters
    ----------
    rain : torch.Tensor, shape (T, H, W)
        Rainfall in mm/day for T days.
    mask : torch.Tensor of bool, shape (H, W), or None
        Cells to count, such as the land cells. ``None`` counts every cell.

    Returns
    -------
    float
        The number of (day, cell) pairs with 1 mm or more, divided by the
        number of pairs counted.

    Examples
    --------
    >>> wet_day_share(torch.tensor([[[0.0, 1.0]], [[2.5, 0.9]]]))
    0.5
    """
    # True where the day is wet at that cell: (T, H, W).
    wet = rain >= WET_AT

    # Keep the chosen cells only: (T, number of cells kept).
    if mask is not None:
        wet = wet[:, mask]

    # The mean of True/False values is the share that are True.
    return wet.float().mean().item()


def area_scores(pred: torch.Tensor, truth: torch.Tensor, mask: torch.Tensor | None) -> dict:
    """Score predicted maps against the truth over one area, in three numbers.

    Parameters
    ----------
    pred : torch.Tensor, shape (T, H, W)
        Predicted rainfall for T days, in mm/day.
    truth : torch.Tensor, shape (T, H, W)
        The rainfall that fell.
    mask : torch.Tensor of bool, shape (H, W), or None
        Cells to score. ``None`` scores every cell.

    Returns
    -------
    dict
        ``mae``: the mean absolute error. ``rmse``: the root-mean-square error
        over the days at each cell, then the mean over the cells, as in the
        project's other tables. ``bias_mean``: the predicted mean rainfall
        minus the true one, averaged over the cells.
    """
    # The error at every day and cell: (T, H, W).
    err = pred - truth

    # Three maps, one value per cell: (H, W).
    mae_map = err.abs().mean(dim=0)
    rmse_map = (err**2).mean(dim=0).sqrt()
    bias_map = err.mean(dim=0)

    # Average each map over the chosen cells.
    if mask is None:
        mask = torch.ones_like(mae_map, dtype=torch.bool)
    return {
        "mae": mae_map[mask].mean().item(),
        "rmse": rmse_map[mask].mean().item(),
        "bias_mean": bias_map[mask].mean().item(),
    }


def fixed_value_scores(fit: Period, val: Period, land: torch.Tensor) -> dict:
    """Score the simplest predictions: one fixed value per cell and calendar month.

    Two values are tried. The mean of the fitting years' rain is the value with
    the lowest squared error; the median is the value with the lowest absolute
    error. Neither knows anything about the day's weather, so the difference
    between them is the effect of the loss alone.

    Parameters
    ----------
    fit : Period
        The fitting years, 1961 to 1978.
    val : Period
        The early-stopping years, 1979 to 1980, on which both are scored.
    land : torch.Tensor of bool, shape (H, W)
        True for land cells.

    Returns
    -------
    dict
        For ``"mean"`` and ``"median"``: a dict with ``domain`` and ``land``,
        each holding ``mae``, ``rmse``, ``bias_mean`` (see `area_scores`) and
        ``wet_share`` (see `wet_day_share`). Under ``"truth"``: the true
        ``wet_share`` and the true mean rainfall, ``mean_rain``, for both areas.
    """
    # The two predictions for every early-stopping day: (T, H, W).
    pred = {"mean": torch.empty_like(val.y), "median": torch.empty_like(val.y)}
    for m in range(1, 13):
        # True for the days of calendar month m, in each period.
        in_fit = torch.from_numpy(fit.months == m).to(fit.y.device)
        in_val = torch.from_numpy(val.months == m).to(val.y.device)

        # A month with no day to predict needs no value.
        if not in_val.any():
            continue

        # Each cell's mean and median over the fitting years' days of this
        # month, given to every early-stopping day of the same month.
        pred["mean"][in_val] = fit.y[in_fit].mean(dim=0)
        pred["median"][in_val] = fit.y[in_fit].quantile(0.5, dim=0)

    out = {}
    for name, maps in pred.items():
        out[name] = {}
        for area, mask in (("domain", None), ("land", land)):
            out[name][area] = area_scores(maps, val.y, mask)
            out[name][area]["wet_share"] = wet_day_share(maps, mask)

    # What the truth has, for comparison.
    out["truth"] = {
        "domain": {"wet_share": wet_day_share(val.y), "mean_rain": val.y.mean().item()},
        "land": {
            "wet_share": wet_day_share(val.y, land),
            "mean_rain": val.y[:, land].mean().item(),
        },
    }
    return out


def model_name(run: Path) -> str:
    """Give the name shared by runs that differ only in their seed.

    Parameters
    ----------
    run : pathlib.Path
        A run's folder, such as ``runs/unet-mae-seed3``.

    Returns
    -------
    str
        The folder's name without its seed.

    Examples
    --------
    >>> model_name(Path("runs/unet-mae-seed3"))
    'unet-mae'
    """
    return re.sub(r"-seed\d+$", "", run.name)


def read_run(run: Path, outputs_dir: Path, truth: torch.Tensor, land: torch.Tensor) -> dict:
    """Read one run's scores on the early-stopping years and add its wet-day share.

    Parameters
    ----------
    run : pathlib.Path
        The run's folder. It must have been scored on the early-stopping years
        (``scripts/evaluate.py --run <folder>``), and never needs the test years.
    outputs_dir : pathlib.Path
        The folder that holds each run's saved predictions.
    truth : torch.Tensor, shape (T, H, W)
        The rain of the early-stopping years, to check the saved maps against.
    land : torch.Tensor of bool, shape (H, W)
        True for land cells.

    Returns
    -------
    dict
        ``kind`` (the run's loss), ``lr``, ``patience``, ``epochs`` and, under
        ``domain`` and ``land``, the scores named in `ROWS`.
    """
    config = json.loads((run / "config.json").read_text())
    scores = json.loads((run / "scores.json").read_text())["val"]

    # The predicted maps saved when the run was scored: (T, H, W), in mm/day.
    pred = torch.load(outputs_dir / run.name / "pred_1979_1980.pt", map_location="cpu")
    if pred.shape != truth.shape:
        raise ValueError(f"{run.name}: saved predictions have shape {tuple(pred.shape)}.")

    # A check that these are the maps the scores were computed from: their
    # mean absolute error must be the one in the run's record.
    mae = (pred - truth).abs().mean().item()
    if not np.isclose(mae, scores["domain"]["mae"], rtol=1e-4):
        raise ValueError(f"{run.name}: saved predictions do not match its saved scores.")

    out: dict = {
        "kind": config["kind"],
        "lr": config["lr"],
        "patience": config["patience"],
        # One row of the training curve per epoch, after a header line.
        "epochs": len((run / "history.csv").read_text().strip().splitlines()) - 1,
    }
    for area, mask in (("domain", None), ("land", land)):
        # The saved scores of this area, and the share of wet days, which is
        # computed here from the saved maps.
        area_scores = {key: scores[area][key] for key, _, _ in ROWS if key in scores[area]}
        area_scores["wet_share"] = wet_day_share(pred, mask)
        out[area] = area_scores
    return out


def mean_sd(values: list[float], decimals: int) -> str:
    """Write the mean of some runs' scores with their standard deviation.

    Parameters
    ----------
    values : list of float
        One score from each run.
    decimals : int
        Decimal places to show.

    Returns
    -------
    str
        ``"mean (SD)"``, or a dash if there are no values.

    Examples
    --------
    >>> mean_sd([1.0, 2.0, 3.0], 2)
    '2.00 (1.00)'
    >>> mean_sd([], 2)
    '–'
    """
    if not values:
        return "–"
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.{decimals}f} ({sd:.{decimals}f})".replace("-", "−")


def networks_table(area: str, models: dict[str, list[dict]], truth: dict) -> list[str]:
    """Write the table of the networks' scores over one area.

    Parameters
    ----------
    area : str
        ``"domain"`` or ``"land"``.
    models : dict of str to list of dict
        For each model name, its runs as `read_run` gives them.
    truth : dict
        The ``"truth"`` entry of `fixed_value_scores`, for the true wet-day share.

    Returns
    -------
    list of str
        The table's lines: one column per loss, one row per score, each cell
        the mean over the runs with their standard deviation in brackets.
    """
    names = list(models)
    heads = [f"{LOSS_NAMES[models[n][0]['kind']]} ({len(models[n])} runs)" for n in names]
    lines = [
        "| Score | " + " | ".join(heads) + " | Truth |",
        "|---|" + "---|" * (len(names) + 1),
    ]
    for key, title, decimals in ROWS:
        # RALSD is computed for the whole domain only.
        if key not in models[names[0]][0][area]:
            continue
        cells = [mean_sd([run[area][key] for run in models[n]], decimals) for n in names]
        # Only the wet-day share has a true value to set beside the predictions.
        true_cell = f"{truth[area]['wet_share']:.3f}" if key == "wet_share" else "–"
        lines.append(f"| {title} | " + " | ".join(cells) + f" | {true_cell} |")
    return lines


def fixed_table(fixed: dict) -> list[str]:
    """Write the table of the two fixed-value predictions.

    Parameters
    ----------
    fixed : dict
        The result of `fixed_value_scores`.

    Returns
    -------
    list of str
        The table's lines: the mean and the median, over the domain and over land.
    """
    lines = [
        "| Fixed value per cell and month | Area | MAE (mm/day) | RMSE (mm/day) "
        "| Bias of mean rainfall (mm/day) | Share of wet days | True share |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, title in (("mean", "Mean of the fitting years"), ("median", "Median")):
        for area, area_title in (("domain", "Whole domain"), ("land", "Land")):
            s = fixed[name][area]
            lines.append(
                f"| {title} | {area_title} | {s['mae']:.3f} | {s['rmse']:.3f} "
                f"| {s['bias_mean']:+.3f} | {s['wet_share']:.3f} "
                f"| {fixed['truth'][area]['wet_share']:.3f} |".replace("-", "−")
            )
    return lines


def kept_section(document: str) -> str:
    r"""Find the hand-written part of an existing document.

    Parameters
    ----------
    document : str
        The document's text as it is now.

    Returns
    -------
    str
        Everything from the line that holds `KEPT_HEADING` to the end, or an
        empty string if there is no such line.

    Examples
    --------
    >>> kept_section("# Tables\n\n## What changed and what did not\n\nwords\n")
    '## What changed and what did not\n\nwords\n'
    >>> kept_section("# Tables\n")
    ''
    """
    lines = document.splitlines(keepends=True)
    for position, line in enumerate(lines):
        if line.strip() == KEPT_HEADING:
            return "".join(lines[position:])
    return ""


def report(models: dict[str, list[dict]], fixed: dict) -> str:
    """Write the generated part of the document.

    Parameters
    ----------
    models : dict of str to list of dict
        For each model name, its runs as `read_run` gives them.
    fixed : dict
        The result of `fixed_value_scores`.

    Returns
    -------
    str
        The document up to, and not including, the hand-written section.
    """
    truth = fixed["truth"]
    lines = [
        "# What the choice of loss changes: the U-Net under three losses",
        "",
        "Every number here is for the early-stopping years, 1979 to 1980. The test years were",
        "not read. The tables are written by `scripts/loss_study.py`; the last section is",
        "written by hand.",
        "",
        "## The question",
        "",
        "With the network fixed, what does the choice of loss change? The network is the U-Net",
        "with one output map (`docs/design.md`). It was trained with three losses:",
        "",
        "- **Squared error.** Lowest when the prediction is the mean of the rain that can go",
        "  with the day's inputs.",
        "- **Absolute error.** Lowest when the prediction is the median of that rain.",
        "- **Squared error on log(1 + rain).** The network predicts log(1 + rain), and its",
        "  output is turned back to mm/day by exp(output) − 1, with a negative result set to",
        "  0, before any scoring. The loss is lowest at the mean of the logarithms, and a mean",
        "  of logarithms turned back is not the mean: it lies below it, closer to the median",
        "  of the amounts.",
        "",
        "The benchmark paper notes that in its comparison the loss is confounded with other",
        'choices, and that "a controlled study in which a single backbone architecture is',
        "trained under different loss functions, normalisation strategies, and variable",
        "coupling approaches would allow these choices to be isolated from other sources of",
        'inter-model variance" (Rampal et al. 2026, sect. 4.3). This is a small version of',
        "such a study, for the loss only, with one network and one region.",
        "",
        "## The simplest case: no network at all",
        "",
        "One fixed value per cell and calendar month, taken from the fitting years (1961 to",
        "1978) and scored on 1979 to 1980. The mean is the fixed value with the lowest squared",
        "error, and the median the one with the lowest absolute error. Neither knows the day's",
        f"weather. The true mean rainfall of 1979 to 1980 is {truth['domain']['mean_rain']:.3f}",
        f"mm/day over the domain and {truth['land']['mean_rain']:.3f} over land.",
        "",
        *fixed_table(fixed),
        "",
        "## The U-Net under each loss",
        "",
        "Each cell is the mean over the runs, with the standard deviation over the runs in",
        "brackets. A bias is the prediction minus the truth. Lower is better for MAE, RMSE,",
        "the Wasserstein distance and RALSD; a bias is better the closer it is to zero, and",
        "the share of wet days the closer it is to the truth's.",
        "",
        "Whole domain:",
        "",
        *networks_table("domain", models, truth),
        "",
        "Land only:",
        "",
        *networks_table("land", models, truth),
        "",
        "The runs:",
        "",
        "| Loss | Runs | Learning rate | Patience | Epochs run |",
        "|---|---|---|---|---|",
    ]
    for runs in models.values():
        epochs = [run["epochs"] for run in runs]
        lines.append(
            f"| {LOSS_NAMES[runs[0]['kind']]} | {len(runs)} | {runs[0]['lr']:g} "
            f"| {runs[0]['patience']} | {min(epochs)} to {max(epochs)} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Read the runs, work out the fixed-value case and write the document."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="the runs' folders")
    parser.add_argument(
        "--data-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/NZ_domain"
    )
    parser.add_argument(
        "--outputs-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/outputs"
    )
    parser.add_argument("--out", type=Path, default=Path("docs/loss_study.md"))
    parser.add_argument("--save", type=Path, default=Path("runs/loss_study.json"))
    args = parser.parse_args()

    # The fitting and early-stopping years, and the land cells. No test years.
    fit, val, _ = load_training_split(args.data_dir)
    _, _, land = load_static(args.data_dir)

    # Group the runs by model name, in the order given.
    models: dict[str, list[dict]] = {}
    for run in args.runs:
        models.setdefault(model_name(run), []).append(read_run(run, args.outputs_dir, val.y, land))

    fixed = fixed_value_scores(fit, val, land)

    # The generated part, then the hand-written part of the document that is there.
    text = report(models, fixed)
    kept = kept_section(args.out.read_text()) if args.out.exists() else ""
    if kept:
        text += "\n" + kept
    print(text)
    args.out.write_text(text)
    args.save.write_text(json.dumps({"models": models, "fixed": fixed}, indent=2) + "\n")
    print(f"saved to {args.out} and {args.save}")


if __name__ == "__main__":
    main()
