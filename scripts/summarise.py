"""Summarise the scores of one period: means over seeds, intervals, comparisons.

``scripts/evaluate.py`` scores one run at a time. This script puts the runs
together. Runs that differ only in their random seed are grouped as one model.
For every model and score it reports:

- the mean over the model's runs, and their spread (the standard deviation);
- a 95% interval for that mean from a bootstrap that resamples whole years;
- the difference from the climatology baseline, and from every network named
  before it on the command line, each with an interval from the same resampled
  years (a paired comparison).

It reads the scores from each run's ``scores.json`` and the values saved for
the bootstrap from ``~/data/cordex-ml-bench/outputs/<run>/``. It scores nothing
itself, so it can be run as often as needed. The summary is saved as a JSON
file and printed as Markdown tables, after a table of the training runs.

Usage:
    uv run python scripts/summarise.py --period test_hist --runs runs/deepesd-mse-seed*
    uv run python scripts/summarise.py --period test_hist \
        --runs runs/deepesd-mse-seed* runs/unet-mse-seed*
"""

import argparse
import csv
import json
import re
import time
from pathlib import Path

import torch

from nzrain.data import load_static
from nzrain.evaluate import PERIODS
from nzrain.runs import git_commit
from nzrain.summary import AREAS, bootstrap_model, compare_models, summarise_model

# The rows of the tables, in order: each score's name in the files, its name
# for people, and the number of decimal places to show.
ROWS = [
    ("mae", "MAE (mm/day)", 3),
    ("rmse", "RMSE (mm/day)", 3),
    ("bias_mean", "Bias of mean rainfall (mm/day)", 3),
    ("abs_bias_mean", "Mean absolute bias of mean rainfall (mm/day)", 3),
    ("bias_sdii", "Bias of SDII (mm/day)", 3),
    ("abs_bias_sdii", "Mean absolute bias of SDII (mm/day)", 3),
    ("bias_rx1day", "Bias of Rx1day (mm)", 2),
    ("abs_bias_rx1day", "Mean absolute bias of Rx1day (mm)", 2),
    ("wasserstein", "Wasserstein distance (mm/day)", 3),
    ("ralsd", "RALSD (dB²)", 1),
    ("crps", "CRPS (mm/day)", 3),
    ("skill", "CRPS skill against climatology", 3),
]


def model_name(run: Path) -> str:
    """Give the name of the model a run belongs to: its folder name without the seed.

    Parameters
    ----------
    run : Path
        A run's folder.

    Returns
    -------
    str
        The folder's name with a trailing ``-seed<number>`` removed.

    Examples
    --------
    >>> model_name(Path("runs/deepesd-mse-seed7"))
    'deepesd-mse'
    >>> model_name(Path("runs/deepesd-mse-p15-seed7"))
    'deepesd-mse-p15'
    >>> model_name(Path("runs/climatology"))
    'climatology'
    """
    return re.sub(r"-seed\d+$", "", run.name)


def load_run(run: Path, period: str, outputs_dir: Path) -> tuple[dict, dict, dict]:
    """Read everything that was saved when a run was scored on a period.

    Parameters
    ----------
    run : Path
        The run's folder, which holds its ``scores.json``.
    period : str
        The period's name, such as ``"test_hist"``.
    outputs_dir : Path
        The folder that holds each run's large files.

    Returns
    -------
    entry : dict
        The run's ``scores.json`` entry for the period: the years, the number
        of scored days, the code's commit, and the scores of each area.
    per_day : dict
        The values kept for each day.
    per_year : dict
        The maps kept for each year.
    """
    # The scores, and the period's years as they appear in file names.
    entry = json.loads((run / "scores.json").read_text())[period]
    label = entry["years"].replace(" to ", "_")

    # The values kept for the bootstrap, loaded onto the processor.
    folder = outputs_dir / run.name
    per_day = torch.load(folder / f"per_day_{label}.pt", map_location="cpu")
    per_year = torch.load(folder / f"per_year_{label}.pt", map_location="cpu")

    return entry, per_day, per_year


def with_interval(entry: dict, decimals: int) -> str:
    """Write a value and, where there is one, its interval.

    Parameters
    ----------
    entry : dict
        A dict with the value under ``"mean"`` or ``"difference"``, and the
        interval (or ``None``) under ``"ci"``.
    decimals : int
        Decimal places to show.

    Returns
    -------
    str
        The value, followed by the interval in square brackets if there is one.

    Examples
    --------
    >>> with_interval({"mean": 2.5, "ci": [2.25, 2.75]}, 2)
    '2.50 [2.25, 2.75]'
    >>> with_interval({"difference": -1.0, "ci": None}, 1)
    '-1.0'
    """
    value = entry["mean"] if "mean" in entry else entry["difference"]
    text = f"{value:.{decimals}f}"
    if entry["ci"] is not None:
        text += f" [{entry['ci'][0]:.{decimals}f}, {entry['ci'][1]:.{decimals}f}]"
    return text


def scores_table(area: str, baseline: str, models: dict) -> str:
    """Write one area's scores as a Markdown table, a row per score.

    Parameters
    ----------
    area : str
        ``"domain"`` or ``"land"``.
    baseline : str
        The baseline's name, a key of ``models``.
    models : dict
        For each model's name, a dict with ``"n_runs"`` and ``"summary"`` (from
        `nzrain.summary.summarise_model`).

    Returns
    -------
    str
        The table. The baseline has one column. Every other model has two: the
        mean over its runs with the bootstrap interval, and the standard
        deviation over its runs.

    Examples
    --------
    A baseline with one run and a network with two, and a single score:

    >>> clim = {"mae": {"mean": 6.0, "sd": None, "ci": None}}
    >>> net = {"mae": {"mean": 3.5, "sd": 0.25, "ci": [3.0, 4.0]}}
    >>> models = {
    ...     "clim": {"n_runs": 1, "summary": {"land": clim}},
    ...     "net": {"n_runs": 2, "summary": {"land": net}},
    ... }
    >>> print(scores_table("land", "clim", models))
    | Score | clim | net, mean of 2 runs | SD over runs |
    |---|---|---|---|
    | MAE (mm/day) | 6.000 | 3.500 [3.000, 4.000] | 0.2500 |
    """
    # The models other than the baseline, in the order given.
    others = [name for name in models if name != baseline]

    # The heading row and the row of dashes that Markdown needs under it.
    header = ["Score", baseline]
    for name in others:
        n_runs = models[name]["n_runs"]
        runs_text = "1 run" if n_runs == 1 else f"mean of {n_runs} runs"
        header += [f"{name}, {runs_text}", "SD over runs"]
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]

    for score, title, decimals in ROWS:
        # Leave out a score this area does not have (RALSD over land).
        if score not in models[baseline]["summary"][area]:
            continue

        cells = [title, with_interval(models[baseline]["summary"][area][score], decimals)]
        for name in others:
            entry = models[name]["summary"][area][score]

            # The spread over runs: one more decimal place, since it is small.
            spread = "–" if entry["sd"] is None else f"{entry['sd']:.{decimals + 1}f}"
            cells += [with_interval(entry, decimals), spread]
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


def differences_table(area: str, comparisons: dict) -> str:
    """Write one area's differences between models as a Markdown table.

    Parameters
    ----------
    area : str
        ``"domain"`` or ``"land"``.
    comparisons : dict
        For each comparison's title, such as ``"net minus clim"``, the result
        of `nzrain.summary.compare_models` for that pair of models.

    Returns
    -------
    str
        The table: one row per score and one column per comparison, each cell
        holding the difference of the two models' means and, where there is
        one, its paired interval.

    Examples
    --------
    >>> comparisons = {
    ...     "net minus clim": {"land": {"mae": {"difference": -2.5, "ci": [-3.0, -2.0]}}},
    ...     "net2 minus net": {"land": {"mae": {"difference": 0.25, "ci": [-0.5, 1.0]}}},
    ... }
    >>> print(differences_table("land", comparisons))
    | Score | net minus clim | net2 minus net |
    |---|---|---|
    | MAE (mm/day) | -2.500 [-3.000, -2.000] | 0.250 [-0.500, 1.000] |
    """
    # The heading row and the row of dashes under it.
    header = ["Score", *comparisons]
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]

    # The first comparison says which scores this area has.
    first = next(iter(comparisons.values()))[area]

    for score, title, decimals in ROWS:
        # Leave out a score this area does not have (RALSD over land).
        if score not in first:
            continue

        cells = [title]
        cells += [with_interval(pair[area][score], decimals) for pair in comparisons.values()]
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


def training_row(name: str, lr: float, patience: int, history: list[dict]) -> str:
    """Write one training run as a row of a Markdown table.

    Parameters
    ----------
    name : str
        The run's name.
    lr : float
        Its learning rate.
    patience : int
        Its early-stopping patience, in epochs.
    history : list of dict
        The run's training curve, one dict per epoch as read from its
        ``history.csv``: ``epoch``, ``fit_loss``, ``val_loss`` and ``seconds``,
        all as text.

    Returns
    -------
    str
        The run's name, its learning rate, its patience, the number of epochs
        it ran, the epoch with the lowest loss on the early-stopping years,
        that loss, and the run's training time in seconds.

    Examples
    --------
    >>> curve = [
    ...     {"epoch": "1", "fit_loss": "60.0", "val_loss": "50.0", "seconds": "0.5"},
    ...     {"epoch": "2", "fit_loss": "40.0", "val_loss": "30.25", "seconds": "0.5"},
    ...     {"epoch": "3", "fit_loss": "35.0", "val_loss": "31.0", "seconds": "0.5"},
    ... ]
    >>> training_row("net-seed0", 0.0003, 5, curve)
    '| net-seed0 | 3e-04 | 5 | 3 | 2 | 30.25 | 1.5 |'
    """
    # The epoch whose loss on the early-stopping years is lowest: the one kept.
    best = min(history, key=lambda row: float(row["val_loss"]))

    # The time of all epochs together.
    seconds = sum(float(row["seconds"]) for row in history)

    return (
        f"| {name} | {lr:.0e} | {patience} | {len(history)} | {best['epoch']} "
        f"| {float(best['val_loss']):.2f} | {seconds:.1f} |"
    )


def training_table(runs: list[Path]) -> str:
    """Write the training runs as a Markdown table, one row per run.

    Parameters
    ----------
    runs : list of Path
        The runs' folders, each with a ``config.json`` and a ``history.csv``.

    Returns
    -------
    str
        The table. The loss is the mean squared error on the early-stopping
        years, in mm squared.
    """
    lines = [
        "| Run | Learning rate | Patience | Epochs run | Best epoch "
        "| Lowest early-stopping loss | Seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for run in runs:
        # The run's settings and its training curve.
        config = json.loads((run / "config.json").read_text())
        with (run / "history.csv").open() as f:
            history = list(csv.DictReader(f))
        lines.append(training_row(run.name, config["lr"], config["patience"], history))

    return "\n".join(lines)


def main() -> None:
    """Summarise the runs given on the command line."""
    parser = argparse.ArgumentParser(description="Summarise the scores of one period.")
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="the networks' runs")
    parser.add_argument("--baseline", type=Path, default=Path("runs/climatology"))
    parser.add_argument("--period", choices=PERIODS, default="val")
    parser.add_argument("--n-boot", type=int, default=10_000, help="bootstrap replicates")
    parser.add_argument("--seed", type=int, default=0, help="seed for the choice of years")
    parser.add_argument(
        "--data-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/NZ_domain"
    )
    parser.add_argument(
        "--outputs-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/outputs"
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="default: runs/summary_<period>.json"
    )
    args = parser.parse_args()

    # The land mask, for the scores over land.
    _, _, land = load_static(args.data_dir)

    # Group the runs by model: the baseline first, then each network's seeds
    # in the order given.
    groups: dict[str, list[Path]] = {model_name(args.baseline): [args.baseline]}
    for run in args.runs:
        groups.setdefault(model_name(run), []).append(run)
    baseline = model_name(args.baseline)

    # ---------------------------------------------------------- each model

    started = time.perf_counter()
    models: dict = {}
    boots: dict = {}
    period_facts = set()

    for name, runs in groups.items():
        # Everything saved for each of the model's runs.
        loaded = [load_run(run, args.period, args.outputs_dir) for run in runs]

        # The period every run was scored on, to check below that they agree.
        period_facts |= {(entry["years"], entry["n_days"]) for entry, _, _ in loaded}

        # The bootstrap of the mean over the runs, on the same resampled years
        # for every model (the same seed and number of replicates).
        boots[name] = bootstrap_model(
            [(per_day, per_year) for _, per_day, per_year in loaded], land, args.n_boot, args.seed
        )

        models[name] = {
            "n_runs": len(runs),
            "runs": [run.name for run in runs],
            "scored_at_commits": sorted({entry["git_commit"] for entry, _, _ in loaded}),
            "summary": summarise_model([entry for entry, _, _ in loaded], boots[name]),
        }

    # A comparison only means something if every run was scored on the same days.
    if len(period_facts) != 1:
        raise SystemExit(f"The runs were not all scored on the same days: {sorted(period_facts)}")
    years_text, n_days = period_facts.pop()

    # ---------------------------------------------------------- comparisons

    # The networks, in the order they were named on the command line.
    networks = [name for name in models if name != baseline]

    # Each network minus the baseline, score by score, with paired intervals.
    differences = {
        name: compare_models(
            models[name]["summary"], boots[name], models[baseline]["summary"], boots[baseline]
        )
        for name in networks
    }

    # Each network minus every network named before it, in the same way. With
    # DeepESD's runs first and the U-Net's second, this is "U-Net minus DeepESD".
    between = {
        f"{later} minus {earlier}": compare_models(
            models[later]["summary"], boots[later], models[earlier]["summary"], boots[earlier]
        )
        for position, later in enumerate(networks)
        for earlier in networks[:position]
    }
    seconds = time.perf_counter() - started

    # ---------------------------------------------------------------- save

    summary = {
        "period": args.period,
        "years": years_text,
        "n_days": n_days,
        "n_boot": args.n_boot,
        "bootstrap_seed": args.seed,
        "interval": "95%, percentiles of a bootstrap that resamples whole years",
        "git_commit": git_commit(),
        "baseline": baseline,
        "models": models,
        "minus_baseline": differences,
        "between_models": between,
    }
    out = args.out if args.out is not None else Path(f"runs/summary_{args.period}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")

    # -------------------------------------------------------------- report

    print("### Training runs\n")
    print(training_table(args.runs))
    print(f"\n{years_text}, {n_days} days scored; {args.n_boot} bootstrap replicates")

    # Every comparison, under the title that heads its column: the ones with
    # the baseline first, then the ones between networks.
    comparisons = {f"{name} minus {baseline}": differences[name] for name in networks}
    comparisons.update(between)

    for area in AREAS:
        title = "Whole domain" if area == "domain" else "Land only"
        print(f"\n### {title}: scores\n")
        print(scores_table(area, baseline, models))
        print(f"\n### {title}: differences\n")
        print(differences_table(area, comparisons))
    print(f"\nbootstrap and summary {seconds:.1f} s; saved to {out}")


# Run `main` only when this file is run as a program, not when it is imported.
if __name__ == "__main__":
    main()
