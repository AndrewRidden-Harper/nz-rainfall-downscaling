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

With ``--draws``, the models that predict a distribution get a second entry
each, named with ``-draws`` at the end: the scores of maps made of one random
draw per cell and day, which ``scripts/evaluate.py`` saves beside the scores
of the single-value prediction. They are summarised and compared like any
other model.

Usage:
    uv run python scripts/summarise.py --period test_hist --runs runs/deepesd-mse-seed*
    uv run python scripts/summarise.py --period test_hist \
        --runs runs/deepesd-mse-seed* runs/unet-mse-seed*
    uv run python scripts/summarise.py --period test_hist --draws \
        --runs runs/deepesd-mse-p15-seed? runs/unet-mse-seed? runs/unet-bg-seed?
"""

import argparse
import csv
import json
import re
import statistics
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
    # The rows below exist only for models that predict a distribution.
    ("mae_median", "MAE of the distribution's median (mm/day)", 3),
    (
        "crps_under_1mm",
        "CRPS minus the CRPS with observed amounts of 1 mm or less counted as none (mm/day)",
        4,
    ),
    ("crps_fair_gap", "CRPS estimate minus the fair estimate (mm/day)", 4),
    ("wet_prob", "Mean predicted probability of more than 1 mm", 4),
    ("wet_freq", "Share of days with more than 1 mm", 4),
    ("abs_bias_wet_prob", "Mean absolute difference of the two, cell by cell", 4),
]

# The scores that only a distribution has: the rows of `ROWS` after the skill.
DISTRIBUTION_ONLY = (
    "mae_median",
    "crps_under_1mm",
    "crps_fair_gap",
    "wet_prob",
    "wet_freq",
    "abs_bias_wet_prob",
)

# For the tables of ``docs/results.md``: each model's name in the files and its
# name for people, in the page's order.
PAGE_TITLES = {
    "climatology": "Climatology",
    "deepesd-mse-p15": "DeepESD",
    "unet-mse": "U-Net",
    "unet-bg": "Bernoulli-gamma U-Net",
    "deepesd-bg": "Bernoulli-gamma DeepESD",
}

# The two networks that predict a distribution. Each has a second entry in a
# summary made with ``--draws``, named with ``-draws`` at the end.
PAGE_DISTRIBUTIONS = ("unet-bg", "deepesd-bg")

# The comparisons shown on the page, as (model, the model it is compared with):
# every network with climatology, each larger or distribution network with the
# one it differs from in one choice, and the two distribution networks.
PAGE_COMPARISONS = [
    ("deepesd-mse-p15", "climatology"),
    ("unet-mse", "climatology"),
    ("unet-mse", "deepesd-mse-p15"),
    ("unet-bg", "climatology"),
    ("unet-bg", "unet-mse"),
    ("deepesd-bg", "climatology"),
    ("deepesd-bg", "deepesd-mse-p15"),
    ("deepesd-bg", "unet-bg"),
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


def load_draws(run: Path, period: str, outputs_dir: Path) -> tuple[dict, list, dict] | None:
    """Read what was saved for a run's maps of single random draws, if anything.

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
    scores : dict
        For each area, the draws' scores averaged over the realisations (a
        realisation is one draw for every day and cell of the period).
    pairs : list of (per_day, per_year)
        Each realisation's values for the bootstrap.
    spread : dict
        For each area, each score's standard deviation between the run's
        realisations.

    ``None`` if the run's entry has no ``"draws"`` part: the model predicts a
    single value, so there is nothing to draw from.
    """
    entry = json.loads((run / "scores.json").read_text())[period]
    if "draws" not in entry:
        return None
    label = entry["years"].replace(" to ", "_")

    # The realisations' values, saved as two lists of equal length.
    folder = outputs_dir / run.name
    per_day = torch.load(folder / f"per_day_draws_{label}.pt", map_location="cpu")
    per_year = torch.load(folder / f"per_year_draws_{label}.pt", map_location="cpu")

    scores = {area: entry["draws"][area] for area in AREAS}
    spread = {area: entry["draws"]["sd_between_realisations"][area] for area in AREAS}
    return scores, list(zip(per_day, per_year, strict=True)), spread


def with_interval(entry: dict | None, decimals: int) -> str:
    """Write a value and, where there is one, its interval.

    Parameters
    ----------
    entry : dict or None
        A dict with the value under ``"mean"`` or ``"difference"``, and the
        interval (or ``None``) under ``"ci"``. ``None`` for a score that the
        model does not have.
    decimals : int
        Decimal places to show.

    Returns
    -------
    str
        The value, followed by the interval in square brackets if there is
        one. A dash for a score the model does not have.

    Examples
    --------
    >>> with_interval({"mean": 2.5, "ci": [2.25, 2.75]}, 2)
    '2.50 [2.25, 2.75]'
    >>> with_interval({"difference": -1.0, "ci": None}, 1)
    '-1.0'
    >>> with_interval(None, 1)
    '–'
    """
    if entry is None:
        return "–"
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

    A score that only some models have gets a row, with a dash for the others:

    >>> net["mae_median"] = {"mean": 3.25, "sd": 0.5, "ci": None}
    >>> print(scores_table("land", "clim", models))
    | Score | clim | net, mean of 2 runs | SD over runs |
    |---|---|---|---|
    | MAE (mm/day) | 6.000 | 3.500 [3.000, 4.000] | 0.2500 |
    | MAE of the distribution's median (mm/day) | – | 3.250 | 0.5000 |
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
        # Leave out a score that no model has for this area (RALSD over land).
        if not any(score in model["summary"][area] for model in models.values()):
            continue

        # `get` gives None for a model without the score, which is shown as a dash.
        cells = [title, with_interval(models[baseline]["summary"][area].get(score), decimals)]
        for name in others:
            entry = models[name]["summary"][area].get(score)

            # The spread over runs: one more decimal place, since it is small.
            no_spread = entry is None or entry["sd"] is None
            spread = "–" if no_spread else f"{entry['sd']:.{decimals + 1}f}"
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

    for score, title, decimals in ROWS:
        # Leave out a score that no comparison has for this area. A comparison
        # has a score only if both of its models do.
        if not any(score in pair[area] for pair in comparisons.values()):
            continue

        # A dash where one of the two models lacks the score.
        cells = [title]
        cells += [with_interval(pair[area].get(score), decimals) for pair in comparisons.values()]
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


def page_tables(summary: dict) -> dict[str, str]:
    """Write the tables of ``docs/results.md`` from a saved summary.

    The page shows the same numbers as the tables this script prints, with the
    models under their names for people, a true minus sign, and the scores
    that only a distribution has in tables of their own. The page's tables are
    made here so that no number in them is typed by hand.

    Parameters
    ----------
    summary : dict
        A summary saved by this script with ``--draws`` for the five models of
        `PAGE_TITLES`: its ``"models"``, ``"minus_baseline"`` and
        ``"between_models"`` are used.

    Returns
    -------
    dict of str to str
        The tables, in the page's order. For each area (``domain``, then
        ``land``): ``scores_<area>`` and ``differences_<area>``, the five
        models on the scores every model has. Then ``distribution_<area>``:
        the scores that only a distribution has. Then ``draws_<area>``: maps
        of one random draw per cell, beside climatology's mean map, without
        intervals.
    """
    models = summary["models"]

    def chosen(titles: dict[str, str], scores: set[str], intervals: bool = True) -> dict:
        """Pick models and scores, with the models under their names for people."""
        return {
            title: {
                "n_runs": models[name]["n_runs"],
                "summary": {
                    area: {
                        s: e if intervals else {**e, "ci": None}
                        for s, e in models[name]["summary"][area].items()
                        if s in scores
                    }
                    for area in AREAS
                },
            }
            for name, title in titles.items()
        }

    # The scores of the main tables: every row of `ROWS` up to the skill.
    main = {score for score, _, _ in ROWS} - set(DISTRIBUTION_ONLY)

    # The comparisons of the page. One with climatology is saved under the
    # model's name, and one between two networks under "<a> minus <b>".
    comparisons = {}
    for a, b in PAGE_COMPARISONS:
        saved = (
            summary["minus_baseline"][a]
            if b == "climatology"
            else summary["between_models"][f"{a} minus {b}"]
        )
        comparisons[f"{PAGE_TITLES[a]} minus {PAGE_TITLES[b]}"] = {
            area: {s: e for s, e in saved[area].items() if s in main} for area in AREAS
        }

    # Climatology and the two networks that predict a distribution.
    distributions = {name: PAGE_TITLES[name] for name in ("climatology", *PAGE_DISTRIBUTIONS)}

    # Climatology's mean map, then the maps of single draws of the three.
    draws = {"climatology": "Climatology: mean map"}
    for name in ("climatology", *PAGE_DISTRIBUTIONS):
        draws[f"{name}-draws"] = f"{PAGE_TITLES[name]}: one draw per cell"

    tables = {}
    for area in AREAS:
        tables[f"scores_{area}"] = scores_table(area, "Climatology", chosen(PAGE_TITLES, main))
        tables[f"differences_{area}"] = differences_table(area, comparisons)
    for area in AREAS:
        tables[f"distribution_{area}"] = scores_table(
            area, "Climatology", chosen(distributions, set(DISTRIBUTION_ONLY))
        )
    for area in AREAS:
        # Only the scores that a map of draws has: it has no CRPS. The intervals
        # are left out: for a map of draws the resampled absolute biases lie
        # above the score itself, so an interval would mislead.
        of_draws = set(models["climatology-draws"]["summary"][area])
        tables[f"draws_{area}"] = scores_table(
            area, "Climatology: mean map", chosen(draws, of_draws, intervals=False)
        )

    # A hyphen before a digit is a minus sign. The hyphens of the rows of
    # dashes and of names such as "U-Net" are left as they are.
    return {name: re.sub(r"(?<=[ \[])-(?=\d)", "−", table) for name, table in tables.items()}


def training_row(
    name: str, lr: float, patience: int, history: list[dict], decimals: int = 2
) -> str:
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
    decimals : int, default 2
        Decimal places for the loss.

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
        f"| {float(best['val_loss']):.{decimals}f} | {seconds:.1f} |"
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
        The table. The loss is the one each run was trained with, measured on
        the early-stopping years: the mean squared error in mm squared for a
        network that predicts one value (kind ``"mse"``), and the mean
        negative log-likelihood for one that predicts a Bernoulli-gamma
        distribution (kind ``"bg"``). The two cannot be compared with each
        other. The second varies less between runs and is shown with four
        decimal places.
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
        # Squared error in mm² needs 2 decimal places; the other losses are
        # small numbers that differ between runs in the third or fourth place.
        decimals = 2 if config["kind"] == "mse" else 4
        lines.append(training_row(run.name, config["lr"], config["patience"], history, decimals))

    return "\n".join(lines)


def main() -> None:
    """Summarise the runs given on the command line."""
    parser = argparse.ArgumentParser(description="Summarise the scores of one period.")
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="the networks' runs")
    parser.add_argument("--baseline", type=Path, default=Path("runs/climatology"))
    parser.add_argument("--period", choices=PERIODS, default="val")
    parser.add_argument(
        "--draws",
        action="store_true",
        help="also summarise maps of single random draws, for the models that have them",
    )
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

    # Maps of single random draws, for the models whose runs all have them.
    # Each becomes one more model, named after the model it was drawn from and
    # placed after all the others.
    if args.draws:
        for name, runs in groups.items():
            drawn = [load_draws(run, args.period, args.outputs_dir) for run in runs]
            if any(one is None for one in drawn):
                continue
            drawn = [one for one in drawn if one is not None]

            # The bootstrap of the mean over the runs and over each run's
            # realisations: every realisation counts as one member of the mean.
            # Every run has the same number of them, so this is the mean over
            # the runs of each run's mean over its realisations.
            pairs = [pair for _, run_pairs, _ in drawn for pair in run_pairs]

            # How much one run's realisations differ from each other: each
            # score's standard deviation between a run's realisations, then
            # the mean over the runs. (RALSD has none over land.)
            between_realisations = {
                area: {
                    score: statistics.fmean(spread[area][score] for _, _, spread in drawn)
                    for score, value in drawn[0][2][area].items()
                    if value is not None
                }
                for area in AREAS
            }
            boots[f"{name}-draws"] = bootstrap_model(pairs, land, args.n_boot, args.seed)

            models[f"{name}-draws"] = {
                "n_runs": len(runs),
                "runs": [run.name for run in runs],
                "realisations_per_run": len(drawn[0][1]),
                "sd_between_realisations": between_realisations,
                "summary": summarise_model(
                    [scores for scores, _, _ in drawn], boots[f"{name}-draws"]
                ),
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
