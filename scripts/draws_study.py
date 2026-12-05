"""Choose how many random draws the CRPS of a distribution network is estimated from.

A network with a Bernoulli-gamma output predicts a distribution at every cell.
Its CRPS is estimated from random draws: for every day and cell, N values are
drawn from the predicted distribution and scored as an ensemble. The estimate
has two kinds of error, and both shrink as N grows:

- noise: other draws (another seed) give a slightly different number;
- an error in one direction: with few draws the estimate is too high on
  average, because the estimator used in this project treats the draws as the
  whole forecast (see `nzrain.scores.ensemble_spread`).

This script measures both on the early-stopping years (1979 to 1980), for
several values of N and several seeds, and sets them beside the differences
that the scores are meant to show: the spread between a network's training
runs, and the gap to the other models. It writes the tables to
``docs/crps_draws.md`` and the numbers to a JSON file.

Only the fitting years and the early-stopping years are read. The number of
draws is chosen from these tables, written into ``nzrain.evaluate``, and only
then are the test years scored.

Usage:
    uv run python scripts/draws_study.py --runs runs/unet-bg-lr3e4-seed? \
        --compare runs/unet-mse-seed?
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from nzrain.data import Period, load_static
from nzrain.evaluate import bg_crps, climatology_crps, load_evaluation_period, predict_period
from nzrain.models import build_model
from nzrain.runs import git_commit
from nzrain.scores import area_mean
from nzrain.train import default_device

# The heading of the document's last section, which is written by hand and kept
# when the tables above it are written again.
KEPT_HEADING = "## Number of draws chosen"

# The two areas every score is reported for.
AREAS = ("domain", "land")


def measure(
    params: torch.Tensor,
    period: Period,
    land: torch.Tensor,
    n_draws: int,
    seed: int,
) -> dict:
    """Estimate one run's CRPS from a given number of draws and a given seed.

    Parameters
    ----------
    params : torch.Tensor, shape (T, 3, H, W)
        The run's predicted Bernoulli-gamma parameters for the period's days.
    period : Period
        The period, on the same device. Its ``nan_days`` are left out.
    land : torch.Tensor of bool, shape (H, W)
        True for land cells.
    n_draws : int
        Number of draws per day and cell.
    seed : int
        Seed of the draws.

    Returns
    -------
    dict
        ``n_draws``, ``seed``, ``seconds`` (the time the estimate took) and,
        for each of ``"domain"`` and ``"land"``, a dict with ``crps`` (the
        estimate, in mm/day), ``gap`` (the amount by which it is too high on
        average: the spread term divided by ``n_draws - 1``) and ``fair``
        (``crps`` minus ``gap``, the "fair" estimate).
    """
    # Time the estimate. On the card, wait for it to finish before each reading.
    on_card = params.device.type == "cuda"
    if on_card:
        torch.cuda.synchronize()
    started = time.perf_counter()

    # The CRPS and its spread term in every cell on every day.
    crps, spread = bg_crps(params, period.y, n_draws, seed)

    if on_card:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started

    # The days to score: all but those with a missing input value.
    keep = torch.from_numpy(~period.nan_days).to(params.device)

    out: dict = {"n_draws": n_draws, "seed": seed, "seconds": seconds}
    for area, mask in {"domain": None, "land": land}.items():
        # The mean over each day's cells, then over the days, in 64-bit.
        mean_crps = area_mean(crps[keep], mask).double().mean().item()
        mean_spread = area_mean(spread[keep], mask).double().mean().item()

        gap = mean_spread / (n_draws - 1)
        out[area] = {"crps": mean_crps, "gap": gap, "fair": mean_crps - gap}
    return out


def mean_sd(values: list[float]) -> tuple[float, float]:
    """Give the mean of some numbers and their standard deviation.

    Parameters
    ----------
    values : list of float
        At least two numbers.

    Returns
    -------
    tuple of float
        The mean, and the standard deviation in its sample form (dividing by
        N - 1).

    Examples
    --------
    >>> mean_sd([1.0, 2.0, 3.0])
    (2.0, 1.0)
    """
    return statistics.fmean(values), statistics.stdev(values)


def report(results: dict) -> str:
    """Write the measurements as a Markdown document.

    Parameters
    ----------
    results : dict
        ``by_seed``: results of `measure` for one run, at every number of
        draws and seed. ``by_run``: for each run's name, results of `measure`
        at every number of draws with one seed. ``first_run`` (the run of
        ``by_seed``), ``climatology`` (its CRPS for each area), ``compare``
        (the mean CRPS of another model's runs for each area, or ``None``),
        ``compare_name``, ``device_name`` and ``commit``.

    Returns
    -------
    str
        The document's text: what was measured, one table of the noise and
        the one-directional error by number of draws, one table across the
        runs, and the numbers to compare them with.
    """
    by_seed = results["by_seed"]
    by_run = results["by_run"]
    numbers = sorted({r["n_draws"] for r in by_seed})
    seeds = sorted({r["seed"] for r in by_seed})

    lines = [
        "# How many random draws the CRPS is estimated from",
        "",
        "The U-Net with a Bernoulli-gamma output predicts a distribution at every cell. Its",
        "CRPS is estimated from random draws: for every day and cell, N values are drawn",
        "from the predicted distribution and scored as an ensemble. This document shows how",
        "the estimate depends on N and on the seed of the draws, on the early-stopping",
        "years (1979 to 1980). The test years were not read. Produced by",
        "`scripts/draws_study.py`.",
        "",
        "The estimate has two kinds of error:",
        "",
        "- Noise. Other draws give a slightly different number. It is measured here as the",
        "  standard deviation of the estimate over several seeds.",
        "- An error in one direction. The estimator used in this project (the `nrg` form in",
        "  the scoringrules package) scores the N draws as if they were the whole forecast.",
        "  Draws from a wider distribution are, on average, slightly closer together than",
        "  the distribution is wide, so the estimate is too high on average: a small set of",
        '  draws is scored a little worse than the distribution deserves. The "fair" form of',
        "  the estimator removes this error on average. The two forms differ by the spread",
        "  term of the CRPS divided by N - 1, which is computed here from the same draws.",
        "",
        f"## One run ({results['first_run']}): noise and error by number of draws",
        "",
        f"Each row is one number of draws, with {len(seeds)} seeds (seeds {seeds[0]} to "
        f"{seeds[-1]}). CRPS is the mean",
        'over the seeds of the estimate, in mm/day. "Too high by" is the estimate minus the',
        "fair estimate, also a mean over the seeds, in mm/day and as a share of the estimate.",
        "The time is for one estimate on the 730 days.",
        "",
        "| Draws | CRPS, domain | SD over seeds | Too high by | Fair estimate "
        "| CRPS, land | SD over seeds | Too high by | Fair estimate | Seconds |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    for n in numbers:
        group = [r for r in by_seed if r["n_draws"] == n]
        cells = [str(n)]
        for area in AREAS:
            crps, sd = mean_sd([r[area]["crps"] for r in group])
            gap = statistics.fmean(r[area]["gap"] for r in group)
            fair = statistics.fmean(r[area]["fair"] for r in group)
            cells += [
                f"{crps:.4f}",
                f"{sd:.5f}",
                f"{gap:.4f} ({100 * gap / crps:.2f}%)",
                f"{fair:.4f}",
            ]
        cells.append(f"{statistics.fmean(r['seconds'] for r in group):.1f}")
        lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        f"## All {len(by_run)} runs: the estimate beside the spread between runs",
        "",
        "Each row is one number of draws, with one seed of the draws (seed "
        f"{next(iter(by_run.values()))[0]['seed']}) for every run.",
        "The mean and the standard deviation are over the training runs: the standard",
        "deviation is how much the score changes when the same network is trained again,",
        "which is the smallest difference between models that the scores are used to show.",
        "",
        "| Draws | CRPS, domain: mean over runs | SD over runs | Fair estimate "
        "| CRPS, land: mean over runs | SD over runs | Fair estimate |",
        "|---|---|---|---|---|---|---|",
    ]

    for n in numbers:
        # Leave out a number of draws that not every run was measured at.
        group = [r for run in by_run.values() for r in run if r["n_draws"] == n]
        if len(group) < len(by_run):
            continue
        cells = [str(n)]
        for area in AREAS:
            crps, sd = mean_sd([r[area]["crps"] for r in group])
            fair = statistics.fmean(r[area]["fair"] for r in group)
            cells += [f"{crps:.4f}", f"{sd:.4f}", f"{fair:.4f}"]
        lines.append("| " + " | ".join(cells) + " |")

    # The numbers the errors are to be compared with.
    clim = results["climatology"]
    lines += [
        "",
        "## What the errors are compared with",
        "",
        "On the same years, in mm/day (whole domain; land):",
        "",
        f"- climatology's CRPS: {clim['domain']:.4f}; {clim['land']:.4f}",
    ]
    if results["compare"] is not None:
        other = results["compare"]
        lines.append(
            f"- the CRPS of {results['compare_name']} (mean of its runs; the CRPS of a single "
            f"value is its absolute error): {other['domain']:.4f}; {other['land']:.4f}"
        )
    lines += [
        "",
        "The skill score is 1 minus a model's CRPS divided by climatology's, so an error of",
        "0.001 mm/day in this network's CRPS moves its skill over the domain by "
        f"{0.001 / clim['domain']:.4f}.",
        "",
        "## The machine",
        "",
        f"- Device: {results['device_name']}; PyTorch {results['torch_version']}",
        f"- Peak card memory: {results['peak_card_gb']:.2f} GB",
        f"- Code at commit `{results['commit']}`",
        "",
    ]
    return "\n".join(lines)


def kept_section(document: str) -> str:
    r"""Find the part of an existing document that was written by hand.

    Parameters
    ----------
    document : str
        The text of the document as it is now.

    Returns
    -------
    str
        Everything from the line that holds `KEPT_HEADING` to the end, or an
        empty string if the document has no such line.

    Examples
    --------
    >>> kept_section("# Tables\n\nnumbers\n\n## Number of draws chosen\n\n100\n")
    '## Number of draws chosen\n\n100\n'
    >>> kept_section("# Tables\n\nnumbers\n")
    ''
    """
    lines = document.splitlines(keepends=True)
    for position, line in enumerate(lines):
        if line.strip() == KEPT_HEADING:
            return "".join(lines[position:])
    return ""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the script's options.

    Parameters
    ----------
    argv : list of str, optional
        The words after the script's name. By default, those the program was
        started with.

    Returns
    -------
    argparse.Namespace
        The options as attributes: ``runs``, ``compare``, ``draws``, ``seeds``,
        ``draws_all_runs``, ``device``, ``data_dir``, ``save`` and ``out``.
    """
    parser = argparse.ArgumentParser(description="CRPS from random draws: how many draws?")
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="runs of kind bg")
    parser.add_argument(
        "--compare", type=Path, nargs="*", default=[], help="another model's runs, already scored"
    )
    parser.add_argument("--draws", type=int, nargs="+", default=[10, 25, 50, 100, 200, 500, 1000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--draws-all-runs",
        type=int,
        nargs="+",
        default=None,
        help="numbers of draws for the runs after the first (default: the same as --draws)",
    )
    parser.add_argument(
        "--device",
        default=default_device(),
        help="cuda or cpu (default: the graphics card if there is one, else the processor)",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/NZ_domain"
    )
    parser.add_argument("--save", type=Path, default=Path("runs/sweeps/crps_draws.json"))
    parser.add_argument("--out", type=Path, default=Path("docs/crps_draws.md"))
    return parser.parse_args(argv)


def main() -> None:
    """Measure the estimates for the runs given on the command line and write them up."""
    args = parse_args()
    device = torch.device(args.device)

    # The early-stopping years and climatology, and nothing else: this script
    # has no option for another period.
    period, clim = load_evaluation_period(args.data_dir, "val")
    terrain, terrain64, land = load_static(args.data_dir)
    period = period.to(device)
    terrain, terrain64, land = terrain.to(device), terrain64.to(device), land.to(device)

    # Climatology's CRPS on these years, for each area.
    keep = torch.from_numpy(~period.nan_days).to(device)
    crps_clim = climatology_crps(clim, period)[keep]
    climatology = {
        area: area_mean(crps_clim, mask).double().mean().item()
        for area, mask in {"domain": None, "land": land}.items()
    }

    # The CRPS that another model's runs already have for these years.
    compare = None
    if args.compare:
        entries = [json.loads((run / "scores.json").read_text())["val"] for run in args.compare]
        compare = {area: statistics.fmean(e[area]["crps"] for e in entries) for area in AREAS}

    by_seed: list[dict] = []
    by_run: dict[str, list[dict]] = {}

    for position, run in enumerate(args.runs):
        # Build the run's network and fill it with its saved weights.
        config = json.loads((run / "config.json").read_text())
        if config["kind"] != "bg":
            raise SystemExit(f"{run.name} does not predict a distribution.")
        model = build_model(config["model"], config["kind"])
        model.load_state_dict(torch.load(run / "checkpoints" / "best.pt", map_location=device))
        model.to(device)

        # The predicted parameters for every day: (T, 3, H, W).
        _, params = predict_period(model, "bg", period, terrain, terrain64)
        assert params is not None

        # The first run: every number of draws with every seed.
        if position == 0:
            for n in args.draws:
                for seed in args.seeds:
                    by_seed.append(measure(params, period, land, n, seed))
                    print(f"{run.name}: {by_seed[-1]}", flush=True)

            # The first seed's estimates serve for the table across runs too.
            by_run[run.name] = [r for r in by_seed if r["seed"] == args.seeds[0]]
            continue

        # The other runs: the first seed only, at every number of draws or at
        # the shorter list given for them.
        numbers = args.draws if args.draws_all_runs is None else args.draws_all_runs
        by_run[run.name] = [measure(params, period, land, n, args.seeds[0]) for n in numbers]
        print(f"{run.name}: done", flush=True)

    results = {
        "first_run": args.runs[0].name,
        "by_seed": by_seed,
        "by_run": by_run,
        "climatology": climatology,
        "compare": compare,
        "compare_name": ", ".join(sorted({run.name.rsplit("-seed", 1)[0] for run in args.compare})),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "processor",
        "torch_version": torch.__version__,
        "peak_card_gb": torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0,
        "commit": git_commit(),
    }

    # Save the numbers, then write the document, keeping its hand-written end.
    args.save.parent.mkdir(parents=True, exist_ok=True)
    args.save.write_text(json.dumps(results, indent=1))

    text = report(results)
    kept = kept_section(args.out.read_text()) if args.out.exists() else ""
    if kept:
        text += "\n" + kept
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"saved to {args.out} and {args.save}")


# Run `main` only when this file is run as a program, not when it is imported.
if __name__ == "__main__":
    main()
