"""Score a trained network, or the climatology baseline, on one period.

The script predicts every day of the period, scores the predictions over the
whole grid and over land, prints the scores and saves them:

- the scores go into ``scores.json`` in the run's folder, under the period's name;
- the predictions and the values kept for each day and for each year (for the
  bootstrap by year) go into ``~/data/cordex-ml-bench/outputs/<run>/``, outside
  the repository, because they are large.

A network that predicts one value per cell is scored on that value, and its
CRPS is its absolute error. A network that predicts a Bernoulli-gamma
distribution per cell (kind ``"bg"``) is scored in three ways:

- the usual scores, on the mean of each distribution;
- the CRPS, estimated from random draws. The number of draws and their seed
  are fixed in ``nzrain.evaluate`` (see ``docs/crps_draws.md``);
- the usual scores again, on maps made of one random draw per cell and day,
  which is how the distribution's heavy rain can be compared with the truth.
  Several such maps are scored and saved under ``"draws"``. The cells are
  drawn independently, so these maps are not rain fields.

Climatology also predicts a distribution (the past days of the same month), so
it gets maps of single draws too.

By default the period is the early-stopping years, 1979 to 1980. The test
periods are meant to be scored once, when a model's settings are final, so
scoring one also needs ``--final``.

Usage:
    uv run python scripts/evaluate.py --run runs/deepesd-mse-seed0
    uv run python scripts/evaluate.py --climatology
    uv run python scripts/evaluate.py --run runs/deepesd-mse-seed0 --period test_hist --final
"""

import argparse
import json
import time
from pathlib import Path

import torch

from nzrain.data import load_static
from nzrain.evaluate import (
    CRPS_DRAWS,
    CRPS_DRAWS_SEED,
    DRAW_REALISATIONS,
    DRAW_REALISATIONS_SEED,
    MAPS_PER_BLOCK,
    PERIODS,
    bg_crps,
    bg_draw,
    climatology_crps,
    climatology_draw,
    climatology_wet_probability,
    distribution_checks,
    load_evaluation_period,
    predict_period,
    score_crps,
    score_draws,
    score_point,
    wet_day_check,
    years_label,
)
from nzrain.models import build_model
from nzrain.runs import git_commit, save_scores
from nzrain.scores import area_mean
from nzrain.train import default_device


def parse_args() -> argparse.Namespace:
    """Read the command line.

    Returns
    -------
    argparse.Namespace
        The options, as attributes: ``run``, ``climatology``, ``period``,
        ``final``, ``device``, ``data_dir``, ``outputs_dir`` and ``scores_dir``.
    """
    parser = argparse.ArgumentParser(description="Score a network or climatology on one period.")

    # What to score: a trained run or the climatology baseline. Exactly one of
    # the two must be given.
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--run", type=Path, help="a run's folder, such as runs/deepesd-mse-seed0")
    what.add_argument("--climatology", action="store_true", help="score the climatology baseline")

    # Which period, and the confirmation needed for a test period.
    parser.add_argument("--period", choices=PERIODS, default="val")
    parser.add_argument(
        "--final",
        action="store_true",
        help="confirm that the model's settings are final (needed to score a test period)",
    )

    # Where to compute, and where the files are.
    parser.add_argument(
        "--device",
        default=default_device(),
        help="cuda or cpu (default: the graphics card if there is one, else the processor)",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/NZ_domain"
    )
    parser.add_argument(
        "--outputs-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/outputs"
    )
    parser.add_argument(
        "--scores-dir",
        type=Path,
        default=None,
        help="folder for scores.json (default: the run's folder, or runs/climatology)",
    )
    args = parser.parse_args()

    # The test years stay a fair exam only if no choice is made after looking at
    # them. So scoring them takes a deliberate extra word on the command line.
    if args.period != "val" and not args.final:
        parser.error(
            "the test periods are scored once per final model: add --final to confirm "
            "that this model's settings will not be changed after seeing the scores"
        )

    return args


def clock(device: torch.device) -> float:
    """Read a stopwatch, waiting first for the graphics card to finish its work.

    Parameters
    ----------
    device : torch.device
        The device the computation runs on.

    Returns
    -------
    float
        A time in seconds. Only the difference between two readings means anything.
    """
    # The card works in the background, so wait for it before reading the time
    # (see `_clock` in src/nzrain/train.py).
    if device.type == "cuda":
        torch.cuda.synchronize()

    return time.perf_counter()


def print_scores(name: str, entry: dict) -> None:
    """Print one period's scores as a table with a column for each area.

    Parameters
    ----------
    name : str
        What was scored, for the heading.
    entry : dict
        The scores as saved: ``"years"``, ``"n_days"``, and a dict of scores for
        each of ``"domain"`` and ``"land"``.
    """
    print(f"\n{name} on {entry['years']} ({entry['n_days']} days scored)")
    print(f"{'score':<18}{'domain':>10}{'land':>10}")

    # One row per score, in the order they were computed. A score that an area
    # does not have (RALSD over land) is shown as a dash.
    for score in entry["domain"]:
        domain = f"{entry['domain'][score]:10.3f}"
        land = f"{entry['land'][score]:10.3f}" if score in entry["land"] else f"{'-':>10}"
        print(f"{score:<18}{domain}{land}")


def main() -> None:
    """Score one model on one period, as asked on the command line."""
    args = parse_args()
    device = torch.device(args.device)

    # ---------------------------------------------------------------- load

    # The period to score, with scaled inputs, and climatology. Both are
    # prepared from the fitting years only.
    period, clim = load_evaluation_period(args.data_dir, args.period)

    # The terrain (for networks that use it) and the land mask.
    terrain, terrain64, land = load_static(args.data_dir)

    # Move everything to the device.
    period = period.to(device)
    terrain, terrain64, land = terrain.to(device), terrain64.to(device), land.to(device)

    # The period's years, for file names ("1979_1980") and for people ("1979 to 1980").
    label = years_label(period)
    years_text = label.replace("_", " to ")

    # ------------------------------------------------------------- predict

    started = clock(device)

    # The parameters of the predicted distributions, for a network that
    # predicts them: (T, 3, H, W). `None` for everything else.
    params = None

    if args.climatology:
        # Climatology's single-value prediction: the mean rainfall map of each
        # day's calendar month in the fitting years.
        name = "climatology"
        kind = "climatology"
        pred = clim.mean(period.months).to(device)
    else:
        # A trained run. Its settings say which network to build and what its
        # output means.
        name = args.run.name
        config = json.loads((args.run / "config.json").read_text())
        kind = config["kind"]

        # Build the network, then fill it with the saved weights of the run's
        # best epoch. `map_location` puts them straight onto the device.
        model = build_model(config["model"], kind)
        weights = torch.load(args.run / "checkpoints" / "best.pt", map_location=device)
        model.load_state_dict(weights)
        model.to(device)

        # Predict every day of the period: (T, H, W). For a distribution
        # network this is the mean of each distribution, and `params` holds
        # the distributions themselves.
        pred, params = predict_period(model, kind, period, terrain, terrain64)

    predict_seconds = clock(device) - started

    # --------------------------------------------------------- point scores

    # The point scores: the benchmark's diagnostics and the mean absolute error.
    started = clock(device)
    point = score_point(pred, period.y, period, land)
    point_seconds = clock(device) - started

    # ----------------------------------------------------------------- CRPS

    # Climatology's CRPS in every cell on every day: the baseline for the skill.
    started = clock(device)
    crps_clim = climatology_crps(clim, period)

    # Scores that only a model with a distribution has, for each area. They
    # stay empty for a network that predicts one value.
    extras: dict = {"domain": {}, "land": {}}

    # How the CRPS was estimated, for the record, when it comes from draws.
    crps_facts = None

    if params is not None:
        # A distribution network: the CRPS from random draws, with the fixed
        # number of draws and seed.
        crps_model, spread = bg_crps(params, period.y, CRPS_DRAWS, CRPS_DRAWS_SEED)
        crps_facts = {
            "n_draws": CRPS_DRAWS,
            "seed": CRPS_DRAWS_SEED,
            "days_per_block": max(1, MAPS_PER_BLOCK // CRPS_DRAWS),
            "device": device.type,
        }

        # The wet-day check, the median's error and the cost of small amounts.
        extras = distribution_checks(params, period.y, period, land)

        # By how much the estimate from this many draws is too high on
        # average: the spread term divided by the number of draws less one,
        # averaged over the scored days and each area's cells.
        keep = torch.from_numpy(~period.nan_days).to(device)
        for area, mask in {"domain": None, "land": land}.items():
            mean_spread = area_mean(spread[keep], mask).double().mean().item()
            extras[area]["crps_fair_gap"] = mean_spread / (CRPS_DRAWS - 1)

        # The spread term is not needed again; free its memory.
        del spread
    elif args.climatology:
        # Climatology is scored as a distribution: its ensemble is the forecast.
        crps_model = crps_clim

        # Its chance of a wet day against how often wet days occurred.
        extras = wet_day_check(climatology_wet_probability(clim, period), period.y, period, land)
    else:
        # A network that predicts one value: the CRPS of a single value is its
        # absolute error.
        crps_model = (pred - period.y).abs()

    crps = score_crps(crps_model, crps_clim, period, land)
    crps_seconds = clock(device) - started

    # The CRPS of every day and cell is not needed again; free its memory
    # before the maps of draws are made.
    del crps_model, crps_clim

    # -------------------------------------------------- maps of single draws

    started = clock(device)

    def draw(k: int) -> torch.Tensor:
        """Make realisation k: one random draw for every day and cell.

        Parameters
        ----------
        k : int
            The realisation's number, from 0.

        Returns
        -------
        torch.Tensor, shape (T, H, W)
            The draws, from the network's distributions or, for climatology,
            from its ensemble. The seed depends only on ``k``, so the same
            realisation can be made again.
        """
        generator = torch.Generator(device=device).manual_seed(DRAW_REALISATIONS_SEED + k)
        if params is not None:
            return bg_draw(params, generator)
        return climatology_draw(clim, period, generator)

    # Only a model with a distribution has anything to draw from.
    draws = None
    if params is not None or args.climatology:
        draws = score_draws(draw, period.y, period, land, DRAW_REALISATIONS)
    draws_seconds = clock(device) - started

    # ---------------------------------------------------------------- save

    # One entry for the scores file: the period, the version of the code that
    # scored it, and each area's scores together.
    entry = {
        "years": years_text,
        "n_days": point["n_days"],
        "git_commit": git_commit(),
        "domain": {**point["domain"], **crps["domain"], **extras["domain"]},
        "land": {**point["land"], **crps["land"], **extras["land"]},
    }
    if crps_facts is not None:
        entry["crps_draws"] = crps_facts
    if draws is not None:
        entry["draws"] = {
            "n_realisations": draws["n_realisations"],
            "first_seed": DRAW_REALISATIONS_SEED,
            "domain": draws["domain"],
            "land": draws["land"],
            "sd_between_realisations": draws["sd"],
        }

    # Where the scores go: the run's own folder unless told otherwise.
    default_dir = Path("runs/climatology") if args.climatology else args.run
    scores_dir = args.scores_dir if args.scores_dir is not None else default_dir
    save_scores(scores_dir, args.period, entry)

    # The large files go outside the repository.
    out_dir = args.outputs_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)

    # The values kept for each scored day, for the bootstrap by year: the
    # years, and each area's daily errors and daily CRPS.
    per_day = {
        "years": point["per_day"]["years"],
        "domain": {**point["per_day"]["domain"], **crps["per_day"]["domain"]},
        "land": {**point["per_day"]["land"], **crps["per_day"]["land"]},
    }
    torch.save(per_day, out_dir / f"per_day_{label}.pt")

    # The values kept for each year and cell, for the bootstrap of the scores
    # that are computed cell by cell (RMSE and the three biases).
    torch.save(point["per_year"], out_dir / f"per_year_{label}.pt")

    # A network's predictions, moved to the processor so the file opens
    # anywhere. Climatology's are not saved: they are quick to rebuild.
    if not args.climatology:
        torch.save(pred.cpu(), out_dir / f"pred_{label}.pt")

    # The same values for each map of single draws: two lists, one entry per
    # realisation.
    if draws is not None:
        torch.save(draws["per_day"], out_dir / f"per_day_draws_{label}.pt")
        torch.save(draws["per_year"], out_dir / f"per_year_draws_{label}.pt")

    # A network's first map of draws, made again from its seed, for the check
    # of its spectrum and for figures.
    if params is not None:
        torch.save(draw(0).cpu(), out_dir / f"draw_{label}.pt")

    # -------------------------------------------------------------- report

    print_scores(name, entry)
    if args.climatology:
        print("(climatology: the first ten rows score its mean map, the CRPS rows its ensemble)")
    if kind == "bg":
        print(
            "(the first ten rows score the mean of each distribution; "
            f"the CRPS is from {CRPS_DRAWS} draws)"
        )

    # The maps of single draws, as a second table.
    if draws is not None:
        print_scores(
            f"{name}, one random draw per cell (mean of {DRAW_REALISATIONS} maps)",
            {**entry, "domain": draws["domain"], "land": draws["land"]},
        )
        print("(cells are drawn independently: these maps are not rain fields)")

    print(
        f"\npredicting {predict_seconds:.1f} s, point scores {point_seconds:.1f} s, "
        f"CRPS {crps_seconds:.1f} s, maps of draws {draws_seconds:.1f} s"
    )
    if device.type == "cuda":
        print(f"peak card memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print(f"scores saved to {scores_dir / 'scores.json'}; other files to {out_dir}")


# Run `main` only when this file is run as a program, not when it is imported.
if __name__ == "__main__":
    main()
