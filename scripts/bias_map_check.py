"""Separate what a network's runs share in their bias of mean rainfall from what differs.

One score in ``docs/results.md`` is the mean absolute bias of mean rainfall: at
each cell, the mean of the predictions minus the mean of the truth, then the
mean over the cells of the absolute value. A network trained 10 times has 10
such maps of bias. Their absolute values can be large for two different
reasons:

- the runs share a bias: every run is too dry (or too wet) at the same cells;
- the runs disagree: at a given cell some are too dry and some too wet.

The mean of each run's own score cannot tell the two apart. The score of the
runs' mean map can: averaging the maps over the runs keeps what they share and
cancels much of what differs. This script reports both, for each model given,
with the spread between runs at each cell, the number of land cells that are
more than 1 mm/day too wet or too dry, and the mean bias over high ground.

It reads the yearly sums that ``scripts/evaluate.py`` saved when each run was
scored. It runs no network and scores nothing, so it can be used on a period
that has already been scored without scoring it again. It prints the results
as a table and writes them to ``docs/bias_map_check.md``.

Usage:
    uv run python scripts/bias_map_check.py --period test_hist \
        --runs runs/deepesd-mse-p15-seed? runs/unet-mse-seed? runs/unet-bg-lr3e4-seed?
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import xarray as xr

from nzrain.data import FILES, load_static
from nzrain.evaluate import PERIODS
from nzrain.runs import git_commit


def bias_map(per_year: dict) -> torch.Tensor:
    """Give one run's bias of mean rainfall at every cell.

    Parameters
    ----------
    per_year : dict
        The run's yearly maps, as saved by ``scripts/evaluate.py``. Used here:
        ``error_sum``, shape (Y, H, W), each year's sum over its days of the
        prediction minus the truth; and ``n_days``, shape (Y,), the number of
        scored days in each year.

    Returns
    -------
    torch.Tensor, shape (H, W)
        The mean over all scored days of the prediction minus the truth, in
        mm/day. Positive is too wet.

    Examples
    --------
    Two years of 2 days each at one cell, with errors adding up to 3 and 5 mm:

    >>> per_year = {
    ...     "error_sum": torch.tensor([[[3.0]], [[5.0]]]),
    ...     "n_days": torch.tensor([2.0, 2.0]),
    ... }
    >>> bias_map(per_year)
    tensor([[2.]])
    """
    return per_year["error_sum"].sum(dim=0) / per_year["n_days"].sum()


def compare_runs(maps: torch.Tensor, land: torch.Tensor, high: torch.Tensor) -> dict:
    """Summarise the bias maps of one model's runs.

    Parameters
    ----------
    maps : torch.Tensor, shape (R, H, W)
        The bias of mean rainfall at every cell, for each of R runs, in mm/day.
    land : torch.Tensor of bool, shape (H, W)
        True for land cells.
    high : torch.Tensor of bool, shape (H, W)
        True for the land cells counted as high ground.

    Returns
    -------
    dict
        Over the land cells unless noted, in mm/day:

        - ``own``: the mean absolute bias of each run's own map, averaged over
          the runs (the number in the score tables), and ``own_domain``, the
          same over every cell;
        - ``of_mean_map`` and ``of_mean_map_domain``: the mean absolute bias of
          the map averaged over the runs;
        - ``sd_between_runs``: at each cell, the standard deviation of the bias
          between the runs; then the mean over the cells;
        - ``too_wet`` and ``too_dry``: the number of land cells where the mean
          map is more than 1 mm/day above or below the truth;
        - ``too_wet_runs`` and ``too_dry_runs``: the same counts for each run;
        - ``high_mean``: the mean over the high-ground cells of the mean map,
          with its sign, and ``high_runs``, the same for each run.

    Examples
    --------
    Two runs on a grid of two land cells. They agree at the first cell (both
    2 mm/day too wet) and disagree at the second (+2 and -2). Each run's own
    score is 2, but the mean map's is 1: half of the bias was disagreement.

    >>> maps = torch.tensor([[[2.0, 2.0]], [[2.0, -2.0]]])
    >>> everywhere = torch.ones(1, 2, dtype=torch.bool)
    >>> out = compare_runs(maps, everywhere, everywhere)
    >>> out["own"], out["of_mean_map"], out["too_wet"], out["too_dry"]
    (2.0, 1.0, 1, 0)
    """
    # The map averaged over the runs: what the runs have in common.
    mean_map = maps.mean(dim=0)

    # Each run's values at the land cells, (R, n_land), and at the high cells.
    on_land = maps[:, land]
    on_high = maps[:, high]

    return {
        # Each run's own mean absolute bias, then the mean over the runs.
        "own": on_land.abs().mean(dim=1).mean().item(),
        "own_domain": maps.abs().mean(dim=(1, 2)).mean().item(),
        # The same score for the one map averaged over the runs.
        "of_mean_map": mean_map[land].abs().mean().item(),
        "of_mean_map_domain": mean_map.abs().mean().item(),
        # How much the runs differ at a cell, averaged over the cells.
        "sd_between_runs": on_land.std(dim=0).mean().item(),
        # Land cells where the mean map is off by more than 1 mm/day.
        "too_wet": int((mean_map[land] > 1.0).sum()),
        "too_dry": int((mean_map[land] < -1.0).sum()),
        # The same counts in each run's own map.
        "too_wet_runs": [int(n) for n in (on_land > 1.0).sum(dim=1)],
        "too_dry_runs": [int(n) for n in (on_land < -1.0).sum(dim=1)],
        # The signed mean over high ground: of the mean map, and of each run.
        "high_mean": mean_map[high].mean().item(),
        "high_runs": [float(v) for v in on_high.mean(dim=1)],
    }


def report(rows: dict[str, dict], facts: dict) -> str:
    """Write the results as a short Markdown document.

    Parameters
    ----------
    rows : dict of str to dict
        For each model's name, a result of `compare_runs` with ``n_runs`` added.
    facts : dict
        ``years`` (the period, such as ``"1981 to 2000"``), ``n_land`` and
        ``n_high`` (numbers of cells), ``height`` (the height in metres above
        which a land cell counts as high ground) and ``commit``.

    Returns
    -------
    str
        The document's text: what was measured, then two tables with one row
        per model.
    """
    lines = [
        "# The bias of mean rainfall: what a network's runs share, and what differs",
        "",
        "The score tables in `docs/results.md` give the mean absolute bias of mean rainfall",
        "as the mean of each run's own score. A run's score is high where that run is too",
        "wet or too dry, whether or not the other runs are too wet or too dry at the same",
        "cells. This document sets that number beside the score of the map averaged over a",
        "network's runs, which keeps the bias that the runs share and cancels much of what",
        f"differs between them. Years: {facts['years']}. The numbers come from the yearly sums",
        "saved when the runs were scored; nothing was scored again. Produced by",
        "`scripts/bias_map_check.py`.",
        "",
        "## Mean absolute bias of mean rainfall (mm/day)",
        "",
        "| Model | Runs | Over land: mean of each run's own score | Over land: score of the "
        "runs' mean map | Over land: SD between runs at a cell, mean over cells "
        "| Whole domain: mean of each run's own score | Whole domain: score of the runs' "
        "mean map |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in rows.items():
        lines.append(
            f"| {name} | {r['n_runs']} | {r['own']:.3f} | {r['of_mean_map']:.3f} "
            f"| {r['sd_between_runs']:.3f} | {r['own_domain']:.3f} "
            f"| {r['of_mean_map_domain']:.3f} |"
        )

    lines += [
        "",
        "## Where the bias is large, and its sign over high ground",
        "",
        f"Of the {facts['n_land']} land cells, the number where the bias is more than 1 mm/day",
        "too wet or too dry: in the runs' mean map, and the range over the runs' own maps.",
        f"High ground is the {facts['n_high']} land cells above {facts['height']:.0f} m; its "
        "column is the mean bias over those",
        "cells with its sign, in mm/day, for the mean map and as a range over the runs.",
        "",
        "| Model | Too wet by over 1 mm/day: mean map | In single runs | Too dry by over "
        "1 mm/day: mean map | In single runs | High ground: mean map | In single runs |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in rows.items():
        lines.append(
            f"| {name} | {r['too_wet']} | {min(r['too_wet_runs'])} to {max(r['too_wet_runs'])} "
            f"| {r['too_dry']} | {min(r['too_dry_runs'])} to {max(r['too_dry_runs'])} "
            f"| {r['high_mean']:+.2f} | {min(r['high_runs']):+.2f} to {max(r['high_runs']):+.2f} |"
        )

    lines += [
        "",
        "A model with one run has the same number in both columns of the first table and no",
        "spread between runs.",
        "",
        f"Code at commit `{facts['commit']}`.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """Compare the bias maps of the runs given on the command line."""
    parser = argparse.ArgumentParser(description="Bias of mean rainfall: shared or not?")
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="run folders")
    parser.add_argument("--period", choices=PERIODS, default="val")
    parser.add_argument("--height", type=float, default=1000.0, help="high ground starts here (m)")
    parser.add_argument(
        "--data-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/NZ_domain"
    )
    parser.add_argument(
        "--outputs-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/outputs"
    )
    parser.add_argument("--out", type=Path, default=Path("docs/bias_map_check.md"))
    args = parser.parse_args()

    # The land mask, and the terrain height in metres for the high-ground cells.
    _, _, land = load_static(args.data_dir)
    orog = xr.open_dataset(args.data_dir / FILES["static"][0])["orog"].values
    high = land & torch.from_numpy(orog.astype(np.float32) > args.height)

    # Group the runs by model: the run's name without its seed.
    groups: dict[str, list[Path]] = {}
    for run in args.runs:
        groups.setdefault(re.sub(r"-seed\d+$", "", run.name), []).append(run)

    rows: dict[str, dict] = {}
    years = set()
    for name, runs in groups.items():
        maps = []
        for run in runs:
            # The period's years as the run's scores record them, for the file name.
            entry = json.loads((run / "scores.json").read_text())[args.period]
            years.add(entry["years"])
            label = entry["years"].replace(" to ", "_")

            # The run's yearly sums, saved when it was scored.
            path = args.outputs_dir / run.name / f"per_year_{label}.pt"
            maps.append(bias_map(torch.load(path, map_location="cpu")))

        rows[name] = {"n_runs": len(runs), **compare_runs(torch.stack(maps), land, high)}

    # Every run must have been scored on the same years.
    if len(years) != 1:
        raise SystemExit(f"The runs were not all scored on the same years: {sorted(years)}")

    facts = {
        "years": years.pop(),
        "n_land": int(land.sum()),
        "n_high": int(high.sum()),
        "height": args.height,
        "commit": git_commit(),
    }
    text = report(rows, facts)
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"saved to {args.out}")


# Run `main` only when this file is run as a program, not when it is imported.
if __name__ == "__main__":
    main()
