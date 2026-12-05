"""Break the spectrum score (RALSD) down by spatial scale, for saved predictions.

RALSD is one number: how far a set of predicted maps is from the true maps in
how their variation is spread over spatial scales. It does not say at which
scales the two differ, or in which direction. A prediction that is too smooth
(too little variation at small scales) and one with cell-to-cell noise (too
much) can get the same score. This script shows both, for each run given, on
the early-stopping years (1979 to 1980):

- at each band of scales, the mean difference between the predicted and the
  true power spectrum, in decibels. Positive means the prediction has more
  variation at those scales than the truth; negative means less.
- the share of the run's RALSD that comes from each band.

The spectra are computed with the benchmark's own function, so the breakdown
is of the same number that ``scripts/evaluate.py`` reports. The script reads
predictions that ``scripts/evaluate.py`` has already saved; it runs no network.
It prints the results as a table and writes them to ``docs/spectrum_check.md``.

For a network that predicts a distribution, the saved prediction is the mean of
each distribution. With ``--draws``, such a run gets a second row for its saved
map of single random draws (one draw per cell and day, the cells drawn
independently), under the run's name with ``-draws`` added. That row shows what
drawing cells independently does to the maps: far too much variation at the
smallest scales.

Usage:
    uv run python scripts/spectrum_check.py \
        --runs runs/deepesd-mse-p15-seed* runs/unet-mse-seed*
    uv run python scripts/spectrum_check.py --draws \
        --runs runs/deepesd-mse-p15-seed? runs/unet-mse-seed? runs/unet-bg-lr3e4-seed?
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import xarray as xr

from nzrain.benchmark import diagnostics
from nzrain.evaluate import load_evaluation_period, years_label
from nzrain.runs import git_commit

# The bands of spatial scale, each a range of rings of the spectrum: (name,
# first ring, one past the last ring). Ring k holds the waves that fit about k
# times across the 128 cells of the grid, so their wavelength is about 128 / k
# cells; one cell is about 10 km. Rings 64 to 89 exist only along the grid's
# diagonals, where a wave can be shorter than two cells of a row.
BANDS = [
    ("over 16 cells", 0, 8),
    ("8 to 16 cells", 8, 16),
    ("4 to 8 cells", 16, 32),
    ("2 to 4 cells", 32, 64),
    ("under 2 cells", 64, 90),
]


def ring_differences(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Compare predicted and true power spectra ring by ring, in decibels.

    Parameters
    ----------
    truth : numpy.ndarray, shape (T, H, W)
        The rainfall that fell on T days, in mm/day.
    pred : numpy.ndarray, shape (T, H, W)
        The predicted rainfall for the same days.

    Returns
    -------
    numpy.ndarray, shape (n_rings,)
        For each ring of the spectrum, 10 x log10(predicted power / true
        power), with each power averaged over the days first. 0 means the same
        amount of variation at that scale; +3 means about twice as much; -3
        about half. The mean of the squares of these numbers is the RALSD.
    """
    # The benchmark's functions take xarray Datasets with a variable named "pr".
    days = np.arange(len(truth))
    dims = ("time", "lat", "lon")
    x0 = xr.Dataset({"pr": (dims, truth)}, coords={"time": days})
    x1 = xr.Dataset({"pr": (dims, pred)}, coords={"time": days})

    # Each dataset's power spectrum, averaged over the days and then over rings
    # of equal distance from the centre of the spectrum.
    psd_truth, psd_pred = diagnostics.psd(x0, x1, var="pr")

    # The ratio in decibels. The tiny floor avoids dividing by zero, as in the
    # benchmark's `ralsd`.
    ratio = psd_pred.values / np.maximum(psd_truth.values, 1e-30)
    return 10.0 * np.log10(np.maximum(ratio, 1e-30))


def band_summary(differences: np.ndarray) -> dict:
    """Summarise ring-by-ring differences as a RALSD and its make-up by band.

    Parameters
    ----------
    differences : numpy.ndarray, shape (n_rings,)
        The result of `ring_differences`.

    Returns
    -------
    dict
        ``ralsd``: the mean of the squared differences, in dB squared. Then,
        for each band's name, a dict with ``mean_db`` (the mean difference over
        the band's rings, with its sign) and ``share`` (the fraction of the
        RALSD that the band's rings contribute).

    Examples
    --------
    Ninety rings that agree with the truth everywhere except the last 26,
    where the prediction has a tenth of the true power (-10 dB):

    >>> differences = np.zeros(90)
    >>> differences[64:] = -10.0
    >>> summary = band_summary(differences)
    >>> round(summary["ralsd"], 2)
    28.89
    >>> summary["under 2 cells"]
    {'mean_db': -10.0, 'share': 1.0}
    >>> summary["over 16 cells"]
    {'mean_db': 0.0, 'share': 0.0}
    """
    # Every ring's squared difference, and their sum over all rings.
    squares = differences**2
    total = float(squares.sum())

    summary: dict = {"ralsd": float(squares.mean())}
    for name, first, end in BANDS:
        summary[name] = {
            "mean_db": float(differences[first:end].mean()),
            # A spectrum identical to the truth's has no RALSD to share out.
            "share": float(squares[first:end].sum()) / total if total > 0 else 0.0,
        }
    return summary


def draws_name(run_name: str) -> str:
    """Name the row of a run's map of single random draws.

    Parameters
    ----------
    run_name : str
        The run's name, such as ``"unet-bg-seed3"``.

    Returns
    -------
    str
        The name with ``-draws`` put before the seed, so that the rows of one
        network's draws are grouped as a model of their own.

    Examples
    --------
    >>> draws_name("unet-bg-seed3")
    'unet-bg-draws-seed3'
    """
    return re.sub(r"(-seed\d+)$", r"-draws\1", run_name)


def report(rows: list[dict], years_text: str, commit: str) -> str:
    """Write the results as a short Markdown document.

    Parameters
    ----------
    rows : list of dict
        One result of `band_summary` per run, each with the run's ``name`` added.
    years_text : str
        The period, such as ``"1979 to 1980"``.
    commit : str
        The Git commit of the code that made the table, for the record.

    Returns
    -------
    str
        The document's text: what was measured, then one table row per model
        (the mean over its runs) and one per run.
    """
    # Group the runs by model: the run's name without its seed.
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(re.sub(r"-seed\d+$", "", row["name"]), []).append(row)

    def table_row(name: str, group: list[dict]) -> str:
        """Format one row: the RALSD, then each band's difference and share."""
        cells = [name, f"{np.mean([r['ralsd'] for r in group]):.1f}"]
        for band, _, _ in BANDS:
            mean_db = np.mean([r[band]["mean_db"] for r in group])
            share = np.mean([r[band]["share"] for r in group])
            cells.append(f"{mean_db:+.1f} dB ({100 * share:.0f}%)")
        return "| " + " | ".join(cells) + " |"

    header = ["Model or run", "RALSD (dB²)"] + [name for name, _, _ in BANDS]
    lines = [
        "# Where the spectrum score comes from",
        "",
        "RALSD compares how the variation of the predicted maps and of the true maps is",
        "spread over spatial scales. This table breaks each run's RALSD down by scale, on",
        f"the early-stopping years ({years_text}). Each cell gives the mean difference",
        "between the predicted and the true power spectrum in that band, in decibels, and",
        "in brackets the share of the run's RALSD that the band contributes. A positive",
        "difference means the predictions vary more than the truth at those scales (+3 dB",
        "is about twice the power); a negative one means they vary less, as a map that is",
        "too smooth does. Scales are wavelengths in cells of about 10 km. The last band",
        "exists only along the grid's diagonals. Produced by `scripts/spectrum_check.py`.",
        "",
        "| " + " | ".join(header) + " |",
        "|---" * len(header) + "|",
    ]

    # Each model's mean over its runs, in bold, then its runs.
    for model, group in groups.items():
        lines.append(table_row(f"**{model}: mean of {len(group)} runs**", group))
        lines += [table_row(row["name"], [row]) for row in group]

    lines += [
        "",
        "The shares are averaged over a model's runs, so a row's shares need not add up to",
        "exactly 100%. The RALSD of each run here equals the one in its `scores.json`.",
    ]

    # A note on the rows made from maps of single random draws, if there are any.
    if any(model.endswith("-draws") for model in groups):
        lines += [
            "",
            "A row with `-draws` in its name is not a prediction of the day's map. It is one",
            "random draw from each cell's predicted distribution, the cells drawn independently",
            "of each other, so neighbouring cells do not go together as they do in real rain.",
            "The row shows the result: much more variation than the truth at the smallest",
            "scales. The row above it, without `-draws`, is the mean of each distribution. The",
            "RALSD of a `-draws` row is that of the run's first saved map of draws; the",
            "`scores.json` holds the mean over several such maps.",
        ]

    lines += [
        "",
        f"Code at commit `{commit}`.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """Break down the RALSD of each run given on the command line."""
    parser = argparse.ArgumentParser(description="Break RALSD down by spatial scale.")
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="run folders")
    parser.add_argument(
        "--data-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/NZ_domain"
    )
    parser.add_argument(
        "--outputs-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/outputs"
    )
    parser.add_argument("--out", type=Path, default=Path("docs/spectrum_check.md"))
    parser.add_argument(
        "--draws",
        action="store_true",
        help="add a row for the saved map of single random draws of each run that has one",
    )
    args = parser.parse_args()

    # The early-stopping years: their rainfall is the truth.
    period, _ = load_evaluation_period(args.data_dir, "val")
    label = years_label(period)

    # Leave out the days with a missing input value, as the scores do.
    keep = torch.from_numpy(~period.nan_days)
    truth = period.y[keep].numpy()

    rows = []
    for run in args.runs:
        # The run's predictions for the period, as saved when it was scored.
        path = args.outputs_dir / run.name / f"pred_{label}.pt"
        if not path.exists():
            raise SystemExit(f"{path} not found: run scripts/evaluate.py for this run first.")
        pred = torch.load(path)[keep].numpy()

        summary = band_summary(ring_differences(truth, pred))

        # The breakdown must be of the number that was reported for the run.
        saved = json.loads((run / "scores.json").read_text())["val"]["domain"]["ralsd"]
        if abs(summary["ralsd"] - saved) > 1e-6 * max(1.0, saved):
            raise SystemExit(f"{run.name}: RALSD {summary['ralsd']} differs from saved {saved}.")

        rows.append({"name": run.name, **summary})

    # The saved maps of single random draws, each as a row of its own. The
    # name puts "-draws" before the seed, so that the rows of one network's
    # draws are grouped as a model of their own, after all the predictions.
    if args.draws:
        for run in args.runs:
            path = args.outputs_dir / run.name / f"draw_{label}.pt"
            if not path.exists():
                continue
            draw = torch.load(path)[keep].numpy()
            summary = band_summary(ring_differences(truth, draw))
            rows.append({"name": draws_name(run.name), **summary})

    # Show the table and save it.
    text = report(rows, label.replace("_", " to "), git_commit())
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"saved to {args.out}")


# Run `main` only when this file is run as a program, not when it is imported.
if __name__ == "__main__":
    main()
