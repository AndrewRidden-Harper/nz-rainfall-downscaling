"""Measure how much rain is added by setting a network's negative outputs to zero.

A network trained on squared error can output negative numbers, and rain cannot
be negative, so predictions are made by replacing negative outputs with 0
(`nzrain.models.predict_rain`). That replacement only ever raises values, so it
raises the mean. This script measures by how much, for each run given, on the
early-stopping years (1979 to 1980):

- the mean of the network's raw outputs, against the mean of the true rainfall;
- the share of raw outputs that are negative;
- the mean after negative outputs are set to 0.

A network that predicts a Bernoulli-gamma distribution (kind ``"bg"``) has no
such step: its prediction is the mean of each distribution, which cannot be
negative. Its rows show that mean as the "raw output", so that its bias can be
read beside the others'; nothing is set to 0 and nothing is added. Such a
distribution counts an amount of 1 mm or less as no rain, so its mean leaves
that rain out. The script measures how much of the true mean it is.

It prints the results as a table and writes them to ``docs/wet_bias_check.md``.
Runs that differ only in their seed are grouped as one model, and each model's
rows end with the mean over its runs. Only the fitting years and the
early-stopping years are read.

Usage:
    uv run python scripts/wet_bias_check.py --runs runs/deepesd-mse-seed* runs/unet-mse-seed*
    uv run python scripts/wet_bias_check.py \
        --runs runs/deepesd-mse-p15-seed? runs/unet-mse-seed? runs/unet-bg-lr3e4-seed?
"""

import argparse
import json
import re
from pathlib import Path

import torch

from nzrain.data import load_static, load_training_split
from nzrain.losses import WET_THRESHOLD, bg_mean
from nzrain.models import build_model
from nzrain.runs import git_commit


def rain_before_clipping(out: torch.Tensor, kind: str) -> torch.Tensor:
    """Turn a network's output into rainfall, without setting anything to 0.

    Parameters
    ----------
    out : torch.Tensor, shape (B, C, H, W)
        The network's output for B days: one channel for kind ``"mse"``, three
        for kind ``"bg"``.
    kind : str
        ``"mse"`` or ``"bg"``.

    Returns
    -------
    torch.Tensor, shape (B, H, W)
        For ``"mse"``, the single channel as it is, negative values included.
        For ``"bg"``, the mean of each predicted distribution, which is never
        negative.

    Examples
    --------
    >>> rain_before_clipping(torch.tensor([[[[-1.0, 2.0]]]]), "mse")
    tensor([[[-1.,  2.]]])

    A 40% chance of a wet day that averages 1 + 0.8 x 10 = 9 mm: a mean of 3.6 mm.

    >>> params = torch.tensor([0.4, 0.8, 10.0]).view(1, 3, 1, 1)
    >>> rain_before_clipping(params, "bg")
    tensor([[[3.6000]]])
    """
    # `[:, 0]` drops the channel axis: (B, 1, H, W) becomes (B, H, W).
    return bg_mean(out) if kind == "bg" else out[:, 0]


def output_means(
    raw: torch.Tensor,
    truth: torch.Tensor,
) -> dict:
    """Summarise a network's raw outputs before and after negatives are set to 0.

    Parameters
    ----------
    raw : torch.Tensor, shape (T, H, W)
        The network's outputs for T days, as they come out: some are negative.
    truth : torch.Tensor, shape (T, H, W)
        The rainfall that fell on those days, in mm/day.

    Returns
    -------
    dict
        ``true_mean`` (mm/day), ``raw_mean``, ``negative_share`` (the fraction
        of outputs below 0), ``clipped_mean`` (the mean after negatives are set
        to 0), ``raw_bias`` and ``clipped_bias`` (each mean minus the true
        mean), ``added`` (``clipped_mean`` minus ``raw_mean``) and
        ``true_mean_small``: the part of ``true_mean`` that fell in amounts of
        1 mm or less (the mean over all days and cells of the rain that fell,
        with amounts above 1 mm counted as 0).

    Examples
    --------
    Outputs of -1, 1 and 3 mm against a truth of 1 mm everywhere. The raw mean
    is exactly right; setting the -1 to 0 raises the mean by a third:

    >>> raw = torch.tensor([[[-1.0, 1.0, 3.0]]])
    >>> truth = torch.ones(1, 1, 3)
    >>> result = output_means(raw, truth)
    >>> round(result["raw_bias"], 3), round(result["added"], 3)
    (0.0, 0.333)
    """
    # The means are taken in 64-bit numbers: adding up millions of 32-bit
    # values loses digits that matter for a difference of a hundredth of a mm.
    true_mean = truth.double().mean().item()
    raw_mean = raw.double().mean().item()

    # Replace negative outputs by 0, as `predict_rain` does, and average again.
    clipped_mean = raw.clamp(min=0).double().mean().item()

    # The true rain that fell in small amounts: keep the values at or under
    # the wet-day threshold, put 0 for the others, and average over everything.
    small = torch.where(truth <= WET_THRESHOLD, truth, torch.zeros_like(truth))
    true_mean_small = small.double().mean().item()

    return {
        "true_mean": true_mean,
        "raw_mean": raw_mean,
        # `raw < 0` is True or False per value; its mean is the share of Trues.
        "negative_share": (raw < 0).double().mean().item(),
        "clipped_mean": clipped_mean,
        "raw_bias": raw_mean - true_mean,
        "clipped_bias": clipped_mean - true_mean,
        "added": clipped_mean - raw_mean,
        "true_mean_small": true_mean_small,
    }


def report(rows: list[dict], commit: str) -> str:
    """Write the results as a short Markdown document.

    Parameters
    ----------
    rows : list of dict
        One result of `output_means` per run, each with the run's ``name`` added.
    commit : str
        The Git commit of the code that made the table, for the record.

    Returns
    -------
    str
        The document's text: what was measured, then one table row per run.
        Runs that differ only in their seed are kept together, and each such
        group ends with a row holding the mean over its runs.
    """
    # The columns to average over a model's runs.
    keys = ["raw_mean", "raw_bias", "negative_share", "clipped_mean", "clipped_bias", "added"]

    # Group the runs by model: the run's name without its seed. A dict keeps
    # the groups in the order in which their first run appears.
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(re.sub(r"-seed\d+$", "", row["name"]), []).append(row)

    lines = [
        "# Where the networks' wet bias comes from",
        "",
        "A network trained on squared error can output negative numbers. Predictions are",
        "made by setting those to 0, which can only raise the mean. The table shows, for",
        "each run, the mean of the raw outputs and the mean after negative outputs are set",
        "to 0, on the early-stopping years (1979 to 1980). The true mean rainfall of those",
        f"years is {rows[0]['true_mean']:.3f} mm/day. Produced by `scripts/wet_bias_check.py`.",
        "",
        "A run with `bg` in its name predicts a Bernoulli-gamma distribution at every cell.",
        'Its "raw output" here is the mean of each distribution, which cannot be negative,',
        "so nothing is set to 0 and nothing is added. Such a distribution counts an amount",
        "of 1 mm or less as no rain, so its mean leaves that rain out. Of the true mean,",
        f"{rows[0]['true_mean_small']:.3f} mm/day falls in amounts of 1 mm or less: a `bg` run "
        "whose distributions",
        "were exactly right for larger amounts would still have a bias of that size, with a",
        "minus sign.",
        "",
        "| Run | Raw mean | Raw bias | Share negative | Mean after setting to 0 | Bias after "
        "| Added by setting to 0 |",
        "|---|---|---|---|---|---|---|",
    ]

    def table_row(name: str, r: dict) -> str:
        """Format one row of the table: means in mm/day, the share in percent."""
        return (
            f"| {name} | {r['raw_mean']:.3f} | {r['raw_bias']:+.3f} | "
            f"{100 * r['negative_share']:.1f}% | {r['clipped_mean']:.3f} | "
            f"{r['clipped_bias']:+.3f} | {r['added']:+.3f} |"
        )

    # For each model: one row per run, then the mean over its runs in bold.
    for model, group in groups.items():
        lines += [table_row(row["name"], row) for row in group]
        mean = {key: sum(row[key] for row in group) / len(group) for key in keys}
        lines.append(table_row(f"**{model}: mean of {len(group)} runs**", mean))

    lines += [
        "",
        "Means and biases are in mm/day, over all days and all cells of the domain. A bias",
        "is the mean minus the true mean.",
        "",
        f"Code at commit `{commit}`.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """Measure each run given on the command line, print the table and save it."""
    parser = argparse.ArgumentParser(description="Raw outputs against outputs with negatives at 0.")
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="run folders")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--data-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/NZ_domain"
    )
    parser.add_argument("--out", type=Path, default=Path("docs/wet_bias_check.md"))
    args = parser.parse_args()
    device = torch.device(args.device)

    # The early-stopping years, with scaled inputs, and the terrain (for
    # networks that use it), moved to the device.
    _, val, _ = load_training_split(args.data_dir)
    terrain, terrain64, _ = load_static(args.data_dir)
    val = val.to(device)
    terrain, terrain64 = terrain.to(device), terrain64.to(device)

    rows = []
    for run in sorted(args.runs):
        # The run's settings say which network to build.
        config = json.loads((run / "config.json").read_text())

        # Build the network and fill it with the saved weights of its best epoch.
        model = build_model(config["model"], config["kind"])
        model.load_state_dict(torch.load(run / "checkpoints" / "best.pt", map_location=device))
        model.to(device)
        model.eval()

        # The raw outputs for every day, without recording gradients. The days
        # go through the network 256 at a time, because the U-Net's feature
        # maps for all 730 days at once would not fit in the card's memory.
        # Each block's output is turned into rainfall, (B, H, W), with nothing
        # set to 0.
        with torch.no_grad():
            parts = [
                rain_before_clipping(
                    model(val.x[start : start + 256], terrain, terrain64), config["kind"]
                )
                for start in range(0, len(val.x), 256)
            ]

        # Join the blocks back into one tensor of all days: (T, H, W).
        raw = torch.cat(parts)

        rows.append({"name": run.name, **output_means(raw, val.y)})

    # Show the table and save it.
    text = report(rows, git_commit())
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"saved to {args.out}")


# Run `main` only when this file is run as a program, not when it is imported.
if __name__ == "__main__":
    main()
