"""Print the README's table of test-year scores from the saved summary.

The README shows a handful of the scores of 1981 to 2000, one row per score
and one column per model. This script makes that table from
``runs/summary_test_hist.json``, the file that ``scripts/summarise.py`` writes,
so that no number in it is typed by hand. A test (``tests/test_readme.py``)
checks that the README holds exactly the table printed here.

It trains nothing and scores nothing.

Usage:
    uv run python scripts/readme_table.py
"""

import argparse
import json
from pathlib import Path

# The models, in the order of the table's columns: each one's name in the
# summary file, and its name for people.
MODELS = [
    ("climatology", "Climatology"),
    ("deepesd-mse-p15", "DeepESD"),
    ("unet-mse", "U-Net"),
    ("deepesd-bg", "Bernoulli-gamma DeepESD"),
    ("unet-bg-lr3e4", "Bernoulli-gamma U-Net"),
]

# The rows: each score's name in the summary file, its name for people, the
# decimal places to show, whether to print a plus sign on a positive value (for
# a bias, where the sign is the point), and the areas it exists for.
ROWS = [
    ("crps", "CRPS (mm/day)", 2, False, ("domain", "land")),
    ("skill", "CRPS skill against climatology", 2, False, ("domain", "land")),
    ("mae", "MAE (mm/day)", 2, False, ("domain", "land")),
    ("rmse", "RMSE (mm/day)", 2, False, ("domain", "land")),
    ("bias_mean", "Bias of mean rainfall (mm/day)", 2, True, ("domain", "land")),
    (
        "bias_rx1day",
        "Bias of the wettest day of the year, Rx1day (mm)",
        0,
        True,
        ("domain", "land"),
    ),
    ("ralsd", "RALSD (dB²), whole domain only", 1, False, ("domain",)),
]


def show(value: float, places: int, signed: bool) -> str:
    """Write one number as the table shows it.

    Parameters
    ----------
    value : float
        The number.
    places : int
        Decimal places to keep.
    signed : bool
        Whether a positive number gets a plus sign.

    Returns
    -------
    str
        The number as text, with a true minus sign (−) in place of a hyphen.
    """
    # "+" in the format asks for a sign on positive numbers as well.
    text = f"{value:+.{places}f}" if signed else f"{value:.{places}f}"

    # A number that rounds to zero is written without a sign.
    if float(text) == 0:
        text = f"{0:.{places}f}"

    # The documents use the minus sign, which is as wide as a plus sign.
    return text.replace("-", "−")


def table(summary: dict) -> str:
    """Make the Markdown table of the README from a summary of scores.

    Each cell holds the mean over a model's runs: the whole domain first, then
    land only, separated by a slash. A score that exists for one area only
    has one number.

    Parameters
    ----------
    summary : dict
        The contents of ``runs/summary_test_hist.json``:
        ``summary["models"][name]["summary"][area][score]["mean"]``.

    Returns
    -------
    str
        The table, one line per row, without a final line break.
    """
    # The heading row and the rule under it.
    lines = [
        "| Score | " + " | ".join(title for _, title in MODELS) + " |",
        "|---|" + "---|" * len(MODELS),
    ]

    for key, title, places, signed, areas in ROWS:
        cells = []
        for name, _ in MODELS:
            scores = summary["models"][name]["summary"]
            # One number for each area the score exists for.
            values = [show(scores[area][key]["mean"], places, signed) for area in areas]
            cells.append(" / ".join(values))
        lines.append(f"| {title} | " + " | ".join(cells) + " |")

    return "\n".join(lines)


def main() -> None:
    """Read the summary file and print the table."""
    parser = argparse.ArgumentParser(description="Print the README's table of test-year scores.")
    parser.add_argument("--summary", type=Path, default=Path("runs/summary_test_hist.json"))
    args = parser.parse_args()

    print(table(json.loads(args.summary.read_text())))


if __name__ == "__main__":
    main()
