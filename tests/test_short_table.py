"""Tests of the script that writes the short table of test-year scores.

The first test runs on a few made-up numbers. The second reads
``docs/results.md`` and the saved summary of the real runs, and checks that the
one holds the table made from the other, so that the page cannot drift from the
saved numbers.
"""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "short_table.py"


@pytest.fixture(scope="module")
def short_table() -> ModuleType:
    """Load the script as a module, so that its functions can be called."""
    spec = importlib.util.spec_from_file_location("short_table", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def made_up_summary(short_table: ModuleType) -> dict:
    """Give a summary with the layout of the saved one and easy numbers.

    Every model gets the same scores, except that the first has a wet bias and
    the others a dry one, so that both signs are printed.

    Parameters
    ----------
    short_table : types.ModuleType
        The script, for its list of models.

    Returns
    -------
    dict
        ``{"models": {name: {"summary": {area: {score: {"mean": value}}}}}}``.
    """
    models = {}
    for i, (name, _) in enumerate(short_table.MODELS):
        # One set of scores for the whole domain and one for land.
        domain = {
            "crps": {"mean": 1.2345},
            "skill": {"mean": 0.4321},
            "mae": {"mean": 2.005},
            "rmse": {"mean": 5.0},
            "bias_mean": {"mean": 0.071 if i == 0 else -0.2},
            "bias_rx1day": {"mean": -24.6},
            "ralsd": {"mean": 94.06},
        }
        # RALSD exists for the whole domain only.
        land = {k: {"mean": v["mean"] * 2} for k, v in domain.items() if k != "ralsd"}
        models[name] = {"summary": {"domain": domain, "land": land}}
    return {"models": models}


def test_table_formats_each_kind_of_number(short_table: ModuleType) -> None:
    """Signs, decimal places and the two areas come out as the page shows them."""
    lines = short_table.table(made_up_summary(short_table)).splitlines()

    # A heading row, a rule, and one row for each score.
    assert len(lines) == 2 + len(short_table.ROWS)
    assert lines[0].startswith("| Score | Climatology | DeepESD | U-Net |")

    # Each cell is "whole domain / land", to two decimal places.
    assert "| 1.23 / 2.47 |" in lines[2]

    # A bias carries its sign, with a true minus sign for a dry bias.
    bias = next(line for line in lines if line.startswith("| Bias of mean rainfall"))
    assert "| +0.07 / +0.14 |" in bias
    assert "| −0.20 / −0.40 |" in bias

    # The yearly maximum is in whole millimetres.
    rx1day = next(line for line in lines if "Rx1day" in line)
    assert "| −25 / −49 |" in rx1day

    # RALSD has one value, for the whole domain.
    ralsd = next(line for line in lines if line.startswith("| RALSD"))
    assert "| 94.1 |" in ralsd and "/" not in ralsd.split("|", 2)[2]


def test_the_results_page_holds_the_short_table_of_the_saved_summary(
    short_table: ModuleType,
) -> None:
    """The page's short table is the one made from ``runs/summary_test_hist.json``."""
    summary = json.loads((ROOT / "runs" / "summary_test_hist.json").read_text())
    page = (ROOT / "docs" / "results.md").read_text()
    assert short_table.table(summary) in page
