"""Tests for ``scripts/draws_study.py``: one measurement, and the document's tables.

The measurement is made on a made-up period on the processor. The document is
written from made-up results, with numbers chosen so that the table's values
can be worked out by hand.
"""

import importlib.util
import re
from pathlib import Path
from types import ModuleType

import pytest
import torch

from .test_evaluate import LAND, constant_params, toy_period

# The script's file. It is not part of the installed package, so it is loaded
# from its path.
SCRIPT = Path(__file__).parents[1] / "scripts" / "draws_study.py"


def load_script() -> ModuleType:
    """Load ``scripts/draws_study.py`` as a module, without running its ``main``.

    Returns
    -------
    types.ModuleType
        The script's module, whose functions can then be called.
    """
    spec = importlib.util.spec_from_file_location("draws_study", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fewer_draws_are_scored_too_high_by_about_the_measured_gap():
    """Check the measured error of a small set of draws against a large set.

    The same distributions are scored from 5 draws and from 400. The estimate
    from 5 draws is clearly higher. Taking off the gap that `measure` reports
    (the spread term divided by N - 1) brings both to about the same number:
    the "fair" estimates agree to within 1%, while the plain ones differ by
    more than 10%.
    """
    script = load_script()
    period = toy_period()
    params = constant_params(0.5, 0.8, 5.0, tuple(period.y.shape))

    few = script.measure(params, period, LAND, n_draws=5, seed=0)
    many = script.measure(params, period, LAND, n_draws=400, seed=0)

    for area in ("domain", "land"):
        # The gap is positive, and `fair` is the estimate less the gap.
        assert few[area]["gap"] > 0
        assert few[area]["fair"] == pytest.approx(few[area]["crps"] - few[area]["gap"])

        # Plain estimates: more than 10% apart. Fair estimates: within 1%.
        assert few[area]["crps"] > 1.1 * many[area]["crps"]
        assert few[area]["fair"] == pytest.approx(many[area]["fair"], rel=1e-2)


def made_up_result(n_draws: int, seed: int, crps: float, gap: float) -> dict:
    """Make one result as `measure` would, the same for both areas.

    Parameters
    ----------
    n_draws : int
        The number of draws.
    seed : int
        The seed of the draws.
    crps : float
        The estimate, in mm/day.
    gap : float
        The amount by which it is too high.

    Returns
    -------
    dict
        The result, for an estimate that took 2 seconds.
    """
    area = {"crps": crps, "gap": gap, "fair": crps - gap}
    return {"n_draws": n_draws, "seed": seed, "seconds": 2.0, "domain": area, "land": dict(area)}


def test_report_gives_noise_and_error_for_each_number_of_draws():
    """Check one row of each table against values worked out by hand.

    With 10 draws, three seeds give 1.9, 2.0 and 2.1 mm/day: the mean is 2.0
    and the standard deviation 0.1. Each is too high by 0.2, which is 10% of
    the mean, so the fair estimate is 1.8.
    """
    script = load_script()
    by_seed = [made_up_result(10, seed, crps, 0.2) for seed, crps in enumerate([1.9, 2.0, 2.1])]
    results = {
        "first_run": "net-seed0",
        "by_seed": by_seed,
        # Two runs with one seed each: 2.0 and 3.0, so mean 2.5 and SD 0.7071.
        "by_run": {
            "net-seed0": [made_up_result(10, 0, 2.0, 0.2)],
            "net-seed1": [made_up_result(10, 0, 3.0, 0.2)],
        },
        "climatology": {"domain": 2.5, "land": 5.0},
        "compare": {"domain": 2.2, "land": 3.1},
        "compare_name": "other-net",
        "device_name": "a card",
        "torch_version": "2.15.0",
        "peak_card_gb": 1.5,
        "commit": "abc",
    }
    lines = script.report(results).splitlines()

    # The table by seed: draws, then for each area the mean, the SD over
    # seeds, the gap with its share, and the fair estimate; then the seconds.
    area = "2.0000 | 0.10000 | 0.2000 (10.00%) | 1.8000"
    assert f"| 10 | {area} | {area} | 2.0 |" in lines

    # The table across runs: mean, SD over runs and fair estimate for each area.
    assert "| 10 | 2.5000 | 0.7071 | 2.3000 | 2.5000 | 0.7071 | 2.3000 |" in lines

    # The numbers to compare with are given.
    assert "- climatology's CRPS: 2.5000; 5.0000" in lines


@pytest.mark.parametrize(("has_card", "expected"), [(True, "cuda"), (False, "cpu")])
def test_the_script_falls_back_to_the_processor(has_card, expected, monkeypatch):
    """Check that the script computes on the card if there is one, else on the processor."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: has_card)
    script = load_script()

    assert script.parse_args(["--runs", "runs/x"]).device == expected
    assert script.parse_args(["--runs", "runs/x", "--device", "cpu"]).device == "cpu"


def test_the_hand_written_section_quotes_only_numbers_from_the_tables_above():
    """Check the document's last section against the tables it reads.

    The section on the number of draws is written by hand, and the script
    keeps it when it writes the tables again. Every number with a decimal
    point in it must therefore be one that the part above it holds, so that
    tables made from new runs cannot leave old numbers in the text. The test
    does not check that a number is quoted for the right row or column.
    """
    script = load_script()
    text = (SCRIPT.parents[1] / "docs" / "crps_draws.md").read_text()

    # Split the document where the hand-written section starts.
    kept = script.kept_section(text)
    assert kept, "the document has no hand-written section"
    tables = text[: text.index(kept)]

    # The numbers with a decimal point in each part.
    quoted = set(re.findall(r"\d+\.\d+", kept))
    printed = set(re.findall(r"\d+\.\d+", tables))
    assert quoted - printed == set()
