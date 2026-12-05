"""Tests of ``scripts/figures.py``: the check it makes before a test period is touched.

The figures themselves are pictures and are looked at, not tested. What is
tested here is the one rule the script has to keep: a network is run on a day
of a test period only if it was already scored on that period as a final model.
"""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

# The script's file. It is not part of the installed package, so it is loaded
# from its path.
SCRIPT = Path(__file__).parents[1] / "scripts" / "figures.py"


def load_script() -> ModuleType:
    """Load ``scripts/figures.py`` as a module, without running its ``main``.

    Returns
    -------
    types.ModuleType
        The script's module, whose functions can then be called.
    """
    spec = importlib.util.spec_from_file_location("figures_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("period", ["test_hist", "test_future"])
def test_a_distribution_is_not_drawn_for_an_unscored_test_period(period, tmp_path):
    """Check that a run not scored on a test period is refused for that period."""
    script = load_script()

    # A run with no scores file at all, then one scored only on the
    # early-stopping years: neither may be run on a test-period day.
    run_dir = tmp_path / "unet-bg-seed0"
    run_dir.mkdir()
    with pytest.raises(SystemExit) as stopped:
        script.check_distribution_run(run_dir, period)
    assert "--final" in str(stopped.value.code)

    (run_dir / "scores.json").write_text(json.dumps({"val": {"domain": {"crps": 1.5}}}))
    with pytest.raises(SystemExit):
        script.check_distribution_run(run_dir, period)

    # Once the run has an entry for that period, it is let through.
    (run_dir / "scores.json").write_text(json.dumps({"val": {}, period: {"domain": {}}}))
    script.check_distribution_run(run_dir, period)


def test_the_early_stopping_years_need_no_scores(tmp_path):
    """Check that any run's distribution may be drawn for the early-stopping years."""
    script = load_script()
    run_dir = tmp_path / "unet-bg-seed0"
    run_dir.mkdir()

    # No scores file, and no error.
    script.check_distribution_run(run_dir, "val")
