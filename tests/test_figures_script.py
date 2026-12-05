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


def made_up_run(folder: Path, kind: str) -> Path:
    """Write the settings file of a run, which is all the check reads besides the scores.

    Parameters
    ----------
    folder : pathlib.Path
        The folder that holds the run's folder.
    kind : str
        What the network outputs: ``"bg"`` for a distribution, ``"mse"`` for
        one value per cell.

    Returns
    -------
    pathlib.Path
        The run's folder.
    """
    run_dir = folder / f"unet-{kind}-seed0"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(json.dumps({"model": "unet", "kind": kind}))
    return run_dir


@pytest.mark.parametrize("period", ["test_hist", "test_future"])
def test_a_distribution_is_not_drawn_for_an_unscored_test_period(period, tmp_path):
    """Check that a run not scored on a test period is refused for that period."""
    script = load_script()

    # A run with no scores file at all, then one scored only on the
    # early-stopping years: neither may be run on a test-period day.
    run_dir = made_up_run(tmp_path, "bg")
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

    # No scores file, and no error.
    script.check_distribution_run(made_up_run(tmp_path, "bg"), "val")


@pytest.mark.parametrize("period", ["val", "test_hist"])
def test_a_single_value_run_has_no_distribution_to_draw(period, tmp_path):
    """Check that a network with one value per cell is refused before anything is loaded."""
    script = load_script()

    # Even a run that was scored on the period: it has no distribution.
    run_dir = made_up_run(tmp_path, "mse")
    (run_dir / "scores.json").write_text(json.dumps({period: {"domain": {}}}))
    with pytest.raises(SystemExit) as stopped:
        script.check_distribution_run(run_dir, period)
    assert "does not predict a distribution" in str(stopped.value.code)
