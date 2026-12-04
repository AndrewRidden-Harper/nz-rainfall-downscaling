"""Tests for the command line of ``scripts/evaluate.py``.

The script guards the test years: they are scored once per final model, so it
must refuse a test period unless ``--final`` is given. These tests only read
the command line. Nothing is loaded or scored.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

# The script's file. It is not part of the installed package, so it is loaded
# from its path.
SCRIPT = Path(__file__).parents[1] / "scripts" / "evaluate.py"


def load_script() -> ModuleType:
    """Load ``scripts/evaluate.py`` as a module, without running its ``main``.

    Returns
    -------
    types.ModuleType
        The script's module, whose ``parse_args`` function can then be called.
    """
    # Describe the module by its file, make an empty module from the
    # description, then run the file's code inside it.
    spec = importlib.util.spec_from_file_location("evaluate_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("period", ["test_hist", "test_future"])
def test_test_period_is_refused_without_final(period, monkeypatch, capsys):
    """Check that asking for a test period without ``--final`` stops the script.

    This is the guard that keeps the test years a fair exam: scoring them has
    to be a deliberate act, not the result of a mistyped option.
    """
    script = load_script()

    # Pretend the script was started with these words on the command line.
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--climatology", "--period", period])

    # `argparse` reports a command-line error by exiting with status 2.
    with pytest.raises(SystemExit) as stopped:
        script.parse_args()
    assert stopped.value.code == 2

    # The message tells the user what is missing.
    assert "--final" in capsys.readouterr().err


def test_test_period_is_accepted_with_final(monkeypatch):
    """Check that ``--final`` lets a test period through."""
    script = load_script()
    monkeypatch.setattr(
        sys, "argv", ["evaluate.py", "--climatology", "--period", "test_hist", "--final"]
    )

    # The command line is accepted, and says what was asked for.
    args = script.parse_args()
    assert args.period == "test_hist"
    assert args.final is True


def test_early_stopping_years_need_no_confirmation(monkeypatch):
    """Check that the default period is the early-stopping years, with no ``--final``."""
    script = load_script()
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--climatology"])

    # With no period given, the early-stopping years ("val") are scored.
    args = script.parse_args()
    assert args.period == "val"
    assert args.final is False
