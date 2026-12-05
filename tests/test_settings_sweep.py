"""Tests for ``scripts/settings_sweep.py``: its record keeping and its tables.

Nothing is trained here. The tests use made-up runs with losses chosen so that
the right answer can be worked out by hand.
"""

import argparse
import importlib.util
import json
from pathlib import Path
from types import ModuleType

# The script's file. It is not part of the installed package, so it is loaded
# from its path.
SCRIPT = Path(__file__).parents[1] / "scripts" / "settings_sweep.py"


def load_script() -> ModuleType:
    """Load ``scripts/settings_sweep.py`` as a module, without running its ``main``.

    Returns
    -------
    types.ModuleType
        The script's module, whose functions can then be called.
    """
    spec = importlib.util.spec_from_file_location("settings_sweep", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def made_up_run(seed: int, patience: int, val_losses: list[float], **changes) -> dict:
    """Make a run's record as `train_once` would, from a list of losses.

    Parameters
    ----------
    seed : int
        The run's seed.
    patience : int
        The run's patience.
    val_losses : list of float
        The early-stopping loss after each epoch.
    **changes
        Any other field to set, for example ``spread_between_days=0.0``.

    Returns
    -------
    dict
        The record: a U-Net at learning rate 1e-3 with a limit of 600 epochs,
        60 seconds long, with a healthy spread between days.
    """
    run = {
        "model": "unet",
        "lr": 1e-3,
        "patience": patience,
        "seed": seed,
        "max_epochs": 600,
        "epochs": len(val_losses),
        "best_epoch": val_losses.index(min(val_losses)) + 1,
        "best_val": min(val_losses),
        "seconds": 60.0,
        "peak_card_gb": 2.9,
        "spread_between_days": 5.0,
        "val_losses": val_losses,
        "commit": "abc",
    }
    run.update(changes)
    return run


def made_up_results(runs: list[dict]) -> dict:
    """Wrap runs as the content of a results file.

    Parameters
    ----------
    runs : list of dict
        Records from `made_up_run`.

    Returns
    -------
    dict
        The runs with the facts a results file stores beside them.
    """
    return {
        "model": "unet",
        "runs": runs,
        "references": {"monthly_mean": 68.74, "all_days_mean": 69.12},
        "torch_version": "2.15.0",
        "device_name": "a card",
    }


def test_add_run_keeps_the_runs_already_saved(tmp_path):
    """Check that each finished run is added to the file without losing the others.

    A comparison takes hours and several copies of the script may share one
    file, so every run is written as soon as it ends, by reading the file,
    adding the run and writing it back.
    """
    script = load_script()
    path = tmp_path / "sweeps" / "unet.json"

    # No file yet: no runs.
    assert script.saved_runs(path) == []

    # Add two runs, one after the other, as two sessions would.
    script.add_run(path, made_up_run(0, 5, [3.0, 2.0]), {"model": "unet"})
    script.add_run(path, made_up_run(1, 5, [3.0, 2.5]), {"model": "unet", "torch_version": "x"})

    # Both are in the file, in the order they were added, with the facts.
    runs = script.saved_runs(path)
    assert [run["seed"] for run in runs] == [0, 1]
    assert script.json.loads(path.read_text())["torch_version"] == "x"


def test_settings_table_gives_mean_spread_and_problem_runs():
    """Check one row of the table by setting against values worked out by hand.

    Three runs of one setting reach 2.0, 3.0 and 4.0: the mean is 3.00 and the
    standard deviation (dividing by N - 1) is 1.00. One of them gives the same
    map every day (spread 0) and one used up all 600 epochs.
    """
    script = load_script()
    runs = [
        made_up_run(0, 5, [5.0, 2.0]),
        made_up_run(1, 5, [5.0, 3.0], spread_between_days=0.0),
        made_up_run(2, 5, [5.0, 4.0], epochs=600),
    ]
    lines = script.settings_tables(made_up_results(runs))

    # Learning rate, patience, runs, mean, SD, lowest, highest, epochs, minutes,
    # dead runs, runs that reached the limit.
    assert "| 1e-03 | 5 | 3 | 3.00 | 1.00 | 2.00 | 4.00 | 2 to 600 | 1.0 | 1 | 1 |" in lines


def test_replay_table_cuts_long_runs_off_where_a_short_patience_would():
    """Check the losses and epochs of a long run cut off at a patience of 5.

    The run below reaches 4.0 in its 2nd epoch, then goes 5 epochs without
    beating it, and only then finds 1.0. A patience of 5 would have stopped
    after epoch 7 with 4.0; the patience of 15 it was run with found the 1.0.
    """
    script = load_script()
    losses = [6.0, 4.0, 5.0, 5.0, 5.0, 5.0, 5.0, 1.0, 2.0]
    lines = script.replay_table(made_up_results([made_up_run(0, 15, losses)]))

    # Cut off at 5: loss 4.00 after 7 epochs. Cut off at 15: not shorter than
    # the run's own patience, so a dash. As run: 1.00 after 9 epochs.
    assert "| 1e-03 | 15 | 1 | 4.00 (7) | – | 1.00 (9) |" in lines


def test_replay_table_is_empty_without_long_runs():
    """Check that runs with a patience of 5 alone give no replay section."""
    script = load_script()
    assert script.replay_table(made_up_results([made_up_run(0, 5, [3.0, 2.0])])) == []


def test_final_runs_table_pairs_runs_by_learning_rate_and_seed():
    """Check that a final run is set beside the new runs of its own seed only."""
    script = load_script()

    # A final run from seed 1 with a patience of 5, and new runs from seeds 0
    # and 1 with a patience of 15.
    final = {"model": "unet", "lr": 1e-3, "seed": 1, "patience": 5, "val_losses": [4.0, 3.0, 3.5]}
    runs = [made_up_run(0, 15, [9.0, 8.0]), made_up_run(1, 15, [4.0, 3.0, 3.5, 2.0])]
    lines = script.final_runs_table(made_up_results(runs), [final])

    # Seed 1's final run (3.00 after 3 epochs) beside seed 1's new run (2.00
    # after 4 epochs). Seed 0's new run has no final run and is not listed.
    assert "| 1e-03 | 1 | 3.00 (3) | 5 | 2.00 (4) |" in lines
    assert not any("8.00" in line for line in lines)


def test_writing_the_report_again_keeps_the_hand_written_section(tmp_path):
    """Check that the report step carries over the section written by hand.

    The tables are produced by the script; the choice made from them is written
    by a person at the end of the same document. Producing the tables again
    must replace the tables and leave that section as it was.
    """
    sweep = load_script()

    # A results file with one made-up run, as the run step would save it.
    results_path = tmp_path / "results.json"
    results_path.write_text(json.dumps(made_up_results([made_up_run(0, 5, [3.0, 2.0, 2.5])])))

    # An existing document: old tables, then the hand-written section.
    out = tmp_path / "sweep.md"
    chosen = "## Settings chosen\n\nLearning rate 1e-3, by hand.\n"
    out.write_text("# Old title\n\nold numbers\n\n" + chosen)

    # Write the report over it.
    sweep.write_report(argparse.Namespace(results=[results_path], final_runs=[], out=out))
    text = out.read_text()

    # The old tables are gone, the new ones are there, and the section is kept
    # once, at the end.
    assert "old numbers" not in text
    assert text.startswith("# Comparing training settings")
    assert text.endswith(chosen)
    assert text.count("## Settings chosen") == 1

    # Writing it a second time changes nothing.
    sweep.write_report(argparse.Namespace(results=[results_path], final_runs=[], out=out))
    assert out.read_text() == text
