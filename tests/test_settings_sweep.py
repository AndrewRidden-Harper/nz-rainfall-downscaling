"""Tests for ``scripts/settings_sweep.py``: its record keeping and its tables.

Nothing is trained here. The tests use made-up runs with losses chosen so that
the right answer can be worked out by hand.
"""

import argparse
import fcntl
import importlib.util
import json
import sys
import threading
import time
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch

from nzrain.data import Period
from nzrain.losses import bernoulli_gamma_nll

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

    # Learning rate, patience, runs, mean, SD, lowest, highest, mean absolute
    # error (not recorded for these runs), epochs, minutes, failed runs, dead
    # runs, runs that reached the limit.
    assert "| 1e-03 | 5 | 3 | 3.00 | 1.00 | 2.00 | 4.00 | – | 2 to 600 | 1.0 | 0 | 1 | 1 |" in lines


def test_settings_table_counts_failed_runs_and_leaves_them_out():
    """Check that a run whose loss stopped being finite is counted, not averaged.

    Two runs finish at 2.0 and 4.0 and a third fails. The row must give the
    mean of the two (3.00), say that there were three runs and that one failed,
    and the failed run must have its own row in the list of every run.
    """
    script = load_script()
    failed = {
        "model": "unet",
        "kind": "mse",
        "lr": 1e-3,
        "patience": 5,
        "seed": 2,
        "max_epochs": 600,
        "failed": True,
        "error": "The loss is not finite at epoch 3; try a lower lr",
        "seconds": 12.0,
    }
    runs = [
        made_up_run(0, 5, [5.0, 2.0], val_mae=2.0),
        made_up_run(1, 5, [5.0, 4.0], val_mae=3.0),
        failed,
    ]
    lines = script.settings_tables(made_up_results(runs))

    # Mean 3.00 and SD 1.41 of the two finished runs; their mean absolute
    # errors average 2.500; one failed run; none dead or at the limit.
    row = "| 1e-03 | 5 | 3 | 3.00 | 1.41 | 2.00 | 4.00 | 2.500 | 2 | 1.0 | 1 | 0 | 0 |"
    assert row in lines
    assert any(
        line.startswith("| 1e-03 | 5 | 2 | failed: The loss is not finite") for line in lines
    )

    # The table of longer runs cut off earlier also leaves the failed run out.
    longer = [made_up_run(0, 30, [5.0, 2.0]), dict(failed, patience=30)]
    replay = script.replay_table(made_up_results(longer))
    assert any(line.startswith("| 1e-03 | 30 | 1 |") for line in replay)


def test_distribution_network_gets_its_own_title_and_more_decimals():
    """Check the tables of a network trained with the negative log-likelihood.

    Its losses differ between settings only in the third and fourth decimal
    places, so they are shown with four, and its headings say which U-Net it is.
    """
    script = load_script()
    results = made_up_results([made_up_run(0, 30, [1.5, 1.23456]), made_up_run(1, 30, [1.5, 1.2])])
    results["kind"] = "bg"
    lines = script.settings_tables(results)

    assert lines[0] == "## U-Net, Bernoulli-gamma: lowest early-stopping loss by setting"
    assert any("| 1.2173 |" in line for line in lines)


def test_monthly_distribution_reference_matches_the_loss_of_its_own_parameters():
    """Check the weather-blind distribution against parameters worked out by hand.

    One cell and one calendar month. The fitting days hold 0, 0, 3 and 5 mm: half
    of them are wet, and the amounts above 1 mm are 2 and 4, with mean 3 and
    variance 1. The gamma with that mean and variance has shape 9 and scale 1/3.
    The reference must equal the loss of those three parameters on the
    early-stopping days.
    """
    script = load_script()

    def period(rain: list[float]) -> Period:
        """Wrap a list of daily rainfall at one cell, all in January."""
        n = len(rain)
        return Period(
            x=torch.zeros(n, 1, 1, 1),
            y=torch.tensor(rain).view(n, 1, 1),
            time=np.arange(n),
            years=np.full(n, 2000),
            months=np.ones(n, dtype=int),
            nan_days=np.zeros(n, dtype=bool),
        )

    fit, val = period([0.0, 0.0, 3.0, 5.0]), period([0.0, 2.5, 6.0])

    # The same three parameters for each of the three early-stopping days.
    params = torch.tensor([0.5, 9.0, 1 / 3]).view(1, 3, 1, 1).expand(3, 3, 1, 1)
    expected = bernoulli_gamma_nll(params, val.y).item()

    assert script.monthly_bg_nll(fit, val) == pytest.approx(expected, rel=1e-5)


def test_replay_table_cuts_long_runs_off_where_a_short_patience_would():
    """Check the losses and epochs of a long run cut off at a patience of 5.

    The run below reaches 4.0 in its 2nd epoch, then goes 5 epochs without
    going below it, and only then finds 1.0. A patience of 5 would have stopped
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


def test_only_a_loss_that_is_not_finite_counts_as_a_failed_run(monkeypatch):
    """Check that the comparison records a broken-down training, and nothing else, as failed.

    A failed run is a result: the rule for choosing settings reads it. So an
    error that says nothing about the setting, such as the graphics card
    running out of memory, must stop the comparison and not be counted.
    """
    script = load_script()
    from nzrain.train import LossNotFinite

    # A network is not needed: the stand-in training never uses it.
    monkeypatch.setattr(script, "build_model", lambda model, kind: None)

    def train_once_with(error: Exception) -> dict:
        """Run the script's `train_once` with a training that raises this error."""

        def train(cfg, model, fit, val, terrain, terrain64):
            raise error

        monkeypatch.setattr(script, "train", train)
        return script.train_once("unet", "mse", 1e-3, 5, 0, 10, None, None, None, None, "cpu")

    # The loss stopped being a finite number: recorded as a failed run.
    record = train_once_with(LossNotFinite("The loss is not finite at epoch 3; try a lower lr"))
    assert record["failed"] is True
    assert record["error"].startswith("The loss is not finite")
    assert (record["lr"], record["patience"], record["seed"]) == (1e-3, 5, 0)

    # Any other error is passed on. The card's out-of-memory error is a kind
    # of RuntimeError, which is what this stands for.
    with pytest.raises(RuntimeError, match="out of memory"):
        train_once_with(RuntimeError("CUDA out of memory"))


@pytest.mark.parametrize(("has_card", "expected"), [(True, "cuda"), (False, "cpu")])
def test_the_comparison_falls_back_to_the_processor(has_card, expected, monkeypatch, tmp_path):
    """Check that ``run`` computes on the card if there is one, else on the processor."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: has_card)
    script = load_script()

    # Put a recorder in place of the step itself, then start the script.
    seen: list = []
    monkeypatch.setattr(script, "run_sweep", seen.append)
    words = ["run", "--model", "unet", "--lrs", "1e-3", "--patience", "5"]
    monkeypatch.setattr(sys, "argv", ["settings_sweep.py", *words, "--save", str(tmp_path / "s")])
    script.main()

    assert seen[0].device == expected


def test_a_results_file_of_another_experiment_is_refused():
    """Check that a comparison is not continued in another comparison's file.

    A run counts as done when the file already holds its learning rate,
    patience and seed. If the file held runs of another network, another loss
    or another limit on epochs, the runs asked for would be skipped as done,
    or mixed in with the old ones. The script must stop instead.
    """
    script = load_script()

    # A file with one run: a U-Net trained with squared error, limit 600.
    saved = [made_up_run(0, 5, [3.0, 2.0], kind="mse")]

    # The same experiment may go on, and an empty file is anyone's.
    script.check_same_experiment(saved, "unet", "mse", 600)
    script.check_same_experiment([], "deepesd", "bg", 300)

    # A record from before the kind was stored is a squared-error run.
    script.check_same_experiment([made_up_run(0, 5, [3.0, 2.0])], "unet", "mse", 600)

    # Another network, another loss or another limit: refused, each in turn.
    others = (("deepesd", "mse", 600), ("unet", "bg", 600), ("unet", "mse", 300))
    for model, kind, max_epochs in others:
        with pytest.raises(SystemExit, match="another comparison"):
            script.check_same_experiment(saved, model, kind, max_epochs)


def test_add_run_does_not_save_the_same_setting_twice(tmp_path):
    """Check that a setting and seed already in the file is not added again.

    Two copies of the script can both find a run missing and both train it.
    The second to finish must not add a duplicate: the check is made again
    while the file is locked, and the run already saved is kept.
    """
    script = load_script()
    path = tmp_path / "sweeps" / "unet.json"

    assert script.add_run(path, made_up_run(0, 5, [3.0, 2.0]), {"model": "unet"}) is True
    assert script.add_run(path, made_up_run(0, 5, [9.0, 8.0]), {"model": "unet"}) is False

    # One run, and it is the first.
    runs = script.saved_runs(path)
    assert len(runs) == 1
    assert runs[0]["best_val"] == 2.0

    # Another seed of the same setting is a new run.
    assert script.add_run(path, made_up_run(1, 5, [3.0, 2.5]), {"model": "unet"}) is True
    assert len(script.saved_runs(path)) == 2


def test_two_comparisons_that_start_on_one_empty_file_are_not_mixed(tmp_path):
    """Check that a run is refused when another comparison saved first.

    Two different comparisons can both be started on a file that is still
    empty, and both then pass the check made before training. The check is
    therefore made again when a run is saved, while the file is locked: the
    second comparison to finish a run must stop, whatever its seed.
    """
    script = load_script()
    path = tmp_path / "sweeps" / "shared.json"

    # Both comparisons look at the empty file before they train.
    script.check_same_experiment(script.saved_runs(path), "unet", "mse", 600)
    script.check_same_experiment(script.saved_runs(path), "unet", "bg", 600)

    # The squared-error comparison finishes a run first and saves it.
    first = made_up_run(0, 5, [3.0, 2.0], kind="mse")
    assert script.add_run(path, first, {"model": "unet", "kind": "mse"}) is True

    # The other comparison's runs are refused: another seed, and the same seed
    # (which must not be taken for a repeat of the first comparison's run).
    for seed in (1, 0):
        other = made_up_run(seed, 5, [1.5, 1.2], kind="bg")
        with pytest.raises(SystemExit, match="another comparison"):
            script.add_run(path, other, {"model": "unet", "kind": "bg"})

    # The file still holds the first comparison's run and facts, and no more.
    held = json.loads(path.read_text())
    assert held["kind"] == "mse"
    assert [(run["kind"], run["seed"]) for run in held["runs"]] == [("mse", 0)]


def test_saved_runs_waits_while_another_copy_rewrites_the_file(tmp_path):
    """Check that the file is not read while another copy is writing it.

    A copy that saves a run empties the file and writes it back, holding the
    file's lock. A second copy that read the file at that moment would find it
    empty, and train again runs that are already saved. So the read waits for
    the lock too.
    """
    script = load_script()
    path = tmp_path / "unet.json"
    script.add_run(path, made_up_run(0, 5, [3.0, 2.0]), {"model": "unet"})
    text = path.read_text()

    # Set when the writer below has emptied the file and still holds the lock.
    emptied = threading.Event()

    def rewrite() -> None:
        """Empty the file under its lock, wait, and write the content back."""
        with path.open("a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            f.truncate()
            emptied.set()
            time.sleep(0.3)
            f.write(text)

    writer = threading.Thread(target=rewrite)
    writer.start()

    # Read while the file is empty and locked.
    emptied.wait()
    runs = script.saved_runs(path)
    writer.join()

    # The read waited for the writer, and saw the run.
    assert [run["seed"] for run in runs] == [0]


def test_a_run_of_another_comparison_is_not_taken_for_one_already_done(tmp_path, monkeypatch):
    """Check that the list of finished runs is checked each time it is read.

    A run is skipped when the file already holds its learning rate, patience
    and seed. If another comparison saved a run with the same three after the
    first check, the run asked for would be skipped as done. The script must
    stop instead.
    """
    script = load_script()
    path = tmp_path / "sweeps" / "shared.json"

    def load_and_let_another_save(data_dir: Path) -> tuple[None, None, None]:
        """Stand in for loading the data: meanwhile another comparison saves a run."""
        other = made_up_run(0, 15, [1.5, 1.2], kind="bg")
        script.add_run(path, other, {"model": "unet", "kind": "bg"})
        return None, None, None

    def no_training(*args: object) -> dict:
        """Stand in for a training run, which must not be reached."""
        raise AssertionError("the run was trained")

    # Everything that needs the data or the card is replaced.
    monkeypatch.setattr(script, "load_training_split", load_and_let_another_save)
    monkeypatch.setattr(script, "load_static", lambda data_dir: (None, None, None))
    monkeypatch.setattr(script, "reference_losses", lambda fit, val: {})
    monkeypatch.setattr(script, "git_commit", lambda: "abc")
    monkeypatch.setattr(script, "train_once", no_training)

    # The squared-error comparison asks for the same learning rate, patience and seed.
    args = argparse.Namespace(
        model="unet",
        kind="mse",
        lrs=[1e-3],
        patience=[15],
        seeds=[0],
        max_epochs=600,
        device="cpu",
        shared=False,
        data_dir=tmp_path,
        save=path,
    )
    with pytest.raises(SystemExit, match="another comparison"):
        script.run_sweep(args)


def test_the_report_waits_while_a_run_is_being_saved(tmp_path):
    """Check that the report step does not read a file in the middle of a save.

    The report may be asked for while a comparison is still running. A copy
    that saves a run empties the results file and writes it back, holding the
    file's lock. A report that read the file at that moment would find it
    empty and stop with an error. So the report waits for the lock too.
    """
    script = load_script()
    path = tmp_path / "unet.json"
    out = tmp_path / "report.md"
    path.write_text(json.dumps(made_up_results([made_up_run(0, 5, [3.0, 2.0])])))
    text = path.read_text()

    # Set when the writer below has emptied the file and still holds the lock.
    emptied = threading.Event()

    def rewrite() -> None:
        """Empty the file under its lock, wait, and write the content back."""
        with path.open("a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            f.truncate()
            emptied.set()
            time.sleep(0.3)
            f.write(text)

    writer = threading.Thread(target=rewrite)
    writer.start()

    # Ask for the report while the file is empty and locked.
    emptied.wait()
    try:
        script.write_report(argparse.Namespace(results=[path], final_runs=[], out=out))
    finally:
        writer.join()

    # The report waited for the writer, and was written.
    assert out.exists()
