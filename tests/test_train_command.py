"""Tests of the training command: what it refuses to replace, and where it computes.

The training loop itself is tested in ``test_train.py``. These tests are about
the command around it (``python -m nzrain.train``): the checks it makes before
any training starts. They put a stand-in in place of the real training, so
that they need no data and take no time.
"""

import sys
from pathlib import Path

import pytest
import torch

import nzrain.train as train_module
from nzrain.runs import save_run, save_scores
from nzrain.train import TrainConfig, TrainResult, default_device, usual_settings

# A training curve of one epoch, enough for a run's record.
ONE_EPOCH = [{"epoch": 1, "fit_loss": 40.0, "val_loss": 42.0, "seconds": 1.5}]


def usual_config(model: str = "deepesd", seed: int = 0) -> TrainConfig:
    """Build the settings the command uses when only the network and seed are given.

    Parameters
    ----------
    model : str, default "deepesd"
        Name of the network.
    seed : int, default 0
        The run's seed.

    Returns
    -------
    TrainConfig
        The usual settings of that network trained with squared error.
    """
    usual = usual_settings(model, "mse")
    return TrainConfig(
        model=model,
        kind="mse",
        lr=usual["lr"],
        max_epochs=usual["max_epochs"],
        patience=usual["patience"],
        seed=seed,
    )


def stand_in_for_training(monkeypatch, calls: list) -> None:
    """Replace the data loading, the network and the training by stand-ins.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        pytest's tool for replacing a name for the length of one test.
    calls : list
        Gets one entry added each time the stand-in training is called, so
        that a test can tell whether training was started.
    """

    def train(cfg, model, fit, val, terrain, terrain64) -> TrainResult:
        """Pretend to train: record the call and give back a tiny result."""
        calls.append(cfg)
        return TrainResult(best_state={"weight": torch.ones(2)}, history=ONE_EPOCH)

    # The command looks these four names up in its own module, so replacing
    # them there is enough.
    monkeypatch.setattr(train_module, "load_training_split", lambda data_dir: (None, None, None))
    monkeypatch.setattr(train_module, "load_static", lambda data_dir: (None, None, None))
    monkeypatch.setattr(train_module, "build_model", lambda model, kind: None)
    monkeypatch.setattr(train_module, "train", train)


def run_command(monkeypatch, words: list[str], runs_dir: Path) -> None:
    """Run the training command as if these words were typed after it.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        pytest's tool for replacing a name for the length of one test.
    words : list of str
        The options, such as ``["--model", "deepesd"]``.
    runs_dir : pathlib.Path
        The folder that holds the runs' folders.
    """
    argv = ["train", *words, "--runs-dir", str(runs_dir), "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", argv)
    train_module.main()


def files_of(run_dir: Path) -> dict[str, bytes]:
    """Read every file of a run's folder.

    Parameters
    ----------
    run_dir : pathlib.Path
        The run's folder.

    Returns
    -------
    dict of str to bytes
        Each file's path inside the folder, mapped to its exact contents.
    """
    return {
        str(path.relative_to(run_dir)): path.read_bytes()
        for path in sorted(run_dir.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize("scored", [True, False])
def test_a_trained_run_is_not_trained_over(scored, tmp_path, monkeypatch):
    """Check that the same settings do not replace a run that has weights or scores.

    Training on the graphics card does not give the same weights twice. If a
    repeat replaced the weights and left the scores, the scores would describe
    a network that no longer exists. So the command stops before it trains,
    and leaves every file of the saved run exactly as it was.
    """
    # A saved run with the usual settings: its record, then either its scores
    # (as in a fresh copy of the repository, where the weights are not
    # committed) or its weights (trained here and not yet scored).
    run_dir = tmp_path / "deepesd-mse-seed0"
    save_run(run_dir, usual_config(), ONE_EPOCH, None)
    if scored:
        save_scores(run_dir, "val", {"domain": {"mae": 2.0}})
    else:
        (run_dir / "checkpoints").mkdir()
        torch.save({"weight": torch.zeros(2)}, run_dir / "checkpoints" / "best.pt")
    before = files_of(run_dir)

    # The same network and seed, with nothing else given: the same settings.
    calls: list = []
    stand_in_for_training(monkeypatch, calls)
    with pytest.raises(SystemExit) as stopped:
        run_command(monkeypatch, ["--model", "deepesd", "--seed", "0"], tmp_path)

    # It stopped with a message (which makes the exit status 1), and the
    # message says what to do instead.
    assert isinstance(stopped.value.code, str)
    assert "--tag" in stopped.value.code
    assert "scores.json" in stopped.value.code or "best.pt" in stopped.value.code

    # Nothing was trained and no file changed.
    assert calls == []
    assert files_of(run_dir) == before


def test_a_new_tag_trains_beside_the_saved_run(tmp_path, monkeypatch):
    """Check that a tag gives the run its own folder, and the saved run is left alone."""
    # The saved, scored run.
    run_dir = tmp_path / "deepesd-mse-seed0"
    save_run(run_dir, usual_config(), ONE_EPOCH, None)
    save_scores(run_dir, "val", {"domain": {"mae": 2.0}})
    before = files_of(run_dir)

    # The same settings under a tag.
    calls: list = []
    stand_in_for_training(monkeypatch, calls)
    run_command(monkeypatch, ["--model", "deepesd", "--seed", "0", "--tag", "mine"], tmp_path)

    # It trained once, and its record and weights are in a folder of its own.
    assert len(calls) == 1
    new_dir = tmp_path / "deepesd-mse-mine-seed0"
    assert sorted(files_of(new_dir)) == ["checkpoints/best.pt", "config.json", "history.csv"]

    # The saved run is exactly as it was.
    assert files_of(run_dir) == before


def test_a_record_without_weights_or_scores_can_be_trained_again(tmp_path, monkeypatch):
    """Check that a run that was never finished can be repeated with the same settings.

    A folder that holds only the settings and the training curve has nothing
    that a repeat could leave out of step, so the repeat replaces it.
    """
    run_dir = tmp_path / "deepesd-mse-seed0"
    save_run(run_dir, usual_config(), ONE_EPOCH, None)

    calls: list = []
    stand_in_for_training(monkeypatch, calls)
    run_command(monkeypatch, ["--model", "deepesd", "--seed", "0"], tmp_path)

    assert len(calls) == 1
    assert (run_dir / "checkpoints" / "best.pt").exists()


def test_other_settings_are_still_refused(tmp_path, monkeypatch):
    """Check that a record trained with other settings is not replaced either."""
    run_dir = tmp_path / "deepesd-mse-seed0"
    save_run(run_dir, usual_config(), ONE_EPOCH, None)

    calls: list = []
    stand_in_for_training(monkeypatch, calls)
    with pytest.raises(SystemExit) as stopped:
        run_command(monkeypatch, ["--model", "deepesd", "--seed", "0", "--lr", "0.5"], tmp_path)

    assert "different lr" in str(stopped.value.code)
    assert calls == []


@pytest.mark.parametrize(("has_card", "expected"), [(True, "cuda"), (False, "cpu")])
def test_the_device_falls_back_to_the_processor(has_card, expected, monkeypatch):
    """Check that the command computes on the card if there is one, else on the processor.

    Without this, the commands in the README stop with an error on a machine
    that has no NVIDIA graphics card.
    """
    # Pretend the machine has, or has not, a card that PyTorch can use.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: has_card)
    assert default_device() == expected

    # The command uses that as its default, and a device that is asked for wins.
    assert train_module.parse_args(["--model", "unet"]).device == expected
    assert train_module.parse_args(["--model", "unet", "--device", "cpu"]).device == "cpu"
