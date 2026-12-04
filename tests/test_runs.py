"""Tests of saving a training run's record to disk."""

import csv
import json

import torch

from nzrain.runs import save_run
from nzrain.train import TrainConfig


def test_save_run_writes_settings_curve_and_scores(tmp_path):
    """Check that a run's settings, training curve and scores can be read back.

    Every number reported from this project should be traceable to a saved run:
    which settings, which seed, which version of the code.
    """
    # Settings, a two-epoch training curve and one score, all made up.
    cfg = TrainConfig(model="deepesd", kind="mse", lr=1e-4, seed=3, device="cpu")
    history = [
        {"epoch": 1, "fit_loss": 40.0, "val_loss": 42.0, "seconds": 1.5},
        {"epoch": 2, "fit_loss": 35.0, "val_loss": 41.0, "seconds": 1.4},
    ]
    scores = {"mae": 2.5}

    # Save into a folder that does not exist yet: `save_run` must create it.
    run_dir = tmp_path / "runs" / "example"
    save_run(run_dir, cfg, history, scores)

    # config.json holds every setting...
    config = json.loads((run_dir / "config.json").read_text())
    assert config["model"] == "deepesd" and config["lr"] == 1e-4 and config["seed"] == 3

    # ...and the versions needed to repeat the run: the code's Git commit and the
    # PyTorch version.
    assert config["torch_version"] == torch.__version__
    assert isinstance(config["git_commit"], str) and config["git_commit"]

    # history.csv holds one row per epoch, under a header row. A CSV file stores
    # text, so the numbers are converted back before comparing.
    with open(run_dir / "history.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert int(rows[1]["epoch"]) == 2 and float(rows[1]["val_loss"]) == 41.0

    # scores.json holds the scores unchanged.
    assert json.loads((run_dir / "scores.json").read_text()) == scores


def test_save_run_without_scores_writes_no_scores_file(tmp_path):
    """Check that a run saved before it is scored has no scores file.

    Training and scoring are separate steps. An empty or made-up scores file
    could be mistaken for a result.
    """
    cfg = TrainConfig(model="deepesd", kind="mse", lr=1e-4, device="cpu")
    history = [{"epoch": 1, "fit_loss": 40.0, "val_loss": 42.0, "seconds": 1.5}]
    save_run(tmp_path, cfg, history, None)

    # The settings and the curve are there; the scores file is not.
    assert (tmp_path / "config.json").exists() and (tmp_path / "history.csv").exists()
    assert not (tmp_path / "scores.json").exists()
