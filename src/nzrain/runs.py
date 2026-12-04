"""Save the record of a training run, so that every result can be traced.

Each run gets a folder, ``runs/<name>/``, holding small text files:

- ``config.json``: the settings, the random seed, the Git commit of the code
  and the PyTorch version;
- ``history.csv``: the training curve, one row per epoch;
- ``scores.json``: the scores on the test years, once the run has been scored.

These files are committed to Git. The network's weights are saved next to them
in a ``checkpoints`` folder that Git ignores, because they are too large.
"""

import csv
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import torch

# `TrainConfig` is needed here only to describe the type of an argument.
# train.py imports this file, and two files cannot import each other while the
# program runs. `TYPE_CHECKING` is False when the program runs and True only for
# the type checker, so the import below never happens at run time.
if TYPE_CHECKING:
    from nzrain.train import TrainConfig


def git_commit() -> str:
    """Find which version of the code is running.

    Returns
    -------
    str
        The 40-character identifier of the current Git commit. ``"-dirty"`` is
        added if any file tracked by Git has been changed since that commit,
        because the commit alone would then not reproduce the run. If Git or the
        repository cannot be found, ``"unknown"``.
    """
    # The folder this file is in. It is inside the repository, so Git commands
    # run there apply to the repository.
    here = Path(__file__).resolve().parent

    try:
        # Ask Git for the identifier of the current commit. `check=True` raises
        # an error if the command fails; `text=True` returns text, not bytes.
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, check=True
        ).stdout.strip()

        # Ask Git to list the tracked files that differ from that commit. An
        # empty answer means that nothing has changed.
        changed = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=here,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        # Git is not installed, or the code is not inside a repository.
        return "unknown"

    return commit + ("-dirty" if changed else "")


def save_run(
    run_dir: Path,
    cfg: "TrainConfig",
    history: list[dict],
    scores: dict | None,
) -> None:
    """Write a run's settings, training curve and scores into its folder.

    Parameters
    ----------
    run_dir : pathlib.Path
        The run's folder, for example ``runs/deepesd-mse-seed0``. It is created
        if it does not exist. Files already in it are overwritten.
    cfg : TrainConfig
        The run's settings.
    history : list of dict
        The training curve from `nzrain.train.train`: one dict per epoch, all
        with the same keys.
    scores : dict or None
        The run's scores, or ``None`` if it has not been scored yet. With
        ``None``, no scores file is written.
    """
    # Create the folder, and any folders above it that are missing.
    run_dir.mkdir(parents=True, exist_ok=True)

    # The settings as a plain dictionary, one entry per field of the dataclass.
    config = asdict(cfg)

    # Add what is needed to repeat the run: the code's version and PyTorch's.
    config["git_commit"] = git_commit()
    config["torch_version"] = torch.__version__

    # Write the settings as JSON, a text format for nested names and values.
    # `indent=2` puts each entry on its own line, so the file is easy to read.
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    # Write the training curve as CSV, a table in text form: a header row with
    # the column names, then one row per epoch. `newline=""` lets the csv
    # module control the line endings itself, as its documentation asks.
    with open(run_dir / "history.csv", "w", newline="") as f:
        # The column names are the keys of the first epoch's row.
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    # Write the scores, if there are any.
    if scores is not None:
        (run_dir / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
