"""Save the record of a training run, so that every result can be traced.

Each run gets a folder, ``runs/<name>/``, holding small text files:

- ``config.json``: the settings, the random seed, the Git commit of the code
  and the PyTorch version;
- ``history.csv``: the training curve, one row per epoch;
- ``scores.json``: the run's scores, with one entry for each period it has
  been scored on.

These files are committed to Git. The network's weights are saved next to them
in a ``checkpoints`` folder that Git ignores, because they are too large.
"""

import csv
import json
import re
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


def run_name(model: str, kind: str, seed: int, tag: str | None = None) -> str:
    """Give a run's name, which is also the name of its folder under ``runs/``.

    Parameters
    ----------
    model : str
        The network's name, such as ``"deepesd"``.
    kind : str
        What the network outputs: ``"mse"`` or ``"bg"``.
    seed : int
        The run's random seed.
    tag : str or None, default None
        A short label for a set of runs whose settings differ from the
        network's usual ones, such as ``"p15"`` for a patience of 15. It keeps
        such runs apart from the usual ones, so that neither set overwrites the
        other. Lower-case letters and digits only.

    Returns
    -------
    str
        ``<model>-<kind>-seed<seed>``, with the tag before the seed if there is one.

    Raises
    ------
    ValueError
        If the tag holds anything other than lower-case letters and digits.

    Examples
    --------
    >>> run_name("deepesd", "mse", 0)
    'deepesd-mse-seed0'
    >>> run_name("deepesd", "mse", 3, tag="p15")
    'deepesd-mse-p15-seed3'
    """
    # Without a tag: the usual name.
    if tag is None:
        return f"{model}-{kind}-seed{seed}"

    # A tag becomes part of a folder's name and of the model's name in the
    # tables, so it is kept to characters that are safe in both.
    if not re.fullmatch(r"[a-z0-9]+", tag):
        raise ValueError(f"A tag may hold only lower-case letters and digits, not {tag!r}.")

    return f"{model}-{kind}-{tag}-seed{seed}"


def git_commit(repo: Path | None = None) -> str:
    """Find which version of the code is running.

    The answer is saved with every record (a run's settings, a set of scores,
    a report), to say which code produced it.

    Parameters
    ----------
    repo : pathlib.Path, optional
        A folder inside the repository to ask about. The default is the folder
        of this file, which is inside the project's repository.

    Returns
    -------
    str
        The 40-character identifier of the current Git commit. ``"-dirty"`` is
        added if a file tracked by Git, outside the ``runs/`` folder, has been
        changed since that commit, because the commit alone would then not
        reproduce the record. If Git or the repository cannot be found,
        ``"unknown"``.

    Notes
    -----
    What counts as changed: tracked files anywhere but under ``runs/``. Files
    that Git does not track never count.

    Why ``runs/`` is left out: the files there are records, not code. Scoring
    several runs in a loop writes each run's tracked score file, so every run
    after the first used to get the ``-dirty`` mark although no code had
    changed (changed on 5 December 2026). The cost of leaving the folder out:
    a file under ``runs/`` edited by hand no longer marks later records.
    """
    # The folder to run Git in. This file's folder is inside the repository,
    # so Git commands run there apply to the repository.
    here = Path(__file__).resolve().parent if repo is None else repo

    try:
        # Ask Git for the identifier of the current commit. `check=True` raises
        # an error if the command fails; `text=True` returns text, not bytes.
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, check=True
        ).stdout.strip()

        # Ask Git to list the tracked files that differ from that commit. An
        # empty answer means that nothing has changed. The two words after
        # `--` say where to look: `:(top)` is the whole repository, whatever
        # folder the command runs in, and `:(top,exclude)runs` takes the
        # `runs` folder at the top of the repository out again.
        changed = subprocess.run(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=no",
                "--",
                ":(top)",
                ":(top,exclude)runs",
            ],
            cwd=here,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        # Git is not installed, or the code is not inside a repository.
        return "unknown"

    return commit + ("-dirty" if changed else "")


def settings_that_differ(run_dir: Path, cfg: "TrainConfig") -> list[str]:
    """Compare new settings with those of the run already saved in a folder.

    A run's folder is named after its network, its kind of output and its
    seed. Two runs with the same three but, say, a different learning rate
    would get the same folder, and the second would replace the first's
    record. This function finds that case before it happens.

    Parameters
    ----------
    run_dir : pathlib.Path
        The folder the new run would be saved in.
    cfg : TrainConfig
        The new run's settings.

    Returns
    -------
    list of str
        The names of the settings whose saved value differs from the new one,
        in alphabetical order. Empty if the folder holds no run yet, or holds
        one with the same settings (see `results_already_saved` for whether a
        repeat of that run may replace it).
        The device is left out of the comparison: it says where the run was
        computed, not what was trained.
    """
    # No saved run: nothing to differ from.
    path = run_dir / "config.json"
    if not path.exists():
        return []

    # The saved settings and the new ones, as plain dictionaries.
    saved = json.loads(path.read_text())
    new = asdict(cfg)

    return sorted(key for key in new if key != "device" and saved.get(key) != new[key])


def results_already_saved(run_dir: Path) -> list[str]:
    """List what a run's folder holds that a new training would leave out of step.

    A run's weights, its scores and its saved predictions belong together: the
    scores were computed from those weights. Training on the graphics card
    does not give the same weights twice, so training a run again, even with
    the same settings, would put new weights beside the old scores. The
    training command uses this function to stop before that happens.

    Parameters
    ----------
    run_dir : pathlib.Path
        The folder the new run would be saved in.

    Returns
    -------
    list of str
        The paths, inside the folder, of the saved weights
        (``checkpoints/best.pt``) and of the scores file (``scores.json``),
        whichever of the two exist. Empty if the folder does not exist or
        holds neither, as for a run whose training never finished.
    """
    return [name for name in ("checkpoints/best.pt", "scores.json") if (run_dir / name).exists()]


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


def save_scores(run_dir: Path, period: str, scores: dict) -> None:
    """Add one period's scores to a run's scores file.

    Training and scoring are separate steps, and a run can be scored on more
    than one period. So the scores file holds one entry per period, and adding
    an entry leaves the other entries, and the run's other files, as they are.

    Parameters
    ----------
    run_dir : pathlib.Path
        The run's folder, for example ``runs/deepesd-mse-seed0``. It is created
        if it does not exist.
    period : str
        The name of the scored period, such as ``"val"`` or ``"test_hist"``. It
        becomes the entry's key. An entry already under that key is replaced.
    scores : dict
        The period's scores: names mapped to numbers, text or further dicts of
        the same, which is what JSON can hold.
    """
    # Create the folder, and any folders above it that are missing.
    run_dir.mkdir(parents=True, exist_ok=True)

    # The scores file. Read the entries already in it, or start with none.
    path = run_dir / "scores.json"
    all_scores = json.loads(path.read_text()) if path.exists() else {}

    # Add this period's entry, or replace the one already there.
    all_scores[period] = scores

    # Write every entry back.
    path.write_text(json.dumps(all_scores, indent=2) + "\n")
