"""Tests of saving a training run's record to disk."""

import csv
import json
import subprocess
from pathlib import Path

import pytest
import torch

from nzrain.losses import bg_mean
from nzrain.models import build_model, predict_rain
from nzrain.runs import git_commit, run_name, save_run, save_scores, settings_that_differ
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


def test_save_scores_adds_a_period_and_keeps_the_rest(tmp_path):
    """Check that scoring a run on one period leaves its other records untouched.

    A run is trained once and may be scored several times: on the
    early-stopping years while its settings are being chosen, and on the test
    years once they are final. Adding scores must not rewrite the record of how
    the run was trained, or drop the scores of another period.
    """
    # A run saved straight after training, without scores.
    cfg = TrainConfig(model="deepesd", kind="mse", lr=1e-4, device="cpu")
    history = [{"epoch": 1, "fit_loss": 40.0, "val_loss": 42.0, "seconds": 1.5}]
    save_run(tmp_path, cfg, history, None)

    # The settings file exactly as training left it.
    config_before = (tmp_path / "config.json").read_text()

    # Score the run on two periods, one after the other.
    save_scores(tmp_path, "val", {"domain": {"mae": 2.5}})
    save_scores(tmp_path, "test_hist", {"domain": {"mae": 2.75}})

    # Both entries are in the scores file.
    scores = json.loads((tmp_path / "scores.json").read_text())
    assert scores == {"val": {"domain": {"mae": 2.5}}, "test_hist": {"domain": {"mae": 2.75}}}

    # Scoring a period again replaces that period's entry and no other.
    save_scores(tmp_path, "val", {"domain": {"mae": 2.25}})
    scores = json.loads((tmp_path / "scores.json").read_text())
    assert scores["val"] == {"domain": {"mae": 2.25}}
    assert scores["test_hist"] == {"domain": {"mae": 2.75}}

    # The record of how the run was trained has not changed.
    assert (tmp_path / "config.json").read_text() == config_before


def test_save_scores_creates_the_folder(tmp_path):
    """Check that scores can be saved for something that was never trained.

    The climatology baseline has no training run, so its folder does not exist
    until its scores are saved.
    """
    save_scores(tmp_path / "runs" / "climatology", "val", {"land": {"crps": 3.0}})

    scores = json.loads((tmp_path / "runs" / "climatology" / "scores.json").read_text())
    assert scores == {"val": {"land": {"crps": 3.0}}}


def test_run_name_keeps_tagged_runs_apart():
    """Check a run's name with and without a tag, and that a bad tag is refused.

    Two sets of runs of one network (say, with a different patience) must get
    different folders, or the second set would overwrite the first's records.
    """
    # The usual name, as used by every run made before tags existed.
    assert run_name("deepesd", "mse", 0) == "deepesd-mse-seed0"

    # With a tag, the name differs, and the seed still comes last.
    assert run_name("deepesd", "mse", 0, tag="p15") == "deepesd-mse-p15-seed0"

    # A tag with a hyphen, a space or a capital letter is refused.
    for bad in ("p-15", "p 15", "P15", ""):
        with pytest.raises(ValueError):
            run_name("deepesd", "mse", 0, tag=bad)


def test_settings_that_differ_from_a_saved_run(tmp_path):
    """Check that a saved run is compared with new settings, setting by setting.

    The training command uses this to refuse to replace a run's record with
    that of a run trained differently.
    """
    one_epoch = [{"epoch": 1, "fit_loss": 40.0, "val_loss": 42.0, "seconds": 1.5}]

    # An empty folder holds no run, so nothing differs.
    cfg = TrainConfig(model="deepesd", kind="mse", lr=3e-4, patience=5, seed=0)
    assert settings_that_differ(tmp_path, cfg) == []

    # Save a run, then ask again with the same settings: still nothing.
    save_run(tmp_path, cfg, one_epoch, None)
    assert settings_that_differ(tmp_path, cfg) == []

    # The device says where the run was computed, not what was trained.
    on_processor = TrainConfig(
        model="deepesd", kind="mse", lr=3e-4, patience=5, seed=0, device="cpu"
    )
    assert settings_that_differ(tmp_path, on_processor) == []

    # A different patience and learning rate are both named, in alphabetical order.
    changed = TrainConfig(model="deepesd", kind="mse", lr=1e-3, patience=15, seed=0)
    assert settings_that_differ(tmp_path, changed) == ["lr", "patience"]


def test_a_distribution_run_is_saved_and_read_back(tmp_path):
    """Check that a Bernoulli-gamma run's record and weights survive being saved.

    The run's folder is named after the network and its kind of output, its
    settings file says ``"bg"``, and the saved weights, loaded into a newly
    built network of that kind, give the same predictions as before.
    """
    # The folder's name says which network and which kind of output.
    run_dir = tmp_path / run_name("unet", "bg", 0)
    assert run_dir.name == "unet-bg-seed0"

    # A network with three outputs, and settings that say so.
    torch.manual_seed(0)
    model = build_model("unet", "bg")
    cfg = TrainConfig(model="unet", kind="bg", lr=1e-3, device="cpu")

    # Save the record and the weights as `nzrain.train.main` does.
    history = [{"epoch": 1, "fit_loss": 1.5, "val_loss": 1.25, "seconds": 2.0}]
    save_run(run_dir, cfg, history, None)
    (run_dir / "checkpoints").mkdir()
    torch.save(model.state_dict(), run_dir / "checkpoints" / "best.pt")

    # The settings file names the kind, which is what the scoring script reads
    # to know how many outputs to build and what they mean.
    config = json.loads((run_dir / "config.json").read_text())
    assert (config["model"], config["kind"]) == ("unet", "bg")

    # A new network built from the record, with the saved weights loaded.
    restored = build_model(config["model"], config["kind"])
    restored.load_state_dict(torch.load(run_dir / "checkpoints" / "best.pt"))

    # Two days of inputs and a terrain.
    x = torch.randn(2, 15, 16, 16)
    terrain = torch.randn(1, 128, 128)
    terrain64 = torch.nn.functional.avg_pool2d(terrain[None], kernel_size=2)[0]

    # Same predicted rainfall, and it is the mean of the predicted distributions.
    before = predict_rain(model, "bg", x, terrain, terrain64)
    after = predict_rain(restored, "bg", x, terrain, terrain64)
    assert torch.equal(before, after)
    with torch.no_grad():
        params = restored.eval()(x, terrain, terrain64)
    assert torch.allclose(after, bg_mean(params))


def git(repo: Path, *args: str) -> str:
    """Run one Git command in a folder and return what it prints.

    Parameters
    ----------
    repo : pathlib.Path
        The folder to run the command in.
    *args : str
        The command's words after ``git``.

    Returns
    -------
    str
        The command's output, without the spaces and line ends around it.
    """
    # The two `-c` settings give the commit an author, which Git requires and
    # which a machine that runs the tests may not have set.
    command = ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", *args]
    return subprocess.run(
        command, cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture
def small_repo(tmp_path: Path) -> Path:
    """Make a Git repository with one committed file in each of three folders.

    Returns
    -------
    pathlib.Path
        The repository's folder. It holds ``src/code.py``, ``scripts/tool.py``
        and ``runs/example/scores.json``, all committed, and nothing else.
    """
    # One file of code in `src/`, one in `scripts/`, and one record in `runs/`.
    for name in ("src/code.py", "scripts/tool.py", "runs/example/scores.json"):
        path = tmp_path / name
        path.parent.mkdir(parents=True)
        path.write_text("first version\n")

    # Make the repository and commit the three files.
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "first")
    return tmp_path


def test_git_commit_of_a_clean_tree_is_the_bare_hash(small_repo: Path) -> None:
    """With nothing changed, the stamp is the commit's identifier and nothing more."""
    assert git_commit(small_repo) == git(small_repo, "rev-parse", "HEAD")

    # The answer is the same when asked from a folder inside the repository.
    assert git_commit(small_repo / "src") == git(small_repo, "rev-parse", "HEAD")


def test_git_commit_ignores_changed_records_under_runs(small_repo: Path) -> None:
    """A changed file under ``runs/`` is a record, not code: the stamp stays bare.

    Scoring several runs in a loop writes each run's score file under ``runs/``.
    Those files are tracked, so every run after the first used to be stamped as
    made by changed code, although no code had changed.
    """
    (small_repo / "runs" / "example" / "scores.json").write_text("second version\n")
    assert git_commit(small_repo) == git(small_repo, "rev-parse", "HEAD")

    # A new file that Git does not track does not count either, wherever it is.
    (small_repo / "src" / "untracked.py").write_text("new\n")
    assert git_commit(small_repo) == git(small_repo, "rev-parse", "HEAD")


@pytest.mark.parametrize("name", ["src/code.py", "scripts/tool.py"])
def test_git_commit_marks_changed_code(small_repo: Path, name: str) -> None:
    """A changed tracked file outside ``runs/`` adds ``-dirty`` to the stamp."""
    (small_repo / name).write_text("second version\n")
    assert git_commit(small_repo) == git(small_repo, "rev-parse", "HEAD") + "-dirty"

    # The answer is the same when asked from inside `runs/`.
    assert git_commit(small_repo / "runs") == git(small_repo, "rev-parse", "HEAD") + "-dirty"
