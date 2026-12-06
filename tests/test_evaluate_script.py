"""Tests for ``scripts/evaluate.py``: its command line, and what it saves.

The script guards the test years: they are for models whose settings are
final, so it must refuse a test period unless ``--final`` is given. The first
tests only read the command line. The last ones run the whole script on the tiny made-up
dataset, with a stand-in for the trained network.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

from nzrain.evaluate import (
    CRPS_DRAWS,
    CRPS_DRAWS_SEED,
    DRAW_REALISATIONS,
    DRAW_REALISATIONS_SEED,
)

from .test_evaluate import MeanOfInputs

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


@pytest.mark.parametrize(("has_card", "expected"), [(True, "cuda"), (False, "cpu")])
def test_the_script_falls_back_to_the_processor(has_card, expected, monkeypatch):
    """Check that scoring computes on the card if there is one, else on the processor.

    Without this, the scoring command in the README stops with an error on a
    machine that has no NVIDIA graphics card.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: has_card)
    script = load_script()

    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--climatology"])
    assert script.parse_args().device == expected

    # A device that is asked for wins.
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--climatology", "--device", "cpu"])
    assert script.parse_args().device == "cpu"


def made_up_run(folder: Path, kind: str) -> Path:
    """Write the files of a trained run, for a stand-in network without weights.

    Parameters
    ----------
    folder : pathlib.Path
        The run's folder, which is created.
    kind : str
        ``"mse"`` or ``"bg"``: what the run's settings file says it outputs.

    Returns
    -------
    pathlib.Path
        The folder, holding ``config.json`` and ``checkpoints/best.pt``. The
        stand-in network has no weights, so the saved weights are empty.
    """
    (folder / "checkpoints").mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"model": "unet", "kind": kind}))
    torch.save({}, folder / "checkpoints" / "best.pt")
    return folder


def run_script(script: ModuleType, monkeypatch, words: list[str], data_dir: Path, out: Path):
    """Run the script's ``main`` on the tiny dataset, on the processor.

    Parameters
    ----------
    script : types.ModuleType
        The loaded script.
    monkeypatch : pytest.MonkeyPatch
        Pytest's tool for temporary changes, here to the command line.
    words : list of str
        What to score, as on the command line: ``["--run", folder]`` or
        ``["--climatology", "--scores-dir", folder]``.
    data_dir : pathlib.Path
        The tiny dataset.
    out : pathlib.Path
        Where the large files go.
    """
    argv = ["evaluate.py", *words, "--device", "cpu"]
    argv += ["--data-dir", str(data_dir), "--outputs-dir", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()


def test_distribution_run_gets_crps_from_draws_and_scores_of_draws(
    tiny_data_dir, tmp_path, monkeypatch
):
    """Check everything the script saves for a network that predicts a distribution.

    The stand-in network outputs valid Bernoulli-gamma parameters on the tiny
    8 x 8 grid. Scoring it must give the usual scores (from the distribution's
    mean), a CRPS from random draws with the fixed number of draws and seed,
    the scores that need the parameters, and the scores of maps of single
    draws with the values the bootstrap needs.
    """
    script = load_script()
    run = made_up_run(tmp_path / "runs" / "unet-bg-seed0", "bg")
    outputs = tmp_path / "outputs"

    # Build the stand-in instead of the real U-Net, which needs the full grid.
    monkeypatch.setattr(script, "build_model", lambda model, kind: MeanOfInputs(3))
    run_script(script, monkeypatch, ["--run", str(run)], tiny_data_dir, outputs)

    entry = json.loads((run / "scores.json").read_text())["val"]

    # How the CRPS was estimated is on record.
    assert entry["crps_draws"]["n_draws"] == CRPS_DRAWS
    assert entry["crps_draws"]["seed"] == CRPS_DRAWS_SEED

    for area in ("domain", "land"):
        scores = entry[area]

        # The usual scores, the CRPS scores and the distribution's own scores.
        for name in ("mae", "rmse", "bias_rx1day", "wasserstein", "crps", "skill"):
            assert name in scores, (area, name)
        for name in ("mae_median", "crps_under_1mm", "crps_fair_gap", "wet_prob", "wet_freq"):
            assert name in scores, (area, name)

        # The CRPS of a distribution is not its mean's absolute error, and the
        # estimate from draws is above the fair one by a small positive amount.
        assert scores["crps"] != pytest.approx(scores["mae"])
        assert 0 < scores["crps_fair_gap"] < 0.1 * scores["crps"]

    # The maps of single draws: their mean scores and spread between realisations.
    draws = entry["draws"]
    assert draws["n_realisations"] == DRAW_REALISATIONS
    assert draws["first_seed"] == DRAW_REALISATIONS_SEED
    assert "bias_rx1day" in draws["land"] and "ralsd" in draws["domain"]
    assert draws["sd_between_realisations"]["land"]["bias_rx1day"] > 0

    # The large files: the usual three, the draws' values for the bootstrap
    # (one set per realisation) and the first map of draws.
    folder = outputs / "unet-bg-seed0"
    per_day = torch.load(folder / "per_day_1979_1980.pt")
    assert "crps" in per_day["domain"]
    assert (folder / "per_year_1979_1980.pt").exists()
    assert (folder / "pred_1979_1980.pt").exists()
    assert len(torch.load(folder / "per_day_draws_1979_1980.pt")) == DRAW_REALISATIONS
    assert len(torch.load(folder / "per_year_draws_1979_1980.pt")) == DRAW_REALISATIONS
    assert torch.load(folder / "draw_1979_1980.pt").shape == (730, 8, 8)

    # Scoring again gives the same numbers: the draws are fixed by their seeds.
    run_script(script, monkeypatch, ["--run", str(run)], tiny_data_dir, outputs)
    again = json.loads((run / "scores.json").read_text())["val"]
    assert again["domain"] == entry["domain"]
    assert again["draws"] == entry["draws"]


# The stand-in's single value is under 1 mm on every day, so it has no wet day
# and no wet-day intensity; NumPy warns when it averages the resulting empty map.
@pytest.mark.filterwarnings("ignore:Mean of empty slice")
def test_single_value_run_has_no_draws(tiny_data_dir, tmp_path, monkeypatch):
    """Check that a network predicting one value is scored as before, without draws."""
    script = load_script()
    run = made_up_run(tmp_path / "runs" / "unet-mse-seed0", "mse")

    monkeypatch.setattr(script, "build_model", lambda model, kind: MeanOfInputs(1))
    run_script(script, monkeypatch, ["--run", str(run)], tiny_data_dir, tmp_path / "outputs")

    entry = json.loads((run / "scores.json").read_text())["val"]

    # The CRPS of a single value is its absolute error, and there is nothing to draw from.
    assert entry["domain"]["crps"] == pytest.approx(entry["domain"]["mae"])
    assert "draws" not in entry and "crps_draws" not in entry
    assert "mae_median" not in entry["domain"]


def test_climatology_gets_draws_from_its_ensemble(tiny_data_dir, tmp_path, monkeypatch):
    """Check that climatology, which also predicts a distribution, gets scores of draws."""
    script = load_script()
    scores_dir = tmp_path / "runs" / "climatology"
    words = ["--climatology", "--scores-dir", str(scores_dir)]
    run_script(script, monkeypatch, words, tiny_data_dir, tmp_path / "outputs")

    entry = json.loads((scores_dir / "scores.json").read_text())["val"]

    # Its skill against itself is 0, and its ensemble is not a set of random draws.
    assert entry["domain"]["skill"] == pytest.approx(0.0)
    assert "crps_draws" not in entry

    # The wet-day check and the maps of single draws are there.
    assert 0 < entry["domain"]["wet_prob"] < 1
    assert entry["draws"]["n_realisations"] == DRAW_REALISATIONS
    assert len(torch.load(tmp_path / "outputs/climatology/per_year_draws_1979_1980.pt")) == (
        DRAW_REALISATIONS
    )


@pytest.mark.parametrize("period", ["test_hist", "test_future"])
def test_the_whole_script_stops_before_loading_a_test_period_without_final(
    period, tmp_path, monkeypatch
):
    """Check the ``--final`` guard through ``main``, not only through the option parser.

    The script must stop before it reads any data. So the function that loads
    a period is replaced by one that fails the test if it is ever called.
    """
    script = load_script()

    def must_not_load(*args, **kwargs):
        """Fail: the guard should have stopped the script before this."""
        raise AssertionError("a test period was loaded without --final")

    monkeypatch.setattr(script, "load_evaluation_period", must_not_load)
    words = ["--climatology", "--period", period, "--data-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", ["evaluate.py", *words])

    # `argparse` reports the missing word by exiting with status 2.
    with pytest.raises(SystemExit) as stopped:
        script.main()
    assert stopped.value.code == 2
