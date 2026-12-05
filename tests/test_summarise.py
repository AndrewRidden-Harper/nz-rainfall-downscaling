"""A test of ``scripts/summarise.py`` from end to end, on the tiny made-up dataset.

A stand-in for a distribution network and the climatology baseline are scored
with ``scripts/evaluate.py``, and the summary is then made from the files that
the scoring saved, exactly as for the real runs.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

from .test_evaluate import MeanOfInputs
from .test_evaluate_script import made_up_run, run_script

# The folder that holds the scripts. They are not part of the installed
# package, so each is loaded from its path.
SCRIPTS = Path(__file__).parents[1] / "scripts"


def load_script(name: str) -> ModuleType:
    """Load one of the scripts as a module, without running its ``main``.

    Parameters
    ----------
    name : str
        The script's file name without ``.py``, such as ``"summarise"``.

    Returns
    -------
    types.ModuleType
        The script's module.
    """
    spec = importlib.util.spec_from_file_location(f"{name}_script", SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_summary_treats_maps_of_draws_as_one_more_model(tiny_data_dir, tmp_path, monkeypatch):
    """Check the summary of a distribution network, climatology and their draws.

    With ``--draws``, the maps of single random draws of each model that has
    them become one more model, named with ``-draws`` at the end, and are
    compared with the baseline and with the models named before them.
    """
    evaluate = load_script("evaluate")
    summarise = load_script("summarise")
    outputs = tmp_path / "outputs"

    # A run of a stand-in distribution network, with the two files that the
    # table of training runs reads: its settings and its training curve.
    run = made_up_run(tmp_path / "runs" / "unet-bg-seed0", "bg")
    config = {"model": "unet", "kind": "bg", "lr": 1e-3, "patience": 15}
    (run / "config.json").write_text(json.dumps(config))
    (run / "history.csv").write_text("epoch,fit_loss,val_loss,seconds\n1,1.5,1.25,2.0\n")

    # Score the run and climatology on the early-stopping years.
    monkeypatch.setattr(evaluate, "build_model", lambda model, kind: MeanOfInputs(3))
    run_script(evaluate, monkeypatch, ["--run", str(run)], tiny_data_dir, outputs)
    baseline = tmp_path / "runs" / "climatology"
    words = ["--climatology", "--scores-dir", str(baseline)]
    run_script(evaluate, monkeypatch, words, tiny_data_dir, outputs)

    # Summarise both, with their maps of draws, from 50 bootstrap replicates.
    out = tmp_path / "summary.json"
    argv = ["summarise.py", "--runs", str(run), "--baseline", str(baseline), "--draws"]
    argv += ["--n-boot", "50", "--data-dir", str(tiny_data_dir)]
    argv += ["--outputs-dir", str(outputs), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    summarise.main()

    summary = json.loads(out.read_text())

    # Four models: the two as scored, then each one's maps of draws.
    assert list(summary["models"]) == [
        "climatology",
        "unet-bg",
        "climatology-draws",
        "unet-bg-draws",
    ]
    draws = summary["models"]["unet-bg-draws"]
    assert draws["realisations_per_run"] == 5

    # The draws have the point scores, with intervals, and no CRPS.
    land = draws["summary"]["land"]
    assert land["bias_rx1day"]["ci"] is not None
    assert "crps" not in land

    # The mean over realisations in the summary is the one saved when scoring.
    saved = json.loads((run / "scores.json").read_text())["val"]["draws"]["land"]
    assert land["bias_rx1day"]["mean"] == saved["bias_rx1day"]

    # How much one run's maps of draws differ from each other is passed on:
    # the mean over the runs (one run here) of each run's standard deviation.
    spread = json.loads((run / "scores.json").read_text())["val"]["draws"]
    spread = spread["sd_between_realisations"]["land"]
    assert draws["sd_between_realisations"]["land"]["bias_rx1day"] == spread["bias_rx1day"]

    # The draws are compared with the baseline and with the models before them.
    assert "bias_rx1day" in summary["minus_baseline"]["unet-bg-draws"]["land"]
    between = summary["between_models"]
    assert "unet-bg-draws minus unet-bg" in between
    assert "unet-bg-draws minus climatology-draws" in between
    assert between["unet-bg-draws minus unet-bg"]["land"]["bias_rx1day"]["ci"] is not None

    # A score that only the network has, from its distributions' parameters.
    assert "mae_median" in summary["models"]["unet-bg"]["summary"]["domain"]
    assert "mae_median" not in summary["models"]["climatology"]["summary"]["domain"]
