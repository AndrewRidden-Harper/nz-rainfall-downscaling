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


def made_up_summary() -> dict:
    """Give a summary with the layout of the saved one, for five models and three sets of draws.

    Every model has the same few scores, with easy numbers; the bias is
    negative, so that a minus sign is printed. The spectrum score exists for
    the whole domain only, and the median's score only for the two networks
    that predict a distribution.

    Returns
    -------
    dict
        ``{"baseline": ..., "models": ..., "minus_baseline": ..., "between_models": ...}``.
    """
    networks = ["deepesd-mse-p15", "unet-mse", "unet-bg", "deepesd-bg"]
    draws = ["climatology-draws", "unet-bg-draws", "deepesd-bg-draws"]

    def scores(area: str, name: str) -> dict:
        """Give one model's scores for one area."""
        entry = {"mean": 2.5, "sd": None if "climatology" in name else 0.125, "ci": [2.0, 3.0]}
        out = {"mae": dict(entry), "bias_mean": {**entry, "mean": -0.2, "ci": [-0.3, -0.1]}}
        if area == "domain":
            out["ralsd"] = {**entry, "mean": 50.0, "ci": None}
        if not name.endswith("-draws"):
            out["crps"] = dict(entry)
        if name in ("unet-bg", "deepesd-bg"):
            out["mae_median"] = {**entry, "ci": None}
            out["crps_under_1mm"] = {**entry, "mean": 0.05, "ci": None}
        return out

    def difference(a: str, b: str) -> dict:
        """Give the comparison of two models: the scores both have, with an interval."""
        out = {}
        for area in ("domain", "land"):
            shared = set(scores(area, a)) & set(scores(area, b))
            out[area] = {s: {"difference": -0.5, "ci": [-0.75, -0.25]} for s in shared}
        return out

    names = ["climatology", *networks, *draws]
    pairs = [(a, b) for i, a in enumerate(names[1:], 1) for b in names[1:i]]
    return {
        "baseline": "climatology",
        "models": {
            name: {
                "n_runs": 1 if "climatology" in name else 10,
                "summary": {area: scores(area, name) for area in ("domain", "land")},
            }
            for name in names
        },
        "minus_baseline": {name: difference(name, "climatology") for name in names[1:]},
        "between_models": {f"{a} minus {b}": difference(a, b) for a, b in pairs},
    }


def test_page_tables_name_the_models_for_people():
    """Check the tables made for ``docs/results.md`` from a summary."""
    tables = load_script("summarise").page_tables(made_up_summary())

    # One table of scores and one of differences for each area, then the scores
    # that only a distribution has, and the maps of single draws.
    assert list(tables) == [
        "scores_domain",
        "differences_domain",
        "scores_land",
        "differences_land",
        "distribution_domain",
        "distribution_land",
        "draws_domain",
        "draws_land",
    ]

    # The five models by their names for people, in the page's order.
    header = tables["scores_domain"].splitlines()[0]
    assert header == (
        "| Score | Climatology | DeepESD, mean of 10 runs | SD over runs "
        "| U-Net, mean of 10 runs | SD over runs "
        "| Bernoulli-gamma U-Net, mean of 10 runs | SD over runs "
        "| Bernoulli-gamma DeepESD, mean of 10 runs | SD over runs |"
    )

    # A negative number has a true minus sign, in a value and in an interval.
    assert "| Bias of mean rainfall (mm/day) | −0.200 [−0.300, −0.100] |" in tables["scores_land"]
    for table in tables.values():
        assert "-0." not in table and "[-" not in table

    # The spectrum score is for the whole domain only.
    assert "RALSD" in tables["scores_domain"] and "RALSD" not in tables["scores_land"]

    # The eight comparisons of the page, each named for people.
    header = tables["differences_land"].splitlines()[0]
    assert header == (
        "| Score | DeepESD minus Climatology | U-Net minus Climatology | U-Net minus DeepESD "
        "| Bernoulli-gamma U-Net minus Climatology | Bernoulli-gamma U-Net minus U-Net "
        "| Bernoulli-gamma DeepESD minus Climatology | Bernoulli-gamma DeepESD minus DeepESD "
        "| Bernoulli-gamma DeepESD minus Bernoulli-gamma U-Net |"
    )

    # A score that only a distribution has is kept out of the main tables and
    # has a table of its own, with climatology and the two distribution networks.
    median = "MAE of the distribution's median (mm/day)"
    assert median not in tables["scores_domain"] and median not in tables["differences_domain"]
    assert median in tables["distribution_domain"]

    # The row for small amounts says what is measured: the forecast is the same
    # on both sides, and only the observed amounts are changed.
    small = "CRPS minus the CRPS with observed amounts of 1 mm or less counted as none (mm/day)"
    assert f"| {small} | – | 0.0500 | 0.12500 |" in tables["distribution_land"]
    assert tables["distribution_domain"].splitlines()[0] == (
        "| Score | Climatology | Bernoulli-gamma U-Net, mean of 10 runs | SD over runs "
        "| Bernoulli-gamma DeepESD, mean of 10 runs | SD over runs |"
    )

    # Maps of single draws beside climatology's mean map; draws have no CRPS.
    assert tables["draws_land"].splitlines()[0] == (
        "| Score | Climatology: mean map | Climatology: one draw per cell, 1 run | SD over runs "
        "| Bernoulli-gamma U-Net: one draw per cell, mean of 10 runs | SD over runs "
        "| Bernoulli-gamma DeepESD: one draw per cell, mean of 10 runs | SD over runs |"
    )
    assert "CRPS" not in tables["draws_domain"]

    # The tables of draws carry no intervals: for a map of draws the resampled
    # absolute biases lie above the score itself, so an interval would mislead.
    row = "| MAE (mm/day) | 2.500 | 2.500 | – | 2.500 | 0.1250 | 2.500 | 0.1250 |"
    assert row in tables["draws_land"]
    assert "[" not in tables["draws_domain"] and "[" not in tables["draws_land"]


def test_the_results_page_holds_the_tables_of_the_saved_summary():
    """Check that ``docs/results.md`` shows the tables made from the saved summary and runs.

    The page's tables are printed by the script, so that no number in them is
    typed by hand; this keeps the page from drifting away from the saved files.
    """
    script = load_script("summarise")
    root = SCRIPTS.parent
    page = (root / "docs" / "results.md").read_text()
    summary = json.loads((root / "runs" / "summary_test_hist.json").read_text())

    for name, table in script.page_tables(summary).items():
        assert table in page, f"the table {name} is not in docs/results.md as the script prints it"

    # Every final run's row of the table of training runs, as the script prints it.
    runs = [
        root / "runs" / f"{model}-seed{seed}"
        for model in ("deepesd-mse-p15", "unet-mse", "unet-bg", "deepesd-bg")
        for seed in range(10)
    ]
    for row in script.training_table(runs).splitlines()[2:]:
        assert row in page, f"the training run's row is not in docs/results.md: {row}"
