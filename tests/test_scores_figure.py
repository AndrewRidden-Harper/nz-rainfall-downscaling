"""Tests of ``scripts/scores_figure.py``: what the chart of the short table rests on.

The chart is a picture and is looked at, not tested. What is tested is where
its values come from: the rows and the models of the short table, the numbers
written as the table writes them, the spread over a network's runs, the length
of each row's scale, and that the chart is drawn to a file.
"""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import matplotlib.image
import pytest

REPO = Path(__file__).parents[1]
SCRIPTS = REPO / "scripts"


def load_script(name: str) -> ModuleType:
    """Load a script as a module, without running its ``main``.

    Parameters
    ----------
    name : str
        The script's file name without ``.py``.

    Returns
    -------
    types.ModuleType
        The script's module, whose functions can then be called.
    """
    spec = importlib.util.spec_from_file_location(f"{name}_script", SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script() -> ModuleType:
    """Give ``scripts/scores_figure.py`` as a module."""
    return load_script("scores_figure")


def made_up_summary() -> dict:
    """Make a summary of scores for five models, as ``scripts/summarise.py`` saves it.

    Returns
    -------
    dict
        Under ``"models"``, for each of the five models, each of the two areas
        and each score of the short table: the runs' values and their mean.
        Climatology has one value, its place in the list plus one. A network
        has three runs: its place plus one, less 0.5, as it is, and plus 0.5.
        Over land every value is ten times as large. The bias of the wettest
        day is given a minus sign, as it has in the saved scores.
    """
    names = ["climatology", "deepesd-mse-p15", "unet-mse", "deepesd-bg", "unet-bg"]
    scores = ["crps", "skill", "mae", "rmse", "bias_mean", "bias_rx1day", "ralsd"]
    models = {}
    for k, name in enumerate(names):
        middle = float(k + 1)
        runs = [middle] if name == "climatology" else [middle - 0.5, middle, middle + 0.5]
        areas = {}
        for area, times in (("domain", 1.0), ("land", 10.0)):
            areas[area] = {}
            for score in scores:
                sign = -1.0 if score == "bias_rx1day" else 1.0
                values = [sign * times * run for run in runs]
                areas[area][score] = {"runs": values, "mean": sign * times * middle}
        models[name] = {"summary": areas}
    return {"models": models}


def test_the_chart_has_the_rows_and_the_models_of_the_table(script: ModuleType) -> None:
    """The chart shows the short table's scores and models, in the table's order.

    Scripts do not import each other, so this script has its own lists. A
    row's title may be shorter on the chart. Its name in the saved file, its
    decimal places, whether it is written with a sign and the areas it exists
    for must be the table's.
    """
    table = load_script("short_table")
    assert script.MODELS == table.MODELS

    def without_title(rows: list) -> list:
        return [(key, places, signed, areas) for key, _, places, signed, areas in rows]

    assert without_title(script.ROWS) == without_title(table.ROWS)


def test_numbers_are_written_as_the_table_writes_them(script: ModuleType) -> None:
    """Every number at the end of a bar is the text that the table holds for it."""
    # A minus sign and not a hyphen; a plus sign where the sign is the point;
    # no sign on a number that rounds to zero.
    assert script.show(-0.204, 2, True) == "−0.20"
    assert script.show(0.07, 2, True) == "+0.07"
    assert script.show(-0.001, 2, True) == "0.00"
    assert script.show(1.4673, 2, False) == "1.47"

    # And on every value of the saved summary, the same text as the table's script gives.
    table = load_script("short_table")
    summary = json.loads((REPO / "runs" / "summary_test_hist.json").read_text())
    for key, _, places, signed, areas in script.ROWS:
        for area in areas:
            for name, _ in script.MODELS:
                mean = summary["models"][name]["summary"][area][key]["mean"]
                assert script.show(mean, places, signed) == table.show(mean, places, signed)


def test_five_numbers_are_those_of_the_chart_beside_the_paper(script: ModuleType) -> None:
    """A box and its whiskers are drawn from the same five numbers as in the other chart.

    They are the lowest value, the first quartile, the median, the third
    quartile and the highest value. Each script has its own copy of the
    function, and the two must agree.
    """
    values = [1.47, 1.46, 1.48, 1.455, 1.471, 1.47, 1.462, 1.476, 1.459, 1.465]
    assert script.five_numbers([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]) == (1, 3, 5, 7, 9)
    assert script.five_numbers(values) == load_script("paper_figure").five_numbers(values)


def test_a_panel_has_each_model_with_its_mean_and_its_runs(script: ModuleType) -> None:
    """A panel's rows are the five models in the table's order, each with its runs.

    The colours are those of the README's charts: grey for the baseline, blue
    for a network that gives one value and orange for one that gives a
    distribution.
    """
    rows = script.panel_rows(made_up_summary(), "crps", "land")
    assert rows == [
        ("Climatology", script.GREY, 10.0, [10.0]),
        ("DeepESD", script.BLUE, 20.0, [15.0, 20.0, 25.0]),
        ("U-Net", script.BLUE, 30.0, [25.0, 30.0, 35.0]),
        ("Bernoulli-gamma DeepESD", script.ORANGE, 40.0, [35.0, 40.0, 45.0]),
        ("Bernoulli-gamma U-Net", script.ORANGE, 50.0, [45.0, 50.0, 55.0]),
    ]


def test_a_summary_without_one_of_the_models_is_refused(script: ModuleType) -> None:
    """A summary without one of the five models stops the script with its name."""
    summary = made_up_summary()
    del summary["models"]["deepesd-bg"]
    with pytest.raises(SystemExit, match="deepesd-bg"):
        script.panel_rows(summary, "crps", "domain")


def test_the_scale_starts_at_zero_and_holds_every_run_and_its_number(script: ModuleType) -> None:
    """A row's scale holds zero and every run of both areas, with room for a number.

    The two panels of a score share one scale. Where the values are positive
    it starts at zero, where they are negative it ends at zero, and where
    there are both it has room on both sides.
    """
    summary = made_up_summary()

    # Positive values: the largest run is 55 (land).
    panels = [script.panel_rows(summary, "crps", area) for area in ("domain", "land")]
    low, high = script.scale_ends(panels)
    assert low == 0
    assert high > 55 * 1.1

    # Negative values: the lowest run is -55.
    panels = [script.panel_rows(summary, "bias_rx1day", area) for area in ("domain", "land")]
    low, high = script.scale_ends(panels)
    assert low < -55 * 1.1
    assert high == 0

    # Both signs: a mean of -2 with runs to -3, and a mean of 1 with runs to 4.
    panels = [[("a", "#000000", -2.0, [-3.0, -1.0]), ("b", "#000000", 1.0, [-2.0, 4.0])]]
    low, high = script.scale_ends(panels)
    assert low < -3.0 - 0.7
    assert high > 4.0 + 0.7


def test_the_colours_are_those_of_the_readme_charts(script: ModuleType) -> None:
    """The inks and the three colours of the models are the ones the README's charts use."""
    readme = load_script("readme_figures")
    for name in ("INK", "INK_2", "GREY", "BLUE", "ORANGE", "GRID", "WIDTH", "DPI"):
        assert getattr(script, name) == getattr(readme, name)


def test_the_chart_is_drawn_from_a_made_up_summary(script: ModuleType, tmp_path: Path) -> None:
    """The chart is drawn from a summary, 11 inches wide at 160 dots per inch."""
    out = tmp_path / "scores.png"
    script.draw_figure(out, made_up_summary())
    assert matplotlib.image.imread(out).shape[1] == 1760


def table_row(page: str, first_cell: str, which: int) -> list[str]:
    """Find a row of a Markdown table by its first cell.

    Parameters
    ----------
    page : str
        The text of a page.
    first_cell : str
        What the row's first cell holds.
    which : int
        Which of the rows that start with this cell to give, counted from 0
        in the order of the page.

    Returns
    -------
    list of str
        The row's cells, without the spaces around them.
    """
    rows = [line for line in page.splitlines() if line.startswith(f"| {first_cell} |")]
    return [cell.strip() for cell in rows[which].strip("|").split("|")]


def test_the_loss_study_chart_has_the_rows_and_the_losses_of_its_table(script: ModuleType) -> None:
    """The chart of the loss study shows the scores and the losses of the study's table.

    The scores, their titles and their decimal places are those of
    ``scripts/loss_study.py``, and so are the names of the three losses.
    """
    study = load_script("loss_study")
    assert [(key, title, places) for key, title, places, _, _ in script.STUDY_ROWS] == study.ROWS
    assert [label for _, label in script.STUDY_MODELS] == [
        study.LOSS_NAMES[kind] for kind in ("mse", "mae", "logmse")
    ]


def test_the_loss_study_numbers_are_those_of_its_page(script: ModuleType) -> None:
    """Every number at the end of a bar of the loss study is the mean that its page gives.

    The page has a table for the whole domain and then one for land, each
    with a row for each score and a column for each loss. A cell holds the
    mean over the runs and, in brackets, their standard deviation.
    """
    saved = json.loads((REPO / "runs" / "loss_study.json").read_text())
    page = (REPO / "docs" / "loss_study.md").read_text()
    for key, title, places, signed, areas in script.STUDY_ROWS:
        for which, area in enumerate(areas):
            cells = table_row(page, title, which)
            rows = script.study_rows(saved, key, area)
            for column, (_, _, mean, _) in enumerate(rows, start=1):
                assert cells[column].startswith(f"{script.show(mean, places, signed)} (")


def test_the_true_share_of_wet_days_is_marked(script: ModuleType) -> None:
    """The panels of the share of wet days carry the true share, as the page gives it."""
    saved = json.loads((REPO / "runs" / "loss_study.json").read_text())
    page = (REPO / "docs" / "loss_study.md").read_text()
    marks = script.study_marks(saved)
    assert set(marks) == {("wet_share", "domain"), ("wet_share", "land")}
    for which, area in enumerate(("domain", "land")):
        truth = table_row(page, "Share of wet days (1 mm or more)", which)[-1]
        assert f"{marks[('wet_share', area)]:.3f}" == truth


def test_the_loss_study_chart_is_drawn_from_the_saved_file(
    script: ModuleType, tmp_path: Path
) -> None:
    """The chart of the loss study is drawn from the study's saved numbers, 11 inches wide."""
    saved = json.loads((REPO / "runs" / "loss_study.json").read_text())
    out = tmp_path / "loss_study.png"
    script.draw_loss_study(out, saved)
    assert matplotlib.image.imread(out).shape[1] == 1760


def test_the_loss_study_page_shows_the_chart() -> None:
    """The page of the loss study shows its chart, and the picture is in the repository."""
    page = (REPO / "docs" / "loss_study.md").read_text()
    assert "](figures/loss_study.png)" in page
    assert (REPO / "docs" / "figures" / "loss_study.png").exists()


def test_the_results_page_shows_the_chart() -> None:
    """The results page shows the chart, and the picture it names is in the repository."""
    page = (REPO / "docs" / "results.md").read_text()
    assert "](figures/scores.png)" in page
    assert (REPO / "docs" / "figures" / "scores.png").exists()
