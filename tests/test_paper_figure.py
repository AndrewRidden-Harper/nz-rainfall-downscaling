"""Tests of ``scripts/paper_figure.py``: what the chart beside the paper's scores rests on.

The chart is a picture and is looked at, not tested. What is tested is where
its values come from: the file of the paper's scores, the saved values of this
project's models, the order and the colours of the rows, the length of each
panel's scale, and that the chart is drawn to a file.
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
    """Give ``scripts/paper_figure.py`` as a module."""
    return load_script("paper_figure")


def made_up_saved() -> dict:
    """Make the saved values of five models, as ``scripts/paper_form.py`` writes them.

    Returns
    -------
    dict
        Under ``"models"``, for each of the five models and each of the five
        scores, a mean and a standard deviation over runs. The mean is the
        model's place in the list plus one, the same for every score, and the
        standard deviation is a tenth of it. Climatology has no runs, so its
        standard deviation is ``None``.
    """
    names = ["climatology", "deepesd-mse-p15", "unet-mse", "deepesd-bg", "unet-bg"]
    scores = ["rmse", "mean", "sdii", "rx1day", "ralsd"]
    models = {}
    for k, name in enumerate(names):
        mean = float(k + 1)
        sd = None if name == "climatology" else mean / 10
        models[name] = {score: {"mean": mean, "sd": sd, "runs": [mean]} for score in scores}
    return {"models": models}


def test_the_paper_scores_are_read_as_the_table_script_reads_them(script: ModuleType) -> None:
    """The chart and the table read the same 40 entries from the same file.

    Scripts do not import each other, so this script has its own reader of the
    file. It must give what the reader of ``scripts/paper_form.py`` gives.
    """
    path = REPO / "docs" / "paper_nz_scores.csv"
    paper = script.read_paper_scores(path)

    # Forty entries, each with the five scores, the first as the file gives it.
    assert len(paper) == 40
    assert all(set(scores) == set(script.SCORES) for scores in paper.values())
    assert paper["RCMGEM-mv-orog"]["rmse"] == 5.58

    # The same as the table's script reads.
    assert paper == load_script("paper_form").read_paper_scores(path)


def test_the_scores_and_their_names_are_those_of_the_table(script: ModuleType) -> None:
    """The chart shows the table's five scores, in its order and under its names."""
    table = load_script("paper_form")
    assert script.SCORES == table.SCORES
    assert script.TITLES == table.TITLES


def test_paper_values_are_one_score_of_every_entry_in_order(script: ModuleType) -> None:
    """One panel's ticks are one score of every entry, from the lowest to the highest."""
    paper = {
        "a": {"rmse": 6.0, "mean": 0.5},
        "b": {"rmse": 5.0, "mean": 0.9},
        "c": {"rmse": 7.5, "mean": 0.1},
    }
    assert script.paper_values(paper, "rmse") == [5.0, 6.0, 7.5]
    assert script.paper_values(paper, "mean") == [0.1, 0.5, 0.9]


def test_five_numbers_are_the_ends_the_quartiles_and_the_median(script: ModuleType) -> None:
    """The box and its whiskers are drawn from five numbers of the paper's values.

    They are the lowest value, the value a quarter of the way up, the median,
    the value three quarters of the way up, and the highest. For 1 to 9 these
    are 1, 3, 5, 7 and 9. With an even number of values the median is the mean
    of the middle two.
    """
    assert script.five_numbers([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]) == (1, 3, 5, 7, 9)
    assert script.five_numbers([1.0, 2.0, 3.0, 4.0])[2] == 2.5


def test_the_box_has_the_lowest_median_and_highest_of_the_table(script: ModuleType) -> None:
    """The chart's lowest value, median and highest value are the ones the table prints.

    The table's three rows on the paper's 40 entries are saved beside this
    project's values. The chart works its five numbers out from the file of
    the paper's scores, and three of them must agree with those rows.
    """
    paper = script.read_paper_scores(REPO / "docs" / "paper_nz_scores.csv")
    saved = json.loads((REPO / "runs" / "paper_form.json").read_text())
    for score in script.SCORES:
        lowest, _, median, _, highest = script.five_numbers(script.paper_values(paper, score))
        table = saved["paper_spread"][score]
        assert lowest == table["lowest"]
        assert median == pytest.approx(table["median"])
        assert highest == table["highest"]


def test_project_rows_are_in_three_groups_with_mean_and_spread(script: ModuleType) -> None:
    """The bars are this project's five models in three groups, each with its spread.

    The groups are those of the README's charts: the baseline, the two
    networks that give one value, and the two that give a distribution, whose
    mean is what is scored here. A model without runs has a spread of zero.
    """
    groups = script.project_rows(made_up_saved(), "sdii")

    # Three groups, with the colours of the README's charts.
    assert [heading for heading, _, _ in groups] == [
        "Ignores the weather",
        "One value per cell",
        "A distribution's mean",
    ]
    assert [colour for _, colour, _ in groups] == [script.GREY, script.BLUE, script.ORANGE]

    # Each row: the model's name, its mean and its standard deviation over runs.
    assert [rows for _, _, rows in groups] == [
        [("Climatology", 1.0, 0.0)],
        [("DeepESD", 2.0, 0.2), ("U-Net", 3.0, 0.3)],
        [("DeepESD", 4.0, 0.4), ("U-Net", 5.0, 0.5)],
    ]


def test_project_rows_stop_when_a_model_is_not_saved(script: ModuleType) -> None:
    """A saved file without one of the five models stops the script with its name."""
    saved = made_up_saved()
    del saved["models"]["unet-bg"]
    with pytest.raises(SystemExit, match="unet-bg"):
        script.project_rows(saved, "rmse")


def test_the_scale_holds_every_value_and_its_label(script: ModuleType) -> None:
    """A panel's scale ends beyond the largest thing drawn, with room for a number.

    The largest thing is the paper's highest value or the end of a bar's
    spread, whichever is further from zero.
    """
    paper = [5.0, 6.0, 8.0]

    # The paper's highest value is the largest.
    rows = [("a", "#000000", [("x", 4.0, 0.5)])]
    assert script.scale_end(paper, rows) > 8.0 * 1.1

    # A bar with its spread is the largest: 9.0 + 1.0.
    rows = [("a", "#000000", [("x", 9.0, 1.0)])]
    assert script.scale_end(paper, rows) > 10.0 * 1.1


def test_the_colours_are_those_of_the_readme_charts(script: ModuleType) -> None:
    """The inks and the three colours of the models are the ones the README's charts use."""
    readme = load_script("readme_figures")
    for name in ("INK", "INK_2", "GREY", "BLUE", "ORANGE", "GRID", "WIDTH", "DPI"):
        assert getattr(script, name) == getattr(readme, name)


def test_the_chart_is_drawn_from_the_saved_files(script: ModuleType, tmp_path: Path) -> None:
    """The chart is drawn from the repository's two files, 11 inches wide at 160 dots per inch."""
    paper = script.read_paper_scores(REPO / "docs" / "paper_nz_scores.csv")
    saved = json.loads((REPO / "runs" / "paper_form.json").read_text())
    out = tmp_path / "paper_scores.png"
    script.draw_figure(out, paper, saved)
    assert matplotlib.image.imread(out).shape[1] == 1760


def test_the_results_page_shows_the_chart() -> None:
    """The results page shows the chart, and the picture it names is in the repository."""
    page = (REPO / "docs" / "results.md").read_text()
    assert "](figures/paper_scores.png)" in page
    assert (REPO / "docs" / "figures" / "paper_scores.png").exists()
