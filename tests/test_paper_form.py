"""Tests of the script that puts scores in the form of the paper's scorecards.

They run on a few made-up numbers, without any data files.
"""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import cftime
import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "paper_form.py"


@pytest.fixture(scope="module")
def paper_form() -> ModuleType:
    """Load the script as a module, so that its functions can be called."""
    spec = importlib.util.spec_from_file_location("paper_form", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def four_days() -> np.ndarray:
    """Give four dates in the benchmark's calendar: two in 2001 and two in 2002.

    Returns
    -------
    numpy.ndarray of cftime dates, shape (4,)
        1 and 2 January of 2001, then 1 and 2 January of 2002.
    """
    return np.array(
        [
            cftime.DatetimeNoLeap(2001, 1, 1),
            cftime.DatetimeNoLeap(2001, 1, 2),
            cftime.DatetimeNoLeap(2002, 1, 1),
            cftime.DatetimeNoLeap(2002, 1, 2),
        ]
    )


def test_root_mean_square_skips_cells_without_a_value(paper_form: ModuleType) -> None:
    """The reduction squares, averages and takes the root over the cells that hold a value."""
    # Two cells hold 3 and 4, and two hold no value.
    field = np.array([[3.0, np.nan], [4.0, np.nan]])

    # By hand: sqrt((9 + 16) / 2).
    assert paper_form.root_mean_square(field) == pytest.approx(np.sqrt(12.5))


def test_scores_of_a_worked_example(paper_form: ModuleType) -> None:
    """Two cells and four days, with every score worked out by hand."""
    # Rain that fell: cell A gets 0, 2, 4, 0 and cell B gets 1 mm every day.
    truth = np.array([[0, 1], [2, 1], [4, 1], [0, 1]], dtype=np.float32).reshape(4, 1, 2)

    # Predicted rain: cell A gets 1, 2, 2, 0 and cell B gets 3, 1, 1, 3.
    pred = np.array([[1, 3], [2, 1], [2, 1], [0, 3]], dtype=np.float32).reshape(4, 1, 2)

    scores = paper_form.paper_form_scores(pred, truth, four_days())

    # RMSE. The mean squared error over the days is 1.25 at A (errors 1, 0, -2,
    # 0) and 2 at B (errors 2, 0, 0, 2). The paper's form pools the cells
    # before the root: sqrt((1.25 + 2) / 2).
    assert scores["rmse"] == pytest.approx(np.sqrt(1.625))

    # That is not the form of this project's main tables, which average the
    # two cells' own roots: (sqrt(1.25) + sqrt(2)) / 2 is smaller.
    assert scores["rmse"] > (np.sqrt(1.25) + np.sqrt(2.0)) / 2 + 1e-3

    # Mean rainfall. A: 1.25 predicted against 1.5, bias -0.25. B: 2 against 1,
    # bias +1. Root mean square of the two biases: sqrt((0.0625 + 1) / 2).
    assert scores["mean"] == pytest.approx(np.sqrt(0.53125))

    # SDII, the mean over days with 1 mm or more. A: predicted (1 + 2 + 2) / 3
    # against (2 + 4) / 2, bias -4/3. B: 2 against 1, bias +1.
    assert scores["sdii"] == pytest.approx(np.sqrt((16 / 9 + 1) / 2))

    # Rx1day, the mean of the two years' wettest days. A: (2 + 2) / 2 against
    # (2 + 4) / 2, bias -1. B: (3 + 3) / 2 against 1, bias +2.
    assert scores["rx1day"] == pytest.approx(np.sqrt(2.5))


def test_cell_without_a_wet_day_is_left_out_of_sdii(paper_form: ModuleType) -> None:
    """A cell where the truth has no wet day has no SDII, so it drops out of that score."""
    # The worked example's two cells, and a third cell C where no rain fell.
    truth = np.array([[0, 1, 0], [2, 1, 0], [4, 1, 0], [0, 1, 0]], dtype=np.float32)
    truth = truth.reshape(4, 1, 3)

    # The prediction puts 2 mm on one day in cell C.
    pred = np.array([[1, 3, 0], [2, 1, 0], [2, 1, 0], [0, 3, 2]], dtype=np.float32)
    pred = pred.reshape(4, 1, 3)

    scores = paper_form.paper_form_scores(pred, truth, four_days())

    # The SDII score is that of cells A and B alone, as in the worked example.
    assert scores["sdii"] == pytest.approx(np.sqrt((16 / 9 + 1) / 2))

    # The mean-rainfall score does count cell C, whose bias is 0.5 mm/day:
    # sqrt((0.0625 + 1 + 0.25) / 3).
    assert scores["mean"] == pytest.approx(np.sqrt(1.3125 / 3))


def test_paper_scores_are_read_and_summarised(paper_form: ModuleType, tmp_path: Path) -> None:
    """The file's note lines are skipped, and each score gets a lowest, median and highest."""
    # A small file in the layout of docs/paper_nz_scores.csv.
    path = tmp_path / "paper.csv"
    path.write_text(
        "# A note about where the numbers come from.\n"
        "model,rmse,mean,sdii,rx1day,ralsd\n"
        "A,5.0,0.1,1.0,10,1\n"
        "B,6.0,0.3,2.0,20,3\n"
        "C,9.0,0.2,4.0,40,2\n"
    )

    paper = paper_form.read_paper_scores(path)

    # Three entries, each with the five scores as numbers.
    assert list(paper) == ["A", "B", "C"]
    assert paper["B"] == {"rmse": 6.0, "mean": 0.3, "sdii": 2.0, "rx1day": 20.0, "ralsd": 3.0}

    # The spread of each score over the entries.
    spread = paper_form.paper_spread(paper)
    assert spread["rmse"] == {"lowest": 5.0, "median": 6.0, "highest": 9.0}
    assert spread["mean"] == {"lowest": 0.1, "median": 0.2, "highest": 0.3}


def test_mean_and_spread_over_runs(paper_form: ModuleType) -> None:
    """The spread over runs is the sample standard deviation, and one run has none."""
    assert paper_form.mean_sd([1.0, 2.0, 3.0]) == (pytest.approx(2.0), pytest.approx(1.0))
    assert paper_form.mean_sd([4.0]) == (4.0, None)


def test_model_titles(paper_form: ModuleType) -> None:
    """A model's name in the table is built from its run folders' name."""
    assert paper_form.model_title("climatology") == "Climatology"
    assert paper_form.model_title("deepesd-mse-p15") == "DeepESD"
    assert paper_form.model_title("unet-mse") == "U-Net"
    assert paper_form.model_title("unet-bg") == "Bernoulli-gamma U-Net"
    assert paper_form.model_title("deepesd-bg") == "Bernoulli-gamma DeepESD"


def test_table_layout(paper_form: ModuleType) -> None:
    """The table has the paper's spread, the named entries, then this project's models."""
    # Three made-up entries of the paper.
    paper = {
        "A": {"rmse": 5.0, "mean": 0.1, "sdii": 1.0, "rx1day": 10.0, "ralsd": 1.0},
        "B": {"rmse": 6.0, "mean": 0.3, "sdii": 2.0, "rx1day": 20.0, "ralsd": 3.0},
        "C": {"rmse": 9.0, "mean": 0.2, "sdii": 4.0, "rx1day": 40.0, "ralsd": 2.0},
    }

    # One model of this project with two runs, and one with a single value.
    ours = {
        "climatology": {
            "rmse": [8.5],
            "mean": [0.2],
            "sdii": [5.0],
            "rx1day": [70.0],
            "ralsd": [189.0],
        },
        "unet-mse": {
            "rmse": [5.0, 5.2],
            "mean": [0.25, 0.35],
            "sdii": [2.0, 2.0],
            "rx1day": [22.0, 24.0],
            "ralsd": [70.0, 80.0],
        },
    }

    lines = paper_form.table(paper, ours, closest=("B",)).splitlines()

    # The heading row names the five scores, and a row of dashes follows.
    assert lines[0] == "| | RMSE | Mean rainfall | SDII | Rx1day | RALSD |"
    assert lines[1] == "|---|---|---|---|---|---|"

    # The paper's spread, to three significant figures as in its figure.
    assert lines[2] == "| The paper's 3 entries: lowest | 5 | 0.1 | 1 | 10 | 1 |"
    assert lines[3] == "| The paper's 3 entries: median | 6 | 0.2 | 2 | 20 | 2 |"
    assert lines[4] == "| The paper's 3 entries: highest | 9 | 0.3 | 4 | 40 | 3 |"

    # The entry named as closest in design.
    assert lines[5] == "| The paper's B | 6 | 0.3 | 2 | 20 | 3 |"

    # This project's models: a single value, then a mean with the spread over runs.
    assert lines[6] == "| Here: Climatology | 8.500 | 0.200 | 5.000 | 70.00 | 189.0 |"
    assert lines[7] == (
        "| Here: U-Net | 5.100 (0.141) | 0.300 (0.071) | 2.000 (0.000) "
        "| 23.00 (1.41) | 75.0 (7.1) |"
    )
    assert len(lines) == 8


def test_the_results_page_holds_the_table_of_the_saved_scores(paper_form: ModuleType) -> None:
    """``docs/results.md`` shows the table made from the saved scores and the paper's values.

    The table on the page is printed by the script, so that no number in it is
    typed by hand; this keeps the page from drifting away from the saved file.
    """
    root = Path(__file__).parents[1]
    paper = paper_form.read_paper_scores(root / "docs" / "paper_nz_scores.csv")
    saved = json.loads((root / "runs" / "paper_form.json").read_text())

    # Each model's values, one per run, as the table function takes them.
    ours = {
        name: {score: scores[score]["runs"] for score in paper_form.SCORES}
        for name, scores in saved["models"].items()
    }

    page = (root / "docs" / "results.md").read_text()
    assert paper_form.table(paper, ours) in page
