"""Tests of ``scripts/study_figures.py``: what the charts of the side studies rest on.

The charts are pictures and are looked at, not tested. What is tested is where
their values come from: the training records of the final runs, the tables of
the timing page, the saved numbers of the study of the number of draws, and
the saved runs of the comparisons of settings, each set beside what the pages
already say.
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
    """Give ``scripts/study_figures.py`` as a module."""
    return load_script("study_figures")


def table_row(page: str, first_cell: str, which: int = 0) -> list[str]:
    """Find a row of a Markdown table by its first cell.

    Parameters
    ----------
    page : str
        The text of a page.
    first_cell : str
        What the row's first cell holds.
    which : int, default 0
        Which of the rows that start with this cell to give, counted from 0
        in the order of the page.

    Returns
    -------
    list of str
        The row's cells, without the spaces around them.
    """
    rows = [line for line in page.splitlines() if line.startswith(f"| {first_cell} |")]
    return [cell.strip() for cell in rows[which].strip("|").split("|")]


# ------------------------------------------------------------ training curves


def test_a_training_record_gives_the_loss_of_each_epoch(script: ModuleType, tmp_path: Path) -> None:
    """The early-stopping loss of each epoch is read from a run's training record."""
    (tmp_path / "history.csv").write_text(
        "epoch,fit_loss,val_loss,seconds\n1,9.0,5.0,1.0\n2,8.0,3.0,1.0\n3,7.0,4.0,1.0\n"
    )
    assert script.read_losses(tmp_path) == [5.0, 3.0, 4.0]


def test_the_best_epoch_is_the_first_with_the_lowest_loss(script: ModuleType) -> None:
    """The epoch whose weights are kept is the first one with the lowest loss, counted from 1."""
    assert script.best_epoch([5.0, 3.0, 4.0, 3.0]) == 2


def test_the_curves_are_of_the_networks_of_the_short_table(script: ModuleType) -> None:
    """The chart has a panel for each of the four networks, by the names of their runs.

    They are the networks of the short table, in its order, under its names.
    """
    table = load_script("short_table")
    assert script.NETWORKS == [pair for pair in table.MODELS if pair[0] != "climatology"]


def test_each_network_has_ten_runs_with_a_record(script: ModuleType) -> None:
    """Ten run folders are found for each network, each with a training record."""
    for name, _ in script.NETWORKS:
        folders = script.run_folders(REPO / "runs", name)
        assert [folder.name for folder in folders] == [f"{name}-seed{k}" for k in range(10)]
        assert all((folder / "history.csv").exists() for folder in folders)


def test_every_run_stopped_one_patience_after_its_best_epoch(script: ModuleType) -> None:
    """The dot of a run is where early stopping says the kept weights are.

    Training stops when the loss has not fallen for as many epochs as the
    patience. So for a run that early stopping ended, the best epoch is the
    last epoch less the patience. This holds for all 40 runs of the chart.
    """
    for name, _ in script.NETWORKS:
        for folder in script.run_folders(REPO / "runs", name):
            losses = script.read_losses(folder)
            patience = json.loads((folder / "config.json").read_text())["patience"]
            assert script.best_epoch(losses) == len(losses) - patience


# --------------------------------------------------------------------- timing


def test_the_times_are_read_from_the_timing_page(script: ModuleType) -> None:
    """The seconds for an epoch are those of the tables of ``docs/timing.md``."""
    times = script.read_timing(REPO / "docs" / "timing.md")
    assert times[("deepesd", "Processor", 32)] == 2.39
    assert times[("deepesd", "Graphics card", 32)] == 0.45
    assert times[("unet", "Processor", 32)] == 62.40
    assert times[("unet", "Graphics card", 256)] == 2.24

    # Two networks, two devices and two batch sizes.
    assert len(times) == 8


def test_the_timing_chart_is_of_the_batch_size_used_for_training(script: ModuleType) -> None:
    """The chart shows the batch size that the final runs were trained with."""
    config = json.loads((REPO / "runs" / "unet-bg-seed0" / "config.json").read_text())
    assert script.TRAINING_BATCH == config["batch_size"]


# ------------------------------------------------------------ number of draws


def test_the_error_and_the_noise_are_those_of_the_page(script: ModuleType) -> None:
    """Each point of the first run's two lines is a number of the page's first table.

    For each number of draws the chart has the mean over the seeds of how
    much too high the estimate is, and the standard deviation of the estimate
    over the seeds. Written as the page writes them, they are in its row.
    """
    saved = json.loads((REPO / "runs" / "sweeps" / "crps_draws.json").read_text())
    page = (REPO / "docs" / "crps_draws.md").read_text()

    # In a row of the first table the domain's numbers come first, then land's.
    for area, noise_cell, error_cell in (("domain", 2, 3), ("land", 6, 7)):
        points = script.seed_points(saved, area)
        assert [n for n, _, _ in points] == [10, 25, 50, 100, 200, 500, 1000]
        for n, error, noise in points:
            row = table_row(page, str(n), which=0)
            assert row[error_cell].startswith(f"{error:.4f} ")
            assert row[noise_cell] == f"{noise:.5f}"


def test_the_spread_between_runs_is_that_of_the_page(script: ModuleType) -> None:
    """Each point of the line of the spread between runs is a number of the second table."""
    saved = json.loads((REPO / "runs" / "sweeps" / "crps_draws.json").read_text())
    page = (REPO / "docs" / "crps_draws.md").read_text()
    for area, cell in (("domain", 2), ("land", 5)):
        points = script.run_points(saved, area)
        assert [n for n, _ in points] == [50, 100, 200, 500, 1000]
        for n, spread in points:
            # The first table has a row for each of these numbers too, so the
            # second table's row is the second match.
            assert table_row(page, str(n), which=1)[cell] == f"{spread:.4f}"


# ---------------------------------------------------- comparisons of settings


def setting_table(page: str, title: str) -> tuple[list[str], list[list[str]]]:
    """Read a network's table of settings from a page of a comparison of settings.

    Parameters
    ----------
    page : str
        The text of the page.
    title : str
        The network's name in the page's headings.

    Returns
    -------
    tuple
        The names of the table's columns, and its rows as lists of cells, in
        the order of the page. Only the part of the page under the heading
        "<title>: lowest early-stopping loss by setting" is read, up to the
        next heading: the table of every run that follows has rows that start
        with the same two cells.
    """
    start = page.index(f"## {title}: lowest early-stopping loss by setting\n")
    part = page[start : page.index("\n## ", start + 1)]
    lines = [line for line in part.splitlines() if line.startswith("|")]
    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]

    # The second line of a Markdown table is the rule under its head.
    return cells[0], cells[2:]


def test_the_comparisons_are_named_as_their_pages_name_them(script: ModuleType) -> None:
    """A chart's title, its decimal places and its learning rates are written as on the page.

    The script has its own copies of the names and of the decimal places of
    ``scripts/settings_sweep.py``, and the two must agree.
    """
    sweep = load_script("settings_sweep")
    assert script.LOSS_DIGITS == sweep.LOSS_DIGITS
    for stem, _ in script.SWEEPS:
        results = json.loads((REPO / "runs" / "sweeps" / f"{stem}.json").read_text())
        assert script.sweep_title(results) == sweep.network_title(results)
    assert script.setting_words(0.0003, 5) == f"{sweep.format_lr(0.0003)}, patience 5"


@pytest.mark.parametrize(
    "stem", ["unet", "deepesd", "unet_bg", "deepesd_bg", "unet_mae", "unet_logmse"]
)
def test_a_comparison_has_the_settings_and_the_means_of_its_table(
    script: ModuleType, stem: str
) -> None:
    """A chart's rows are the settings of the page's table, with its means and its dead runs.

    Each row has a dot for every run of its setting. The number at its end is
    the mean that the table gives, and as many of its runs are marked as
    giving the same map every day as the table counts.
    """
    results = json.loads((REPO / "runs" / "sweeps" / f"{stem}.json").read_text())
    page = (REPO / dict(script.SWEEPS)[stem]).read_text()
    head, table = setting_table(page, script.sweep_title(results))
    digits = script.LOSS_DIGITS[results.get("kind", "mse")]

    rows = script.sweep_rows(results)
    assert len(rows) == len(table)
    for (lr, patience, mean, runs), cells in zip(rows, table, strict=True):
        assert script.setting_words(lr, patience) == f"{cells[0]}, patience {cells[1]}"
        assert str(len(runs)) == cells[head.index("Runs")]
        assert f"{mean:.{digits}f}" == cells[head.index("Mean")]
        assert str(sum(dead for _, dead in runs)) == cells[head.index("Dead runs")]


def test_a_comparison_chart_is_drawn_for_every_saved_file(
    script: ModuleType, tmp_path: Path
) -> None:
    """Each comparison's chart is drawn from its saved runs, 11 inches wide."""
    for stem, _ in script.SWEEPS:
        results = json.loads((REPO / "runs" / "sweeps" / f"{stem}.json").read_text())
        script.draw_sweep(tmp_path / f"{stem}.png", results)
        assert matplotlib.image.imread(tmp_path / f"{stem}.png").shape[1] == 1760


# ----------------------------------------------------- the files and the pages


def test_the_colours_are_those_of_the_readme_charts(script: ModuleType) -> None:
    """The inks and the colours of the models are the ones the README's charts use."""
    readme = load_script("readme_figures")
    for name in ("INK", "INK_2", "GREY", "BLUE", "ORANGE", "GRID", "WIDTH", "DPI"):
        assert getattr(script, name) == getattr(readme, name)


def test_the_three_charts_are_drawn_from_the_saved_files(
    script: ModuleType, tmp_path: Path
) -> None:
    """Each chart is drawn from the repository's files, 11 inches wide at 160 dots per inch."""
    script.draw_training_curves(tmp_path / "curves.png", REPO / "runs")
    script.draw_timing(tmp_path / "timing.png", script.read_timing(REPO / "docs" / "timing.md"))
    saved = json.loads((REPO / "runs" / "sweeps" / "crps_draws.json").read_text())
    script.draw_draws(tmp_path / "draws.png", saved)
    for name in ("curves", "timing", "draws"):
        assert matplotlib.image.imread(tmp_path / f"{name}.png").shape[1] == 1760


@pytest.mark.parametrize(
    ("page", "picture"),
    [
        ("docs/design.md", "figures/training_curves.png"),
        ("README.md", "docs/figures/timing.png"),
        ("docs/crps_draws.md", "figures/crps_draws.png"),
        ("docs/unet_sweep.md", "figures/sweep_unet.png"),
        ("docs/unet_sweep.md", "figures/sweep_deepesd.png"),
        ("docs/unet_bg_sweep.md", "figures/sweep_unet_bg.png"),
        ("docs/deepesd_bg_sweep.md", "figures/sweep_deepesd_bg.png"),
        ("docs/loss_study_mae_sweep.md", "figures/sweep_unet_mae.png"),
        ("docs/loss_study_logmse_sweep.md", "figures/sweep_unet_logmse.png"),
    ],
)
def test_a_page_shows_each_chart(page: str, picture: str) -> None:
    """Each chart is shown on a page, and the picture is in the repository."""
    assert f"]({picture})" in (REPO / page).read_text()
    assert (REPO / "docs" / "figures" / Path(picture).name).exists()
