"""Tests of ``scripts/readme_figures.py``: the choices and the numbers behind the README's figures.

The figures themselves are pictures and are looked at, not tested. What is
tested is what each picture rests on: which days of a month are shown, which
line of cells is drawn, where the chart's values and the diagram's counts of
weights come from, which run may be run on a day of the test years, and that
each figure is drawn to a file from made-up data.
"""

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import matplotlib.image
import numpy as np
import pytest

from nzrain.models import build_model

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
    """Give ``scripts/readme_figures.py`` as a module."""
    return load_script("readme_figures")


def made_up_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a small grid with a block of land in the middle.

    Returns
    -------
    lat : numpy.ndarray, shape (40,)
        Latitudes of the cell centres, from 47 S northwards in steps of 0.25 degrees.
    lon : numpy.ndarray, shape (30,)
        Longitudes of the cell centres, from 166 E eastwards in steps of 0.25 degrees.
    land : numpy.ndarray of bool, shape (40, 30)
        True for land cells.
    """
    lat = -47.0 + np.arange(40) * 0.25
    lon = 166.0 + np.arange(30) * 0.25
    land = np.zeros((40, 30), dtype=bool)
    land[10:30, 8:20] = True
    return lat, lon, land


def made_up_summary() -> dict:
    """Build a summary with the layout of ``runs/summary_test_hist.json`` and round numbers.

    Returns
    -------
    dict
        Five models, each with a mean CRPS over the domain (5 down to 1) and
        over land (twice that), and a bias of the wettest day of the year of
        minus ten times its CRPS. The CRPS skill against the first model is
        one minus the model's CRPS over the first model's: 0, 0.2, 0.4, 0.6
        and 0.8 over both areas.
    """
    names = ["climatology", "deepesd-mse-p15", "unet-mse", "deepesd-bg", "unet-bg"]
    models = {}
    for k, name in enumerate(names):
        value = 5.0 - k
        skill = {"mean": 1 - value / 5.0}
        models[name] = {
            "summary": {
                "domain": {
                    "crps": {"mean": value},
                    "bias_rx1day": {"mean": -10 * value},
                    "skill": skill,
                },
                "land": {
                    "crps": {"mean": 2 * value},
                    "bias_rx1day": {"mean": -20 * value},
                    "skill": skill,
                },
            }
        }
    return {"models": models}


def made_up_run(folder: Path, kind: str, scored_on: list[str]) -> Path:
    """Write the two files of a run that the script reads before running a network.

    Parameters
    ----------
    folder : pathlib.Path
        The folder that holds the run's folder.
    kind : str
        What the network outputs: ``"bg"`` for a distribution, ``"mse"`` for
        one value per cell.
    scored_on : list of str
        The periods the run's scores file has an entry for.

    Returns
    -------
    pathlib.Path
        The run's folder.
    """
    run_dir = folder / f"unet-{kind}-seed0"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(json.dumps({"model": "unet", "kind": kind}))
    (run_dir / "scores.json").write_text(json.dumps({period: {} for period in scored_on}))
    return run_dir


def test_three_days_of_a_month_are_picked_by_rain_over_land(script: ModuleType) -> None:
    """The driest, the median and the wettest day of the month, by mean rain over land."""
    # Two days of December 1982 and five of January 1983.
    dates = [(1982, 12, 30), (1982, 12, 31)] + [(1983, 1, d) for d in range(1, 6)]

    # One land cell and one sea cell. December holds the wettest and the driest
    # day of all, and the sea is wettest on 2 January: neither may be picked.
    over_land = [99.0, 0.0, 4.0, 1.0, 9.0, 2.0, 6.0]
    rain = np.array([[[value, 0.0]] for value in over_land])
    rain[3, 0, 1] = 500.0
    land = np.array([[True, False]])

    # January's days in order of rain over land: 1, 2, 4, 6, 9 mm.
    picks = script.pick_days(dates, rain, land, 1983, 1)
    assert picks == [(3, "the driest day"), (2, "the median day"), (4, "the wettest day")]


def test_a_month_outside_the_period_is_refused(script: ModuleType) -> None:
    """A month with no days in the period cannot be drawn."""
    rain = np.ones((1, 1, 2))
    with pytest.raises(SystemExit) as stopped:
        script.pick_days([(1983, 1, 1)], rain, np.array([[True, False]]), 2001, 1)
    assert "no days" in str(stopped.value.code)


def test_the_line_of_cells_is_the_row_nearest_the_latitude(script: ModuleType) -> None:
    """The line drawn across the map is the row of cells whose centres are nearest."""
    lat, _, _ = made_up_grid()

    # Rows are 0.25 degrees apart from 47 S: 43.5 S is row 14, and 43.4 S is nearest to it.
    assert script.nearest_row(lat, -43.5) == 14
    assert script.nearest_row(lat, -43.4) == 14
    assert script.nearest_row(lat, -43.3) == 15


def test_the_chart_takes_its_values_from_the_saved_summary(script: ModuleType) -> None:
    """Each bar is a model's mean CRPS for the area, in three groups from top to bottom."""
    groups = script.chart_groups(made_up_summary(), "land")
    assert groups == [
        ("Ignores the day's weather", script.GREY, [("Climatology", 10.0)]),
        ("One value per cell", script.BLUE, [("DeepESD", 8.0), ("U-Net", 6.0)]),
        ("A distribution per cell", script.ORANGE, [("DeepESD", 4.0), ("U-Net", 2.0)]),
    ]

    # The other area gives the other numbers, in the same order.
    values = [
        value
        for _, _, rows in script.chart_groups(made_up_summary(), "domain")
        for _, value in rows
    ]
    assert values == [5.0, 4.0, 3.0, 2.0, 1.0]


def test_a_summary_without_one_of_the_models_is_refused(script: ModuleType) -> None:
    """The chart is not drawn with a model missing."""
    summary = made_up_summary()
    del summary["models"]["unet-bg"]
    with pytest.raises(SystemExit) as stopped:
        script.chart_groups(summary, "domain")
    assert "unet-bg" in str(stopped.value.code)


def test_the_skill_chart_has_the_four_networks_and_not_the_baseline(script: ModuleType) -> None:
    """Each bar is a network's mean CRPS skill against climatology, in two groups.

    Climatology's skill against itself is zero by definition, so it has no row.
    """
    groups = script.skill_groups(made_up_summary(), "land")
    assert [(heading, colour) for heading, colour, _ in groups] == [
        ("One value per cell", script.BLUE),
        ("A distribution per cell", script.ORANGE),
    ]
    values = [(label, round(value, 6)) for _, _, rows in groups for label, value in rows]
    assert values == [("DeepESD", 0.2), ("U-Net", 0.4), ("DeepESD", 0.6), ("U-Net", 0.8)]


def test_the_readme_gives_the_highest_skill_as_the_chart_shows_it() -> None:
    """The README's sentence on the highest skill holds the two numbers of the saved summary.

    The model named is the one with the highest skill over both areas, and
    the numbers have two decimal places, as the short table writes them.
    """
    summary = json.loads((REPO / "runs" / "summary_test_hist.json").read_text())

    def skill(name: str, area: str) -> float:
        return summary["models"][name]["summary"][area]["skill"]["mean"]

    networks = ["deepesd-mse-p15", "unet-mse", "deepesd-bg", "unet-bg"]
    assert max(networks, key=lambda name: skill(name, "domain")) == "unet-bg"
    assert max(networks, key=lambda name: skill(name, "land")) == "unet-bg"

    sentence = (
        "The highest is the Bernoulli-gamma U-Net's, "
        f"{skill('unet-bg', 'domain'):.2f} over the whole area "
        f"and {skill('unet-bg', 'land'):.2f} over land."
    )
    assert sentence in (REPO / "README.md").read_text()


def test_the_shortfall_is_the_bias_of_the_wettest_day_with_its_sign_turned(
    script: ModuleType,
) -> None:
    """Each bar says by how much the wettest day of the year is too weak, over the whole area."""
    assert script.shortfall_groups(made_up_summary()) == [
        ("Ignores the weather", script.GREY, [("Climatology", 50.0)]),
        ("One value per cell", script.BLUE, [("DeepESD", 40.0), ("U-Net", 30.0)]),
        ("A distribution's mean", script.ORANGE, [("DeepESD", 20.0), ("U-Net", 10.0)]),
    ]


def test_the_close_up_keeps_the_cells_inside_the_window(script: ModuleType) -> None:
    """The close-up shows the cells whose centres lie inside the window."""
    lat, lon, _ = made_up_grid()

    # The window runs from 43.3 S to 38.9 S and from 170.6 E to 176.6 E. The
    # grid's rows are at 47 S, 46.75 S, ... and its columns at 166 E, 166.25 E,
    # ... up to 173.25 E, so the window reaches beyond the grid's east edge.
    rows, cols = script.cells_in_window(lat, lon, (170.6, 176.6, -43.3, -38.9))
    assert lat[rows].min() == pytest.approx(-43.25) and lat[rows].max() == pytest.approx(-39.0)
    assert lon[cols].min() == pytest.approx(170.75) and lon[cols].max() == pytest.approx(173.25)
    assert rows.sum() == 18 and cols.sum() == 11


def test_weights_are_counted_from_the_networks(script: ModuleType) -> None:
    """The diagram's counts of weights are those of the networks the package builds."""
    counts = script.count_weights()
    assert set(counts) == {("deepesd", "mse"), ("deepesd", "bg"), ("unet", "mse"), ("unet", "bg")}
    for (model, kind), count in counts.items():
        assert count == sum(p.numel() for p in build_model(model, kind).parameters())


@pytest.mark.parametrize(
    ("count", "words"),
    [
        (4_228_989, "4.2 million weights"),
        (12_650_365, "12.7 million weights"),
        (565_539, "0.57 million weights"),  # below a million, two decimal places
    ],
)
def test_weights_are_written_in_millions(script: ModuleType, count: int, words: str) -> None:
    """A count of weights is written in millions, as the README writes it."""
    assert script.weights_text(count) == words


def test_only_a_scored_distribution_run_is_run_on_a_test_day(
    script: ModuleType, tmp_path: Path
) -> None:
    """A network is run on a day of the test years only if it was scored on them."""
    # A run of the right kind that was scored on the test years passes.
    (tmp_path / "a").mkdir()
    script.check_run(made_up_run(tmp_path / "a", "bg", ["val", "test_hist"]))

    # A network that gives one value per cell has no distribution to draw.
    (tmp_path / "b").mkdir()
    with pytest.raises(SystemExit) as stopped:
        script.check_run(made_up_run(tmp_path / "b", "mse", ["val", "test_hist"]))
    assert "does not predict a distribution" in str(stopped.value.code)

    # A run scored on the early-stopping years only is not a final model.
    (tmp_path / "c").mkdir()
    with pytest.raises(SystemExit) as stopped:
        script.check_run(made_up_run(tmp_path / "c", "bg", ["val"]))
    assert "has not been scored on the test years" in str(stopped.value.code)


def test_the_colours_are_those_of_the_other_figures(script: ModuleType) -> None:
    """The inks, the rain classes and the classes of chance are the ones ``figures.py`` uses."""
    figures = load_script("figures")
    for name in ("INK", "INK_2", "RAIN_BOUNDS", "RAIN_COLOURS", "PROBABILITY_BOUNDS"):
        assert getattr(script, name) == getattr(figures, name)
    assert np.allclose(script.PROBABILITY_COLOURS, figures.PROBABILITY_COLOURS)


def drawn_width(path: Path) -> int:
    """Give the width in pixels of a picture that was written.

    Parameters
    ----------
    path : pathlib.Path
        The PNG file.

    Returns
    -------
    int
        Its width. A figure 11 inches wide at 160 dots per inch has 1760.
    """
    return matplotlib.image.imread(path).shape[1]


def test_the_baseline_figure_is_drawn_from_a_made_up_month(
    script: ModuleType, tmp_path: Path
) -> None:
    """Three days and climatology's map are drawn to a file 11 inches wide."""
    rng = np.random.default_rng(0)
    lat, lon, land = made_up_grid()
    days: Any = [
        (day, words, rng.gamma(0.5, 8.0, size=land.shape))
        for day, words in [(2, "the driest day"), (9, "the median day"), (23, "the wettest day")]
    ]
    month = script.Month(
        "January", 1983, days, rng.gamma(2.0, 2.0, size=land.shape), lat, lon, land
    )

    out = tmp_path / "baseline.png"
    script.draw_baseline(out, month)
    assert drawn_width(out) == 1760


def test_the_diagram_of_the_networks_is_drawn(script: ModuleType, tmp_path: Path) -> None:
    """The two-by-two diagram is drawn to a file 11 inches wide from four counts of weights."""
    counts = {("deepesd", "mse"): 4_000_000, ("deepesd", "bg"): 12_000_000}
    counts |= {("unet", "mse"): 500_000, ("unet", "bg"): 500_034}

    out = tmp_path / "networks.png"
    script.draw_networks(out, counts)
    assert drawn_width(out) == 1760


def test_the_distribution_figure_is_drawn_from_a_made_up_day(
    script: ModuleType, tmp_path: Path
) -> None:
    """The map of the chance of rain and the range along a line are drawn to a file."""
    rng = np.random.default_rng(0)
    lat, lon, land = made_up_grid()

    # A range that is in order at every cell: low, then the middle, then high.
    low = rng.gamma(0.5, 2.0, size=land.shape)
    middle = low + rng.gamma(1.0, 4.0, size=land.shape)
    high = middle + rng.gamma(1.0, 8.0, size=land.shape)
    day = script.DistributionDay(
        date_text="9 January 1983",
        chance=rng.uniform(size=land.shape),
        low=low,
        middle=middle,
        high=high,
        truth=rng.gamma(0.5, 8.0, size=land.shape),
        lat=lat,
        lon=lon,
        land=land,
    )

    out = tmp_path / "distribution.png"
    script.draw_distribution(out, day, line_lat=-43.5)
    assert drawn_width(out) == 1760


def test_the_chart_is_drawn_from_a_made_up_summary(script: ModuleType, tmp_path: Path) -> None:
    """The chart of CRPS is drawn to a file 11 inches wide."""
    out = tmp_path / "crps.png"
    script.draw_crps(out, made_up_summary())
    assert drawn_width(out) == 1760


def test_the_skill_chart_is_drawn_from_a_made_up_summary(
    script: ModuleType, tmp_path: Path
) -> None:
    """The chart of the CRPS skill is drawn to a file 11 inches wide."""
    out = tmp_path / "skill.png"
    script.draw_skill(out, made_up_summary())
    assert drawn_width(out) == 1760


def test_the_figure_of_the_shortfall_is_drawn_from_a_made_up_day(
    script: ModuleType, tmp_path: Path
) -> None:
    """The two close-up maps and the bars are drawn to a file 11 inches wide."""
    rng = np.random.default_rng(0)
    lat, lon, land = made_up_grid()
    day = script.CloseUp(
        date_text="23 January 1983",
        truth=rng.gamma(0.5, 8.0, size=land.shape),
        prediction=rng.gamma(2.0, 2.0, size=land.shape),
        lat=lat,
        lon=lon,
        land=land,
    )

    out = tmp_path / "shortfall.png"
    script.draw_shortfall(out, day, made_up_summary())
    assert drawn_width(out) == 1760
