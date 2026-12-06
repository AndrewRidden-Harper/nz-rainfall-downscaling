"""Tests of ``scripts/task_figure.py``: the geometry and the choices behind the opening figure.

The figure itself is a picture and is looked at, not tested. What is tested is
what the picture rests on: where the tilt puts a point, which fine cells lie in
one cell of the input, which day is drawn, that the pile of sheets stands for
all fifteen inputs, and that the script draws a file from a made-up day.
"""

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import matplotlib.image
import numpy as np
import pytest

from nzrain.data import VARIABLES

SCRIPTS = Path(__file__).parents[1] / "scripts"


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
    """Give ``scripts/task_figure.py`` as a module."""
    return load_script("task_figure")


def made_up_day(script: ModuleType) -> Any:
    """Build a day with the layout of a real one and random fields.

    The input grid has 16 x 16 cells of 2 degrees. The fine grid has 60 x 60
    cells of 0.2 degrees and covers the six middle cells of the input each way,
    so one input cell holds 10 x 10 fine cells.

    Parameters
    ----------
    script : types.ModuleType
        The script, for its ``Day`` class.

    Returns
    -------
    Day
        The made-up day.
    """
    rng = np.random.default_rng(0)

    # Centres of the input cells: 1, 3, ..., 31 degrees each way.
    coarse = np.arange(16) * 2.0 + 1.0

    # Centres of the fine cells: 10.1, 10.3, ..., 21.9 degrees each way, so the
    # fine grid's outer edges are at 10 and 22, on edges of input cells.
    fine = 10.1 + np.arange(60) * 0.2

    # Land: a square in the middle of the fine grid.
    land = np.zeros((60, 60), dtype=bool)
    land[20:40, 25:45] = True

    return script.Day(
        date_text="1 July 1990",
        scaled=rng.normal(size=(15, 16, 16)),
        u=rng.normal(scale=10, size=(3, 16, 16)),
        v=rng.normal(scale=10, size=(3, 16, 16)),
        coarse_lat=coarse,
        coarse_lon=coarse,
        rain=rng.gamma(0.5, 8.0, size=(60, 60)),
        lat=fine,
        lon=fine,
        land=land,
    )


def test_tilt_places_the_corners_of_a_sheet(script: ModuleType) -> None:
    """The front edge of a sheet is level, and its back edge is shifted right and up."""
    corner = (2.0, 3.0)

    # The front left corner is the sheet's own corner; east runs along x.
    assert script.tilt(0, 0, corner) == pytest.approx((2.0, 3.0))
    assert script.tilt(1, 0, corner) == pytest.approx((3.0, 3.0))

    # North leans to the right by SHEAR and is squashed to SQUASH.
    assert script.tilt(0, 1, corner) == pytest.approx((2.0 + script.SHEAR, 3.0 + script.SQUASH))

    # A sheet of half the size has every offset halved.
    assert script.tilt(1, 1, corner, size=0.5) == pytest.approx(
        (2.0 + 0.5 * (1 + script.SHEAR), 3.0 + 0.5 * script.SQUASH)
    )


def test_the_pile_stands_for_all_fifteen_inputs(script: ModuleType) -> None:
    """Every input variable is on exactly one sheet of the pile."""
    shown = []
    for _, _, sheets in script.PILE:
        for sheet in sheets:
            shown.extend(sheet)

    # Twelve sheets: nine of one variable, three of the two wind components.
    assert sum(len(sheets) for _, _, sheets in script.PILE) == 12
    assert sorted(shown) == sorted(VARIABLES)


def test_fine_cells_inside_an_input_cell(script: ModuleType) -> None:
    """The fine cells of an input cell are those whose centres lie inside it."""
    day = made_up_day(script)

    # The input cell centred on (15, 13) spans 14 to 16 north and 12 to 14 east.
    rows, cols = script.fine_cells_inside(day, (15.0, 13.0))
    assert rows.sum() == 10 and cols.sum() == 10
    assert day.lat[rows].min() == pytest.approx(14.1) and day.lat[rows].max() == pytest.approx(15.9)
    assert day.lon[cols].min() == pytest.approx(12.1) and day.lon[cols].max() == pytest.approx(13.9)


@pytest.mark.parametrize(
    ("cell", "words"),
    [
        ((15.5, 13.0), "not the centre of a cell of the input"),  # between two input cells
        ((9.0, 13.0), "not wholly inside"),  # an input cell south of the fine grid
        ((23.0, 13.0), "not wholly inside"),  # one north of it
    ],
)
def test_a_cell_that_cannot_be_enlarged_is_refused(script: ModuleType, cell, words) -> None:
    """Only a cell of the input that lies wholly inside the predicted area can be enlarged."""
    with pytest.raises(SystemExit) as stopped:
        script.fine_cells_inside(made_up_day(script), cell)
    assert words in str(stopped.value.code)


def test_the_coast_runs_between_land_and_sea_cells(script: ModuleType) -> None:
    """A single land cell has a coast of four segments, along its four edges."""
    lat = np.array([0.5, 1.5, 2.5])
    lon = np.array([10.5, 11.5, 12.5])
    land = np.zeros((3, 3), dtype=bool)
    land[1, 1] = True

    # Each segment is ((lon, lat), (lon, lat)); the cell spans 11 to 12 east and 1 to 2 north.
    segments = {tuple(map(tuple, np.round(s, 6))) for s in script.coast_segments(lat, lon, land)}
    assert segments == {
        ((11.0, 1.0), (11.0, 2.0)),  # its west edge
        ((12.0, 1.0), (12.0, 2.0)),  # its east edge
        ((11.0, 1.0), (12.0, 1.0)),  # its south edge
        ((11.0, 2.0), (12.0, 2.0)),  # its north edge
    }


def test_the_day_drawn_is_the_wettest_over_land_unless_one_is_named(script: ModuleType) -> None:
    """Without a date the wettest day over land is taken; a date picks that day."""
    dates = [(1990, 6, 29), (1990, 6, 30), (1990, 7, 1)]
    land = np.array([[True, False]])

    # Three days of one land cell and one sea cell. The sea is wettest on the
    # first day and the land on the second.
    rain = np.array([[[1.0, 90.0]], [[7.0, 0.0]], [[3.0, 5.0]]])

    assert script.find_day(dates, rain, land, None) == 1
    assert script.find_day(dates, rain, land, "1990-07-01") == 2
    with pytest.raises(SystemExit) as stopped:
        script.find_day(dates, rain, land, "1991-01-01")
    assert "not a day of the period" in str(stopped.value.code)


def test_the_colours_are_those_of_the_other_figures(script: ModuleType) -> None:
    """The rain classes, their colours and the inks are the ones ``figures.py`` uses."""
    figures = load_script("figures")
    for name in ("INK", "INK_2", "RAIN_BOUNDS", "RAIN_COLOURS"):
        assert getattr(script, name) == getattr(figures, name)


def test_the_figure_is_drawn_from_a_made_up_day(script: ModuleType, tmp_path: Path) -> None:
    """The script writes a picture 11 inches wide at 160 dots per inch, and counts the cells."""
    out = tmp_path / "task.png"
    cells = script.draw_figure(out, made_up_day(script), (15.0, 13.0))

    # The number of fine cells in the enlarged input cell, as written in the figure.
    assert cells == (10, 10)
    assert matplotlib.image.imread(out).shape[1] == 1760
