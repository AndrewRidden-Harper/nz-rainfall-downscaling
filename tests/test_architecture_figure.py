"""Tests of ``scripts/architecture_figure.py``: what the two diagrams of the networks rest on.

The diagrams are pictures and are looked at, not tested. What is tested is
that their numbers come from the networks as the package builds them: the
number and the size of the maps after each layer, and the counts of weights.
A layer that is added to a network or taken out of it must be added to its
diagram or taken out of it.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import matplotlib.image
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
    """Give ``scripts/architecture_figure.py`` as a module."""
    return load_script("architecture_figure")


def test_deepesd_shapes_are_read_from_the_network(script: ModuleType) -> None:
    """The maps after each layer of DeepESD are found by running the network once.

    Three convolutions on the 16 x 16 grid give 50, 25 and 1 maps. The dense
    layer gives one number for every cell of the fine grid, and the network
    folds them into one map of 128 x 128.
    """
    assert script.traced_shapes(build_model("deepesd", "mse")) == {
        "conv_1": (50, 16, 16),
        "conv_2": (25, 16, 16),
        "conv_3": (1, 16, 16),
        "out": (16384,),
        "output": (1, 128, 128),
    }


def test_unet_shapes_are_read_from_the_network(script: ModuleType) -> None:
    """The maps after each block of the U-Net are found by running the network once.

    The grid is halved twice, doubled twice, read off on the target area at
    32 x 32 and doubled twice more.
    """
    assert script.traced_shapes(build_model("unet", "mse")) == {
        "enc_16": (32, 16, 16),
        "enc_8": (64, 8, 8),
        "enc_4": (128, 4, 4),
        "up_8": (64, 8, 8),
        "up_16": (32, 16, 16),
        "dec_32": (64, 32, 32),
        "dec_64": (32, 64, 64),
        "dec_128": (16, 128, 128),
        "head": (1, 128, 128),
        "output": (1, 128, 128),
    }


@pytest.mark.parametrize("name", ["deepesd", "unet"])
def test_a_distribution_network_gives_three_maps(script: ModuleType, name: str) -> None:
    """With a Bernoulli-gamma output either network ends in three maps of 128 x 128."""
    assert script.traced_shapes(build_model(name, "bg"))["output"] == (3, 128, 128)


@pytest.mark.parametrize("name", ["deepesd", "unet"])
def test_every_layer_of_a_network_is_in_its_diagram(script: ModuleType, name: str) -> None:
    """A diagram's boxes and its last arrow are the network's layers, and all of them.

    Each layer with weights is drawn either as a box, which holds the maps
    that leave it, or as the last arrow, which leads to the output.
    """
    model = build_model(name, "mse")
    layers = {layer for layer, module in model.named_children() if list(module.parameters())}
    drawn = {layer for layer, _, _ in script.BOXES[name]} | {script.LAST_LAYER[name]}
    assert drawn == layers


def test_a_box_names_the_number_of_maps_and_the_grid(script: ModuleType) -> None:
    """A box holds two lines: how many maps, and the rows and columns of each."""
    assert script.box_words((32, 16, 16)) == ("32 maps", "16 × 16")
    assert script.box_words((1, 128, 128)) == ("1 map", "128 × 128")


def test_weights_are_counted_from_the_networks(script: ModuleType) -> None:
    """The counts of weights written on the diagrams are those of the networks.

    They are the numbers that ``docs/design.md`` and the networks' own
    descriptions give.
    """
    deepesd = build_model("deepesd", "mse")
    assert script.count_weights(deepesd, ["conv_1", "conv_2", "conv_3"]) == 18_301
    assert script.count_weights(deepesd, ["out"]) == 4_210_688
    assert script.count_weights(deepesd) == 4_228_989
    assert script.count_weights(build_model("deepesd", "bg"), ["out"]) == 12_632_064
    assert script.count_weights(build_model("unet", "mse")) == 565_505
    assert script.count_weights(build_model("unet", "bg")) == 565_539


def test_the_colours_are_those_of_the_readme_charts(script: ModuleType) -> None:
    """The inks and the figure's width are the ones the README's figures use."""
    readme = load_script("readme_figures")
    for name in ("INK", "INK_2", "WIDTH", "DPI"):
        assert getattr(script, name) == getattr(readme, name)


@pytest.mark.parametrize("name", ["deepesd", "unet"])
def test_a_diagram_is_drawn(script: ModuleType, tmp_path: Path, name: str) -> None:
    """Each diagram is drawn to a file 11 inches wide at 160 dots per inch."""
    out = tmp_path / f"{name}.png"
    script.DRAW[name](out)
    assert matplotlib.image.imread(out).shape[1] == 1760


def test_the_readme_shows_both_diagrams() -> None:
    """The README shows the two diagrams, by their paths from the top of the repository."""
    page = (REPO / "README.md").read_text()
    for name in ("deepesd", "unet"):
        assert f"](docs/figures/{name}.png)" in page


def test_the_design_page_shows_both_diagrams() -> None:
    """The design page shows the two diagrams, and the pictures it names are in the repository."""
    page = (REPO / "docs" / "design.md").read_text()
    for name in ("deepesd", "unet"):
        assert f"](figures/{name}.png)" in page
        assert (REPO / "docs" / "figures" / f"{name}.png").exists()
