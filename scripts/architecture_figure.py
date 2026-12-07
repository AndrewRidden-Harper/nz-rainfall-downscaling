"""Draw a diagram of each of the two architectures: DeepESD and the U-Net.

Two figures are written, as PNG files:

- ``deepesd.png``: the 15 input maps, the three convolutions on the coarse
  grid, and the dense layer that gives every cell of the fine grid a value of
  its own.
- ``unet.png``: the same inputs through the U-Net. The grid is halved twice
  and doubled twice with skip connections, read off on the target area, and
  doubled twice more, with the terrain joined on at the two finest grids. A
  small drawing to scale shows the grid of the inputs and, inside it, the
  area of the rainfall.

In both, a box stands for a set of maps: how many there are, and the rows and
columns of each. The numbers in the boxes are not typed in. Each network is
built as the package builds it and run once on a day of zeros, and the shape
of what leaves each layer is written down. The counts of weights are counted
from the same networks. A test checks that every layer of a network is in its
diagram.

Nothing is trained, and no data are read.

Usage:
    uv run python scripts/architecture_figure.py
"""

import argparse
from pathlib import Path

import matplotlib

# Draw straight to files, without opening a window. This must be set before
# `pyplot` is imported.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from nzrain.data import COARSE_LAT, COARSE_LON, FINE_LAT, FINE_LON
from nzrain.models import DeepESD, UNet, build_model

# The inks of the README's figures (`scripts/readme_figures.py`; a test checks
# that they agree): text and secondary text.
INK, INK_2 = "#191919", "#666666"

# The background of a region of the diagram, and the edge of a box of maps
# inside the network.
PANEL, EDGE = "#f3f4f7", "#b9bfc9"

# The figures are 11 inches wide and saved at 160 dots per inch, like the
# README's figures.
WIDTH, DPI = 11.0, 160

# Text sizes in points: the first line of a box, and everything else.
TEXT, SMALL = 11.5, 10.0

# The width and the height of a box, in inches, and the width of the box of
# the outputs, whose first line is longer.
BOX_W, BOX_H, OUTPUT_W = 1.1, 0.56, 1.3

# What goes into a network for one day, without the axis of the days: the 15
# input maps on the coarse grid, the terrain on the fine grid, and the terrain
# averaged to half as many rows and columns.
INPUT_SHAPE, TERRAIN_SHAPE, TERRAIN64_SHAPE = (15, 16, 16), (1, 128, 128), (1, 64, 64)

# The heights of the U-Net's six grids on its diagram, in inches from the foot
# of the figure: the finer the grid, the higher its boxes.
LEVELS = {4: 0.8, 8: 1.65, 16: 2.5, 32: 3.35, 64: 4.2, 128: 5.05}

# The boxes of each diagram that stand for the maps leaving a layer: the
# layer's name in the network, and the middle of its box in inches from the
# left and from the foot of the figure.
BOXES = {
    "deepesd": [
        ("conv_1", 2.6, 1.56),
        ("conv_2", 4.5, 1.56),
        ("conv_3", 6.4, 1.56),
    ],
    "unet": [
        ("enc_16", 2.15, LEVELS[16]),
        ("enc_8", 2.15, LEVELS[8]),
        ("enc_4", 3.3, LEVELS[4]),
        ("up_8", 4.45, LEVELS[8]),
        ("up_16", 4.45, LEVELS[16]),
        ("dec_32", 5.95, LEVELS[32]),
        ("dec_64", 7.25, LEVELS[64]),
        ("dec_128", 8.55, LEVELS[128]),
    ],
}

# The one layer of each network that is drawn as an arrow and not as a box:
# the last, which leads to the outputs.
LAST_LAYER = {"deepesd": "out", "unet": "head"}

# The middles of the boxes that stand for what goes in and what comes out.
ENDS = {
    "deepesd": {"input": (0.7, 1.56), "output": (10.2, 1.56)},
    "unet": {
        "input": (0.68, LEVELS[16]),
        "terrain": (9.75, LEVELS[32] + 0.15),
        "output": (10.2, LEVELS[128]),
    },
}


def traced_shapes(model: DeepESD | UNet) -> dict[str, tuple[int, ...]]:
    """Run a network once on a day of zeros and note the shape of what leaves each layer.

    Parameters
    ----------
    model : DeepESD or UNet
        The network, as `nzrain.models.build_model` makes it.

    Returns
    -------
    dict
        For each layer of the network that has weights, by its name in the
        network: the shape of its output without the axis of the days. For
        maps that is ``(maps, rows, columns)``. Under ``"output"``: the shape
        of what the whole network gives.
    """
    shapes: dict[str, tuple[int, ...]] = {}

    # A "hook" is a function that PyTorch calls each time a layer has run,
    # with the layer, what went in and what came out. This one writes down
    # the shape of what came out, without its first axis (the days).
    def note(name: str):
        def hook(_layer, _inputs, output: torch.Tensor) -> None:
            shapes[name] = tuple(output.shape[1:])

        return hook

    hooks = [
        layer.register_forward_hook(note(name))
        for name, layer in model.named_children()
        if list(layer.parameters())
    ]

    # One day of zeros. The values do not matter, only the shapes. No slopes
    # are needed, so they are not kept.
    with torch.no_grad():
        output = model(
            torch.zeros(1, *INPUT_SHAPE),
            torch.zeros(*TERRAIN_SHAPE),
            torch.zeros(*TERRAIN64_SHAPE),
        )

    # Take the hooks off again, so that the network is left as it was.
    for hook in hooks:
        hook.remove()
    shapes["output"] = tuple(output.shape[1:])
    return shapes


def count_weights(model: DeepESD | UNet, layers: list[str] | None = None) -> int:
    """Count the weights of a network, or of some of its layers.

    Parameters
    ----------
    model : DeepESD or UNet
        The network.
    layers : list of str or None, default None
        The names of the layers to count. ``None``: the whole network.

    Returns
    -------
    int
        The number of weights, offsets included.
    """
    if layers is None:
        return sum(p.numel() for p in model.parameters())
    named = dict(model.named_children())
    return sum(p.numel() for name in layers for p in named[name].parameters())


def box_words(shape: tuple[int, ...]) -> tuple[str, str]:
    """Give the two lines of a box: the number of maps, and the grid of each.

    Parameters
    ----------
    shape : tuple of int
        ``(maps, rows, columns)``.

    Returns
    -------
    tuple of str
        The number of maps, and the rows and columns with a multiplication
        sign between them.

    Examples
    --------
    >>> box_words((32, 16, 16))
    ('32 maps', '16 × 16')
    >>> box_words((1, 128, 128))
    ('1 map', '128 × 128')
    """
    maps, rows, columns = shape
    return f"{maps} map{'' if maps == 1 else 's'}", f"{rows} × {columns}"


def new_sheet(height: float):
    """Open a figure 11 inches wide whose one panel is measured in inches.

    Parameters
    ----------
    height : float
        The figure's height in inches.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        A panel over the whole figure, without frame or scales. A point
        ``(x, y)`` on it lies x inches from the left edge and y inches from
        the foot.
    """
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def draw_region(ax, x0: float, y0: float, x1: float, y1: float) -> None:
    """Draw the pale background of a part of the diagram.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The sheet, from `new_sheet`.
    x0, y0, x1, y1 : float
        The region's left, lower, right and upper edge, in inches.
    """
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=0,rounding_size=0.1",
            facecolor=PANEL,
            edgecolor="none",
            zorder=0,
        )
    )


def draw_box(
    ax,
    middle: tuple[float, float],
    words: tuple[str, str],
    end: str | None = None,
    width: float = BOX_W,
    below: bool = False,
) -> None:
    """Draw one box of maps, with its two lines of words.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The sheet.
    middle : tuple of float
        The middle of the box, in inches.
    words : tuple of str
        The two lines, from `box_words`.
    end : str or None, default None
        For a box that stands for what goes into the network or what comes
        out of it: a word to write beside it. Such a box has a dark edge and
        a heavier first line. ``None``: maps inside the network.
    width : float, default `BOX_W`
        The width of the box, in inches.
    below : bool, default False
        Write the word of `end` under the box and not over it.
    """
    x, y = middle
    ax.add_patch(
        FancyBboxPatch(
            (x - width / 2, y - BOX_H / 2),
            width,
            BOX_H,
            boxstyle="round,pad=0,rounding_size=0.07",
            facecolor="#ffffff",
            edgecolor=EDGE if end is None else INK,
            lw=1.0 if end is None else 1.3,
            zorder=2,
        )
    )
    weight = "normal" if end is None else "bold"
    ax.text(x, y + 0.1, words[0], ha="center", va="center", fontsize=TEXT, fontweight=weight)
    ax.text(x, y - 0.13, words[1], ha="center", va="center", fontsize=SMALL, color=INK_2)
    if end is None:
        return
    if below:
        ax.text(x, y - BOX_H / 2 - 0.07, end, ha="center", va="top", fontsize=SMALL)
    else:
        ax.text(x, y + BOX_H / 2 + 0.06, end, ha="center", va="bottom", fontsize=SMALL)


def draw_arrow(
    ax, start: tuple[float, float], stop: tuple[float, float], dashed: bool = False
) -> None:
    """Draw an arrow from one point to another.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The sheet.
    start, stop : tuple of float
        The two ends, in inches. The head is at `stop`.
    dashed : bool, default False
        Draw the arrow dashed and in the lighter ink. A dashed arrow stands
        for maps that are joined on as they are.
    """
    ax.add_patch(
        FancyArrowPatch(
            start,
            stop,
            arrowstyle="-|>",
            mutation_scale=11,
            lw=1.2,
            color=INK_2 if dashed else INK,
            linestyle=(0, (4, 3)) if dashed else "solid",
            shrinkA=0,
            shrinkB=0,
            zorder=3,
        )
    )


def note(ax, x: float, y: float, words: str, ha: str = "left", va: str = "center") -> None:
    """Write a small note in the lighter ink.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The sheet.
    x, y : float
        Where the note is anchored, in inches.
    words : str
        The note. A line break starts a new line.
    ha : {"left", "center", "right"}, default "left"
        Which side of the note lies at `x`.
    va : {"center", "top", "bottom"}, default "center"
        Which part of the note lies at `y`.
    """
    ax.text(x, y, words, ha=ha, va=va, fontsize=SMALL, color=INK_2, linespacing=1.3)


def draw_areas(ax, x0: float, y0: float, size: float) -> None:
    """Draw the grid of the inputs and the area of the rainfall inside it, to scale.

    Each of the 16 x 16 points of the inputs' grid is a dot, and the area that
    the rainfall grid covers is a square among them. Both are placed by their
    latitudes and longitudes (`nzrain.data`), one degree as long as another:
    the drawing shows how much wider the inputs reach, and is not a map.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The sheet.
    x0, y0 : float
        The left and the lower edge of the drawing, in inches: the place of
        the inputs' most south-westerly point.
    size : float
        The distance between the inputs' first and last point, in inches.
    """
    # Inches for each degree. The inputs span as many degrees of latitude as
    # of longitude.
    per_degree = size / (COARSE_LON[1] - COARSE_LON[0])

    def place(lon: float, lat: float) -> tuple[float, float]:
        """Give the place of a longitude and latitude on the sheet, in inches."""
        return x0 + (lon - COARSE_LON[0]) * per_degree, y0 + (lat - COARSE_LAT[0]) * per_degree

    # The points of the inputs' grid: as many in a row as the inputs have columns.
    n = INPUT_SHAPE[1]
    step = (COARSE_LON[1] - COARSE_LON[0]) / (n - 1)
    dots = [
        place(COARSE_LON[0] + i * step, COARSE_LAT[0] + j * step)
        for i in range(n)
        for j in range(n)
    ]
    ax.scatter(*zip(*dots, strict=True), s=5, color=EDGE, lw=0, zorder=1)

    # The area of the rainfall: from its first cell to its last, each way.
    left, bottom = place(FINE_LON[0], FINE_LAT[0])
    right, top = place(FINE_LON[1], FINE_LAT[1])
    ax.add_patch(
        FancyBboxPatch(
            (left, bottom),
            right - left,
            top - bottom,
            boxstyle="square,pad=0",
            facecolor="none",
            edgecolor=INK,
            lw=1.3,
            zorder=2,
        )
    )


def draw_deepesd(out_path: Path) -> None:
    """Draw the diagram of DeepESD.

    Parameters
    ----------
    out_path : pathlib.Path
        Where to write the PNG file.
    """
    # The network with one output and with three, and what leaves each layer.
    one, three = build_model("deepesd", "mse"), build_model("deepesd", "bg")
    shapes, shapes_three = traced_shapes(one), traced_shapes(three)
    middles = {layer: (x, y) for layer, x, y in BOXES["deepesd"]} | ENDS["deepesd"]
    half = BOX_W / 2
    row = middles["input"][1]

    # The figure's settings, put back as they were once it is drawn.
    with plt.rc_context():
        plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
        fig, ax = new_sheet(2.68)

        # The two regions: the coarse grid of the inputs, and the fine grid of
        # the rainfall.
        draw_region(ax, 0.08, 0.86, 7.1, 2.6)
        draw_region(ax, 9.4, 0.86, 10.92, 2.6)
        note(ax, 0.24, 2.4, "On the coarse grid of the inputs")
        note(ax, 9.55, 2.4, "On the fine grid")

        # What goes in, the maps after each of the three convolutions, and
        # what comes out: one map, or three for a distribution.
        draw_box(ax, middles["input"], box_words(INPUT_SHAPE), end="inputs")
        for layer, _, _ in BOXES["deepesd"]:
            draw_box(ax, middles[layer], box_words(shapes[layer]))
        maps = f"{shapes['output'][0]} or {shapes_three['output'][0]} maps"
        words = (maps, box_words(shapes["output"])[1])
        draw_box(ax, middles["output"], words, end="outputs", width=OUTPUT_W)

        # The three convolutions: an arrow into each box, with the step named
        # under it.
        chain = ["input"] + [layer for layer, _, _ in BOXES["deepesd"]]
        for before, after in zip(chain, chain[1:], strict=False):
            x0, x1 = middles[before][0] + half, middles[after][0] - half
            draw_arrow(ax, (x0, row), (x1, row))
            note(ax, (x0 + x1) / 2, row - BOX_H / 2 - 0.08, "3 × 3 convolution", "center", "top")

        # The dense layer: one long arrow from the last coarse map to the outputs.
        x0, x1 = middles["conv_3"][0] + half, middles["output"][0] - OUTPUT_W / 2
        draw_arrow(ax, (x0, row), (x1, row))
        ax.text((x0 + x1) / 2, row + 0.1, "dense layer", ha="center", va="bottom", fontsize=SMALL)
        cells = shapes["out"][0] // shapes["output"][0]
        values = shapes["conv_3"][1] * shapes["conv_3"][2]
        note(
            ax,
            (x0 + x1) / 2,
            row - 0.12,
            f"each of the {cells:,} cells is\nits own weighted sum\nof the {values} values",
            ha="center",
            va="top",
        )

        # The counts of weights, under the part of the network that holds them.
        convolutions = count_weights(one, [layer for layer, _, _ in BOXES["deepesd"]])
        dense, dense_three = count_weights(one, ["out"]), count_weights(three, ["out"])
        note(
            ax,
            0.24,
            0.42,
            f"Every convolution is followed by ReLU. The three hold {convolutions:,} weights.",
        )
        note(
            ax,
            10.9,
            0.42,
            f"The dense layer holds {dense:,} weights,\nor {dense_three:,} with three outputs.",
            ha="right",
        )

        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)


def draw_unet(out_path: Path) -> None:
    """Draw the diagram of the U-Net.

    Parameters
    ----------
    out_path : pathlib.Path
        Where to write the PNG file.
    """
    # The network with one output and with three, and what leaves each layer.
    one, three = build_model("unet", "mse"), build_model("unet", "bg")
    shapes, shapes_three = traced_shapes(one), traced_shapes(three)
    middles = {layer: (x, y) for layer, x, y in BOXES["unet"]} | ENDS["unet"]
    hh = BOX_H / 2

    def edge(name: str, side: str, shift: float = 0.0) -> tuple[float, float]:
        """Give a point on one side of a box, `shift` inches along it from the middle."""
        x, y = middles[name]
        hw = (OUTPUT_W if name == "output" else BOX_W) / 2
        if side == "left":
            return x - hw, y + shift
        if side == "right":
            return x + hw, y + shift
        if side == "top":
            return x + shift, y + hh
        return x + shift, y - hh

    # The figure's settings, put back as they were once it is drawn.
    with plt.rc_context():
        plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
        fig, ax = new_sheet(5.86)

        # The two regions: the coarse grid of the inputs, which covers a wider
        # area than the rainfall, and the grids that cover the target area only.
        draw_region(ax, 0.08, 0.36, 5.14, 3.22)
        draw_region(ax, 5.26, 2.92, 10.92, 5.78)
        note(ax, 0.24, 0.5, "On the grid of the inputs", va="bottom")
        note(ax, 5.42, 5.56, "On the area of the rainfall only")

        # The two areas to scale, in the free corner over the encoder.
        draw_areas(ax, 0.42, 3.62, 1.9)
        note(
            ax,
            2.6,
            5.0,
            "Dots: the 16 × 16 points\nof the inputs' grid",
        )
        note(
            ax,
            2.6,
            4.3,
            "Square: the area of the\nrainfall, which the last\nthree grids cover",
        )

        # What goes in, the maps after each block, and what comes out.
        draw_box(ax, middles["input"], box_words(INPUT_SHAPE), end="inputs")
        draw_box(ax, middles["terrain"], box_words(TERRAIN_SHAPE), end="terrain height", below=True)
        for layer, _, _ in BOXES["unet"]:
            draw_box(ax, middles[layer], box_words(shapes[layer]))
        maps = f"{shapes['output'][0]} or {shapes_three['output'][0]} maps"
        words = (maps, box_words(shapes["output"])[1])
        draw_box(ax, middles["output"], words, end="outputs", width=OUTPUT_W, below=True)

        # Stage 1, the encoder: down from 16 x 16 to 4 x 4.
        draw_arrow(ax, edge("input", "right"), edge("enc_16", "left"))
        draw_arrow(ax, edge("enc_16", "bottom"), edge("enc_8", "top"))
        note(ax, middles["enc_16"][0] - 0.1, (LEVELS[16] + LEVELS[8]) / 2, "halve", ha="right")
        draw_arrow(ax, edge("enc_8", "bottom"), edge("enc_4", "left", 0.08))
        note(ax, middles["enc_8"][0] + 0.1, LEVELS[4] + 0.34, "halve", ha="right")

        # Stage 2: back up to 16 x 16, with the encoder's maps joined on.
        draw_arrow(ax, edge("enc_4", "right", 0.08), edge("up_8", "bottom"))
        note(ax, middles["up_8"][0] - 0.1, LEVELS[4] + 0.34, "double")
        draw_arrow(ax, edge("up_8", "top"), edge("up_16", "bottom"))
        note(ax, middles["up_16"][0] + 0.1, (LEVELS[16] + LEVELS[8]) / 2, "double")
        for before, after in (("enc_8", "up_8"), ("enc_16", "up_16")):
            draw_arrow(ax, edge(before, "right"), edge(after, "left"), dashed=True)
            x = (middles[before][0] + middles[after][0]) / 2
            note(ax, x, middles[before][1] + 0.07, "skip connection", ha="center", va="bottom")

        # Stage 3, the decoder: onto the target area, then up to 128 x 128.
        draw_arrow(ax, edge("up_16", "right", 0.1), edge("dec_32", "bottom", -0.33))
        note(ax, 5.72, 2.74, "read off at 32 × 32 points\nover the area of the rainfall", va="top")
        draw_arrow(ax, edge("dec_32", "top", 0.3), edge("dec_64", "left", -0.08))
        note(ax, 6.36, 3.95, "double", ha="right")
        draw_arrow(ax, edge("dec_64", "top", 0.3), edge("dec_128", "left", -0.08))
        note(ax, 7.66, 4.8, "double", ha="right")

        # The terrain, joined on at the two finest grids.
        draw_arrow(ax, edge("terrain", "left", 0.1), edge("dec_64", "right", -0.1), dashed=True)
        note(ax, 8.45, 3.62, "averaged to 64 × 64", ha="right")
        draw_arrow(ax, edge("terrain", "top", -0.25), edge("dec_128", "bottom", 0.1), dashed=True)

        # The last layer, to the outputs.
        draw_arrow(ax, edge("dec_128", "right"), edge("output", "left"))
        note(ax, 9.25, LEVELS[128] + hh + 0.07, "1 × 1 convolution", ha="center", va="bottom")

        # The key, in the free corner under the decoder: a word in the dark
        # ink, and what it stands for in the lighter ink.
        total, total_three = count_weights(one), count_weights(three)
        entries = [
            ("box", "what leaves two 3 × 3 convolutions, each followed by ReLU"),
            ("halve", "the largest value of each 2 × 2 block is kept"),
            ("double", "twice the rows and columns, by blending neighbours"),
            ("dashed arrow", "maps copied across unchanged, and stacked with the maps"),
            ("", "that arrive by the solid arrow, as inputs to the convolutions"),
            ("skip connection", "a dashed arrow from the way down: it brings back the"),
            ("", "detail that halving lost"),
            ("weights", f"{total:,} in all, or {total_three:,} with three outputs"),
        ]

        # An entry's second line has no word of its own and sits closer under
        # its first line.
        y = 2.3
        for word, meaning in entries:
            y -= 0.27 if word else 0.18
            ax.text(5.45, y, word, va="center", fontsize=SMALL)
            note(ax, 6.72, y, meaning)

        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)


# The function that draws each diagram, by the network's name.
DRAW = {"deepesd": draw_deepesd, "unet": draw_unet}


def main() -> None:
    """Draw the two diagrams, as asked on the command line."""
    parser = argparse.ArgumentParser(description="Draw a diagram of each of the two architectures.")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, draw in DRAW.items():
        draw(args.out_dir / f"{name}.png")
        print(f"wrote {args.out_dir / f'{name}.png'}")


if __name__ == "__main__":
    main()
