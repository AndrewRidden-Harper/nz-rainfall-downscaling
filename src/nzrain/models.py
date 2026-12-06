"""Networks that turn a day's coarse weather into a rainfall map.

A network here is a function with adjustable numbers ("weights") inside it. It
takes a day's 15 coarse weather fields and gives back a rainfall map on the fine
grid. Training (``train.py``) adjusts the weights so that the maps come out
close to the rainfall the regional climate model produced.

This file holds the networks themselves, and one helper that turns any
network's output into rainfall in mm/day.
"""

from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from nzrain.data import COARSE_LAT, COARSE_LON, FINE_LAT, FINE_LON
from nzrain.losses import bg_mean, distribution_parameters

# The kinds of output a network can have, each trained with its own loss.
# - "mse": one map, the rainfall, trained with squared error.
# - "mae": one map, the rainfall, trained with absolute error.
# - "logmse": one map, log(1 + rainfall), trained with squared error on that scale.
# - "bg": three maps, the parameters of a Bernoulli-gamma distribution, trained
#   with its negative log-likelihood.
Kind = Literal["mse", "mae", "logmse", "bg"]
KINDS: tuple[Kind, ...] = ("mse", "mae", "logmse", "bg")

# The DeepESD network below has the same layers as the model in the training
# example of the CORDEX-ML-Bench code repository:
#     https://github.com/WCRP-CORDEX/ml-benchmark, file training/training.py,
#     commit 950e74927ca8af2898458e0e5dea4d2bf78e60f0.
# That code is under the MIT License, Copyright (c) 2026 CORDEX. The full licence
# text is in LICENSES/ml-benchmark-MIT.txt in this repository.


class DeepESD(nn.Module):
    """The benchmark repository's example network: three convolutions, then a dense layer.

    The network works in two stages:

    1. Three convolution layers read the 15 input fields on the coarse grid.
       A convolution slides a small 3 x 3 window over the grid and, at each
       position, computes weighted sums of the values under the window. It
       picks up local patterns such as a wind shift or a humidity gradient.
       The three layers squeeze the 15 fields down to a single field: one
       number per coarse grid point, 256 in all.
    2. One dense (fully connected) layer computes every fine-grid cell's
       rainfall as its own weighted sum of all 256 numbers. Nothing ties
       neighbouring cells together: each has its own 256 weights and one offset.

    With three outputs the dense layer gives three values per cell in place of
    one, and they become the parameters of a Bernoulli-gamma distribution. The
    benchmark paper's DeepESD-IDL is this network trained with that loss
    (Rampal et al. 2026, sect. 2.3.1).

    Parameters
    ----------
    n_in : int, default 15
        Number of input variables (channels).
    in_hw : tuple of int, default (16, 16)
        Rows and columns of the coarse input grid.
    out_hw : tuple of int, default (128, 128)
        Rows and columns of the fine output grid.
    n_out : {1, 3}, default 1
        Number of output maps. 1: the rainfall itself. 3: the three parameters
        of a Bernoulli-gamma distribution at every cell.

    Notes
    -----
    With the default sizes the network has 4,228,989 weights. The three
    convolutions hold 18,301 of them. The dense layer holds the rest:
    256 x 16,384 weights plus 16,384 offsets.

    With three outputs the dense layer is three times as large, 12,632,064
    weights, and the network has 12,650,365. Every cell gets its own 256
    weights and one offset for each of its three parameters.

    Because the dense layer connects every coarse point to every fine cell, the
    network does not need the two grids to cover the same area (they do not: see
    ``docs/design.md``).
    """

    def __init__(
        self,
        n_in: int = 15,
        in_hw: tuple[int, int] = (16, 16),
        out_hw: tuple[int, int] = (128, 128),
        n_out: Literal[1, 3] = 1,
    ):
        # Let PyTorch's `nn.Module` set itself up first. It is what keeps track of
        # the layers defined below and of their weights.
        super().__init__()

        # One output map for rainfall itself, or three for a distribution.
        if n_out not in (1, 3):
            raise ValueError(f"n_out must be 1 or 3, not {n_out!r}.")

        # Remember the output grid and the number of maps, to give the output
        # its shape in `forward`.
        self.out_hw = out_hw
        self.n_out = n_out

        # Convolution 1: from the 15 input fields to 50 feature maps. Each feature
        # map is a new field on the same grid, built from all 15 inputs.
        # `kernel_size=3` is the 3 x 3 window. `padding=1` adds a border of zeros
        # around the grid so that the output grid is the same size as the input.
        self.conv_1 = nn.Conv2d(n_in, 50, kernel_size=3, padding=1)

        # Convolution 2: from 50 feature maps to 25.
        self.conv_2 = nn.Conv2d(50, 25, kernel_size=3, padding=1)

        # Convolution 3: from 25 feature maps to a single one.
        self.conv_3 = nn.Conv2d(25, 1, kernel_size=3, padding=1)

        # The dense layer: from the single feature map, flattened to a list of
        # 16 x 16 = 256 numbers, to 128 x 128 = 16,384 outputs, one per fine cell.
        # With three outputs it gives 3 x 16,384 = 49,152 numbers: three per cell.
        self.out = nn.Linear(in_hw[0] * in_hw[1], n_out * out_hw[0] * out_hw[1])

    def raw_outputs(
        self,
        x: torch.Tensor,
        terrain: torch.Tensor | None = None,
        terrain64: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the network and give its maps as they leave the last layer.

        Parameters
        ----------
        x : torch.Tensor, shape (B, 15, 16, 16)
            Scaled inputs for B days.
        terrain : torch.Tensor or None
            Ignored. Present so that every network is called the same way; the
            U-Net uses it.
        terrain64 : torch.Tensor or None
            Ignored, likewise.

        Returns
        -------
        torch.Tensor, shape (B, n_out, 128, 128)
            Any real numbers, which can be negative. With one output this is
            what `forward` gives. With three outputs `forward` turns them into
            distribution parameters, and training computes its loss from them
            as they are (see `losses.bernoulli_gamma_loss`).
        """
        # Convolution, then ReLU. ReLU replaces every negative value by 0. Without
        # a non-linear step like this between the layers, the whole network could
        # only compute weighted sums of its inputs, however many layers it had.
        # Shape: (B, 50, 16, 16).
        x = torch.relu(self.conv_1(x))

        # Shape: (B, 25, 16, 16).
        x = torch.relu(self.conv_2(x))

        # Shape: (B, 1, 16, 16).
        x = torch.relu(self.conv_3(x))

        # Flatten each day's feature map into one row of numbers: (B, 256).
        # `start_dim=1` keeps axis 0, the days, as it is.
        x = torch.flatten(x, start_dim=1)

        # The dense layer: (B, 256) to (B, n_out x 16384).
        x = self.out(x)

        # Fold each day's row of numbers back into maps along a channel axis:
        # (B, n_out, 128, 128). With three outputs the first 16,384 numbers are
        # the first map, the next 16,384 the second, and the last the third.
        return x.view(x.shape[0], self.n_out, *self.out_hw)

    def forward(
        self,
        x: torch.Tensor,
        terrain: torch.Tensor | None = None,
        terrain64: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the network's output for a batch of days.

        Parameters
        ----------
        x : torch.Tensor, shape (B, 15, 16, 16)
            Scaled inputs for B days.
        terrain : torch.Tensor or None
            Ignored, as in `raw_outputs`.
        terrain64 : torch.Tensor or None
            Ignored, likewise.

        Returns
        -------
        torch.Tensor, shape (B, n_out, 128, 128)
            With one output: one map per day, with a channel axis of length 1.
            The values are unbounded and can be negative: use `predict_rain` to
            get rainfall. With three outputs: the probability of a wet day
            (0 to 1), the gamma shape (positive) and the gamma scale in mm
            (positive), as `distribution_parameters` gives them.
        """
        out = self.raw_outputs(x, terrain, terrain64)

        # One output: it is the rainfall, with no further step.
        if self.n_out == 1:
            return out

        # Three outputs: turn the three maps into valid distribution parameters.
        return distribution_parameters(out)


def target_sampling_grid(
    in_lat: tuple[float, float],
    in_lon: tuple[float, float],
    out_lat: tuple[float, float],
    out_lon: tuple[float, float],
    out_hw: tuple[int, int],
    block: int,
) -> torch.Tensor:
    """Work out where a coarser copy of the target grid lies on the input grid.

    The input grid covers a larger area than the target grid. To move features
    from one to the other, the U-Net needs to know, for each point of its
    32 x 32 working grid over the target area, where that point lies among the
    input cells. Each point stands for a block of ``block`` x ``block`` target
    cells and is placed at the block's centre.

    Parameters
    ----------
    in_lat : tuple of float
        Latitudes (degrees) of the centres of the input grid's first and last rows.
    in_lon : tuple of float
        Longitudes of the centres of the input grid's first and last columns.
    out_lat : tuple of float
        Latitudes of the centres of the target grid's first and last rows.
    out_lon : tuple of float
        Longitudes of the centres of the target grid's first and last columns.
    out_hw : tuple of int
        The target grid's number of rows and columns, (128, 128) for the benchmark.
    block : int
        How many target cells each point stands for along each axis. 4 gives a
        32 x 32 grid from a 128 x 128 target.

    Returns
    -------
    torch.Tensor, shape (H / block, W / block, 2)
        For every point, its position on the input grid in the form
        ``torch.nn.functional.grid_sample`` reads: the last axis holds
        (x, y), where x runs along the columns (longitude) and y along the rows
        (latitude). Each runs from -1, the centre of the input grid's first
        column or row, to +1, the centre of its last.

    Raises
    ------
    ValueError
        If any point falls outside the input grid.

    Notes
    -----
    Both grids must be evenly spaced, and both must have the same orientation:
    latitude rising with the row number and longitude with the column number.
    The benchmark's files are like that (see ``data.py``).

    Examples
    --------
    An input grid whose first and last cell centres are at 0 and 12, and a
    target of 4 x 4 cells centred at 1.5, 4.5, 7.5 and 10.5, taken in blocks of
    2. The two blocks' centres are at 3 and 9: a quarter and three quarters of
    the way from 0 to 12, which is -0.5 and +0.5 on the scale from -1 to +1.

    >>> grid = target_sampling_grid((0.0, 12.0), (0.0, 12.0), (1.5, 10.5), (1.5, 10.5), (4, 4), 2)
    >>> grid.shape
    torch.Size([2, 2, 2])
    >>> grid[0, 0].tolist(), grid[1, 1].tolist()
    ([-0.5, -0.5], [0.5, 0.5])
    """

    def positions(in_ends: tuple[float, float], out_ends: tuple[float, float], n: int):
        """Place the block centres along one axis, on the scale from -1 to +1."""
        # The centres of the target's n cells along this axis, evenly spaced.
        # 64-bit numbers keep the arithmetic exact enough; shape (n,).
        cells = torch.linspace(out_ends[0], out_ends[1], n, dtype=torch.float64)

        # Group the cells `block` at a time and average each group: the centre
        # of each block. (n,) becomes (n / block, block) and then (n / block,).
        centres = cells.view(-1, block).mean(dim=1)

        # How far each centre is along the input grid, as a fraction: 0 at the
        # centre of the first input cell and 1 at the centre of the last.
        fraction = (centres - in_ends[0]) / (in_ends[1] - in_ends[0])

        # `grid_sample` wants -1 to +1 in place of 0 to 1.
        return 2.0 * fraction - 1.0

    # The block centres' positions along the rows (latitude) and columns (longitude).
    y = positions(in_lat, out_lat, out_hw[0])  # (H / block,)
    x = positions(in_lon, out_lon, out_hw[1])  # (W / block,)

    # Every point must lie between the first and last input cell centres.
    # Outside them there is nothing to interpolate between.
    if min(y.min(), x.min()) < -1.0 or max(y.max(), x.max()) > 1.0:
        raise ValueError("The target area must lie inside the input grid.")

    # Pair every row position with every column position. `indexing="ij"` makes
    # the first axis follow the rows: both results have shape (H / block, W / block).
    yy, xx = torch.meshgrid(y, x, indexing="ij")

    # Stack into (x, y) pairs, the order `grid_sample` expects, as 32-bit
    # numbers like the rest of the network: (H / block, W / block, 2).
    return torch.stack([xx, yy], dim=-1).float()


def resample_to_target(features: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Read feature maps off the input grid at the points of a sampling grid.

    Parameters
    ----------
    features : torch.Tensor, shape (B, C, h, w)
        Feature maps on the input grid, for B days.
    grid : torch.Tensor, shape (H, W, 2)
        Where to read them, from `target_sampling_grid`.

    Returns
    -------
    torch.Tensor, shape (B, C, H, W)
        The feature maps at the grid's points. Each value is a blend of the four
        input cells whose centres surround the point, weighted by closeness
        (bilinear interpolation).
    """
    # The same points are used for every day: add a day axis in front and repeat
    # the grid along it without copying. (H, W, 2) becomes (B, H, W, 2).
    grid = grid[None].expand(features.shape[0], -1, -1, -1)

    # `align_corners=True` is what makes -1 and +1 mean the centres of the first
    # and last input cells, which is how `target_sampling_grid` computed them.
    return F.grid_sample(features, grid, mode="bilinear", align_corners=True)


def double_grid(x: torch.Tensor) -> torch.Tensor:
    """Enlarge feature maps to twice the height and width, by interpolation.

    Parameters
    ----------
    x : torch.Tensor, shape (B, C, H, W)
        Feature maps.

    Returns
    -------
    torch.Tensor, shape (B, C, 2H, 2W)
        The same maps on a grid twice as fine. Each new value is a blend of the
        nearest old values (bilinear interpolation).

    Notes
    -----
    ``align_corners=False`` treats every cell as a small square and splits each
    into four. The new points are then the centres of those quarters. So maps
    that sat at the centres of 4 x 4 blocks of rainfall cells sit, after one
    doubling, at the centres of the 2 x 2 blocks, where the averaged terrain
    is, and after two doublings on the rainfall cells themselves.

    Examples
    --------
    Two values, 0 and 4, become four. The inner two are blends; the outer two
    repeat the nearest value, because there is nothing beyond to blend with:

    >>> double_grid(torch.tensor([[[[0.0, 4.0]]]]))[0, 0, 0].tolist()
    [0.0, 1.0, 3.0, 4.0]
    """
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


class ConvBlock(nn.Module):
    """Two 3 x 3 convolutions, each followed by ReLU: the U-Net's building block.

    Every stage of the U-Net is one of these. The first convolution changes the
    number of feature maps from ``n_in`` to ``n_out``; the second keeps it. Two
    in a row let each output value depend on a 5 x 5 neighbourhood. The grid's
    size is unchanged.

    Parameters
    ----------
    n_in : int
        Number of feature maps coming in.
    n_out : int
        Number of feature maps going out.
    """

    def __init__(self, n_in: int, n_out: int):
        super().__init__()

        # `padding=1` adds a border of zeros so that the output has the same
        # height and width as the input.
        self.conv_1 = nn.Conv2d(n_in, n_out, kernel_size=3, padding=1)
        self.conv_2 = nn.Conv2d(n_out, n_out, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the two convolutions.

        Parameters
        ----------
        x : torch.Tensor, shape (B, n_in, H, W)
            Feature maps for B days.

        Returns
        -------
        torch.Tensor, shape (B, n_out, H, W)
            New feature maps on the same grid.
        """
        # Convolution, then ReLU (negative values become 0). (B, n_out, H, W).
        x = torch.relu(self.conv_1(x))

        # And again. Shape unchanged.
        return torch.relu(self.conv_2(x))


class UNet(nn.Module):
    """A small U-Net: convolutions all the way from the inputs to the rainfall map.

    Where DeepESD gives every rainfall cell its own weights, this network uses
    convolutions throughout, so the same weights are reused at every position
    and neighbouring cells are computed from overlapping neighbourhoods. It
    works in three stages:

    1. **Encoder, on the whole input grid.** Convolutions at 16 x 16, then at
       8 x 8, then at 4 x 4. Halving the grid lets the later convolutions see
       weather patterns hundreds of kilometres across, at the cost of knowing
       less precisely where they are.
    2. **Back up to 16 x 16, with skip connections.** The 4 x 4 maps are
       enlarged step by step, and at each step the encoder's maps of the same
       size are joined on (a "skip connection"). The result knows both the
       large pattern and where things are.
    3. **Decoder, on the target area.** The input grid covers a larger area
       than the rainfall grid. So the 16 x 16 maps are first read off at the
       points of a 32 x 32 grid that covers only the target area (see
       `target_sampling_grid`). That grid is then doubled twice, to 64 x 64 and
       128 x 128, with convolutions after each step. The terrain height joins
       as an extra map at 64 x 64 and at 128 x 128: it is the only input that
       has fine detail, and rain depends strongly on it.

    A last 1 x 1 convolution turns the final feature maps into the outputs.

    Parameters
    ----------
    n_in : int, default 15
        Number of input variables.
    n_out : {1, 3}, default 1
        Number of outputs per cell. 1: the rainfall itself, for training with
        mean squared error. 3: the three parameters of a Bernoulli-gamma
        distribution (see ``losses.py``).
    widths : tuple of int, default (32, 64, 128)
        Number of feature maps in the encoder at 16 x 16, 8 x 8 and 4 x 4.
    dec_widths : tuple of int, default (64, 32, 16)
        Number of feature maps in the decoder at 32 x 32, 64 x 64 and 128 x 128.

    Notes
    -----
    The network is built for the benchmark's two grids: 16 x 16 inputs, a
    128 x 128 target, and the coordinates in ``data.py``.

    With the default sizes the network has 565,505 weights (565,539 with three
    outputs), about an eighth of DeepESD's.

    At the edges of the target area the two doublings have nothing beyond the
    last point to blend with, so they repeat the edge value (see
    `double_grid`). The features under the outermost three rainfall cells on
    each side are therefore those of places slightly further in: by 1.5, 0.75
    and 0.25 of a cell, counting from the edge. Everywhere else they are in
    place.
    """

    # The sampling grid set up in `__init__`, declared here so that tools which
    # check types know it is a tensor.
    grid: torch.Tensor

    def __init__(
        self,
        n_in: int = 15,
        n_out: Literal[1, 3] = 1,
        widths: tuple[int, int, int] = (32, 64, 128),
        dec_widths: tuple[int, int, int] = (64, 32, 16),
    ):
        super().__init__()
        self.n_out = n_out

        # Names for the numbers of feature maps at each grid size.
        w16, w8, w4 = widths
        d32, d64, d128 = dec_widths

        # Stage 1, the encoder: one block per grid size.
        self.enc_16 = ConvBlock(n_in, w16)
        self.enc_8 = ConvBlock(w16, w8)
        self.enc_4 = ConvBlock(w8, w4)

        # Stage 2, back up to 16 x 16. Each block's input is the enlarged maps
        # from below joined with the encoder's maps of the same size, hence the sums.
        self.up_8 = ConvBlock(w4 + w8, w8)
        self.up_16 = ConvBlock(w8 + w16, w16)

        # Stage 3, the decoder on the target area. The "+ 1" is the terrain map
        # that joins at 64 x 64 and at 128 x 128.
        self.dec_32 = ConvBlock(w16, d32)
        self.dec_64 = ConvBlock(d32 + 1, d64)
        self.dec_128 = ConvBlock(d64 + 1, d128)

        # The output layer: a 1 x 1 convolution, which computes each output as a
        # weighted sum of the feature maps' values in that one cell.
        self.head = nn.Conv2d(d128, n_out, kernel_size=1)

        # Where the 32 x 32 grid's points lie on the input grid, (32, 32, 2).
        # A "buffer" is a tensor that belongs to the network without being a
        # weight: it moves to the graphics card with the network and is saved
        # with it, but training does not change it.
        self.register_buffer(
            "grid",
            target_sampling_grid(COARSE_LAT, COARSE_LON, FINE_LAT, FINE_LON, (128, 128), block=4),
        )

    def raw_outputs(
        self,
        x: torch.Tensor,
        terrain: torch.Tensor | None = None,
        terrain64: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the network and give its maps as they leave the last layer.

        Parameters
        ----------
        x : torch.Tensor, shape (B, 15, 16, 16)
            Scaled inputs for B days.
        terrain : torch.Tensor, shape (1, 128, 128)
            Standardised terrain height on the rainfall grid.
        terrain64 : torch.Tensor, shape (1, 64, 64)
            The same, averaged over 2 x 2 blocks of cells.

        Returns
        -------
        torch.Tensor, shape (B, n_out, 128, 128)
            Any real numbers, which can be negative. With one output this is
            what `forward` gives. With three outputs `forward` turns them into
            distribution parameters, and training computes its loss from them
            as they are (see `losses.bernoulli_gamma_loss`).

        Raises
        ------
        ValueError
            If the terrain is not given.
        """
        # Unlike DeepESD, this network cannot run without the terrain.
        if terrain is None or terrain64 is None:
            raise ValueError("The U-Net needs the terrain: pass terrain and terrain64.")

        # The number of days in the batch.
        n_days = x.shape[0]

        # ---------------------------------------------- stage 1: the encoder

        # Convolutions on the full input grid. Shape: (B, 32, 16, 16).
        e16 = self.enc_16(x)

        # Halve the grid by keeping the largest value of each 2 x 2 block, then
        # convolve. Shape: (B, 64, 8, 8).
        e8 = self.enc_8(F.max_pool2d(e16, kernel_size=2))

        # Halve and convolve again. Each of the 4 x 4 cells now stands for a
        # quarter of the input grid's width and height. Its value, though, can
        # depend on inputs from anywhere on the 16 x 16 grid: every convolution
        # and every halving widens the area that a value draws on, and by here
        # that area is wider than the grid. Shape: (B, 128, 4, 4).
        e4 = self.enc_4(F.max_pool2d(e8, kernel_size=2))

        # ------------------------------------- stage 2: back up to 16 x 16

        # Enlarge the 4 x 4 maps to 8 x 8 and join the encoder's 8 x 8 maps on
        # along the channel axis (the skip connection): 128 + 64 = 192 maps.
        # The block mixes them down to 64. Shape: (B, 64, 8, 8).
        u8 = self.up_8(torch.cat([double_grid(e4), e8], dim=1))

        # The same from 8 x 8 to 16 x 16: 64 + 32 = 96 maps in, 32 out.
        # Shape: (B, 32, 16, 16).
        u16 = self.up_16(torch.cat([double_grid(u8), e16], dim=1))

        # -------------------------------- stage 3: decode on the target area

        # Read the 16 x 16 maps off at the 32 x 32 points over the target area.
        # Only the part of the input grid under the target is used from here
        # on; the rest has already done its work in stages 1 and 2.
        # Shape: (B, 32, 32, 32).
        d32 = resample_to_target(u16, self.grid)

        # Convolve at 32 x 32. Shape: (B, 64, 32, 32).
        d32 = self.dec_32(d32)

        # Double to 64 x 64. Shape: (B, 64, 64, 64).
        d64 = double_grid(d32)

        # The averaged terrain, repeated for every day without copying:
        # (1, 64, 64) becomes (B, 1, 64, 64).
        t64 = terrain64.expand(n_days, -1, -1, -1)

        # Join the terrain on as a 65th map and convolve. Shape: (B, 32, 64, 64).
        d64 = self.dec_64(torch.cat([d64, t64], dim=1))

        # Double to 128 x 128. Shape: (B, 32, 128, 128).
        d128 = double_grid(d64)

        # The full terrain for every day: (1, 128, 128) becomes (B, 1, 128, 128).
        t128 = terrain.expand(n_days, -1, -1, -1)

        # Join the terrain on as a 33rd map and convolve. Shape: (B, 16, 128, 128).
        d128 = self.dec_128(torch.cat([d128, t128], dim=1))

        # --------------------------------------------------------- outputs

        # One weighted sum of the 16 maps per output. Shape: (B, n_out, 128, 128).
        return self.head(d128)

    def forward(
        self,
        x: torch.Tensor,
        terrain: torch.Tensor | None = None,
        terrain64: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the output maps for a batch of days.

        Parameters
        ----------
        x : torch.Tensor, shape (B, 15, 16, 16)
            Scaled inputs for B days.
        terrain : torch.Tensor, shape (1, 128, 128)
            Standardised terrain height on the rainfall grid.
        terrain64 : torch.Tensor, shape (1, 64, 64)
            The same, averaged over 2 x 2 blocks of cells.

        Returns
        -------
        torch.Tensor, shape (B, n_out, 128, 128)
            With one output: the predicted rainfall in mm/day, which can be
            negative (`predict_rain` clips it). With three: the wet-day
            probability (between 0 and 1), the gamma shape and the gamma scale
            (both above 0).

        Raises
        ------
        ValueError
            If the terrain is not given.
        """
        out = self.raw_outputs(x, terrain, terrain64)

        # One output: it is the rainfall, with no further step.
        if self.n_out == 1:
            return out

        # Three outputs: any real numbers so far. Turn them into valid
        # parameters of the Bernoulli-gamma distribution: a probability and two
        # positive numbers. Shape: (B, 3, 128, 128).
        return distribution_parameters(out)


def build_model(name: str, kind: Kind = "mse") -> DeepESD | UNet:
    """Make a new, untrained network from its name and its kind of output.

    Parameters
    ----------
    name : str
        The network's name as used on the command line and in saved runs:
        ``"deepesd"`` or ``"unet"``.
    kind : {"mse", "mae", "logmse", "bg"}, default "mse"
        What the network outputs. ``"mse"`` and ``"mae"``: one value per cell,
        the rainfall. ``"logmse"``: one value per cell, log(1 + rainfall).
        ``"bg"``: three values per cell, the parameters of a Bernoulli-gamma
        distribution. The first three build the same network; they differ in
        the loss that trains it.

    Returns
    -------
    DeepESD or UNet
        The network, with random starting weights.

    Raises
    ------
    ValueError
        If the name is not a known network or the kind is not a known kind of
        output.
    """
    # Three outputs for a distribution's parameters, one for every other kind.
    if kind not in KINDS:
        raise ValueError(f"Unknown kind of output: {kind!r}")
    n_out = 3 if kind == "bg" else 1

    if name == "deepesd":
        return DeepESD(n_out=n_out)

    if name == "unet":
        return UNet(n_out=n_out)

    raise ValueError(f"Unknown model name: {name!r}")


def predict_rain(
    model: nn.Module,
    kind: Kind,
    x: torch.Tensor,
    terrain: torch.Tensor | None,
    terrain64: torch.Tensor | None,
) -> torch.Tensor:
    """Turn a network's output into one rainfall map per day, in mm/day.

    Parameters
    ----------
    model : torch.nn.Module
        A trained network.
    kind : {"mse", "mae", "logmse", "bg"}
        What the network's output means. ``"mse"`` and ``"mae"``: one channel,
        the rainfall itself (a network trained with squared or with absolute
        error). ``"logmse"``: one channel, log(1 + rainfall). ``"bg"``: three
        channels, the parameters of a Bernoulli-gamma distribution.
    x : torch.Tensor, shape (B, 15, 16, 16)
        Scaled inputs for B days.
    terrain : torch.Tensor or None
        Terrain height on the fine grid, shape (1, 128, 128), for networks that
        use it.
    terrain64 : torch.Tensor or None
        Terrain height at half resolution, shape (1, 64, 64), likewise.

    Returns
    -------
    torch.Tensor, shape (B, 128, 128)
        Predicted rainfall, never negative. For ``"bg"`` it is the mean of the
        predicted distribution. For ``"logmse"`` it is exp(output) - 1, which
        undoes the logarithm; this is not the mean of the rain the network
        expects (the mean of logarithms, turned back, lies below the mean).
    """
    # Remember whether the network was in training mode, to put it back at the end.
    was_training = model.training

    # Switch to evaluation mode. Some kinds of layer behave differently while
    # training; DeepESD has none, but this keeps the function right for any network.
    model.eval()

    # `no_grad` tells PyTorch not to record the calculation for computing
    # gradients. Gradients are only needed to train; skipping them saves time
    # and memory.
    with torch.no_grad():
        # Run the network: (B, 3, H, W) for "bg", (B, 1, H, W) for the others.
        out = model(x, terrain, terrain64)

        if kind == "bg":
            # The mean of the predicted distribution: P(wet) x (1 mm + alpha x beta).
            rain = bg_mean(out)
        elif kind == "logmse":
            # The output is log(1 + rain). `expm1` computes exp(z) - 1, which
            # undoes it. An output below 0 would give negative rain: set it to 0.
            rain = torch.expm1(out[:, 0]).clamp(min=0)
        else:
            # Drop the channel axis with `[:, 0]`, and replace negative values by
            # 0, because rain cannot be negative.
            rain = out[:, 0].clamp(min=0)

    # Put the network back in the mode it was in.
    model.train(was_training)

    return rain
