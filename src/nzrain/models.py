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
from torch import nn

from nzrain.losses import bg_mean

# The DeepESD network below has the same layers as the reference model in the
# CORDEX-ML-Bench training script:
#     https://github.com/WCRP-CORDEX/ml-benchmark, file training/training.py,
#     commit 950e74927ca8af2898458e0e5dea4d2bf78e60f0.
# That code is under the MIT License, Copyright (c) 2026 CORDEX. The full licence
# text is in LICENSES/ml-benchmark-MIT.txt in this repository.


class DeepESD(nn.Module):
    """The benchmark's reference network: three convolutions, then a dense layer.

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

    Parameters
    ----------
    n_in : int, default 15
        Number of input variables (channels).
    in_hw : tuple of int, default (16, 16)
        Rows and columns of the coarse input grid.
    out_hw : tuple of int, default (128, 128)
        Rows and columns of the fine output grid.

    Notes
    -----
    With the default sizes the network has 4,228,989 weights. The three
    convolutions hold 18,301 of them. The dense layer holds the rest:
    256 x 16,384 weights plus 16,384 offsets.

    Because the dense layer connects every coarse point to every fine cell, the
    network does not need the two grids to cover the same area (they do not: see
    ``docs/design.md``).
    """

    def __init__(
        self,
        n_in: int = 15,
        in_hw: tuple[int, int] = (16, 16),
        out_hw: tuple[int, int] = (128, 128),
    ):
        # Let PyTorch's `nn.Module` set itself up first. It is what keeps track of
        # the layers defined below and of their weights.
        super().__init__()

        # Remember the output grid, to give the output its map shape in `forward`.
        self.out_hw = out_hw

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
        self.out = nn.Linear(in_hw[0] * in_hw[1], out_hw[0] * out_hw[1])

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
            Ignored. Present so that every network is called the same way; the
            U-Net uses it.
        terrain64 : torch.Tensor or None
            Ignored, likewise.

        Returns
        -------
        torch.Tensor, shape (B, 1, 128, 128)
            One map per day, with a channel axis of length 1. The values are
            unbounded and can be negative: use `predict_rain` to get rainfall.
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

        # The dense layer: (B, 256) to (B, 16384).
        x = self.out(x)

        # Fold each day's row of 16,384 numbers back into a map with a channel
        # axis: (B, 1, 128, 128).
        return x.view(x.shape[0], 1, *self.out_hw)


def build_model(name: str) -> nn.Module:
    """Make a new, untrained network from its name.

    Parameters
    ----------
    name : str
        The network's name as used on the command line and in saved runs.
        Currently only ``"deepesd"``.

    Returns
    -------
    torch.nn.Module
        The network, with random starting weights.

    Raises
    ------
    ValueError
        If the name is not a known network.
    """
    if name == "deepesd":
        return DeepESD()

    raise ValueError(f"Unknown model name: {name!r}")


def predict_rain(
    model: nn.Module,
    kind: Literal["mse", "bg"],
    x: torch.Tensor,
    terrain: torch.Tensor | None,
    terrain64: torch.Tensor | None,
) -> torch.Tensor:
    """Turn a network's output into one rainfall map per day, in mm/day.

    Parameters
    ----------
    model : torch.nn.Module
        A trained network.
    kind : {"mse", "bg"}
        What the network's output means. ``"mse"``: one channel, the rainfall
        itself (a network trained with mean squared error). ``"bg"``: three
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
        predicted distribution.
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
        # Run the network: (B, 1, H, W) for "mse" or (B, 3, H, W) for "bg".
        out = model(x, terrain, terrain64)

        if kind == "mse":
            # Drop the channel axis with `[:, 0]`, and replace negative values by
            # 0, because rain cannot be negative.
            rain = out[:, 0].clamp(min=0)
        else:
            # The mean of the predicted distribution: P(wet) x (1 mm + alpha x beta).
            rain = bg_mean(out)

    # Put the network back in the mode it was in.
    model.train(was_training)

    return rain
