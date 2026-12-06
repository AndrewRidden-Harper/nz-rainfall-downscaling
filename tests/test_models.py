"""Tests of the networks and of turning their output into rainfall.

They run on random numbers, without any data files: the questions here are
about shapes, the number of weights, rainfall never being negative, and the
U-Net putting each input feature under the right part of the rainfall map.
"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.interpolate import RegularGridInterpolator
from torch import nn

from nzrain.data import COARSE_LAT, COARSE_LON, FINE_LAT, FINE_LON
from nzrain.losses import PARAM_FLOOR, bernoulli_gamma_nll, bg_mean, distribution_parameters
from nzrain.models import (
    DeepESD,
    UNet,
    build_model,
    double_grid,
    predict_rain,
    resample_to_target,
    target_sampling_grid,
)


class FixedParams(nn.Module):
    """Stand in for a distribution network: always output the same parameters.

    The Bernoulli-gamma network does not exist yet, so this stub lets the tests
    exercise the code that will handle its output.

    Parameters
    ----------
    params : torch.Tensor, shape (3, H, W)
        The wet-day probability, gamma shape and gamma scale for every cell.
    """

    def __init__(self, params: torch.Tensor):
        super().__init__()
        self.params = params

    def forward(self, x, terrain=None, terrain64=None):
        """Return the stored parameters once for each day in ``x``.

        Parameters
        ----------
        x : torch.Tensor, shape (B, ...)
            Inputs. Only the number of days, B, is used.
        terrain : None
            Ignored. Present because every network is called with it.
        terrain64 : None
            Ignored, likewise.

        Returns
        -------
        torch.Tensor, shape (B, 3, H, W)
            The same parameters for each of the B days.
        """
        # Add a day axis in front and repeat the parameters along it.
        return self.params[None].expand(x.shape[0], -1, -1, -1)


def test_deepesd_shapes_and_params():
    """Check DeepESD's output shape and that it has about 4.2 million weights.

    The count shows that this is the network of the benchmark repository's
    training example and not a larger or smaller one by mistake. Almost all of
    the weights are in the dense layer: 256 inputs x 16,384 outputs.
    """
    # The network at its default size: 15 input variables, 16 x 16 to 128 x 128.
    model = DeepESD()

    # A batch of 2 days of random inputs.
    x = torch.randn(2, 15, 16, 16)

    # One map per day, with a channel axis of length 1: (days, 1, rows, columns).
    assert model(x).shape == (2, 1, 128, 128)

    # Count the weights: add up the number of elements of every parameter tensor.
    n_params = sum(p.numel() for p in model.parameters())
    assert 4.0e6 < n_params < 4.5e6


def test_predict_rain_nonnegative():
    """Check that predicted rainfall is never negative, even from random weights.

    A network trained with mean squared error is free to output negative
    numbers. Rain cannot be negative, so predictions are clipped at 0.
    """
    # Fix the seed so that the test uses the same random weights on every run.
    torch.manual_seed(0)
    model = DeepESD()
    x = torch.randn(4, 15, 16, 16)

    # The untrained network's raw output does contain negative values, so the
    # check below is a real one.
    assert (model(x) < 0).any()

    # The prediction has no channel axis, (days, rows, columns), and no negatives.
    rain = predict_rain(model, "mse", x, None, None)
    assert rain.shape == (4, 128, 128)
    assert (rain >= 0).all()


def test_predict_rain_from_distribution_is_its_mean():
    """Check that a distribution network's single-value prediction is its mean.

    For the Bernoulli-gamma kind, the network outputs three parameters per cell,
    and the prediction is the mean of the distribution they describe.
    """
    # The same three parameters in every cell of a 2 x 2 grid: a 40% chance of a
    # wet day, gamma shape 0.7 and gamma scale 6 mm.
    params = torch.tensor([0.4, 0.7, 6.0]).view(3, 1, 1).expand(3, 2, 2)
    model = FixedParams(params)

    # Three days of inputs. Their values do not matter to the stub.
    x = torch.zeros(3, 15, 4, 4)
    rain = predict_rain(model, "bg", x, None, None)

    # One map per day, equal to the mean computed directly from the parameters.
    assert rain.shape == (3, 2, 2)
    assert torch.allclose(rain, bg_mean(model(x)))


def test_predict_rain_leaves_training_mode_unchanged():
    """Check that predicting does not switch a network out of training mode.

    Predicting happens in "evaluation mode", but the training loop that called
    it must find the network as it left it.
    """
    model = DeepESD(n_in=3, in_hw=(4, 4), out_hw=(8, 8))

    # A new network starts in training mode. It must still be in it afterwards.
    assert model.training
    predict_rain(model, "mse", torch.randn(2, 3, 4, 4), None, None)
    assert model.training


def test_deepesd_three_outputs_shape_and_params():
    """Check DeepESD with three outputs: its shape and its exact number of weights.

    Only the dense layer changes. It gives 3 x 16,384 values in place of
    16,384, so it holds 256 x 49,152 weights and 49,152 offsets: 12,632,064.
    With the convolutions' 18,301 the network has 12,650,365 weights, three
    times the dense layer of the one-output network. The U-Net needs 34 more
    weights for the same change, because its last layer is shared by all cells.
    """
    torch.manual_seed(0)
    model = DeepESD(n_out=3)
    x = torch.randn(2, 15, 16, 16)

    # Three maps per day on the 128 x 128 grid.
    assert model(x).shape == (2, 3, 128, 128)

    # The dense layer alone, then the whole network.
    assert sum(p.numel() for p in model.out.parameters()) == 12_632_064
    assert sum(p.numel() for p in model.parameters()) == 12_650_365

    # Any other number of outputs is refused.
    with pytest.raises(ValueError, match="n_out"):
        DeepESD(n_out=2)  # ty: ignore[invalid-argument-type]


def test_deepesd_distribution_outputs_are_valid_parameters():
    """Check the three-output DeepESD: a probability and two positive numbers.

    As for the U-Net, the Bernoulli-gamma loss takes logarithms of all three,
    so they must be valid whatever the weights are. The inputs are 5 times
    larger than real standardised inputs, to push the outputs around.
    """
    torch.manual_seed(0)
    model = DeepESD(n_out=3)
    out = model(5 * torch.randn(2, 15, 16, 16))
    p, alpha, beta = out[:, 0], out[:, 1], out[:, 2]

    assert ((p > 0) & (p < 1)).all()
    assert (alpha > 0).all()
    assert (beta > 0).all()

    # The loss of these outputs against some rainfall is an ordinary number.
    rain = torch.rand(2, 128, 128) * 10
    assert torch.isfinite(bernoulli_gamma_nll(out, rain))

    # `predict_rain` gives the mean of the distributions, never negative.
    rain_mean = predict_rain(model, "bg", torch.randn(2, 15, 16, 16), None, None)
    assert rain_mean.shape == (2, 128, 128)
    assert (rain_mean >= 0).all()


def test_deepesd_with_one_output_is_unchanged():
    """Check that the one-output DeepESD is the network it was before.

    The runs already trained and scored used the one-output network. Giving the
    class a choice of outputs must not change that network at all: for the same
    seed it must start from the same weights and compute the same numbers, to
    the bit. The test builds the original layers by hand, in the original
    order, from the same seed, and compares.
    """
    # The network as the class builds it, by default and when asked for one output.
    torch.manual_seed(0)
    by_default = DeepESD()
    torch.manual_seed(0)
    one_output = DeepESD(n_out=1)

    # The original four layers, made in the original order from the same seed.
    torch.manual_seed(0)
    conv_1 = nn.Conv2d(15, 50, kernel_size=3, padding=1)
    conv_2 = nn.Conv2d(50, 25, kernel_size=3, padding=1)
    conv_3 = nn.Conv2d(25, 1, kernel_size=3, padding=1)
    dense = nn.Linear(256, 16_384)

    # The original calculation on some inputs.
    x = torch.randn(3, 15, 16, 16)
    h = torch.relu(conv_3(torch.relu(conv_2(torch.relu(conv_1(x))))))
    expected = dense(torch.flatten(h, start_dim=1)).view(3, 1, 128, 128)

    # `torch.equal` is True only if every value is identical.
    assert torch.equal(by_default(x), expected)
    assert torch.equal(one_output(x), expected)


def test_distribution_parameters_are_valid_and_shared():
    """Check the step that turns three unbounded maps into distribution parameters.

    Both networks end with this step when they have three outputs: a sigmoid
    for the chance of a wet day, and a softplus plus a small floor for the
    gamma shape and scale. The test checks the formula on known numbers, and
    that very large and very small inputs still give valid parameters.
    """
    # Three channels of known values at one cell: 0, 0 and 0.
    out = distribution_parameters(torch.zeros(1, 3, 1, 1))

    # sigmoid(0) = 0.5, and softplus(0) = log(2), plus the floor.
    assert out[0, 0, 0, 0].item() == pytest.approx(0.5)
    assert out[0, 1, 0, 0].item() == pytest.approx(np.log(2) + PARAM_FLOOR)
    assert out[0, 2, 0, 0].item() == pytest.approx(np.log(2) + PARAM_FLOOR)

    # Extreme inputs: the probability stays within 0 to 1 and the other two
    # stay at or above the floor.
    extreme = distribution_parameters(torch.tensor([-50.0, 50.0]).repeat(3, 1).reshape(1, 3, 1, 2))
    assert ((extreme[:, 0] >= 0) & (extreme[:, 0] <= 1)).all()
    assert (extreme[:, 1:] >= PARAM_FLOOR).all()

    # The U-Net's three-channel output is this step applied to its last layer.
    torch.manual_seed(0)
    unet = UNet(n_out=3)
    x, terrain, terrain64 = random_inputs(1)
    seen = {}
    # A hook records what the last layer gives before the step is applied.
    handle = unet.head.register_forward_hook(lambda module, args, output: seen.update(raw=output))
    result = unet(x, terrain, terrain64)
    handle.remove()
    assert torch.equal(result, distribution_parameters(seen["raw"]))


def test_build_model_by_name():
    """Check that a network can be made from the name saved with a run.

    A saved run records its network as a name. Scoring the run later starts by
    rebuilding the same network from that name, so an unknown name must fail
    loudly and not give some default network.
    """
    # The known names give DeepESD and the U-Net.
    assert isinstance(build_model("deepesd"), DeepESD)
    assert isinstance(build_model("unet"), UNet)

    # Any other name raises an error that says what went wrong.
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("no-such-model")


def test_build_model_sets_the_outputs_from_the_kind():
    """Check that the kind of output chooses each network's number of outputs.

    A run saves its network's name and its kind. Together they must rebuild the
    same network: one output per cell for rainfall itself (``"mse"``), three for
    the parameters of a distribution (``"bg"``).
    """
    for kind, n_out in (("mse", 1), ("bg", 3)):
        # The U-Net's last layer has one channel per output.
        unet = build_model("unet", kind)
        assert isinstance(unet, UNet)
        assert unet.head.out_channels == n_out

        # DeepESD's dense layer has 16,384 values per output.
        deepesd = build_model("deepesd", kind)
        assert isinstance(deepesd, DeepESD)
        assert deepesd.out.out_features == n_out * 128 * 128

    # A kind that is not known is an error for either network.
    for name in ("deepesd", "unet"):
        with pytest.raises(ValueError, match="kind"):
            build_model(name, "no-such-kind")  # ty: ignore[invalid-argument-type]


# ----------------------------------------------------------------------------
# The U-Net's resampling step: from the input grid onto the target area.
# ----------------------------------------------------------------------------


def coarse_axes() -> tuple[np.ndarray, np.ndarray]:
    """Give the latitudes and longitudes of the 16 x 16 input grid's cell centres.

    Returns
    -------
    lat : numpy.ndarray, shape (16,)
        From -55.5 (south, row 0) to -25.5 (north, row 15), 2 degrees apart.
    lon : numpy.ndarray, shape (16,)
        From 157.5 (west, column 0) to 187.5 (east, column 15).
    """
    return np.linspace(*COARSE_LAT, 16), np.linspace(*COARSE_LON, 16)


def block_centres() -> tuple[np.ndarray, np.ndarray]:
    """Work out where the U-Net's 32 x 32 grid should sit, without using its code.

    The rainfall grid has 128 x 128 cells. Each point of the 32 x 32 grid stands
    for a block of 4 x 4 of them, and belongs at the block's centre: the mean of
    the block's four latitudes and of its four longitudes.

    Returns
    -------
    lat : numpy.ndarray, shape (32,)
        The block centres' latitudes, south to north.
    lon : numpy.ndarray, shape (32,)
        The block centres' longitudes, west to east.
    """
    # The 128 cell centres along each axis.
    lat_fine = np.linspace(*FINE_LAT, 128)
    lon_fine = np.linspace(*FINE_LON, 128)

    # Group them four at a time and average each group: (128,) becomes (32, 4)
    # and then (32,).
    return lat_fine.reshape(32, 4).mean(axis=1), lon_fine.reshape(32, 4).mean(axis=1)


def default_grid() -> torch.Tensor:
    """Make the sampling grid the U-Net uses, from the grids' coordinates.

    Returns
    -------
    torch.Tensor, shape (32, 32, 2)
        Where each point of the 32 x 32 grid lies on the input grid.
    """
    return target_sampling_grid(COARSE_LAT, COARSE_LON, FINE_LAT, FINE_LON, (128, 128), block=4)


def test_resampling_reproduces_a_field_that_is_linear_in_latitude_and_longitude():
    """Check the resampled values against a formula, at every point of the 32 x 32 grid.

    Bilinear interpolation gives exactly the right answer for a field that
    changes linearly with position. So a coarse field made from a formula in
    latitude and longitude must come out equal to the same formula at the block
    centres. A grid that was shifted, stretched, mirrored, or had latitude and
    longitude swapped would give different numbers.
    """
    lat_c, lon_c = coarse_axes()
    lat_b, lon_b = block_centres()

    def formula(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Give a made-up field that rises to the north and falls to the east."""
        # `lat[:, None]` is a column and `lon[None, :]` a row, so the sum is a
        # table with one row per latitude and one column per longitude.
        return 3.0 * lat[:, None] - 0.5 * lon[None, :] + 7.0

    # The field on the input grid, as a batch of 1 day with 1 channel: (1, 1, 16, 16).
    coarse = torch.from_numpy(formula(lat_c, lon_c)).float()[None, None]

    # Resample it onto the 32 x 32 grid over the target area: (1, 1, 32, 32).
    out = resample_to_target(coarse, default_grid())
    assert out.shape == (1, 1, 32, 32)

    # The formula at the block centres. The values are around -200, so a
    # tolerance of 0.001 is tight: a shift of one input cell would change them
    # by 6 (latitude) or 1 (longitude).
    expected = torch.from_numpy(formula(lat_b, lon_b)).float()
    assert torch.allclose(out[0, 0], expected, atol=1e-3)


def test_resampling_keeps_north_up_and_east_right():
    """Check the orientation: rows follow latitude, columns follow longitude.

    In the data files, row 0 is the southernmost row on both grids and column 0
    the westernmost. A field equal to the latitude must therefore come out
    increasing along the rows and constant along the columns, and a field equal
    to the longitude the other way round.
    """
    lat_c, lon_c = coarse_axes()
    grid = default_grid()

    # A field whose value is its latitude: every column holds the 16 latitudes.
    lat_field = torch.from_numpy(lat_c).float()[None, None, :, None].expand(1, 1, 16, 16)
    out = resample_to_target(lat_field, grid)[0, 0]

    # Row 0 is the southern edge of the target area (about -47.4), the last row
    # the northern edge (about -34.1), and values rise from each row to the next.
    assert out[0, 0].item() == pytest.approx(-47.40, abs=0.01)
    assert out[-1, 0].item() == pytest.approx(-34.09, abs=0.01)
    assert (out[1:] > out[:-1]).all()

    # Along a row nothing changes.
    assert torch.allclose(out, out[:, :1].expand(-1, 32), atol=1e-4)

    # A field whose value is its longitude: every row holds the 16 longitudes.
    lon_field = torch.from_numpy(lon_c).float()[None, None, None, :].expand(1, 1, 16, 16)
    out = resample_to_target(lon_field, grid)[0, 0]

    # Column 0 is the western edge (about 166.2), the last column the eastern
    # edge (about 179.5), values rise along a row and do not change down a column.
    assert out[0, 0].item() == pytest.approx(166.20, abs=0.01)
    assert out[0, -1].item() == pytest.approx(179.51, abs=0.01)
    assert (out[:, 1:] > out[:, :-1]).all()
    assert torch.allclose(out, out[:1].expand(32, -1), atol=1e-4)


def test_resampling_matches_an_independent_interpolation():
    """Check the resampling against SciPy's interpolation, on a random field.

    SciPy's routine is given latitudes and longitudes in degrees and knows
    nothing of PyTorch's coordinate conventions, so agreement here means the
    conversion to those conventions is right.
    """
    lat_c, lon_c = coarse_axes()
    lat_b, lon_b = block_centres()

    # A random field on the input grid.
    rng = np.random.default_rng(0)
    field = rng.normal(size=(16, 16))

    # SciPy: interpolate linearly at every (latitude, longitude) of the 32 x 32 grid.
    interpolate = RegularGridInterpolator((lat_c, lon_c), field, method="linear")
    lat_grid, lon_grid = np.meshgrid(lat_b, lon_b, indexing="ij")
    expected = interpolate(np.stack([lat_grid, lon_grid], axis=-1))

    # This project's resampling of the same field.
    out = resample_to_target(torch.from_numpy(field).float()[None, None], default_grid())

    assert np.allclose(out[0, 0].numpy(), expected, atol=1e-5)


def test_resampling_puts_one_input_cell_in_the_right_place():
    """Check where a single input cell ends up on the 32 x 32 grid.

    Only the input cell centred on 41.5 S, 173.5 E (near Cook Strait) is set to
    1. After resampling, the largest value must be at the point of the 32 x 32
    grid nearest to that place, and points more than one input cell (2 degrees)
    away must be 0.
    """
    lat_c, lon_c = coarse_axes()
    lat_b, lon_b = block_centres()

    # Row 7 is latitude -41.5 and column 8 is longitude 173.5.
    assert lat_c[7] == -41.5 and lon_c[8] == 173.5
    coarse = torch.zeros(1, 1, 16, 16)
    coarse[0, 0, 7, 8] = 1.0

    out = resample_to_target(coarse, default_grid())[0, 0]

    # The position of the largest value: `argmax` counts along the flattened
    # grid, so divide by the row length to get the row and column.
    peak = out.argmax().item()
    row, col = peak // 32, peak % 32

    # The nearest block centre to -41.5 and to 173.5, from the coordinates.
    assert row == np.abs(lat_b + 41.5).argmin()
    assert col == np.abs(lon_b - 173.5).argmin()

    # Further than 2 degrees away in latitude or in longitude, nothing arrives.
    far = (np.abs(lat_b + 41.5)[:, None] >= 2.0) | (np.abs(lon_b - 173.5)[None, :] >= 2.0)
    assert (out[torch.from_numpy(far)] == 0).all()


def test_sampling_grid_refuses_a_target_outside_the_input_grid():
    """Check that a target area reaching beyond the inputs is an error.

    Outside the input grid there is nothing to interpolate between, and PyTorch
    would quietly fill in zeros.
    """
    # A target whose northern edge (-20) is beyond the inputs' last row (-25.5).
    with pytest.raises(ValueError, match="inside the input grid"):
        target_sampling_grid(COARSE_LAT, COARSE_LON, (-47.5, -20.0), FINE_LON, (128, 128), block=4)


def test_doubling_the_grid_keeps_features_in_place():
    """Check that the decoder's x 2 enlargements do not shift the features.

    The 32 x 32 points sit at the centres of 4 x 4 blocks of rainfall cells.
    Doubling must give points at the centres of the 2 x 2 blocks, and doubling
    again at the cells themselves. A field that is linear in position shows it:
    after two doublings its values must equal the formula at the cell centres.
    The outermost three cells on each side are left out: beyond the last point
    there is nothing to interpolate towards, so the edge value is repeated, and
    the second doubling carries that into the next two cells.
    """
    lat_b, lon_b = block_centres()
    lat_fine = np.linspace(*FINE_LAT, 128)
    lon_fine = np.linspace(*FINE_LON, 128)

    # A linear field on the 32 x 32 grid: (1, 1, 32, 32).
    field = torch.from_numpy(2.0 * lat_b[:, None] + 1.0 * lon_b[None, :]).float()[None, None]

    # The two doublings exactly as the U-Net's decoder does them.
    out = double_grid(double_grid(field))
    assert out.shape == (1, 1, 128, 128)

    # The same formula at the 128 x 128 cell centres.
    expected = torch.from_numpy(2.0 * lat_fine[:, None] + 1.0 * lon_fine[None, :]).float()

    # Compare away from the edges (all but the outer 3 cells on each side).
    inner = slice(3, -3)
    assert torch.allclose(out[0, 0, inner, inner], expected[inner, inner], atol=1e-3)


# ----------------------------------------------------------------------------
# The U-Net as a whole.
# ----------------------------------------------------------------------------


def random_inputs(n_days: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Make random inputs and terrain of the real sizes.

    Parameters
    ----------
    n_days : int
        How many days of inputs to make.

    Returns
    -------
    x : torch.Tensor, shape (n_days, 15, 16, 16)
        Random stand-ins for the 15 coarse fields.
    terrain : torch.Tensor, shape (1, 128, 128)
        A random stand-in for the terrain height.
    terrain64 : torch.Tensor, shape (1, 64, 64)
        The same terrain averaged over 2 x 2 blocks, as `load_static` makes it.
    """
    x = torch.randn(n_days, 15, 16, 16)
    terrain = torch.randn(1, 128, 128)
    terrain64 = F.avg_pool2d(terrain[None], kernel_size=2)[0]
    return x, terrain, terrain64


def test_unet_shape_and_params():
    """Check the U-Net's output shape and its exact number of weights.

    The design asks for about 0.2 to 0.6 million weights: far fewer than
    DeepESD's 4.2 million, because a convolution reuses the same few weights at
    every position. The exact counts are the ones the documents quote, so a
    change to any layer's size shows up here.
    """
    torch.manual_seed(0)
    model = UNet()
    x, terrain, terrain64 = random_inputs(2)

    # One map per day with a channel axis of length 1, on the 128 x 128 grid.
    assert model(x, terrain, terrain64).shape == (2, 1, 128, 128)

    # Count the weights: 565,505 with one output, inside the design's range.
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 565_505
    assert 0.2e6 < n_params < 0.6e6

    # With three outputs only the last layer grows: 2 more outputs, each with
    # 16 weights and 1 offset, is 34 more.
    assert sum(p.numel() for p in UNet(n_out=3).parameters()) == 565_539


def test_unet_distribution_outputs_are_valid_parameters():
    """Check the three-channel U-Net's outputs: a probability and two positive numbers.

    The Bernoulli-gamma loss takes logarithms of all three, so the wet-day
    probability must be strictly between 0 and 1 and the gamma shape and scale
    strictly positive, whatever the weights are. The inputs here are 5 times
    larger than real standardised inputs, to push the outputs around.
    """
    torch.manual_seed(0)
    model = UNet(n_out=3)
    x, terrain, terrain64 = random_inputs(2)
    out = model(5 * x, terrain, terrain64)

    # Three maps per day: probability, shape, scale.
    assert out.shape == (2, 3, 128, 128)
    p, alpha, beta = out[:, 0], out[:, 1], out[:, 2]

    assert ((p > 0) & (p < 1)).all()
    assert (alpha > 0).all()
    assert (beta > 0).all()

    # The loss of these outputs against some rainfall is an ordinary number.
    rain = torch.rand(2, 128, 128) * 10
    assert torch.isfinite(bernoulli_gamma_nll(out, rain))


def test_unet_uses_the_terrain_at_both_levels():
    """Check that each terrain input changes the output.

    The terrain joins the network twice: the averaged copy at 64 x 64 and the
    full one at 128 x 128. If changing either left the output the same, that
    input would not be wired in.
    """
    torch.manual_seed(0)
    model = UNet()
    x, terrain, terrain64 = random_inputs(1)
    base = model(x, terrain, terrain64)

    # A different full-size terrain, the same averaged one.
    assert not torch.allclose(model(x, terrain + 1.0, terrain64), base)

    # A different averaged terrain, the same full-size one.
    assert not torch.allclose(model(x, terrain, terrain64 + 1.0), base)


def test_unet_needs_the_terrain():
    """Check that leaving out the terrain gives a clear error.

    Every network is called the same way, and DeepESD is called with no
    terrain. Calling the U-Net like that is a mistake that should say so.
    """
    model = UNet()
    with pytest.raises(ValueError, match="terrain"):
        model(torch.randn(1, 15, 16, 16), None, None)


def test_unet_treats_each_day_on_its_own():
    """Check that a day's output does not depend on the other days in the batch.

    Some layers (batch normalisation) mix information between the days of a
    batch. This network has none, so predicting a day alone or with others
    must give the same map.
    """
    torch.manual_seed(0)
    model = UNet()
    x, terrain, terrain64 = random_inputs(3)

    together = model(x, terrain, terrain64)
    alone = model(x[:1], terrain, terrain64)
    assert torch.allclose(together[:1], alone, atol=1e-5)


@pytest.mark.parametrize("name", ["deepesd", "unet"])
def test_raw_outputs_are_what_the_parameters_are_made_from(name):
    """Check that each network also gives its outputs before they become parameters.

    Training needs the raw numbers: the loss takes the logarithm of the chance
    of rain from the raw output, where it is exact. With three outputs the
    network's ordinary result is `distribution_parameters` of the raw outputs,
    and with one output the two are the same.
    """
    torch.manual_seed(0)
    x, terrain, terrain64 = random_inputs(2)

    distribution = build_model(name, "bg")
    raw = distribution.raw_outputs(x, terrain, terrain64)
    assert raw.shape == (2, 3, 128, 128)
    assert torch.equal(distribution(x, terrain, terrain64), distribution_parameters(raw))

    single = build_model(name, "mse")
    assert torch.equal(single(x, terrain, terrain64), single.raw_outputs(x, terrain, terrain64))
