"""Tests of the networks and of turning their output into rainfall.

They run on random numbers, without any data files: the questions here are
about shapes, the number of weights, and rainfall never being negative.
"""

import pytest
import torch
from torch import nn

from nzrain.losses import bg_mean
from nzrain.models import DeepESD, build_model, predict_rain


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

    The count shows that this is the benchmark's reference network and not a
    larger or smaller one by mistake. Almost all of the weights are in the dense
    layer: 256 inputs x 16,384 outputs.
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


def test_build_model_by_name():
    """Check that a network can be made from the name saved with a run.

    A saved run records its network as a name. Scoring the run later starts by
    rebuilding the same network from that name, so an unknown name must fail
    loudly and not give some default network.
    """
    # The known name gives the reference network.
    assert isinstance(build_model("deepesd"), DeepESD)

    # Any other name raises an error that says what went wrong.
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("no-such-model")
