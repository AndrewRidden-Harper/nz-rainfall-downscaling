"""Tests of the two extra losses for a single-value network.

A network with one output map can be trained with squared error (kind
``"mse"``), with absolute error (``"mae"``) or with squared error on
log(1 + rain) (``"logmse"``). These tests check each loss on numbers worked out
by hand, that predictions come back in mm/day whatever the loss was, and that
the squared-error path is what it was before the other two were added.
"""

import math

import pytest
import torch
import torch.nn.functional as F

from nzrain.models import DeepESD, UNet, build_model, predict_rain
from nzrain.train import TrainConfig, batch_loss, evaluate_loss, train, usual_settings
from tests.test_train import make_period


class FixedOutput(torch.nn.Module):
    """Stand in for a network: always give the same output map.

    Parameters
    ----------
    out : torch.Tensor, shape (1, 1, H, W)
        The map to give for every day.
    """

    def __init__(self, out: torch.Tensor):
        super().__init__()
        self.out = out

    def forward(self, x, terrain=None, terrain64=None):
        """Give the fixed map once for each of the B days in ``x``."""
        return self.out.expand(x.shape[0], -1, -1, -1)


def test_each_loss_on_numbers_worked_out_by_hand():
    """Check the three single-value losses on two cells.

    The output is 3 and 0 at two cells, and 1 mm and 4 mm fell.

    - Squared error: ((3 - 1)^2 + (0 - 4)^2) / 2 = 10.
    - Absolute error: (|3 - 1| + |0 - 4|) / 2 = 3.
    - Squared error on log(1 + rain): the output is compared with log(2) and
      log(5), so ((3 - log 2)^2 + (0 - log 5)^2) / 2.
    """
    out = torch.tensor([[[[3.0, 0.0]]]])
    y = torch.tensor([[[1.0, 4.0]]])

    assert batch_loss("mse", out, y).item() == pytest.approx(10.0)
    assert batch_loss("mae", out, y).item() == pytest.approx(3.0)
    expected = ((3 - math.log(2)) ** 2 + (0 - math.log(5)) ** 2) / 2
    assert batch_loss("logmse", out, y).item() == pytest.approx(expected)

    # A name that is not a loss is an error, not a silent default.
    with pytest.raises(ValueError, match="kind"):
        batch_loss("no-such-kind", out, y)  # ty: ignore[invalid-argument-type]


def test_squared_error_path_is_unchanged():
    """Check that kind "mse" still computes exactly what it did.

    The runs already trained and scored used this path. Its loss must be
    PyTorch's mean squared error on the raw output, and its prediction the raw
    output with negative values set to 0, to the bit.
    """
    torch.manual_seed(0)
    out = torch.randn(4, 1, 8, 8) * 5
    y = torch.rand(4, 8, 8) * 10

    # The loss: identical to PyTorch's own function on the same numbers.
    assert torch.equal(batch_loss("mse", out, y), F.mse_loss(out[:, 0], y))

    # The prediction: the raw map with negative values replaced by 0.
    model = FixedOutput(out[:1])
    rain = predict_rain(model, "mse", torch.zeros(4, 15, 16, 16), None, None)
    assert torch.equal(rain, out[:1, 0].clamp(min=0).expand(4, -1, -1))


def test_predictions_are_in_mm_whatever_the_loss():
    """Check that `predict_rain` turns each kind of output back into rainfall.

    A network trained on log(1 + rain) outputs a logarithm. Its prediction in
    mm/day is exp(output) - 1, and never negative. A network trained with
    absolute error outputs rainfall directly, like one trained with squared error.
    """
    # Outputs of log(1 + 4) = log 5, 0 and -1 at three cells.
    out = torch.tensor([[[[math.log(5.0), 0.0, -1.0]]]])
    model = FixedOutput(out)
    x = torch.zeros(2, 15, 16, 16)

    # "logmse": exp(log 5) - 1 = 4, exp(0) - 1 = 0, and exp(-1) - 1 is negative, so 0.
    log_rain = predict_rain(model, "logmse", x, None, None)
    assert log_rain.shape == (2, 1, 3)
    assert log_rain[0, 0].tolist() == pytest.approx([4.0, 0.0, 0.0])

    # "mae": the output itself, with the negative value set to 0.
    abs_rain = predict_rain(model, "mae", x, None, None)
    assert abs_rain[0, 0].tolist() == pytest.approx([math.log(5.0), 0.0, 0.0])


def test_every_single_value_kind_builds_a_one_output_network():
    """Check that the two extra kinds build the same networks as kind "mse"."""
    for kind in ("mse", "mae", "logmse"):
        unet = build_model("unet", kind)
        assert isinstance(unet, UNet)
        assert unet.head.out_channels == 1
        deepesd = build_model("deepesd", kind)
        assert isinstance(deepesd, DeepESD)
        assert deepesd.out.out_features == 128 * 128

    # The usual settings exist for the U-Net with each of the extra kinds.
    for kind in ("mae", "logmse"):
        assert set(usual_settings("unet", kind)) == {"lr", "patience", "max_epochs"}


@pytest.mark.parametrize("kind", ["mae", "logmse"])
def test_unet_memorises_eight_days_with_each_extra_loss(kind):
    """Check that the U-Net can learn 8 days by heart under each extra loss.

    As for the other losses, the point is the wiring: the loss, its gradients
    and the update must reach the whole network. The loss on the 8 days must
    fall to less than half of where it started, and stay a finite number.
    """
    torch.manual_seed(0)

    # 8 days of random inputs and a random terrain, with its averaged copy.
    x = torch.randn(8, 15, 16, 16)
    terrain = torch.randn(1, 128, 128)
    terrain64 = F.avg_pool2d(terrain[None], kernel_size=2)[0]

    # Smooth "rainfall" between 0 and 10 mm.
    small = torch.rand(8, 1, 4, 4) * 10
    y = F.interpolate(small, size=(128, 128), mode="bilinear", align_corners=False)[:, 0]
    days = make_period(x, y)

    # One batch of 8 days per epoch: 60 epochs are 60 update steps, with early
    # stopping switched off by a patience as long as the run.
    model = UNet()
    cfg = TrainConfig(
        model="unet", kind=kind, lr=1e-3, batch_size=8, max_epochs=60, patience=60, device="cpu"
    )
    result = train(cfg, model, days, days, terrain, terrain64)

    # Every recorded loss is a finite number, and the lowest is under half the first.
    losses = [row[key] for row in result.history for key in ("fit_loss", "val_loss")]
    assert all(math.isfinite(loss) for loss in losses)
    first = result.history[0]["fit_loss"]
    best = min(row["val_loss"] for row in result.history)
    assert best < 0.5 * first

    # The network that comes back holds the best epoch's weights.
    assert evaluate_loss(model, kind, days, terrain, terrain64) == pytest.approx(best, rel=1e-5)
