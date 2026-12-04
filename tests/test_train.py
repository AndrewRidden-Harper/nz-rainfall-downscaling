"""Tests of the training loop, on small made-up data.

Training on the benchmark data takes minutes and needs the data files. These
tests instead ask questions with a clear right answer on a few random days: can
the loop drive the error to almost zero when memorising is possible, does early
stopping hand back the best weights, and do the processor and the graphics card
agree?
"""

import numpy as np
import pytest
import torch

from nzrain.data import Period
from nzrain.losses import bernoulli_gamma_nll
from nzrain.models import DeepESD
from nzrain.train import TrainConfig, batch_loss, evaluate_loss, train


def make_period(x: torch.Tensor, y: torch.Tensor) -> Period:
    """Wrap inputs and rainfall in a Period, with placeholder dates.

    Parameters
    ----------
    x : torch.Tensor, shape (T, C, h, w)
        Inputs for T days.
    y : torch.Tensor, shape (T, H, W)
        Rainfall for the same days.

    Returns
    -------
    Period
        The data in the container the training loop expects. The loop reads only
        ``x`` and ``y``, so the dates are filler.
    """
    n = len(x)
    return Period(
        x=x,
        y=y,
        time=np.arange(n),  # stands in for the dates
        years=np.full(n, 2000),  # every day in the same made-up year
        months=np.ones(n, dtype=int),  # every day in January
        nan_days=np.zeros(n, dtype=bool),  # no day has a missing input
    )


def test_memorise_eight_days():
    """Check that the network and loop can memorise 8 days almost perfectly.

    With 4 million weights and only 8 days, nothing stops the network from
    learning the answers by heart. If the error does not fall to near zero, then
    something in the wiring is broken: the loss, the gradients, or the update.
    It says nothing about how well the network predicts days it has not seen.
    """
    # Fix the seed: the same data and the same starting weights on every run.
    torch.manual_seed(0)

    # 8 days of random inputs, and random "rainfall" between 0 and 10 mm.
    x = torch.randn(8, 15, 16, 16)
    y = torch.rand(8, 128, 128) * 10
    days = make_period(x, y)
    model = DeepESD()

    # All 8 days fit in one batch, so one epoch is one update step: 300 epochs
    # make 300 steps. Patience equal to the number of epochs switches early
    # stopping off.
    cfg = TrainConfig(
        model="deepesd",
        kind="mse",
        lr=1e-3,
        batch_size=8,
        max_epochs=300,
        patience=300,
        device="cpu",
    )

    # Use the same 8 days for fitting and for early stopping: the question is
    # only whether they can be memorised.
    result = train(cfg, model, days, days, None, None)

    # The loss of the first step, before any update, against the loss after the
    # last update. The mean squared error must fall below 1% of where it started.
    first = result.history[0]["fit_loss"]
    last = result.history[-1]["val_loss"]
    assert last < 0.01 * first


def test_early_stopping_restores_best():
    """Check that training stops when it should and returns the best weights.

    The made-up rainfall here is pure noise, unrelated to the inputs. A network
    can memorise the fitting days, but that cannot help on other days. So the
    loss on the early-stopping days falls at first (the network learns the
    average rainfall) and then stops improving and wanders up and down. Training
    must stop a fixed number of epochs after the lowest point and give back the
    weights from the lowest point, not the last ones.
    """
    torch.manual_seed(0)

    # 16 fitting days and 16 early-stopping days, on a small grid to keep it quick.
    fit = make_period(torch.randn(16, 3, 4, 4), torch.rand(16, 8, 8) * 10)
    val = make_period(torch.randn(16, 3, 4, 4), torch.rand(16, 8, 8) * 10)
    model = DeepESD(n_in=3, in_hw=(4, 4), out_hw=(8, 8))

    # Stop after 3 epochs in a row without a new lowest early-stopping loss.
    cfg = TrainConfig(
        model="deepesd",
        kind="mse",
        lr=1e-2,
        batch_size=4,
        max_epochs=200,
        patience=3,
        device="cpu",
    )
    result = train(cfg, model, fit, val, None, None)

    # The early-stopping loss of every epoch, and the position of the lowest.
    val_losses = [row["val_loss"] for row in result.history]
    best = int(np.argmin(val_losses))

    # Training stopped early, well short of 200 epochs.
    assert len(val_losses) < cfg.max_epochs

    # It ran exactly `patience` more epochs after the best one, then stopped.
    assert len(val_losses) == best + 1 + cfg.patience

    # The network now holds the best epoch's weights: scoring it again on the
    # early-stopping days gives that epoch's loss, not the last epoch's.
    again = evaluate_loss(model, "mse", val, None, None)
    assert again == pytest.approx(val_losses[best], rel=1e-6)
    assert again < val_losses[-1]

    # The returned weights are the ones now in the network.
    for name, value in model.state_dict().items():
        assert torch.equal(result.best_state[name], value)


def test_same_seed_same_training():
    """Check that two runs with the same seed give exactly the same curve.

    Reproducibility: the seed fixes the order in which days are drawn, so on the
    processor a repeated run must match to the last digit.
    """
    histories = []
    for _ in range(2):
        # Reset the seed before each run, so the data and the starting weights
        # are the same both times.
        torch.manual_seed(0)
        days = make_period(torch.randn(16, 3, 4, 4), torch.rand(16, 8, 8) * 10)
        model = DeepESD(n_in=3, in_hw=(4, 4), out_hw=(8, 8))
        cfg = TrainConfig(
            model="deepesd", kind="mse", lr=1e-2, batch_size=4, max_epochs=3, device="cpu"
        )
        result = train(cfg, model, days, days, None, None)

        # Keep the losses only. The seconds differ from run to run.
        histories.append([(row["fit_loss"], row["val_loss"]) for row in result.history])

    assert histories[0] == histories[1]


def test_batch_loss_by_kind():
    """Check that each kind of model is trained with its own loss.

    "mse" compares one predicted map with the rainfall. "bg" scores the three
    Bernoulli-gamma parameters with the negative log-likelihood.
    """
    # Rainfall for 2 days on a 3 x 3 grid.
    y = torch.tensor([0.0, 0.5, 2.0, 7.0, 1.0, 30.0, 0.0, 3.0, 12.0]).repeat(2).view(2, 3, 3)

    # "mse": one output channel. Predicting 1 mm too much everywhere gives a mean
    # squared error of exactly 1.
    out = (y + 1.0)[:, None]  # (2, 1, 3, 3)
    assert batch_loss("mse", out, y).item() == pytest.approx(1.0)

    # "bg": three output channels holding valid parameters. The loss is whatever
    # the Bernoulli-gamma function gives for them.
    params = torch.tensor([0.4, 0.7, 6.0]).view(1, 3, 1, 1).expand(2, 3, 3, 3)
    assert torch.equal(batch_loss("bg", params, y), bernoulli_gamma_nll(params, y))


def test_non_finite_loss_stops_training():
    """Check that training stops with a clear error if the loss becomes NaN.

    Once a loss is NaN, every weight becomes NaN at the next update, and the run
    is worthless however long it goes on. Here a NaN is planted in the inputs to
    force that; in practice the usual cause is a learning rate that is too high.
    """
    torch.manual_seed(0)

    # 8 days of inputs, with one value replaced by NaN.
    x = torch.randn(8, 3, 4, 4)
    x[0, 0, 0, 0] = torch.nan
    days = make_period(x, torch.rand(8, 8, 8))
    model = DeepESD(n_in=3, in_hw=(4, 4), out_hw=(8, 8))
    cfg = TrainConfig(model="deepesd", kind="mse", lr=1e-3, batch_size=8, device="cpu")

    # Training must raise an error whose message says the loss is not finite.
    with pytest.raises(RuntimeError, match="not finite"):
        train(cfg, model, days, days, None, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA graphics card")
def test_cpu_and_cuda_same_loss():
    """Check that the processor and the graphics card compute the same loss.

    The two run different code for the same arithmetic. With the same weights and
    the same batch they must agree to within rounding. If they did not, results
    from the card could not be trusted. Skipped where there is no card, as in CI.
    """
    torch.manual_seed(0)

    # One model and one batch of 8 days, made on the processor.
    model = DeepESD()
    x = torch.randn(8, 15, 16, 16)
    y = torch.rand(8, 128, 128) * 10

    # The loss on the processor.
    cpu_loss = batch_loss("mse", model(x), y).item()

    # Move the same weights and the same batch to the card, and compute it again.
    model = model.to("cuda")
    cuda_loss = batch_loss("mse", model(x.to("cuda")), y.to("cuda")).item()

    # Equal to within 1 part in 10,000.
    assert cuda_loss == pytest.approx(cpu_loss, rel=1e-4)
