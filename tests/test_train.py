"""Tests of the training loop, on small made-up data.

Training on the benchmark data takes minutes and needs the data files. These
tests instead ask questions with a clear right answer on a few random days: can
the loop drive the error to almost zero when memorising is possible, does early
stopping hand back the best weights, and do the processor and the graphics card
agree?
"""

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from nzrain.data import Period
from nzrain.losses import bernoulli_gamma_nll
from nzrain.models import DeepESD, UNet
from nzrain.train import (
    DEFAULT_LR,
    DEFAULT_PATIENCE,
    TrainConfig,
    batch_loss,
    evaluate_loss,
    train,
    usual_settings,
)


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


def test_unet_memorises_eight_days():
    """Check that the U-Net and the loop can learn 8 days by heart.

    As for DeepESD, the point is the wiring: if the loss, the gradients or the
    update did not reach every part of the network, the error would not fall.
    Two things differ from the DeepESD test. The "rainfall" maps are smooth,
    because a network made of convolutions and interpolation cannot produce an
    unrelated random number in every cell. And the bar is lower, because 120
    steps on the processor are all that a routine test can afford: the error
    must fall below a tenth of where it started and below half of the maps'
    variance. A network that ignored its inputs and gave one fixed map could
    not get under about seven eighths of the variance.
    """
    torch.manual_seed(0)

    # 8 days of random inputs and a random terrain, with its averaged copy.
    x = torch.randn(8, 15, 16, 16)
    terrain = torch.randn(1, 128, 128)
    terrain64 = F.avg_pool2d(terrain[None], kernel_size=2)[0]

    # Smooth "rainfall" between 0 and 10 mm: random 4 x 4 maps enlarged to
    # 128 x 128 by interpolation. `[:, 0]` drops the channel axis: (8, 128, 128).
    small = torch.rand(8, 1, 4, 4) * 10
    y = F.interpolate(small, size=(128, 128), mode="bilinear", align_corners=False)[:, 0]
    days = make_period(x, y)

    # One batch of 8 days per epoch, so 120 epochs are 120 update steps, with
    # early stopping switched off by a patience as long as the run.
    model = UNet()
    cfg = TrainConfig(
        model="unet",
        kind="mse",
        lr=1e-3,
        batch_size=8,
        max_epochs=120,
        patience=120,
        device="cpu",
    )
    result = train(cfg, model, days, days, terrain, terrain64)

    # The loss before any update, and the lowest loss reached. The loop hands
    # back the weights of that lowest point, so this is the returned network's loss.
    first = result.history[0]["fit_loss"]
    best = min(row["val_loss"] for row in result.history)

    assert best < 0.1 * first
    assert best < 0.5 * y.var().item()


def test_unet_memorises_eight_days_with_the_distribution_loss():
    """Check that the U-Net with three outputs can learn 8 days by heart.

    Here the network predicts a Bernoulli-gamma distribution at every cell and
    is trained with the negative log-likelihood. As in the tests above, the
    point is the wiring: the loss, its gradients and the update must reach
    every part of the network, including the three output channels and the
    steps that turn them into valid parameters. Two things are asked for:

    - the loss on the 8 days falls to less than half of where it started;
    - the loss is a finite number at every step. A logarithm of zero or a
      division by zero anywhere in the loss would show up as "inf" or "nan".
    """
    torch.manual_seed(0)

    # 8 days of random inputs and a random terrain, with its averaged copy.
    x = torch.randn(8, 15, 16, 16)
    terrain = torch.randn(1, 128, 128)
    terrain64 = F.avg_pool2d(terrain[None], kernel_size=2)[0]

    # Smooth "rainfall" between 0 and 10 mm, as in the test above. A few
    # percent of the cells are at or under 1 mm, so both the dry and the wet
    # branch of the loss are used.
    small = torch.rand(8, 1, 4, 4) * 10
    y = F.interpolate(small, size=(128, 128), mode="bilinear", align_corners=False)[:, 0]
    assert 0 < (y <= 1.0).float().mean() < 0.5
    days = make_period(x, y)

    # One batch of 8 days per epoch, so 60 epochs are 60 update steps, with
    # early stopping switched off by a patience as long as the run.
    model = UNet(n_out=3)
    cfg = TrainConfig(
        model="unet",
        kind="bg",
        lr=1e-3,
        batch_size=8,
        max_epochs=60,
        patience=60,
        device="cpu",
    )
    result = train(cfg, model, days, days, terrain, terrain64)

    # Every recorded loss is a finite number.
    losses = [row[key] for row in result.history for key in ("fit_loss", "val_loss")]
    assert all(math.isfinite(loss) for loss in losses)

    # The loss before any update is positive here (the untrained distributions
    # fit badly), and the lowest loss reached is less than half of it.
    first = result.history[0]["fit_loss"]
    best = min(row["val_loss"] for row in result.history)
    assert first > 0
    assert best < 0.5 * first

    # The network that comes back holds the best epoch's weights: its loss on
    # the 8 days, measured afresh, is that lowest loss.
    again = evaluate_loss(model, "bg", days, terrain, terrain64)
    assert again == pytest.approx(best, rel=1e-5)


def test_evaluate_loss_weights_a_short_last_block():
    """Check the loss over a period against the loss of all its days at once.

    `evaluate_loss` goes through the days a block at a time. With 5 days in
    blocks of 2, the last block has one day and must count for half as much as
    the others. The result must equal the loss computed on the 5 days together,
    for the distribution loss as well as for the squared error.
    """
    torch.manual_seed(0)

    # 5 days, a terrain, and rainfall with dry and wet cells.
    x = torch.randn(5, 15, 16, 16)
    terrain = torch.randn(1, 128, 128)
    terrain64 = F.avg_pool2d(terrain[None], kernel_size=2)[0]
    y = torch.rand(5, 128, 128) * 4
    days = make_period(x, y)

    for kind, n_out in (("mse", 1), ("bg", 3)):
        model = UNet(n_out=n_out)

        # All 5 days in one go, without gradients.
        with torch.no_grad():
            together = batch_loss(kind, model(x, terrain, terrain64), y).item()

        in_blocks = evaluate_loss(model, kind, days, terrain, terrain64, batch_size=2)
        assert in_blocks == pytest.approx(together, rel=1e-5)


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


def test_every_network_has_its_usual_settings():
    """Check the settings the command line falls back on for each network.

    The final runs were trained with these values, and the documents quote
    them. A changed number here would make new runs differ from the recorded
    ones without anyone having decided it.
    """
    # Every network that has a usual learning rate has a usual patience too.
    assert set(DEFAULT_LR) == set(DEFAULT_PATIENCE)

    # The values chosen on the early-stopping years (docs/lr_sweep.md and
    # docs/unet_sweep.md).
    assert DEFAULT_LR == {"deepesd": 3e-4, "unet": 1e-3}
    assert DEFAULT_PATIENCE == {"deepesd": 15, "unet": 15}

    # Settings built without a patience get the same value.
    assert TrainConfig(model="unet", kind="mse", lr=1e-3).patience == 15


def test_usual_settings_depend_on_the_kind_of_output():
    """Check the settings the command line falls back on, by network and kind.

    The U-Net that predicts a Bernoulli-gamma distribution has a learning rate
    of its own, chosen in its own comparison (docs/unet_bg_sweep.md). DeepESD
    with that output has a learning rate and a patience of its own
    (docs/deepesd_bg_sweep.md). The networks trained with squared error keep
    theirs.
    """
    assert usual_settings("deepesd", "mse") == {"lr": 3e-4, "patience": 15, "max_epochs": 300}
    assert usual_settings("unet", "mse") == {"lr": 1e-3, "patience": 15, "max_epochs": 300}
    assert usual_settings("unet", "bg") == {"lr": 3e-4, "patience": 15, "max_epochs": 300}
    assert usual_settings("deepesd", "bg") == {"lr": 1e-4, "patience": 30, "max_epochs": 300}

    # The two losses of the side study, each with the settings its own
    # comparison gave (docs/loss_study_mae_sweep.md, docs/loss_study_logmse_sweep.md).
    assert usual_settings("unet", "mae") == {"lr": 1e-3, "patience": 30, "max_epochs": 300}
    assert usual_settings("unet", "logmse") == {"lr": 3e-3, "patience": 30, "max_epochs": 300}


def test_deepesd_memorises_eight_days_with_the_distribution_loss():
    """Check that DeepESD with three outputs can learn 8 days by heart.

    The same test as for the U-Net above, for the other network: DeepESD's
    dense layer gives three values per cell, which become the parameters of a
    Bernoulli-gamma distribution, and the network is trained with the negative
    log-likelihood. The loss must fall to less than half of where it started
    and be a finite number at every step.
    """
    torch.manual_seed(0)

    # 8 days of random inputs. DeepESD takes no terrain.
    x = torch.randn(8, 15, 16, 16)

    # Smooth "rainfall" between 0 and 10 mm with some cells at or under 1 mm,
    # so both the dry and the wet branch of the loss are used.
    small = torch.rand(8, 1, 4, 4) * 10
    y = F.interpolate(small, size=(128, 128), mode="bilinear", align_corners=False)[:, 0]
    assert 0 < (y <= 1.0).float().mean() < 0.5
    days = make_period(x, y)

    # One batch of 8 days per epoch, so 60 epochs are 60 update steps, with
    # early stopping switched off by a patience as long as the run.
    model = DeepESD(n_out=3)
    cfg = TrainConfig(
        model="deepesd",
        kind="bg",
        lr=1e-3,
        batch_size=8,
        max_epochs=60,
        patience=60,
        device="cpu",
    )
    result = train(cfg, model, days, days, None, None)

    # Every recorded loss is a finite number.
    losses = [row[key] for row in result.history for key in ("fit_loss", "val_loss")]
    assert all(math.isfinite(loss) for loss in losses)

    # The lowest loss reached is less than half of the loss before any update.
    first = result.history[0]["fit_loss"]
    best = min(row["val_loss"] for row in result.history)
    assert first > 0
    assert best < 0.5 * first

    # The network that comes back holds the best epoch's weights.
    again = evaluate_loss(model, "bg", days, None, None)
    assert again == pytest.approx(best, rel=1e-5)


def confidently_dry_network() -> DeepESD:
    """Build a Bernoulli-gamma DeepESD that is almost certain of a dry day everywhere.

    Returns
    -------
    DeepESD
        A network with three outputs whose raw wet-or-dry output is close to
        -60 at every cell, which is a chance of rain of about 1e-26.
    """
    torch.manual_seed(0)
    model = DeepESD(n_out=3)

    # The dense layer's offsets come in three blocks, one per output map. The
    # first block is the wet-or-dry output: set it far on the dry side.
    n_cells = model.out_hw[0] * model.out_hw[1]
    with torch.no_grad():
        model.out.bias[:n_cells] = -60.0
    return model


def test_loss_on_early_stopping_years_is_not_capped_for_a_confident_wrong_network():
    """Check that a network sure of dry days is charged in full when it rains.

    The log-probability of a wet day is the logarithm of the chance the network
    gives it. A chance of 1e-26 has a logarithm of about -60, so the loss on
    days when it rained everywhere must be about 60 or more. A loss worked out
    from the rounded chance plus a small constant would stop near 14.
    """
    model = confidently_dry_network()

    # Four days on which 5 mm fell at every cell.
    days = make_period(torch.randn(4, 15, 16, 16), torch.full((4, 128, 128), 5.0))

    assert evaluate_loss(model, "bg", days, None, None) > 50.0


def test_training_charges_a_confident_wrong_network_in_full():
    """Check that the training step uses the same uncapped loss.

    One epoch with a learning rate so small that the weights do not move: the
    fitting loss it records is then the loss of the network as it was built.
    """
    model = confidently_dry_network()
    days = make_period(torch.randn(4, 15, 16, 16), torch.full((4, 128, 128), 5.0))

    cfg = TrainConfig(
        model="deepesd", kind="bg", lr=1e-12, max_epochs=1, batch_size=4, device="cpu"
    )
    history = train(cfg, model, days, days, None, None).history

    assert history[0]["fit_loss"] > 50.0
