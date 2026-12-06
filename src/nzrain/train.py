"""Train a network: the hand-written training loop, and a command to run it.

Training means adjusting a network's weights so that its output gets closer to
the rainfall of the fitting years. It happens in many small steps. Each step:

1. takes a small random group of days (a "batch"),
2. runs the network on them and measures how wrong it is (the "loss"),
3. works out, for every weight, how the loss would change if that weight were
   nudged (the "gradient", computed by backpropagation), and
4. nudges every weight a little in the direction that lowers the loss.

One pass through all the fitting days, batch by batch, is an "epoch". After each
epoch the network is scored on the early-stopping years (1979 to 1980), which it
never trains on. When that score has stopped improving, training stops, and the
weights from the best epoch are kept ("early stopping").

Usage:
    uv run python -m nzrain.train --model unet --seed 0 --tag mine
    uv run python -m nzrain.train --model unet --kind bg --seed 0 --tag mine
    uv run python -m nzrain.train --model deepesd --seed 0 --patience 5 --tag short

The tag gives a run a folder of its own. Without one, a run takes the folder
of the saved run with the same network, kind of output and seed, and the
command refuses to train over a run that already has weights or scores.
"""

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from nzrain.data import Period, load_static, load_training_split
from nzrain.losses import bernoulli_gamma_loss, bernoulli_gamma_nll
from nzrain.models import KINDS, Kind, build_model
from nzrain.runs import results_already_saved, run_name, save_run, settings_that_differ

# The learning rate each network uses, unless one is given on the command line.
# DeepESD's was chosen on the early-stopping years from five candidates (see
# docs/lr_sweep.md). The benchmark's own DeepESD script uses 1e-4, which trains
# more slowly and stops at a higher loss here. The U-Net's was chosen on the
# same years from three candidates (docs/unet_sweep.md).
DEFAULT_LR = {"deepesd": 3e-4, "unet": 1e-3}

# Early stopping's patience for each network, unless one is given on the
# command line: the number of epochs in a row without a new lowest loss on the
# early-stopping years after which training ends. Both values were chosen on
# the early-stopping years from 5, 15 and 30 (docs/unet_sweep.md). DeepESD's
# first runs were trained with 5, which that comparison showed ends its runs
# too soon; they are kept, and are reproduced with `--patience 5`.
DEFAULT_PATIENCE = {"deepesd": 15, "unet": 15}

# The settings of a network that predicts a Bernoulli-gamma distribution (kind
# "bg"), where they differ from those of the same network trained with squared
# error. They were chosen on the early-stopping years, each network's in a
# comparison of its own (docs/unet_bg_sweep.md, docs/deepesd_bg_sweep.md). The
# U-Net's first ten runs of this kind were trained with learning rate 3e-3,
# patience 30 and a limit of 600 epochs, and one of them failed; they are
# kept, and are reproduced with `--lr 3e-3 --patience 30 --max-epochs 600`.
# DeepESD of this kind gave the same output every day in some runs at 1e-3 and
# above, so it has the lowest learning rate compared, and a patience of 30,
# because a patience of 15 would have ended four runs in five too soon.
BG_SETTINGS = {"unet": {"lr": 3e-4}, "deepesd": {"lr": 1e-4, "patience": 30}}

# The settings of the U-Net trained with absolute error (kind "mae") and with
# squared error on log(1 + rain) (kind "logmse"), where they differ from its
# squared-error settings. Each was chosen on the early-stopping years in a
# comparison of its own, by the rule used for the other networks
# (docs/loss_study_mae_sweep.md, docs/loss_study_logmse_sweep.md).
LOSS_STUDY_SETTINGS: dict[str, dict[str, dict]] = {
    "mae": {"unet": {"lr": 1e-3, "patience": 30}},
    "logmse": {"unet": {"lr": 3e-3, "patience": 30}},
}


class LossNotFinite(RuntimeError):
    """Say that training broke down: a loss became infinite or not a number.

    It is a kind of ``RuntimeError``, so code that catches that still catches
    this. It has a name of its own so that a comparison of settings can record
    this one outcome as a failed run without also swallowing other errors,
    such as the graphics card running out of memory.
    """


@dataclass
class TrainConfig:
    """Hold the settings of one training run.

    Attributes
    ----------
    model : str
        Name of the network, such as ``"deepesd"``. Recorded with the run.
    kind : {"mse", "mae", "logmse", "bg"}
        What the network outputs and which loss trains it. ``"mse"``: one map,
        trained with mean squared error. ``"mae"``: one map, trained with mean
        absolute error. ``"logmse"``: one map of log(1 + rainfall), trained
        with mean squared error on that scale. ``"bg"``: the three parameters
        of a Bernoulli-gamma distribution, trained with its negative
        log-likelihood.
    lr : float
        Learning rate: the size of each nudge to the weights. Too large and
        training becomes unstable; too small and it is slow.
    batch_size : int, default 32
        Number of days in each batch.
    max_epochs : int, default 300
        The most passes through the fitting days that training may make. It is
        set high enough that early stopping, not this limit, ends a run.
    patience : int, default 15
        Stop after this many epochs in a row without a new lowest loss on the
        early-stopping years. The command line does not use this default: it
        uses each network's own value from `DEFAULT_PATIENCE`.
    clip_norm : float, default 1.0
        Upper limit on the overall size of the gradient in one step. A rare huge
        gradient (from an extreme rain day, say) is scaled down to this size, so
        that one batch cannot throw the weights far off.
    seed : int, default 0
        Seed for the random order in which days are drawn.
    device : str, default "cuda"
        Where to compute: ``"cuda"`` for the graphics card, ``"cpu"`` for the
        processor.
    """

    model: str
    kind: Kind
    lr: float
    batch_size: int = 32
    max_epochs: int = 300
    patience: int = 15
    clip_norm: float = 1.0
    seed: int = 0
    device: str = "cuda"


@dataclass
class TrainResult:
    """Hold what a training run produced.

    Attributes
    ----------
    best_state : dict of str to torch.Tensor
        The network's weights from the epoch with the lowest loss on the
        early-stopping years, keyed by the name of each layer's weights.
    history : list of dict
        The training curve: one row per epoch, with the keys ``epoch`` (counted
        from 1), ``fit_loss``, ``val_loss`` and ``seconds``.
    """

    best_state: dict[str, torch.Tensor]
    history: list[dict]


def batch_loss(kind: Kind, out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Measure how wrong a network's output is on a batch of days, as one number.

    Parameters
    ----------
    kind : {"mse", "mae", "logmse", "bg"}
        Which loss to use; see `TrainConfig`.
    out : torch.Tensor, shape (B, 1, H, W) or (B, 3, H, W)
        The network's output for B days: three channels for ``"bg"``, one for
        the other kinds.
    y : torch.Tensor, shape (B, H, W)
        The rainfall that fell on those days, in mm/day.

    Returns
    -------
    torch.Tensor, scalar
        The loss, averaged over every day and grid cell in the batch. Lower is
        better. It is connected to the network's weights, so gradients can be
        computed from it.

    Raises
    ------
    ValueError
        If the kind is not one of the four.

    Notes
    -----
    The three single-value losses pull a prediction towards different numbers.
    Squared error is lowest at the mean of the rain that can go with the
    inputs; absolute error at its median; squared error on log(1 + rain) at the
    mean of the logarithms, which turned back to mm lies below the mean.
    """
    if kind == "mse":
        # Mean squared error: the average of (predicted - observed) squared, in
        # mm squared. `out[:, 0]` drops the channel axis so the shapes match.
        return F.mse_loss(out[:, 0], y)

    if kind == "mae":
        # Mean absolute error: the average of |predicted - observed|, in mm.
        return F.l1_loss(out[:, 0], y)

    if kind == "logmse":
        # Mean squared error on another scale: the output is compared with
        # log(1 + observed). `log1p` computes that; the 1 keeps a dry day at
        # log(1) = 0 where log(0) would be minus infinity.
        return F.mse_loss(out[:, 0], torch.log1p(y))

    if kind == "bg":
        # Bernoulli-gamma: minus the average log-probability that the predicted
        # distributions give to the rainfall that fell (see losses.py).
        return bernoulli_gamma_nll(out, y)

    raise ValueError(f"Unknown kind of output: {kind!r}")


def network_loss(
    model: nn.Module,
    kind: Kind,
    x: torch.Tensor,
    y: torch.Tensor,
    terrain: torch.Tensor | None,
    terrain64: torch.Tensor | None,
) -> torch.Tensor:
    """Run a network on a batch of days and measure how wrong it is, as one number.

    This is the loss that training lowers and that early stopping watches.

    Parameters
    ----------
    model : torch.nn.Module
        The network: a `DeepESD` or a `UNet`.
    kind : {"mse", "mae", "logmse", "bg"}
        Which loss to use; see `TrainConfig`.
    x : torch.Tensor, shape (B, 15, 16, 16)
        Scaled inputs for B days, on the same device as the network.
    y : torch.Tensor, shape (B, H, W)
        The rainfall that fell on those days, in mm/day.
    terrain : torch.Tensor or None
        Terrain height, shape (1, H, W), for networks that use it.
    terrain64 : torch.Tensor or None
        Terrain height at half resolution, likewise.

    Returns
    -------
    torch.Tensor, scalar
        The loss, averaged over every day and grid cell in the batch, and
        connected to the network's weights.

    Notes
    -----
    For a single-value network the loss is `batch_loss` of the network's
    output. For a distribution network it is computed from the outputs before
    they are turned into parameters. The two routes give the same number for
    outputs of ordinary size. They differ when a chance of rain is within
    rounding of 0 or 1: only the raw output still says how far wrong the
    network is, and so still gives a gradient (see
    `losses.bernoulli_gamma_loss`).
    """
    if kind == "bg":
        # `raw_outputs` is a method of both networks. `nn.Module` does not know
        # of it, hence the note to the type checker.
        out = model.raw_outputs(x, terrain, terrain64)  # ty: ignore[not-callable]
        return bernoulli_gamma_loss(out, y)

    return batch_loss(kind, model(x, terrain, terrain64), y)


def evaluate_loss(
    model: nn.Module,
    kind: Kind,
    period: Period,
    terrain: torch.Tensor | None,
    terrain64: torch.Tensor | None,
    batch_size: int = 256,
) -> float:
    """Compute a network's mean loss over a whole period, without training on it.

    This is how the network is scored on the early-stopping years after each
    epoch. Nothing here changes the weights.

    Parameters
    ----------
    model : torch.nn.Module
        The network to score.
    kind : {"mse", "mae", "logmse", "bg"}
        Which loss to use; see `TrainConfig`.
    period : Period
        The days to score, on the same device as the network.
    terrain : torch.Tensor or None
        Terrain height, shape (1, H, W), for networks that use it.
    terrain64 : torch.Tensor or None
        Terrain height at half resolution, likewise.
    batch_size : int, default 256
        Days to process at a time. It only limits memory use; it does not change
        the result beyond rounding.

    Returns
    -------
    float
        The loss averaged over all the period's days and grid cells.
    """
    # Remember the network's mode, then switch to evaluation mode (see the same
    # steps in `models.predict_rain`).
    was_training = model.training
    model.eval()

    # Number of days, and a running total of (batch loss x days in the batch).
    n_days = len(period.x)
    total = 0.0

    # No gradients are needed to measure the loss, only to train.
    with torch.no_grad():
        # Go through the days in order, a block at a time.
        for start in range(0, n_days, batch_size):
            # This block's inputs and rainfall. The last block may be shorter.
            x = period.x[start : start + batch_size]
            y = period.y[start : start + batch_size]

            # The block's mean loss, as an ordinary Python number (`.item()`).
            loss = network_loss(model, kind, x, y, terrain, terrain64).item()

            # Weight it by the block's number of days, so that a short last block
            # counts for less. The total divided by all days is then the true mean.
            total += loss * len(x)

    # Put the network back in the mode it was in.
    model.train(was_training)

    return total / n_days


def _clock(device: torch.device) -> float:
    """Read a stopwatch, waiting first for the graphics card to finish its work.

    Parameters
    ----------
    device : torch.device
        The device the computation runs on.

    Returns
    -------
    float
        A time in seconds. Only the difference between two readings means anything.
    """
    # The card works in the background: PyTorch hands it a job and moves on at
    # once. `synchronize` waits until every job handed over so far is done, so
    # that the time read below includes them.
    if device.type == "cuda":
        torch.cuda.synchronize()

    return time.perf_counter()


def train(
    cfg: TrainConfig,
    model: nn.Module,
    fit: Period,
    val: Period,
    terrain: torch.Tensor | None,
    terrain64: torch.Tensor | None,
) -> TrainResult:
    """Train a network with early stopping, and leave the best weights in it.

    Parameters
    ----------
    cfg : TrainConfig
        The run's settings.
    model : torch.nn.Module
        The network to train. It is moved to ``cfg.device`` and changed in
        place: when this function returns it holds the best epoch's weights.
    fit : Period
        The fitting years (1961 to 1978), with scaled inputs. The weights are
        adjusted to match these days.
    val : Period
        The early-stopping years (1979 to 1980), with scaled inputs. They are
        used only to decide when to stop and which epoch's weights to keep.
    terrain : torch.Tensor or None
        Terrain height, shape (1, 128, 128), for networks that use it.
    terrain64 : torch.Tensor or None
        Terrain height at half resolution, shape (1, 64, 64), likewise.

    Returns
    -------
    TrainResult
        The best epoch's weights and the training curve.

    Raises
    ------
    LossNotFinite
        If the loss stops being a finite number, which means training has broken
        down (often because the learning rate is too high). It is a kind of
        ``RuntimeError``.

    Notes
    -----
    Why stop early, and why on separate years? The loss on the fitting years
    keeps falling for as long as training runs, because a network with millions
    of weights can start to memorise those particular days. Memorising does not
    help on other days. The early-stopping years show when that begins: their
    loss stops falling and starts to rise. The test years (1981 to 2000) are not
    used for this, so that they stay a fair exam.

    The fitting loss recorded for an epoch is the average over its batches, each
    measured just before the weights were updated on that batch. The
    early-stopping loss is measured after the epoch's last update. So early in
    training the fitting loss can be the higher of the two.

    On the graphics card, two runs with the same seed can still differ in their
    last digits, because some of its routines add numbers up in an order that
    varies from run to run.
    """
    # ------------------------------------------------------------------ set up

    # Where to compute: the graphics card or the processor.
    device = torch.device(cfg.device)

    # Move the network's weights there, and both periods of data. The whole
    # fitting period is about 0.5 GB, so it fits on the card at once, and no
    # data needs to be copied to the card during training.
    model.to(device)
    fit, val = fit.to(device), val.to(device)

    # The terrain too, for the networks that use it.
    if terrain is not None:
        terrain = terrain.to(device)
    if terrain64 is not None:
        terrain64 = terrain64.to(device)

    # The optimizer is what changes the weights. It is given the weights to look
    # after (`model.parameters()`) and the learning rate. Adam is the usual
    # choice: it adapts the size of the nudge for each weight separately, using
    # a running record of that weight's recent gradients.
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    # A random number generator, started from the seed, for shuffling the days.
    # Having its own generator makes the shuffles repeatable from run to run.
    shuffler = torch.Generator(device=device).manual_seed(cfg.seed)

    # Number of fitting days.
    n_days = len(fit.x)

    # Bookkeeping for early stopping: the lowest early-stopping loss seen so
    # far, the weights that gave it, and how many epochs have passed since then.
    best_val = math.inf
    best_state: dict[str, torch.Tensor] = {}
    epochs_since_best = 0

    # The training curve: one row per epoch.
    history: list[dict] = []

    # ------------------------------------------------------------- the epochs

    # One epoch is one pass through all the fitting days. Epochs count from 1.
    for epoch in range(1, cfg.max_epochs + 1):
        # Start the stopwatch for this epoch.
        started = _clock(device)

        # Put the network in training mode (the scoring at the end of the
        # previous epoch may have left it in evaluation mode).
        model.train()

        # Shuffle: a random order of the day numbers 0 to n_days - 1, new in
        # every epoch. Random batches mix seasons and years, so each batch is a
        # small fair sample of the climate, and no two epochs use the same batches.
        order = torch.randperm(n_days, device=device, generator=shuffler)

        # Running total of the loss over this epoch, kept on the device.
        loss_sum = torch.zeros((), device=device)

        # ---------------------------------------------------------- the batches

        # Step through the shuffled days one batch at a time: positions 0 to 31,
        # then 32 to 63, and so on. Each trip round this loop is one update of
        # the weights.
        for start in range(0, n_days, cfg.batch_size):
            # The day numbers in this batch. The last batch may be smaller.
            idx = order[start : start + cfg.batch_size]

            # Those days' inputs, (B, 15, 16, 16), and rainfall, (B, 128, 128).
            x, y = fit.x[idx], fit.y[idx]

            # 1. Clear the gradients left over from the previous batch. PyTorch
            #    adds new gradients on top of the old ones unless told to start
            #    again from zero.
            optimizer.zero_grad()

            # 2. Forward pass: run the network on the batch. PyTorch records
            #    every calculation on the way, so that it can be traced back.
            # 3. The loss: one number that says how wrong the output is.
            #    `network_loss` does both steps.
            loss = network_loss(model, cfg.kind, x, y, terrain, terrain64)

            # 4. Backward pass (backpropagation): go back through the recorded
            #    calculations and work out the gradient, which is, for every
            #    weight, how much the loss would rise if that weight were raised
            #    a little. The result is stored next to each weight.
            loss.backward()

            # 5. Clip: if the gradient as a whole is longer than `clip_norm`,
            #    scale it down to that length. Its direction is unchanged.
            nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)

            # 6. Update: move every weight a small step against its gradient,
            #    the direction that lowers the loss. The learning rate sets the
            #    size of the step.
            optimizer.step()

            # Add this batch's loss to the epoch's total, weighted by its number
            # of days. `detach` takes the number alone, without the record of
            # how it was calculated, which is no longer needed.
            loss_sum += loss.detach() * len(idx)

        # ------------------------------------------------- the end of the epoch

        # The mean loss over the fitting days in this epoch.
        fit_loss = loss_sum.item() / n_days

        # Score the network on the early-stopping years. No weights change here.
        val_loss = evaluate_loss(model, cfg.kind, val, terrain, terrain64)

        # Stop the stopwatch and add this epoch's row to the training curve.
        seconds = _clock(device) - started
        history.append(
            {"epoch": epoch, "fit_loss": fit_loss, "val_loss": val_loss, "seconds": seconds}
        )
        print(
            f"epoch {epoch:3d}  fit loss {fit_loss:9.4f}  "
            f"early-stopping loss {val_loss:9.4f}  {seconds:6.2f} s"
        )

        # If a loss is infinite or NaN, the weights are ruined and no further
        # step can repair them. Stop with a clear message.
        if not (math.isfinite(fit_loss) and math.isfinite(val_loss)):
            raise LossNotFinite(f"The loss is not finite at epoch {epoch}; try a lower lr")

        # Early stopping. Is this the lowest early-stopping loss so far?
        if val_loss < best_val:
            # Yes: remember it, and keep a copy of the weights as they are now.
            # `clone` makes a real copy. Without it the saved weights would keep
            # changing as training went on.
            best_val = val_loss
            best_state = {name: value.clone() for name, value in model.state_dict().items()}
            epochs_since_best = 0
        else:
            # No: count one more epoch without improvement, and stop once there
            # have been `patience` of them in a row.
            epochs_since_best += 1
            if epochs_since_best >= cfg.patience:
                break

    # Put the best epoch's weights back into the network. The weights it holds
    # now are from the last epoch, which was not the best if training stopped early.
    model.load_state_dict(best_state)

    return TrainResult(best_state=best_state, history=history)


def usual_settings(model: str, kind: str) -> dict:
    """Give the settings a network is trained with unless others are asked for.

    Parameters
    ----------
    model : str
        The network: ``"deepesd"`` or ``"unet"``.
    kind : str
        What it outputs and how it is trained: ``"mse"`` (one map, squared
        error), ``"mae"`` (one map, absolute error), ``"logmse"`` (one map,
        squared error on log(1 + rain)) or ``"bg"`` (a Bernoulli-gamma
        distribution, trained with its negative log-likelihood).

    Returns
    -------
    dict
        ``lr`` (the learning rate), ``patience`` (early stopping's patience,
        in epochs) and ``max_epochs`` (the limit on epochs). Each was chosen
        on the early-stopping years; the comments on `DEFAULT_LR`,
        `DEFAULT_PATIENCE`, `BG_SETTINGS` and `LOSS_STUDY_SETTINGS` say where.

    Examples
    --------
    >>> usual_settings("unet", "mse")
    {'lr': 0.001, 'patience': 15, 'max_epochs': 300}
    >>> usual_settings("unet", "bg")
    {'lr': 0.0003, 'patience': 15, 'max_epochs': 300}
    >>> usual_settings("deepesd", "bg")
    {'lr': 0.0001, 'patience': 30, 'max_epochs': 300}
    """
    # The network's settings when it is trained with squared error.
    settings = {
        "lr": DEFAULT_LR[model],
        "patience": DEFAULT_PATIENCE[model],
        "max_epochs": TrainConfig.max_epochs,
    }

    # A distribution network's own settings replace them where it has any.
    if kind == "bg":
        settings.update(BG_SETTINGS.get(model, {}))

    # So do those of a network trained with one of the loss study's two losses.
    if kind in LOSS_STUDY_SETTINGS:
        settings.update(LOSS_STUDY_SETTINGS[kind].get(model, {}))

    return settings


def default_device() -> str:
    """Say where to compute when the command line does not.

    Returns
    -------
    str
        ``"cuda"`` if this machine has a graphics card that PyTorch can use,
        and ``"cpu"`` (the processor) otherwise. So the same commands run on
        a machine without a card, only more slowly.
    """
    return "cuda" if torch.cuda.is_available() else "cpu"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the training command's options.

    Parameters
    ----------
    argv : list of str, optional
        The words after the command. By default, those the program was
        started with.

    Returns
    -------
    argparse.Namespace
        The options as attributes: ``model``, ``kind``, ``seed``, ``device``,
        ``lr``, ``max_epochs``, ``patience``, ``tag``, ``data_dir`` and
        ``runs_dir``. The learning rate, the patience and the limit on epochs
        are ``None`` unless given, which stands for the network's usual value.
    """
    # Describe the command-line options. `argparse` reads them, checks them and
    # prints a help text for `--help`.
    parser = argparse.ArgumentParser(description="Train a network to downscale daily rainfall.")
    parser.add_argument("--model", choices=sorted(DEFAULT_LR), default="deepesd")
    parser.add_argument("--kind", choices=KINDS, default="mse")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device",
        default=default_device(),
        help="cuda or cpu (default: the graphics card if there is one, else the processor)",
    )
    parser.add_argument("--lr", type=float, default=None, help="default: the model's usual value")

    # The two limits on how long training runs. Both depend on the network and
    # on what it outputs, so their usual values are looked up further down.
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="the most passes through the fitting days (default: the model's usual value)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="stop after this many epochs in a row without a new lowest early-stopping loss "
        "(default: the model's usual value)",
    )

    # A label for runs whose settings differ from the usual ones. It goes into
    # the run's name, so that those runs get folders of their own.
    parser.add_argument("--tag", default=None, help="label added to the run's name, such as p15")
    parser.add_argument(
        "--data-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/NZ_domain"
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    return parser.parse_args(argv)


def main() -> None:
    """Train one network on the benchmark data, as asked on the command line.

    Reads the settings from the command line, checks that the run's folder is
    free, loads the data, trains, and saves the run's record under
    ``runs/<model>-<kind>-seed<seed>/`` (with the tag before the seed, if one
    is given: see `nzrain.runs.run_name`).
    """
    args = parse_args()

    # The settings of this run. The learning rate, the patience and the limit
    # on epochs are the ones given on the command line, or else the usual ones
    # for this network and this kind of output.
    usual = usual_settings(args.model, args.kind)
    lr = args.lr if args.lr is not None else usual["lr"]
    patience = args.patience if args.patience is not None else usual["patience"]
    max_epochs = args.max_epochs if args.max_epochs is not None else usual["max_epochs"]
    cfg = TrainConfig(
        model=args.model,
        kind=args.kind,
        lr=lr,
        max_epochs=max_epochs,
        patience=patience,
        seed=args.seed,
        device=args.device,
    )

    # The run's folder. Worked out and checked before anything is loaded, so
    # that a folder that cannot be used stops the run now and not after the
    # training is done.
    run_dir = args.runs_dir / run_name(args.model, args.kind, args.seed, args.tag)

    # Refuse to replace a saved run that was trained with other settings: its
    # record would be lost.
    different = settings_that_differ(run_dir, cfg)
    if different:
        raise SystemExit(
            f"{run_dir} already holds a run with a different {', '.join(different)}. "
            "Give this run a --tag so that it gets a folder of its own, or delete that folder."
        )

    # Refuse to train over a run that already has weights or scores, even with
    # the same settings. Training on the card does not give the same weights
    # twice, so new weights would sit beside scores (and saved predictions)
    # that were made from the old ones.
    found = results_already_saved(run_dir)
    if found:
        raise SystemExit(
            f"{run_dir} already holds a trained run ({', '.join(found)}). Training again "
            "would leave its scores and saved predictions beside other weights. Give this "
            "run a --tag so that it gets a folder of its own. To train this very run again, "
            "first remove that folder and the run's folder of saved predictions "
            "(see --outputs-dir of scripts/evaluate.py)."
        )

    # Seed PyTorch's global random numbers. They set the network's starting
    # weights, so the same seed gives the same starting point.
    torch.manual_seed(args.seed)

    # Load the fitting and early-stopping years (scaled), and the terrain.
    fit, val, _ = load_training_split(args.data_dir)
    terrain, terrain64, _ = load_static(args.data_dir)

    # Build the network with its random starting weights.
    model = build_model(args.model, args.kind)

    # Train, timing the whole run.
    started = time.perf_counter()
    result = train(cfg, model, fit, val, terrain, terrain64)
    total_seconds = time.perf_counter() - started

    # Save the settings and the training curve. There are no scores yet: the
    # evaluation script adds them later.
    save_run(run_dir, cfg, result.history, None)

    # Save the best weights as well, moved to the processor so that the file can
    # be opened on a machine without a graphics card. This folder is not
    # committed to Git: the file is too large.
    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in result.best_state.items()}, checkpoints / "best.pt")

    # A short summary: the best epoch is the row with the lowest early-stopping loss.
    best = min(result.history, key=lambda row: row["val_loss"])
    print(
        f"best epoch {best['epoch']} of {len(result.history)}: "
        f"early-stopping loss {best['val_loss']:.4f}; {total_seconds:.1f} s in all"
    )

    # The most card memory in use at any moment of the run.
    if torch.device(args.device).type == "cuda":
        print(f"peak card memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print(f"saved to {run_dir}")


# Run `main` only when this file is run as a program (`python -m nzrain.train`),
# not when another file imports it.
if __name__ == "__main__":
    main()
