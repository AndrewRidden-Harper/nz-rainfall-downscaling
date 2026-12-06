"""Compare training settings for a network on the early-stopping years.

Two settings are compared: the learning rate (the size of each update to the
weights) and early stopping's patience (how many epochs in a row may pass
without a new lowest loss before training ends). Every combination is trained
from several random seeds, and each run's record is saved.

The script has two steps, so that the tables can be rewritten without training
again:

- ``run`` trains one network at every combination of the learning rates,
  patience values and seeds given, and adds each finished run to a results
  file (JSON). Runs already in the file are skipped, so an interrupted
  comparison can be picked up where it stopped, and seeds or settings can be
  added later. Several copies of the step may share one results file, each
  given different runs to do, to train several networks on the card at once.
- ``report`` reads results files and writes the tables to a Markdown document.

Only the fitting years (1961 to 1978) and the early-stopping years (1979 to
1980) are read. Choosing settings is what the early-stopping years are for;
the test years play no part.

Usage, for the tables in ``docs/unet_sweep.md``:
    uv run python scripts/settings_sweep.py run --model unet \
        --lrs 3e-4 1e-3 3e-3 --patience 5 15 30 --seeds 0 1 2 3 4 \
        --save runs/sweeps/unet.json
    uv run python scripts/settings_sweep.py run --model deepesd \
        --lrs 3e-4 --patience 15 30 --seeds 0 1 2 3 4 5 6 7 8 9 \
        --save runs/sweeps/deepesd.json
    uv run python scripts/settings_sweep.py report \
        --results runs/sweeps/unet.json runs/sweeps/deepesd.json \
        --final-runs runs/deepesd-mse-seed*

Usage, for the tables in ``docs/unet_bg_sweep.md`` (the U-Net that predicts a
Bernoulli-gamma distribution; its loss is the negative log-likelihood):
    uv run python scripts/settings_sweep.py run --model unet --kind bg \
        --lrs 3e-4 1e-3 3e-3 --patience 30 --seeds 0 1 2 3 4 \
        --save runs/sweeps/unet_bg.json
    uv run python scripts/settings_sweep.py report \
        --results runs/sweeps/unet_bg.json --out docs/unet_bg_sweep.md

To train several runs at once, start the ``run`` step more than once with the
same ``--save`` file and a different part of the list each time (for example
one learning rate each), adding ``--shared`` so that the record says the runs'
times are those of a shared card.
"""

import argparse
import csv
import fcntl
import json
import statistics
import time
from pathlib import Path

import torch

from nzrain.climatology import fit_climatology
from nzrain.data import Period, load_static, load_training_split
from nzrain.evaluate import predict_period
from nzrain.losses import WET_THRESHOLD, bernoulli_gamma_nll
from nzrain.models import KINDS, Kind, build_model
from nzrain.runs import git_commit
from nzrain.train import DEFAULT_LR, LossNotFinite, TrainConfig, default_device, train

# A run is called dead when its predicted rainfall varies by less than this from
# day to day (the standard deviation over days, averaged over cells, in mm).
# Such a network gives the same map whatever the weather.
DEAD_SPREAD = 0.01

# The heading of the document's last section, which is written by hand and kept
# when the tables above it are written again (see `kept_section`).
KEPT_HEADING = "## Settings chosen"

# The shorter patience values at which runs with a longer patience are replayed
# from their records (see `replay_patience`).
REPLAY_AT = (5, 15)

# Plain names for the networks, for headings.
MODEL_NAMES = {"deepesd": "DeepESD", "unet": "U-Net"}

# How many decimal places each kind of loss needs. The negative log-likelihood
# differs between settings only in its third and fourth decimal places.
LOSS_DIGITS = {"mse": 2, "mae": 4, "logmse": 4, "bg": 4}

# What the loss is, for each kind of output, as a sentence for the document.
LOSS_SENTENCE = {
    "mse": "Every loss is the mean squared error on the early-stopping years, 1979 to 1980, "
    "in mm², computed on the network's raw outputs.",
    "mae": "Every loss is the mean absolute error on the early-stopping years, 1979 to 1980, "
    "in mm/day, computed on the network's raw outputs.",
    "logmse": "Every loss is the mean squared error on the early-stopping years, 1979 to 1980, "
    "between the network's raw output and log(1 + rain). It has no simple unit, and lower is "
    "better.",
    "bg": "Every loss is the mean negative log-likelihood of the rainfall of the early-stopping "
    "years, 1979 to 1980, under the predicted Bernoulli-gamma distributions, averaged over "
    "days and cells. It has no simple unit, and lower is better.",
}

# What to add to a network's name for each kind of output other than "mse".
KIND_TITLES = {
    "mae": "absolute error",
    "logmse": "squared error on log(1 + rain)",
    "bg": "Bernoulli-gamma",
}


def network_title(results: dict) -> str:
    """Name a results file's network for a heading.

    Parameters
    ----------
    results : dict
        A results file's content. ``model`` holds the network's name and
        ``kind`` what it outputs; files written before the second kind existed
        have no ``kind`` and are of kind ``"mse"``.

    Returns
    -------
    str
        The network's plain name, with its kind of output or its loss if that
        is not squared error.

    Examples
    --------
    >>> network_title({"model": "unet"})
    'U-Net'
    >>> network_title({"model": "unet", "kind": "bg"})
    'U-Net, Bernoulli-gamma'
    >>> network_title({"model": "unet", "kind": "mae"})
    'U-Net, absolute error'
    """
    name = MODEL_NAMES[results["model"]]
    kind = results.get("kind", "mse")
    return f"{name}, {KIND_TITLES[kind]}" if kind in KIND_TITLES else name


def replay_patience(val_losses: list[float], patience: int) -> dict:
    """Work out where a recorded run would have stopped with a given patience.

    Early stopping only looks at the list of losses on the early-stopping
    years, one per epoch. So a run recorded with a long patience also shows
    what a shorter patience would have done with the same training: read the
    list from the start and stop at the first point where ``patience`` epochs
    in a row have passed without a new lowest loss.

    Parameters
    ----------
    val_losses : list of float
        The loss on the early-stopping years after each epoch, in order.
    patience : int
        The patience to replay. It must not be longer than the patience the
        run was recorded with, or the answer is only "as far as recorded".

    Returns
    -------
    dict
        ``epochs`` (how many epochs would have been run), ``best_epoch``
        (counted from 1) and ``best_val`` (the lowest loss up to the stop).

    Examples
    --------
    With a patience of 2, the run below stops after its 4th epoch (two epochs
    without going below 4.0) and never reaches the 3.0 of epoch 5. A patience of 3
    gets there:

    >>> losses = [5.0, 4.0, 4.5, 4.2, 3.0, 3.5]
    >>> replay_patience(losses, patience=2)
    {'epochs': 4, 'best_epoch': 2, 'best_val': 4.0}
    >>> replay_patience(losses, patience=3)
    {'epochs': 6, 'best_epoch': 5, 'best_val': 3.0}
    """
    # The same bookkeeping as in `nzrain.train.train`.
    best_val = float("inf")
    best_epoch = 0
    epochs_since_best = 0

    for epoch, loss in enumerate(val_losses, start=1):
        if loss < best_val:
            # A new lowest loss: remember it and start counting again.
            best_val, best_epoch = loss, epoch
            epochs_since_best = 0
        else:
            # No improvement this epoch. Stop once there have been `patience`
            # of them in a row.
            epochs_since_best += 1
            if epochs_since_best >= patience:
                return {"epochs": epoch, "best_epoch": best_epoch, "best_val": best_val}

    # The list ended before the patience ran out.
    return {"epochs": len(val_losses), "best_epoch": best_epoch, "best_val": best_val}


def train_once(
    model_name: str,
    kind: Kind,
    lr: float,
    patience: int,
    seed: int,
    max_epochs: int,
    fit: Period,
    val: Period,
    terrain: torch.Tensor,
    terrain64: torch.Tensor,
    device: str,
) -> dict:
    """Train a network once and summarise the run.

    Parameters
    ----------
    model_name : str
        The network: ``"deepesd"`` or ``"unet"``.
    kind : {"mse", "mae", "logmse", "bg"}
        What the network outputs and which loss trains it: one map with mean
        squared error, or a Bernoulli-gamma distribution with its negative
        log-likelihood.
    lr : float
        The learning rate.
    patience : int
        Early stopping's patience, in epochs.
    seed : int
        The random seed, which sets the starting weights and the order of days.
    max_epochs : int
        The most epochs the run may take.
    fit : Period
        The fitting years, with scaled inputs.
    val : Period
        The early-stopping years, with scaled inputs.
    terrain : torch.Tensor, shape (1, 128, 128)
        Terrain height, for networks that use it.
    terrain64 : torch.Tensor, shape (1, 64, 64)
        Terrain height at half resolution, likewise.
    device : str
        Where to train: ``"cuda"`` or ``"cpu"``.

    Returns
    -------
    dict
        The settings (``model``, ``kind``, ``lr``, ``patience``, ``seed``,
        ``max_epochs``); the outcome (``epochs`` run, ``best_epoch``,
        ``best_val``: the lowest early-stopping loss, ``seconds`` for the whole
        run, ``peak_card_gb``); two checks on the best epoch's predictions for
        the early-stopping years (``spread_between_days``, in mm, which is near
        0 for a dead network, and ``val_mae``, their mean absolute error in
        mm/day); and the record of every epoch (``val_losses``,
        ``fit_losses``, ``epoch_seconds``).

        If the loss stopped being a finite number, training cannot go on. The
        run is then recorded with ``failed`` set to True and only its settings,
        its time and the error's message. No other error is recorded as a
        failed run: it is passed on and stops the comparison.
    """
    # The seed fixes the network's random starting weights.
    torch.manual_seed(seed)
    model = build_model(model_name, kind)

    # The run's settings.
    cfg = TrainConfig(
        model=model_name,
        kind=kind,
        lr=lr,
        max_epochs=max_epochs,
        patience=patience,
        seed=seed,
        device=device,
    )

    # Start the card's record of its peak memory afresh for this run.
    on_card = torch.device(device).type == "cuda"
    if on_card:
        torch.cuda.reset_peak_memory_stats()

    # Train, timing the whole run. The training loop raises an error of its own
    # kind when the loss is no longer a finite number. For a comparison of
    # settings that is a result to record, not a reason to stop: note the run
    # as failed and go on. Any other error (the card running out of memory,
    # say) is not a property of the setting, so it is not caught here and
    # stops the comparison.
    started = time.perf_counter()
    try:
        history = train(cfg, model, fit, val, terrain, terrain64).history
    except LossNotFinite as error:
        return {
            "model": model_name,
            "kind": kind,
            "lr": lr,
            "patience": patience,
            "seed": seed,
            "max_epochs": max_epochs,
            "failed": True,
            "error": str(error),
            "seconds": time.perf_counter() - started,
        }
    seconds = time.perf_counter() - started

    # The epoch with the lowest loss on the early-stopping years.
    best = min(history, key=lambda row: row["val_loss"])

    # A check on `replay_patience`, which the report relies on: replaying this
    # run's own patience on its own losses must give back the run itself.
    val_losses = [row["val_loss"] for row in history]
    replayed = replay_patience(val_losses, patience)
    if (replayed["epochs"], replayed["best_val"]) != (len(history), best["val_loss"]):
        raise RuntimeError("replay_patience does not reproduce the training loop's stopping rule.")

    # Is the network still responding to its inputs? `train` left the best
    # epoch's weights in it, on the device. Predict every early-stopping day,
    # (T, H, W), and measure how much each cell's prediction varies from day to
    # day; then average that over the cells.
    # For a distribution network the predicted rainfall is the distribution's mean.
    val_on_device = val.to(device)
    rain, _ = predict_period(
        model,
        kind,
        val_on_device,
        terrain.to(device),
        terrain64.to(device),
    )
    spread = rain.std(dim=0).mean().item()

    # The mean absolute error of those predictions, in mm/day. It puts runs
    # trained with different losses on one scale.
    val_mae = (rain - val_on_device.y).abs().mean().item()

    return {
        "model": model_name,
        "kind": kind,
        "failed": False,
        "lr": lr,
        "patience": patience,
        "seed": seed,
        "max_epochs": max_epochs,
        "epochs": len(history),
        "best_epoch": best["epoch"],
        "best_val": best["val_loss"],
        "seconds": seconds,
        # The card's peak memory in gigabytes (bytes divided by 1024 three times).
        "peak_card_gb": torch.cuda.max_memory_allocated() / 1024**3 if on_card else None,
        "spread_between_days": spread,
        "val_mae": val_mae,
        "val_losses": val_losses,
        "fit_losses": [row["fit_loss"] for row in history],
        "epoch_seconds": [row["seconds"] for row in history],
    }


def reference_losses(fit: Period, val: Period) -> dict:
    """Score two predictions that ignore the day's weather, for comparison.

    Parameters
    ----------
    fit : Period
        The fitting years.
    val : Period
        The early-stopping years.

    Returns
    -------
    dict
        The mean squared error on the early-stopping years, in mm squared, of
        ``monthly_mean`` (climatology: the fitting years' mean map for the
        day's calendar month) and of ``all_days_mean`` (one map, the mean of
        all fitting days). Also ``monthly_mean_mae``, the mean absolute error
        of the first in mm/day, and ``monthly_bg_nll``, the negative
        log-likelihood of a fixed Bernoulli-gamma distribution for each cell
        and calendar month (see `monthly_bg_nll`). And one reference for each
        of the loss study's two losses: ``monthly_median_mae``, the mean
        absolute error of the fitting years' median map for the day's month,
        and ``monthly_log_mse``, the mean squared error on the log(1 + rain)
        scale of the fitting years' mean of log(1 + rain) for the day's month.
    """
    # Climatology's single-value prediction for each early-stopping day.
    clim = fit_climatology(fit.y, fit.months)
    monthly_map = clim.mean(val.months)
    monthly = ((monthly_map - val.y) ** 2).mean().item()
    monthly_mae = (monthly_map - val.y).abs().mean().item()

    # One fixed map: the mean over every fitting day.
    all_days = ((fit.y.mean(dim=0) - val.y) ** 2).mean().item()

    # The same two references for the other single-value losses, month by month.
    # Running totals over the early-stopping days of each calendar month.
    abs_total = 0.0
    log_total = 0.0
    for m in range(1, 13):
        # This month's days in the fitting years, (D, H, W), and in the
        # early-stopping years, (d, H, W).
        fit_days = clim.members[m]
        val_days = val.y[torch.from_numpy(val.months == m).to(val.y.device)]

        # A month with no day to score, or none to learn from, adds nothing.
        if len(val_days) == 0 or len(fit_days) == 0:
            continue

        # Absolute error is lowest at the median: each cell's median over the
        # fitting years' days of this month, against every early-stopping day.
        median_map = fit_days.quantile(0.5, dim=0)
        abs_total += (median_map - val_days).abs().sum().item()

        # Squared error on log(1 + rain) is lowest at the mean of the logarithms.
        log_map = torch.log1p(fit_days).mean(dim=0)
        log_total += ((log_map - torch.log1p(val_days)) ** 2).sum().item()

    return {
        "monthly_mean": monthly,
        "all_days_mean": all_days,
        "monthly_mean_mae": monthly_mae,
        "monthly_bg_nll": monthly_bg_nll(fit, val),
        # Totals divided by the number of days and cells.
        "monthly_median_mae": abs_total / val.y.numel(),
        "monthly_log_mse": log_total / val.y.numel(),
    }


def monthly_bg_nll(fit: Period, val: Period) -> float:
    """Score a Bernoulli-gamma distribution that ignores the day's weather.

    It is the distribution model's counterpart of climatology: for each cell
    and calendar month, one fixed distribution fitted to the fitting years'
    rainfall. A network that has learned something from the day's inputs must
    reach a lower negative log-likelihood than this.

    Parameters
    ----------
    fit : Period
        The fitting years.
    val : Period
        The early-stopping years.

    Returns
    -------
    float
        The mean negative log-likelihood of the early-stopping years' rainfall
        under those fixed distributions.

    Notes
    -----
    The three parameters are fitted simply, by matching moments, and not by
    maximising the likelihood. The wet-day probability is the share of the
    month's days with more than 1 mm. With m and v the mean and variance of the
    amount above 1 mm on those days, the gamma's shape is m² / v and its scale
    is v / m, which give a gamma with that mean and variance. A maximum-
    likelihood fit would score a little lower still.
    """
    # The parameter maps for each early-stopping day, filled in month by month:
    # (T, 3, H, W).
    params = torch.empty(len(val.y), 3, *val.y.shape[1:], device=val.y.device)

    for month in range(1, 13):
        # The fitting years' days of this calendar month: (D, H, W).
        rain = fit.y[torch.from_numpy(fit.months == month).to(fit.y.device)]

        # Wet days, and the amount above the threshold on them (0 on dry days).
        wet = rain > WET_THRESHOLD
        above = (rain - WET_THRESHOLD).clamp(min=0.0) * wet
        n_wet = wet.sum(dim=0).clamp(min=1)

        # The share of wet days at each cell, kept away from exactly 0 and 1.
        p = wet.float().mean(dim=0).clamp(1e-4, 1 - 1e-4)

        # Mean and variance of the amount above the threshold on wet days.
        mean = above.sum(dim=0) / n_wet
        var = ((above - mean) ** 2 * wet).sum(dim=0) / n_wet

        # The gamma with that mean and variance, with floors so that a cell
        # with too few wet days cannot give a zero or a division by zero.
        mean, var = mean.clamp(min=1e-3), var.clamp(min=1e-6)
        alpha, beta = mean**2 / var, var / mean

        # Give every early-stopping day of this month these three maps.
        days = torch.from_numpy(val.months == month).to(val.y.device)
        params[days] = torch.stack([p, alpha, beta])

    return bernoulli_gamma_nll(params, val.y).item()


def read_results(path: Path) -> dict:
    """Read a results file, waiting while a copy of this script is writing it.

    Parameters
    ----------
    path : pathlib.Path
        The results file. It must exist.

    Returns
    -------
    dict
        The file's content: the runs under ``"runs"``, with the session's
        facts beside them. A file that is still empty gives no runs.

    Notes
    -----
    A copy of this script that saves a run empties the file and writes it
    back (`add_run`). A read made at that moment would find the file empty or
    half written. So the file is read under a shared lock: any number of
    copies may read at once, and each waits while one is writing.
    """
    with path.open() as f:
        # Wait here if another copy is writing. The lock is released when the
        # file is closed at the end of this block.
        fcntl.flock(f, fcntl.LOCK_SH)
        text = f.read()

    return json.loads(text) if text else {"runs": []}


def saved_runs(path: Path) -> list[dict]:
    """Read the runs that a results file already holds.

    Parameters
    ----------
    path : pathlib.Path
        The results file. It need not exist yet.

    Returns
    -------
    list of dict
        The runs in the file, or an empty list if there is no file.
    """
    return read_results(path)["runs"] if path.exists() else []


def check_same_experiment(runs: list[dict], model: str, kind: str, max_epochs: int) -> None:
    """Stop if a results file holds runs of another comparison.

    Parameters
    ----------
    runs : list of dict
        The runs a results file already holds, as `saved_runs` gives them.
    model : str
        The network asked for now.
    kind : str
        Its kind of output, which sets the loss.
    max_epochs : int
        The limit on epochs asked for now.

    Raises
    ------
    SystemExit
        If a saved run has another network, kind or limit on epochs.

    Notes
    -----
    A run counts as done when the file already holds its learning rate,
    patience and seed. In a file from another comparison the same three could
    belong to a different experiment: the runs asked for would be skipped, or
    saved among the old ones. A record made before the kind was stored is a
    squared-error run.
    """
    asked = (model, kind, max_epochs)
    for run in runs:
        saved = (run["model"], run.get("kind", "mse"), run["max_epochs"])
        if saved != asked:
            raise SystemExit(
                f"The results file holds runs of another comparison: {saved[0]} / {saved[1]} with "
                f"a limit of {saved[2]} epochs, where {asked[0]} / {asked[1]} with a limit of "
                f"{asked[2]} was asked for. Give a new file with --save."
            )


def add_run(path: Path, run: dict, facts: dict) -> bool:
    """Add one finished run to a results file, unless the file already has it.

    Parameters
    ----------
    path : pathlib.Path
        The results file. It is created if it does not exist.
    run : dict
        A result of `train_once`.
    facts : dict
        Facts about the session to store beside the runs: the network's name,
        the reference losses, the device and the PyTorch version.

    Returns
    -------
    bool
        True if the run was added. False if the file already held a run with
        the same learning rate, patience and seed, which is then kept.

    Raises
    ------
    SystemExit
        If the file holds runs of another comparison (`check_same_experiment`).
        Nothing is written.

    Notes
    -----
    Several copies of this script may be adding runs to the same file. To stop
    two of them writing at once and losing a run, the file is locked while it
    is read, added to and written back. A second copy that arrives meanwhile
    waits at the lock until the first has finished. Two copies can also both
    find a run missing and both train it: the second to finish finds it in the
    file here, under the lock, and does not add it again.

    Two different comparisons can also be started on one file while it is
    still empty, and both then pass the check made before training. So that
    check is made again here, under the lock, before the run is compared with
    the ones saved: the second comparison to save stops, and its run is not
    mixed in with the first's or taken for a repeat of one of them.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    # Open for reading and writing without emptying the file ("a+" creates it
    # if it is missing).
    with path.open("a+") as f:
        # Take the lock, waiting if another copy holds it. It is released when
        # the file is closed at the end of this block.
        fcntl.flock(f, fcntl.LOCK_EX)

        # Read what the file holds now, from its start.
        f.seek(0)
        text = f.read()
        results = json.loads(text) if text else {"runs": []}

        # Another comparison may have saved into this file since it was last
        # checked: stop before its runs and this one are mixed.
        kind = run.get("kind", "mse")
        check_same_experiment(results["runs"], run["model"], kind, run["max_epochs"])

        # Another copy may have saved this setting and seed meanwhile: keep its run.
        key = (run["lr"], run["patience"], run["seed"])
        if any((r["lr"], r["patience"], r["seed"]) == key for r in results["runs"]):
            return False

        # Add the session's facts and the new run.
        results.update(facts)
        results["runs"].append(run)

        # Empty the file and write everything back.
        f.seek(0)
        f.truncate()
        f.write(json.dumps(results, indent=1))

    return True


def run_sweep(args: argparse.Namespace) -> None:
    """Train every combination asked for and save each run as it finishes.

    Parameters
    ----------
    args : argparse.Namespace
        The ``run`` step's options: ``model``, ``kind``, ``lrs``, ``patience``,
        ``seeds``, ``max_epochs``, ``device``, ``shared``, ``data_dir`` and
        ``save``.
    """
    # A file that holds another comparison's runs must not be continued.
    check_same_experiment(saved_runs(args.save), args.model, args.kind, args.max_epochs)

    # Note the code's version now, before the long run, for the record.
    commit = git_commit()

    # Load the fitting and early-stopping years (scaled), and the terrain.
    fit, val, _ = load_training_split(args.data_dir)
    terrain, terrain64, _ = load_static(args.data_dir)

    # Facts about this session, stored in the results file beside the runs.
    on_card = torch.device(args.device).type == "cuda"
    facts = {
        "model": args.model,
        "kind": args.kind,
        "references": reference_losses(fit, val),
        "torch_version": torch.__version__,
        "device_name": torch.cuda.get_device_name(0) if on_card else "processor",
    }

    for lr in args.lrs:
        for patience in args.patience:
            for seed in args.seeds:
                # Skip a run that is already in the file. The file is read
                # afresh each time, because another copy of this script may
                # have added runs to it, and checked each time, because the
                # copy may have been started for another comparison.
                saved = saved_runs(args.save)
                check_same_experiment(saved, args.model, args.kind, args.max_epochs)
                done = {(r["lr"], r["patience"], r["seed"]) for r in saved}
                if (lr, patience, seed) in done:
                    print(f"SKIP {lr} / {patience} / seed {seed}: already saved", flush=True)
                    continue

                run = train_once(
                    args.model,
                    args.kind,
                    lr,
                    patience,
                    seed,
                    args.max_epochs,
                    fit,
                    val,
                    terrain,
                    terrain64,
                    args.device,
                )

                # The code's version, and whether other runs were using the
                # card at the same time (which lengthens this run's times).
                run["commit"] = commit
                run["shared_card"] = args.shared

                # Save straight away, so that an interruption loses one run at most.
                if not add_run(args.save, run, facts):
                    print(f"NOT SAVED {lr} / {patience} / seed {seed}: saved meanwhile", flush=True)
                    continue

                # A one-line summary, without the long per-epoch lists.
                summary = {k: v for k, v in run.items() if not isinstance(v, list)}
                print(f"RUN {summary}", flush=True)

    print(f"saved to {args.save}")


def format_lr(lr: float) -> str:
    """Write a learning rate compactly.

    Parameters
    ----------
    lr : float
        A learning rate.

    Returns
    -------
    str
        The rate in scientific notation without padding.

    Examples
    --------
    >>> format_lr(0.0003)
    '3e-04'
    """
    return f"{lr:.0e}"


def span(values: list[float], digits: int = 0) -> str:
    """Write the range of some numbers as "low to high", or one number if they agree.

    Parameters
    ----------
    values : list of float
        The numbers.
    digits : int, default 0
        Decimal places to show.

    Returns
    -------
    str
        The range as text.

    Examples
    --------
    >>> span([41, 75, 36])
    '36 to 75'
    >>> span([2.0, 2.0], digits=1)
    '2.0'
    """
    low, high = f"{min(values):.{digits}f}", f"{max(values):.{digits}f}"
    return low if low == high else f"{low} to {high}"


def mean_and_sd(values: list[float]) -> tuple[float, float | None]:
    """Give the mean of some numbers and their spread.

    Parameters
    ----------
    values : list of float
        The numbers, for example the lowest loss of each seed's run.

    Returns
    -------
    mean : float
        Their mean.
    sd : float or None
        Their standard deviation (the sample form, dividing by N - 1), or None
        if there is only one number.

    Examples
    --------
    >>> mean_and_sd([1.0, 2.0, 3.0])
    (2.0, 1.0)
    >>> mean_and_sd([4.0])
    (4.0, None)
    """
    sd = statistics.stdev(values) if len(values) > 1 else None
    return statistics.fmean(values), sd


def finished(results: dict) -> list[dict]:
    """Give a results file's runs that trained to the end.

    Parameters
    ----------
    results : dict
        A results file's content.

    Returns
    -------
    list of dict
        The runs without the failed ones (those whose loss stopped being a
        finite number). Runs recorded before failures were noted count as
        finished.
    """
    return [r for r in results["runs"] if not r.get("failed", False)]


def settings_tables(results: dict) -> list[str]:
    """Write one network's comparison as Markdown tables.

    Parameters
    ----------
    results : dict
        A results file's content: the network's name under ``model``, its kind
        of output under ``kind``, the runs under ``runs`` and the reference
        losses under ``references``.

    Returns
    -------
    list of str
        The lines of two sections: the lowest loss by setting (mean and spread
        over the seeds), and every run on its own row.
    """
    runs = results["runs"]
    name = network_title(results)

    # Decimal places for this kind of loss.
    d = LOSS_DIGITS[results.get("kind", "mse")]

    # The settings that were run, in order.
    settings = sorted({(r["lr"], r["patience"]) for r in runs})

    lines = [
        f"## {name}: lowest early-stopping loss by setting",
        "",
        "Each row is one setting. The mean, the standard deviation (SD) and the range are",
        "over that setting's runs, one per seed. MAE is the mean absolute error, in mm/day,",
        "of the rainfall predicted by each run's best epoch for the early-stopping years",
        "(mean over the runs; a dash for runs recorded before it was measured). A failed",
        "run is one whose loss stopped being a finite number, and is left out of the other",
        "columns. A dead run is one whose predictions are the same map every day. A run",
        "reached the limit if the epoch limit, and not early stopping, ended it.",
        "",
        "| Learning rate | Patience | Runs | Mean | SD between seeds | Lowest | Highest | MAE "
        "| Epochs run | Minutes per run | Failed runs | Dead runs | Reached the limit |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    for lr, patience in settings:
        # This setting's runs: all of them, and those that trained to the end.
        every = [r for r in runs if (r["lr"], r["patience"]) == (lr, patience)]
        group = [r for r in every if not r.get("failed", False)]
        failed = len(every) - len(group)

        # A setting at which every run failed has nothing else to show.
        if not group:
            lines.append(
                f"| {format_lr(lr)} | {patience} | {len(every)} | – | – | – | – | – | – | – "
                f"| {failed} | – | – |"
            )
            continue

        # The lowest loss of each run, and its mean absolute error where recorded.
        losses = [r["best_val"] for r in group]
        mean, sd = mean_and_sd(losses)
        maes = [r["val_mae"] for r in group if "val_mae" in r]
        mae = f"{statistics.fmean(maes):.3f}" if maes else "–"

        # How many give the same map every day, and how many ran out of epochs.
        dead = sum(r["spread_between_days"] < DEAD_SPREAD for r in group)
        at_limit = sum(r["epochs"] >= r["max_epochs"] for r in group)

        lines.append(
            f"| {format_lr(lr)} | {patience} | {len(every)} | {mean:.{d}f} "
            f"| {'–' if sd is None else f'{sd:.{d}f}'} | {min(losses):.{d}f} "
            f"| {max(losses):.{d}f} | {mae} "
            f"| {span([r['epochs'] for r in group])} "
            f"| {span([r['seconds'] / 60 for r in group], digits=1)} "
            f"| {failed} | {dead} | {at_limit} |"
        )

    # Times mean less for runs that shared the card.
    shared = sum(bool(r.get("shared_card")) for r in runs)
    if shared:
        lines += [
            "",
            f"{shared} of the {len(runs)} runs shared the card with other runs training at the",
            "same time, which lengthens their times. The number of epochs is not affected.",
            "The time of one epoch of a run on its own is in `docs/timing.md`.",
        ]

    lines += [
        "",
        f"## {name}: every run",
        "",
        "The spread is how much a run's predicted rainfall varies from day to day: the",
        "standard deviation over the early-stopping days, averaged over the cells. A spread",
        "of 0 would mean the same map every day.",
        "",
        "| Learning rate | Patience | Seed | Lowest loss | MAE | Best epoch | Epochs run "
        "| Seconds | Spread (mm) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for r in sorted(runs, key=lambda r: (r["lr"], r["patience"], r["seed"])):
        if r.get("failed", False):
            # A failed run: its settings, and what stopped it.
            lines.append(
                f"| {format_lr(r['lr'])} | {r['patience']} | {r['seed']} | failed: {r['error']} "
                f"| – | – | – | {r['seconds']:.0f} | – |"
            )
            continue

        mae = f"{r['val_mae']:.3f}" if "val_mae" in r else "–"
        lines.append(
            f"| {format_lr(r['lr'])} | {r['patience']} | {r['seed']} | {r['best_val']:.{d}f} "
            f"| {mae} | {r['best_epoch']} | {r['epochs']} | {r['seconds']:.0f} "
            f"| {r['spread_between_days']:.2f} |"
        )

    return lines


def replay_table(results: dict) -> list[str]:
    """Show what a shorter patience would have done with the longer runs' training.

    Parameters
    ----------
    results : dict
        A results file's content for one network.

    Returns
    -------
    list of str
        The lines of one section: for each setting with a patience above the
        shortest replayed, the mean over its runs of the lowest loss and of
        the epochs run, as recorded and when cut off at each shorter patience
        in `REPLAY_AT`. Empty if no run has a long enough patience.
    """
    runs = [r for r in finished(results) if r["patience"] > min(REPLAY_AT)]
    if not runs:
        return []

    name = network_title(results)

    # Decimal places for this kind of loss.
    d = LOSS_DIGITS[results.get("kind", "mse")]

    lines = [
        f"## {name}: the longer runs, cut off at a shorter patience",
        "",
        "Early stopping looks only at the list of losses, one per epoch. So a run with a",
        "long patience also shows what a shorter patience would have done with exactly the",
        "same training: its list of losses is read from the start and cut off where that",
        "many epochs in a row had passed without a new lowest loss. Each cell gives the",
        "mean over the setting's runs of the lowest loss, and in brackets of the epochs run.",
        "",
        "Cutting a run off earlier can never give a lower loss on these years than letting",
        "it go on, because the lowest value is then taken from fewer epochs. Part of each",
        "difference is therefore the effect of picking the lowest of more values measured",
        "on the same two years, and not all of it would carry over to other years.",
        "",
        "| Learning rate | Patience as run | Runs | "
        + " | ".join(f"Cut off at {q}" for q in REPLAY_AT)
        + " | As run |",
        "|---|---|---|" + "---|" * (len(REPLAY_AT) + 1),
    ]

    for lr, patience in sorted({(r["lr"], r["patience"]) for r in runs}):
        group = [r for r in runs if (r["lr"], r["patience"]) == (lr, patience)]

        cells = []
        for q in REPLAY_AT:
            if q < patience:
                # Each run of the group, cut off at patience q.
                cuts = [replay_patience(r["val_losses"], q) for r in group]
                loss = statistics.fmean(c["best_val"] for c in cuts)
                epochs = statistics.fmean(c["epochs"] for c in cuts)
                cells.append(f"{loss:.{d}f} ({epochs:.0f})")
            else:
                # Not shorter than the patience the runs had.
                cells.append("–")

        # The runs as they were recorded.
        loss = statistics.fmean(r["best_val"] for r in group)
        epochs = statistics.fmean(r["epochs"] for r in group)
        lines.append(
            f"| {format_lr(lr)} | {patience} | {len(group)} | "
            + " | ".join(cells)
            + f" | {loss:.{d}f} ({epochs:.0f}) |"
        )

    return lines


def read_final_run(folder: Path) -> dict:
    """Read a final run's settings and its losses from its saved record.

    Parameters
    ----------
    folder : pathlib.Path
        A run's folder, holding ``config.json`` and ``history.csv``.

    Returns
    -------
    dict
        The run's settings (``model``, ``lr``, ``seed``, ``patience`` and the
        rest of ``config.json``), with ``val_losses`` added: the loss on the
        early-stopping years after each epoch.
    """
    config = json.loads((folder / "config.json").read_text())
    with (folder / "history.csv").open() as f:
        config["val_losses"] = [float(row["val_loss"]) for row in csv.DictReader(f)]
    return config


def final_runs_table(results: dict, final_runs: list[dict]) -> list[str]:
    """Set a network's new runs beside its final runs of the same seeds.

    Parameters
    ----------
    results : dict
        A results file's content for the network.
    final_runs : list of dict
        Final runs of the same network, each a result of `read_final_run`.

    Returns
    -------
    list of str
        The lines of one section: a row per final run, giving its lowest loss
        and epochs beside those of the new runs from the same learning rate
        and seed, one column per patience; then a row of means.
    """
    name = network_title(results)

    # The patience values among the new runs, each of which gets a column.
    patiences = sorted({r["patience"] for r in finished(results)})

    lines = [
        f"## {name}: the final runs beside runs with a longer patience",
        "",
        "The final runs are those whose scores are in `docs/results.md`. They are listed",
        "here from their saved records and were not trained again. The runs with a longer",
        "patience were made for this comparison only and were not scored on the test years.",
        "Each cell gives a run's lowest early-stopping loss, and in brackets the epochs run.",
        "",
        "| Learning rate | Seed | Final run | Its patience | "
        + " | ".join(f"New run, patience {p}" for p in patiences)
        + " |",
        "|---|---|---|---|" + "---|" * len(patiences),
    ]

    # The losses of each column, collected for the row of means.
    final_losses = []
    new_losses: dict[int, list[float]] = {p: [] for p in patiences}

    for final in sorted(final_runs, key=lambda run: run["seed"]):
        losses = final["val_losses"]
        final_losses.append(min(losses))

        cells = []
        for p in patiences:
            # The new run from the same learning rate and seed with this patience.
            match = [
                r
                for r in finished(results)
                if (r["lr"], r["seed"], r["patience"]) == (final["lr"], final["seed"], p)
            ]
            if match:
                cells.append(f"{match[0]['best_val']:.2f} ({match[0]['epochs']})")
                new_losses[p].append(match[0]["best_val"])
            else:
                cells.append("–")

        lines.append(
            f"| {format_lr(final['lr'])} | {final['seed']} | {min(losses):.2f} ({len(losses)}) "
            f"| {final['patience']} | " + " | ".join(cells) + " |"
        )

    def summary(values: list[float]) -> str:
        """Write a column's mean and standard deviation over the seeds."""
        if not values:
            return "–"
        mean, sd = mean_and_sd(values)
        return f"{mean:.2f}" if sd is None else f"{mean:.2f} (SD {sd:.2f})"

    lines.append(
        f"| Mean over the seeds | | {summary(final_losses)} | | "
        + " | ".join(summary(new_losses[p]) for p in patiences)
        + " |"
    )

    return lines


def sweep_report(all_results: list[dict], final_runs: list[dict]) -> str:
    """Write the whole document from one or more results files.

    Parameters
    ----------
    all_results : list of dict
        The contents of the results files, one per network.
    final_runs : list of dict
        Final runs to set beside the new runs of the same network, each a
        result of `read_final_run`.

    Returns
    -------
    str
        The document's text.
    """
    first = all_results[0]
    max_epochs = span([r["max_epochs"] for results in all_results for r in results["runs"]])

    # The kinds of output among the networks: one sentence about the loss for each.
    kinds = sorted({results.get("kind", "mse") for results in all_results}, reverse=True)
    refs = first["references"]

    lines = [
        "# Comparing training settings on the early-stopping years",
        "",
        "Each network was trained at several settings, from several random seeds, until",
        f"early stopping ended the run (limit {max_epochs} epochs). Two settings vary: the",
        "learning rate, and early stopping's patience (the number of epochs in a row without",
        "a new lowest loss after which training ends).",
        *[LOSS_SENTENCE[kind] for kind in kinds],
        "The test years were not read. Produced by `scripts/settings_sweep.py`.",
        "",
        "For comparison, predictions that ignore the day's weather, on the same years:",
        "",
    ]
    if "mse" in kinds:
        lines += [
            "- the fitting years' mean map for the day's month: mean squared error "
            f"{refs['monthly_mean']:.2f} mm²",
            f"- one map, the mean of all fitting days: mean squared error "
            f"{refs['all_days_mean']:.2f} mm²",
        ]
    if "mae" in kinds:
        lines += [
            "- the fitting years' median map for the day's month: mean absolute error "
            f"{refs['monthly_median_mae']:.4f} mm/day",
            "- the fitting years' mean map for the day's month: mean absolute error "
            f"{refs['monthly_mean_mae']:.4f} mm/day",
        ]
    if "logmse" in kinds:
        lines += [
            "- the fitting years' mean of log(1 + rain) for the day's month: mean squared error "
            f"on that scale {refs['monthly_log_mse']:.4f}",
        ]
    if "bg" in kinds:
        lines += [
            "- the fitting years' mean map for the day's month: mean absolute error "
            f"{refs['monthly_mean_mae']:.3f} mm/day",
            "- one fixed Bernoulli-gamma distribution for each cell and calendar month, fitted "
            "to the fitting years by matching moments: negative log-likelihood "
            f"{refs['monthly_bg_nll']:.4f}",
        ]
    lines += [
        "",
        "The same seed does not give exactly the same run twice on the graphics card (see",
        "`docs/lr_sweep.md`). Two runs that share a seed and differ only in patience start",
        "from the same weights and see the days in the same order, but are not the same",
        "training up to the point where the shorter one stops.",
        "",
    ]

    for results in all_results:
        lines += settings_tables(results)
        lines.append("")

        # The longer runs cut off at a shorter patience, if there are any.
        replay = replay_table(results)
        if replay:
            lines += replay
            lines.append("")

        # This network's final runs, if any were given.
        finals = [run for run in final_runs if run["model"] == results["model"]]
        if finals:
            lines += final_runs_table(results, finals)
            lines.append("")

    # The machine and the code's version.
    commits = sorted({r["commit"] for results in all_results for r in results["runs"]})
    memory = [
        f"{network_title(results)} {max(r['peak_card_gb'] for r in finished(results)):.2f} GB"
        for results in all_results
        if finished(results) and finished(results)[0]["peak_card_gb"] is not None
    ]
    lines += [
        "## The machine",
        "",
        f"- Device: {first['device_name']}; PyTorch {first['torch_version']}",
        "- Peak card memory of one run: " + ", ".join(memory),
        "- Code at commit " + ", ".join(f"`{c}`" for c in commits),
        "",
    ]
    return "\n".join(lines)


def kept_section(document: str) -> str:
    r"""Find the part of an existing document that was written by hand.

    The tables are written by this script, but which settings were chosen from
    them, and why, is written by a person, under the heading in `KEPT_HEADING`
    at the end of the document. Writing the tables again must not lose it.

    Parameters
    ----------
    document : str
        The text of the document as it is now.

    Returns
    -------
    str
        Everything from the line that holds the heading to the end, or an
        empty string if the document has no such line.

    Examples
    --------
    >>> kept_section("# Tables\n\nnumbers\n\n## Settings chosen\n\nlr 1e-3\n")
    '## Settings chosen\n\nlr 1e-3\n'
    >>> kept_section("# Tables\n\nnumbers\n")
    ''
    """
    # Look for the heading on a line of its own.
    lines = document.splitlines(keepends=True)
    for position, line in enumerate(lines):
        if line.strip() == KEPT_HEADING:
            # Found: hand back this line and all that follow it.
            return "".join(lines[position:])

    return ""


def write_report(args: argparse.Namespace) -> None:
    """Read the results files, print the document and save it.

    A hand-written closing section of the document that is already there (see
    `kept_section`) is carried over to the new one.

    Parameters
    ----------
    args : argparse.Namespace
        The ``report`` step's options: ``results``, ``final_runs`` and ``out``.
    """
    # The comparison may still be running: wait for any run that is being saved.
    all_results = [read_results(path) for path in args.results]
    final_runs = [read_final_run(folder) for folder in args.final_runs]
    report = sweep_report(all_results, final_runs)

    # Carry over the hand-written section, after a blank line.
    kept = kept_section(args.out.read_text()) if args.out.exists() else ""
    if kept:
        report += "\n" + kept

    print(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report)
    print(f"saved to {args.out}")


def main() -> None:
    """Run the step named on the command line: ``run`` or ``report``."""
    parser = argparse.ArgumentParser(description="Compare training settings.")
    steps = parser.add_subparsers(dest="step", required=True)

    # The `run` step: train every combination and save the results.
    run = steps.add_parser("run", help="train every combination of settings")
    run.add_argument("--model", choices=sorted(DEFAULT_LR), required=True)
    run.add_argument(
        "--kind",
        choices=KINDS,
        default="mse",
        help="what the network outputs and its loss: one map trained with squared error (mse), "
        "absolute error (mae) or squared error on log(1 + rain) (logmse), or a Bernoulli-gamma "
        "distribution (bg)",
    )
    run.add_argument("--lrs", type=float, nargs="+", required=True, help="learning rates")
    run.add_argument("--patience", type=int, nargs="+", required=True, help="patience values")
    run.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    run.add_argument("--max-epochs", type=int, default=600)
    run.add_argument(
        "--device",
        default=default_device(),
        help="cuda or cpu (default: the graphics card if there is one, else the processor)",
    )
    run.add_argument(
        "--shared",
        action="store_true",
        help="record that other runs are training on the card at the same time",
    )
    run.add_argument(
        "--data-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/NZ_domain"
    )
    run.add_argument("--save", type=Path, required=True, help="results file (JSON)")
    run.set_defaults(action=run_sweep)

    # The `report` step: write the tables from results files.
    report = steps.add_parser("report", help="write the tables from results files")
    report.add_argument("--results", type=Path, nargs="+", required=True)
    report.add_argument("--final-runs", type=Path, nargs="*", default=[])
    report.add_argument("--out", type=Path, default=Path("docs/unet_sweep.md"))
    report.set_defaults(action=write_report)

    # Call the function of the chosen step.
    args = parser.parse_args()
    args.action(args)


# Run `main` only when this file is run as a program, not when it is imported.
if __name__ == "__main__":
    main()
