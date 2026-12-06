"""Compare learning rates for DeepESD on the early-stopping years.

The learning rate sets the size of each update to the weights. This script
trains DeepESD at several learning rates, each from several random seeds, and
records how low the loss on the early-stopping years (1979 to 1980) gets. Each
run goes on until early stopping ends it. The results are written as tables to
``docs/lr_sweep.md``, and the choice made from them is recorded in
``docs/design.md``.

Only the fitting years and the early-stopping years are read. Choosing a
setting is what the early-stopping years are for; the test years play no part.

After each run the script also checks whether the network has stopped
responding to its inputs (see `output_check`), and at the end it repeats one
run with the same seed to see whether the card gives the same result twice.

Usage:
    uv run python scripts/lr_sweep.py
"""

import argparse
import time
from pathlib import Path

import torch

from nzrain.climatology import fit_climatology
from nzrain.data import Period, load_training_split
from nzrain.models import DeepESD, predict_rain
from nzrain.runs import git_commit
from nzrain.train import TrainConfig, default_device, train

# The learning rates to compare, each 3 or so times the one before.
LEARNING_RATES = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]

# The random seeds to train each learning rate from.
SEEDS = [0, 1, 2]

# The most epochs a run may take. It is far more than any run needs, so that
# early stopping, not this limit, ends every run.
MAX_EPOCHS = 600

# Early stopping's patience: epochs in a row without a new lowest loss.
PATIENCE = 5

# The run that is repeated to test whether results are exactly repeatable:
# its learning rate, its seed, and how many times it is run in all.
REPEAT_LR, REPEAT_SEED, REPEAT_TIMES = 1e-3, 0, 3


def output_check(model: DeepESD, x: torch.Tensor) -> tuple[float, float]:
    """Check whether a trained DeepESD still responds to its inputs.

    Everything DeepESD knows about a day passes through one feature map: the
    output of its third convolution, after ReLU. ReLU replaces negative values
    by 0, and passes no gradient back where its output is 0. If that feature
    map is 0 everywhere, for every day, the dense layer receives nothing but
    zeros and the network gives the same map whatever the weather. No further
    training can repair it, because no gradient reaches the convolutions.

    Parameters
    ----------
    model : DeepESD
        A trained network.
    x : torch.Tensor, shape (T, 15, 16, 16)
        Scaled inputs for T days, on the same device as the network.

    Returns
    -------
    active_share : float
        The share of the third convolution's outputs (over all days and coarse
        grid points) that are above 0. 0.0 means the network is "dead".
    spread_between_days : float
        The standard deviation of the predicted rainfall over the days,
        averaged over the cells, in mm/day. 0.0 means the same map every day.
    """
    # Evaluation mode and no gradients: this only looks at the network.
    model.eval()
    with torch.no_grad():
        # Run the three convolutions by hand, as `DeepESD.forward` does, to get
        # hold of the feature map between the last convolution and the dense layer.
        h = torch.relu(model.conv_1(x))
        h = torch.relu(model.conv_2(h))
        h = torch.relu(model.conv_3(h))

        # The share of its values that are above 0.
        active_share = (h > 0).float().mean().item()

    # The network's rainfall maps for the same days: (T, H, W).
    rain = predict_rain(model, "mse", x, None, None)

    # At each cell, how much the prediction varies from day to day; then the
    # mean of that over the cells.
    spread_between_days = rain.std(dim=0).mean().item()

    return active_share, spread_between_days


def train_once(lr: float, seed: int, fit: Period, val: Period, device: str) -> dict:
    """Train DeepESD once and summarise the run.

    Parameters
    ----------
    lr : float
        The learning rate.
    seed : int
        The random seed, which sets the starting weights and the order of days.
    fit : Period
        The fitting years, with scaled inputs.
    val : Period
        The early-stopping years, with scaled inputs.
    device : str
        Where to train: ``"cuda"`` (the graphics card) or ``"cpu"``.

    Returns
    -------
    dict
        ``lr``, ``seed``, ``epochs`` (epochs run), ``best_epoch``, ``best_val``
        (the lowest early-stopping loss, mm squared), ``seconds``, and the two
        results of `output_check`: ``active_share`` and ``spread_between_days``.
    """
    # The seed fixes the network's random starting weights.
    torch.manual_seed(seed)
    model = DeepESD()

    # The run's settings. Only the learning rate and the seed vary between runs.
    cfg = TrainConfig(
        model="deepesd",
        kind="mse",
        lr=lr,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        seed=seed,
        device=device,
    )

    # Train, timing the whole run. DeepESD does not use the terrain.
    started = time.perf_counter()
    history = train(cfg, model, fit, val, None, None).history
    seconds = time.perf_counter() - started

    # The epoch with the lowest loss on the early-stopping years.
    best = min(history, key=lambda row: row["val_loss"])

    # Is the network still responding to its inputs? `train` left the best
    # epoch's weights in it, on the device.
    active_share, spread = output_check(model, val.x.to(cfg.device))

    return {
        "lr": lr,
        "seed": seed,
        "epochs": len(history),
        "best_epoch": best["epoch"],
        "best_val": best["val_loss"],
        "seconds": seconds,
        "active_share": active_share,
        "spread_between_days": spread,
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
        all fitting days).
    """
    # Climatology's single-value prediction for each early-stopping day.
    clim = fit_climatology(fit.y, fit.months)
    monthly = ((clim.mean(val.months) - val.y) ** 2).mean().item()

    # One fixed map: the mean over every fitting day.
    all_days = ((fit.y.mean(dim=0) - val.y) ** 2).mean().item()

    return {"monthly_mean": monthly, "all_days_mean": all_days}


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


def sweep_report(rows: list[dict], repeats: list[dict], references: dict, commit: str) -> str:
    """Write the results as a Markdown document.

    Parameters
    ----------
    rows : list of dict
        One result of `train_once` per run of the comparison.
    repeats : list of dict
        The results of the repeated run: same learning rate, same seed.
    references : dict
        The result of `reference_losses`.
    commit : str
        The Git commit of the code that was run.

    Returns
    -------
    str
        The document's text.
    """
    # The learning rates and seeds that were run, in order.
    rates = sorted({r["lr"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})

    lines = [
        "# DeepESD: comparing learning rates",
        "",
        "DeepESD trained at each learning rate from each seed, until early stopping ended",
        f"the run (patience {PATIENCE}, limit {MAX_EPOCHS} epochs). Every number is the mean",
        "squared error on the early-stopping years, 1979 to 1980, in mm². The test years",
        "were not read. Produced by `scripts/lr_sweep.py`; the choice made from this table",
        "is recorded in `docs/design.md`.",
        "",
        "## Lowest early-stopping loss of each run",
        "",
        "| Learning rate | " + " | ".join(f"Seed {s}" for s in seeds) + " | Epochs run | Seconds |",
        "|---|" + "---|" * (len(seeds) + 2),
    ]

    for lr in rates:
        # This learning rate's runs, in seed order.
        runs = sorted((r for r in rows if r["lr"] == lr), key=lambda r: r["seed"])

        # The range of epochs and of seconds over its runs.
        epochs = [r["epochs"] for r in runs]
        seconds = [r["seconds"] for r in runs]
        lines.append(
            f"| {format_lr(lr)} | "
            + " | ".join(f"{r['best_val']:.2f}" for r in runs)
            + f" | {min(epochs)} to {max(epochs)} | {min(seconds):.0f} to {max(seconds):.0f} |"
        )

    lines += [
        "",
        "For comparison, two predictions that ignore the day's weather, on the same years:",
        "",
        f"- the fitting years' mean map for the day's month: {references['monthly_mean']:.2f}",
        f"- one map, the mean of all fitting days: {references['all_days_mean']:.2f}",
        "",
        "## Runs that stopped responding to their inputs",
        "",
        "Everything DeepESD knows about a day passes through one feature map, the output of",
        "its third convolution after ReLU. The table gives, for each run's final network,",
        "the share of that feature map's values that are above zero over all early-stopping",
        "days, and how much the predicted rainfall varies from day to day (the standard",
        "deviation over days, averaged over cells).",
        "",
        "| Learning rate | Seed | Lowest loss | Best epoch | Share above zero | Spread (mm) |",
        "|---|---|---|---|---|---|",
    ]

    for r in sorted(rows, key=lambda r: (r["lr"], r["seed"])):
        lines.append(
            f"| {format_lr(r['lr'])} | {r['seed']} | {r['best_val']:.2f} | {r['best_epoch']} "
            f"| {r['active_share']:.3f} | {r['spread_between_days']:.2f} |"
        )

    # The runs whose feature map is zero everywhere.
    dead = [r for r in rows if r["active_share"] == 0.0]
    lines.append("")
    if dead:
        # Their losses, as one number if they agree to two decimal places.
        low, high = (
            f"{min(r['best_val'] for r in dead):.2f}",
            f"{max(r['best_val'] for r in dead):.2f}",
        )
        losses = low if low == high else f"{low} to {high}"
        all_days = references["all_days_mean"]
        lines += [
            f"In {len(dead)} of the {len(rows)} runs the feature map is zero for every day and",
            "grid point. Those networks give the same map every day (spread 0.00), and their",
            f"loss is {losses}, against {all_days:.2f} for the mean map of all fitting days.",
            "ReLU passes no gradient where its output is zero, so further training cannot",
            "repair them.",
        ]
    else:
        lines.append("In this set of runs no network's feature map was zero everywhere.")

    # The repeated run: are results exactly repeatable on this device?
    values = ", ".join(f"{r['best_val']:.2f} ({r['epochs']} epochs)" for r in repeats)
    same = len({(r["best_val"], r["epochs"]) for r in repeats}) == 1
    lines += [
        "",
        "## The same seed, run again",
        "",
        f"Learning rate {format_lr(repeats[0]['lr'])}, seed {repeats[0]['seed']}, "
        f"run {len(repeats)} times with identical settings: {values}.",
        "",
    ]
    if same:
        lines.append("The runs agreed exactly this time.")
    else:
        lines += [
            "The same seed did not give the same result. PyTorch does not promise identical",
            "results from run to run on a graphics card, because some of its routines there",
            "are not deterministic; which routine is responsible was not looked into here.",
            "The runs end at different epochs with different losses, so a difference of this",
            "size between two runs is not evidence that one setting is better than another.",
        ]

    lines += ["", f"Code at commit `{commit}`.", ""]
    return "\n".join(lines)


def main() -> None:
    """Run the comparison, print the tables and save them."""
    parser = argparse.ArgumentParser(description="Compare learning rates for DeepESD.")
    parser.add_argument(
        "--data-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/NZ_domain"
    )
    parser.add_argument("--out", type=Path, default=Path("docs/lr_sweep.md"))
    parser.add_argument(
        "--device",
        default=default_device(),
        help="cuda or cpu (default: the graphics card if there is one, else the processor)",
    )
    args = parser.parse_args()

    # Note the code's version now, before the long run, for the record.
    commit = git_commit()

    # Load the fitting and early-stopping years (scaled).
    fit, val, _ = load_training_split(args.data_dir)

    # The comparison: every learning rate from every seed.
    rows = []
    for lr in LEARNING_RATES:
        for seed in SEEDS:
            rows.append(train_once(lr, seed, fit, val, args.device))
            print(f"RUN {rows[-1]}")

    # The repeat test. The comparison has already run this setting once; run it
    # again until there are `REPEAT_TIMES` results.
    repeats = [r for r in rows if r["lr"] == REPEAT_LR and r["seed"] == REPEAT_SEED]
    while len(repeats) < REPEAT_TIMES:
        repeats.append(train_once(REPEAT_LR, REPEAT_SEED, fit, val, args.device))
        print(f"REPEAT {repeats[-1]}")

    # Write the document, show it and save it.
    report = sweep_report(rows, repeats, reference_losses(fit, val), commit)
    print(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report)
    print(f"saved to {args.out}")


# Run `main` only when this file is run as a program, not when it is imported.
if __name__ == "__main__":
    main()
