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
  comparison can be picked up where it stopped.
- ``report`` reads results files and writes the tables to a Markdown document.

Only the fitting years (1961 to 1978) and the early-stopping years (1979 to
1980) are read. Choosing settings is what the early-stopping years are for;
the test years play no part.

Usage:
    uv run python scripts/settings_sweep.py run --model unet \
        --lrs 3e-4 1e-3 3e-3 --patience 5 15 --save runs/sweeps/unet.json
    uv run python scripts/settings_sweep.py run --model deepesd \
        --lrs 3e-4 --patience 15 --save runs/sweeps/deepesd_patience15.json
    uv run python scripts/settings_sweep.py report \
        --results runs/sweeps/unet.json runs/sweeps/deepesd_patience15.json \
        --final-runs runs/deepesd-mse-seed0 runs/deepesd-mse-seed1 runs/deepesd-mse-seed2
"""

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from nzrain.climatology import fit_climatology
from nzrain.data import Period, load_static, load_training_split
from nzrain.evaluate import predict_period
from nzrain.models import build_model
from nzrain.runs import git_commit
from nzrain.train import DEFAULT_LR, TrainConfig, train

# A run is called dead when its predicted rainfall varies by less than this from
# day to day (the standard deviation over days, averaged over cells, in mm).
# Such a network gives the same map whatever the weather.
DEAD_SPREAD = 0.01

# Plain names for the networks, for headings.
MODEL_NAMES = {"deepesd": "DeepESD", "unet": "U-Net"}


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
    without beating 4.0) and never reaches the 3.0 of epoch 5. A patience of 3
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
        The settings (``model``, ``lr``, ``patience``, ``seed``,
        ``max_epochs``); the outcome (``epochs`` run, ``best_epoch``,
        ``best_val``: the lowest early-stopping loss in mm squared,
        ``seconds`` for the whole run, ``peak_card_gb``); the check for a dead
        network (``spread_between_days``, in mm); and the record of every epoch
        (``val_losses``, ``fit_losses``, ``epoch_seconds``).
    """
    # The seed fixes the network's random starting weights.
    torch.manual_seed(seed)
    model = build_model(model_name)

    # The run's settings.
    cfg = TrainConfig(
        model=model_name,
        kind="mse",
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

    # Train, timing the whole run.
    started = time.perf_counter()
    history = train(cfg, model, fit, val, terrain, terrain64).history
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
    rain, _ = predict_period(model, "mse", val.to(device), terrain.to(device), terrain64.to(device))
    spread = rain.std(dim=0).mean().item()

    return {
        "model": model_name,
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
        all fitting days).
    """
    # Climatology's single-value prediction for each early-stopping day.
    clim = fit_climatology(fit.y, fit.months)
    monthly = ((clim.mean(val.months) - val.y) ** 2).mean().item()

    # One fixed map: the mean over every fitting day.
    all_days = ((fit.y.mean(dim=0) - val.y) ** 2).mean().item()

    return {"monthly_mean": monthly, "all_days_mean": all_days}


def run_sweep(args: argparse.Namespace) -> None:
    """Train every combination asked for and save each run as it finishes.

    Parameters
    ----------
    args : argparse.Namespace
        The ``run`` step's options: ``model``, ``lrs``, ``patience``, ``seeds``,
        ``max_epochs``, ``device``, ``data_dir`` and ``save``.
    """
    # Note the code's version now, before the long run, for the record.
    commit = git_commit()

    # Load the fitting and early-stopping years (scaled), and the terrain.
    fit, val, _ = load_training_split(args.data_dir)
    terrain, terrain64, _ = load_static(args.data_dir)

    # Start from the results file if there is one, so that finished runs are kept.
    if args.save.exists():
        results = json.loads(args.save.read_text())
    else:
        results = {"model": args.model, "runs": []}

    # Facts about this session that are the same for all of its runs.
    results["references"] = reference_losses(fit, val)
    results["torch_version"] = torch.__version__
    results["device_name"] = (
        torch.cuda.get_device_name(0) if torch.device(args.device).type == "cuda" else "processor"
    )

    # The settings of the runs already in the file.
    done = {(r["lr"], r["patience"], r["seed"]) for r in results["runs"]}

    for lr in args.lrs:
        for patience in args.patience:
            for seed in args.seeds:
                # Skip a run that an earlier session already finished.
                if (lr, patience, seed) in done:
                    print(f"SKIP lr {lr} patience {patience} seed {seed}: already in {args.save}")
                    continue

                run = train_once(
                    args.model,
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
                run["commit"] = commit
                results["runs"].append(run)

                # A one-line summary, without the long per-epoch lists.
                summary = {k: v for k, v in run.items() if not isinstance(v, list)}
                print(f"RUN {summary}")

                # Save after every run, so that an interruption loses one run at most.
                args.save.parent.mkdir(parents=True, exist_ok=True)
                args.save.write_text(json.dumps(results, indent=1))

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


def settings_tables(results: dict) -> list[str]:
    """Write one network's comparison as Markdown tables.

    Parameters
    ----------
    results : dict
        A results file's content: the network's name under ``model``, the runs
        under ``runs`` and the reference losses under ``references``.

    Returns
    -------
    list of str
        The lines of three sections: the lowest loss by setting, every run on
        its own row, and (if any run had a patience above 5) the same runs cut
        off where a patience of 5 would have stopped them.
    """
    runs = results["runs"]
    name = MODEL_NAMES[results["model"]]

    # The settings and seeds that were run, in order.
    settings = sorted({(r["lr"], r["patience"]) for r in runs})
    seeds = sorted({r["seed"] for r in runs})

    lines = [
        f"## {name}: lowest early-stopping loss by setting",
        "",
        "| Learning rate | Patience | "
        + " | ".join(f"Seed {s}" for s in seeds)
        + " | Mean | Epochs run | Minutes per run | Dead runs |",
        "|---|---|" + "---|" * (len(seeds) + 4),
    ]

    for lr, patience in settings:
        # This setting's runs, in seed order.
        group = sorted(
            (r for r in runs if (r["lr"], r["patience"]) == (lr, patience)),
            key=lambda r: r["seed"],
        )

        # How many of them give the same map every day.
        dead = sum(r["spread_between_days"] < DEAD_SPREAD for r in group)

        # The mean over the seeds means something only if no run died.
        mean = "–" if dead else f"{sum(r['best_val'] for r in group) / len(group):.2f}"

        lines.append(
            f"| {format_lr(lr)} | {patience} | "
            + " | ".join(f"{r['best_val']:.2f}" for r in group)
            + f" | {mean} | {span([r['epochs'] for r in group])} "
            + f"| {span([r['seconds'] / 60 for r in group], digits=1)} | {dead} of {len(group)} |"
        )

    lines += [
        "",
        f"## {name}: every run",
        "",
        "The spread is how much a run's predicted rainfall varies from day to day: the",
        "standard deviation over the early-stopping days, averaged over the cells. A spread",
        "of 0 would mean the same map every day.",
        "",
        "| Learning rate | Patience | Seed | Lowest loss | Best epoch | Epochs run | Seconds "
        "| Seconds per epoch | Spread (mm) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for r in sorted(runs, key=lambda r: (r["lr"], r["patience"], r["seed"])):
        lines.append(
            f"| {format_lr(r['lr'])} | {r['patience']} | {r['seed']} | {r['best_val']:.2f} "
            f"| {r['best_epoch']} | {r['epochs']} | {r['seconds']:.0f} "
            f"| {r['seconds'] / r['epochs']:.2f} | {r['spread_between_days']:.2f} |"
        )

    # The runs with a longer patience also show what a patience of 5 would have
    # done with exactly the same training.
    long_runs = [r for r in runs if r["patience"] > 5]
    if long_runs:
        lines += [
            "",
            f"## {name}: the longer runs, cut off at a patience of 5",
            "",
            "Early stopping looks only at the list of losses, one per epoch. So each run with",
            "a longer patience also shows what a patience of 5 would have done with exactly",
            "the same training: its list of losses is read from the start and cut off where",
            "5 epochs in a row had passed without a new lowest loss. The last column is how",
            "much lower the loss got by waiting longer.",
            "",
            "| Learning rate | Seed | Patience | Lowest loss | Epochs run "
            "| Cut off at 5: lowest loss | Cut off at 5: epochs | Gained by waiting |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in sorted(long_runs, key=lambda r: (r["lr"], r["patience"], r["seed"])):
            cut = replay_patience(r["val_losses"], patience=5)
            lines.append(
                f"| {format_lr(r['lr'])} | {r['seed']} | {r['patience']} | {r['best_val']:.2f} "
                f"| {r['epochs']} | {cut['best_val']:.2f} | {cut['epochs']} "
                f"| {cut['best_val'] - r['best_val']:.2f} |"
            )

    return lines


def final_runs_table(results: dict, final_runs: list[Path]) -> list[str]:
    """Set a network's new runs beside its final runs of the same seeds.

    Parameters
    ----------
    results : dict
        A results file's content for the network.
    final_runs : list of pathlib.Path
        Folders of final runs of the same network, each with ``config.json``
        and ``history.csv``.

    Returns
    -------
    list of str
        The lines of one section: a row for each final run whose learning rate
        and seed also appear among the new runs.
    """
    name = MODEL_NAMES[results["model"]]
    lines = [
        f"## {name}: the final runs beside runs with a longer patience",
        "",
        "The final runs are those whose scores are in `docs/results.md`. They are listed",
        "here from their saved records and were not trained again. The runs with a longer",
        "patience were made for this comparison only and were not scored on the test years.",
        "",
        "| Learning rate | Seed | Final run: patience | Final run: lowest loss "
        "| Final run: epochs | New run: patience | New run: lowest loss | New run: epochs |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for folder in sorted(final_runs):
        # The final run's settings and its loss after each epoch.
        config = json.loads((folder / "config.json").read_text())
        with (folder / "history.csv").open() as f:
            losses = [float(row["val_loss"]) for row in csv.DictReader(f)]

        # The new runs from the same learning rate and seed.
        for r in sorted(results["runs"], key=lambda r: r["patience"]):
            if (r["lr"], r["seed"]) == (config["lr"], config["seed"]):
                lines.append(
                    f"| {format_lr(config['lr'])} | {config['seed']} | {config['patience']} "
                    f"| {min(losses):.2f} | {len(losses)} | {r['patience']} "
                    f"| {r['best_val']:.2f} | {r['epochs']} |"
                )

    return lines


def sweep_report(all_results: list[dict], final_runs: list[Path]) -> str:
    """Write the whole document from one or more results files.

    Parameters
    ----------
    all_results : list of dict
        The contents of the results files, one per network.
    final_runs : list of pathlib.Path
        Folders of final runs to set beside the new runs of the same network.

    Returns
    -------
    str
        The document's text.
    """
    first = all_results[0]
    max_epochs = span([r["max_epochs"] for results in all_results for r in results["runs"]])

    lines = [
        "# Comparing training settings on the early-stopping years",
        "",
        "Each network was trained at several settings, from several random seeds, until",
        f"early stopping ended the run (limit {max_epochs} epochs). Two settings vary: the",
        "learning rate, and early stopping's patience (the number of epochs in a row without",
        "a new lowest loss after which training ends). Every loss is the mean squared error",
        "on the early-stopping years, 1979 to 1980, in mm², computed on the network's raw",
        "outputs. The test years were not read. Produced by `scripts/settings_sweep.py`.",
        "",
        "For comparison, two predictions that ignore the day's weather, on the same years:",
        "",
        "- the fitting years' mean map for the day's month: "
        f"{first['references']['monthly_mean']:.2f}",
        f"- one map, the mean of all fitting days: {first['references']['all_days_mean']:.2f}",
        "",
        "The same seed does not give exactly the same run twice on the graphics card (see",
        "`docs/lr_sweep.md`), so two runs that share a seed and differ only in patience are",
        "not the same training up to the point where the shorter one stops.",
        "",
    ]

    for results in all_results:
        lines += settings_tables(results)
        lines.append("")

        # This network's final runs, if any were given.
        folders = [
            folder
            for folder in final_runs
            if json.loads((folder / "config.json").read_text())["model"] == results["model"]
        ]
        if folders:
            lines += final_runs_table(results, folders)
            lines.append("")

    # The machine and the code's version.
    commits = sorted({r["commit"] for results in all_results for r in results["runs"]})
    memory = [
        f"{MODEL_NAMES[results['model']]} {max(r['peak_card_gb'] for r in results['runs']):.2f} GB"
        for results in all_results
        if results["runs"][0]["peak_card_gb"] is not None
    ]
    lines += [
        "## The machine",
        "",
        f"- Device: {first['device_name']}; PyTorch {first['torch_version']}",
        "- Peak card memory during a run: " + ", ".join(memory),
        "- Code at commit " + ", ".join(f"`{c}`" for c in commits),
        "",
    ]
    return "\n".join(lines)


def write_report(args: argparse.Namespace) -> None:
    """Read the results files, print the document and save it.

    Parameters
    ----------
    args : argparse.Namespace
        The ``report`` step's options: ``results``, ``final_runs`` and ``out``.
    """
    all_results = [json.loads(path.read_text()) for path in args.results]
    report = sweep_report(all_results, args.final_runs)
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
    run.add_argument("--lrs", type=float, nargs="+", required=True, help="learning rates")
    run.add_argument("--patience", type=int, nargs="+", required=True, help="patience values")
    run.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    run.add_argument("--max-epochs", type=int, default=600)
    run.add_argument("--device", default="cuda")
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
