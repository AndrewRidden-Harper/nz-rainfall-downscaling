"""Time training on the processor and on the graphics card.

The question this answers: how much faster does the same training code run on
the card than on the processor? To keep the comparison fair, both are timed by
running the real training loop (`nzrain.train.train`) on the real data, with
the same settings, and only the device changed.

What is timed is one epoch: every update of the weights in one pass through the
fitting days, plus scoring the early-stopping years at the end of the pass. The
first epoch is run but not counted (see `time_training`).
"""

import dataclasses
import platform
from collections.abc import Callable
from pathlib import Path

import torch
from torch import nn

from nzrain.data import Period
from nzrain.train import TrainConfig, train


def processor_name() -> str:
    """Give the name of this machine's processor.

    Returns
    -------
    str
        The model name, such as ``"AMD Ryzen 7 9800X3D 8-Core Processor"``. If
        it cannot be found, a short description of the processor type instead.
    """
    # On Linux the processor describes itself in the text file /proc/cpuinfo,
    # one "key : value" line per fact.
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            # The line that starts with "model name" holds the name after the colon.
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()

    # Elsewhere (or if that line is missing) ask Python, which may only know
    # the processor's type, such as "x86_64".
    return platform.processor() or platform.machine()


def time_training(
    cfg: TrainConfig,
    model_fn: Callable[[], nn.Module],
    fit: Period,
    val: Period,
    device: str,
    n_epochs: int = 3,
    terrain: torch.Tensor | None = None,
    terrain64: torch.Tensor | None = None,
) -> dict:
    """Measure how long one epoch of training takes on one device.

    Parameters
    ----------
    cfg : TrainConfig
        The training settings to time, in particular the batch size. Its
        ``device``, ``max_epochs`` and ``patience`` are replaced for the timing
        run, on a copy: the object passed in is not changed.
    model_fn : callable
        Called with no arguments, it returns a new, untrained network. A fresh
        network is made for each timing run so that every run starts the same.
    fit : Period
        The fitting years, with scaled inputs.
    val : Period
        The early-stopping years, with scaled inputs.
    device : str
        Where to run: ``"cpu"`` for the processor or ``"cuda"`` for the card.
    n_epochs : int, default 3
        Number of epochs to time, after one warm-up epoch.
    terrain : torch.Tensor or None
        Terrain height, shape (1, 128, 128), for networks that use it.
    terrain64 : torch.Tensor or None
        Terrain height at half resolution, shape (1, 64, 64), likewise.

    Returns
    -------
    dict
        ``seconds_per_epoch`` (list of float, one per timed epoch),
        ``mean_seconds`` (their mean), ``device``, ``device_name`` (the
        processor's or the card's name), ``batch_size``, ``n_days`` (fitting
        days per epoch), ``threads`` (processor threads PyTorch may use),
        ``torch_version`` and ``peak_card_gb`` (the most card memory in use at
        any moment, in GB; ``None`` on the processor).

    Notes
    -----
    Why a warm-up epoch? The first epoch pays one-off costs that later epochs do
    not: the card's libraries are loaded and choose their fastest routines,
    and memory is reserved for the first time. Counting it would overstate the
    time of a long run, where it is one epoch among many.

    Why does the card need special care? PyTorch hands work to the card and
    moves on without waiting, so a stopwatch read straight away would stop
    before the work is done. The training loop therefore waits for the card to
    finish (``torch.cuda.synchronize``) before each reading of the clock.

    The data is moved to the device before the first epoch starts, so that move
    is not part of any epoch's time. The peak card memory includes the data
    held on the card (about 0.5 GB for the fitting years) as well as the
    network and its working memory.
    """
    # A copy of the settings with three changes for the timing run: the device
    # to time; one warm-up epoch plus the epochs to time; and a patience too
    # long for early stopping to cut the run short.
    timed_cfg = dataclasses.replace(
        cfg, device=device, max_epochs=n_epochs + 1, patience=n_epochs + 1
    )

    # A new network with random starting weights.
    model = model_fn()

    # True when timing the card.
    on_card = torch.device(device).type == "cuda"

    # PyTorch keeps a record of the most card memory used so far. Reset it, so
    # that the reading afterwards belongs to this run alone.
    if on_card:
        torch.cuda.reset_peak_memory_stats()

    # Run the real training loop. Its history has one row per epoch, and each
    # row's "seconds" is that epoch's time.
    history = train(timed_cfg, model, fit, val, terrain, terrain64).history

    # Drop the first row, the warm-up epoch, and keep the times of the rest.
    seconds = [row["seconds"] for row in history[1:]]

    return {
        "seconds_per_epoch": seconds,
        "mean_seconds": sum(seconds) / len(seconds),
        "device": device,
        # The card's name as PyTorch reports it, or the processor's name.
        "device_name": torch.cuda.get_device_name(0) if on_card else processor_name(),
        "batch_size": cfg.batch_size,
        "n_days": len(fit.x),
        # How many processor threads PyTorch may use for its arithmetic.
        "threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
        # Bytes to GB. On the processor there is no card memory to report.
        "peak_card_gb": torch.cuda.max_memory_allocated() / 1e9 if on_card else None,
    }


def timing_report(results: list[dict], model: str, commit: str) -> str:
    """Write the timing results as a short Markdown document.

    Parameters
    ----------
    results : list of dict
        One result of `time_training` per row of the table. To give a speed-up,
        the list needs a ``"cpu"`` and a ``"cuda"`` result with the same batch
        size.
    model : str
        The network's name, for the heading.
    commit : str
        The Git commit of the code that was timed, for the record.

    Returns
    -------
    str
        The document's text: what was timed, a table with one row per result,
        one speed-up for each batch size timed on both devices, and the machine.
    """
    # Any one result will do for the facts that are the same in all of them.
    first = results[0]

    # The number of epochs that were timed, for the description.
    n_epochs = len(first["seconds_per_epoch"])

    lines = [
        f"# Training time: processor and graphics card ({model})",
        "",
        f"One epoch is one pass through the {first['n_days']:,} fitting days, batch by batch,",
        "followed by scoring the early-stopping years. Each time below is the mean of",
        f"{n_epochs} epochs, after one warm-up epoch that is not counted. The data is already on",
        "the device when the clock starts. Produced by `scripts/time_training.py`.",
        "",
        "| Device | Batch size | Updates per epoch | Seconds per epoch | Peak card memory (GB) |",
        "|---|---|---|---|---|",
    ]

    for r in results:
        # Updates per epoch: the number of batches, rounding up for a last short batch.
        updates = -(-r["n_days"] // r["batch_size"])

        # The card's peak memory, or a dash on the processor.
        memory = "–" if r["peak_card_gb"] is None else f"{r['peak_card_gb']:.2f}"

        # A plain-words device label for the table.
        label = "Graphics card" if r["device"] == "cuda" else "Processor"

        lines.append(
            f"| {label} | {r['batch_size']} | {updates} | {r['mean_seconds']:.2f} | {memory} |"
        )

    # A speed-up for every batch size that was timed on both devices.
    lines.append("")
    for batch_size in sorted({r["batch_size"] for r in results}):
        # The results for this batch size, looked up by device.
        by_device = {r["device"]: r for r in results if r["batch_size"] == batch_size}
        if "cpu" in by_device and "cuda" in by_device:
            # How many times longer the processor takes than the card.
            ratio = by_device["cpu"]["mean_seconds"] / by_device["cuda"]["mean_seconds"]

            # Round to a whole number, or to one decimal place for small ratios.
            rounded = f"{ratio:.0f}" if ratio >= 10 else f"{ratio:.1f}"
            lines.append(
                f"- Batch size {batch_size}: the card is about {rounded} times faster "
                "than the processor."
            )

    # The machine and software, so that the numbers can be put in context.
    names = {r["device"]: r["device_name"] for r in results}
    lines += [
        "",
        "## The machine",
        "",
        f"- Processor: {names.get('cpu', 'not timed')}, {first['threads']} threads used by PyTorch",
        f"- Graphics card: {names.get('cuda', 'not timed')}",
        f"- PyTorch {first['torch_version']}; code at commit `{commit}`",
        "",
        "These are times on one machine for one small network. They are not a general",
        "statement about processors and graphics cards.",
        "",
    ]

    return "\n".join(lines)
