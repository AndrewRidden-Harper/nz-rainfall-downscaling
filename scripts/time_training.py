"""Time one epoch of training on the processor and on the graphics card.

The script runs the real training loop on the benchmark data on each device,
for each batch size asked for, and writes the results as a table to
``docs/timing.md``. See `nzrain.timing.time_training` for what is timed.

Run it when the machine is otherwise idle: other work on the processor makes
its times longer and the comparison unfair.

Usage:
    uv run python scripts/time_training.py
    uv run python scripts/time_training.py --batch-sizes 32 256 --epochs 3
    uv run python scripts/time_training.py --model unet --append
"""

import argparse
from pathlib import Path

import torch

from nzrain.data import load_static, load_training_split
from nzrain.models import build_model
from nzrain.runs import git_commit
from nzrain.timing import time_training, timing_report
from nzrain.train import DEFAULT_LR, TrainConfig


def parse_args() -> argparse.Namespace:
    """Read the command-line options.

    Returns
    -------
    argparse.Namespace
        The options: ``model``, ``batch_sizes``, ``epochs``, ``data_dir``,
        ``out`` and ``append``.
    """
    parser = argparse.ArgumentParser(description="Time training on the processor and the card.")
    parser.add_argument("--model", choices=sorted(DEFAULT_LR), default="deepesd")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 256])
    parser.add_argument("--epochs", type=int, default=3, help="epochs to time, after one warm-up")
    parser.add_argument(
        "--data-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/NZ_domain"
    )
    parser.add_argument("--out", type=Path, default=Path("docs/timing.md"))
    parser.add_argument(
        "--append",
        action="store_true",
        help="add this report below what the output file already holds, in place of replacing it",
    )
    return parser.parse_args()


def main() -> None:
    """Time each device and batch size, print the table and save it."""
    args = parse_args()

    # Load the fitting and early-stopping years (scaled), and the terrain.
    fit, val, _ = load_training_split(args.data_dir)
    terrain, terrain64, _ = load_static(args.data_dir)

    # The devices to time: always the processor, and the card if there is one.
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

    results = []
    for batch_size in args.batch_sizes:
        for device in devices:
            # The settings to time. The learning rate does not affect the time
            # of an epoch, so the network's usual one is used.
            cfg = TrainConfig(
                model=args.model, kind="mse", lr=DEFAULT_LR[args.model], batch_size=batch_size
            )

            # Time it. `build_model` is called inside, to make a fresh network.
            print(f"timing {args.model} on {device}, batch size {batch_size} ...")
            result = time_training(
                cfg,
                lambda: build_model(args.model),
                fit,
                val,
                device=device,
                n_epochs=args.epochs,
                terrain=terrain,
                terrain64=terrain64,
            )
            results.append(result)

    # Turn the results into the Markdown document, show it and save it.
    report = timing_report(results, args.model, git_commit())
    print(report)

    # With --append, keep the document that is already there (another network's
    # report, with its own record of the machine and the code) and put this
    # report below it.
    if args.append and args.out.exists():
        report = args.out.read_text().rstrip("\n") + "\n\n" + report

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report)
    print(f"saved to {args.out}")


# Run `main` only when this file is run as a program, not when it is imported.
if __name__ == "__main__":
    main()
