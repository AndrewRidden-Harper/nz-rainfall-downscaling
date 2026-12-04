"""Check with real fields that the U-Net reads the inputs at the right places.

The U-Net moves its features from the 16 x 16 input grid onto a 32 x 32 grid
over the rainfall area, using the two grids' coordinates
(`nzrain.models.target_sampling_grid`). The unit tests show that the arithmetic
does what the coordinates say. This script asks a different question of the
data itself: is that where the weather actually lines up?

It uses two fields that are physically tied to each other: the coarse 850 hPa
temperature among the inputs, and the daily maximum temperature that the files
hold on the fine grid beside the rainfall. At each of the 32 x 32 points it
correlates, over time, the day-to-day change of the coarse temperature read off
at that point with the day-to-day change of the fine temperature averaged over
the point's 4 x 4 block of cells. If the points are in the right places, the
correlation should be highest as they are and fall when all of them are moved.
The script moves them by up to two input cells each way, and also tries two
wrong mappings: the whole input grid stretched over the target area, and north
and south swapped.

Only the first two fitting years (1961 and 1962) are read, on the processor.
The table is written to ``docs/unet_alignment.md``.

Usage:
    uv run python scripts/check_alignment.py
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import xarray as xr

from nzrain.data import FILES
from nzrain.models import UNet, resample_to_target
from nzrain.runs import git_commit

# The number of days read: 1961 and 1962. The files' calendar has no 29
# February, so every year has 365 days.
N_DAYS = 730

# How far the sampling points are moved, in input cells (2 degrees each).
SHIFTS = (-2, -1, 0, 1, 2)


def load_fields(data_dir: Path) -> tuple[torch.Tensor, np.ndarray]:
    """Read the two temperature fields for the first two fitting years.

    Parameters
    ----------
    data_dir : pathlib.Path
        The unpacked ``NZ_domain`` folder.

    Returns
    -------
    coarse : torch.Tensor, shape (730, 1, 16, 16)
        The 850 hPa temperature on the input grid (K), with a channel axis so
        that it can be resampled like a feature map.
    fine : numpy.ndarray, shape (730, 32, 32)
        The daily maximum temperature (K), averaged over each 4 x 4 block of
        fine cells: one value per point of the U-Net's 32 x 32 grid.
    """
    inputs_file, target_file = FILES["train"]

    # The coarse temperature of the first 730 days: (730, 16, 16), then a
    # channel axis added with `[:, None]`.
    inputs = xr.open_dataset(Path(data_dir) / inputs_file)
    coarse = torch.from_numpy(inputs["t_850"].isel(time=slice(0, N_DAYS)).values.astype("float32"))
    coarse = coarse[:, None]

    # The fine temperature of the same days: (730, 128, 128).
    target = xr.open_dataset(Path(data_dir) / target_file)
    fine = target["tasmax"].isel(time=slice(0, N_DAYS)).values.astype("float32")

    # Average each 4 x 4 block: split both grid axes into 32 groups of 4, then
    # take the mean over the two axes of length 4. Result: (730, 32, 32).
    fine = fine.reshape(N_DAYS, 32, 4, 32, 4).mean(axis=(2, 4))

    return coarse, fine


def mean_time_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Correlate the day-to-day changes of two fields at each point, and average.

    Parameters
    ----------
    a : numpy.ndarray, shape (T, H, W)
        One field on T days.
    b : numpy.ndarray, shape (T, H, W)
        Another field on the same days and points.

    Returns
    -------
    float
        The mean over the H x W points of the correlation, over time, between
        the two fields' changes from each day to the next.

    Notes
    -----
    Day-to-day changes are used, and not the values themselves, to remove the
    seasons: summer is warm at every height and place, which would give a high
    correlation whatever the mapping.

    Examples
    --------
    A field against twice itself: the changes rise and fall together, so the
    correlation is 1 at every point.

    >>> rng = np.random.default_rng(0)
    >>> field = rng.normal(size=(50, 2, 2))
    >>> round(mean_time_correlation(field, 2 * field), 6)
    1.0
    """
    # The change from each day to the next: (T - 1, H, W).
    da = np.diff(a, axis=0)
    db = np.diff(b, axis=0)

    # Remove each point's mean change, so that the sums below are covariances.
    da = da - da.mean(axis=0)
    db = db - db.mean(axis=0)

    # The correlation at each point: the sum over time of the products, divided
    # by the square root of the product of the two sums of squares. (H, W).
    corr = (da * db).sum(axis=0) / np.sqrt((da**2).sum(axis=0) * (db**2).sum(axis=0))

    return float(corr.mean())


def mean_pattern_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Correlate two fields' maps on each day, and average over the days.

    Parameters
    ----------
    a : numpy.ndarray, shape (T, H, W)
        One field on T days.
    b : numpy.ndarray, shape (T, H, W)
        Another field on the same days and points.

    Returns
    -------
    float
        The mean over the T days of the correlation, over the H x W points,
        between the two maps of that day.
    """
    # Remove each day's mean over the map.
    a = a - a.mean(axis=(1, 2), keepdims=True)
    b = b - b.mean(axis=(1, 2), keepdims=True)

    # The correlation of each day's two maps: (T,).
    corr = (a * b).sum(axis=(1, 2)) / np.sqrt((a**2).sum(axis=(1, 2)) * (b**2).sum(axis=(1, 2)))

    return float(corr.mean())


def read_shifted(coarse: torch.Tensor, grid: torch.Tensor, north: int, east: int) -> np.ndarray:
    """Read a coarse field at the U-Net's points, all moved by whole input cells.

    Parameters
    ----------
    coarse : torch.Tensor, shape (T, 1, 16, 16)
        A field on the input grid.
    grid : torch.Tensor, shape (32, 32, 2)
        The U-Net's sampling grid: each point's (x, y) on the input grid, on a
        scale from -1 (first cell centre) to +1 (last cell centre).
    north : int
        How many input cells to move every point north (negative: south).
    east : int
        How many input cells to move every point east (negative: west).

    Returns
    -------
    numpy.ndarray, shape (T, 32, 32)
        The field read off at the moved points.
    """
    # One input cell on the grid's scale: the 15 steps between the 16 cell
    # centres span the 2 units from -1 to +1.
    cell = 2.0 / 15.0

    # Move every point. The last axis holds (x, y): x runs east, y runs north.
    moved = grid.clone()
    moved[..., 0] += east * cell
    moved[..., 1] += north * cell

    # Read the field at the moved points, and drop the channel axis.
    return resample_to_target(coarse, moved)[:, 0].numpy()


def report(table: dict, stretched: float, flipped: float, patterns: dict, commit: str) -> str:
    """Write the results as a short Markdown document.

    Parameters
    ----------
    table : dict
        The mean correlation in time for each move of the points, keyed by
        (cells north, cells east).
    stretched : float
        The same for the whole input grid stretched over the target area.
    flipped : float
        The same for the points as built, with north and south swapped.
    patterns : dict
        The mean single-day pattern correlation on 1961 for ``"as_built"`` and
        ``"stretched"``.
    commit : str
        The Git commit of the code that made the table.

    Returns
    -------
    str
        The document's text.
    """
    # The two single-day pattern correlations, under short names for the text below.
    as_built, wrong = patterns["as_built"], patterns["stretched"]

    # The one-cell moves: the eight neighbours of "no move".
    neighbours = [table[n, e] for n in (-1, 0, 1) for e in (-1, 0, 1) if (n, e) != (0, 0)]

    lines = [
        "# Does the U-Net read the inputs at the right places?",
        "",
        "The U-Net reads its features off the 16 × 16 input grid at the points of a 32 × 32",
        "grid over the rainfall area, placed by the two grids' coordinates. This check uses",
        "real fields to ask whether those are the places where the weather lines up. At each",
        "of the 32 × 32 points it correlates, over 1961 and 1962, the day-to-day change of the",
        "coarse 850 hPa temperature read off at that point with the day-to-day change of the",
        "fine grid's daily maximum temperature averaged over the point's 4 × 4 block of cells.",
        "The number given is the mean of that correlation over the 1,024 points. Produced by",
        "`scripts/check_alignment.py`.",
        "",
        "## All points moved by whole input cells",
        "",
        "One input cell is 2°. Rows: cells moved north (negative: south). Columns: cells",
        "moved east (negative: west). The middle of the table is the grid as built.",
        "",
        "| Moved north \\ east | " + " | ".join(f"{e:+d}" for e in SHIFTS) + " |",
        "|---|" + "---|" * len(SHIFTS),
    ]

    # North at the top, as on a map.
    for n in reversed(SHIFTS):
        cells = []
        for e in SHIFTS:
            text = f"{table[n, e]:.3f}"
            # Mark the grid as built.
            cells.append(f"**{text}**" if (n, e) == (0, 0) else text)
        lines.append(f"| {n:+d} | " + " | ".join(cells) + " |")

    lines += [
        "",
        f"- The grid as built: {table[0, 0]:.3f}.",
        f"- The eight moves of one cell: {min(neighbours):.3f} to {max(neighbours):.3f}.",
        "- The whole input grid stretched over the target area (what a plain enlargement of",
        f"  16 × 16 to 128 × 128 would do): {stretched:.3f}.",
        f"- The grid as built with north and south swapped: {flipped:.3f}.",
        "",
        "## A check that does not work",
        "",
        "Comparing the two fields' maps on single days does not separate the right mapping",
        "from a wrong one. On 1961, the mean correlation between a day's map of coarse",
        "temperature and its map of fine temperature is",
        f"{as_built:.3f} for the grid as built and {wrong:.3f} for the whole input grid stretched",
        "over the target area: higher for the wrong mapping. The check above is made in time",
        "at each point for this reason.",
        "",
        "## What the check covers",
        "",
        "- It tests the placement of the 32 × 32 points. The two doublings that follow, to",
        "  64 × 64 and 128 × 128, are tested in `tests/test_models.py`.",
        "- The grids' coordinates are constants in `src/nzrain/data.py`. A test compares them",
        "  with the data files, but only on a machine that has the files: on the CI machine,",
        "  which has no data, that test is skipped.",
        "- Daily maximum temperature near the ground and temperature at 850 hPa are related",
        "  but are not the same quantity, so the correlations are well below 1 and the highest",
        "  need not be exactly at no move. Moves smaller than one input cell were not tried.",
        "",
        f"Code at commit `{commit}`.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """Run the check, print the document and save it."""
    parser = argparse.ArgumentParser(description="Check the U-Net's sampling grid on real fields.")
    parser.add_argument(
        "--data-dir", type=Path, default=Path.home() / "data/cordex-ml-bench/NZ_domain"
    )
    parser.add_argument("--out", type=Path, default=Path("docs/unet_alignment.md"))
    args = parser.parse_args()

    # The two temperature fields, and the sampling grid of a new U-Net. The
    # grid does not depend on the network's weights.
    coarse, fine = load_fields(args.data_dir)
    grid = UNet().grid

    # The correlation for every move of the points.
    table = {}
    for north in SHIFTS:
        for east in SHIFTS:
            table[north, east] = mean_time_correlation(
                read_shifted(coarse, grid, north, east), fine
            )

    # The grid as built: (730, 32, 32).
    as_built = read_shifted(coarse, grid, 0, 0)

    # A wrong mapping: the whole 16 x 16 grid enlarged to 32 x 32, as if both
    # grids covered the same area.
    stretched = F.interpolate(coarse, size=(32, 32), mode="bilinear", align_corners=True)
    stretched = stretched[:, 0].numpy()

    # Another: the grid as built with its rows reversed, so that the
    # southernmost row is compared with the northernmost block of cells.
    flipped = as_built[:, ::-1]

    # The single-day pattern correlations, on the first year only.
    patterns = {
        "as_built": mean_pattern_correlation(as_built[:365], fine[:365]),
        "stretched": mean_pattern_correlation(stretched[:365], fine[:365]),
    }

    text = report(
        table,
        mean_time_correlation(stretched, fine),
        mean_time_correlation(flipped, fine),
        patterns,
        git_commit(),
    )
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"saved to {args.out}")


# Run `main` only when this file is run as a program, not when it is imported.
if __name__ == "__main__":
    main()
