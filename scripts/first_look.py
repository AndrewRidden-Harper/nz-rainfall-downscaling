"""Print the facts about the data that the pipeline depends on.

Before writing any loading code, it pays to look at what is really in the files:
grid sizes, the calendar, units, missing values, and how large the rainfall
gets. This script prints those facts for every file. What it found is written up
in ``docs/data_notes.md``.

Usage: uv run python scripts/first_look.py ~/data/cordex-ml-bench/NZ_domain
"""

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

# The files to describe: a label for each, and its path inside the NZ_domain folder.
FILES = {
    "train predictors": "train/ESD_pseudo_reality/predictors/ACCESS-CM2_1961-1980.nc",
    "train target": "train/ESD_pseudo_reality/target/pr_tasmax_ACCESS-CM2_1961-1980.nc",
    "static": "train/ESD_pseudo_reality/predictors/Static_fields.nc",
    "test 1981-2000 predictors": "test/historical/predictors/perfect/ACCESS-CM2_1981-2000.nc",
    "test 1981-2000 target": "test/historical/target/pr_tasmax_ACCESS-CM2_1981-2000.nc",
    "test 2080-2099 predictors": "test/end_century/predictors/perfect/ACCESS-CM2_2080-2099.nc",
    "test 2080-2099 target": "test/end_century/target/pr_tasmax_ACCESS-CM2_2080-2099.nc",
}

# Decode dates with the cftime library, which handles calendars that NumPy's
# ordinary dates cannot (here, one with 29 February removed).
TIME_CODER = xr.coders.CFDatetimeCoder(use_cftime=True)


def describe(name: str, path: Path) -> xr.Dataset:
    """Print one file's dimensions, coordinates and variables.

    Parameters
    ----------
    name : str
        A label for the file, printed as a heading.
    path : pathlib.Path
        The netCDF file to describe.

    Returns
    -------
    xarray.Dataset
        The opened file, so that later checks can use it without reopening it.
    """
    # Open the file. Values are read from disk only when asked for.
    ds = xr.open_dataset(path, decode_times=TIME_CODER)

    # Heading, then the size of each dimension (days, latitudes, longitudes).
    print(f"\n=== {name}: {path.name}")
    print("  dims:", dict(ds.sizes))

    # The coordinates: what the dates and the grid cover.
    for c in ds.coords:
        v = ds[c].values
        if c == "time":
            # Which calendar the dates use.
            cal = ds["time"].values[0].calendar

            # The distinct gaps between neighbouring dates, in hours. A single
            # value of 24 means one field per day with no day missing.
            steps = np.unique(np.diff(ds["time"].values).astype("timedelta64[h]"))
            print(f"  time: {v[0]} .. {v[-1]}  calendar={cal}  steps={steps}")
        elif v.ndim == 1 and v.size > 1:
            # A latitude or longitude axis: its range, spacing and length.
            print(f"  {c}: {v.min():.3f} .. {v.max():.3f}  step {v[1] - v[0]:.4f}  n={v.size}")

    # The variables: number type, units, range and missing values.
    for var in ds.data_vars:
        da = ds[var]

        # The units recorded in the file, if any.
        units = da.attrs.get("units", "<none>")

        # The target files also hold daily maximum temperature, which this project
        # does not use. Skip reading it: it is large.
        if "time" in da.dims and da.ndim == 3 and name.endswith("target") and var != "pr":
            print(f"  {var}: dtype={da.dtype} units={units} (not loaded)")
            continue

        # Read the values into memory, and mark which of them are missing (NaN).
        a = da.values
        nan = np.isnan(a)

        # Smallest and largest value (ignoring missing ones), and how many are missing.
        msg = f"  {var}: dtype={da.dtype} units={units}"
        msg += f" min={np.nanmin(a):.4g} max={np.nanmax(a):.4g}"
        msg += f" NaN={nan.sum()}"

        # If any are missing, count the days affected: flatten each day's field to
        # one row and ask whether the row holds any NaN.
        if nan.any() and "time" in da.dims:
            days = nan.reshape(nan.shape[0], -1).any(axis=1)
            msg += f" on {days.sum()} days"
        print(msg)
    return ds


def main(root: Path) -> None:
    """Describe every file, then print the checks the pipeline relies on.

    Parameters
    ----------
    root : pathlib.Path
        The unpacked ``NZ_domain`` folder.
    """
    # Describe each file in turn, keeping the opened datasets by label.
    ds = {name: describe(name, root / rel) for name, rel in FILES.items()}

    print("\n=== Checks")

    # Check 1: in every period, the inputs and the rainfall have the same dates.
    for period in ["train", "test 1981-2000", "test 2080-2099"]:
        tx = ds[f"{period} predictors"]["time"].values
        ty = ds[f"{period} target"]["time"].values
        print(f"  {period}: predictor and target times identical: {np.array_equal(tx, ty)}")

    # Check 2: the names of the input variables, and how many there are.
    x_vars = list(ds["train predictors"].data_vars)
    print(f"  predictor variables ({len(x_vars)}): {x_vars}")

    # Check 3: the number of training days on which any input value is missing.
    # Start with "no day has a missing value", then go through the variables and
    # mark a day as soon as any variable has a NaN on it (`|=` means "or").
    days_with_nan = np.zeros(ds["train predictors"].sizes["time"], dtype=bool)
    for v in x_vars:
        a = ds["train predictors"][v].values
        days_with_nan |= np.isnan(a).reshape(a.shape[0], -1).any(axis=1)
    print(f"  train days with any NaN input: {days_with_nan.sum()}")

    # Check 4: the size of the rainfall values, which tells us the units (there
    # is no units attribute) and how heavy the extremes are. The 99.9th
    # percentile is the value exceeded on 1 cell-day in 1,000.
    pr = ds["train target"]["pr"].values.astype(np.float32)
    p999 = np.percentile(pr, 99.9)
    print(f"  train pr: mean {pr.mean():.3f}, 99.9th pct {p999:.1f}, max {pr.max():.1f}")

    # Check 5: how often a cell has a wet day (more than 1 mm).
    print(f"  train pr: share of cell-days > 1 mm: {(pr > 1).mean():.3f}")


# Run `main` only when this file is run as a script, not when it is imported.
if __name__ == "__main__":
    # The one command-line argument is the data folder. `argparse` checks that
    # it is there and prints a usage line for `--help`. `expanduser` turns a
    # leading "~" into the home folder.
    parser = argparse.ArgumentParser(description="Print the facts about the benchmark's files.")
    parser.add_argument("root", type=Path, help="the unpacked NZ_domain folder")
    main(parser.parse_args().root.expanduser())
