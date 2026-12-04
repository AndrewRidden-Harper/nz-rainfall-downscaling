"""Build a tiny made-up dataset in the benchmark's file layout, for tests on any machine.

The benchmark data is 14 GB and is not in the repository, so the tests cannot
use it. Instead they write small files of random numbers with the same folder
layout, variable names, calendar and quirks as the benchmark files: 29 February
removed, rainfall stored as 64-bit numbers with no units, and a few missing
input values. The loading code then runs on them exactly as it would on the
benchmark files, in about a second and without a graphics card.

pytest reads this file automatically ("conftest" is a name it looks for) and
makes the fixture at the bottom available to every test.
"""

from pathlib import Path

import cftime
import numpy as np
import pytest
import xarray as xr

from nzrain.data import FILES, VARIABLES

# Grid sizes of the made-up data: 4 x 4 inputs and 8 x 8 rainfall. The benchmark
# has 16 x 16 and 128 x 128. Small grids keep the tests fast.
COARSE, FINE = 4, 8


def days(first_year: int, last_year: int) -> list:
    """List every day of a run of years, with 29 February removed.

    Parameters
    ----------
    first_year : int
        The first year to include.
    last_year : int
        The last year to include.

    Returns
    -------
    list of cftime.DatetimeProlepticGregorian
        One date per day at 00:00, 365 per year, as in the benchmark files.
    """
    out = []
    for year in range(first_year, last_year + 1):
        for month in range(1, 13):
            # Try every day number from 1 to 31 in every month.
            for day in range(1, 32):
                # The benchmark files have no 29 February, so leave it out.
                if month == 2 and day == 29:
                    continue

                # Building a date that does not exist (say 31 April) raises
                # ValueError. Skipping those leaves exactly the dates that do exist.
                try:
                    out.append(cftime.DatetimeProlepticGregorian(year, month, day))
                except ValueError:
                    pass
    return out


def write_period(
    root: Path, which: str, years: tuple[int, int], rng, shift: float = 0.0, nan_days: int = 0
) -> None:
    """Write one period's inputs file and rainfall file, filled with random numbers.

    Parameters
    ----------
    root : pathlib.Path
        Folder that stands in for the unpacked ``NZ_domain`` folder.
    which : str
        Which period to write: a key of ``nzrain.data.FILES``, such as ``"train"``.
    years : tuple of int
        The first and last year of the period.
    rng : numpy.random.Generator
        Source of the random numbers, so the files are the same on every run.
    shift : float, default 0.0
        A constant added to every input value.
    nan_days : int, default 0
        Number of days at the start that get one missing input value.
    """
    # The period's dates, and how many days it has.
    time = days(*years)
    n = len(time)

    # How to store the dates in the file: as a count of days since 1950, in the
    # same calendar as the benchmark files.
    enc = {"time": {"units": "days since 1950-01-01", "calendar": "proleptic_gregorian"}}

    # An empty inputs dataset on the coarse grid. The coordinates span the same
    # latitudes and longitudes as the benchmark's inputs.
    x = xr.Dataset(
        coords={
            "time": time,
            "lat": np.linspace(-55.5, -25.5, COARSE),
            "lon": np.linspace(157.5, 187.5, COARSE),
        }
    )

    # Fill in the 15 input variables. Variable number i gets a mean near 100 * i
    # and a spread of 1 + i, so the variables differ a lot in size, like the
    # benchmark's (heights in thousands of metres, humidity near 0.005). That
    # makes the scaling tests meaningful.
    for i, v in enumerate(VARIABLES):
        a = rng.normal(100.0 * i, 1.0 + i, size=(n, COARSE, COARSE)).astype(np.float32) + shift
        x[v] = (("time", "lat", "lon"), a)

    # Put a missing value (NaN) in one variable, at one grid point, on the first
    # few days, to test the handling of missing inputs.
    if nan_days:
        x["q_850"][:nan_days, 0, 0] = np.nan

    # An empty rainfall dataset on the fine grid, spanning the same area as the
    # benchmark's target grid.
    y = xr.Dataset(
        coords={
            "time": time,
            "lat": np.linspace(-47.564, -33.933, FINE),
            "lon": np.linspace(166.041, 179.671, FINE),
        }
    )

    # Rainfall drawn from a gamma distribution: never negative, mostly small,
    # sometimes large. Like the benchmark's `pr` it is in mm/day, stored as 64-bit
    # numbers, and has no units attribute.
    pr = rng.gamma(0.5, 6.0, size=(n, FINE, FINE))
    y["pr"] = (("time", "lat", "lon"), pr)

    # The paths the loading code expects for this period's two files.
    xp, yp = root / FILES[which][0], root / FILES[which][1]

    # Create the folders, then write both files.
    xp.parent.mkdir(parents=True, exist_ok=True)
    yp.parent.mkdir(parents=True, exist_ok=True)
    x.to_netcdf(xp, encoding=enc)
    y.to_netcdf(yp, encoding=enc)


def make_tiny_data(root: Path, seed: int = 0, val_shift: float = 0.0) -> Path:
    """Write tiny training, test and terrain files in the benchmark's layout.

    Parameters
    ----------
    root : pathlib.Path
        Folder to write into. It stands in for the unpacked ``NZ_domain`` folder.
    seed : int, default 0
        Seed for the random numbers. The same seed gives identical files.
    val_shift : float, default 0.0
        A constant added to the inputs of the early-stopping years (1979 to 1980)
        only. A test uses it to prove that the scaling statistics ignore those
        years.

    Returns
    -------
    pathlib.Path
        ``root``, so the call can be used directly as a data folder.
    """
    # One random number generator for all the files, started from the seed.
    rng = np.random.default_rng(seed)

    # Training file: the fitting years (1961 to 1978) and the early-stopping years
    # (1979 to 1980) together in one file, as in the benchmark. The first 3 days
    # get a missing input value.
    write_period(root, "train", (1961, 1980), rng, nan_days=3)

    # If asked, change the inputs of the early-stopping years only.
    if val_shift:
        # Read the inputs file just written, fully into memory.
        path = root / FILES["train"][0]
        ds = xr.load_dataset(path, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))

        # True for each day in 1979 or 1980.
        is_val = np.array([t.year >= 1979 for t in ds["time"].values])

        # Add the shift to every variable on those days.
        for v in VARIABLES:
            ds[v][is_val] = ds[v][is_val] + val_shift

        # Write the file back in place, with the same date encoding as before.
        ds.to_netcdf(
            path,
            encoding={
                "time": {"units": "days since 1950-01-01", "calendar": "proleptic_gregorian"}
            },
        )

    # Test file: two years are enough for the tests (the benchmark has twenty).
    write_period(root, "test_hist", (1981, 1982), rng)

    # Terrain file: one height per cell of the fine grid.
    static = xr.Dataset(
        coords={
            "lat": np.linspace(-47.564, -33.933, FINE),
            "lon": np.linspace(166.041, 179.671, FINE),
        }
    )

    # Height 0 everywhere (sea), except a 4 x 4 block of "land" with random heights
    # between 1 and 2000 m. So exactly 16 cells are land.
    orog = np.zeros((FINE, FINE), dtype=np.float32)
    orog[2:6, 3:7] = rng.uniform(1, 2000, size=(4, 4))
    static["orog"] = (("lat", "lon"), orog)
    static.to_netcdf(root / FILES["static"][0])

    return root


@pytest.fixture(scope="session")
def tiny_data_dir(tmp_path_factory) -> Path:
    """Write the tiny dataset once and share it between all tests.

    A fixture is something pytest prepares for tests: any test with a parameter
    named ``tiny_data_dir`` receives this folder. ``scope="session"`` means the
    files are written once per test run, not once per test.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        pytest's own fixture for making temporary folders, removed afterwards.

    Returns
    -------
    pathlib.Path
        Folder holding the tiny dataset. Tests must only read from it.
    """
    return make_tiny_data(tmp_path_factory.mktemp("tiny"))
