"""A tiny made-up dataset in the real file layout, for tests on any machine."""

from pathlib import Path

import cftime
import numpy as np
import pytest
import xarray as xr

from nzrain.data import FILES, VARIABLES

COARSE, FINE = 4, 8  # grid sizes, much smaller than the real 16 and 128


def days(first_year: int, last_year: int) -> list:
    """Daily dates at 00:00 with 29 February removed, as in the real files."""
    out = []
    for year in range(first_year, last_year + 1):
        for month in range(1, 13):
            for day in range(1, 32):
                if month == 2 and day == 29:
                    continue
                try:
                    out.append(cftime.DatetimeProlepticGregorian(year, month, day))
                except ValueError:
                    pass  # e.g. 31 April
    return out


def write_period(
    root: Path, which: str, years: tuple[int, int], rng, shift: float = 0.0, nan_days: int = 0
) -> None:
    time = days(*years)
    n = len(time)
    enc = {"time": {"units": "days since 1950-01-01", "calendar": "proleptic_gregorian"}}

    x = xr.Dataset(
        coords={
            "time": time,
            "lat": np.linspace(-55.5, -25.5, COARSE),
            "lon": np.linspace(157.5, 187.5, COARSE),
        }
    )
    for i, v in enumerate(VARIABLES):
        a = rng.normal(100.0 * i, 1.0 + i, size=(n, COARSE, COARSE)).astype(np.float32) + shift
        x[v] = (("time", "lat", "lon"), a)
    if nan_days:
        x["q_850"][:nan_days, 0, 0] = np.nan

    y = xr.Dataset(
        coords={
            "time": time,
            "lat": np.linspace(-47.564, -33.933, FINE),
            "lon": np.linspace(166.041, 179.671, FINE),
        }
    )
    pr = rng.gamma(0.5, 6.0, size=(n, FINE, FINE))  # mm/day, float64, no units attribute
    y["pr"] = (("time", "lat", "lon"), pr)

    xp, yp = root / FILES[which][0], root / FILES[which][1]
    xp.parent.mkdir(parents=True, exist_ok=True)
    yp.parent.mkdir(parents=True, exist_ok=True)
    x.to_netcdf(xp, encoding=enc)
    y.to_netcdf(yp, encoding=enc)


def make_tiny_data(root: Path, seed: int = 0, val_shift: float = 0.0) -> Path:
    """Write tiny training, test and static files under `root`; return `root`.

    `val_shift` is added to the inputs of the stopping years (1979 to 1980) only.
    """
    rng = np.random.default_rng(seed)
    # Training years: 1961-1978 and 1979-1980 written together, as in the real file.
    write_period(root, "train", (1961, 1980), rng, nan_days=3)
    if val_shift:
        path = root / FILES["train"][0]
        ds = xr.load_dataset(path, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))
        is_val = np.array([t.year >= 1979 for t in ds["time"].values])
        for v in VARIABLES:
            ds[v][is_val] = ds[v][is_val] + val_shift
        ds.to_netcdf(
            path,
            encoding={
                "time": {"units": "days since 1950-01-01", "calendar": "proleptic_gregorian"}
            },
        )
    write_period(root, "test_hist", (1981, 1982), rng)

    static = xr.Dataset(
        coords={
            "lat": np.linspace(-47.564, -33.933, FINE),
            "lon": np.linspace(166.041, 179.671, FINE),
        }
    )
    orog = np.zeros((FINE, FINE), dtype=np.float32)
    orog[2:6, 3:7] = rng.uniform(1, 2000, size=(4, 4))
    static["orog"] = (("lat", "lon"), orog)
    static.to_netcdf(root / FILES["static"][0])
    return root


@pytest.fixture(scope="session")
def tiny_data_dir(tmp_path_factory) -> Path:
    return make_tiny_data(tmp_path_factory.mktemp("tiny"))
