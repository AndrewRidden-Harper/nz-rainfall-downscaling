"""Tests of loading, splitting and scaling the data.

They run on the tiny made-up dataset from ``conftest.py``, which has the same
file layout as the benchmark data. Each test pins down one promise that the rest
of the project relies on: inputs and rainfall are for the same days, rainfall is
in mm/day, the scaling uses the fitting years only, and no missing value reaches
a model.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr

from nzrain.data import (
    COARSE_LAT,
    COARSE_LON,
    FILES,
    FINE_LAT,
    FINE_LON,
    FIT_YEARS,
    VAL_YEARS,
    fit_scaler,
    load_period,
    load_static,
    load_training_split,
)

from .conftest import make_tiny_data

# Decode dates with cftime, as the loading code does (the calendar has no 29 February).
TIME_CODER = xr.coders.CFDatetimeCoder(use_cftime=True)

# Where the benchmark data is kept on a machine that has it. The one test that
# reads it is skipped elsewhere (for example on the CI machine).
REAL_DATA = Path.home() / "data/cordex-ml-bench/NZ_domain"


def test_dates_align(tiny_data_dir):
    """Check that the loaded days are the days in the files, in order.

    If inputs and rainfall were out of step by even one day, a model would learn
    to map one day's weather onto another day's rain.
    """
    # Load the training period through the project's own loader.
    period = load_period(tiny_data_dir, "train")

    # Read the dates straight from the inputs file and from the rainfall file.
    xt = xr.open_dataset(tiny_data_dir / FILES["train"][0], decode_times=TIME_CODER)["time"]
    yt = xr.open_dataset(tiny_data_dir / FILES["train"][1], decode_times=TIME_CODER)["time"]

    # The two files hold the same dates, and the loader kept them unchanged.
    assert np.array_equal(xt.values, yt.values)
    assert np.array_equal(period.time, yt.values)

    # 20 years of 365 days each: 29 February is absent.
    assert len(period.time) == 20 * 365

    # The year and month of each day were worked out correctly: the period runs
    # from January 1961 to December 1980.
    assert period.years[0] == 1961 and period.years[-1] == 1980
    assert period.months[0] == 1 and period.months[-1] == 12


def test_mismatched_dates_raise(tiny_data_dir, tmp_path):
    """Check that loading stops if inputs and rainfall cover different days.

    A loud error is far better than silently training on misaligned days.
    """
    # Write a fresh copy of the tiny dataset that this test is free to damage.
    root = make_tiny_data(tmp_path)

    # Drop the first day from the rainfall file only, so its dates no longer match
    # the inputs file.
    path = root / FILES["train"][1]
    ds = xr.load_dataset(path, decode_times=TIME_CODER).isel(time=slice(1, None))
    ds.to_netcdf(path)

    # Loading must now raise a ValueError whose message mentions "dates".
    with pytest.raises(ValueError, match="dates"):
        load_period(root, "train")


def test_units_mm_per_day(tiny_data_dir):
    """Check that rainfall is loaded unchanged, as 32-bit numbers.

    The file's values are already in mm/day, so the loader must not rescale them.
    """
    # Load through the project's loader, and read the raw values from the file.
    period = load_period(tiny_data_dir, "train")
    stored = xr.open_dataset(tiny_data_dir / FILES["train"][1])["pr"].values

    # Stored as 32-bit floats (half the memory of the file's 64-bit numbers).
    assert period.y.dtype == torch.float32

    # Equal to the file's values, up to the rounding from 64-bit to 32-bit.
    assert np.allclose(period.y.numpy(), stored, rtol=1e-6)


def test_units_in_kg_per_m2_per_s_raise(tmp_path):
    """Check that loading stops if the rainfall looks like kg m-2 s-1, not mm/day.

    Climate files often store rainfall as a rate per second, which is 86,400
    times smaller. The benchmark file has no units attribute to check, so the
    loader checks that the size of the values is plausible instead.
    """
    # A fresh copy of the tiny dataset to damage.
    root = make_tiny_data(tmp_path)

    # Divide the rainfall by the number of seconds in a day, as if it had been
    # stored in kg m-2 s-1, and write it back.
    path = root / FILES["train"][1]
    ds = xr.load_dataset(path, decode_times=TIME_CODER)
    ds["pr"] = ds["pr"] / 86400.0
    ds.to_netcdf(path)

    # Loading must now raise a ValueError whose message mentions "mm/day".
    with pytest.raises(ValueError, match="mm/day"):
        load_period(root, "train")


def test_select_years(tiny_data_dir):
    """Check that selecting years keeps exactly those years' days, in every array.

    This is how the training period is split into fitting and early-stopping years.
    """
    # Load 1961 to 1980 and keep only the early-stopping years, 1979 and 1980.
    period = load_period(tiny_data_dir, "train")
    val = period.select(VAL_YEARS)

    # Two years of 365 days.
    assert len(val.time) == 730

    # Only days from 1979 and 1980 remain.
    assert set(val.years.tolist()) == {1979, 1980}

    # Inputs and rainfall were cut to the same 730 days.
    assert val.x.shape[0] == val.y.shape[0] == 730


def test_scaler_standardises_each_variable_and_point(tiny_data_dir):
    """Check that scaled inputs have mean 0 and spread 1 at every variable and point.

    That is what "standardising" means, and it puts wind, humidity, temperature
    and height on the same footing for the network.
    """
    # The fitting years' inputs, in their original units.
    fit = load_period(tiny_data_dir, "train").select(FIT_YEARS)

    # Measure the scaling statistics on them, then apply the scaling to them.
    scaler = fit_scaler(fit.x)
    z = scaler.transform(fit.x)

    # One mean per variable (15) and coarse grid point (4 x 4 in the tiny data).
    assert scaler.mean.shape == (15, 4, 4)

    # `transform` turned the missing values into 0. Put NaN back at those places,
    # so that they do not count in the statistics checked below.
    finite = torch.isfinite(fit.x)
    z_masked = torch.where(finite, z, torch.nan)

    # The mean over days is 0 everywhere, up to rounding.
    assert torch.allclose(z_masked.nanmean(dim=0), torch.zeros(15, 4, 4), atol=1e-4)

    # The standard deviation over days is 1 everywhere, up to rounding.
    std = torch.from_numpy(np.nanstd(z_masked.numpy(), axis=0))
    assert torch.allclose(std, torch.ones(15, 4, 4), atol=1e-3)


def test_scaler_uses_fit_years_only(tmp_path):
    """Check that the early-stopping years have no influence on the scaling.

    This is the data-leakage test. Two datasets are identical in the fitting
    years and very different in the early-stopping years. If the scaling
    statistics come out identical, they cannot have used the early-stopping years.
    """
    # Dataset a: as usual. `[2]` picks the scaler from (fit, val, scaler).
    a = load_training_split(make_tiny_data(tmp_path / "a", seed=0))[2]

    # Dataset b: the same seed, so the same fitting years, but with 50 added to
    # every input in 1979 and 1980.
    b = load_training_split(make_tiny_data(tmp_path / "b", seed=0, val_shift=50.0))[2]

    # The statistics must be exactly equal, not just close.
    assert torch.equal(a.mean, b.mean) and torch.equal(a.std, b.std)


def test_no_nan_after_transform(tiny_data_dir):
    """Check that no missing value survives loading and scaling.

    One NaN in a network's input makes its output, the loss and then every
    weight NaN. The tiny data has missing values on 3 days to exercise this.
    """
    # Load the scaled fitting and early-stopping years.
    fit, val, _ = load_training_split(tiny_data_dir)

    # Every input value in both parts is an ordinary finite number.
    assert torch.isfinite(fit.x).all() and torch.isfinite(val.x).all()


def test_nan_days_flagged(tiny_data_dir):
    """Check that days with a missing input value are flagged.

    The flags let the scoring leave those days out, as the benchmark paper does.
    """
    # Load the unscaled training period.
    period = load_period(tiny_data_dir, "train")

    # Exactly 3 days are flagged, and they are the first 3, where `conftest.py`
    # put the missing values.
    assert period.nan_days.sum() == 3
    assert period.nan_days[:3].all()


def test_static_fields(tiny_data_dir):
    """Check the terrain's shapes, its scaling, and the land mask made from it."""
    # Load the terrain at full and half resolution, and the land mask.
    terrain, terrain64, land = load_static(tiny_data_dir)

    # A leading channel axis, then the grid: 8 x 8 in the tiny data, and 4 x 4 for
    # the half-resolution copy (128 x 128 and 64 x 64 in the benchmark data).
    assert terrain.shape == (1, 8, 8) and terrain64.shape == (1, 4, 4)

    # The mask is true/false, and true on exactly the 16 cells given a height
    # above 0 in `conftest.py`.
    assert land.dtype == torch.bool and land.sum() == 16

    # The terrain is standardised over the grid: mean 0 and spread 1. `std()`
    # divides by N - 1 where the loader divides by N, hence the loose tolerance.
    assert terrain.mean().abs() < 1e-5 and (terrain.std() - 1).abs() < 0.05


@pytest.mark.skipif(not REAL_DATA.exists(), reason="needs the benchmark data files")
def test_grid_constants_match_the_data_files():
    """Check the grid coordinates written in the code against the real files.

    The U-Net places its features on the rainfall grid using four pairs of
    numbers in ``data.py``: the first and last latitude and longitude of each
    grid. They were copied from the files by hand. This test reads every file
    and confirms that the numbers are right, that both grids are evenly spaced
    (so first and last are enough to know every cell), that latitude rises with
    the row number, and that all periods and the terrain share the same grids.

    It runs only on a machine that has the data files. On the CI machine, which
    has none, it is skipped, so a green CI run says nothing about these numbers.
    """

    def check(path: Path, lat_ends: tuple[float, float], lon_ends: tuple[float, float], n: int):
        """Compare one file's latitudes and longitudes with the expected ends."""
        ds = xr.open_dataset(path)
        for name, (first, last) in (("lat", lat_ends), ("lon", lon_ends)):
            values = ds[name].values.astype(np.float64)

            # The number of cells, and the first and last centres.
            assert len(values) == n
            assert values[0] == pytest.approx(first, abs=1e-6)
            assert values[-1] == pytest.approx(last, abs=1e-6)

            # Evenly spaced, to within a hundred-thousandth of a degree (about
            # a metre), and rising: south to north, west to east.
            assert np.allclose(values, np.linspace(first, last, n), atol=2e-5)
            assert (np.diff(values) > 0).all()

    # The inputs and the rainfall of all three periods.
    for period in ("train", "test_hist", "test_future"):
        inputs_file, target_file = FILES[period]
        check(REAL_DATA / inputs_file, COARSE_LAT, COARSE_LON, 16)
        check(REAL_DATA / target_file, FINE_LAT, FINE_LON, 128)

    # The terrain is on the rainfall grid.
    check(REAL_DATA / FILES["static"][0], FINE_LAT, FINE_LON, 128)
