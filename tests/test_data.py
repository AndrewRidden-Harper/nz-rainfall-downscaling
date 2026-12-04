import numpy as np
import pytest
import torch
import xarray as xr

from nzrain.data import (
    FILES,
    FIT_YEARS,
    VAL_YEARS,
    fit_scaler,
    load_period,
    load_static,
    load_training_split,
)

from .conftest import make_tiny_data

TIME_CODER = xr.coders.CFDatetimeCoder(use_cftime=True)


def test_dates_align(tiny_data_dir):
    period = load_period(tiny_data_dir, "train")
    xt = xr.open_dataset(tiny_data_dir / FILES["train"][0], decode_times=TIME_CODER)["time"]
    yt = xr.open_dataset(tiny_data_dir / FILES["train"][1], decode_times=TIME_CODER)["time"]
    assert np.array_equal(xt.values, yt.values)
    assert np.array_equal(period.time, yt.values)
    assert len(period.time) == 20 * 365
    assert period.years[0] == 1961 and period.years[-1] == 1980
    assert period.months[0] == 1 and period.months[-1] == 12


def test_mismatched_dates_raise(tiny_data_dir, tmp_path):
    root = make_tiny_data(tmp_path)
    path = root / FILES["train"][1]
    ds = xr.load_dataset(path, decode_times=TIME_CODER).isel(time=slice(1, None))
    ds.to_netcdf(path)
    with pytest.raises(ValueError, match="dates"):
        load_period(root, "train")


def test_units_mm_per_day(tiny_data_dir):
    period = load_period(tiny_data_dir, "train")
    stored = xr.open_dataset(tiny_data_dir / FILES["train"][1])["pr"].values
    assert period.y.dtype == torch.float32
    assert np.allclose(period.y.numpy(), stored, rtol=1e-6)


def test_units_in_kg_per_m2_per_s_raise(tmp_path):
    root = make_tiny_data(tmp_path)
    path = root / FILES["train"][1]
    ds = xr.load_dataset(path, decode_times=TIME_CODER)
    ds["pr"] = ds["pr"] / 86400.0
    ds.to_netcdf(path)
    with pytest.raises(ValueError, match="mm/day"):
        load_period(root, "train")


def test_select_years(tiny_data_dir):
    period = load_period(tiny_data_dir, "train")
    val = period.select(VAL_YEARS)
    assert len(val.time) == 730
    assert set(val.years.tolist()) == {1979, 1980}
    assert val.x.shape[0] == val.y.shape[0] == 730


def test_scaler_standardises_each_variable_and_point(tiny_data_dir):
    fit = load_period(tiny_data_dir, "train").select(FIT_YEARS)
    scaler = fit_scaler(fit.x)
    z = scaler.transform(fit.x)
    assert scaler.mean.shape == (15, 4, 4)
    finite = torch.isfinite(fit.x)
    z_masked = torch.where(finite, z, torch.nan)
    assert torch.allclose(z_masked.nanmean(dim=0), torch.zeros(15, 4, 4), atol=1e-4)
    std = torch.from_numpy(np.nanstd(z_masked.numpy(), axis=0))
    assert torch.allclose(std, torch.ones(15, 4, 4), atol=1e-3)


def test_scaler_uses_fit_years_only(tmp_path):
    a = load_training_split(make_tiny_data(tmp_path / "a", seed=0))[2]
    b = load_training_split(make_tiny_data(tmp_path / "b", seed=0, val_shift=50.0))[2]
    assert torch.equal(a.mean, b.mean) and torch.equal(a.std, b.std)


def test_no_nan_after_transform(tiny_data_dir):
    fit, val, _ = load_training_split(tiny_data_dir)
    assert torch.isfinite(fit.x).all() and torch.isfinite(val.x).all()


def test_nan_days_flagged(tiny_data_dir):
    period = load_period(tiny_data_dir, "train")
    assert period.nan_days.sum() == 3
    assert period.nan_days[:3].all()


def test_static_fields(tiny_data_dir):
    terrain, terrain64, land = load_static(tiny_data_dir)
    assert terrain.shape == (1, 8, 8) and terrain64.shape == (1, 4, 4)
    assert land.dtype == torch.bool and land.sum() == 16
    assert terrain.mean().abs() < 1e-5 and (terrain.std() - 1).abs() < 0.05
