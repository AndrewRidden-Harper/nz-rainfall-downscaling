"""Loading, splitting and scaling the CORDEX-ML-Bench New Zealand data.

Paths are relative to the unpacked `NZ_domain/` folder. See docs/data_notes.md.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
import xarray as xr

VARIABLES = [f"{v}_{level}" for v in "uvqtz" for level in (850, 700, 500)]
FIT_YEARS = range(1961, 1979)  # fitting
VAL_YEARS = range(1979, 1981)  # early stopping

FILES: dict[str, tuple[str, ...]] = {
    "train": (
        "train/ESD_pseudo_reality/predictors/ACCESS-CM2_1961-1980.nc",
        "train/ESD_pseudo_reality/target/pr_tasmax_ACCESS-CM2_1961-1980.nc",
    ),
    "test_hist": (
        "test/historical/predictors/perfect/ACCESS-CM2_1981-2000.nc",
        "test/historical/target/pr_tasmax_ACCESS-CM2_1981-2000.nc",
    ),
    "test_future": (
        "test/end_century/predictors/perfect/ACCESS-CM2_2080-2099.nc",
        "test/end_century/target/pr_tasmax_ACCESS-CM2_2080-2099.nc",
    ),
    "static": ("train/ESD_pseudo_reality/predictors/Static_fields.nc",),
}
TIME_CODER = xr.coders.CFDatetimeCoder(use_cftime=True)


@dataclass
class Period:
    """One period's data. Days run along the first axis of every array."""

    x: torch.Tensor  # inputs [T, 15, 16, 16], float32
    y: torch.Tensor  # rainfall [T, 128, 128], float32, mm/day
    time: np.ndarray  # cftime dates [T]
    years: np.ndarray  # [T]
    months: np.ndarray  # [T]
    nan_days: np.ndarray  # bool [T]: any input value missing that day

    def to(self, device: str | torch.device) -> "Period":
        return replace(self, x=self.x.to(device), y=self.y.to(device))

    def select(self, years: range) -> "Period":
        keep = np.isin(self.years, list(years))
        idx = torch.from_numpy(np.flatnonzero(keep)).to(self.x.device)
        return Period(
            x=self.x[idx],
            y=self.y[idx],
            time=self.time[keep],
            years=self.years[keep],
            months=self.months[keep],
            nan_days=self.nan_days[keep],
        )


def load_period(data_dir: Path, which: Literal["train", "test_hist", "test_future"]) -> Period:
    """Read one period's inputs and rainfall, unscaled."""
    x_path, y_path = (Path(data_dir) / p for p in FILES[which])
    xs = xr.open_dataset(x_path, decode_times=TIME_CODER)
    ys = xr.open_dataset(y_path, decode_times=TIME_CODER)
    time = ys["time"].values
    if not np.array_equal(xs["time"].values, time):
        raise ValueError(f"Input and target dates differ in {x_path.name} and {y_path.name}")

    x = np.stack([xs[v].values for v in VARIABLES], axis=1).astype(np.float32)
    y = ys["pr"].values.astype(np.float32)
    # `pr` has no units attribute; its values only make sense as mm/day (mean about 3).
    # In kg m-2 s-1 the mean would be about 86,400 times smaller.
    if not 0.1 < float(y.mean()) < 50:
        raise ValueError(f"Mean rainfall {y.mean():.3g} is not plausible in mm/day")

    return Period(
        x=torch.from_numpy(x),
        y=torch.from_numpy(y),
        time=time,
        years=np.array([t.year for t in time]),
        months=np.array([t.month for t in time]),
        nan_days=np.isnan(x).reshape(len(x), -1).any(axis=1),
    )


@dataclass
class Scaler:
    """Standardises each input variable at each grid point."""

    mean: torch.Tensor  # [15, 16, 16]
    std: torch.Tensor  # [15, 16, 16]

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        z = (x - self.mean.to(x.device)) / self.std.to(x.device)
        return torch.nan_to_num(z, nan=0.0)  # a missing value becomes the training mean


def fit_scaler(x: torch.Tensor) -> Scaler:
    """Mean and standard deviation over days, ignoring missing values. Pass fitting years only."""
    mean = x.nanmean(dim=0)
    std = (x - mean).square().nanmean(dim=0).sqrt().clamp(min=1e-6)
    return Scaler(mean=mean, std=std)


def load_training_split(data_dir: Path) -> tuple[Period, Period, Scaler]:
    """The fitting years and early-stopping years, scaled with fitting-year statistics only."""
    train = load_period(data_dir, "train")
    fit, val = train.select(FIT_YEARS), train.select(VAL_YEARS)
    scaler = fit_scaler(fit.x)
    return replace(fit, x=scaler.transform(fit.x)), replace(val, x=scaler.transform(val.x)), scaler


def load_static(data_dir: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Standardised terrain [1, 128, 128], its 2 x 2 average [1, 64, 64], and the land mask."""
    orog = xr.open_dataset(Path(data_dir) / FILES["static"][0])["orog"].values
    orog = torch.from_numpy(orog.astype(np.float32))
    terrain = ((orog - orog.mean()) / orog.std(correction=0))[None]
    terrain64 = F.avg_pool2d(terrain[None], kernel_size=2)[0]
    return terrain, terrain64, orog > 0
