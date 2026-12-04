"""Load, split and scale the CORDEX-ML-Bench New Zealand data.

The data comes from one regional climate model simulation. For every day there
are:

- inputs: 15 coarse weather fields on a 16 x 16 grid (2 degree spacing), and
- a target: that day's rainfall on a 128 x 128 grid (about 10 km spacing).

This module reads the netCDF files into PyTorch tensors, splits the training
period into fitting years and early-stopping years, and rescales the inputs
using statistics from the fitting years only. Paths are relative to the unpacked
``NZ_domain/`` folder. The facts about the files are in ``docs/data_notes.md``.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
import xarray as xr

# Names of the 15 input variables, in the order they are stacked into channels:
# u (eastward wind), v (northward wind), q (specific humidity), t (temperature) and
# z (geopotential height), each at the 850, 700 and 500 hPa pressure levels.
VARIABLES = [f"{v}_{level}" for v in "uvqtz" for level in (850, 700, 500)]

# Years the model's weights are fitted on (1961 to 1978; `range` excludes its end).
FIT_YEARS = range(1961, 1979)

# Years held back to decide when to stop training (1979 and 1980).
VAL_YEARS = range(1979, 1981)

# Where the two grids are, as the files' coordinates give them: the latitude and
# longitude, in degrees, of the first and last cell centres along each axis.
# Both grids are evenly spaced. Latitude rises with the row number (row 0 is the
# southernmost) and longitude with the column number (column 0 is the
# westernmost). Longitudes past 180 are east of the date line (187.5 is 172.5 W).
# The input grid has 16 cells each way, 2 degrees apart, and covers a larger
# area than the rainfall grid, which has 128 cells each way about 0.107 degrees
# apart. A test compares these numbers with the files.
COARSE_LAT = (-55.5, -25.5)
COARSE_LON = (157.5, 187.5)
FINE_LAT = (-47.5640983581543, -33.933292388916016)
FINE_LON = (166.04061889648438, 179.6714324951172)

# Where each period's files are: (inputs file, target file), or just the terrain file.
FILES: dict[str, tuple[str, ...]] = {
    # Training period, 1961 to 1980: holds both the fitting and early-stopping years.
    "train": (
        "train/ESD_pseudo_reality/predictors/ACCESS-CM2_1961-1980.nc",
        "train/ESD_pseudo_reality/target/pr_tasmax_ACCESS-CM2_1961-1980.nc",
    ),
    # Test period, 1981 to 2000: only used to score models whose settings are final.
    "test_hist": (
        "test/historical/predictors/perfect/ACCESS-CM2_1981-2000.nc",
        "test/historical/target/pr_tasmax_ACCESS-CM2_1981-2000.nc",
    ),
    # A warmer climate the model never saw, 2080 to 2099.
    "test_future": (
        "test/end_century/predictors/perfect/ACCESS-CM2_2080-2099.nc",
        "test/end_century/target/pr_tasmax_ACCESS-CM2_2080-2099.nc",
    ),
    # Terrain height on the target grid.
    "static": ("train/ESD_pseudo_reality/predictors/Static_fields.nc",),
}

# Tells xarray to decode dates with the cftime library. The files use a calendar
# with 29 February removed, which NumPy's ordinary dates cannot represent.
TIME_CODER = xr.coders.CFDatetimeCoder(use_cftime=True)


@dataclass
class Period:
    """Hold one period's inputs, rainfall and dates.

    Days run along the first axis of every array, so index ``i`` refers to the
    same day in all of them.

    Attributes
    ----------
    x : torch.Tensor, shape (T, 15, 16, 16)
        Inputs: T days, 15 variables, on the coarse 16 x 16 grid. 32-bit floats.
    y : torch.Tensor, shape (T, 128, 128)
        Rainfall in mm/day on the fine grid. 32-bit floats.
    time : numpy.ndarray of cftime dates, shape (T,)
        The date of each day.
    years : numpy.ndarray of int, shape (T,)
        The year of each day.
    months : numpy.ndarray of int, shape (T,)
        The calendar month of each day, 1 to 12.
    nan_days : numpy.ndarray of bool, shape (T,)
        True for days on which any input value is missing.
    """

    x: torch.Tensor
    y: torch.Tensor
    time: np.ndarray
    years: np.ndarray
    months: np.ndarray
    nan_days: np.ndarray

    def to(self, device: str | torch.device) -> "Period":
        """Copy the tensors to a device, such as the graphics card.

        Parameters
        ----------
        device : str or torch.device
            Where to put the tensors, for example ``"cuda"`` or ``"cpu"``.

        Returns
        -------
        Period
            A new Period whose ``x`` and ``y`` live on ``device``. The dates stay
            as NumPy arrays on the processor.
        """
        # `replace` copies the dataclass, swapping in the moved tensors.
        return replace(self, x=self.x.to(device), y=self.y.to(device))

    def select(self, years: range) -> "Period":
        """Keep only the days that fall in the given years.

        Parameters
        ----------
        years : range
            The years to keep, for example ``FIT_YEARS``.

        Returns
        -------
        Period
            A new Period holding only those days, in their original order.
        """
        # True for each day whose year is one of the wanted years.
        keep = np.isin(self.years, list(years))

        # The positions of those days, as a tensor on the same device as the data,
        # so the tensors can be indexed with it.
        idx = torch.from_numpy(np.flatnonzero(keep)).to(self.x.device)

        # Apply the same selection to every array, so the days stay lined up.
        return Period(
            x=self.x[idx],
            y=self.y[idx],
            time=self.time[keep],
            years=self.years[keep],
            months=self.months[keep],
            nan_days=self.nan_days[keep],
        )


def load_period(data_dir: Path, which: Literal["train", "test_hist", "test_future"]) -> Period:
    """Read one period's inputs and rainfall from disk, without scaling.

    Parameters
    ----------
    data_dir : pathlib.Path
        The unpacked ``NZ_domain`` folder.
    which : {"train", "test_hist", "test_future"}
        Which period to read: 1961 to 1980, 1981 to 2000 or 2080 to 2099.

    Returns
    -------
    Period
        The period's data, on the processor, with the inputs still in their
        original units.

    Raises
    ------
    ValueError
        If the inputs and the rainfall do not cover exactly the same days, or if
        the rainfall values are not plausible in mm/day.
    """
    # Full paths of this period's inputs file and target file.
    x_path, y_path = (Path(data_dir) / p for p in FILES[which])

    # Open both files. xarray reads the values only when they are asked for.
    xs = xr.open_dataset(x_path, decode_times=TIME_CODER)
    ys = xr.open_dataset(y_path, decode_times=TIME_CODER)

    # The dates of the rainfall fields.
    time = ys["time"].values

    # Stop unless inputs and rainfall have identical dates. Otherwise the model
    # could be trained to map one day's weather onto another day's rain.
    if not np.array_equal(xs["time"].values, time):
        raise ValueError(f"Input and target dates differ in {x_path.name} and {y_path.name}")

    # Read the 15 input variables and stack them along a new axis 1, giving
    # (T, 15, 16, 16). The order is fixed by VARIABLES. Store as 32-bit floats.
    x = np.stack([xs[v].values for v in VARIABLES], axis=1).astype(np.float32)

    # Read the rainfall, (T, 128, 128). The file stores 64-bit numbers; 32-bit is
    # precise enough and halves the memory.
    y = ys["pr"].values.astype(np.float32)

    # `pr` has no units attribute. Its values only make sense as mm/day (mean about
    # 3). In kg m-2 s-1 the mean would be about 86,400 times smaller, so stop if
    # the mean is far outside what mm/day would give.
    if not 0.1 < float(y.mean()) < 50:
        raise ValueError(f"Mean rainfall {y.mean():.3g} is not plausible in mm/day")

    return Period(
        x=torch.from_numpy(x),  # NumPy array to PyTorch tensor, without copying
        y=torch.from_numpy(y),
        time=time,
        years=np.array([t.year for t in time]),  # the year of each date
        months=np.array([t.month for t in time]),  # the month of each date
        # Flatten each day's inputs to one row, and flag the day if any value is NaN.
        nan_days=np.isnan(x).reshape(len(x), -1).any(axis=1),
    )


@dataclass
class Scaler:
    """Standardise each input variable at each grid point.

    The inputs have very different sizes: heights are thousands of metres, and
    humidity is about 0.005. Left like that, the large ones would dominate
    training. Standardising puts each on the same footing: subtract its usual
    value and divide by its usual variation.

    Attributes
    ----------
    mean : torch.Tensor, shape (15, 16, 16)
        Mean over the fitting days of each variable at each grid point.
    std : torch.Tensor, shape (15, 16, 16)
        Standard deviation over the fitting days, likewise.
    """

    mean: torch.Tensor
    std: torch.Tensor

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """Standardise inputs with the stored mean and standard deviation.

        Parameters
        ----------
        x : torch.Tensor, shape (T, 15, 16, 16)
            Inputs in their original units. Any period can be passed; the same
            stored statistics are applied to all of them.

        Returns
        -------
        torch.Tensor, shape (T, 15, 16, 16)
            Standardised inputs. 0 means "the usual value here"; +1 means one
            standard deviation above it. No value is missing.
        """
        # Subtract the usual value and divide by the usual variation. The (15, 16, 16)
        # statistics are applied to every one of the T days ("broadcasting").
        z = (x - self.mean.to(x.device)) / self.std.to(x.device)

        # A missing value (NaN) becomes 0, which after scaling means "the usual value
        # here": the most neutral stand-in. NaN must never reach a model.
        return torch.nan_to_num(z, nan=0.0)


def fit_scaler(x: torch.Tensor) -> Scaler:
    """Measure each input variable's mean and standard deviation over days.

    Pass the fitting years only. Statistics that included the early-stopping or
    test years would leak information about them into training.

    Parameters
    ----------
    x : torch.Tensor, shape (T, 15, 16, 16)
        Unscaled inputs of the fitting years.

    Returns
    -------
    Scaler
        Holds the mean and standard deviation, each of shape (15, 16, 16): one
        value per variable and grid point.
    """
    # Mean over the days (axis 0), ignoring missing values.
    mean = x.nanmean(dim=0)

    # Standard deviation: the root of the mean squared distance from the mean,
    # again ignoring missing values. The floor of 1e-6 prevents a division by zero
    # if some variable never changes at some point.
    std = (x - mean).square().nanmean(dim=0).sqrt().clamp(min=1e-6)

    return Scaler(mean=mean, std=std)


def load_training_split(data_dir: Path) -> tuple[Period, Period, Scaler]:
    """Load the fitting years and early-stopping years, both scaled.

    The order of the steps is what prevents data leakage: split first, measure
    the scaling statistics on the fitting years only, then apply them to both
    parts.

    Parameters
    ----------
    data_dir : pathlib.Path
        The unpacked ``NZ_domain`` folder.

    Returns
    -------
    fit : Period
        The fitting years, 1961 to 1978, with scaled inputs.
    val : Period
        The early-stopping years, 1979 to 1980, with scaled inputs.
    scaler : Scaler
        The fitted scaler, to apply later to the test periods.
    """
    # Read the whole training file, 1961 to 1980.
    train = load_period(data_dir, "train")

    # Split it by whole years.
    fit, val = train.select(FIT_YEARS), train.select(VAL_YEARS)

    # Measure the statistics on the fitting years only.
    scaler = fit_scaler(fit.x)

    # Scale both parts with those same statistics.
    fit = replace(fit, x=scaler.transform(fit.x))
    val = replace(val, x=scaler.transform(val.x))

    return fit, val, scaler


def load_static(data_dir: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load the terrain height and derive the land mask.

    Parameters
    ----------
    data_dir : pathlib.Path
        The unpacked ``NZ_domain`` folder.

    Returns
    -------
    terrain : torch.Tensor, shape (1, 128, 128)
        Terrain height, standardised over the grid, with a leading channel axis
        so it can be joined to a network's feature maps.
    terrain64 : torch.Tensor, shape (1, 64, 64)
        The same, averaged over 2 x 2 blocks of cells, for the U-Net's 64 x 64 level.
    land : torch.Tensor of bool, shape (128, 128)
        True for land cells (height above 0). The sea is stored as exactly 0.
    """
    # Read the height in metres, (128, 128).
    orog = xr.open_dataset(Path(data_dir) / FILES["static"][0])["orog"].values

    # To a 32-bit PyTorch tensor.
    orog = torch.from_numpy(orog.astype(np.float32))

    # Standardise over the whole grid (`correction=0` divides by N, not N - 1), and
    # add a leading channel axis with `[None]`: (128, 128) becomes (1, 128, 128).
    terrain = ((orog - orog.mean()) / orog.std(correction=0))[None]

    # Average each 2 x 2 block of cells to halve the resolution. `avg_pool2d` wants
    # a batch axis in front, so add one with `[None]` and remove it again with `[0]`.
    terrain64 = F.avg_pool2d(terrain[None], kernel_size=2)[0]

    # Land is wherever the height is above 0.
    return terrain, terrain64, orog > 0
