"""Print the facts about the data that the pipeline depends on.

Usage: uv run python scripts/first_look.py ~/data/cordex-ml-bench/NZ_domain
"""

import sys
from pathlib import Path

import numpy as np
import xarray as xr

FILES = {
    "train predictors": "train/ESD_pseudo_reality/predictors/ACCESS-CM2_1961-1980.nc",
    "train target": "train/ESD_pseudo_reality/target/pr_tasmax_ACCESS-CM2_1961-1980.nc",
    "static": "train/ESD_pseudo_reality/predictors/Static_fields.nc",
    "test 1981-2000 predictors": "test/historical/predictors/perfect/ACCESS-CM2_1981-2000.nc",
    "test 1981-2000 target": "test/historical/target/pr_tasmax_ACCESS-CM2_1981-2000.nc",
    "test 2080-2099 predictors": "test/end_century/predictors/perfect/ACCESS-CM2_2080-2099.nc",
    "test 2080-2099 target": "test/end_century/target/pr_tasmax_ACCESS-CM2_2080-2099.nc",
}
TIME_CODER = xr.coders.CFDatetimeCoder(use_cftime=True)


def describe(name: str, path: Path) -> xr.Dataset:
    ds = xr.open_dataset(path, decode_times=TIME_CODER)
    print(f"\n=== {name}: {path.name}")
    print("  dims:", dict(ds.sizes))
    for c in ds.coords:
        v = ds[c].values
        if c == "time":
            cal = ds["time"].values[0].calendar
            steps = np.unique(np.diff(ds["time"].values).astype("timedelta64[h]"))
            print(f"  time: {v[0]} .. {v[-1]}  calendar={cal}  steps={steps}")
        elif v.ndim == 1 and v.size > 1:
            print(f"  {c}: {v.min():.3f} .. {v.max():.3f}  step {v[1] - v[0]:.4f}  n={v.size}")
    for var in ds.data_vars:
        da = ds[var]
        units = da.attrs.get("units", "<none>")
        if "time" in da.dims and da.ndim == 3 and name.endswith("target") and var != "pr":
            print(f"  {var}: dtype={da.dtype} units={units} (not loaded)")
            continue
        a = da.values
        nan = np.isnan(a)
        msg = f"  {var}: dtype={da.dtype} units={units}"
        msg += f" min={np.nanmin(a):.4g} max={np.nanmax(a):.4g}"
        msg += f" NaN={nan.sum()}"
        if nan.any() and "time" in da.dims:
            days = nan.reshape(nan.shape[0], -1).any(axis=1)
            msg += f" on {days.sum()} days"
        print(msg)
    return ds


def main(root: Path) -> None:
    ds = {name: describe(name, root / rel) for name, rel in FILES.items()}

    print("\n=== Checks")
    for period in ["train", "test 1981-2000", "test 2080-2099"]:
        tx = ds[f"{period} predictors"]["time"].values
        ty = ds[f"{period} target"]["time"].values
        print(f"  {period}: predictor and target times identical: {np.array_equal(tx, ty)}")

    x_vars = list(ds["train predictors"].data_vars)
    print(f"  predictor variables ({len(x_vars)}): {x_vars}")
    days_with_nan = np.zeros(ds["train predictors"].sizes["time"], dtype=bool)
    for v in x_vars:
        a = ds["train predictors"][v].values
        days_with_nan |= np.isnan(a).reshape(a.shape[0], -1).any(axis=1)
    print(f"  train days with any NaN input: {days_with_nan.sum()}")

    pr = ds["train target"]["pr"].values.astype(np.float32)
    p999 = np.percentile(pr, 99.9)
    print(f"  train pr: mean {pr.mean():.3f}, 99.9th pct {p999:.1f}, max {pr.max():.1f}")
    print(f"  train pr: share of cell-days > 1 mm: {(pr > 1).mean():.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser())
