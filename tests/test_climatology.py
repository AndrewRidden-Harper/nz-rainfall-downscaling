import numpy as np
import torch

from nzrain.climatology import fit_climatology


def toy(n_years: int = 3):
    """Daily fields [T, 2, 2] whose value is the month number plus the year index."""
    months = np.tile(
        np.repeat(np.arange(1, 13), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]), n_years
    )
    year_idx = np.repeat(np.arange(n_years), 365)
    y = torch.from_numpy((months + year_idx).astype(np.float32))[:, None, None].expand(-1, 2, 2)
    return y.contiguous(), months


def test_all_months_present():
    y, months = toy()
    clim = fit_climatology(y, months)
    assert sorted(clim.members) == list(range(1, 13))


def test_mean_is_monthly_mean_of_training_days():
    y, months = toy()
    clim = fit_climatology(y, months)
    pred = clim.mean(np.array([1, 7]))
    assert pred.shape == (2, 2, 2)
    assert torch.allclose(pred[0], torch.full((2, 2), 1 + 1.0))  # Jan values 1, 2, 3
    assert torch.allclose(pred[1], torch.full((2, 2), 7 + 1.0))


def test_ensemble_shape_and_members():
    y, months = toy()
    clim = fit_climatology(y, months)
    ens = clim.ensemble(np.array([2, 2, 12]))
    n = 3 * 28  # every month uses the smallest month's member count (February)
    assert ens.shape == (n, 3, 2, 2)
    assert set(ens[:, 0, 0, 0].tolist()) <= {2.0, 3.0, 4.0}  # February values only
    assert set(ens[:, 2, 0, 0].tolist()) <= {12.0, 13.0, 14.0}
