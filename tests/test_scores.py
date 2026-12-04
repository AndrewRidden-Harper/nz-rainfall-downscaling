import numpy as np
import scoringrules
import torch

from nzrain.scores import area_mean, bootstrap_years, crps_ensemble, crps_ensemble_chunked


def test_crps_single_member_is_mae():
    obs = torch.tensor([0.0, 2.0, 5.0])
    ens = torch.tensor([[1.0, 2.0, 1.5]])  # one member
    assert torch.allclose(crps_ensemble(obs, ens), (ens[0] - obs).abs())


def test_crps_perfect_forecast_is_zero():
    obs = torch.tensor([0.0, 3.0, 7.5])
    ens = obs.expand(20, 3)  # every member equals the observation
    assert torch.allclose(crps_ensemble(obs, ens), torch.zeros(3))


def test_crps_matches_scoringrules():
    g = torch.Generator().manual_seed(0)
    obs = torch.rand(100, generator=g) * 10
    ens = torch.rand(50, 100, generator=g) * 10
    ref = scoringrules.crps_ensemble(obs.numpy(), ens.numpy(), m_axis=0, estimator="nrg")
    assert np.allclose(crps_ensemble(obs, ens).numpy(), ref, rtol=1e-5)


def test_chunked_equals_unchunked():
    g = torch.Generator().manual_seed(1)
    obs = torch.rand(10, 4, 4, generator=g)
    ens = torch.rand(30, 10, 4, 4, generator=g)
    chunked = crps_ensemble_chunked(obs, lambda days: ens[:, days], n_days=10, chunk=3)
    assert torch.allclose(chunked, crps_ensemble(obs, ens))


def test_area_mean_with_mask():
    field = torch.arange(8.0).view(2, 2, 2)  # [T=2, H=2, W=2]
    mask = torch.tensor([[True, False], [False, True]])
    assert torch.allclose(area_mean(field, None), torch.tensor([1.5, 5.5]))
    assert torch.allclose(area_mean(field, mask), torch.tensor([1.5, 5.5]))  # (0+3)/2, (4+7)/2
    mask2 = torch.tensor([[True, True], [False, False]])
    assert torch.allclose(area_mean(field, mask2), torch.tensor([0.5, 4.5]))


def test_bootstrap_constant_series():
    per_day = torch.full((40,), 2.5)
    years = np.repeat(np.arange(2000, 2004), 10)
    boot = bootstrap_years(per_day, years, n_boot=200, seed=0)
    assert boot.shape == (200,)
    assert torch.allclose(boot, torch.full((200,), 2.5))


def test_bootstrap_resamples_whole_years():
    # Each year's days all carry the year's index; days within a year differ in
    # count, so a bootstrap mean is always a weighted mean of whole-year values.
    years = np.array([0] * 3 + [1] * 5 + [2] * 2)
    per_day = torch.tensor(years, dtype=torch.float32)
    boot = bootstrap_years(per_day, years, n_boot=500, seed=0)
    counts = {0: 3, 1: 5, 2: 2}
    possible = set()
    for a in range(3):
        for b in range(3):
            for c in range(3):
                picks = [a, b, c]
                total = sum(y * counts[y] for y in picks)
                n = sum(counts[y] for y in picks)
                possible.add(round(total / n, 5))
    assert {round(v, 5) for v in boot.tolist()} <= possible
    assert len({round(v, 5) for v in boot.tolist()}) > 3  # it really varies
