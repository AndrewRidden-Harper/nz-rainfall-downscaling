"""The Bernoulli-gamma distribution for daily rainfall.

A day is wet when rain exceeds WET_THRESHOLD (1 mm). The model gives, for every
grid cell, the probability p of a wet day, and the shape alpha and scale beta of a
gamma distribution for the amount above the threshold on wet days. This follows
Baño-Medina et al. (2020), after Cannon (2008).

`params` tensors are [B, 3, H, W] holding (p, alpha, beta), already constrained by
the model to 0 < p < 1 and alpha, beta > 0.
"""

import torch

WET_THRESHOLD = 1.0  # mm/day


def bernoulli_gamma_nll(
    params: torch.Tensor,
    rain: torch.Tensor,
    threshold: float = WET_THRESHOLD,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Mean negative log-likelihood of `rain` [B, H, W] (mm/day) under `params`."""
    params, rain = params.float(), rain.float()  # always 32-bit, even under mixed precision
    p, alpha, beta = params[:, 0], params[:, 1], params[:, 2]
    wet = rain > threshold
    y = torch.clamp(rain - threshold, min=0.0)  # amount above the threshold

    dry_ll = torch.log(1 - p + eps)
    wet_ll = (
        torch.log(p + eps)
        + (alpha - 1) * torch.log(y + eps)
        - alpha * torch.log(beta)
        - torch.lgamma(alpha)
        - y / beta
    )
    return -torch.where(wet, wet_ll, dry_ll).mean()


def bg_mean(params: torch.Tensor, threshold: float = WET_THRESHOLD) -> torch.Tensor:
    """Expected rainfall [B, H, W], used as the model's single-value prediction.

    By the law of total expectation, with dry days predicted as exactly 0:
        E[R] = P(dry) * E[R | dry] + P(wet) * E[R | wet]
             = (1 - p) * 0 + p * (threshold + alpha * beta)
    where alpha * beta is the mean of the gamma (the amount above the threshold).
    """
    p, alpha, beta = params[:, 0], params[:, 1], params[:, 2]
    return p * (threshold + alpha * beta)


def bg_sample(
    params: torch.Tensor,
    n: int,
    generator: torch.Generator,
    threshold: float = WET_THRESHOLD,
) -> torch.Tensor:
    """Draw `n` rainfall fields [n, B, H, W]; each cell is drawn independently."""
    p, alpha, beta = params[:, 0], params[:, 1], params[:, 2]
    shape = (n, *p.shape)
    wet = torch.rand(shape, generator=generator, device=p.device) < p

    # torch's gamma sampler takes no generator, so seed a private copy of the
    # global random state from `generator` and restore it afterwards.
    seed = int(torch.randint(2**62, (1,), generator=generator, device=p.device).item())
    devices = [p.device] if p.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        amount = torch.distributions.Gamma(alpha, rate=1 / beta).sample((n,))

    return torch.where(wet, threshold + amount, torch.zeros_like(amount))
