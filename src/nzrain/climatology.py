"""Climatology: the baseline that predicts the usual rainfall for each place and month."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Climatology:
    """For each calendar month, every training day's rainfall field in that month."""

    members: dict[int, torch.Tensor]  # month -> [days in that month's training years, H, W]

    def mean(self, months: np.ndarray) -> torch.Tensor:
        """Single-value forecast [T, H, W]: the training mean for each day's month."""
        means = {m: v.mean(dim=0) for m, v in self.members.items()}
        return torch.stack([means[int(m)] for m in months])

    def ensemble(self, months: np.ndarray) -> torch.Tensor:
        """Ensemble [M, T, H, W] of training-day fields from each day's month.

        M is the number of members, T the number of days, and H, W the grid's rows
        (latitude) and columns (longitude). Months have different numbers of training
        days, so every month uses the smallest count, M (February's), taking members
        evenly spaced through the training years so that none is favoured.
        """
        m_members = min(len(v) for v in self.members.values())
        picks = {}
        for m, v in self.members.items():
            idx = torch.linspace(0, len(v) - 1, m_members, device=v.device).round().long()
            picks[m] = v[idx]
        return torch.stack([picks[int(m)] for m in months], dim=1)


def fit_climatology(y: torch.Tensor, months: np.ndarray) -> Climatology:
    """Group the training days' rainfall `y` [T, H, W] by calendar month."""
    return Climatology(
        members={m: y[torch.from_numpy(months == m).to(y.device)] for m in range(1, 13)}
    )
