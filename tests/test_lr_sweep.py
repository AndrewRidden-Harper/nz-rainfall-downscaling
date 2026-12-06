"""Tests of the script that compares learning rates for DeepESD."""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

from nzrain.data import Period

# The script's file. It is not part of the installed package, so it is loaded
# from its path.
SCRIPT = Path(__file__).parents[1] / "scripts" / "lr_sweep.py"


def load_script() -> ModuleType:
    """Load ``scripts/lr_sweep.py`` as a module, without running its ``main``.

    Returns
    -------
    types.ModuleType
        The script's module, whose functions can then be called.
    """
    spec = importlib.util.spec_from_file_location("lr_sweep", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_train_once_trains_on_the_device_it_is_given(monkeypatch):
    """Check that a run of the comparison can be made on the processor.

    The script once always trained on the graphics card, so it could not run
    on a machine without one. A run is now made on the device it is given.
    """
    script = load_script()

    # Four made-up days: inputs on the coarse grid and rainfall on the fine one.
    torch.manual_seed(0)
    n = 4
    days = Period(
        x=torch.randn(n, 15, 16, 16),
        y=torch.rand(n, 128, 128) * 4,
        time=np.arange(n),
        years=np.full(n, 2000),
        months=np.ones(n, dtype=int),
        nan_days=np.zeros(n, dtype=bool),
    )

    # Note the device of the settings that reach the training loop, and stop
    # each run after two epochs to keep the test short.
    seen = {}
    real_train = script.train

    def noting_train(cfg, *args):
        seen["device"] = cfg.device
        return real_train(cfg, *args)

    monkeypatch.setattr(script, "train", noting_train)
    monkeypatch.setattr(script, "MAX_EPOCHS", 2)

    row = script.train_once(1e-3, 0, days, days, "cpu")

    assert seen["device"] == "cpu"
    assert row["epochs"] == 2
    assert np.isfinite(row["best_val"])
