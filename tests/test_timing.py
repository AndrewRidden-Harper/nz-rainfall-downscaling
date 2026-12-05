"""Tests for the timing of training on the processor and on the graphics card."""

import pytest
import torch

from nzrain.data import load_training_split
from nzrain.models import DeepESD
from nzrain.timing import processor_name, time_training, timing_report
from nzrain.train import TrainConfig


def test_time_training_reports_the_timed_epochs(tiny_data_dir):
    """Check the timing result on the processor: its fields, and what was timed.

    The first epoch is a warm-up and must not be counted, because it includes
    one-off costs that would make the comparison unfair.
    """
    # The tiny made-up data set, split and scaled like the real one.
    fit, val, _ = load_training_split(tiny_data_dir)

    # A network sized for the tiny grids: 4 x 4 inputs and 8 x 8 outputs.
    def model_fn() -> torch.nn.Module:
        return DeepESD(in_hw=(4, 4), out_hw=(8, 8))

    # Settings for a short run on the processor.
    cfg = TrainConfig(model="deepesd", kind="mse", lr=1e-3, batch_size=16, device="cpu")

    # Time 2 epochs (after 1 warm-up epoch that is not counted).
    result = time_training(cfg, model_fn, fit, val, device="cpu", n_epochs=2)

    # Exactly the 2 timed epochs are reported, each taking some time.
    assert len(result["seconds_per_epoch"]) == 2
    assert all(seconds > 0 for seconds in result["seconds_per_epoch"])

    # The summary is the mean of the timed epochs.
    assert result["mean_seconds"] == pytest.approx(sum(result["seconds_per_epoch"]) / 2)

    # The settings that explain the number are recorded next to it.
    assert result["device"] == "cpu"
    assert result["batch_size"] == 16
    assert result["n_days"] == len(fit.x)
    assert result["threads"] == torch.get_num_threads()
    assert result["torch_version"] == torch.__version__

    # On the processor there is no card, so no card name and no card memory.
    assert result["device_name"] == processor_name()
    assert result["peak_card_gb"] is None


def test_time_training_does_not_change_the_settings(tiny_data_dir):
    """Check that timing leaves the caller's settings object as it was.

    The timing run needs its own device and number of epochs. It must set them
    on a copy, so that the same settings can be reused for the next device.
    """
    fit, val, _ = load_training_split(tiny_data_dir)

    def model_fn() -> torch.nn.Module:
        return DeepESD(in_hw=(4, 4), out_hw=(8, 8))

    # Settings that say "cuda" and 300 epochs; the timing below asks for "cpu".
    cfg = TrainConfig(model="deepesd", kind="mse", lr=1e-3, batch_size=16, device="cuda")
    time_training(cfg, model_fn, fit, val, device="cpu", n_epochs=1)

    # The original settings are untouched.
    assert cfg.device == "cuda"
    assert cfg.max_epochs == 300
    assert cfg.patience == 15


def test_processor_name_is_a_non_empty_string():
    """Check that the processor's name can be read on this machine."""
    name = processor_name()
    assert isinstance(name, str)
    assert name != ""


def test_time_training_on_the_card(tiny_data_dir):
    """Check the card-only fields: the card's name and its peak memory."""
    # Skip on machines without a graphics card, such as the CI machine.
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")

    fit, val, _ = load_training_split(tiny_data_dir)

    def model_fn() -> torch.nn.Module:
        return DeepESD(in_hw=(4, 4), out_hw=(8, 8))

    cfg = TrainConfig(model="deepesd", kind="mse", lr=1e-3, batch_size=16)
    result = time_training(cfg, model_fn, fit, val, device="cuda", n_epochs=1)

    # The card's name as PyTorch reports it, and a positive amount of memory.
    assert result["device_name"] == torch.cuda.get_device_name(0)
    assert result["peak_card_gb"] > 0


def test_timing_report_table_and_speed_up():
    """Check the report: one table row per result, and the speed-up from the means."""

    # Two made-up results with the same batch size: 20 s on the processor and
    # 0.5 s on the card, so the card is 40 times faster.
    def result(device: str, mean: float, memory: float | None) -> dict:
        return {
            "seconds_per_epoch": [mean, mean],
            "mean_seconds": mean,
            "device": device,
            "device_name": f"a {device} device",
            "batch_size": 32,
            "n_days": 6570,
            "threads": 16,
            "torch_version": "2.15.0",
            "peak_card_gb": memory,
        }

    report = timing_report([result("cpu", 20.0, None), result("cuda", 0.5, 0.73)], "deepesd", "abc")

    # One row per result: 6,570 days in batches of 32 is 206 updates per epoch.
    assert "| Processor | 32 | 206 | 20.00 | – |" in report
    assert "| Graphics card | 32 | 206 | 0.50 | 0.73 |" in report

    # The speed-up is the ratio of the two means, rounded.
    assert "Batch size 32: the card is about 40 times faster" in report

    # The description says how many epochs were timed, and the commit is recorded.
    assert "mean of\n2 epochs" in report
    assert "`abc`" in report


def test_timing_report_without_a_pair_gives_no_speed_up():
    """Check that no speed-up is claimed when only one device was timed."""
    only_card = {
        "seconds_per_epoch": [0.5],
        "mean_seconds": 0.5,
        "device": "cuda",
        "device_name": "a card",
        "batch_size": 32,
        "n_days": 6570,
        "threads": 16,
        "torch_version": "2.15.0",
        "peak_card_gb": 0.73,
    }
    report = timing_report([only_card], "deepesd", "abc")

    # There is nothing to compare the card with, so no "times faster" sentence.
    assert "times faster" not in report
