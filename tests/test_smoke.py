"""The simplest possible test: that the package can be imported at all."""


def test_import():
    """Check that ``nzrain`` imports, which proves the package is installed.

    If the environment is broken (say PyTorch is missing in CI), this fails with
    a clear message before any of the more detailed tests run.
    """
    # Importing is the whole test. The name is never used, so `noqa: F401` tells
    # Ruff not to report an unused import.
    import nzrain  # noqa: F401
