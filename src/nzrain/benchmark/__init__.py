"""Evaluation code copied from the CORDEX-ML-Bench repository.

The two modules in this folder are the benchmark authors' own code (MIT
License), copied unchanged from https://github.com/WCRP-CORDEX/ml-benchmark at
commit 950e74927ca8af2898458e0e5dea4d2bf78e60f0:

- ``indices``: a number that describes one rainfall dataset at each grid cell,
  such as its mean or its mean yearly maximum.
- ``diagnostics``: comparisons of a prediction with the truth.

Using their code, not a rewrite of it, means the scores in this project are
computed the same way as the benchmark's. ``nzrain.evaluate`` calls it.
"""
