# DeepESD: comparing learning rates

DeepESD trained at each learning rate from each seed, until early stopping ended
the run (patience 5, limit 600 epochs). Every number is the mean
squared error on the early-stopping years, 1979 to 1980, in mm². The test years
were not read. Produced by `scripts/lr_sweep.py`; the choice made from this table
is recorded in `docs/design.md`.

## Lowest early-stopping loss of each run

| Learning rate | Seed 0 | Seed 1 | Seed 2 | Epochs run | Seconds |
|---|---|---|---|---|---|
| 1e-04 | 31.06 | 30.66 | 30.18 | 156 to 198 | 60 to 77 |
| 3e-04 | 29.63 | 28.18 | 28.50 | 76 to 133 | 27 to 51 |
| 1e-03 | 28.67 | 28.45 | 28.18 | 40 to 57 | 15 to 23 |
| 3e-03 | 30.57 | 29.53 | 69.12 | 16 to 70 | 7 to 30 |
| 1e-02 | 69.12 | 69.12 | 69.12 | 27 to 30 | 10 to 12 |

For comparison, two predictions that ignore the day's weather, on the same years:

- the fitting years' mean map for the day's month: 68.74
- one map, the mean of all fitting days: 69.12

## Runs that stopped responding to their inputs

Everything DeepESD knows about a day passes through one feature map, the output of
its third convolution after ReLU. The table gives, for each run's final network,
the share of that feature map's values that are above zero over all early-stopping
days, and how much the predicted rainfall varies from day to day (the standard
deviation over days, averaged over cells).

| Learning rate | Seed | Lowest loss | Best epoch | Share above zero | Spread (mm) |
|---|---|---|---|---|---|
| 1e-04 | 0 | 31.06 | 151 | 0.793 | 5.27 |
| 1e-04 | 1 | 30.66 | 167 | 0.744 | 5.35 |
| 1e-04 | 2 | 30.18 | 193 | 0.834 | 5.35 |
| 3e-04 | 0 | 29.63 | 71 | 0.610 | 5.60 |
| 3e-04 | 1 | 28.18 | 128 | 0.567 | 5.68 |
| 3e-04 | 2 | 28.50 | 108 | 0.590 | 5.58 |
| 1e-03 | 0 | 28.67 | 36 | 0.479 | 5.47 |
| 1e-03 | 1 | 28.45 | 35 | 0.441 | 5.58 |
| 1e-03 | 2 | 28.18 | 52 | 0.539 | 5.57 |
| 3e-03 | 0 | 30.57 | 11 | 0.341 | 5.25 |
| 3e-03 | 1 | 29.53 | 22 | 0.526 | 5.46 |
| 3e-03 | 2 | 69.12 | 65 | 0.000 | 0.00 |
| 1e-02 | 0 | 69.12 | 25 | 0.000 | 0.00 |
| 1e-02 | 1 | 69.12 | 22 | 0.000 | 0.00 |
| 1e-02 | 2 | 69.12 | 25 | 0.000 | 0.00 |

In 4 of the 15 runs the feature map is zero for every day and
grid point. Those networks give the same map every day (spread 0.00), and their
loss is 69.12, against 69.12 for the mean map of all fitting days.
ReLU passes no gradient where its output is zero, so further training cannot
repair them.

## The same seed, run again

Learning rate 1e-03, seed 0, run 3 times with identical settings: 28.67 (41 epochs), 27.64 (75 epochs), 28.93 (36 epochs).

The same seed did not give the same result. PyTorch does not promise identical
results from run to run on a graphics card, because some of its routines there
are not deterministic; which routine is responsible was not looked into here.
The runs end at different epochs with different losses, so a difference of this
size between two runs is not evidence that one setting is better than another.

Code at commit `5e6b5899de5c40ae13c2b84fe0423d8100f0d70e`.
