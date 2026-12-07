# Comparing training settings on the early-stopping years

Each network was trained at several settings, from several random seeds, until
early stopping ended the run (limit 600 epochs). Two settings vary: the
learning rate, and early stopping's patience (the number of epochs in a row without
a new lowest loss after which training ends). Every loss is the mean squared error
on the early-stopping years, 1979 to 1980, in mm², computed on the network's raw
outputs. The test years were not read. Produced by `scripts/settings_sweep.py`.

For comparison, two predictions that ignore the day's weather, on the same years:

- the fitting years' mean map for the day's month: 68.74
- one map, the mean of all fitting days: 69.12

The same seed does not give exactly the same run twice on the graphics card (see
`docs/lr_sweep.md`). Two runs that share a seed and differ only in patience start
from the same weights and see the days in the same order, but are not the same
training up to the point where the shorter one stops.

## U-Net: lowest early-stopping loss by setting

Each row is one setting. The mean, the standard deviation (SD) and the range are
over that setting's runs, one per seed. A dead run is one whose predictions are
the same map every day. A run reached the limit if the epoch limit, and not early
stopping, ended it.

| Learning rate | Patience | Runs | Mean | SD between seeds | Lowest | Highest | Epochs run | Minutes per run | Dead runs | Reached the limit |
|---|---|---|---|---|---|---|---|---|---|---|
| 3e-04 | 5 | 5 | 25.40 | 0.28 | 25.12 | 25.86 | 28 to 42 | 3.8 to 5.7 | 0 | 0 |
| 3e-04 | 15 | 5 | 25.17 | 0.14 | 24.97 | 25.31 | 41 to 52 | 5.5 to 7.0 | 0 | 0 |
| 3e-04 | 30 | 5 | 25.16 | 0.14 | 25.06 | 25.40 | 63 to 78 | 6.8 to 10.7 | 0 | 0 |
| 1e-03 | 5 | 5 | 25.51 | 0.26 | 25.35 | 25.97 | 19 to 40 | 2.6 to 5.4 | 0 | 0 |
| 1e-03 | 15 | 5 | 25.05 | 0.14 | 24.83 | 25.21 | 36 to 53 | 4.8 to 7.1 | 0 | 0 |
| 1e-03 | 30 | 5 | 25.05 | 0.17 | 24.89 | 25.34 | 50 to 71 | 6.8 to 9.3 | 0 | 0 |
| 3e-03 | 5 | 5 | 26.35 | 0.51 | 25.47 | 26.75 | 23 to 47 | 3.1 to 6.3 | 0 | 0 |
| 3e-03 | 15 | 5 | 25.49 | 0.33 | 25.12 | 25.87 | 40 to 79 | 5.4 to 10.6 | 0 | 0 |
| 3e-03 | 30 | 5 | 25.32 | 0.30 | 24.87 | 25.66 | 82 to 109 | 5.0 to 13.4 | 0 | 0 |

45 of the 45 runs shared the card with other runs training at the
same time, which lengthens their times. The number of epochs is not affected.
The time of one epoch of a run on its own is in `docs/timing.md`.

## U-Net: every run

The spread is how much a run's predicted rainfall varies from day to day: the
standard deviation over the early-stopping days, averaged over the cells. A spread
of 0 would mean the same map every day.

| Learning rate | Patience | Seed | Lowest loss | Best epoch | Epochs run | Seconds | Spread (mm) |
|---|---|---|---|---|---|---|---|
| 3e-04 | 5 | 0 | 25.24 | 35 | 40 | 324 | 6.43 |
| 3e-04 | 5 | 1 | 25.12 | 37 | 42 | 341 | 6.12 |
| 3e-04 | 5 | 2 | 25.46 | 23 | 28 | 227 | 6.24 |
| 3e-04 | 5 | 3 | 25.31 | 25 | 30 | 244 | 5.96 |
| 3e-04 | 5 | 4 | 25.86 | 26 | 31 | 251 | 6.28 |
| 3e-04 | 15 | 0 | 25.25 | 35 | 50 | 402 | 6.24 |
| 3e-04 | 15 | 1 | 24.97 | 35 | 50 | 403 | 6.04 |
| 3e-04 | 15 | 2 | 25.31 | 37 | 52 | 419 | 6.00 |
| 3e-04 | 15 | 3 | 25.09 | 26 | 41 | 332 | 6.08 |
| 3e-04 | 15 | 4 | 25.23 | 29 | 44 | 357 | 6.17 |
| 3e-04 | 30 | 0 | 25.13 | 48 | 78 | 640 | 6.13 |
| 3e-04 | 30 | 1 | 25.06 | 35 | 65 | 532 | 5.96 |
| 3e-04 | 30 | 2 | 25.14 | 33 | 63 | 515 | 5.89 |
| 3e-04 | 30 | 3 | 25.08 | 37 | 67 | 471 | 6.19 |
| 3e-04 | 30 | 4 | 25.40 | 47 | 77 | 410 | 6.04 |
| 1e-03 | 5 | 0 | 25.97 | 14 | 19 | 154 | 5.86 |
| 1e-03 | 5 | 1 | 25.39 | 20 | 25 | 203 | 6.07 |
| 1e-03 | 5 | 2 | 25.41 | 35 | 40 | 322 | 5.68 |
| 1e-03 | 5 | 3 | 25.40 | 18 | 23 | 186 | 5.91 |
| 1e-03 | 5 | 4 | 25.35 | 19 | 24 | 195 | 5.71 |
| 1e-03 | 15 | 0 | 25.21 | 31 | 46 | 371 | 5.95 |
| 1e-03 | 15 | 1 | 25.06 | 21 | 36 | 291 | 6.19 |
| 1e-03 | 15 | 2 | 24.83 | 28 | 43 | 347 | 5.90 |
| 1e-03 | 15 | 3 | 25.14 | 38 | 53 | 427 | 5.87 |
| 1e-03 | 15 | 4 | 25.03 | 29 | 44 | 357 | 5.82 |
| 1e-03 | 30 | 0 | 25.01 | 39 | 69 | 559 | 6.23 |
| 1e-03 | 30 | 1 | 25.34 | 20 | 50 | 407 | 6.23 |
| 1e-03 | 30 | 2 | 25.00 | 28 | 58 | 473 | 5.84 |
| 1e-03 | 30 | 3 | 25.02 | 33 | 63 | 512 | 6.01 |
| 1e-03 | 30 | 4 | 24.89 | 41 | 71 | 552 | 5.92 |
| 3e-03 | 5 | 0 | 26.58 | 22 | 27 | 220 | 6.28 |
| 3e-03 | 5 | 1 | 26.75 | 20 | 25 | 203 | 5.44 |
| 3e-03 | 5 | 2 | 25.47 | 42 | 47 | 379 | 6.31 |
| 3e-03 | 5 | 3 | 26.46 | 18 | 23 | 186 | 5.82 |
| 3e-03 | 5 | 4 | 26.49 | 22 | 27 | 220 | 6.06 |
| 3e-03 | 15 | 0 | 25.87 | 44 | 59 | 474 | 5.92 |
| 3e-03 | 15 | 1 | 25.64 | 54 | 69 | 554 | 5.76 |
| 3e-03 | 15 | 2 | 25.17 | 64 | 79 | 637 | 6.13 |
| 3e-03 | 15 | 3 | 25.12 | 57 | 72 | 584 | 5.93 |
| 3e-03 | 15 | 4 | 25.65 | 25 | 40 | 327 | 5.89 |
| 3e-03 | 30 | 0 | 25.46 | 68 | 98 | 799 | 5.93 |
| 3e-03 | 30 | 1 | 25.43 | 73 | 103 | 802 | 5.80 |
| 3e-03 | 30 | 2 | 25.66 | 52 | 82 | 436 | 5.91 |
| 3e-03 | 30 | 3 | 25.19 | 79 | 109 | 351 | 5.70 |
| 3e-03 | 30 | 4 | 24.87 | 69 | 99 | 297 | 6.20 |

## U-Net: the longer runs, cut off at a shorter patience

Early stopping looks only at the list of losses, one per epoch. So a run with a
long patience also shows what a shorter patience would have done with exactly the
same training: its list of losses is read from the start and cut off where that
many epochs in a row had passed without a new lowest loss. Each cell gives the
mean over the setting's runs of the lowest loss, and in brackets of the epochs run.

Cutting a run off earlier can never give a lower loss on these years than letting
it go on, because the lowest value is then taken from fewer epochs. Part of each
difference is therefore the effect of picking the lowest of more values measured
on the same two years, and not all of it would carry over to other years.

| Learning rate | Patience as run | Runs | Cut off at 5 | Cut off at 15 | As run |
|---|---|---|---|---|---|
| 3e-04 | 15 | 5 | 25.38 (31) | – | 25.17 (47) |
| 3e-04 | 30 | 5 | 25.52 (28) | 25.21 (51) | 25.16 (70) |
| 1e-03 | 15 | 5 | 25.35 (23) | – | 25.05 (44) |
| 1e-03 | 30 | 5 | 25.62 (22) | 25.09 (44) | 25.05 (62) |
| 3e-03 | 15 | 5 | 26.67 (24) | – | 25.49 (64) |
| 3e-03 | 30 | 5 | 26.88 (22) | 25.35 (78) | 25.32 (98) |

## DeepESD: lowest early-stopping loss by setting

Each row is one setting. The mean, the standard deviation (SD) and the range are
over that setting's runs, one per seed. A dead run is one whose predictions are
the same map every day. A run reached the limit if the epoch limit, and not early
stopping, ended it.

| Learning rate | Patience | Runs | Mean | SD between seeds | Lowest | Highest | Epochs run | Minutes per run | Dead runs | Reached the limit |
|---|---|---|---|---|---|---|---|---|---|---|
| 3e-04 | 15 | 10 | 27.46 | 0.22 | 27.17 | 27.80 | 160 to 281 | 1.4 to 10.6 | 0 | 0 |
| 3e-04 | 30 | 10 | 27.17 | 0.20 | 26.80 | 27.45 | 259 to 412 | 1.8 to 15.8 | 0 | 0 |

17 of the 20 runs shared the card with other runs training at the
same time, which lengthens their times. The number of epochs is not affected.
The time of one epoch of a run on its own is in `docs/timing.md`.

## DeepESD: every run

The spread is how much a run's predicted rainfall varies from day to day: the
standard deviation over the early-stopping days, averaged over the cells. A spread
of 0 would mean the same map every day.

| Learning rate | Patience | Seed | Lowest loss | Best epoch | Epochs run | Seconds | Spread (mm) |
|---|---|---|---|---|---|---|---|
| 3e-04 | 15 | 0 | 27.64 | 188 | 203 | 83 | 5.77 |
| 3e-04 | 15 | 1 | 27.40 | 211 | 226 | 91 | 5.73 |
| 3e-04 | 15 | 2 | 27.41 | 214 | 229 | 94 | 5.77 |
| 3e-04 | 15 | 3 | 27.17 | 227 | 242 | 549 | 5.78 |
| 3e-04 | 15 | 4 | 27.80 | 150 | 165 | 377 | 5.72 |
| 3e-04 | 15 | 5 | 27.27 | 233 | 248 | 566 | 5.83 |
| 3e-04 | 15 | 6 | 27.23 | 266 | 281 | 636 | 5.79 |
| 3e-04 | 15 | 7 | 27.58 | 203 | 218 | 492 | 5.79 |
| 3e-04 | 15 | 8 | 27.38 | 229 | 244 | 555 | 5.92 |
| 3e-04 | 15 | 9 | 27.76 | 145 | 160 | 365 | 5.53 |
| 3e-04 | 30 | 0 | 26.88 | 382 | 412 | 945 | 5.83 |
| 3e-04 | 30 | 1 | 27.34 | 271 | 301 | 680 | 5.73 |
| 3e-04 | 30 | 2 | 27.26 | 242 | 272 | 465 | 5.74 |
| 3e-04 | 30 | 3 | 27.15 | 278 | 308 | 368 | 5.88 |
| 3e-04 | 30 | 4 | 27.25 | 281 | 311 | 267 | 5.86 |
| 3e-04 | 30 | 5 | 27.15 | 299 | 329 | 240 | 5.79 |
| 3e-04 | 30 | 6 | 27.29 | 290 | 320 | 130 | 5.86 |
| 3e-04 | 30 | 7 | 27.10 | 312 | 342 | 139 | 5.69 |
| 3e-04 | 30 | 8 | 27.45 | 229 | 259 | 108 | 5.84 |
| 3e-04 | 30 | 9 | 26.80 | 333 | 363 | 144 | 5.87 |

## DeepESD: the longer runs, cut off at a shorter patience

Early stopping looks only at the list of losses, one per epoch. So a run with a
long patience also shows what a shorter patience would have done with exactly the
same training: its list of losses is read from the start and cut off where that
many epochs in a row had passed without a new lowest loss. Each cell gives the
mean over the setting's runs of the lowest loss, and in brackets of the epochs run.

Cutting a run off earlier can never give a lower loss on these years than letting
it go on, because the lowest value is then taken from fewer epochs. Part of each
difference is therefore the effect of picking the lowest of more values measured
on the same two years, and not all of it would carry over to other years.

| Learning rate | Patience as run | Runs | Cut off at 5 | Cut off at 15 | As run |
|---|---|---|---|---|---|
| 3e-04 | 15 | 10 | 28.68 (105) | – | 27.46 (222) |
| 3e-04 | 30 | 10 | 28.58 (108) | 27.48 (215) | 27.17 (322) |

## DeepESD: the final runs beside runs with a longer patience

The final runs are those whose scores are in `docs/results.md`. They are listed
here from their saved records and were not trained again. The runs with a longer
patience were made for this comparison only and were not scored on the test years.
Each cell gives a run's lowest early-stopping loss, and in brackets the epochs run.

| Learning rate | Seed | Final run | Its patience | New run, patience 15 | New run, patience 30 |
|---|---|---|---|---|---|
| 3e-04 | 0 | 28.48 (110) | 5 | 27.64 (203) | 26.88 (412) |
| 3e-04 | 1 | 28.93 (91) | 5 | 27.40 (226) | 27.34 (301) |
| 3e-04 | 2 | 30.52 (62) | 5 | 27.41 (229) | 27.26 (272) |
| 3e-04 | 3 | 28.92 (94) | 5 | 27.17 (242) | 27.15 (308) |
| 3e-04 | 4 | 28.11 (127) | 5 | 27.80 (165) | 27.25 (311) |
| 3e-04 | 5 | 29.56 (76) | 5 | 27.27 (248) | 27.15 (329) |
| 3e-04 | 6 | 28.63 (100) | 5 | 27.23 (281) | 27.29 (320) |
| 3e-04 | 7 | 29.66 (80) | 5 | 27.58 (218) | 27.10 (342) |
| 3e-04 | 8 | 29.79 (67) | 5 | 27.38 (244) | 27.45 (259) |
| 3e-04 | 9 | 28.59 (110) | 5 | 27.76 (160) | 26.80 (363) |
| Mean over the seeds | | 29.12 (SD 0.74) | | 27.46 (SD 0.22) | 27.17 (SD 0.20) |

## The machine

- Device: NVIDIA GeForce RTX 5080; PyTorch 2.15.0+cu132
- Peak card memory of one run: U-Net 2.85 GB, DeepESD 0.68 GB
- Code at commit `684fb35bc96e9bee7fe8eac88a6f92d5b5ef8d6e`, `3e23f228a7e15e60df31e6e0b033ca3e8b4a71fb`

## Settings chosen

This section is written by hand; `scripts/settings_sweep.py report` keeps it when it writes the tables above again.

![A row for each setting of the U-Net: a dot for each run's lowest early-stopping loss, and a line at the mean of the setting's runs](figures/sweep_unet.png)

![A row for each setting of DeepESD: a dot for each run's lowest early-stopping loss, and a line at the mean of the setting's runs](figures/sweep_deepesd.png)

The two tables of the lowest early-stopping loss by setting as charts: the U-Net's, and then DeepESD's. Each dot is the lowest early-stopping loss of one run. The line across a row is the mean of the setting's runs, and the number at the end of the row is that mean. `scripts/study_figures.py` draws both charts from the saved runs.

**U-Net with squared error: learning rate 1e-3, patience 15, 10 runs (seeds 0 to 9), limit 300 epochs.**

- The rule was set before the comparison was run: take the setting with the lowest mean loss over the seeds; if two settings are within the spread between seeds, take the one further from any setting at which runs failed.
- The lowest mean is at learning rate 1e-3, with patience 30: 25.052, against 25.053 with patience 15. The two differ by 0.001 mm², about a hundredth of the spread between seeds (0.14), so they are tied, and the shorter patience was taken: its runs took 36 to 53 epochs, against 50 to 71. Taking the shorter of two tied patience values is a tie-break that was added when this comparison was read. It was not part of the rule as set beforehand, which by its first part alone would have given patience 30.
- No run failed at any setting, so the second part of the rule did not apply.
- 3e-4 with patience 15 (25.17) is within the spread between seeds of the setting chosen (standard deviation 0.14). The two are not told apart by this comparison.
- The longest run at the chosen setting took 53 epochs, far below the limit of 300.

**DeepESD: patience 15, the same as the U-Net's; learning rate 3e-4 as before; 10 new runs.** DeepESD's first 10 runs, with patience 5, had already been scored on the test years when this comparison was made. The tables above show what patience 5 cost those runs on the early-stopping years: a mean lowest loss of 29.12, against 27.46 in new runs with patience 15 and 27.17 with patience 30. Patience 15 was taken so that the two networks stop by the same rule; DeepESD's loss is still a little lower at 30, by more than the spread between seeds (about 0.30 against 0.20 to 0.22). The network was then trained 10 more times with patience 15 and scored on the test years once. The first runs and their scores are kept, and `docs/results.md` reports both sets. No test-year score entered the decision.

**The choice and the loss are not independent.** The settings were chosen for giving the lowest loss on 1979 to 1980, so the loss of the chosen setting on those years flatters it a little. The test years played no part.
