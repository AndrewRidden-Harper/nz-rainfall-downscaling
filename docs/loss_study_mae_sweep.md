# Comparing training settings on the early-stopping years

Each network was trained at several settings, from several random seeds, until
early stopping ended the run (limit 600 epochs). Two settings vary: the
learning rate, and early stopping's patience (the number of epochs in a row without
a new lowest loss after which training ends).
Every loss is the mean absolute error on the early-stopping years, 1979 to 1980, in mm/day, computed on the network's raw outputs.
The test years were not read. Produced by `scripts/settings_sweep.py`.

For comparison, predictions that ignore the day's weather, on the same years:

- the fitting years' median map for the day's month: mean absolute error 3.1596 mm/day
- the fitting years' mean map for the day's month: mean absolute error 4.2103 mm/day

The same seed does not give exactly the same run twice on the graphics card (see
`docs/lr_sweep.md`). Two runs that share a seed and differ only in patience start
from the same weights and see the days in the same order, but are not the same
training up to the point where the shorter one stops.

## U-Net, absolute error: lowest early-stopping loss by setting

Each row is one setting. The mean, the standard deviation (SD) and the range are
over that setting's runs, one per seed. MAE is the mean absolute error, in mm/day,
of the rainfall predicted by each run's best epoch for the early-stopping years
(mean over the runs; a dash for runs recorded before it was measured). A failed
run is one whose loss stopped being a finite number, and is left out of the other
columns. A dead run is one whose predictions are the same map every day. A run
reached the limit if the epoch limit, and not early stopping, ended it.

| Learning rate | Patience | Runs | Mean | SD between seeds | Lowest | Highest | MAE | Epochs run | Minutes per run | Failed runs | Dead runs | Reached the limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3e-04 | 30 | 5 | 1.8705 | 0.0059 | 1.8625 | 1.8767 | 1.870 | 60 to 86 | 2.3 to 3.2 | 0 | 0 | 0 |
| 1e-03 | 30 | 5 | 1.8628 | 0.0042 | 1.8580 | 1.8685 | 1.863 | 55 to 71 | 2.1 to 2.7 | 0 | 0 | 0 |
| 3e-03 | 30 | 5 | 1.8753 | 0.0129 | 1.8602 | 1.8924 | 1.875 | 72 to 118 | 2.7 to 4.4 | 0 | 0 | 0 |

## U-Net, absolute error: every run

The spread is how much a run's predicted rainfall varies from day to day: the
standard deviation over the early-stopping days, averaged over the cells. A spread
of 0 would mean the same map every day.

| Learning rate | Patience | Seed | Lowest loss | MAE | Best epoch | Epochs run | Seconds | Spread (mm) |
|---|---|---|---|---|---|---|---|---|
| 3e-04 | 30 | 0 | 1.8664 | 1.866 | 43 | 73 | 165 | 5.50 |
| 3e-04 | 30 | 1 | 1.8738 | 1.874 | 36 | 66 | 148 | 5.11 |
| 3e-04 | 30 | 2 | 1.8731 | 1.873 | 30 | 60 | 136 | 5.49 |
| 3e-04 | 30 | 3 | 1.8625 | 1.862 | 36 | 66 | 148 | 5.52 |
| 3e-04 | 30 | 4 | 1.8767 | 1.877 | 56 | 86 | 193 | 5.48 |
| 1e-03 | 30 | 0 | 1.8655 | 1.865 | 41 | 71 | 160 | 5.63 |
| 1e-03 | 30 | 1 | 1.8580 | 1.858 | 41 | 71 | 160 | 5.77 |
| 1e-03 | 30 | 2 | 1.8606 | 1.861 | 25 | 55 | 123 | 5.16 |
| 1e-03 | 30 | 3 | 1.8615 | 1.861 | 38 | 68 | 152 | 5.40 |
| 1e-03 | 30 | 4 | 1.8685 | 1.869 | 32 | 62 | 139 | 5.70 |
| 3e-03 | 30 | 0 | 1.8602 | 1.860 | 88 | 118 | 265 | 5.32 |
| 3e-03 | 30 | 1 | 1.8924 | 1.892 | 42 | 72 | 162 | 5.17 |
| 3e-03 | 30 | 2 | 1.8660 | 1.866 | 70 | 100 | 224 | 5.28 |
| 3e-03 | 30 | 3 | 1.8746 | 1.875 | 57 | 87 | 194 | 5.47 |
| 3e-03 | 30 | 4 | 1.8832 | 1.883 | 88 | 118 | 266 | 5.39 |

## U-Net, absolute error: the longer runs, cut off at a shorter patience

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
| 3e-04 | 30 | 5 | 1.8755 (35) | 1.8705 (51) | 1.8705 (70) |
| 1e-03 | 30 | 5 | 1.8648 (30) | 1.8635 (47) | 1.8628 (65) |
| 3e-03 | 30 | 5 | 1.9382 (21) | 1.8805 (68) | 1.8753 (99) |

## The machine

- Device: NVIDIA GeForce RTX 5080; PyTorch 2.15.0+cu132
- Peak card memory of one run: U-Net, absolute error 2.85 GB
- Code at commit `3bfebe4a0d836b347fffdd6915a18abc43d2ebec`

## Settings chosen

This section is written by hand; `scripts/settings_sweep.py report` keeps it when it writes the tables above again.

![A row for each setting of the U-Net trained on absolute error: a dot for each run's lowest early-stopping loss, and a line at the mean of the setting's runs](figures/sweep_unet_mae.png)

The table of the lowest early-stopping loss by setting as a chart. Each dot is the lowest early-stopping loss of one run. The line across a row is the mean of the setting's runs, and the number at the end of the row is that mean. `scripts/study_figures.py` draws the chart from the saved runs.

**U-Net trained with absolute error: learning rate 1e-3, patience 30, 5 runs (seeds 0 to 4), limit 300 epochs.** These runs belong to the side study of the loss (`docs/loss_study.md`) and are scored on the early-stopping years only.

- The rule is the one written out in `docs/unet_bg_sweep.md`, applied to this loss's own value on the early-stopping years.
- The lowest mean is at learning rate 1e-3 with patience 30: 1.8628 mm/day, against 1.8705 at 3e-4 and 1.8753 at 3e-3. Both differences are larger than the spread between seeds at 1e-3 (0.0042).
- No run failed at any setting, so the second part of the rule does not apply.
- At 1e-3, a patience of 15 gives 1.8635: one of the five runs (seed 0) would have ended before its lowest loss. The difference, 0.0006, is about a seventh of the spread between seeds. That is not a tie in the sense used for the other networks (identical runs, or a hundredth of the spread), so the lower mean decides and the patience is 30.
- The five runs of the study are trained again at this setting, because the comparison keeps no networks. Training on the graphics card is not exactly repeatable, so they are not the comparison's five runs.

**The choice and the loss are not independent.** The setting was chosen for giving a low loss on 1979 to 1980, and the lowest value of each run is picked from many epochs measured on those same two years, so a loss on those years flatters the network a little. The test years played no part, and the runs of this study are not scored on them.
