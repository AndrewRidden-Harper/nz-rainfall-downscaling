# Comparing training settings on the early-stopping years

Each network was trained at several settings, from several random seeds, until
early stopping ended the run (limit 600 epochs). Two settings vary: the
learning rate, and early stopping's patience (the number of epochs in a row without
a new lowest loss after which training ends).
Every loss is the mean squared error on the early-stopping years, 1979 to 1980, between the network's raw output and log(1 + rain). It has no simple unit, and lower is better.
The test years were not read. Produced by `scripts/settings_sweep.py`.

For comparison, predictions that ignore the day's weather, on the same years:

- the fitting years' mean of log(1 + rain) for the day's month: mean squared error on that scale 0.8647

The same seed does not give exactly the same run twice on the graphics card (see
`docs/lr_sweep.md`). Two runs that share a seed and differ only in patience start
from the same weights and see the days in the same order, but are not the same
training up to the point where the shorter one stops.

## U-Net, squared error on log(1 + rain): lowest early-stopping loss by setting

Each row is one setting. The mean, the standard deviation (SD) and the range are
over that setting's runs, one per seed. MAE is the mean absolute error, in mm/day,
of the rainfall predicted by each run's best epoch for the early-stopping years
(mean over the runs; a dash for runs recorded before it was measured). A failed
run is one whose loss stopped being a finite number, and is left out of the other
columns. A dead run is one whose predictions are the same map every day. A run
reached the limit if the epoch limit, and not early stopping, ended it.

| Learning rate | Patience | Runs | Mean | SD between seeds | Lowest | Highest | MAE | Epochs run | Minutes per run | Failed runs | Dead runs | Reached the limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3e-04 | 30 | 5 | 0.2519 | 0.0018 | 0.2505 | 0.2548 | 1.895 | 52 to 63 | 1.9 to 2.4 | 0 | 0 | 0 |
| 1e-03 | 30 | 5 | 0.2524 | 0.0017 | 0.2509 | 0.2552 | 1.902 | 51 to 58 | 1.9 to 2.2 | 0 | 0 | 0 |
| 3e-03 | 30 | 5 | 0.2516 | 0.0047 | 0.2451 | 0.2557 | 1.900 | 70 to 119 | 2.6 to 4.4 | 0 | 0 | 0 |

## U-Net, squared error on log(1 + rain): every run

The spread is how much a run's predicted rainfall varies from day to day: the
standard deviation over the early-stopping days, averaged over the cells. A spread
of 0 would mean the same map every day.

| Learning rate | Patience | Seed | Lowest loss | MAE | Best epoch | Epochs run | Seconds | Spread (mm) |
|---|---|---|---|---|---|---|---|---|
| 3e-04 | 30 | 0 | 0.2548 | 1.890 | 33 | 63 | 142 | 5.02 |
| 3e-04 | 30 | 1 | 0.2513 | 1.896 | 23 | 53 | 118 | 5.10 |
| 3e-04 | 30 | 2 | 0.2505 | 1.899 | 26 | 56 | 125 | 5.11 |
| 3e-04 | 30 | 3 | 0.2507 | 1.900 | 22 | 52 | 116 | 5.46 |
| 3e-04 | 30 | 4 | 0.2520 | 1.890 | 29 | 59 | 131 | 5.22 |
| 1e-03 | 30 | 0 | 0.2522 | 1.896 | 26 | 56 | 124 | 5.32 |
| 1e-03 | 30 | 1 | 0.2523 | 1.911 | 23 | 53 | 117 | 6.14 |
| 1e-03 | 30 | 2 | 0.2509 | 1.893 | 26 | 56 | 124 | 5.24 |
| 1e-03 | 30 | 3 | 0.2512 | 1.904 | 21 | 51 | 114 | 5.24 |
| 1e-03 | 30 | 4 | 0.2552 | 1.905 | 28 | 58 | 129 | 5.18 |
| 3e-03 | 30 | 0 | 0.2484 | 1.886 | 45 | 75 | 167 | 5.52 |
| 3e-03 | 30 | 1 | 0.2534 | 1.895 | 89 | 119 | 264 | 4.89 |
| 3e-03 | 30 | 2 | 0.2557 | 1.933 | 40 | 70 | 156 | 4.67 |
| 3e-03 | 30 | 3 | 0.2557 | 1.904 | 64 | 94 | 209 | 5.29 |
| 3e-03 | 30 | 4 | 0.2451 | 1.883 | 89 | 119 | 265 | 5.58 |

## U-Net, squared error on log(1 + rain): the longer runs, cut off at a shorter patience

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
| 3e-04 | 30 | 5 | 0.2519 (29) | 0.2519 (42) | 0.2519 (57) |
| 1e-03 | 30 | 5 | 0.2533 (24) | 0.2524 (40) | 0.2524 (55) |
| 3e-03 | 30 | 5 | 0.2610 (28) | 0.2531 (59) | 0.2516 (95) |

## The machine

- Device: NVIDIA GeForce RTX 5080; PyTorch 2.15.0+cu132
- Peak card memory of one run: U-Net, squared error on log(1 + rain) 2.85 GB
- Code at commit `3bfebe4a0d836b347fffdd6915a18abc43d2ebec`

## Settings chosen

This section is written by hand; `scripts/settings_sweep.py report` keeps it when it writes the tables above again.

![A row for each setting of the U-Net trained on squared error on log(1 + rain): a dot for each run's lowest early-stopping loss, and a line at the mean of the setting's runs](figures/sweep_unet_logmse.png)

The table of the lowest early-stopping loss by setting as a chart. Each dot is the lowest early-stopping loss of one run. The line across a row is the mean of the setting's runs, and the number at the end of the row is that mean. `scripts/study_figures.py` draws the chart from the saved runs.

**U-Net trained with squared error on log(1 + rain): learning rate 3e-3, patience 30, 5 runs (seeds 0 to 4), limit 300 epochs.** These runs belong to the side study of the loss (`docs/loss_study.md`) and are scored on the early-stopping years only.

- The rule is the one written out in `docs/unet_bg_sweep.md`, applied to this loss's own value on the early-stopping years.
- The lowest mean is at learning rate 3e-3 with patience 30: 0.2516, against 0.2519 at 3e-4 and 0.2524 at 1e-3.
- **The comparison does not tell the three learning rates apart.** The differences (0.0002 and 0.0007) are far smaller than the spread between seeds (0.0017 to 0.0047). No run failed at any setting, so the second part of the rule has no failed run to steer away from, and the first part decides.
- At 3e-3, a patience of 15 gives 0.2531, which is 0.0014 above patience 30, about a third of the spread between seeds. That is not a tie, so the patience is 30.
- 3e-3 has the widest spread between seeds of the three (0.0047, against 0.0018 and 0.0017) and the longest runs (70 to 119 epochs). If one of the study's five runs fails, the rule is applied again and the write-up says so.
- The five runs of the study are trained again at this setting, because the comparison keeps no networks. Training on the graphics card is not exactly repeatable, so they are not the comparison's five runs.

**The choice and the loss are not independent.** The setting was chosen for giving a low loss on 1979 to 1980, and the lowest value of each run is picked from many epochs measured on those same two years, so a loss on those years flatters the network a little. The test years played no part, and the runs of this study are not scored on them.
