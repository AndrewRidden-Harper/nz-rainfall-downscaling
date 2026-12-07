# Comparing training settings on the early-stopping years

Each network was trained at several settings, from several random seeds, until
early stopping ended the run (limit 600 epochs). Two settings vary: the
learning rate, and early stopping's patience (the number of epochs in a row without
a new lowest loss after which training ends).
Every loss is the mean negative log-likelihood of the rainfall of the early-stopping years, 1979 to 1980, under the predicted Bernoulli-gamma distributions, averaged over days and cells. It has no simple unit, and lower is better.
The test years were not read. Produced by `scripts/settings_sweep.py`.

For comparison, predictions that ignore the day's weather, on the same years:

- the fitting years' mean map for the day's month: mean absolute error 4.210 mm/day
- one fixed Bernoulli-gamma distribution for each cell and calendar month, fitted to the fitting years by matching moments: negative log-likelihood 1.6914

The same seed does not give exactly the same run twice on the graphics card (see
`docs/lr_sweep.md`). Two runs that share a seed and differ only in patience start
from the same weights and see the days in the same order, but are not the same
training up to the point where the shorter one stops.

## U-Net, Bernoulli-gamma: lowest early-stopping loss by setting

Each row is one setting. The mean, the standard deviation (SD) and the range are
over that setting's runs, one per seed. MAE is the mean absolute error, in mm/day,
of the rainfall predicted by each run's best epoch for the early-stopping years
(mean over the runs; a dash for runs recorded before it was measured). A failed
run is one whose loss stopped being a finite number, and is left out of the other
columns. A dead run is one whose predictions are the same map every day. A run
reached the limit if the epoch limit, and not early stopping, ended it.

| Learning rate | Patience | Runs | Mean | SD between seeds | Lowest | Highest | MAE | Epochs run | Minutes per run | Failed runs | Dead runs | Reached the limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3e-04 | 30 | 5 | 1.2481 | 0.0027 | 1.2450 | 1.2507 | 2.048 | 51 to 61 | 2.0 to 2.4 | 0 | 0 | 0 |
| 1e-03 | 30 | 5 | 1.2438 | 0.0018 | 1.2411 | 1.2457 | 2.001 | 44 to 53 | 1.7 to 2.0 | 0 | 0 | 0 |
| 3e-03 | 30 | 5 | 1.2451 | 0.0027 | 1.2416 | 1.2479 | 2.036 | 63 to 167 | 2.4 to 6.5 | 0 | 0 | 0 |

## U-Net, Bernoulli-gamma: every run

The spread is how much a run's predicted rainfall varies from day to day: the
standard deviation over the early-stopping days, averaged over the cells. A spread
of 0 would mean the same map every day.

| Learning rate | Patience | Seed | Lowest loss | MAE | Best epoch | Epochs run | Seconds | Spread (mm) |
|---|---|---|---|---|---|---|---|---|
| 3e-04 | 30 | 0 | 1.2507 | 2.052 | 22 | 52 | 123 | 5.68 |
| 3e-04 | 30 | 1 | 1.2499 | 2.117 | 23 | 53 | 129 | 6.62 |
| 3e-04 | 30 | 2 | 1.2454 | 2.017 | 21 | 51 | 121 | 6.24 |
| 3e-04 | 30 | 3 | 1.2496 | 2.012 | 31 | 61 | 145 | 6.01 |
| 3e-04 | 30 | 4 | 1.2450 | 2.043 | 30 | 60 | 139 | 5.97 |
| 1e-03 | 30 | 0 | 1.2457 | 2.010 | 22 | 52 | 120 | 5.99 |
| 1e-03 | 30 | 1 | 1.2432 | 1.982 | 20 | 50 | 117 | 5.72 |
| 1e-03 | 30 | 2 | 1.2411 | 2.017 | 23 | 53 | 123 | 6.32 |
| 1e-03 | 30 | 3 | 1.2438 | 2.002 | 19 | 49 | 114 | 5.63 |
| 1e-03 | 30 | 4 | 1.2451 | 1.994 | 14 | 44 | 103 | 5.56 |
| 3e-03 | 30 | 0 | 1.2416 | 1.994 | 91 | 121 | 281 | 6.03 |
| 3e-03 | 30 | 1 | 1.2476 | 2.018 | 39 | 69 | 161 | 6.30 |
| 3e-03 | 30 | 2 | 1.2437 | 2.028 | 137 | 167 | 387 | 6.16 |
| 3e-03 | 30 | 3 | 1.2448 | 2.098 | 47 | 77 | 179 | 7.04 |
| 3e-03 | 30 | 4 | 1.2479 | 2.042 | 33 | 63 | 146 | 5.92 |

## U-Net, Bernoulli-gamma: the longer runs, cut off at a shorter patience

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
| 3e-04 | 30 | 5 | 1.2489 (27) | 1.2481 (40) | 1.2481 (55) |
| 1e-03 | 30 | 5 | 1.2444 (23) | 1.2438 (35) | 1.2438 (50) |
| 3e-03 | 30 | 5 | 1.2546 (26) | 1.2467 (59) | 1.2451 (99) |

## The machine

- Device: NVIDIA GeForce RTX 5080; PyTorch 2.15.0+cu132
- Peak card memory of one run: U-Net, Bernoulli-gamma 2.85 GB
- Code at commit `52f4df56a553fd26dacbcc74f2b0f50b143c66f7`

## Settings chosen

This section is written by hand; `scripts/settings_sweep.py report` keeps it when it writes the tables above again.

![A row for each setting of the Bernoulli-gamma U-Net: a dot for each run's lowest early-stopping loss, and a line at the mean of the setting's runs](figures/sweep_unet_bg.png)

The table of the lowest early-stopping loss by setting as a chart. Each dot is the lowest early-stopping loss of one run. The line across a row is the mean of the setting's runs, and the number at the end of the row is that mean. `scripts/study_figures.py` draws the chart from the saved runs.

**U-Net with the Bernoulli-gamma output: learning rate 1e-3, patience 15, 10 runs (seeds 0 to 9), limit 300 epochs.**

The choice was made on the early-stopping years, 1979 to 1980, from the 15 runs above. These are also the settings of the U-Net trained with squared error (`docs/unet_sweep.md`).

### The rule

The rule was set before the comparison was run. It is the one used for the squared-error U-Net, with that comparison's tie-break written in:

1. take the setting with the lowest mean loss over the seeds;
2. if two settings are within the spread between seeds, take the one further from any setting at which runs failed (a loss that is not a finite number, or the same output every day);
3. among patience values that tie, take the shortest.

### How it was applied

1. **The lowest mean is at learning rate 1e-3: 1.2438.** The other two give 1.2451 (3e-3) and 1.2481 (3e-4).
2. **No run failed at any learning rate**, so part 2 of the rule has no setting to move away from, and the lowest mean decides.
3. **Patience 15.** At 1e-3, patience 15 and patience 30 give the same result: the five runs are the same up to their lowest loss, because none reached a new low after a gap of more than 15 epochs. They tie, and part 3 takes the shorter. Patience 5 does not tie with them: it would have ended one run of the five before its lowest loss (seed 2, by 0.0029), which raises the mean to 1.2444.

### What to keep in mind

- **The comparison does not tell 1e-3 and 3e-3 apart.** Their means differ by 0.0013, less than the spread between seeds (0.0018 and 0.0027). The mean at 3e-4 is 0.0043 above that of 1e-3, about one and a half times the larger spread.
- **Runs at 3e-3 take longer.** They ran for 63 to 167 epochs (2.4 to 6.5 minutes), against 44 to 53 at 1e-3 (1.7 to 2.0 minutes).
- **Five runs without a failure do not show that a setting never fails.** The ten final runs are a further check of 1e-3: none failed, they took 32 to 39 epochs, and their lowest loss is 1.2420 to 1.2512 (mean 1.2470). Their record and their scores are in `docs/results.md`.
- A run at 1e-3 took under 5 minutes, so by the design's rule for repeat runs the network is trained 10 times.

**The choice and the loss are not independent.** The settings were chosen for giving a low loss on 1979 to 1980, and the lowest value of each run is picked from many epochs measured on those same two years, so a loss on those years flatters the network a little. The test years played no part.
