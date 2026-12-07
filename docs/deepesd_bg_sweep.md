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

## DeepESD, Bernoulli-gamma: lowest early-stopping loss by setting

Each row is one setting. The mean, the standard deviation (SD) and the range are
over that setting's runs, one per seed. MAE is the mean absolute error, in mm/day,
of the rainfall predicted by each run's best epoch for the early-stopping years
(mean over the runs; a dash for runs recorded before it was measured). A failed
run is one whose loss stopped being a finite number, and is left out of the other
columns. A dead run is one whose predictions are the same map every day. A run
reached the limit if the epoch limit, and not early stopping, ended it.

| Learning rate | Patience | Runs | Mean | SD between seeds | Lowest | Highest | MAE | Epochs run | Minutes per run | Failed runs | Dead runs | Reached the limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-04 | 30 | 5 | 1.3007 | 0.0021 | 1.2985 | 1.3034 | 2.128 | 231 to 250 | 3.1 to 3.3 | 0 | 0 | 0 |
| 3e-04 | 30 | 5 | 1.2989 | 0.0021 | 1.2956 | 1.3007 | 2.118 | 87 to 106 | 1.1 to 1.3 | 0 | 0 | 0 |
| 1e-03 | 30 | 5 | 1.3854 | 0.1706 | 1.3035 | 1.6903 | 2.569 | 51 to 445 | 0.6 to 6.0 | 0 | 1 | 0 |
| 3e-03 | 30 | 5 | 1.6150 | 0.1683 | 1.3140 | 1.6903 | 3.758 | 48 to 221 | 0.6 to 2.8 | 0 | 4 | 0 |
| 1e-02 | 30 | 5 | 1.6904 | 0.0000 | 1.6904 | 1.6905 | 4.147 | 106 to 226 | 1.3 to 3.0 | 0 | 5 | 0 |

## DeepESD, Bernoulli-gamma: every run

The spread is how much a run's predicted rainfall varies from day to day: the
standard deviation over the early-stopping days, averaged over the cells. A spread
of 0 would mean the same map every day.

| Learning rate | Patience | Seed | Lowest loss | MAE | Best epoch | Epochs run | Seconds | Spread (mm) |
|---|---|---|---|---|---|---|---|---|
| 1e-04 | 30 | 0 | 1.2985 | 2.142 | 206 | 236 | 193 | 5.34 |
| 1e-04 | 30 | 1 | 1.3034 | 2.116 | 201 | 231 | 190 | 5.19 |
| 1e-04 | 30 | 2 | 1.3006 | 2.106 | 217 | 247 | 199 | 5.31 |
| 1e-04 | 30 | 3 | 1.3023 | 2.149 | 220 | 250 | 196 | 5.61 |
| 1e-04 | 30 | 4 | 1.2988 | 2.127 | 201 | 231 | 189 | 5.48 |
| 3e-04 | 30 | 0 | 1.2992 | 2.116 | 76 | 106 | 79 | 5.47 |
| 3e-04 | 30 | 1 | 1.3007 | 2.147 | 57 | 87 | 68 | 5.42 |
| 3e-04 | 30 | 2 | 1.2984 | 2.098 | 71 | 101 | 81 | 5.31 |
| 3e-04 | 30 | 3 | 1.3006 | 2.117 | 71 | 101 | 81 | 5.55 |
| 3e-04 | 30 | 4 | 1.2956 | 2.112 | 58 | 88 | 70 | 5.19 |
| 1e-03 | 30 | 0 | 1.3035 | 2.113 | 25 | 55 | 44 | 5.17 |
| 1e-03 | 30 | 1 | 1.3041 | 2.137 | 24 | 54 | 44 | 5.14 |
| 1e-03 | 30 | 2 | 1.3119 | 2.227 | 21 | 51 | 39 | 5.01 |
| 1e-03 | 30 | 3 | 1.3170 | 2.209 | 24 | 54 | 41 | 4.72 |
| 1e-03 | 30 | 4 | 1.6903 | 4.157 | 415 | 445 | 360 | 0.00 |
| 3e-03 | 30 | 0 | 1.3140 | 2.197 | 18 | 48 | 36 | 5.99 |
| 3e-03 | 30 | 1 | 1.6903 | 4.150 | 182 | 212 | 162 | 0.00 |
| 3e-03 | 30 | 2 | 1.6903 | 4.145 | 165 | 195 | 158 | 0.00 |
| 3e-03 | 30 | 3 | 1.6903 | 4.144 | 191 | 221 | 170 | 0.00 |
| 3e-03 | 30 | 4 | 1.6903 | 4.154 | 171 | 201 | 162 | 0.00 |
| 1e-02 | 30 | 0 | 1.6904 | 4.154 | 125 | 155 | 123 | 0.00 |
| 1e-02 | 30 | 1 | 1.6904 | 4.137 | 196 | 226 | 183 | 0.00 |
| 1e-02 | 30 | 2 | 1.6904 | 4.147 | 81 | 111 | 85 | 0.00 |
| 1e-02 | 30 | 3 | 1.6904 | 4.148 | 76 | 106 | 80 | 0.00 |
| 1e-02 | 30 | 4 | 1.6905 | 4.150 | 90 | 120 | 95 | 0.00 |

## DeepESD, Bernoulli-gamma: the longer runs, cut off at a shorter patience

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
| 1e-04 | 30 | 5 | 1.3151 (97) | 1.3021 (194) | 1.3007 (239) |
| 3e-04 | 30 | 5 | 1.3014 (56) | 1.2990 (78) | 1.2989 (97) |
| 1e-03 | 30 | 5 | 1.3854 (76) | 1.3854 (107) | 1.3854 (132) |
| 3e-03 | 30 | 5 | 1.6151 (106) | 1.6151 (130) | 1.6150 (175) |
| 1e-02 | 30 | 5 | 1.6906 (73) | 1.6905 (99) | 1.6904 (144) |

## The machine

- Device: NVIDIA GeForce RTX 5080; PyTorch 2.15.0+cu132
- Peak card memory of one run: DeepESD, Bernoulli-gamma 0.98 GB
- Code at commit `2f16006b8c80acb7b4314626ced759dc9ef753f6`

## Settings chosen

This section is written by hand; `scripts/settings_sweep.py report` keeps it when it writes the tables above again.

![A row for each setting of the Bernoulli-gamma DeepESD: a dot for each run's lowest early-stopping loss, and a line at the mean of the setting's runs](figures/sweep_deepesd_bg.png)

The table of the lowest early-stopping loss by setting as a chart. Each dot is the lowest early-stopping loss of one run. The line across a row is the mean of the setting's runs, and the number at the end of the row is that mean. A cross stands for the dead runs of a setting, with their number beside it. `scripts/study_figures.py` draws the chart from the saved runs.

**DeepESD with the Bernoulli-gamma output: learning rate 1e-4, patience 30, 10 runs (seeds 0 to 9), limit 300 epochs.**

The choice was made on the early-stopping years, 1979 to 1980, from the 25 runs above. The grid of learning rates is the one of DeepESD's first comparison (`docs/lr_sweep.md`).

### The rule

The rule was set before the comparison was run. It is the one written out in `docs/unet_bg_sweep.md`:

1. take the setting with the lowest mean loss over the seeds;
2. if two settings are within the spread between seeds, take the one further from any setting at which runs failed (a loss that is not a finite number, or the same output every day);
3. among patience values that tie, take the shortest.

### How it was applied

1. **The lowest mean is at learning rate 3e-4: 1.2989** with patience 30. Cut off at patience 15 the mean is 1.2990.
2. **Runs failed at the three higher learning rates.** 1 of 5 runs at 1e-3, 4 of 5 at 3e-3 and all 5 at 1e-2 gave the same output every day (a spread of 0 in the table of every run). Their loss is 1.6903 to 1.6905, the level of a prediction that ignores the day's weather (1.6914). No loss stopped being a finite number. So the learning rate with the lowest mean is next to one at which a run failed.
3. **1e-4 is within the spread between seeds of 3e-4, and further from the failed runs.** With patience 30 its mean is 1.3007, which is 0.0018 above that of 3e-4. The standard deviation between seeds is 0.0021 at both. Part 2 of the rule therefore takes 1e-4.
4. **Patience 30.** At 1e-4, a patience of 15 would have ended three of the five runs before their lowest loss (seeds 1, 2 and 3, by 0.0040, 0.0004 and 0.0027). The mean would be 1.3021 in place of 1.3007. That difference, 0.0014, is two thirds of the spread between seeds. The two patience values do not tie in the sense used for the other networks (identical runs), so part 3 does not apply and the lower mean decides. A patience of 5 gives 1.3151.

### What to keep in mind

- **The comparison does not tell 1e-4 and 3e-4 apart.** The rule prefers 1e-4 because it is further from the learning rates at which runs failed. On the early-stopping years this costs 0.0018 in the loss, less than the spread between seeds, and 0.010 mm/day in the mean absolute error of the distribution's mean (2.128 against 2.118).
- **The patience differs from the other networks' 15.** DeepESD trained with squared error has a patience of 15, which was taken so that it and the U-Net stop by the same rule, although its loss was lower at 30 (`docs/unet_sweep.md`). Here the rule was applied as written. So DeepESD's two versions differ in three things: the loss, the learning rate (3e-4 against 1e-4) and the patience (15 against 30).
- **The limit of 300 epochs is not far above these runs.** At 1e-4 with patience 30 the five runs took 231 to 250 epochs, 3.1 to 3.3 minutes each. A final run that needs more than 300 epochs is ended by the limit, and the record of the final runs says whether that happened.
- **The ten final runs.** Trained at 1e-4 with patience 30 and a limit of 300 epochs (`runs/deepesd-bg-seed0` to `9`), they took 203 to 254 epochs and reached a lowest loss of 1.2967 to 1.3035 (mean 1.2995). None failed and none reached the limit. Their record and their scores are in `docs/results.md`.
- **Five runs without a failure do not show that a setting never fails.** The ten final runs are a further check of 1e-4.
- **Failed runs start at a lower learning rate than with squared error.** DeepESD trained with squared error gave the same map every day in one of three runs at 3e-3 and in all three at 1e-2 (`docs/lr_sweep.md`). With the Bernoulli-gamma output one of five runs did so at 1e-3 already. Why was not looked into.
- **DeepESD's loss is higher than the U-Net's with the same output.** The U-Net's three learning rates gave means of 1.2438 to 1.2481 on the same years (`docs/unet_bg_sweep.md`); DeepESD's lowest is 1.2989.

**The choice and the loss are not independent.** The settings were chosen for giving a low loss on 1979 to 1980, and the lowest value of each run is picked from many epochs measured on those same two years, so a loss on those years flatters the network a little. The test years played no part.
