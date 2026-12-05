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
| 3e-04 | 30 | 5 | 1.2488 | 0.0047 | 1.2437 | 1.2548 | 2.067 | 49 to 57 | 1.9 to 2.2 | 0 | 0 | 0 |
| 1e-03 | 30 | 5 | 1.2463 | 0.0044 | 1.2389 | 1.2508 | 2.033 | 46 to 49 | 1.8 to 1.9 | 0 | 0 | 0 |
| 3e-03 | 30 | 5 | 1.2452 | 0.0084 | 1.2351 | 1.2570 | 2.037 | 58 to 151 | 2.2 to 5.7 | 0 | 0 | 0 |

## U-Net, Bernoulli-gamma: every run

The spread is how much a run's predicted rainfall varies from day to day: the
standard deviation over the early-stopping days, averaged over the cells. A spread
of 0 would mean the same map every day.

| Learning rate | Patience | Seed | Lowest loss | MAE | Best epoch | Epochs run | Seconds | Spread (mm) |
|---|---|---|---|---|---|---|---|---|
| 3e-04 | 30 | 0 | 1.2501 | 2.076 | 27 | 57 | 134 | 6.26 |
| 3e-04 | 30 | 1 | 1.2548 | 2.102 | 19 | 49 | 112 | 5.90 |
| 3e-04 | 30 | 2 | 1.2446 | 2.080 | 21 | 51 | 116 | 6.35 |
| 3e-04 | 30 | 3 | 1.2512 | 2.028 | 26 | 56 | 128 | 6.13 |
| 3e-04 | 30 | 4 | 1.2437 | 2.051 | 27 | 57 | 130 | 5.93 |
| 1e-03 | 30 | 0 | 1.2472 | 2.030 | 18 | 48 | 109 | 5.96 |
| 1e-03 | 30 | 1 | 1.2464 | 2.035 | 16 | 46 | 106 | 5.95 |
| 1e-03 | 30 | 2 | 1.2481 | 2.097 | 16 | 46 | 107 | 6.53 |
| 1e-03 | 30 | 3 | 1.2389 | 2.027 | 19 | 49 | 112 | 5.82 |
| 1e-03 | 30 | 4 | 1.2508 | 1.979 | 19 | 49 | 112 | 5.61 |
| 3e-03 | 30 | 0 | 1.2351 | 2.024 | 121 | 151 | 345 | 6.43 |
| 3e-03 | 30 | 1 | 1.2486 | 2.110 | 36 | 66 | 150 | 6.63 |
| 3e-03 | 30 | 2 | 1.2452 | 2.038 | 28 | 58 | 132 | 6.15 |
| 3e-03 | 30 | 3 | 1.2570 | 2.067 | 41 | 71 | 161 | 5.99 |
| 3e-03 | 30 | 4 | 1.2400 | 1.946 | 113 | 143 | 324 | 5.57 |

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
| 3e-04 | 30 | 5 | 1.2492 (28) | 1.2488 (39) | 1.2488 (54) |
| 1e-03 | 30 | 5 | 1.2480 (21) | 1.2463 (33) | 1.2463 (48) |
| 3e-03 | 30 | 5 | 1.2517 (31) | 1.2472 (60) | 1.2452 (98) |

## The machine

- Device: NVIDIA GeForce RTX 5080; PyTorch 2.15.0+cu132
- Peak card memory of one run: U-Net, Bernoulli-gamma 2.86 GB
- Code at commit `ebccfcff2ebc609c42c122323356b347dfe3333e`

## Settings chosen

This section is written by hand; `scripts/settings_sweep.py report` keeps it when it writes the tables above again.

**U-Net with the Bernoulli-gamma output: learning rate 3e-4, patience 15, 10 runs (seeds 0 to 9), limit 300 epochs.**

This is the second choice made from the comparison above. The first, learning rate 3e-3 with patience 30, was dropped after one of ten runs trained with it failed. Both choices were made on the early-stopping years, 1979 to 1980. No run at 3e-3 has been scored on the test years.

### The rule

The rule was set before the comparison was run. It is the one used for the squared-error U-Net (`docs/unet_sweep.md`), with that comparison's tie-break written in:

1. take the setting with the lowest mean loss over the seeds;
2. if two settings are within the spread between seeds, take the one further from any setting at which runs failed (a loss that is not a finite number, or the same output every day);
3. among patience values that tie, take the shortest.

### What happened, in order

**1. The first choice: learning rate 3e-3, patience 30.** Among the 15 runs of the comparison the lowest mean is at 3e-3 with patience 30: 1.2452. No run of the 15 had failed, so part 2 of the rule did not apply and part 1 decided. The comparison did not tell the three learning rates apart: 1e-3 gives 1.2463 and 3e-4 gives 1.2488, and these differences are smaller than the spread between seeds (0.0044 to 0.0084). At 3e-3, patience 15 gives 1.2472, which is a quarter of the spread between seeds above patience 30, and not a tie in the sense used for the squared-error U-Net (a hundredth of the spread).

**2. Ten runs at that setting, of which one failed.** The network was trained 10 times at 3e-3 with patience 30 and a limit of 600 epochs (`runs/unet-bg-seed0` to `9`):

| Run | Epochs run | Best epoch | Lowest early-stopping loss | Seconds |
|---|---|---|---|---|
| unet-bg-seed0 | 155 | 125 | 1.2411 | 351.8 |
| unet-bg-seed1 | 65 | 35 | 1.2493 | 147.3 |
| unet-bg-seed2 | 99 | 69 | 1.2368 | 223.8 |
| unet-bg-seed3 | 55 | 25 | 1.2501 | 125.6 |
| unet-bg-seed4 | 124 | 94 | 1.2382 | 280.2 |
| unet-bg-seed5 | 69 | 39 | 1.2444 | 155.3 |
| unet-bg-seed6 | 394 | 364 | 1.7040 | 889.8 |
| unet-bg-seed7 | 77 | 47 | 1.2438 | 175.6 |
| unet-bg-seed8 | 104 | 74 | 1.2407 | 236.8 |
| unet-bg-seed9 | 133 | 103 | 1.2444 | 301.5 |

- Nine runs reached a lowest loss of 1.2368 to 1.2501 (mean 1.2432, standard deviation 0.0045), in 55 to 155 epochs.
- **The run from seed 6 failed.** Its loss on the early-stopping years was 7.9056 after the first epoch and stayed there, to four decimal places, for 95 epochs. At epoch 96 it fell to 1.73, and it ended at 1.7040. That is no better than a prediction that ignores the day's weather (1.6914, above). Its saved network gives exactly the same three output maps for every day: the standard deviation of each output over the early-stopping days is 0 at every cell, and its wet-day probability averages 0.367, the share of wet cell-days in the fitting years. `scripts/evaluate.py` gives the scores of this run on the early-stopping years in `runs/unet-bg-seed6/scores.json`.
- Early stopping did not end the failed run quickly. While its loss was stuck, and again after the fall, it kept reaching new lows in the fifth decimal place, and each one counts as an improvement. The run took 394 epochs and 15 minutes, against 2 to 6 minutes for the others.
- The comparison had not shown this: its five runs at 3e-3 all worked. Counting both sets, 1 run in 15 failed at 3e-3.

**3. The second choice: learning rate 3e-4.** With a failed run at 3e-3, part 2 of the rule applies. Of the two learning rates at which no run failed, 1e-3 has the lower mean (1.2463 against 1.2488). The two are within the spread between seeds (0.0044 and 0.0047), so the rule takes the one further from 3e-3, which is 3e-4. DeepESD's learning rate was chosen in the same way for the same reason: 3e-4 in place of 1e-3, because a run had failed at 3e-3 (`docs/design.md`, "Learning rate"). There is another reading of the rule: stop at the lowest mean among the settings with no failed run, which is 1e-3. That reading was not taken for the final model of the main tables. On 5 December 2026 the network was trained ten more times at 1e-3 with patience 15, as a second final model on terms fixed beforehand (`docs/design.md`). None of those runs failed (lowest loss 1.2426 to 1.2505, mean 1.2456), and their record and scores are in `docs/results.md`.

**4. Patience 15.** At 3e-4, patience 15 and patience 30 give the same result: the five runs are the same up to their lowest loss, because none reached a new low after a gap of more than 15 epochs. They tie, and part 3 takes the shorter. Patience 5 was not counted as tied with them: it would have ended one run of the five before its lowest loss (seed 3: 1.2531 in place of 1.2512), which raises the mean to 1.2492.

### What to keep in mind

- **The comparison cannot say that the setting chosen is the best of the three.** Its mean loss is the highest of the three learning rates, by less than the spread between seeds. The rule prefers it because it is furthest from the learning rate at which a run failed.
- **What the caution may cost, on the early-stopping years.** The nine working runs at 3e-3 average 1.2432, the five runs at 1e-3 average 1.2463, and the five at 3e-4 average 1.2488. The mean absolute error of the distribution's mean on the same years is 2.067 mm/day at 3e-4, 2.033 at 1e-3 and 2.037 at 3e-3 in the comparison (all 730 days of those years).
- **On the same years the scores agree with the losses.** The nine working runs at 3e-3 have a CRPS of 1.454 mm/day (standard deviation 0.014), and the ten final runs at 3e-4 have 1.474 (0.009). The failed run has 2.668, worse than climatology's ensemble (2.585). Each run's scores on these years are in its `scores.json`.
- **Five runs without a failure do not show that a setting never fails.** At 3e-3 the first five runs worked and one of the next ten did not. The ten final runs at 3e-4 are a further check of that setting: none failed, and their lowest loss is 1.2435 to 1.2557 (mean 1.2492). Their record is in `docs/results.md`.
- **Why the run failed was not looked into.** The record shows a network that stopped responding to its inputs within the first epoch, and a loss that hardly moved for 95 epochs. Which part of the network was responsible has not been tested.
- A run at 3e-4 took 1.9 to 2.2 minutes in the comparison, with patience 30, so by the design's rule for repeat runs the network is trained 10 times. With patience 15 those runs would have stopped after 34 to 42 epochs, far below the limit of 300 that the other networks have.
- **The same stopping rule applied to all three networks trained at that time** (patience 15). The Bernoulli-gamma DeepESD, added later, has a patience of 30 (`docs/deepesd_bg_sweep.md`). The two U-Nets differ in learning rate: 1e-3 for squared error, 3e-4 for the Bernoulli-gamma output. Each is at the setting its own comparison and the rule gave.

**The choice and the loss are not independent.** The settings were chosen for giving a low loss on 1979 to 1980, and the lowest value of each run is picked from many epochs measured on those same two years, so a loss on those years flatters the network a little. The test years played no part.
