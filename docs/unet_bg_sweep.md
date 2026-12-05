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

**U-Net with the Bernoulli-gamma output: learning rate 3e-3, patience 30, 10 runs (seeds 0 to 9), limit 600 epochs.**

- The rule was set before the comparison was run, and is the one used for the squared-error U-Net (`docs/unet_sweep.md`) with its tie-break written in: take the setting with the lowest mean loss over the seeds; if two settings are within the spread between seeds, take the one further from any setting at which runs failed; among patience values that tie, take the shortest.
- The lowest mean is at learning rate 3e-3 with patience 30: 1.2452.
- No run failed at any setting: no loss stopped being a finite number and no run gives the same map every day. So the second part of the rule did not apply.
- At 3e-3, patience 15 gives 1.2472 and patience 5 gives 1.2517. The step from 15 to 30 is 0.0020, a quarter of the spread between seeds at this learning rate (0.0084). That is not a tie in the sense used for the squared-error U-Net, where the two means differed by a hundredth of the spread, so the third part did not apply either.
- **The comparison does not tell the three learning rates apart.** 1e-3 gives 1.2463 with patience 15 or 30 (the same runs: none of them reached a new low after a gap of more than 15 epochs), which is 0.0011 above the setting chosen: an eighth of the spread between seeds at 3e-3 and a quarter of that at 1e-3 (0.0044). 3e-4 gives 1.2488. The first part of the rule decides between them, as it did for the squared-error U-Net.
- **At 3e-3 the runs behave in two ways.** Seeds 0 and 4 trained for 151 and 143 epochs and reached 1.2351 and 1.2400, the two lowest losses of the 15 runs. Their loss on the fitting years fell slowly and stayed close to the early-stopping loss, and they were still reaching new lows after 110 epochs. Seeds 1, 2 and 3 stopped after 58 to 71 epochs at 1.2452 to 1.2570, which includes the highest loss of the 15 runs. This is why the spread between seeds at 3e-3 is about twice that at the other learning rates.
- **The setting chosen is at the edge of what was compared**, in both directions: the highest of the three learning rates and the longest patience. A higher learning rate or a longer patience was not tried, so this comparison cannot say that the loss would not go lower still.
- The mean absolute error of the distribution's mean on the same years is 2.037 mm/day at the setting chosen, 2.033 at 1e-3 and 2.067 at 3e-4 (all 730 days, so including the few that the scores leave out for a missing input).
- A run at the setting chosen took 2.2 to 5.7 minutes (3.7 on average), so by the design's rule for repeat runs the network is trained 10 times.
- The longest run took 151 epochs, far below the limit of 600. The final runs are given the same limit of 600; the squared-error networks have 300.

**What differs from the squared-error U-Net.** That network uses learning rate 1e-3 and patience 15. In its own comparison a patience of 30 gave it nothing (25.052 against 25.053 mm²) and 3e-3 was worse than 1e-3 (25.32 against 25.05), so each U-Net is trained at the setting its own comparison picked, and the two are not trained alike.

**The choice and the loss are not independent.** The settings were chosen for giving the lowest loss on 1979 to 1980, and with a long patience the lowest value is picked from many epochs measured on those same two years, so the loss of the chosen setting on those years flatters it a little. The test years played no part.
