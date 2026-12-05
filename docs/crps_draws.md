# How many random draws the CRPS is estimated from

The U-Net with a Bernoulli-gamma output predicts a distribution at every cell. Its
CRPS is estimated from random draws: for every day and cell, N values are drawn
from the predicted distribution and scored as an ensemble. This document shows how
the estimate depends on N and on the seed of the draws, on the early-stopping
years (1979 to 1980). The test years were not read. Produced by
`scripts/draws_study.py`.

The estimate has two kinds of error:

- Noise. Other draws give a slightly different number. It is measured here as the
  standard deviation of the estimate over several seeds.
- An error in one direction. The estimator used in this project (the `nrg` form in
  the scoringrules package) scores the N draws as if they were the whole forecast.
  Draws from a wider distribution are, on average, slightly closer together than
  the distribution is wide, so the estimate is too high on average: a small set of
  draws is scored a little worse than the distribution deserves. The "fair" form of
  the estimator removes this error on average. The two forms differ by the spread
  term of the CRPS divided by N - 1, which is computed here from the same draws.

## One run (unet-bg-lr3e4-seed0): noise and error by number of draws

Each row is one number of draws, with 5 seeds (seeds 0 to 4). CRPS is the mean
over the seeds of the estimate, in mm/day. "Too high by" is the estimate minus the
fair estimate, also a mean over the seeds, in mm/day and as a share of the estimate.
The time is for one estimate on the 730 days.

| Draws | CRPS, domain | SD over seeds | Too high by | Fair estimate | CRPS, land | SD over seeds | Too high by | Fair estimate | Seconds |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 1.6208 | 0.00027 | 0.1280 (7.90%) | 1.4928 | 2.2703 | 0.00064 | 0.1766 (7.78%) | 2.0937 | 0.1 |
| 25 | 1.5440 | 0.00015 | 0.0512 (3.32%) | 1.4928 | 2.1646 | 0.00031 | 0.0707 (3.26%) | 2.0939 | 0.1 |
| 50 | 1.5185 | 0.00007 | 0.0256 (1.69%) | 1.4929 | 2.1295 | 0.00029 | 0.0353 (1.66%) | 2.0942 | 0.3 |
| 100 | 1.5056 | 0.00013 | 0.0128 (0.85%) | 1.4928 | 2.1118 | 0.00019 | 0.0177 (0.84%) | 2.0941 | 0.5 |
| 200 | 1.4992 | 0.00006 | 0.0064 (0.43%) | 1.4928 | 2.1028 | 0.00023 | 0.0088 (0.42%) | 2.0940 | 1.3 |
| 500 | 1.4954 | 0.00004 | 0.0026 (0.17%) | 1.4929 | 2.0976 | 0.00010 | 0.0035 (0.17%) | 2.0940 | 2.5 |
| 1000 | 1.4941 | 0.00003 | 0.0013 (0.09%) | 1.4928 | 2.0958 | 0.00010 | 0.0018 (0.08%) | 2.0940 | 4.7 |

## All 10 runs: the estimate beside the spread between runs

Each row is one number of draws, with one seed of the draws (seed 0) for every run.
The mean and the standard deviation are over the training runs: the standard
deviation is how much the score changes when the same network is trained again,
which is the smallest difference between models that the scores are used to show.

| Draws | CRPS, domain: mean over runs | SD over runs | Fair estimate | CRPS, land: mean over runs | SD over runs | Fair estimate |
|---|---|---|---|---|---|---|
| 50 | 1.4999 | 0.0095 | 1.4730 | 2.0482 | 0.0361 | 2.0101 |
| 100 | 1.4862 | 0.0094 | 1.4728 | 2.0285 | 0.0364 | 2.0095 |
| 200 | 1.4795 | 0.0094 | 1.4728 | 2.0189 | 0.0366 | 2.0094 |
| 500 | 1.4756 | 0.0095 | 1.4729 | 2.0133 | 0.0367 | 2.0095 |
| 1000 | 1.4742 | 0.0094 | 1.4728 | 2.0114 | 0.0367 | 2.0095 |

## What the errors are compared with

On the same years, in mm/day (whole domain; land):

- climatology's CRPS: 2.5853; 3.8514
- the CRPS of unet-mse (mean of its runs; the CRPS of a single value is its absolute error): 2.0667; 2.8263

The skill score is 1 minus a model's CRPS divided by climatology's, so an error of
0.001 mm/day in this network's CRPS moves its skill over the domain by 0.0004.

## The machine

- Device: NVIDIA GeForce RTX 5080; PyTorch 2.15.0+cu132
- Peak card memory: 4.19 GB
- Code at commit `28b7fddd08902eb76abff605fa054e5cd4ad1bbf`

## Number of draws chosen

This section is written by hand; `scripts/draws_study.py` keeps it when it writes the tables above again.

**1,000 draws for every day and cell, drawn with seed 0.** Both numbers are constants in `nzrain.evaluate` (`CRPS_DRAWS`, `CRPS_DRAWS_SEED`), and both were fixed from the tables above, on the early-stopping years, before any run of this network was scored on the test years.

- **Noise is not what limits the estimate.** Even with 10 draws, changing the seed of the draws moves the estimate by 0.0003 mm/day over the domain, because the score is a mean over 12 million cell-days. With 1,000 draws it moves by 0.00003 (0.0001 over land).
- **The error in one direction is what the number of draws has to control.** It halves each time the draws are doubled: 0.128 mm/day with 10 draws (7.9% of the estimate), 0.0128 with 100, 0.0013 with 1,000 (0.09%).
- **With 1,000 draws that error is small next to anything the scores are used to show.** It is a seventh of the standard deviation over the 10 training runs over the domain (0.0013 against 0.0094) and a twentieth of it over land (0.0018 against 0.037). It is about 1/450 of the difference between this network's CRPS and the squared-error U-Net's on these years (1.47 against 2.07), and it moves the skill score by 0.0005.
- **100 draws would not have been enough for comparing runs.** The error would be 0.0128 mm/day, more than the standard deviation over runs. It would not have changed which model scores better.
- **The cost is small.** One estimate from 1,000 draws takes 4.7 seconds for the 730 early-stopping days on the graphics card, so under a minute for the 7,300 test days of one run.
- **The error is nearly the same for every run** (0.0013 to 0.0015 mm/day over the domain with 1,000 draws), so it does not change the spread over runs, which is 0.0094 or 0.0095 at every number of draws.
- **The estimate is still reported as it is, and not the fair one**, so that climatology and the network are scored by one estimator. Climatology needs no correction: its forecast is its set of past days itself, not draws from a wider distribution. The amount by which each run's CRPS is too high is saved with its scores (`crps_fair_gap` in `scores.json`) and given in `docs/results.md`.
- **The Bernoulli-gamma DeepESD, added afterwards, is scored with the same number of draws and the same seed.** The amount by which its CRPS is too high was measured for each of its runs in the same way: 0.0014 mm/day over the domain on the test years (`docs/results.md`).

The draws are made independently at every cell and day. That is all the CRPS needs, because it is computed cell by cell. It also means that a map made of one draw per cell is not a rain field: see `docs/results.md`.
