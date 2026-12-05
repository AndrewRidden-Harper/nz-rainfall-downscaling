# Results

Every number here comes from the files under `runs/`; the commands that produced them are at the end. All of the data are simulated: the "true" rainfall is a regional climate model's, and the inputs are that model's own fields, coarsened.

## Rungs 1 and 2: climatology, DeepESD and the U-Net on 1981 to 2000

### What was compared

- **Climatology**, the baseline. Its single-value prediction for a day is the mean rainfall map of that calendar month in the fitting years, 1961 to 1978. For CRPS it is scored as a distribution: all the fitting years' days of that calendar month, used as an ensemble.
- **DeepESD**, a small convolutional network trained on squared error. Its layers are those of the training example in the benchmark's code repository: three convolutions, then one dense layer that gives every rainfall cell its own weights (4.2 million weights in all). It is not one of the benchmark paper's models: the paper's two DeepESD entries are trained with other losses (`docs/design.md`, "Models"). Trained 10 times, from seeds 0 to 9, at learning rate 3e-4.
- **The U-Net**, a network made of convolutions throughout, so its weights are shared across positions (0.57 million weights). It works on the coarse input grid, moves its features onto the target area (`docs/unet_alignment.md`), enlarges them in two steps, and is given the terrain height. Trained on squared error, 10 times, from seeds 0 to 9, at learning rate 1e-3.

Both networks predict one rainfall map from the day's 15 coarse input fields, and both stop training by the same rule: when the loss on the early-stopping years, 1979 to 1980, has not reached a new low for 15 epochs in a row (a patience of 15). Each network's settings were chosen on those two years (`docs/lr_sweep.md`, `docs/unet_sweep.md`). All three models were then scored on the 7,300 days of 1981 to 2000.

**DeepESD was trained twice, and this section reports the second set of runs.** Its first 10 runs stopped with a patience of 5 and were scored on the test years. A comparison made afterwards on the early-stopping years showed that this ended the runs too soon, so the network was trained again with a patience of 15 and scored once more. The first runs are kept and are reported in full under "The first DeepESD runs, with patience 5" below, with the difference between the two sets. No setting of either network was changed because of a test-year score.

### Training runs

DeepESD:

| Run | Learning rate | Patience | Epochs run | Best epoch | Lowest early-stopping loss | Seconds |
|---|---|---|---|---|---|---|
| deepesd-mse-p15-seed0 | 3e-04 | 15 | 261 | 246 | 27.25 | 100.9 |
| deepesd-mse-p15-seed1 | 3e-04 | 15 | 215 | 200 | 27.50 | 85.4 |
| deepesd-mse-p15-seed2 | 3e-04 | 15 | 176 | 161 | 27.73 | 72.1 |
| deepesd-mse-p15-seed3 | 3e-04 | 15 | 242 | 227 | 27.33 | 98.4 |
| deepesd-mse-p15-seed4 | 3e-04 | 15 | 239 | 224 | 27.39 | 97.2 |
| deepesd-mse-p15-seed5 | 3e-04 | 15 | 248 | 233 | 27.17 | 101.1 |
| deepesd-mse-p15-seed6 | 3e-04 | 15 | 221 | 206 | 27.41 | 92.2 |
| deepesd-mse-p15-seed7 | 3e-04 | 15 | 275 | 260 | 27.37 | 119.9 |
| deepesd-mse-p15-seed8 | 3e-04 | 15 | 204 | 189 | 27.70 | 89.6 |
| deepesd-mse-p15-seed9 | 3e-04 | 15 | 214 | 199 | 27.24 | 89.1 |

The U-Net:

| Run | Learning rate | Patience | Epochs run | Best epoch | Lowest early-stopping loss | Seconds |
|---|---|---|---|---|---|---|
| unet-mse-seed0 | 1e-03 | 15 | 46 | 31 | 25.18 | 101.1 |
| unet-mse-seed1 | 1e-03 | 15 | 38 | 23 | 24.88 | 83.3 |
| unet-mse-seed2 | 1e-03 | 15 | 39 | 24 | 25.11 | 85.6 |
| unet-mse-seed3 | 1e-03 | 15 | 49 | 34 | 25.08 | 107.9 |
| unet-mse-seed4 | 1e-03 | 15 | 44 | 29 | 25.10 | 96.7 |
| unet-mse-seed5 | 1e-03 | 15 | 43 | 28 | 25.40 | 95.3 |
| unet-mse-seed6 | 1e-03 | 15 | 45 | 30 | 25.16 | 99.1 |
| unet-mse-seed7 | 1e-03 | 15 | 60 | 45 | 25.00 | 131.9 |
| unet-mse-seed8 | 1e-03 | 15 | 47 | 32 | 24.91 | 103.8 |
| unet-mse-seed9 | 1e-03 | 15 | 59 | 44 | 25.00 | 130.2 |

The loss is the mean squared error on 1979 to 1980, in mm². No run reached the limit of 300 epochs, though the longest, a DeepESD run, stopped at 275. DeepESD's runs took 176 to 275 epochs and reached a lowest loss of 27.17 to 27.73 (mean 27.41). The U-Net's took 38 to 60 epochs and reached 24.88 to 25.40 (mean 25.08). Both agree with the comparison of settings made beforehand, where the same settings gave 27.46 and 25.05. A seed here labels a run and does not fix it: on the graphics card the same seed does not give exactly the same run twice (`docs/lr_sweep.md`).

### Scores

How to read the tables:

- Lower is better for every score except the CRPS skill, where higher is better. A bias is the prediction minus the truth, so a negative bias means too little rain.
- Each network's column is the mean of its 10 runs. "SD over runs" is the standard deviation of the 10 runs' scores: how much the score changes when the same network is trained again.
- Square brackets hold a 95% interval from a bootstrap that resamples the 20 test years with replacement (10,000 times). It says how much the score would change with a different 20 years of weather. For a network the interval is for the mean of its 10 runs.
- Each area has a second table, of differences: one model minus another, with an interval computed on the same resampled years for both. An interval that does not contain zero means the sign of the difference does not depend on which years were in the test period.
- **When one network is said to do better than another.** Only when two things hold: the gap between them is clearly larger than the SD over runs of either, and the interval for the difference does not contain zero. The first guards against the luck of a training run, the second against the luck of the test years. "Clearly larger" is meant strictly: a gap within a tenth of the spread it is compared with counts as equal to it, and not as larger.
- The Wasserstein distance and RALSD have no interval, because recomputing them needs every day's whole map for each resampled period.
- For climatology, MAE and RMSE score its mean map, and CRPS scores its ensemble. A network here predicts a single value, and the CRPS of a single value is its absolute error, so each network's CRPS row equals its MAE row.
- Two squared errors appear in this project, and they differ a little. The loss in a run's training record (`history.csv`, and the "Training runs" tables above) is computed on the network's raw outputs, which can be negative. Every score in the "Scores" tables is computed after negative outputs have been set to 0, because rain cannot be negative.
- RALSD is computed by the benchmark's function, copied unchanged, and it has properties worth knowing. Each map's power spectrum is averaged over rings of equal distance from the centre of the spectrum, 90 rings on this grid. The score is the mean over the rings of the squared difference, in decibels, between the two averaged spectra; no square root is taken, hence dB². Every ring counts equally, including rings 64 to 89, which exist only along the grid's diagonals and hold the finest scales (down to about 1.4 cells). The rings are centred half a cell away from the zero-frequency point, the maps are not tapered at their edges before the transform, and missing values would be set to 0 (there are none here). A map with too little fine detail and a map with cell-to-cell noise both raise the score. `docs/spectrum_check.md` shows, for each run, which scales its score comes from and in which direction.

**Whole domain** (128 × 128 cells, of which 83% are sea)

| Score | Climatology | DeepESD, mean of 10 runs | SD over runs | U-Net, mean of 10 runs | SD over runs |
|---|---|---|---|---|---|
| MAE (mm/day) | 4.262 [4.197, 4.325] | 2.361 [2.298, 2.421] | 0.0197 | 2.082 [2.024, 2.136] | 0.0304 |
| RMSE (mm/day) | 7.917 [7.697, 8.112] | 5.238 [5.073, 5.389] | 0.0133 | 5.057 [4.898, 5.200] | 0.0126 |
| Bias of mean rainfall (mm/day) | 0.071 [−0.010, 0.161] | 0.194 [0.170, 0.215] | 0.0562 | −0.031 [−0.056, −0.008] | 0.0848 |
| Mean absolute bias of mean rainfall (mm/day) | 0.123 [0.108, 0.203] | 0.239 [0.230, 0.259] | 0.0370 | 0.177 [0.177, 0.194] | 0.0241 |
| Bias of SDII (mm/day) | −5.269 [−5.439, −5.096] | −2.326 [−2.422, −2.238] | 0.0850 | −1.914 [−1.981, −1.853] | 0.2942 |
| Mean absolute bias of SDII (mm/day) | 5.269 [5.096, 5.439] | 2.326 [2.238, 2.422] | 0.0850 | 1.916 [1.855, 1.983] | 0.2924 |
| Bias of Rx1day (mm) | −66.80 [−68.93, −64.61] | −26.12 [−27.50, −24.92] | 0.815 | −20.47 [−21.56, −19.53] | 1.973 |
| Mean absolute bias of Rx1day (mm) | 66.80 [64.61, 68.93] | 26.12 [24.92, 27.51] | 0.815 | 20.57 [19.67, 21.69] | 1.919 |
| Wasserstein distance (mm/day) | 3.389 | 0.916 | 0.0282 | 0.662 | 0.1019 |
| RALSD (dB²) | 189.0 | 18.5 | 1.49 | 73.4 | 10.69 |
| CRPS (mm/day) | 2.600 [2.530, 2.665] | 2.361 [2.298, 2.421] | 0.0197 | 2.082 [2.024, 2.136] | 0.0304 |
| CRPS skill against climatology | 0.000 [0.000, 0.000] | 0.092 [0.083, 0.101] | 0.0076 | 0.199 [0.191, 0.207] | 0.0117 |

| Score | DeepESD minus climatology | U-Net minus climatology | U-Net minus DeepESD |
|---|---|---|---|
| MAE (mm/day) | −1.901 [−1.937, −1.864] | −2.180 [−2.217, −2.141] | −0.279 [−0.288, −0.270] |
| RMSE (mm/day) | −2.679 [−2.747, −2.599] | −2.860 [−2.933, −2.775] | −0.182 [−0.195, −0.167] |
| Bias of mean rainfall (mm/day) | 0.123 [0.034, 0.203] | −0.103 [−0.190, −0.024] | −0.225 [−0.235, −0.215] |
| Mean absolute bias of mean rainfall (mm/day) | 0.116 [0.039, 0.140] | 0.053 [−0.022, 0.079] | −0.062 [−0.076, −0.040] |
| Bias of SDII (mm/day) | 2.943 [2.831, 3.043] | 3.355 [3.218, 3.490] | 0.412 [0.356, 0.469] |
| Mean absolute bias of SDII (mm/day) | −2.943 [−3.043, −2.831] | −3.353 [−3.488, −3.216] | −0.410 [−0.467, −0.354] |
| Bias of Rx1day (mm) | 40.69 [39.28, 42.07] | 46.33 [44.62, 47.81] | 5.64 [5.08, 6.24] |
| Mean absolute bias of Rx1day (mm) | −40.69 [−42.07, −39.28] | −46.23 [−47.67, −44.48] | −5.55 [−6.09, −4.94] |
| Wasserstein distance (mm/day) | −2.474 | −2.728 | −0.254 |
| RALSD (dB²) | −170.5 | −115.5 | 54.9 |
| CRPS (mm/day) | −0.240 [−0.265, −0.213] | −0.519 [−0.544, −0.492] | −0.279 [−0.288, −0.270] |
| CRPS skill against climatology | 0.092 [0.083, 0.101] | 0.199 [0.191, 0.207] | 0.107 [0.104, 0.111] |

**Land only** (2,804 cells, 17% of the domain)

| Score | Climatology | DeepESD, mean of 10 runs | SD over runs | U-Net, mean of 10 runs | SD over runs |
|---|---|---|---|---|---|
| MAE (mm/day) | 6.435 [6.349, 6.519] | 3.263 [3.183, 3.341] | 0.0302 | 2.906 [2.830, 2.979] | 0.0479 |
| RMSE (mm/day) | 10.885 [10.635, 11.102] | 6.570 [6.393, 6.734] | 0.0270 | 6.294 [6.123, 6.449] | 0.0497 |
| Bias of mean rainfall (mm/day) | 0.116 [−0.025, 0.264] | 0.252 [0.223, 0.281] | 0.0952 | −0.034 [−0.059, −0.008] | 0.1621 |
| Mean absolute bias of mean rainfall (mm/day) | 0.237 [0.139, 0.404] | 0.304 [0.292, 0.332] | 0.0664 | 0.390 [0.383, 0.408] | 0.0474 |
| Bias of SDII (mm/day) | −5.712 [−5.894, −5.522] | −2.643 [−2.743, −2.548] | 0.0859 | −2.198 [−2.278, −2.122] | 0.4390 |
| Mean absolute bias of SDII (mm/day) | 5.712 [5.522, 5.894] | 2.643 [2.548, 2.743] | 0.0859 | 2.207 [2.134, 2.286] | 0.4307 |
| Bias of Rx1day (mm) | −83.05 [−85.40, −80.50] | −28.55 [−29.66, −27.52] | 0.905 | −21.72 [−22.91, −20.54] | 3.704 |
| Mean absolute bias of Rx1day (mm) | 83.05 [80.50, 85.40] | 28.55 [27.53, 29.66] | 0.905 | 22.25 [21.29, 23.51] | 2.968 |
| Wasserstein distance (mm/day) | 4.118 | 1.145 | 0.0418 | 0.823 | 0.1711 |
| CRPS (mm/day) | 3.994 [3.897, 4.084] | 3.263 [3.183, 3.341] | 0.0302 | 2.906 [2.830, 2.979] | 0.0479 |
| CRPS skill against climatology | 0.000 [0.000, 0.000] | 0.183 [0.176, 0.191] | 0.0076 | 0.273 [0.266, 0.279] | 0.0120 |

| Score | DeepESD minus climatology | U-Net minus climatology | U-Net minus DeepESD |
|---|---|---|---|
| MAE (mm/day) | −3.172 [−3.218, −3.129] | −3.529 [−3.578, −3.483] | −0.358 [−0.370, −0.344] |
| RMSE (mm/day) | −4.315 [−4.423, −4.200] | −4.591 [−4.697, −4.478] | −0.276 [−0.300, −0.251] |
| Bias of mean rainfall (mm/day) | 0.136 [−0.006, 0.273] | −0.150 [−0.293, −0.012] | −0.285 [−0.304, −0.263] |
| Mean absolute bias of mean rainfall (mm/day) | 0.066 [−0.094, 0.176] | 0.152 [−0.013, 0.261] | 0.086 [0.055, 0.111] |
| Bias of SDII (mm/day) | 3.069 [2.918, 3.212] | 3.514 [3.361, 3.665] | 0.445 [0.385, 0.506] |
| Mean absolute bias of SDII (mm/day) | −3.069 [−3.212, −2.918] | −3.505 [−3.653, −3.351] | −0.436 [−0.495, −0.375] |
| Bias of Rx1day (mm) | 54.50 [52.22, 56.86] | 61.33 [59.40, 63.19] | 6.83 [5.68, 7.95] |
| Mean absolute bias of Rx1day (mm) | −54.50 [−56.85, −52.22] | −60.80 [−62.56, −58.70] | −6.30 [−7.24, −5.09] |
| Wasserstein distance (mm/day) | −2.972 | −3.294 | −0.322 |
| CRPS (mm/day) | −0.731 [−0.769, −0.697] | −1.089 [−1.126, −1.054] | −0.358 [−0.370, −0.344] |
| CRPS skill against climatology | 0.183 [0.176, 0.191] | 0.273 [0.266, 0.279] | 0.090 [0.086, 0.093] |

### How these scores relate to the benchmark paper's

The benchmark is described in Rampal et al. (2026, arXiv 2606.29172). Where the benchmark's code repository has a function for a score, that function is used here. The scores differ from the paper's definitions in these ways.

- **RMSE.** Here it is the root-mean-square error over the days at each cell, then the mean over the cells. That is what the repository's code does, and what the opening of the paper's sect. 2.4 describes (metrics "computed at the grid-point level and spatially averaged"). The paper's Eq. 3, as printed, takes one square root over all days and cells together, which gives a number that is never smaller.
- **RALSD.** Here it is the repository's function, copied unchanged: each data set's power spectra are averaged over the days first, and the score is the mean over wavenumbers of the squared difference in decibels, with no square root (dB²). The paper's Eq. 5 takes the square root of the mean squared difference of the log spectra, and its text says the score is computed for each day and then averaged over the days.
- **Mean rainfall, SDII and Rx1day.** Here each is reported as a bias: at each cell, the prediction's value over the period minus the truth's, then the mean over cells of that difference and of its absolute value. The paper scores each as the root-mean-square difference between the predicted and the true map (Table 3; sect. 2.4).
- **Wet days.** The SDII function copied from the repository counts a day as wet at 1 mm or more, as the paper's Eq. 4 does. The Bernoulli-gamma loss in this project counts a day as wet above 1 mm.
- **Scores the paper's table does not have.** MAE, CRPS and the Wasserstein distance are not among the paper's core metrics (Table 3). For the distribution of daily rainfall the paper uses a logarithmic histogram distance (Eq. 7), which is not computed here. The Wasserstein distance here is the quantity computed by a function in the repository.
- **Period.** The scores here are for 1981 to 2000, the period the files hold and the one in the caption of the paper's Table 3. Other parts of the paper give 1981 to 2010 (`docs/data_notes.md`).

For these reasons, and because the training choices differ, the numbers here are not comparable with those in the paper's tables, and no comparison is made.

### Findings: DeepESD against climatology

These six findings were first written for DeepESD's first runs. The numbers here are the second set's, and what changed between the two sets is listed under "What the longer patience changed on the test years" below.

**1. On individual days DeepESD is much closer to the truth than climatology.** Its MAE is 2.36 mm/day against 4.26 over the whole domain, and 3.26 against 6.44 over land. Its RMSE is 5.24 against 7.92, and 6.57 against 10.89 over land. The intervals for the differences are far from zero, and the differences are about 100 to 200 times the standard deviation over the 10 runs.

**2. Against climatology's ensemble the gain is smaller, and small over the sea.** Climatology's ensemble is a harder baseline than its mean map: its CRPS is 2.60 mm/day over the domain, where its mean map has an MAE of 4.26. DeepESD's CRPS skill is 0.092 over the domain (interval 0.083 to 0.101) and 0.183 over land (0.176 to 0.191), and all 10 runs have a positive skill in both areas (0.080 to 0.103 over the domain). Worked out from the two tables, the skill over the sea cells alone is about 0.06: there, one value from the network scores only a little better than a set of past days of the same month.

**3. For mean rainfall, climatology does as well as DeepESD or better.** DeepESD is too wet on average, by 0.19 mm/day over the domain (interval 0.170 to 0.215), while climatology's bias is 0.07 with an interval that contains zero. Averaged over cells without sign, DeepESD's bias is 0.24 mm/day against climatology's 0.12 over the domain; the interval for that difference does not contain zero (but see the note on these intervals below). Over land the two are 0.30 and 0.24, and the interval for the difference does contain zero. The spread over runs is large for this score: the 10 runs' biases over the domain range from 0.10 to 0.27.

A separate check on the early-stopping years points to where the wet bias comes from (`scripts/wet_bias_check.py`; its table is in `docs/wet_bias_check.md`). Before negative outputs are set to zero, DeepESD's mean output is 0.03 mm/day below the true mean, averaged over the 10 runs; single runs range from 0.12 below it to 0.04 above. About 22% of the outputs are negative, and setting them to zero raises the mean by 0.17 to 0.20 mm/day in every run.

**4. Both underestimate heavy rain; DeepESD by less than half as much.** The wet-day intensity (SDII) is too low by 2.33 mm/day for DeepESD and by 5.27 for climatology over the domain. The yearly maximum (Rx1day) is too low by 26 mm for DeepESD and by 67 mm for climatology over the domain, and by 29 mm and 83 mm over land. For both models each signed row and its absolute row hold the same number, which means the bias has the same sign, too low, at nearly every cell. A network trained on squared error is pushed towards the average of the rain amounts that can go with a given set of inputs, and an average is lower than the heaviest of them, so a shortfall of this kind is expected.

**5. DeepESD's rainfall amounts and spatial detail are closer to the truth's.** The Wasserstein distance, which compares how often each amount occurs, is 0.92 mm/day against 3.39 over the domain. RALSD, which compares the spatial detail of the maps, is 18.5 dB² against 189. Neither has an interval; their standard deviations over the 10 runs are 0.03 mm/day and 1.5 dB².

**6. Training DeepESD again changes its day-to-day scores by about one percent.** MAE over land ranges from 3.21 to 3.30 mm/day across the 10 runs (a standard deviation of 0.03), and the CRPS skill over land from 0.174 to 0.196.

### Findings: the U-Net against DeepESD

Both networks stop by the same rule here. What that rule and the other settings can and cannot explain is set out after the findings.

**7. On individual days the U-Net is closer to the truth than DeepESD.** Its MAE is 2.08 mm/day against 2.36 over the domain (a difference of −0.279, interval −0.288 to −0.270) and 2.91 against 3.26 over land. Its RMSE is 5.06 against 5.24, and 6.29 against 6.57 over land. These gaps are 5 to 14 times the larger of the two networks' standard deviations over runs, and on all four scores every U-Net run is below every DeepESD run. The gain is larger in MAE (12% over the domain) than in RMSE (3.5%). The U-Net has 13% as many weights as DeepESD.

**8. The U-Net's CRPS skill against climatology is about twice DeepESD's over the domain.** It is 0.199 over the domain (interval 0.191 to 0.207) against 0.092, and 0.273 over land (0.266 to 0.279) against 0.183; the differences are 0.107 (0.104 to 0.111) and 0.090 (0.086 to 0.093). All 10 runs lie between 0.181 and 0.218 over the domain. Worked out from the two tables, the U-Net's skill over the sea cells alone is about 0.17, where DeepESD's is about 0.06: the U-Net's gain over DeepESD is at least as large over the sea (0.11) as over land (0.09). These are still single-value predictions scored against an ensemble.

**9. The U-Net is not too wet on average.** Its bias of mean rainfall over the domain is −0.03 mm/day (interval −0.06 to −0.01), where DeepESD's is +0.19. Single runs range from −0.19 to +0.07, a wider spread than DeepESD's. The check on the early-stopping years shows why the two differ: almost none of the U-Net's raw outputs are negative (0.2% on average, against DeepESD's 22%), so setting negative outputs to zero adds nothing to its mean. Its mean output on those years is 0.07 mm/day below the truth.

**10. Cell by cell over land, the U-Net's mean rainfall is further from the truth than DeepESD's, and climatology's is closest.** The mean absolute bias of mean rainfall over land is 0.24 mm/day for climatology, 0.30 for DeepESD and 0.39 for the U-Net. The U-Net's difference from DeepESD is 0.086 (interval 0.055 to 0.111), which is 1.3 times DeepESD's standard deviation over runs; the two sets of runs overlap (0.32 to 0.46 against 0.19 to 0.39), so this is a difference of averages and not of every run. The score maps below show where it comes from in one run: the U-Net is too dry along the main divide of the South Island, by more than 1.2 mm/day at many cells, and too wet at cells beside it. A likely reason, which has not been tested: DeepESD's last layer has separate weights for every cell and can learn each cell's long-term mean, while the U-Net shares its weights across positions and has to work out a cell's climate from the terrain around it. Over the whole domain the order is different: 0.12 for climatology, 0.18 for the U-Net and 0.24 for DeepESD, and the interval for the U-Net's difference from climatology contains zero.

**11. The U-Net's shortfall in heavy rain is smaller on average, but its runs disagree.** Over the domain the yearly maximum is too low by 20 mm for the U-Net against 26 mm for DeepESD (a difference of 5.6 mm, interval 5.1 to 6.2, and every U-Net run is closer to the truth than every DeepESD run). Over land it is 22 mm against 29 mm, with single U-Net runs between 15 and 26 mm. The wet-day intensity is too low by 1.91 mm/day against 2.33 over the domain, but the U-Net's runs range from 1.43 to 2.26, and the gap between the networks (0.41) is only 1.4 times the U-Net's standard deviation over runs (0.29): its weakest runs fall inside the range of DeepESD's (2.22 to 2.44). Over land the gap (0.445) is about equal to the U-Net's standard deviation over runs (0.439): it is larger by 1%, and a gap this close to the spread is not counted by the rule given with the tables, so the U-Net is not shown to do better there. The Wasserstein distance is 0.66 mm/day against 0.92 over the domain. Both networks still fall well short on heavy rain, as expected of networks trained on squared error (finding 4).

**12. The U-Net's maps are too smooth at the finest scales, and its spectrum score is worse than DeepESD's.** RALSD is 73 dB² for the U-Net against 18.5 for DeepESD, with single runs from 57 to 87 against 16 to 22. `docs/spectrum_check.md` breaks the score down by spatial scale on the early-stopping years, where the two scores are 70 and 17.5. At every scale above two cells both networks' maps vary less than the truth, by 2 to 6 dB. At the finest scales, under two cells, DeepESD is close to the truth (+0.5 dB) while the U-Net has −13 dB, about a twentieth of the true variation, and that band alone makes up 71% of its score. The band holds 26 of the 90 rings and exists only along the grid's diagonals, so the score gives a lot of weight to the very finest detail. The U-Net builds its final map by enlarging a 64 × 64 map by interpolation and passing it through two convolutions, and it does not recreate the cell-to-cell variation of the true field. The example day below shows the same thing: a smooth band of rain where the true field has streaks.

**13. The U-Net's runs differ from each other more than DeepESD's on everything except the day-to-day error.** The standard deviation over runs is 0.29 against 0.085 mm/day for SDII, 2.0 against 0.8 mm for Rx1day, 0.10 against 0.03 mm/day for the Wasserstein distance and 10.7 against 1.5 dB² for RALSD, all over the domain. For MAE and RMSE the two networks' spreads are alike (0.03 against 0.02, and 0.01 against 0.01). One U-Net run would have been enough to rank the networks on MAE, and not enough to say anything about its heavy rain.

### What the choice of settings can and cannot explain

- **The two networks stop by the same rule.** Both use a patience of 15. On the early-stopping years the U-Net's lowest loss averages 25.08 mm² over its 10 runs and DeepESD's 27.41; in the comparison of settings made beforehand the same settings gave 25.05 and 27.46 (`docs/unet_sweep.md`).
- **DeepESD still gains a little from a longer patience, and the U-Net does not.** In that comparison DeepESD reached 27.17 with a patience of 30, which is about 0.3 lower than with 15 (27.166 against 27.464), more than its spread between seeds (0.20 to 0.22), and lower in 8 of the 10 seeds. The U-Net reached 25.05 with either. So about 0.3 of the 2.3 mm² between the networks on those years could still be the stopping rule. A patience of 15 was kept for both so that one rule applies to both. With a patience of 30, DeepESD's runs in that comparison took 259 to 412 epochs, more than the limit of 300 epochs that the runs scored here were given.
- **The settings were chosen by the loss they are judged on.** Each network's learning rate and patience were chosen for giving a low loss on 1979 to 1980, so its loss on those two years flatters it a little. The test years played no part in any choice, so the scores in the tables above do not have this problem.
- **The two networks were not tuned with equal effort.** The U-Net was compared at three learning rates and three values of patience, from five seeds each. DeepESD was compared at five learning rates with a patience of 5, from three seeds each, and later at one learning rate with a patience of 15 and 30, from ten seeds.

### Cost

| | DeepESD | U-Net |
|---|---|---|
| Weights | 4,228,989 | 565,505 |
| One epoch on the graphics card (s) | 0.45 | 2.23 |
| One epoch on the processor (s) | 2.39 | 62.40 |
| Epochs in a run | 176 to 275 | 38 to 60 |
| One run on the graphics card (s) | 72 to 120 | 83 to 132 |
| Peak card memory while training (GB) | 0.73 | 3.06 |

The epoch times and the peak memory are from `docs/timing.md` (batches of 32 days, on an RTX 5080), and the epochs and seconds of a run from the run records. The U-Net has fewer weights but does more arithmetic for each day, so one of its epochs takes about five times as long on the card; it needs about a fifth as many epochs, so a run of either network takes one to two minutes. On the processor a U-Net run would take roughly 50 minutes and a DeepESD run roughly 9: these two figures are worked out from the epoch times and the mean number of epochs, and were not measured.

Scoring one run on the 20 test years takes about 30 seconds for either network, with a peak of 6.9 GB of card memory; the bootstrap of all 21 sets of scores takes about two minutes.

### Reading the intervals with care

For the "mean absolute bias of mean rainfall" rows, the score tends to sit near the lower end of its interval. Resampling years adds noise to the bias at each cell, and an average of absolute values cannot cancel noise, so the resampled values tend to lie above the actual one. Those intervals are a rough guide only. The other rows are not affected in this way.

The intervals describe one source of uncertainty, the choice of test years, for one simulation. They say nothing about how the scores would change with a different climate model, a different region, or the future period, none of which has been scored here.

### Figures

![Maps over land of the bias of mean rainfall and of RMSE, 1981 to 2000, for climatology, one DeepESD run and one U-Net run](figures/score_maps_1981_2000_rung2.png)

Bias of mean rainfall (top) and RMSE (bottom) at each land cell, for climatology, the DeepESD run from seed 0 and the U-Net run from seed 0. Seed 0 is drawn because it is the first run of each, not because of its scores.

![One day of the test period: the inputs, the rain that fell, and the three predictions](figures/example_day_1981_2000_1983-01-23_rung2.png)

23 January 1983, the wettest day over land in the test period, chosen by that rule and not by how well it was predicted. From left: humidity and wind at 850 hPa on the coarse grid, the rain that fell, climatology's mean map for January, the DeepESD run from seed 0 and the U-Net run from seed 0. On this day both networks put the rain band in the right place. Neither has the fine streaks of the true field, and the U-Net's band is the smoother of the two.

### How to reproduce

```bash
# The comparisons of settings (early-stopping years only).
uv run python scripts/lr_sweep.py
uv run python scripts/settings_sweep.py run --model unet \
    --lrs 3e-4 1e-3 3e-3 --patience 5 15 30 --seeds 0 1 2 3 4 --save runs/sweeps/unet.json
uv run python scripts/settings_sweep.py run --model deepesd \
    --lrs 3e-4 --patience 15 30 --seeds 0 1 2 3 4 5 6 7 8 9 --save runs/sweeps/deepesd.json
uv run python scripts/settings_sweep.py report \
    --results runs/sweeps/unet.json runs/sweeps/deepesd.json --final-runs runs/deepesd-mse-seed*

# Train the 10 runs of each network. The tag puts DeepESD's runs in folders
# of their own, beside the first runs.
for seed in 0 1 2 3 4 5 6 7 8 9; do
    uv run python -m nzrain.train --model deepesd --seed $seed --patience 15 --tag p15
    uv run python -m nzrain.train --model unet --seed $seed
done

# Score climatology and each run on the test years. This is done once per final model.
uv run python scripts/evaluate.py --climatology --period test_hist --final
for seed in 0 1 2 3 4 5 6 7 8 9; do
    uv run python scripts/evaluate.py --run runs/deepesd-mse-p15-seed$seed --period test_hist --final
    uv run python scripts/evaluate.py --run runs/unet-mse-seed$seed --period test_hist --final
done

# The tables, with the bootstrap by year. Writes runs/summary_test_hist.json.
uv run python scripts/summarise.py --period test_hist \
    --runs runs/deepesd-mse-p15-seed? runs/unet-mse-seed?

# The two checks on the early-stopping years. Each run must first have been
# scored on those years: uv run python scripts/evaluate.py --run <run folder>
uv run python scripts/wet_bias_check.py \
    --runs runs/deepesd-mse-seed? runs/deepesd-mse-p15-seed? runs/unet-mse-seed?
uv run python scripts/spectrum_check.py \
    --runs runs/deepesd-mse-seed? runs/deepesd-mse-p15-seed? runs/unet-mse-seed?

# The figures.
uv run python scripts/figures.py --period test_hist --suffix rung2 \
    --runs runs/deepesd-mse-p15-seed0 runs/unet-mse-seed0
```

Training on the graphics card is not exactly repeatable, so a new set of runs will give slightly different numbers. Each run's settings, training curve and scores are in `runs/<name>/`, and `runs/summary_test_hist.json` holds every number in the tables together with each run's own score.

## The first DeepESD runs, with patience 5

### What happened, in order

1. DeepESD was trained 10 times with a patience of 5 (`runs/deepesd-mse-seed0` to `9`). These were its final runs at the time, and they were scored on the test years.
2. The settings of the U-Net were then compared on the early-stopping years, and DeepESD was included with a longer patience. That showed that a patience of 5 had stopped DeepESD's runs early: their lowest loss on those years averages 29.12 mm², against 27.46 in new runs with a patience of 15 (`docs/unet_sweep.md`). In the first runs, the four that stopped earliest are the four with the highest loss.
3. A patience of 15, the U-Net's, was chosen for DeepESD from the early-stopping years alone. No test-year score entered the decision.
4. DeepESD was trained 10 more times with a patience of 15 (`runs/deepesd-mse-p15-seed0` to `9`), and those runs were scored on the test years once. They are the DeepESD of the tables above.

The first runs, their records and their scores are unchanged in the repository. Their results follow as they were first reported.

### Training runs

| Run | Learning rate | Epochs run | Best epoch | Lowest early-stopping loss | Seconds |
|---|---|---|---|---|---|
| deepesd-mse-seed0 | 3e-04 | 110 | 105 | 28.48 | 44.6 |
| deepesd-mse-seed1 | 3e-04 | 91 | 86 | 28.93 | 34.8 |
| deepesd-mse-seed2 | 3e-04 | 62 | 57 | 30.52 | 26.2 |
| deepesd-mse-seed3 | 3e-04 | 94 | 89 | 28.92 | 40.9 |
| deepesd-mse-seed4 | 3e-04 | 127 | 122 | 28.11 | 54.9 |
| deepesd-mse-seed5 | 3e-04 | 76 | 71 | 29.56 | 29.4 |
| deepesd-mse-seed6 | 3e-04 | 100 | 95 | 28.63 | 40.3 |
| deepesd-mse-seed7 | 3e-04 | 80 | 75 | 29.66 | 30.8 |
| deepesd-mse-seed8 | 3e-04 | 67 | 62 | 29.79 | 26.1 |
| deepesd-mse-seed9 | 3e-04 | 110 | 105 | 28.59 | 45.6 |

Each run stopped after 5 epochs in a row without a new lowest loss. They ran for 62 to 127 epochs and reached a lowest loss of 28.11 to 30.52.

### Scores

In these two tables the DeepESD column is the mean of the 10 first runs, and the last column is that mean minus climatology.

**Whole domain**

| Score | Climatology | DeepESD, mean of 10 runs | SD over runs | DeepESD minus climatology |
|---|---|---|---|---|
| MAE (mm/day) | 4.262 [4.197, 4.325] | 2.429 [2.366, 2.491] | 0.0298 | −1.832 [−1.868, −1.796] |
| RMSE (mm/day) | 7.917 [7.697, 8.112] | 5.401 [5.231, 5.556] | 0.0607 | −2.516 [−2.580, −2.442] |
| Bias of mean rainfall (mm/day) | 0.071 [−0.010, 0.161] | 0.216 [0.194, 0.236] | 0.0551 | 0.145 [0.057, 0.223] |
| Mean absolute bias of mean rainfall (mm/day) | 0.123 [0.108, 0.203] | 0.264 [0.255, 0.283] | 0.0340 | 0.141 [0.065, 0.164] |
| Bias of SDII (mm/day) | −5.269 [−5.439, −5.096] | −2.426 [−2.522, −2.337] | 0.0689 | 2.843 [2.726, 2.948] |
| Mean absolute bias of SDII (mm/day) | 5.269 [5.096, 5.439] | 2.426 [2.337, 2.522] | 0.0689 | −2.843 [−2.948, −2.726] |
| Bias of Rx1day (mm) | −66.80 [−68.93, −64.61] | −29.66 [−31.25, −28.25] | 1.367 | 37.14 [35.78, 38.49] |
| Mean absolute bias of Rx1day (mm) | 66.80 [64.61, 68.93] | 29.66 [28.25, 31.25] | 1.367 | −37.14 [−38.49, −35.78] |
| Wasserstein distance (mm/day) | 3.389 | 1.018 | 0.0483 | −2.371 |
| RALSD (dB²) | 189.0 | 31.2 | 3.85 | −157.8 |
| CRPS (mm/day) | 2.600 [2.530, 2.665] | 2.429 [2.366, 2.491] | 0.0298 | −0.171 [−0.196, −0.145] |
| CRPS skill against climatology | 0.000 [0.000, 0.000] | 0.066 [0.056, 0.075] | 0.0115 | 0.066 [0.056, 0.075] |

**Land only**

| Score | Climatology | DeepESD, mean of 10 runs | SD over runs | DeepESD minus climatology |
|---|---|---|---|---|
| MAE (mm/day) | 6.435 [6.349, 6.519] | 3.353 [3.271, 3.431] | 0.0478 | −3.082 [−3.127, −3.041] |
| RMSE (mm/day) | 10.885 [10.635, 11.102] | 6.798 [6.619, 6.962] | 0.0839 | −4.087 [−4.192, −3.978] |
| Bias of mean rainfall (mm/day) | 0.116 [−0.025, 0.264] | 0.239 [0.213, 0.267] | 0.0800 | 0.123 [−0.016, 0.256] |
| Mean absolute bias of mean rainfall (mm/day) | 0.237 [0.139, 0.404] | 0.300 [0.291, 0.326] | 0.0508 | 0.063 [−0.093, 0.168] |
| Bias of SDII (mm/day) | −5.712 [−5.894, −5.522] | −2.752 [−2.845, −2.667] | 0.0795 | 2.959 [2.808, 3.103] |
| Mean absolute bias of SDII (mm/day) | 5.712 [5.522, 5.894] | 2.752 [2.667, 2.845] | 0.0795 | −2.959 [−3.103, −2.808] |
| Bias of Rx1day (mm) | −83.05 [−85.40, −80.50] | −32.41 [−33.67, −31.19] | 1.425 | 50.63 [48.42, 52.84] |
| Mean absolute bias of Rx1day (mm) | 83.05 [80.50, 85.40] | 32.41 [31.19, 33.67] | 1.425 | −50.63 [−52.84, −48.42] |
| Wasserstein distance (mm/day) | 4.118 | 1.262 | 0.0649 | −2.855 |
| CRPS (mm/day) | 3.994 [3.897, 4.084] | 3.353 [3.271, 3.431] | 0.0478 | −0.642 [−0.677, −0.609] |
| CRPS skill against climatology | 0.000 [0.000, 0.000] | 0.161 [0.154, 0.168] | 0.0120 | 0.161 [0.154, 0.168] |

### What the longer patience changed on the test years

The second set of runs minus the first, with the interval of the difference on the same resampled years:

| Score | Whole domain | Land only |
|---|---|---|
| MAE (mm/day) | −0.068 [−0.072, −0.065] | −0.089 [−0.096, −0.083] |
| RMSE (mm/day) | −0.163 [−0.171, −0.153] | −0.228 [−0.241, −0.215] |
| Bias of mean rainfall (mm/day) | −0.022 [−0.031, −0.014] | 0.013 [0.000, 0.026] |
| Mean absolute bias of mean rainfall (mm/day) | −0.025 [−0.030, −0.020] | 0.004 [−0.007, 0.013] |
| Bias of SDII (mm/day) | 0.101 [0.083, 0.115] | 0.110 [0.092, 0.127] |
| Bias of Rx1day (mm) | 3.54 [3.19, 3.93] | 3.86 [3.13, 4.58] |
| Wasserstein distance (mm/day) | −0.103 | −0.117 |
| RALSD (dB²) | −12.7 | – |
| CRPS (mm/day) | −0.068 [−0.072, −0.065] | −0.089 [−0.096, −0.083] |
| CRPS skill against climatology | 0.026 [0.025, 0.028] | 0.022 [0.021, 0.024] |

- **The day-to-day error fell a little.** MAE over the domain went from 2.43 to 2.36 mm/day and RMSE from 5.40 to 5.24. The differences are two to three times the larger standard deviation over runs, and their intervals do not contain zero. For RMSE every run of the second set is below every run of the first; for MAE the two sets overlap.
- **The CRPS skill rose** from 0.066 to 0.092 over the domain and from 0.161 to 0.183 over land.
- **The shortfall in heavy rain shrank a little**: the yearly maximum is too low by 26 mm in place of 30 mm over the domain.
- **The spectrum score improved** from 31 to 18.5 dB². `docs/spectrum_check.md` shows the reason on the early-stopping years: the first runs' maps had too much variation at the finest scales (+6.5 dB under two cells, which made up half of their score), and the longer training removed it (+0.5 dB).
- **The wet bias did not change much**: 0.19 mm/day in place of 0.22 over the domain, and 0.25 in place of 0.24 over land, where the interval for the difference runs from 0.000 to 0.026.
- **The runs became more alike.** The standard deviation over runs fell from 0.030 to 0.020 mm/day for MAE and from 0.061 to 0.013 for RMSE, over the domain.

No finding about DeepESD and climatology is reversed between the two sets: findings 1 to 5 above held for the first runs too, with the first runs' numbers. Finding 6 changed. With the first runs, training again changed the scores by a few percent (MAE over land from 3.28 to 3.43), which fits with those runs having stopped at different stages of training.

The figures drawn for the first runs are kept: [score maps](figures/score_maps_1981_2000.png) and [the example day](figures/example_day_1981_2000_1983-01-23.png), each for climatology and the first DeepESD run from seed 0.

### How to reproduce the first runs

```bash
# Train the 10 first runs, with the patience they had.
for seed in 0 1 2 3 4 5 6 7 8 9; do
    uv run python -m nzrain.train --model deepesd --seed $seed --patience 5
done

# Score them on the test years.
for seed in 0 1 2 3 4 5 6 7 8 9; do
    uv run python scripts/evaluate.py --run runs/deepesd-mse-seed$seed --period test_hist --final
done

# The tables above, and the second set minus the first.
# Writes runs/summary_test_hist_first_runs.json.
uv run python scripts/summarise.py --period test_hist \
    --runs runs/deepesd-mse-seed? runs/deepesd-mse-p15-seed? \
    --out runs/summary_test_hist_first_runs.json

# Their figures.
uv run python scripts/figures.py --period test_hist --runs runs/deepesd-mse-seed0
```
