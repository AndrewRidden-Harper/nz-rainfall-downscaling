# Results

Every number here comes from the files under `runs/`; the commands that produced them are at the end. All of the data are simulated: the "true" rainfall is a regional climate model's, and the inputs are that model's own fields, coarsened.

## The scores in short

Scores on the 7,300 days of 1981 to 2000:

![Seven rows of bar charts, one for each score of the table: the five models over the whole area and over land, with a box-and-whisker plot of each network's 10 runs](figures/scores.png)

The scores of the table below as a chart. Each bar ends at the number in the table, and the two panels of a score share one scale. Over the end of a network's bar lies a box-and-whisker plot of its 10 runs: the box holds the middle half of them, the line in it is their median, and the whiskers reach the lowest and the highest run. Where no box can be seen, the runs differ by less than the width of its lines. `scripts/scores_figure.py` draws the chart from the same saved scores as the table.

| Score | Climatology | DeepESD | U-Net | Bernoulli-gamma DeepESD | Bernoulli-gamma U-Net |
|---|---|---|---|---|---|
| CRPS (mm/day) | 2.60 / 3.99 | 2.36 / 3.26 | 2.08 / 2.91 | 1.56 / 2.13 | 1.47 / 2.04 |
| CRPS skill against climatology | 0.00 / 0.00 | 0.09 / 0.18 | 0.20 / 0.27 | 0.40 / 0.47 | 0.44 / 0.49 |
| MAE (mm/day) | 4.26 / 6.44 | 2.36 / 3.26 | 2.08 / 2.91 | 2.15 / 2.99 | 2.01 / 2.83 |
| RMSE (mm/day) | 7.92 / 10.88 | 5.24 / 6.57 | 5.06 / 6.29 | 5.46 / 6.76 | 5.15 / 6.48 |
| Bias of mean rainfall (mm/day) | +0.07 / +0.12 | +0.19 / +0.25 | −0.03 / −0.03 | −0.20 / −0.20 | −0.20 / −0.31 |
| Bias of the wettest day of the year, Rx1day (mm) | −67 / −83 | −26 / −29 | −20 / −22 | −31 / −33 | −22 / −26 |
| RALSD (dB²), whole domain only | 189.0 | 18.5 | 73.4 | 46.7 | 89.6 |

How to read the table:

- **Two numbers in a cell:** the whole domain, which is 83% sea, then land only.
- **Each network's number** is the mean of its 10 runs.
- **Lower is better**, except for the skill. A bias is better the closer it is to zero: it is the prediction minus the truth, so a negative bias means too little rain.
- **MAE and RMSE** are the mean absolute error and the root-mean-square error of a single predicted value.
- **CRPS** scores a whole predicted distribution against the rain that fell. For a model that gives one value it equals the MAE.
- **For a Bernoulli-gamma model**, every row except the two CRPS rows scores the mean of each cell's distribution.
- **RALSD** compares the spatial detail of the maps with that of the truth.
- **The full tables** are below, with the spread between runs and intervals from resampling the test years. `scripts/short_table.py` prints the table above from the saved scores, and `tests/test_short_table.py` checks that this page holds it.

## Rungs 1 to 3: climatology, DeepESD and the U-Net with two kinds of output, on 1981 to 2000

### What was compared

The project was built in stages, called rungs: rung 1 is DeepESD against climatology, rung 2 the U-Net, and rung 3 the U-Net with a Bernoulli-gamma output. The Bernoulli-gamma DeepESD was added after rung 3.

- **Climatology**, the baseline. Its single-value prediction for a day is the mean rainfall map of that calendar month in the fitting years, 1961 to 1978. For CRPS it is scored as a distribution: 504 of the fitting years' days of that calendar month, evenly spaced (all of them in February), used as an ensemble.
- **DeepESD**, a small convolutional network trained on squared error. Its layers are those of the training example in the benchmark's code repository: three convolutions, then one dense layer that gives every rainfall cell its own weights (4.2 million weights in all). It is not one of the benchmark paper's models: the paper's two DeepESD entries are trained with other losses (`docs/design.md`, "Models"). Trained 10 times, from seeds 0 to 9, at learning rate 3e-4.
- **The U-Net**, a network made of convolutions throughout, so its weights are shared across positions (0.57 million weights). It works on the coarse input grid, moves its features onto the target area (`docs/unet_alignment.md`), enlarges them in two steps, and is given the terrain height. Trained on squared error, 10 times, from seeds 0 to 9, at learning rate 1e-3.
- **The U-Net with a Bernoulli-gamma output**, the same network with three output maps in place of one (565,539 weights). For each cell and day it predicts a distribution of the rainfall and not one value: the chance that more than 1 mm falls, and the shape and scale of a gamma distribution for the amount above 1 mm on such a day. A day with 1 mm or less counts as a day with none. It is trained on the negative log-likelihood of the rain that fell (`docs/design.md`, "Losses"), 10 times, from seeds 0 to 9, at learning rate 1e-3. A Bernoulli-gamma output is not this project's idea: three of the benchmark paper's models use one. Scoring with CRPS is an addition made here; the paper names CRPS in its sect. 4.4. Below it is called the Bernoulli-gamma U-Net, and "the U-Net" alone means the one trained on squared error.
- **DeepESD with a Bernoulli-gamma output**, the fifth model. DeepESD's dense layer gives every cell three values in place of one, and the same step as in the U-Net turns them into the chance of more than 1 mm and the shape and scale of a gamma distribution (12,650,365 weights, of which 12,632,064 are in the dense layer). It is trained on the same negative log-likelihood, 10 times, from seeds 0 to 9, at learning rate 1e-4. The design is not new: the benchmark paper's DeepESD-IDL entry is DeepESD trained with a Bernoulli-gamma loss (its sect. 2.3.1). The runs here are this project's own, with settings chosen here. Below it is called the Bernoulli-gamma DeepESD.

All four networks take the day's 15 coarse input fields. Three of them stop training by the same rule: when the loss on the early-stopping years, 1979 to 1980, has not reached a new low for 15 epochs in a row (a patience of 15). The Bernoulli-gamma DeepESD has a patience of 30, which the rule for choosing settings gave it. Each network's settings were chosen on those two years (`docs/lr_sweep.md`, `docs/unet_sweep.md`, `docs/unet_bg_sweep.md`, `docs/deepesd_bg_sweep.md`). All five models were then scored on the 7,300 days of 1981 to 2000.

The four networks form a two-by-two: DeepESD and the U-Net, each trained with squared error and with the Bernoulli-gamma output. Findings 14 to 22 are about the two with the Bernoulli-gamma output.

A side study of what the loss alone changes, with the U-Net fixed and three losses, is in `docs/loss_study.md`. It is scored on the early-stopping years only and adds nothing to the tables here.

**DeepESD was trained twice, and this section reports the second set of runs.** Its first 10 runs stopped with a patience of 5 and were scored on the test years. A comparison made afterwards on the early-stopping years showed that this ended the runs too soon, so the network was trained again with a patience of 15 and scored once more. The first runs are kept and are reported in full under "The first DeepESD runs, with patience 5" below, with the difference between the two sets.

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

The Bernoulli-gamma U-Net:

| Run | Learning rate | Patience | Epochs run | Best epoch | Lowest early-stopping loss | Seconds |
|---|---|---|---|---|---|---|
| unet-bg-seed0 | 1e-03 | 15 | 37 | 22 | 1.2512 | 89.2 |
| unet-bg-seed1 | 1e-03 | 15 | 35 | 20 | 1.2445 | 82.6 |
| unet-bg-seed2 | 1e-03 | 15 | 35 | 20 | 1.2467 | 82.0 |
| unet-bg-seed3 | 1e-03 | 15 | 35 | 20 | 1.2420 | 82.9 |
| unet-bg-seed4 | 1e-03 | 15 | 34 | 19 | 1.2489 | 80.4 |
| unet-bg-seed5 | 1e-03 | 15 | 33 | 18 | 1.2500 | 78.6 |
| unet-bg-seed6 | 1e-03 | 15 | 33 | 18 | 1.2434 | 78.9 |
| unet-bg-seed7 | 1e-03 | 15 | 39 | 24 | 1.2429 | 92.6 |
| unet-bg-seed8 | 1e-03 | 15 | 32 | 17 | 1.2502 | 75.1 |
| unet-bg-seed9 | 1e-03 | 15 | 34 | 19 | 1.2502 | 79.5 |

The Bernoulli-gamma DeepESD:

| Run | Learning rate | Patience | Epochs run | Best epoch | Lowest early-stopping loss | Seconds |
|---|---|---|---|---|---|---|
| deepesd-bg-seed0 | 1e-04 | 30 | 236 | 206 | 1.2985 | 187.0 |
| deepesd-bg-seed1 | 1e-04 | 30 | 231 | 201 | 1.3035 | 183.9 |
| deepesd-bg-seed2 | 1e-04 | 30 | 247 | 217 | 1.3005 | 192.4 |
| deepesd-bg-seed3 | 1e-04 | 30 | 250 | 220 | 1.3022 | 196.5 |
| deepesd-bg-seed4 | 1e-04 | 30 | 231 | 201 | 1.2974 | 178.7 |
| deepesd-bg-seed5 | 1e-04 | 30 | 208 | 178 | 1.2983 | 163.7 |
| deepesd-bg-seed6 | 1e-04 | 30 | 203 | 173 | 1.3016 | 162.0 |
| deepesd-bg-seed7 | 1e-04 | 30 | 254 | 224 | 1.2967 | 205.8 |
| deepesd-bg-seed8 | 1e-04 | 30 | 215 | 185 | 1.2979 | 174.7 |
| deepesd-bg-seed9 | 1e-04 | 30 | 244 | 214 | 1.2988 | 197.4 |

For the two networks trained on squared error the loss is the mean squared error on 1979 to 1980, in mm². For the two Bernoulli-gamma networks it is the mean negative log-likelihood of the rain of those years under the predicted distributions; it has no simple unit, lower is better, and a prediction that ignores the day's weather scores 1.69 (`docs/unet_bg_sweep.md`). The two kinds of loss cannot be compared with each other.

No run reached the limit of 300 epochs, though the longest, a DeepESD run, stopped at 275. DeepESD's runs took 176 to 275 epochs and reached a lowest loss of 27.17 to 27.73 (mean 27.41). The U-Net's took 38 to 60 epochs and reached 24.88 to 25.40 (mean 25.08). Both agree with the comparison of settings made beforehand, where the same settings gave 27.46 and 25.05. A seed here labels a run and does not fix it: on the graphics card the same seed does not give exactly the same run twice (`docs/lr_sweep.md`).

The Bernoulli-gamma U-Net's runs took 32 to 39 epochs and the Bernoulli-gamma DeepESD's 203 to 254. None of the 20 gives the same output every day, as some runs of the Bernoulli-gamma DeepESD's comparison of settings did at higher learning rates (`docs/deepesd_bg_sweep.md`). The Bernoulli-gamma DeepESD's loss is higher than the Bernoulli-gamma U-Net's in every run.

### Scores

How to read the tables:

- Lower is better for every score except the CRPS skill, where higher is better, and the signed biases, which are better the closer they are to zero. A bias is the prediction minus the truth, so a negative bias means too little rain.
- Each network's column is the mean of its 10 runs. "SD over runs" is the standard deviation of the 10 runs' scores: how much the score changes when the same network is trained again.
- Square brackets hold a 95% interval from a bootstrap that resamples the 20 test years with replacement (10,000 times). It says how much the score would change with a different 20 years of weather. For a network the interval is for the mean of its 10 runs.
- Each area has a second table, of differences: one model minus another, with an interval computed on the same resampled years for both. An interval that does not contain zero means that resampling the test years rarely reverses the sign of the difference. It is computed for these trained networks, and says nothing about training them again.
- **When one network is said to do better than another.** Only when two things hold: the gap between them is clearly larger than the SD over runs of either, and the interval for the difference does not contain zero. The first guards against the luck of a training run, the second against the luck of the test years. "Clearly larger" is meant strictly: a gap within a tenth of the spread it is compared with counts as equal to it, and not as larger.
- The Wasserstein distance and RALSD have no interval, because recomputing them needs every day's whole map for each resampled period.
- For climatology, MAE and RMSE score its mean map, and CRPS scores its ensemble. DeepESD and the U-Net predict a single value, and the CRPS of a single value is its absolute error, so their CRPS rows equal their MAE rows.
- For the two Bernoulli-gamma networks, every row from MAE to RALSD scores the mean of each cell's predicted distribution, and the two CRPS rows score the distribution itself. Their CRPS is estimated from 1,000 random draws at every cell and day, with the estimator used for climatology's ensemble. That estimator scores a finite set of draws slightly too high: here by 0.0013 to 0.0014 mm/day over the domain and 0.0019 to 0.0020 over land, measured for every run. The number of draws and their seed were fixed on the early-stopping years (`docs/crps_draws.md`).
- Two squared errors appear in this project, and they differ a little. The loss in a run's training record (`history.csv`, and the "Training runs" tables above) is computed on the network's raw outputs, which can be negative. Every score in the "Scores" tables is computed after negative outputs have been set to 0, because rain cannot be negative.
- RALSD is computed by the benchmark's function, copied unchanged, and it has properties worth knowing. Each map's power spectrum is averaged over rings of equal distance from the centre of the spectrum, 90 rings on this grid. The score is the mean over the rings of the squared difference, in decibels, between the two averaged spectra; no square root is taken, hence dB². Every ring counts equally, including rings 64 to 89, which exist only along the grid's diagonals and hold the finest scales (down to about 1.4 cells). The rings are centred half a cell away from the zero-frequency point, the maps are not tapered at their edges before the transform, and missing values would be set to 0 (there are none here). A map with too little fine detail and a map with cell-to-cell noise both raise the score. `docs/spectrum_check.md` shows, for each run, which scales its score comes from and in which direction.

**Whole domain** (128 × 128 cells, of which 83% are sea)

| Score | Climatology | DeepESD, mean of 10 runs | SD over runs | U-Net, mean of 10 runs | SD over runs | Bernoulli-gamma U-Net, mean of 10 runs | SD over runs | Bernoulli-gamma DeepESD, mean of 10 runs | SD over runs |
|---|---|---|---|---|---|---|---|---|---|
| MAE (mm/day) | 4.262 [4.197, 4.325] | 2.361 [2.298, 2.421] | 0.0197 | 2.082 [2.024, 2.136] | 0.0304 | 2.012 [1.956, 2.066] | 0.0358 | 2.149 [2.089, 2.206] | 0.0192 |
| RMSE (mm/day) | 7.917 [7.697, 8.112] | 5.238 [5.073, 5.389] | 0.0133 | 5.057 [4.898, 5.200] | 0.0126 | 5.150 [4.987, 5.298] | 0.0309 | 5.464 [5.283, 5.626] | 0.0224 |
| Bias of mean rainfall (mm/day) | 0.071 [−0.010, 0.161] | 0.194 [0.170, 0.215] | 0.0562 | −0.031 [−0.056, −0.008] | 0.0848 | −0.204 [−0.234, −0.176] | 0.1241 | −0.200 [−0.239, −0.164] | 0.0683 |
| Mean absolute bias of mean rainfall (mm/day) | 0.123 [0.108, 0.203] | 0.239 [0.230, 0.259] | 0.0370 | 0.177 [0.177, 0.194] | 0.0241 | 0.268 [0.254, 0.293] | 0.0696 | 0.249 [0.230, 0.283] | 0.0406 |
| Bias of SDII (mm/day) | −5.269 [−5.439, −5.096] | −2.326 [−2.422, −2.238] | 0.0850 | −1.914 [−1.981, −1.853] | 0.2942 | −1.429 [−1.512, −1.355] | 0.3037 | −1.809 [−1.918, −1.710] | 0.1373 |
| Mean absolute bias of SDII (mm/day) | 5.269 [5.096, 5.439] | 2.326 [2.238, 2.422] | 0.0850 | 1.916 [1.855, 1.983] | 0.2924 | 1.435 [1.363, 1.517] | 0.2996 | 1.809 [1.710, 1.918] | 0.1372 |
| Bias of Rx1day (mm) | −66.80 [−68.93, −64.61] | −26.12 [−27.50, −24.92] | 0.815 | −20.47 [−21.56, −19.53] | 1.973 | −21.64 [−22.95, −20.51] | 3.051 | −31.17 [−33.08, −29.38] | 1.250 |
| Mean absolute bias of Rx1day (mm) | 66.80 [64.61, 68.93] | 26.12 [24.92, 27.51] | 0.815 | 20.57 [19.67, 21.69] | 1.919 | 21.73 [20.71, 23.11] | 2.940 | 31.17 [29.38, 33.08] | 1.250 |
| Wasserstein distance (mm/day) | 3.389 | 0.916 | 0.0282 | 0.662 | 0.1019 | 0.574 | 0.0734 | 0.782 | 0.0275 |
| RALSD (dB²) | 189.0 | 18.5 | 1.49 | 73.4 | 10.69 | 89.6 | 24.42 | 46.7 | 0.55 |
| CRPS (mm/day) | 2.600 [2.530, 2.665] | 2.361 [2.298, 2.421] | 0.0197 | 2.082 [2.024, 2.136] | 0.0304 | 1.467 [1.427, 1.507] | 0.0074 | 1.559 [1.514, 1.602] | 0.0063 |
| CRPS skill against climatology | 0.000 [0.000, 0.000] | 0.092 [0.083, 0.101] | 0.0076 | 0.199 [0.191, 0.207] | 0.0117 | 0.436 [0.431, 0.441] | 0.0028 | 0.401 [0.395, 0.407] | 0.0024 |

| Score | DeepESD minus Climatology | U-Net minus Climatology | U-Net minus DeepESD | Bernoulli-gamma U-Net minus Climatology | Bernoulli-gamma U-Net minus U-Net | Bernoulli-gamma DeepESD minus Climatology | Bernoulli-gamma DeepESD minus DeepESD | Bernoulli-gamma DeepESD minus Bernoulli-gamma U-Net |
|---|---|---|---|---|---|---|---|---|
| MAE (mm/day) | −1.901 [−1.937, −1.864] | −2.180 [−2.217, −2.141] | −0.279 [−0.288, −0.270] | −2.249 [−2.285, −2.212] | −0.069 [−0.073, −0.066] | −2.113 [−2.149, −2.076] | −0.212 [−0.219, −0.206] | 0.136 [0.129, 0.143] |
| RMSE (mm/day) | −2.679 [−2.747, −2.599] | −2.860 [−2.933, −2.775] | −0.182 [−0.195, −0.167] | −2.767 [−2.835, −2.688] | 0.094 [0.081, 0.104] | −2.453 [−2.515, −2.387] | 0.226 [0.201, 0.246] | 0.314 [0.289, 0.337] |
| Bias of mean rainfall (mm/day) | 0.123 [0.034, 0.203] | −0.103 [−0.190, −0.024] | −0.225 [−0.235, −0.215] | −0.275 [−0.360, −0.198] | −0.173 [−0.183, −0.163] | −0.271 [−0.355, −0.198] | −0.394 [−0.415, −0.374] | 0.004 [−0.010, 0.018] |
| Mean absolute bias of mean rainfall (mm/day) | 0.116 [0.039, 0.140] | 0.053 [−0.022, 0.079] | −0.062 [−0.076, −0.040] | 0.144 [0.062, 0.170] | 0.091 [0.071, 0.104] | 0.126 [0.044, 0.154] | 0.010 [−0.025, 0.050] | −0.018 [−0.028, −0.006] |
| Bias of SDII (mm/day) | 2.943 [2.831, 3.043] | 3.355 [3.218, 3.490] | 0.412 [0.356, 0.469] | 3.840 [3.695, 3.982] | 0.485 [0.458, 0.510] | 3.460 [3.330, 3.589] | 0.517 [0.462, 0.572] | −0.379 [−0.422, −0.337] |
| Mean absolute bias of SDII (mm/day) | −2.943 [−3.043, −2.831] | −3.353 [−3.488, −3.216] | −0.410 [−0.467, −0.354] | −3.834 [−3.976, −3.689] | −0.481 [−0.506, −0.455] | −3.460 [−3.588, −3.330] | −0.517 [−0.572, −0.462] | 0.374 [0.331, 0.416] |
| Bias of Rx1day (mm) | 40.69 [39.28, 42.07] | 46.33 [44.62, 47.81] | 5.64 [5.08, 6.24] | 45.16 [43.32, 46.83] | −1.17 [−1.82, −0.55] | 35.64 [34.41, 36.86] | −5.05 [−5.96, −4.17] | −9.52 [−10.58, −8.44] |
| Mean absolute bias of Rx1day (mm) | −40.69 [−42.07, −39.28] | −46.23 [−47.67, −44.48] | −5.55 [−6.09, −4.94] | −45.07 [−46.60, −43.17] | 1.16 [0.61, 1.84] | −35.64 [−36.86, −34.41] | 5.05 [4.17, 5.96] | 9.43 [8.28, 10.38] |
| Wasserstein distance (mm/day) | −2.474 | −2.728 | −0.254 | −2.815 | −0.087 | −2.607 | −0.133 | 0.208 |
| RALSD (dB²) | −170.5 | −115.5 | 54.9 | −99.4 | 16.2 | −142.3 | 28.2 | −42.9 |
| CRPS (mm/day) | −0.240 [−0.265, −0.213] | −0.519 [−0.544, −0.492] | −0.279 [−0.288, −0.270] | −1.133 [−1.164, −1.099] | −0.614 [−0.631, −0.597] | −1.042 [−1.071, −1.010] | −0.802 [−0.821, −0.783] | 0.091 [0.086, 0.097] |
| CRPS skill against climatology | 0.092 [0.083, 0.101] | 0.199 [0.191, 0.207] | 0.107 [0.104, 0.111] | 0.436 [0.431, 0.441] | 0.236 [0.233, 0.240] | 0.401 [0.395, 0.407] | 0.309 [0.304, 0.313] | −0.035 [−0.037, −0.033] |

**Land only** (2,804 cells, 17% of the domain)

| Score | Climatology | DeepESD, mean of 10 runs | SD over runs | U-Net, mean of 10 runs | SD over runs | Bernoulli-gamma U-Net, mean of 10 runs | SD over runs | Bernoulli-gamma DeepESD, mean of 10 runs | SD over runs |
|---|---|---|---|---|---|---|---|---|---|
| MAE (mm/day) | 6.435 [6.349, 6.519] | 3.263 [3.183, 3.341] | 0.0302 | 2.906 [2.830, 2.979] | 0.0479 | 2.831 [2.756, 2.903] | 0.0485 | 2.994 [2.914, 3.070] | 0.0292 |
| RMSE (mm/day) | 10.885 [10.635, 11.102] | 6.570 [6.393, 6.734] | 0.0270 | 6.294 [6.123, 6.449] | 0.0497 | 6.483 [6.316, 6.632] | 0.0573 | 6.759 [6.573, 6.926] | 0.0362 |
| Bias of mean rainfall (mm/day) | 0.116 [−0.025, 0.264] | 0.252 [0.223, 0.281] | 0.0952 | −0.034 [−0.059, −0.008] | 0.1621 | −0.308 [−0.345, −0.272] | 0.1651 | −0.200 [−0.241, −0.161] | 0.1247 |
| Mean absolute bias of mean rainfall (mm/day) | 0.237 [0.139, 0.404] | 0.304 [0.292, 0.332] | 0.0664 | 0.390 [0.383, 0.408] | 0.0474 | 0.494 [0.478, 0.521] | 0.0796 | 0.312 [0.293, 0.350] | 0.0553 |
| Bias of SDII (mm/day) | −5.712 [−5.894, −5.522] | −2.643 [−2.743, −2.548] | 0.0859 | −2.198 [−2.278, −2.122] | 0.4390 | −1.980 [−2.084, −1.886] | 0.3500 | −2.177 [−2.278, −2.084] | 0.2024 |
| Mean absolute bias of SDII (mm/day) | 5.712 [5.522, 5.894] | 2.643 [2.548, 2.743] | 0.0859 | 2.207 [2.134, 2.286] | 0.4307 | 2.001 [1.911, 2.101] | 0.3355 | 2.178 [2.084, 2.279] | 0.2020 |
| Bias of Rx1day (mm) | −83.05 [−85.40, −80.50] | −28.55 [−29.66, −27.52] | 0.905 | −21.72 [−22.91, −20.54] | 3.704 | −25.60 [−27.22, −24.14] | 3.297 | −32.85 [−34.42, −31.28] | 1.654 |
| Mean absolute bias of Rx1day (mm) | 83.05 [80.50, 85.40] | 28.55 [27.53, 29.66] | 0.905 | 22.25 [21.29, 23.51] | 2.968 | 25.84 [24.65, 27.46] | 3.067 | 32.85 [31.28, 34.42] | 1.654 |
| Wasserstein distance (mm/day) | 4.118 | 1.145 | 0.0418 | 0.823 | 0.1711 | 0.818 | 0.1433 | 1.023 | 0.0528 |
| CRPS (mm/day) | 3.994 [3.897, 4.084] | 3.263 [3.183, 3.341] | 0.0302 | 2.906 [2.830, 2.979] | 0.0479 | 2.036 [1.982, 2.088] | 0.0176 | 2.133 [2.075, 2.190] | 0.0119 |
| CRPS skill against climatology | 0.000 [0.000, 0.000] | 0.183 [0.176, 0.191] | 0.0076 | 0.273 [0.266, 0.279] | 0.0120 | 0.490 [0.486, 0.494] | 0.0044 | 0.466 [0.461, 0.471] | 0.0030 |

| Score | DeepESD minus Climatology | U-Net minus Climatology | U-Net minus DeepESD | Bernoulli-gamma U-Net minus Climatology | Bernoulli-gamma U-Net minus U-Net | Bernoulli-gamma DeepESD minus Climatology | Bernoulli-gamma DeepESD minus DeepESD | Bernoulli-gamma DeepESD minus Bernoulli-gamma U-Net |
|---|---|---|---|---|---|---|---|---|
| MAE (mm/day) | −3.172 [−3.218, −3.129] | −3.529 [−3.578, −3.483] | −0.358 [−0.370, −0.344] | −3.605 [−3.652, −3.560] | −0.075 [−0.084, −0.066] | −3.441 [−3.490, −3.396] | −0.269 [−0.279, −0.259] | 0.163 [0.151, 0.174] |
| RMSE (mm/day) | −4.315 [−4.423, −4.200] | −4.591 [−4.697, −4.478] | −0.276 [−0.300, −0.251] | −4.402 [−4.500, −4.295] | 0.188 [0.165, 0.211] | −4.126 [−4.222, −4.028] | 0.189 [0.162, 0.214] | 0.276 [0.243, 0.307] |
| Bias of mean rainfall (mm/day) | 0.136 [−0.006, 0.273] | −0.150 [−0.293, −0.012] | −0.285 [−0.304, −0.263] | −0.424 [−0.564, −0.289] | −0.274 [−0.291, −0.257] | −0.316 [−0.454, −0.183] | −0.451 [−0.480, −0.424] | 0.108 [0.085, 0.131] |
| Mean absolute bias of mean rainfall (mm/day) | 0.066 [−0.094, 0.176] | 0.152 [−0.013, 0.261] | 0.086 [0.055, 0.111] | 0.257 [0.087, 0.366] | 0.105 [0.089, 0.119] | 0.074 [−0.079, 0.174] | 0.008 [−0.035, 0.052] | −0.183 [−0.203, −0.155] |
| Bias of SDII (mm/day) | 3.069 [2.918, 3.212] | 3.514 [3.361, 3.665] | 0.445 [0.385, 0.506] | 3.731 [3.590, 3.873] | 0.217 [0.174, 0.257] | 3.534 [3.392, 3.669] | 0.465 [0.401, 0.528] | −0.197 [−0.245, −0.148] |
| Mean absolute bias of SDII (mm/day) | −3.069 [−3.212, −2.918] | −3.505 [−3.653, −3.351] | −0.436 [−0.495, −0.375] | −3.711 [−3.848, −3.569] | −0.206 [−0.243, −0.166] | −3.534 [−3.669, −3.391] | −0.465 [−0.527, −0.400] | 0.177 [0.128, 0.222] |
| Bias of Rx1day (mm) | 54.50 [52.22, 56.86] | 61.33 [59.40, 63.19] | 6.83 [5.68, 7.95] | 57.44 [55.13, 59.80] | −3.89 [−5.20, −2.58] | 50.20 [48.33, 51.96] | −4.30 [−5.84, −2.83] | −7.24 [−8.75, −5.86] |
| Mean absolute bias of Rx1day (mm) | −54.50 [−56.85, −52.22] | −60.80 [−62.56, −58.70] | −6.30 [−7.24, −5.09] | −57.20 [−59.35, −54.77] | 3.59 [2.39, 4.83] | −50.20 [−51.96, −48.33] | 4.30 [2.83, 5.84] | 7.00 [5.56, 8.30] |
| Wasserstein distance (mm/day) | −2.972 | −3.294 | −0.322 | −3.299 | −0.005 | −3.094 | −0.122 | 0.205 |
| CRPS (mm/day) | −0.731 [−0.769, −0.697] | −1.089 [−1.126, −1.054] | −0.358 [−0.370, −0.344] | −1.958 [−2.003, −1.912] | −0.870 [−0.892, −0.847] | −1.862 [−1.905, −1.816] | −1.131 [−1.153, −1.108] | 0.097 [0.088, 0.105] |
| CRPS skill against climatology | 0.183 [0.176, 0.191] | 0.273 [0.266, 0.279] | 0.090 [0.086, 0.093] | 0.490 [0.486, 0.494] | 0.218 [0.214, 0.221] | 0.466 [0.461, 0.471] | 0.283 [0.280, 0.286] | −0.024 [−0.026, −0.022] |

`tests/test_summarise.py` checks that the tables of this section are the ones `page_tables` in `scripts/summarise.py` makes from `runs/summary_test_hist.json`.

**Scores that only a distribution has**

Whole domain:

| Score | Climatology | Bernoulli-gamma U-Net, mean of 10 runs | SD over runs | Bernoulli-gamma DeepESD, mean of 10 runs | SD over runs |
|---|---|---|---|---|---|
| MAE of the distribution's median (mm/day) | – | 1.971 | 0.0094 | 2.076 | 0.0080 |
| CRPS minus the CRPS with observed amounts of 1 mm or less counted as none (mm/day) | – | 0.0626 | 0.00345 | 0.0597 | 0.00108 |
| CRPS estimate minus the fair estimate (mm/day) | – | 0.0013 | 0.00006 | 0.0014 | 0.00002 |
| Mean predicted probability of more than 1 mm | 0.3683 | 0.3501 | 0.00862 | 0.3549 | 0.00286 |
| Share of days with more than 1 mm | 0.3530 | 0.3530 | 0.00000 | 0.3530 | 0.00000 |
| Mean absolute difference of the two, cell by cell | 0.0166 | 0.0132 | 0.00246 | 0.0117 | 0.00081 |

Land only:

| Score | Climatology | Bernoulli-gamma U-Net, mean of 10 runs | SD over runs | Bernoulli-gamma DeepESD, mean of 10 runs | SD over runs |
|---|---|---|---|---|---|
| MAE of the distribution's median (mm/day) | – | 2.772 | 0.0234 | 2.883 | 0.0160 |
| CRPS minus the CRPS with observed amounts of 1 mm or less counted as none (mm/day) | – | 0.0410 | 0.00354 | 0.0370 | 0.00079 |
| CRPS estimate minus the fair estimate (mm/day) | – | 0.0019 | 0.00007 | 0.0020 | 0.00004 |
| Mean predicted probability of more than 1 mm | 0.4437 | 0.4223 | 0.01138 | 0.4311 | 0.00260 |
| Share of days with more than 1 mm | 0.4297 | 0.4297 | 0.00000 | 0.4297 | 0.00000 |
| Mean absolute difference of the two, cell by cell | 0.0177 | 0.0232 | 0.00408 | 0.0129 | 0.00156 |

- Climatology's predicted probability is the share of days with more than 1 mm among the fitting years' days of the same calendar month.
- The median is the single value with the lowest expected absolute error under a distribution, so its MAE shows what one value chosen for that score can reach.
- The second row keeps each forecast as it is and changes the observed rain. The distribution counts an amount of 1 mm or less as no rain, and the row is how much lower the CRPS would be if the observed rain were counted in the same way. It measures a choice in how the truth is counted, and not what a model that predicted small amounts would gain.
- The third row is the amount by which 1,000 draws score the CRPS too high (`docs/crps_draws.md`).

**Single values against single random draws**

A model that has a distribution can also be scored on one random draw from it for every cell and day. For a Bernoulli-gamma network a draw is no rain with the chance the network gives for that, and otherwise 1 mm plus a draw from the cell's gamma distribution. For climatology a draw is the rain of one randomly chosen day of the same calendar month in the fitting years, chosen separately for every cell. Five such sets of maps are scored for each run and for climatology; the table gives the mean over them (and over the 10 runs). The scores of one run's five sets differ very little; each run's `scores.json` holds their standard deviation.

**Every cell is drawn on its own, without regard to its neighbours or to the day before. A map of draws is therefore not a rain field**: it has cell-to-cell noise that real rain does not have, and these columns say nothing about area totals or runs of wet days (finding 19). The tables of draws have no intervals ("Reading the intervals with care").

Whole domain:

| Score | Climatology: mean map | Climatology: one draw per cell, 1 run | SD over runs | Bernoulli-gamma U-Net: one draw per cell, mean of 10 runs | SD over runs | Bernoulli-gamma DeepESD: one draw per cell, mean of 10 runs | SD over runs |
|---|---|---|---|---|---|---|---|
| MAE (mm/day) | 4.262 | 5.218 | – | 2.775 | 0.0644 | 2.947 | 0.0256 |
| RMSE (mm/day) | 7.917 | 11.094 | – | 6.999 | 0.2005 | 7.238 | 0.0485 |
| Bias of mean rainfall (mm/day) | 0.071 | 0.087 | – | −0.204 | 0.1241 | −0.200 | 0.0683 |
| Mean absolute bias of mean rainfall (mm/day) | 0.123 | 0.149 | – | 0.271 | 0.0672 | 0.253 | 0.0397 |
| Bias of SDII (mm/day) | −5.269 | −0.142 | – | −0.091 | 0.3307 | −0.231 | 0.1528 |
| Mean absolute bias of SDII (mm/day) | 5.269 | 0.328 | – | 0.483 | 0.0853 | 0.518 | 0.0400 |
| Bias of Rx1day (mm) | −66.80 | −2.01 | – | −1.47 | 4.413 | −9.06 | 1.328 |
| Mean absolute bias of Rx1day (mm) | 66.80 | 7.68 | – | 8.45 | 0.938 | 10.41 | 0.837 |
| Wasserstein distance (mm/day) | 3.389 | 0.118 | – | 0.281 | 0.0513 | 0.345 | 0.0204 |
| RALSD (dB²) | 189.0 | 472.0 | – | 328.0 | 12.16 | 332.3 | 3.42 |

Land only:

| Score | Climatology: mean map | Climatology: one draw per cell, 1 run | SD over runs | Bernoulli-gamma U-Net: one draw per cell, mean of 10 runs | SD over runs | Bernoulli-gamma DeepESD: one draw per cell, mean of 10 runs | SD over runs |
|---|---|---|---|---|---|---|---|
| MAE (mm/day) | 6.435 | 7.987 | – | 3.905 | 0.0786 | 4.120 | 0.0399 |
| RMSE (mm/day) | 10.885 | 15.170 | – | 8.898 | 0.2110 | 9.169 | 0.0711 |
| Bias of mean rainfall (mm/day) | 0.116 | 0.138 | – | −0.308 | 0.1650 | −0.201 | 0.1247 |
| Mean absolute bias of mean rainfall (mm/day) | 0.237 | 0.267 | – | 0.498 | 0.0787 | 0.317 | 0.0540 |
| Bias of SDII (mm/day) | −5.712 | −0.162 | – | −0.224 | 0.4181 | −0.302 | 0.2482 |
| Mean absolute bias of SDII (mm/day) | 5.712 | 0.370 | – | 0.843 | 0.0758 | 0.612 | 0.0693 |
| Bias of Rx1day (mm) | −83.05 | −4.12 | – | −1.58 | 4.369 | −7.01 | 1.779 |
| Mean absolute bias of Rx1day (mm) | 83.05 | 8.89 | – | 11.54 | 1.037 | 10.95 | 0.644 |
| Wasserstein distance (mm/day) | 4.118 | 0.181 | – | 0.359 | 0.0991 | 0.361 | 0.0458 |

### How these scores relate to the benchmark paper's

The benchmark is described in Rampal et al. (2026, arXiv 2606.29172). Where the benchmark's code repository has a function for a score, that function is used here. The scores differ from the paper's definitions in these ways.

- **RMSE.** Here it is the root-mean-square error over the days at each cell, then the mean over the cells. That is what the repository's code does, and what the opening of the paper's sect. 2.4 describes (metrics "computed at the grid-point level and spatially averaged"). The paper's Eq. 3, as printed, takes one square root over all days and cells together, which gives a number that is never smaller. The paper's scorecards use that pooled form, and the next section computes it for the models here.
- **RALSD.** Here it is the repository's function, copied unchanged: each data set's power spectra are averaged over the days first, and the score is the mean over wavenumbers of the squared difference in decibels, with no square root (dB²). The paper's Eq. 5 takes the square root of the mean squared difference of the log spectra, and its text says the score is computed for each day and then averaged over the days.
- **Mean rainfall, SDII and Rx1day.** Here each is reported as a bias: at each cell, the prediction's value over the period minus the truth's, then the mean over cells of that difference and of its absolute value. The paper scores each as the root-mean-square difference between the predicted and the true map (Table 3; sect. 2.4).
- **Wet days.** The SDII function copied from the repository counts a day as wet at 1 mm or more, as the paper's Eq. 4 does. The Bernoulli-gamma loss in this project counts a day as wet above 1 mm.
- **Scores the paper's table does not have.** MAE, CRPS and the Wasserstein distance are not among the paper's core metrics (Table 3). For the distribution of daily rainfall the paper uses a logarithmic histogram distance (Eq. 7), which is not computed here. The Wasserstein distance here is the quantity computed by a function in the repository.
- **Period.** The scores here are for 1981 to 2000, the period the files hold and the one in the caption of the paper's Table 3. Other parts of the paper give 1981 to 2010 (`docs/data_notes.md`).

For these reasons the numbers in the tables above cannot be set beside the paper's as they are. The next section puts five of the scores in the paper's form and sets them beside the paper's New Zealand values, with the limits that apply.

### Beside the paper's New Zealand scores

The benchmark paper gives New Zealand scores for 40 entries in its Supplementary Figure S12, for the experiment and the test years used here. On the five scores that could be put in the paper's form, the four networks of this project are roughly comparable with those entries: their values lie in or close to the range of the paper's. A precise or detailed comparison is beyond the scope of this project, for the reasons listed under the table, and none is attempted. Nothing here ranks this project's models among the paper's, and nothing here says that a model of this project does better than one of the paper's.

![Five panels, one for each score: a box-and-whisker plot of the paper's 40 entries, and this project's five models as bars](figures/paper_scores.png)

The five scores of the table below. In each panel the box-and-whisker plot sums up the paper's 40 entries: the box holds the middle half of them, the line in it is their median, and the whiskers reach their lowest and highest values. The shading and the dashed line carry the same range and median down the panel. A bar is one of this project's models: the mean of its 10 runs, with a line at its end that spans one standard deviation over the runs either side. Climatology has no runs. For all five scores a lower value is closer to the truth. The chart ranks nothing, and what limits the table limits the chart as well.

The scores in the chart and the table are not those of the main tables. They are computed from the same saved predictions and reduced as the paper's scorecards reduce them (`scripts/paper_form.py`). RMSE is the root of the mean squared error over all days and cells together. "Mean rainfall", "SDII" and "Rx1day" are each the root mean square over the grid cells of the map of that index's bias, in mm/day, mm/day and mm. RALSD is as in the main tables. All five are for the whole domain, and for all five a lower value is closer to the truth.

| | RMSE | Mean rainfall | SDII | Rx1day | RALSD |
|---|---|---|---|---|---|
| The paper's 40 entries: lowest | 5.42 | 0.14 | 0.31 | 6.79 | 0.32 |
| The paper's 40 entries: median | 6.25 | 0.405 | 1.49 | 23.6 | 24.9 |
| The paper's 40 entries: highest | 8.66 | 1.69 | 3.45 | 44 | 376 |
| The paper's DeepESD-IFCAv1 | 5.63 | 0.32 | 1.59 | 27.4 | 20 |
| The paper's DeepESD_IDL | 8.66 | 0.21 | 0.64 | 28.5 | 376 |
| The paper's ParamUNET | 5.65 | 0.51 | 1.43 | 22.5 | 93.4 |
| Here: Climatology | 8.580 | 0.186 | 5.433 | 70.68 | 189.0 |
| Here: DeepESD | 5.463 (0.015) | 0.306 (0.047) | 2.425 (0.084) | 27.73 (0.83) | 18.5 (1.5) |
| Here: U-Net | 5.271 (0.016) | 0.275 (0.024) | 2.030 (0.293) | 22.83 (1.89) | 73.4 (10.7) |
| Here: Bernoulli-gamma DeepESD | 5.713 (0.023) | 0.302 (0.039) | 1.913 (0.134) | 33.11 (1.24) | 46.7 (0.6) |
| Here: Bernoulli-gamma U-Net | 5.394 (0.033) | 0.387 (0.074) | 1.634 (0.298) | 25.08 (2.75) | 89.6 (24.4) |

- **This project's rows** give the mean of 10 runs, with the standard deviation over runs in brackets. A Bernoulli-gamma model is scored by the mean of each distribution. Climatology is the fitting years' mean map for each calendar month, and has no runs.
- **The paper's rows** are as printed in its figure, to three significant figures, with the entries' names as printed (`docs/paper_nz_scores.csv` has all 40). The three entries shown are the closest in design to the networks here: DeepESD-IFCAv1 has the layers of this project's DeepESD, DeepESD_IDL is DeepESD trained with a Bernoulli-gamma loss, and ParamUNET is a U-Net with a Bernoulli-gamma output. They are other groups' models with their own training choices, not versions of the ones here.

Where this project's values sit:

- **RMSE.** The four networks have 5.27 to 5.71 mm/day, at the low end of the paper's range (5.42 to 8.66), and the two U-Nets' values are below the paper's lowest. The squared-error U-Net was trained to make this score small, and both U-Nets' maps are smoother than the truth (findings 12 and 20), which RMSE does not count against them. With the caveats below, this does not show that they are the better models.
- **Mean rainfall.** 0.28 to 0.39 mm/day: all four networks are below the paper's median (0.405). The paper's lowest value is 0.14.
- **SDII and Rx1day.** 1.63 to 2.42 mm/day and 22.8 to 33.1 mm. On SDII all four networks are above the paper's median (1.49), in the half of its entries that is further from the truth. On Rx1day one is just below the median (23.6) and three are above it. The paper's lowest values are 0.31 mm/day and 6.79 mm.
- **RALSD.** DeepESD's 18.5 is below the paper's median (24.9). The other three networks have 46.7 to 89.6, in the upper part of the paper's range; the two U-Nets' maps are too smooth and the Bernoulli-gamma DeepESD's is speckled (findings 12 and 20). The paper's lowest value is 0.32.
- **Heavy rain and spatial detail together.** The paper's entries with its lowest values on these three scores are far closer to the truth than any model here. One entry, RCMGEM-mv-orog, has 0.31 mm/day, 6.79 mm and 0.32, where the closest of this project's networks on each score has 1.63, 22.8 and 18.5.
- **Climatology.** Its mean map has an RMSE of 8.58, close to the paper's highest value, and a mean-rainfall score of 0.19, close to the paper's lowest. A fixed map of the mean gets the mean about right and little else.

What limits this table:

- **The test-period rain was withheld in the paper and is not withheld here.** The paper's groups did not have the rain of the test period until their predictions were evaluated (its sect. 2.3). The files used here hold it. Every setting of this project was fixed on other years, and the extra scores in this table changed no setting (`docs/design.md`).
- **Single submissions against means of runs.** Each of the paper's entries is one submission, and the paper does not say whether its models were trained more than once. This project's values are means of 10 runs, and the brackets show how much single runs differ.
- **The paper's models serve more than this one case.** They cover three regions, two variables and two experiments. The models here were made and tuned for one region, one variable and one experiment.
- **The reductions were rebuilt, not run.** They follow the paper's Table 3 and what the paper's public evaluation scripts do, as read. That code was not run here. The maps of each index come from the benchmark repository's own functions.
- **The figure was read from the text stored in the PDF.** `docs/paper_nz_scores.csv` says how. The figure's caption and its legend disagree about which of a cell's two numbers is the score on 1981 to 2000; the legend was followed.
- **What is not compared.** The paper's sixth score, a distance between histograms (LHD), could not be rebuilt so as to agree with the figure, and is left out. The climate-change signal, which the paper scores, is not scored in this project. The paper's scorecards have no CRPS score, so the score by which this project judges its distribution models has no counterpart there.
- **Scores reflect more than the design of a network.** The paper says of its own rankings that they "reflect not only architectural choices but also differences in model selection and hyperparameter tuning" (its sect. 3.4). The same holds for any reading of this table.

Sources:

- The paper: Rampal et al. (2026), CORDEX-ML-Bench, [arXiv 2606.29172](https://arxiv.org/abs/2606.29172).
- The supplement with Figure S12, and the data: [Zenodo record 20985924](https://zenodo.org/records/20985924), under the CC BY 4.0 licence.
- The benchmark's code repository, whose functions compute the index maps: [WCRP-CORDEX/ml-benchmark](https://github.com/WCRP-CORDEX/ml-benchmark), under the MIT licence.
- The paper's evaluation suite, which was read and not used: [jgonzalezab/cordex-bench-eval](https://github.com/jgonzalezab/cordex-bench-eval).

To make the table again from the saved predictions, and then the chart from the saved values:

```bash
uv run python scripts/paper_form.py --runs runs/deepesd-mse-p15-seed? runs/unet-mse-seed? \
    runs/deepesd-bg-seed? runs/unet-bg-seed?
uv run python scripts/paper_figure.py
```

The first writes `runs/paper_form.json`, which holds every run's values, and the second reads it.

### Findings: DeepESD against climatology

These six findings were first written for DeepESD's first runs. The numbers here are the second set's, and what changed between the two sets is listed under "What the longer patience changed on the test years" below.

**1. On individual days DeepESD is much closer to the truth than climatology.** Its MAE is 2.36 mm/day against 4.26 over the whole domain, and 3.26 against 6.44 over land. Its RMSE is 5.24 against 7.92, and 6.57 against 10.88 over land. The intervals for the differences are far from zero, and the differences are about 100 to 200 times the standard deviation over the 10 runs.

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

**10. Cell by cell over land, a U-Net run's mean rainfall is further from the truth than a DeepESD run's, and most of that gap is the U-Net's runs disagreeing with each other.** The mean absolute bias of mean rainfall over land is 0.24 mm/day for climatology, 0.30 for DeepESD and 0.39 for the U-Net, where each network's number is the mean of its 10 runs' own scores. The U-Net's difference from DeepESD is 0.086 (interval 0.055 to 0.111), which is 1.3 times DeepESD's standard deviation over runs; the two sets of runs overlap (0.32 to 0.46 against 0.19 to 0.39), so this is a difference of averages and not of every run.

A run's score is high wherever that run is too wet or too dry, whether or not the other runs are off in the same direction at the same cells. `docs/bias_map_check.md` separates the two by scoring the map averaged over a network's 10 runs, which keeps the bias the runs share and cancels much of what differs between them:

- **What the runs share.** The mean map's score over land is 0.28 mm/day for the U-Net and 0.25 for DeepESD. So of the 0.086 between the networks, about 0.03 is left when each network's runs are averaged first.
- **What differs from run to run.** At a land cell the U-Net's 10 runs differ from each other by 0.34 mm/day (the standard deviation between runs, averaged over the land cells), against 0.24 for DeepESD's.
- **The dry main divide in the figure is one run's pattern.** The score maps below show the U-Net run from seed 0, which is too dry along the main divide of the South Island: 200 land cells are more than 1 mm/day too dry and 27 too wet, and the mean over the 293 land cells above 1,000 m is −0.64 mm/day. The 10 runs do not share this. Over the same high ground they range from −0.64 to +0.73 mm/day, and seed 0 is the driest of them. In the mean map the high ground is +0.06, and as many land cells are more than 1 mm/day too wet as too dry (42 and 42).
- **DeepESD's runs are more alike, and share a small wet bias over high ground**: +0.29 mm/day in the mean map, with single runs from −0.05 to +0.50. Its mean map is more than 1 mm/day too wet at 22 land cells and too dry by that much at none.

What these numbers show is that training the U-Net again moves its long-term mean over high ground by more than it moves DeepESD's. Why has not been tested. An earlier version of this finding gave a reason for a dry bias along the divide; the runs do not share such a bias, so that reason was dropped.

Over the whole domain the order is different: 0.12 for climatology, 0.18 for the U-Net and 0.24 for DeepESD as the mean of each run's own score (0.12 and 0.20 for the two networks' mean maps), and the interval for the U-Net's difference from climatology contains zero.

**11. The U-Net's shortfall in heavy rain is smaller on average, but its runs disagree.** Over the domain the yearly maximum is too low by 20 mm for the U-Net against 26 mm for DeepESD (a difference of 5.6 mm, interval 5.1 to 6.2, and every U-Net run is closer to the truth than every DeepESD run). Over land it is 22 mm against 29 mm, with single U-Net runs between 15 and 26 mm. The wet-day intensity is too low by 1.91 mm/day against 2.33 over the domain, but the U-Net's runs range from 1.43 to 2.26, and the gap between the networks (0.41) is only 1.4 times the U-Net's standard deviation over runs (0.29): its weakest runs fall inside the range of DeepESD's (2.22 to 2.44). Over land the gap (0.445) is about equal to the U-Net's standard deviation over runs (0.439): it is larger by 1%, and a gap this close to the spread is not counted by the rule given with the tables, so the U-Net is not shown to do better there. The Wasserstein distance is 0.66 mm/day against 0.92 over the domain. Both networks still fall well short on heavy rain, as expected of networks trained on squared error (finding 4).

**12. The U-Net's maps are too smooth at the finest scales, and its spectrum score is worse than DeepESD's.** RALSD is 73 dB² for the U-Net against 18.5 for DeepESD, with single runs from 57 to 87 against 16 to 22. `docs/spectrum_check.md` breaks the score down by spatial scale on the early-stopping years, where the two scores are 70 and 17.5. At every scale above two cells both networks' maps vary less than the truth, by 2 to 6 dB. At the finest scales, under two cells, DeepESD is close to the truth (+0.5 dB) while the U-Net has −13 dB, about a twentieth of the true variation, and that band alone makes up 71% of its score. The band holds 26 of the 90 rings and exists only along the grid's diagonals, so the score gives a lot of weight to the very finest detail. The U-Net builds its final map by enlarging a 64 × 64 map by interpolation and passing it through two convolutions, and it does not recreate the cell-to-cell variation of the true field. The example day below shows the same thing: a smooth band of rain where the true field has streaks.

**13. The U-Net's runs differ from each other more than DeepESD's on the heavy-rain, distribution and spectrum scores.** The standard deviation over runs is 0.29 against 0.085 mm/day for SDII, 2.0 against 0.8 mm for Rx1day, 0.10 against 0.03 mm/day for the Wasserstein distance and 10.7 against 1.5 dB² for RALSD, all over the domain. For MAE and RMSE the two networks' spreads are alike (0.03 against 0.02, and 0.01 against 0.01), and for the mean absolute bias of mean rainfall the U-Net's is the smaller (0.024 against 0.037). One U-Net run would have been enough to rank the networks on MAE, and not enough to say anything about its heavy rain.

### Findings: the two Bernoulli-gamma networks

The squared-error networks are called "DeepESD" and "the U-Net" here. The rule for "does better" is the one given with the tables, and every number below is in them or in the document named beside it. The two U-Nets were trained with the same learning rate and patience. The two DeepESDs were not ("What the choice of settings can and cannot explain"), so a difference between them compares two models as chosen, and not the two losses alone.

**14. Scored as distributions, the two Bernoulli-gamma networks have the lowest CRPS of the five models.** Over the domain the Bernoulli-gamma U-Net has 1.467 mm/day and the Bernoulli-gamma DeepESD 1.559, against 2.082 for the U-Net, 2.361 for DeepESD and 2.600 for climatology's ensemble. Their CRPS skill against climatology is 0.436 and 0.401 over the domain, and 0.490 and 0.466 over land. The gaps to the squared-error networks are many times the SD over runs.

**15. Most of that gain comes from predicting a spread at all, and little from a better single value.** The U-Net gives one value, so its CRPS is its MAE: 2.082 mm/day over the domain. The mean of the Bernoulli-gamma U-Net's distributions has an MAE of 2.012 and their median 1.971, and the distributions themselves have a CRPS of 1.467. CRPS scores a single value as a forecast that claims to be certain, and such a forecast pays in full on every day it is off. Climatology shows the same without any network: its mean map has an MAE of 4.262 and its ensemble a CRPS of 2.600. So the fair comparisons are a distribution against a distribution (finding 14) and a single value against a single value (finding 17).

**16. With the Bernoulli-gamma output the U-Net still does better than DeepESD on CRPS.** The difference is 0.091 mm/day over the domain (interval 0.086 to 0.097) and 0.097 over land (0.088 to 0.105). Between the two squared-error networks it is 0.279 and 0.358.

**17. As a single value, the mean of the distributions has a lower MAE and a higher RMSE than the same network's squared-error map.** Over the domain the MAE is 2.012 against 2.082 for the U-Net and 2.149 against 2.361 for DeepESD, and the RMSE is 5.150 against 5.057 and 5.464 against 5.238. By the rule all four differences count, over land too. A squared-error network is trained to make the squared error small and a Bernoulli-gamma network is not, so the direction for RMSE is as expected; no other reason was tested.

**18. The mean of the distributions is too dry, and part of that is built in.** The bias of mean rainfall over the domain is −0.204 mm/day for the Bernoulli-gamma U-Net and −0.200 for the Bernoulli-gamma DeepESD, where the U-Net has −0.031 and DeepESD +0.194.

- **The built-in part.** The distribution counts an amount of 1 mm or less as no rain, so its mean leaves that rain out. On the early-stopping years such amounts are 0.143 mm/day of the true mean, and the two networks' means are too dry there by 0.227 and 0.207 (`docs/wet_bias_check.md`). The rest is not explained here.
- **Cell by cell over land the Bernoulli-gamma U-Net is the furthest from the truth of the five models.** Its mean absolute bias of mean rainfall is 0.494 mm/day, against 0.390 for the U-Net, 0.312 for the Bernoulli-gamma DeepESD, 0.304 for DeepESD and 0.237 for climatology. Most of it is shared by its ten runs: the map averaged over them scores 0.429 (`docs/bias_map_check.md`).
- **No network has a smaller mean absolute bias of mean rainfall than climatology**, in either area.

**19. Heavy rain: the mean falls short as every single-value map does, and single random draws mostly do not. A map of draws is not a rain field.**

- **From the mean.** Over the domain the yearly maximum is too low by 21.6 mm for the Bernoulli-gamma U-Net and 31.2 mm for the Bernoulli-gamma DeepESD, against 20.5 mm for the U-Net and 26.1 mm for DeepESD. For the U-Net the gap is within the SD over runs; for DeepESD the Bernoulli-gamma mean is further off. A mean is an average over the amounts that could fall, whichever loss the network was trained with, so it falls short of the heaviest of them (finding 4).
- **From one random draw per cell.** Over the domain the yearly maximum is too low by 1.5 mm and 9.1 mm, and the wet-day intensity by 0.09 and 0.23 mm/day.
- **These rows show the shape of the distributions, not forecasting skill.** Climatology's draws know nothing about the day, and they are too low by 2.0 mm and 0.14 mm/day: about as close to the truth as the Bernoulli-gamma U-Net's draws, and closer than the Bernoulli-gamma DeepESD's. What separates a network's draws from climatology's is the error on the day: an MAE of 2.775 and 2.947 mm/day against 5.218.
- **A map of draws is not a rain field.** Every cell is drawn without regard to its neighbours or to the day before. The broad pattern of the day can still be seen in a drawn map (the figures below), under cell-to-cell noise that real rain does not have: the RALSD of the drawn maps is 328 and 332 dB², and the excess is at the finest scales (`docs/spectrum_check.md`). The total over a catchment, or any other number that depends on neighbouring cells being wet together, would not be right. Nothing here turns the distributions into maps that have both the right amounts and the structure of rain.

**20. The maps of means lack the detail of real rain, in two different ways.** The mean of the Bernoulli-gamma U-Net's distributions is too smooth, as the U-Net's map is (finding 12): on the early-stopping years both have too little variation at the finest scales. The mean of the Bernoulli-gamma DeepESD's distributions is speckled from cell to cell: it has too much variation at the finest scale, where DeepESD's map has about the right amount (`docs/spectrum_check.md`). Its RALSD is 46.7 dB², against 18.5 for DeepESD.

**21. The predicted chance of a wet day is about right on average.** Averaged over all days and cells, the predicted probability of more than 1 mm is 0.350 for the Bernoulli-gamma U-Net and 0.355 for the Bernoulli-gamma DeepESD, and more than 1 mm fell on 0.353 of them. Over land the three numbers are 0.422, 0.431 and 0.430. This is one check of one average. It does not show that the days given a chance of 0.8 were wet eight times in ten, and a full study of calibration is not part of this project.

**22. What did not work, and what is not shown.**

- **The Bernoulli-gamma DeepESD often gave the same output every day at higher learning rates**: in 10 of the 15 runs of its comparison of settings at 1e-3 and above (`docs/deepesd_bg_sweep.md`). None of its final runs, at 1e-4, did. Why was not looked into.
- **The larger network is not the better one.** The Bernoulli-gamma DeepESD has 12,650,365 weights and the Bernoulli-gamma U-Net 565,539 (finding 16).
- **The runs agree closely on CRPS and less on the scores of the mean.** For the Bernoulli-gamma U-Net the SD over runs is 0.007 mm/day for CRPS, 0.124 mm/day for the bias of mean rainfall and 3.05 mm for the bias of Rx1day, all over the domain. One run would place either network on CRPS, and would say little about the bias or the heavy rain of the Bernoulli-gamma U-Net's mean.
- **Calibration is checked by one average only** (finding 21).
- **Why the means are drier than the built-in part explains** was not looked into.
- **Nothing has been scored on 2080 to 2099.**

### What didn't work, and the limitations

What didn't work:

- **On mean rainfall no network improves on climatology cell by cell.** Averaged over its 10 runs, no network has a smaller mean absolute bias of mean rainfall than climatology. Single runs, the mean map of a network's runs, and the U-Net's bias averaged over the area can be closer (finding 3, the bias rows of the full tables, `docs/bias_map_check.md`).
- **Every network's single-value map makes the wettest day of the year too weak**, by 20 to 31 mm over the domain (findings 4, 11 and 19).
- **The mean of each Bernoulli-gamma model's distributions is too dry**, by about 0.2 mm/day over the domain. Part of that is built in: an amount of 1 mm or less counts as none (finding 18).
- **The Bernoulli-gamma models have a higher RMSE than the same networks trained on squared error** (finding 17).
- **The maps lack the detail of real rain.** The two U-Nets' maps are too smooth, and the mean of the Bernoulli-gamma DeepESD's distributions is speckled from cell to cell (findings 12 and 20).
- **A map of random draws is not a rain field.** The distributions hold the heavy rain cell by cell, but each cell is drawn on its own. A drawn map is therefore speckled: neighbouring cells do not vary together as they do in real rain (finding 19).
- **DeepESD's first runs stopped too early.** They used a patience of 5. The network was trained again with 15, and both sets are reported ("The first DeepESD runs, with patience 5", below).
- **The Bernoulli-gamma DeepESD often gave the same output every day at higher learning rates**: in 10 of the 15 runs of its comparison at 1e-3 and above (`docs/deepesd_bg_sweep.md`). Why was not looked into.
- **The U-Net's runs disagree with each other more than DeepESD's** on the heavy-rain, distribution and spectrum scores: SDII, Rx1day, the Wasserstein distance and RALSD (finding 13).
- **One of the benchmark paper's scores could not be rebuilt.** The histogram distance (LHD) did not agree with the paper's figure, so it is left out of the comparison.

Limitations:

- **The "perfect" set-up only.** The inputs are the regional model's own fields, coarsened. Nothing here was run on a global model's fields.
- **One regional climate model, one region, one variable.**
- **Each cell is predicted separately.** A distribution is given for every cell, and nothing says how neighbouring cells or neighbouring days vary together. So no map drawn from the distributions is a realistic rain field.
- **Small networks**, chosen so that all of the code can be read.
- **The test-period rain was public here.** Every setting was fixed on other years, and the test years were used for scoring only.
- **Calibration is checked by one average only.**
- **Nothing is scored on the warmer period, 2080 to 2099**, so nothing here says how these models behave in a changed climate.
- **The intervals describe one source of uncertainty**, the choice of test years, for one simulation.

### What the choice of settings can and cannot explain

- **The two squared-error networks stop by the same rule.** Both use a patience of 15. On the early-stopping years the U-Net's lowest loss averages 25.08 mm² over its 10 runs and DeepESD's 27.41; in the comparison of settings made beforehand the same settings gave 25.05 and 27.46 (`docs/unet_sweep.md`).
- **DeepESD still gains a little from a longer patience, and the U-Net does not.** In that comparison DeepESD reached 27.17 with a patience of 30, which is about 0.3 lower than with 15 (27.166 against 27.464), more than its spread between seeds (0.20 to 0.22), and lower in 8 of the 10 seeds. The U-Net reached 25.05 with either. So about 0.3 of the 2.3 mm² between the networks on those years could still be the stopping rule. A patience of 15 was kept for both so that one rule applies to both. With a patience of 30, DeepESD's runs in that comparison took 259 to 412 epochs, more than the limit of 300 epochs that the runs scored here were given.
- **The settings were chosen by the loss they are judged on.** Each network's learning rate and patience were chosen for giving a low loss on 1979 to 1980, so its loss on those two years flatters it a little. The test years played no part in any choice, so the scores in the tables above do not have this problem.
- **The networks were not tuned with equal effort.** The U-Net was compared at three learning rates and three values of patience, from five seeds each. DeepESD was compared at five learning rates with a patience of 5, from three seeds each, and later at one learning rate with a patience of 15 and 30, from ten seeds. The Bernoulli-gamma U-Net was compared at three learning rates and the Bernoulli-gamma DeepESD at five, from five seeds each, with patience 30 and with 5 and 15 read from the same runs.
- **The two U-Nets have the same settings.** The Bernoulli-gamma U-Net's comparison gave it a learning rate of 1e-3 and a patience of 15, the U-Net's own, and no run in that comparison failed (`docs/unet_bg_sweep.md`). So the two U-Nets differ in the output and the loss only.
- **The Bernoulli-gamma DeepESD's settings were chosen for caution, and they differ from DeepESD's.** In its comparison the lowest mean loss was at learning rate 3e-4 (1.2989), and runs gave the same output every day at 1e-3, 3e-3 and 1e-2. 1e-4 (1.3007) is within the spread between seeds of 3e-4 and further from those runs, so the rule took it. At 1e-4 a patience of 15 would have ended three runs in five before their lowest loss, so the patience is 30 (`docs/deepesd_bg_sweep.md`). So DeepESD's two versions differ in the loss, the learning rate and the patience, and the Bernoulli-gamma DeepESD is the one network here that does not stop with a patience of 15. What a patience of 15 would do to its scores was not tested.

### Cost

| | DeepESD | U-Net | Bernoulli-gamma U-Net | Bernoulli-gamma DeepESD |
|---|---|---|---|---|
| Weights | 4,228,989 | 565,505 | 565,539 | 12,650,365 |
| One epoch on the graphics card (s) | 0.45 | 2.23 | 2.37 | 0.79 |
| One epoch on the processor (s) | 2.39 | 62.40 | not measured | not measured |
| Epochs in a run | 176 to 275 | 38 to 60 | 32 to 39 | 203 to 254 |
| One run on the graphics card (s) | 72 to 120 | 83 to 132 | 75 to 93 | 162 to 206 |
| Peak card memory while training (GB) | 0.73 | 3.06 | 2.85 | 0.98 |
| Scoring one run on the 20 test years (s) | about 30 | about 30 | about 125 | about 125 |
| Peak card memory while scoring (GB) | 6.9 | 6.9 | 8.3 | 8.4 |

The first two networks' epoch times and peak memory are from `docs/timing.md` (batches of 32 days, on an RTX 5080), and the epochs and seconds of a run from the run records. A Bernoulli-gamma network's epoch time is its ten runs' seconds divided by their epochs, and its peak memory while training is from its comparison of settings. The U-Net has fewer weights than DeepESD but does more arithmetic for each day, so one of its epochs takes about five times as long on the card; it needs about a fifth as many epochs, so a run of any of the first three networks takes one to two minutes. At a learning rate of 1e-4 the Bernoulli-gamma DeepESD's runs need more than 200 epochs and take about three minutes. On the processor a U-Net run would take roughly 50 minutes and a DeepESD run roughly 9: these two figures are worked out from the epoch times and the mean number of epochs, and were not measured.

Scoring a Bernoulli-gamma run takes about two minutes, most of it the CRPS from 1,000 draws and the five sets of maps of draws. The bootstrap of all the scores (40 runs and climatology, and 105 sets of maps of draws) takes about 13 minutes.

### Reading the intervals with care

For the "mean absolute bias of mean rainfall" rows, the score tends to sit near the lower end of its interval. Resampling years adds noise to the bias at each cell, and an average of absolute values cannot cancel noise, so the resampled values tend to lie above the actual one. Those intervals are a rough guide only. The other rows of the main tables are not affected in this way. For maps of single draws the effect is stronger, and it reaches the absolute biases of SDII and Rx1day: there the score lies below its whole interval, which is why the table of draws has no intervals.

The intervals describe one source of uncertainty, the choice of test years, for one simulation. They say nothing about how the scores would change with a different climate model, a different region, or the future period, none of which has been scored here.

### Figures

![Maps over land of the bias of mean rainfall and of RMSE, 1981 to 2000, for climatology and one run of each of the three networks](figures/score_maps_1981_2000_rung3.png)

Bias of mean rainfall (top) and RMSE (bottom) at each land cell, for climatology, the DeepESD run from seed 0, the U-Net run from seed 0 and the mean of the Bernoulli-gamma U-Net run from seed 0. Each network's panel is one run of ten, drawn because it is the first and not because of its scores, and one run's pattern is not the network's. The U-Net run shown is the driest of its ten over high ground (finding 10).

![One day of the test period: the inputs, the rain that fell, and the four predictions](figures/example_day_1981_2000_1983-01-23_rung3.png)

23 January 1983, the wettest day over land in the test period, chosen by that rule and not by how well it was predicted. From left: humidity and wind at 850 hPa on the coarse grid, the rain that fell, climatology's mean map for January, the DeepESD run from seed 0, the U-Net run from seed 0 and the mean of the Bernoulli-gamma U-Net run from seed 0. On this day all three networks put the rain band in the right place. None has the fine streaks of the true field, and the two U-Nets' bands are smoother than DeepESD's.

![The same day as one Bernoulli-gamma run predicts it: the chance of a wet day, the rain that fell, the mean, the 95th percentile and one random draw per cell](figures/distribution_day_1981_2000_1983-01-23_rung3.png)

The same day, from the distributions predicted by the Bernoulli-gamma U-Net run from seed 0. From left: the predicted chance of more than 1 mm; the rain that fell; the mean of each cell's distribution; the 95th percentile of each cell's distribution; and one random draw from each cell's distribution. The 95th percentile is the amount each cell has a 5% chance of exceeding, taken cell by cell: its values at neighbouring cells would not occur together on one day. **The last panel is not a rain field.** Every cell is drawn independently of its neighbours, so the panel has the broad pattern of the day under cell-to-cell noise that the true field does not have.

![The same day with the fifth model added: the inputs, the rain that fell, and the five predictions](figures/example_day_1981_2000_1983-01-23_five.png)

The same day with the fifth model added at the right: the mean of the Bernoulli-gamma DeepESD run from seed 0. It puts the rain band in the right place, as the other networks do, and it is speckled from cell to cell where the two U-Nets are smooth (finding 20).

![The same day as one Bernoulli-gamma DeepESD run predicts it: the chance of a wet day, the rain that fell, the mean, the 95th percentile and one random draw per cell](figures/distribution_day_1981_2000_1983-01-23_five.png)

The same day, from the distributions predicted by the Bernoulli-gamma DeepESD run from seed 0, laid out as in the figure for the Bernoulli-gamma U-Net above. The draw is again made cell by cell and is not a rain field. The maps of bias and RMSE for the five models are in `figures/score_maps_1981_2000_five.png`.

### How to reproduce

These commands made the saved runs. The saved runs are kept: the training command refuses to train over a run that already has weights or scores. To make a run again, first remove its folder under `runs/` and its folder of saved predictions.

```bash
# The comparisons of settings (early-stopping years only).
uv run python scripts/lr_sweep.py
uv run python scripts/settings_sweep.py run --model unet \
    --lrs 3e-4 1e-3 3e-3 --patience 5 15 30 --seeds 0 1 2 3 4 --save runs/sweeps/unet.json
uv run python scripts/settings_sweep.py run --model deepesd \
    --lrs 3e-4 --patience 15 30 --seeds 0 1 2 3 4 5 6 7 8 9 --save runs/sweeps/deepesd.json
uv run python scripts/settings_sweep.py report \
    --results runs/sweeps/unet.json runs/sweeps/deepesd.json --final-runs runs/deepesd-mse-seed*
uv run python scripts/settings_sweep.py run --model unet --kind bg \
    --lrs 3e-4 1e-3 3e-3 --patience 30 --seeds 0 1 2 3 4 --save runs/sweeps/unet_bg.json
uv run python scripts/settings_sweep.py report \
    --results runs/sweeps/unet_bg.json --out docs/unet_bg_sweep.md
uv run python scripts/settings_sweep.py run --model deepesd --kind bg \
    --lrs 1e-4 3e-4 1e-3 3e-3 1e-2 --patience 30 --seeds 0 1 2 3 4 --save runs/sweeps/deepesd_bg.json
uv run python scripts/settings_sweep.py report \
    --results runs/sweeps/deepesd_bg.json --out docs/deepesd_bg_sweep.md

# Train the 10 runs of each network. A tag puts runs in folders of their own,
# beside the first runs of the same network.
for seed in 0 1 2 3 4 5 6 7 8 9; do
    uv run python -m nzrain.train --model deepesd --seed $seed --patience 15 --tag p15
    uv run python -m nzrain.train --model unet --seed $seed
    uv run python -m nzrain.train --model unet --kind bg --seed $seed
    uv run python -m nzrain.train --model deepesd --kind bg --seed $seed
done

# Score the runs on the early-stopping years (the default period), then check
# the chosen number of draws for the CRPS on those years (docs/crps_draws.md).
for seed in 0 1 2 3 4 5 6 7 8 9; do
    uv run python scripts/evaluate.py --run runs/deepesd-mse-p15-seed$seed
    uv run python scripts/evaluate.py --run runs/unet-mse-seed$seed
    uv run python scripts/evaluate.py --run runs/unet-bg-seed$seed
    uv run python scripts/evaluate.py --run runs/deepesd-bg-seed$seed
done
uv run python scripts/draws_study.py --runs runs/unet-bg-seed? \
    --compare runs/unet-mse-seed? --draws-all-runs 50 100 200 500 1000

# Score climatology and each run on the test years.
uv run python scripts/evaluate.py --climatology --period test_hist --final
for seed in 0 1 2 3 4 5 6 7 8 9; do
    uv run python scripts/evaluate.py --run runs/deepesd-mse-p15-seed$seed --period test_hist --final
    uv run python scripts/evaluate.py --run runs/unet-mse-seed$seed --period test_hist --final
    uv run python scripts/evaluate.py --run runs/unet-bg-seed$seed --period test_hist --final
    uv run python scripts/evaluate.py --run runs/deepesd-bg-seed$seed --period test_hist --final
done

# The tables, with the bootstrap by year. Writes runs/summary_test_hist.json.
# --draws adds the maps of single random draws as models of their own.
uv run python scripts/summarise.py --period test_hist --draws \
    --runs runs/deepesd-mse-p15-seed? runs/unet-mse-seed? runs/unet-bg-seed? \
    runs/deepesd-bg-seed?

# The two checks on the early-stopping years. The first DeepESD runs must
# first be scored on those years too: uv run python scripts/evaluate.py --run <run folder>
uv run python scripts/wet_bias_check.py \
    --runs runs/deepesd-mse-seed? runs/deepesd-mse-p15-seed? runs/unet-mse-seed? \
    runs/unet-bg-seed? runs/deepesd-bg-seed?
uv run python scripts/spectrum_check.py --draws \
    --runs runs/deepesd-mse-seed? runs/deepesd-mse-p15-seed? runs/unet-mse-seed? \
    runs/unet-bg-seed? runs/deepesd-bg-seed?

# What each network's runs share in their bias of mean rainfall. It reads the
# sums saved when the runs were scored, and scores nothing.
uv run python scripts/bias_map_check.py --period test_hist \
    --runs runs/deepesd-mse-p15-seed? runs/unet-mse-seed? runs/unet-bg-seed? \
    runs/deepesd-bg-seed?

# The figures.
uv run python scripts/figures.py --period test_hist --suffix rung3 \
    --runs runs/deepesd-mse-p15-seed0 runs/unet-mse-seed0 runs/unet-bg-seed0 \
    --distribution-run runs/unet-bg-seed0
uv run python scripts/figures.py --period test_hist --suffix five \
    --runs runs/deepesd-mse-p15-seed0 runs/unet-mse-seed0 runs/unet-bg-seed0 \
    runs/deepesd-bg-seed0 --distribution-run runs/deepesd-bg-seed0
uv run python scripts/task_figure.py --run runs/unet-bg-seed0 --period test_hist
uv run python scripts/readme_figures.py --run runs/unet-bg-seed0

# The short table and the loss study's table as charts, the diagrams of the
# two architectures, and the charts of the training curves, the timing, the
# number of draws and the comparisons of settings.
uv run python scripts/scores_figure.py
uv run python scripts/architecture_figure.py
uv run python scripts/study_figures.py
```

Training on the graphics card is not exactly repeatable, so a new set of runs will give slightly different numbers. Each run's settings, training curve and scores are in `runs/<name>/`, and `runs/summary_test_hist.json` holds every number in the tables together with each run's own score.

Each set of scores records the Git commit of the code that made it.

## The first DeepESD runs, with patience 5

### What happened, in order

1. DeepESD was trained 10 times with a patience of 5 (`runs/deepesd-mse-seed0` to `9`). These were its final runs at the time, and they were scored on the test years.
2. The settings of the U-Net were then compared on the early-stopping years, and DeepESD was included with a longer patience. That showed that a patience of 5 had stopped DeepESD's runs early: their lowest loss on those years averages 29.12 mm², against 27.46 in new runs with a patience of 15 (`docs/unet_sweep.md`). In the first runs, the four that stopped earliest are the four with the highest loss.
3. A patience of 15, the U-Net's, was chosen for DeepESD from the early-stopping years alone. No test-year score entered the decision.
4. DeepESD was trained 10 more times with a patience of 15 (`runs/deepesd-mse-p15-seed0` to `9`), and those runs were scored on the test years once. They are the DeepESD of the tables above.

The first runs, their records and their scores are unchanged in the repository. Their results follow as they were first reported.

The training record of `deepesd-mse-seed2` carries a `-dirty` mark, and which tracked file differed when the run began is not recorded: trained again from the committed code on 5 December 2026, the same settings and seed matched the saved run to six figures in the first epoch and then diverged (113 epochs and a lowest loss of 28.48, against 62 and 30.52), as repeats of a seed on the graphics card do (`docs/lr_sweep.md`), so the repeat cannot show whether the code differed.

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

As in "How to reproduce" above, the training command is refused while the saved runs are in place.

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
