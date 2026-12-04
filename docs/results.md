# Results

Each section reports one stage of the project. Every number comes from the files under `runs/`; the commands that produced them are at the end.

## Rung 1: climatology and DeepESD on 1981 to 2000

### What was compared

- **Climatology**, the baseline. Its single-value prediction for a day is the mean rainfall map of that calendar month in the fitting years, 1961 to 1978. For CRPS it is scored as a distribution: all the fitting years' days of that calendar month, used as an ensemble.
- **DeepESD**, a small convolutional network trained on squared error. Its layers are those of the training example in the benchmark's code repository. It is not one of the benchmark paper's models: the paper's two DeepESD entries are trained with other losses (`docs/design.md`, "Models"). It predicts one rainfall map from the day's 15 coarse input fields. It was trained 10 times, from seeds 0 to 9, at learning rate 3e-4 with early stopping on 1979 to 1980. The learning rate was chosen on those two years (`docs/lr_sweep.md`).

Both were scored on the 7,300 days of 1981 to 2000. Those years were scored once, after DeepESD's settings were fixed, and no setting was changed afterwards. All of the data are simulated: the "true" rainfall is a regional climate model's, and the inputs are that model's own fields, coarsened.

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

The loss is the mean squared error on 1979 to 1980, in mm². No run came near the limit of 300 epochs: early stopping ended them after 62 to 127 epochs. The lowest loss ranges from 28.11 to 30.52, and the four runs that stopped earliest (seeds 2, 8, 5 and 7) are the four with the highest loss. A seed here labels a run and does not fix it: on the graphics card the same seed does not give exactly the same run twice (`docs/lr_sweep.md`).

### Scores

How to read the tables:

- Lower is better for every score except the CRPS skill, where higher is better. A bias is the prediction minus the truth, so a negative bias means too little rain.
- The DeepESD column is the mean of its 10 runs. "SD over runs" is the standard deviation of the 10 runs' scores: how much the score changes when the same network is trained again.
- Square brackets hold a 95% interval from a bootstrap that resamples the 20 test years with replacement (10,000 times). It says how much the score would change with a different 20 years of weather. For DeepESD the interval is for the mean of the 10 runs.
- The last column is DeepESD minus climatology, with an interval computed on the same resampled years for both. An interval that does not contain zero means the sign of the difference does not depend on which years were in the test period.
- The Wasserstein distance and RALSD have no interval, because recomputing them needs every day's whole map for each resampled period.
- For climatology, MAE and RMSE score its mean map, and CRPS scores its ensemble.
- Two squared errors appear in this project, and they differ a little. The loss in a run's training record (`history.csv`, and the "Training runs" table above) is computed on the network's raw outputs, which can be negative. Every score in the "Scores" tables is computed after negative outputs have been set to 0, because rain cannot be negative.
- RALSD is computed by the benchmark's function, copied unchanged, and it has properties worth knowing. Each map's power spectrum is averaged over rings of equal distance from the centre of the spectrum, 90 rings on this grid. The score is the mean over the rings of the squared difference, in decibels, between the two averaged spectra; no square root is taken, hence dB². Every ring counts equally, including rings 64 to 89, which exist only along the grid's diagonals and hold the finest scales (down to about 1.4 cells). The rings are centred half a cell away from the zero-frequency point, the maps are not tapered at their edges before the transform, and missing values would be set to 0 (there are none here). A map with too little fine detail and a map with cell-to-cell noise both raise the score.

**Whole domain** (128 × 128 cells, of which 83% are sea)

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

**Land only** (2,804 cells, 17% of the domain)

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

### How these scores relate to the benchmark paper's

The benchmark is described in Rampal et al. (2026, arXiv 2606.29172). Where the benchmark's code repository has a function for a score, that function is used here. The scores differ from the paper's definitions in these ways.

- **RMSE.** Here it is the root-mean-square error over the days at each cell, then the mean over the cells. That is what the repository's code does, and what the opening of the paper's sect. 2.4 describes (metrics "computed at the grid-point level and spatially averaged"). The paper's Eq. 3, as printed, takes one square root over all days and cells together, which gives a number that is never smaller.
- **RALSD.** Here it is the repository's function, copied unchanged: each data set's power spectra are averaged over the days first, and the score is the mean over wavenumbers of the squared difference in decibels, with no square root (dB²). The paper's Eq. 5 takes the square root of the mean squared difference of the log spectra, and its text says the score is computed for each day and then averaged over the days.
- **Mean rainfall, SDII and Rx1day.** Here each is reported as a bias: at each cell, the prediction's value over the period minus the truth's, then the mean over cells of that difference and of its absolute value. The paper scores each as the root-mean-square difference between the predicted and the true map (Table 3; sect. 2.4).
- **Wet days.** The SDII function copied from the repository counts a day as wet at 1 mm or more, as the paper's Eq. 4 does. The Bernoulli-gamma loss in this project counts a day as wet above 1 mm.
- **Scores the paper's table does not have.** MAE, CRPS and the Wasserstein distance are not among the paper's core metrics (Table 3). For the distribution of daily rainfall the paper uses a logarithmic histogram distance (Eq. 7), which is not computed here. The Wasserstein distance here is the quantity computed by a function in the repository.
- **Period.** The scores here are for 1981 to 2000, the period the files hold and the one in the caption of the paper's Table 3. Other parts of the paper give 1981 to 2010 (`docs/data_notes.md`).

For these reasons, and because the training choices differ, the numbers here are not comparable with those in the paper's tables, and no comparison is made.

### Findings

**1. On individual days DeepESD is much closer to the truth than climatology.** Its MAE is 2.43 mm/day against 4.26 over the whole domain, and 3.35 against 6.44 over land. Its RMSE is 5.40 against 7.92, and 6.80 against 10.89 over land. The intervals for the differences are far from zero, and the differences are 40 to 65 times the standard deviation over the 10 runs.

**2. Against climatology's ensemble the gain is smaller, and small over the sea.** Climatology's ensemble is a harder baseline than its mean map: its CRPS is 2.60 mm/day over the domain, where its mean map has an MAE of 4.26. DeepESD predicts a single value, so its CRPS is its MAE. Its CRPS skill is 0.066 over the domain (interval 0.056 to 0.075) and 0.161 over land (0.154 to 0.168), and all 10 runs have a positive skill in both areas (0.049 to 0.086 over the domain). Worked out from the two tables, the skill over the sea cells alone is about 0.03: there, one value from the network scores little better than a set of past days of the same month.

**3. For mean rainfall, climatology does as well as the network or better.** DeepESD is too wet on average, by 0.22 mm/day over the domain (interval 0.19 to 0.24), while climatology's bias is 0.07 with an interval that contains zero. Averaged over cells without sign, DeepESD's bias is 0.26 mm/day against climatology's 0.12 over the domain; the interval for that difference does not contain zero (but see the note on these intervals below). Over land the two are 0.30 and 0.24, and the interval for the difference does contain zero. The spread over runs is large for this score: the 10 runs' biases over the domain range from 0.13 to 0.29.

A separate check on the early-stopping years, 1979 to 1980, points to where the wet bias comes from (`scripts/wet_bias_check.py`; its table is in `docs/wet_bias_check.md`). Before negative outputs are set to zero, the networks' mean output is within 0.01 mm/day of the true mean, averaged over the 10 runs; single runs range from 0.09 below it to 0.07 above. About 21% of the outputs are negative, and setting them to zero raises the mean by 0.17 to 0.18 mm/day in every run.

**4. Both underestimate heavy rain; DeepESD by less than half as much.** The wet-day intensity (SDII) is too low by 2.43 mm/day for DeepESD and by 5.27 for climatology over the domain. The yearly maximum (Rx1day) is too low by 30 mm for DeepESD and by 67 mm for climatology over the domain, and by 32 mm and 83 mm over land. Both biases are negative at every cell of the domain, for climatology and for every run (the one exception is a single cell in one run), which is why each signed row and its absolute row hold the same number. A network trained on squared error is pushed towards the average of the rain amounts that can go with a given set of inputs, and an average is lower than the heaviest of them, so a shortfall of this kind is expected.

**5. DeepESD's rainfall amounts and spatial detail are closer to the truth's.** The Wasserstein distance, which compares how often each amount occurs, is 1.02 mm/day against 3.39 over the domain. RALSD, which compares the spatial detail of the maps, is 31 dB² against 189. Neither has an interval; their standard deviations over the 10 runs are 0.05 mm/day and 3.9 dB².

**6. Training the same network again changes the scores by a few percent.** MAE over land ranges from 3.28 to 3.43 mm/day across the 10 runs, and the CRPS skill over land from 0.142 to 0.180. That spread is the yardstick for later comparisons: a second network is only said to do better than DeepESD if the gap is larger than this.

### Reading the intervals with care

For the "mean absolute bias of mean rainfall" rows, the score tends to sit near the lower end of its interval. Resampling years adds noise to the bias at each cell, and an average of absolute values cannot cancel noise, so the resampled values tend to lie above the actual one. Those intervals are a rough guide only. The other rows are not affected in this way.

The intervals describe one source of uncertainty, the choice of test years, for one simulation. They say nothing about how the scores would change with a different climate model, a different region, or the future period, none of which has been scored here.

### Figures

![Maps over land of the bias of mean rainfall and of RMSE, 1981 to 2000, for climatology and one DeepESD run](figures/score_maps_1981_2000.png)

Bias of mean rainfall (top) and RMSE (bottom) at each land cell, for climatology and for the DeepESD run from seed 0. Seed 0 is drawn because it is the first run, not because of its scores.

![One day of the test period: the inputs, the rain that fell, and the two predictions](figures/example_day_1981_2000_1983-01-23.png)

23 January 1983, the wettest day over land in the test period, chosen by that rule and not by how well it was predicted. From left: humidity and wind at 850 hPa on the coarse grid, the rain that fell, climatology's mean map for January, and the DeepESD run from seed 0. On this day the network puts the rain band in the right place, but as a smooth band without the fine streaks of the true field.

### How to reproduce

```bash
# The comparison of learning rates (early-stopping years only).
uv run python scripts/lr_sweep.py

# Train the 10 runs.
for seed in 0 1 2 3 4 5 6 7 8 9; do
    uv run python -m nzrain.train --model deepesd --seed $seed
done

# Score climatology and each run on the test years. This is done once per final model.
uv run python scripts/evaluate.py --climatology --period test_hist --final
for seed in 0 1 2 3 4 5 6 7 8 9; do
    uv run python scripts/evaluate.py --run runs/deepesd-mse-seed$seed --period test_hist --final
done

# The tables, with the bootstrap by year. Writes runs/summary_test_hist.json.
uv run python scripts/summarise.py --period test_hist --runs runs/deepesd-mse-seed*

# The figures.
uv run python scripts/figures.py --period test_hist --runs runs/deepesd-mse-seed0
```

Training on the graphics card is not exactly repeatable, so a new set of runs will give slightly different numbers. Each run's settings, training curve and scores are in `runs/<name>/`, and `runs/summary_test_hist.json` holds every number in the tables together with each run's own score.

Times on the machine used (RTX 5080): 26 to 55 seconds to train one run; about 30 seconds to score one run on the 20 test years, with a peak of 6.9 GB of card memory; about a minute for the bootstrap of all 11 sets of scores.
