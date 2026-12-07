# Design: downscaling daily rainfall over New Zealand

Status: agreed 4 December 2026. Changes to this design are recorded here, with the reason.

- 4 December 2026, after the first look at the data: the U-Net's first decoder step resamples onto the target area, because the input grid covers a larger area than the target; data facts settled (units, calendar, no missing values).
- 5 December 2026: DeepESD's patience raised from 5 to 15 and the network trained again (Training); a fifth model, DeepESD with the Bernoulli-gamma output (Models); extra scores in the form of the benchmark paper's and a rerun of scorings to check that they are reproduced (Evaluation); a side study of two more losses (Losses).

## Question and purpose

Can a small convolutional network, given coarse climate-model fields over New Zealand, predict daily rainfall on a grid of about 10 km? Can it give a useful probability distribution for that rainfall, not just a single value? How much faster is training on a graphics card than on a processor?

This is a learning project, built to get hands-on experience with deep learning on real data. Every part should be small enough to read in full and explain.

**Goals, in order** (each one is a complete state that can be written up):

1. A tested data pipeline; a climatology baseline; DeepESD, the network of the training example in the benchmark's code repository, trained on the graphics card and scored on 1981 to 2000; a processor-versus-card timing comparison.
2. A small U-Net trained with mean squared error and scored the same way.
3. The same U-Net predicting a Bernoulli-gamma distribution per grid cell, scored with CRPS against climatology.

**Non-goals for now:** calibration checks, the 2080 to 2099 period, ensembles and generative models (later goals); temperature; the benchmark's "imperfect" evaluation setting, in which a trained model is given the global climate model's own fields as inputs (Rampal et al., Fig. 2: "imperfect" there refers to evaluation only); submitting results to the benchmark.

**Anti-goals:** claiming more than the runs show; hiding where a baseline does as well as a model; code that cannot be read in full; leakage of test years into training.

## Data

- CORDEX-ML-Bench, New Zealand domain, Zenodo record 20985924 (28 June 2026), `NZ_domain.zip`, MD5 `3fc16151630eb40a17e10cd34790130a`. Licence CC BY 4.0. The data is not stored in the repository; `scripts/download_data.sh` fetches it and checks the checksum.
- Experiment `ESD_pseudo_reality` (the "perfect" framework: the regional model's own fields, coarsened), driven by ACCESS-CM2.
- **Inputs:** 15 fields on a 16 × 16 grid at 2°: u, v, temperature, specific humidity and geopotential height at 850, 700 and 500 hPa.
- **Target:** daily rainfall `pr` on a 128 × 128 grid at 0.11°. Stored as 32-bit floats in memory.
- **Static field:** terrain height (`orog`) from `Static_fields.nc`, 128 × 128, on the same grid as the target. 17% of cells are land.
- **Settled in the first look** (details in `docs/data_notes.md`): `pr` has no `units` attribute and is treated as mm/day (its values only make sense that way); the calendar has no 29 February, so every year has 365 days; input and target times match day for day; no input values are missing in any period. Missing values are still set to 0 after scaling, as a safeguard with a test. The target has no gaps, so no mask is needed in the loss.

## Splits

| Period | Use |
|---|---|
| 1961 to 1978 | Fitting |
| 1979 to 1980 | Early stopping and any choice of settings |
| 1981 to 2000 | Test: used for scoring only |
| 2080 to 2099 | Unseen warmer climate (later goal) |

The split is by whole years, not random days, because neighbouring days are correlated and a random split would make scores look better than they are.

## Preprocessing

- **Inputs:** each of the 15 variables is standardised separately at each of the 16 × 16 grid points, using its mean and standard deviation over 1961 to 1978 only. This matches the DeepESD script in the benchmark's code repository and Baño-Medina et al. (2020).
- **Terrain:** standardised with its own mean and standard deviation over the 128 × 128 grid. A copy averaged to 64 × 64 is also kept.
- **Rainfall:** unchanged (raw values) for the mean-squared-error models, as in the DeepESD script in the benchmark's code repository. For the distribution models, see their loss below.
- All of a period's tensors are loaded onto the graphics card once. Batches are drawn by indexing on the card, so no disk or host-to-card transfer happens inside the training loop.

## Models

1. **Climatology.** For each grid cell and calendar month, the 1961 to 1978 rainfall values. Its mean is the single-value forecast; the values themselves are an ensemble for CRPS.
2. **DeepESD.** The network of the training example in the benchmark's code repository (MIT licence, `WCRP-CORDEX/ml-benchmark` commit `950e749`, `training/training.py`): three 3 × 3 convolutions with 50, 25 and 1 filters and ReLU, then one dense layer to 128 × 128 outputs, about 4.2 million parameters. Rewritten in this repository with the licence notice kept. Trained with mean squared error and early stopping (below), instead of the script's fixed 10 passes. The benchmark paper names no reference network. Its sect. 2.3.1 describes two contributed models with this layout of three convolutions and a dense layer, and the DeepESD here is neither of them. DeepESD-IFCAv1 is trained with an asymmetric loss on rainfall standardised at each grid point, and DeepESD-IDL with a Bernoulli-gamma loss on unscaled rainfall (sect. 2.3.1; supplement, Tables S1 and S2). The DeepESD here is trained with squared error on unscaled rainfall, so it differs from both in its loss, and from DeepESD-IFCAv1 in the scaling of rainfall as well. All three standardise the inputs at each grid point. (The paper's figures also list an entry named DeepESDcrps_IFCAv2, which its text does not describe.)
3. **U-Net, mean squared error.** Encoder on the 16 × 16 inputs: two convolution blocks per level, 16 → 8 → 4 by 2 × 2 max pooling, with skip connections back up to 16 × 16. Decoder: the 16 × 16 features cover a larger area than the target (see Grid alignment), so the first decoder step resamples them bilinearly onto a 32 × 32 grid covering exactly the target area, whose cell centres are the centres of the target's 4 × 4 blocks. Then 32 → 64 → 128, each × 2 step being bilinear interpolation followed by a 3 × 3 convolution block. Terrain joins as an extra channel at 64 × 64 (averaged copy) and 128 × 128. Channel widths are chosen to give about 0.2 to 0.6 million parameters. One output channel. As built: 32, 64 and 128 feature maps in the encoder (at 16, 8 and 4 cells across) and 64, 32 and 16 in the decoder (at 32, 64 and 128 cells across), which makes 565,505 weights. Every block is two 3 × 3 convolutions, each followed by ReLU, with no normalisation layers.
4. **U-Net, Bernoulli-gamma.** The same network with three output channels per cell:
   - p, the probability of a wet day (more than 1 mm), through a sigmoid;
   - α (shape) and β (scale) of a gamma distribution for the amount above 1 mm, each through a softplus plus a small floor so they stay positive.
5. **DeepESD, Bernoulli-gamma.** DeepESD with a dense layer that gives three values per cell in place of one, turned into p, α and β by the same step as in the U-Net: 12,650,365 parameters, of which 12,632,064 are in the dense layer. The design is not new: the benchmark paper's DeepESD-IDL entry is DeepESD trained with a Bernoulli-gamma loss (its sect. 2.3.1). It was added on 5 December 2026, after the other models had been scored, so that the two networks can each be seen with the two kinds of output.

![DeepESD: the 15 input maps, three convolutions on the coarse grid, and a dense layer to the fine grid](figures/deepesd.png)

DeepESD. Each box is a set of maps: how many there are, and the rows and columns of each. Three convolutions work on the coarse grid, and one dense layer gives every cell of the fine grid its own weighted sum of the last coarse map.

![The U-Net: the grid halved twice and doubled twice with skip connections, read off over the area of the rainfall, and doubled twice more with the terrain joined on](figures/unet.png)

The U-Net. The grid is halved twice and doubled twice, and the maps of the way down are joined on again on the way up. The maps are then read off over the area of the rainfall and doubled twice more, with the terrain joined on at the two finest grids. The drawing at the top left shows the grid of the inputs and the area of the rainfall to scale.

`scripts/architecture_figure.py` draws both diagrams. The numbers in them are read from the networks as the package builds them.

## Losses

- **Mean squared error** for DeepESD and the first U-Net.
- **Bernoulli-gamma negative log-likelihood** (following Baño-Medina et al., 2020, after Cannon, 2008). With rain r, set y = max(r − 1 mm, 0) and wet = (y > 0). Per cell and day:
  - dry: −log(1 − p)
  - wet: −[log p + (α − 1) log y − α log β − log Γ(α) − y / β]

  Averaged over cells and days, and always computed in 32-bit. In training, log p and log(1 − p) are computed from the network's raw output (`logsigmoid`), which keeps their slope when p is very close to 0 or 1. A small epsilon is added inside log y.
- **Single-value prediction** from the distribution: its mean, p × (1 mm + αβ). Random draws: wet with probability p, then 1 mm plus a gamma draw.
- Predictions of rainfall are never negative. The mean-squared-error models are clipped at 0 when predicting, not when training.
- **Two more losses, for a side study** (`docs/loss_study.md`): absolute error, and squared error on log(1 + rain) with the output turned back by exp(x) − 1, a negative result set to 0, before any score. They are used with the U-Net only, their runs are scored on the early-stopping years only, and they are not among the models of the main tables. The study was added on 5 December 2026.

## Training

- Adam; batches of 32 days; up to 300 passes; the model kept from the pass with the lowest 1979 to 1980 loss, stopping after a set number of passes without improvement (the patience: 15 for three of the four networks and 30 for DeepESD with the Bernoulli-gamma output, see below); gradient clipping. The limit of 300 is set high enough that early stopping, not the limit, ends a run.
- **Learning rate:** 3e-4 for DeepESD, chosen on the early-stopping years (1979 to 1980) by comparing 1e-4, 3e-4, 1e-3, 3e-3 and 1e-2 from three seeds each; the tables are in `docs/lr_sweep.md` and `scripts/lr_sweep.py` reproduces them. The benchmark's value, 1e-4, was still improving when the first run reached its limit of 50 passes, and stops at a higher loss than 3e-4 when given the time. 1e-3 reaches about the same loss as 3e-4 in fewer passes: the two differ by less than three runs of one setting from one seed do (27.6 to 28.9 mm²). 3e-4 was preferred because 1e-3 is next to 3e-3, at which one run in three failed outright (the network stopped responding to its inputs and predicted one fixed map). The test years played no part in the choice.
- **U-Net settings:** learning rate 1e-3 and patience 15 for the U-Net trained with squared error, chosen on the early-stopping years by comparing learning rates 3e-4, 1e-3 and 3e-3 with patience 5, 15 and 30, from five seeds each; the tables are in `docs/unet_sweep.md` and `scripts/settings_sweep.py` reproduces them. The rule was set before the comparison was run: take the setting with the lowest mean loss over the seeds; if two settings are within the spread between seeds, take the one further from any setting at which runs failed. The lowest mean is at 1e-3, where patience 30 and patience 15 are tied (25.052 and 25.053 mm², a difference of about a hundredth of the spread between seeds); the shorter was taken, a tie-break added when the comparison was read and not part of the rule as set beforehand. No run failed at any setting, so the second part of the rule did not apply. 3e-4 with patience 15 is within the spread between seeds of the setting chosen (25.17 against 25.05, with a standard deviation of 0.14). The test years played no part in the choice.
- **Settings of the U-Net with the Bernoulli-gamma output:** learning rate 1e-3 and patience 15, chosen on the early-stopping years by the same rule, with the tie-break written in (among patience values that tie, the shortest). Learning rates 3e-4, 1e-3 and 3e-3 were compared from five seeds each; every run was trained with patience 30, and patience 5 and 15 were read from the same runs' records by cutting each list of losses off where the shorter patience would have stopped it. The loss is the negative log-likelihood. No run failed at any setting, and the lowest mean is at 1e-3 (1.2438, against 1.2451 at 3e-3 and 1.2481 at 3e-4). At 1e-3, patience 15 and 30 give the same runs, and the shorter was taken. The tables are in `docs/unet_bg_sweep.md`. These are also the settings of the U-Net trained with squared error. The network was then trained 10 times (`runs/unet-bg-seed0` to `9`); none of those runs failed. The test years played no part in the choice.
- **Settings of DeepESD with the Bernoulli-gamma output:** learning rate 1e-4 and patience 30, chosen on the early-stopping years by the same rule, with its three parts applied in one reading. Learning rates 1e-4, 3e-4, 1e-3, 3e-3 and 1e-2 were compared from five seeds each, with patience 30, and patience 5 and 15 were read from the same runs' records. Runs gave the same output every day at 1e-3 (1 of 5), 3e-3 (4 of 5) and 1e-2 (all 5). The lowest mean was at 3e-4 (1.2989); 1e-4 (1.3007) is within the spread between seeds (0.0021 at both) and further from the failed runs, so the rule took it. At 1e-4 a patience of 15 would have ended three runs in five before their lowest loss (1.3021 against 1.3007 in the mean, two thirds of the spread between seeds), so the two patience values do not tie and the patience is 30. The tables are in `docs/deepesd_bg_sweep.md`. The network was then trained 10 times (`runs/deepesd-bg-seed0` to `9`); none of those runs failed. This network's patience differs from the other three's, and its learning rate from squared-error DeepESD's.
- **DeepESD's patience, and its first runs.** DeepESD was first trained 10 times with patience 5, and those runs were scored on the test years. The comparison of settings made afterwards for the U-Net, on the early-stopping years, showed that patience 5 ends DeepESD's runs too soon: its lowest loss on those years averages 29.12 mm² in the first runs and 27.46 in new runs with patience 15 (`docs/unet_sweep.md`). DeepESD's patience was therefore set to 15, the same as the U-Net's, so that the two networks are compared under one stopping rule; it was then trained 10 more times (`runs/deepesd-mse-p15-seed0` to `9`) and those runs were scored on the test years once. The decision used the early-stopping years only: no test-year score of either network entered it. The same comparison shows DeepESD still gaining a little at patience 30 (27.17); 15 was kept so that both networks stop by the same rule. The first runs (`runs/deepesd-mse-seed0` to `9`, patience 5) and their scores are kept unchanged, and `docs/results.md` reports both sets and the difference between them.
- Training loop written by hand in plain PyTorch.
- **Repeat runs:** each network is trained at least 3 times from different random seeds, and more if feasible: about 10 if a run takes under about 5 minutes. DeepESD is trained 10 times (seeds 0 to 9): a run took under a minute with patience 5, and one to two minutes with patience 15. The U-Net with squared error is also trained 10 times: at its chosen settings a run in the comparison took 36 to 53 passes of about 2.2 seconds each (`docs/timing.md`), about two minutes. The U-Net with the Bernoulli-gamma output is trained 10 times as well: at its chosen settings a run in the comparison took about two minutes. So is DeepESD with the Bernoulli-gamma output, whose runs in its comparison took about three minutes. Scores are reported as the mean and range (or standard deviation, with 5 or more runs). One model is said to do better than another only when the gap is larger than this spread.
- Each run saves, under `runs/<name>/`: its settings, random seed, Git commit, training curve and scores. Model weights are kept locally and not committed. A set of runs can carry a tag in its name (`--tag p15` gives `runs/deepesd-mse-p15-seed0`), so that two sets of runs of one network sit side by side, and the training command refuses to write a run into a folder that already holds a run with different settings, or a run that already has weights or scores: training on the card does not give the same weights twice, so a repeat would leave the old scores beside new weights.

![Four panels, one for each network: the early-stopping loss of its 10 runs against the epoch, with a dot at each run's lowest loss](figures/training_curves.png)

The early-stopping loss of the 40 final runs after each epoch. Each line is one run, and the dot is its lowest loss, whose weights are kept. A run ends when its loss has not fallen for as many epochs as its patience. The two panels of a row are trained with the same loss and share its scale. `scripts/study_figures.py` draws the chart from the runs' training records.

## Evaluation on 1981 to 2000

- **Benchmark diagnostics** (MIT, `evaluation/diagnostics.py` at commit `950e749`) on each model's single-value prediction: daily RMSE, bias of mean rainfall, SDII, Rx1day, RALSD, and Wasserstein distance.
  - `evaluation/indices.py` is copied as well, because SDII and Rx1day are defined there. Both files are kept unchanged below an added notice.
  - RMSE is computed over the days at each cell and then averaged over the cells, as in the benchmark repository's code. Each bias is reported with its sign and as the mean of its absolute values (the summary the repository's code gives). How these scores differ from the definitions in the benchmark paper is set out in `docs/results.md` ("How these scores relate to the benchmark paper's").
  - The Wasserstein distance is computed by sorting, which gives the same number as the benchmark's function (a test checks this) with much less memory: the benchmark's function needed 22 GB for a period of 20 years.
  - RALSD is reported for the whole domain only, because a power spectrum needs a full rectangle of cells.
- **The test years are for scoring only:** `scripts/evaluate.py` scores the early-stopping years by default and refuses a test period unless `--final` is given. A model's settings are fixed using the fitting and early-stopping years only.
- **Extra scores from saved predictions (Andrew's decision of 5 December 2026).** Scores in another form may be computed from the test-year predictions that were saved when a final model was scored. No network is run again, and no setting depends on the result. `scripts/paper_form.py` does this to put five scores in the form of the benchmark paper's scorecards, so that they can be set beside the paper's New Zealand values (`docs/results.md`, "Beside the paper's New Zealand scores"). That section is the one place where numbers of the paper's models appear. It ranks nothing and claims nothing about which model is better.
- **Rerunning a scoring to check that it is reproduced (Andrew's decision of 5 December 2026).** The scoring of a final model may be run again, with its settings and its saved network unchanged, to check that the saved numbers are reproduced. It changes no setting and chooses nothing. Any difference from the saved numbers is reported.
- **CRPS** for climatology and the two distribution models, and the CRPS skill score of each model against climatology. CRPS of single-value predictions equals their mean absolute error, so all models share one scale. For a distribution model, CRPS is estimated from 1,000 random draws at every cell and day (seed 0), in chunks on the card. That this number is enough is shown on the early-stopping years (`docs/crps_draws.md`). The estimator is the one used for climatology's ensemble, which scores a finite set of draws slightly too high: by about 0.001 mm/day with 1,000 draws, measured for each run and saved with its scores.
- **Checks of the distribution** for each distribution model, each saved with its scores: the mean predicted chance of a wet day against the share of days with more than 1 mm (one average, not a study of calibration, which is not a goal); the mean absolute error of the distribution's median; and how much lower the CRPS would be if every amount of 1 mm or less that fell were counted as none.
- **Single random draws.** For climatology and the two distribution models, the benchmark diagnostics are also computed on maps made of one random draw per cell and day (five sets of maps per run). Cells are drawn independently, so these maps have the right amounts at each cell and cell-to-cell noise that real rain does not have. The broad pattern of the day can still be seen in them. They are used for the heavy-rain scores only and are never shown as rain fields.
- Scores are computed against the true rainfall, including days under 1 mm.
- All cells are used in training. Every headline score is reported twice: over the whole 128 × 128 domain (comparable with the benchmark, whose scores include the sea) and over land only (terrain above 0).
- **Uncertainty from the test period:** a block bootstrap by year. The 20 test years are resampled with replacement (whole years, to keep the correlation between neighbouring days), and each score is recomputed for the resampled period, giving a confidence interval. Model comparisons are also bootstrapped as paired differences on the same resampled years. This is separate from, and reported alongside, the spread across repeat runs.
  - Scores that are a mean over days and cells (MAE, CRPS) are recomputed from one saved value per day. Scores that are computed at each cell and then averaged over the cells (RMSE and the biases of the mean, SDII and Rx1day) are recomputed from sums saved for each year and cell. The Wasserstein distance and RALSD are reported without an interval, because recomputing them needs every day's whole map for each resampled period.
  - With several runs of one network, the interval is for the mean over its runs: on each resampled period every run's score is recomputed, and the runs are averaged. The spread across the runs is given next to it.
- **Figures:** maps over land (terrain above 0) of one or two scores; one example day showing the inputs, the truth and each model's prediction; and the same day from one distribution run, showing the predicted chance of a wet day, the mean, the 95th percentile of each cell and one draw per cell, the last labelled as independent draws.
- **A check of the bias maps**, from the sums saved when the runs were scored: `scripts/bias_map_check.py` sets the mean of each run's own cell-by-cell bias of mean rainfall beside the bias of the map averaged over a network's runs, to separate the bias that the runs share from what differs between them (`docs/bias_map_check.md`). It scores nothing.
- **Two checks on the early-stopping years**, each made to explain a score and each from saved predictions, so that the test years are not read again:
  - `scripts/wet_bias_check.py` compares each run's mean output before and after negative outputs are set to 0, to show how much of a wet bias that step adds (`docs/wet_bias_check.md`).
  - `scripts/spectrum_check.py` splits each run's RALSD into five bands of spatial scale and gives the sign of the difference in each, because RALSD alone does not say whether a map has too much fine detail or too little (`docs/spectrum_check.md`). It checks that the bands add up to the RALSD saved in the run's scores.

## Timing comparison

The same model, data, batch size, settings and seed, trained once on the processor and once on the card. Data is preloaded in memory; whole passes are timed after one warm-up pass, with `torch.cuda.synchronize()` before each clock read on the card. Recorded: processor and card models, processor threads, PyTorch version, batch size, time per pass and per run, and peak card memory. Reported as one rounded speed-up with the table behind it. A larger batch size is a fair second row. Mixed precision is optional and never used for the gamma loss.

## Tests

Scaling statistics come only from 1961 to 1978; input and target dates match; no missing values reach a model; the Bernoulli-gamma loss matches `scipy.stats` for known parameters; predicted rainfall is never negative; each model can memorise 8 days; a perfect forecast scores zero error; the CRPS of a single-value forecast equals its mean absolute error; the processor and the card give the same loss on a fixed batch to within rounding. GitHub Actions runs the tests on a tiny made-up dataset with PyTorch's processor-only build; the card test is skipped there.

## Tools

Python with uv and a lock file; PyTorch, xarray, netCDF4, cftime, NumPy, SciPy, matplotlib, scoringrules; pytest, Ruff and ty. MIT licence for this repository's code.

## Approaches considered

- **Days under 1 mm.** Chosen: wet means more than 1 mm, and the gamma models the amount above 1 mm (as Baño-Medina et al. do in their published code). Rejected: a gamma on the full amount of days over 1 mm (wastes probability below 1 mm); wet meaning any rain (the gamma must fit near-zero drizzle, where log y blows up). Cost of the choice: the distribution holds no amount between 0 and 1 mm, so it cannot describe drizzle.
- **Input scaling.** Chosen: per variable and per grid point. Rejected for now: one mean and standard deviation per variable, which keeps the fixed spatial pattern (and with it a hint of location for the convolutions). Planned as a later experiment.
- **Upsampling.** Chosen: bilinear interpolation, then a convolution, at each × 2 decoder step. Rejected: transposed convolution and pixel shuffle (prone to checkerboard artefacts on exactly the fine detail being scored); interpolating the inputs to 128 × 128 first (every layer at full resolution, and interpolation invents detail that isn't there).

## Grid alignment

The 16 × 16 input grid spans 30° (−55.5 to −25.5 latitude, 157.5 to 187.5 longitude); the target spans 13.6° (−47.6 to −33.9, 166.0 to 179.7), about seven input cells each way. A plain 16 → 128 enlargement would put input features from the wrong place under each target cell. So the U-Net's encoder sees the whole input grid, for context about approaching weather, and its first decoder step resamples onto the target area using the files' coordinates (`torch.nn.functional.grid_sample`, bilinear). DeepESD is unaffected: its dense layer connects every input cell to every output cell. The two grids' coordinates are written as constants in `src/nzrain/data.py`, and a test compares them with the files. The two × 2 steps that follow use the interpolation that splits each cell into four (`align_corners=False`), so the 64 × 64 maps line up with the averaged terrain and the 128 × 128 maps with the rainfall cells. A check of the placement on real fields, the coarse 850 hPa temperature against the fine grid's daily maximum temperature, is in `docs/unet_alignment.md` (`scripts/check_alignment.py`).

## Left to the builder

Exact channel widths and convolution-block design within the parameter budget; the softplus floor values; the clipping threshold; the number of random draws for CRPS (enough that the estimate's noise is small next to differences between models: 1,000, see `docs/crps_draws.md`); figure styling.

## Runs, and what is saved

- **What is saved.** Each run's settings, seed, Git commit, training curve and scores are under `runs/`. This is light record-keeping. The trained weights are not committed, so a run has to be trained before it can be scored.
- **The saved runs are kept.** The training command refuses to train over a run that already has weights or scores, which is why the README's example carries a tag. To train a saved run again, remove its folder first.
- **Linux tools.** `scripts/download_data.sh` uses `wget` and `md5sum`. Everything here was written and run under Ubuntu on WSL2.

## How this relates to the benchmark paper

- **A Bernoulli-gamma output is not this project's idea.** Three of the paper's models are trained with a Bernoulli-gamma loss: ParamUNET, DeepESD-IDL and ANN (its sect. 2.3.1). The paper describes ParamUNET and ANN as entered by the mean of their distributions.
- **Scoring with CRPS is an addition made here.** The paper says its benchmark does not yet assess the spread or calibration of ensembles, and names CRPS among the tools that future releases should include (its sect. 4.4).
- **Five scores are set beside the paper's New Zealand values** in one section of `docs/results.md`, "Beside the paper's New Zealand scores". On those five scores the four networks are roughly comparable with the paper's entries. A precise or detailed comparison is beyond the scope of this project.
- **Nothing was submitted to the benchmark.**

## What is reused, and what is this project's own

Reused:

- **The data**, under CC BY 4.0 (see Data, above).
- **Two files of the benchmark's code repository**, [WCRP-CORDEX/ml-benchmark](https://github.com/WCRP-CORDEX/ml-benchmark), copied into `src/nzrain/benchmark/`, unchanged below an added notice. They compute RMSE, the biases, SDII, Rx1day and RALSD. The Wasserstein distance is computed here by sorting, and a test checks it against the benchmark's function. The files' MIT licence notice is in `LICENSES/ml-benchmark-MIT.txt`.
- **DeepESD's layers**, which follow the network in that repository's training example and are rewritten here.
- **The Bernoulli-gamma loss**, which follows Baño-Medina et al. (2020), after Cannon (2008).

This project's own:

- **The U-Net** and the step that lines its features up with the target grid (`docs/unet_alignment.md`).
- **The training loop**, written by hand in plain PyTorch.
- **The rule for choosing settings**, and the comparisons made with it.
- **The scoring**: CRPS against climatology, 10 runs of each network, intervals from resampling the test years, and the rule for when one model is said to do better than another.
- **The checks** that explain single scores (`docs/wet_bias_check.md`, `docs/spectrum_check.md`, `docs/bias_map_check.md`) and the loss study.

## What comes next

- **Calibration checks:** when the model says 30%, does it rain on 30% of such days?
- **The warmer period, 2080 to 2099**, which the networks never saw in training.
- **Several trained copies used together.**
- **A small generative model**, for maps that have both the right amounts and the structure of rain.
- **One experiment on the inputs:** scaling each variable with one mean and standard deviation for the whole grid, in place of one per grid point.

## References

- Rampal et al. (2026), CORDEX-ML-Bench, arXiv 2606.29172.
- Data: Zenodo record 20985924, doi 10.5281/zenodo.15689546 (all versions).
- Benchmark code: https://github.com/WCRP-CORDEX/ml-benchmark (MIT).
- Baño-Medina, Manzanas and Gutiérrez (2020), Geoscientific Model Development 13, 2109.
- Cannon (2008), Journal of Hydrometeorology 9, 1284.
