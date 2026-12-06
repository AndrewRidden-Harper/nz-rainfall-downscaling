# nz-rainfall-downscaling

A learning project: small PyTorch networks that turn coarse climate-model fields over New Zealand into daily rainfall on a grid of about 10 km, using the public CORDEX-ML-Bench data.

I built it to get hands-on experience with deep learning on real data. Every part is meant to be small enough to read in full and explain.

## The question

Turning coarse climate-model fields into detail at the scale of a district is called downscaling. This project asks three things:

1. Can a small convolutional network, given coarse fields over New Zealand, predict daily rainfall on a grid of about 10 km?
2. Can it give a useful probability distribution for that rainfall, and not just one value?
3. How much faster is training on a graphics card than on a processor?

The design, the rules the work followed and the decisions made along the way are in [`docs/design.md`](docs/design.md). The full results are in [`docs/results.md`](docs/results.md).

## The data and its licence

- **Source.** CORDEX-ML-Bench, New Zealand domain: Rampal et al. (2026), [arXiv 2606.29172](https://arxiv.org/abs/2606.29172). The files are in [Zenodo record 20985924](https://zenodo.org/records/20985924), under the CC BY 4.0 licence.
- **Not in this repository.** `scripts/download_data.sh` fetches the New Zealand file (about 10.4 GB) and checks its checksum.
- **All of it is simulated.** The "true" rainfall is a regional climate model's, driven by the global model ACCESS-CM2. The inputs are that regional model's own fields, coarsened. No observations are used.
- **Inputs.** 15 fields a day on a 16 × 16 grid at 2°: wind, temperature, humidity and geopotential height at three levels.
- **Target.** Daily rainfall on a 128 × 128 grid at 0.11°. 17% of the cells are land.

| Years | Use |
|---|---|
| 1961 to 1978 | Fitting the networks |
| 1979 to 1980 | Early stopping, and every choice of settings |
| 1981 to 2000 | Test: scored once per final model |

What the first look at the files settled is in [`docs/data_notes.md`](docs/data_notes.md).

## How to reproduce

```bash
# Install. Use --extra cpu on a machine without an NVIDIA graphics card.
uv sync --extra cu132

# The tests run on a tiny made-up dataset and need no download.
uv run pytest

# Fetch the data into ~/data/cordex-ml-bench, where the commands below look for it.
bash scripts/download_data.sh

# Train one network: here the U-Net with a Bernoulli-gamma output. The tag
# gives the run a folder of its own, beside the saved runs.
uv run python -m nzrain.train --model unet --kind bg --seed 0 --tag mine

# Score it on the early-stopping years, 1979 to 1980.
uv run python scripts/evaluate.py --run runs/unet-bg-mine-seed0
```

- **What is saved.** Each run's settings, seed, Git commit, training curve and scores are under `runs/`. This is light record-keeping. The trained weights are not committed, so a run has to be trained before it can be scored.
- **The test years.** `scripts/evaluate.py` refuses to score 1981 to 2000 unless `--final` is given, because those years are scored once per final model.
- **The saved runs are kept.** The training command refuses to train over a run that already has weights or scores, which is why the example carries a tag. To train a saved run again, remove its folder first.
- **Without a graphics card** the same commands run on the processor. On the processor timed below the example run would take roughly 40 minutes (about 40 passes of about a minute each), against about a minute and a half on the card.
- **Linux tools.** `scripts/download_data.sh` uses `wget` and `md5sum`. Everything here was written and run under Ubuntu on WSL2.
- **The commands behind the scores** are listed at the end of each section of [`docs/results.md`](docs/results.md). Each other document names the script that produced it.
- **Not exactly repeatable.** On the graphics card the same seed does not give exactly the same run twice ([`docs/lr_sweep.md`](docs/lr_sweep.md)), so new runs give slightly different numbers.

## The models

- **Climatology**, the baseline. For each cell and calendar month it uses the rainfall of the fitting years: their mean as a single value, and a fixed number of those days as a distribution.
- **DeepESD.** Three convolution layers and one dense layer that gives every rainfall cell its own weights (4.2 million weights). Its layers are those of the network in the training example of the benchmark's code repository. Trained on squared error.
- **The U-Net.** Convolutions throughout, so its weights are shared across the map (0.57 million weights). It is given the terrain height. Designed for this project and trained on squared error.
- **The Bernoulli-gamma U-Net.** The same U-Net with three output maps: the chance that more than 1 mm falls, and the shape and scale of a gamma distribution for the amount above 1 mm. It is trained to make the rain that fell as likely as possible under its distributions.
- **The Bernoulli-gamma DeepESD.** DeepESD with the same three outputs (12.7 million weights). It was added to see what the output changes in a second network.

Each network was trained 10 times from different seeds. Training stops when the loss on 1979 to 1980 has not reached a new low for a set number of passes through the data (the patience). Each network's learning rate and patience were chosen on those two years, and never on the test years. From the U-Net on, the rule for choosing was set before each comparison was run. For the U-Net, the tie-break on patience was added when its comparison was read ([`docs/design.md`](docs/design.md), "Training").

## Results

Scores on the 7,300 days of 1981 to 2000:

| Score | Climatology | DeepESD | U-Net | Bernoulli-gamma DeepESD | Bernoulli-gamma U-Net |
|---|---|---|---|---|---|
| CRPS (mm/day) | 2.60 / 3.99 | 2.36 / 3.26 | 2.08 / 2.91 | 1.56 / 2.13 | 1.48 / 2.07 |
| CRPS skill against climatology | 0.00 / 0.00 | 0.09 / 0.18 | 0.20 / 0.27 | 0.40 / 0.47 | 0.43 / 0.48 |
| MAE (mm/day) | 4.26 / 6.44 | 2.36 / 3.26 | 2.08 / 2.91 | 2.15 / 2.99 | 2.04 / 2.91 |
| RMSE (mm/day) | 7.92 / 10.88 | 5.24 / 6.57 | 5.06 / 6.29 | 5.45 / 6.74 | 5.18 / 6.59 |
| Bias of mean rainfall (mm/day) | +0.07 / +0.12 | +0.19 / +0.25 | −0.03 / −0.03 | −0.19 / −0.17 | −0.20 / −0.27 |
| Bias of the wettest day of the year, Rx1day (mm) | −67 / −83 | −26 / −29 | −20 / −22 | −31 / −32 | −24 / −29 |
| RALSD (dB²), whole domain only | 189.0 | 18.5 | 73.4 | 46.5 | 94.1 |

How to read the table:

- **Two numbers in a cell:** the whole domain, which is 83% sea, then land only.
- **Each network's number** is the mean of its 10 runs.
- **Lower is better**, except for the skill. A bias is better the closer it is to zero: it is the prediction minus the truth, so a negative bias means too little rain.
- **MAE and RMSE** are the mean absolute error and the root-mean-square error of a single predicted value.
- **CRPS** scores a whole predicted distribution against the rain that fell. For a model that gives one value it equals the MAE.
- **For a Bernoulli-gamma model**, every row except the two CRPS rows scores the mean of each cell's distribution.
- **RALSD** compares the spatial detail of the maps with that of the truth.
- **The full tables** are in [`docs/results.md`](docs/results.md), with the spread between runs and intervals from resampling the test years. `scripts/readme_table.py` prints the table above from the saved scores.

What the runs show (finding numbers refer to `docs/results.md`):

- **Day by day, every network is much closer to the truth than climatology** (the MAE and RMSE rows; finding 1).
- **Trained on squared error, the U-Net does better than DeepESD on the day-to-day scores** (findings 7 and 8).
- **Predicting a distribution lowers the CRPS of both networks, by 29% to 35%** (finding 24). For the U-Net most of that gain comes from predicting a spread at all, and little from a better single value (finding 15). For DeepESD about a third comes from a better single value (finding 24).
- **With the distribution output the two networks are close.** The U-Net still does better on CRPS, over land only narrowly (finding 25).
- **The predicted chance of a wet day is about right on average** (findings 20 and 30). That is one average and not a check of calibration.

![One day of the test period: the inputs, the rain that fell, and the five predictions](docs/figures/example_day_1981_2000_1983-01-23_five.png)

23 January 1983, the wettest day over land in the test period, chosen by that rule and not by how well it was predicted. From left: the coarse humidity and wind, the rain that fell, climatology, then one run of each network. The two Bernoulli-gamma panels show the mean of each cell's distribution.

![The same day as one Bernoulli-gamma U-Net run predicts it: the chance of a wet day, the rain that fell, the mean, the 95th percentile and one random draw per cell](docs/figures/distribution_day_1981_2000_1983-01-23_rung3.png)

The same day from one Bernoulli-gamma U-Net run. The last panel is one random draw per cell. It is not a rain field: every cell is drawn on its own.

![Maps over land of the bias of mean rainfall and of RMSE, 1981 to 2000, for climatology and one run of each of the four networks](docs/figures/score_maps_1981_2000_five.png)

Bias of mean rainfall (top) and RMSE (bottom) at each land cell, for climatology and the run from seed 0 of each network. One run's pattern is not the network's. The U-Net run shown is the driest of its ten over high ground (finding 10). Each of the two Bernoulli-gamma runs shown is the driest of its ten over land (finding 17 for the U-Net; the runs' saved scores for DeepESD).

Three smaller studies are written up beside the main results:

- **A second set of Bernoulli-gamma U-Net runs** at the other learning rate the rule could have given. By the written rule it is no different from the first set on any score (`docs/results.md`, "The Bernoulli-gamma U-Net at learning rate 1e-3").
- **The U-Net under three losses**, scored on 1979 to 1980 only ([`docs/loss_study.md`](docs/loss_study.md)). Each of squared error and absolute error is lowest on the score it aims at, and no loss is best on every score.
- **Five scores beside the benchmark paper's New Zealand values** (see "How this relates to the benchmark paper" below).

## The timing comparison

One epoch of training (one pass through the 6,570 fitting days, followed by scoring the early-stopping years) on the same machine, with the data already in memory ([`docs/timing.md`](docs/timing.md)):

| Network | Batch size | Processor (s) | Graphics card (s) | The card is faster by about |
|---|---|---|---|---|
| DeepESD | 32 | 2.39 | 0.45 | 5 times |
| DeepESD | 256 | 1.06 | 0.07 | 15 times |
| U-Net | 32 | 62.40 | 2.23 | 28 times |
| U-Net | 256 | 72.10 | 2.24 | 32 times |

- **At the batch size used for training (32)** the card is about 5 times faster for DeepESD and about 28 times faster for the U-Net.
- **The gain is smaller for DeepESD**, the network that does less arithmetic for each day.
- **A run of each final network took one to four minutes on the card.**
- **The machine:** an AMD Ryzen 7 9800X3D and an NVIDIA RTX 5080. These are times on one machine for two small networks, and not a general statement about processors and graphics cards.

## What didn't work

- **On mean rainfall no network improves on climatology cell by cell.** Averaged over its 10 runs, no network has a smaller mean absolute bias of mean rainfall than climatology. Single runs, the mean map of a network's runs, and the U-Net's bias averaged over the area can be closer (finding 3, the bias rows of the full tables, [`docs/bias_map_check.md`](docs/bias_map_check.md)).
- **Every network's single-value map makes the wettest day of the year too weak**, by 20 to 31 mm over the domain (findings 4, 11, 18 and 28).
- **The mean of each Bernoulli-gamma model's distributions is too dry**, by about 0.2 mm/day over the domain. Part of that is built in: an amount of 1 mm or less counts as none (findings 17 and 27).
- **The Bernoulli-gamma models have a higher RMSE than the same networks trained on squared error** (findings 16 and 26).
- **The maps lack the detail of real rain.** The two U-Nets' maps are too smooth, and the mean of the Bernoulli-gamma DeepESD's distributions is speckled from cell to cell (findings 12 and 29).
- **A map of random draws is not a rain field.** The distributions hold the heavy rain cell by cell, but each cell is drawn on its own. A drawn map is therefore speckled: neighbouring cells do not vary together as they do in real rain (finding 19).
- **DeepESD's first runs stopped too early.** They used a patience of 5. The network was trained again with 15, and both sets are reported (`docs/results.md`, "The first DeepESD runs, with patience 5").
- **The first setting of the Bernoulli-gamma U-Net failed in one run of ten.** That run predicts the same distribution every day. The learning rate was lowered by the rule set beforehand ([`docs/unet_bg_sweep.md`](docs/unet_bg_sweep.md)).
- **The Bernoulli-gamma DeepESD often failed in the same way at higher learning rates**: in 10 of the 15 runs of its comparison at 1e-3 and above ([`docs/deepesd_bg_sweep.md`](docs/deepesd_bg_sweep.md)). Why was not looked into.
- **The U-Net's runs disagree with each other more than DeepESD's** on the heavy-rain, distribution and spectrum scores: SDII, Rx1day, the Wasserstein distance and RALSD (finding 13).
- **One of the benchmark paper's scores could not be rebuilt.** The histogram distance (LHD) did not agree with the paper's figure, so it is left out of the comparison.

## Limitations

- **The "perfect" set-up only.** The inputs are the regional model's own fields, coarsened. Nothing here was run on a global model's fields.
- **One regional climate model, one region, one variable.**
- **Each cell is predicted separately.** A distribution is given for every cell, and nothing says how neighbouring cells or neighbouring days vary together. So no map drawn from the distributions is a realistic rain field.
- **Small networks**, chosen so that all of the code can be read.
- **The test-period rain was public here.** Each final model was scored on it once, after its settings were fixed on other years. The exceptions, none of which chose anything, are listed in [`docs/design.md`](docs/design.md) ("Scored once").
- **Calibration is checked by one average only.**
- **Nothing is scored on the warmer period, 2080 to 2099**, so nothing here says how these models behave in a changed climate.
- **The intervals describe one source of uncertainty**, the choice of test years, for one simulation.

## How this relates to the benchmark paper

- **A Bernoulli-gamma output is not this project's idea.** Three of the paper's models are trained with a Bernoulli-gamma loss: ParamUNET, DeepESD-IDL and ANN (its sect. 2.3.1). The paper describes ParamUNET and ANN as entered by the mean of their distributions.
- **Scoring with CRPS is an addition made here.** The paper says its benchmark does not yet assess the spread or calibration of ensembles, and names CRPS among the tools that future releases should include (its sect. 4.4).
- **Five scores are set beside the paper's New Zealand values** in one section of `docs/results.md`, "Beside the paper's New Zealand scores". On those five scores the four networks are roughly comparable with the paper's entries. A precise or detailed comparison is beyond the scope of this project.
- **Nothing was submitted to the benchmark.**

## What is reused, and what is this project's own

Reused:

- **The data**, under CC BY 4.0, cited above.
- **Two files of the benchmark's code repository**, [WCRP-CORDEX/ml-benchmark](https://github.com/WCRP-CORDEX/ml-benchmark), copied into `src/nzrain/benchmark/`, unchanged below an added notice. They compute RMSE, the biases, SDII, Rx1day and RALSD. The Wasserstein distance is computed here by sorting, and a test checks it against the benchmark's function. The files' MIT licence notice is in `LICENSES/ml-benchmark-MIT.txt`.
- **DeepESD's layers**, which follow the network in that repository's training example and are rewritten here.
- **The Bernoulli-gamma loss**, which follows Baño-Medina et al. (2020), after Cannon (2008).

This project's own:

- **The U-Net** and the step that lines its features up with the target grid ([`docs/unet_alignment.md`](docs/unet_alignment.md)).
- **The training loop**, written by hand in plain PyTorch.
- **The rule for choosing settings**, and the comparisons made with it.
- **The scoring**: CRPS against climatology, 10 runs of each network, intervals from resampling the test years, and the rule for when one model is said to do better than another.
- **The checks** that explain single scores ([`docs/wet_bias_check.md`](docs/wet_bias_check.md), [`docs/spectrum_check.md`](docs/spectrum_check.md), [`docs/bias_map_check.md`](docs/bias_map_check.md)) and the loss study.

## How I used Claude Code

I built this project with Claude Code, to learn deep learning by working through a real problem.

- **I set the question and the goals**, in the order they were built, and what was left out ([`docs/design.md`](docs/design.md)).
- **I fixed the rules the work had to follow before the runs they govern.** The test years are scored once per final model. From the U-Net on, settings are chosen on the early-stopping years by a rule set before the comparison is run. The write-up reports what did not work and claims no more than the runs show.
- **Claude Code wrote the code and the documents and ran the experiments under those rules.** I had it write tests with the code, usually before it; some tests were added afterwards in review.
- **I had the code reviewed by separate Claude Code sessions**, and I had the numbers in the documents checked against the saved files.
- **I made the decisions that changed the design or the claims.** Examples are the second set of runs at the other learning rate, the fifth model and how far to compare with the benchmark paper. They are recorded in `docs/design.md` with their dates.
- **I studied each part before release**: the data, the networks, the losses, the scores and the results.

## What comes next

- **Calibration checks:** when the model says 30%, does it rain on 30% of such days?
- **The warmer period, 2080 to 2099**, which the networks never saw in training.
- **Several trained copies used together.**
- **A small generative model**, for maps that have both the right amounts and the structure of rain.
- **One experiment on the inputs:** scaling each variable with one mean and standard deviation for the whole grid, in place of one per grid point.

## Licence

This project's code is under the MIT licence ([`LICENSE`](LICENSE)). The two files copied from the benchmark's code repository keep their own MIT notice (`LICENSES/ml-benchmark-MIT.txt`). The data is under CC BY 4.0 and is not part of this repository.
