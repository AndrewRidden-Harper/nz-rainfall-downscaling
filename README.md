# nz-rainfall-downscaling

![The task: fifteen coarse weather maps go in, and a fine map of rain comes out](docs/figures/task.png)

Small PyTorch networks that turn coarse climate-model fields over New Zealand into daily rainfall on a grid of about 10 km, using the public CORDEX-ML-Bench data. Built with Claude Code.

Four networks are compared with a baseline that ignores the day's weather, on 20 years that took no part in training. Each step lowers the main score, CRPS: a network in place of the baseline, a second architecture in place of the first, and a predicted distribution in place of a single value. The maps still lack the detail of real rain, and their heaviest rain is too weak.

Every score and the numbered findings are in [`docs/results.md`](docs/results.md). The design and the rules the work followed are in [`docs/design.md`](docs/design.md).

## The baseline

![Climatology's one map for January beside the rain that fell on three days of January 1983](docs/figures/baseline.png)

Climatology gives every cell the average rain of the calendar month in the training years, whatever the day's weather. Each network is judged by how far it improves on this.

More: [findings 1 to 3](docs/results.md#findings-deepesd-against-climatology).

## The four networks

![A two-by-two diagram: two architectures, each giving one value or a distribution for every cell](docs/figures/networks.png)

There are two architectures: DeepESD, the network from the training example in the benchmark's code repository, and a U-Net designed for this project. Each is trained to give either a single value for every cell or a distribution: 10 runs of each of the four, with settings chosen on two years kept apart from the test years.

More: [the models and how they were trained](docs/design.md#models).

## The two architectures

![DeepESD: the 15 input maps, three convolutions on the coarse grid, and a dense layer to the fine grid](docs/figures/deepesd.png)

DeepESD has three convolutions on the coarse grid, then one dense layer that gives every cell of the fine grid its own weights.

![The U-Net: the grid halved twice and doubled twice with skip connections, read off over the area of the rainfall, and doubled twice more with the terrain joined on](docs/figures/unet.png)

The U-Net uses convolutions throughout. It halves the grid twice and doubles it twice, then reads the maps off over the area of the rainfall and doubles them twice more, with the terrain joined on.

More: [the models and how they were trained](docs/design.md#models).

## A distribution for every cell

![One day: a map of the chance of rain, and along one line of cells the range the network gives and the rain that fell](docs/figures/distribution.png)

A Bernoulli-gamma network gives each cell a chance of more than 1 mm of rain and a range of amounts. The range is wide where the network expects heavy rain and closes to nothing where it expects none.

More: [findings 14 to 21](docs/results.md#findings-the-two-bernoulli-gamma-networks).

## One score for all five

![The CRPS of the five models, over the whole area and over land](docs/figures/crps.png)

CRPS puts a single value and a distribution on one scale: for a single value it is the mean absolute error, and a distribution is rewarded for a spread that holds the truth. Climatology is scored as a distribution too: the rain of that calendar month's days in the training years. Each step lowers it, and predicting a distribution lowers it most.

More: [the scores](docs/results.md#the-scores-in-short).

## Skill against climatology

![The CRPS skill of the four networks against climatology, over the whole area and over land](docs/figures/skill.png)

Skill is the share of climatology's CRPS that a network removes: 0 is no better than climatology, and 1 is a perfect prediction. The highest is the Bernoulli-gamma U-Net's, 0.44 over the whole area and 0.49 over land.

More: [the scores as a chart](docs/results.md#the-scores-in-short).

## Where it falls short

![A close-up of one wet day, truth beside prediction, and by how much each model makes the wettest day of the year too weak](docs/figures/shortfall.png)

The maps lack the detail of real rain, and every model's single-value map makes the wettest day of the year too weak. The distributions hold the heavy rain cell by cell, but a map drawn from them is not a rain field, because every cell is drawn on its own.

More: [what didn't work, and the limitations](docs/results.md#what-didnt-work-and-the-limitations).

## Beside the benchmark paper

On five scores put in the paper's form, the four networks are roughly comparable with the paper's New Zealand entries. A precise comparison is beyond the scope of this project, and nothing was submitted to the benchmark.

More: [beside the paper's New Zealand scores](docs/results.md#beside-the-papers-new-zealand-scores).

## Run it

```bash
# Install. Use --extra cpu on a machine without an NVIDIA graphics card.
uv sync --extra cu132

# The tests run on a tiny made-up dataset and need no download.
uv run pytest

# Fetch the data (about 10.4 GB) into ~/data/cordex-ml-bench, where the commands below look for it.
bash scripts/download_data.sh

# Train one network: here the U-Net with a Bernoulli-gamma output. The tag
# gives the run a folder of its own, beside the saved runs.
uv run python -m nzrain.train --model unet --kind bg --seed 0 --tag mine

# Score it on the early-stopping years, 1979 to 1980.
uv run python scripts/evaluate.py --run runs/unet-bg-mine-seed0
```

- **The test years are guarded.** `scripts/evaluate.py` refuses to score 1981 to 2000 unless `--final` is given.
- **Without a graphics card** the same commands run on the processor. On the processor timed below the example run would take roughly 35 minutes, against about a minute and a half on the card.
- **New runs give slightly different numbers.** On the graphics card the same seed does not give exactly the same run twice ([`docs/lr_sweep.md`](docs/lr_sweep.md)).
- **The commands behind every score** are at the end of each section of [`docs/results.md`](docs/results.md).

## Processor against graphics card

![The seconds for one epoch on the processor and on the graphics card, for DeepESD and for the U-Net](docs/figures/timing.png)

At the batch size used for training, one pass through the training data was about 5 times faster on the graphics card than on the processor for DeepESD, and about 28 times faster for the U-Net. A training run of each final network took one to four minutes on the card. These are times on one machine, with an AMD Ryzen 7 9800X3D and an NVIDIA RTX 5080, for two small networks.

More: [`docs/timing.md`](docs/timing.md).

## The data and the licences

- **The data** is the New Zealand domain of CORDEX-ML-Bench: Rampal et al. (2026), [arXiv 2606.29172](https://arxiv.org/abs/2606.29172), [Zenodo record 20985924](https://zenodo.org/records/20985924), under CC BY 4.0. It is not in this repository.
- **All of it is simulated.** The "true" rainfall is a regional climate model's, and the inputs are that model's own fields, coarsened. No observations are used.
- **This project's code** is under the MIT licence ([`LICENSE`](LICENSE)).
- **Two files are copied from the benchmark's code repository** and keep their own MIT notice (`LICENSES/ml-benchmark-MIT.txt`). What else follows earlier work is listed in [`docs/design.md`](docs/design.md#what-is-reused-and-what-is-this-projects-own).
