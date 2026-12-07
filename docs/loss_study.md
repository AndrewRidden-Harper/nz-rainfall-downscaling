# What the choice of loss changes: the U-Net under three losses

Every number here is for the early-stopping years, 1979 to 1980. The test years were
not read. The tables are written by `scripts/loss_study.py`; the last section is
written by hand.

## The question

With the network fixed, what does the choice of loss change? The network is the U-Net
with one output map (`docs/design.md`). It was trained with three losses:

- **Squared error.** Lowest when the prediction is the mean of the rain that can go
  with the day's inputs.
- **Absolute error.** Lowest when the prediction is the median of that rain.
- **Squared error on log(1 + rain).** The network predicts log(1 + rain), and its
  output is turned back to mm/day by exp(output) − 1, with a negative result set to
  0, before any scoring. The loss is lowest at the mean of the logarithms, and a mean
  of logarithms turned back is not the mean: it lies below it, closer to the median
  of the amounts.

The benchmark paper notes that in its comparison the loss is confounded with other
choices, and that "a controlled study in which a single backbone architecture is
trained under different loss functions, normalisation strategies, and variable
coupling approaches would allow these choices to be isolated from other sources of
inter-model variance" (Rampal et al. 2026, sect. 4.3). This is a small version of
such a study, for the loss only, with one network and one region.

## The simplest case: no network at all

One fixed value per cell and calendar month, taken from the fitting years (1961 to
1978) and scored on 1979 to 1980. The mean is the fixed value with the lowest squared
error, and the median the one with the lowest absolute error. Neither knows the day's
weather. The true mean rainfall of 1979 to 1980 is 3.318
mm/day over the domain and 5.189 over land.

| Fixed value per cell and month | Area | MAE (mm/day) | RMSE (mm/day) | Bias of mean rainfall (mm/day) | Share of wet days | True share |
|---|---|---|---|---|---|---|
| Mean of the fitting years | Whole domain | 4.210 | 7.651 | +0.036 | 1.000 | 0.364 |
| Mean of the fitting years | Land | 6.255 | 10.124 | +0.180 | 1.000 | 0.435 |
| Median | Whole domain | 3.160 | 8.130 | −2.728 | 0.091 | 0.364 |
| Median | Land | 4.904 | 10.871 | −3.949 | 0.302 | 0.435 |

## The U-Net under each loss

Each cell is the mean over the runs, with the standard deviation over the runs in
brackets. A bias is the prediction minus the truth. Lower is better for MAE, RMSE,
the Wasserstein distance and RALSD; a bias is better the closer it is to zero, and
the share of wet days the closer it is to the truth's.

Whole domain:

| Score | Squared error (10 runs) | Absolute error (5 runs) | Squared error on log(1 + rain) (5 runs) | Truth |
|---|---|---|---|---|
| MAE (mm/day) | 2.067 (0.032) | 1.863 (0.008) | 1.911 (0.014) | – |
| RMSE (mm/day) | 4.779 (0.014) | 4.857 (0.023) | 5.026 (0.049) | – |
| Bias of mean rainfall (mm/day) | −0.071 (0.089) | −0.792 (0.094) | −0.764 (0.080) | – |
| Bias of SDII (mm/day) | −1.94 (0.29) | −1.79 (0.28) | −2.54 (0.09) | – |
| Bias of Rx1day (mm) | −18.0 (2.0) | −21.6 (0.9) | −20.6 (4.5) | – |
| Share of wet days (1 mm or more) | 0.454 (0.028) | 0.339 (0.010) | 0.381 (0.008) | 0.364 |
| Wasserstein distance (mm/day) | 0.689 (0.106) | 0.803 (0.094) | 0.907 (0.052) | – |
| RALSD (dB²) | 69.7 (10.6) | 73.4 (6.6) | 30.0 (12.1) | – |

Land only:

| Score | Squared error (10 runs) | Absolute error (5 runs) | Squared error on log(1 + rain) (5 runs) | Truth |
|---|---|---|---|---|
| MAE (mm/day) | 2.826 (0.051) | 2.553 (0.019) | 2.665 (0.020) | – |
| RMSE (mm/day) | 5.845 (0.038) | 5.853 (0.045) | 6.186 (0.111) | – |
| Bias of mean rainfall (mm/day) | −0.086 (0.146) | −0.911 (0.199) | −1.011 (0.209) | – |
| Bias of SDII (mm/day) | −2.19 (0.43) | −1.80 (0.38) | −2.84 (0.24) | – |
| Bias of Rx1day (mm) | −19.4 (3.3) | −22.3 (1.1) | −22.7 (4.3) | – |
| Share of wet days (1 mm or more) | 0.538 (0.037) | 0.417 (0.025) | 0.455 (0.011) | 0.435 |
| Wasserstein distance (mm/day) | 0.860 (0.174) | 0.927 (0.191) | 1.178 (0.175) | – |

The runs:

| Loss | Runs | Learning rate | Patience | Epochs run |
|---|---|---|---|---|
| Squared error | 10 | 0.001 | 15 | 38 to 60 |
| Absolute error | 5 | 0.001 | 30 | 58 to 67 |
| Squared error on log(1 + rain) | 5 | 0.003 | 30 | 66 to 130 |

## What changed and what did not

This section is written by hand; `scripts/loss_study.py` keeps it when it writes the tables above again. "The larger spread" below is the larger of the two standard deviations over runs being compared. There are no intervals from resampling years here, so the rule for "does better" in `docs/results.md` cannot be applied; a gap is only set against the spread between runs.

![Eight rows of bar charts, one for each score of the tables: the U-Net under the three losses over the whole area and over land, with a box-and-whisker plot of each loss's runs](figures/loss_study.png)

The two tables of "The U-Net under each loss" as a chart. Each bar ends at the mean in the table, and the box-and-whisker plot over its end shows the runs. `scripts/scores_figure.py` draws the chart from the study's saved numbers.

What changed:

- **MAE falls under both new losses, and absolute error gives the lowest.** 1.863 mm/day against 2.067 over the domain, lower by 0.203, about six times the larger spread; with the log loss 1.911, lower by 0.155. Over land 2.553 and 2.665 against 2.826. Absolute error is the loss that aims at this score.
- **RMSE stays lowest under squared error, the loss that aims at it.** 4.779 against 4.857 with absolute error (about three times the larger spread) and 5.026 with the log loss (about five times). Over land the difference with absolute error is smaller than the spread between runs (5.853 against 5.845), and the log loss is higher (6.186).
- **Both new losses predict too little rain, by about a quarter of the true mean over the domain and about a fifth over land.** The bias of mean rainfall is −0.792 with absolute error and −0.764 with the log loss, against −0.071 with squared error, where the true mean is 3.318 mm/day. Over land it is −0.911 and −1.011 against −0.086, of 5.189. This is the direction the simplest case shows: for an amount that is mostly small and sometimes large, the median lies below the mean. The fixed median is too dry by 2.7 mm/day. A network that knows the day's weather is too dry by much less, and still by far more than the squared-error network.
- **The share of wet days moves from too many to about right.** Squared error gives 1 mm or more on 0.454 of the days and cells, where the truth has 0.364: a mean over what could happen is seldom dry. Absolute error gives 0.339 and the log loss 0.381. Over land: 0.538, 0.417 and 0.455, against 0.435.
- **The log loss brings the spectrum much closer to the truth's.** RALSD is 30.0 dB² against 69.7 with squared error, a gap of about three times the larger spread. Absolute error leaves it where it was (73.4).
- **The log loss lowers the wet-day intensity further.** SDII is too low by 2.54 mm/day against 1.94 with squared error, a gap of about twice the larger spread (over land 2.84 against 2.19, about 1.5 times). Its Wasserstein distance is also higher (0.907 against 0.689).

What did not change:

- **The yearly maximum stays far too low under all three losses**: by 18.0 mm with squared error, 21.6 with absolute error and 20.6 with the log loss over the domain. Absolute error is a little further off (a gap of 3.6 mm, about 1.9 times the larger spread), and the log loss is within the spread. None of the three brings one value per cell near the heavy rain that fell. On two years this score is the mean of only two yearly maxima at each cell.
- **Absolute error changes neither the spectrum nor the wet-day intensity** by more than the spread between runs (RALSD 73.4 against 69.7; SDII −1.79 against −1.94).
- **No loss of the three is best on every score.** Each of the first two is lowest on the score it aims at, and the two that lower the MAE do it with maps that hold less rain.

## The limits

- **These years were also used to stop training and to choose each loss's settings.** Every number here is therefore likely to be a little better than it would be on other years. Nothing here was scored on 1981 to 2000, and nothing here changes the tables in `docs/results.md`.
- **Few runs, two years, no intervals.** There are five runs for each new loss and ten for squared error, and a difference is set only against the spread between runs.
- **One network and one region.** What a loss does to another network, or to rain elsewhere, is not shown.
- **The losses do not share their settings.** Each has the learning rate and the patience that its own comparison gave (`docs/loss_study_mae_sweep.md`, `docs/loss_study_logmse_sweep.md`, `docs/unet_sweep.md`): 1e-3 and 15 for squared error, 1e-3 and 30 for absolute error, 3e-3 and 30 for the log loss. For the log loss the comparison did not tell the three learning rates apart. So a column compares a loss as trained here, and not the loss alone.
- **The study's runs were trained after the comparisons, at the settings chosen.** The comparisons keep no networks, so the five runs of each loss were trained again from seeds 0 to 4. Their lowest loss on the early-stopping years is 1.8519 to 1.8705 for absolute error (mean 1.8633, against 1.8628 in its comparison) and 0.2516 to 0.2577 for the log loss (mean 0.2535, against 0.2516). No run failed.
- **Turning a logarithm back.** The log-loss network's output is turned back by exp(output) − 1, with a negative result set to 0 and with no correction for the fact that a mean of logarithms turned back lies below the mean. That is part of why its maps are dry, and it was left as it is on purpose: the question is what the loss does, as it is usually used.
- **A wet day** is a day with 1 mm or more, as in the SDII of `docs/results.md`.

## How to reproduce

The training command is refused while the saved runs are in place: it does not train over a run that already has weights or scores (`docs/results.md`, "How to reproduce"). To make a run again, first remove its folder under `runs/` and its folder of saved predictions.

```bash
# The comparisons of settings for the two new losses (early-stopping years only).
for kind in mae logmse; do
    uv run python scripts/settings_sweep.py run --model unet --kind $kind \
        --lrs 3e-4 1e-3 3e-3 --patience 30 --seeds 0 1 2 3 4 --save runs/sweeps/unet_$kind.json
    uv run python scripts/settings_sweep.py report \
        --results runs/sweeps/unet_$kind.json --out docs/loss_study_${kind}_sweep.md
done

# The study's runs, scored on the early-stopping years (the default period).
for kind in mae logmse; do
    for seed in 0 1 2 3 4; do
        uv run python -m nzrain.train --model unet --kind $kind --seed $seed
        uv run python scripts/evaluate.py --run runs/unet-$kind-seed$seed
    done
done

# The tables above. Writes runs/loss_study.json. The squared-error runs are the
# ten of docs/results.md, already scored on these years.
uv run python scripts/loss_study.py \
    --runs runs/unet-mse-seed? runs/unet-mae-seed? runs/unet-logmse-seed?
```
