# The bias of mean rainfall: what a network's runs share, and what differs

The score tables in `docs/results.md` give the mean absolute bias of mean rainfall
as the mean of each run's own score. A run's score is high where that run is too
wet or too dry, whether or not the other runs are too wet or too dry at the same
cells. This document sets that number beside the score of the map averaged over a
network's runs, which keeps the bias that the runs share and cancels much of what
differs between them. Years: 1981 to 2000. The numbers come from the yearly sums
saved when the runs were scored; nothing was scored again. Produced by
`scripts/bias_map_check.py`.

## Mean absolute bias of mean rainfall (mm/day)

| Model | Runs | Over land: mean of each run's own score | Over land: score of the runs' mean map | Over land: SD between runs at a cell, mean over cells | Whole domain: mean of each run's own score | Whole domain: score of the runs' mean map |
|---|---|---|---|---|---|---|
| deepesd-mse-p15 | 10 | 0.304 | 0.254 | 0.236 | 0.239 | 0.202 |
| unet-mse | 10 | 0.390 | 0.284 | 0.342 | 0.177 | 0.118 |
| unet-bg | 10 | 0.494 | 0.429 | 0.302 | 0.268 | 0.231 |
| deepesd-bg | 10 | 0.312 | 0.228 | 0.267 | 0.249 | 0.207 |

## Where the bias is large, and its sign over high ground

Of the 2804 land cells, the number where the bias is more than 1 mm/day
too wet or too dry: in the runs' mean map, and the range over the runs' own maps.
High ground is the 293 land cells above 1000 m; its column is the mean bias over those
cells with its sign, in mm/day, for the mean map and as a range over the runs.

| Model | Too wet by over 1 mm/day: mean map | In single runs | Too dry by over 1 mm/day: mean map | In single runs | High ground: mean map | In single runs |
|---|---|---|---|---|---|---|
| deepesd-mse-p15 | 22 | 0 to 212 | 0 | 0 to 1 | +0.29 | -0.05 to +0.50 |
| unet-mse | 42 | 27 to 306 | 42 | 16 to 204 | +0.06 | -0.64 to +0.73 |
| unet-bg | 19 | 13 to 143 | 248 | 89 to 423 | -0.31 | -0.63 to +0.01 |
| deepesd-bg | 0 | 0 to 99 | 0 | 0 to 45 | -0.12 | -0.43 to +0.23 |

A model with one run has the same number in both columns of the first table and no
spread between runs.

Code at commit `dcbc97c2bc54e607fe2b30647d24a717ced80753`.
