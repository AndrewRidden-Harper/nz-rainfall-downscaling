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
| unet-bg-lr3e4 | 10 | 0.563 | 0.470 | 0.410 | 0.285 | 0.240 |
| deepesd-bg | 10 | 0.308 | 0.225 | 0.268 | 0.245 | 0.200 |

## Where the bias is large, and its sign over high ground

Of the 2804 land cells, the number where the bias is more than 1 mm/day
too wet or too dry: in the runs' mean map, and the range over the runs' own maps.
High ground is the 293 land cells above 1000 m; its column is the mean bias over those
cells with its sign, in mm/day, for the mean map and as a range over the runs.

| Model | Too wet by over 1 mm/day: mean map | In single runs | Too dry by over 1 mm/day: mean map | In single runs | High ground: mean map | In single runs |
|---|---|---|---|---|---|---|
| deepesd-mse-p15 | 22 | 0 to 212 | 0 | 0 to 1 | +0.29 | -0.05 to +0.50 |
| unet-mse | 42 | 27 to 306 | 42 | 16 to 204 | +0.06 | -0.64 to +0.73 |
| unet-bg-lr3e4 | 49 | 4 to 202 | 250 | 103 to 744 | -0.29 | -1.44 to +0.43 |
| deepesd-bg | 0 | 0 to 100 | 0 | 0 to 32 | -0.09 | -0.43 to +0.22 |

A model with one run has the same number in both columns of the first table and no
spread between runs.

Code at commit `963b3add8e8a34eba5962214c14bd3853a0ba49c`.
