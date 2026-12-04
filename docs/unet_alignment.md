# Does the U-Net read the inputs at the right places?

The U-Net reads its features off the 16 × 16 input grid at the points of a 32 × 32
grid over the rainfall area, placed by the two grids' coordinates. This check uses
real fields to ask whether those are the places where the weather lines up. At each
of the 32 × 32 points it correlates, over 1961 and 1962, the day-to-day change of the
coarse 850 hPa temperature read off at that point with the day-to-day change of the
fine grid's daily maximum temperature averaged over the point's 4 × 4 block of cells.
The number given is the mean of that correlation over the 1,024 points. Produced by
`scripts/check_alignment.py`.

## All points moved by whole input cells

One input cell is 2°. Rows: cells moved north (negative: south). Columns: cells
moved east (negative: west). The middle of the table is the grid as built.

| Moved north \ east | -2 | -1 | +0 | +1 | +2 |
|---|---|---|---|---|---|
| +2 | 0.487 | 0.521 | 0.524 | 0.491 | 0.422 |
| +1 | 0.516 | 0.584 | 0.612 | 0.588 | 0.519 |
| +0 | 0.498 | 0.597 | **0.646** | 0.631 | 0.580 |
| -1 | 0.433 | 0.537 | 0.597 | 0.612 | 0.591 |
| -2 | 0.344 | 0.439 | 0.506 | 0.545 | 0.550 |

- The grid as built: 0.646.
- The eight moves of one cell: 0.537 to 0.631.
- The whole input grid stretched over the target area (what a plain enlargement of
  16 × 16 to 128 × 128 would do): 0.393.
- The grid as built with north and south swapped: 0.386.

## A check that does not work

Comparing the two fields' maps on single days does not separate the right mapping
from a wrong one. On 1961, the mean correlation between a day's map of coarse
temperature and its map of fine temperature is
0.669 for the grid as built and 0.739 for the whole input grid stretched
over the target area: higher for the wrong mapping. The check above is made in time
at each point for this reason.

## What the check covers

- It tests the placement of the 32 × 32 points. The two doublings that follow, to
  64 × 64 and 128 × 128, are tested in `tests/test_models.py`.
- The grids' coordinates are constants in `src/nzrain/data.py`. A test compares them
  with the data files, but only on a machine that has the files: on the CI machine,
  which has no data, that test is skipped.
- Daily maximum temperature near the ground and temperature at 850 hPa are related
  but are not the same quantity, so the correlations are well below 1 and the highest
  need not be exactly at no move. Moves smaller than one input cell were not tried.

Code at commit `5b2cf5fea511674f3bfdfa5ddf9b7d39af7d3a1c`.
