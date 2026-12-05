# Where the spectrum score comes from

RALSD compares how the variation of the predicted maps and of the true maps is
spread over spatial scales. This table breaks each run's RALSD down by scale, on
the early-stopping years (1979 to 1980). Each cell gives the mean difference
between the predicted and the true power spectrum in that band, in decibels, and
in brackets the share of the run's RALSD that the band contributes. A positive
difference means the predictions vary more than the truth at those scales (+3 dB
is about twice the power); a negative one means they vary less, as a map that is
too smooth does. Scales are wavelengths in cells of about 12 km. The last band
exists only along the grid's diagonals. Produced by `scripts/spectrum_check.py`.

| Model or run | RALSD (dB²) | over 16 cells | 8 to 16 cells | 4 to 8 cells | 2 to 4 cells | under 2 cells |
|---|---|---|---|---|---|---|
| **deepesd-mse: mean of 10 runs** | 30.9 | -3.2 dB (4%) | -4.5 dB (6%) | -4.9 dB (14%) | -4.3 dB (23%) | +6.5 dB (53%) |
| deepesd-mse-seed0 | 27.4 | -3.1 dB (4%) | -4.5 dB (7%) | -5.0 dB (16%) | -4.6 dB (28%) | +5.4 dB (45%) |
| deepesd-mse-seed1 | 30.5 | -3.1 dB (4%) | -4.5 dB (6%) | -4.9 dB (14%) | -4.3 dB (23%) | +6.5 dB (54%) |
| deepesd-mse-seed2 | 37.0 | -3.5 dB (4%) | -4.7 dB (5%) | -5.1 dB (12%) | -4.3 dB (19%) | +7.9 dB (60%) |
| deepesd-mse-seed3 | 30.8 | -3.1 dB (4%) | -4.5 dB (6%) | -4.8 dB (14%) | -4.3 dB (22%) | +6.6 dB (55%) |
| deepesd-mse-seed4 | 24.4 | -2.9 dB (4%) | -4.4 dB (7%) | -4.8 dB (17%) | -4.5 dB (30%) | +4.7 dB (42%) |
| deepesd-mse-seed5 | 33.0 | -3.2 dB (4%) | -4.5 dB (6%) | -4.9 dB (13%) | -4.3 dB (21%) | +7.1 dB (57%) |
| deepesd-mse-seed6 | 29.3 | -3.2 dB (4%) | -4.7 dB (7%) | -5.0 dB (15%) | -4.4 dB (25%) | +5.9 dB (49%) |
| deepesd-mse-seed7 | 32.8 | -3.2 dB (3%) | -4.6 dB (6%) | -4.9 dB (13%) | -4.3 dB (21%) | +7.0 dB (56%) |
| deepesd-mse-seed8 | 36.3 | -3.2 dB (3%) | -4.5 dB (5%) | -4.9 dB (12%) | -4.1 dB (17%) | +8.0 dB (62%) |
| deepesd-mse-seed9 | 27.9 | -3.0 dB (4%) | -4.5 dB (6%) | -4.9 dB (15%) | -4.4 dB (25%) | +5.8 dB (50%) |
| **deepesd-mse-p15: mean of 10 runs** | 17.5 | -2.7 dB (5%) | -4.2 dB (9%) | -4.6 dB (22%) | -4.7 dB (46%) | +0.5 dB (19%) |
| deepesd-mse-p15-seed0 | 17.2 | -2.8 dB (5%) | -4.2 dB (9%) | -4.6 dB (22%) | -4.9 dB (49%) | -1.0 dB (15%) |
| deepesd-mse-p15-seed1 | 17.7 | -2.7 dB (5%) | -4.2 dB (9%) | -4.7 dB (22%) | -4.7 dB (46%) | +1.0 dB (19%) |
| deepesd-mse-p15-seed2 | 21.4 | -2.8 dB (4%) | -4.3 dB (8%) | -4.7 dB (18%) | -4.5 dB (35%) | +3.7 dB (35%) |
| deepesd-mse-p15-seed3 | 18.2 | -2.9 dB (5%) | -4.5 dB (10%) | -4.8 dB (23%) | -4.9 dB (48%) | -0.4 dB (14%) |
| deepesd-mse-p15-seed4 | 17.2 | -2.8 dB (5%) | -4.3 dB (9%) | -4.7 dB (23%) | -4.8 dB (47%) | +0.1 dB (16%) |
| deepesd-mse-p15-seed5 | 15.8 | -2.6 dB (5%) | -4.0 dB (9%) | -4.4 dB (22%) | -4.6 dB (49%) | -0.5 dB (15%) |
| deepesd-mse-p15-seed6 | 16.7 | -2.7 dB (5%) | -4.3 dB (10%) | -4.6 dB (23%) | -4.6 dB (45%) | +0.6 dB (17%) |
| deepesd-mse-p15-seed7 | 15.3 | -2.4 dB (5%) | -3.9 dB (9%) | -4.3 dB (22%) | -4.5 dB (48%) | -1.0 dB (16%) |
| deepesd-mse-p15-seed8 | 18.1 | -2.8 dB (5%) | -4.4 dB (9%) | -4.8 dB (22%) | -4.8 dB (45%) | +1.0 dB (18%) |
| deepesd-mse-p15-seed9 | 17.2 | -2.6 dB (5%) | -4.0 dB (8%) | -4.5 dB (21%) | -4.6 dB (45%) | +1.5 dB (22%) |
| **unet-mse: mean of 10 runs** | 69.7 | -2.2 dB (1%) | -4.2 dB (2%) | -5.2 dB (7%) | -5.9 dB (19%) | -13.0 dB (71%) |
| unet-mse-seed0 | 61.3 | -2.3 dB (1%) | -4.8 dB (3%) | -5.7 dB (10%) | -5.9 dB (21%) | -11.7 dB (65%) |
| unet-mse-seed1 | 83.4 | -2.3 dB (1%) | -4.5 dB (2%) | -5.5 dB (7%) | -6.0 dB (16%) | -14.5 dB (75%) |
| unet-mse-seed2 | 73.2 | -2.6 dB (1%) | -4.4 dB (2%) | -5.1 dB (6%) | -5.8 dB (17%) | -13.5 dB (74%) |
| unet-mse-seed3 | 78.5 | -2.6 dB (1%) | -4.4 dB (2%) | -5.3 dB (6%) | -6.2 dB (18%) | -13.9 dB (73%) |
| unet-mse-seed4 | 82.9 | -2.0 dB (1%) | -4.1 dB (2%) | -5.3 dB (6%) | -5.6 dB (14%) | -14.8 dB (78%) |
| unet-mse-seed5 | 71.8 | -2.0 dB (1%) | -3.9 dB (2%) | -4.8 dB (6%) | -5.8 dB (17%) | -13.5 dB (74%) |
| unet-mse-seed6 | 60.3 | -2.0 dB (1%) | -3.9 dB (2%) | -4.9 dB (7%) | -5.9 dB (21%) | -11.9 dB (69%) |
| unet-mse-seed7 | 56.7 | -2.1 dB (1%) | -4.3 dB (3%) | -5.0 dB (8%) | -5.5 dB (19%) | -11.5 dB (69%) |
| unet-mse-seed8 | 73.8 | -2.4 dB (1%) | -4.6 dB (2%) | -5.6 dB (8%) | -6.5 dB (20%) | -13.1 dB (69%) |
| unet-mse-seed9 | 55.0 | -1.8 dB (1%) | -3.6 dB (2%) | -4.6 dB (7%) | -5.9 dB (23%) | -11.2 dB (67%) |
| **unet-bg-lr3e4: mean of 10 runs** | 89.2 | -2.9 dB (1%) | -5.0 dB (3%) | -6.6 dB (9%) | -6.9 dB (21%) | -14.1 dB (66%) |
| unet-bg-lr3e4-seed0 | 94.0 | -3.8 dB (2%) | -6.1 dB (4%) | -7.6 dB (11%) | -7.2 dB (20%) | -14.3 dB (63%) |
| unet-bg-lr3e4-seed1 | 69.5 | -2.3 dB (1%) | -4.4 dB (2%) | -6.4 dB (11%) | -6.8 dB (25%) | -11.9 dB (61%) |
| unet-bg-lr3e4-seed2 | 74.9 | -2.2 dB (1%) | -4.5 dB (2%) | -5.9 dB (8%) | -6.0 dB (18%) | -13.3 dB (70%) |
| unet-bg-lr3e4-seed3 | 82.8 | -2.3 dB (1%) | -4.3 dB (2%) | -5.8 dB (7%) | -6.6 dB (19%) | -14.1 dB (71%) |
| unet-bg-lr3e4-seed4 | 123.2 | -3.2 dB (1%) | -5.7 dB (2%) | -6.9 dB (7%) | -7.2 dB (16%) | -17.7 dB (74%) |
| unet-bg-lr3e4-seed5 | 139.5 | -2.2 dB (0%) | -4.1 dB (1%) | -6.2 dB (5%) | -7.2 dB (14%) | -19.6 dB (80%) |
| unet-bg-lr3e4-seed6 | 66.1 | -3.0 dB (1%) | -4.6 dB (3%) | -6.1 dB (10%) | -6.3 dB (22%) | -12.0 dB (64%) |
| unet-bg-lr3e4-seed7 | 65.7 | -2.8 dB (1%) | -4.9 dB (3%) | -6.2 dB (11%) | -7.0 dB (27%) | -11.2 dB (58%) |
| unet-bg-lr3e4-seed8 | 75.5 | -3.4 dB (2%) | -5.8 dB (4%) | -7.6 dB (14%) | -7.5 dB (28%) | -11.5 dB (53%) |
| unet-bg-lr3e4-seed9 | 101.0 | -3.4 dB (1%) | -5.3 dB (3%) | -7.2 dB (9%) | -7.5 dB (20%) | -15.2 dB (67%) |
| **deepesd-bg: mean of 10 runs** | 45.9 | -3.3 dB (3%) | -4.5 dB (4%) | -4.6 dB (8%) | -3.0 dB (9%) | +10.3 dB (77%) |
| deepesd-bg-seed0 | 46.3 | -3.6 dB (3%) | -4.7 dB (4%) | -4.8 dB (9%) | -3.2 dB (9%) | +10.3 dB (75%) |
| deepesd-bg-seed1 | 45.4 | -3.8 dB (3%) | -5.0 dB (5%) | -5.0 dB (10%) | -3.5 dB (11%) | +9.9 dB (71%) |
| deepesd-bg-seed2 | 46.1 | -3.4 dB (3%) | -4.5 dB (4%) | -4.7 dB (8%) | -3.1 dB (9%) | +10.4 dB (76%) |
| deepesd-bg-seed3 | 45.8 | -3.1 dB (2%) | -4.2 dB (3%) | -4.2 dB (7%) | -2.7 dB (7%) | +10.6 dB (80%) |
| deepesd-bg-seed4 | 45.8 | -3.1 dB (2%) | -4.2 dB (3%) | -4.4 dB (8%) | -2.8 dB (8%) | +10.5 dB (79%) |
| deepesd-bg-seed5 | 44.8 | -3.3 dB (3%) | -4.4 dB (4%) | -4.5 dB (8%) | -3.1 dB (9%) | +10.2 dB (76%) |
| deepesd-bg-seed6 | 45.1 | -3.2 dB (2%) | -4.2 dB (3%) | -4.3 dB (7%) | -2.9 dB (8%) | +10.4 dB (79%) |
| deepesd-bg-seed7 | 47.2 | -3.2 dB (2%) | -4.4 dB (4%) | -4.6 dB (8%) | -2.8 dB (7%) | +10.6 dB (79%) |
| deepesd-bg-seed8 | 45.4 | -3.3 dB (3%) | -4.5 dB (4%) | -4.7 dB (9%) | -3.2 dB (9%) | +10.2 dB (76%) |
| deepesd-bg-seed9 | 46.9 | -3.5 dB (3%) | -4.7 dB (4%) | -4.7 dB (9%) | -3.1 dB (9%) | +10.4 dB (76%) |
| **unet-bg-lr3e4-draws: mean of 10 runs** | 334.6 | -2.7 dB (0%) | -3.8 dB (0%) | +0.1 dB (0%) | +12.0 dB (17%) | +30.6 dB (82%) |
| unet-bg-lr3e4-draws-seed0 | 325.2 | -3.6 dB (0%) | -4.8 dB (1%) | -0.5 dB (0%) | +11.6 dB (16%) | +30.2 dB (82%) |
| unet-bg-lr3e4-draws-seed1 | 362.8 | -2.1 dB (0%) | -3.1 dB (0%) | +1.0 dB (0%) | +13.1 dB (18%) | +31.7 dB (81%) |
| unet-bg-lr3e4-draws-seed2 | 339.7 | -2.1 dB (0%) | -3.4 dB (0%) | +0.5 dB (0%) | +12.3 dB (17%) | +30.8 dB (82%) |
| unet-bg-lr3e4-draws-seed3 | 337.4 | -2.2 dB (0%) | -3.2 dB (0%) | +0.4 dB (0%) | +12.2 dB (17%) | +30.7 dB (82%) |
| unet-bg-lr3e4-draws-seed4 | 335.0 | -3.1 dB (0%) | -4.4 dB (1%) | -0.0 dB (0%) | +12.0 dB (17%) | +30.6 dB (82%) |
| unet-bg-lr3e4-draws-seed5 | 335.0 | -2.1 dB (0%) | -3.1 dB (0%) | +0.3 dB (0%) | +12.1 dB (17%) | +30.6 dB (82%) |
| unet-bg-lr3e4-draws-seed6 | 318.4 | -2.9 dB (0%) | -3.7 dB (0%) | -0.2 dB (0%) | +11.4 dB (16%) | +30.0 dB (83%) |
| unet-bg-lr3e4-draws-seed7 | 333.7 | -2.7 dB (0%) | -3.8 dB (0%) | +0.2 dB (0%) | +12.0 dB (17%) | +30.6 dB (82%) |
| unet-bg-lr3e4-draws-seed8 | 335.0 | -3.3 dB (0%) | -4.4 dB (1%) | -0.2 dB (0%) | +12.0 dB (17%) | +30.6 dB (82%) |
| unet-bg-lr3e4-draws-seed9 | 323.8 | -3.2 dB (0%) | -4.2 dB (0%) | -0.3 dB (0%) | +11.6 dB (16%) | +30.1 dB (83%) |
| **deepesd-bg-draws: mean of 10 runs** | 338.9 | -3.2 dB (0%) | -3.4 dB (0%) | +0.7 dB (0%) | +12.2 dB (17%) | +30.7 dB (82%) |
| deepesd-bg-draws-seed0 | 338.4 | -3.4 dB (0%) | -3.6 dB (0%) | +0.6 dB (0%) | +12.2 dB (17%) | +30.7 dB (82%) |
| deepesd-bg-draws-seed1 | 333.6 | -3.6 dB (0%) | -3.8 dB (0%) | +0.4 dB (0%) | +12.0 dB (17%) | +30.5 dB (82%) |
| deepesd-bg-draws-seed2 | 337.1 | -3.2 dB (0%) | -3.4 dB (0%) | +0.6 dB (0%) | +12.2 dB (17%) | +30.7 dB (82%) |
| deepesd-bg-draws-seed3 | 343.0 | -2.9 dB (0%) | -3.2 dB (0%) | +0.9 dB (0%) | +12.4 dB (17%) | +30.9 dB (82%) |
| deepesd-bg-draws-seed4 | 340.1 | -2.9 dB (0%) | -3.2 dB (0%) | +0.8 dB (0%) | +12.3 dB (17%) | +30.8 dB (82%) |
| deepesd-bg-draws-seed5 | 333.4 | -3.2 dB (0%) | -3.4 dB (0%) | +0.6 dB (0%) | +12.0 dB (17%) | +30.5 dB (82%) |
| deepesd-bg-draws-seed6 | 344.4 | -3.1 dB (0%) | -3.2 dB (0%) | +0.9 dB (0%) | +12.4 dB (17%) | +31.0 dB (82%) |
| deepesd-bg-draws-seed7 | 341.6 | -3.1 dB (0%) | -3.4 dB (0%) | +0.8 dB (0%) | +12.3 dB (17%) | +30.8 dB (82%) |
| deepesd-bg-draws-seed8 | 340.1 | -3.2 dB (0%) | -3.4 dB (0%) | +0.7 dB (0%) | +12.3 dB (17%) | +30.8 dB (82%) |
| deepesd-bg-draws-seed9 | 337.1 | -3.4 dB (0%) | -3.6 dB (0%) | +0.6 dB (0%) | +12.2 dB (17%) | +30.7 dB (82%) |

The shares are averaged over a model's runs, so a row's shares need not add up to
exactly 100%. The RALSD of each run here equals the one in its `scores.json`.

A row with `-draws` in its name is not a prediction of the day's map. It is one
random draw from each cell's predicted distribution, the cells drawn independently
of each other, so neighbouring cells do not go together as they do in real rain.
The row shows the result: much more variation than the truth at the smallest
scales. The row above it, without `-draws`, is the mean of each distribution. The
RALSD of a `-draws` row is that of the run's first saved map of draws; the
`scores.json` holds the mean over several such maps.

Code at commit `963b3add8e8a34eba5962214c14bd3853a0ba49c`.
