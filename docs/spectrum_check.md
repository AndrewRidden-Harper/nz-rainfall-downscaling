# Where the spectrum score comes from

RALSD compares how the variation of the predicted maps and of the true maps is
spread over spatial scales. This table breaks each run's RALSD down by scale, on
the early-stopping years (1979 to 1980). Each cell gives the mean difference
between the predicted and the true power spectrum in that band, in decibels, and
in brackets the share of the run's RALSD that the band contributes. A positive
difference means the predictions vary more than the truth at those scales (+3 dB
is about twice the power); a negative one means they vary less, as a map that is
too smooth does. Scales are wavelengths in cells of about 10 km. The last band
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
| **unet-bg: mean of 10 runs** | 85.0 | -2.7 dB (1%) | -4.8 dB (3%) | -5.8 dB (8%) | -6.2 dB (17%) | -14.3 dB (71%) |
| unet-bg-seed0 | 59.4 | -2.4 dB (1%) | -4.3 dB (3%) | -5.2 dB (8%) | -5.6 dB (19%) | -11.7 dB (69%) |
| unet-bg-seed1 | 116.2 | -3.2 dB (1%) | -5.2 dB (2%) | -6.1 dB (6%) | -6.9 dB (15%) | -17.5 dB (76%) |
| unet-bg-seed2 | 107.2 | -3.0 dB (1%) | -5.3 dB (2%) | -6.5 dB (7%) | -6.4 dB (14%) | -16.8 dB (76%) |
| unet-bg-seed3 | 71.7 | -2.4 dB (1%) | -4.1 dB (2%) | -5.3 dB (7%) | -5.5 dB (15%) | -13.5 dB (75%) |
| unet-bg-seed4 | 75.7 | -2.2 dB (1%) | -4.7 dB (3%) | -5.7 dB (8%) | -5.7 dB (16%) | -13.7 dB (73%) |
| unet-bg-seed5 | 109.4 | -3.0 dB (1%) | -5.1 dB (2%) | -6.2 dB (6%) | -7.3 dB (17%) | -16.6 dB (73%) |
| unet-bg-seed6 | 71.3 | -3.0 dB (2%) | -5.5 dB (4%) | -6.2 dB (10%) | -6.1 dB (19%) | -12.6 dB (66%) |
| unet-bg-seed7 | 46.1 | -2.7 dB (2%) | -4.2 dB (3%) | -5.2 dB (11%) | -6.3 dB (31%) | -9.1 dB (53%) |
| unet-bg-seed8 | 91.4 | -2.0 dB (1%) | -4.2 dB (2%) | -5.4 dB (6%) | -5.4 dB (12%) | -15.8 dB (80%) |
| unet-bg-seed9 | 101.9 | -3.2 dB (1%) | -5.6 dB (3%) | -6.4 dB (7%) | -6.8 dB (16%) | -15.9 dB (73%) |
| **deepesd-bg: mean of 10 runs** | 46.0 | -3.4 dB (3%) | -4.6 dB (4%) | -4.7 dB (8%) | -3.1 dB (9%) | +10.3 dB (76%) |
| deepesd-bg-seed0 | 46.3 | -3.6 dB (3%) | -4.7 dB (4%) | -4.8 dB (9%) | -3.2 dB (9%) | +10.2 dB (75%) |
| deepesd-bg-seed1 | 45.4 | -3.8 dB (3%) | -5.0 dB (5%) | -5.0 dB (10%) | -3.5 dB (11%) | +9.9 dB (71%) |
| deepesd-bg-seed2 | 46.1 | -3.6 dB (3%) | -4.8 dB (4%) | -4.9 dB (9%) | -3.2 dB (9%) | +10.2 dB (74%) |
| deepesd-bg-seed3 | 45.8 | -3.1 dB (2%) | -4.2 dB (3%) | -4.2 dB (7%) | -2.7 dB (7%) | +10.6 dB (80%) |
| deepesd-bg-seed4 | 46.2 | -3.4 dB (3%) | -4.5 dB (4%) | -4.7 dB (9%) | -3.1 dB (9%) | +10.4 dB (76%) |
| deepesd-bg-seed5 | 45.8 | -3.6 dB (3%) | -4.7 dB (4%) | -4.8 dB (9%) | -3.2 dB (9%) | +10.2 dB (74%) |
| deepesd-bg-seed6 | 45.1 | -3.2 dB (3%) | -4.2 dB (4%) | -4.4 dB (8%) | -2.9 dB (8%) | +10.4 dB (78%) |
| deepesd-bg-seed7 | 47.2 | -3.2 dB (2%) | -4.4 dB (4%) | -4.6 dB (8%) | -2.8 dB (7%) | +10.7 dB (79%) |
| deepesd-bg-seed8 | 45.0 | -3.3 dB (3%) | -4.4 dB (4%) | -4.7 dB (9%) | -3.2 dB (9%) | +10.2 dB (75%) |
| deepesd-bg-seed9 | 46.9 | -3.5 dB (3%) | -4.7 dB (4%) | -4.7 dB (9%) | -3.1 dB (9%) | +10.4 dB (76%) |
| **unet-bg-draws: mean of 10 runs** | 330.7 | -2.6 dB (0%) | -3.7 dB (0%) | +0.2 dB (0%) | +11.9 dB (17%) | +30.4 dB (82%) |
| unet-bg-draws-seed0 | 332.8 | -2.3 dB (0%) | -3.3 dB (0%) | +0.4 dB (0%) | +12.0 dB (17%) | +30.5 dB (82%) |
| unet-bg-draws-seed1 | 323.5 | -3.0 dB (0%) | -4.1 dB (0%) | -0.1 dB (0%) | +11.6 dB (16%) | +30.1 dB (83%) |
| unet-bg-draws-seed2 | 322.7 | -2.9 dB (0%) | -4.1 dB (0%) | -0.2 dB (0%) | +11.6 dB (16%) | +30.1 dB (83%) |
| unet-bg-draws-seed3 | 331.5 | -2.3 dB (0%) | -3.1 dB (0%) | +0.4 dB (0%) | +12.0 dB (17%) | +30.5 dB (82%) |
| unet-bg-draws-seed4 | 339.5 | -2.1 dB (0%) | -3.5 dB (0%) | +0.5 dB (0%) | +12.3 dB (17%) | +30.8 dB (82%) |
| unet-bg-draws-seed5 | 317.5 | -2.9 dB (0%) | -4.1 dB (0%) | -0.3 dB (0%) | +11.4 dB (16%) | +29.9 dB (83%) |
| unet-bg-draws-seed6 | 338.3 | -2.9 dB (0%) | -4.2 dB (0%) | +0.3 dB (0%) | +12.2 dB (17%) | +30.7 dB (82%) |
| unet-bg-draws-seed7 | 315.5 | -2.6 dB (0%) | -3.3 dB (0%) | +0.0 dB (0%) | +11.3 dB (16%) | +29.9 dB (83%) |
| unet-bg-draws-seed8 | 357.7 | -1.9 dB (0%) | -3.0 dB (0%) | +1.1 dB (0%) | +12.9 dB (18%) | +31.5 dB (81%) |
| unet-bg-draws-seed9 | 327.6 | -3.0 dB (0%) | -4.3 dB (1%) | -0.1 dB (0%) | +11.8 dB (17%) | +30.3 dB (82%) |
| **deepesd-bg-draws: mean of 10 runs** | 338.6 | -3.3 dB (0%) | -3.5 dB (0%) | +0.6 dB (0%) | +12.2 dB (17%) | +30.7 dB (82%) |
| deepesd-bg-draws-seed0 | 338.2 | -3.4 dB (0%) | -3.6 dB (0%) | +0.6 dB (0%) | +12.2 dB (17%) | +30.7 dB (82%) |
| deepesd-bg-draws-seed1 | 333.7 | -3.6 dB (0%) | -3.8 dB (0%) | +0.4 dB (0%) | +12.0 dB (17%) | +30.5 dB (82%) |
| deepesd-bg-draws-seed2 | 334.1 | -3.4 dB (0%) | -3.7 dB (0%) | +0.5 dB (0%) | +12.0 dB (17%) | +30.5 dB (82%) |
| deepesd-bg-draws-seed3 | 343.0 | -2.9 dB (0%) | -3.2 dB (0%) | +0.9 dB (0%) | +12.4 dB (17%) | +30.9 dB (82%) |
| deepesd-bg-draws-seed4 | 337.3 | -3.2 dB (0%) | -3.4 dB (0%) | +0.6 dB (0%) | +12.2 dB (17%) | +30.7 dB (82%) |
| deepesd-bg-draws-seed5 | 337.6 | -3.5 dB (0%) | -3.6 dB (0%) | +0.6 dB (0%) | +12.2 dB (17%) | +30.7 dB (82%) |
| deepesd-bg-draws-seed6 | 343.4 | -3.1 dB (0%) | -3.2 dB (0%) | +0.9 dB (0%) | +12.4 dB (17%) | +30.9 dB (82%) |
| deepesd-bg-draws-seed7 | 341.9 | -3.1 dB (0%) | -3.4 dB (0%) | +0.8 dB (0%) | +12.3 dB (17%) | +30.9 dB (82%) |
| deepesd-bg-draws-seed8 | 339.2 | -3.2 dB (0%) | -3.4 dB (0%) | +0.7 dB (0%) | +12.2 dB (17%) | +30.8 dB (82%) |
| deepesd-bg-draws-seed9 | 337.3 | -3.4 dB (0%) | -3.6 dB (0%) | +0.6 dB (0%) | +12.2 dB (17%) | +30.7 dB (82%) |

The shares are averaged over a model's runs, so a row's shares need not add up to
exactly 100%. The RALSD of each run here equals the one in its `scores.json`.

A row with `-draws` in its name is not a prediction of the day's map. It is one
random draw from each cell's predicted distribution, the cells drawn independently
of each other, so neighbouring cells do not go together as they do in real rain.
The row shows the result: much more variation than the truth at the smallest
scales. The row above it, without `-draws`, is the mean of each distribution. The
RALSD of a `-draws` row is that of the run's first saved map of draws; the
`scores.json` holds the mean over several such maps.

Code at commit `464729ca44cffbcac78722d36f9115fbe53d8579`.
