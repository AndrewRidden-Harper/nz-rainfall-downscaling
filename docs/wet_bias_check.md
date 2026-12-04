# Where the networks' wet bias comes from

A network trained on squared error can output negative numbers. Predictions are
made by setting those to 0, which can only raise the mean. The table shows, for
each run, the mean of the raw outputs and the mean after negative outputs are set
to 0, on the early-stopping years (1979 to 1980). The true mean rainfall of those
years is 3.318 mm/day. Produced by `scripts/wet_bias_check.py`.

| Run | Raw mean | Raw bias | Share negative | Mean after setting to 0 | Bias after | Added by setting to 0 |
|---|---|---|---|---|---|---|
| deepesd-mse-seed0 | 3.342 | +0.024 | 20.1% | 3.508 | +0.190 | +0.166 |
| deepesd-mse-seed1 | 3.282 | -0.036 | 21.3% | 3.463 | +0.145 | +0.181 |
| deepesd-mse-seed2 | 3.270 | -0.048 | 20.9% | 3.450 | +0.132 | +0.180 |
| deepesd-mse-seed3 | 3.300 | -0.018 | 20.9% | 3.475 | +0.157 | +0.175 |
| deepesd-mse-seed4 | 3.384 | +0.066 | 20.5% | 3.553 | +0.235 | +0.169 |
| deepesd-mse-seed5 | 3.365 | +0.047 | 20.4% | 3.535 | +0.217 | +0.170 |
| deepesd-mse-seed6 | 3.227 | -0.091 | 22.2% | 3.410 | +0.092 | +0.183 |
| deepesd-mse-seed7 | 3.313 | -0.005 | 21.0% | 3.494 | +0.176 | +0.180 |
| deepesd-mse-seed8 | 3.391 | +0.073 | 21.0% | 3.575 | +0.257 | +0.184 |
| deepesd-mse-seed9 | 3.377 | +0.059 | 20.6% | 3.556 | +0.238 | +0.179 |
| Mean of 10 runs | 3.325 | +0.007 | 20.9% | 3.502 | +0.184 | +0.177 |

Means and biases are in mm/day, over all days and all cells of the domain. A bias
is the mean minus the true mean.

Code at commit `2823f398ffd6568d046ffac817356d3ee9e71ef0`.
