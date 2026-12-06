# Where the networks' wet bias comes from

A network trained on squared error can output negative numbers. Predictions are
made by setting those to 0, which can only raise the mean. The table shows, for
each run, the mean of the raw outputs and the mean after negative outputs are set
to 0, on the early-stopping years (1979 to 1980). The true mean rainfall of those
years is 3.318 mm/day. Produced by `scripts/wet_bias_check.py`.

A run with `bg` in its name predicts a Bernoulli-gamma distribution at every cell.
Its "raw output" here is the mean of each distribution, which cannot be negative,
so nothing is set to 0 and nothing is added. Such a distribution counts an amount
of 1 mm or less as no rain, so its mean leaves that rain out. Of the true mean,
0.143 mm/day falls in amounts of 1 mm or less: a `bg` run whose distributions
were exactly right for larger amounts would still have a bias of that size, with a
minus sign.

| Run | Raw mean | Raw bias | Share negative | Mean after setting to 0 | Bias after | Added by setting to 0 |
|---|---|---|---|---|---|---|
| deepesd-bg-seed0 | 3.100 | -0.218 | 0.0% | 3.100 | -0.218 | +0.000 |
| deepesd-bg-seed1 | 2.995 | -0.323 | 0.0% | 2.995 | -0.323 | +0.000 |
| deepesd-bg-seed2 | 3.016 | -0.302 | 0.0% | 3.016 | -0.302 | +0.000 |
| deepesd-bg-seed3 | 3.197 | -0.121 | 0.0% | 3.197 | -0.121 | +0.000 |
| deepesd-bg-seed4 | 3.113 | -0.205 | 0.0% | 3.113 | -0.205 | +0.000 |
| deepesd-bg-seed5 | 3.090 | -0.228 | 0.0% | 3.090 | -0.228 | +0.000 |
| deepesd-bg-seed6 | 3.177 | -0.141 | 0.0% | 3.177 | -0.141 | +0.000 |
| deepesd-bg-seed7 | 3.202 | -0.116 | 0.0% | 3.202 | -0.116 | +0.000 |
| deepesd-bg-seed8 | 3.118 | -0.200 | 0.0% | 3.118 | -0.200 | +0.000 |
| deepesd-bg-seed9 | 3.105 | -0.213 | 0.0% | 3.105 | -0.213 | +0.000 |
| **deepesd-bg: mean of 10 runs** | 3.111 | -0.207 | 0.0% | 3.111 | -0.207 | +0.000 |
| deepesd-mse-p15-seed0 | 3.238 | -0.080 | 22.1% | 3.421 | +0.103 | +0.183 |
| deepesd-mse-p15-seed1 | 3.227 | -0.091 | 22.8% | 3.417 | +0.099 | +0.190 |
| deepesd-mse-p15-seed2 | 3.266 | -0.052 | 23.3% | 3.461 | +0.143 | +0.195 |
| deepesd-mse-p15-seed3 | 3.195 | -0.123 | 21.5% | 3.365 | +0.047 | +0.170 |
| deepesd-mse-p15-seed4 | 3.261 | -0.057 | 21.7% | 3.441 | +0.123 | +0.180 |
| deepesd-mse-p15-seed5 | 3.324 | +0.006 | 22.6% | 3.518 | +0.200 | +0.194 |
| deepesd-mse-p15-seed6 | 3.314 | -0.004 | 22.4% | 3.505 | +0.187 | +0.191 |
| deepesd-mse-p15-seed7 | 3.336 | +0.018 | 22.5% | 3.531 | +0.213 | +0.195 |
| deepesd-mse-p15-seed8 | 3.358 | +0.040 | 21.2% | 3.535 | +0.217 | +0.177 |
| deepesd-mse-p15-seed9 | 3.345 | +0.027 | 21.8% | 3.527 | +0.209 | +0.182 |
| **deepesd-mse-p15: mean of 10 runs** | 3.286 | -0.032 | 22.2% | 3.472 | +0.154 | +0.186 |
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
| **deepesd-mse: mean of 10 runs** | 3.325 | +0.007 | 20.9% | 3.502 | +0.184 | +0.177 |
| unet-bg-seed0 | 3.197 | -0.121 | 0.0% | 3.197 | -0.121 | +0.000 |
| unet-bg-seed1 | 2.960 | -0.358 | 0.0% | 2.960 | -0.358 | +0.000 |
| unet-bg-seed2 | 3.018 | -0.300 | 0.0% | 3.018 | -0.300 | +0.000 |
| unet-bg-seed3 | 3.076 | -0.242 | 0.0% | 3.076 | -0.242 | +0.000 |
| unet-bg-seed4 | 3.164 | -0.154 | 0.0% | 3.164 | -0.154 | +0.000 |
| unet-bg-seed5 | 3.041 | -0.277 | 0.0% | 3.041 | -0.277 | +0.000 |
| unet-bg-seed6 | 3.185 | -0.133 | 0.0% | 3.185 | -0.133 | +0.000 |
| unet-bg-seed7 | 3.003 | -0.315 | 0.0% | 3.003 | -0.315 | +0.000 |
| unet-bg-seed8 | 3.331 | +0.013 | 0.0% | 3.331 | +0.013 | +0.000 |
| unet-bg-seed9 | 2.934 | -0.384 | 0.0% | 2.934 | -0.384 | +0.000 |
| **unet-bg: mean of 10 runs** | 3.091 | -0.227 | 0.0% | 3.091 | -0.227 | +0.000 |
| unet-mse-seed0 | 3.242 | -0.076 | 0.1% | 3.242 | -0.076 | +0.000 |
| unet-mse-seed1 | 3.247 | -0.071 | 0.0% | 3.247 | -0.071 | +0.000 |
| unet-mse-seed2 | 3.288 | -0.030 | 1.5% | 3.289 | -0.029 | +0.001 |
| unet-mse-seed3 | 3.083 | -0.235 | 0.0% | 3.083 | -0.235 | +0.000 |
| unet-mse-seed4 | 3.343 | +0.025 | 0.0% | 3.343 | +0.025 | +0.000 |
| unet-mse-seed5 | 3.251 | -0.067 | 0.0% | 3.251 | -0.067 | +0.000 |
| unet-mse-seed6 | 3.146 | -0.172 | 0.3% | 3.146 | -0.172 | +0.000 |
| unet-mse-seed7 | 3.341 | +0.023 | 0.0% | 3.341 | +0.023 | +0.000 |
| unet-mse-seed8 | 3.345 | +0.027 | 0.0% | 3.345 | +0.027 | +0.000 |
| unet-mse-seed9 | 3.179 | -0.139 | 0.0% | 3.179 | -0.139 | +0.000 |
| **unet-mse: mean of 10 runs** | 3.247 | -0.071 | 0.2% | 3.247 | -0.071 | +0.000 |

Means and biases are in mm/day, over all days and all cells of the domain. A bias
is the mean minus the true mean.

Code at commit `c98fe061d65600c5832b7fb5f387879a5c0bbc64`.
