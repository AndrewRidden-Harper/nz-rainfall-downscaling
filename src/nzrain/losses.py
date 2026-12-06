"""Bernoulli-gamma distribution for daily rainfall: loss, mean and random draws.

The model's picture of one grid cell on one day has two parts:

1. A weighted coin flip (the Bernoulli part): the day is "wet" with probability
   ``p``. Wet means more than ``WET_THRESHOLD`` (1 mm) of rain.
2. If the day is wet, an amount (the gamma part): the rain *above* the threshold
   follows a gamma distribution with shape ``alpha`` and scale ``beta``.

A dry day counts as exactly 0 mm. This follows Baño-Medina et al. (2020), after
Cannon (2008).

Most functions here take the three parameters stacked in one tensor, ``params``,
of shape (B, 3, H, W): B days, then the three maps (p, alpha, beta), then the
grid's H rows and W columns, with 0 < p < 1 and alpha, beta > 0.
`distribution_parameters` makes them from the three unbounded maps that a
network's last layer gives. The training loss, `bernoulli_gamma_loss`, starts
from those unbounded maps themselves.
"""

import torch
import torch.nn.functional as F

# Rain above this many mm in a day counts as a "wet day". 1 mm is the usual
# threshold in climate indices, and it keeps climate-model drizzle out of the gamma.
WET_THRESHOLD = 1.0

# The smallest value a network may give for the gamma distribution's shape and
# scale. Both must be above 0, and the loss takes their logarithms, so a value
# that came out as exactly 0 would stop training.
PARAM_FLOOR = 1e-3


def distribution_parameters(out: torch.Tensor) -> torch.Tensor:
    """Turn three unbounded maps per day into valid Bernoulli-gamma parameters.

    A network's last layer gives any real numbers. The Bernoulli-gamma
    distribution needs a probability and two positive numbers at every cell, and
    its loss takes logarithms of all three. This step makes them valid whatever
    the weights are. Both networks end with it when they have three outputs.

    Parameters
    ----------
    out : torch.Tensor, shape (B, 3, H, W)
        The last layer's output for B days: three maps of any real numbers.

    Returns
    -------
    torch.Tensor, shape (B, 3, H, W)
        Channel 0: the probability of a wet day, between 0 and 1. Channel 1:
        the gamma shape (alpha), positive. Channel 2: the gamma scale (beta),
        in mm, positive.

    Examples
    --------
    >>> distribution_parameters(torch.zeros(1, 3, 1, 1)).flatten()
    tensor([0.5000, 0.6941, 0.6941])
    """
    # The probability of a wet day: the sigmoid squeezes any number into 0 to 1.
    p = torch.sigmoid(out[:, 0])

    # The gamma shape and scale: softplus, log(1 + exp(z)), turns any number
    # into a positive one, and the small floor keeps it away from 0.
    alpha = F.softplus(out[:, 1]) + PARAM_FLOOR
    beta = F.softplus(out[:, 2]) + PARAM_FLOOR

    # Put the three maps back along the channel axis. Shape: (B, 3, H, W).
    return torch.stack([p, alpha, beta], dim=1)


def _mean_nll(
    log_wet: torch.Tensor,
    log_dry: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    rain: torch.Tensor,
    threshold: float,
    eps: float,
) -> torch.Tensor:
    """Average minus the log-likelihood over all days and cells, from its parts.

    Parameters
    ----------
    log_wet : torch.Tensor, shape (B, H, W)
        The logarithm of the probability of a wet day, ``log(p)``.
    log_dry : torch.Tensor, shape (B, H, W)
        The logarithm of the probability of a dry day, ``log(1 - p)``.
    alpha : torch.Tensor, shape (B, H, W)
        Gamma shape, positive.
    beta : torch.Tensor, shape (B, H, W)
        Gamma scale in mm, positive.
    rain : torch.Tensor, shape (B, H, W)
        Rainfall that actually fell, in mm/day.
    threshold : float
        Rain above this (mm) counts as a wet day.
    eps : float
        Small number added to the amount inside its logarithm.

    Returns
    -------
    torch.Tensor, scalar
        Minus the log-likelihood, averaged over all days and cells.

    Notes
    -----
    For one cell and day, with ``y = rain - threshold``:

    - dry day (``rain <= threshold``): ``log L = log(1 - p)``
    - wet day: ``log L = log(p) + log f(y; alpha, beta)``, where the gamma
      log-density is
      ``(alpha - 1) log(y) - alpha log(beta) - log Gamma(alpha) - y / beta``

    Cells and days are treated as independent given the inputs, so their
    log-likelihoods add up. We take the mean, not the sum, so that the value does
    not depend on the batch size.
    """
    # True where the day was wet. Exactly 1.0 mm counts as dry.
    wet = rain > threshold

    # Amount above the threshold. Subtracting moves the gamma's starting point from
    # 0 mm to the threshold, where wet rain begins. Dry days would give a negative
    # number, and log(negative) is "not a number", so clamp them to 0. Their gamma
    # term is thrown away below in any case.
    y = torch.clamp(rain - threshold, min=0.0)

    # Log-likelihood of a wet day: log(p) for "it was wet", plus the gamma
    # log-density of the amount y, written out term by term.
    wet_ll = (
        log_wet  # log of the probability that the day is wet
        + (alpha - 1) * torch.log(y + eps)  # from y^(alpha - 1) in the gamma density
        - alpha * torch.log(beta)  # from the normalising constant beta^alpha
        - torch.lgamma(alpha)  # from the normalising constant Gamma(alpha)
        - y / beta  # from exp(-y / beta): very heavy rain is ever less likely
    )

    # For each cell and day, keep the term that matches what actually happened:
    # the wet-day term, or the log of the probability of a dry day.
    log_likelihood = torch.where(wet, wet_ll, log_dry)

    # Average over all cells and days, and flip the sign, because a loss is minimised.
    return -log_likelihood.mean()


def bernoulli_gamma_nll(
    params: torch.Tensor,
    rain: torch.Tensor,
    threshold: float = WET_THRESHOLD,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute the mean negative log-likelihood of rainfall under stated parameters.

    For each cell and day it asks: how probable did the distribution (p, alpha,
    beta) make the rain that fell? This function scores a distribution whose
    parameters are known, such as one fitted to past years. A network is
    trained with `bernoulli_gamma_loss`, which gives the same number and starts
    from the network's raw outputs.

    Parameters
    ----------
    params : torch.Tensor, shape (B, 3, H, W)
        Wet-day probability ``p``, gamma shape ``alpha`` and gamma scale
        ``beta`` (mm), for every day and grid cell.
    rain : torch.Tensor, shape (B, H, W)
        Rainfall that actually fell, in mm/day.
    threshold : float, default WET_THRESHOLD
        Rain above this (mm) counts as a wet day.
    eps : float, default 1e-6
        Small number added inside logarithms so that log(0) can never occur.

    Returns
    -------
    torch.Tensor, scalar
        Minus the log-likelihood, averaged over all days and cells. Lower is
        better. It can be negative, because wet days contribute a probability
        *density*, which can exceed 1.

    Notes
    -----
    The formula is in `_mean_nll`. Here ``log(p)`` and ``log(1 - p)`` are taken
    of the probability itself, with ``eps`` added. That is exact enough for a
    probability that is not within about 1e-4 of 0 or 1.
    """
    # Force 32-bit floats. A mixed-precision run could hand us 16-bit numbers, which
    # are not accurate enough for the logarithms and the log-gamma function below.
    params, rain = params.float(), rain.float()

    # Split the parameters into their three maps, each of shape (B, H, W).
    p = params[:, 0]  # probability that the day is wet
    alpha = params[:, 1]  # gamma shape: below 1 favours light rain, above 1 gives a hump
    beta = params[:, 2]  # gamma scale in mm: stretches the amounts

    return _mean_nll(torch.log(p + eps), torch.log(1 - p + eps), alpha, beta, rain, threshold, eps)


def bernoulli_gamma_loss(
    out: torch.Tensor,
    rain: torch.Tensor,
    threshold: float = WET_THRESHOLD,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute the training loss of a distribution network from its raw outputs.

    This is the mean negative log-likelihood of the rain that fell, as in
    `bernoulli_gamma_nll`. Minimising it is maximum-likelihood fitting of the
    network's weights.

    Parameters
    ----------
    out : torch.Tensor, shape (B, 3, H, W)
        The network's last layer for B days: three maps of any real numbers, as
        `distribution_parameters` takes them.
    rain : torch.Tensor, shape (B, H, W)
        Rainfall that actually fell, in mm/day.
    threshold : float, default WET_THRESHOLD
        Rain above this (mm) counts as a wet day.
    eps : float, default 1e-6
        Small number added to the amount inside its logarithm.

    Returns
    -------
    torch.Tensor, scalar
        The loss: minus the log-likelihood, averaged over all days and cells.
        Lower is better. It is connected to ``out``, so gradients can be
        computed from it.

    Notes
    -----
    Why the raw outputs. The probability of a wet day is the sigmoid of the
    first output, ``z``. In 32-bit numbers the sigmoid of 20 is exactly 1, and
    the sigmoid of -110 is exactly 0. The logarithm of such a rounded
    probability no longer depends on ``z``: a network that is sure and wrong
    would get no gradient to correct it, and could stay wrong for good. The
    two logarithms are therefore computed from ``z`` directly::

        log(p)     = log(sigmoid(z))  = -log(1 + exp(-z))
        log(1 - p) = log(sigmoid(-z)) = -log(1 + exp(z))

    `torch.nn.functional.logsigmoid` evaluates these without rounding to 0 or
    1 on the way. The gradient with respect to ``z`` is then ``p - 1`` on a
    wet day and ``p`` on a dry day, for any ``z``. This is the same step as
    PyTorch's ``binary_cross_entropy_with_logits``.
    """
    # Force 32-bit floats, as in `bernoulli_gamma_nll`.
    out, rain = out.float(), rain.float()

    # The gamma shape and scale, made positive in the usual way.
    params = distribution_parameters(out)
    alpha, beta = params[:, 1], params[:, 2]

    # The raw wet-or-dry output, and from it the two logarithms.
    z = out[:, 0]
    log_wet = F.logsigmoid(z)  # log(p)
    log_dry = F.logsigmoid(-z)  # log(1 - p)

    return _mean_nll(log_wet, log_dry, alpha, beta, rain, threshold, eps)


def bg_mean(params: torch.Tensor, threshold: float = WET_THRESHOLD) -> torch.Tensor:
    """Compute the expected rainfall, the model's single-value prediction.

    Parameters
    ----------
    params : torch.Tensor, shape (B, 3, H, W)
        Predicted wet-day probability ``p``, gamma shape ``alpha`` and gamma scale
        ``beta`` (mm), for every day and grid cell.
    threshold : float, default WET_THRESHOLD
        Rain above this (mm) counts as a wet day.

    Returns
    -------
    torch.Tensor, shape (B, H, W)
        Expected rainfall in mm/day for every day and grid cell.

    Notes
    -----
    By the law of total expectation, with dry days predicted as exactly 0::

        E[R] = P(dry) * E[R | dry] + P(wet) * E[R | wet]
             = (1 - p) * 0         + p * (threshold + alpha * beta)

    ``alpha * beta`` is the mean of the gamma: the average amount above the
    threshold on a wet day. A map of this average is smoother than any single
    day's rain, because it never shows the dry cells or the rare very heavy falls
    that individual random draws do.

    Examples
    --------
    A cell with a 40% chance of rain, where wet days average 1 + 0.8 * 10 = 9 mm:

    >>> params = torch.tensor([0.4, 0.8, 10.0]).view(1, 3, 1, 1)
    >>> bg_mean(params)
    tensor([[[3.6000]]])
    """
    # Split the model's output into its three maps, each of shape (B, H, W).
    p = params[:, 0]  # probability that the day is wet
    alpha = params[:, 1]  # gamma shape
    beta = params[:, 2]  # gamma scale in mm

    # Average rain on a wet day: the threshold plus the gamma's mean, alpha * beta.
    wet_day_mean = threshold + alpha * beta

    # Weight by the chance of a wet day. Dry days add nothing: they count as 0 mm.
    return p * wet_day_mean


def bg_quantile(
    params: torch.Tensor,
    q: float,
    threshold: float = WET_THRESHOLD,
    steps: int = 40,
) -> torch.Tensor:
    """Compute a quantile of the predicted distribution at every cell.

    The quantile at level ``q`` is the amount of rain that the distribution
    says will not be exceeded with probability ``q``. At 0.5 it is the median;
    at 0.95 it is an amount that is exceeded on one day in twenty.

    Parameters
    ----------
    params : torch.Tensor, shape (B, 3, H, W)
        Predicted wet-day probability ``p``, gamma shape ``alpha`` and gamma scale
        ``beta`` (mm), for every day and grid cell.
    q : float
        The level, between 0 and 1.
    threshold : float, default WET_THRESHOLD
        Rain above this (mm) counts as a wet day.
    steps : int, default 40
        Halvings of the search interval (see Notes). 40 is more than the
        precision of 32-bit numbers can use.

    Returns
    -------
    torch.Tensor, shape (B, H, W)
        The quantile in mm/day: exactly 0 where the chance of a dry day is at
        least ``q``, and otherwise above the threshold.

    Notes
    -----
    The distribution has a lump of probability ``1 - p`` at 0 mm (a dry day).
    If ``q`` is within that lump, the quantile is 0. Otherwise the level lies
    in the wet part, a share ``u = (q - (1 - p)) / p`` of the way through it,
    and the quantile is the threshold plus the gamma's quantile at ``u``.

    PyTorch has no function for a gamma quantile, but it has the gamma's
    cumulative probability (``torch.special.gammainc``), which rises steadily
    with the amount. So the quantile is found by bisection: start with an
    interval that holds it, and halve the interval ``steps`` times, each time
    keeping the half in which the cumulative probability crosses ``u``.

    Examples
    --------
    A cell with a 40% chance of rain. The median is 0, since a dry day is more
    likely than not. The 0.95 quantile is in the wet part:

    >>> params = torch.tensor([0.4, 1.0, 5.0]).view(1, 3, 1, 1)
    >>> bg_quantile(params, 0.5)
    tensor([[[0.]]])
    >>> bg_quantile(params, 0.95)
    tensor([[[11.3972]]])
    """
    # Split the model's output into its three maps, each of shape (B, H, W).
    p = params[:, 0]  # probability that the day is wet
    alpha = params[:, 1]  # gamma shape
    beta = params[:, 2]  # gamma scale in mm

    # The chance of a dry day, and whether the level lies above that lump.
    dry = 1.0 - p
    in_wet_part = q > dry

    # The share of the wet part that lies below the level: between 0 and 1.
    # Where the level is in the dry lump the value is not used; clamping keeps
    # it a valid probability there too. The upper limit is the largest 32-bit
    # number below 1.
    u = ((q - dry) / p).clamp(min=0.0, max=1.0 - 6e-8)

    # The search works on the amount divided by the scale, `x`, for which the
    # cumulative probability is gammainc(alpha, x). Start the interval at
    # [0, hi], with `hi` well above the gamma's mean (alpha) for its spread.
    lo = torch.zeros_like(alpha)
    hi = alpha + 10.0 * alpha.sqrt() + 20.0

    # Make sure the interval holds the quantile: double `hi` wherever the
    # cumulative probability there is still below `u`.
    for _ in range(20):
        hi = torch.where(torch.special.gammainc(alpha, hi) < u, 2.0 * hi, hi)

    # Bisection: look at the middle of the interval. If the cumulative
    # probability there is below `u`, the quantile is in the upper half;
    # otherwise it is in the lower half.
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        below = torch.special.gammainc(alpha, mid) < u
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)

    # The amount above the threshold: the middle of the final interval, back in mm.
    amount = beta * 0.5 * (lo + hi)

    # Wet part: the threshold plus that amount. Dry lump: exactly 0.
    return torch.where(in_wet_part, threshold + amount, torch.zeros_like(amount))


def bg_sample(
    params: torch.Tensor,
    n: int,
    generator: torch.Generator,
    threshold: float = WET_THRESHOLD,
) -> torch.Tensor:
    """Draw random rainfall fields from the predicted distribution.

    Each draw follows the two-part recipe: flip the wet-or-dry coin, and if it
    comes up wet, draw an amount from the gamma and add the threshold.

    Parameters
    ----------
    params : torch.Tensor, shape (B, 3, H, W)
        Predicted wet-day probability ``p``, gamma shape ``alpha`` and gamma scale
        ``beta`` (mm), for every day and grid cell.
    n : int
        Number of draws to make for every day and grid cell.
    generator : torch.Generator
        Source of randomness. The same seed gives the same draws, which makes
        results reproducible. It must live on the same device as ``params``.
    threshold : float, default WET_THRESHOLD
        Rain above this (mm) counts as a wet day.

    Returns
    -------
    torch.Tensor, shape (n, B, H, W)
        Rainfall draws in mm/day. Dry draws are exactly 0; wet draws are above
        the threshold.

    Notes
    -----
    Every grid cell is drawn independently of its neighbours. Each cell's own
    distribution is respected, but a map of draws looks speckled: real rain comes
    in connected bands, and nothing here makes neighbouring cells rain together.
    """
    # Split the model's output into its three maps, each of shape (B, H, W).
    p = params[:, 0]  # probability that the day is wet
    alpha = params[:, 1]  # gamma shape
    beta = params[:, 2]  # gamma scale in mm

    # Shape of the result: n draws for each of the (B, H, W) days and cells.
    shape = (n, *p.shape)

    # The coin flip. A uniform random number in [0, 1) is below p with probability p,
    # so `wet` is True with exactly the predicted chance of a wet day.
    wet = torch.rand(shape, generator=generator, device=p.device) < p

    # PyTorch's gamma sampler cannot take a generator; it only uses PyTorch's global
    # random state. So draw one seed from our generator...
    seed = int(torch.randint(2**62, (1,), generator=generator, device=p.device).item())

    # ...list the graphics card's random state for saving, if we are on the card...
    devices = [p.device] if p.device.type == "cuda" else []

    # ...and inside this block, work on a temporary copy of the global random state.
    # Leaving the block restores the original, so the rest of the program is untouched.
    with torch.random.fork_rng(devices=devices):
        # Seed the temporary state, so the gamma draws are reproducible.
        torch.manual_seed(seed)

        # Draw n amounts above the threshold for every cell. PyTorch's Gamma takes
        # a rate, which is 1 / scale.
        amount = torch.distributions.Gamma(alpha, rate=1 / beta).sample((n,))

    # Wet draws get the threshold plus the gamma amount; dry draws are exactly 0.
    return torch.where(wet, threshold + amount, torch.zeros_like(amount))
