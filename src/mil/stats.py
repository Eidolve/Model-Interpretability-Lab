"""Statistics for behavioural experiments, in the standard library only."""

import math
import random
from statistics import NormalDist

_normal = NormalDist()


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def rate_interval(successes, n, level=0.95):
    """Wilson interval for a proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    z = _normal.inv_cdf(0.5 + level / 2)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap(values, statistic=mean, draws=2000, level=0.95, seed=0):
    """Percentile interval for a statistic of independent values."""
    values = list(values)
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    samples = sorted(statistic([values[rng.randrange(n)] for _ in range(n)]) for _ in range(draws))
    low = samples[int((0.5 - level / 2) * draws)]
    high = samples[min(draws - 1, int((0.5 + level / 2) * draws))]
    return (low, high)


def paired_difference(a, b, draws=2000, level=0.95, seed=0):
    """Mean of ``a - b`` over matched units, with a bootstrap interval over the units."""
    differences = [x - y for x, y in zip(a, b)]
    low, high = bootstrap(differences, mean, draws, level, seed)
    return {"difference": mean(differences), "low": low, "high": high, "units": len(differences)}


def sensitivity(hits, signals, false_alarms, noises):
    """Signal-detection analysis: ``d_prime`` separates the two kinds of trial, ``bias`` is the overall leaning.

    Rates are moved off 0 and 1 by the log-linear correction (add 0.5 to each
    count and 1 to each total), applied with the smaller of the two totals for
    both rates, so equal raw rates always give ``d_prime`` 0.
    """
    hit, false = hits / signals, false_alarms / noises
    m = min(signals, noises)
    z_hit = _normal.inv_cdf((hit * m + 0.5) / (m + 1))
    z_false = _normal.inv_cdf((false * m + 0.5) / (m + 1))
    return {"hit_rate": hit, "false_alarm_rate": false, "d_prime": z_hit - z_false, "bias": -(z_hit + z_false) / 2}


def auc(scores, labels):
    """Probability that a positive example scores above a negative one (ties count half)."""
    positives = [s for s, y in zip(scores, labels) if y]
    negatives = [s for s, y in zip(scores, labels) if not y]
    if not positives or not negatives:
        return float("nan")
    order = sorted([(s, 1) for s in positives] + [(s, 0) for s in negatives])
    rank_sum, i = 0.0, 0
    while i < len(order):
        j = i
        while j < len(order) and order[j][0] == order[i][0]:
            j += 1
        rank_sum += sum(1 for k in range(i, j) if order[k][1]) * (i + j + 1) / 2
        i = j
    return (rank_sum - len(positives) * (len(positives) + 1) / 2) / (len(positives) * len(negatives))


def logistic(x, y, steps=50):
    """One-variable logistic fit ``P(y=1) = 1 / (1 + exp(-(a + b x)))`` by Newton's method.

    Returns the coefficients and ``midpoint``, the ``x`` at which the fitted
    probability is one half.
    """
    a = b = 0.0
    for _ in range(steps):
        g0 = g1 = h00 = h01 = h11 = 0.0
        for xi, yi in zip(x, y):
            p = 1 / (1 + math.exp(-max(-30.0, min(30.0, a + b * xi))))
            g0 += yi - p
            g1 += (yi - p) * xi
            w = p * (1 - p)
            h00 += w
            h01 += w * xi
            h11 += w * xi * xi
        h00 += 1e-6
        h11 += 1e-6
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-12:
            break
        da, db = (h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det
        a, b = a + da, b + db
        if abs(da) + abs(db) < 1e-9:
            break
    return {"intercept": a, "slope": b, "midpoint": -a / b if abs(b) > 1e-12 else float("nan")}
