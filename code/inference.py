"""Binomial calibration and inference for conditional and repeated-learning trials."""
import numpy as np
from scipy.stats import beta, binom, binomtest, t, ttest_1samp


def threshold_rank(n, alpha=.01, error=.05, states=4):
    """One-based order statistic for a conditional finite-grid tolerance bound."""
    rank = int(binom.ppf(1-error/states, n, 1-alpha)) + 1
    if rank > n:
        raise ValueError(f"{n} calibration samples cannot support the stated bound")
    return rank


def quantile_interval(values, probability=.99, error=.05):
    """Pointwise distribution-free order-statistic interval for a continuous quantile."""
    a = np.asarray(values, dtype=float)
    n = len(a)
    lower = int(binom.ppf(error / 2, n, probability))
    upper = int(binom.ppf(1 - error / 2, n, probability)) + 1
    ranks = [r - 1 for r in (lower, upper) if 1 <= r <= n]
    ordered = np.partition(a, ranks) if ranks else a
    return (float(ordered[lower - 1]) if lower >= 1 else None,
            float(ordered[upper - 1]) if upper <= n else None)


def interval(hits, n, error=.05):
    if not 0 <= hits <= n or n <= 0:
        raise ValueError("Invalid binomial count")
    lo = 0.0 if hits == 0 else float(beta.ppf(error/2, hits, n-hits+1))
    hi = 1.0 if hits == n else float(beta.ppf(1-error/2, hits+1, n-hits))
    return lo, hi


def upper(hits, n, error=.05):
    return 1.0 if hits == n else float(beta.ppf(1-error, hits+1, n-hits))


def paired(counts, error=.05):
    n00, n01, n10, n11 = map(int, counts)
    n = n00+n01+n10+n11
    if n <= 0 or min(counts) < 0:
        raise ValueError("Invalid paired counts")
    lo10, hi10 = interval(n10, n, error/2)
    lo01, hi01 = interval(n01, n, error/2)
    discordant = n01+n10
    return dict(difference=(n10-n01)/n, paired_low=max(-1., lo10-hi01),
                paired_high=min(1., hi10-lo01),
                mcnemar_p=1. if discordant == 0 else float(binomtest(n10, discordant, .5).pvalue))


def outer_interval(values, limits=None):
    """Approximate t interval across independent learning records."""
    a = np.asarray(values, float)
    n = len(a)
    mean = float(a.mean())
    if n < 2:
        return dict(records=n, mean=mean, sd=None, low=None, high=None)
    sd = float(a.std(ddof=1))
    half = float(t.ppf(.975, n-1)*sd/np.sqrt(n))
    lo, hi = mean-half, mean+half
    if limits is not None:
        lo, hi = max(limits[0], lo), min(limits[1], hi)
    return dict(records=n, mean=mean, sd=sd, low=lo, high=hi)


def outer_pvalue(differences):
    a = np.asarray(differences, float)
    if len(a)<2 or np.std(a, ddof=1)==0:
        # Do not invent a p-value for a degenerate between-record variance.
        return None
    return float(ttest_1samp(a, 0).pvalue)


def holm(pvalues):
    """Holm adjustment over an explicitly specified family."""
    pairs = [(i,1.0 if p is None else p) for i,p in enumerate(pvalues)]
    pairs.sort(key=lambda x:x[1])
    out = [None]*len(pvalues)
    running = 0.
    for rank,(i,p) in enumerate(pairs):
        running = max(running, (len(pairs)-rank)*p)
        out[i] = min(1., running)
    return out
