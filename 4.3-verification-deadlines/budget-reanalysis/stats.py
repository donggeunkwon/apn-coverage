from fractions import Fraction
from math import comb, copysign, sqrt

from scipy.optimize import brentq
from scipy.stats import beta, norm

Z = float(norm.ppf(0.975))


def mcnemar_exact(b, c):
    m, k = b + c, min(b, c)
    if m == 0:
        return 1.0, 1.0
    tail = Fraction(sum(comb(m, i) for i in range(k + 1)), 2 ** m)
    point = Fraction(comb(m, k), 2 ** m)
    exact = min(Fraction(1), 2 * tail)
    mid = min(Fraction(1), 2 * (tail - point / 2))
    return float(exact), float(mid)


def clopper_pearson(k, n, alpha=0.05):
    lo = float(beta.ppf(alpha / 2, k, n - k + 1)) if k > 0 else 0.0
    hi = float(beta.ppf(1 - alpha / 2, k + 1, n - k)) if k < n else 1.0
    return lo, hi


def wilson(x, n, z=Z):
    p = x / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def newcombe_paired(a, b, c, d, adjusted=True):
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    num = a * d - b * c
    if adjusted and num > 0:
        num = max(num - n / 2, 0)
    phi = num / sqrt(den) if den else 0.0
    lower = p1 - p2 - sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    upper = p1 - p2 + sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return lower, upper


def newcombe_unpaired(x1, n1, x2, n2):
    p1, p2 = x1 / n1, x2 / n2
    l1, u1 = wilson(x1, n1)
    l2, u2 = wilson(x2, n2)
    return (p1 - p2 - sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2),
            p1 - p2 + sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


def tango(b, c, n, z=Z):
    def score(delta):
        a_ = 2 * n
        b_ = -b - c + (2 * n - b + c) * delta
        c_ = -c * delta * (1 - delta)
        p21 = (sqrt(max(0.0, b_ * b_ - 4 * a_ * c_)) - b_) / (2 * a_)
        var = n * (2 * p21 + delta * (1 - delta))
        numerator = b - c - n * delta
        if var <= 0:
            return copysign(1e300, numerator) if numerator else 0.0
        return numerator / sqrt(var)

    est, eps = (b - c) / n, 1e-12
    lo = -1.0 if score(-1 + eps) <= z else brentq(lambda d: score(d) - z, -1 + eps, est)
    hi = 1.0 if score(1 - eps) >= -z else brentq(lambda d: score(d) + z, est, 1 - eps)
    return lo, hi


def r3_conservative(strata):
    alpha = 0.05 / (2 * len(strata))
    lows, highs = [], []
    for b, c, n in strata:
        pl, ph = clopper_pearson(b, n, alpha)
        nl, nh = clopper_pearson(c, n, alpha)
        lows.append(pl - nh)
        highs.append(ph - nl)
    return sum(lows) / len(lows), sum(highs) / len(highs)
