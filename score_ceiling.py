"""Finite-horizon power ceiling for a rule that sees only binary scores.

Run with Python 3.11 or later. The CSV goes to standard output.
All comparisons and probabilities use integers until the final rounding.
"""

import csv
import sys


HORIZONS = (3744, 20000)
EPSILON_DEN = 100  # epsilon = 1/100
ALPHA_DEN = 200    # alpha = 1/200
RELEASE_SIZE = 566


def binomial_weights(n, a, b):
    """Success count weights for Binomial(n, a/b), scaled by b**n."""
    if not (0 <= a < b and n >= 0):
        raise ValueError("Expected n >= 0 and 0 <= a < b")
    weight = (b - a) ** n
    yield weight
    for j in range(n):
        # w(j+1) / w(j) = (n-j) a / ((j+1) (b-a)) for positive weights.
        weight, remainder = divmod(weight * (n - j) * a, (j + 1) * (b - a))
        assert remainder == 0
        yield weight


def boundary(n):
    """Return c and the numerator and denominator of the randomization gamma."""
    # A decision by draw n is an event on n scores, padding after any stop.
    # Its probability is continuous in the Bernoulli parameter. Thus a level
    # guarantee for all p > epsilon extends to p = epsilon by taking a limit.
    scale = EPSILON_DEN**n
    below = 0
    for c, mass in enumerate(binomial_weights(n, 1, EPSILON_DEN)):
        if ALPHA_DEN * (below + mass) >= scale:
            numerator = scale - ALPHA_DEN * below
            denominator = ALPHA_DEN * mass
            assert 0 < numerator <= denominator
            return c, numerator, denominator
        below += mass
    raise ArithmeticError("Failed to locate the critical count")


def ceiling(n, k, critical):
    """Return an exact numerator and denominator for the power ceiling."""
    if k * EPSILON_DEN >= RELEASE_SIZE:
        # Here q itself is a null law, or its limiting boundary value.
        # The lower-tail cutoff in the CSV is only a reference for these rows.
        return 1, ALPHA_DEN
    # For q < epsilon the likelihood ratio decreases with the number of ones.
    # Neyman-Pearson gives full weight to counts below c and gamma at c.
    c, gamma_num, gamma_den = critical
    weights = binomial_weights(n, k, RELEASE_SIZE)
    below = sum(next(weights) for _ in range(c))
    at_c = next(weights)
    num = below * gamma_den + at_c * gamma_num
    den = RELEASE_SIZE**n * gamma_den
    assert den <= ALPHA_DEN * num and num <= den
    return num, den


def rounded(num, den, places=15):
    """Round a nonnegative ratio to a fixed number of decimals, ties up."""
    scale = 10**places
    value, remainder = divmod(num * scale, den)
    value += 2 * remainder >= den
    integer, fraction = divmod(value, scale)
    return f"{integer}.{fraction:0{places}d}"


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("H", "k", "c", "gamma", "ceiling_percent"))
    for n in HORIZONS:
        critical = boundary(n)
        c, gamma_num, gamma_den = critical
        gamma = rounded(gamma_num, gamma_den)
        for k in range(9):
            num, den = ceiling(n, k, critical)
            writer.writerow((n, k, c, gamma, rounded(100 * num, den)))


if __name__ == "__main__":
    main()
