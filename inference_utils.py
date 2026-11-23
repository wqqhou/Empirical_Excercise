"""Scalar Student-t inference without an optional SciPy dependency.

The two-sided tail is I_x(df/2, 1/2), with x = df/(df + t**2).
The regularized incomplete beta uses the continued fraction and symmetry
relation in NIST DLMF 8.17.4 and 8.17.22--23:
https://dlmf.nist.gov/8.17
"""

import math


def _beta_fraction(a, b, x):
    """Evaluate the incomplete-beta continued fraction by modified Lentz."""
    tiny = 1e-300

    def nonzero(value):
        return value if abs(value) >= tiny else math.copysign(tiny, value)

    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 / nonzero(1.0 - qab * x / qap)
    result = d
    for m in range(1, 10001):
        twice_m = 2.0 * m
        numerator = m * (b - m) * x / ((qam + twice_m) * (a + twice_m))
        d = 1.0 / nonzero(1.0 + numerator * d)
        c = nonzero(1.0 + numerator / c)
        result *= d * c
        numerator = -(a + m) * (qab + m) * x / ((a + twice_m) * (qap + twice_m))
        d = 1.0 / nonzero(1.0 + numerator * d)
        c = nonzero(1.0 + numerator / c)
        change = d * c
        result *= change
        if abs(change - 1.0) <= 3e-14:
            return result
    raise ArithmeticError("Incomplete-beta continued fraction did not converge.")


def _regularized_beta(a, b, log_x, log_one_minus_x):
    """Evaluate I_x(a,b), retaining stable logarithms for extreme tail inputs."""
    x = math.exp(log_x)
    log_prefactor = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * log_x + b * log_one_minus_x)
    prefactor = math.exp(log_prefactor)
    if x < (a + 1.0) / (a + b + 2.0):
        result = prefactor * _beta_fraction(a, b, x) / a
    else:
        complement = math.exp(log_one_minus_x)
        result = 1.0 - prefactor * _beta_fraction(b, a, complement) / b
    return min(1.0, max(0.0, result))


def _validate_df(df):
    df = float(df)
    if not math.isfinite(df) or df <= 0:
        raise ValueError("Student-t degrees of freedom must be finite and positive.")
    return df


def student_t_pvalue(t_stat, df):
    """Return P(|T_df| >= |t_stat|); NaN statistics propagate as NaN.

    This evaluates the tail directly rather than subtracting a CDF near one.
    Logarithmic input arithmetic avoids squaring huge statistics and preserves
    representable small tails. Infinite statistics have zero two-sided p-value.
    """
    df = _validate_df(df)
    magnitude = abs(float(t_stat))
    if math.isnan(magnitude):
        return math.nan
    if magnitude == 0:
        return 1.0
    if math.isinf(magnitude):
        return 0.0

    log_ratio_squared = 2.0 * math.log(magnitude) - math.log(df)
    if log_ratio_squared <= 0:
        log_denominator = math.log1p(math.exp(log_ratio_squared))
        log_x = -log_denominator
        log_one_minus_x = log_ratio_squared - log_denominator
    else:
        log_denominator = math.log1p(math.exp(-log_ratio_squared))
        log_x = -log_ratio_squared - log_denominator
        log_one_minus_x = -log_denominator
    return _regularized_beta(df / 2.0, 0.5, log_x, log_one_minus_x)


def student_t_critical(df, alpha=0.05):
    """Return the positive critical value for a two-sided level-alpha test."""
    df = _validate_df(df)
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one.")
    low, high = 0.0, 1.0
    while student_t_pvalue(high, df) > alpha:
        high *= 2.0
        if math.isinf(high):
            raise OverflowError("The requested Student-t critical value exceeds float range.")
    for _ in range(200):
        middle = low + (high - low) / 2.0
        if student_t_pvalue(middle, df) > alpha:
            low = middle
        else:
            high = middle
        if high - low <= 1e-13 * max(1e-300, middle):
            return low + (high - low) / 2.0
    raise ArithmeticError("Student-t critical-value bisection did not converge.")
