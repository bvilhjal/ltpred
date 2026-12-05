"""Reproduce the two illustrative families in the LTpred methods talk."""

import numpy as np
from scipy.stats import norm


NAMES = ("Anna", "Liv")
PROBAND_AGE = 50
MOTHER_AGES = (40, 70)
CURVE_AGES = np.array([0, 40, 50, 70, 90])
CURVE = np.array([0.0, 0.02, 0.05, 0.10, 0.12])
H2 = 0.50


def exact_moments():
    """Conditional means and variances given one or two exact onset pins."""
    own = norm.isf(np.interp(PROBAND_AGE, CURVE_AGES, CURVE))
    mothers = norm.isf(np.interp(MOTHER_AGES, CURVE_AGES, CURVE))
    relative_covariance = H2 / 2
    observation_covariance = [[1.0, relative_covariance], [relative_covariance, 1.0]]
    target_covariance = [H2, relative_covariance]
    weights = np.linalg.solve(observation_covariance, target_covariance)
    own_mean = H2 * own
    family_mean = weights[0] * own + weights[1] * mothers
    own_var = H2 - H2**2
    family_var = H2 - weights @ target_covariance
    return (np.full(len(NAMES), own_mean), family_mean), (
        np.full(len(NAMES), own_var), np.full(len(NAMES), family_var)
    )


def package_moments():
    """Build the same families twice, with and without the mothers' rows."""
    from ltpred import estimate_liability, families_from_columns, thresholds_from_cip

    families = np.repeat(NAMES, 2)
    roles = np.array(["o", "m", "o", "m"])
    pids = np.array(["Anna", "Anna-mother", "Liv", "Liv-mother"])
    ages = [PROBAND_AGE, MOTHER_AGES[0], PROBAND_AGE, MOTHER_AGES[1]]
    lower, upper, _, _ = thresholds_from_cip(
        [1, 1, 1, 1], ages, CURVE_AGES, CURVE, k_pop=CURVE[-1], case_mode="pin"
    )

    def score(rows):
        data = families_from_columns(
            families[rows], roles[rows], lower[rows], upper[rows], pid=pids[rows]
        )
        result = estimate_liability(data, h2=H2)
        np.testing.assert_array_equal(result.pids, NAMES)
        return result.genetic, result.var["genetic"]

    own_mean, own_var = score(roles == "o")
    family_mean, family_var = score(slice(None))
    return (own_mean, family_mean), (own_var, family_var)


if __name__ == "__main__":
    means, variances = package_moments()
    np.testing.assert_allclose((means, variances), exact_moments(), rtol=0, atol=1e-12)
    own, family = means
    print("Proband  ADuLT   LT-FH++")
    for name, proband_score, family_score in zip(NAMES, own, family):
        print(f"{name:<8s} {proband_score:.3f}   {family_score:.3f}")
