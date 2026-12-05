"""Reproduce the two illustrative families in the LTpred methods talk."""

import numpy as np
from scipy.stats import norm


NAMES = ("Anna", "Liv")
PROBAND_AGE = 50
MOTHER_AGES = (40, 70)
CURVE_AGES = np.array([0, 40, 50, 70, 90])
CURVE = np.array([0.0, 0.02, 0.05, 0.10, 0.12])
H2 = 0.50


def exact_scores():
    """Condition the additive genetic target on one or two exact onset pins."""
    own = norm.isf(np.interp(PROBAND_AGE, CURVE_AGES, CURVE))
    mothers = norm.isf(np.interp(MOTHER_AGES, CURVE_AGES, CURVE))
    relative_covariance = H2 / 2
    observation_covariance = [[1.0, relative_covariance], [relative_covariance, 1.0]]
    target_covariance = [H2, relative_covariance]
    weights = np.linalg.solve(observation_covariance, target_covariance)
    return np.full(len(NAMES), H2 * own), weights[0] * own + weights[1] * mothers


def package_scores():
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
        return result.genetic

    return score(roles == "o"), score(slice(None))


if __name__ == "__main__":
    own, family = package_scores()
    np.testing.assert_allclose((own, family), exact_scores(), rtol=0, atol=1e-12)
    print("Proband  ADuLT   LT-FH++")
    for name, proband_score, family_score in zip(NAMES, own, family):
        print(f"{name:<8s} {proband_score:.3f}   {family_score:.3f}")
