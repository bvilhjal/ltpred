import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr, ndtri

from ltpred.tetrachoric import (_bvn_cdf, tetrachoric, tetrachoric_matrix,
                                tetrachoric_table)


class TestBvnCdf:
    def test_limits_and_marginal_bound(self):
        assert _bvn_cdf(1.0, 0.3, 1.0) == pytest.approx(0.6179, abs=5e-4)
        assert _bvn_cdf(-np.inf, 0.0, 0.5) == 0.0
        assert _bvn_cdf(1.0, -0.5, -1.0) == pytest.approx(0.1499, abs=5e-5)
        assert _bvn_cdf(0.5, 0.5, 0.9) <= 0.6915

    def test_independent_is_product(self):
        value = _bvn_cdf(0.5, -0.3, 0.0)
        assert value == pytest.approx(float(ndtr(0.5) * ndtr(-0.3)), abs=1e-10)


class TestMleRecovery:
    @pytest.mark.parametrize("both_cases", [17, 25, 30, 37, 43])
    def test_recovers_rho_across_range(self, both_cases):
        # With both thresholds zero, P(++) = 1/4 + asin(rho) / (2*pi).
        p = both_cases / 100.0
        rho = np.sin(2.0 * np.pi * (p - 0.25))
        discordant = 50 - both_cases
        result = tetrachoric_table(both_cases, discordant, discordant, both_cases)
        assert result.rho == pytest.approx(rho, abs=2e-12)
        # At the fitted cell probabilities the observed information is the
        # sum of n*(p')**2/p_cell. All four slopes have the same magnitude.
        slope = 1.0 / (2.0 * np.pi * np.sqrt(1.0 - rho**2))
        se = np.sqrt(p * (0.5 - p) / 100.0) / slope
        assert result.se == pytest.approx(se, rel=2e-10)

    def test_skewed_marginals(self):
        a, b, c, d = (580, 20, 5200, 2200)
        n = a + b + c + d
        t1, t2 = -ndtri((a + b) / n), -ndtri((a + c) / n)
        rho = tetrachoric_table(a, b, c, d).rho
        residual_sd = np.sqrt(1.0 - rho**2)
        # Integrate P(Y > t2 | X = x) against the standard-normal density.
        fitted, _ = quad(lambda x: np.exp(-x * x / 2.0) / np.sqrt(2.0 * np.pi)
                         * ndtr((rho * x - t2) / residual_sd), t1, np.inf,
                         epsabs=1e-13, epsrel=1e-13)
        assert fitted == pytest.approx(a / n, abs=2e-12)

    def test_independent_binary_data_gives_zero(self):
        assert tetrachoric_table(21, 9, 49, 21).rho == pytest.approx(0.0, abs=2e-12)

    def test_table_matches_array_api(self):
        counts = (15, 5, 10, 30)
        x, y = np.repeat([[1, 1], [1, 0], [0, 1], [0, 0]], counts, axis=0).T
        assert tetrachoric(x, y) == tetrachoric_table(*counts)

    def test_zero_cell_continuity_correction(self):
        result = tetrachoric_table(50, 0, 0, 50)
        assert result.corrected
        assert result.rho > 0.9
        assert result.n == 100
        assert tetrachoric_table(30, 20, 25, 25).n == 100

    def test_se_shrinks_with_n(self):
        counts = np.array([400, 200, 300, 1000])
        assert tetrachoric_table(*(16 * counts)).se == pytest.approx(
            tetrachoric_table(*counts).se / 4.0, rel=2e-12)

    def test_validation(self):
        with pytest.raises(ValueError, match="monomorphic"):
            tetrachoric_table(50, 50, 0, 0)
        with pytest.raises(ValueError, match="nonnegative"):
            tetrachoric_table(-1, 5, 5, 5)
        with pytest.raises(ValueError, match="zero cell"):
            tetrachoric_table(50, 0, 0, 50, continuity_correction=False)
        with pytest.raises(ValueError, match="equal length"):
            tetrachoric([0, 1], [0])
        for invalid in ([0, -9], [0, 2], [0.0, np.nan], ["0", "1"]):
            with pytest.raises(ValueError, match="boolean or 0/1"):
                tetrachoric(invalid, [0, 1])

        with pytest.raises(ValueError, match="integers"):
            tetrachoric_table(10.5, 5, 3, 4)
        assert np.isfinite(tetrachoric_table(10.0, 5.0, 3.0, 4.0).rho)
        for bad in (np.inf, np.nan):
            with pytest.raises(ValueError, match="finite"):
                tetrachoric_table(bad, 5, 3, 4)


class TestMatrix:
    def test_matrix_matches_pairwise(self):
        # Complementary patterns give each variable an exact 1/2 case rate.
        patterns = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 1], [1, 0, 0]])
        counts = [40, 30, 22, 8]
        cases = np.repeat(np.vstack((patterns, 1 - patterns)), counts * 2, axis=0)
        correlation = tetrachoric_matrix(cases)
        np.testing.assert_allclose(correlation, correlation.T, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.diag(correlation), 1.0, rtol=0, atol=1e-12)
        for i, j, both_cases in ((0, 1, 70), (0, 2, 62), (1, 2, 48)):
            rho = np.sin(2.0 * np.pi * (both_cases / 200.0 - 0.25))
            assert correlation[i, j] == pytest.approx(rho, abs=2e-12)

    def test_matrix_validation(self):
        with pytest.raises(ValueError, match="2-D"):
            tetrachoric_matrix(np.zeros(5))
        with pytest.raises(TypeError, match="check_psd"):
            tetrachoric_matrix(np.zeros((5, 2)), check_psd="yes")

    def test_pairwise_matrix_warns_when_not_psd(self, monkeypatch):
        rng = np.random.default_rng(10)
        x = rng.binomial(1, rng.uniform(0.15, 0.85, 5), size=(20, 5))
        with pytest.warns(RuntimeWarning, match="not positive-semidefinite"):
            correlation = tetrachoric_matrix(x)
        assert np.linalg.eigvalsh(correlation).min() < -1e-3
        def unexpected_eigendecomposition(*args, **kwargs):
            raise AssertionError("check_psd=False must skip the eigendecomposition")
        monkeypatch.setattr(np.linalg, "eigvalsh", unexpected_eigendecomposition)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            unchecked = tetrachoric_matrix(x, check_psd=False)
        np.testing.assert_array_equal(unchecked, correlation)


@pytest.mark.parametrize("table, rho", [((10000, 10001, 10000, 200_000_000), .943485),
                                        ((1, 0, 2447891, 1), None),
                                        ((2, 0, 347674941, 2), None)])
def test_tetrachoric_extreme_thresholds(table, rho):
    # Direct evaluation near a correlation endpoint used to divide by zero.
    result = tetrachoric_table(*table)
    assert np.isfinite(result.rho)
    if rho is not None:
        assert result.rho == pytest.approx(rho, abs=2e-6)
