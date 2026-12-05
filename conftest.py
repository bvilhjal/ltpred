"""Fitting-data factories shared by the core and research suites."""

import pytest


@pytest.fixture
def simulate_variance_components():
    from ltpred.family import Family, Member

    def _sim_vc(fam, props, n, seed, prev=0.1):
        """Families under liab = sum_c sqrt(props[c]) * N(0, K_c) + e, thresholded at
        prevalence ``prev``. ``props`` maps a component ('A', 'C', 'M') to its variance
        proportion; the residual ``e2 = 1 - sum(props)``."""
        import numpy as np
        from ltpred.covariance import correct_positive_definite
        from ltpred.thresholds import liability_threshold
        from ltpred.fit import _component_matrix
        tot = sum(props.values())
        Sig = (1.0 - tot) * np.eye(len(fam))
        for c, v in props.items():
            if v > 0:
                Sig = Sig + v * _component_matrix(fam, c)
        Sig, _ = correct_positive_definite(Sig)
        rng = np.random.default_rng(seed)
        L = rng.multivariate_normal(np.zeros(len(fam)), Sig, size=n)
        t = float(liability_threshold(prev))
        return [Family(i, [Member(r, (t if L[i, c] > t else -np.inf),
                                  (np.inf if L[i, c] > t else t)) for c, r in enumerate(fam)])
                for i in range(n)]

    return _sim_vc


@pytest.fixture
def coherent_bounds():
    import numpy as np
    from ltpred import simulate_under_LTM_single
    from ltpred.family import Family, Member

    def _coherent_varying_bounds(n_fam=30, seed=1, *, mixed_geometry=False):
        """Simulated liabilities observed through exogenous person-specific bounds."""
        sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1"], h2=0.5,
                                        pop_prev=0.1, n_sim=n_fam, seed=seed)
        roles = [role for role in sim.roles if role != "g"]
        families = []
        for i in range(n_fam):
            members = []
            for j, role in enumerate(roles):
                value = float(sim.liabilities[i, sim.roles.index(role)])
                geometry = (i + 3 * j) % 17
                if mixed_geometry and geometry == 0:
                    lower = upper = value
                elif mixed_geometry and geometry == 1:
                    lower, upper = value - 0.05, value + 0.05
                else:
                    # Deterministic in family/member identity, not in the latent value.
                    threshold = -0.4 + 0.15 * ((i + 2 * j) % 9)
                    lower, upper = ((threshold, np.inf) if value > threshold
                                    else (-np.inf, threshold))
                members.append(Member(role, lower, upper))
            families.append(Family(i, members))
        return families

    return _coherent_varying_bounds
