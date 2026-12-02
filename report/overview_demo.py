"""Run the end-to-end demonstration behind report/ltpred_overview.tex.

One simulated three-generation register goes through every stage a user
runs: incidence curve from the register's own records, GWAS-phenotype scores,
prospective scores at age 40, and an h2 fit on independent families. A second
panel scores one set of nuclear families with all three inference engines.

Writes report/evidence/overview_demo.json (timings, accuracy, provenance and a
fixed subsample for the scatter plots). Needs ltpred[fast,sim]. Run with the
thread pins below so timings are comparable:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    NUMBA_NUM_THREADS=4 python report/overview_demo.py
"""

from __future__ import annotations

import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

T_START = time.perf_counter()
import numpy as np  # noqa: E402
import ltpred  # noqa: E402
T_IMPORT = time.perf_counter() - T_START

from ltpred import (estimate_liabilities, estimate_liability,  # noqa: E402
                    fit_heritability, kaplan_meier_cip, simulate_pedigree,
                    simulate_register_liabilities, simulate_under_LTM_single)

OUT = Path(__file__).resolve().parent / "evidence" / "overview_demo.json"
SEED = 20261202
H2 = 0.5
K_LIFE, MID, SLOPE = 0.10, 60.0, 1.0 / 8.0
EVAL_AGE, INDEX_AGE = 70.0, 40.0
AGE_GRID = np.arange(0, 121, 1.0)
TRUE_CIP = K_LIFE / (1.0 + np.exp((MID - AGE_GRID) * SLOPE))
N_FOUNDER_PAIRS = 3000
N_FIT_FAMILIES = 3000
N_ENGINE_FAMILIES = 2000
N_SCATTER = 1500


def peak_rss_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 1024.0


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def auc(score, outcome):
    """Mann-Whitney rank AUC."""
    from scipy.stats import rankdata
    r = rankdata(score)
    n1 = int(outcome.sum())
    n0 = outcome.size - n1
    return float((r[outcome].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def main():
    rng = np.random.default_rng(SEED)
    res = {"stages": {}}

    # 0. a register: parent pointers, diagnoses, ages, birth years
    (ids, father, mother), t_ped = timed(lambda: simulate_pedigree(rng, n_founder_pairs=N_FOUNDER_PAIRS, gens=3))
    cohort, t_liab = timed(lambda: simulate_register_liabilities(
        rng, ids, father, mother, h2=H2, cip_ages=AGE_GRID, cip_values=TRUE_CIP,
        eval_age=EVAL_AGE, method="mendelian"))
    n = len(ids)
    res["register"] = {"people": n, "cases": int(cohort.status.sum()),
                       "generations": 3, "founder_pairs": N_FOUNDER_PAIRS,
                       "simulation_seconds": t_ped + t_liab}

    # 1. incidence curve from the register's own records (no external input)
    km, t_cip = timed(lambda: kaplan_meier_cip(np.zeros(n), cohort.age, cohort.status == 1))
    cip_hat = np.interp(AGE_GRID, km.ages, km.values)
    cip_hat = np.maximum.accumulate(np.clip(cip_hat, 0.0, None))
    k_hat = float(cip_hat[AGE_GRID <= EVAL_AGE][-1])
    res["stages"]["cip"] = {"seconds": t_cip, "k_at_70_est": k_hat,
                            "k_at_70_true": float(np.interp(EVAL_AGE, AGE_GRID, TRUE_CIP)),
                            "max_abs_error_to_70": float(np.max(np.abs(cip_hat - TRUE_CIP)[AGE_GRID <= EVAL_AGE]))}

    common = dict(cip_ages=AGE_GRID, cip_values=cip_hat, k_pop=k_hat, h2=H2)

    # 2. GWAS phenotype: own diagnosis in, relatives to third degree
    gw, t_gw = timed(lambda: estimate_liabilities(
        cohort.ids, cohort.father, cohort.mother, probands=cohort.ids,
        status=cohort.status.astype(int), age=cohort.age, use="gwas", **common))
    est = np.asarray(gw.est)
    g = cohort.genetic
    r_case = float(np.corrcoef(cohort.status, g)[0, 1])
    res["stages"]["gwas_scores"] = {
        "seconds": t_gw, "probands": n, "per_second": n / t_gw,
        "corr_truth": float(np.corrcoef(est, g)[0, 1]),
        "corr_case_status_truth": r_case,
        "median_relatives": float(np.median(gw.n_relatives)),
        "slope_truth_on_score": float(np.polyfit(est, g, 1)[0])}

    # 3. prediction at age 40: own diagnosis hidden, relatives censored at the date
    at_risk = cohort.onset > INDEX_AGE
    index_time = cohort.birth_time + INDEX_AGE
    pr, t_pr = timed(lambda: estimate_liabilities(
        cohort.ids, cohort.father, cohort.mother,
        probands=[p for p, k in zip(cohort.ids, at_risk) if k],
        status=cohort.status.astype(int), age=cohort.age, use="prediction",
        birth_time=cohort.birth_time, index_time=index_time[at_risk], **common))
    pest = np.asarray(pr.est)
    future = (cohort.onset[at_risk] > INDEX_AGE) & (cohort.onset[at_risk] <= EVAL_AGE)
    res["stages"]["prediction_scores"] = {
        "seconds": t_pr, "probands": int(at_risk.sum()), "per_second": int(at_risk.sum()) / t_pr,
        "corr_truth": float(np.corrcoef(pest, g[at_risk])[0, 1]),
        "future_cases": int(future.sum()), "auc_future": auc(pest, future)}
    top = pest >= np.quantile(pest, 0.9)
    res["stages"]["prediction_scores"]["future_rate_top_decile"] = float(future[top].mean())
    res["stages"]["prediction_scores"]["future_rate_rest"] = float(future[~top].mean())
    decile = np.searchsorted(np.quantile(pest, np.linspace(0.1, 0.9, 9)), pest, side="right")
    res["stages"]["prediction_scores"]["future_rate_by_decile"] = [float(future[decile == d].mean()) for d in range(10)]

    # 4. heritability from independent nuclear families
    fit_sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1", "s2"], h2=H2, pop_prev=0.10,
                                        n_sim=N_FIT_FAMILIES, use_age=False, seed=SEED)
    fit, t_fit = timed(lambda: fit_heritability(fit_sim.families, sampling="population", seed=1))
    res["stages"]["fit_h2"] = {"seconds": t_fit, "families": N_FIT_FAMILIES,
                               "h2_true": H2, "h2_est": float(fit.h2)}

    # 5. three engines on one set of families (age-dependent LT-FH++ bounds)
    eng = simulate_under_LTM_single(fam_vec=["m", "f", "s1"], h2=H2, pop_prev=0.05,
                                    n_sim=N_ENGINE_FAMILIES, use_age=True, seed=SEED + 1)
    _, t_pa_first = timed(lambda: estimate_liability(eng.families, h2=H2))   # includes JIT compile
    estimate_liability(eng.families[:20], h2=H2, method="gibbs", seed=1)
    pa, t_pa = timed(lambda: estimate_liability(eng.families, h2=H2))
    gb, t_gb = timed(lambda: estimate_liability(eng.families, h2=H2, method="gibbs", seed=1))
    estimate_liability(eng.families, h2=H2, method="quadrature")
    qd, t_qd = timed(lambda: estimate_liability(eng.families, h2=H2, method="quadrature"))
    qg = np.asarray(qd.genetic)
    res["engines"] = {"families": N_ENGINE_FAMILIES, "pa_seconds": t_pa, "pa_first_call_seconds": t_pa_first, "gibbs_seconds": t_gb,
                      "quadrature_seconds": t_qd,
                      "rmse_pa_quadrature": float(np.sqrt(np.mean((np.asarray(pa.genetic) - qg)**2))),
                      "rmse_gibbs_quadrature": float(np.sqrt(np.mean((np.asarray(gb.genetic) - qg)**2))),
                      "corr_pa_gibbs": float(np.corrcoef(pa.genetic, gb.genetic)[0, 1]),
                      "rmse_pa_gibbs": float(np.sqrt(np.mean((np.asarray(pa.genetic) - np.asarray(gb.genetic))**2)))}

    # scatter subsample, fixed
    pick = np.random.default_rng(1).choice(n, size=min(N_SCATTER, n), replace=False)
    pick_eng = np.random.default_rng(2).choice(len(pa.genetic), size=min(N_SCATTER, len(pa.genetic)), replace=False)
    res["scatter"] = {
        "truth": np.round(g[pick], 4).tolist(), "score": np.round(est[pick], 4).tolist(),
        "case": cohort.status[pick].astype(int).tolist(),
        "pa": np.round(np.asarray(pa.genetic)[pick_eng], 4).tolist(),
        "gibbs": np.round(np.asarray(gb.genetic)[pick_eng], 4).tolist(),
        "cip_age": AGE_GRID[AGE_GRID <= EVAL_AGE].tolist(),
        "cip_true": np.round(TRUE_CIP[AGE_GRID <= EVAL_AGE], 5).tolist(),
        "cip_est": np.round(cip_hat[AGE_GRID <= EVAL_AGE], 5).tolist()}

    import numba
    import scipy
    res["provenance"] = {
        "ltpred": ltpred.__version__, "git_commit": git_commit(),
        "source_note": os.environ.get("OVERVIEW_SOURCE_NOTE"),
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "numba": numba.__version__, "numba_threads": int(numba.get_num_threads()),
        "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "machine": f"{platform.system()} {platform.machine()}", "seed": SEED,
        "load_avg_1min": os.getloadavg()[0], "import_seconds": T_IMPORT,
        "peak_rss_mib": peak_rss_mib(), "total_seconds": time.perf_counter() - T_START}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "scatter"}, indent=1))


if __name__ == "__main__":
    main()
