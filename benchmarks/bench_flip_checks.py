"""Flip checks: degrade the method and confirm the benchmark notices.

A benchmark that cannot fail measures nothing. Each check runs an intact arm
and a deliberately degraded arm on the same simulated families, and requires
the degradation to move the benchmark's own metric past a fixed margin that is
stated in the code below (not tuned to the outcome).

    python benchmarks/bench_flip_checks.py --reps 3

Checks
------
F1  Gibbs draws cut to a tenth   -> PA-Gibbs disagreement must at least double
F2  liability score permuted     -> causal-SNP NCP ratio must fall to <= 1.10
F3  h2 assumed 0.2 (truth 0.5)   -> calibration slope must leave 1 by >= 0.20
F4  relatives' bounds shuffled   -> corr(estimate, true g) must fall by >= 0.02

F2's intact arm should reproduce the headline NCP ratio of RESULTS.md §4
(about 1.47x over case/control); if it does not, the check is not measuring
the same estimand and the run should be read as a failure of the harness.
Writes `bench_flip_checks.csv`.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from _common import (estimate, gwas_chisq, lambda_gc,  # noqa: E402
                     simulate_families, simulate_genotype_families, write_rows)
from ltpred.family import Family, Member  # noqa: E402

H2 = 0.5
H2_WRONG = 0.2
PREV = 0.05
FAM_VEC = ["m", "f", "s1"]
N_FAM = 1500
N_SIM = 25_000
N_SIM_DEGRADED = 2_500
M_SNPS = 5000
N_CAUSAL = 30

# Fixed margins, written before any run of this script.
F1_MARGIN = 2.0      # degraded disagreement / intact disagreement
F2_MAX_RATIO = 1.10  # degraded causal-SNP NCP ratio over case/control
F3_MIN_SHIFT = 0.20  # |slope - 1| under the wrong h2
F4_MIN_DROP = 0.02   # corr(estimate, true g) lost by shuffling relatives


def _disagreement(a, b):
    return float(1.0 - np.corrcoef(a, b)[0, 1])


def _slope(est, truth):
    return float(np.polyfit(est, truth, 1)[0])


def _corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def _shuffle_relatives(families, seed):
    """Keep each proband's own bounds; take the relatives' bounds from another
    family, so the family history no longer describes the proband."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(families))
    out = []
    for i, fam in enumerate(families):
        donor = families[order[i]]
        donor_bounds = {m.role: (m.lower, m.upper) for m in donor.members}
        members = []
        for m in fam.members:
            if m.role == "o":
                members.append(Member(role=m.role, lower=m.lower, upper=m.upper))
            else:
                lo, hi = donor_bounds.get(m.role, (m.lower, m.upper))
                members.append(Member(role=m.role, lower=lo, upper=hi))
        out.append(Family(fam_id=fam.fam_id, members=members))
    return out


def _ncp(chisq, causal):
    return float(chisq[causal].mean() - 1.0)


def check_f1(seed):
    sim = simulate_families(FAM_VEC, H2, PREV, N_FAM, seed)
    pa, _ = estimate(sim.families, H2, "pearson-aitken")
    gibbs, _ = estimate(sim.families, H2, "gibbs", n_sim=N_SIM, seed=seed)
    gibbs_low, _ = estimate(sim.families, H2, "gibbs", n_sim=N_SIM_DEGRADED,
                            seed=seed)
    intact = _disagreement(pa, gibbs)
    degraded = _disagreement(pa, gibbs_low)
    return dict(check="F1 gibbs draws /10", metric="1 - corr(PA, Gibbs)",
                intact=intact, degraded=degraded,
                expected=f"degraded >= {F1_MARGIN:.1f}x intact",
                passed=bool(degraded >= F1_MARGIN * intact))


def check_f2(seed):
    data = simulate_genotype_families(FAM_VEC, H2, PREV, N_FAM, M_SNPS,
                                      N_CAUSAL, seed)
    Xs, causal = data["Xs"], data["causal"]
    status = data["status"].astype(float)
    pa, _ = estimate(data["families"], H2, "pearson-aitken")
    base = _ncp(gwas_chisq(Xs, status), causal)
    intact = _ncp(gwas_chisq(Xs, pa), causal) / base
    shuffled = np.random.default_rng(seed + 991).permutation(pa)
    chisq_deg = gwas_chisq(Xs, shuffled)
    degraded = _ncp(chisq_deg, causal) / base
    lgc = lambda_gc(np.delete(chisq_deg, causal))
    return dict(check="F2 score permuted", metric="causal-SNP NCP ratio / c-c",
                intact=intact, degraded=degraded,
                lambda_gc_degraded=lgc,
                expected=f"degraded <= {F2_MAX_RATIO:.2f}",
                passed=bool(degraded <= F2_MAX_RATIO))


def check_f3(seed):
    sim = simulate_families(FAM_VEC, H2, PREV, N_FAM, seed)
    true_g = np.asarray(sim.genetic, float)
    right, _ = estimate(sim.families, H2, "pearson-aitken")
    wrong, _ = estimate(sim.families, H2_WRONG, "pearson-aitken")
    intact = _slope(right, true_g)
    degraded = _slope(wrong, true_g)
    return dict(check="F3 h2 assumed 0.2", metric="calibration slope",
                intact=intact, degraded=degraded,
                expected=f"|degraded - 1| >= {F3_MIN_SHIFT:.2f}",
                passed=bool(abs(degraded - 1.0) >= F3_MIN_SHIFT))


def check_f4(seed):
    sim = simulate_families(FAM_VEC, H2, PREV, N_FAM, seed)
    true_g = np.asarray(sim.genetic, float)
    intact_est, _ = estimate(sim.families, H2, "pearson-aitken")
    shuffled_fams = _shuffle_relatives(sim.families, seed + 771)
    degraded_est, _ = estimate(shuffled_fams, H2, "pearson-aitken")
    intact = _corr(intact_est, true_g)
    degraded = _corr(degraded_est, true_g)
    return dict(check="F4 relatives shuffled", metric="corr(estimate, true g)",
                intact=intact, degraded=degraded,
                expected=f"intact - degraded >= {F4_MIN_DROP:.2f}",
                passed=bool(intact - degraded >= F4_MIN_DROP))


CHECKS = (check_f1, check_f2, check_f3, check_f4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--output", default=os.path.join(HERE, "bench_flip_checks.csv"))
    args = ap.parse_args()
    if args.reps < 1:
        ap.error("--reps must be at least 1")

    rows = []
    for rep in range(args.reps):
        seed = args.seed + rep
        for fn in CHECKS:
            row = fn(seed)
            row["rep"] = rep
            row["seed"] = seed
            rows.append(row)
            print(f"rep {rep} {row['check']:22s} {row['metric']:26s} "
                  f"intact={row['intact']:.5f} degraded={row['degraded']:.5f} "
                  f"-> {'PASS' if row['passed'] else 'FAIL'} "
                  f"({row['expected']})")

    write_rows(args.output, rows)
    print(f"\nwrote {os.path.basename(args.output)}")

    failed = [r for r in rows if not r["passed"]]
    by_check = {}
    for r in rows:
        by_check.setdefault(r["check"], []).append(r["passed"])
    print("\nPer check (passes / replicates):")
    for name, flags in by_check.items():
        print(f"  {name:22s} {sum(flags)}/{len(flags)}")
    if failed:
        print(f"\n{len(failed)} of {len(rows)} flip checks did NOT flag the "
              "degradation: the benchmark cannot fail in that cell.")
        return 1
    print("\nEvery flip check flagged its degradation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
