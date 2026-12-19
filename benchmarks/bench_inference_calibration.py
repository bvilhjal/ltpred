"""Calibrate research p-values, bootstrap intervals and MCEM standard errors.

Point-estimate recovery is measured elsewhere; this script asks whether null
p-values are uniform, intervals cover at nominal rate and reported SEs match
across-dataset sampling SD.

Design. R = 25 independent datasets (400 families, proband + parents + sib,
classic case/control bounds at prevalence 0.1) generated under an A-only model
(h2 = 0.5, C = 0). Fit settings are reduced (n_iter=600, burn_in=200,
n_boot=50) for runtime; each part notes the consequence. Part 4 uses its own
two-trait null (below) at the same R, n_fam, and fit settings.

  Part 1  C-component test Type-I error and null p-value summaries.
  Part 2  Family-bootstrap coverage and bootstrap-SE versus sampling SD.
          Fix the fitter seed within each dataset, including its resamples.
  Part 3  MCEM OPG SE versus across-dataset SD (diagnostic, no gate).
  Part 4  Genetic-correlation test under r_g=0 but nonzero phenotypic
          correlation; checks it does not manufacture r_g.

Pre-registered reads: Part 1's and Part 4's rejection rates should be
consistent with 0.05 (at R=25 the exact binomial interval is very wide, so
this catches only gross anti-conservatism); Part 2's coverage should be near
95% (same coarse resolution); Part 3 reports the SE/SD ratio as-is (no gate --
the docs do not claim calibration).

Run:  conda run -n ltpred314 python benchmarks/bench_inference_calibration.py
      python benchmarks/bench_inference_calibration.py --parts 4   (one part)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import beta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from _common import simulate_families_multi, write_rows  # noqa: E402
from ltpred.fit import bootstrap_fit, fit_heritability  # noqa: E402
from research.advanced_fitting import (  # noqa: E402
    fit_variance_components_mcem, test_genetic_correlation,
    test_variance_component)
from ltpred.simulate import simulate_under_LTM_single  # noqa: E402

SEED = 20260719
R = 25
N_FAM = 400
FAM_VEC = ["m", "f", "s1"]
H2_TRUE = 0.5
PREV = 0.1
N_BOOT = 50
FIT_KW = dict(n_iter=600, burn_in=200)

# Part 4 null cell mirrors bench_genetic_correlation.py's r_g = 0 arm.
FAM_MULTI = ["m", "f", "s1", "s2"]
H2_MULTI = [0.5, 0.4]
RP_OFFDIAG = 0.2                     # phenotypic (full-liability) correlation


def _data_seed(seed, rep):
    return seed + 101 * rep


def make_dataset(rep, seed=SEED, n_fam=N_FAM):
    rng = np.random.default_rng(np.random.PCG64(_data_seed(seed, rep)))
    return simulate_under_LTM_single(fam_vec=FAM_VEC, h2=H2_TRUE,
                                     pop_prev=PREV, n_sim=n_fam,
                                     seed=rng).families


def make_dataset_rg(rep, seed=SEED, n_fam=N_FAM):
    """Two-trait r_g = 0 null with nonzero phenotypic correlation."""
    return simulate_families_multi(FAM_MULTI, H2_MULTI, 0.0, RP_OFFDIAG,
                                   n_fam, (PREV, PREV), _data_seed(seed, rep))


def binom_ci(k, n, alpha=0.05):
    """Clopper–Pearson exact interval for a binomial proportion."""
    if not 0 <= k <= n or n <= 0:
        raise ValueError("require 0 <= k <= n and n > 0")
    p = k / n
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return p, lo, hi


def _record(args, part, rep, fit_seed, **results):
    if args.out:
        args.rows.append(dict(part=part, rep=rep, data_seed=_data_seed(args.seed, rep),
                              fit_seed=fit_seed, n_fam=args.n_fam, n_boot=args.n_boot if part != 3 else None,
                              **args.fit_kw, **results))


def part1(args):
    print("\nPart 1: test_variance_component('C') under the true null")
    pvals = []
    for rep in range(args.reps):
        seed = 1000 + rep
        fams = make_dataset(rep, args.seed, args.n_fam)
        st = test_variance_component(fams, "C", n_boot=args.n_boot,
                                     seed=seed,
                                     sampling="population", **args.fit_kw)
        pvals.append(st.p_value)
        _record(args, 1, rep, seed, p_value=st.p_value)
    report_pvals(pvals, args.reps)


def part2(args):
    print("\nPart 2: bootstrap_fit 95% CI coverage for fit_heritability")
    covers, ses, h2s = 0, [], []
    for rep in range(args.reps):
        resample_seed = 2000 + rep
        fit_seed = 5000 + rep
        fams = make_dataset(rep, args.seed, args.n_fam)

        # bootstrap_fit seeds only its index draws. Keep fitting noise
        # reproducible without coupling those indices to the Gibbs stream.
        def est(f):
            return fit_heritability(
                f, seed=fit_seed, sampling="population", **args.fit_kw).h2

        b = bootstrap_fit(fams, est, n_boot=args.n_boot, seed=resample_seed)
        h2s.append(float(b.estimate))
        ses.append(float(b.se))
        covers += bool(b.ci_low <= H2_TRUE <= b.ci_high)
        _record(args, 2, rep, fit_seed, resample_seed=resample_seed, estimate=b.estimate,
                se=b.se, ci_low=b.ci_low, ci_high=b.ci_high)
    p, lo, hi = binom_ci(covers, args.reps)
    sd_across = float(np.std(h2s, ddof=1))
    print(f"  coverage of true h2: {covers}/{args.reps} = {p:.2f}  "
          f"(95% binomial CI {lo:.2f}-{hi:.2f})")
    print(f"  mean bootstrap SE {np.mean(ses):.3f} vs across-dataset SD "
          f"{sd_across:.3f}  (ratio {np.mean(ses) / sd_across:.2f})")


def part3(args):
    print("\nPart 3: MCEM OPG SE vs across-dataset SD (A component)")
    se_mcem, a_hats = [], []
    for rep in range(args.reps):
        seed = 3000 + rep
        fams = make_dataset(rep, args.seed, args.n_fam)
        r = fit_variance_components_mcem(fams, ("A", "C"),
                                         seed=seed,
                                         sampling="population", **args.fit_kw)
        a_hats.append(float(r.components["A"]))
        se_mcem.append(float(r.se["A"]))
        _record(args, 3, rep, seed, estimate=a_hats[-1], se=se_mcem[-1])
    sd_across = float(np.std(a_hats, ddof=1))
    print(f"  mean reported SE {np.mean(se_mcem):.3f} vs across-dataset SD "
          f"{sd_across:.3f}  (ratio {np.mean(se_mcem) / sd_across:.2f})")
    print(f"  point-estimate mean A {np.mean(a_hats):.3f} (truth {H2_TRUE})")


def part4(args):
    print("\nPart 4: test_genetic_correlation under the r_g=0 null "
          f"(r_p={RP_OFFDIAG}, h2={H2_MULTI})")
    pvals = []
    for rep in range(args.reps):
        seed = 4000 + rep
        fams = make_dataset_rg(rep, args.seed, args.n_fam)
        st = test_genetic_correlation(fams, n_boot=args.n_boot,
                                      seed=seed,
                                      sampling="population", **args.fit_kw)
        pvals.append(st.p_value)
        _record(args, 4, rep, seed, p_value=st.p_value)
    report_pvals(pvals, args.reps)


def report_pvals(pvals, reps):
    pvals = np.array(pvals)
    p, lo, hi = binom_ci(int(np.sum(pvals < 0.05)), reps)
    print(f"  rejection rate at 0.05: {p:.2f}  (95% binomial CI {lo:.2f}-{hi:.2f})")
    print(f"  p-values: mean {pvals.mean():.3f}  median {np.median(pvals):.3f}  "
          f"min {pvals.min():.3f}  (Uniform: 0.5 / 0.5 / ~1/(R+1))")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", default="1,2,3,4",
                    help="comma-separated parts to run (default: all)")
    ap.add_argument("--reps", type=int, default=R,
                    help="independent datasets per part")
    ap.add_argument("--n-fam", type=int, default=N_FAM)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--n-iter", type=int, default=FIT_KW["n_iter"])
    ap.add_argument("--burn-in", type=int, default=FIT_KW["burn_in"])
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=Path, help="write one CSV row per part and dataset, including all seeds")
    args = ap.parse_args(argv)
    args.parts = {int(p) for p in args.parts.split(",")}
    unknown = args.parts - {1, 2, 3, 4}
    if unknown:
        ap.error(f"unknown parts: {sorted(unknown)} (choose from 1,2,3,4)")
    args.fit_kw = dict(n_iter=args.n_iter, burn_in=args.burn_in)
    return args


def main():
    args = parse_args()
    args.rows = []
    t0 = time.time()
    print("Inference-machinery calibration (Type-I / coverage / SE-vs-SD)")
    print(f"seed={args.seed}  R={args.reps}  n_fam={args.n_fam}  "
          f"n_boot={args.n_boot}  fit={args.fit_kw}  "
          f"parts={sorted(args.parts)}")
    print(f"Part 1-3 model: A-only (h2={H2_TRUE}, C=0); "
          f"Part 4 model: two-trait r_g=0 null (h2={H2_MULTI}, "
          f"r_p={RP_OFFDIAG}, fam={FAM_MULTI})")

    for n, fn in ((1, part1), (2, part2), (3, part3), (4, part4)):
        if n in args.parts:
            fn(args)

    if args.out:
        with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
            path = write_rows(Path(tmp) / args.out.name, args.rows)
            os.replace(path, args.out)

    print(f"\nruntime {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
