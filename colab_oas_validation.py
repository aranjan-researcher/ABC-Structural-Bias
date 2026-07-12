# ============================================================
# colab_oas_validation.py
#
# SELF-CONTAINED Colab script. Implements canonical and isotropic
# ABC from scratch (matching Eq. 3 and Eq. iso in the manuscript),
# runs the flat-fitness structural-bias sweep across all ten
# dimensions, and validates the paper's central covariance-
# anisotropy finding (Section 3.6, Table 4) against a second
# shrinkage estimator: Oracle Approximating Shrinkage (OAS).
#
# Run this directly in a fresh Colab notebook cell -- no external
# data files required. It regenerates the flat-fitness populations
# itself, so results should closely (not necessarily exactly,
# since a fresh random seed sequence is used) reproduce the
# paper's existing Table 3 / Table 4 raw and Ledoit-Wolf columns,
# which is a useful sanity check before trusting the new OAS column.
#
# Install requirements (uncomment if needed in Colab):
# !pip install scikit-learn scipy numpy --quiet
# ============================================================

import numpy as np
from sklearn.covariance import OAS, LedoitWolf
from scipy.stats import wilcoxon
import json
import time

# ------------------------------------------------------------------
# Configuration -- matches the manuscript's Section 4.6 / 3.6 setup.
# ------------------------------------------------------------------
DIMENSIONS = [2, 5, 10, 20, 30, 50, 80, 100, 200, 500]
R = 30              # replications per dimension, matching Table 3/4
SN = 50             # colony size
LB, UB = -100.0, 100.0   # search domain bounds
MAX_ITERS_FACTOR = 200   # iterations per run; total FEs = SN * iters roughly
SEED = 20260712     # fixed seed for reproducibility; change to re-sample

rng_global = np.random.default_rng(SEED)


# ------------------------------------------------------------------
# ABC implementations (flat-fitness / unconditional-acceptance
# variant, matching Section 4.6: every generated candidate replaces
# its parent regardless of quality, isolating the perturbation
# operator's own geometry from selection pressure).
# ------------------------------------------------------------------
def run_flat_fitness_abc(D, variant, rng, iters=None):
    """
    Run canonical or isotropic ABC under flat-fitness conditions
    (unconditional acceptance) and return the final population,
    shape (SN, D).

    variant: 'canonical' or 'isotropic'
    """
    if iters is None:
        iters = MAX_ITERS_FACTOR

    pop = rng.uniform(LB, UB, size=(SN, D))

    for _ in range(iters):
        for i in range(SN):
            k = i
            while k == i:
                k = rng.integers(0, SN)

            if variant == 'canonical':
                j = rng.integers(0, D)
                phi = rng.uniform(-1, 1)
                new_val = pop[i, j] + phi * (pop[i, j] - pop[k, j])
                pop[i, j] = np.clip(new_val, LB, UB)
            else:  # isotropic
                s = 1.0 / np.sqrt(D)
                phi = rng.uniform(-s, s, size=D)
                new_vec = pop[i] + phi * (pop[i] - pop[k])
                pop[i] = np.clip(new_vec, LB, UB)
            # Flat fitness / unconditional acceptance: the candidate
            # generated above unconditionally replaces the parent,
            # so no separate accept/reject comparison is performed.

    return pop


# ------------------------------------------------------------------
# Isotropy ratio under a given shrinkage estimator.
# ------------------------------------------------------------------
def isotropy_ratio(pop, estimator_cls):
    est = estimator_cls()
    est.fit(pop)
    cov = est.covariance_
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = eigvals[eigvals > 1e-15]
    if len(eigvals) == 0:
        return np.nan
    return eigvals.max() / eigvals.min()


def raw_isotropy_ratio(pop):
    cov = np.cov(pop, rowvar=False)
    eigvals = np.linalg.eigvalsh(np.atleast_2d(cov))
    eigvals = eigvals[eigvals > 1e-15]
    if len(eigvals) == 0:
        return np.nan
    return eigvals.max() / eigvals.min()


# ------------------------------------------------------------------
# Holm-Bonferroni correction (identical logic to the manuscript's
# Table 4 treatment).
# ------------------------------------------------------------------
def holm_bonferroni(p_values, alpha=0.05):
    m = len(p_values)
    order = np.argsort(p_values)
    thresholds = np.empty(m)
    verdicts = np.empty(m, dtype=object)
    for rank, idx in enumerate(order):
        thresholds[idx] = alpha / (m - rank)
    significant_so_far = True
    for rank, idx in enumerate(order):
        if significant_so_far and p_values[idx] < thresholds[idx]:
            verdicts[idx] = 'significant'
        else:
            significant_so_far = False
            verdicts[idx] = 'not significant'
    return thresholds.tolist(), verdicts.tolist()


# ------------------------------------------------------------------
# Main sweep.
# ------------------------------------------------------------------
def main():
    results = {D: {'canonical': {'raw': [], 'lw': [], 'oas': []},
                    'isotropic': {'raw': [], 'lw': [], 'oas': []}}
               for D in DIMENSIONS}

    t0 = time.time()
    for D in DIMENSIONS:
        for r in range(R):
            seed = SEED + D * 1000 + r
            rng = np.random.default_rng(seed)
            canon_pop = run_flat_fitness_abc(D, 'canonical', rng)
            # Re-seed identically for the isotropic run so both
            # variants start from the same initial population,
            # matching the paired-seed design described in the
            # manuscript's Methods section.
            rng2 = np.random.default_rng(seed)
            iso_pop = run_flat_fitness_abc(D, 'isotropic', rng2)

            results[D]['canonical']['raw'].append(raw_isotropy_ratio(canon_pop))
            results[D]['canonical']['lw'].append(isotropy_ratio(canon_pop, LedoitWolf))
            results[D]['canonical']['oas'].append(isotropy_ratio(canon_pop, OAS))

            results[D]['isotropic']['raw'].append(raw_isotropy_ratio(iso_pop))
            results[D]['isotropic']['lw'].append(isotropy_ratio(iso_pop, LedoitWolf))
            results[D]['isotropic']['oas'].append(isotropy_ratio(iso_pop, OAS))

        elapsed = time.time() - t0
        print(f"D={D:>4} done ({elapsed:.1f}s elapsed) -- "
              f"canonical LW median={np.median(results[D]['canonical']['lw']):.4f}, "
              f"OAS median={np.median(results[D]['canonical']['oas']):.4f}")

    # Significance testing for each estimator.
    summary = {}
    for estimator_key, estimator_name in [('lw', 'Ledoit-Wolf'), ('oas', 'OAS')]:
        p_values = []
        for D in DIMENSIONS:
            canon = np.array(results[D]['canonical'][estimator_key])
            iso = np.array(results[D]['isotropic'][estimator_key])
            diffs = canon - iso
            if np.allclose(diffs, 0):
                p = 1.0
            else:
                _, p = wilcoxon(canon, iso)
            p_values.append(p)
        thresholds, verdicts = holm_bonferroni(p_values)

        table = []
        for i, D in enumerate(DIMENSIONS):
            canon = np.array(results[D]['canonical'][estimator_key])
            iso = np.array(results[D]['isotropic'][estimator_key])
            table.append({
                'dimension': D,
                'median_canonical': float(np.median(canon)),
                'median_isotropic': float(np.median(iso)),
                'raw_p': float(p_values[i]),
                'holm_threshold': float(thresholds[i]),
                'verdict': verdicts[i],
            })
        summary[estimator_name] = table

        print(f"\n=== {estimator_name}: Wilcoxon + Holm-Bonferroni (paper-ready) ===")
        print(f"{'Dim':>5} {'Median(canon)':>14} {'Median(iso)':>13} {'p':>10} {'Holm thr.':>10}  Verdict")
        for row in sorted(table, key=lambda x: x['raw_p']):
            print(f"{row['dimension']:>5} {row['median_canonical']:>14.4f} "
                  f"{row['median_isotropic']:>13.4f} {row['raw_p']:>10.4f} "
                  f"{row['holm_threshold']:>10.4f}  {row['verdict']}")

    # Cross-estimator agreement check -- the headline result for the paper.
    lw_sig = {r['dimension'] for r in summary['Ledoit-Wolf'] if r['verdict'] == 'significant'}
    oas_sig = {r['dimension'] for r in summary['OAS'] if r['verdict'] == 'significant'}
    print(f"\nDimensions significant under Ledoit-Wolf: {sorted(lw_sig) or 'none'}")
    print(f"Dimensions significant under OAS:          {sorted(oas_sig) or 'none'}")
    if lw_sig == oas_sig:
        print("RESULT FOR PAPER: OAS agrees with Ledoit-Wolf -- the 'no significant "
              "difference' finding is not an artifact of the specific shrinkage "
              "estimator used, addressing the Limitations-section concern directly.")
    else:
        print("RESULT FOR PAPER: OAS and Ledoit-Wolf disagree on which dimensions "
              "(if any) are significant -- report both estimators' results explicitly "
              "and strengthen, rather than resolve, the estimator-dependence caveat.")

    with open('oas_validation_results.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print("\nSaved full results to oas_validation_results.json")

    # Optional: save to Google Drive if running in Colab with Drive mounted.
    try:
        import shutil
        shutil.copy('oas_validation_results.json',
                     '/content/drive/MyDrive/abc_final_results/oas_validation_results.json')
        print("Also copied to Google Drive: /content/drive/MyDrive/abc_final_results/")
    except Exception:
        print("(Google Drive not mounted or path not found -- results saved locally only.)")

    return summary


if __name__ == "__main__":
    main()
