# ============================================================
# colab_nonanisotropy_significance.py
#
# SELF-CONTAINED Colab script. Implements canonical and isotropic
# ABC from scratch (matching Eq. 3 and Eq. iso in the manuscript),
# runs the flat-fitness structural-bias sweep, and adds formal
# paired significance testing for the three structural-bias
# metrics the paper currently reports only as means: KL
# divergence, centroid drift, and the KS-test departure-from-
# uniform fraction. This closes the asymmetry flagged in the
# paper's own Limitations section, where only the isotropy ratio
# receives a paired Wilcoxon + Holm-Bonferroni treatment.
#
# Run this directly in a fresh Colab notebook cell -- no external
# data files required.
#
# Install requirements (uncomment if needed in Colab):
# !pip install scipy numpy --quiet
# ============================================================

import numpy as np
from scipy.stats import wilcoxon, ks_1samp, uniform
import json
import time

# ------------------------------------------------------------------
# Configuration -- matches the manuscript's Section 4.6 / 3.6 setup.
# ------------------------------------------------------------------
DIMENSIONS = [2, 5, 10, 20, 30, 50, 80, 100, 200, 500]
R = 30
SN = 50
LB, UB = -100.0, 100.0
MAX_ITERS_FACTOR = 200
SEED = 20260712
N_BOOTSTRAP = 10000
ALPHA = 0.05

KS_ALPHA = 0.05  # per-dimension KS-test significance threshold (Section 4.6)


# ------------------------------------------------------------------
# ABC implementation (identical to colab_oas_validation.py; kept
# here too so this script is fully standalone).
# ------------------------------------------------------------------
def run_flat_fitness_abc(D, variant, rng, iters=None):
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
            else:
                s = 1.0 / np.sqrt(D)
                phi = rng.uniform(-s, s, size=D)
                new_vec = pop[i] + phi * (pop[i] - pop[k])
                pop[i] = np.clip(new_vec, LB, UB)
    return pop


# ------------------------------------------------------------------
# The three non-anisotropy structural-bias metrics (Section 4.6).
# ------------------------------------------------------------------
def kl_divergence_from_uniform(pop, bins=20):
    """Discrete KL divergence of the final population against a
    per-dimension uniform histogram reference, averaged across
    dimensions, matching Eq. (kl) in the manuscript."""
    D = pop.shape[1]
    kl_per_dim = []
    for d in range(D):
        hist, edges = np.histogram(pop[:, d], bins=bins, range=(LB, UB), density=False)
        p = hist / hist.sum()
        u = np.full(bins, 1.0 / bins)
        mask = p > 0
        kl = np.sum(p[mask] * np.log(p[mask] / u[mask]))
        kl_per_dim.append(kl)
    return float(np.mean(kl_per_dim))


def centroid_drift(pop_initial, pop_final):
    """First-order spatial displacement, matching Eq. (drift)."""
    return float(np.linalg.norm(pop_final.mean(axis=0) - pop_initial.mean(axis=0)))


def ks_fraction(pop, alpha=KS_ALPHA):
    """Fraction of dimensions with a statistically significant
    per-dimension departure from Uniform(LB, UB) at level alpha,
    matching the KS-test fraction metric in the manuscript."""
    D = pop.shape[1]
    sig_count = 0
    for d in range(D):
        stat, p = ks_1samp(pop[:, d], uniform(loc=LB, scale=UB - LB).cdf)
        if p < alpha:
            sig_count += 1
    return sig_count / D


# ------------------------------------------------------------------
# Holm-Bonferroni correction (identical logic to Table 4).
# ------------------------------------------------------------------
def holm_bonferroni(p_values, alpha=ALPHA):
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


def bootstrap_median_ci(diffs, n_boot=N_BOOTSTRAP, ci=0.95, seed=0):
    rng = np.random.default_rng(seed)
    n = len(diffs)
    boot_medians = np.empty(n_boot)
    for b in range(n_boot):
        sample = diffs[rng.integers(0, n, size=n)]
        boot_medians[b] = np.median(sample)
    lower = np.percentile(boot_medians, (1 - ci) / 2 * 100)
    upper = np.percentile(boot_medians, (1 + ci) / 2 * 100)
    return float(lower), float(upper)


# ------------------------------------------------------------------
# Main sweep: run ABC, compute all three metrics per run, then test.
# ------------------------------------------------------------------
def main():
    metrics_data = {D: {'canonical': {'kl': [], 'drift': [], 'ks': []},
                          'isotropic': {'kl': [], 'drift': [], 'ks': []}}
                     for D in DIMENSIONS}

    t0 = time.time()
    for D in DIMENSIONS:
        for r in range(R):
            seed = SEED + D * 1000 + r
            rng = np.random.default_rng(seed)
            initial_pop = rng.uniform(LB, UB, size=(SN, D)).copy()

            rng_c = np.random.default_rng(seed)
            canon_final = run_flat_fitness_abc(D, 'canonical', rng_c)
            rng_i = np.random.default_rng(seed)
            iso_final = run_flat_fitness_abc(D, 'isotropic', rng_i)

            metrics_data[D]['canonical']['kl'].append(kl_divergence_from_uniform(canon_final))
            metrics_data[D]['canonical']['drift'].append(centroid_drift(initial_pop, canon_final))
            metrics_data[D]['canonical']['ks'].append(ks_fraction(canon_final))

            metrics_data[D]['isotropic']['kl'].append(kl_divergence_from_uniform(iso_final))
            metrics_data[D]['isotropic']['drift'].append(centroid_drift(initial_pop, iso_final))
            metrics_data[D]['isotropic']['ks'].append(ks_fraction(iso_final))

        elapsed = time.time() - t0
        print(f"D={D:>4} done ({elapsed:.1f}s elapsed)")

    # Significance testing per metric, across all ten dimensions.
    all_results = {}
    for metric_key, metric_name in [('kl', 'KL divergence'),
                                      ('drift', 'Centroid drift'),
                                      ('ks', 'KS-test fraction')]:
        p_values = []
        for D in DIMENSIONS:
            canon = np.array(metrics_data[D]['canonical'][metric_key])
            iso = np.array(metrics_data[D]['isotropic'][metric_key])
            diffs = canon - iso
            if np.allclose(diffs, 0):
                p = 1.0
            else:
                _, p = wilcoxon(canon, iso)
            p_values.append(p)
        thresholds, verdicts = holm_bonferroni(p_values)

        table = []
        for i, D in enumerate(DIMENSIONS):
            canon = np.array(metrics_data[D]['canonical'][metric_key])
            iso = np.array(metrics_data[D]['isotropic'][metric_key])
            diffs = canon - iso
            ci_lower, ci_upper = bootstrap_median_ci(diffs) if len(diffs) >= 2 else (np.nan, np.nan)
            table.append({
                'dimension': D,
                'median_diff_canon_minus_iso': float(np.median(diffs)),
                'bootstrap_95ci_lower': ci_lower,
                'bootstrap_95ci_upper': ci_upper,
                'raw_p': float(p_values[i]),
                'holm_threshold': float(thresholds[i]),
                'verdict': verdicts[i],
            })
        all_results[metric_name] = table

        print(f"\n=== {metric_name}: Wilcoxon + Holm-Bonferroni (paper-ready) ===")
        print(f"{'Dim':>5} {'Median diff':>13} {'95% CI':>22} {'p':>10} {'Holm thr.':>10}  Verdict")
        for row in sorted(table, key=lambda x: x['raw_p']):
            ci_str = f"[{row['bootstrap_95ci_lower']:.4f}, {row['bootstrap_95ci_upper']:.4f}]"
            print(f"{row['dimension']:>5} {row['median_diff_canon_minus_iso']:>13.4f} "
                  f"{ci_str:>22} {row['raw_p']:>10.4f} {row['holm_threshold']:>10.4f}  {row['verdict']}")

        n_sig = sum(1 for row in table if row['verdict'] == 'significant')
        print(f"--> {n_sig} of {len(DIMENSIONS)} dimensions significant after Holm-Bonferroni correction.")

    with open('nonanisotropy_significance_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved full results to nonanisotropy_significance_results.json")

    try:
        import shutil
        shutil.copy('nonanisotropy_significance_results.json',
                     '/content/drive/MyDrive/abc_final_results/nonanisotropy_significance_results.json')
        print("Also copied to Google Drive: /content/drive/MyDrive/abc_final_results/")
    except Exception:
        print("(Google Drive not mounted or path not found -- results saved locally only.)")

    print("\n=== Summary for paper ===")
    for metric_name in all_results:
        sig_dims = [row['dimension'] for row in all_results[metric_name] if row['verdict'] == 'significant']
        print(f"{metric_name}: significant at D = {sig_dims if sig_dims else 'none'}")

    return all_results


if __name__ == "__main__":
    main()
