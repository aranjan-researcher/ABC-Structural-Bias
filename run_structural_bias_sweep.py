# ============================================================
# run_structural_bias_sweep.py
#
# Structural-bias dimension sweep (D=2 to 500) and formal
# significance testing on the isotropy ratio, using abc_core.py.
#
# Reproduces: structural_bias_dimension_sweep.csv,
#             isotropy_per_run_raw.csv,
#             isotropy_wilcoxon_canon_vs_iso.csv,
#             isotropy_friedman_all_modes.csv
# ============================================================

import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, rankdata

from abc_core import (ABC, MODES, kl_divergence_from_uniform,
                       isotropy_ratio_raw, isotropy_ratio_shrinkage,
                       centroid_drift, ks_fraction_significant,
                       rank_biserial_effect_size)

# ---- settings ----
RUNS = 30
SN = 50
FLAT_ITERS = 2000
BIAS_DIMS = [2, 5, 10, 20, 30, 50, 80, 100, 200, 500]
OUT = "./results"
os.makedirs(OUT, exist_ok=True)


def run_sweep():
    point_rows, per_run_rows = [], []
    dummy = lambda x: 0.0

    for D in BIAS_DIMS:
        print(f"D={D} ...")
        for mode in MODES:
            pooled = []
            KLs, Drifts, KSs, shrink_isos = [], [], [], []
            for r in range(RUNS):
                rng = np.random.default_rng(9000 + r)
                out = ABC(dummy, (-10, 10), D, SN, FLAT_ITERS, mode, rng).run(flat_fitness=True)
                Xf = out["X_final"]
                pooled.append(Xf)
                KLs.append(kl_divergence_from_uniform(Xf, (-10, 10)))
                Drifts.append(centroid_drift(out["X0"], Xf))
                KSs.append(ks_fraction_significant(Xf, (-10, 10)))
                iso = isotropy_ratio_shrinkage(Xf)
                shrink_isos.append(iso)
                per_run_rows.append({"Dim": D, "Mode": mode, "Run": r, "Shrinkage_Isotropy": iso})

            pooled_X = np.vstack(pooled)
            point_rows.append({
                "Dim": D, "Mode": mode,
                "Mean_KL_divergence": np.mean(KLs),
                "Isotropy_Ratio_SingleRun_Raw": isotropy_ratio_raw(pooled[0]),
                "Isotropy_Ratio_Pooled_Raw": isotropy_ratio_raw(pooled_X),
                "Isotropy_Ratio_Pooled_Shrinkage": isotropy_ratio_shrinkage(pooled_X),
                "Mean_PerRun_Shrinkage_Isotropy": np.mean(shrink_isos),
                "Centroid_Drift": np.mean(Drifts),
                "KS_Fraction_Significant": np.mean(KSs),
            })

    return pd.DataFrame(point_rows), pd.DataFrame(per_run_rows)


def run_significance_tests(per_run_df):
    wil_rows, fried_rows = [], []
    for D in BIAS_DIMS:
        sub = per_run_df[per_run_df.Dim == D]
        vals = {m: sub[sub.Mode == m].sort_values("Run")["Shrinkage_Isotropy"].values for m in MODES}

        c, i = vals["canonical"], vals["isotropic"]
        try:
            _, p = wilcoxon(c, i)
        except ValueError:
            p = 1.0
        wil_rows.append({
            "Dim": D,
            "Median_Isotropy_Canonical": np.median(c),
            "Median_Isotropy_Isotropic": np.median(i),
            "Wilcoxon_p": p,
            "Effect_size_rank_biserial": rank_biserial_effect_size(c, i),
        })

        try:
            _, p_f = friedmanchisquare(*[vals[m] for m in MODES])
        except ValueError:
            p_f = 1.0
        ranks = np.array([rankdata([vals[m][r] for m in MODES]) for r in range(RUNS)])
        avg_ranks = ranks.mean(axis=0)
        fried_rows.append({
            "Dim": D, "Friedman_p": p_f,
            **{f"AvgRank_{m}": avg_ranks[k] for k, m in enumerate(MODES)},
        })

    return pd.DataFrame(wil_rows), pd.DataFrame(fried_rows)


if __name__ == "__main__":
    point_df, per_run_df = run_sweep()
    point_df.to_csv(f"{OUT}/structural_bias_dimension_sweep.csv", index=False)
    per_run_df.to_csv(f"{OUT}/isotropy_per_run_raw.csv", index=False)

    wil_df, fried_df = run_significance_tests(per_run_df)
    wil_df.to_csv(f"{OUT}/isotropy_wilcoxon_canon_vs_iso.csv", index=False)
    fried_df.to_csv(f"{OUT}/isotropy_friedman_all_modes.csv", index=False)

    print("\n== Structural bias point estimates ==")
    print(point_df.to_string(index=False))
    print("\n== Wilcoxon: canonical vs isotropic isotropy ==")
    print(wil_df.to_string(index=False))
    print(f"\nResults written to {OUT}/")
