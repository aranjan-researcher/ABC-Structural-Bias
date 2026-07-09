# ============================================================
# run_performance_comparison.py
#
# Full 15-function x 4-variant x 2-dimension performance
# comparison, using abc_core.py. Resumable: checkpoints per
# function so a disconnect only costs the current function.
#
# Reproduces: performance_comparison.csv,
#             wilcoxon_canonical_vs_isotropic.csv,
#             friedman_all_variants.csv
# ============================================================

import os
import time
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, rankdata

from abc_core import ABC, MODES, build_benchmark_suite, rank_biserial_effect_size

# ---- settings ----
RUNS = 15  # matches the replication count actually used for the reported results (Section 4.4 of the manuscript); increase to 30 for higher statistical power at proportionally higher compute cost
SN = 50
FES_MULTIPLIER = 10000
PERF_DIMS = [30, 50]
OUT = "./results"
os.makedirs(OUT, exist_ok=True)

PERF_CSV = f"{OUT}/performance_comparison.csv"
WIL_CSV = f"{OUT}/wilcoxon_canonical_vs_isotropic.csv"
FRIED_CSV = f"{OUT}/friedman_all_variants.csv"


def load_or_empty(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()

def already_done(df, D, fname):
    return len(df) > 0 and ((df.Dim == D) & (df.Function == fname)).any()

def append_row(path, row_dict):
    df = pd.DataFrame([row_dict])
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


if __name__ == "__main__":
    perf_df = load_or_empty(PERF_CSV)
    print(f"Resuming: {len(perf_df)} (Dim, Function) combinations already completed.")

    for D in PERF_DIMS:
        max_fes = FES_MULTIPLIER * D
        suite = build_benchmark_suite(D)
        print(f"\n{'='*60}\nDIMENSION {D}\n{'='*60}")

        for fname, (func, bounds) in suite.items():
            if already_done(perf_df, D, fname):
                print(f"  [skip] D={D} {fname}")
                continue

            t0 = time.time()
            vals = {m: [] for m in MODES}
            for r in range(RUNS):
                seed = 6000 + r
                for m in MODES:
                    rng = np.random.default_rng(seed)  # same seed across modes -> paired runs
                    vals[m].append(ABC(func, bounds, D, SN, max_fes, m, rng).run()["best"])

            row = {"Dim": D, "Function": fname}
            for m in MODES:
                row[f"{m}_Mean"] = np.mean(vals[m])
                row[f"{m}_Std"] = np.std(vals[m])
            append_row(PERF_CSV, row)
            perf_df = pd.concat([perf_df, pd.DataFrame([row])], ignore_index=True)

            c, i = np.array(vals["canonical"]), np.array(vals["isotropic"])
            try:
                _, p = wilcoxon(c, i)
            except ValueError:
                p = 1.0
            append_row(WIL_CSV, {
                "Dim": D, "Function": fname, "Wilcoxon_p_canon_vs_iso": p,
                "Effect_size": rank_biserial_effect_size(c, i),
                "Wins(canonical)": int(np.sum(c < i)),
                "Losses": int(np.sum(c > i)),
            })

            try:
                _, p_f = friedmanchisquare(*[vals[m] for m in MODES])
            except ValueError:
                p_f = 1.0
            ranks = np.array([rankdata([vals[m][r] for m in MODES]) for r in range(RUNS)])
            avg_ranks = ranks.mean(axis=0)
            append_row(FRIED_CSV, {
                "Dim": D, "Function": fname, "Friedman_p": p_f,
                **{f"AvgRank_{m}": avg_ranks[k] for k, m in enumerate(MODES)},
            })

            print(f"  [done] D={D} {fname:<12} took {time.time()-t0:.1f}s | "
                  f"canonical={row['canonical_Mean']:.3e} isotropic={row['isotropic_Mean']:.3e}")

    print(f"\nComplete. Results in {OUT}/")
