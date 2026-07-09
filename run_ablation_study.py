# ============================================================
# run_ablation_study.py
#
# Calibration ablation (canonical vs. uncalibrated isotropic vs.
# calibrated isotropic) and population-size (SN) sensitivity
# sweep, using abc_core.py.
#
# Reproduces: calibration_ablation.csv, sn_sensitivity.csv
# ============================================================

import os
import time
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from abc_core import ABC, build_benchmark_suite, rank_biserial_effect_size

RUNS = 15
D_CALIBRATION = 30
FES_MULTIPLIER = 10000
SN_SWEEP_FUNCTIONS = ["Sphere", "BentCigar", "Griewank", "RotAckley"]
SN_VALUES = [20, 50, 80]
D_SN_SWEEP = 30
OUT = "./results"
os.makedirs(OUT, exist_ok=True)


def run_calibration_ablation():
    D = D_CALIBRATION
    max_fes = FES_MULTIPLIER * D
    suite = build_benchmark_suite(D)
    rows = []

    for fname, (func, bounds) in suite.items():
        t0 = time.time()
        canon_vals, uncal_vals, cal_vals = [], [], []
        for r in range(RUNS):
            seed = 7000 + r
            canon_vals.append(ABC(func, bounds, D, 50, max_fes, "canonical",
                                   np.random.default_rng(seed)).run()["best"])
            uncal_vals.append(ABC(func, bounds, D, 50, max_fes, "isotropic",
                                   np.random.default_rng(seed), iso_scale=1.0).run()["best"])
            cal_vals.append(ABC(func, bounds, D, 50, max_fes, "isotropic",
                                 np.random.default_rng(seed), iso_scale=None).run()["best"])

        canon_vals, uncal_vals, cal_vals = map(np.array, (canon_vals, uncal_vals, cal_vals))
        p_uncal_vs_cal = wilcoxon(uncal_vals, cal_vals)[1] if not np.allclose(uncal_vals, cal_vals) else 1.0

        rows.append({
            "Function": fname,
            "Canonical_Mean": np.mean(canon_vals),
            "Uncalibrated_Isotropic_Mean": np.mean(uncal_vals),
            "Calibrated_Isotropic_Mean": np.mean(cal_vals),
            "p(uncalibrated_vs_calibrated)": p_uncal_vs_cal,
            "effect(uncalibrated_vs_calibrated)": rank_biserial_effect_size(uncal_vals, cal_vals),
        })
        print(f"  [done] {fname:<12} took {time.time()-t0:.1f}s | p(uncal vs cal)={p_uncal_vs_cal:.4f}")

    return pd.DataFrame(rows)


def run_sn_sweep():
    D = D_SN_SWEEP
    max_fes = FES_MULTIPLIER * D
    suite = build_benchmark_suite(D)
    rows = []

    for SN in SN_VALUES:
        for fname in SN_SWEEP_FUNCTIONS:
            func, bounds = suite[fname]
            t0 = time.time()
            canon_vals, cal_vals = [], []
            for r in range(RUNS):
                seed = 7500 + r
                canon_vals.append(ABC(func, bounds, D, SN, max_fes, "canonical",
                                       np.random.default_rng(seed)).run()["best"])
                cal_vals.append(ABC(func, bounds, D, SN, max_fes, "isotropic",
                                     np.random.default_rng(seed)).run()["best"])

            canon_vals, cal_vals = np.array(canon_vals), np.array(cal_vals)
            try:
                p = wilcoxon(canon_vals, cal_vals)[1]
            except ValueError:
                p = 1.0
            direction = "canonical better" if np.mean(canon_vals) < np.mean(cal_vals) else "isotropic better"
            rows.append({
                "SN": SN, "Function": fname,
                "Canonical_Mean": np.mean(canon_vals), "Isotropic_Mean": np.mean(cal_vals),
                "Wilcoxon_p": p, "Direction": direction,
            })
            print(f"  [done] SN={SN:<4} {fname:<10} took {time.time()-t0:.1f}s | {direction}, p={p:.4f}")

    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("Calibration ablation...")
    cal_df = run_calibration_ablation()
    cal_df.to_csv(f"{OUT}/calibration_ablation.csv", index=False)

    print("\nSN sensitivity sweep...")
    sn_df = run_sn_sweep()
    sn_df.to_csv(f"{OUT}/sn_sensitivity.csv", index=False)

    print(f"\nComplete. Results in {OUT}/")
