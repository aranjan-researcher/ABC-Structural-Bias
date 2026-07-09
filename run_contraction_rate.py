# ============================================================
# run_contraction_rate.py
#
# Fits sigma^2(t) ~ sigma^2(0) * exp(-lambda*t) via log-linear
# regression on population variance decay, for all 4 variants at
# D=30 and D=50, using abc_core.py.
#
# Reproduces: contraction_rate_lambda.csv
# ============================================================

import os
import numpy as np
import pandas as pd

from abc_core import ABC, MODES, sphere

RUNS = 10
SN = 50
FES_MULTIPLIER = 10000
DIMS = [30, 50]
OUT = "./results"
os.makedirs(OUT, exist_ok=True)


def fit_lambda(var_curve):
    """Least-squares fit of log(variance) ~ -lambda*t + c, using
    only the portion above 1e-6 of the initial variance (below
    that, numerical floor rather than the exponential model
    dominates)."""
    var_curve = np.asarray(var_curve)
    var_curve = var_curve[var_curve > 1e-300]
    if len(var_curve) < 5:
        return np.nan, np.nan
    floor = var_curve[0] * 1e-6
    usable = var_curve[var_curve > floor]
    if len(usable) < 5:
        usable = var_curve

    t = np.arange(len(usable))
    y = np.log(usable)
    n = len(t)
    t_mean, y_mean = t.mean(), y.mean()
    Sxx = np.sum((t - t_mean) ** 2)
    slope = np.sum((t - t_mean) * (y - y_mean)) / Sxx
    y_pred = slope * t + (y_mean - slope * t_mean)
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y_mean) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return -slope, r2


if __name__ == "__main__":
    rows = []
    for D in DIMS:
        max_fes = FES_MULTIPLIER * D
        for mode in MODES:
            lambdas, r2s = [], []
            for r in range(RUNS):
                rng = np.random.default_rng(9500 + r)
                out = ABC(sphere, (-100, 100), D, SN, max_fes, mode, rng).run(track=True)
                lam, r2 = fit_lambda(out["var_curve"])
                if not np.isnan(lam):
                    lambdas.append(lam)
                    r2s.append(r2)
            rows.append({
                "Dim": D, "Mode": mode,
                "Mean_Lambda": np.mean(lambdas), "Std_Lambda": np.std(lambdas),
                "Mean_R2": np.mean(r2s), "N_runs_fitted": len(lambdas),
            })
            print(f"  D={D} {mode:<16}: lambda={np.mean(lambdas):.5f} "
                  f"+/- {np.std(lambdas):.5f}, R^2={np.mean(r2s):.4f}")

    pd.DataFrame(rows).to_csv(f"{OUT}/contraction_rate_lambda.csv", index=False)
    print(f"\nComplete. Results in {OUT}/")
