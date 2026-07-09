# ============================================================
# generate_illustrative_figures.py
#
# Produces the figures that require fresh (small-scale) algorithm
# runs rather than reading saved CSVs: population variance decay,
# convergence curves, and final-value boxplots across all 15
# benchmark functions at D=30 and D=50.
#
# IMPORTANT: RUNS_FOR_FIGURES is deliberately small (5 by default).
# These figures are for illustrating SHAPE, not for citing exact
# statistics -- the statistical claims in the paper come from the
# properly-powered run_performance_comparison.py (R=15) and
# run_structural_bias_sweep.py (R=30). Do not read precise values
# off these figures as if they were the reported statistics; use
# performance_comparison.csv / wilcoxon_canonical_vs_isotropic.csv
# for that.
#
# Runtime: with RUNS_FOR_FIGURES=5, expect roughly 2-4 hours for
# the full run (15 functions x 4 variants x 2 dimensions x 5 runs
# at full FEs budget). Lower RUNS_FOR_FIGURES or FES_MULTIPLIER for
# a faster, lower-fidelity preview.
# ============================================================

import os
import time
import numpy as np
import matplotlib.pyplot as plt

from abc_core import ABC, MODES, MODE_LABELS, build_benchmark_suite, sphere

RUNS_FOR_FIGURES = 5
DIMS = [30, 50]
SN = 50
FES_MULTIPLIER = 10000

FUNCTIONS_15 = [
    "Sphere", "Elliptic", "BentCigar", "Discus", "Rosenbrock",
    "Rastrigin", "Griewank", "Ackley", "Hybrid", "Composition",
    "RotSphere", "RotRosen", "RotRastrigin", "RotAckley", "RotElliptic",
]
ROTATED_ONLY = ["RotSphere", "RotRosen", "RotRastrigin", "RotAckley", "RotElliptic"]

FIG_OUT = "./figures"
os.makedirs(FIG_OUT, exist_ok=True)


def plot_variance_decay():
    fig, axes = plt.subplots(1, len(DIMS), figsize=(6 * len(DIMS), 4.5))
    if len(DIMS) == 1:
        axes = [axes]
    for ax, D in zip(axes, DIMS):
        max_fes = FES_MULTIPLIER * D
        for m in MODES:
            rng = np.random.default_rng(8000)
            out = ABC(sphere, (-100, 100), D, SN, max_fes, m, rng).run(track=True)
            ax.plot(out["var_curve"], label=MODE_LABELS[m])
        ax.set_yscale("log")
        ax.set_xlabel("Logged interval"); ax.set_ylabel("Population variance (log)")
        ax.set_title(f"Variance decay on Sphere (D={D})")
        ax.legend(fontsize=8)
    plt.tight_layout()
    path = f"{FIG_OUT}/fig2_variance_decay.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  saved {path}")


def collect_curves_and_finals(D, suite):
    max_fes = FES_MULTIPLIER * D
    curves = {fname: {m: [] for m in MODES} for fname in suite}
    finals = {fname: {m: [] for m in MODES} for fname in suite}

    for fname, (func, bounds) in suite.items():
        t0 = time.time()
        for r in range(RUNS_FOR_FIGURES):
            seed = 8100 + r
            for m in MODES:
                rng = np.random.default_rng(seed)
                out = ABC(func, bounds, D, SN, max_fes, m, rng).run(track=True)
                curves[fname][m].append(out["best_curve"])
                finals[fname][m].append(out["best"])
        print(f"    D={D} {fname:<12} took {time.time()-t0:.1f}s")

    return curves, finals


def plot_convergence_grid(curves, function_list, D, out_name, title):
    n = len(function_list)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3.2))
    axes = np.atleast_2d(axes)
    for idx in range(nrows * ncols):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        if idx >= n:
            ax.axis("off")
            continue
        fname = function_list[idx]
        for m in MODES:
            all_curves = curves[fname][m]
            min_len = min(len(c_) for c_ in all_curves)
            if min_len == 0:
                continue
            mean_curve = np.mean([c_[:min_len] for c_ in all_curves], axis=0)
            ax.plot(mean_curve, label=MODE_LABELS[m], linewidth=1)
        ax.set_yscale("log")
        ax.set_title(fname, fontsize=9)
        if idx == 0:
            ax.legend(fontsize=6)
    fig.suptitle(f"{title} (D={D})", fontsize=13)
    plt.tight_layout()
    path = f"{FIG_OUT}/{out_name}_D{D}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  saved {path}")


def plot_boxplot_grid(finals, function_list, D, out_name, title):
    n = len(function_list)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3.2))
    axes = np.atleast_2d(axes)
    for idx in range(nrows * ncols):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        if idx >= n:
            ax.axis("off")
            continue
        fname = function_list[idx]
        data = [finals[fname][m] for m in MODES]
        ax.boxplot(data)
        ax.set_xticks(range(1, len(MODES) + 1))
        ax.set_xticklabels(["Canon", "Iso", "GB-C", "GB-I"], fontsize=7)
        ax.set_yscale("log")
        ax.set_title(fname, fontsize=9)
    fig.suptitle(f"{title} (D={D})", fontsize=13)
    plt.tight_layout()
    path = f"{FIG_OUT}/{out_name}_D{D}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  saved {path}")


if __name__ == "__main__":
    print(f"Collecting illustrative data: RUNS_FOR_FIGURES={RUNS_FOR_FIGURES}, DIMS={DIMS}")
    print("(Small on purpose -- for figure shape only. Statistical claims come "
          "from run_performance_comparison.py and run_structural_bias_sweep.py.)\n")

    plot_variance_decay()

    for D in DIMS:
        suite = build_benchmark_suite(D)
        print(f"\n-- Dimension {D} --")
        curves, finals = collect_curves_and_finals(D, suite)

        plot_convergence_grid(curves, FUNCTIONS_15, D, "fig3_5_convergence_grid",
                               "Convergence across benchmark functions, all 4 variants")
        plot_boxplot_grid(finals, FUNCTIONS_15, D, "fig4_6_boxplot_grid",
                           "Final objective values, all 4 variants")
        plot_convergence_grid(curves, ROTATED_ONLY, D, "fig7_rotated_convergence_grid",
                               "Rotated benchmark convergence")
        plot_boxplot_grid(finals, ROTATED_ONLY, D, "fig7_rotated_boxplot_grid",
                           "Rotated benchmark final values")

    print(f"\nDone. Figures in {FIG_OUT}/")
