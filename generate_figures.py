# ============================================================
# generate_figures.py
#
# Produces the figures derivable directly from saved CSV results
# in ./results/ -- no re-computation needed. Run this after
# run_structural_bias_sweep.py has completed.
#
# For the remaining figures (convergence/boxplot grids, variance
# decay), which require fresh (small-scale) algorithm runs rather
# than reading saved CSVs, see generate_illustrative_figures.py.
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

from abc_core import MODES, MODE_LABELS

OUT = "./results"
FIG_OUT = "./figures"
os.makedirs(FIG_OUT, exist_ok=True)
SN = 50   # must match the SN used in run_structural_bias_sweep.py


def plot_dimension_scaling():
    path = f"{OUT}/structural_bias_dimension_sweep.csv"
    if not os.path.exists(path):
        print(f"  [skip] {path} not found -- run run_structural_bias_sweep.py first.")
        return
    df = pd.read_csv(path)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    metrics = [
        ("Isotropy_Ratio_SingleRun_Raw", "Isotropy ratio: single-run raw covariance"),
        ("Isotropy_Ratio_Pooled_Shrinkage", "Isotropy ratio: pooled, Ledoit-Wolf shrinkage"),
        ("KS_Fraction_Significant", "Fraction of dims significantly non-uniform"),
    ]
    for ax, (col, title) in zip(axes, metrics):
        for mode in MODES:
            sub = df[df.Mode == mode].sort_values("Dim")
            ax.plot(sub.Dim, sub[col], marker="o", label=MODE_LABELS[mode])
        ax.set_xlabel("Dimension D"); ax.set_ylabel(title)
        ax.set_xscale("log")
        if "Isotropy" in col:
            ax.set_yscale("log")
        ax.axvline(SN, color="gray", linestyle="--", alpha=0.6, label=f"D=SN ({SN})")
        ax.set_title(title, fontsize=9); ax.legend(fontsize=7)
    plt.tight_layout()
    out_path = f"{FIG_OUT}/dimension_scaling_diagnostic.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  saved {out_path}")


def plot_isotropy_trend():
    path = f"{OUT}/isotropy_per_run_raw.csv"
    if not os.path.exists(path):
        print(f"  [skip] {path} not found -- run run_structural_bias_sweep.py first.")
        return
    df = pd.read_csv(path)
    dims = sorted(df.Dim.unique())

    plt.figure(figsize=(7.5, 5))
    for m in MODES:
        means, los, his = [], [], []
        for D in dims:
            vals = df[(df.Dim == D) & (df.Mode == m)]["Shrinkage_Isotropy"].values
            mean = np.mean(vals)
            ci = 1.96 * np.std(vals) / np.sqrt(len(vals)) if len(vals) > 1 else 0
            means.append(mean); los.append(max(mean - ci, 1e-6)); his.append(mean + ci)
        plt.plot(dims, means, marker="o", label=MODE_LABELS[m])
        plt.fill_between(dims, los, his, alpha=0.15)
    plt.xscale("log"); plt.yscale("log")
    plt.xlabel("Dimension D (log)"); plt.ylabel("Shrinkage isotropy ratio (log, mean +/- 95% CI)")
    plt.title("Corrected isotropy ratio vs. dimension, all variants")
    plt.legend(fontsize=8)
    plt.tight_layout()
    out_path = f"{FIG_OUT}/isotropy_trend_with_CI.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  saved {out_path}")


def plot_isotropy_distributions_split():
    """Per-dimension boxplot distributions, split into two rows of 5
    panels each and stacked vertically (rather than one 10-panel-wide
    strip), so the figure has normal proportions and remains legible
    without a landscape/sideways page."""
    path = f"{OUT}/isotropy_per_run_raw.csv"
    if not os.path.exists(path):
        print(f"  [skip] {path} not found -- run run_structural_bias_sweep.py first.")
        return
    df = pd.read_csv(path)
    dims = sorted(df.Dim.unique())
    if len(dims) < 2:
        print("  [skip] need at least 2 dimensions to split into two rows.")
        return

    mid = len(dims) // 2 if len(dims) % 2 == 0 else (len(dims) + 1) // 2
    row_dims = [dims[:mid], dims[mid:]]
    row_paths = []

    for row_idx, row in enumerate(row_dims):
        fig, axes = plt.subplots(1, len(row), figsize=(3.2 * len(row), 4.5), sharey=True)
        if len(row) == 1:
            axes = [axes]
        for ax, D in zip(axes, row):
            sub = df[df.Dim == D]
            data = [sub[sub.Mode == m]["Shrinkage_Isotropy"].values for m in MODES]
            ax.boxplot(data)
            ax.set_xticks(range(1, len(MODES) + 1))
            ax.set_xticklabels([MODE_LABELS[m] for m in MODES], rotation=35, fontsize=6, ha="right")
            ax.set_yscale("log")
            ax.set_title(f"D={D}", fontsize=9)
        axes[0].set_ylabel("Per-run shrinkage isotropy ratio (log)")
        plt.tight_layout()
        row_path = f"{FIG_OUT}/_isodist_row{row_idx}.png"
        plt.savefig(row_path, dpi=150)
        plt.close()
        row_paths.append(row_path)

    # Stack the two row images vertically into one normally-proportioned figure
    imgs = [Image.open(p) for p in row_paths]
    max_w = max(im.width for im in imgs)
    total_h = sum(im.height for im in imgs)
    combined = Image.new("RGB", (max_w, total_h), "white")
    y = 0
    for im in imgs:
        combined.paste(im, (0, y))
        y += im.height

    out_path = f"{FIG_OUT}/isotropy_distributions_by_dimension_split.png"
    combined.save(out_path)
    for p in row_paths:
        os.remove(p)
    print(f"  saved {out_path}")


if __name__ == "__main__":
    print("Generating figures from saved CSV results...")
    plot_dimension_scaling()
    plot_isotropy_trend()
    plot_isotropy_distributions_split()
    print(f"\nDone. Figures in {FIG_OUT}/")
