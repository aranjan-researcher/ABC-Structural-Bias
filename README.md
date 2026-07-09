# Structural Bias in the Artificial Bee Colony Algorithm

Replication package for *"Structural Bias in the Artificial Bee Colony
Algorithm: Disentangling Estimation Artifacts from Genuine Anisotropy"*.

This repository contains the complete analysis code, the LaTeX source of
the manuscript, and the figures used in the paper. Every number and figure
reported in the manuscript was produced by the scripts in `src/`.

## Repository structure

```
abc-structural-bias/
├── src/
│   ├── abc_core.py                      Core module: the ABC algorithm
│   │                                     (4 variants), the 15-function
│   │                                     benchmark suite, and structural-
│   │                                     bias metrics. Every other script
│   │                                     imports from here -- this is the
│   │                                     single source of truth for the
│   │                                     algorithm implementation.
│   │
│   ├── run_structural_bias_sweep.py     Dimension sweep (D=2 to 500) +
│   │                                     Wilcoxon/Friedman significance
│   │                                     testing on the isotropy ratio.
│   │
│   ├── run_performance_comparison.py    15-function x 4-variant performance
│   │                                     comparison at D=30, D=50.
│   │                                     Resumable (checkpoints per
│   │                                     function).
│   │
│   ├── run_ablation_study.py            Calibration ablation (is the
│   │                                     isotropic variant's 1/sqrt(D)
│   │                                     step-size calibration necessary?)
│   │                                     and population-size (SN)
│   │                                     sensitivity sweep.
│   │
│   ├── run_contraction_rate.py          Fits an exponential contraction
│   │                                     rate (lambda) to population
│   │                                     variance decay, all 4 variants.
│   │
│   ├── generate_figures.py              Figures derivable from saved CSVs
│   │                                     alone (fast, no recomputation).
│   │
│   └── generate_illustrative_figures.py Figures requiring fresh (small-
│                                         scale) runs: convergence curves,
│                                         boxplots, variance decay.
│
├── paper/
│   ├── manuscript.tex                   Full manuscript source (elsarticle)
│   ├── references.bib                   Complete bibliography (70 entries)
│   └── figures/                         The exact figures used in the
│                                         submitted manuscript
│
├── results/                             CSV outputs land here (gitignored
│                                         by default; see .gitignore)
├── figures/                             Regenerated PNG outputs land here
├── requirements.txt
├── LICENSE                              MIT
├── CITATION.cff
└── .gitignore
```

## Installation

```bash
git clone https://github.com/YOUR-USERNAME/abc-structural-bias.git
cd abc-structural-bias
pip install -r requirements.txt
```

Requires Python >= 3.9. No GPU is used or needed anywhere in this codebase
(it is pure NumPy/SciPy/scikit-learn) -- if running in a cloud notebook
environment, a CPU-only runtime is sufficient and will not be any slower
than a GPU runtime.

## Reproducing the results

All scripts are run from the repository root, e.g.:

```bash
python3 src/run_structural_bias_sweep.py
```

Run in this order:

1. **`run_structural_bias_sweep.py`** -- produces
   `results/structural_bias_dimension_sweep.csv`,
   `results/isotropy_per_run_raw.csv`,
   `results/isotropy_wilcoxon_canon_vs_iso.csv`,
   `results/isotropy_friedman_all_modes.csv`.
   Cheap: flat-fitness evaluation only, no real benchmark functions
   evaluated. Expect roughly 1-2 hours at the default settings
   (R=30, SN=50, D up to 500).

2. **`run_performance_comparison.py`** -- produces
   `results/performance_comparison.csv`,
   `results/wilcoxon_canonical_vs_isotropic.csv`,
   `results/friedman_all_variants.csv`.
   **This is the expensive step.** At the default settings (R=15,
   SN=50, FEs=10<sup>4</sup>&times;D, 15 functions x 4 variants x 2
   dimensions) this covers 720 million+ function evaluations and can
   take many hours on a single machine. It checkpoints to CSV after
   every function, so it is safe to stop and resume -- rerunning the
   script will skip any (dimension, function) pair already recorded.
   Reduce `RUNS` at the top of the script for a faster, lower-power run.

3. **`run_ablation_study.py`** and **`run_contraction_rate.py`** can run
   in either order, independently of steps 1-2. Both are comparatively
   cheap (a few hours and ~30 minutes respectively at default settings).

4. **`generate_figures.py`** -- run after step 1 completes. Fast (reads
   CSVs only).

5. **`generate_illustrative_figures.py`** -- can run independently of
   the other scripts, but is itself expensive (re-runs the algorithm at
   a small replication count purely to produce representative
   convergence/boxplot shapes). At the default `RUNS_FOR_FIGURES=5`,
   expect roughly 2-4 hours. **These figures illustrate shape only --
   the statistical claims in the paper come from steps 1-2, not from
   this script.**

## Key methodological notes

- **Calibration.** The isotropic variant's perturbation is scaled by
  `1/sqrt(D)` so that its total per-visit variance injection matches
  canonical ABC's single-coordinate update (see `abc_core.py`,
  `ABC.__init__`). An ablation against the uncalibrated version (scale
  = 1) is in `run_ablation_study.py`; it found the calibration choice
  materially affects outcomes on 9 of 15 benchmark functions.
- **Isotropy estimation.** Both the raw sample-covariance isotropy ratio
  and a Ledoit-Wolf shrinkage estimate are computed throughout. The raw
  estimate becomes numerically unstable once the population size (`SN`)
  approaches the dimensionality (`D`) -- this instability, not a
  genuine algorithmic effect, is responsible for the extreme (order
  10<sup>14</sup>) isotropy ratios visible under raw estimation once D
  approaches SN. See `abc_core.py`, `isotropy_ratio_raw` vs.
  `isotropy_ratio_shrinkage`, and Section 3.6 of the manuscript.
- **Statistical testing.** Paired Wilcoxon signed-rank tests are used
  throughout, with a Holm-Bonferroni correction applied wherever
  multiple simultaneous comparisons are performed (the ten-dimension
  structural-bias sweep). Friedman tests with correctly-paired per-run
  rankings are used when comparing all four variants simultaneously.
- **Reproducibility.** All random number generation uses seeded
  `numpy.random.default_rng` instances. Paired algorithm comparisons
  within a run use independent generator instances seeded identically,
  so both variants see the same initial population per run without one
  algorithm's draws affecting the other's random stream.

## Known limitations

- `Hybrid` and `Composition` in the benchmark suite are simplified
  stand-ins (a direct combination of two base landscapes), not the full
  CEC-2013 definitions, which require sub-population shuffling and
  per-component weighting/bias parameters.
- Performance comparisons are evaluated at D=30 and D=50 only; dimensional
  scaling of the *performance gap* specifically (as opposed to the
  structural-bias metrics, characterized across D=2-500) is not
  separately assessed at additional dimensions.
- Independent validation via the BIAS Toolbox (Vermetten et al., 2022)
  was attempted but not completed -- the toolbox's R-based statistical
  test suite installed and ran successfully, but its classification-model
  retrieval (hosted externally via Figshare) could not be completed in
  our compute environment. The diagnostics reported in this repository
  (shrinkage covariance estimation, Kolmogorov-Smirnov testing,
  Holm-Bonferroni correction) were developed independently of this
  attempt.

## Building the paper

```bash
cd paper
pdflatex manuscript.tex
bibtex manuscript
pdflatex manuscript.tex
pdflatex manuscript.tex
```

Requires the `elsarticle` document class (standard in most TeX
distributions and on Overleaf).

## Citation

See `CITATION.cff`. If you use this code, please cite the associated
manuscript.

## License

MIT. See `LICENSE`.
