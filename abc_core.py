# ============================================================
# abc_core.py -- Canonical ABC family, benchmark suite, and
# structural-bias metrics used throughout this study.
#
# This is the single source of truth for the algorithm
# implementation. Every analysis script (structural bias sweep,
# performance comparison, ablation study, contraction rate
# fitting, figure generation) imports from here rather than
# redefining the algorithm -- avoiding the drift between
# near-duplicate copies that accumulated during development.
#
# Four variants are implemented, sharing IDENTICAL employed-bee /
# onlooker-bee (proper roulette wheel, SN repetitions) / scout-bee
# structure. Only the perturbation formula differs:
#
#   canonical:        Eq. (3), single coordinate perturbed
#   isotropic:         full-vector perturbation, step-size
#                      calibrated (scale = 1/sqrt(D)) so total
#                      per-visit variance injection matches
#                      canonical's
#   gbest_canonical:   canonical + a gbest-directed pull term
#                      (Zhu & Kwong 2010 style)
#   gbest_isotropic:   isotropic analog of the above
# ============================================================

import numpy as np
from scipy.stats import entropy, kstest
from scipy.linalg import orth
from sklearn.covariance import LedoitWolf

MODES = ["canonical", "isotropic", "gbest_canonical", "gbest_isotropic"]
MODE_LABELS = {
    "canonical": "Canonical ABC",
    "isotropic": "Isotropic (calibrated)",
    "gbest_canonical": "Gbest-ABC (canonical)",
    "gbest_isotropic": "Gbest-ABC (isotropic)",
}


def fitness_transform(f):
    return 1.0 / (1.0 + f) if f >= 0 else 1.0 + abs(f)


class ABC:
    """Canonical ABC family with four interchangeable perturbation
    operators. See module docstring for the calibration rationale.
    """

    def __init__(self, func, bounds, D, SN, max_fes, mode, rng, iso_scale=None):
        assert mode in MODES, f"mode must be one of {MODES}"
        self.func = func
        self.lb, self.ub = bounds
        self.D, self.SN, self.max_fes, self.mode = D, SN, max_fes, mode
        self.limit = SN * D  # standard abandonment-limit heuristic
        self.rng = rng
        # iso_scale=None -> calibrated default (1/sqrt(D)); pass
        # iso_scale=1.0 for the uncalibrated variant used in the
        # calibration ablation.
        self.iso_scale = (1.0 / np.sqrt(D)) if iso_scale is None else iso_scale

    def _perturb(self, X, i, gbest):
        others = np.arange(self.SN)
        others = others[others != i]
        k = others[self.rng.integers(len(others))]
        v = X[i].copy()

        if self.mode in ("canonical", "gbest_canonical"):
            j = self.rng.integers(self.D)
            phi = self.rng.uniform(-1, 1)
            v[j] = X[i, j] + phi * (X[i, j] - X[k, j])
            if self.mode == "gbest_canonical":
                psi = self.rng.uniform(0, 1.5)
                v[j] += psi * (gbest[j] - X[i, j])
        else:
            phi = self.rng.uniform(-1, 1, self.D) * self.iso_scale
            v = X[i] + phi * (X[i] - X[k])
            if self.mode == "gbest_isotropic":
                psi = self.rng.uniform(0, 1.5, self.D) * self.iso_scale
                v = v + psi * (gbest - X[i])

        return np.clip(v, self.lb, self.ub)  # explicit boundary handling

    def run(self, flat_fitness=False, track=False, log_points=60):
        """flat_fitness=True: objective is ignored and every
        perturbation is accepted unconditionally, isolating the
        operator's own geometry from selection pressure (used for
        structural-bias quantification under flat-fitness
        conditions, Section 4.6 of the manuscript).
        """
        X = self.rng.uniform(self.lb, self.ub, (self.SN, self.D))
        X0 = X.copy()
        f = np.zeros(self.SN) if flat_fitness else np.array([self.func(x) for x in X])
        trial = np.zeros(self.SN, dtype=int)
        fes = 0 if flat_fitness else self.SN

        best_curve, var_curve = [], []
        budget = self.max_fes
        log_every = max(1, budget // log_points)
        next_log = log_every

        def accept(i, v, fv):
            if flat_fitness or fv < f[i]:
                X[i], f[i], trial[i] = v, fv, 0
                return True
            trial[i] += 1
            return False

        gen = 0
        max_gens = 10 ** 9  # flat_fitness loop is bounded by caller via max_fes-as-gens
        while (flat_fitness and gen < self.max_fes) or (not flat_fitness and fes < self.max_fes):
            gen += 1
            gbest = X[np.argmin(f)].copy()

            for i in range(self.SN):
                if not flat_fitness and fes >= self.max_fes:
                    break
                v = self._perturb(X, i, gbest)
                fv = 0.0 if flat_fitness else self.func(v)
                if not flat_fitness:
                    fes += 1
                accept(i, v, fv)
                if track and not flat_fitness and fes >= next_log:
                    best_curve.append(np.min(f))
                    var_curve.append(np.sum(np.var(X, axis=0)))
                    next_log += log_every

            fit = np.array([fitness_transform(v) for v in f])
            probs = fit / fit.sum() if fit.sum() > 0 else np.ones(self.SN) / self.SN
            for _ in range(self.SN):
                if not flat_fitness and fes >= self.max_fes:
                    break
                i = self.rng.choice(self.SN, p=probs)
                v = self._perturb(X, i, gbest)
                fv = 0.0 if flat_fitness else self.func(v)
                if not flat_fitness:
                    fes += 1
                accept(i, v, fv)
                if track and not flat_fitness and fes >= next_log:
                    best_curve.append(np.min(f))
                    var_curve.append(np.sum(np.var(X, axis=0)))
                    next_log += log_every

            if not flat_fitness:
                for i in range(self.SN):
                    if trial[i] >= self.limit and fes < self.max_fes:
                        X[i] = self.rng.uniform(self.lb, self.ub, self.D)
                        f[i] = self.func(X[i])
                        trial[i] = 0
                        fes += 1  # scout evaluations count against the FE budget

        return {
            "best": np.min(f) if not flat_fitness else None,
            "X_final": X, "X0": X0,
            "best_curve": np.array(best_curve), "var_curve": np.array(var_curve),
        }


# ============================================================
# BENCHMARK SUITE (15 functions)
#
# HONEST LIMITATION: Hybrid and Composition are simplified
# stand-ins (a straight combination of two base landscapes), not
# the full CEC-2013 hybrid/composition definitions (which require
# sub-population shuffling and per-component weighting/bias
# parameters). Sphere/Elliptic/BentCigar/Discus/Rosenbrock/
# Rastrigin/Griewank/Ackley follow standard CEC-style definitions
# and bounds.
# ============================================================

def sphere(x): return np.sum(x ** 2)

def elliptic(x):
    D = len(x); i = np.arange(D)
    return np.sum((1e6) ** (i / (D - 1)) * x ** 2)

def bent_cigar(x): return x[0] ** 2 + 1e6 * np.sum(x[1:] ** 2)
def discus(x): return 1e6 * x[0] ** 2 + np.sum(x[1:] ** 2)
def rosenbrock(x): return np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1) ** 2)
def rastrigin(x): return np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x) + 10)

def griewank(x):
    D = len(x)
    return np.sum(x ** 2) / 4000 - np.prod(np.cos(x / np.sqrt(np.arange(1, D + 1)))) + 1

def ackley(x):
    return (-20 * np.exp(-0.2 * np.sqrt(np.mean(x ** 2)))
            - np.exp(np.mean(np.cos(2 * np.pi * x))) + 20 + np.e)

def hybrid(x):
    split = len(x) // 2
    return rastrigin(x[:split]) + ackley(x[split:])  # SIMPLIFIED stand-in

def composition(x):
    return 0.4 * sphere(x) + 0.3 * rastrigin(x) + 0.3 * ackley(x)  # SIMPLIFIED stand-in


def make_rotation_matrix(D, seed):
    """Seeded, reproducible random orthogonal matrix via QR
    decomposition of a Gaussian random matrix."""
    rng = np.random.default_rng(seed)
    return orth(rng.standard_normal((D, D)))


def build_benchmark_suite(D, rotation_seed=2026):
    R = make_rotation_matrix(D, rotation_seed)
    rot = lambda f: (lambda x: f(R @ x))
    return {
        "Sphere":       (sphere,      (-100, 100)),
        "Elliptic":     (elliptic,    (-100, 100)),
        "BentCigar":    (bent_cigar,  (-100, 100)),
        "Discus":       (discus,      (-100, 100)),
        "Rosenbrock":   (rosenbrock,  (-30, 30)),
        "Rastrigin":    (rastrigin,   (-5.12, 5.12)),
        "Griewank":     (griewank,    (-600, 600)),
        "Ackley":       (ackley,      (-32.768, 32.768)),
        "Hybrid":       (hybrid,      (-5, 5)),
        "Composition":  (composition, (-5, 5)),
        "RotSphere":    (rot(sphere),     (-100, 100)),
        "RotRosen":     (rot(rosenbrock), (-30, 30)),
        "RotRastrigin": (rot(rastrigin),  (-5.12, 5.12)),
        "RotAckley":    (rot(ackley),     (-32.768, 32.768)),
        "RotElliptic":  (rot(elliptic),   (-100, 100)),
    }


# ============================================================
# STRUCTURAL BIAS METRICS
# ============================================================

def kl_divergence_from_uniform(X, bounds, bins=20):
    """Genuine discrete KL divergence against a uniform histogram
    reference -- provably >= 0 (Gibbs' inequality). Replaces the
    original manuscript's differential-entropy-based metric, which
    is unbounded below and produced negative "KL divergence"
    values in the original Table 3."""
    D = X.shape[1]
    kl = 0.0
    for j in range(D):
        hist, _ = np.histogram(X[:, j], bins=bins, range=bounds)
        P = hist / np.sum(hist)
        U = np.ones_like(P) / len(P)
        kl += entropy(P + 1e-12, U + 1e-12)
    return kl / D


def isotropy_ratio_raw(X):
    """Raw sample-covariance isotropy ratio. Numerically unstable
    once the sample size approaches the dimensionality -- kept
    here only for direct comparison against the original
    manuscript's methodology, not as the corrected estimate."""
    eigvals = np.clip(np.linalg.eigvalsh(np.cov(X.T)), 1e-12, None)
    return eigvals.max() / eigvals.min()


def isotropy_ratio_shrinkage(X):
    """Ledoit-Wolf shrinkage covariance isotropy ratio -- stable
    even when the sample size is comparable to or smaller than the
    dimensionality. This is the corrected estimate used throughout
    the revised analysis."""
    cov = LedoitWolf().fit(X).covariance_
    eigvals = np.clip(np.linalg.eigvalsh(cov), 1e-12, None)
    return eigvals.max() / eigvals.min()


def centroid_drift(X0, XT):
    return np.linalg.norm(np.mean(XT, axis=0) - np.mean(X0, axis=0))


def ks_fraction_significant(X, bounds, alpha=0.05):
    """Formal per-dimension Kolmogorov-Smirnov test against
    Uniform(lb, ub); returns the fraction of dimensions with a
    significant departure from uniform."""
    lb, ub = bounds
    D = X.shape[1]
    n_sig = 0
    for j in range(D):
        _, p = kstest(X[:, j], "uniform", args=(lb, ub - lb))
        if p < alpha:
            n_sig += 1
    return n_sig / D


def rank_biserial_effect_size(a, b):
    """Matched-pairs rank-biserial correlation for a paired
    Wilcoxon comparison."""
    from scipy.stats import rankdata
    diffs = np.array(a) - np.array(b)
    nz = diffs[diffs != 0]
    if len(nz) == 0:
        return 0.0
    ranks = rankdata(np.abs(nz))
    r_plus = ranks[nz > 0].sum()
    r_minus = ranks[nz < 0].sum()
    return (r_plus - r_minus) / (r_plus + r_minus)
