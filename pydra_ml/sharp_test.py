"""Split-HAlf RePeated (SHARP) significance test for comparing cross-validated
model performance.

Standard cross-validation only yields fold-level performance estimates whose
variance and between-fold correlation cannot both be estimated without
strong assumptions (Bengio & Grandvalet, 2004), which is why common tests
(e.g. the paired t-test across folds) underestimate variance and inflate
false positives. SHARP resolves this non-identifiability: in each of J
repetitions, it randomly splits the data into two disjoint halves A and B
and runs cross-validation independently within each half. The within-
repetition A/B statistics are independent (disjoint data), while
across-repetition statistics are correlated (data is reused across
repetitions), which makes the variance and correlation separately
identifiable.

Reference: Zeng, T., Li, H., Zhang, S. et al., Yeo, B.T.T. (2026),
"Spurious model comparisons are widespread in biomedical artificial
intelligence", bioRxiv, Methods Section 4.6.
https://doi.org/10.64898/2026.05.17.724301

======================================================================
EXPERIMENTAL -- READ THE CALIBRATION NUMBERS BELOW BEFORE RELYING ON IT
======================================================================

What is implemented
-------------------
The paper describes several ways to estimate the two nuisance parameters
(sigma2, rho) of the covariance structure above; it selects the *score
test* on the basis of a toy simulation (its Fig. S11) and uses that
variant for every result it reports. This module implements that score
test:

1. Pin the mean at the null (mu = 0) and maximize the Gaussian
   log-likelihood of D over (sigma2, rho), giving (sigma2_0, rho_0).
2. Z = D-bar / sqrt(sigma2_0 * (1 / (2J) + (J - 1) / J * rho_0)),
   which is the paper's score statistic U(0) / sqrt(I(0)) written out.
3. Two-sided p-value 2 * (1 - Phi(|Z|)); the confidence interval is
   obtained by inverting the same test (the set of mu0 that would not be
   rejected), so the interval and the p-value always agree.

Two deliberate departures from a literal transcription of the paper's
implementation, both of which leave the estimator itself unchanged:

* Rather than forming and inverting a 2J x 2J matrix, log|Sigma| and the
  quadratic form are evaluated in closed form from the eigenstructure of
  the covariance (see `rho_bounds` and `_neg_profile_nll`).
* Rather than running a general optimizer over both parameters, sigma2 is
  concentrated out analytically -- it has a closed-form conditional
  maximizer for any rho -- which reduces the fit to an exact
  one-dimensional search. This gives the same maximizer as a joint
  optimization but cannot stall or converge to a boundary. The paper's
  method-of-moments estimates are still computed (they are reported on
  the result as `sigma2_mom` / `rho_mom`, and seed the search), but the
  method-of-moments Wald test itself is not exposed: in our simulations
  it is badly anti-conservative at small rho (FPR up to 0.40 at rho=0.01,
  J=300, where its rho estimate is noisier than rho itself and the
  implied variance collapses).

This replaces an earlier closed-form REML-type estimator in this module
that was derived without access to the paper's estimating equations and
was anti-conservative (FPR up to ~3-4x nominal) for rho in [0.05, 0.2].
That failure mode is gone; see the numbers below.

rho is limited to [0, 0.499], as in the authors' code. The model also allows
slightly negative values, but repetitions share data and so are not expected
to be negatively correlated.

Training size
-------------
Each repetition cross-validates inside a random half of the data, so models
train on 0.5 * (1 - 1 / n_folds) of the rows: 40% with 5 folds. The test
compares the models at that training size. The ranking can differ with all
the data, above all when one model gains more from extra rows than the other.

How well it is calibrated (our own simulations, not the paper's)
----------------------------------------------------------------
All numbers below come from sampling the statistics directly from the assumed
covariance structure with mu = 0 and sigma2 = 1, the paper's own toy scheme.
Observed false positive rate at alpha = 0.05, 20000 draws per cell:

    rho        J=10    J=20    J=30    J=60   J=100   J=200   J=300
    0.00    0.000   0.000   0.000   0.000   0.000   0.000   0.000
    0.01    0.000   0.000   0.000   0.000   0.000   0.000   0.000
    0.02    0.000   0.000   0.000   0.000   0.000   0.001   0.001
    0.03    0.000   0.000   0.000   0.001   0.001   0.003   0.005
    0.05    0.001   0.001   0.001   0.003   0.006   0.010   0.015
    0.07    0.001   0.002   0.003   0.006   0.011   0.019   0.027
    0.10    0.002   0.004   0.007   0.014   0.021   0.032   0.036
    0.12    0.003   0.007   0.010   0.016   0.026   0.039   0.040
    0.15    0.006   0.012   0.017   0.028   0.035   0.039   0.044
    0.17    0.007   0.014   0.020   0.031   0.036   0.048   0.048
    0.20    0.009   0.020   0.026   0.036   0.045   0.045   0.046
    0.25    0.017   0.029   0.034   0.041   0.045   0.049   0.046
    0.30    0.024   0.036   0.042   0.044   0.048   0.048   0.049
    0.35    0.028   0.040   0.044   0.045   0.051   0.048   0.048
    0.40    0.036   0.045   0.047   0.048   0.046   0.050   0.053
    0.45    0.040   0.046   0.047   0.049   0.048   0.051   0.047
    0.49    0.043   0.048   0.046   0.048   0.048   0.050   0.050

Reading that table:

* The test never clearly over-rejects on the grid. The largest cell is 0.053.
* It is *conservative*, sometimes drastically so, when the true
  between-repetition correlation is small, and the smaller J is the wider
  that region gets. The false positive rate is within about 20% of
  nominal for rho >= 0.35 at J = 10, rho >= 0.25 at J = 20-30,
  rho >= 0.15 at J = 60-100, and rho >= 0.12 at J = 200-300; below that
  it falls away, reaching effectively zero for rho <= 0.03 at every J
  tested.
* This is a property of the score test, not of a numerical shortcut:
  fixing mu at the null lets a large |D-bar| be explained by a larger
  rho, which inflates the standard error in step with the numerator.
  Conservative rejection is the safe direction for a significance claim,
  but it is bought with power.

The power cost is real. Setting mu to the value at which a test with
oracle knowledge of Var(D-bar) would have exactly 80% power, and
measuring what this test actually achieves (20000 draws per cell):

    rho        J=10    J=20    J=30    J=60   J=100   J=200   J=300
    0.00    0.011   0.003   0.001   0.000   0.000   0.000   0.000
    0.05    0.086   0.139   0.179   0.268   0.357   0.467   0.537
    0.10    0.203   0.329   0.396   0.518   0.590   0.670   0.709
    0.20    0.416   0.559   0.627   0.703   0.735   0.767   0.784
    0.30    0.550   0.670   0.713   0.757   0.770   0.785   0.793
    0.45    0.663   0.738   0.758   0.779   0.785   0.799   0.800

So a difference that an oracle test would detect 4 times in 5 may be
missed here nearly always when rho is near zero.

One further property worth knowing: the statistic does not diverge. |Z|
plateaus at roughly sqrt(J + 1), so the two-sided p-value has a floor of
about 2 * (1 - Phi(sqrt(J + 1))) -- see `smallest_meaningful_p_value`.
At J = 2 that floor is above 0.05, which `sharp_test` warns about.

Correctness checks on the implementation itself, beyond the calibration
simulations: the closed-form log-determinant and quadratic form agree
with literal 2J x 2J `slogdet`/`solve` to floating-point precision, and
the one-dimensional fit agrees with an exhaustive 200,000-point scan of
the profile likelihood to within 1e-9 in log-likelihood (5e-15 in a wider
offline sweep over J = 3 ... 300). Both are asserted in
`pydra_ml/tests/test_sharp.py`.

Why the experimental gate stays
-------------------------------
`sharp_test` / `sharp_compare` still require `experimental=True`. The
reason has changed but has not gone away:

* The method comes from a preprint that has not been peer reviewed. The z
  values and p-values here match the reference values that the authors
  publish with their own package, sharp-cv
  (https://github.com/TianCZeng/sharp-cv), which appeared after this module
  was written.
* More concretely, the test is simply not calibrated at its nominal level
  over much of the parameter space. A p-value from it is not a p-value in
  the usual sense unless the fitted rho is comfortably inside the
  near-nominal region above; elsewhere it is an upper bound on one, and
  the corresponding loss of power is severe.

What that means in practice: a *rejection* from this test is meaningful
(the test does not over-reject anywhere we measured), while a
*non-rejection* is weak evidence -- especially at small J or small fitted
rho, where the test has very little power. Check `result.rho` and
`result.n_repeats` against the table above before reading anything into a
null result.
"""

import dataclasses
import typing as ty
import warnings

import numpy as np
from scipy import optimize, stats


@dataclasses.dataclass
class SharpTestResult:
    """Result of the SHARP test for a mean cross-validated performance
    difference between two models.

    :ivar mean_diff: D-bar, the estimated mean performance difference
        (model 1 minus model 2). This is both the GLS and the ML estimate
        of mu, and equals the plain average of all 2J half-statistics.
    :ivar z: test statistic, asymptotically standard normal under the null.
    :ivar p_value: two-sided p-value, 2 * (1 - Phi(|z|)).
    :ivar ci: (1 - alpha) confidence interval, obtained by inverting the
        same test (the set of mu0 that would not be rejected).
    :ivar sigma2: fitted per-repetition variance under the null.
    :ivar rho: fitted between-repetition correlation under the null.
    :ivar n_repeats: J, the number of split-half repetitions.
    :ivar sigma2_mom: method-of-moments variance estimate (always reported;
        it is what the score test's optimizer is initialized from).
    :ivar rho_mom: method-of-moments correlation estimate, unclipped, so it
        can fall outside the range in which Sigma is positive definite.
    """

    mean_diff: float
    z: float
    p_value: float
    ci: ty.Tuple[float, float]
    sigma2: float
    rho: float
    n_repeats: int
    sigma2_mom: float
    rho_mom: float


def rho_bounds(n_repeats):
    """Open interval of rho over which the SHARP covariance matrix
    Sigma(sigma2, rho) is positive definite.

    Sigma = sigma2 * [[M, C], [C, M]] is block-symmetric, so the orthogonal
    sum/difference rotation block-diagonalizes it into M + C and M - C.
    Here M - C = I (the rho terms cancel exactly), and M + C =
    (1 - 2*rho) * I + 2*rho * 11^T has eigenvalues 1 + 2*(J - 1)*rho (on the
    all-ones direction) and 1 - 2*rho (with multiplicity J - 1). Positive
    definiteness therefore requires -1 / (2 * (J - 1)) < rho < 1/2. Note the
    upper limit is 1/2, not 1: because the same rho couples the A and B
    halves as well as repetitions within a half, correlations of 1/2 or more
    are not representable by this model. (This is consistent with the
    paper's own toy simulation, which sweeps rho only up to 0.49.)
    """
    return -1.0 / (2.0 * (n_repeats - 1)), 0.5


# Upper limit of the fitted correlation, as in the authors' code: just inside
# 0.5, where the covariance becomes singular.
_RHO_MAX = 0.499


def _sufficient_stats(diff_a, diff_b):
    """Reduce the 2J half-statistics to the quantities the likelihood
    depends on.

    With S_j = D_Aj + D_Bj and Delta_j = D_Aj - D_Bj, and using the
    rotation described in `rho_bounds`, the Gaussian log-likelihood depends
    on the data only through D-bar, sum_j (S_j - S-bar)^2 and
    sum_j Delta_j^2 (plus, for the method of moments, the two within-half
    sample variances).

    :return: (d_bar, ss_s, ss_delta, s_a2, s_b2)
    """
    s = diff_a + diff_b
    delta = diff_a - diff_b
    d_bar = s.mean() / 2.0
    ss_s = float(np.sum((s - s.mean()) ** 2))
    ss_delta = float(np.sum(delta**2))
    s_a2 = float(np.var(diff_a, ddof=1))
    s_b2 = float(np.var(diff_b, ddof=1))
    return float(d_bar), ss_s, ss_delta, s_a2, s_b2


def _mom_estimates(n_repeats, ss_delta, s_a2, s_b2):
    """Method-of-moments estimates of (sigma2, rho).

    E[sigma_delta^2] = sigma2 with sigma_delta^2 = (1 / (2J)) *
    sum_j (D_Aj - D_Bj)^2 (no centering: E[D_Aj - D_Bj] = 0 by
    construction), and E[S_A^2] = E[S_B^2] = sigma2 * (1 - rho) for the
    within-half sample variances, which inverts to the estimates below.
    rho is returned unclipped and can therefore be outside the range from
    `rho_bounds`.
    """
    sigma2 = ss_delta / (2.0 * n_repeats)
    if sigma2 <= 0.0:
        return 0.0, 0.0
    rho = (sigma2 - 0.5 * (s_a2 + s_b2)) / sigma2
    return sigma2, rho


def var_d_bar(n_repeats, sigma2, rho):
    """Var(D-bar) = sigma2 * (1 / (2J) + (J - 1) / J * rho)."""
    return sigma2 * (1.0 / (2 * n_repeats) + (n_repeats - 1) / n_repeats * rho)


def smallest_meaningful_p_value(n_repeats):
    """Floor on the score test's two-sided p-value at J repetitions.

    The score statistic does not diverge as the observed difference grows:
    re-fitting the nuisance parameters with the mean pinned at the null
    lets a large |D-bar| be explained by a larger rho, which inflates the
    standard error in step with the numerator. Working through the large-
    |D-bar| limit of the profile likelihood, the stationary point sits at
    b = 1 - 2*rho proportional to 1 / (D-bar)^2, at which z^2 -> J + 1.

    So |z| plateaus at about sqrt(J + 1) and the two-sided p-value cannot
    meaningfully go below 2 * (1 - Phi(sqrt(J + 1))) -- roughly 9e-4 at
    J = 10 and 3e-8 at J = 30. Only differences beyond about 10 standard
    deviations get past it, because the fitted rho is capped just below 1/2;
    read those p-values as "at the floor". At J = 2 the floor (0.083) is above
    the usual alpha = 0.05.
    """
    return float(2 * stats.norm.sf(np.sqrt(n_repeats + 1.0)))


def _neg_profile_nll(rho, n_repeats, t, ss_s, ss_delta):
    """Negative profile log-likelihood in rho, with sigma2 concentrated out.

    Under the rotation described in `rho_bounds`, with a = 1 + 2*(J-1)*rho
    and b = 1 - 2*rho, and t = D-bar - mu (the mean held fixed at the value
    being tested),

        log|Sigma| = 2J*log(sigma2) + log(a) + (J-1)*log(b)
        (D - mu*1)^T Sigma^-1 (D - mu*1) = Q(rho) / sigma2, where
        Q(rho) = 2J*t^2 / a + (1/2)*ss_s / b + (1/2)*ss_delta

    For any fixed rho the likelihood is maximized at sigma2 = Q(rho) / (2J),
    which leaves the profile objective returned here (up to an additive
    constant). Because concentrating sigma2 out is exact, maximizing this
    over rho gives exactly the same (sigma2, rho) as jointly optimizing both
    parameters, but as a well-behaved one-dimensional problem.

    `rho` may be a scalar or an array (the array form is used to scan the
    grid that brackets the optimum).
    """
    rho = np.asarray(rho, dtype=float)
    a = 1.0 + 2.0 * rho * (n_repeats - 1)
    b = 1.0 - 2.0 * rho
    q = 2.0 * n_repeats * t * t / a + 0.5 * ss_s / b + 0.5 * ss_delta
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (
            n_repeats * np.log(q / (2.0 * n_repeats))
            + 0.5 * np.log(a)
            + 0.5 * (n_repeats - 1) * np.log(b)
        )
    out = np.where(q > 0.0, out, np.inf)
    return out if out.ndim else float(out)


def _restricted_mle(n_repeats, t, ss_s, ss_delta, rho_init):
    """Maximize the Gaussian log-likelihood over (sigma2, rho) with the mean
    held fixed (mu = mu0, so t = D-bar - mu0 is fixed too).

    A coarse grid over rho in [0, _RHO_MAX] brackets the
    optimum -- guarding against the optimizer walking into a boundary from a
    poor starting point -- and a bounded Brent search refines it. The
    method-of-moments value is included as a grid candidate so that the
    search is initialized from it in the same spirit as the paper's
    implementation.

    :return: (sigma2_hat, rho_hat)
    """
    lo, hi = 0.0, _RHO_MAX
    grid = np.linspace(lo, hi, 129)
    if np.isfinite(rho_init) and lo < rho_init < hi:
        grid = np.sort(np.append(grid, rho_init))
    values = _neg_profile_nll(grid, n_repeats, t, ss_s, ss_delta)
    k = int(np.argmin(values))
    left = grid[max(k - 1, 0)]
    right = grid[min(k + 1, grid.size - 1)]
    if right > left:
        res = optimize.minimize_scalar(
            _neg_profile_nll,
            bounds=(left, right),
            args=(n_repeats, t, ss_s, ss_delta),
            method="bounded",
            options={"xatol": 1e-10},
        )
        rho_hat = float(res.x) if res.fun <= values[k] else float(grid[k])
    else:
        rho_hat = float(grid[k])

    a = 1.0 + 2.0 * rho_hat * (n_repeats - 1)
    b = 1.0 - 2.0 * rho_hat
    q = 2.0 * n_repeats * t * t / a + 0.5 * ss_s / b + 0.5 * ss_delta
    sigma2_hat = q / (2.0 * n_repeats)
    return sigma2_hat, rho_hat


def _score_z(n_repeats, t, ss_s, ss_delta, rho_init):
    """Score statistic for H0: mu = D-bar - t, with the nuisance parameters
    re-estimated under that null.

    :return: (z, sigma2_hat, rho_hat)
    """
    sigma2_hat, rho_hat = _restricted_mle(n_repeats, t, ss_s, ss_delta, rho_init)
    variance = var_d_bar(n_repeats, sigma2_hat, rho_hat)
    if not variance > 0.0:
        return (0.0 if t == 0.0 else np.copysign(np.inf, t)), sigma2_hat, rho_hat
    return t / np.sqrt(variance), sigma2_hat, rho_hat


def _invert_test(z_of_t, z_crit, t_scale):
    """Half-width of the confidence interval: the smallest t > 0 at which the
    statistic reaches `z_crit`.

    The statistic depends on the hypothesized mean only through
    t = D-bar - mu0 (the other sufficient statistics are mean-free), and is
    odd in t, so the interval is symmetric about D-bar and only one root has
    to be found. `np.inf` is returned when the statistic never reaches
    z_crit -- see the module docstring on the score statistic's finite
    supremum at small J.
    """
    hi = max(t_scale, 1e-12)
    for _ in range(200):
        if z_of_t(hi) >= z_crit:
            break
        hi *= 2.0
    else:
        return np.inf
    return float(
        optimize.brentq(
            lambda t: z_of_t(t) - z_crit, 0.0, hi, xtol=max(1e-14, 1e-10 * hi)
        )
    )


def _require_experimental(experimental):
    if not experimental:
        raise ValueError(
            "The SHARP test is experimental: it comes from a preprint that "
            "has not been peer reviewed, and it is markedly conservative (so also "
            "under-powered) at small between-repetition correlation. See "
            "pydra_ml/sharp_test.py's module docstring for the calibration "
            "table. Call with experimental=True to acknowledge this and "
            "proceed."
        )


def sharp_test(diff_a, diff_b, alpha=0.05, experimental=False):
    """SHARP test for a mean cross-validated performance difference.

    EXPERIMENTAL -- must be called with experimental=True. The module
    docstring has the calibration table this was validated against: the
    test does not over-reject anywhere we measured, but it is markedly
    conservative (and correspondingly under-powered) when the fitted `rho`
    is small, so read `result.rho` and `result.n_repeats` against that
    table before drawing anything from a non-rejection.

    :param diff_a: Per-repetition fold-averaged performance differences
        (model 1 minus model 2) from split half A. Length J.
    :param diff_b: Same, from split half B. Length J.
    :param alpha: Significance level for the confidence interval.
    :param experimental: Must be set to True to acknowledge this is an
        experimental implementation (see the module docstring).
    :return: SharpTestResult with the mean difference, Z-score, two-sided
        p-value, a (1 - alpha) confidence interval, and the fitted variance
        (sigma2) and between-repetition correlation (rho).
    """
    _require_experimental(experimental)
    diff_a = np.asarray(diff_a, dtype=float)
    diff_b = np.asarray(diff_b, dtype=float)
    if diff_a.shape != diff_b.shape or diff_a.ndim != 1:
        raise ValueError("diff_a and diff_b must be 1-D arrays of the same length")
    n_repeats = diff_a.size
    if n_repeats < 2:
        raise ValueError("SHARP requires at least 2 repetitions (J >= 2)")
    p_floor = smallest_meaningful_p_value(n_repeats)
    if p_floor >= alpha:
        warnings.warn(
            f"With J={n_repeats} repetitions the SHARP score statistic "
            f"plateaus below the alpha={alpha} rejection threshold (the "
            f"smallest meaningful p-value is {p_floor:.3g}), so this test "
            f"cannot reject the null unless the difference exceeds about 10 "
            f"standard deviations. Use more repetitions.",
            stacklevel=2,
        )

    if not (np.isfinite(diff_a).all() and np.isfinite(diff_b).all()):
        raise ValueError(
            "The differences contain undefined values, for example because a test "
            "fold holds one class. Use fewer folds or another metric."
        )

    d_bar, ss_s, ss_delta, s_a2, s_b2 = _sufficient_stats(diff_a, diff_b)
    sigma2_mom, rho_mom = _mom_estimates(n_repeats, ss_delta, s_a2, s_b2)
    z_crit = stats.norm.ppf(1 - alpha / 2)

    def z_of_t(t):
        return _score_z(n_repeats, t, ss_s, ss_delta, rho_mom)[0]

    z, sigma2_hat, rho_hat = _score_z(n_repeats, d_bar, ss_s, ss_delta, rho_mom)
    variance = max(var_d_bar(n_repeats, sigma2_hat, rho_hat), 0.0)
    half_width = _invert_test(z_of_t, z_crit, z_crit * np.sqrt(variance))

    p_value = 2 * stats.norm.sf(np.abs(z))
    return SharpTestResult(
        mean_diff=float(d_bar),
        z=float(z),
        p_value=float(p_value),
        ci=(float(d_bar - half_width), float(d_bar + half_width)),
        sigma2=float(sigma2_hat),
        rho=float(rho_hat),
        n_repeats=int(n_repeats),
        sigma2_mom=float(sigma2_mom),
        rho_mom=float(rho_mom),
    )


def split_half_repeated_cv(
    X,
    y,
    clf_info_1,
    clf_info_2,
    metric,
    n_repeats=30,
    n_folds=5,
    random_state=None,
    groups=None,
    stratify="auto",
):
    """Generate the paired half-statistics SHARP needs.

    In each of `n_repeats` repetitions, split the data into two halves, run
    `n_folds`-fold cross-validation for both models within each half, and
    average the per-fold (model 1 - model 2) score differences over the folds
    of each half. Both models use the same folds.

    Models train on 0.5 * (1 - 1 / n_folds) of the data, 40% with 5 folds.

    :param X: Input features, an array or a data frame as from `tasks.read_file`
    :param y: Target variable
    :param clf_info_1: clf_info for the first model (see the clf_info spec
        format in the README)
    :param clf_info_2: clf_info for the second model
    :param metric: name of a function in sklearn.metrics, scored as in the
        workflow (see `tasks.calc_metric`)
    :param n_repeats: number of split-half repetitions (J in sharp_test)
    :param n_folds: number of cross-validation folds within each half
    :param random_state: seed for the half splits and fold splits
    :param groups: group of each row. Halves and folds then divide groups
        instead of rows, so a group is never in both halves, or in both the
        training and the test rows of a fold.
    :param stratify: whether halves and folds keep class proportions. This needs
        one label per group. "auto" does so for classifiers where possible.
    :return: (diff_a, diff_b), each a length-`n_repeats` array, suitable for
        sharp_test
    """
    from sklearn.base import is_classifier
    from sklearn.model_selection import KFold, StratifiedKFold

    from .tasks import (
        _split_units,
        _unit_rows,
        build_pipeline,
        calc_metric,
        mean_of_defined,
        train_test_kernel,
    )

    y = np.asarray(y).ravel()
    if hasattr(X, "iloc") and not (X.dtypes == "category").any():
        X = X.values
    if groups is not None:
        groups = np.asarray(groups)
        if len(groups) != len(y):
            raise ValueError("groups needs one value per row")
    models = (clf_info_1, clf_info_2)
    rows, labels = _split_units(y, groups)
    if stratify == "auto":
        stratify = all(is_classifier(build_pipeline(m)) for m in models)
        if stratify and labels is None:
            stratify = False
            warnings.warn(
                "Labels differ within groups, so the splits are not stratified."
            )
    elif stratify and labels is None:
        raise ValueError("stratify needs one label per group")
    if stratify and np.unique(labels, return_counts=True)[1].min() < 2 * n_folds:
        raise ValueError(
            f"Stratified splits with n_folds={n_folds} need at least {2 * n_folds} "
            "rows, or groups if given, in each class."
        )
    if not stratify:
        labels = np.zeros(len(rows))
    splitter = StratifiedKFold if stratify else KFold
    rng = np.random.RandomState(random_state)

    def split(units, n):
        folds = splitter(n, shuffle=True, random_state=rng.randint(2**31 - 1))
        for train, test in folds.split(units, labels[units]):
            yield units[train], units[test]

    folds = []
    for _ in range(n_repeats):
        for _, half in split(np.arange(len(rows)), 2):
            for train, test in split(half, n_folds):
                folds.append((_unit_rows(rows, train), _unit_rows(rows, test)))

    def score(clf_info, i):
        output, model = train_test_kernel(
            X, y, folds, i, clf_info, False, groups=groups, revised_statistics=True
        )
        classes = getattr(model[0], "classes_", None)
        return calc_metric(output, [metric], classes)[0][0]

    diffs = [score(clf_info_1, i) - score(clf_info_2, i) for i in range(len(folds))]
    diffs = np.reshape(diffs, (n_repeats, 2, n_folds))
    undefined = np.isnan(diffs).sum()
    if undefined:
        warnings.warn(
            f"{metric} is undefined in {undefined} of {diffs.size} test folds. "
            "These folds are left out."
        )
    halves = np.array([[mean_of_defined(half) for half in pair] for pair in diffs])
    return halves[:, 0], halves[:, 1]


def sharp_compare(
    X,
    y,
    clf_info_1,
    clf_info_2,
    metric,
    n_repeats=30,
    n_folds=5,
    alpha=0.05,
    random_state=None,
    experimental=False,
    groups=None,
    stratify="auto",
):
    """Compare two models with the SHARP test, running the split-half
    repeated cross-validation procedure and the test in one call.

    EXPERIMENTAL -- see the module docstring and sharp_test for the
    calibration this was validated against. Must be called with
    experimental=True.

    See `split_half_repeated_cv` and `sharp_test` for parameter details.

    :return: SharpTestResult
    """
    # Check the gate before the cross-validation rather than after it: the
    # model fits below are the expensive part, and there is no point paying
    # for them only to refuse the test.
    _require_experimental(experimental)
    diff_a, diff_b = split_half_repeated_cv(
        X,
        y,
        clf_info_1,
        clf_info_2,
        metric,
        n_repeats=n_repeats,
        n_folds=n_folds,
        random_state=random_state,
        groups=groups,
        stratify=stratify,
    )
    return sharp_test(diff_a, diff_b, alpha=alpha, experimental=experimental)
