#
# tests/self_normalization.py
#
# Project: Self-Normalization for CUSUM-based Change Detection in Locally
#          Stationary Time Series
# Date: 2025-08-15 (revised 2026-12)
# Author: Florian Heinrichs
#
# Proposed test, based on self-normalization of the CUSUM-statistic
#
# Revision (2026-12):
# - Test (9) is computed from the centred observations (option `center`),
#   which makes the test statistic exactly invariant under additive shifts and
#   does not change its limiting distribution.
# - As in the paper, S~_n(t, s) = S_n(floor(tn / l_n) l_n / n, s) is used for
#   test (9), i.e., only complete positions within the blocks.
# - The factor of decision rule (9) uses the proportions
#   t_{j,n} = floor(t_j n / l_n) / floor(n / l_n) used by S~_n (option
#   `effective`; asymptotically equivalent to t_j).
# - Both tests use b_n = floor(n^{1/3}) by default (test (8) used n^{3/8}); the
#   block length can be passed as argument `bn`.
# - S_n(t, .) is only computed for the required values of t, in O(n) time and
#   memory (instead of the n x n matrix). Results are identical.
# - Quantiles and p-values are based on one large, seeded simulation of the
#   limiting distribution (2 * 10^5 repetitions, cached).
# - New: estimate_first_departure(), the estimator (11) with scale-free
#   threshold.

import numpy as np


def test_null_function(X: np.ndarray,
                       alpha: float = 0.05,
                       quantile: float = None,
                       bn: int = None) -> np.ndarray | bool:
    """
    Test whether the mean function is constantly zero.

    :param X: Observed time series as NumPy array of size (n_time,) or
        (n_time, n_ts).
    :param alpha: Level of test.
    :param quantile: Approximated quantile of test. If None, it is taken from
        the (cached) simulation of the limiting distribution.
    :param bn: Block length (default: floor(n^{1/3})).
    :return: Test decision (True if null hypothesis is rejected).
    """
    if quantile is None:
        quantile = estimate_quantile(alpha, hypothesis='null')

    test_decision = calculate_null_statistic(X, bn=bn) > quantile

    return test_decision


def test_constant_function(X: np.ndarray,
                           alpha: float = 0.05,
                           quantile: float = None,
                           t0: float = 1/3,
                           t1: float = 2/3,
                           bn: int = None,
                           effective: bool = True,
                           center: bool = True) -> np.ndarray | bool:
    """
    Test whether the mean function is constant.

    :param X: Observed time series as NumPy array of size (n_time,) or
        (n_time, n_ts).
    :param alpha: Level of test.
    :param quantile: Approximated quantile of test. If None, it is taken from
        the (cached) simulation of the limiting distribution.
    :param t0: Free parameter t0 from decision rule.
    :param t1: Free parameter t1 from decision rule.
    :param bn: Block length (default: floor(n^{1/3})).
    :param effective: If True, the proportions used by S~_n replace t0 and t1
        in the factor of the decision rule.
    :param center: If True, the statistic is computed from centred observations.
    :return: Test decision (True if null hypothesis is rejected).
    """
    if quantile is None:
        quantile = estimate_quantile(alpha, hypothesis='const')

    ratio = calculate_test_statistic(X, t0=t0, t1=t1, bn=bn, center=center)

    factor = decision_factor(len(X), t0=t0, t1=t1, bn=bn, effective=effective)
    test_decision = ratio > factor * quantile

    return test_decision


def test_constant_p_value(X: np.ndarray,
                          t0: float = 1/3,
                          t1: float = 2/3,
                          bn: int = None,
                          effective: bool = True,
                          center: bool = True) -> np.ndarray:
    """
    Test whether the mean function is constant, returns p-value rather than a
    test decision.

    :param X: Observed time series as NumPy array of size (n_time,) or
        (n_time, n_ts).
    :param t0: Free parameter t0 from decision rule.
    :param t1: Free parameter t1 from decision rule.
    :param bn: Block length (default: floor(n^{1/3})).
    :param effective: If True, the proportions used by S~_n replace t0 and t1
        in the factor of the decision rule.
    :param center: If True, the statistic is computed from centred observations.
    :return: p-value(s) as NumPy array.
    """

    ratio = calculate_test_statistic(X, t0=t0, t1=t1, bn=bn, center=center)
    factor = decision_factor(len(X), t0=t0, t1=t1, bn=bn, effective=effective)
    test_statistic = ratio / factor

    p_value = estimate_p_value(test_statistic)

    return p_value


def calculate_test_statistic(X: np.ndarray,
                             t0: float = 1/3,
                             t1: float = 2/3,
                             bn: int = None,
                             center: bool = True) -> np.ndarray:
    """
    Calculate test statistic sup|V_n| / sup|H_n| for test of constant function
    (without the factor of the decision rule).

    :param X: Observed time series as NumPy array of size (n_time,) or
        (n_time, n_ts).
    :param t0: Free parameter t0 from decision rule.
    :param t1: Free parameter t1 from decision rule.
    :param bn: Block length (default: floor(n^{1/3})).
    :param center: If True, the statistic is computed from centred observations.
    :return: Calculated test statistic (ratio).
    """
    expand_dims = len(X.shape) == 1

    V, H = calculate_V_H(X, t0=t0, t1=t1, bn=bn, center=center)

    numerator = np.max(np.abs(V), axis=0)
    denom = np.max(np.abs(H), axis=0)
    ratio = numerator / denom

    if expand_dims:
        ratio = ratio[..., 0]

    return ratio


def calculate_double_cusum_process(X: np.ndarray, bn: int) -> np.ndarray:
    """
    Calculate the double cusum process S_n(t, s) from X. Requires O(n^2) memory
    and is not used by the tests (see partial_sum_process()).

    :param X: Observed time series as NumPy array of size (n_time,) or
        (n_time, n_ts).
    :param bn: Block length.
    :return: Double CUSUM process S_n(t, s) as NumPy array.
    """
    expand_dims = len(X.shape) == 1

    if expand_dims:
        X = np.expand_dims(X, axis=-1)

    n_time, n_ts = X.shape
    ln = int(n_time // bn)
    x1 = np.arange(n_time)
    x2 = ((np.arange(ln) * bn)[None, :] + np.arange(bn)[:, None]).flatten()
    x2 = np.concatenate((x2, np.arange(ln * bn, n_time)), axis=0)

    M = np.zeros((n_time, n_time, n_ts))
    M[x1, x2] = X[x2]
    S = M.cumsum(axis=0).cumsum(axis=1) / n_time

    if expand_dims:
        S = S[..., 0]

    return S


def estimate_quantile(alpha: float,
                      n_repetitions: int = 200_000,
                      n_grid: int = 2000,
                      hypothesis: str = 'const',
                      seed: int = 2026) -> float:
    """
    Estimate quantile of the limiting distribution.

    :param alpha: Level of test.
    :param n_repetitions: Number of trajectories used for the estimation.
    :param n_grid: Number of grid points used for the approximation of the
        Brownian motion.
    :param hypothesis: Indicating hypothesis (either 'null' or 'const').
    :param seed: Seed of the simulation.
    :return: Estimated quantile.
    """
    ratio = simulate_ratio(n_repetitions=n_repetitions,
                           n_grid=n_grid,
                           hypothesis=hypothesis,
                           seed=seed)
    quantile = float(np.quantile(ratio, 1 - alpha))

    return quantile


def estimate_p_value(test_statistic: float | np.ndarray,
                     n_repetitions: int = 200_000,
                     n_grid: int = 2000,
                     hypothesis: str = 'const',
                     seed: int = 2026) -> np.ndarray:
    """
    Estimate p-value(s) from the simulated limiting distribution.

    :param test_statistic: Value of test statistic.
    :param n_repetitions: Number of trajectories used for the estimation.
    :param n_grid: Number of grid points used for the approximation of the
        Brownian motion.
    :param hypothesis: Indicating hypothesis (either 'null' or 'const').
    :param seed: Seed of the simulation.
    :return: Estimated p-value(s) as NumPy array.
    """
    test_statistic = np.atleast_1d(np.asarray(test_statistic, dtype=float))

    ratio = simulate_ratio(n_repetitions=n_repetitions,
                           n_grid=n_grid,
                           hypothesis=hypothesis,
                           seed=seed)

    # ratio is sorted: share of simulated ratios larger than test statistic
    n_larger = len(ratio) - np.searchsorted(ratio, test_statistic, side='right')
    p_value = n_larger / len(ratio)

    return p_value


_RATIO_CACHE = {}


def simulate_ratio(n_repetitions: int = 200_000,
                   n_grid: int = 2000,
                   hypothesis: str = 'const',
                   seed: int = 2026,
                   batch_size: int = 5000) -> np.ndarray:
    """
    Simulate limiting distribution, which is the ratio of two suprema. The
    simulation is seeded, done in batches and cached.

    :param n_repetitions: Number of simulated ratios.
    :param n_grid: Number of grid points used for the approximation of the
        Brownian motion.
    :param hypothesis: Indicating hypothesis (either 'null' or 'const').
    :param seed: Seed of the random number generator.
    :param batch_size: Number of trajectories simulated at once.
    :return: Simulated limiting distribution (sorted).
    """
    if hypothesis not in ['null', 'const']:
        raise ValueError(f"{hypothesis=} is not a valid hypothesis.")

    key = (n_repetitions, n_grid, hypothesis, seed)

    if key not in _RATIO_CACHE:
        rng = np.random.default_rng(seed)
        weights = np.arange(1, n_grid + 1) / n_grid
        ratios = []

        for start in range(0, n_repetitions, batch_size):
            size = min(batch_size, n_repetitions - start)
            W1 = simulate_brownian_motions(size, n_grid, rng=rng)
            W2 = simulate_brownian_motions(size, n_grid, rng=rng)

            if hypothesis == 'null':
                B = W2 - weights * W2[:, -1:]
            else:
                B = W2

            ratios.append(np.max(np.abs(W1), axis=-1)
                          / np.max(np.abs(B), axis=-1))

        _RATIO_CACHE[key] = np.sort(np.concatenate(ratios))

    return _RATIO_CACHE[key]


def simulate_brownian_motions(n_repetitions: int = 1000,
                              n_grid: int = 1000,
                              rng: np.random.Generator = None) -> np.ndarray:
    """
    Simulate trajectories of (independent) Brownian motions.

    :param n_repetitions: Number of trajectories.
    :param n_grid: Number of grid points used for the approximation of the
        Brownian motion.
    :param rng: Random number generator (default: new, unseeded generator).
    :return: Simulated trajectories as NumPy array.
    """
    if rng is None:
        rng = np.random.default_rng()

    increments = (rng.standard_normal(size=(n_repetitions, n_grid))
                  / np.sqrt(n_grid))
    increments[:, 0] = 0
    W = np.cumsum(increments, axis=-1)

    return W


def calculate_null_statistic(X: np.ndarray, bn: int = None) -> np.ndarray:
    """
    Ratio of decision rule (8): sup_s |S_n(1, s)| / sup_t |S_n(t, 1) - t S_n(1, 1)|,
    with s, t = 1/n, ..., 1.

    :param X: Observed time series as NumPy array of size (n_time,) or
        (n_time, n_ts).
    :param bn: Block length (default: floor(n^{1/3})).
    :return: Ratio(s).
    """
    expand_dims = len(X.shape) == 1

    if expand_dims:
        X = np.expand_dims(X, axis=-1)

    n = len(X)
    bn = default_block_length(n) if bn is None else bn

    weights = np.expand_dims(np.arange(1, n + 1) / n, axis=-1)
    S_1s = np.cumsum(X, axis=0) / n                        # S_n(1, s)
    S_t1 = np.cumsum(X[permutation(n, bn)], axis=0) / n    # S_n(t, 1)

    numerator = np.max(np.abs(S_1s), axis=0)
    denom = np.max(np.abs(S_t1 - weights * S_t1[-1:]), axis=0)
    ratio = numerator / denom

    if expand_dims:
        ratio = ratio[..., 0]

    return ratio


def calculate_V_H(X: np.ndarray,
                  t0: float = 1/3,
                  t1: float = 2/3,
                  bn: int = None,
                  center: bool = True) -> tuple:
    """
    Processes V_n and H_n of decision rule (9) on the grid s = 1/n, ..., 1.

    :param X: Observed time series as NumPy array of size (n_time,) or
        (n_time, n_ts).
    :param t0: Free parameter t0 from decision rule.
    :param t1: Free parameter t1 from decision rule.
    :param bn: Block length (default: floor(n^{1/3})).
    :param center: If True, V_n and H_n are computed from the centred
        observations. This does not change their limits, since both
        transformations annihilate the term t s B(1, 1), but removes a
        deterministic term of order mu(0) b_n / sqrt(n).
    :return: Tuple (V_n, H_n) of NumPy arrays of size (n_time, n_ts).
    """
    if len(X.shape) == 1:
        X = np.expand_dims(X, axis=-1)

    n = len(X)
    bn = default_block_length(n) if bn is None else bn
    ln, K0, K1, Kf = block_counts(n, t0, t1, bn)

    if center:
        X = X - np.mean(X, axis=0, keepdims=True)
    inv = inverse_permutation(n, bn)

    # S~_n(t, .) = S_n(K l_n / n, .) with K = floor(t n / l_n)
    S_t0 = partial_sum_process(X, inv, K0 * ln)
    S_t1 = partial_sum_process(X, inv, K1 * ln)
    S_1 = partial_sum_process(X, inv, Kf * ln)

    weights = np.expand_dims(np.arange(1, n + 1) / n, axis=-1)
    V = np.sqrt(n) * (np.cumsum(S_t0, axis=0) / n - weights / 2 * S_t0)

    coeff = (K1 - K0) / (Kf - K0)
    H_tilde = np.sqrt(n) * (S_t1 - S_t0 - coeff * (S_1 - S_t0))
    H = (np.cumsum(H_tilde, axis=0) / n - weights / 2 * H_tilde)

    return V, H


def estimate_first_departure(X: np.ndarray,
                             tau: float,
                             t0: float = 1/3,
                             t1: float = 2/3,
                             bn: int = None,
                             effective: bool = True,
                             center: bool = True) -> np.ndarray | float:
    """
    Estimator (11) of the first departure s* of the mean function from its
    initial value, with scale-free threshold, i.e.,
    inf{s : |V_n(s)| > tau * factor * sup_u |H_n(u)|}, where factor denotes the
    factor of decision rule (9). For tau = q_{1-alpha}, the estimate is finite
    if and only if test (9) rejects at level alpha.

    :param X: Observed time series as NumPy array of size (n_time,) or
        (n_time, n_ts).
    :param tau: Threshold (on the scale of the quantiles of the limiting
        distribution).
    :param t0: Free parameter t0 from decision rule.
    :param t1: Free parameter t1 from decision rule.
    :param bn: Block length (default: floor(n^{1/3})).
    :param effective: See test_constant_function().
    :param center: See test_constant_function().
    :return: Estimate(s) in (0, 1], np.inf if the threshold is not exceeded.
    """
    expand_dims = len(X.shape) == 1
    n = len(X)

    V, H = calculate_V_H(X, t0=t0, t1=t1, bn=bn, center=center)
    factor = decision_factor(n, t0=t0, t1=t1, bn=bn, effective=effective)

    exceed = np.abs(V) > tau * factor * np.max(np.abs(H), axis=0)
    s_hat = np.where(np.any(exceed, axis=0),
                     (np.argmax(exceed, axis=0) + 1) / n, np.inf)

    if expand_dims:
        s_hat = s_hat[0]

    return s_hat


def decision_factor(n: int,
                    t0: float = 1/3,
                    t1: float = 2/3,
                    bn: int = None,
                    effective: bool = True) -> float:
    """
    Factor sqrt(t0 (1 - t0) / ((1 - t1) (t1 - t0))) of decision rule (9).

    :param n: Length of time series.
    :param t0: Free parameter t0 from decision rule.
    :param t1: Free parameter t1 from decision rule.
    :param bn: Block length (default: floor(n^{1/3})).
    :param effective: If True, t0 and t1 are replaced by the proportions
        floor(t_j n / l_n) / floor(n / l_n) used by S~_n.
    :return: Factor.
    """
    if effective:
        bn = default_block_length(n) if bn is None else bn
        _, K0, K1, Kf = block_counts(n, t0, t1, bn)
        t0, t1 = K0 / Kf, K1 / Kf

    return np.sqrt((t0 * (1 - t0)) / ((1 - t1) * (t1 - t0)))


def block_counts(n: int, t0: float, t1: float, bn: int) -> tuple:
    """
    Number of blocks l_n and K0 = floor(t0 n / l_n), K1 = floor(t1 n / l_n),
    Kf = floor(n / l_n), i.e., the numbers of positions per block used by
    S~_n(t0, .), S~_n(t1, .) and S~_n(1, .).

    :raises: ValueError if not 0 < K0 < K1 < Kf (n too small for t0, t1, bn).
    """
    ln = int(n // bn)
    K0 = int(np.floor(t0 * n / ln + 1e-9))
    K1 = int(np.floor(t1 * n / ln + 1e-9))
    Kf = int(n // ln)

    if not 0 < K0 < K1 < Kf:
        raise ValueError(f"{n=}, {bn=}, {t0=}, {t1=} do not satisfy "
                         f"0 < K0 < K1 < Kf ({K0=}, {K1=}, {Kf=}).")

    return ln, K0, K1, Kf


def default_block_length(n: int) -> int:
    """
    Default block length b_n = floor(n^{1/3}).
    """
    return int(n ** (1 / 3) + 1e-5)


def permutation(n: int, bn: int) -> np.ndarray:
    """
    Permutation pi (0-based), i.e., X[permutation(n, bn)] is the reordered
    sample: first position of all blocks, second position of all blocks, ...,
    followed by the remaining observations.
    """
    ln = int(n // bn)
    pi = ((np.arange(ln) * bn)[None, :] + np.arange(bn)[:, None]).flatten()
    pi = np.concatenate((pi, np.arange(ln * bn, n)), axis=0)

    return pi


def inverse_permutation(n: int, bn: int) -> np.ndarray:
    """
    Inverse of pi, i.e., position of each observation in the reordered sample.
    """
    inv = np.empty(n, dtype=int)
    inv[permutation(n, bn)] = np.arange(n)

    return inv


def partial_sum_process(X: np.ndarray, inv: np.ndarray, m: int) -> np.ndarray:
    """
    S_n(t, s), s = 1/n, ..., 1, for floor(tn) = m, i.e., the sum over the first
    m observations of the reordered sample that occur up to time s. Equals
    calculate_double_cusum_process(X, bn)[m - 1].

    :param X: Time series as NumPy array of size (n_time, n_ts).
    :param inv: Inverse permutation, see inverse_permutation().
    :param m: Number of observations of the reordered sample.
    :return: NumPy array of size (n_time, n_ts).
    """
    return np.cumsum(X * (inv < m)[:, None], axis=0) / len(X)


if __name__ == '__main__':
    n = 200
    x1 = np.random.randn(n) / 4
    x2 = np.sin(np.linspace(0, 8 * np.pi, n)) + np.random.randn(n) / 4
    x3 = np.linspace(0, 1, n) + np.random.randn(n) / 4

    for x in [x1, x2, x3]:
        td1 = test_null_function(x)
        td2 = test_constant_function(x)
        print(f"Verwerfe H_0 (mu = 0): {td1}, verwerfe H_0 (mu const.): {td2}")

    X = np.array([x1, x2, x3]).transpose()
    td1 = test_null_function(X)
    td2 = test_constant_function(X)
    print(f"Verwerfe H_0 (mu = 0): {td1}, verwerfe H_0 (mu const.): {td2}")
