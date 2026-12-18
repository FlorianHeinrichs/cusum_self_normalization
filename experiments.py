#
# experiments.py
#
# Project: Self-Normalization for CUSUM-based Change Detection in Locally
#          Stationary Time Series
# Date: 2025-08-20 (revised 2026-12)
# Author: Florian Heinrichs
#
# Script containing main experiments for test comparison (Tables 1-6 of the
# supplementary material, Figure 4).
#
# Revision (2026-12):
# - Local alternatives: (ls) errors with sigma_3 and std 0.5 (Section 4.1.1),
#   heights 0, +-2^-5, ..., +-2^5. The previous version generated the errors
#   with mean 1 - mu_3 (jump at 1/2), i.i.d. errors and std 1.
# - Mean functions mu_0, ..., mu_3 (as before). The reflected functions
#   mu_4, mu_5, mu_6 are not needed: the (centred) test (9) and the competing
#   tests are invariant under X -> c - X.
# - Seeded data generation (seed derived from the configuration) and precise,
#   seeded quantiles (tests/self_normalization.py).
# - Options in __main__: n and std as in the tables of the paper, competing
#   tests on/off, local alternatives on/off, test (9) with/without centring.
# - experiment(): new argument `reverse` (time-reversed series, Table D.1).

from datetime import datetime
import json
import os
from time import time
import zlib

import numpy as np

from data_generation import generate_data
from tests.bootstrap_test import bootstrap_test
from tests.lle_based_tests import kernel_based_tests, get_kernel
from tests.lrv_based_tests import lrv_based_test
from tests.self_normalization import (test_null_function, test_constant_function,
                                      estimate_quantile)

BASE_SEED = 20261204


def config_seed(arg_str: str) -> np.random.SeedSequence:
    """
    Seed for the data generation, derived from the configuration string (and
    hence independent of the order and selection of configurations).
    """
    return np.random.SeedSequence([BASE_SEED, zlib.crc32(arg_str.encode())])


def experiment(n: int, n_samples: int, mean: str, error: str, sigma: str,
               std: float = 1.0, alpha: float = 0.05,
               quantile_null: float = None, quantile_const: float = None,
               local_height: float = None, local_width: float = None,
               seed: np.random.SeedSequence | int = None,
               competitors: bool = True, center: bool = True,
               reverse: bool = False) -> tuple:
    """
    Main function for running the experiments.

    :param n: Length of generated time series.
    :param n_samples: Number of generated time series.
    :param mean: Type of mean in ['1', '2', 'abrupt', 'const'], or
        'local_abrupt', 'local_bump' (local alternatives).
    :param error: Type of error in ['iid', 'ar', 'ma', 'loc_stat'].
    :param sigma: Type of sigma in ['0', '1', '2', '3'].
    :param std: Standard deviation of i.i.d. innovations.
    :param alpha: Level of test.
    :param quantile_null: Estimated quantile of SN-based test for null function.
    :param quantile_const: Estimated quantile of SN-based test for constant
        function.
    :param local_height: Height of local alternative.
    :param local_width: Width of local alternative (half-width of the bump in
        rescaled time).
    :param seed: Seed for the data generation.
    :param competitors: If False, only the proposed tests (8) and (9) are
        computed.
    :param center: If False, test (9) is computed without centring.
    :param reverse: If True, the tests are applied to the time-reversed series.
    :return: Tuple of dictionaries with test decisions for all tests and their
        respective run times.
    """
    rng = np.random.default_rng(seed)
    np.random.seed(int(rng.integers(2 ** 32)))  # used in bandwidth_cv() (R1, R2, SN)

    # Generate Data
    if 'local' in mean:
        # (ls) errors with sigma_3 and std 0.5, as in Section 4.1.1
        error = generate_data(n, n_samples, 'const', 'loc_stat', '3', std=0.5,
                              rng=rng)

        if mean == 'local_abrupt':
            mu = np.zeros((n, 1))
            mu[:(n // 2)] = local_height
        elif mean == 'local_bump':
            mu = np.zeros((n, 1))
            bandwidth = int(local_width * n)
            _, bump = get_kernel(bandwidth)
            mu[n//4 - bandwidth:n//4 + bandwidth + 1] = local_height * bump[:, np.newaxis]
        else:
            raise ValueError(f"Local alternative of type {mean} not supported.")

        data = mu + error
    else:
        data = generate_data(n, n_samples, mean, error, sigma, std=std, rng=rng)

    if reverse:
        data = data[::-1]

    # Quantile Estimation
    if quantile_null is None:
        quantile_null = estimate_quantile(alpha, hypothesis='null')

    if quantile_const is None:
        quantile_const = estimate_quantile(alpha, hypothesis='const')

    # Do tests
    if competitors:
        test_decisions, times = kernel_based_tests(data, alpha=alpha)
        tests = [
            ('Bootstrap', bootstrap_test, {}),
            ('LRV_based', lrv_based_test, {}),
        ]
    else:
        test_decisions, times = {}, {}
        tests = []

    tests += [
        ('SN_null', test_null_function, {'quantile': quantile_null}),
        ('SN_const', test_constant_function, {'quantile': quantile_const,
                                              't0': 1/2, 't1': 3/4,
                                              'center': center}),
        ('SN_const_equal', test_constant_function, {'quantile': quantile_const,
                                                    't0': 1/3, 't1': 2/3,
                                                    'center': center}),
        ('SN_const_optimal', test_constant_function, {'quantile': quantile_const,
                                                      't0': 1/5, 't1': 3/5,
                                                      'center': center})
    ]

    for test_name, test, test_args in tests:
        test_times, results = [], []
        try:
            for x in data.transpose():
                start = time()
                result = test(x, alpha=alpha, **test_args)
                test_times.append(time() - start)
                results.append(result)
        except ValueError as exc:  # t0, t1 not feasible for small n
            print(f"  {test_name} skipped: {exc}")
            test_times, results = [np.nan] * n_samples, [np.nan] * n_samples

        test_decisions[test_name] = results
        times[test_name] = test_times

    return test_decisions, times


def get_config(n_samples, ns: tuple = (200, 500, 1000),
               stds: tuple = (1/2,)) -> list:
    """
    Get list of configurations for experiments.

    :param n_samples: Number of generated time series.
    :param ns: Lengths of time series.
    :param stds: Standard deviations of i.i.d. innovations (std = 1/2 yields
        sigma_0, ..., sigma_3 as defined in the paper).
    :return: List of configurations, where each entry of the list is a tuple
        of arguments of experiment().
    """
    config = [
        ((n, n_samples, mean, error, sigma), {'std': std})
        for n in ns
        for mean in ['1', '2', 'abrupt', 'const']
        for error in ['iid', 'ar', 'ma', 'loc_stat']
        for sigma in ['0', '1', '2', '3']
        for std in stds
    ]
    heights = ([-2 ** i for i in range(5, -6, -1)] + [0]
               + [2 ** i for i in range(-5, 6)])
    config += [
        ((500, n_samples, f'local_{alt_type}', None, None),
         {'local_height': height, 'local_width': 0.1})
        for height in heights for alt_type in ['abrupt', 'bump']
    ]

    return config


def convert_to_serializable(data):
    if isinstance(data, dict):
        return {key: convert_to_serializable(value) for key, value in data.items()}
    elif isinstance(data, list):
        return np.array(data).tolist()
    elif isinstance(data, tuple):
        return [convert_to_serializable(value) for value in data]
    else:
        return data


if __name__ == '__main__':
    alpha = 0.05
    n_samples = 1000
    ns = (200, 500, 1000)       # as in the tables (previously also n = 100)
    stds = (1/2,)               # as in the tables (previously also 1/4 and 1)
    competitors = True          # False: only the proposed tests (8) and (9)
    local_alternatives = True   # False: without local alternatives (Tables 5, 6)
    center = True               # False: test (9) without centring
    out_dir = "results"

    config = get_config(n_samples, ns=ns, stds=stds)
    if not local_alternatives:
        config = [(args, kwargs) for args, kwargs in config
                  if 'local' not in args[2]]
    results = {}

    os.makedirs(out_dir, exist_ok=True)
    now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    suffix = "" if competitors else "_proposed"
    suffix += "" if center else "_uncentred"
    filepath = os.path.join(out_dir,
                            f"samples{n_samples}_" + now + suffix + ".json")

    quantile_null = estimate_quantile(alpha, hypothesis='null')
    quantile_const = estimate_quantile(alpha, hypothesis='const')
    print(f"Quantiles: (8) {quantile_null:.4f}, (9) {quantile_const:.4f}")

    for args, kwargs in config:
        arg_str = f"n{args[0]}_mu{args[2]}_{args[3]}_sigma{args[4]}"
        if kwargs:
            kwargs_str = "_".join(f"{k}{v}" for k, v in kwargs.items())
            arg_str += f"_{kwargs_str}"
        print(f"Starting experiment: {arg_str}")
        results[arg_str] = experiment(*args, alpha=alpha,
                                      quantile_null=quantile_null,
                                      quantile_const=quantile_const,
                                      seed=config_seed(arg_str),
                                      competitors=competitors, center=center,
                                      **kwargs)

        with open(filepath, 'w') as file:
            result_tmp = convert_to_serializable(results)
            json.dump(result_tmp, file, indent=4)

    print(f"Results written to {filepath}")
