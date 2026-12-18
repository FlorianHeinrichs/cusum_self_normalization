#
# case_study_eeg.py
#
# Project: Self-Normalization for CUSUM-based Change Detection in Locally
#          Stationary Time Series
# Date: 2025-08-29 (revised 2026-12)
# Author: Florian Heinrichs
#
# Main script containing real data experiments.
#
# Revision (2026-12): data preparation moved to load_recordings() (unchanged);
# new plot_recordings() shows representative recordings with and without
# rejection of (9), including the estimated first departure (11).


from eeg_et_benchmark.load_data import load_dataset
import numpy as np
import pandas as pd

from tests.bootstrap_test import bootstrap_test
from tests.lle_based_tests import kernel_based_tests
from tests.lrv_based_tests import lrv_based_test
from tests.self_normalization import (test_constant_p_value, estimate_quantile,
                                      estimate_first_departure)


def load_recordings(folder: str) -> list:
    """
    Load EEG recordings, average the four channels and blocks of 250
    observations.

    :param folder: Folder to EEG data (if locally available).
    :return: List of time series as NumPy arrays.
    """
    task = "level-2-smooth"
    eeg_columns = ['EEG_TP9', 'EEG_AF7', 'EEG_AF8', 'EEG_TP10']
    exclude = ["P002_01", "P004_01"] + [
        f"P0{k}_01" for k in list(range(16, 21)) + list(range(62, 68)) + [79]]

    recordings = load_dataset(task=task, exclude=exclude, folder=folder)
    recordings = recordings[0] + recordings[1]

    series = []

    for rec in recordings:
        data = np.mean(rec[eeg_columns].to_numpy(), axis=1)
        n_len = int((len(data) // 250) * 250)
        data = np.mean(np.reshape(data[:n_len], (n_len // 250, 250)), axis=1)
        series.append(data)

    return series


def experiment(folder: str) -> dict:
    """
    Main function for running the experiments.

    :param folder: Folder to EEG data (if locally available).
    :return: p-values for each time series.
    """
    p_values = {}

    for i, data in enumerate(load_recordings(folder)):
        lle_based = kernel_based_tests(data, return_p_value=True)[0]
        p_values[i] = (lle_based['Rel_Dev_Gumbel'][0],
                       lle_based['Rel_Dev_Gauss'][0],
                       lle_based['L2_Self_Norm'][0],
                       bootstrap_test(data, return_p_value=True)[1],
                       lrv_based_test(data, return_p_value=True)[1],
                       test_constant_p_value(data, t0=1/3, t1=2/3)[0],
                       # test_constant_p_value(data, t0=1/3, t1=1/2)[0]
                       )

    return p_values


def plot_recordings(folder: str, n_examples: int = 2, alpha: float = 0.05):
    """
    Plot representative recordings for which (9) rejects (top row) or does
    not reject (bottom row) the hypothesis of a constant mean, chosen at evenly
    spaced positions of the sorted p-values within each group. For rejected
    recordings, the estimated first departure (11) with threshold q_{1-alpha}
    is marked (finite if and only if (9) rejects at level alpha).

    :param folder: Folder to EEG data (if locally available).
    :param n_examples: Number of recordings per group.
    :param alpha: Level of test.
    """
    import matplotlib.pyplot as plt
    from tueplots import bundles, figsizes

    plt.rcParams.update(bundles.icml2022(family="Times New Roman", usetex=False))
    plt.rcParams.update(figsizes.icml2022_full())

    series = load_recordings(folder)
    p_values = np.array([test_constant_p_value(x, t0=1/3, t1=2/3)[0]
                         for x in series])
    quantile = estimate_quantile(alpha)
    groups = [np.where(p_values <= alpha)[0], np.where(p_values > alpha)[0]]

    fig, axes = plt.subplots(2, n_examples, squeeze=False)

    for axs, group in zip(axes, groups):
        group = group[np.argsort(p_values[group])]
        k = min(n_examples, len(group))
        positions = np.round(np.linspace(0, len(group) - 1, k + 2)[1:-1])
        selected = group[positions.astype(int)] if k > 0 else []

        for ax in axs[k:]:
            ax.axis('off')

        for ax, idx in zip(axs, selected):
            x = series[idx]
            time = np.arange(1, len(x) + 1)
            ax.plot(time, x, c='gray')
            ax.plot(time, np.ones_like(x) * np.mean(x), c='black', ls='dashed')

            s_hat = estimate_first_departure(x, tau=quantile, t0=1/3, t1=2/3)
            if np.isfinite(s_hat):
                ax.axvline(s_hat * len(x), c='black', ls='dotted')

            ax.set_title(f"Recording {idx} ($p = {p_values[idx]:.3f}$)")
            ax.set_xlabel("block (250 observations)")

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    folder = "path/to/files"
    p_values = experiment(folder=folder)

    df = pd.DataFrame(p_values).transpose()

    # Print mean p-value
    print(df.mean())

    # Print empirical rejection rates
    print((df <= 0.05).mean())

    # Representative recordings with and without rejection of (9)
    # plot_recordings(folder=folder)
