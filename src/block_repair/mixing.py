"""Rank-normalized split-Rhat and autocorrelation ESS for sampler observables.

Following Vehtari et al., https://doi.org/10.1214/20-BA1221 . These are empirical
diagnostics, not a bound on total-variation error of a finite MCMC sample.
"""

from statistics import NormalDist

import numpy as np


def rank_normalize(values: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    starts = np.cumsum(counts) - counts
    ranks = starts + (counts + 1) / 2
    probabilities = (ranks - .375) / (values.size + .25)
    normal = np.array([NormalDist().inv_cdf(float(p)) for p in probabilities])
    return normal[inverse].reshape(values.shape)


def split_chains(values: np.ndarray) -> np.ndarray:
    half = values.shape[1] // 2
    return np.concatenate((values[:, :half], values[:, -half:]), axis=0)


def rhat(values: np.ndarray) -> float | None:
    within = float(np.var(values, axis=1, ddof=1).mean())
    between = float(values.shape[1] * np.var(values.mean(1), ddof=1))
    if within < 1e-15:
        return 1.0 if between < 1e-15 else None
    variance = (values.shape[1] - 1) / values.shape[1] * within + between / values.shape[1]
    return float(np.sqrt(variance / within))


def effective_sample_size(values: np.ndarray) -> float | None:
    chains, draws = values.shape
    centered = values - values.mean(axis=1, keepdims=True)
    within = float(np.var(values, axis=1, ddof=1).mean())
    between = float(draws * np.var(values.mean(1), ddof=1))
    variance = (draws - 1) / draws * within + between / draws
    if variance < 1e-15 or within < 1e-15:
        return None
    fft_size = 1 << (2 * draws - 1).bit_length()
    transformed = np.fft.rfft(centered, n=fft_size, axis=1)
    autocov = np.fft.irfft(transformed * transformed.conj(), n=fft_size, axis=1)[:, :draws] / draws
    rho = 1 - (within - autocov.mean(axis=0)) / variance
    rho[0] = 1
    pair_sum, previous = 0.0, float("inf")
    for first in range(0, draws - 1, 2):
        pair = float(rho[first] + rho[first + 1])
        if pair < 0:
            break
        pair = min(pair, previous)
        pair_sum += pair
        previous = pair
    tau = max(1.0, -1 + 2 * pair_sum)
    return float(min(chains * draws, chains * draws / tau))


def diagnose(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 8:
        raise ValueError("Mixing diagnostics need >=2 chains and >=8 draws")
    if not np.isfinite(values).all():
        raise ValueError("Chain observables must be finite")
    if np.ptp(values) < 1e-12:
        return {"status": "constant_observable", "rank_split_rhat": None, "bulk_ess": None}
    split = split_chains(values)
    ranked = rank_normalize(split)
    rank_rhat = rhat(ranked)
    folded_rhat = rhat(rank_normalize(np.abs(split - np.median(split))))
    if rank_rhat is None or folded_rhat is None:
        return {"status": "chain_disagreement_without_within_chain_variation", "rank_split_rhat": None, "bulk_ess": None}
    return {"status": "available", "rank_split_rhat": max(rank_rhat, folded_rhat),
            "bulk_ess": effective_sample_size(ranked), "retained_draws": int(values.size)}
