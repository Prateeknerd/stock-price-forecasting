"""Dependence-aware paired forecast loss comparisons."""

import hashlib

import numpy as np
import pandas as pd


def block_interval(difference, block_length, *, replicates=2000, seed=42):
    """95% percentile interval for mean paired loss difference using circular blocks."""
    values = np.asarray(difference, dtype=float)
    if values.ndim != 1 or len(values) < block_length or block_length < 1 or replicates < 1:
        raise ValueError("Invalid paired sample or block length")
    if not np.isfinite(values).all():
        raise ValueError("Loss differences must be finite")
    rng = np.random.default_rng(seed)
    n = len(values)
    block_count = (n + block_length - 1) // block_length
    starts = rng.integers(0, n, size=(replicates, block_count))
    indices = (starts[:, :, None] + np.arange(block_length)) % n
    samples = values[indices.reshape(replicates, -1)[:, :n]].mean(axis=1)
    return np.quantile(samples, [0.025, 0.975])


def comparisons(forecasts: pd.DataFrame):
    rows = []
    for (ticker, horizon), group in forecasts.groupby(["ticker", "horizon"]):
        naive = group[group.model == "zero"].set_index("trading_date").sort_index()
        for model in sorted(set(group.model) - {"zero"}):
            other = group[group.model == model].set_index("trading_date").sort_index()
            if not naive.index.equals(other.index):
                raise ValueError("Model origins differ")
            np.testing.assert_allclose(naive.actual_return, other.actual_return)
            difference = (
                other.predicted_return - other.actual_return
            ).abs() - naive.actual_return.abs()
            seed = int.from_bytes(
                hashlib.sha256(f"42:{ticker}:{horizon}:{model}".encode()).digest()[:4], "big"
            )
            for block in (20, 60):
                low, high = block_interval(difference, block, seed=seed)
                rows.append(
                    {
                        "ticker": ticker,
                        "horizon": horizon,
                        "model": model,
                        "block": block,
                        "mean_loss_difference": difference.mean(),
                        "lower": low,
                        "upper": high,
                    }
                )
    return pd.DataFrame(rows)
