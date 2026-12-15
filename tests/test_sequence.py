"""CPU-only synthetic checks for sequence isolation and deterministic training."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.sequence.data import fit_scaler, scale_windows, sequences, split
from src.sequence.model import checkpoint, device_for, fit_model, predict


@pytest.fixture
def panel():
    dates = pd.bdate_range("2019-01-01", "2023-12-29")
    parts = []
    for ticker, shift in (("AAPL", 0), ("MSFT", 1000)):
        x = np.arange(len(dates), dtype=float)
        frame = pd.DataFrame(
            {
                "ticker": ticker,
                "trading_date": dates,
                "a": x + shift,
                "b": np.sin(x / 10),
            }
        )
        for horizon in (1, 5, 20):
            frame[f"target_{horizon}"] = np.sin(x / 20) / 100
            frame[f"maturity_{horizon}"] = pd.Series(dates).shift(-horizon)
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def test_sequences_preserve_ticker_and_future_isolation(panel):
    original = sequences(panel, "AAPL", ["a", "b"], 30)
    assert original.windows.shape[1:] == (30, 2)
    assert original.rows.ticker.eq("AAPL").all()
    np.testing.assert_allclose(original.windows[:, -1, 0], original.rows.a)
    changed = panel.copy()
    changed.loc[(changed.ticker == "AAPL") & (changed.trading_date >= "2022-01-01"), "a"] += 10000
    changed.loc[changed.ticker == "MSFT", "a"] -= 50000
    altered = sequences(changed, "AAPL", ["a", "b"], 30)
    before = original.rows.trading_date < "2022-01-01"
    np.testing.assert_allclose(original.windows[before], altered.windows[before])


@pytest.mark.parametrize("horizon", [1, 5, 20])
def test_fold_and_scaler_only_use_training_windows(panel, horizon):
    samples = sequences(panel, "AAPL", ["a", "b"], 30)
    train, val = split(
        samples.rows, horizon, pd.Timestamp("2022-01-03"), pd.Timestamp("2023-01-01")
    )
    assert samples.rows.iloc[train][f"maturity_{horizon}"].max() < pd.Timestamp("2022-01-03")
    assert samples.rows.iloc[val][f"maturity_{horizon}"].max() < pd.Timestamp("2023-01-01")
    scaler = fit_scaler(samples, train)
    changed = panel.copy()
    changed.loc[changed.trading_date >= "2022-01-03", "a"] += 100000
    altered = sequences(changed, "AAPL", ["a", "b"], 30)
    train2, _ = split(altered.rows, horizon, pd.Timestamp("2022-01-03"), pd.Timestamp("2023-01-01"))
    np.testing.assert_allclose(fit_scaler(altered, train2).mean_, scaler.mean_)
    assert np.isfinite(scale_windows(samples.windows[val], scaler)).all()


def test_checkpoint_training_cpu_and_early_stopping(panel, tmp_path, monkeypatch):
    samples = sequences(panel, "AAPL", ["a", "b"], 10)
    training = np.arange(50)
    scaler = fit_scaler(samples, training)
    x = scale_windows(samples.windows[training], scaler)
    y = np.linspace(-0.02, 0.02, len(x))
    monkeypatch.setattr(torch.optim.Adam, "step", lambda self, *a, **k: None)
    net, center, scale, selected, history = fit_model(
        x, y, device=torch.device("cpu"), epochs=5, patience=1, validation=(x, y)
    )
    assert selected == 1 and len(history) == 2
    saved = checkpoint(net, scaler, ["a", "b"], 10, center, scale, {"ticker": "AAPL"})
    path = tmp_path / "weights.pt"
    torch.save(saved, path)
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    output = predict(loaded, samples.windows[training], ["a", "b"], device=torch.device("cpu"))
    np.testing.assert_allclose(
        output,
        predict(
            loaded, samples.windows[training], ["a", "b"], device=torch.device("cpu"), batch_size=7
        ),
        atol=1e-7,
    )
    assert output.shape == (50,)
    with pytest.raises(ValueError, match="order"):
        predict(loaded, samples.windows[training], ["b", "a"])
    with pytest.raises(ValueError, match="dimensions"):
        predict(loaded, samples.windows[training, :-1], ["a", "b"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert device_for().type == "cpu"


def test_cpu_training_is_deterministic_and_missing_windows_are_excluded(panel):
    changed = panel.copy()
    aapl = changed.index[changed.ticker == "AAPL"]
    changed.loc[aapl[40], "a"] = np.nan
    samples = sequences(changed, "AAPL", ["a", "b"], 10)
    assert not samples.rows.trading_date.isin(changed.loc[aapl[40:50], "trading_date"]).any()
    train = np.arange(30)
    scaler = fit_scaler(samples, train)
    x = scale_windows(samples.windows[train], scaler)
    y = samples.rows.iloc[train].target_1.to_numpy()
    first = fit_model(x, y, device=torch.device("cpu"), epochs=2, seed=42)
    second = fit_model(x, y, device=torch.device("cpu"), epochs=2, seed=42)
    for name, value in first[0].state_dict().items():
        torch.testing.assert_close(value, second[0].state_dict()[name], rtol=0, atol=0)
