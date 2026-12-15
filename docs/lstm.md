# LSTM forecasting

The LSTM uses the Phase 5 panel with the same reconciled SPY series, 34 ordered predictors and 1-, 5- and 20-session direct cumulative log-return targets. It builds 30-session windows ending at each forecast origin independently for each stock. Windows with missing or nonfinite predictors are unavailable. A validation window may use earlier sessions as context. The source query ends before 2025.

## Environment and reproduction

```powershell
uv sync --locked
uv run --locked python -m src.sequence.run
uv run --locked python -m src.sequence.report
```

Windows uses the locked PyTorch CUDA 12.8 build. Other platforms use the locked CPU build for tests. The program selects CUDA when PyTorch reports it is available and otherwise uses CPU. Before GPU training, verify the local driver and execute a small CUDA computation. Routine tests use CPU and do not require a GPU.

The verified local environment used Python 3.13.2, PyTorch 2.9.1+cu128 and an NVIDIA RTX 4050 Laptop GPU. A CUDA matrix product and a two-epoch LSTM smoke test succeeded. TensorFloat-32 is disabled for consistent CPU/GPU inference. Each reloaded GPU model is compared with CPU inference using relative tolerance 1e-4 and absolute tolerance 1e-6.

One LSTM layer with 32 hidden units processes each 30 × 34 sequence. A 0.1-dropout linear head outputs one normalized return. Training uses Adam at 0.001, weight decay 0.0001, chronological batches of 64, MSE on training-standardized targets, gradient clipping at 1.0, a maximum of 30 epochs, patience 5 and seed 42. Deterministic algorithms are requested from PyTorch. There is no lookback or architecture search.

## Chronology and stopping

For each outer year 2022, 2023 or 2024, the preceding calendar year is the inner stopping period. Inner training labels must mature before the first inner origin. Inner stopping labels must mature before the first outer origin. The model and its feature and target scaling are fitted on inner training windows only. Early stopping selects the epoch with the lowest inner return MAE.

The model is reinitialized and trained for exactly that many epochs on all eligible outer-training windows, with newly fitted training-only scaling. The feature scaler uses the unique predictor rows in those eligible training windows. The target mean and standard deviation are fitted on their training labels. The outer fold is used only for forecasts and evaluation. Training history, inner stopping curves, boundaries and selected epochs are saved.

The output report compares all six model families on identical LSTM origins. It recomputes baseline metrics on that intersection if any sequences are unavailable. Zero forecasts count as directionally correct only for an exactly zero realized return. Metrics are evaluated separately per stock, horizon and year, then relative MAE improvements are averaged equally across those 18 cells.

## Persistence and limitations

Successful runs write private checkpoints, curves, Parquet predictions and metrics to `data/sequence/runs/<id>/`. A latest pointer changes only after the full run succeeds. Checkpoints contain the CPU state dictionary, scaling values, target scaling, architecture, ordered predictors and fold metadata. The inference function checks feature order, sequence dimensions and nonfinite inputs, loads weights without retraining and can run on CPU or GPU. The standard local MLflow store records one run per stock, horizon and year.

The private findings report at `reports/generated/phase-7-findings.md` includes learning curves and validation comparisons. The small universe, overlapping horizons, retrospective corporate-action adjustments and unverified historical publication times limit interpretation. Validation errors and early-stopping curves do not establish future predictability.
