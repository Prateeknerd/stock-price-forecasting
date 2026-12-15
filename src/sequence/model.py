"""Small direct-return LSTM with deterministic training and portable checkpoints."""

import os
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


class ReturnLSTM(nn.Module):
    def __init__(self, n_features: int, hidden_size: int = 32, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))

    def forward(self, x):
        sequence, _ = self.lstm(x)
        return self.head(sequence[:, -1, :]).squeeze(-1)


def device_for(prefer_cuda: bool = True) -> torch.device:
    return torch.device("cuda" if prefer_cuda and torch.cuda.is_available() else "cpu")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def fit_model(x, y, *, device, epochs=30, patience=5, validation=None, seed=42):
    """Train on chronological batches; early stopping uses an inner MAE if supplied."""
    if (
        x.ndim != 3
        or y.ndim != 1
        or len(x) != len(y)
        or not len(y)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or epochs < 1
        or patience < 1
    ):
        raise ValueError("Invalid training sequences or targets")
    if validation is not None:
        vx, vy = validation
        if (
            vx.ndim != 3
            or vx.shape[1:] != x.shape[1:]
            or vy.ndim != 1
            or len(vx) != len(vy)
            or not len(vy)
            or not np.isfinite(vx).all()
            or not np.isfinite(vy).all()
        ):
            raise ValueError("Invalid inner validation sequences or targets")
    seed_everything(seed)
    center = float(np.mean(y))
    scale = float(np.std(y))
    if not np.isfinite(scale) or scale < 1e-12:
        scale = 1.0
    inputs = torch.as_tensor(x, dtype=torch.float32, device=device)
    outputs = torch.as_tensor((y - center) / scale, dtype=torch.float32, device=device)
    net = ReturnLSTM(x.shape[2]).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = nn.MSELoss()
    best, best_epoch, stale = float("inf"), 0, 0
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        for begin in range(0, len(inputs), 64):
            optimizer.zero_grad(set_to_none=True)
            prediction = net(inputs[begin : begin + 64])
            loss = criterion(prediction, outputs[begin : begin + 64])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()
        net.eval()
        with torch.no_grad():
            train_pred = net(inputs).cpu().numpy() * scale + center
        train_mae = float(np.mean(np.abs(train_pred - y)))
        record = {"epoch": epoch, "train_mae": train_mae}
        if validation is not None:
            vx, vy = validation
            with torch.no_grad():
                val_pred = net(torch.as_tensor(vx, dtype=torch.float32, device=device))
                val_pred = val_pred.cpu().numpy() * scale + center
            score = float(np.mean(np.abs(val_pred - vy)))
            record["inner_mae"] = score
            if score < best - 1e-7:
                best, best_epoch, stale = score, epoch, 0
            else:
                stale += 1
        history.append(record)
        if validation is not None and stale >= patience:
            break
    return net, center, scale, best_epoch if validation is not None else epochs, history


def checkpoint(net, scaler, features, lookback, center, scale, metadata):
    return {
        "state_dict": {key: value.detach().cpu() for key, value in net.state_dict().items()},
        "features": list(features),
        "lookback": int(lookback),
        "feature_mean": torch.tensor(scaler.mean_, dtype=torch.float64),
        "feature_scale": torch.tensor(scaler.scale_, dtype=torch.float64),
        "target_mean": float(center),
        "target_scale": float(scale),
        "metadata": metadata,
        "hidden_size": 32,
        "dropout": 0.1,
    }


def predict(checkpoint_data, windows, features, *, device=None, batch_size=256):
    """Predict without fitting, checking feature order and sequence dimensions."""
    if list(features) != checkpoint_data["features"]:
        raise ValueError("Predictor order differs from saved model")
    x = np.asarray(windows, dtype=float)
    if (
        x.ndim != 3
        or x.shape[1:] != (checkpoint_data["lookback"], len(checkpoint_data["features"]))
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid sequence dimensions or non-finite input")
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    device = device or device_for()
    mean = checkpoint_data["feature_mean"].numpy()
    scale = checkpoint_data["feature_scale"].numpy()
    x = ((x - mean) / scale).astype(np.float32)
    net = ReturnLSTM(x.shape[2], checkpoint_data["hidden_size"], checkpoint_data["dropout"])
    net.load_state_dict(checkpoint_data["state_dict"])
    net.to(device).eval()
    output = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            result = net(torch.as_tensor(x[start : start + batch_size], device=device))
            output.append(result.cpu().numpy())
    if not output:
        return np.empty(0, dtype=float)
    result = (
        np.concatenate(output) * checkpoint_data["target_scale"] + checkpoint_data["target_mean"]
    )
    if result.shape != (len(x),) or not np.isfinite(result).all():
        raise ValueError("Invalid forecast output")
    return result
