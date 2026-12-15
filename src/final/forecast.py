"""Create auditable forecast records with adjusted-price conversions."""

import numpy as np


def records_for(valid, estimate, horizon, family, version):
    estimate = np.asarray(estimate, dtype=float)
    target = valid[f"target_{horizon}"].to_numpy(dtype=float)
    price = valid.close.to_numpy(dtype=float)
    if estimate.shape != target.shape or not np.isfinite(estimate).all():
        raise ValueError("Invalid forecast shape or values")
    if not np.isfinite(target).all() or not np.isfinite(price).all() or (price <= 0).any():
        raise ValueError("Invalid outcome or origin price")
    records = valid[["ticker", "trading_date", f"maturity_{horizon}"]].copy()
    records = records.rename(columns={f"maturity_{horizon}": "maturity"})
    if (records.maturity <= records.trading_date).any():
        raise ValueError("Forecast maturity must follow its origin")
    records["horizon"], records["model"], records["model_version"] = horizon, family, version
    records["actual_return"], records["predicted_return"] = target, estimate
    records["origin_price"] = price
    records["actual_price"] = price * np.exp(target)
    records["predicted_price"] = price * np.exp(estimate)
    records["error"] = estimate - target
    records["volatility_20"] = valid.volatility_20.to_numpy()
    return records
