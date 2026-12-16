"""Install the CPU-wheel integrity adapter before starting the container API."""

import uvicorn

from deployment.verify_cpu import verify
from src.uncertainty import calibration, integrity

integrity.verify = verify
calibration.verify = verify

if __name__ == "__main__":
    uvicorn.run("src.api.app:app", host="0.0.0.0", port=8000, log_level="info")
