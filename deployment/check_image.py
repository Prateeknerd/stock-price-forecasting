"""Check artifact-independent API image prerequisites."""

import importlib.metadata
from pathlib import Path

REQUIRED = (
    "docs/research-protocol.md",
    "configs/research.toml",
    "configs/features.toml",
    "pyproject.toml",
    "uv.lock",
)


def check(root, torch_version):
    missing = [name for name in REQUIRED if not (root / name).is_file()]
    if missing:
        raise ValueError("Image is missing frozen source prerequisites: " + ", ".join(missing))
    if torch_version != "2.9.1+cpu":
        raise ValueError("Image does not contain the expected CPU PyTorch wheel")


if __name__ == "__main__":
    check(Path(__file__).resolve().parents[1], importlib.metadata.version("torch"))
    print("Frozen source prerequisites and CPU PyTorch wheel are present")
