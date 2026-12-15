"""Execute the source notebook locally and export the private findings report."""

import json
import tempfile
import tomllib
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from traitlets.config import Config

from marketdata.archive import atomic_write, digest
from marketdata.sample import ROOT


def main():
    notebooks = ROOT / "notebooks"
    source = notebooks / "01_time_series_analysis.source.ipynb"
    with (ROOT / "configs/eda.toml").open("rb") as stream:
        policy = tomllib.load(stream)
    bars = ROOT / "data/snapshots" / policy["snapshot"] / "bars.parquet"
    original = digest(bars)
    if original != policy["parquet_sha256"]:
        raise ValueError("Unexpected source snapshot.")
    nb = nbformat.read(source, as_version=4)
    if any(c.get("outputs") for c in nb.cells):
        raise ValueError("The tracked notebook source must have empty outputs.")
    # Launch the locked interpreter regardless of kernels registered on the host.
    import sys

    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager

    with tempfile.TemporaryDirectory() as tmp:
        kernel = Path(tmp) / "eda"
        kernel.mkdir()
        (kernel / "kernel.json").write_text(
            json.dumps(
                {
                    "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                    "display_name": "Research Python",
                    "language": "python",
                }
            )
        )
        manager = KernelManager(
            kernel_name="eda", kernel_spec_manager=KernelSpecManager(kernel_dirs=[tmp])
        )
        client = NotebookClient(
            nb, timeout=180, km=manager, resources={"metadata": {"path": str(ROOT)}}
        )
        try:
            client.execute()
        finally:
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
    if digest(bars) != original:
        raise ValueError("Source snapshot changed during analysis.")
    if any(c.execution_count is None for c in nb.cells if c.cell_type == "code"):
        raise RuntimeError("Notebook did not finish execution.")
    atomic_write(notebooks / "01_time_series_analysis.ipynb", nbformat.writes(nb).encode())
    config = Config()
    config.HTMLExporter.exclude_input = True
    config.HTMLExporter.exclude_output_prompt = True
    config.HTMLExporter.exclude_input_prompt = True
    exporter = HTMLExporter(config=config)
    html, _ = exporter.from_notebook_node(
        nb, resources={"metadata": {"name": "Training-period findings"}}
    )
    report = ROOT / "reports/generated/phase-3-findings.html"
    atomic_write(report, html.encode("utf-8"))
    print(
        f"Executed {sum(c.cell_type == 'code' for c in nb.cells)} analysis cells. Report: {report}"
    )


if __name__ == "__main__":
    main()
