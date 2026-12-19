"""Build and execute Flock's reproducible research notebooks from notebooks/src/*.py."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NOTEBOOKS_DIR = Path(__file__).resolve().parent
SRC_DIR = NOTEBOOKS_DIR / "src"
ROOT_DIR = NOTEBOOKS_DIR.parent
CACHE_DIR = ROOT_DIR / "ml" / ".cache" / "research"

NOTEBOOKS = [
    "01_eda_and_theory",
    "02_encounter_classification",
    "03_payoff_regression",
    "04_dominance_and_trajectories",
]


def ensure_research_data(force: bool = False) -> None:
    expected = ["encounters.json", "ess_sweep.json", "dominance_eval.json", "trajectories.json"]
    if force or not all((CACHE_DIR / name).exists() for name in expected):
        print("Generating cached synthetic research datasets via Flock's JS engine...", flush=True)
        subprocess.run(["node", "ml/export_research.cjs"], cwd=ROOT_DIR, check=True)


def parse_script_to_notebook(src_path: Path) -> nbformat.NotebookNode:
    """Convert a `# %%` / `# %% [markdown]` Python script into a NotebookNode."""
    lines = src_path.read_text(encoding="utf-8").splitlines()
    cells = []
    kind: str | None = None
    buf: list[str] = []

    def flush() -> None:
        if kind is None:
            return
        if kind == "markdown":
            md_lines = [
                line[2:] if line.startswith("# ") else ("" if line == "#" else line)
                for line in buf
            ]
            text = "\n".join(md_lines).strip()
            if text:
                cells.append(nbformat.v4.new_markdown_cell(text))
        else:
            code = "\n".join(buf).strip()
            if code:
                cells.append(nbformat.v4.new_code_cell(code))

    for line in lines:
        if line.startswith("# %% [markdown]"):
            flush()
            kind = "markdown"
            buf = []
        elif line.startswith("# %%"):
            flush()
            kind = "code"
            buf = []
        else:
            if kind is None:
                kind = "code"
            buf.append(line)
    flush()

    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.12"}
    return nb


def build_one(name: str, timeout: int = 300) -> Path:
    src_path = SRC_DIR / f"{name}.py"
    out_path = NOTEBOOKS_DIR / f"{name}.ipynb"
    if not src_path.exists():
        raise FileNotFoundError(f"Notebook source not found: {src_path}")

    t0 = time.perf_counter()
    nb = parse_script_to_notebook(src_path)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT_DIR / "ml") + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT_DIR)}},
    )
    # Run in the repository root with ml/ on sys.path.
    old_py = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = env["PYTHONPATH"]
    try:
        client.execute()
    finally:
        if old_py is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = old_py

    with out_path.open("w", encoding="utf-8") as fh:
        nbformat.write(nb, fh)
    dt = time.perf_counter() - t0
    print(f"Built {out_path.relative_to(ROOT_DIR)} ({len(nb.cells)} cells, {dt:.1f}s)", flush=True)
    return out_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "names",
        nargs="*",
        help=f"Optional notebook names to build (default: all). Choices: {', '.join(NOTEBOOKS)}",
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Regenerate cached research datasets from src/model.js before building.",
    )
    args = parser.parse_args(argv)
    targets = args.names or NOTEBOOKS
    ensure_research_data(force=args.refresh_data)
    for name in targets:
        build_one(name)


if __name__ == "__main__":
    main(sys.argv[1:])
