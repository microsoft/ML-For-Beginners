"""Execute every English lesson notebook headless and check stored outputs.

Usage:  python .github/scripts/run_notebooks.py [--timeout 300] [--check-only]

Translation folders are never read. Notebooks are grouped like this:

* SKIP        - cannot run unattended by design (student starter, needs a data
                download or a package outside the scikit-learn core).
* LONG_RUNNING - run with a longer per-cell timeout than --timeout.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

EXCLUDED_PARTS = {
    "translations", "translated_images", "node_modules", ".ipynb_checkpoints",
    ".git", "quiz-app", "R",
}
# The R directories contain R-kernel notebook exports; their .Rmd sources are
# rendered by the dedicated R validation job instead.

SKIP = {
    "7-TimeSeries/3-SVR/working/notebook.ipynb":
        "Starter notebook: learners complete the missing code.",
    "8-Reinforcement/1-QLearning/notebook.ipynb":
        "Starter notebook: learners complete the missing code.",
    "8-Reinforcement/2-Gym/notebook.ipynb":
        "Starter notebook: learners complete the missing code.",
    "6-NLP/3-Translation-Sentiment/solution/notebook.ipynb":
        "Needs pride.txt, which learners download from Project Gutenberg.",
    "6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb":
        "Needs the Hotel Reviews dataset, which learners download from Kaggle.",
    "6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb":
        "Needs the Hotel Reviews dataset, which learners download from Kaggle.",
    "6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb":
        "Needs the filtered Hotel Reviews dataset created in a previous lesson.",
    "6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb":
        "Needs the filtered Hotel Reviews dataset created in a previous lesson.",
    "PyTorch_Fundamentals.ipynb":
        "Optional bonus notebook; needs PyTorch, which is outside the course's scikit-learn core.",
}

# Notebooks with a cell that legitimately runs longer than --timeout. Values
# are per-cell limits in seconds, with headroom over measured local runs.
LONG_RUNNING = {
    # Q-learning trains on 100,000 CartPole episodes: 274-422 s on a 4-CPU runner.
    "8-Reinforcement/2-Gym/solution/notebook.ipynb": 900,
}


def english_notebooks(root):
    for current, directories, filenames in os.walk(root):
        directories[:] = sorted(
            directory for directory in directories
            if directory not in EXCLUDED_PARTS
        )
        for filename in sorted(filenames):
            if filename.endswith(".ipynb"):
                yield Path(current) / filename


def stored_error_outputs(nb):
    return sum(
        1
        for cell in nb.cells
        if cell.cell_type == "code"
        for output in cell.get("outputs", [])
        if output.get("output_type") == "error"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--check-only", action="store_true",
                        help="Only check stored outputs; do not execute.")
    args = parser.parse_args()

    root = Path.cwd()
    failures = []

    for path in english_notebooks(root):
        rel = path.relative_to(root).as_posix()
        nb = nbformat.read(path, as_version=4)

        if stored_error_outputs(nb):
            failures.append(f"{rel}: stored output contains a traceback")

        if args.check_only or rel in SKIP:
            continue

        started = time.time()
        try:
            NotebookClient(
                nb, timeout=max(args.timeout, LONG_RUNNING.get(rel, 0)),
                kernel_name="python3",
                resources={"metadata": {"path": str(path.parent)}},
            ).execute()
            print(f"PASS  {rel} ({time.time() - started:.0f}s)", flush=True)
        except Exception as error:  # noqa: BLE001 - report any notebook failure
            reason = " | ".join(str(error).strip().splitlines()[-2:])[:300]
            failures.append(f"{rel}: {reason}")
            print(f"FAIL  {rel}", flush=True)

    for line in failures:
        print(f"::error::{line}")
    print(json.dumps({"failures": len(failures), "skipped": len(SKIP)}))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
