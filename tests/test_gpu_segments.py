"""Exercise the actual notebook's segment boundaries without CUDA or training."""

import json
import sys
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/02_gpu_training.ipynb"


@pytest.fixture
def segment(tmp_path):
    cells = json.loads(NOTEBOOK.read_bytes())["cells"]
    code = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    for index, cell in enumerate(code, 1):
        compile(cell, f"notebook-cell-{index}", "exec")
    namespace = {"workspace": Path(__file__).resolve().parents[1], "sys": sys, "durable": tmp_path}
    exec(next(cell for cell in code if "def inspect_full_run" in cell), namespace)
    assert namespace["inspect_full_run"]("A") == {"track": "A", "completed_epochs": 0}
    exec(next(cell for cell in code if "def execute_full_segment" in cell), namespace)
    calls = []
    progress = {"A": 0, "D": 0}

    def train(track, target):
        calls.append((track, target))
        progress[track] = target

    def inspect(track):
        return {"completed_epochs": progress[track], "optimizer_iterations": progress[track] * 1086}

    namespace.update(
        RUN_PILOTS=False,
        BUNDLE_SHA256=namespace["FULL_BUNDLE_SHA256"],
        train_full_track=train,
        inspect_full_run=inspect,
    )
    return namespace, calls, progress


def test_segment_initializes_both_tracks_then_skips_completed_epochs(segment):
    ns, calls, _ = segment
    ns["execute_full_segment"](100)
    assert calls == [("A", 1), ("D", 1), ("A", 100), ("D", 100)]
    calls.clear()
    ns["execute_full_segment"](100)
    assert calls == []


def test_resume_runs_only_incomplete_track_and_rejects_skipped_segment(segment):
    ns, calls, progress = segment
    progress.update(A=200, D=160)
    with pytest.raises(ValueError, match="earlier segment"):
        ns["execute_full_segment"](300)
    assert calls == []
    ns["execute_full_segment"](200)
    assert calls == [("D", 200)]
    assert ns["SEGMENT_ITERATIONS"] == {100: 108600, 200: 217200, 300: 325800, 400: 434400}
