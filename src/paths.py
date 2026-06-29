"""Shared filesystem constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "neurogolf-2026"
SOLUTIONS_DIR = ROOT / "solutions"
SUBMISSION_DIR = ROOT / "submission"
TRACE_DIR = ROOT / "traces"

for d in (SOLUTIONS_DIR, SUBMISSION_DIR, TRACE_DIR):
    d.mkdir(exist_ok=True)


def task_json_path(task_num: int) -> Path:
    return DATA_DIR / f"task{task_num:03d}.json"


def solution_onnx_path(task_num: int) -> Path:
    return SOLUTIONS_DIR / f"task{task_num:03d}.onnx"
