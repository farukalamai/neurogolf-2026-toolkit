"""Load and represent ARC-AGI tasks as one-hot tensors."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .paths import task_json_path

BATCH, CHANNELS, HEIGHT, WIDTH = 1, 10, 30, 30
GRID_SHAPE = (BATCH, CHANNELS, HEIGHT, WIDTH)


@dataclass
class Pair:
    """A single input/output grid pair."""
    raw_input: list[list[int]]
    raw_output: list[list[int]]

    @property
    def input_h(self) -> int:
        return len(self.raw_input)

    @property
    def input_w(self) -> int:
        return len(self.raw_input[0]) if self.raw_input else 0

    @property
    def output_h(self) -> int:
        return len(self.raw_output)

    @property
    def output_w(self) -> int:
        return len(self.raw_output[0]) if self.raw_output else 0

    @property
    def input_tensor(self) -> np.ndarray:
        return grid_to_tensor(self.raw_input)

    @property
    def output_tensor(self) -> np.ndarray:
        return grid_to_tensor(self.raw_output)


@dataclass
class Task:
    num: int
    train: list[Pair]
    test: list[Pair]
    arc_gen: list[Pair]

    @property
    def all_pairs(self) -> list[Pair]:
        return self.train + self.test + self.arc_gen

    def iter_eligible(self) -> Iterator[Pair]:
        """Yield only pairs whose grids fit in 30x30 (the judge ignores larger)."""
        for p in self.all_pairs:
            if max(p.input_h, p.input_w, p.output_h, p.output_w) <= 30:
                yield p


def grid_to_tensor(grid: list[list[int]]) -> np.ndarray:
    """Convert a 2D color grid into the [1, 10, 30, 30] one-hot tensor expected by submissions."""
    t = np.zeros(GRID_SHAPE, dtype=np.float32)
    for r, row in enumerate(grid):
        if r >= HEIGHT:
            break
        for c, color in enumerate(row):
            if c >= WIDTH:
                break
            if 0 <= color < CHANNELS:
                t[0, color, r, c] = 1.0
    return t


def tensor_to_grid(tensor: np.ndarray) -> list[list[int]]:
    """Inverse of grid_to_tensor. Trims trailing blank rows/cols (matches reference utils)."""
    # Threshold: judge uses (>0). We follow the same so "almost 1" still counts.
    binary = (tensor > 0).astype(np.int32)
    _, _, h, w = binary.shape
    rows = []
    for r in range(h):
        row = []
        for c in range(w):
            colors = [k for k in range(CHANNELS) if binary[0, k, r, c] == 1]
            if len(colors) == 1:
                row.append(colors[0])
            elif not colors:
                row.append(10)  # "no color"
            else:
                row.append(11)  # "too many colors"
        while row and row[-1] == 10:
            row.pop()
        rows.append(row)
    while rows and not rows[-1]:
        rows.pop()
    return rows


def load_task(num: int) -> Task:
    with task_json_path(num).open() as f:
        data = json.load(f)
    return Task(
        num=num,
        train=[Pair(p["input"], p["output"]) for p in data.get("train", [])],
        test=[Pair(p["input"], p["output"]) for p in data.get("test", [])],
        arc_gen=[Pair(p["input"], p["output"]) for p in data.get("arc-gen", [])],
    )


def load_all_tasks() -> list[Task]:
    return [load_task(i) for i in range(1, 401)]
