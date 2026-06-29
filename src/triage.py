"""Triage all 400 tasks: extract structural features per task and bucket them.

This is a *static* analysis of the (input, output) pairs — we don't run any
neural networks here. The goal is to identify trivially-solvable tasks
(identity, color permutation, axis flips, etc.) so we attack the easy money
first.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Iterable

import numpy as np

from .tasks import Pair, Task, load_all_tasks


@dataclass
class TaskFeatures:
    task_num: int
    n_pairs: int
    sizes_match: bool                # every pair has input_shape == output_shape
    output_equals_input: bool        # every pair has output == input
    all_inputs_same_size: bool
    all_outputs_same_size: bool
    input_color_set: list[int]       # union of colors appearing in any input
    output_color_set: list[int]      # union of colors appearing in any output
    color_perm_candidate: bool       # one-to-one mapping from input color to output color across all pairs
    color_perm_mapping: dict[int, int] | None
    horiz_flip_candidate: bool
    vert_flip_candidate: bool
    transpose_candidate: bool
    rot180_candidate: bool
    upscale_factor: int | None = None      # output = input upscaled by f×f (blocky)
    downscale_factor: int | None = None    # output = input maxpooled by f×f
    bucket: str = "unsolved"

    def to_dict(self) -> dict:
        d = asdict(self)
        # JSON-friendliness: dict keys must be strings.
        if d["color_perm_mapping"] is not None:
            d["color_perm_mapping"] = {str(k): v for k, v in d["color_perm_mapping"].items()}
        return d


def _grid_shape(grid: list[list[int]]) -> tuple[int, int]:
    return (len(grid), len(grid[0]) if grid else 0)


def _colors_in(grid: list[list[int]]) -> set[int]:
    return {c for row in grid for c in row}


def _try_color_permutation(pairs: list[Pair]) -> dict[int, int] | None:
    """Return a deterministic color->color mapping that works for every pair,
    or None if no single mapping fits."""
    mapping: dict[int, int] = {}
    for pair in pairs:
        if _grid_shape(pair.raw_input) != _grid_shape(pair.raw_output):
            return None
        for r, row in enumerate(pair.raw_input):
            for c, color in enumerate(row):
                target = pair.raw_output[r][c]
                if color in mapping and mapping[color] != target:
                    return None
                mapping[color] = target
    return mapping


def _equals(a: list[list[int]], b: list[list[int]]) -> bool:
    return _grid_shape(a) == _grid_shape(b) and all(
        a_row == b_row for a_row, b_row in zip(a, b)
    )


def _hflip(grid: list[list[int]]) -> list[list[int]]:
    return [list(reversed(row)) for row in grid]


def _vflip(grid: list[list[int]]) -> list[list[int]]:
    return list(reversed(grid))


def _transpose(grid: list[list[int]]) -> list[list[int]]:
    if not grid:
        return []
    return [list(col) for col in zip(*grid)]


def _rot180(grid: list[list[int]]) -> list[list[int]]:
    return _hflip(_vflip(grid))


def _upscale(grid: list[list[int]], factor: int) -> list[list[int]]:
    """Each input cell becomes a factor×factor block of the same color."""
    out: list[list[int]] = []
    for row in grid:
        expanded = [c for c in row for _ in range(factor)]
        for _ in range(factor):
            out.append(list(expanded))
    return out


def _downscale_uniform_blocks(grid: list[list[int]], factor: int) -> list[list[int]] | None:
    """A factor× downscale is well-defined for one-hot MaxPool only when every
    factor×factor block is uniform — otherwise multiple channels would fire at
    the output cell and we'd get a multi-color result (judged invalid).
    """
    h, w = _grid_shape(grid)
    if h % factor or w % factor:
        return None
    out: list[list[int]] = []
    for r in range(0, h, factor):
        row: list[int] = []
        for c in range(0, w, factor):
            block = {grid[r + dr][c + dc] for dr in range(factor) for dc in range(factor)}
            if len(block) != 1:
                return None
            row.append(next(iter(block)))
        out.append(row)
    return out


def analyze_task(task: Task) -> TaskFeatures:
    pairs = list(task.iter_eligible())
    n = len(pairs)
    if n == 0:
        return TaskFeatures(
            task_num=task.num,
            n_pairs=0,
            sizes_match=False,
            output_equals_input=False,
            all_inputs_same_size=False,
            all_outputs_same_size=False,
            input_color_set=[],
            output_color_set=[],
            color_perm_candidate=False,
            color_perm_mapping=None,
            horiz_flip_candidate=False,
            vert_flip_candidate=False,
            transpose_candidate=False,
            rot180_candidate=False,
        )

    sizes_match = all(_grid_shape(p.raw_input) == _grid_shape(p.raw_output) for p in pairs)
    in_shapes = {_grid_shape(p.raw_input) for p in pairs}
    out_shapes = {_grid_shape(p.raw_output) for p in pairs}
    eq = all(_equals(p.raw_input, p.raw_output) for p in pairs)
    in_colors = sorted({c for p in pairs for c in _colors_in(p.raw_input)})
    out_colors = sorted({c for p in pairs for c in _colors_in(p.raw_output)})

    perm = _try_color_permutation(pairs)
    perm_candidate = perm is not None and any(k != v for k, v in (perm or {}).items())

    hflip = all(_equals(_hflip(p.raw_input), p.raw_output) for p in pairs)
    vflip = all(_equals(_vflip(p.raw_input), p.raw_output) for p in pairs)
    transp = all(_equals(_transpose(p.raw_input), p.raw_output) for p in pairs)
    rot = all(_equals(_rot180(p.raw_input), p.raw_output) for p in pairs)
    # Spatial transforms via Gather over the full 30x30 grid only work when
    # every input is already 30x30 (otherwise the zero-padding region moves).
    all_30x30 = all(_grid_shape(p.raw_input) == (30, 30) for p in pairs)
    hflip = hflip and all_30x30
    vflip = vflip and all_30x30
    rot = rot and all_30x30

    # Integer upscale: output H/W == factor * input H/W AND output equals the
    # blocky upscale of input. Try factors 2 and 3 (factor*30 must still fit
    # in the 30×30 envelope — so input must be ≤ 30/factor).
    upscale_f: int | None = None
    for factor in (2, 3):
        if all(
            _grid_shape(p.raw_output)
            == (_grid_shape(p.raw_input)[0] * factor, _grid_shape(p.raw_input)[1] * factor)
            and _grid_shape(p.raw_output)[0] <= 30
            and _grid_shape(p.raw_output)[1] <= 30
            and _equals(_upscale(p.raw_input, factor), p.raw_output)
            for p in pairs
        ):
            upscale_f = factor
            break

    downscale_f: int | None = None
    for factor in (2, 3):
        def ok_pair(p: Pair, factor=factor) -> bool:
            ih, iw = _grid_shape(p.raw_input)
            oh, ow = _grid_shape(p.raw_output)
            if (oh, ow) != (ih // factor, iw // factor):
                return False
            if ih % factor or iw % factor:
                return False
            down = _downscale_uniform_blocks(p.raw_input, factor)
            return down is not None and _equals(down, p.raw_output)
        if all(ok_pair(p) for p in pairs):
            downscale_f = factor
            break
    # Transpose flips H/W axes — works as long as input shape == output shape
    # transposed (the padding stays in the bottom-right either way).
    transp_geom_ok = all(
        _grid_shape(p.raw_input) == (_grid_shape(p.raw_output)[1], _grid_shape(p.raw_output)[0])
        for p in pairs
    )
    transp = transp and transp_geom_ok

    feats = TaskFeatures(
        task_num=task.num,
        n_pairs=n,
        sizes_match=sizes_match,
        output_equals_input=eq,
        all_inputs_same_size=len(in_shapes) == 1,
        all_outputs_same_size=len(out_shapes) == 1,
        input_color_set=in_colors,
        output_color_set=out_colors,
        color_perm_candidate=perm_candidate,
        color_perm_mapping=perm if perm_candidate else None,
        horiz_flip_candidate=hflip,
        vert_flip_candidate=vflip,
        transpose_candidate=transp,
        rot180_candidate=rot,
        upscale_factor=upscale_f,
        downscale_factor=downscale_f,
    )

    if eq:
        feats.bucket = "identity"
    elif hflip:
        feats.bucket = "hflip"
    elif vflip:
        feats.bucket = "vflip"
    elif rot:
        feats.bucket = "rot180"
    elif transp:
        feats.bucket = "transpose"
    elif upscale_f is not None:
        feats.bucket = f"upscale{upscale_f}"
    elif downscale_f is not None:
        feats.bucket = f"downscale{downscale_f}"
    elif perm_candidate:
        feats.bucket = "color_perm"
    elif sizes_match:
        feats.bucket = "same_size"
    else:
        feats.bucket = "resize"

    return feats


def analyze_all() -> list[TaskFeatures]:
    return [analyze_task(t) for t in load_all_tasks()]


def summary(features: Iterable[TaskFeatures]) -> str:
    buckets = Counter(f.bucket for f in features)
    lines = [f"Bucket counts (out of {sum(buckets.values())}):"]
    for bucket, count in buckets.most_common():
        lines.append(f"  {bucket:<14s} {count:>3d}")
    return "\n".join(lines)


if __name__ == "__main__":
    feats = analyze_all()
    print(summary(feats))
    with open("triage.json", "w") as f:
        json.dump([f.to_dict() for f in feats], f, indent=2)
    print("\nWrote triage.json")
