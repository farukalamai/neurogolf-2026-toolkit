"""End-to-end solver: try every strategy on every task and keep the best.

Strategy order (cheapest first to bias toward small networks when multiple
work):
1. identity (cost 0, 25 pts)
2. constant output (cost ~9000 = 25 - ln(9000) ≈ 15.9 pts)
3. transpose / flips (cost = 30 int64s = 240 bytes for indices, or 0 for
   transpose; 25 - ln(240) ≈ 19.5 pts; 25 for transpose)
4. color permutation (1x1 conv, 100 params + 0 mem ≈ 20.4 pts)
5. fitted Conv k=1 (100 params ≈ 20.4 pts)
6. fitted Conv k=3 (900 params ≈ 18.2 pts)
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import onnx

from .conv_learner import build_model_from_fit, fit_conv
from .onnx_constant import build_constant_output_model
from .onnx_primitives import (
    color_permutation,
    horizontal_flip,
    identity_network,
    transpose_hw,
    vertical_flip,
)
from .onnx_resize import downscale_maxpool, upscale_blocky
from .paths import solution_onnx_path
from .tasks import Task, load_task
from .triage import TaskFeatures, analyze_all
from .validator import validate


@dataclass
class SolveResult:
    task_num: int
    bucket: str
    strategy: str | None
    params: int | None
    memory: int | None
    points: float
    elapsed: float

    def to_dict(self) -> dict:
        return asdict(self)


def _rot180_model() -> onnx.ModelProto:
    from .onnx_primitives import HEIGHT, WIDTH, DTYPE, GRID_SHAPE, IR_VERSION, OPSET, _input, _output
    from onnx import helper, TensorProto
    h_idx = np.arange(HEIGHT - 1, -1, -1, dtype=np.int64)
    w_idx = np.arange(WIDTH - 1, -1, -1, dtype=np.int64)
    h_init = helper.make_tensor("h_idx", TensorProto.INT64, [HEIGHT], h_idx.tolist())
    w_init = helper.make_tensor("w_idx", TensorProto.INT64, [WIDTH], w_idx.tolist())
    n1 = helper.make_node("Gather", ["input", "h_idx"], ["mid"], axis=2)
    n2 = helper.make_node("Gather", ["mid", "w_idx"], ["output"], axis=3)
    g = helper.make_graph(
        [n1, n2], "g", [_input()], [_output()], [h_init, w_init],
        value_info=[helper.make_tensor_value_info("mid", DTYPE, GRID_SHAPE)],
    )
    return helper.make_model(g, ir_version=IR_VERSION, opset_imports=OPSET)


def _constant_output_grid(task: Task) -> list[list[int]] | None:
    pairs = list(task.iter_eligible())
    if not pairs:
        return None
    ref = pairs[0].raw_output
    for p in pairs[1:]:
        if p.raw_output != ref:
            return None
    return ref


def _attempt(task: Task, name: str, model: onnx.ModelProto) -> tuple[float, int | None, int | None]:
    path = solution_onnx_path(task.num)
    onnx.save(model, str(path))
    res = validate(path, task)
    if res.correct:
        return res.points, res.params, res.memory
    return 0.0, res.params, res.memory


def solve_task(features: TaskFeatures) -> SolveResult:
    task = load_task(features.task_num)
    started = time.time()
    candidates: list[tuple[str, onnx.ModelProto]] = []

    # 1. Identity — only viable when output == input.
    if features.output_equals_input:
        candidates.append(("identity", identity_network()))

    # 2. Constant output (every example has the same output grid).
    const_grid = _constant_output_grid(task)
    if const_grid is not None:
        candidates.append(("constant", build_constant_output_model(const_grid)))

    # 3. Spatial primitives.
    if features.horiz_flip_candidate:
        candidates.append(("hflip", horizontal_flip()))
    if features.vert_flip_candidate:
        candidates.append(("vflip", vertical_flip()))
    if features.rot180_candidate:
        candidates.append(("rot180", _rot180_model()))
    if features.transpose_candidate:
        candidates.append(("transpose", transpose_hw()))

    # 4. Color permutation.
    if features.color_perm_candidate and features.color_perm_mapping:
        mapping = {int(k): v for k, v in features.color_perm_mapping.items()}
        candidates.append(("color_perm", color_permutation(mapping)))

    # 5. Integer resize.
    if features.upscale_factor:
        candidates.append((f"upscale{features.upscale_factor}", upscale_blocky(features.upscale_factor)))
    if features.downscale_factor:
        candidates.append((f"downscale{features.downscale_factor}", downscale_maxpool(features.downscale_factor)))

    best: tuple[float, str, int | None, int | None] = (0.0, "none", None, None)
    for name, model in candidates:
        pts, params, memory = _attempt(task, name, model)
        if pts > best[0]:
            best = (pts, name, params, memory)

    # 5. Fitted Conv (only if a primitive hasn't already worked AND task is
    # same-size). Skip the GD attempt if we already have a solution — keeps
    # the sweep fast.
    if best[0] == 0.0 and features.bucket == "same_size":
        fit = fit_conv(task, kernel_sizes=(1, 3), iters=200, lr=0.2, budget_s_per_k=4.0)
        if fit.success:
            model = build_model_from_fit(fit)
            if model is not None:
                pts, params, memory = _attempt(task, f"conv_k{fit.kernel_size}", model)
                if pts > best[0]:
                    best = (pts, f"conv_k{fit.kernel_size}", params, memory)

    elapsed = time.time() - started

    if best[0] == 0.0:
        p = solution_onnx_path(task.num)
        if p.exists():
            p.unlink()
        return SolveResult(task.num, features.bucket, None, None, None, 0.0, elapsed)

    # Re-save the winning model so the leftover .onnx on disk matches the
    # chosen strategy (the inner loop tried multiple candidates).
    rebuilders = {
        "identity": identity_network,
        "hflip": horizontal_flip,
        "vflip": vertical_flip,
        "rot180": _rot180_model,
        "transpose": transpose_hw,
    }
    if best[1] in rebuilders:
        onnx.save(rebuilders[best[1]](), str(solution_onnx_path(task.num)))
    elif best[1] == "constant" and const_grid is not None:
        onnx.save(build_constant_output_model(const_grid), str(solution_onnx_path(task.num)))
    elif best[1] == "color_perm" and features.color_perm_mapping:
        mapping = {int(k): v for k, v in features.color_perm_mapping.items()}
        onnx.save(color_permutation(mapping), str(solution_onnx_path(task.num)))
    elif best[1].startswith("upscale") and features.upscale_factor:
        onnx.save(upscale_blocky(features.upscale_factor), str(solution_onnx_path(task.num)))
    elif best[1].startswith("downscale") and features.downscale_factor:
        onnx.save(downscale_maxpool(features.downscale_factor), str(solution_onnx_path(task.num)))
    # Conv solutions were already saved by _attempt and are still on disk
    # (we'd need to re-fit to rebuild them, which is wasteful; trust that
    # _attempt was the last call).

    return SolveResult(task.num, features.bucket, best[1], best[2], best[3], best[0], elapsed)


def main(limit: int | None = None) -> None:
    feats = analyze_all()
    if limit is not None:
        feats = feats[:limit]
    results: list[SolveResult] = []
    started = time.time()
    for i, f in enumerate(feats):
        r = solve_task(f)
        results.append(r)
        flag = "OK" if r.points > 0 else "..."
        if r.points > 0 or i % 10 == 0:
            print(f"  [{i+1}/{len(feats)}] {flag} task{r.task_num:03d} {r.strategy or '-':<10s} pts={r.points:5.2f} ({r.elapsed:.1f}s)", flush=True)

    solved = [r for r in results if r.points > 0]
    total = sum(r.points for r in solved)
    print(f"\nTotal: {len(solved)}/{len(feats)} solved, {total:.2f} points, elapsed {time.time()-started:.1f}s")
    by_strategy: dict[str, list[SolveResult]] = {}
    for r in solved:
        by_strategy.setdefault(r.strategy or "?", []).append(r)
    for strategy, lst in sorted(by_strategy.items(), key=lambda kv: -len(kv[1])):
        pts = sum(r.points for r in lst)
        print(f"  {strategy:<14s} {len(lst):>3d} tasks  {pts:8.2f} pts")

    with open("solve_all_results.json", "w") as f:
        json.dump([r.to_dict() for r in results], f, indent=2)
    print("\nWrote solve_all_results.json")


if __name__ == "__main__":
    import sys
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(limit)
