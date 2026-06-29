"""Dilation surgery — rewrite sparse Conv weights as smaller-kernel-higher-
dilation Convs to save parameters.

Idea (from hoangvux's #1 public notebook): if a Conv has weights of shape
(C_out, C_in, K_h, K_w) with non-zero weights only at positions on a regular
sparse grid, we can re-express it with a smaller kernel and matching
``dilations`` attribute. The receptive field stays the same; parameter count
drops by the inverse of the sparsity ratio.

This script walks a directory of ONNX files, applies dilation surgery to
every applicable Conv, validates the resulting model against the local
scorer, and keeps only the rewrites that pass.
"""
from __future__ import annotations

import math
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from .tasks import load_task
from .validator import validate


def _divisors(n: int) -> list[int]:
    if n <= 0:
        return [1]
    out = set()
    for i in range(1, int(math.sqrt(n)) + 1):
        if n % i == 0:
            out.add(i)
            out.add(n // i)
    return sorted(out)


def _best_dilation_remap(weight: np.ndarray, old_dilations: list[int]) -> dict | None:
    """Find the smallest (new_kernel_h, new_kernel_w) such that the non-zero
    positions of ``weight`` lie on the dilated lattice."""
    if weight.ndim != 4:
        return None
    Co, Ci, Kh, Kw = (int(x) for x in weight.shape)
    Dh, Dw = (int(x) for x in old_dilations)
    if Kh <= 1 and Kw <= 1:
        return None
    nonzero = np.argwhere(weight != 0)
    if len(nonzero) == 0:
        return None
    spatial = {(int(p[2]), int(p[3])) for p in nonzero}
    span_h = (Kh - 1) * Dh
    span_w = (Kw - 1) * Dw
    cand_h = _divisors(span_h) if span_h > 0 else [Dh]
    cand_w = _divisors(span_w) if span_w > 0 else [Dw]
    best = None
    old_n = Co * Ci * Kh * Kw
    for new_dh in cand_h:
        if span_h % new_dh != 0:
            continue
        new_kh = span_h // new_dh + 1 if span_h > 0 else 1
        for new_dw in cand_w:
            if span_w % new_dw != 0:
                continue
            new_kw = span_w // new_dw + 1 if span_w > 0 else 1
            new_n = Co * Ci * new_kh * new_kw
            if new_n >= old_n:
                continue
            ok = True
            new_weight = np.zeros((Co, Ci, new_kh, new_kw), dtype=weight.dtype)
            for oy, ox in spatial:
                ay, ax = oy * Dh, ox * Dw
                if ay % new_dh or ax % new_dw:
                    ok = False
                    break
                ny, nx = ay // new_dh, ax // new_dw
                if not (0 <= ny < new_kh and 0 <= nx < new_kw):
                    ok = False
                    break
                # Copy ALL non-zero weights at this spatial position (across
                # all (out, in) channel pairs).
            if not ok:
                continue
            # Now copy the weight slab to its new home.
            for oy, ox in spatial:
                ny = (oy * Dh) // new_dh
                nx = (ox * Dw) // new_dw
                new_weight[:, :, ny, nx] = weight[:, :, oy, ox]
            cand = {
                "new_kernel": [new_kh, new_kw],
                "new_dilations": [new_dh, new_dw],
                "new_weight": new_weight,
                "param_reduction": old_n - new_n,
            }
            if best is None or cand["param_reduction"] > best["param_reduction"]:
                best = cand
    return best


def _node_attr_value(node: onnx.NodeProto, name: str, default=None):
    for attr in node.attribute:
        if attr.name == name:
            return helper.get_attribute_value(attr)
    return default


def _set_node_attr(node: onnx.NodeProto, name: str, value):
    """Replace or add an attribute on the node."""
    for attr in node.attribute:
        if attr.name == name:
            node.attribute.remove(attr)
            break
    if isinstance(value, list):
        new_attr = helper.make_attribute(name, value)
    else:
        new_attr = helper.make_attribute(name, value)
    node.attribute.append(new_attr)


def surger_model(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    """Apply dilation surgery to every applicable Conv in the model.

    Returns ``(possibly-modified model, total_params_saved)``. Only applies a
    rewrite when it strictly reduces params and leaves the receptive field
    intact.
    """
    init_map = {init.name: init for init in model.graph.initializer}
    input_ref_count = Counter(
        inp for node in model.graph.node for inp in node.input if inp
    )
    saved = 0
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        if len(node.input) < 2:
            continue
        wname = node.input[1]
        if wname not in init_map:
            continue
        if input_ref_count[wname] != 1:
            continue  # weight shared; safer to leave alone
        weight = numpy_helper.to_array(init_map[wname])
        if weight.ndim != 4:
            continue
        auto_pad = _node_attr_value(node, "auto_pad", b"NOTSET")
        if isinstance(auto_pad, bytes):
            auto_pad = auto_pad.decode()
        if auto_pad not in ("NOTSET", ""):
            continue
        Kh, Kw = int(weight.shape[2]), int(weight.shape[3])
        old_dil = _node_attr_value(node, "dilations", [1, 1])
        old_pads = _node_attr_value(node, "pads", [0, 0, 0, 0])
        remap = _best_dilation_remap(weight, list(old_dil))
        if remap is None:
            continue

        # Pads: convolution effective pad must keep the spatial output
        # unchanged. With same-padding ((K-1)*D)//2, the new (K-1)*D is the
        # same as the old (K-1)*D (we preserved the span), so the pads stay
        # the same.
        new_kh, new_kw = remap["new_kernel"]
        new_dh, new_dw = remap["new_dilations"]
        new_weight = remap["new_weight"]
        new_init = numpy_helper.from_array(new_weight, name=wname)
        init_map[wname].CopyFrom(new_init)
        _set_node_attr(node, "kernel_shape", [new_kh, new_kw])
        _set_node_attr(node, "dilations", [new_dh, new_dw])
        saved += remap["param_reduction"]
    return model, saved


def surger_directory(src_dir: Path, dst_dir: Path) -> dict:
    """Walk a directory of ONNX files, run surgery, validate, keep winners.

    Writes the surgered models to ``dst_dir``. If surgery breaks a task, the
    *original* ONNX is copied instead (so we never regress).
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    summary = {"tasks_attempted": 0, "tasks_improved": 0, "params_saved_total": 0, "wins": []}
    for src in sorted(src_dir.glob("task*.onnx")):
        stem = src.stem
        try:
            task_num = int(stem[4:])
        except ValueError:
            continue
        task = load_task(task_num)
        # Baseline validation of the original.
        before = validate(src, task)
        if not before.correct:
            shutil.copy(src, dst_dir / src.name)
            continue
        summary["tasks_attempted"] += 1

        model = onnx.load(str(src))
        model, saved = surger_model(model)
        if saved == 0:
            shutil.copy(src, dst_dir / src.name)
            continue

        candidate = dst_dir / src.name
        onnx.save(model, str(candidate))
        after = validate(candidate, task)
        if after.correct and (after.params or 0) < (before.params or 0) + (before.memory or 0):
            summary["tasks_improved"] += 1
            summary["params_saved_total"] += saved
            summary["wins"].append({
                "task_num": task_num,
                "params_before": before.params,
                "params_after": after.params,
                "points_before": before.points,
                "points_after": after.points,
            })
        else:
            shutil.copy(src, candidate)
    return summary


if __name__ == "__main__":
    import json
    import sys
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "solutions")
    dst = Path(sys.argv[2] if len(sys.argv) > 2 else "solutions_surgered")
    s = surger_directory(src, dst)
    print(json.dumps(s, indent=2)[:5000])
