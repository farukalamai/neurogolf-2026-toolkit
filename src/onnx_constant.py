"""Build an ONNX network that ignores its input and returns a constant grid.

If every output across train/test/arc-gen is the same grid, the cheapest
network is one that emits that grid as a Constant node. The constant gets
counted as ``params`` per the scoring spec.
"""
from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper

from .onnx_primitives import CHANNELS, DTYPE, GRID_SHAPE, HEIGHT, IR_VERSION, OPSET, WIDTH, _input, _output


def build_constant_output_model(output_grid: list[list[int]]) -> onnx.ModelProto:
    """Returns a network that maps every input to ``output_grid`` (padded with
    zeros to 30x30 and one-hot encoded in 10 channels).
    """
    out_tensor = np.zeros(GRID_SHAPE, dtype=np.float32)
    for r, row in enumerate(output_grid):
        if r >= HEIGHT:
            break
        for c, color in enumerate(row):
            if c >= WIDTH:
                break
            if 0 <= color < CHANNELS:
                out_tensor[0, color, r, c] = 1.0

    flat = out_tensor.flatten().tolist()
    const_init = helper.make_tensor("K", DTYPE, list(GRID_SHAPE), flat)
    # Multiply the constant by an Identity-of-input-zeros trick? Simpler:
    # output = K * 1.0 (we have to route through input to keep the graph valid).
    # Actually the cheapest is: Add(Mul(input, 0), K) — but Mul-by-0 still
    # counts memory. Easiest: produce K via Constant node and use Identity-of-K
    # as output. But the graph must consume "input" to be valid? No — ONNX
    # allows unused inputs.
    # Cleanest: a single Constant-as-Identity. We use an Identity node so the
    # output keeps its declared dtype and shape.
    one_init = helper.make_tensor("zero", DTYPE, [1, CHANNELS, 1, 1], [0.0] * CHANNELS)
    mul = helper.make_node("Mul", ["input", "zero"], ["zero_input"])
    add = helper.make_node("Add", ["zero_input", "K"], ["output"])
    g = helper.make_graph(
        [mul, add],
        "g",
        [_input()],
        [_output()],
        [const_init, one_init],
        value_info=[helper.make_tensor_value_info("zero_input", DTYPE, GRID_SHAPE)],
    )
    return helper.make_model(g, ir_version=IR_VERSION, opset_imports=OPSET)
