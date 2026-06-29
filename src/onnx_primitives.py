"""Hand-crafted ONNX building blocks for ARC-AGI tiny networks.

Every helper produces a complete ``onnx.ModelProto`` with:
- a single input named ``input`` and shape [1, 10, 30, 30] (float32),
- a single output named ``output`` and shape [1, 10, 30, 30] (float32),
- opset 10 (matches the judge's ``_OPSET_IMPORTS``).

The reference judge thresholds output at >0, so a positive value for the
correct channel is "1" — we don't need exact 1.0.
"""
from __future__ import annotations

import itertools
from typing import Callable

import numpy as np
import onnx
from onnx import TensorProto, helper

CHANNELS, HEIGHT, WIDTH = 10, 30, 30
GRID_SHAPE = [1, CHANNELS, HEIGHT, WIDTH]
DTYPE = TensorProto.FLOAT
IR_VERSION = 10
OPSET = [helper.make_opsetid("", 10)]


def _input() -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info("input", DTYPE, GRID_SHAPE)


def _output() -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info("output", DTYPE, GRID_SHAPE)


def _wrap(nodes: list[onnx.NodeProto], inits: list[onnx.TensorProto]) -> onnx.ModelProto:
    g = helper.make_graph(nodes, "g", [_input()], [_output()], inits)
    return helper.make_model(g, ir_version=IR_VERSION, opset_imports=OPSET)


# ---------- the zero-cost identity ----------

def identity_network() -> onnx.ModelProto:
    """Cheapest possible — input passes straight to output. Cost = 0, score = 25.

    Only works when the input grid already equals the output grid for every
    example pair in the task.
    """
    n = helper.make_node("Identity", ["input"], ["output"])
    return _wrap([n], [])


# ---------- single-layer 3x3 conv ----------

def single_layer_conv2d(
    weight_fn: Callable[[int, int, tuple[int, int]], float],
    kernel_size: int = 3,
) -> onnx.ModelProto:
    """Match ``neurogolf_utils.single_layer_conv2d_network`` semantics so we
    can reuse the example given in the task description directly.

    ``weight_fn(out_channel, in_channel, (row_offset, col_offset))`` returns
    a float. Offsets are centred on the current cell.
    """
    offsets = range(-kernel_size // 2 + 1, kernel_size // 2 + 1)
    w_shape = [CHANNELS, CHANNELS, kernel_size, kernel_size]
    pads = [kernel_size // 2] * 4
    weights = [
        weight_fn(o, i, (r, c))
        for (o, i, r, c) in itertools.product(
            range(CHANNELS), range(CHANNELS), offsets, offsets
        )
    ]
    w = helper.make_tensor("W", DTYPE, w_shape, weights)
    node = helper.make_node(
        "Conv",
        ["input", "W"],
        ["output"],
        kernel_shape=[kernel_size, kernel_size],
        pads=pads,
    )
    return _wrap([node], [w])


# ---------- color permutation ----------

def color_permutation_via_gather(idx: list[int]) -> onnx.ModelProto:
    """Build a Gather-based color permutation directly from an idx vector.

    ``output[c, h, w] = input[idx[c], h, w]`` — exactly the same as
    hoangvux's top-scoring tasks. 10 params, no intermediate memory.
    """
    assert len(idx) == CHANNELS
    init = helper.make_tensor("idx", onnx.TensorProto.INT64, [CHANNELS], idx)
    node = helper.make_node("Gather", ["input", "idx"], ["output"], axis=1)
    return _wrap([node], [init])


def color_permutation(mapping: dict[int, int]) -> onnx.ModelProto:
    """Recolor with a Gather. ``mapping[src] = dst`` means input color src
    becomes output color dst.

    Construct an idx vector such that for every input color s that maps to d,
    ``idx[d] = s``. For input colors that don't appear in the mapping, leave
    ``idx[s] = s`` so they're preserved. When the mapping is a true
    permutation, this is unambiguous. When two source colors collapse to one
    destination (merging), Gather alone can't merge — fall back to a 1x1 Conv
    via the sum-of-channels.
    """
    # Detect merging: two srcs to the same dst means we need addition.
    targets = list(mapping.values())
    has_merge = len(set(targets)) != len(targets)
    if has_merge:
        # Fall back to a Conv with sparse weights summing the merged channels.
        w = np.zeros((CHANNELS, CHANNELS, 1, 1), dtype=np.float32)
        # Start with identity for unmapped colors.
        unmapped = set(range(CHANNELS)) - set(mapping.keys())
        for c in unmapped:
            w[c, c, 0, 0] = 1.0
        for src, dst in mapping.items():
            w[dst, src, 0, 0] = 1.0
        init = helper.make_tensor("W", DTYPE, list(w.shape), w.flatten().tolist())
        node = helper.make_node("Conv", ["input", "W"], ["output"], kernel_shape=[1, 1])
        return _wrap([node], [init])

    # Single-source-per-dest case: Gather works.
    inverse = {dst: src for src, dst in mapping.items()}
    idx = [int(inverse.get(c, c)) for c in range(CHANNELS)]
    return color_permutation_via_gather(idx)


# ---------- spatial flips (no parameters!) ----------

def horizontal_flip() -> onnx.ModelProto:
    """Reflect across the vertical axis using a single Conv whose kernel is
    a horizontal-row identity.

    Cost: 100 params (10 channels × 10 channels × 1×30 weights) — actually
    we use a 30x1 kernel covering the row. We do it more cheaply with a
    Slice / Transpose? In opset 10, ``ReverseSequence`` exists but takes a
    parameter tensor. The cheapest known approach is to permute the WIDTH
    axis via a Reshape + Gather, but ``Gather`` requires an int indices
    tensor (still 30 ints worth of params).

    For now we provide the Gather form — 30 int64 indices.
    """
    indices = np.arange(WIDTH - 1, -1, -1, dtype=np.int64)
    init = helper.make_tensor("idx", TensorProto.INT64, [WIDTH], indices.tolist())
    node = helper.make_node("Gather", ["input", "idx"], ["output"], axis=3)
    return _wrap([node], [init])


def vertical_flip() -> onnx.ModelProto:
    """Reflect across the horizontal axis via Gather on axis 2."""
    indices = np.arange(HEIGHT - 1, -1, -1, dtype=np.int64)
    init = helper.make_tensor("idx", TensorProto.INT64, [HEIGHT], indices.tolist())
    node = helper.make_node("Gather", ["input", "idx"], ["output"], axis=2)
    return _wrap([node], [init])


# ---------- 90-degree rotations via Transpose ----------

def transpose_hw() -> onnx.ModelProto:
    """Swap H and W axes — equivalent to a reflection across the main diagonal."""
    node = helper.make_node(
        "Transpose", ["input"], ["output"], perm=[0, 1, 3, 2]
    )
    return _wrap([node], [])


# ---------- color-channel mask (Identity on a single output channel) ----------

def keep_only_color(color: int) -> onnx.ModelProto:
    """Zero out all channels except ``color``. Implemented as a 1x1 Conv with a
    single-row weight matrix.
    """
    w = np.zeros((CHANNELS, CHANNELS, 1, 1), dtype=np.float32)
    w[color, color, 0, 0] = 1.0
    init = helper.make_tensor("W", DTYPE, list(w.shape), w.flatten().tolist())
    node = helper.make_node("Conv", ["input", "W"], ["output"], kernel_shape=[1, 1])
    return _wrap([node], [init])
