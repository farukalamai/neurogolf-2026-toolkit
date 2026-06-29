"""ONNX networks for tasks that change grid size.

Two cheap families we handle here:
1. **Upscale by integer factor** (each input cell becomes an s×s block).
   Implemented with a ConvTranspose using an s×s kernel of ones.
2. **Downscale by integer factor via max-pool** (each s×s input block collapses
   to a single output cell, taking the maximum activation).
"""
from __future__ import annotations

import numpy as np
import onnx
from onnx import helper

from .onnx_primitives import CHANNELS, DTYPE, GRID_SHAPE, IR_VERSION, OPSET, _input, _output


def upscale_blocky(factor: int) -> onnx.ModelProto:
    """Each input pixel becomes a factor×factor block of the same color.

    Uses a per-channel transposed convolution (a.k.a. "deconv") with a
    constant kernel of ones and stride=factor. Group convolution means each
    input channel maps only to its corresponding output channel — no
    cross-channel mixing — keeping the parameter count to ``CHANNELS * f * f``.

    Note: the static-shape constraint forces output H/W to be exact multiples
    of factor up to 30. With factor=2 the output region is 60×60 if we
    upscaled the full 30×30 input, which exceeds the 30×30 envelope. So this
    is only valid for inputs ≤ 15×15. We rely on the input's *active* region
    (the non-padded part) being small enough that the upscaled result still
    fits within 30×30. Practically: if the original grid was H×W and the
    output is f*H × f*W ≤ 30×30, this network produces a valid result.

    The output Conv2DTranspose isn't padded; it produces (f*30, f*30) which
    exceeds 30×30. We'll need to slice that down.
    """
    # Per-channel transpose conv: groups=CHANNELS, in=CHANNELS, out=CHANNELS.
    # Weight shape for ConvTranspose with groups: (in_C, out_C / groups, kH, kW).
    # With groups=CHANNELS, that's (CHANNELS, 1, f, f).
    kernel = np.ones((CHANNELS, 1, factor, factor), dtype=np.float32)
    w_init = helper.make_tensor(
        "W", DTYPE, list(kernel.shape), kernel.flatten().tolist()
    )
    # Slice op needs starts/ends tensors as inputs (opset 10+).
    starts = helper.make_tensor("starts", onnx.TensorProto.INT64, [4], [0, 0, 0, 0])
    ends = helper.make_tensor("ends", onnx.TensorProto.INT64, [4], [1, CHANNELS, 30, 30])
    axes = helper.make_tensor("axes", onnx.TensorProto.INT64, [4], [0, 1, 2, 3])

    conv = helper.make_node(
        "ConvTranspose",
        ["input", "W"],
        ["upscaled"],
        kernel_shape=[factor, factor],
        strides=[factor, factor],
        group=CHANNELS,
    )
    # The ConvTranspose output is (1, 10, 30*factor, 30*factor). Slice it to
    # 30×30 to keep our declared output shape.
    slice_op = helper.make_node(
        "Slice", ["upscaled", "starts", "ends", "axes"], ["output"]
    )
    upscaled_vi = helper.make_tensor_value_info(
        "upscaled", DTYPE, [1, CHANNELS, 30 * factor, 30 * factor]
    )
    g = helper.make_graph(
        [conv, slice_op],
        "g",
        [_input()],
        [_output()],
        [w_init, starts, ends, axes],
        value_info=[upscaled_vi],
    )
    return helper.make_model(g, ir_version=IR_VERSION, opset_imports=OPSET)


def downscale_maxpool(factor: int) -> onnx.ModelProto:
    """Each factor×factor block of input collapses to its max activation."""
    pool = helper.make_node(
        "MaxPool", ["input"], ["pooled"],
        kernel_shape=[factor, factor],
        strides=[factor, factor],
        pads=[0, 0, 0, 0],
    )
    pooled_h = 30 // factor
    starts = helper.make_tensor("starts", onnx.TensorProto.INT64, [4], [0, 0, 0, 0])
    ends = helper.make_tensor("ends", onnx.TensorProto.INT64, [4], [1, CHANNELS, 30, 30])
    axes = helper.make_tensor("axes", onnx.TensorProto.INT64, [4], [0, 1, 2, 3])
    # Pad pooled output back up to 30×30 to match the declared output shape.
    # Opset 10's Pad takes ``pads`` as an attribute, not as a tensor input.
    pad_amount = 30 - pooled_h
    pad_node = helper.make_node(
        "Pad", ["pooled"], ["output"],
        mode="constant",
        pads=[0, 0, 0, 0, 0, 0, pad_amount, pad_amount],
        value=0.0,
    )
    pooled_vi = helper.make_tensor_value_info(
        "pooled", DTYPE, [1, CHANNELS, pooled_h, pooled_h]
    )
    g = helper.make_graph(
        [pool, pad_node],
        "g",
        [_input()],
        [_output()],
        [],
        value_info=[pooled_vi],
    )
    return helper.make_model(g, ir_version=IR_VERSION, opset_imports=OPSET)
