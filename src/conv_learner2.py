"""Two-layer Conv learner with a ReLU between them.

Architecture: input -> Conv k=3 -> Relu -> Conv k=3 -> output

The hidden layer uses ``hidden_channels`` channels. Cost grows quadratically
in hidden_channels, so we try a small value first (8) and only escalate if
the smaller doesn't fit.

This is meant for tasks that a single Conv can't solve but where a "detect
local pattern + draw response" pipeline does — common in ARC.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import onnx
from onnx import helper

from .onnx_primitives import CHANNELS, DTYPE, IR_VERSION, OPSET, _input, _output, GRID_SHAPE
from .tasks import Task


@dataclass
class TwoLayerFit:
    success: bool
    w1: np.ndarray | None
    w2: np.ndarray | None
    hidden: int
    kernel: int
    loss: float
    elapsed: float = 0.0


def _conv_forward(xs: np.ndarray, w: np.ndarray) -> np.ndarray:
    N, C, H, W = xs.shape
    Co, Ci, kh, kw = w.shape
    ph, pw = kh // 2, kw // 2
    xp = np.pad(xs, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    out = np.zeros((N, Co, H, W), dtype=np.float32)
    for r in range(kh):
        for c in range(kw):
            out += np.einsum("nchw,oc->nohw", xp[:, :, r:r + H, c:c + W], w[:, :, r, c])
    return out


def _conv_backward(d_y: np.ndarray, xs: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (d_xs, d_w) for ``y = conv(xs, w)`` with same padding."""
    N, C, H, W = xs.shape
    Co, Ci, kh, kw = w.shape
    ph, pw = kh // 2, kw // 2
    xp = np.pad(xs, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    d_w = np.zeros_like(w)
    for r in range(kh):
        for c in range(kw):
            d_w[:, :, r, c] = np.einsum(
                "nohw,nchw->oc", d_y, xp[:, :, r:r + H, c:c + W]
            )
    # d_xs: convolution of d_y with flipped w, padded.
    # We compute it explicitly; this is the slow but correct path.
    w_flip = w[:, :, ::-1, ::-1]  # (Co, Ci, kh, kw)
    d_y_pad = np.pad(d_y, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    d_xs = np.zeros_like(xs)
    for r in range(kh):
        for c in range(kw):
            d_xs += np.einsum(
                "nohw,oc->nchw",
                d_y_pad[:, :, r:r + H, c:c + W],
                w_flip[:, :, r, c],
            )
    return d_xs, d_w


def fit_two_layer(
    task: Task,
    hidden_channels: tuple[int, ...] = (8, 16),
    kernel: int = 3,
    iters: int = 200,
    lr: float = 0.1,
    budget_s_per_attempt: float = 8.0,
    rng_seed: int = 1234,
) -> TwoLayerFit:
    pairs = list(task.iter_eligible())
    if not pairs:
        return TwoLayerFit(False, None, None, 0, 0, math.inf)
    for p in pairs:
        if (p.input_h, p.input_w) != (p.output_h, p.output_w):
            return TwoLayerFit(False, None, None, 0, 0, math.inf)

    xs = np.concatenate([p.input_tensor for p in pairs], axis=0).astype(np.float32)
    ys = np.concatenate([p.output_tensor for p in pairs], axis=0).astype(np.float32)
    N, _, H, W = xs.shape

    best = TwoLayerFit(False, None, None, 0, 0, math.inf)
    rng = np.random.default_rng(rng_seed)
    margin = 0.5

    for hidden in hidden_channels:
        # He init scaled down.
        scale = math.sqrt(2.0 / (CHANNELS * kernel * kernel))
        w1 = rng.standard_normal((hidden, CHANNELS, kernel, kernel)).astype(np.float32) * scale
        w2 = rng.standard_normal((CHANNELS, hidden, kernel, kernel)).astype(np.float32) * scale

        m1 = np.zeros_like(w1); v1 = np.zeros_like(w1)
        m2 = np.zeros_like(w2); v2 = np.zeros_like(w2)
        b1, b2, eps = 0.9, 0.999, 1e-8
        start = time.time()
        prev_loss = math.inf
        no_improve = 0

        for step in range(1, iters + 1):
            if time.time() - start > budget_s_per_attempt:
                break
            h = _conv_forward(xs, w1)
            h_relu = np.maximum(h, 0)
            logits = _conv_forward(h_relu, w2)

            pred = (logits > 0).astype(np.float32)
            if np.array_equal(pred, ys):
                return TwoLayerFit(True, w1, w2, hidden, kernel, 0.0, time.time() - start)

            pos = ys * (logits < margin)
            neg = (1 - ys) * (logits > -margin)
            d_logits = (-pos + neg).astype(np.float32)
            loss = float(
                (ys * np.maximum(0.0, margin - logits)).sum()
                + ((1 - ys) * np.maximum(0.0, logits + margin)).sum()
            )

            d_h_relu, d_w2 = _conv_backward(d_logits, h_relu, w2)
            d_h = d_h_relu * (h > 0).astype(np.float32)
            _, d_w1 = _conv_backward(d_h, xs, w1)

            for w, dW, mm, vv in [(w1, d_w1, m1, v1), (w2, d_w2, m2, v2)]:
                mm[:] = b1 * mm + (1 - b1) * (dW / max(1, N))
                vv[:] = b2 * vv + (1 - b2) * ((dW / max(1, N)) ** 2)
                m_hat = mm / (1 - b1 ** step)
                v_hat = vv / (1 - b2 ** step)
                w -= lr * m_hat / (np.sqrt(v_hat) + eps)

            if loss < prev_loss - 1e-3:
                no_improve = 0
                prev_loss = loss
            else:
                no_improve += 1
                if no_improve >= 25:
                    break

        # Final exact check.
        h = _conv_forward(xs, w1)
        logits = _conv_forward(np.maximum(h, 0), w2)
        pred = (logits > 0).astype(np.float32)
        if np.array_equal(pred, ys):
            return TwoLayerFit(True, w1, w2, hidden, kernel, 0.0, time.time() - start)
        final = float(((pred - ys) ** 2).sum())
        if final < best.loss:
            best = TwoLayerFit(False, w1, w2, hidden, kernel, final, time.time() - start)

    return best


def build_two_layer_model(fit: TwoLayerFit) -> onnx.ModelProto | None:
    if fit.w1 is None or fit.w2 is None:
        return None
    k = fit.kernel
    w1_init = helper.make_tensor("W1", DTYPE, list(fit.w1.shape), fit.w1.flatten().tolist())
    w2_init = helper.make_tensor("W2", DTYPE, list(fit.w2.shape), fit.w2.flatten().tolist())
    pads = [k // 2] * 4
    hidden_shape = [1, fit.hidden, 30, 30]
    hidden_vi = helper.make_tensor_value_info("h", DTYPE, hidden_shape)
    h_relu_vi = helper.make_tensor_value_info("h_relu", DTYPE, hidden_shape)
    conv1 = helper.make_node("Conv", ["input", "W1"], ["h"], kernel_shape=[k, k], pads=pads)
    relu = helper.make_node("Relu", ["h"], ["h_relu"])
    conv2 = helper.make_node("Conv", ["h_relu", "W2"], ["output"], kernel_shape=[k, k], pads=pads)
    g = helper.make_graph(
        [conv1, relu, conv2],
        "g",
        [_input()],
        [_output()],
        [w1_init, w2_init],
        value_info=[hidden_vi, h_relu_vi],
    )
    return helper.make_model(g, ir_version=IR_VERSION, opset_imports=OPSET)
