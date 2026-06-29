"""Learn a single-layer Conv per task by gradient descent.

We optimize a margin loss with Adam and early-stop hard:
- We try k=1 first (only 100 params + 100 input channels = cheaper). Many ARC
  tasks are pure color rewrites, expressible by a 1x1 conv.
- We escalate to k=3 only if k=1 makes meaningful progress.
- Each attempt has a strict time budget (default 4s) so we can sweep 250+
  tasks without burning hours.

Local correctness on the *visible* pairs (train + test + arc-gen) is
necessary but not sufficient — the judge also checks a private benchmark.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import onnx

from .onnx_primitives import CHANNELS, DTYPE, IR_VERSION, OPSET, _input, _output
from onnx import helper
from .tasks import Task


@dataclass
class FitResult:
    success: bool
    weights: np.ndarray | None
    kernel_size: int
    loss: float
    elapsed: float = 0.0


def _build_model_from_weights(weights: np.ndarray) -> onnx.ModelProto:
    k = weights.shape[-1]
    w_init = helper.make_tensor(
        "W", DTYPE, list(weights.shape), weights.flatten().tolist()
    )
    pads = [k // 2] * 4
    node = helper.make_node(
        "Conv",
        ["input", "W"],
        ["output"],
        kernel_shape=[k, k],
        pads=pads,
    )
    g = helper.make_graph([node], "g", [_input()], [_output()], [w_init])
    return helper.make_model(g, ir_version=IR_VERSION, opset_imports=OPSET)


def _forward_pad(xp: np.ndarray, w: np.ndarray, H: int, W: int) -> np.ndarray:
    """Conv forward given a *pre-padded* input. Faster because we hoist the pad
    outside the gradient loop.
    """
    N = xp.shape[0]
    Co = w.shape[0]
    kh = w.shape[-1]
    out = np.zeros((N, Co, H, W), dtype=np.float32)
    for r in range(kh):
        for c in range(kh):
            out += np.einsum("nchw,oc->nohw", xp[:, :, r:r + H, c:c + W], w[:, :, r, c])
    return out


def _fit_one(xs: np.ndarray, ys: np.ndarray, k: int, iters: int, lr: float, budget_s: float, rng_seed: int) -> FitResult:
    N, C, H, W = xs.shape
    ph = k // 2
    xp = np.pad(xs, ((0, 0), (0, 0), (ph, ph), (ph, ph)))
    rng = np.random.default_rng(rng_seed)
    w = np.zeros((CHANNELS, CHANNELS, k, k), dtype=np.float32)
    for c in range(CHANNELS):
        w[c, c, k // 2, k // 2] = 1.0
    w += rng.standard_normal(w.shape).astype(np.float32) * 0.01

    m = np.zeros_like(w)
    v = np.zeros_like(w)
    b1, b2, eps, margin = 0.9, 0.999, 1e-8, 0.5
    start = time.time()
    prev_loss = math.inf
    no_improve = 0

    for step in range(1, iters + 1):
        if time.time() - start > budget_s:
            break
        logits = _forward_pad(xp, w, H, W)
        pos_active = ys * (logits < margin)
        neg_active = (1 - ys) * (logits > -margin)
        d_logits = (-pos_active + neg_active).astype(np.float32)
        pred = (logits > 0).astype(np.float32)
        if np.array_equal(pred, ys):
            return FitResult(True, w, k, 0.0, time.time() - start)
        loss = float(
            (ys * np.maximum(0.0, margin - logits)).sum()
            + ((1 - ys) * np.maximum(0.0, logits + margin)).sum()
        )

        d_w = np.zeros_like(w)
        for r in range(k):
            for c in range(k):
                d_w[:, :, r, c] = np.einsum(
                    "nohw,nchw->oc", d_logits, xp[:, :, r:r + H, c:c + W]
                )
        d_w /= max(1, N)
        m = b1 * m + (1 - b1) * d_w
        v = b2 * v + (1 - b2) * (d_w ** 2)
        m_hat = m / (1 - b1 ** step)
        v_hat = v / (1 - b2 ** step)
        w -= lr * m_hat / (np.sqrt(v_hat) + eps)

        if loss < prev_loss - 1e-3:
            no_improve = 0
            prev_loss = loss
        else:
            no_improve += 1
            if no_improve >= 25:
                break

    logits = _forward_pad(xp, w, H, W)
    pred = (logits > 0).astype(np.float32)
    if np.array_equal(pred, ys):
        return FitResult(True, w, k, 0.0, time.time() - start)
    final_loss = float(((pred - ys) ** 2).sum())
    return FitResult(False, w, k, final_loss, time.time() - start)


def fit_conv(
    task: Task,
    kernel_sizes: tuple[int, ...] = (1, 3),
    iters: int = 200,
    lr: float = 0.2,
    budget_s_per_k: float = 4.0,
    rng_seed: int = 42,
) -> FitResult:
    pairs = list(task.iter_eligible())
    if not pairs:
        return FitResult(False, None, 0, math.inf)
    for p in pairs:
        if (p.input_h, p.input_w) != (p.output_h, p.output_w):
            return FitResult(False, None, 0, math.inf)

    xs = np.concatenate([p.input_tensor for p in pairs], axis=0).astype(np.float32)
    ys = np.concatenate([p.output_tensor for p in pairs], axis=0).astype(np.float32)

    best = FitResult(False, None, 0, math.inf)
    for k in kernel_sizes:
        r = _fit_one(xs, ys, k, iters, lr, budget_s_per_k, rng_seed)
        if r.success:
            return r
        if r.loss < best.loss:
            best = r
    return best


def build_model_from_fit(fit: FitResult) -> onnx.ModelProto | None:
    if fit.weights is None:
        return None
    return _build_model_from_weights(fit.weights)
