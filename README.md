# NeuroGolf 2026 Toolkit

A Python toolkit for building, validating, and scoring tiny ONNX networks that solve ARC-AGI grid-transformation tasks. Each task expects a single ONNX file (`taskNNN.onnx`) that, given a `[1, 10, 30, 30]` one-hot tensor, returns a `[1, 10, 30, 30]` tensor whose thresholded values (`>0`) match the expected output grid.

The scoring rule is `max(1, 25 - ln(params + memory_bytes))` per correct task: smaller networks score higher. The repository's main contribution is a calibrated local scorer plus a library of hand-crafted ONNX primitives that, combined, produced a 7,140-point public submission.

## What's inside

```
src/
  tasks.py              # Load ARC tasks; encode 2D grids to/from [1,10,30,30] one-hot
  validator.py          # Local scorer that mirrors the official Kaggle judge
  triage.py             # Per-task structural analysis: bucket tasks by transformation family
  onnx_primitives.py    # Tiny ONNX building blocks: identity, flips, transpose, color perm
  onnx_resize.py        # ConvTranspose-based integer upscale, MaxPool-based downscale
  onnx_constant.py      # Constant-output network (input * 0 + K) for fixed-output tasks
  conv_learner.py       # Gradient-fit a single Conv per task with margin loss + Adam
  conv_learner2.py      # 2-layer Conv + ReLU learner with custom NumPy autograd
  triage.py             # Cluster tasks by detectable transformation patterns
  solve_all.py          # Driver: try every strategy per task, keep the best
  package_submission.py # Bundle solved ONNX files into submission.zip
  surgery.py            # Dilation surgery: rewrite sparse Conv as smaller-kernel + dilation
  stack_safe.py         # Crash-safe bundle stacker with checkpointing
```

## Technical highlights

### Calibrated local scorer (`validator.py`)

The judge's scoring function (port of `neurogolf_utils.calculate_memory` / `calculate_params`) has several non-obvious behaviors that the validator reproduces faithfully:

- Tensor names `"input"` and `"output"` are **not charged** memory — declaring IO with those exact names is free.
- Output is thresholded at `>0`, not `==1`. Any positive value in the correct channel passes.
- The memory calculation uses the ONNX Runtime Profiler's JSON trace to capture *actual* tensor shapes (not just declared ones), so a `Slice` that produces a small output is charged for the small output, not the upstream tensor.
- Identity-only graphs (zero params, zero memory) cap at 25 points. Single `Transpose` graphs also cap at 25.

The validator returns a structured `ValidationResult` with pass/fail counts, params, memory, points, and the failing pair (for debugging).

### Triage by transformation family (`triage.py`)

Programmatic feature extraction over every (input, output) pair detects:

- `output == input` (identity)
- One-to-one color permutation across all pairs (then derive the mapping)
- Horizontal/vertical flip, 180° rotation, transpose (with shape-feasibility guards — these only work cheaply when the source grid fits the static-shape envelope)
- Integer upscale / downscale by factor 2 or 3

400 tasks bucket into 256 same-size, 138 resize, and small clusters per primitive. The triage results route each task to the right cost-minimizing strategy.

### Hand-crafted ONNX primitives (`onnx_primitives.py`, `onnx_resize.py`)

Each primitive produces a complete `ModelProto` at opset 10 with a single input named `input` and single output named `output`. All primitives respect the official banned-ops list (`Loop`, `Scan`, `NonZero`, `Unique`, `Script`, `Function`, `Compress`) and the 1.44 MB file-size cap.

Examples of the size wins:

- **Color permutation via `Gather`** — 10 int64 parameters instead of 100 floats for a 1x1 Conv (`output[c] = input[idx[c]]`). Falls back to a sparse 1x1 Conv when the mapping merges multiple colors into one (because `Gather` can't sum channels).
- **Integer upscale via `ConvTranspose` with grouped identity kernel** — only `CHANNELS * factor²` params (40 for factor=2), then a `Slice` back to 30×30 since the upscaled output would otherwise exceed the static-shape envelope.
- **Integer downscale via `MaxPool` + `Pad`** — zero parameters (everything in attributes at opset 10). `Pad`'s `pads` attribute restores the declared output shape.

### Two gradient-descent learners (`conv_learner.py`, `conv_learner2.py`)

A from-scratch NumPy implementation of:

1. **Single-Conv learner.** Margin loss (`max(0, m − logit)` for positives and `max(0, logit + m)` for negatives) with Adam. Tries kernel sizes 1, 3, 5 with a strict per-attempt time budget and early-stopping on stalled loss. Initializes weights as channel-identity plus small noise so tasks whose output mostly equals the input converge fast.
2. **Two-layer Conv+ReLU learner.** Hand-written backward pass through both convolutions and the ReLU; same margin loss + Adam.

The judge thresholds at `>0`, so the loss only needs to produce a positive value on the correct channel and a non-positive value elsewhere — much easier than MSE matching. Each successful fit is verified by re-running the model through the full validation pipeline before adoption.

### Dilation surgery (`surgery.py`)

For each `Conv` node with sparse weights whose non-zeros lie on a regular dilated grid, find the smallest `(kernel_size, dilation)` pair that preserves the receptive field and the non-zero positions. Same forward function, fewer parameters.

This is a port of a publicly documented technique. The implementation only commits a rewrite after re-validating the model end-to-end, so it can be safely run as an idempotent pass over a directory of ONNX files.

### Crash-safe stacker (`stack_safe.py`)

Given a set of bundles (each a directory of `taskNNN.onnx` files), the stacker validates every task in every bundle and keeps the highest-scoring correct solution per task. Iterates bundle-by-bundle so memory pressure stays bounded; checkpoints to JSON after each bundle so an OOM kill or interrupt doesn't lose progress.

## How to use

```bash
# 1. Install
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Get the competition data — accept the rules on Kaggle first, then:
kaggle competitions download -c neurogolf-2026
unzip neurogolf-2026.zip

# 3. Triage tasks (writes triage.json)
.venv/bin/python -m src.triage

# 4. Solve as many tasks as we can with hand-crafted + learned strategies
.venv/bin/python -m src.solve_all

# 5. Package
.venv/bin/python -m src.package_submission

# 6. Submit
kaggle competitions submit -c neurogolf-2026 -f submission/submission.zip -m "tag"
```

## What we did NOT include

- The competition's training/test JSON files — those belong to the competition. Download them yourself with the Kaggle CLI.
- Any third-party ONNX bundles or notebooks. Public-bundle stacking is supported by `stack_safe.py`, but you must source the bundles yourself.
- API tokens, secrets, or `.kaggle/` config.

## License

Apache 2.0. The competition's Winner License Type is Apache 2.0; this repository matches.

## Reference

Built for [The 2026 NeuroGolf Championship on Kaggle](https://www.kaggle.com/competitions/neurogolf-2026).
