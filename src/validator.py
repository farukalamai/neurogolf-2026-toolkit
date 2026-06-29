"""Local validator + scorer that mirrors the Kaggle judge.

For each candidate ONNX network:
1. Verifies file size and constraint rules (banned ops, static shapes, single I/O, opset).
2. Runs the network against every eligible (input, output) pair in the task.
3. Computes cost = params + memory_bytes and points = max(1, 25 - ln(cost)).

The cost calculation follows ``neurogolf_utils.calculate_memory`` /
``calculate_params`` so local scores match what Kaggle reports.
"""
from __future__ import annotations

import json
import math
import shutil
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnx
import onnxruntime

from .paths import TRACE_DIR
from .tasks import Pair, Task

FILESIZE_LIMIT = int(1.44 * 1024 * 1024)
BANNED_OPS = {"LOOP", "SCAN", "NONZERO", "UNIQUE", "SCRIPT", "FUNCTION", "COMPRESS"}


@dataclass
class ValidationResult:
    task_num: int
    onnx_path: Path
    passes: int = 0
    fails: int = 0
    error: str | None = None
    params: int | None = None
    memory: int | None = None
    file_size: int = 0
    failing_pair: Pair | None = None

    @property
    def correct(self) -> bool:
        return self.error is None and self.fails == 0 and self.passes > 0

    @property
    def cost(self) -> float | None:
        if self.params is None or self.memory is None:
            return None
        return float(self.params + self.memory)

    @property
    def points(self) -> float:
        if not self.correct or self.cost is None:
            return 0.0
        return max(1.0, 25.0 - math.log(max(1.0, self.cost)))

    def summary(self) -> str:
        if self.error:
            return f"task{self.task_num:03d}: ERROR — {self.error}"
        if not self.correct:
            return (
                f"task{self.task_num:03d}: {self.passes} pass / {self.fails} fail "
                f"(params={self.params}, mem={self.memory})"
            )
        return (
            f"task{self.task_num:03d}: OK params={self.params} mem={self.memory} "
            f"cost={self.cost:.0f} points={self.points:.3f} size={self.file_size}B"
        )


def _sanitize_model(model: onnx.ModelProto) -> onnx.ModelProto | None:
    """Port of ``neurogolf_utils.sanitize_model`` — rewrites tensor names to
    avoid collisions while leaving the special ``input`` / ``output`` IO names
    intact. Mutates the model in place.
    """
    for node in model.graph.node:
        if not node.output or not node.output[0]:
            return None
        node.name = node.output[0]
        if "kernel_time" in node.output[0]:
            return None

    name_map: dict[str, str] = {}
    counter = 0

    def safe(old: str) -> str:
        nonlocal counter
        if not old or old in ("input", "output"):
            return old
        if old not in name_map:
            name_map[old] = f"safe_name_{counter}"
            counter += 1
        return name_map[old]

    for inp in model.graph.input:
        inp.name = safe(inp.name)
    for init in model.graph.initializer:
        init.name = safe(init.name)

    for node in model.graph.node:
        node.input[:] = [safe(n) for n in node.input]
        node.output[:] = [safe(n) for n in node.output]
        if node.output and node.output[0]:
            node.name = node.output[0]

    for out in model.graph.output:
        out.name = safe(out.name)
    for vi in model.graph.value_info:
        vi.name = safe(vi.name)
    for node in model.graph.node:
        node.name = node.output[0]
    return model


def _calculate_params(model: onnx.ModelProto) -> int | None:
    params = 0
    for init in model.graph.initializer:
        if any(d <= 0 for d in init.dims):
            return None
        params += int(np.prod(init.dims))
    for sparse in model.graph.sparse_initializer:
        if any(d <= 0 for d in sparse.values.dims):
            return None
        params += int(np.prod(sparse.values.dims))
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        for attr in node.attribute:
            if attr.name == "value":
                if any(d <= 0 for d in attr.t.dims):
                    return None
                params += int(np.prod(attr.t.dims))
            elif attr.name == "sparse_value":
                if any(d <= 0 for d in attr.sparse_tensor.values.dims):
                    return None
                params += int(np.prod(attr.sparse_tensor.values.dims))
            elif attr.name == "value_floats":
                params += len(attr.floats)
            elif attr.name == "value_ints":
                params += len(attr.ints)
            elif attr.name == "value_strings":
                params += len(attr.strings)
    return params


def _calculate_memory(model: onnx.ModelProto, trace_path: Path) -> int | None:
    """Port of ``neurogolf_utils.calculate_memory``."""
    onnx.checker.check_model(model, full_check=True)
    graph = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph
    if len(graph.input) != 1 or len(graph.output) != 1:
        return None
    init_names = {i.name for i in graph.initializer}
    init_names.update(i.name for i in graph.sparse_initializer)
    io_names = {t.name for t in list(graph.input) + list(graph.output)}
    if io_names & init_names:
        return None
    if model.functions:
        return None
    for opset in model.opset_import:
        if opset.domain not in ("", "ai.onnx"):
            return None
    node_outputs: dict[str, list[str]] = {}
    tensor_names: set[str] = set()
    for node in graph.node:
        for attr in node.attribute:
            if attr.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS):
                return None
        node_outputs[node.name] = list(node.output)
        for o in node.output:
            if o:
                tensor_names.add(o)
    tensor_memory: dict[str, int] = {}
    tensor_dtypes: dict[str, np.dtype] = {}
    tensor_map = {
        t.name: t
        for t in list(graph.input) + list(graph.value_info) + list(graph.output)
    }
    tensor_names.update(tensor_map.keys())
    for name in tensor_names:
        item = tensor_map.get(name)
        if not item:
            return None
        if item.type.HasField("sequence_type"):
            return None
        if not item.type.HasField("tensor_type"):
            continue
        tt = item.type.tensor_type
        if not tt.HasField("shape"):
            return None
        n = 1
        for dim in tt.shape.dim:
            if dim.HasField("dim_param"):
                return None
            if not dim.HasField("dim_value"):
                return None
            if dim.dim_value <= 0:
                return None
            n *= dim.dim_value
        if name in ("input", "output"):
            continue  # IO tensors are not charged.
        np_dtype = onnx.helper.tensor_dtype_to_np_dtype(tt.elem_type)
        tensor_memory[name] = n * np.dtype(np_dtype).itemsize
        tensor_dtypes[name] = np_dtype

    seen: set[str] = set()
    for item in list(graph.input) + list(graph.value_info) + list(graph.output):
        if item.name in seen:
            return None
        seen.add(item.name)
    for node in graph.node:
        for o in node.output:
            if o and o != "output":
                item = tensor_map.get(o)
                if item is None or not item.type.HasField("tensor_type"):
                    return None

    with trace_path.open() as f:
        trace_data = json.load(f)
    for event in trace_data:
        if event.get("cat") != "Node" or "args" not in event:
            continue
        if "output_type_shape" not in event["args"]:
            continue
        node_name = event.get("name", "").replace("_kernel_time", "")
        if node_name not in node_outputs:
            continue
        for i, shape_dict in enumerate(event["args"]["output_type_shape"]):
            if i >= len(node_outputs[node_name]):
                continue
            o = node_outputs[node_name][i]
            if o not in tensor_dtypes:
                continue
            itemsize = np.dtype(tensor_dtypes[o]).itemsize
            mem = itemsize * sum(int(np.prod(dims)) for dims in shape_dict.values())
            tensor_memory[o] = max(tensor_memory[o], mem)
    return int(sum(tensor_memory.values()))


def validate(onnx_path: Path, task: Task) -> ValidationResult:
    """Run the full pipeline for a single task / network."""
    res = ValidationResult(task_num=task.num, onnx_path=onnx_path)

    if not onnx_path.is_file():
        res.error = f"missing file: {onnx_path}"
        return res
    res.file_size = onnx_path.stat().st_size
    if res.file_size > FILESIZE_LIMIT:
        res.error = f"filesize {res.file_size} > {FILESIZE_LIMIT}"
        return res

    try:
        sanitized = _sanitize_model(onnx.load(str(onnx_path)))
    except Exception as exc:
        res.error = f"load: {exc!r}"
        return res
    if sanitized is None:
        res.error = "sanitize rejected the model"
        return res

    for node in sanitized.graph.node:
        if node.op_type.upper() in BANNED_OPS:
            res.error = f"banned op: {node.op_type}"
            return res
        if "Sequence" in node.op_type:
            res.error = f"banned op: {node.op_type}"
            return res

    # Per-task trace directory keeps profiling files isolated.
    task_trace_dir = TRACE_DIR / f"task{task.num:03d}"
    if task_trace_dir.exists():
        shutil.rmtree(task_trace_dir)
    task_trace_dir.mkdir(parents=True)

    options = onnxruntime.SessionOptions()
    options.enable_profiling = True
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.profile_file_prefix = str(task_trace_dir / f"{task.num:03d}")
    try:
        session = onnxruntime.InferenceSession(sanitized.SerializeToString(), options)
    except Exception as exc:
        res.error = f"session: {exc!r}"
        return res

    for pair in task.iter_eligible():
        try:
            out = session.run(["output"], {"input": pair.input_tensor})[0]
        except Exception:
            res.error = traceback.format_exc()
            res.fails += 1
            res.failing_pair = pair
            break
        binary = (out > 0.0).astype(np.float32)
        if np.array_equal(binary, pair.output_tensor):
            res.passes += 1
        else:
            res.fails += 1
            if res.failing_pair is None:
                res.failing_pair = pair

    trace_path = Path(session.end_profiling())
    if not trace_path.is_absolute():
        trace_path = Path.cwd() / trace_path

    try:
        res.params = _calculate_params(sanitized)
        res.memory = _calculate_memory(sanitized, trace_path)
    except Exception as exc:
        res.error = f"scoring: {exc!r}"
        return res
    finally:
        # Clean up the profiler trace so we don't accumulate gigabytes.
        try:
            if trace_path.exists():
                trace_path.unlink()
        except Exception:
            pass

    return res
