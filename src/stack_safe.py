"""Memory-safe sequential stacker with checkpointing.

Iterates bundle-by-bundle (not task-by-task) so we never load 400 sessions
at once. For each bundle, validates every task in it and updates a global
best-so-far map persisted to disk. Crash-safe.
"""
from __future__ import annotations

import gc
import json
import shutil
import time
from pathlib import Path

from .paths import SOLUTIONS_DIR
from .tasks import load_task
from .validator import validate

CHECKPOINT = Path("stack_checkpoint.json")


def discover_bundles() -> list[Path]:
    research = Path("research")
    bundles: list[Path] = []
    if research.exists():
        for sub in research.iterdir():
            if not sub.is_dir():
                continue
            if len(list(sub.glob("task*.onnx"))) >= 100:
                bundles.append(sub)
                continue
            for child in sub.iterdir():
                if child.is_dir() and len(list(child.glob("task*.onnx"))) >= 100:
                    bundles.append(child)
    if Path("solutions_hand").is_dir():
        bundles.append(Path("solutions_hand"))
    return sorted(set(bundles))


def load_checkpoint() -> dict:
    if CHECKPOINT.exists():
        return json.loads(CHECKPOINT.read_text())
    return {"best": {}, "done_bundles": []}


def save_checkpoint(state: dict) -> None:
    CHECKPOINT.write_text(json.dumps(state, indent=2))


def main() -> None:
    state = load_checkpoint()
    bundles = discover_bundles()
    print(f"discovered {len(bundles)} bundles; already processed {len(state['done_bundles'])}", flush=True)
    SOLUTIONS_DIR.mkdir(exist_ok=True)

    for bundle in bundles:
        if str(bundle) in state["done_bundles"]:
            print(f"  SKIP {bundle.name} (cached)", flush=True)
            continue
        started = time.time()
        wins = 0
        improvements = 0
        for tn in range(1, 401):
            fname = f"task{tn:03d}.onnx"
            f = bundle / fname
            if not f.exists():
                continue
            try:
                task = load_task(tn)
                res = validate(f, task)
            except Exception:
                continue
            if not res.correct:
                continue
            wins += 1
            cur = state["best"].get(str(tn))
            if cur is None or res.points > cur["points"]:
                state["best"][str(tn)] = {
                    "points": res.points, "params": res.params,
                    "memory": res.memory, "bundle": str(bundle),
                }
                # Copy into solutions/ immediately so it's always up to date.
                shutil.copy(f, SOLUTIONS_DIR / fname)
                improvements += 1
        state["done_bundles"].append(str(bundle))
        save_checkpoint(state)
        gc.collect()
        total = sum(r["points"] for r in state["best"].values())
        print(f"  {bundle.name:<60s} wins={wins:>3d} improvements={improvements:>3d} total={total:.2f} ({time.time()-started:.1f}s)", flush=True)

    total = sum(r["points"] for r in state["best"].values())
    solved = len(state["best"])
    print(f"\nFinal: {solved}/400 tasks, {total:.2f} points")

    # Summary by winning bundle.
    from collections import defaultdict
    by_b = defaultdict(list)
    for tn_str, r in state["best"].items():
        by_b[Path(r["bundle"]).name].append(float(r["points"]))
    for bn, lst in sorted(by_b.items(), key=lambda kv: -sum(kv[1]))[:25]:
        print(f"  {bn:<55s} {len(lst):>3d}  {sum(lst):8.2f} pts")


if __name__ == "__main__":
    main()
