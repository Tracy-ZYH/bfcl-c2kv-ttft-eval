"""Re-run the November A100 BFCL Long Context main arms and compare official task scores."""
import argparse
import csv
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from .reference import BACKENDS, DATA, HERE, ROOT
from .run import ENGINE_REV, MODEL_REV, PAPER_REV, check_bfcl, check_engine, git, make_config, path, save, stage_runtime


DRIVER = ROOT / "third_party/racer-rebuttal/paper_batch.py"
MODES = ("only", "racer")


def references():
    with (DATA / "rebuttal-a100.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {(row["backend"], row["mode"], row["task_id"]): row for row in rows}
    if len(index) != len(rows):
        raise ValueError("duplicate backend, mode and task in the supplement")
    return index


def summary(rows):
    by_mode = {}
    for mode in MODES:
        subset = [r for r in rows if r["mode"] == mode]
        by_mode[mode] = {"tasks": len(subset), "correct": sum(int(r["score"]) for r in subset)}
    return by_mode


def selection(backend, mode, tasks):
    rows = [row for (b, m, _), row in references().items() if b == backend and m == mode]
    if tasks:
        wanted = set(tasks)
        rows = [row for row in rows if row["task_id"] in wanted]
        if len(rows) != len(tasks):
            raise ValueError("task IDs must be unique members of this backend's supplement cohort")
    return sorted(rows, key=lambda row: int(row["task_id"].rsplit("_", 1)[1]))


def plans(rows):
    by_source = defaultdict(list)
    for row in rows:
        by_source[row["runtime"]].append(row)
    return by_source


def run(args):
    import torch

    rows = selection(args.backend, args.mode, args.task)
    worker_version = check_bfcl()
    engine_revision = check_engine(args.engine)
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    gpu_id = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
    gpu = subprocess.check_output([
        "nvidia-smi", "-i", gpu_id, "--query-gpu=name,uuid,pci.bus_id,memory.total,driver_version",
        "--format=csv,noheader",], text=True).strip()
    if "A100" not in gpu:
        raise ValueError(f"the November evaluation requires an A100, assigned device: {gpu}")
    args.out.mkdir(parents=True, exist_ok=False)
    args.split = "long_context"
    save(args.out / "selection.json", {
        "profile": "rebuttal-a100", "backend": args.backend, "mode": args.mode,
        "tasks": [r["task_id"] for r in rows], "paper_commit": PAPER_REV,
        "engine_commit": ENGINE_REV, "checkpoint_revision": MODEL_REV, "bfcl": worker_version,
        "paper_source_commit": git(args.paper_source, "rev-parse", "HEAD"), "engine_source_commit": engine_revision,
        "checkout_commit": git(ROOT, "rev-parse", "HEAD"), "gpu": gpu,
    })
    for source, subset in plans(rows).items():
        group = args.out / source
        group.mkdir()
        runtime = group / "runtime"
        patches = [HERE / "rebuttal-runtime.patch"]
        if source == "v6":
            patches.append(HERE / "rebuttal-per-task-draw.patch")
        elif source != "early":
            raise ValueError(f"unknown recorded runtime: {source}")
        stage_runtime(args.paper_source, runtime, patches)
        sys.path.insert(0, str(runtime))
        cells = {r["cell"] for r in subset}
        cell, = cells
        cfg = make_config(args, runtime, cells)
        save(group / "config.json", cfg)
        prep = group / "prep"
        subprocess.run([sys.executable, "-m", "benchmarks.paper.runner", "prepare",
                        "--config", str(group / "config.json"), "--sglang-source", str(args.engine),
                        "--output", str(prep)], cwd=runtime, check=True)
        cell_id = "bfcl_long_context__" + cell
        generated = json.loads((prep / "commands.json").read_text())
        if [c["cell_id"] for c in generated] != [cell_id]:
            raise ValueError(f"runner did not resolve the recorded cell {cell_id}")
        ids = [r["task_id"] for r in subset]
        save(group / "tasks.json", {"task_ids": ids})
        # The original launcher sent LC 100-149 to its full-size engine. Recompute
        # chunk positions after selecting a particular source revision or subset.
        long_chunks = [str(i // 10) for i in range(0, len(ids), 10)
                       if any(100 <= int(t.rsplit("_", 1)[1]) < 150 for t in ids[i:i + 10])]
        logs = group / "logs"
        logs.mkdir()
        env = dict(os.environ, PUSH="none", RB_REPO=str(runtime), RB_SRC=str(args.engine),
                   RB_PREP=str(prep), RB_OUT=str(group), RB_LOGS=str(logs),
                   RB_CUDA_HOME=os.environ.get("CUDA_HOME", "/usr/local/cuda"),
                   TASKFILE=str(group / "tasks.json"), TAG="generated", CELLS=cell_id,
                   GPU_INDEX=gpu_id, CONC="2", PROBE="ref" if args.backend == "c2kv" else "0",
                   PROBE_ENGINE="0", CHUNK="10", MEMFRAC_TOTAL="0.6", MAXTOK_PER_ENGINE="16384",
                   LONG_CHUNKS=",".join(long_chunks), PORT_BASE=str(args.server_port),
                   PROXY_BASE=str(args.proxy_port), RACER_GATE_CONTROLS="{}")
        env.pop("RACER_DRIFT_PROBE_URL", None)
        env.pop("RACER_GATE_CONTROL", None)
        subprocess.run([sys.executable, str(DRIVER)], env=env, cwd=runtime, check=True)
    result = compare([args.out], complete=False)
    save(args.out / "comparison.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


def compare(outputs, complete):
    ref = references()
    observed = {}
    for out in outputs:
        plan = json.loads((out / "selection.json").read_text())
        if plan["profile"] != "rebuttal-a100":
            raise ValueError(f"unexpected profile in {out}")
        b, m = plan["backend"], plan["mode"]
        expected_ids = set(plan["tasks"])
        if not expected_ids or len(expected_ids) != len(plan["tasks"]):
            raise ValueError(f"invalid selection in {out}")
        found = set()
        for f in sorted(out.glob("*/generated/*/c*/native/result.json")):
            source, _, group_cell, *_ = f.relative_to(out).parts
            result = json.loads(f.read_text())
            if result["status"] != "completed":
                raise ValueError(f"incomplete BFCL result: {f}")
            for task in result["tasks"]:
                task_id = task["task_id"]
                key = (b, m, task_id)
                row = ref[key]
                score = task["unified_metrics"]["official_score"]
                if (key in observed or task_id not in expected_ids or row["runtime"] != source
                        or group_cell != "bfcl_long_context__" + row["cell"]):
                    raise ValueError(f"unexpected or duplicated result for {key} in {f}")
                if score not in (0, 1) or task["status"] not in {"completed", "method_failure"}:
                    raise ValueError(f"unscored or invalid result for {key}: {task['status']}")
                found.add(task_id)
                observed[key] = {"backend": b, "mode": m, "task_id": task_id, "observed": int(score),
                                 "reference": int(row["score"]), "status": task["status"],
                                 "reference_status": row["status"]}
        if found != expected_ids:
            raise ValueError(f"{out}: found {len(found)} of {len(expected_ids)} selected tasks")
    if complete and observed.keys() != ref.keys():
        raise ValueError(f"incomplete supplement: {len(observed)} of {len(ref)} outcomes")
    rows = list(observed.values())
    totals = {}
    for mode in MODES:
        part = [r for r in rows if r["mode"] == mode]
        totals[mode] = {"tasks": len(part), "correct": sum(r["observed"] for r in part),
                        "reference_correct": sum(r["reference"] for r in part),
                        "mismatches": sum(r["observed"] != r["reference"] for r in part),
                        "status_changes": sum(r["status"] != r["reference_status"] for r in part)}
    return {"full_cohort": observed.keys() == ref.keys(), "totals": totals, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("reference")
    p = actions.add_parser("run")
    p.add_argument("--backend", required=True, choices=BACKENDS)
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--task", action="append", help="official task ID; repeat to select a subset")
    for name in ("engine", "checkpoint", "embedding-model", "server-python", "out"):
        p.add_argument("--" + name, type=path, required=True)
    p.add_argument("--paper-source", type=path, default=ROOT / "third_party/racer-paper")
    p.add_argument("--server-port", type=int, default=34000)
    p.add_argument("--proxy-port", type=int, default=34100)
    q = actions.add_parser("compare")
    q.add_argument("outputs", type=path, nargs="+")
    q.add_argument("--out", type=path, help="write the complete task-level comparison")
    args = parser.parse_args()
    if args.action == "run":
        run(args)
    elif args.action == "reference":
        print(json.dumps(summary(references().values()), indent=2))
    else:
        result = compare(args.outputs, complete=True)
        if args.out:
            save(args.out, result)
        print(json.dumps(result["totals"], indent=2))
        if any(v["mismatches"] for v in result["totals"].values()):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
