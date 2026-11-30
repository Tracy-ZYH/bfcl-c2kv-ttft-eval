"""Run the frozen paper cells with the official BFCL tasks from this checkout."""
import argparse
import json
import os
import sysconfig
import shutil
import subprocess
import sys
from importlib.metadata import distributions
from pathlib import Path

from .reference import BACKENDS, HERE, ROOT, SPLITS, groups, reference, table

PAPER_REV = "22235314e413af37125e3ef701c5abd3b901debe"
ENGINE_REV = "4189e2f123a423f32d8463c02fcad0f47ff9aee0"
PAPER_EXPORT_REV = "39790d5cb8024ae9e14a892212e4d294e6c5898a"
ENGINE_EXPORT_REV = "56897a3b0aa084e9d59529de2ecb0b1ebb0ee6b0"
MODEL_REV = "dbb47d4d3c994c5c7ca17ab37f728ed83f2428ad"


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *map(str, args)], text=True).strip()


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def check_engine(path):
    if (not (path / "python/sglang/launch_server.py").is_file()
            or Path(git(path, "rev-parse", "--show-toplevel")) != path.resolve()):
        raise ValueError(f"--engine must point to the SGLang checkout root: {path}")
    revision = git(path, "rev-parse", "HEAD")
    if revision not in (ENGINE_REV, ENGINE_EXPORT_REV) or git(path, "status", "--porcelain", "--", "python"):
        raise ValueError(f"expected an unmodified SGLang python tree at {ENGINE_REV}: {path}")
    return revision


def stage_runtime(source, destination, patches=None):
    revision = git(source, "rev-parse", "HEAD")
    if revision not in (PAPER_REV, PAPER_EXPORT_REV):
        raise ValueError(f"expected paper runner {PAPER_REV}: {source}")
    # A private worktree per invocation keeps source checkouts and concurrent runs independent.
    git(destination.parent, "init", "--quiet", destination)
    git(destination, "-c", "protocol.file.allow=always", "fetch", "--quiet", "--depth=1",
        source.resolve().as_uri(), revision)
    git(destination, "checkout", "--quiet", "--detach", "FETCH_HEAD")
    for patch in [HERE / "runtime.patch"] if patches is None else patches:
        git(destination, "apply", patch)
    detector = ROOT / "runtime/artifacts/c1_risk.t02_v1.json"
    staged = destination / "experiments/history_system/artifacts/c1_risk.t02_v1.json"
    if detector.read_bytes() != staged.read_bytes():
        raise ValueError("T02 differs from the frozen paper artifact")
    shutil.copyfile(detector, staged)


def make_config(args, runtime, selection):
    from benchmarks.paper.racer_matrix import resolve_racer_arm_backend

    cfg = json.loads((runtime / "benchmarks/paper/config.json").read_text())
    benchmark = "bfcl_" + args.split
    cfg["benchmarks"] = [b for b in cfg["benchmarks"] if b["name"] == benchmark]
    methods = []
    for cell_arm in selection:
        if cell_arm in {"full", "c2kv_native_r8_b256"}:
            arm = "full" if cell_arm == "full" else "c2kv_native_r8"
            row = next(dict(m) for m in cfg["methods"] if m["arm"] == arm)
            row["tool_contexts"] = ["raw"]
        else:
            spec = resolve_racer_arm_backend(cell_arm)
            row = {"arm": cell_arm, "group": "racer", "method": "RACER " + spec["backend"],
                   "recovery_policy": spec["policy"], "racer_backend": spec,
                   "history_budget_tokens": spec["history_budget_tokens"]}
        row["benchmarks"] = [benchmark]
        methods.append(row)
    cfg.update(methods=methods, history_kv_budget_tokens=256, tool_contexts=[],
               unsupported_cells=[], checkpoint=str(args.checkpoint), bench_python=sys.executable,
               server_python=str(args.server_python), bfcl_dir=str(ROOT), sglang_source=str(args.engine),
               server_port=args.server_port, proxy_port=args.proxy_port, output_root=str(args.out))
    cfg["c1"]["embedding_model"] = str(args.embedding_model)
    return cfg


def full_scores(directory, category, ids):
    # BFCL emits the header followed by one error record per failed example.
    files = list((directory / "score").rglob(f"BFCL_v4_{category}_score.json"))
    if len(files) != 1:
        raise ValueError(f"expected one official score file in {directory}, found {files}")
    with files[0].open() as stream:
        records = (json.loads(line) for line in stream if line.strip())
        header = next(records)
        failed = [row["id"] for row in records]
    if (len(failed) != len(set(failed)) or not set(failed) <= set(ids)
            or header["total_count"] != len(ids) or header["correct_count"] != len(ids) - len(failed)):
        raise ValueError(f"BFCL score coverage mismatch in {files[0]}")
    return {task: (int(task not in failed), "completed") for task in ids}


def compare(out):
    plan = json.loads((out / "selection.json").read_text())
    rows = []
    _, historical = reference(plan["split"])
    for cell, pairs in plan["cells"].items():
        directory = out / "results/closed_loop" / ("bfcl_" + plan["split"] + "__" + cell)
        if not (directory / "complete.json").is_file():
            raise ValueError(f"incomplete cell: {directory}")
        ids = [task for task, _ in pairs]
        if cell == "full":
            scores = full_scores(directory, SPLITS[plan["split"]], ids)
        else:
            receipts = json.loads((directory / "native/result.json").read_text())
            tasks = receipts["tasks"]
            if receipts["status"] != "completed" or [t["task_id"] for t in tasks] != ids:
                raise ValueError(f"native receipt coverage mismatch in {directory}")
            scores = {}
            for t in tasks:
                score = t["unified_metrics"]["official_score"]
                if t["status"] not in {"completed", "method_failure", "harness_failure"} or score not in (0, 1):
                    raise ValueError(f"unscored task: {t['task_id']} ({t['status']})")
                scores[t["task_id"]] = (int(score), t["status"])
        for task, expected in pairs:
            actual, status = scores[task]
            reference_status = ("completed" if cell == "full" else
                                historical[task, plan["backend"]][plan["mode"] + "_status"])
            rows.append({"task_id": task, "cell": cell, "reference": expected, "observed": actual,
                         "reference_status": reference_status, "status": status, "matched": actual == expected})
    return {"split": plan["split"], "mode": plan["mode"], "backend": plan["backend"],
            "tasks": len(rows), "correct": sum(r["observed"] for r in rows),
            "reference_correct": sum(r["reference"] for r in rows),
            "task_matches": sum(r["matched"] for r in rows),
            "harness_failures": sum(r["status"] == "harness_failure" for r in rows), "rows": rows}


def check_bfcl():
    # The fork carries a development egg-info in the current directory. Query
    # the installed official worker distribution and verify the files we pass it.
    wheels = [d for d in distributions(name="bfcl-eval", path=[sysconfig.get_path("purelib")])
              if d.version == "2026.3.23"]
    if len(wheels) != 1:
        raise ValueError("the benchmark interpreter must have bfcl-eval==2026.3.23 installed")
    files = ["eval_checker/multi_turn_eval/multi_turn_checker.py"]
    for category in SPLITS.values():
        files += [f"data/BFCL_v4_{category}.json", f"data/possible_answer/BFCL_v4_{category}.json"]
    for name in files:
        packaged = wheels[0].locate_file("bfcl_eval/" + name)
        if packaged.read_bytes() != (ROOT / "bfcl_eval" / name).read_bytes():
            raise ValueError(f"official BFCL file differs from this checkout: {name}")
    return wheels[0].version


def run(args):
    bfcl_version = check_bfcl()
    if (args.mode == "full") != (args.backend is None):
        raise ValueError("provide --backend for only/racer and omit it for full")
    if args.server_port == args.proxy_port:
        raise ValueError("server and proxy ports must be different")
    engine_revision = check_engine(args.engine)
    selection = groups(args.split, args.backend, args.mode, args.task)
    args.out.mkdir(parents=True, exist_ok=False)
    runtime = args.out / "paper-runtime"
    stage_runtime(args.paper_source, runtime)
    sys.path.insert(0, str(runtime))
    from benchmarks.paper import runner

    cfg = make_config(args, runtime, selection)
    result_dir = args.out / "results"
    plan, profile = runner.prepare(cfg, result_dir, args.engine)
    cfg = json.loads((result_dir / "config.resolved.json").read_text())
    cells = {c["cell_id"].split("__", 1)[1]: c for c in plan}
    if set(cells) != set(selection):
        raise ValueError(f"paper runner resolved different cells: {list(cells)}")
    for name, pairs in selection.items():
        cell = cells[name]
        cell["bfcl_task_ids"] = [task for task, _ in pairs]
        directory = result_dir / "closed_loop" / cell["cell_id"]
        cell["command"] = runner.run_command(cfg, cell, directory, profile)
    save(result_dir / "commands.json", plan)
    # The historical Only and Full routes do not both bind T02. Verify the same
    # C1000 inference files for every mode with the pinned runner's manifest.
    from benchmarks.paper import c1
    c1.load_delivery()
    from c1_artifact_binding import _load_identity_manifest, _verify_checkpoint
    identity = _verify_checkpoint(args.checkpoint, *_load_identity_manifest())
    save(args.out / "checkpoint_identity.json", identity)
    save(args.out / "selection.json", {
        "split": args.split, "mode": args.mode, "backend": args.backend, "cells": selection,
        "paper_commit": PAPER_REV, "engine_commit": ENGINE_REV, "checkpoint_repo": "Jasonning/c2kv",
        "paper_source_commit": git(runtime, "rev-parse", "HEAD"), "engine_source_commit": engine_revision,
        "checkpoint_hub_revision": MODEL_REV, "checkout_commit": git(ROOT, "rev-parse", "HEAD"),
        "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total",
                                        "--format=csv,noheader"], text=True).splitlines(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "bfcl": bfcl_version,
    })
    runner.execute(cfg, plan, result_dir, args.engine, ["closed_loop"], set())
    result = compare(args.out)
    save(args.out / "comparison.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}))


def path(value):
    return Path(value).expanduser().absolute()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="action")
    sub.add_parser("reference")
    diff = sub.add_parser("compare")
    diff.add_argument("out", type=path)
    p = sub.add_parser("run")
    p.add_argument("--split", required=True, choices=SPLITS)
    p.add_argument("--mode", required=True, choices=("only", "racer", "full"))
    p.add_argument("--backend", choices=BACKENDS)
    p.add_argument("--task", action="append", help="one official task ID; repeat to select a subset")
    p.add_argument("--engine", required=True, type=path)
    p.add_argument("--checkpoint", required=True, type=path)
    p.add_argument("--embedding-model", required=True, type=path)
    p.add_argument("--server-python", required=True, type=path)
    p.add_argument("--paper-source", type=path, default=ROOT / "third_party/racer-paper")
    p.add_argument("--out", required=True, type=path, help="new directory")
    p.add_argument("--server-port", type=int, default=34000)
    p.add_argument("--proxy-port", type=int, default=34100)
    args = parser.parse_args()
    if args.action == "run":
        run(args)
    elif args.action == "compare":
        print(json.dumps(compare(args.out), indent=2))
    else:
        print(json.dumps(table(), indent=2))


if __name__ == "__main__":
    main()
