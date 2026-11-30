"""Original BFCL task identities, paired outcomes and physical execution cells."""
import csv
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data"
BACKENDS = ("commitkv", "streamingllm", "h2o", "snapkv", "pyramidkv", "c2kv")
SPLITS = {"base": "multi_turn_base", "long_context": "multi_turn_long_context"}


def reference(split):
    category = SPLITS[split]
    path = ROOT / "bfcl_eval/data" / f"BFCL_v4_{category}.json"
    ids = [json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(ids) != 200 or len(set(ids)) != len(ids):
        raise ValueError(f"unexpected BFCL split in {path}")
    with (DATA / f"{split}.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    rows = {(r["task_id"], r["backend"]): r for r in records}
    if len(rows) != len(records):
        raise ValueError(f"duplicate task/backend reference for {split}")
    if set(rows) != {(task, backend) for task in ids for backend in BACKENDS}:
        raise ValueError(f"incomplete paper reference for {split}")
    return ids, rows


def groups(split, backend, mode, selected=None):
    ids, ref = reference(split)
    if selected is not None:
        if len(set(selected)) != len(selected) or not selected or not set(selected) <= set(ids):
            raise ValueError(f"expected unique official {split} task IDs")
        ids = selected
    result = defaultdict(list)
    for task in ids:
        if mode == "full":
            arm, score = "full", ref[task, BACKENDS[0]]["full_score"]
        else:
            row = ref[task, backend]
            arm, score = row[f"{mode}_arm"], row[f"{mode}_score"]
        result[arm].append((task, int(score)))
    return dict(result)


def table():
    history = json.loads((DATA / "history.json").read_text())
    report = {}
    for split in SPLITS:
        ids, rows = reference(split)
        counts = {}
        for backend in BACKENDS:
            counts[backend] = {
                mode: sum(int(rows[task, backend][mode + "_score"]) for task in ids)
                for mode in ("only", "racer")
            }
        stats = history["benchmarks"]["bfcl_" + split]
        report[split] = {
            "tasks": len(ids), "backends": counts,
            "full": sum(int(rows[task, BACKENDS[0]]["full_score"]) for task in ids),
            "full_measured_requests": stats["measured_requests"],
            "mean_full_history_tokens": stats["mean_history_tokens"],
            "history_budget_tokens": history["history_budget_tokens"],
            "effective_compression": stats["mean_history_tokens"] / history["history_budget_tokens"],
        }
    return report
