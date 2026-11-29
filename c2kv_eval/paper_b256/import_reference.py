"""Rebuild the distributable BFCL references from the frozen paper data directory."""
import argparse
import csv
import json
from pathlib import Path

from .reference import BACKENDS, DATA, SPLITS


def physical_arm(task):
    if "source" in task and "cell" in task["source"]:
        return task["source"]["cell"]
    parts = Path(task["steps_original_path"]).parts
    return parts[parts.index("closed_loop") + 1].split("__", 1)[1]


def build(source, destination):
    def load(name):
        return json.loads((source / name).read_text())

    recovery = load("backend_recovery_20260925.json")["rows"]
    full = load("experiments_20260921.json")["closed_loop_full_split"]
    history = load("history_header_compression_20260925.json")
    destination.mkdir(parents=True, exist_ok=True)
    for split, category in SPLITS.items():
        bench = "bfcl_" + split
        pairs = [r for r in recovery if r["benchmark"] == bench and r.get("runtime_version") == "v4"]
        if len(pairs) != len(BACKENDS) or {r["backend"] for r in pairs} != set(BACKENDS):
            raise ValueError(f"expected the six v4 rows for {bench}")
        complete = full[f"m1/results/closed_loop/{bench}__full"]["task_scores"]
        ids = sorted(complete, key=lambda task: int(task.rsplit("_", 1)[1]))
        if ids != [f"{category}_{index}" for index in range(200)]:
            raise ValueError(f"unexpected Full cohort for {bench}")
        with (destination / f"{split}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("task_id", "backend", "only_arm", "only_score", "only_status",
                             "racer_arm", "racer_score", "racer_status", "full_score"))
            for r in sorted(pairs, key=lambda item: BACKENDS.index(item["backend"])):
                keys = [str(i) for i in range(len(ids))] if split == "long_context" else ids
                for side in ("off", "on"):
                    if set(r[side]["tasks"]) != set(keys):
                        raise ValueError(f"incomplete {bench} {r['backend']} {side}")
                for key, task in zip(keys, ids):
                    fields = [task, r["backend"]]
                    for side in ("off", "on"):
                        t = r[side]["tasks"][key]
                        fields.extend((physical_arm(t), int(t["score"]), t["status"]))
                    writer.writerow([*fields, int(complete[task])])
    header = {"history_budget_tokens": history["history_budget_tokens"], "definition": history["definition"],
              "benchmarks": {f"bfcl_{s}": {k: history["benchmarks"][f"bfcl_{s}"][k]
                                            for k in ("source_cell", "source_field", "mean_history_tokens",
                                                      "measured_requests", "coverage")} for s in SPLITS}}
    (destination / "history.json").write_text(json.dumps(header, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper_data", type=Path)
    parser.add_argument("--out", type=Path, default=DATA)
    args = parser.parse_args()
    build(args.paper_data, args.out)
