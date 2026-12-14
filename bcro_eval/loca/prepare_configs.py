"""Validate the pinned LOCA checkout and create deterministic smoke configs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from . import LOCA_COMMIT
from .contract import AGENT_SYSTEM_PROMPT_SHA256


LENGTHS = ("8k", "16k", "32k")
OFFICIAL_CONFIG_SHA256 = {
    "8k": "34c8bfa3c2d28fd1cee8e76e1a9a498a9f5ad57956232a8a2237a97cf52c2e8a",
    "16k": "de033749e4a5bf557e6327c0b5716957d343fe37ee0a8ff3a1353423793d59ee",
    "32k": "7bd033192ca148645b7ac8d177cdfd95960bb22336ec25e9183f13bca3217595",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loca-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--smoke-tasks", type=int, default=2)
    parser.add_argument("--task", default="", help="select one official task name")
    args = parser.parse_args(argv)
    if args.smoke_tasks < 1:
        parser.error("--smoke-tasks must be positive")
    head = subprocess.check_output(
        ["git", "-C", str(args.loca_root), "rev-parse", "HEAD"], text=True,
    ).strip()
    if head != LOCA_COMMIT:
        raise SystemExit(f"LOCA commit mismatch: expected {LOCA_COMMIT}, got {head}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[2]
    bcro_artifact = repo_root / "artifacts/bcro/bcro_artifact.seed0.json"
    t02_artifact = repo_root / "runtime/artifacts/c1_risk.t02_v1.json"
    for artifact in (bcro_artifact, t02_artifact):
        if not artifact.is_file():
            raise FileNotFoundError(f"frozen artifact is missing: {artifact}")
    manifest = {
        "schema": "bcro-loca-config-manifest-v1",
        "loca_commit": head,
        "frozen_contract": {
            "bcro_artifact": "artifacts/bcro/bcro_artifact.seed0.json",
            "bcro_artifact_sha256": sha256(bcro_artifact),
            "t02_artifact": "runtime/artifacts/c1_risk.t02_v1.json",
            "t02_artifact_sha256": sha256(t02_artifact),
            "t02_threshold": 0.5,
            "compression_ratio": 8,
            "history_budget_tokens": 256,
            "sampling": {"temperature": 0.0, "top_p": 1.0, "seed": 0},
            "initial_loca_environment": "full_raw_protected",
            "agent_system_prompt_kind": "method_neutral_sandbox_capability",
            "agent_system_prompt_sha256": AGENT_SYSTEM_PROMPT_SHA256,
            "initial_tool_choice": "required",
            "later_tool_choice": "auto",
            "completion_tool_required": "claim_done",
        },
        "lengths": {},
        "smoke_tasks_per_length": args.smoke_tasks,
    }
    for length in LENGTHS:
        source = args.loca_root / "task-configs" / f"final_{length}_set_config.json"
        observed_sha = sha256(source)
        if observed_sha != OFFICIAL_CONFIG_SHA256[length]:
            raise ValueError(
                f"{source}: official config hash mismatch: {observed_sha}"
            )
        payload = json.loads(source.read_text(encoding="utf-8"))
        configurations = payload.get("configurations") or []
        if len(configurations) != 75:
            raise ValueError(
                f"{source}: expected 75 official tasks, got {len(configurations)}"
            )
        selected, names = [], set()
        # Formal runs must preserve every official instance, including
        # repeated environment types with different seeds. Small smoke runs
        # retain the historical type-deduplication behavior.
        preserve_all_instances = args.smoke_tasks >= len(configurations)
        for config in configurations:
            name = str(config.get("name"))
            if args.task and name != args.task:
                continue
            if not preserve_all_instances and name in names:
                continue
            names.add(name)
            selected.append(config)
            if not preserve_all_instances and len(selected) == args.smoke_tasks:
                break
        target = args.out_dir / f"smoke_{length}.json"
        target.write_text(
            json.dumps({"configurations": selected}, indent=2,
                       ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        if args.task and not selected:
            raise SystemExit(f"{source}: task not found: {args.task}")
        manifest["lengths"][length] = {
            "official_config": f"task-configs/{source.name}",
            "official_task_count": 75,
            "official_sha256": observed_sha,
            "smoke_config": f"bcro_eval/loca/configs/{target.name}",
            "smoke_task_count": len(selected),
            "smoke_sha256": sha256(target),
            "smoke_task_names": [item["name"] for item in selected],
        }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"LOCA configs prepared: {manifest_path}")


if __name__ == "__main__":
    main()
