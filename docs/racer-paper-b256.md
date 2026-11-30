# Reproduce the original RACER BFCL experiments

The `paper-b256` profile runs the September BFCL Base and Long Context experiments. Each split has 200 official tasks, six Only/+RACER pairs, and one Full control. The default portable profile retains its existing behavior.

## Inspect the references on CPU

Run the reference command from the repository root.

```sh
python -m c2kv_eval.portable.ops.prepare_racer_six_backends --profile paper-b256
```

The task tables in `c2kv_eval/paper_b256/data/` contain the official task ID, paper cell, terminal status and reference score. Some Only rows came from an early recovery-off implementation and others from the later bare implementation. Selection follows the recorded task ID for each backend. Table 1 used `B_hist=256`. Its effective compression is the mean uncompressed history length on Full requests divided by 256. The mean includes measured zero-history requests and excludes system instructions, tool definitions and live input. The Base and Long Context ratios are 2.23× and 21.45×. C²KV uses the trained r8 encoder within that budget.

## Prepare a CUDA machine

Use the frozen Linux benchmark and SGLang environments (Python 3.12). The benchmark interpreter runs the historical controller and official `bfcl-eval==2026.3.23` worker. The SGLang interpreter needs the dependencies and compiled kernels for the paper engine. The archived `racer_envs_v2.tar.zst` contains the environments. Set `BENCH_PY` and `SERVER_PY` to their respective `bin/python`. Run commands from the repository root without installing the fork over the official worker.

The runner and engine are pinned Git trees. Use these commands when you have access to the source repositories.

```sh
git submodule update --init -- third_party/racer-paper
git clone https://github.com/setsuna113/kvoffload-sglang-c2kv.git sglang-paper
git -C sglang-paper checkout --detach 4189e2f123a423f32d8463c02fcad0f47ff9aee0
```

The offline source kit contains both revisions. From the repository root, set `KIT` to the absolute path of the directory containing the two source archives.

```sh
mkdir -p "$KIT/sources"
tar -xzf "$KIT/racer-paper-2223531.git.tar.gz" -C "$KIT/sources"
tar -xzf "$KIT/sglang-4189e2f.git.tar.gz" -C "$KIT/sources"
git -c protocol.file.allow=always -c submodule.third_party/racer-paper.url="$KIT/sources/racer-paper.git" \
    submodule update --init -- third_party/racer-paper
git clone "$KIT/sources/sglang-paper.git" sglang-paper
```

The actor is `Jasonning/c2kv`, subdirectory `b_history/arm-C/seed-42/checkpoint-1000`, revision `dbb47d4d3c994c5c7ca17ab37f728ed83f2428ad`. Use a local copy of this checkpoint and the frozen embedding model, `Qwen/Qwen3-Embedding-0.6B`. The detector lives in this repository at `runtime/artifacts/c1_risk.t02_v1.json`. Use an authorized HF account where required.

```sh
hf download Jasonning/c2kv --revision dbb47d4d3c994c5c7ca17ab37f728ed83f2428ad \
    --include 'b_history/arm-C/seed-42/checkpoint-1000/*' --local-dir models/c2kv
export CHECKPOINT="$PWD/models/c2kv/b_history/arm-C/seed-42/checkpoint-1000"
export EMBEDDING=/path/to/Qwen3-Embedding-0.6B
```

## Run a task or a split

The following Bash command runs the original CommitKV + RACER controller. CommitKV and PyramidKV use reference attention. The other physical KV backends use resident session state. For five KV backends the original +RACER cell enables protection. C²KV uses its original S0 configuration. The controller can regenerate an action and carry its committed session state into the next decision.

```bash
common=(--engine "$PWD/sglang-paper" --checkpoint "$CHECKPOINT"
        --embedding-model "$EMBEDDING" --server-python "$SERVER_PY")
"$BENCH_PY" -m c2kv_eval.paper_b256.run run "${common[@]}" \
    --split long_context --backend commitkv --mode racer \
    --task multi_turn_long_context_7 --out runs/lc-commitkv-smoke
```

Use a new output directory per invocation. Repeat `--task` to select multiple official IDs. Omitting it selects all 200 tasks. The same CLI accepts `--split base`, `--mode only`, and the six registered backends. For Full, use `--mode full` and omit `--backend`. A local runner checkout can be supplied with `--paper-source`. Use distinct `--server-port` and `--proxy-port` for concurrent invocations on separate GPUs.

```bash
"$BENCH_PY" -m c2kv_eval.paper_b256.run run "${common[@]}" \
    --split base --mode full --out runs/base-full
python -m c2kv_eval.paper_b256.run compare runs/lc-commitkv-smoke
```

Each run verifies the C1000 checkpoint against the pinned inference-file manifest in `checkpoint_identity.json` and records the selected physical cell per task, expected scores, software revisions and GPU in `selection.json`. The pinned runner writes the commands, per-task official receipts and native decision telemetry under `results/`. `comparison.json` joins observed and historical scores by official ID and reports task matches and harness failures. The historical LC PyramidKV +RACER row for task 144 contains a harness failure scored zero. An interrupted run retains its evidence. Use a fresh output directory for another attempt.

## Reference provenance

The references come from the frozen paper at `2e2cebd5227e863a1b58ae21a421ce3e41898a03`. The importer selects every `runtime_version=v4` Base/LC pair in `backend_recovery_20260925.json`, takes Full scores from `experiments_20260921.json:closed_loop_full_split`, and reads `history_header_compression_20260925.json`. The following commands regenerate and compare the shipped files from a local copy.

```sh
python -m c2kv_eval.paper_b256.import_reference /path/to/paper/data --out /tmp/paper-b256-data
diff -ru c2kv_eval/paper_b256/data /tmp/paper-b256-data
```

Harness `22235314e413af37125e3ef701c5abd3b901debe` is the archived submission worktree. The small local patch passes official task IDs through both launch paths and permits the Hugging Face checkpoint to omit its downloader receipt. The accuracy engine is `4189e2f`. The November grid, drift controls and concurrent serving sweep use separate deployments.

## Reproduce the November A100 BFCL supplement

The November supplement reports the compression-only arm (A) and full RACER (D) on the shared BFCL Long Context cohort. The task list, arm, runtime revision and official reference score are in `c2kv_eval/paper_b256/data/rebuttal-a100.csv`. The September paper profile remains available above. Inspect the November reference on CPU with

```sh
python -m c2kv_eval.portable.ops.prepare_racer_six_backends --profile rebuttal-a100
```

The reference comes from `racer_raw_no_recovery.zip` (`no_recovery/task_scores.csv`, arms A and D). Per-task statuses, execution cells and runtime revisions come from the matching `results/lc_<backend>/*.tar.gz` shards at `native/result.json` and `native/profile.json`. The historical controller revision varies within H2O and C²KV. The early and v6 runtime patches restore the BFCL files used in each shard. The grid uses the November `paper_batch.py` launcher and the same engine, checkpoint, official worker and embedding model specified above. Its original Colab GPU was an A100-SXM4-40GB. On other A100 variants the per-task comparison measures any score changes.

For one GPU, run the following from the repository root with the CUDA environment above. Each invocation needs a fresh output directory. Distinct server and proxy port ranges are required for concurrent jobs on one host.

```bash
for backend in commitkv streamingllm h2o snapkv pyramidkv c2kv; do
    for mode in only racer; do
        "$BENCH_PY" -m c2kv_eval.paper_b256.rebuttal run "${common[@]}" \
            --backend "$backend" --mode "$mode" --out "runs/november/$backend-$mode" || exit 1
    done
done
python -m c2kv_eval.paper_b256.rebuttal compare runs/november/* \
    --out runs/november-comparison.json
```

Repeat `--task` to run a subset. The generator receives task IDs and physical cells. After generation, the comparison reads the official score from each new `native/result.json`. The full comparison requires unique coverage of both arms on the complete supplement cohort and exits nonzero on any individual score mismatch. Its output includes reference and observed status and score for every task. The original driver's chunk archives and native receipts stay under each run directory.
