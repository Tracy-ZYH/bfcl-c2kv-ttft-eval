# Frozen BCRO on LOCA-bench

This adapter evaluates the official LOCA-bench ReAct protocol and scorer at
LOCA commit `8b6fac49d9edd92922593e703b74ea255357c3ec`. The official 8K, 16K and
32K configurations contain 75 episodes each. The generated smoke configs use
two deterministic task families per length; they do not sample by outcome.

## Methods and frozen contract

`full` sends the complete official conversation and tools. `racer` always uses
C2KV 8x plus the repository's frozen T02 detector (threshold 0.5), R1 recovery,
and a 256-gist-token completed-history budget. `bcro` loads
`artifacts/bcro/bcro_artifact.seed0.json` without refitting and routes each
visible request to those same Full or Racer endpoints. All methods use
`temperature=0`, `top_p=1`, `seed=0`, one worker, the same model and disabled
SGLang Radix Cache.

The local Qwen checkpoint receives one method-neutral system instruction that
states that the provided sandbox tools are authorized and available. Stock
LOCA sends only a user task plus tool schemas; this checkpoint otherwise
refuses those tools as inaccessible external services. The instruction contains
no task answer, Gold state, routing hint, or method-specific text, is identical
for all three methods, and its SHA256 is recorded in the config manifest.
The first Decision uses the standard OpenAI `tool_choice=required` contract;
later Decisions use `tool_choice=auto`. If a later Decision ends without a tool call
through `stop` or `length`, the adapter retries that same Decision once while constraining only the
official `claim_done` function already present in the LOCA tool schema. The retry
remains model-authored and receives no task answer, checker state, or synthetic
arguments. Smoke runs use the official runner's default 500-tool-use budget.
The previous local limit of 40 prevented even claim_done from executing once
exhausted, while the official wrapper continued requesting model actions.
This changes the smoke budget; earlier 40-budget scores are not comparable.
Runs retain a 30-minute
wall-clock bound per method and length, and still fail closed if the official
trajectory ends without calling `claim_done`.

LOCA's initial user message contains both the task and generated environment.
It is protected raw and is not counted as interaction history. Only completed
assistant/tool interactions after that scaffold are compressible. This avoids
claiming that a long environment description is compressed memory.

The portable adapter preserves the frozen Ridge+GP artifact and T02 model, but
it is not byte-for-byte the BFCL event-native `evidence_sets_v1` controller.
Its 256-token compatibility policy retains the first packed interaction unit
and the newest complete units that fit. BFCL-specific guards (`post_tweet`,
`cancel_booking`, same-turn readonly repeat) have no matching operation in the
LOCA tool namespace and are recorded as not applicable, not silently
reinterpreted. Results must therefore be described as frozen-router
cross-dataset compatibility results, not an exact BCRO-120 reproduction.

## Setup

```bash
cd /home/zhuyuhan/project/bfcl-c2kv-ttft-eval-bcro-crossdataset
bash bcro_eval/loca/setup_loca.sh
```

The setup refuses a different LOCA commit, creates a Python 3.10 prefix under
the official checkout, installs the official package, records `pip freeze`,
and regenerates the hashed smoke manifest. Node.js is checked because official
LOCA MCP tools require it.
The setup pins `fastmcp==2.11.2` with `mcp==1.30.0`; MCP 2.x is incompatible with LOCA's pinned FastMCP import contract.
The runner prepends the LOCA virtual environment to `PATH` for the LOCA process only. Official MCP configs launch Canvas, Email, Python Execute, and Claim Done with a bare `python` command and Excel with `excel-mcp-server`, so inheriting the serving environment would silently drop those domain tools.
The launcher prepends a process-local compatibility overlay because LOCA's
quiet-mode hook passes the newer `StdioTransport(log_file=...)` argument while
FastMCP 2.11 does not expose it. The overlay only accepts and discards that
logging argument; it does not modify the official checkout, tasks, tools,
execution, or scoring. Setup performs a CPU-only transport construction check.
The overlay also raises only the localhost chat-completions transport timeout
to the configured TASK_TIMEOUT; LOCA otherwise hard-codes 60 seconds, which
expires before a valid 176K-token Full prefill completes. This does not change
the official task, context, tools, scoring, or non-model HTTP requests.
Smoke validation also fails closed when the official runner completes without
any tool calls, preventing a one-step refusal from being mistaken for a valid
closed-loop compatibility test.

## Runs

With one physical GPU, the launcher starts one SGLang server and runs Full,
Racer and BCRO serially; 8K, 16K and 32K are also serial. Supplying three GPU
IDs retains the parallel method mode. The launcher shuts down only processes it
started and refuses to overwrite an output directory.

```bash
# GPU 5: 2 tasks per length and method, all methods serial
cd /home/zhuyuhan/project/bfcl-c2kv-ttft-eval-bcro-crossdataset
env PHASE=smoke GPUS=5 \
  bash bcro_eval/loca/run_loca.sh

# GPU 5: official 75 tasks per length and method; run only after smoke validation
env PHASE=formal GPUS=5 \
  bash bcro_eval/loca/run_loca.sh
```

Set `PORT_OFFSET` on one command to shift every server, proxy, and gateway port when a stale or shared listener occupies the defaults (for example, `PORT_OFFSET=2000`).

Raw official outputs remain under each method/length `loca/` directory.
`summary/summary.json` and `summary/summary.csv` report official average task
accuracy, Prefill/Server/System TTFT, Final Action Ready, measured history
compression, frozen-BCRO routing, detector triggers, recovery, and prediction
error. No online GP fitting is performed.
