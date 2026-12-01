"""Run prepared paper-matrix native cells on one Colab GPU (bench python, cwd repo root).

For each cell id in $CELLS: start the engine with the paper runner's own
server_command (only --max-running-requests is raised to $CONC), split the task
file into $CONC shards, run `benchmarks.paper.c1` per shard with its own proxy
port and output directory, and push each finished shard to Drive.
"""
import json, os, queue, signal, subprocess, sys, threading, time, urllib.request
from pathlib import Path

# Paths default to the Colab layout; RB_* override them on other machines.
REPO = Path(os.environ.get("RB_REPO", "/content/racer/c2kv-paper")); SRC = Path(os.environ.get("RB_SRC", "/content/racer/sglang-serving-v4"))
PREP = Path(os.environ.get("RB_PREP", "/content/out/prep")); L = Path(os.environ.get("RB_LOGS", "/content/logs"))
CELLS = [c for c in os.environ["CELLS"].split(",") if c]
CONC = int(os.environ.get("CONC", "4")); TAG = os.environ["TAG"]
TASKS = json.loads(Path(os.environ["TASKFILE"]).read_text())["task_ids"]
OUT = Path(os.environ.get("RB_OUT", "/content/out")) / TAG
sys.path.insert(0, str(REPO))
from benchmarks.paper.runner import server_command  # noqa: E402

config = json.loads((PREP / "config.resolved.json").read_text())
plan = {c["cell_id"]: c for c in json.loads((PREP / "commands.json").read_text())}
# A run is CELL or CELL@CONTROL; CONTROL names a JSON entry of $RACER_GATE_CONTROLS
# that is exported as RACER_GATE_CONTROL to that run's processes only.
CONTROLS = json.loads(os.environ.get("RACER_GATE_CONTROLS") or "{}")
missing = [c for c in CELLS if c.split("@")[0] not in plan or ("@" in c and c.split("@")[1] not in CONTROLS)]
if missing:
    sys.exit(f"unknown cells or controls: {missing}")


def st(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(L / "batch.log", "a") as f:
        f.write(line + "\n")
    (L / "batch.status").write_text(line + "\n")


def heartbeat():
    while True:
        done = len(list(OUT.glob("*/c*/native/task_shards/*/bfcl/official_summary.json")))
        (L / "batch.progress").write_text(f"{time.strftime('%H:%M:%S')} summaries={done}\n")
        time.sleep(60)


env = dict(os.environ)
env["PYTHONPATH"] = os.pathsep.join([str(SRC / "python"), str(REPO), env.get("PYTHONPATH", "")])
env["BENCH_BFCL_DIR"] = config["bfcl_dir"]
env["APPWORLD_ROOT"] = config["appworld_root"]
env["C2KV_PAPER_TELEMETRY"] = "1"
env["SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"] = "0"
CUDA_HOME = os.environ.get("RB_CUDA_HOME", "/usr/local/cuda")
env["CUDA_HOME"] = CUDA_HOME
env["HF_HUB_OFFLINE"] = "1"
env["PATH"] = str(Path(config["server_python"]).parent) + os.pathsep + CUDA_HOME + "/bin" + os.pathsep + env.get("PATH", "")
# PROBE=1: drift probe on every run; PROBE=ref: only on runs without a gate control.
PROBE = os.environ.get("PROBE", "0")
# PROBE_ENGINE=1: one extra engine (index CONC, same command as the cell) serves only the
# drift probes. A persistent-session KV backend holds its single-flight engine between
# turns, so a probe sent to that engine would queue behind the session. No long phase then.
NPROBE = 1 if os.environ.get("PROBE_ENGINE") == "1" else 0
# The paper serves each cell single-flight (--max-running-requests 1). We keep
# that and run CONC independent engines on the GPU, one per shard, splitting
# the static memory fraction and token pool between them.
# Several batches can share one machine: PORT_BASE / PROXY_BASE keep their ports apart.
PORT_BASE = int(os.environ.get("PORT_BASE", config["server_port"]))
PROXY_BASE = int(os.environ.get("PROXY_BASE", config["proxy_port"]))
ENGINE_PORTS = [PORT_BASE + 1000 * k for k in range(CONC + NPROBE)]
probe_lock = threading.Lock()
engines = {}
engine_base = {}
engine_lock = threading.Lock()
SHARE = None


def engine_command(cell, k):
    """The runner's command for this cell, single-flight, on engine k's port.
    The memory fraction is filled in at start time (see start_engine)."""
    global SHARE
    cmd = server_command(config, SRC, cell["arm"], cell["benchmark"])
    def setv(flag, value):
        cmd[cmd.index(flag) + 1] = str(value)
    # The probe engine takes the run engines' stateless probes concurrently.
    setv("--max-running-requests", CONC if k == CONC else 1)
    setv("--port", ENGINE_PORTS[k])
    # The C2KV pool is allocated on top of the static fraction, so the engines
    # together get MEMFRAC_TOTAL (default 0.6 of the GPU) rather than the paper's 0.8.
    n = CONC + NPROBE
    SHARE = float(os.environ.get("MEMFRAC_TOTAL") or (0.6 if n > 1 else cmd[cmd.index("--mem-fraction-static") + 1])) / n
    # On a 40 GB card the second engine would otherwise take the larger KV pool and
    # leave no room to restart the first one; short tasks fit in 16k tokens.
    cap = config["max_total_tokens"] // n
    if n > 1 and gpu_total_mib() < 60000:
        cap = min(cap, 16384)
    setv("--max-total-tokens", int(os.environ.get("MAXTOK_PER_ENGINE", cap)))
    return cmd


def big_engine_command(cell):
    """The paper's own single-engine command (memory fraction and token pool) on engine 0's port."""
    cmd = server_command(config, SRC, cell["arm"], cell["benchmark"])
    cmd[cmd.index("--max-running-requests") + 1] = "1"
    cmd[cmd.index("--port") + 1] = str(ENGINE_PORTS[0])
    return cmd


# nvidia-smi ignores CUDA_VISIBLE_DEVICES; GPU_INDEX names the physical card.
GPU_Q = ["-i", os.environ["GPU_INDEX"]] if os.environ.get("GPU_INDEX") else []


def gpu_total_mib():
    out = subprocess.run(["nvidia-smi", *GPU_Q, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return float(out.split()[0])


def gpu_used_fraction():
    out = subprocess.run(["nvidia-smi", *GPU_Q, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split(",")
    return float(out[0]) / float(out[1])


def stop_engine(k):
    e = engines.pop(k, None)
    engine_base.pop(k, None)
    if e is not None and e.poll() is None:
        os.killpg(e.pid, signal.SIGTERM)
        try:
            e.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(e.pid, signal.SIGKILL)


def stop_engines():
    for k in list(engines):
        stop_engine(k)


def engine_alive(k):
    e = engines.get(k)
    if e is None or e.poll() is not None:
        return False
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{ENGINE_PORTS[k]}/health", timeout=10)
        return True
    except Exception:
        return False


def start_engine(k, base, tag, fixed_fraction=False):
    """(Re)start engine k. SGLang budgets total*fraction minus memory already in use,
    so the fraction is the used share plus this engine's share. Starts are serialized:
    concurrent CUDA-graph capture can OOM. fixed_fraction keeps the command's own value."""
    with engine_lock:
        stop_engine(k)
        time.sleep(5)
        cmd = list(base)
        if not fixed_fraction:
            cmd[cmd.index("--mem-fraction-static") + 1] = str(round(min(0.95, gpu_used_fraction() + SHARE), 3))
        log = open(L / f"engine_{tag}_e{k}.log", "a")
        engines[k] = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        engine_base[k] = base
        for _ in range(120):
            time.sleep(10)
            if engines[k].poll() is not None:
                return False
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{ENGINE_PORTS[k]}/health", timeout=5)
                return True
            except Exception:
                pass
        return False


CHUNK = int(os.environ.get("CHUNK", "10"))
RCLONE_ENV = dict(os.environ, RCLONE_CONFIG="/content/rclone.conf")
REMOTE = f"gdrive:racer-rebuttal/results/{TAG}/"
# PUSH=none keeps archives in OUT (pulled off the machine separately) and resumes from them.
PUSH = os.environ.get("PUSH", "rclone")
if PUSH == "none":
    done_remote = {p.name for p in OUT.glob("*.tar.gz")}
else:
    done_remote = set(subprocess.run(["rclone", "lsf", REMOTE], env=RCLONE_ENV, capture_output=True, text=True).stdout.split())
st(f"{len(done_remote)} chunk archives already done")


def run_chunks(run_id, cell, control, k, todo, base, tag, deferred=None, fixed_fraction=False):
    """One engine's worker: run chunks from the shared queue; push each finished chunk.
    A dead engine (e.g. a scheduler exception) is restarted before the next chunk.
    With `deferred`, a failed chunk is handed to the single full-size engine phase:
    an input longer than a split engine's token pool is rejected, which leaves the
    RACER transaction unresolved and kills the scheduler."""
    while True:
        try:
            j, chunk, attempt = todo.get_nowait()
        except queue.Empty:
            return
        if not engine_alive(k):
            st(f"engine{k} not alive before {run_id} c{j:03d}; restarting")
            if not start_engine(k, base, tag, fixed_fraction):
                st(f"engine{k} restart failed; giving chunk c{j:03d} back")
                todo.put((j, chunk, attempt))
                return
        out = OUT / run_id / f"c{j:03d}"
        shard_env = dict(env, C2KV_PAPER_TELEMETRY_LOG=str(out.parent / f"native_engine_telemetry_c{j:03d}.jsonl"))
        shard_env.pop("RACER_GATE_CONTROL", None)
        if control:
            shard_env["RACER_GATE_CONTROL"] = json.dumps(CONTROLS[control], sort_keys=True)
        if PROBE == "1" or (PROBE == "ref" and not control):
            # Drift labels: a stateless full-context draft per decision, on this engine
            # or on the dedicated probe engine.
            if NPROBE:
                with probe_lock:
                    if not engine_alive(CONC):
                        st(f"probe engine not alive before {run_id} c{j:03d}; restarting")
                        if not start_engine(CONC, probe_base, tag + "_probe"):
                            st(f"probe engine restart failed; giving chunk c{j:03d} back")
                            todo.put((j, chunk, attempt))
                            return
            shard_env["RACER_DRIFT_PROBE_URL"] = f"http://127.0.0.1:{ENGINE_PORTS[CONC if NPROBE else k]}"
            shard_env["RACER_DRIFT_PROBE_TIMEOUT"] = "3600"
        if out.exists():
            subprocess.run(["rm", "-rf", str(out)])
        run = list(cell["command"])
        run[run.index("--out") + 1] = str(out)
        run[run.index("--proxy-port") + 1] = str(PROXY_BASE + 20 * (k + 1))
        run[run.index("--upstream") + 1] = f"http://127.0.0.1:{ENGINE_PORTS[k]}"
        run += ["--task-ids", ",".join(chunk)]
        with open(L / f"run_{run_id}_c{j:03d}.log", "w") as log:
            rc = subprocess.run(run, env=shard_env, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT).returncode
        # A chunk counts as done only when its c1 run exits 0; failed ones are kept
        # under another name for inspection and rerun on the next launch.
        tar = OUT / (f"{run_id}__c{j:03d}.tar.gz" if rc == 0 else f"{run_id}__c{j:03d}.failed{int(time.time())}.tgz")
        members = [f"{run_id}/c{j:03d}"] + ([f"{run_id}/gate_control.json"] if control else [])
        subprocess.run(["tar", "-czf", str(tar), "-C", str(OUT), *members], check=False)
        if PUSH != "none":
            subprocess.run(["rclone", "copy", str(tar), REMOTE], env=RCLONE_ENV, check=False)
        st(f"chunk {run_id} c{j:03d} engine{k} rc={rc}")
        if rc != 0 and deferred is not None:
            deferred.put((j, chunk, attempt))


# Chunks with inputs above 16-32k tokens (LC tasks 100-149): with split engines their
# requests are rejected, so they go straight to the full-size engine phase.
LONG = {int(x) for x in os.environ.get("LONG_CHUNKS", "10,11,12,13,14").split(",") if x} if not NPROBE else set()
probe_base = None


def run_long(run_id, cell, control, cell_id, deferred, n_chunks):
    """Run long and failed chunks one at a time on a single engine with the paper's
    own memory fraction and token pool; a failure here is final for this launch."""
    st(f"long phase {run_id}: {deferred.qsize()} of {n_chunks} chunks on one full-size engine")
    stop_engines()
    big = big_engine_command(cell)
    if not start_engine(0, big, cell_id + "_big", fixed_fraction=True):
        st(f"FAIL big engine {cell_id}"); stop_engines(); sys.exit(1)
    run_chunks(run_id, cell, control, 0, deferred, big, cell_id + "_big", None, True)
    if not deferred.empty():
        st(f"FAIL {run_id}: {deferred.qsize()} long chunks left after engine restarts failed"); stop_engines(); sys.exit(1)


threading.Thread(target=heartbeat, daemon=True).start()
for run_id in CELLS:
    cell_id, _, control = run_id.partition("@")
    cell = plan[cell_id]
    chunks = [TASKS[i:i + CHUNK] for i in range(0, len(TASKS), CHUNK)]
    todo = queue.Queue(); deferred = queue.Queue()
    for j, chunk in enumerate(chunks):
        if f"{run_id}__c{j:03d}.tar.gz" not in done_remote:
            (deferred if CONC > 1 and j in LONG else todo).put((j, chunk, 0))
    if todo.empty() and deferred.empty():
        st(f"skip {run_id} (all {len(chunks)} chunks on Drive)")
        continue
    (OUT / run_id).mkdir(parents=True, exist_ok=True)
    if control:
        (OUT / run_id / "gate_control.json").write_text(json.dumps(CONTROLS[control], sort_keys=True))
    if todo.empty():
        run_long(run_id, cell, control, cell_id, deferred, len(chunks))
        continue
    bases = [engine_command(cell, k) for k in range(CONC + NPROBE)]
    if NPROBE:
        probe_base = bases[CONC]
    for k in range(CONC + NPROBE):
        if engine_base.get(k) != bases[k] or not engine_alive(k):
            st(f"engine{k} start for {cell_id}")
            if not start_engine(k, bases[k], cell_id):
                st(f"FAIL engine{k} {cell_id}"); stop_engines(); sys.exit(1)
    (L / f"engine_cmd_{cell_id}.json").write_text(json.dumps(bases, indent=1))
    st(f"running {run_id} ({todo.qsize()} of {len(chunks)} chunks; {deferred.qsize()} long chunks later)")
    workers = [threading.Thread(target=run_chunks, args=(run_id, cell, control, k, todo, bases[k], cell_id,
                                                         deferred if CONC > 1 and not NPROBE else None)) for k in range(CONC)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    if not todo.empty():
        st(f"FAIL {run_id}: {todo.qsize()} chunks left after engine restarts failed"); stop_engines(); sys.exit(1)
    if not deferred.empty():
        run_long(run_id, cell, control, cell_id, deferred, len(chunks))
stop_engines()
st("DONE")
