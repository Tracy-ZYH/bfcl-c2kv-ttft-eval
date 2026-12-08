"""OpenAI-compatible frozen BCRO router for LOCA-bench."""
from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from urllib import error as urlerror
from urllib import request as urlrequest

from transformers import AutoTokenizer

from c2kv_eval.portable.bcro import BCROScheduler
from .contract import with_agent_system_prompt
from .features import extract_loca_features


def _sha(value) -> str:
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()


class State:
    scheduler = None
    tokenizer = None
    full_upstream = ""
    racer_upstream = ""
    request_log = ""
    lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        return

    def _send(self, status: int, body: bytes, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/").endswith("health"):
            self._send(200, b'{"status":"ok"}')
            return
        self._send(404, b'{"error":"not found"}')

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        started = time.perf_counter()
        try:
            payload = json.loads(raw)
            feature_payload = dict(payload)
            feature_payload["messages"] = with_agent_system_prompt(
                payload.get("messages") or []
            )
            route_started = time.perf_counter()
            features = extract_loca_features(feature_payload, State.tokenizer)
            decision = State.scheduler.route_observed(features)
            route_ms = (time.perf_counter() - route_started) * 1000.0
            target = State.racer_upstream if decision["compress"] else State.full_upstream
            first_user = next((
                message for message in payload.get("messages") or []
                if message.get("role") == "user"
            ), {})
            task_key = _sha({
                "first_user": first_user.get("content"),
                "tools": [
                    (tool.get("function") or {}).get("name")
                    for tool in payload.get("tools") or []
                ],
            })
            staged = dict(payload)
            staged["c2kv_eval_context"] = {
                "benchmark": "loca",
                "task_id": f"loca-{task_key[:24]}",
                "request_phase": "draft",
            }
            request = urlrequest.Request(
                f"{target.rstrip('/')}{self.path}",
                data=json.dumps(staged).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlrequest.urlopen(request, timeout=900) as response:
                body = response.read()
                status = response.status
                content_type = response.headers.get("Content-Type", "application/json")
            parsed = json.loads(body)
            proxy_meta = parsed.get("c2kv_proxy") or {}
            actual_server_ms = proxy_meta.get("server_ttft_ms")
            predicted_selected_ms = (
                decision.get("predicted_racer_ms")
                if decision["compress"] else decision.get("predicted_full_ms")
            )
            parsed["bcro_loca"] = {
                "selected_arm": decision["selected_arm"],
                "reason": decision["reason"],
                "features": features,
                "predicted_full_ms": decision.get("predicted_full_ms"),
                "predicted_racer_ms": decision.get("predicted_racer_ms"),
                "residual_std": decision.get("residual_std"),
                "utility_ms": decision.get("utility_ms"),
                "artifact_sha256": decision["artifact_sha256"],
            }
            body = json.dumps(parsed).encode("utf-8")
            row = {
                "status": "ok", "task_key": task_key,
                "selected_arm": decision["selected_arm"],
                "route_ms": route_ms,
                "gateway_wall_ms": (time.perf_counter() - started) * 1000.0,
                "actual_server_ttft_ms": actual_server_ms,
                "predicted_selected_ms": predicted_selected_ms,
                "prediction_error_ms": (
                    float(predicted_selected_ms) - float(actual_server_ms)
                    if predicted_selected_ms is not None
                    and actual_server_ms is not None else None
                ),
                **decision,
            }
            self._log(row)
            self._send(status, body, content_type)
        except urlerror.HTTPError as exc:
            body = exc.read()
            self._log({"status": "upstream_error", "code": exc.code,
                       "error": body.decode("utf-8", errors="replace")})
            self._send(exc.code, body)
        except Exception as exc:
            self._log({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
            self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"))

    @staticmethod
    def _log(row):
        if not State.request_log:
            return
        row = {"ts": time.time(), **row}
        with State.lock:
            with open(State.request_log, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--full-upstream", required=True)
    parser.add_argument("--racer-upstream", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--request-log", default="")
    args = parser.parse_args(argv)
    State.scheduler = BCROScheduler.from_path(args.artifact)
    State.tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=True, local_files_only=True,
    )
    State.full_upstream = args.full_upstream
    State.racer_upstream = args.racer_upstream
    State.request_log = args.request_log
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(
        f"LOCA BCRO gateway listening on {args.host}:{args.port}; "
        f"artifact={args.artifact}", flush=True,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
