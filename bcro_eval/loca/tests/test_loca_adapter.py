from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bcro_eval.loca.contract import with_agent_system_prompt
from bcro_eval.loca.features import extract_loca_features, split_loca_messages
from bcro_eval.loca.validate_run import validate
from bcro_eval.loca.portable_proxy import (
    _apply_semantic_budget,
    _deterministic_post_json,
    _loca_assemble,
    _loca_semantic_units,
)


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tools=None, **_kwargs):
        size = sum(len(str(message.get("content") or "").split()) + 1
                   for message in messages)
        if tools:
            size += sum(len(str(tool).split()) + 1 for tool in tools)
        return list(range(size))

    def encode(self, text, **_kwargs):
        return list(range(len(str(text).split())))


class Arm:
    compress_history = True


MESSAGES = [
    {"role": "system", "content": "system"},
    {"role": "user", "content": "long generated environment and task"},
    {"role": "assistant", "content": "inspect item alpha"},
    {"role": "tool", "content": "item alpha id A-17"},
    {"role": "assistant", "content": "continue"},
    {"role": "tool", "content": "latest visible observation"},
]


class LocaAdapterTest(unittest.TestCase):
    def test_runner_uses_loca_environment_for_mcp_children(self):
        runner = Path(__file__).parents[1] / "run_loca.sh"
        text = runner.read_text(encoding="utf-8")
        self.assertIn(
            'env PATH="$(dirname "${LOCA_PYTHON}"):${PATH}"', text
        )
        self.assertIn("RUN_WALL_TIMEOUT=1800", text)
        self.assertIn("setsid timeout --foreground", text)
        self.assertIn('LOCA_PID="$!"', text)
        self.assertIn("PORT_OFFSET", text)
        self.assertIn('LOCA_LOCAL_HTTP_TIMEOUT="${TASK_TIMEOUT}"', text)

    def test_local_model_http_timeout_only_changes_local_chat(self):
        import requests
        from bcro_eval.loca.compat import sitecustomize

        captured = []
        def fake_post(url, *args, **kwargs):
            captured.append((url, kwargs.get("timeout")))
            return object()

        with patch.dict(
            "os.environ", {"LOCA_LOCAL_HTTP_TIMEOUT": "900"}
        ), patch.object(requests, "post", side_effect=fake_post):
            sitecustomize._patch_local_model_http_timeout()
            requests.post(
                "http://127.0.0.1:39440/v1/chat/completions", timeout=60
            )
            requests.post("http://127.0.0.1:39440/health", timeout=60)
            requests.post(
                "https://example.com/v1/chat/completions", timeout=60
            )

        self.assertEqual(
            [timeout for _url, timeout in captured], [900.0, 60, 60]
        )

    def test_fastmcp_overlay_is_present(self):
        overlay = Path(__file__).parents[1] / "compat" / "sitecustomize.py"
        text = overlay.read_text(encoding="utf-8")
        self.assertIn('"log_file" in inspect.signature(original).parameters', text)
        self.assertIn("class CompatibleStdioTransport", text)

    def test_run_validation_rejects_official_task_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "results.json"
            requests = root / "proxy.jsonl"
            results.write_text(json.dumps({
                "metadata": {"total_tasks": 2},
                "summary": {"total_success": 0, "total_error": 2},
            }), encoding="utf-8")
            requests.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "task execution failed"):
                validate(results, [requests])

    def test_run_validation_accepts_completed_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "results.json"
            requests = root / "proxy.jsonl"
            results.write_text(json.dumps({
                "metadata": {"total_tasks": 2},
                "summary": {"total_success": 2, "total_error": 0},
            }), encoding="utf-8")
            requests.write_text('{"status":"ok"}\n', encoding="utf-8")
            self.assertEqual(validate(results, [requests])["requests"], 1)
            with self.assertRaisesRegex(RuntimeError, "made no tool calls"):
                validate(results, [requests], require_tool_calls=True)

    def test_run_validation_requires_claim_done_per_official_task(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "results.json"
            requests = root / "proxy.jsonl"
            trajectories = root / "all_trajectories.json"
            results.write_text(json.dumps({
                "metadata": {"total_tasks": 2},
                "summary": {
                    "total_success": 2, "total_error": 0,
                    "avg_tool_calls": 1.0,
                },
            }), encoding="utf-8")
            # Proxy conv_id intentionally shifts after each first request.
            request_rows = (
                {"status": "ok", "conv_id": "initial-a",
                 "native_tool_names": ["canvas_list"]},
                {"status": "ok", "conv_id": "later-a",
                 "native_tool_names": []},
                {"status": "ok", "conv_id": "initial-b",
                 "native_tool_names": ["canvas_list"]},
                {"status": "ok", "conv_id": "later-b",
                 "native_tool_names": []},
            )
            requests.write_text(
                "\n".join(json.dumps(row) for row in request_rows) + "\n",
                encoding="utf-8",
            )
            payload = {
                "task-a": {"state0": {"messages": [
                    {"role": "assistant", "tool_calls": [{
                        "function": {"name": "claim_done_claim_done"},
                    }]},
                ]}},
                "task-b": {"state0": {"messages": [
                    {"role": "assistant", "tool_calls": [{
                        "function": {"name": "canvas_list"},
                    }]},
                ]}},
            }
            trajectories.write_text(
                json.dumps(payload), encoding="utf-8"
            )
            with self.assertRaisesRegex(RuntimeError, "without claim_done"):
                validate(
                    results, [requests], require_tool_calls=True,
                    require_completion_tool=True,
                )

            payload["task-b"]["state0"]["messages"].append({
                "role": "assistant",
                "tool_calls": [{
                    "function": {"name": "claim_done_claim_done"},
                }],
            })
            trajectories.write_text(
                json.dumps(payload), encoding="utf-8"
            )
            counts = validate(
                results, [requests], require_tool_calls=True,
                require_completion_tool=True,
            )
            self.assertEqual(counts["completion_calls"], 2)

    def test_agent_system_prompt_is_method_neutral_and_idempotent(self):
        messages = [{"role": "user", "content": "task"}]
        once = with_agent_system_prompt(messages)
        twice = with_agent_system_prompt(once)
        self.assertEqual(once, twice)
        self.assertEqual(once[0]["role"], "system")
        self.assertNotIn("Canvas", once[0]["content"])
        self.assertIn("claim_done", once[0]["content"])
        self.assertIn("claim_done_claim_done", once[0]["content"])

    def test_initial_environment_is_scaffold_not_history(self):
        scaffold, history, current = split_loca_messages(MESSAGES)
        self.assertEqual([m["role"] for m in scaffold], ["system", "user"])
        self.assertEqual([m["role"] for m in history],
                         ["assistant", "tool", "assistant"])
        self.assertEqual(current[-1]["content"], "latest visible observation")
        units = _loca_semantic_units(MESSAGES)
        self.assertNotIn("long generated environment", " ".join(
            unit["content"] for unit in units))

    def test_observable_features_exclude_environment_from_history(self):
        features = extract_loca_features(
            {"messages": MESSAGES, "tools": [{"type": "function", "function": {
                "name": "lookup", "description": "lookup item",
                "parameters": {"type": "object", "properties": {
                    "item_id": {"type": "string"}}},
            }}]}, FakeTokenizer())
        self.assertGreater(features["L_total"], features["L_hist"])
        self.assertEqual(features["loca_scaffold_messages"], 2.0)
        self.assertEqual(features["loca_history_messages"], 3.0)

    def test_semantic_budget_keeps_first_and_recent_complete_units(self):
        out = [{"content": str(index)} for index in range(5)]
        records = [
            {"out_index": index, "record": {
                "gist_len": size, "original_seq_len": size * 8}}
            for index, size in enumerate((100, 100, 100, 40))
        ]
        filtered, counts = _apply_semantic_budget(out, {
            "compressed_records": records, "current_start_out_index": 4,
            "dropped_docs": 0,
        })
        self.assertEqual([row["content"] for row in filtered], ["0", "2", "3", "4"])
        self.assertEqual(counts["actual_history_tokens"], 240)
        self.assertEqual(counts["requested_history_budget"], 256)
        self.assertLessEqual(counts["gist_tokens"], 256)

    def test_no_history_racer_uses_unmodified_full_path(self):
        initial = [{"role": "user", "content": "task"}]
        def fake_assemble(staged, _arm, _timeout):
            self.assertEqual(staged, initial)
            return staged, {"compressed_records": []}
        with patch("bcro_eval.loca.portable_proxy._ORIGINAL_ASSEMBLE",
                   side_effect=fake_assemble):
            out, _counts = _loca_assemble(initial, Arm())
        self.assertEqual(out, initial)


    def test_assemble_restores_initial_user_exactly(self):
        def fake_assemble(staged, _arm, _timeout):
            self.assertEqual(staged[1]["role"], "system")
            return [dict(message) for message in staged], {
                "system_raw": 2, "compressed_records": [],
                "current_start_out_index": len(staged),
            }
        with patch("bcro_eval.loca.portable_proxy._ORIGINAL_ASSEMBLE",
                   side_effect=fake_assemble):
            out, counts = _loca_assemble(MESSAGES, Arm())
        self.assertEqual(out[1], MESSAGES[1])
        self.assertEqual(counts["loca_environment_raw"], 1)

    def test_sampling_is_deterministic_for_all_methods(self):
        captured = {}
        def fake_post(path, payload, timeout, *args, **kwargs):
            captured.update(payload)
            return {"ok": True}
        with patch("bcro_eval.loca.portable_proxy._ORIGINAL_POST_JSON",
                   side_effect=fake_post):
            _deterministic_post_json(
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "task"}],
                 "tools": [{"type": "function"}],
                 "temperature": 1, "top_p": 0.7}, 10)
        self.assertEqual(captured["temperature"], 0.0)
        self.assertEqual(captured["top_p"], 1.0)
        self.assertEqual(captured["seed"], 0)
        self.assertEqual(captured["messages"][0]["role"], "system")
        self.assertEqual(captured["messages"][1]["content"], "task")
        self.assertEqual(captured["tool_choice"], "required")
        self.assertTrue(captured["c2kv_eval_context"]["loca_initial_decision"])
        self.assertTrue(captured["c2kv_eval_context"]["loca_tool_choice_forced"])
        self.assertEqual(
            len(captured["c2kv_eval_context"]["loca_agent_system_prompt_sha256"]), 64
        )

    def test_later_decision_uses_auto_tool_choice(self):
        captured = {}
        def fake_post(path, payload, timeout, *args, **kwargs):
            captured.update(payload)
            return {"ok": True}
        with patch("bcro_eval.loca.portable_proxy._ORIGINAL_POST_JSON",
                   side_effect=fake_post):
            _deterministic_post_json(
                "/v1/chat/completions",
                {"messages": [
                    {"role": "user", "content": "task"},
                    {"role": "assistant", "content": None,
                     "tool_calls": [{"id": "1"}]},
                    {"role": "tool", "content": "result",
                     "tool_call_id": "1"},
                ], "tools": [{"type": "function"}]}, 10)
        self.assertEqual(captured["tool_choice"], "auto")
        self.assertFalse(captured["c2kv_eval_context"]["loca_initial_decision"])
        self.assertFalse(captured["c2kv_eval_context"]["loca_tool_choice_forced"])


    def test_later_plain_stop_retries_once_with_completion_tool(self):
        calls = []
        responses = iter([
            {"choices": [{"finish_reason": "stop", "message": {
                "content": "done", "tool_calls": []}}]},
            {"choices": [{"finish_reason": "tool_calls", "message": {
                "tool_calls": [{"function": {
                    "name": "claim_done_claim_done",
                    "arguments": "{}",
                }}]}}]},
        ])

        def fake_post(path, payload, timeout, *args, **kwargs):
            calls.append(payload)
            return next(responses)

        with patch("bcro_eval.loca.portable_proxy._ORIGINAL_POST_JSON",
                   side_effect=fake_post):
            result = _deterministic_post_json(
                "/v1/chat/completions", {
                    "messages": [
                        {"role": "user", "content": "task"},
                        {"role": "tool", "content": "observed"},
                    ],
                    "tools": [{"type": "function", "function": {
                        "name": "claim_done_claim_done",
                    }}],
                }, 10)

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["tool_choice"], "auto")
        self.assertEqual(calls[1]["tool_choice"], {
            "type": "function",
            "function": {"name": "claim_done_claim_done"},
        })
        self.assertTrue(
            calls[1]["c2kv_eval_context"]["loca_completion_retry"]
        )
        self.assertEqual(
            result["choices"][0]["message"]["tool_calls"][0]
            ["function"]["name"],
            "claim_done_claim_done",
        )

    def test_later_length_retries_once_with_completion_tool(self):
        calls = []
        responses = iter([
            {"choices": [{"finish_reason": "length", "message": {
                "content": "Action: " * 100, "tool_calls": []}}]},
            {"choices": [{"finish_reason": "tool_calls", "message": {
                "tool_calls": [{"function": {
                    "name": "claim_done_claim_done",
                    "arguments": "{}",
                }}]}}]},
        ])

        with patch(
            "bcro_eval.loca.portable_proxy._ORIGINAL_POST_JSON",
            side_effect=lambda _p, payload, _t, *a, **k:
                calls.append(payload) or next(responses),
        ):
            _deterministic_post_json(
                "/v1/chat/completions", {
                    "messages": [
                        {"role": "user", "content": "task"},
                        {"role": "tool", "content": "observed"},
                    ],
                    "tools": [{"type": "function", "function": {
                        "name": "claim_done_claim_done",
                    }}],
                }, 10)
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            calls[1]["c2kv_eval_context"]["loca_completion_retry_reason"],
            "length",
        )

    def test_native_tool_call_does_not_retry_completion(self):
        calls = []
        response = {"choices": [{
            "finish_reason": "tool_calls",
            "message": {"tool_calls": [{"function": {
                "name": "canvas_list", "arguments": "{}",
            }}]},
        }]}
        with patch(
            "bcro_eval.loca.portable_proxy._ORIGINAL_POST_JSON",
            side_effect=lambda _p, payload, _t, *a, **k:
                calls.append(payload) or response,
        ):
            result = _deterministic_post_json(
                "/v1/chat/completions", {
                    "messages": [
                        {"role": "user", "content": "task"},
                        {"role": "tool", "content": "observed"},
                    ],
                    "tools": [{"type": "function", "function": {
                        "name": "claim_done_claim_done",
                    }}],
                }, 10)
        self.assertIs(result, response)
        self.assertEqual(len(calls), 1)

    def test_initial_plain_stop_does_not_retry_completion(self):
        calls = []
        response = {"choices": [{
            "finish_reason": "stop", "message": {"content": "done"},
        }]}
        with patch(
            "bcro_eval.loca.portable_proxy._ORIGINAL_POST_JSON",
            side_effect=lambda _p, payload, _t, *a, **k:
                calls.append(payload) or response,
        ):
            _deterministic_post_json(
                "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "task"}],
                    "tools": [{"type": "function", "function": {
                        "name": "claim_done_claim_done",
                    }}],
                }, 10)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
