#!/usr/bin/env python3
"""Dependency-light CPU contract tests for CommitKV and persistent recovery."""

from __future__ import annotations

import unittest

import torch

from c2kv_eval.portable import proxy as proxy_mod
from c2kv_eval.portable.arms import Arm, get_arm, history_kv_spec
from c2kv_eval.portable.backends.sglang import SglangBackend
from c2kv_eval.portable.request_recovery import (
    RequestRecoveryPlan,
    apply_history_recovery_to_arm,
)
from sglang.srt.mem_cache.commitkv import CommitKVConfig, CommitKVRuntimeState
from sglang.srt.mem_cache.history_kv_reference import (
    CommitKVServingState,
    ReferenceHistoryKVState,
    ReferenceLayerKV,
)
from sglang.srt.mem_cache.persistent_history_recovery import (
    PersistentRecoveryError,
    PersistentRecoveryPlan,
    union_reference_history_state,
)


def layer(positions, offset=0):
    positions = list(positions)
    key = torch.tensor(
        [[[position + offset] for position in positions]], dtype=torch.float32
    )
    return ReferenceLayerKV(
        key=key, value=key + 100,
        positions=torch.tensor([positions], dtype=torch.long),
    )


class CommitKVBridgeTests(unittest.TestCase):
    def test_arm_and_wire(self):
        arm = get_arm("commitkv")
        spec = history_kv_spec(arm)
        self.assertEqual(spec["target_tokens"], 2048)
        self.assertTrue(spec["persistent_session"])
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "current"},
        ]
        out, counts = proxy_mod._assemble(messages, arm)
        history = proxy_mod._history_kv_context(out, counts, arm)
        history["session_id"] = "session-a"
        payload = SglangBackend(lambda *args, **kwargs: None).prepare_chat(
            {"messages": out, "tools": []}, arm, None,
            context={"history_kv": history},
        )
        hint = payload["c2kv_kv_memory_hint"]
        self.assertEqual(payload["session_params"]["id"], "session-a")
        self.assertEqual(
            hint["history_kv_reference_config"]["method"], "commitkv"
        )
        self.assertEqual(len(hint["history_kv_event_messages"]), len(out))

    def test_commitkv_event_lifecycle_extends_without_relabeling_prior_events(self):
        state = CommitKVServingState(
            policy=CommitKVRuntimeState(
                CommitKVConfig(measurement_layer_id=0)
            ),
            target_tokens=32,
        )
        first = [
            {"message_index": 0, "role": "system", "phase": "others",
             "start": 0, "end": 4},
            {"message_index": 1, "role": "tool", "phase": "tool",
             "start": 4, "end": 20},
        ]
        state.configure_events(first)
        signature = state.event_signature
        state.configure_events(first + [
            {"message_index": 2, "role": "assistant", "phase": "act",
             "start": 20, "end": 28},
        ])
        self.assertEqual(state.event_signature[:2], signature)
        self.assertEqual(state.event_signature[-1][0], 2)

    def test_recovery_boundary_and_forbidden_fallback(self):
        arm = Arm(
            name="recover", compress_history=False,
            history_kv={
                "method": "h2o", "retention_ratio": .25,
                "backend": "physical_eviction", "persistent_session": True,
                "recovery_mode": "append", "recovery_window": 1,
                "recovery_start_doc": 1,
            },
        )
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "current"},
        ]
        out, counts = proxy_mod._assemble(messages, arm)
        context = proxy_mod._history_kv_context(out, counts, arm)
        self.assertEqual(context["recovery_start_message_count"], 3)
        self.assertEqual(context["recovery_end_message_count"], 5)
        plan = RequestRecoveryPlan(
            status="selected", operation="append", triggered=True,
            selector="first", selected_index=0, selected_out_index=0,
            selected_indices=(0,), selected_out_indices=(0,),
            placement="append_keep_ledger", candidate_count=1,
        )
        with self.assertRaisesRegex(RuntimeError, "CAPABILITY_UNAVAILABLE"):
            apply_history_recovery_to_arm(arm, plan)


class PersistentUnionTests(unittest.TestCase):
    def setUp(self):
        self.state = ReferenceHistoryKVState(
            method="commitkv",
            layers={0: layer((1, 5)), 1: layer((1, 5), 10)},
            expected_layer_ids=(0, 1),
        )
        self.repair = {0: layer((3, 5)), 1: layer((3, 5), 10)}

    @staticmethod
    def plan(version=7, positions=(3, 5), horizon=8):
        return PersistentRecoveryPlan(
            session_id="session-a", expected_state_version=version,
            observed_token_horizon=horizon,
            recovery_positions=tuple(positions), repair_key_hash="repair-key",
            method="commitkv",
        )

    def test_union_dedup_idempotency_and_positions(self):
        merged, receipt = union_reference_history_state(
            self.state, self.repair, self.plan(), current_state_version=7
        )
        self.assertEqual(merged.layers[0].positions.tolist(), [[1, 3, 5]])
        self.assertEqual(receipt.restored_raw_tokens, 1)
        self.assertEqual(receipt.duplicate_raw_tokens, 1)
        self.assertEqual(receipt.dropped_original_retained_tokens, 0)
        replayed, replay = union_reference_history_state(
            merged, self.repair,
            self.plan(version=receipt.state_version_after),
            current_state_version=receipt.state_version_after,
        )
        self.assertTrue(replay.idempotent_replay)
        self.assertTrue(replayed.layers[0].key.equal(merged.layers[0].key))

    def test_rollback_version_and_observation_guards(self):
        original = self.state.layers[0].key.clone()
        with self.assertRaises(PersistentRecoveryError):
            union_reference_history_state(
                self.state, self.repair, self.plan(version=6),
                current_state_version=7,
            )
        self.assertTrue(self.state.layers[0].key.equal(original))
        with self.assertRaisesRegex(PersistentRecoveryError, "unobserved"):
            self.plan(positions=(8,), horizon=8).validate()

    def test_missing_layer_rolls_back(self):
        with self.assertRaisesRegex(PersistentRecoveryError, "cover resident"):
            union_reference_history_state(
                self.state, {0: self.repair[0]}, self.plan(),
                current_state_version=7,
            )
        self.assertEqual(self.state.layers[1].positions.tolist(), [[1, 5]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
