from __future__ import annotations

from copy import deepcopy

import pytest

from c2kv_eval.portable import proxy as proxy_mod
from c2kv_eval.portable.arms import Arm, get_arm, history_kv_spec
from c2kv_eval.portable.backends.sglang import SglangBackend
from c2kv_eval.portable.request_recovery import (
    RequestRecoveryPlan,
    apply_history_recovery_to_arm,
)


def _messages():
    return [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "first query"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second query"},
        {"role": "assistant", "content": "second answer"},
        {"role": "user", "content": "current query"},
    ]


def test_commitkv_arm_is_fixed_budget_persistent_physical():
    arm = get_arm("commitkv")
    spec = history_kv_spec(arm)
    assert spec["method"] == "commitkv"
    assert spec["target_tokens"] == 2048
    assert spec["retention_ratio"] is None
    assert spec["backend"] == "physical_eviction"
    assert spec["persistent_session"] is True


@pytest.mark.parametrize(
    "history_kv",
    [
        {"method": "commitkv", "retention_ratio": .25},
        {"method": "commitkv", "target_tokens": 128,
         "backend": "repair_extract", "persistent_session": False},
    ],
)
def test_commitkv_rejects_non_lifecycle_configs(history_kv):
    with pytest.raises(ValueError):
        Arm(name="bad", compress_history=False, history_kv=history_kv).validate()


def test_commitkv_request_carries_reference_events_and_session():
    arm = get_arm("commitkv")
    messages = _messages()
    out, counts = proxy_mod._assemble(messages, arm)
    history = proxy_mod._history_kv_context(out, counts, arm)
    history["session_id"] = "session-1"
    backend = SglangBackend(lambda *args, **kwargs: None)
    payload = backend.prepare_chat(
        {"messages": deepcopy(out), "tools": []},
        arm,
        None,
        context={"conversation_id": "c", "history_kv": history},
    )
    hint = payload["c2kv_kv_memory_hint"]
    assert payload["session_params"]["id"] == "session-1"
    assert hint["persistent_history_session"]["enabled"] is True
    assert hint["history_kv_reference_config"] == {
        "method": "commitkv", "target_tokens": 2048, "commitkv": {}
    }
    assert len(hint["history_kv_event_messages"]) == len(payload["messages"])
    assert hint["history_kv_event_messages"][2]["phase"] == "act"
    assert hint["history_kv_eviction"]["method"] == "commitkv"


def test_recovery_doc_maps_to_contiguous_source_message_boundaries():
    arm = Arm(
        name="recover", compress_history=False,
        history_kv={
            "method": "streamingllm", "target_tokens": 16,
            "backend": "physical_eviction", "persistent_session": True,
            "recovery_mode": "append", "recovery_window": 1,
            "recovery_start_doc": 1,
        },
    )
    out, counts = proxy_mod._assemble(_messages(), arm)
    context = proxy_mod._history_kv_context(out, counts, arm)
    assert context["history_doc_source_indices"] == [[1, 2], [3, 4]]
    assert context["recovery_doc_indices"] == [1]
    assert context["recovery_start_message_count"] == 3
    assert context["recovery_end_message_count"] == 5


def test_physical_recovery_never_silently_downgrades_to_repair_extract():
    arm = Arm(
        name="physical", compress_history=False,
        history_kv={
            "method": "h2o", "retention_ratio": .25,
            "backend": "physical_eviction", "persistent_session": True,
        },
    )
    plan = RequestRecoveryPlan(
        status="selected", operation="append", triggered=True, selector="first",
        selected_index=0, selected_out_index=0, selected_indices=(0,),
        selected_out_indices=(0,), placement="append_keep_ledger",
        candidate_count=1,
    )
    with pytest.raises(RuntimeError, match="CAPABILITY_UNAVAILABLE"):
        apply_history_recovery_to_arm(arm, plan)
