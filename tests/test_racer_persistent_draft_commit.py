from types import SimpleNamespace

from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat


def _request(method=None):
    config = {} if method is None else {"method": method}
    return SimpleNamespace(
        c2kv_kv_memory_hint={"history_kv_reference_config": config}
    )


def test_physical_racer_draft_advances_only_canonical_ledger():
    for method in ("h2o", "snapkv_persistent", "pyramidkv", "streamingllm"):
        assert OpenAIServingChat._racer_draft_can_commit_canonical_ledger(
            _request(method)
        )


def test_exact_output_racer_draft_remains_speculative():
    for method in ("commitkv", "agentkv"):
        assert not OpenAIServingChat._racer_draft_can_commit_canonical_ledger(
            _request(method)
        )


def test_missing_reference_method_uses_canonical_only_contract():
    assert OpenAIServingChat._racer_draft_can_commit_canonical_ledger(_request())


def _serving():
    serving = object.__new__(OpenAIServingChat)
    serving._persistent_history_sessions = {}
    serving._persistent_history_generation_prefixes = {}
    serving._persistent_history_generation_bases = {}
    serving._persistent_history_computed_prefixes = {}
    serving._persistent_history_exact_output = {}
    serving._persistent_history_tool_segments = {}
    serving._persistent_history_tool_source_digests = {}
    return serving


def _adapted(method):
    return SimpleNamespace(
        _persistent_history_session_id="session",
        _persistent_history_canonical_prompt_ids=[1, 2, 3],
        _persistent_history_generation_prefix_ids=[],
        c2kv_kv_memory_hint={
            "history_kv_reference_config": {"method": method},
            "persistent_session_canonical_prompt_tokens": 3,
        },
    )


def test_physical_commit_does_not_persist_draft_output():
    serving = _serving()
    ret = [{"output_ids": [9, 10], "text": "draft", "meta_info": {}}]
    serving._commit_persistent_history_session(_adapted("h2o"), ret)
    assert serving._persistent_history_sessions["session"] == [1, 2, 3]
    assert serving._persistent_history_computed_prefixes["session"] == 3
    assert not serving._persistent_history_exact_output["session"]


def test_exact_output_commit_would_persist_output_and_is_not_draft_safe():
    serving = _serving()
    ret = [{
        "output_ids": [9, 10],
        "text": "draft",
        "meta_info": {
            "kv_memory_report": {"persistent_session_computed_logical_horizon": 3}
        },
    }]
    serving._commit_persistent_history_session(_adapted("commitkv"), ret)
    assert serving._persistent_history_sessions["session"] == [1, 2, 3, 9, 10]
    assert serving._persistent_history_exact_output["session"]
