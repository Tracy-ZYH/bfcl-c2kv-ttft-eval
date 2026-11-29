from __future__ import annotations

import pytest
import torch

from sglang.srt.mem_cache.history_kv_reference import (
    ReferenceHistoryKVState,
    ReferenceLayerKV,
)
from sglang.srt.mem_cache.persistent_history_recovery import (
    PersistentRecoveryError,
    PersistentRecoveryPlan,
    union_reference_history_state,
)


def _layer(positions, offset=0):
    positions = list(positions)
    key = torch.tensor(
        [[[position + offset] for position in positions]], dtype=torch.float32
    )
    value = key + 100
    pos = torch.tensor([positions], dtype=torch.long)
    return ReferenceLayerKV(key=key, value=value, positions=pos)


def _state(positions=(1, 5), method="commitkv"):
    return ReferenceHistoryKVState(
        method=method,
        layers={0: _layer(positions), 1: _layer(positions, 10)},
        expected_layer_ids=(0, 1),
        selection_metadata={"original": True},
    )


def _plan(positions=(3, 5), version=7, horizon=8):
    return PersistentRecoveryPlan(
        session_id="session-a",
        expected_state_version=version,
        observed_token_horizon=horizon,
        recovery_positions=tuple(positions),
        repair_key_hash="repair-key",
        method="commitkv",
    )


def test_union_preserves_resident_rows_and_deduplicates_recovery():
    resident = _state()
    repaired, receipt = union_reference_history_state(
        resident,
        {0: _layer((3, 5)), 1: _layer((3, 5), 10)},
        _plan(),
        current_state_version=7,
    )
    assert repaired.layers[0].positions.tolist() == [[1, 3, 5]]
    assert repaired.layers[0].key[:, [0, 2], :].equal(
        resident.layers[0].key
    )
    assert receipt.restored_raw_tokens == 1
    assert receipt.duplicate_raw_tokens == 1
    assert receipt.dropped_original_retained_tokens == 0
    assert receipt.recovery_target_coverage == 1.0
    assert receipt.recovery_state_preserved is True


def test_repeated_union_is_idempotent():
    repair = {0: _layer((3, 5)), 1: _layer((3, 5), 10)}
    first, receipt = union_reference_history_state(
        _state(), repair, _plan(), current_state_version=7
    )
    second, replay = union_reference_history_state(
        first, repair, _plan(version=receipt.state_version_after),
        current_state_version=receipt.state_version_after,
    )
    assert replay.idempotent_replay is True
    assert replay.restored_raw_tokens == 0
    assert second.layers[0].positions.equal(first.layers[0].positions)


def test_version_failure_leaves_original_state_unchanged():
    resident = _state()
    original = resident.layers[0].key.clone()
    with pytest.raises(PersistentRecoveryError, match="version changed"):
        union_reference_history_state(
            resident,
            {0: _layer((3, 5)), 1: _layer((3, 5), 10)},
            _plan(version=6),
            current_state_version=7,
        )
    assert resident.layers[0].key.equal(original)
    assert resident.layers[0].positions.tolist() == [[1, 5]]


def test_future_or_unobserved_evidence_is_rejected():
    with pytest.raises(PersistentRecoveryError, match="unobserved"):
        _plan(positions=(8,), horizon=8).validate()


def test_missing_layer_coverage_rolls_back():
    resident = _state()
    with pytest.raises(PersistentRecoveryError, match="cover resident layers"):
        union_reference_history_state(
            resident, {0: _layer((3, 5))}, _plan(), current_state_version=7
        )
    assert resident.layers[1].positions.tolist() == [[1, 5]]


def test_headwise_layout_is_not_mislabeled_common_axis_recovery():
    resident = _state()
    bad = _layer((3, 5))
    bad.positions = torch.tensor([[3, 5], [3, 6]], dtype=torch.long)
    bad.key = bad.key.expand(2, -1, -1).clone()
    bad.value = bad.value.expand(2, -1, -1).clone()
    with pytest.raises(PersistentRecoveryError, match="headwise"):
        union_reference_history_state(
            resident, {0: bad, 1: _layer((3, 5), 10)},
            _plan(), current_state_version=7
        )
