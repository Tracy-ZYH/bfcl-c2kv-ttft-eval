"""Transactional raw-KV union for persistent history recovery.

This module contains no selector and performs no model forward.  It applies a
server-resolved raw evidence span to an already resident reference-attention
state while proving that every pre-existing KV row remains present.  Callers
must checkpoint/rollback the surrounding persistent session separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Sequence

import torch

from sglang.srt.mem_cache.history_kv_reference import (
    ReferenceHistoryKVState,
    ReferenceLayerKV,
)


class PersistentRecoveryError(RuntimeError):
    """The requested union cannot be proven state preserving."""


@dataclass(frozen=True)
class PersistentRecoveryPlan:
    session_id: str
    expected_state_version: int
    observed_token_horizon: int
    recovery_positions: tuple[int, ...]
    repair_key_hash: str
    method: str

    def validate(self) -> None:
        if not self.session_id or not self.repair_key_hash or not self.method:
            raise PersistentRecoveryError("session, method, and repair key are required")
        if self.expected_state_version < 0 or self.observed_token_horizon <= 0:
            raise PersistentRecoveryError("invalid session version or observed horizon")
        positions = tuple(int(item) for item in self.recovery_positions)
        if not positions or positions != tuple(sorted(set(positions))):
            raise PersistentRecoveryError("recovery positions must be non-empty and unique")
        if positions[0] < 0 or positions[-1] >= self.observed_token_horizon:
            raise PersistentRecoveryError("recovery includes unobserved/future evidence")


@dataclass(frozen=True)
class PersistentRecoveryReceipt:
    session_id: str
    state_version_before: int
    state_version_after: int
    retained_tokens_before: int
    retained_tokens_after: int
    restored_raw_tokens: int
    duplicate_raw_tokens: int
    alignment_extra_tokens: int
    dropped_original_retained_tokens: int
    recovery_target_coverage: float
    recovery_state_preserved: bool
    idempotent_replay: bool


def _rows_by_position(layer: ReferenceLayerKV) -> Dict[int, int]:
    first = layer.positions[0]
    if not torch.equal(layer.positions, first.unsqueeze(0).expand_as(layer.positions)):
        raise PersistentRecoveryError(
            "common-axis recovery cannot consume a headwise position layout"
        )
    return {int(position): index for index, position in enumerate(first.tolist())}


def union_reference_history_state(
    state: ReferenceHistoryKVState,
    repair_layers: Mapping[int, ReferenceLayerKV],
    plan: PersistentRecoveryPlan,
    *,
    current_state_version: int,
) -> tuple[ReferenceHistoryKVState, PersistentRecoveryReceipt]:
    """Return ``S_before union R`` without mutating ``state`` on failure.

    Existing rows win for duplicate canonical positions.  Missing raw rows are
    taken from the repair entry and sorted into canonical position order.  The
    function validates every layer before constructing the replacement state,
    which gives callers transactional rollback simply by retaining ``state``.
    """

    plan.validate()
    state.validate()
    if current_state_version != plan.expected_state_version:
        raise PersistentRecoveryError(
            "persistent recovery state version changed before commit"
        )
    if str(state.method).lower() != str(plan.method).lower():
        raise PersistentRecoveryError("recovery method does not match resident state")
    if set(repair_layers) != set(state.layers):
        raise PersistentRecoveryError("repair layers do not cover resident layers")

    target = set(plan.recovery_positions)
    staged: Dict[int, ReferenceLayerKV] = {}
    before_counts = []
    after_counts = []
    missing_counts = []
    for layer_id, resident in state.layers.items():
        resident.validate()
        repair = repair_layers[layer_id]
        repair.validate()
        resident_rows = _rows_by_position(resident)
        repair_rows = _rows_by_position(repair)
        if not target.issubset(repair_rows):
            raise PersistentRecoveryError(
                f"repair layer {layer_id} does not cover the selected evidence"
            )
        if resident.key.shape[0] != repair.key.shape[0] or resident.key.shape[2] != repair.key.shape[2]:
            raise PersistentRecoveryError("repair and resident KV head dimensions differ")
        if resident.key.dtype != repair.key.dtype or resident.key.device != repair.key.device:
            raise PersistentRecoveryError("repair and resident KV dtype/device differ")

        merged_positions = sorted(set(resident_rows).union(target))
        keys, values = [], []
        for position in merged_positions:
            source = resident if position in resident_rows else repair
            index = resident_rows.get(position, repair_rows.get(position))
            keys.append(source.key[:, index : index + 1, :])
            values.append(source.value[:, index : index + 1, :])
        positions = torch.tensor(
            merged_positions, dtype=torch.long, device=resident.positions.device
        ).unsqueeze(0).expand(resident.positions.shape[0], -1).clone()
        staged[layer_id] = ReferenceLayerKV(
            key=torch.cat(keys, dim=1),
            value=torch.cat(values, dim=1),
            positions=positions,
        )
        staged[layer_id].validate()
        before_counts.append(len(resident_rows))
        after_counts.append(len(merged_positions))
        missing_counts.append(len(target.difference(resident_rows)))

    if len(set(before_counts)) != 1 or len(set(after_counts)) != 1:
        raise PersistentRecoveryError("common-axis layer lengths diverged")
    if len(set(missing_counts)) != 1:
        raise PersistentRecoveryError("raw recovery coverage differs by layer")

    missing = missing_counts[0]
    next_state = ReferenceHistoryKVState(
        method=state.method,
        layers=staged,
        selection_metadata={
            **dict(state.selection_metadata),
            "recovery_semantics": "persistent_raw_union_v1",
            "repair_key_hash": plan.repair_key_hash,
            "recovery_positions": list(plan.recovery_positions),
            "recovery_state_version": current_state_version + (1 if missing else 0),
        },
        expected_layer_ids=state.expected_layer_ids,
    )
    next_state.validate()
    receipt = PersistentRecoveryReceipt(
        session_id=plan.session_id,
        state_version_before=current_state_version,
        state_version_after=current_state_version + (1 if missing else 0),
        retained_tokens_before=before_counts[0],
        retained_tokens_after=after_counts[0],
        restored_raw_tokens=missing,
        duplicate_raw_tokens=len(target) - missing,
        alignment_extra_tokens=0,
        dropped_original_retained_tokens=0,
        recovery_target_coverage=1.0,
        recovery_state_preserved=True,
        idempotent_replay=missing == 0,
    )
    return next_state, receipt


__all__ = [
    "PersistentRecoveryError",
    "PersistentRecoveryPlan",
    "PersistentRecoveryReceipt",
    "union_reference_history_state",
]
