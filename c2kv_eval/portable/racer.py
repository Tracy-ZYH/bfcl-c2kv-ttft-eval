"""Frozen T02 Racer bridge; no training or backend-specific detector."""
from __future__ import annotations
import json, math, sys
from pathlib import Path
from typing import Any, Mapping, Sequence

_MONOREPO = Path(__file__).resolve().parents[2]
ARTIFACT = _MONOREPO / "runtime/artifacts/c1_risk.t02_v1.json"
_RUNTIME = _MONOREPO / "runtime"
_RUNTIME_PYTHON = _RUNTIME / "python"
for _root in (_RUNTIME_PYTHON, _RUNTIME):
    if str(_root) not in sys.path: sys.path.insert(0, str(_root))
from benchmarks.memory_runtime.recovery.selection import (
    _catalog_records,
    _lexical_score,
    _query_context,
    _sort_ranked,
)
from benchmarks.memory_runtime.recovery.set_models import C1RiskSelector

class RacerError(RuntimeError): pass

class FrozenT02Racer:
    threshold = 0.5
    artifact_path = str(ARTIFACT)
    def __init__(self, artifact: str | Path = ARTIFACT):
        self.artifact_path = str(Path(artifact).resolve())
        self.selector = C1RiskSelector(self.artifact_path, threshold=self.threshold)
        self.calls = 0
    def score(self, *, hidden: Any, logprobs: list[float], is_stop: bool, parse_ok: bool) -> dict[str, Any]:
        if not isinstance(hidden, list) or not hidden: raise RacerError("prompt-last hidden unavailable")
        vals = [float(x) for x in logprobs if x is not None and math.isfinite(float(x))]
        if not vals: raise RacerError("draft logprobs unavailable")
        context = {"prefill_hidden": hidden, "draft_logprobs": vals,
                   "is_stop": bool(is_stop), "parse_ok": bool(parse_ok),
                   "prefill_contract": self.selector.artifact["feature_contract"]["prefill_contract"]}
        result = self.selector.model.predict_risk(context)
        self.calls += 1
        if not result.available or result.score is None: raise RacerError(result.reason or "T02 score unavailable")
        return {"risk_score": float(result.score), "threshold": self.threshold,
                "triggered": float(result.score) > self.threshold,
                "detector_artifact": self.artifact_path, "detector_calls": 1}

def semantic_units(messages: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out=[]
    for i,m in enumerate(messages):
        if m.get("role") in {"user","assistant","tool"}:
            text=m.get("content") or ""
            if m.get("tool_calls"):
                text = "\n".join([
                    str(text),
                    json.dumps(m.get("tool_calls"), sort_keys=True,
                              ensure_ascii=False),
                ]).strip()
            if isinstance(text, str) and text:
                out.append({"unit_id": f"turn-{i}", "turn_id": i, "role": m.get("role"), "content": text, "original_token_span": None})
    return out


def rank_history_units(
    history_docs: Sequence[str],
    history_doc_source_indices: Sequence[Sequence[int]],
    messages: Sequence[Mapping[str, Any]],
    draft: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Rank existing history docs with the shared query-only lexical scorer."""
    if len(history_docs) != len(history_doc_source_indices):
        raise ValueError("history document/source-index lengths differ")
    goal = ""
    for message in reversed(messages):
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            goal = message["content"]
            break
    query = _query_context(
        goal,
        draft.get("content") if isinstance(draft.get("content"), str) else "",
        draft.get("tool_calls") or [],
    )
    units = [{
        "unit_id": f"history-doc-{index}",
        "text": str(text),
        "source_type": "event",
        "source_indices": list(source_indices),
        "metadata": {"doc_index": index},
    } for index, (text, source_indices) in enumerate(
        zip(history_docs, history_doc_source_indices, strict=True)
    )]
    rows = []
    for record in _catalog_records(units):
        score, components = _lexical_score(
            query["combined"], record, exact_anchors=query["exact_anchors"]
        )
        if score > 0:
            rows.append({
                "doc_index": int(record["metadata"]["doc_index"]),
                "unit_id": record["unit_id"],
                "score": float(score),
                "components": components,
                "source_recency": int(record.get("source_recency", 0)),
                "source_indices": list((record.get("unit") or {}).get("source_indices") or ()),
            })
    return _sort_ranked(rows)
