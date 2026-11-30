import json
from pathlib import Path

import pytest

from c2kv_eval.paper_b256.reference import groups, reference, table
from c2kv_eval.paper_b256.run import full_scores


def test_frozen_cohorts_and_full_denominator():
    rows = table()
    assert (rows["base"]["tasks"], rows["base"]["full"]) == (200, 78)
    assert (rows["long_context"]["tasks"], rows["long_context"]["full"]) == (200, 65)
    assert round(rows["long_context"]["effective_compression"], 2) == 21.45
    assert sum(pair["racer"] - pair["only"] for pair in rows["long_context"]["backends"].values()) == 55


def test_recorded_only_cell_is_selected_per_task():
    split = "long_context"
    backend = "streamingllm"
    all_groups = groups(split, backend, "only")
    assert {name: len(pairs) for name, pairs in all_groups.items()} == {
        "racer_streamingllm_off_b256": 38, "racer_v2_streamingllm_bare_b256": 162,
    }
    tasks = [pairs[0][0] for pairs in all_groups.values()]
    assert groups(split, backend, "only", tasks) == {k: v[:1] for k, v in all_groups.items()}
    with pytest.raises(ValueError):
        groups(split, backend, "only", [tasks[0], tasks[0]])
    with pytest.raises(ValueError):
        groups("base", backend, "only", tasks)
    _, refs = reference(split)
    assert refs["multi_turn_long_context_144", "pyramidkv"]["racer_status"] == "harness_failure"


def test_full_uses_the_official_error_rows(tmp_path: Path):
    scores = tmp_path / "score/c2kv-full/multi_turn"
    scores.mkdir(parents=True)
    f = scores / "BFCL_v4_multi_turn_base_score.json"
    tasks = ["multi_turn_base_0", "multi_turn_base_1"]
    f.write_text(json.dumps({"total_count": 2, "correct_count": 1}) + "\n" +
                 json.dumps({"id": tasks[1]}) + "\n")
    assert full_scores(tmp_path, "multi_turn_base", tasks) == {
        tasks[0]: (1, "completed"), tasks[1]: (0, "completed"),
    }
    with pytest.raises(ValueError, match="coverage mismatch"):
        full_scores(tmp_path, "multi_turn_base", [tasks[0]])


def test_november_comparison_reads_fresh_official_scores(tmp_path):
    from c2kv_eval.paper_b256.rebuttal import compare, selection

    row, = selection("commitkv", "racer", ["multi_turn_long_context_0"])
    out = tmp_path / "run"
    result_dir = out / row["runtime"] / "generated" / ("bfcl_long_context__" + row["cell"]) / "c000/native"
    result_dir.mkdir(parents=True)
    (out / "selection.json").write_text(json.dumps({
        "profile": "rebuttal-a100", "backend": row["backend"], "mode": row["mode"], "tasks": [row["task_id"]],
    }))
    (result_dir / "result.json").write_text(json.dumps({"status": "completed", "tasks": [{
        "task_id": row["task_id"], "status": "completed", "unified_metrics": {"official_score": 1 - int(row["score"])},
    }]}))
    assert compare([out], complete=False)["totals"]["racer"]["mismatches"] == 1
    with pytest.raises(ValueError, match="incomplete supplement"):
        compare([out], complete=True)
    with pytest.raises(ValueError, match="duplicated"):
        compare([out, out], complete=False)
