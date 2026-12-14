"""CPU contracts for Training-free BCRO routing and recovery fail-closed behavior."""
import unittest

from c2kv_eval.portable.arms import get_arm, history_kv_spec
from c2kv_eval.portable.racer import rank_history_units
from c2kv_eval.portable.request_recovery import (
    apply_history_recovery_to_arm,
    plan_request_recovery,
)


class TrainingFreeBcroContracts(unittest.TestCase):
    def test_query_aware_history_ranking_keeps_source_span(self):
        ranked = rank_history_units(
            [
                "Previous turn\n[User query]\nlist files in /tmp",
                "Previous turn\n[User query]\nbook a flight",
            ],
            [[0, 1], [2, 3]],
            [{"role": "user", "content": "list /tmp now"}],
            {
                "content": "",
                "tool_calls": [{
                    "function": {"name": "list_files", "arguments": {"path": "/tmp"}}
                }],
            },
        )
        self.assertEqual(ranked[0]["doc_index"], 0)
        self.assertEqual(ranked[0]["source_indices"], [0, 1])

    def test_training_free_recovery_stays_fail_closed(self):
        arm = get_arm("h2o_r25_racer")
        spec = history_kv_spec(arm)
        self.assertTrue(spec["persistent_session"])
        self.assertFalse(spec["state_preserving_recovery"])
        plan = plan_request_recovery(
            {"operation": "append", "triggered": True,
             "selector": "index", "target_index": 0, "window": 1},
            [{"out_index": 0, "content": "history"}],
        )
        with self.assertRaisesRegex(RuntimeError, "CAPABILITY_UNAVAILABLE"):
            apply_history_recovery_to_arm(arm, plan)


if __name__ == "__main__":
    unittest.main()
