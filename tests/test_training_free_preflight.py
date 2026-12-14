"""CPU-only checks of launch gating and isolated runtime imports."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class TrainingFreePreflightTests(unittest.TestCase):
    def preflight(self, arms):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-m", "c2kv_eval.portable.ops.prepare_racer_six_backends",
                 "--arms", arms, "--output-dir", directory],
                cwd=ROOT, capture_output=True, text=True, check=False,
            )
            report = Path(directory) / "audit.json"
            return result, json.loads(report.read_text()) if report.exists() else None

    def test_native_and_baseline_not_blocked_by_physical_recovery(self):
        result, report = self.preflight("full,c2kv_racer,streamingllm_r25")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(report["blocked_arms"], {})
        self.assertEqual(set(report["arms"]), {"full", "c2kv_racer", "streamingllm_r25"})

    def test_selected_physical_recovery_remains_blocked(self):
        result, report = self.preflight("streamingllm_r25_racer,h2o_r25_racer")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(set(report["blocked_arms"]), {"physical_backend_racer_recovery"})

    def test_invalid_arm_selection_rejected(self):
        for arms in ("", "full,full", "full,", "unknown"):
            with self.subTest(arms=arms):
                result, report = self.preflight(arms)
                self.assertNotEqual(result.returncode, 0)
                self.assertIsNone(report)

    def test_cpu_only_launcher_cannot_skip_capabilities(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, ROOT=str(ROOT), RESULT_ROOT=directory,
                       BFCL_PYTHON=sys.executable, SGLANG_PYTHON=sys.executable,
                       ARMS_CSV="h2o_r25_racer", PREFLIGHT_ONLY="1",
                       ALLOW_KNOWN_BLOCKERS="0", KEEP_SHELL="0",
                       CUDA_VISIBLE_DEVICES="")
            result = subprocess.run(
                ["bash", str(ROOT / "c2kv_eval/portable/ops/run_bcro_training_free_gpu7.sh")],
                cwd=ROOT, env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("preflight failed; no server was started", result.stdout)
            self.assertFalse((Path(directory) / "server.log").exists())
            self.assertFalse((Path(directory) / "toolchain.log").exists())
            report = json.loads((Path(directory) / "preflight.json").read_text())
            self.assertIn("physical_backend_racer_recovery", report["blocked_arms"])

    def test_racer_import_without_external_runtime_pythonpath(self):
        result = subprocess.run(
            [sys.executable, "-c", "import c2kv_eval.portable.racer"],
            cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES=""),
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
