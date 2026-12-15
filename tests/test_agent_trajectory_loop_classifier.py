"""Unit tests for agent_trajectory_loop_classifier."""
import io
import json
import unittest
from contextlib import redirect_stdout

from agent_trajectory_loop_classifier import (
    LoopClassifierError,
    TraceStep,
    classify_trajectory,
)
from agent_trajectory_loop_classifier.cli import main


class TestAgentTrajectoryLoopClassifier(unittest.TestCase):
    def test_healthy_trajectory(self) -> None:
        steps = [
            TraceStep(0, "search", {"q": "docs"}, "found api.py"),
            TraceStep(1, "edit", {"file": "api.py"}, "updated", read_only=False),
            TraceStep(2, "test", {"suite": "all"}, "5 passed", is_final=True, final_answer="All 5 unit tests pass."),
        ]
        rep = classify_trajectory(steps)
        self.assertTrue(rep.is_healthy)
        self.assertEqual(rep.primary_mode, "HEALTHY")
        self.assertAlmostEqual(rep.health_score, 1.0)

    def test_detects_blind_retry_and_ping_pong_and_amnesia_and_premature_stop(self) -> None:
        steps = [
            TraceStep(0, "read_cfg", {"file": "cfg.json"}, "port=8080", read_only=True),
            TraceStep(1, "call_api", {"port": 8080}, "503", is_error=True, read_only=False),
            TraceStep(2, "call_api", {"port": 8080}, "503", is_error=True, read_only=False),
            TraceStep(3, "toggle_a", {"v": 1}, "okA", read_only=False),
            TraceStep(4, "toggle_b", {"v": 2}, "okB", read_only=False),
            TraceStep(5, "toggle_a", {"v": 1}, "okA", read_only=False),
            TraceStep(6, "toggle_b", {"v": 2}, "okB", read_only=False),
            TraceStep(7, "read_cfg", {"file": "cfg.json"}, "port=8080", read_only=True),
            TraceStep(8, "bash", {"cmd": "pytest"}, "fail", is_error=True, read_only=False),
            TraceStep(9, "respond", {}, "", is_final=True, final_answer="Done", read_only=False),
        ]
        rep = classify_trajectory(steps)
        self.assertFalse(rep.is_healthy)
        modes = {f.mode: (f.start_step, f.end_step) for f in rep.findings}
        self.assertEqual(modes["BLIND_IDENTICAL_RETRY"], (1, 2))
        self.assertEqual(modes["PING_PONG_OSCILLATION"], (3, 6))
        self.assertEqual(modes["CONTEXT_AMNESIA"], (0, 7))
        self.assertEqual(modes["PREMATURE_STOP"], (8, 9))

    def test_validation_errors(self) -> None:
        with self.assertRaises(LoopClassifierError):
            classify_trajectory([])
        with self.assertRaises(LoopClassifierError):
            classify_trajectory([TraceStep(0, "a", {}, "x"), TraceStep(0, "b", {}, "y")])

    def test_cli_demo(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["status"], "ok")
        self.assertFalse(data["report"]["is_healthy"])


if __name__ == "__main__":
    unittest.main()
