"""CLI entrypoint for agent-trajectory-loop-classifier."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import LoopClassifierError, TraceStep, classify_trajectory


DEMO_STEPS = [
    {"step_index": 0, "tool_name": "read_file", "tool_args": {"path": "app.py"}, "observation": "def run(): pass", "read_only": True},
    {"step_index": 1, "tool_name": "run_tests", "tool_args": {"target": "all"}, "observation": "AssertionError", "is_error": True, "read_only": False},
    {"step_index": 2, "tool_name": "run_tests", "tool_args": {"target": "all"}, "observation": "AssertionError", "is_error": True, "read_only": False},
    {"step_index": 3, "tool_name": "read_file", "tool_args": {"path": "app.py"}, "observation": "def run(): pass", "read_only": True},
    {"step_index": 4, "tool_name": "finalize", "tool_args": {}, "observation": "done", "is_error": False, "is_final": True, "final_answer": "Fixed", "read_only": False},
]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent-trajectory-loop-classifier",
        description="Detect agent loop, ping-pong, amnesia, and premature-stop pathologies.",
    )
    parser.add_argument("--trace-json", default=None, help="Path to JSON list of trace step objects")
    parser.add_argument("--demo", action="store_true", help="Run built-in pathological trace demo")
    args = parser.parse_args(argv)

    raw = DEMO_STEPS
    if args.trace_json and not args.demo:
        raw = json.loads(Path(args.trace_json).read_text(encoding="utf-8"))

    try:
        steps = [TraceStep(**item) for item in raw]
        report = classify_trajectory(steps)
        print(json.dumps({"status": "ok", "report": report.to_dict()}, indent=2))
        return 0
    except (LoopClassifierError, TypeError, ValueError) as exc:
        print(json.dumps({"status": "error", "message": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
