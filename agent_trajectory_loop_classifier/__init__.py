"""Agent Trajectory Loop Classifier: exact span detection for agent loop and amnesia failure modes."""
from .core import (
    ClassifierConfig,
    FailureSpan,
    LoopClassifierError,
    TraceStep,
    TrajectoryClassificationReport,
    classify_trajectory,
)

__version__ = "0.1.0"
__all__ = [
    "ClassifierConfig",
    "FailureSpan",
    "LoopClassifierError",
    "TraceStep",
    "TrajectoryClassificationReport",
    "classify_trajectory",
]
