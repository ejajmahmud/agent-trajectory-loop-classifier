"""Core deterministic failure-mode classifier for multi-step agent tool-use trajectories."""
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


class LoopClassifierError(ValueError):
    """Raised when trace step inputs or classifier thresholds are invalid."""


@dataclass(frozen=True)
class TraceStep:
    """Single step in an agent execution trace."""

    step_index: int
    tool_name: str
    tool_args: Any
    observation: str
    is_error: bool = False
    is_final: bool = False
    final_answer: str = ""
    read_only: bool = True

    def __post_init__(self) -> None:
        if self.step_index < 0:
            raise LoopClassifierError("step_index must be >= 0.")


@dataclass(frozen=True)
class ClassifierConfig:
    """Thresholds controlling pathological loop and amnesia detection."""

    min_identical_retry_run: int = 2
    min_ping_pong_cycles: int = 2
    max_ping_pong_period: int = 4
    amnesia_min_gap_steps: int = 2

    def __post_init__(self) -> None:
        if self.min_identical_retry_run < 2:
            raise LoopClassifierError("min_identical_retry_run must be >= 2.")
        if self.min_ping_pong_cycles < 2 or self.max_ping_pong_period < 2:
            raise LoopClassifierError("ping-pong parameters must be >= 2.")
        if self.amnesia_min_gap_steps < 1:
            raise LoopClassifierError("amnesia_min_gap_steps must be >= 1.")


@dataclass(frozen=True)
class FailureSpan:
    """Detected failure mode annotated with exact inclusive step span [start_step, end_step]."""

    mode: str
    start_step: int
    end_step: int
    severity: str
    confidence: float
    evidence: str
    remediation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "start_step": self.start_step,
            "end_step": self.end_step,
            "severity": self.severity,
            "confidence": round(self.confidence, 4),
            "evidence": self.evidence,
            "remediation": self.remediation,
        }


@dataclass(frozen=True)
class TrajectoryClassificationReport:
    """Full trajectory classification summary with offending spans and health score."""

    total_steps: int
    is_healthy: bool
    health_score: float
    primary_mode: str
    mode_counts: Dict[str, int]
    findings: Tuple[FailureSpan, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "is_healthy": self.is_healthy,
            "health_score": round(self.health_score, 4),
            "primary_mode": self.primary_mode,
            "mode_counts": dict(self.mode_counts),
            "findings": [f.to_dict() for f in self.findings],
        }


def _canonical_call_signature(step: TraceStep) -> str:
    try:
        serialized = json.dumps(step.tool_args, sort_keys=True, separators=(",", ":"), default=str)
    except TypeError:
        serialized = str(step.tool_args)
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]
    return f"{step.tool_name}:{digest}"


def _obs_fingerprint(observation: str) -> str:
    normalized = " ".join((observation or "").strip().lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _detect_blind_identical_retries(
    steps: Sequence[TraceStep],
    sigs: Sequence[str],
    obs_hashes: Sequence[str],
    cfg: ClassifierConfig,
) -> List[FailureSpan]:
    findings: List[FailureSpan] = []
    n = len(steps)
    i = 0
    while i < n:
        if not steps[i].tool_name:
            i += 1
            continue
        j = i + 1
        while j < n and sigs[j] == sigs[i]:
            j += 1
        run_len = j - i
        if run_len >= cfg.min_identical_retry_run:
            # Check if observations are identical or errors persisted
            obs_unique = len(set(obs_hashes[i:j]))
            err_count = sum(1 for s in steps[i:j] if s.is_error)
            if obs_unique == 1 or err_count >= 2:
                conf = min(0.99, 0.72 + 0.08 * (run_len - cfg.min_identical_retry_run) + (0.1 if err_count else 0.0))
                findings.append(
                    FailureSpan(
                        mode="BLIND_IDENTICAL_RETRY",
                        start_step=steps[i].step_index,
                        end_step=steps[j - 1].step_index,
                        severity="high" if err_count or run_len >= 3 else "medium",
                        confidence=conf,
                        evidence=(
                            f"Tool '{steps[i].tool_name}' invoked {run_len} consecutive times "
                            f"with identical args (errors={err_count}, unique_obs={obs_unique})."
                        ),
                        remediation="Mutate parameters, inspect error diagnostics, or switch tool after 1 retry.",
                    )
                )
        i = j
    return findings


def _detect_ping_pong_oscillation(
    steps: Sequence[TraceStep],
    sigs: Sequence[str],
    cfg: ClassifierConfig,
) -> List[FailureSpan]:
    findings: List[FailureSpan] = []
    n = len(steps)
    occupied: List[Tuple[int, int]] = []

    for period in range(2, cfg.max_ping_pong_period + 1):
        i = 0
        while i + period * cfg.min_ping_pong_cycles <= n:
            if any(a <= i <= b for a, b in occupied):
                i += 1
                continue
            pattern = sigs[i : i + period]
            # Must involve at least 2 distinct tool calls (period=1 is blind retry)
            if len(set(pattern)) < 2 or any(not steps[i + k].tool_name for k in range(period)):
                i += 1
                continue
            cycles = 1
            pos = i + period
            while pos + period <= n and sigs[pos : pos + period] == pattern:
                cycles += 1
                pos += period
            if cycles >= cfg.min_ping_pong_cycles:
                end_idx = i + cycles * period - 1
                tools_in_cycle = " -> ".join(steps[i + k].tool_name for k in range(period))
                findings.append(
                    FailureSpan(
                        mode="PING_PONG_OSCILLATION",
                        start_step=steps[i].step_index,
                        end_step=steps[end_idx].step_index,
                        severity="high",
                        confidence=min(0.99, 0.78 + 0.07 * (cycles - 2)),
                        evidence=f"Detected {cycles} repeating period-{period} cycles: [{tools_in_cycle}].",
                        remediation="Break alternating cycle by summarizing state and enforcing a new subgoal.",
                    )
                )
                occupied.append((i, end_idx))
                i = end_idx + 1
            else:
                i += 1
    return findings


def _detect_context_amnesia(
    steps: Sequence[TraceStep],
    sigs: Sequence[str],
    obs_hashes: Sequence[str],
    cfg: ClassifierConfig,
) -> List[FailureSpan]:
    findings: List[FailureSpan] = []
    first_seen: Dict[str, Tuple[int, str]] = {}
    for idx, step in enumerate(steps):
        if not step.tool_name or not step.read_only or step.is_error:
            continue
        sig = sigs[idx]
        if sig in first_seen:
            prev_idx, prev_obs = first_seen[sig]
            gap = idx - prev_idx
            # Non-consecutive repeat of an identical successful read-only lookup
            if gap >= cfg.amnesia_min_gap_steps and obs_hashes[idx] == prev_obs:
                findings.append(
                    FailureSpan(
                        mode="CONTEXT_AMNESIA",
                        start_step=steps[prev_idx].step_index,
                        end_step=step.step_index,
                        severity="medium",
                        confidence=0.86,
                        evidence=(
                            f"Re-queried read-only tool '{step.tool_name}' with identical args "
                            f"{gap} steps after step {steps[prev_idx].step_index} returned the same output."
                        ),
                        remediation="Pin prior observation in working memory or scratchpad instead of re-reading.",
                    )
                )
        else:
            first_seen[sig] = (idx, obs_hashes[idx])
    return findings


def _detect_premature_stop(steps: Sequence[TraceStep]) -> List[FailureSpan]:
    findings: List[FailureSpan] = []
    for idx, step in enumerate(steps):
        if not step.is_final:
            continue
        prev_error = idx > 0 and steps[idx - 1].is_error
        empty_answer = len((step.final_answer or "").strip()) < 8
        if step.is_error or prev_error or empty_answer:
            start_s = steps[idx - 1].step_index if prev_error else step.step_index
            reasons: List[str] = []
            if step.is_error:
                reasons.append("final step itself errored")
            if prev_error:
                reasons.append(f"preceding tool step {steps[idx - 1].step_index} failed without recovery")
            if empty_answer:
                reasons.append("final_answer is empty or trivial")
            findings.append(
                FailureSpan(
                    mode="PREMATURE_STOP",
                    start_step=start_s,
                    end_step=step.step_index,
                    severity="high",
                    confidence=0.92 if (prev_error or step.is_error) else 0.78,
                    evidence="Agent terminated prematurely: " + "; ".join(reasons) + ".",
                    remediation="Require error recovery or verification before emitting a final response.",
                )
            )
    return findings


def classify_trajectory(
    steps: Sequence[TraceStep],
    config: Optional[ClassifierConfig] = None,
) -> TrajectoryClassificationReport:
    """Classify an agent execution trace for loop, amnesia, and premature-stop pathologies."""
    if not steps:
        raise LoopClassifierError("steps must not be empty.")
    ordered = sorted(steps, key=lambda s: s.step_index)
    for k in range(1, len(ordered)):
        if ordered[k].step_index == ordered[k - 1].step_index:
            raise LoopClassifierError(f"Duplicate step_index {ordered[k].step_index}.")

    cfg = config or ClassifierConfig()
    sigs = [_canonical_call_signature(s) for s in ordered]
    obs_hashes = [_obs_fingerprint(s.observation) for s in ordered]

    findings: List[FailureSpan] = []
    findings.extend(_detect_blind_identical_retries(ordered, sigs, obs_hashes, cfg))
    findings.extend(_detect_ping_pong_oscillation(ordered, sigs, cfg))
    findings.extend(_detect_context_amnesia(ordered, sigs, obs_hashes, cfg))
    findings.extend(_detect_premature_stop(ordered))

    findings.sort(key=lambda f: (f.start_step, f.end_step, f.mode))
    mode_counts: Dict[str, int] = {}
    penalty = 0.0
    for f in findings:
        mode_counts[f.mode] = mode_counts.get(f.mode, 0) + 1
        weight = 0.35 if f.severity == "high" else 0.20
        penalty += weight * f.confidence

    health_score = max(0.0, 1.0 - penalty)
    if not findings:
        primary_mode = "HEALTHY"
    else:
        primary_mode = max(
            findings,
            key=lambda f: (1 if f.severity == "high" else 0, f.confidence, f.end_step - f.start_step),
        ).mode

    return TrajectoryClassificationReport(
        total_steps=len(ordered),
        is_healthy=len(findings) == 0,
        health_score=health_score,
        primary_mode=primary_mode,
        mode_counts=mode_counts,
        findings=tuple(findings),
    )
