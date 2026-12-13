"""Security-scenario rubric evaluation experiment (1-Introduction/2-history-of-ML).

Simulation / fixture notice: Uses Python 3 standard library only and small local
text-fixture scenarios inspired by historical ML risk/governance lessons. Does not
call live LLMs, external APIs, or network services.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class RubricDimension:
    """Weighted rubric criterion with pass threshold (score in [0.0, 1.0])."""

    name: str
    weight: float
    min_required: float


@dataclass(frozen=True)
class ScenarioEvaluation:
    """Outcome of scoring a security/governance scenario against a weighted rubric."""

    scenario_id: str
    weighted_score: float
    passed: bool
    failed_dimensions: tuple[str, ...]
    missing_controls: tuple[str, ...]


DEFAULT_RUBRIC: tuple[RubricDimension, ...] = (
    RubricDimension("data_provenance", 0.35, 0.70),
    RubricDimension("access_boundary", 0.35, 0.70),
    RubricDimension("audit_logging", 0.30, 0.60),
)


def evaluate_security_scenario(
    scenario_id: str,
    scores: Mapping[str, float],
    required_controls: Sequence[str] = (),
    present_controls: Sequence[str] = (),
    rubric: Sequence[RubricDimension] = DEFAULT_RUBRIC,
    pass_threshold: float = 0.75,
) -> ScenarioEvaluation:
    """Score a bounded ML security scenario and flag threshold or control failures."""
    if not scenario_id or not isinstance(scenario_id, str):
        raise ValueError("scenario_id must be a non-empty string")
    if not rubric:
        raise ValueError("rubric must not be empty")
    if not (0.0 < pass_threshold <= 1.0):
        raise ValueError(f"pass_threshold must be in (0, 1], got {pass_threshold}")

    weight_sum = sum(dim.weight for dim in rubric)
    if abs(weight_sum - 1.0) > 1e-6:
        raise ValueError(f"Rubric weights must sum to 1.0, got {weight_sum}")

    weighted_total = 0.0
    failed_dims: list[str] = []
    for dim in rubric:
        if dim.name not in scores:
            raise KeyError(f"Missing score for rubric dimension: {dim.name}")
        val = float(scores[dim.name])
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"Score for {dim.name} must be in [0.0, 1.0], got {val}")
        weighted_total += dim.weight * val
        if val < dim.min_required:
            failed_dims.append(dim.name)

    present_set = set(present_controls)
    missing = tuple(ctrl for ctrl in required_controls if ctrl not in present_set)
    weighted_rounded = round(weighted_total, 6)
    passed = (weighted_rounded >= pass_threshold) and (not failed_dims) and (not missing)

    return ScenarioEvaluation(
        scenario_id=scenario_id,
        weighted_score=weighted_rounded,
        passed=passed,
        failed_dimensions=tuple(failed_dims),
        missing_controls=missing,
    )


if __name__ == "__main__":
    safe = evaluate_security_scenario(
        "historical-archive-audit",
        {"data_provenance": 0.90, "access_boundary": 0.85, "audit_logging": 0.80},
        required_controls=["checksum_verified", "read_only_mount"],
        present_controls=["checksum_verified", "read_only_mount"],
    )
    risky = evaluate_security_scenario(
        "unverified-training-dump",
        {"data_provenance": 0.40, "access_boundary": 0.85, "audit_logging": 0.80},
        required_controls=["checksum_verified", "read_only_mount"],
        present_controls=["read_only_mount"],
    )
    print("SAFE:", safe)
    print("RISKY:", risky)
