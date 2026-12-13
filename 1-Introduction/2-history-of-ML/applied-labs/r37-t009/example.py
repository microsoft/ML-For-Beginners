"""Security-scenario rubric checker and controlled evaluation experiment (1-Introduction/2-history-of-ML).

Simulation / fixture notice: Uses Python 3 standard library only and fictional
local scenarios inspired by 1-Introduction/2-history-of-ML/README.md. Does not
call live LLMs, external APIs, or network services.

Scope boundary:
    Human review judges the quality and plausibility of written explanations.
    This automated checker verifies ONLY the stated structural rubric:
    required fields (``asset``, ``threat``, ``control``, ``residual-risk``)
    and threat-to-control structural alignment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

REQUIRED_FIELDS: tuple[str, ...] = ("asset", "threat", "control", "residual-risk")

# Fictional scenarios tied directly to eras in 1-Introduction/2-history-of-ML/README.md
FICTIONAL_SCENARIOS: tuple[dict[str, str], ...] = (
    {
        "id": "1956-symbolic-expert-kb",
        "asset": "Symbolic inference rule base from early expert system",
        "threat": "tampering with rule logic",
        "control": "signed rule-change review and integrity checksum",
        "residual-risk": "authorized reviewer approves flawed rule logic",
    },
    {
        "id": "1970-perceptron-archive",
        "asset": "Historical labeled training weights and feature tables",
        "threat": "unauthorized data exfiltration",
        "control": "read-only archive mount with role-based access control",
        "residual-risk": "compromised admin credential still reads mounted files",
    },
    {
        "id": "1993-smartphone-data-lake",
        "asset": "Personal device telemetry dataset collected for ML",
        "threat": "unbounded PII leakage",
        "control": "field-level anonymization and retention limit policy",
        "residual-risk": "rare quasi-identifiers remain linkable across releases",
    },
)

THREAT_CONTROL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "tampering": ("checksum", "signature", "signed", "integrity", "hash", "review"),
    "exfiltration": ("access control", "read-only", "encryption", "rbac", "allowlist"),
    "pii leakage": ("anonymization", "redaction", "retention", "masking", "pseudonym"),
}


@dataclass(frozen=True)
class RubricCheckResult:
    """Structural rubric outcome for a single fictional security scenario."""

    scenario_id: str
    status: str  # "pass" | "fail" | "review"
    missing_fields: tuple[str, ...]
    flagged_for_review: bool
    reason: str


@dataclass(frozen=True)
class ConfigExperimentSummary:
    """Controlled comparison metrics for one rubric configuration on local fixtures."""

    config_name: str
    total_cases: int
    exact_matches: int
    accuracy: float
    false_passes: int
    false_reviews: int


def _match_threat_category(threat: str) -> str | None:
    lowered = threat.lower()
    for category in THREAT_CONTROL_KEYWORDS:
        if category in lowered:
            return category
    return None


def check_scenario_rubric(
    scenario: Mapping[str, str],
    mode: str = "keyword_map",
) -> RubricCheckResult:
    """Check structural completeness and threat-control alignment for a scenario.

    Modes (used for controlled comparison):
    - ``"presence_only"``: checks only that all four required fields are non-empty.
    - ``"keyword_map"``: checks required fields and verifies the control matches at
      least one keyword associated with the named threat category.
    - ``"strict_exact_phrase"``: requires an exact canonical phrase per threat category.
    """
    scenario_id = str(scenario.get("id", "unnamed-scenario"))
    missing = tuple(
        field
        for field in REQUIRED_FIELDS
        if not isinstance(scenario.get(field), str) or not scenario[field].strip()
    )
    if missing:
        return RubricCheckResult(
            scenario_id=scenario_id,
            status="fail",
            missing_fields=missing,
            flagged_for_review=False,
            reason=f"Missing required rubric field(s): {', '.join(missing)}",
        )

    if mode == "presence_only":
        return RubricCheckResult(
            scenario_id=scenario_id,
            status="pass",
            missing_fields=(),
            flagged_for_review=False,
            reason="All required structural fields present (control alignment unchecked)",
        )

    threat = scenario["threat"]
    control = scenario["control"].lower()
    category = _match_threat_category(threat)

    if mode == "strict_exact_phrase":
        strict_phrases = {
            "tampering": "signed rule-change review and integrity checksum",
            "exfiltration": "read-only archive mount with role-based access control",
            "pii leakage": "field-level anonymization and retention limit policy",
        }
        if category is None or strict_phrases[category] not in control:
            return RubricCheckResult(
                scenario_id=scenario_id,
                status="review",
                missing_fields=(),
                flagged_for_review=True,
                reason=f"Control {scenario['control']!r} did not match strict canonical phrase for threat {threat!r}",
            )
        return RubricCheckResult(
            scenario_id=scenario_id,
            status="pass",
            missing_fields=(),
            flagged_for_review=False,
            reason="Complete scenario passes strict structural rubric",
        )

    if mode != "keyword_map":
        raise ValueError(f"Unknown rubric mode: {mode!r}")

    if category is None:
        return RubricCheckResult(
            scenario_id=scenario_id,
            status="review",
            missing_fields=(),
            flagged_for_review=True,
            reason=f"Threat {threat!r} not in local threat taxonomy; flagged for human review",
        )

    keywords = THREAT_CONTROL_KEYWORDS[category]
    if not any(kw in control for kw in keywords):
        return RubricCheckResult(
            scenario_id=scenario_id,
            status="review",
            missing_fields=(),
            flagged_for_review=True,
            reason=f"Control {scenario['control']!r} appears unrelated to threat {threat!r}",
        )

    return RubricCheckResult(
        scenario_id=scenario_id,
        status="pass",
        missing_fields=(),
        flagged_for_review=False,
        reason="Complete scenario passes structural rubric",
    )


def build_benchmark_cases() -> tuple[tuple[dict[str, str], str], ...]:
    """Return a 6-case local fixture with expected structural decisions."""
    return (
        (FICTIONAL_SCENARIOS[0], "pass"),
        (FICTIONAL_SCENARIOS[1], "pass"),
        (
            {
                "id": "paraphrased-tampering-control",
                "asset": "Expert system knowledge table",
                "threat": "tampering with weights",
                "control": "cryptographic hash verification before load",
                "residual-risk": "compromised signing key",
            },
            "pass",
        ),
        (
            {
                "id": "missing-asset-case",
                "asset": "",
                "threat": "tampering with rule logic",
                "control": "integrity checksum",
                "residual-risk": "undetected edit",
            },
            "fail",
        ),
        (
            {
                "id": "unrelated-control-case",
                "asset": "Labeled benchmark dataset",
                "threat": "unauthorized data exfiltration",
                "control": "weekly office coffee machine cleaning",
                "residual-risk": "unmitigated download risk",
            },
            "review",
        ),
        (
            {
                "id": "mismatched-pii-control-case",
                "asset": "Telemetry records",
                "threat": "unbounded PII leakage",
                "control": "increase monitor brightness",
                "residual-risk": "identity disclosure remains open",
            },
            "review",
        ),
    )


def run_controlled_experiment(
    cases: Sequence[tuple[Mapping[str, str], str]] | None = None,
) -> tuple[ConfigExperimentSummary, ...]:
    """Compare three controlled rubric configurations on the local fixture."""
    dataset = build_benchmark_cases() if cases is None else cases
    summaries: list[ConfigExperimentSummary] = []
    for mode in ("presence_only", "keyword_map", "strict_exact_phrase"):
        exact = 0
        false_passes = 0
        false_reviews = 0
        for scenario, expected_status in dataset:
            outcome = check_scenario_rubric(scenario, mode=mode)
            if outcome.status == expected_status:
                exact += 1
            elif outcome.status == "pass" and expected_status != "pass":
                false_passes += 1
            elif outcome.status == "review" and expected_status == "pass":
                false_reviews += 1
        summaries.append(
            ConfigExperimentSummary(
                config_name=mode,
                total_cases=len(dataset),
                exact_matches=exact,
                accuracy=round(exact / len(dataset), 4),
                false_passes=false_passes,
                false_reviews=false_reviews,
            )
        )
    return tuple(summaries)


if __name__ == "__main__":
    print("PASS:", check_scenario_rubric(FICTIONAL_SCENARIOS[0]))
    print(
        "FAIL_NO_ASSET:",
        check_scenario_rubric(
            {
                "id": "missing-asset",
                "asset": "",
                "threat": "tampering with rule logic",
                "control": "integrity checksum",
                "residual-risk": "undetected edit",
            }
        ),
    )
    print(
        "REVIEW_UNRELATED:",
        check_scenario_rubric(
            {
                "id": "unrelated-control",
                "asset": "Historical dataset",
                "threat": "unauthorized data exfiltration",
                "control": "paint the server rack blue",
                "residual-risk": "exfiltration unaddressed",
            }
        ),
    )
    for summary in run_controlled_experiment():
        print("EXPERIMENT:", summary)
