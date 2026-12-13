# R37-T009: Security-Scenario Rubric — Evaluation Experiment

> **Simulation / Fixture Notice:** Uses Python 3 standard library (`dataclasses`) and small local scenario fixtures only. Does **not** call live LLMs, security scanners, or external network services.

## Connection to `1-Introduction/2-history-of-ML` ("The History of Machine Learning")
In `1-Introduction/2-history-of-ML/README.md`, early symbolic and statistical ML systems highlighted why dataset provenance, operational boundaries, and auditability determine whether automated decision systems are trustworthy. This lab implements a deterministic weighted rubric evaluator (`evaluate_security_scenario`) that checks aggregate score, per-dimension floors, and mandatory security controls.

## Scenarios Covered
- **Normal:** `"historical-archive-audit"` scores `0.8525` with all required controls present (`passed=True`).
- **Failure:** `"unverified-training-dump"` fails `data_provenance` (`0.40 < 0.70`) and misses `"checksum_verified"` (`passed=False`).
- **Boundary & Validation:** Exact threshold (`0.75`) passes; missing dimensions (`KeyError`) and out-of-range scores (`ValueError`) fail fast.

## Where Simplifications Stop
- Live model probing, adversarial red-teaming harnesses, and automated compliance integrations are intentionally omitted.

## Run & Verify
- Run example: `python3 1-Introduction/2-history-of-ML/applied-labs/r37-t009/example.py`
- Run unit tests: `python3 -m unittest discover -s 1-Introduction/2-history-of-ML/applied-labs/r37-t009 -p "test_*.py" -v`
