# R37-T009: Security-Scenario Rubric — Evaluation Experiment

> **Simulation / Fixture Notice:** Uses Python 3 standard library (`dataclasses`, `typing`) and three fictional local scenarios tied to `1-Introduction/2-history-of-ML/README.md`. Does **not** call live LLMs, security scanners, or external network services.

## Connection to `1-Introduction/2-history-of-ML` ("History of machine learning")
`1-Introduction/2-history-of-ML/README.md` traces how ML evolved from 1956 symbolic expert systems through 1970s perceptrons/neural nets to 1990s+ data-driven systems. At each historical stage, governance depends on naming the `asset`, `threat`, `control`, and `residual-risk`. **Human review judges the quality of the explanation; this checker verifies only the stated structural rubric.**

## Contract & Fictional Scenarios
Three fictional scenarios (`1956-symbolic-expert-kb`, `1970-perceptron-archive`, `1993-smartphone-data-lake`) encode `asset`, `threat`, `control`, and `residual-risk`:
- **Complete scenario:** Passes (`status="pass"`).
- **Scenario without `asset`:** Fails structural completeness (`status="fail"`, `missing_fields=("asset",)`).
- **Control unrelated to named threat:** Flagged for human review (`status="review"`, `flagged_for_review=True`).

## Controlled Evaluation Experiment (3 Configurations)
Evaluates three rubric configurations on a 6-case local structural benchmark:
1. `presence_only`: `accuracy = 0.6667`, `false_passes = 2`, `false_reviews = 0` (accepts unrelated controls without flagging).
2. `keyword_map`: `accuracy = 1.0`, `false_passes = 0`, `false_reviews = 0` (catches unrelated controls while allowing paraphrased valid controls).
3. `strict_exact_phrase`: `accuracy = 0.8333`, `false_passes = 0`, `false_reviews = 1` (zero false passes, but flags valid paraphrased controls for review).

*Observed trade-off:* Stricter matching eliminates false passes on unrelated controls at the cost of flagging valid paraphrases for human review. These counts measure only structural rubric agreement on this 6-case fixture, **not** real-world model accuracy.

## Where Simplifications Stop
- Semantic nuance, adversarial threat modeling, live model probing, and automated compliance integrations are intentionally omitted.

## Run & Verify
- Run example: `python3 1-Introduction/2-history-of-ML/applied-labs/r37-t009/example.py`
- Run unit tests: `python3 -m unittest discover -s 1-Introduction/2-history-of-ML/applied-labs/r37-t009 -p "test_*.py" -v`
