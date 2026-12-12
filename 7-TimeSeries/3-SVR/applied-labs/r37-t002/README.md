# R37-T002: Retrieval with Source Attribution (Lexical Test Double)

> **Simulation / Test-Double Notice:** This example is a deterministic **lexical test double** over an in-memory three-document fixture (`A`, `B`, `C`). It does **not** use embeddings, vector databases, external APIs, GPUs, or a trained SVR model.

## How This Connects to `7-TimeSeries/3-SVR`
While the main lesson builds a Support Vector Regressor (SVR) pipeline for time-series forecasting, applied ML workflows also need deterministic baseline checks when attaching source citations to retrieved context. This lab isolates query normalization, overlap scoring, empty-result handling, and deterministic tie-breaking in pure Python standard library code.

## Fixture & Boundary Decision
- **Local fixture:**
  - `A`: `"red apple"`
  - `B`: `"green apple"`
  - `C`: `"blue sky"`
- **Smallest valid case:** Query `"red apple"` yields `2` overlapping tokens with `A` (`{"red", "apple"}`) and `1` with `B` (`{"apple"}`), ranking `["A", "B"]`.
- **Boundary decisions:**
  1. **Zero-overlap cutoff (`overlap > 0`):** Documents with `0` shared tokens are excluded, so `"ocean"` returns `[]` instead of returning arbitrary documents with score `0`.
  2. **Deterministic tie-break (`(-overlap_score, doc_id)`):** When two documents tie on overlap count (e.g., query `"apple"` gives score `1` for both `A` and `B`), ascending `doc_id` orders `"A"` before `"B"`.
  3. **Token normalization:** Queries and documents are lowercased and split on whitespace into sets (`set(text.lower().split())`), ignoring casing and duplicate words.
- **Invalid / empty cases:** Empty or whitespace-only queries (`""`, `"   "`) return `[]`; non-string queries raise `TypeError`.

## Where Simplifications Stop
- Word-set overlap ignores word order, term frequency (TF-IDF/BM25), stemming/lemmatization, and semantic similarity (dense vector embeddings).

## Run & Verify
- Run example: `python3 7-TimeSeries/3-SVR/applied-labs/r37-t002/example.py`
- Run unit tests: `python3 -m unittest discover -s 7-TimeSeries/3-SVR/applied-labs/r37-t002 -p "test_*.py" -v`
