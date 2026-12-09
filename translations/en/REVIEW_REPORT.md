# Repository health review

Review date: **9 December 2026**. Original baseline: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Later fixes and candidate validations used the individually identified branches described below; this is **not** a single clean post-fix certification of every tutorial.

The review followed `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, and `TROUBLESHOOTING.md`. Sparse checkout excluded generated `translations/` and `translated_images/`. Fixes target English sources only; generated curriculum translations must re-sync through Co-op Translator. Existing authors, acknowledgements, licensing, and learner exercise placeholders were preserved.

## 1. Executive summary

**Overall health: 5/10, provisional.** This is a maintainer judgement, not a statistical quality score. Execution, technical accuracy, links, security validation, and maintenance automation each receive 1/2: material improvements are verified, but none of those areas is fully cleared. The score must not be interpreted as a release approval.

The initial execution ledger contains **51 notebooks: 20 passed, 22 failed, and 9 were blocked because R was unavailable**. Of 42 Python notebooks, 20 initially completed; empty exercises are included in those raw counts. Targeted reruns subsequently verified repaired solutions, restored starter structure, real Flask predictions, ONNX inference, the quiz application, and Docsify navigation. A passing empty starter is only a parser/execution smoke check, not completion of its lesson.

Nine focused fix PRs were opened. GitHub subsequently reported all nine merged; those merges occurred outside this session's merge commands. All 25 pre-existing open PRs received head-guarded reviews; two runtime reviews were updated after their long executions completed. The seven original issues remain open with dispositions and drafted comments below.

### Top 10 remaining risks and decisions

1. **Evaluation leakage:** classification data is resampled before the train/test split in the original source. #1069 is the substantive correction; its combined Python validation with #1070 passed, but it still needs maintainer review.
2. **Incomplete cross-language qualification:** nine R notebooks and nine Rmd sources were not executed/rendered. R package compatibility and R-generated HTML cannot be certified from Python runs.
3. **Legacy reinforcement APIs:** #1087's Gymnasium solution executes, but migration remains an existing functional PR requiring review. One stochastic run averaged 190.17 reward; it did not establish that CartPole-v1 was solved.
4. **Unresolved security backlog:** the baseline contained 26 Dependabot and 60 code-scanning alerts. Local clean audits of selected environments do not close those alerts or establish repository-wide safety.
5. **Generated R HTML:** 57 code-scanning alerts concern generated R HTML/vendor content. Regenerate with a supported R toolchain and rescan; do not hand-edit bundled/minified libraries.
6. **External data prerequisites:** hotel-review solutions require the separately obtained Kaggle dataset and derived files. No authentication, licensing, or dataset-download prerequisite was bypassed.
7. **ARIMA semantics:** hourly/tensor compatibility is repaired, but README horizon/axes corrections in #1072 remain a separate review decision. Do not merge the extra-target table in #1065.
8. **Remaining link debt:** 29 unique external targets initially returned 404/410, and 32 could not be verified. Eleven retired R quiz endpoints were replaced, but the complete link sweep was not rerun on a single final combined revision.
9. **Incomplete automated gates:** current build workflows do not qualify every Python/R solution, dataset prerequisite, and link on every PR. Repository auto-merge is disabled; it was not bypassed.
10. **Release provenance still uses template artifacts:** the SLSA output connection is repaired, but the workflow still creates placeholder artifacts. A maintainer must select real release subjects or retire the unused template.

### Environment and coverage

| Area | Measured result |
|---|---|
| Python | Isolated Python 3.11.14 environment; source execution in disposable copies |
| Core tested stack | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Other tested runtimes | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / container | `Rscript` unavailable; Docker's Linux engine unavailable. No claim of an R 4.x or devcontainer build |
| Quiz integrity | 52 English quiz IDs, 156 questions, exactly one answer key per question |
| Link inventory | 1,409 extracted link occurrences; 570 unique external URLs: 509 successful, 29 HTTP 404/410, 32 blocked/unverified; four genuinely missing internal targets |
| Docsify | Version 4.13.1 rendered; root sidebar had 19 links; regression-tools lesson navigation rendered with 15 sidebar links and quiz IDs 9/10 |
| Content review | Targeted technical review of failures, APIs, evaluation order, forecast semantics, and quizzes; not an exhaustive independent verification of every prose statement, chart, or author attribution |

Dependency/import inventory includes Python helpers and notebook cells, the Python requirements manifest, both npm manifests/lockfiles, and R library declarations. Counts and deprecated APIs below are more reliable than assuming every declared dependency is independently pinned or tested.

## 2. Lesson-by-lesson results

The table distinguishes an executed solution from a starter containing exercises. **R blocked** means neither the R notebook nor corresponding Rmd was qualified. **N/A** means no corresponding notebook in that lesson, not that its prose was independently certified.

The broken-link column counts unique external targets returning 404/410 in the original snapshot within that lesson tree. Zero does not exclude blocked requests, soft-404 content, generic quiz-home links, or missing internal targets. All 26 assessed English lesson README quiz pairs were repaired and checked against the live titles in #1097.

| Lesson | Runs (Py/R) | Accuracy issues / limits | Outdated APIs | Broken links, baseline | Action |
|---|---|---|---|---:|---|
| 1. Introduction to ML | N/A / N/A | Three quiz concepts needed narrower wording; no assertion that all ML simulates a brain | None established in targeted prose review | 0 | #1104 changes four English quiz strings |
| 2. History of ML | N/A / N/A | No targeted technical defect established; historical claims not exhaustively re-sourced | N/A | 0 | Quiz links repaired; retain content review follow-up |
| 3. Fairness | N/A / N/A | Responsible AI resource replacements independently resolved | Retired resource destinations | 0 | #1046 reviewed; auto-merge rejected by repository policy |
| 4. ML techniques | N/A / N/A | No targeted defect established; not a full accuracy certification | N/A | 0 | Quiz links repaired |
| 5. Regression tools | Solution passed; restored starter smoke passed / R blocked | Empty starter must remain an exercise, not a copied solution | None blocking the Python solution | 1 | #1096 merged; R validation still required |
| 6. Regression data | Python starter/solution passed / R blocked | No new execution defect established | No blocking Python API found | 0 | Keep solution output and beginner exercise distinction |
| 7. Linear / polynomial regression | Python passed / R blocked | Proposed replacement in #1057 points at a log-transform section | Resource link, not model API | 3 | Inline polynomial-anchor suggestion posted; #1048 covers several R links/images |
| 8. Logistic regression | Python passed / R blocked | No new execution defect established | Removed pandas documentation target needs a correctly matched replacement | 1 | Preserve model semantics; finish R/link qualification |
| 9. UFO web app | Solution passed; starter smoke passed / N/A | Real prediction/feature-order tests passed after validation/setup fixes; no accuracy claim | Warnings remain in unchanged training notebook | 0 | #1096 and #1100 merged |
| 10. Classification introduction | Solution passed; also rerun with candidate fixes / R blocked | SMOTE must follow splitting original data; old balanced CSV must be regenerated | Evaluation-order correction, not just syntax | 2 | #1069 reviewed; four combined Python solution runs passed |
| 11. First classifiers | Baseline failed; candidate solution passed / R blocked | Preserve explicit OvR intent while removing deprecated argument | Removed `multi_class` | 3 | #1070 + #1069 combined run passed; not independent PR-head CI |
| 12. More classifiers | Solution passed; candidate rerun passed / R blocked | Inherits classification data/evaluation-order issue | No separate blocking API established | 2 | #1069; R and source links still need qualification |
| 13. Applied classification | Solution passed; native and browser ONNX inference passed / N/A | Same data-leakage concern; inference smoke is not accuracy validation | Existing browser CDN runtime also loaded the model | 0 | #1069 reviewed; soy-sauce vector produced `japanese` in both runtimes |
| 14. Visualize clustering | Baseline failed; repaired full solution passed / R blocked | Restrict correlation to numeric features | `corr` mixed types; seaborn `FacetGrid(size=...)` | 3 | #1098 merged; numerical/plot invariants passed |
| 15. K-means | Baseline failed; repaired full solution passed / R blocked | Tester notebook incorrectly classifies a continuous target; intentionally not redesigned | Positional seaborn `lineplot`; prose cell marked as Python | 2 | #1098 merged; elbow/cluster checks passed; tester needs a modelling decision |
| 16. NLP introduction | N/A / N/A | NLTK resources must be installed as well as Python packages | Corpus/resource prerequisites | 0 | Do not treat package installation as corpus installation |
| 17. NLP tasks | N/A / N/A | No targeted execution claim for prose-only examples | Retired external corpus/resource target | 1 | Curate the resource replacement |
| 18. Translation / sentiment | Baseline lacked local text; all six solution cells later passed with prerequisites / N/A | Public-domain book + `punkt_tab` required; replacement translation service returned rate limiting | Removed `TextBlob.translate()` in prose | 0 | #1071/#1062 reviewed; dependency approval unresolved privately |
| 19. Hotel reviews 1 | Starter smoke passed; solution prerequisite-blocked / N/A | Kaggle dataset required; full solution not qualified | No API conclusion beyond the data blocker | 0 | #1096 merged; obtain permitted dataset and rerun |
| 20. Hotel reviews 2 | Starter smoke passed; three solutions prerequisite-blocked / N/A | Source/filtered hotel data required; output accuracy unverified | No API conclusion beyond the data blocker | 0 | #1096 merged; execute all stages after permitted data preparation |
| 21. Time-series introduction | Baseline failed; full repaired solution passed in 46.25s / N/A | Exact 26,304-row input preservation verified | Uppercase hourly frequency | 0 | #1101 merged; all helper copies covered |
| 22. ARIMA | Baseline failed; full compatibility solution passed in 581.67s / N/A | Horizon/prose/axes issue remains separate; reported MAPE is run-specific | `H` frequency, removed `as_matrix` | 0 | #1101 merged; #1072 reviewed, #1065 changes requested |
| 23. SVR | Baseline failed; solution passed in 45.81s / N/A | Working notebook intentionally stops at `x_train, y_train = None`; not a completed-solution defect | Removed `as_matrix`, hourly defaults | 0 | #1101 merged; feature-name warning remains |
| 24. Q-learning | Baseline failed; both candidate solutions passed / N/A | Main 78.5s, assignment 156.9s; stochastic timing and outputs are not deterministic guarantees | Removed `np.float`; README indentation | 0 | #1088 reviewed with final full-run evidence |
| 25. Gym | Baseline failed; full candidate solution passed in 1,207.9s / N/A | 100,000 training episodes; mean evaluation reward 190.17/100 episodes, not a solved-task claim | Gym to Gymnasium; reset/step/render APIs | 1 | #1087 reviewed; consolidate #1082; desktop UI unchecked |
| 26. Real-world applications | N/A / N/A | No targeted technical defect established | Retired deployment/segmentation resources | 2 | Quiz links repaired; resource curation remains |
| Extra debugging postscript | N/A / N/A | No defined English quiz pair; do not invent or reuse unrelated assessment IDs | N/A | 0 | Curriculum owner must decide assessed lesson vs unassessed postscript |
| Supplement: PyTorch fundamentals | Full notebook passed in 18.6s / N/A | Execution is not a full pedagogical/content certification | No blocking API in tested PyTorch | See root inventory | Retain separate from the 26 classic-ML assessments |

All 27 lesson/postscript README files had assignment/challenge/review or knowledge-check markers. This structural check does not prove the quality or completeness of each exercise. Root navigation lists 25 numbered lessons and two postscripts, while the repository describes 26 assessed lessons; clarify that presentation without changing author credits or inventing assessments.

### Application checks

The Flask repair has ten focused tests exercising a model trained from the actual solution notebook in a temporary data tree. They cover valid/reordered/decimal features, exact cardinality, missing/extra/duplicate/nonnumeric/nonfinite/out-of-range input, inclusive boundaries, model location from a foreign working directory, missing-model guidance, and non-debug direct startup. The old tracked pickle was not replaced or presented as a portable model.

The applied-classification ONNX model loaded under ONNX Runtime 1.32.0 and returned `thai` for a float32 zero-vector smoke input of shape `(1, 380)`. The real browser application also loaded its CDN runtime/model: selecting soy sauce produced `japanese`, matching native inference with feature 327 set. Empty selection produced the expected validation message, with no captured inference errors. These are loading/input/output and UI smoke checks, not accuracy or all-input-combination validation.

## 3. Issues triage

All seven open issues were fetched with `gh issue list --state open --limit 500` plus structured fields. All seven are valid at the relevant original baseline; none was silently closed as stale or labelled fixed merely because a candidate PR exists.

The following comments are drafts, not posted issue comments. Labels are recommendations, not claims that labels were applied. No vulnerability information belongs in these public issue comments.

| # | Title | Category | Reproduction / status | Recommended action |
|---|---|---|---|---|
| #1084 | Assignment dataset link is dead (Poetic license / Emily Dickinson) | Broken link / data prerequisite | Valid; PoetryDB replacement endpoint returned 446 poem records and local sentiment smoke passed | Link #1085; maintainer review, then close when merged/confirmed |
| #1081 | 8-Reinforcement/2-Gym Out of Date | Bug / dependency | Valid legacy API failure; #1087 candidate fully executes | Consolidate #1087/#1082; do not automatically merge migration |
| #1063 | 7-TimeSeries/2-ARIMA Bugs | Content / forecast correctness | Valid horizon/plot issue, independent of repaired pandas compatibility | Review #1072; prefer over #1065; keep open until semantic fix verified |
| #1061 | translate function not found on textblob | Bug / removed API | Valid with current TextBlob; proposed replacement hit rate limiting | Consolidate #1071/#1062; dependency decision remains private |
| #1059 | multi_class used in tutorial deprecated on sklearn 1.5 | Bug / removed API | Current solution failed; explicit-OvR candidate passed | Review #1070 with #1069; prefer over #1060 |
| #1056 | Polynomial regression example link out of date | Broken link | Valid; proposed new page resolves but its subsection is wrong | Apply inline suggestion on #1057; suitable small documentation task, already has active PR |
| #1055 | SMOTE before train_test_split contaminates evaluation | Content / evaluation correctness | Valid; synthetic samples must not enter the test distribution | Review #1069, regenerate data and review metrics; not a good-first-issue modelling change |

**Draft for #1084:** "Thanks for reporting this. The assignment's corpus link needs replacement. I checked the PoetryDB endpoint proposed in #1085: the JSON exposes titles and poem lines, and the saved-file/TextBlob sentiment example runs. Please review that focused replacement; this issue should remain open until the assignment update is merged and confirmed."

**Draft for #1081:** "Confirmed against current dependencies. The full #1087 solution now runs with Gymnasium, including its 100,000 training episodes and GIF output in a headless environment. This validates execution, not a solved-task score or desktop rendering. Please consolidate the overlapping #1082 changes and close this only after the migration is reviewed and merged."

**Draft for #1063:** "Confirmed. The compatibility repairs in #1101 do not by themselves resolve the README's forecast-target and plotting semantics. #1072 addresses those concerns; #1065 instead adds an extra target for a three-step horizon. Please verify horizons 1 and 3 and keep the README and solution consistent before closing this."

**Draft for #1061:** "Confirmed: current TextBlob no longer exposes translate(). #1071 offers a separate translation dependency, while #1062 makes the old call non-executable. The live replacement request was rate-limited during review, so it is not being reported as fully qualified. Please settle a supported optional-service approach before closing this."

**Draft for #1059:** "Confirmed on the current scikit-learn environment. With #1070 and the separate evaluation-order correction in #1069 applied together, all four Python classification solutions execute. This is combined-patch evidence, not independent PR-head CI. Please review the explicit OneVsRestClassifier change rather than retaining the obsolete primary call."

**Draft for #1056:** "Confirmed. The proposed replacement page in #1057 exists, but its fragment selects log transformation rather than polynomial examples. An inline suggestion now points at the live polynomial-regression-examples section. Please apply that focused correction and let generated translations re-sync from English."

**Draft for #1055:** "Confirmed. Splitting after resampling compromises the evaluation distribution. #1069 moves resampling to training data; all four Python solution notebooks execute with it and #1070. Please regenerate the original unbalanced cleaned CSV rather than reusing a previously balanced artifact, and review the resulting held-out metrics before closing this."

## 4. Pull-request review

The original inventory used `gh pr list --state open --limit 200`. All 25 existing PRs were reviewed for scope, head revision, checks, CLA, conflicts/merge state, generated translations, and age. Reviews were posted only after confirming the PR was still open at the inspected head; the wrong polynomial anchor received an actual inline GitHub suggestion.

The CI column below contains the checks that GitHub reported in the captured snapshot. A passing CLA or CodeQL check is not a notebook execution. Original merge metadata reported mergeable but blocked/review-required; later list responses sometimes returned `UNKNOWN`, which is not evidence that a conflict or review gate disappeared.

Age and inactivity are UTC calendar-day differences to 9 December 2026, using creation/update times captured before these reviews were posted. They are not elapsed-hour measurements or a reason to close an otherwise valid fix automatically.

<!-- PR_TABLE -->

| # | Title | Age / inactive days | CI snapshot | Risk | Decision / actual review |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Fix removed np.float and indentation error in 1-QLearning | 8 / 8 | license/cla: SUCCESS | Functional lesson change | Full candidate passed; human review; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migrate 2-Gym lesson from legacy Gym to Gymnasium | 8 / 8 | license/cla: SUCCESS | Functional migration; non-deterministic learning | Full candidate passed; consolidate #1082; human review; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Fix hourly data loading on pandas 3 | 8 / 8 | license/cla: SUCCESS | Partial compatibility coverage | Recommend close; superseded by merged #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Restore a downloadable poetry corpus for the NLP sentiment assignment | 13 / 13 | license/cla: SUCCESS | Small data-resource documentation change | Endpoint/local sentiment checked; maintainer decision; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Clustering readme code update | 19 / 19 | license/cla: SUCCESS | Mixed workflow scope; invalid notebook | Changes requested; split/remove superseded changes; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migrate Gym examples to Gymnasium | 31 / 18 | license/cla: QUEUED | Overlapping functional migration | Consolidate with #1087; distinct head not executed; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | chore(i18n): sync translations with latest source changes | 33 / 32 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; license/cla: QUEUED; CodeQL: SUCCESS | Generated translations; out of edit scope | Translation maintainer review; no automatic merge; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Correct ARIMA forecast targets and plotting axes | 33 / 0 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; CodeQL: SUCCESS; license/cla: SUCCESS | Forecast correctness | Suggested horizon/plot validation; human review; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Replace removed TextBlob translation API | 33 / 0 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; CodeQL: SUCCESS; license/cla: SUCCESS | New service/dependency; runtime rate limit | Suggested changes; private dependency decision pending; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Replace deprecated LogisticRegression multi_class parameter | 33 / 0 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; CodeQL: SUCCESS; license/cla: SUCCESS | Removed API; preserve OvR semantics | Combined Python runs passed; human review; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Apply SMOTE only after splitting training and test data | 33 / 0 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; CodeQL: SUCCESS; license/cla: SUCCESS | Evaluation leakage / metrics | Combined Python runs passed; human/R review; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Fix ARIMA lesson output table and plotting | 33 / 33 | license/cla: SUCCESS | Incorrect fourth target | Changes requested; prefer #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Fix TextBlob translate example in 3-Translation-Sentiment | 35 / 33 | license/cla: SUCCESS | Exercise remains non-executable | Consolidate supported approach with #1071; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Fix: multi_class parameter deprecated bug | 38 / 32 | license/cla: SUCCESS | Obsolete main call retained | Changes requested; prefer #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Fix broken polynomial regression examples link (#1056) | 41 / 33 | license/cla: SUCCESS | Wrong subsection destination | Changes requested; inline replacement posted; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | license/cla: QUEUED | Unintegrated unrelated root project | Recommend close or separate scoped proposal; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Fix empty notebook by restoring valid JSON structure (#1010) | 62 / 33 | license/cla: QUEUED | Worked solution replaces learner exercise | Recommend close; superseded by #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Fix broken image paths and links in R solution notebooks | 63 / 33 | license/cla: SUCCESS | Documentation links in R sources | Suggested rebase; R render unavailable; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Point the STAT 501 Polynomial Regression Examples link at the current page | 72 / 33 | license/cla: SUCCESS | Generated translations; wrong subsection | Changes requested; consolidate English fix; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Replace retired Microsoft Responsible AI link | 72 / 26 | license/cla: SUCCESS | Trivial resource-link change | Guarded auto-merge rejected; maintainer decision; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | fix deprecated pandas as_matrix usage | 88 / 33 | license/cla: SUCCESS | Partial/duplicate helper change | Recommend close; superseded by #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Add GitHub Codespaces quickstart and curriculum tracks roadmap to README | 88 / 33 | license/cla: SUCCESS | Substantial setup/roadmap addition | Suggested split/requirements clarification; owner review; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | fix(docs): update text formatting in 2-Regression tools notebook | 90 / 33 | license/cla: QUEUED | Worked example replaces starter | Recommend close; superseded by #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Replace as_matrix() with to_numpy() for arrays | 121 / 33 | license/cla: SUCCESS | Duplicate central helper change | Recommend close; superseded by #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Replace as_matrix() with to_numpy() for compatibility | 121 / 33 | license/cla: SUCCESS | Single local helper only | Recommend close; superseded by #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Merge actions

The only merge attempt was guarded `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, after checking its narrow scope and replacement destinations. GitHub rejected it because auto-merge is not enabled for this repository. No immediate merge, alternative merge API, force push, or protection bypass followed.

No major-version migration, workflow change, generated translation PR, or substantive modelling change was automatically merged by this session. GitHub later reported merges of newly opened fix PRs; their live states are listed below without attributing those external merge actions to this review.

## 5. Security findings and limits

Sensitive scanner records and applicability research were kept in private session artifacts. No vulnerability details were filed in public issues. The private MSRC-oriented triage draft is **not** a submitted advisory and does not claim that scanner findings have been validated as exploitable vulnerabilities.

The baseline had **26 open Dependabot alerts** (3 critical, 8 high, 13 medium, 2 low), **60 open code-scanning alerts** (43 high, 17 medium), and no secret-scanning alert records returned in the captured API response. Different scanners' counts overlap and must not be summed into a count of distinct exploitable vulnerabilities. An empty secret-scanning response does not prove that no secret exists in history.

| Severity | Area | Finding / evidence status | Fix or next action | PR |
|---|---|---|---|---|
| CRITICAL / HIGH / MEDIUM / LOW, scanner-assigned | Dependency alerts | 26 baseline alerts; repository-wide affectedness and closure not established | Rescan merged graphs; privately triage the remaining manifest-specific alerts | #1102 replaces the quiz graph, not every repository dependency |
| HIGH / MEDIUM, scanner-assigned | Code scanning | 60 baseline alerts; 57 concern generated R HTML/vendor content | Regenerate with a supported R toolchain and rescan; assess the remaining first-party records privately | No blanket dismissal or manual minified-library patch |
| Dependency audit finding, not an exploit claim | Quiz npm graph | Original audit: 41 findings; new locked graph: zero reported | Clean install, build, lint, focused tests and full browser sweep passed | #1102 |
| LOW hardening | Existing workflow token scopes | Lock/SLSA build lacked explicit minimum scopes | Issue-lock job limited to issue writes; build default made read-only; existing provenance scopes retained | #1103 |
| LOW correctness / integrity | Provenance workflow output | Hash step emitted a different key from the job output consumer | Connect the emitted `digests` key and verify actual file hashes | #1103; real release subjects still require a decision |
| Hardening, no remote exploit established | Local Flask tutorial | Input/setup/debug behavior was fragile; only trusted local model loading was observed | Named finite/range-checked features, explicit errors, deterministic model path and non-debug startup | #1100 |
| Unconfirmed applicability | Optional validation-only dependency | A historical advisory's open-ended range produced an additional flag; later-version maliciousness was not established | Addition removed without suppressing the advisory; restored environment audit reports zero; private follow-up retained | No new dependency from that experiment was added by this review |
| Unverified | Root PDF tooling | Root npm audit failed with "must provide string spec" through both configured and direct registry attempts | Repair/reproduce the audit/tooling graph separately; not a clean result | Maintainer follow-up |

All five inspected current workflows already used commit-SHA action references. No `pull_request_target` use or direct untrusted event-expression interpolation into shell commands was established by the bounded source review. That is not a comprehensive assurance for future workflow changes or third-party action internals.

The final isolated-environment `pip-audit` reports zero known vulnerabilities **after removal of the optional validation-only dependency**. It does not prove earlier execution was safe, establish artifact provenance, audit all possible learner installations, or replace GitHub alert triage. Recreate disposable validation environments before further untrusted dependency work.

### Security-review summary format

The confirmed hardening observation below is low severity; it is not a newly demonstrated exploitable vulnerability. Scanner-only records remain separate from this source-level observation.

| # | Severity | File | Lines | Vulnerability | Confidence |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ LOW | `.github/workflows/lock.yml` | 10-11, fixed scope | Missing explicit minimum token scope; corrected | 10/10 for configuration observation |

The maintainer selected "Fix all issues" during the review. The scoped fixes above were implemented; unresolved scanner applicability, R regeneration, and environment qualification remain explicitly open rather than being represented as fixed vulnerabilities.

## 6. Fix PRs opened

Each fix uses a separate branch/theme and retains the repository's full translation PR template with N/A context. The English quiz source under `quiz-app/src/assets/translations/en.json` is not a generated root translation. Non-English quiz source files were not edited.

States below are live snapshots, not promises of future state. Full evidence and remaining limits are in each PR body; the report should be updated rather than silently treating every later repository change as part of this review.

<!-- FIX_PR_TABLE -->

| PR | Theme | Live state | Validation |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Restore four valid empty starter notebooks | MERGED | Four nbformat/link/nbconvert smoke checks |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Link 26 English README quiz pairs | MERGED | 52 live titles/IDs; exact content-only allowlist |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Clustering pandas/seaborn compatibility | MERGED | Two full solutions plus plot/cluster invariants |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Repair legacy quiz links in English R sources | MERGED | 14 files / 22 substitutions; 11 live endpoint titles |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Flask prediction inputs and local setup | MERGED | 10 actual-model regression tests |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Time-series helper/loader compatibility | MERGED | Five helpers, three focused tests, three full solutions |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Quiz Vue/runtime/build alignment | MERGED | Clean install, audit, tests/lint/build and full DOM sweep |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Workflow scopes and provenance output | MERGED | Actual Bash hash pipeline and YAML/pin invariants |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Introductory English quiz accuracy | MERGED | Four strings only; quiz integrity/lint/build |

Key outcome checks:

- Four zero-byte starters became valid, empty format-4 notebooks. All four passed nbformat and nbconvert smoke checks; no completed solutions or external datasets were copied into exercises.
- All 52 assessed English README quiz endpoints returned HTTP 200 **and the expected quiz H1**, not merely an SPA fallback. The R-source follow-up fixed 22 substitutions across 14 files and checked all 11 distinct endpoint titles; it did not claim R execution.
- Both clustering solutions executed after numeric-correlation, modern seaborn, and cell-type repairs. Ten non-increasing elbow values and complete three-cluster assignment were checked.
- All five time-series loaders/helpers retained exact hourly values and tensor invariants, including multiple horizons. The three complete solutions passed; existing feature-name/covariance/warning-filter limits are recorded in #1101.
- The final quiz production DOM sweep completed all 52 English quizzes, 156 correct answer clicks, 52 incorrect-answer feedback checks, one quiz in each of seven locales, route resets, direct French locale initialization, inherited-key locale fallback and unknown-route rendering. Subdirectory deployment also rendered French content with the correct router/asset base.
- The later four-string quiz accuracy correction passed integrity tests, lint and build. The preceding 52-quiz browser sweep must not be misrepresented as having run after those subsequent wording edits.

## 7. Human-maintainer decisions and follow-up

This review did not silently close issues, delete other contributors' branches, alter authorship/licensing, or manually edit generated translations. The remaining items are genuine validation/ownership limits, not claims that a missing prerequisite is necessarily a code defect.

The next qualification should use one combined revision after reviewed fixes land. Do not compute a new all-green total by adding runs from different branches, environments, datasets and execution policies.

| Decision / work | Required outcome |
|---|---|
| Classification modelling | Review #1069/#1070 together, regenerate the unbalanced source CSV, rerun Python and R, and assess held-out metrics |
| ARIMA semantics | Review #1072 after #1101; test horizons 1/3 and plots; close the incorrect extra-target alternative only after agreement |
| Reinforcement migration | Consolidate #1087/#1082, inspect desktop rendering, document non-deterministic learning performance; consider #1088 separately |
| Translation exercise | Choose a supported optional service/dependency after private dependency review and rate-limit handling; consolidate #1071/#1062 |
| R toolchain | Provide R 4.x, CRAN packages and an R Jupyter kernel; execute nine R notebooks and render all nine Rmd sources |
| Generated R HTML | Regenerate and rescan; retain scanner applicability evidence privately |
| Hotel datasets | Obtain data under its terms, generate prerequisite filtered files, then execute all hotel-review stages |
| Missing internal/resource links | Review #1048, apply #1057's inline correction, and curate the remaining external resources listed in the appendix |
| Assessment structure | Decide whether debugging is assessed; reconcile 25 numbered lessons + postscripts with the 26-assessment presentation; sync localized quiz source deliberately |
| Release/PDF tooling | Replace SLSA placeholder subjects with real artifacts or remove the unused template; reproduce root PDF build/audit before claiming it is supported |
| Merge policy | Keep the current prohibition, or explicitly enable auto-merge through the repository's normal policy; never bypass it |
| Content completeness | Finish independent chart/prose/author/Python-R-availability review; structural marker scans and execution do not certify every explanation |

### Suggested CI, not implemented or merged

Propose a separate PR/weekly qualification workflow on `pull_request` and a weekly schedule, with read-only default permissions, SHA-pinned actions, bounded concurrency/timeouts and uploaded failure evidence. It should run the quiz clean install/tests/lint/build and generated-asset checks, link checks, completed Python solutions via nbconvert, and R notebooks/Rmd in a configured R 4.x job.

Classify starter placeholders separately from completed solutions. Make external dataset requirements explicit and use permitted cached fixtures or dedicated data-enabled jobs; never manufacture a green result by skipping failed code cells, suppressing warnings globally, or silently using a different dataset. Keep credentials and gated datasets out of fork-PR execution. This umbrella workflow is a proposal only; #1103 edits two existing workflows, not this proposed new gate.

## Evidence and dependency appendix

Machine-readable evidence is retained in private session artifacts: the baseline inventory, all 51 notebook results/timings/logs, extracted link results, final browser results, candidate-PR runs, workflow hash checks, dependency versions/outdated results and posted review IDs. Raw security-alert JSON, private advisory notes and downloaded corpus data are **not** committed with this report.

The generated sections below expose non-sensitive execution/dependency/link evidence only. A blocked or failed check is intentionally retained rather than replaced with a success-shaped summary.

<!-- GENERATED_EVIDENCE -->

### A. Dependency inventory and version decisions

Python imports below are mapped to distributions where applicable. Standard-library and repository-local modules are separated; a lexical import inventory cannot discover every possible dynamically loaded dependency. Installed versions describe the isolated review environment, not a committed universal lockfile.

The machine-readable [dependency inventory](../../REVIEW_DEPENDENCIES.json) includes per-source import/R-package mappings, every entry in both npm lockfiles (without registry credentials/URLs), direct manifests, requirements and the isolated validation environment. Lockfile SHA-256 values bind that inventory to the inspected files.

| Imported root | Distribution / installed version | Source files |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Python standard library | 1 |
| `collections` | Python standard library | 5 |
| `common` | repository-local module | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Python standard library | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Python standard library | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Python standard library | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Python standard library | 2 |
| `random` | Python standard library | 8 |
| `rlboard` | repository-local module | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Python standard library | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Python standard library | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Python standard library | 4 |
| `zipfile` | Python standard library | 4 |

The only tracked Python requirements file found in scope is `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, all unpinned. Other lessons rely on instructions/imports rather than a complete shared lockfile.

**R direct package inventory:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Versions/outdated status were not verified without R; transitive packages installed by these meta-packages are not independently pinned here.

| npm manifest | Direct dependency | Declared range |
|---|---|---|
| `package.json` (devDependencies) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (dependencies) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (dependencies) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (dependencies) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (devDependencies) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (devDependencies) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (devDependencies) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (devDependencies) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (devDependencies) | `vue-eslint-parser` | `^10.0.0` |

Both root and quiz lockfiles were inventoried. The root PDF manifest declares docsify-to-pdf 0.0.5; the registry also reported 0.0.5 as latest, which does not establish that its transitive graph or PDF execution is safe. Its audit failure remains unresolved.

| Quiz dependency reported by npm outdated | Current | Wanted | Registry latest |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/compiler 3.6 RC and Vue I18n 12 alpha were not adopted. Router 5 and ESLint 10 are additional major-version candidates, not silently upgraded or represented as tested by the Router 4 / ESLint 9 validation. All existing declared ranges were satisfied. The only installed Python package reported outdated was mpmath 1.3.0 versus 1.4.1; installed SymPy requires `mpmath>=1.1.0,<1.4`, so blind upgrading would violate that constraint.

**Deprecated/removed interfaces reproduced:** sklearn `multi_class`; pandas hourly `H` and `as_matrix`; NumPy `np.float`; mixed-type `corr`; seaborn `FacetGrid(size=...)` and positional `lineplot`; TextBlob `translate`; legacy Gym reset/step/render contracts. No `mean_squared_error(squared=...)` call existed in the inspected English time-series sources, so no speculative replacement was made.

**Browser/CDN dependencies:** Docsify 4.13.1 was observed at runtime. The cuisine HTML references ONNX Runtime Web 1.9.0. The actual browser application loaded that runtime/model, rejected empty selection, and returned japanese for soy sauce, matching native ONNX inference. These smoke checks do not prove all combinations, accuracy, CDN integrity or future browser-version support.

### B. Original notebook execution ledger

These are original baseline outcomes, not refreshed totals after independent fixes. Durations are per-notebook process measurements, not additive wall-clock time.

| Notebook | Baseline result | Seconds |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | failed | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | blocked-R-unavailable | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | passed | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | passed | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | blocked-R-unavailable | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | passed | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | passed | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | blocked-R-unavailable | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | passed | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | passed | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | blocked-R-unavailable | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | passed | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | failed | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | passed | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | passed | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | blocked-R-unavailable | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | passed | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | passed | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | blocked-R-unavailable | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | failed | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | passed | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | blocked-R-unavailable | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | passed | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | passed | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | passed | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | passed | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | blocked-R-unavailable | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | failed | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | passed | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | blocked-R-unavailable | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | failed | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | failed | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | failed | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | failed | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | failed | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | failed | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | failed | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | failed | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | failed | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | failed | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | passed | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | failed | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | passed | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | failed | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | failed | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | failed | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | failed | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | failed | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | failed | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | failed | 41.7 |
| `PyTorch_Fundamentals.ipynb` | passed | 18.6 |

The nine Rmd sources were also inventoried but not rendered. Raw errors, warnings and executed copies remain private. Some original notebooks suppress warnings internally, so warning capture is not exhaustive. Windows/Jupyter event-loop notices and nonfatal model warnings were not relabelled as successful deprecation remediation.

### C. External targets returning 404/410 at baseline

HTTP status is a snapshot, not proof of permanent retirement. URLs are shown as code so that this evidence appendix does not present known-bad destinations as recommended learning links. Eleven retired R quiz targets were replaced in #1099; the remaining baseline targets still require curation/revalidation.

| Status | Original target |
|---|---|
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/stargazers/` |
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/watchers/` |
| 404 | `https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/` |
| 404 | `https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf` |
| 404 | `https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott` |
| 404 | `https://github.com/abhinavsagar/machine-learning-deployment` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2-R.ipynb` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2.html` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/4-Classification/1-Introduction/solution/lesson_10-R.ipynb` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/14/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/15/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/19/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/20/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/21/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/23/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/24/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/27/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/28/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/29/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/30/` |
| 404 | `https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124` |
| 404 | `https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html` |
| 404 | `https://skirmer.github.io/presentations/functions_with_r.html` |
| 404 | `https://towardsdatascience.com/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421` |
| 404 | `https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7` |
| 404 | `https://www.clips.uantwerpen.be/conll2000/chunking/` |
| 404 | `https://www.kaggle.com/NUFORC/ufo-sightings` |
| 404 | `https://www.kaggle.com/ankandash/pca-k-means-clustering-hierarchical-clustering` |
| 404 | `https://www.twitter.com/cassiebreviu` |

Four missing internal references were the two regression R notebook image paths (`../images/slope.png`, `../images/calculation.png`) and missing `https://` on the janitor URL in the R notebook and Rmd. #1048 covers these and related prior-lesson paths; it has not been treated as already merged.

### D. Reproducible command families and limits

The retained session scripts record exact arguments and disposable-copy preparation. The following are command families, not a claim that every optional invocation passed.

```powershell
# In quiz-app, Node >=22.12
npm ci --no-fund --no-audit --fetch-retries=0 --fetch-timeout=20000
npm test
npm run lint
npm run build
npm audit --json
$env:BUILD_KIND='html'; $env:BUILD_ENTRY='dist/index.html'
node --test ..\.github\tests\build-output.test.mjs
# In a disposable lesson copy with the review Python/kernel and required data:
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 notebook.ipynb
# Larger RL budgets were 1200 seconds per cell / 1800 seconds per notebook.
```

Quiz commands above passed on the new graph; the production asset test passed twice. The documented `/ml-test/` base-path build and browser route also passed. The old frozen PR-1089 proxy harness is not a generic test of Vite and was not presented as passing the new application.

Candidate classification/reinforcement executions used disposable copies. Installation commands were excluded to avoid mutating the shared validation environment; mixed installation/import cells retained their imports. Training loops were not shortened. The initial skipped-import Gym failure and short-budget Q-learning timeout were corrected harness/budget issues; final full-run outcomes are separately recorded, not erased.

The sentiment solution later passed all six cells after preparing local public-domain Project Gutenberg book 1342 and installing the NLTK `punkt_tab` resource. That local fixture was not committed and is distinct from a successful external translation-service request, which was rate-limited.

Root npm audit failed; R render/kernel runs, container build, full hotel-review solutions and a single unified post-fix all-content rerun remain incomplete. Those gaps prevent a blanket all-green or all-security-issues-fixed statement.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
This document has been translated using AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). While we strive for accuracy, please be aware that automated translations may contain errors or inaccuracies. The original document in its native language should be considered the authoritative source. For critical information, professional human translation is recommended. We are not liable for any misunderstandings or misinterpretations arising from the use of this translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->