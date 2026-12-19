# Review wey check repository health

Review date: **9 December 2026**. Original baseline: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Dem use the branches wey dem identify one by one wey dey described below for later fixes and candidate validations; na **no be** one clean post-fix certification of every tutorial.

The review follow `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, and `TROUBLESHOOTING.md`. Sparse checkout no include generated `translations/` and `translated_images/`. Fixes na only for English sources; generated curriculum translations need to sync again through Co-op Translator. Dem preserve existing authors, acknowledgements, licensing, and learner exercise placeholders.

## 1. Summary of wetin matter pass

**Overall health: 5/10, provisional.** Na maintainer judgement be this, no be statistical quality score. Execution, technical accuracy, links, security validation, and maintenance automation each get 1/2: dem verify important improvements, but dem never fully clear any of those areas. No suppose take the score as release approval.

The first execution ledger get **51 notebooks: 20 pass, 22 fail, and dem block 9 because R no dey available**. Out of 42 Python notebooks, 20 finish at first; empty exercises dey inside those raw counts. Targeted reruns later confirm repaired solutions, restored starter structure, real Flask predictions, ONNX inference, the quiz application, and Docsify navigation. Empty starter wey pass na only parser/execution smoke check, e no mean say person complete the lesson.

Dem open nine focused fix PRs. GitHub later report say all nine don merge; the merges happen outside this session merge commands. Dem review all 25 pre-existing open PRs with head guard; dem update two runtime reviews after their long executions finish. The seven original issues still dey open with dispositions and drafted comments below.

### Top 10 risks and decisions wey remain

1. **Evaluation leakage:** dem resample classification data before the train/test split for the original source. #1069 na the main correction; the combined Python validation with #1070 pass, but e still need maintainer review.
2. **Cross-language qualification no complete:** dem no execute/render the nine R notebooks and nine Rmd sources. Python runs no fit certify R package compatibility and R-generated HTML.
3. **Legacy reinforcement APIs:** #1087's Gymnasium solution run, but migration still dey as existing functional PR wey need review. One stochastic run average 190.17 reward; e no prove say dem solve CartPole-v1.
4. **Security backlog wey never resolve:** the baseline get 26 Dependabot and 60 code-scanning alerts. Local clean audits for selected environments no close those alerts or prove say the whole repository dey safe.
5. **Generated R HTML:** 57 code-scanning alerts concern generated R HTML/vendor content. Generate am again with supported R toolchain and scan again; no edit bundled/minified libraries by hand.
6. **External data prerequisites:** hotel-review solutions need the Kaggle dataset wey dem obtain separately and the files wey dem derive from am. Dem no bypass authentication, licensing, or dataset-download prerequisites.
7. **ARIMA semantics:** hourly/tensor compatibility don repair, but README horizon/axes corrections inside #1072 still be separate review decision. No merge the extra-target table inside #1065.
8. **Link debt wey remain:** At first, 29 unique external targets return 404/410, and dem no fit verify 32. Dem replace eleven retired R quiz endpoints, but dem no rerun the complete link sweep on one final combined revision.
9. **Automated gates no complete:** current build workflows no qualify every Python/R solution, dataset prerequisite, and link for every PR. Repository auto-merge no dey enabled; dem no bypass am.
10. **Release provenance still dey use template artifacts:** dem don repair the SLSA output connection, but the workflow still dey create placeholder artifacts. Maintainer need choose real release subjects or retire the unused template.

### Environment and coverage

| Area | Result wey dem measure |
|---|---|
| Python | Isolated Python 3.11.14 environment; source execution inside disposable copies |
| Main tested stack | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Other runtimes wey dem test | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / container | `Rscript` no dey available; Docker Linux engine no dey available. No claim say R 4.x or devcontainer build don happen |
| Quiz integrity | 52 English quiz IDs, 156 questions, exactly one answer key for each question |
| Link inventory | 1,409 extracted link occurrences; 570 unique external URLs: 509 successful, 29 HTTP 404/410, 32 blocked/no fit verify; four internal targets truly missing |
| Docsify | Version 4.13.1 render; root sidebar get 19 links; regression-tools lesson navigation render with 15 sidebar links and quiz IDs 9/10 |
| Content review | Targeted technical review of failures, APIs, evaluation order, forecast semantics, and quizzes; e no be complete independent verification of every prose statement, chart, or author attribution |

Dependency/import inventory cover Python helpers and notebook cells, the Python requirements manifest, both npm manifests/lockfiles, and R library declarations. The counts and deprecated APIs below dey more reliable than assuming say dem independently pin or test every declared dependency.

## 2. Results for each lesson

The table show the difference between solution wey dem execute and starter wey still get exercises. **R blocked** mean say dem no qualify the R notebook or the matching Rmd. **N/A** mean say no matching notebook dey for that lesson, e no mean say dem independently certify the prose.

The broken-link column count unique external targets wey return 404/410 for the original snapshot inside that lesson tree. Zero no rule out blocked requests, soft-404 content, generic quiz-home links, or missing internal targets. Dem repair all 26 assessed English lesson README quiz pairs and check am against the live titles inside #1097.

| Lesson | Runs (Py/R) | Accuracy issues / limits | Outdated APIs | Broken links, baseline | Action |
|---|---|---|---|---:|---|
| 1. Introduction to ML | N/A / N/A | Three quiz concepts need more precise wording; no claim say all ML dey imitate brain | No issue establish for targeted prose review | 0 | #1104 change four English quiz strings |
| 2. History of ML | N/A / N/A | No targeted technical defect establish; dem no recheck historical claims against sources one by one | N/A | 0 | Dem repair quiz links; keep content review follow-up |
| 3. Fairness | N/A / N/A | Dem independently resolve replacement resources for responsible AI | Destinations for retired resources | 0 | #1046 review; repository policy reject auto-merge |
| 4. ML techniques | N/A / N/A | No targeted defect establish; e no be full accuracy certification | N/A | 0 | Dem repair quiz links |
| 5. Regression tools | Solution pass; restored starter smoke pass / R blocked | Empty starter need remain exercise, no be copied solution | No Python solution blocker | 1 | #1096 don merge; R validation still necessary |
| 6. Regression data | Python starter/solution pass / R blocked | No new execution defect establish | Dem find no blocking Python API | 0 | Keep the difference between solution output and beginner exercise |
| 7. Linear / polynomial regression | Python pass / R blocked | The proposed replacement inside #1057 dey point to log-transform section | Resource link, no be model API | 3 | Dem post inline polynomial-anchor suggestion; #1048 cover several R links/images |
| 8. Logistic regression | Python pass / R blocked | No new execution defect establish | The removed pandas documentation target need replacement wey match am well | 1 | Preserve model semantics; finish R/link qualification |
| 9. UFO web app | Solution pass; starter smoke pass / N/A | Real prediction/feature-order tests pass after validation/setup fixes; no accuracy claim | Warnings still dey inside unchanged training notebook | 0 | #1096 and #1100 don merge |
| 10. Introduction to classification | Solution pass; dem rerun am with candidate fixes too / R blocked | SMOTE suppose come after dem split the original data; dem need regenerate old balanced CSV | Correction to evaluation order, no be just syntax | 2 | #Dem review 1069; four combined Python solution runs pass |
| 11. First classifiers | Baseline fail; candidate solution pass / R blocked | Preserve clear OvR intention as dem remove deprecated argument | Dem remove `multi_class` | 3 | #1070 + #1069 combined run pass; no be independent PR-head CI |
| 12. More classifiers | Solution pass; candidate rerun pass / R blocked | E inherit classification data/evaluation-order issue | No separate blocking API establish | 2 | #1069; R and source links still need qualification |
| 13. Applied classification | Solution pass; native and browser ONNX inference pass / N/A | Same data-leakage concern; inference smoke no be accuracy validation | Existing browser CDN runtime load the model too | 0 | #Dem review 1069; soy-sauce vector produce `japanese` for both runtimes |
| 14. Visualize clustering | Baseline fail; full repaired solution pass / R blocked | Restrict correlation to numeric features | `corr` mixed types; seaborn `FacetGrid(size=...)` | 3 | #1098 don merge; numerical/plot invariants pass |
| 15. K-means | Baseline fail; full repaired solution pass / R blocked | Tester notebook wrongly classify continuous target; dem no redesign am on purpose | Positional seaborn `lineplot`; prose cell mark as Python | 2 | #1098 don merge; elbow/cluster checks pass; tester need modelling decision |
| 16. Introduction to NLP | N/A / N/A | Person need install NLTK resources as well as Python packages | Corpus/resource prerequisites | 0 | No treat package installation as corpus installation |
| 17. NLP tasks | N/A / N/A | No targeted execution claim for examples wey only be prose | Retired external corpus/resource target | 1 | Choose replacement resource with care |
| 18. Translation / sentiment | Baseline no get local text; all six solution cells later pass with prerequisites / N/A | Public-domain book + `punkt_tab` required; replacement translation service return rate limiting | Dem remove `TextBlob.translate()` inside prose | 0 | #1071/#1062 review; dependency approval still dey unresolved privately |
| 19. Hotel reviews 1 | Starter smoke pass; solution block by prerequisite / N/A | Kaggle dataset required; dem no qualify full solution | No API conclusion apart from data blocker | 0 | #1096 don merge; obtain dataset wey permitted and rerun |
| 20. Hotel reviews 2 | Starter smoke pass; three solutions block by prerequisite / N/A | Source/filtered hotel data required; output accuracy no verify | No API conclusion apart from data blocker | 0 | #1096 don merge; run all stages after permitted data preparation |
| 21. Introduction to time series | Baseline fail; full repaired solution pass for 46.25s / N/A | Dem verify exact preservation of 26,304 input rows | Uppercase hourly frequency | 0 | #1101 don merge; e cover all helper copies |
| 22. ARIMA | Baseline fail; full compatibility solution pass for 581.67s / N/A | Horizon/prose/axes issue still dey separate; reported MAPE depend on the run | `H` frequency, dem remove `as_matrix` | 0 | #1101 don merge; #1072 dem review, #1065 request changes |
| 23. SVR | Baseline fail; solution pass for 45.81s / N/A | The working notebook stop here on purpose `x_train, y_train = None`; this no be defect for completed solution | Dem remove `as_matrix`, hourly defaults | 0 | #1101 don merge; feature-name warning still dey |
| 24. Q-learning | Baseline fail; both candidate solutions pass / N/A | Main run take 78.5s, assignment take 156.9s; stochastic timing and outputs no be deterministic guarantees | Dem remove `np.float`; README indentation | 0 | #1088 dem review with final full-run evidence |
| 25. Gym | Baseline fail; full candidate solution pass for 1,207.9s / N/A | 100,000 training episodes; mean evaluation reward 190.17/100 episodes, no claim say task don solve | Gym to Gymnasium; reset/step/render APIs | 1 | #1087 dem review; combine #1082; dem no check desktop UI |
| 26. Real-world applications | N/A / N/A | No targeted technical defect establish | Retired deployment/segmentation resources | 2 | Dem repair quiz links; resource curation still remain |
| Extra debugging postscript | N/A / N/A | No defined English quiz pair; no invent or reuse assessment IDs wey no relate | N/A | 0 | Curriculum owner need decide whether na assessed lesson or unassessed postscript |
| Atam fɔ PyTorch fundamentals | Full notebook pass in 18.6s / N/A | Execution no be full pedagogical/content certification | No blocking API for PyTorch we test | See root inventory | Keep am separate from the 26 classic-ML assessments |

All 27 lesson/postscript README file get assignment/challenge/review or knowledge-check markers. This structural check no prove say each exercise get good quality or complete. Root navigation list 25 numbered lessons and two postscripts, while the repository describe 26 assessed lessons; clarify how dem present am without changing author credits or inventing assessments.

### Application checks

The Flask repair get ten focused tests wey dey use model trained from the actual solution notebook inside temporary data tree. Dem cover valid/reordered/decimal features, correct cardinality, missing/extra/duplicate/nonnumeric/nonfinite/out-of-range input, inclusive boundaries, model location from foreign working directory, missing-model guidance, and non-debug direct startup. Dem no replace the old tracked pickle or present am as portable model.

The applied-classification ONNX model load for ONNX Runtime 1.32.0 and return `thai` for float32 zero-vector smoke input wey get shape `(1, 380)`. The real browser application too load im CDN runtime/model: when dem select soy sauce e produce `japanese`, wey match native inference with feature 327 set. Empty selection produce the expected validation message, and no inference error show for capture. These na loading/input/output and UI smoke checks, no be accuracy or validation of every input combination.

## 3. Issue triage

We fetch all seven open issues with `gh issue list --state open --limit 500` plus structured fields. All seven still valid for the relevant original baseline; nobody silently close dem as stale or mark dem fixed just because candidate PR dey.

The comments wey follow na drafts, dem never post as issue comments. Labels na recommendations, no be claim say dem apply the labels. No vulnerability information suppose dey inside these public issue comments.

| # | Title | Category | Reproduction / status | Action we recommend |
|---|---|---|---|---|
| #1084 | Assignment dataset link no dey work (Poetic license / Emily Dickinson) | Broken link / data prerequisite | Valid; PoetryDB replacement endpoint return 446 poem records and local sentiment smoke test pass | Link #1085; maintainer make review, then close am when dem merge am/confirmed |
| #1081 | 8-Reinforcement/2-Gym Out of Date | Bug / dependency | Old API failure still valid; #1087 candidate dey run finish | Join together #1087/#1082; no merge migration automatically |
| #1063 | 7-TimeSeries/2-ARIMA Bugs | Content / forecast correctness | Valid horizon/plot issue, separate from pandas compatibility repair | Review #1072; prefer am over #1065; keep am open until dem verify semantic fix |
| #1061 | translate function no dey for textblob | Bug / removed API | Valid with current TextBlob; proposed replacement hit rate limiting | Join together #1071/#1062; dependency decision still private |
| #1059 | multi_class used for tutorial don depreciate for sklearn 1.5 | Bug / removed API | Current solution fail; explicit-OvR candidate pass | Review #1070 with #1069; prefer am over #1060 |
| #1056 | Polynomial regression example link don old | Broken link | Valid; proposed new page dey work but e subsection no correct | Apply inline suggestion for #1057; good small documentation task, active PR don dey |
| #1055 | SMOTE before train_test_split dey contaminate evaluation | Content / evaluation correctness | Valid; synthetic samples no suppose enter test distribution | Review #1069, generate data again and review metrics; no be good-first-issue modelling change |

**Draft for #1084:** "Thanks say you report am. The assignment corpus link need replacement. I check the PoetryDB endpoint wey dem propose for #1085: the JSON show titles and poem lines, and the saved-file/TextBlob sentiment example dey run. Abeg review that focused replacement; this issue suppose remain open until dem merge and confirm the assignment update."

**Draft for #1081:** "I confirm am with current dependencies. The full #1087 solution now dey run with Gymnasium, including im 100,000 training episodes and GIF output for headless environment. This confirm say e dey execute, no be say task don solve or desktop rendering work. Abeg join the overlapping #1082 changes together and close this one only after dem review and merge the migration."

**Draft for #1063:** "I confirm am. The compatibility repairs for #1101 no solve the README forecast-target and plotting semantics by themselves. #1072 dey handle those concerns; #1065 instead add one extra target for three-step horizon. Abeg verify horizons 1 and 3, and make README and solution match before dem close this."

**Draft for #1061:** "I confirm am: current TextBlob no longer get translate(). #1071 get separate translation dependency, while #1062 make the old call no dey execute. The live replacement request hit rate limit during review, so we no dey report am as fully qualified. Abeg agree on supported optional-service approach before dem close this."

**Draft for #1059:** "I confirm am for current scikit-learn environment. When dem apply #1070 and the separate evaluation-order correction for #1069 together, all four Python classification solutions dey execute. This evidence come from combined patch, no be independent PR-head CI. Abeg review the explicit OneVsRestClassifier change instead of keeping the obsolete primary call."

**Draft for #1056:** "I confirm am. The proposed replacement page for #1057 dey exist, but im fragment choose log transformation instead of polynomial examples. Inline suggestion don dey point to the live polynomial-regression-examples section. Abeg apply that focused correction and make generated translations sync again from English."

**Draft for #1055:** "I confirm am. Splitting after resampling dey spoil the evaluation distribution. #1069 move resampling go training data; all four Python solution notebooks dey execute with am and #1070. Abeg generate the original unbalanced cleaned CSV again instead of reusing one wey don already balance, and review the held-out metrics wey come out before dem close this."

## 4. Pull-request review

The original inventory use `gh pr list --state open --limit 200`. Dem review all 25 existing PRs for scope, head revision, checks, CLA, conflicts/merge state, generated translations, and age. Dem post reviews only after confirming say the PR still open for the inspected head; the wrong polynomial anchor get actual inline GitHub suggestion.

The CI column below get the checks wey GitHub report for the captured snapshot. CLA or CodeQL check wey pass no mean say notebook execution pass. Original merge metadata report say e fit merge but e dey blocked/review-required; later list responses sometimes return `UNKNOWN`, wey no be evidence say conflict or review gate don disappear.

Age and inactivity na UTC calendar-day difference up to 9 December 2026, using creation/update times wey dem capture before posting these reviews. Dem no be elapsed-hour measurements or reason to close valid fix automatically.

<!-- PR_TABLE -->

| # | Title | Age / days wey no activity | CI snapshot | Risk | Decision / actual review |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Fix np.float wey dem remove and indentation error for 1-QLearning | 8 / 8 | license/cla: SUCCESS | Functional lesson change | Full candidate pass; human review; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Move 2-Gym lesson from old Gym go Gymnasium | 8 / 8 | license/cla: SUCCESS | Functional migration; learning no dey deterministic | Full candidate pass; join together #1082; human review; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Fix hourly data loading for pandas 3 | 8 / 8 | license/cla: SUCCESS | Partial compatibility coverage | Recommend close; merged one don replace am #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Restore poetry corpus wey people fit download for NLP sentiment assignment | 13 / 13 | license/cla: SUCCESS | Small data-resource documentation change | Endpoint/check local sentiment; maintainer decision; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Update clustering README code | 19 / 19 | license/cla: SUCCESS | Workflow scope dey mixed; notebook no valid | Request changes; split am/remove changes wey another one don replace; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Move Gym examples go Gymnasium | 31 / 18 | license/cla: QUEUED | Functional migration dey overlap | Join together with #1087; dem never execute separate head; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | chore(i18n): sync translations with latest source changes | 33 / 32 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; license/cla: QUEUED; CodeQL: SUCCESS | Generated translations; e no dey inside edit scope | Translation maintainer make review; no automatic merge; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Correct ARIMA forecast targets and plotting axes | 33 / 0 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; CodeQL: SUCCESS; license/cla: SUCCESS | Forecast correctness | Suggest horizon/plot validation; human review; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Replace TextBlob translation API wey dem remove | 33 / 0 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; CodeQL: SUCCESS; license/cla: SUCCESS | New service/dependency; runtime rate limit | Suggested changes; private dependency decision still dey pending; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Replace LogisticRegression wey don depreciate multi_class parameter | 33 / 0 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; CodeQL: SUCCESS; license/cla: SUCCESS | API wey dem remove; maintain OvR semantics | Combined Python runs pass; human review; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Apply SMOTE only after splitting training and test data | 33 / 0 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; CodeQL: SUCCESS; license/cla: SUCCESS | Evaluation leakage / metrics | Combined Python runs pass; human/R review; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Fix ARIMA lesson output table and plotting | 33 / 33 | license/cla: SUCCESS | Fourth target no correct | Request changes; prefer #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Fix TextBlob translate example for 3-Translation-Sentiment | 35 / 33 | license/cla: SUCCESS | Exercise still no dey execute | Join supported approach with #1071; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Fix: multi_class parameter don depreciate bug | 38 / 32 | license/cla: SUCCESS | Obsolete main call still dey | Request changes; prefer #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Fix broken polynomial regression examples link (#1056) | 41 / 33 | license/cla: SUCCESS | Wrong subsection destination | Request changes; inline replacement don post; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | license/cla: QUEUED | Unintegrated unrelated root project | Recommend close am or make separate scoped proposal; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Fix empty notebook by restoring valid JSON structure (#1010) | 62 / 33 | license/cla: QUEUED | Worked solution don replace learner exercise | Recommend close; superseded by #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Fix broken image paths and links for R solution notebooks | 63 / 33 | license/cla: SUCCESS | Documentation links for R sources | Suggest rebase; R render no dey available; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Point STAT 501 Polynomial Regression Examples link to the current page | 72 / 33 | license/cla: SUCCESS | Generated translations; wrong subsection | Request changes; join English fix together; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Replace Microsoft Responsible AI link wey retire | 72 / 26 | license/cla: SUCCESS | Small resource-link change | Guarded auto-merge reject am; maintainer decision; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | fix deprecated pandas as_matrix usage | 88 / 33 | license/cla: SUCCESS | Partial/duplicate helper change | Recommend close; superseded by #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Add quickstart for GitHub Codespaces and roadmap for curriculum tracks to README | 88 / 33 | license/cla: SUCCESS | Big setup/roadmap addition | Suggested split/requirements clarification; owner review; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | fix(docs): update text formatting for 2-Regression tools notebook | 90 / 33 | license/cla: QUEUED | Worked example don replace starter | Recommend close amebo don supersede am #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Replace as_matrix() with to_numpy() for arrays | 121 / 33 | license/cla: SUCCESS | Duplicate change to central helper | Recommend close amebo don supersede am #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Replace as_matrix() with to_numpy() for compatibility | 121 / 33 | license/cla: SUCCESS | Na only one local helper | Recommend close amebo don supersede am #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Merge actions

Di only merge attempt get guard `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, after checking the small scope and where the replacements go. GitHub reject am because auto-merge no dey enabled for this repository. No immediate merge, another merge API, force push, or protection bypass happen after that.

This session no automatically merge any major-version migration, workflow change, generated translation PR, or substantial modelling change. GitHub later report say e merge newly opened fix PRs; their current states dey listed below, without saying na this review do those external merge actions.

## 5. Security findings and limits

Dem keep sensitive scanner records and research about applicability for private session artifacts. Dem no file any vulnerability details for public issues. The private MSRC-focused triage draft **no be** advisory wey dem submit, and e no claim say dem don confirm scanner findings as vulnerabilities wey person fit exploit.

The baseline get **26 open Dependabot alerts** (3 critical, 8 high, 13 medium, 2 low), **60 open code-scanning alerts** (43 high, 17 medium), and the captured API response return no secret-scanning alert records. The counts from different scanners fit overlap, so no suppose add dem together as number of different vulnerabilities wey person fit exploit. Empty secret-scanning response no prove say no secret dey for history.

| Severity | Area | Finding / evidence status | Fix or next action | PR |
|---|---|---|---|---|
| CRITICAL / HIGH / MEDIUM / LOW, scanner-assigned | Dependency alerts | 26 baseline alerts; dem never establish which ones affect the whole repository or whether dem don close | Scan merged graphs again; privately triage the remaining alerts for specific manifests | #1102 replace the quiz graph, e no replace every repository dependency |
| HIGH / MEDIUM, scanner-assigned | Code scanning | 60 baseline alerts; 57 concern generated R HTML/vendor content | Generate again with supported R toolchain and scan again; privately assess the remaining first-party records | No dismiss everything or manually patch minified library |
| Dependency audit finding, no claim say person exploit am | Quiz npm graph | Original audit: 41 findings; new locked graph: no finding reported | Clean install, build, lint, focused tests and full browser sweep all pass | #1102 |
| LOW hardening | Existing workflow token scopes | Lock/SLSA build no get clear minimum scopes | Issue-lock job limited to writing issues; default build permission don become read-only; existing provenance scopes remain | #1103 |
| LOW correctness / integrity | Provenance workflow output | Hash step produce different key from the one wey the job output consumer expect | Connect the key wey dem emit `digests` and check the real file hashes | #1103; dem still need make decision about real release subjects |
| Hardening, no remote exploit don establish | Local Flask tutorial | Input/setup/debug behaviour no solid; dem only observe trusted local model loading | Named finite/features wey dem range-check, clear errors, fixed model path and startup without debug | #1100 |
| Applicability no confirm | Optional validation-only dependency | An old advisory range wey no get upper limit cause one more flag; dem no establish malicious behaviour for later versions | Dem remove the addition without hiding the advisory; restored environment audit show zero; private follow-up remain | This review no add any new dependency from that experiment |
| No verify | Root PDF tooling | Root npm audit fail with "must provide string spec" through both configured and direct registry attempts | Fix/reproduce the audit/tooling graph separately; no be clean result | Maintainer follow-up |

All five current workflows dem inspect already use commit-SHA action references. Bounded source review no establish any use of `pull_request_target` or direct interpolation of untrusted event expressions into shell commands. This no be full guarantee for future workflow changes or inside third-party actions.

The final isolated-environment `pip-audit` reports say known vulnerabilities dey zero **after dem remove the optional validation-only dependency**. E no prove say earlier execution safe, establish artifact provenance, audit every possible learner installation, or replace GitHub alert triage. Create disposable validation environments again before doing more work with untrusted dependencies.

### Security-review summary format

The confirmed hardening observation below na low severity; e no be newly shown vulnerability wey person fit exploit. Scanner-only records remain separate from this source-level observation.

| # | Severity | File | Lines | Vulnerability | Confidence |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ LOW | `.github/workflows/lock.yml` | 10-11, fixed scope | Minimum token scope no dey explicit; dem don correct am | 10/10 for configuration observation |

The maintainer choose "Fix all issues" during the review. Dem implement the fixes with clear scope above; scanner applicability wey remain unresolved, R regeneration and environment qualification still open, instead of pretending say dem fix vulnerabilities.

## 6. Fix PRs wey dem open

Each fix use separate branch/theme and keep the repository full translation PR template with N/A context. The English quiz source for `quiz-app/src/assets/translations/en.json` no be generated root translation. Dem no edit non-English quiz source files.

The states below na live snapshots, no be promise for wetin go happen later. Full evidence and remaining limits dey inside each PR body; update the report instead of quietly treating every later repository change as part of this review.

<!-- FIX_PR_TABLE -->

| PR | Theme | Live state | Validation |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Restore four valid empty starter notebooks | MERGED | Four nbformat/link/nbconvert smoke checks |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Link 26 English README quiz pairs | MERGED | 52 live titles/IDs; exact content-only allowlist |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Clustering pandas/seaborn compatibility | MERGED | Two complete solutions plus plot/cluster invariants |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Fix old quiz links for English R sources | MERGED | 14 files / 22 substitutions; 11 live endpoint titles |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Flask prediction inputs and local setup | MERGED | 10 regression tests with real model |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Time-series helper/loader compatibility | MERGED | Five helpers, three focused tests, three complete solutions |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Quiz Vue/runtime/build alignment | MERGED | Clean install, audit, tests/lint/build and full DOM sweep |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Workflow scopes and provenance output | MERGED | Real Bash hash pipeline and YAML/pin invariants |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Introductory English quiz accuracy | MERGED | Na four strings only; quiz integrity/lint/build |

Important outcome checks:

- Four starter files wey get zero bytes don turn valid empty format-4 notebooks. All four pass nbformat and nbconvert smoke checks; dem no copy finished solutions or external datasets into the exercises.
- All 52 assessed English README quiz endpoints return HTTP 200 **and the quiz H1 wey dem expect**, no be SPA fallback alone. The R-source follow-up fix 22 substitutions across 14 files and check all 11 different endpoint titles; e no claim say dem run R.
- The two clustering solutions run after fixes for numeric correlation, modern seaborn and cell types. Dem check ten elbow values wey no increase and full assignment to three clusters.
- All five time-series loader/helpers keep exact hourly values and tensor invariants, including multiple horizons. The three complete solutions pass; the limits for existing feature-name/covariance/warning filters dey recorded for #1101.
- The final quiz production DOM sweep complete all 52 English quizzes, 156 correct answer clicks, 52 checks for incorrect-answer feedback, one quiz for each of seven locales, route resets, direct French locale initialization, fallback to inherited locale keys and unknown-route rendering. Subdirectory deployment too render French content with the correct router/asset base.
- The later correction to four quiz strings pass integrity tests, lint and build. No suppose misrepresent the earlier 52-quiz browser sweep as if e happen after those later wording edits.

## 7. Decisions and follow-up for human maintainers

This review no quietly close issues, delete branches wey other contributors own, change authorship/or licensing, or manually edit generated translations. The remaining items na real limits around validation/and ownership, no be claims say missing prerequisites must mean code get defect.

The next qualification suppose use one combined revision after dem review and merge the fixes. No calculate new all-green total by adding runs from different branches, environments, datasets and execution policies.

| Decision / work | Required outcome |
|---|---|
| Classification modelling | Review #1069/#1070 together, generate the unbalanced source CSV again, rerun Python and R, and assess held-out metrics |
| ARIMA semantics | Review #1072 after #1101; test horizons 1/3 and plots; close the wrong extra-target alternative only after everybody agree |
| Reinforcement migration | Consolidate #1087/#1082, inspect desktop rendering, document learning performance wey no deterministic; consider #1088 separately |
| Translation exercise | Choose one supported optional service/dependency after private dependency review and rate-limit handling; consolidate #1071/#1062 |
| R toolchain | Provide R 4.x, CRAN packages and an R Jupyter kernel; run nine R notebooks and render all nine Rmd sources |
| Generated R HTML | Generate again and rescan; keep scanner applicability evidence private |
| Hotel datasets | Get data according to its terms, generate the prerequisite filtered files, then run every hotel-review stage |
| Missing internal/resource links | Review #1048, apply #1057 inline correction, and select the remaining external resources wey appendix list |
| Assessment structure | Decide whether debugging na part of assessment; reconcile 25 numbered lessons + postscripts with the 26-assessment presentation; deliberately sync localized quiz source |
| Release/PDF tooling | Replace SLSA placeholder subjects with real artifacts or remove the unused template; reproduce root PDF build/audit before claiming say dem support am |
| Merge policy | Keep the current ban, or clearly enable auto-merge through the repository normal policy; no bypass am ever |
| Content completeness | Finish independent review of chart/prose/author/Python-R availability; structural marker scans and execution no certify every explanation |

### Suggested CI, dem never implement or merge am

Suggest separate PR/for weekly qualification workflow on `pull_request` and weekly schedule, with read-only default permissions, SHA-pinned actions, bounded concurrency/timeouts and uploaded failure evidence. E suppose run clean install for quiz/tests/lint/build and generated-asset checks, link checks, completed Python solutions through nbconvert, and R notebooks/Rmd inside configured R 4.x job.

Classify starter placeholders separately from completed solutions. Make requirements for external datasets clear and use cached fixtures wey permission allow or jobs wey get data; no ever manufacture green result by skipping failed code cells, globally suppressing warnings, or quietly using another dataset. Keep credentials and gated datasets out of fork-PR execution. This umbrella workflow na proposal only; #1103 edit two existing workflows, e no be this proposed new gate.

## Evidence and dependency appendix

Dem keep machine-readable evidence inside private session artifacts: baseline inventory, all 51 notebook results/timings/logs, extracted link results, final browser results, candidate-PR runs, workflow hash checks, dependency versions/and outdated results and posted review IDs. Raw security-alert JSON, private advisory notes and downloaded corpus data **no dey** committed with this report.

The generated sections below show only non-sensitive execution/dependency/and link evidence. Dem intentionally keep blocked or failed checks instead of replacing dem with summary wey look successful.

<!-- GENERATED_EVIDENCE -->

### A. Dependency inventory and version decisions

Dem match the Python imports below to distributions where dem fit. Standard-library and repository-local modules dey separate; lexical import inventory no fit find every possible dynamically loaded dependency. Installed versions describe the isolated review environment, no be universal lockfile wey dem commit.

The machine-readable [dependency inventory](../../REVIEW_DEPENDENCIES.json) get import mappings for each source/and R-package mappings, every entry for both npm lockfiles (without registry credentials/URLs), direct manifests, requirements and isolated validation environment. Lockfile SHA-256 values connect that inventory to the files dem inspect.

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

Na only Python requirements file we find wey dey tracked inside this scope be `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, and dem no pin any version. Other lessons dey rely on instruction/imports instead of one complete lockfile wey dem share.

**R direct package inventory:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Dem no check versions/or whether dem don old without R; packages wey these meta-packages install as dependencies no get separate pins for here.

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

Dem check both the root lockfile and quiz lockfiles. The root PDF manifest declare docsify-to-pdf 0.0.5; the registry still report 0.0.5 as the latest, but that no prove say im dependency graph or PDF execution dey safe. The audit failure still never resolve.

| Quiz dependency wey npm outdated report | Current | Wanted | Registry latest |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/Dem no adopt compiler 3.6 RC and Vue I18n 12 alpha. Router 5 and ESLint 10 na other candidates for major-version upgrade; dem no quietly upgrade dem or present dem as tested by Router 4 / ESLint 9 validation. All the declared ranges wey dey now dey satisfied. The only installed Python package wey dem report as outdated na mpmath 1.3.0, compared with 1.4.1; installed SymPy need `mpmath>=1.1.0,<1.4`, so upgrading am without checking go break that requirement.

**Deprecated/interfaces wey dem reproduce after removal:** sklearn `multi_class`hourly for pandas `H` and `as_matrix`for NumPy `np.float`wey get mixed types `corr`for seaborn `FacetGrid(size=...)` and positional `lineplot`for TextBlob `translate`for old Gym reset/step/render contracts. No `mean_squared_error(squared=...)` call dey inside the English time-series sources we inspect, so dem no make any replacement by guesswork.

**Browser/CDN dependencies:** Dem see Docsify 4.13.1 running. The cuisine HTML dey refer to ONNX Runtime Web 1.9.0. The browser app itself load that runtime/model, reject when selection empty, and return japanese for soy sauce, just like native ONNX inference. These smoke checks no prove say every combination and accuracy dey correct, CDN integrity dey intact, or future browser versions go work.

### B. Original notebook execution ledger

These na the original baseline results, no be updated totals after separate fixes. Durations na measurements for each notebook process; dem no add up to wall-clock time.

| Notebook | Baseline result | Seconds |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | fail | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | R unavailable blocked | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | pass | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | pass | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | R unavailable blocked | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | pass | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | pass | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | R unavailable blocked | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | pass | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | pass | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | R unavailable blocked | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | pass | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | fail | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | pass | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | pass | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | R unavailable blocked | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | pass | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | pass | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | R unavailable blocked | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | fail | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | pass | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | R unavailable blocked | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | pass | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | pass | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | pass | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | pass | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | R unavailable blocked | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | fail | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | pass | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | R unavailable blocked | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | fail | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | fail | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | fail | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | fail | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | fail | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | fail | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | fail | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | fail | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | fail | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | fail | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | pass | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | fail | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | pass | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | fail | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | fail | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | fail | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | fail | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | fail | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | fail | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | fail | 41.7 |
| `PyTorch_Fundamentals.ipynb` | pass | 18.6 |

Dem also list the nine Rmd sources, but dem no render dem. Raw errors, warnings and executed copies still dey private. Some original notebooks dey hide warnings internally, so warning capture no complete. Windows/Jupyter event-loop notices and nonfatal model warnings no classify as successful deprecation fixes.

### C. External targets wey dey return 404/410 for baseline

HTTP status na snapshot; e no prove say dem don retire am forever. Dem show URLs as code so this evidence appendix no go present known-bad destinations as learning links wey dem recommend. Dem replace eleven retired R quiz targets with #1099; the other baseline targets still need curation/and revalidation.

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

Na paths wia regression R notebook image dem dey, wey cause four internal references miss (`../images/slope.png`, `../images/calculation.png`) and missing `https://` for janitor URL inside R notebook and Rmd. #1048 cover these ones and related paths from earlier lessons; dem no count am as something wey don already merge.

### D. Command groups wey person fit reproduce and dia limits

The session scripts wey dem keep record exact arguments and how dem prepare disposable copies. The ones wey follow na command groups, e no mean say every optional command don pass.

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

Quiz commands wey dey above pass for the new graph; the production asset test pass two times. The documented `/ml-test/` base-path build and browser route pass too. The old frozen PR-1089 proxy harness no be general Vite test, and dem no present am as something wey the new application don pass.

Candidate classification/reinforcement executions use disposable copies. Dem leave installation commands out so dem no go change the shared validation environment; mixed installation/import cells still get dia imports. Dem no shorten training loops. The first Gym failure wey happen because imports skip, and the Q-learning timeout wey happen because the budget short, na harness/budget problems; dem record the final full-run results separately, dem no wipe dem out.

The sentiment solution later pass all six cells after dem prepare local public-domain Project Gutenberg book 1342 and install the NLTK `punkt_tab` resource. Dem no commit that local fixture, and e no be the same as successful request to external translation service, wey rate limit stop.

Root npm audit fail; R render/kernel runs, container build, full hotel-review solutions and one unified rerun of all content after the fixes never complete. Those gaps mean say dem no fit claim say everything don pass or all security issues don fix.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->