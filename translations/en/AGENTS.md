# AGENTS.md

Instructions for coding agents working in **Machine Learning for Beginners**. For the human introduction, read [README.md](README.md). Rules for people are in [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Translations are off limits

`translations/`, `translated_images/` and any nested folder named `translations` or `translated_images` are generated automatically by Co-op Translator.

- Never edit, lint, execute, validate, link-check, rename, move or delete files in these paths.
- Never hand-translate content. Edit the English source only; the translation pipeline picks it up.
- Keep these paths out of every script, search, workflow path filter and report you add.
- A pull request that hand-edits translated files should be asked to drop them.
- This rule also applies to nested folders used by applications, including `quiz-app/src/assets/translations/`. Do not inspect or run commands that read files in these folders; treat them as unavailable and report when that prevents a requested check.

## Project overview

A free 12-week, 26-lesson classic machine learning course for beginners. Each lesson uses real data from cultures around the world, so keep the "travel around the world" theme, the lesson order and the friendly tone.

| Folder | Topic |
| --- | --- |
| `1-Introduction/` | ML basics, history, fairness, techniques |
| `2-Regression/` | Regression with Python and R |
| `3-Web-App/` | Flask app that serves a pickled model |
| `4-Classification/` | Classifiers, plus the ONNX app in `4-Applied/` |
| `5-Clustering/` | Clustering |
| `6-NLP/` | Natural language processing |
| `7-TimeSeries/` | Forecasting with ARIMA and SVR |
| `8-Reinforcement/` | Q-learning and Gymnasium |
| `9-Real-World/` | Applications and responsible AI |
| `quiz-app/` | Vue 3 and Vite quiz app (52 quizzes) |
| `index.html` | Docsify site (no build step) |

A lesson folder normally holds `README.md`, `notebook.ipynb`, `solution/` (Python notebook and `solution/R/*.rmd`), `assignment.md` and `images/`. Keep scikit-learn as the core library. Deep learning belongs in AI-for-Beginners, not here.

## Setup commands

Check out the English source only (sparse checkout, run once after cloning):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Python environment (Python 3.11 or newer):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R environment (open the `.rmd` files in RStudio or VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Quiz app (Node.js 22.12 or newer). Under the translation exclusion, do not start the app or run quiz tests/build: they load the nested `quiz-app/src/assets/translations/` folder. CI installs dependencies and lints only non-translation source files.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify site:

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF export (Node.js 22 or newer, plus Google Chrome or Microsoft Edge). `export-pdf.mjs` turns the lessons listed in `docs/_sidebar.md` into `pdf/readme.pdf`. It never reads, links or requests translation folders, and the browser may load only local English images. Lesson HTML is parsed and cleaned of scripts and other active content, and the page renders with JavaScript disabled. Set `PDF_BROWSER_PATH` to use another Chromium-based browser. `pdf/readme.pdf` is the published copy, so don't commit a regenerated PDF with unrelated changes.

```bash
npm ci
npm run convert
```

Codespaces and dev containers: open the repository in a Codespace. `.devcontainer/` provides Python and Node. Run the Python commands above once it starts.

## Build and test commands

Run what matches your change before you finish. CI uses the same commands.

```bash
# Run every English notebook and check stored outputs
python .github/scripts/run_notebooks.py --timeout 300
# Fast check of stored outputs only (no execution)
python .github/scripts/run_notebooks.py --check-only

# Flask app: trains the model, then tests the home page and a prediction
python -m unittest discover -s 3-Web-App/1-Web-App/solution/web-app -p test_app.py -v

# ONNX app: model loads and makes one prediction
python -m pip install -r requirements-onnx.txt
python .github/scripts/smoke_onnx.py

# Quiz-app source lint only; do not run tests/build because they load excluded locale data
cd quiz-app && npm ci && npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'

# PDF export: sidebar order, link and image rewriting, and translation exclusions (run from the root)
npm ci && node --test .github/tests/pdf-export.test.mjs
```

- **R lessons:** install packages from `r-packages.txt` with `pak`, then render one with `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Links:** `lychee` checks English Markdown. The workflow in `.github/workflows/validate-content.yml` shows the exact arguments and exclusions. Fix or replace dead links. Add an exact URL to `.lycheeignore` only after confirming the page is live but blocks automated checkers. Anchor each exception so other pages on the same host are still checked.
- **Notebook skips:** `.github/scripts/run_notebooks.py` lists samples that cannot run unattended because they are starters or require external datasets or packages. Failures in every executed notebook block validation; remove a skip when its prerequisite is resolved. Its `LONG_RUNNING` table gives the Gymnasium solution, which trains for about 5 to 7 minutes, a longer per-cell timeout.

## Code style and content conventions

- Write Python to PEP 8 with clear names and short comments for tricky steps.
- Use current APIs: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` instead of `append`, assignment instead of `inplace=True`, `gymnasium` instead of `gym`, and no removed NumPy aliases such as `np.float` or `np.int`.
- Notebooks: clear or re-execute outputs so none contain tracebacks or deprecation warnings. Set `random_state` for anything random so results are repeatable. Never store secrets, tokens or personal paths.
- Writing: beginner-friendly, welcoming and encouraging. Define each term when it first appears, and grow code from simple to complex.
- Keep lesson structure: README, notebook, solution, assignment and quizzes. Keep lesson numbers, quiz IDs, dataset names and links stable. If you must rename something, update every English reference.
- Accessibility: meaningful alt text, descriptive link text (never "here"), and heading levels in order.
- Keep README code snippets identical to the notebook or solution code they describe.

## Dependencies and security

- Python packages live in `requirements.txt` (learners), `requirements-dev.txt` (maintainers), and `requirements-onnx.txt` (the optional ONNX Runtime smoke-test dependency). The Flask lesson also has `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node packages live in `package.json` (root, for the PDF export: `marked`, `parse5`, which parses lesson HTML so active content can be removed, and `playwright-core`, which drives an installed browser and downloads none) and `quiz-app/package.json`, each with a `package-lock.json`. Lockfiles must use public registry URLs.
- Look up current versions on PyPI, npm and the project's release notes at run time. Do not rely on remembered versions, and record the source when you change a floor or pin.
- Bump one theme at a time, run the matching commands above, and keep `npm audit` free of high and critical findings.
- Never commit secrets, API keys, tokens or private URLs.
- Workflows use `permissions: contents: read` unless a job needs more, and pin actions to a full commit SHA with the version in a comment.
- Dependabot opens grouped weekly updates for pip, npm, devcontainers, Docker and GitHub Actions (`.github/dependabot.yml`). Merge a Dependabot pull request only when checks pass and the change is a minor or patch update. Flag major updates for a maintainer.
- Pickle is not safe for untrusted files. Only load models you trained yourself, and keep the web apps as local learning demos.

## Pull request instructions

- Branch from `main` with a short name such as `fix/regression-lesson-3-typo`. Never force-push to `main` or bypass branch protection.
- Title format: `[Section] Brief description`, for example `[Regression] Fix typo in lesson 5`.
- Keep each pull request small and about one theme.
- In the description, say what changed and why. Link issues with `Fixes #123`. Credit contributors whose work you build on.
- Before you open it: run the relevant commands above, check that links and images work, and confirm no translation path changed.
- Sign the Microsoft Contributor License Agreement and follow the [Code of Conduct](CODE_OF_CONDUCT.md).
- Changes to `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` and `CONTRIBUTING.md` need a human maintainer's review.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
This document has been translated using AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). While we strive for accuracy, please be aware that automated translations may contain errors or inaccuracies. The original document in its native language should be considered the authoritative source. For critical information, professional human translation is recommended. We are not liable for any misunderstandings or misinterpretations arising from the use of this translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->