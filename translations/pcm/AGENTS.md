# AGENTS.md

Guidance for coding agents wey dey work for **Machine Learning for Beginners**. For the introduction wey be for people, read [README.md](README.md). Rules for people dey inside [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## No touch translations

`translations/`, `translated_images/` and any folder inside wey dem name `translations` or `translated_images` Co-op Translator dey generate am automatically.

- No ever edit, lint, run, validate, check links for, rename, move, or delete files for these paths.
- No translate content by hand. Edit only the English source; the translation pipeline go pick am up.
- No include these paths for any script, search, workflow path filter, or report wey you add.
- If pull request edit translated files by hand, ask make dem remove those changes.
- This rule still apply to folders inside wey applications dey use, including `quiz-app/src/assets/translations/`. No inspect or run commands wey go read files for these folders; treat am like say e no dey available, and report am if this one stop you from doing the check wey dem ask for.

## Project overview

Free 12-week course wey get 26 lessons on classic machine learning, for beginners. Each lesson dey use real data from cultures around the world, so keep the “travel around the world” theme, the lesson order, and the friendly tone.

| Folder | Topic |
| --- | --- |
| `1-Introduction/` | ML basics, history, fairness, techniques |
| `2-Regression/` | Regression with Python and R |
| `3-Web-App/` | Flask app wey dey serve one pickled model |
| `4-Classification/` | Classifiers, plus the ONNX app wey dey inside `4-Applied/` |
| `5-Clustering/` | Clustering |
| `6-NLP/` | Natural language processing |
| `7-TimeSeries/` | Forecasting with ARIMA and SVR |
| `8-Reinforcement/` | Q-learning and Gymnasium |
| `9-Real-World/` | Applications and responsible AI |
| `quiz-app/` | Vue 3 and Vite quiz app (52 quizzes) |
| `index.html` | Docsify site (no build step) |

Lesson folder normally dey contain `README.md`, `notebook.ipynb`, `solution/` (Python notebook and `solution/R/*.rmd`), `assignment.md` and `images/`. Make scikit-learn remain the main library. Deep learning belong to AI-for-Beginners, no be here.

## Setup commands

Check out only the English source (sparse checkout; run am once after you clone):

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

R environment (open the `.rmd` files for RStudio or VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Quiz app (Node.js 22.12 or newer). Under the translation exclusion rule, no start the app or run quiz tests/build: dem load the nested `quiz-app/src/assets/translations/` folder. CI dey install dependencies and lint only source files wey no be translations.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify site:

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF export (Node.js 22 or newer, plus Google Chrome or Microsoft Edge). `export-pdf.mjs` dey turn the lessons wey dey listed for `docs/_sidebar.md` into `pdf/readme.pdf`. E no ever read, link to, or request translation folders, and the browser fit load only local English images. E parse lesson HTML and clean out scripts and other active content, and the page dey render with JavaScript off. Set `PDF_BROWSER_PATH` to use another Chromium-based browser. `pdf/readme.pdf` na the published copy, so no commit PDF wey you regenerate with changes wey no relate to the work.

```bash
npm ci
npm run convert
```

Codespaces and dev containers: open the repository inside a Codespace. `.devcontainer/` dey provide Python and Node. Run the Python commands wey dey above once e start.

## Build and test commands

Run the commands wey match your change before you finish. CI dey use the same commands.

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
- **Links:** `lychee` dey check English Markdown. The workflow for `.github/workflows/validate-content.yml` show the exact arguments and exclusions. Fix or replace dead links. Add an exact URL to `.lycheeignore` only after you don confirm say the page dey live but e block automated checkers. Add anchor to each exception so other pages for the same host still dey checked.
- **Notebook skips:** `.github/scripts/run_notebooks.py` dey list samples wey no fit run unattended because dem be starters or dem need external datasets or packages. Any failure for notebook wey run go make validation fail; remove a skip once dem resolve wetin e need. The `LONG_RUNNING` table dey give the Gymnasium solution, wey dey train for about 5 to 7 minutes, longer timeout for each cell.

## Code style and content conventions

- Write Python to follow PEP 8, use clear names and short comments for tricky steps.
- Use current APIs: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` instead of `append`, assignment instead of `inplace=True`, `gymnasium` instead of `gym`, and no use NumPy aliases wey dem don remove, like `np.float` or `np.int`.
- For notebooks: clear outputs or run dem again so none get tracebacks or deprecation warnings. Set `random_state` for anything random so results fit repeat. No ever store secrets, tokens, or personal paths.
- Writing: make am easy for beginners, welcoming, and encouraging. Explain each term the first time e show, and build code from simple reach complex.
- Keep lesson structure: README, notebook, solution, assignment, and quizzes. Keep lesson numbers, quiz IDs, dataset names, and links as dem be. If you must rename anything, update every English reference.
- Accessibility: use meaningful alt text and descriptive link text (no be “here”), and put heading levels in the right order.
- Make sure README code snippets match exactly the notebook or solution code wey dem dey describe.

## Dependencies and security

- Python packages dey inside `requirements.txt` (learners), `requirements-dev.txt` (maintainers), and `requirements-onnx.txt` (the optional ONNX Runtime smoke-test dependency). The Flask lesson get `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node packages dey inside `package.json` (root, for PDF export: `marked`, `parse5`, wey dey parse lesson HTML so dem fit remove active content, and `playwright-core`, wey dey control an installed browser and no dey download anything) and `quiz-app/package.json`, each with a `package-lock.json`. Lockfiles must use public registry URLs.
- Check current versions on PyPI, npm, and the project release notes when you dey do the work. No rely on versions wey you just remember, and write down the source when you change a minimum version or pin.
- Update one theme at a time, run the matching commands wey dey above, and make sure `npm audit` no get high or critical findings.
- No ever commit secrets, API keys, tokens, or private URLs.
- Workflows dey use `permissions: contents: read` unless one job need more, and pin actions to a full commit SHA with the version for a comment.
- Dependabot dey open grouped weekly updates for pip, npm, devcontainers, Docker, and GitHub Actions (`.github/dependabot.yml`). Merge Dependabot pull request only when checks pass and the change na minor or patch update. Flag major updates for a maintainer.
- Pickle no dey safe for files wey you no trust. Load only models wey you train yourself, and keep the web apps as local learning demos.

## Pull request instructions

- Branch from `main` with short name like `fix/regression-lesson-3-typo`. No force-push to `main` or bypass branch protection.
- Title format: `[Section] Brief description`, for example `[Regression] Fix typo in lesson 5`.
- Make each pull request small and about one theme.
- For the description, talk about wetin change and why. Link issues with `Fixes #123`. Give credit to contributors wey their work you build on.
- Before you open am: run the commands wey relate wey dey above, check say links and images dey work, and confirm say no translation path change.
- Sign the Microsoft Contributor License Agreement and follow the [Code of Conduct](CODE_OF_CONDUCT.md).
- Changes to `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` and `CONTRIBUTING.md` need human maintainer make e review dem.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->