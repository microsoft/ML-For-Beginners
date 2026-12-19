# AGENTS.md

ਵਿੱਚ ਕੰਮ ਕਰਨ ਵਾਲੇ ਕੋਡਿੰਗ ਏਜੰਟਾਂ ਲਈ ਹਦਾਇਤਾਂ **Machine Learning for Beginners**. ਮਨੁੱਖਾਂ ਲਈ ਜਾਣ-ਪਛਾਣ ਵਾਸਤੇ, ਪੜ੍ਹੋ [README.md](README.md). ਲੋਕਾਂ ਲਈ ਨਿਯਮ [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) ਅਤੇ [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## ਅਨੁਵਾਦਾਂ ਨੂੰ ਨਾ ਛੇੜੋ

`translations/`, `translated_images/` ਅਤੇ ਕੋਈ ਵੀ ਅੰਦਰੂਨੀ ਫੋਲਡਰ ਜਿਸਦਾ ਨਾਮ `translations` ਜਾਂ `translated_images` ਹੋਵੇ, Co-op Translator ਵੱਲੋਂ ਆਪਣੇ ਆਪ ਤਿਆਰ ਕੀਤਾ ਜਾਂਦਾ ਹੈ।

- ਇਨ੍ਹਾਂ ਪਾਥਾਂ ਵਿੱਚ ਫਾਈਲਾਂ ਨੂੰ ਕਦੇ ਸੋਧੋ, ਲਿੰਟ ਕਰੋ, ਚਲਾਓ, ਜਾਂਚੋ, ਲਿੰਕ-ਜਾਂਚ ਕਰੋ, ਨਾਮ ਬਦਲੋ, ਹਿਲਾਓ ਜਾਂ ਮਿਟਾਓ ਨਾ।
- ਸਮੱਗਰੀ ਦਾ ਹੱਥੀਂ ਅਨੁਵਾਦ ਕਦੇ ਨਾ ਕਰੋ। ਸਿਰਫ਼ ਅੰਗਰੇਜ਼ੀ ਸਰੋਤ ਨੂੰ ਸੋਧੋ; ਅਨੁਵਾਦ ਪਾਈਪਲਾਈਨ ਇਸਨੂੰ ਆਪਣੇ ਆਪ ਲੈ ਲਵੇਗੀ।
- ਤੁਹਾਡੇ ਵੱਲੋਂ ਜੋੜੀਆਂ ਜਾਣ ਵਾਲੀਆਂ ਹਰ ਸਕ੍ਰਿਪਟ, ਖੋਜ, ਵਰਕਫਲੋ ਪਾਥ ਫਿਲਟਰ ਅਤੇ ਰਿਪੋਰਟ ਤੋਂ ਇਨ੍ਹਾਂ ਪਾਥਾਂ ਨੂੰ ਬਾਹਰ ਰੱਖੋ।
- ਜੇ ਕੋਈ ਪੁੱਲ ਰਿਕਵੈਸਟ ਅਨੁਵਾਦ ਕੀਤੀਆਂ ਫਾਈਲਾਂ ਵਿੱਚ ਹੱਥੀਂ ਸੋਧ ਕਰਦੀ ਹੈ, ਤਾਂ ਉਸ ਵਿੱਚੋਂ ਉਹ ਫਾਈਲਾਂ ਹਟਾਉਣ ਲਈ ਕਹੋ।
- ਇਹ ਨਿਯਮ ਐਪਲੀਕੇਸ਼ਨਾਂ ਵੱਲੋਂ ਵਰਤੇ ਜਾਂਦੇ ਅੰਦਰੂਨੀ ਫੋਲਡਰਾਂ 'ਤੇ ਵੀ ਲਾਗੂ ਹੁੰਦਾ ਹੈ, ਜਿਨ੍ਹਾਂ ਵਿੱਚ `quiz-app/src/assets/translations/`ਵੀ ਸ਼ਾਮਲ ਹੈ। ਇਨ੍ਹਾਂ ਫੋਲਡਰਾਂ ਵਿੱਚ ਫਾਈਲਾਂ ਪੜ੍ਹਨ ਵਾਲੀਆਂ ਕਮਾਂਡਾਂ ਦੀ ਜਾਂਚ ਨਾ ਕਰੋ ਅਤੇ ਨਾ ਹੀ ਚਲਾਓ; ਇਨ੍ਹਾਂ ਨੂੰ ਅਣਉਪਲਬਧ ਸਮਝੋ ਅਤੇ ਜੇ ਇਸ ਕਰਕੇ ਮੰਗੀ ਗਈ ਜਾਂਚ ਨਹੀਂ ਹੋ ਸਕਦੀ ਤਾਂ ਇਸ ਬਾਰੇ ਦੱਸੋ।

## ਪ੍ਰੋਜੈਕਟ ਦੀ ਜਾਣਕਾਰੀ

ਸ਼ੁਰੂਆਤ ਕਰਨ ਵਾਲਿਆਂ ਲਈ ਮੁਫ਼ਤ, 12 ਹਫ਼ਤਿਆਂ ਦਾ, 26 ਪਾਠਾਂ ਵਾਲਾ ਕਲਾਸਿਕ ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਕੋਰਸ। ਹਰ ਪਾਠ ਵਿੱਚ ਦੁਨੀਆ ਭਰ ਦੀਆਂ ਸਭਿਆਚਾਰਾਂ ਦਾ ਅਸਲ ਡਾਟਾ ਵਰਤਿਆ ਜਾਂਦਾ ਹੈ, ਇਸ ਲਈ “ਦੁਨੀਆ ਭਰ ਦੀ ਯਾਤਰਾ” ਵਾਲਾ ਵਿਸ਼ਾ, ਪਾਠਾਂ ਦਾ ਕ੍ਰਮ ਅਤੇ ਦੋਸਤਾਨਾ ਲਹਿਜ਼ਾ ਬਰਕਰਾਰ ਰੱਖੋ।

| ਫੋਲਡਰ | ਵਿਸ਼ਾ |
| --- | --- |
| `1-Introduction/` | ML ਦੇ ਮੂਲ ਸਿਧਾਂਤ, ਇਤਿਹਾਸ, ਨਿਰਪੱਖਤਾ, ਤਕਨੀਕਾਂ |
| `2-Regression/` | Python ਅਤੇ R ਨਾਲ ਰਿਗ੍ਰੈਸ਼ਨ |
| `3-Web-App/` | Pickle ਕੀਤੇ ਮਾਡਲ ਨੂੰ ਸਰਵ ਕਰਨ ਵਾਲੀ Flask ਐਪ |
| `4-Classification/` | ਕਲਾਸੀਫਾਇਰ, ਨਾਲ ਹੀ `4-Applied/` |
| `5-Clustering/` | ਕਲੱਸਟਰਿੰਗ |
| `6-NLP/` | ਕੁਦਰਤੀ ਭਾਸ਼ਾ ਦੀ ਪ੍ਰੋਸੈਸਿੰਗ |
| `7-TimeSeries/` | ARIMA ਅਤੇ SVR ਨਾਲ ਪੂਰਵ-ਅਨੁਮਾਨ |
| `8-Reinforcement/` | Q-learning ਅਤੇ Gymnasium |
| `9-Real-World/` | ਐਪਲੀਕੇਸ਼ਨਾਂ ਅਤੇ ਜ਼ਿੰਮੇਵਾਰ AI |
| `quiz-app/` | Vue 3 ਅਤੇ Vite ਕਵਿਜ਼ ਐਪ (52 ਕਵਿਜ਼) |
| `index.html` | Docsify ਸਾਈਟ (ਬਿਲਡ ਕਦਮ ਤੋਂ ਬਿਨਾਂ) |

ਇੱਕ ਪਾਠ ਫੋਲਡਰ ਵਿੱਚ ਆਮ ਤੌਰ 'ਤੇ ਇਹ ਹੁੰਦਾ ਹੈ `README.md`, `notebook.ipynb`, `solution/` (Python ਨੋਟਬੁੱਕ ਅਤੇ `solution/R/*.rmd`), `assignment.md` ਅਤੇ `images/`. scikit-learn ਨੂੰ ਮੁੱਖ ਲਾਇਬ੍ਰੇਰੀ ਵਜੋਂ ਵਰਤੋ। ਡੀਪ ਲਰਨਿੰਗ AI-for-Beginners ਲਈ ਹੈ, ਇੱਥੇ ਨਹੀਂ।

## ਸੈੱਟਅੱਪ ਕਮਾਂਡਾਂ

ਸਿਰਫ਼ ਅੰਗਰੇਜ਼ੀ ਸਰੋਤ ਦੀ ਚੈਕਆਉਟ ਕਰੋ (ਸਪਾਰਸ ਚੈਕਆਉਟ, ਕਲੋਨ ਕਰਨ ਤੋਂ ਬਾਅਦ ਇੱਕ ਵਾਰ ਚਲਾਓ):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Python ਵਾਤਾਵਰਣ (Python 3.11 ਜਾਂ ਇਸ ਤੋਂ ਨਵਾਂ):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R ਵਾਤਾਵਰਣ (ਖੋਲ੍ਹੋ `.rmd` RStudio ਜਾਂ VS Code ਵਿੱਚ ਫਾਈਲਾਂ):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

ਕਵਿਜ਼ ਐਪ (Node.js 22.12 ਜਾਂ ਇਸ ਤੋਂ ਨਵਾਂ). ਅਨੁਵਾਦ ਬਾਹਰ ਰੱਖਣ ਦੇ ਨਿਯਮ ਅਧੀਨ, ਐਪ ਚਾਲੂ ਨਾ ਕਰੋ ਅਤੇ ਕਵਿਜ਼ ਟੈਸਟ/ਬਿਲਡ ਨਾ ਚਲਾਓ: ਇਹ ਅੰਦਰੂਨੀ `quiz-app/src/assets/translations/` ਫੋਲਡਰ ਲੋਡ ਕਰਦੇ ਹਨ। CI ਸਿਰਫ਼ ਗੈਰ-ਅਨੁਵਾਦ ਸਰੋਤ ਫਾਈਲਾਂ ਦੀਆਂ ਨਿਰਭਰਤਾਵਾਂ ਇੰਸਟਾਲ ਕਰਦਾ ਹੈ ਅਤੇ ਉਹਨਾਂ ਨੂੰ ਲਿੰਟ ਕਰਦਾ ਹੈ।

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify ਸਾਈਟ:

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF ਐਕਸਪੋਰਟ (Node.js 22 ਜਾਂ ਨਵਾਂ, ਅਤੇ Google Chrome ਜਾਂ Microsoft Edge). `export-pdf.mjs` ਵਿੱਚ ਸੂਚੀਬੱਧ ਪਾਠਾਂ ਨੂੰ ਬਦਲਦਾ ਹੈ `docs/_sidebar.md` ਵਿੱਚ `pdf/readme.pdf`। ਇਹ ਅਨੁਵਾਦ ਫੋਲਡਰਾਂ ਨੂੰ ਕਦੇ ਪੜ੍ਹਦਾ, ਲਿੰਕ ਕਰਦਾ ਜਾਂ ਬੇਨਤੀ ਨਹੀਂ ਕਰਦਾ, ਅਤੇ ਬ੍ਰਾਊਜ਼ਰ ਸਿਰਫ਼ ਸਥਾਨਕ ਅੰਗਰੇਜ਼ੀ ਚਿੱਤਰ ਲੋਡ ਕਰ ਸਕਦਾ ਹੈ। ਪਾਠ ਦੇ HTML ਨੂੰ ਪਾਰਸ ਕਰਕੇ ਸਕ੍ਰਿਪਟਾਂ ਅਤੇ ਹੋਰ ਸਰਗਰਮ ਸਮੱਗਰੀ ਹਟਾ ਦਿੱਤੀ ਜਾਂਦੀ ਹੈ, ਅਤੇ ਪੰਨਾ JavaScript ਬੰਦ ਹੋਣ ਨਾਲ ਰੈਂਡਰ ਹੁੰਦਾ ਹੈ। ਸੈੱਟ ਕਰੋ `PDF_BROWSER_PATH` ਕਿਸੇ ਹੋਰ Chromium-ਆਧਾਰਿਤ ਬ੍ਰਾਊਜ਼ਰ ਦੀ ਵਰਤੋਂ ਕਰਨ ਲਈ। `pdf/readme.pdf` ਪ੍ਰਕਾਸ਼ਿਤ ਕਾਪੀ ਹੈ, ਇਸ ਲਈ ਗੈਰ-ਸੰਬੰਧਿਤ ਤਬਦੀਲੀਆਂ ਵਾਲੀ ਮੁੜ-ਤਿਆਰ ਕੀਤੀ PDF ਕਮਿਟ ਨਾ ਕਰੋ।

```bash
npm ci
npm run convert
```

Codespaces ਅਤੇ dev containers: ਰਿਪੋਜ਼ਟਰੀ ਨੂੰ Codespace ਵਿੱਚ ਖੋਲ੍ਹੋ। `.devcontainer/` Python ਅਤੇ Node ਦਿੰਦਾ ਹੈ। ਸ਼ੁਰੂ ਹੋਣ ਤੋਂ ਬਾਅਦ ਉੱਪਰ ਦਿੱਤੀਆਂ Python ਕਮਾਂਡਾਂ ਇੱਕ ਵਾਰ ਚਲਾਓ।

## ਬਿਲਡ ਅਤੇ ਟੈਸਟ ਕਮਾਂਡਾਂ

ਮੁਕੰਮਲ ਕਰਨ ਤੋਂ ਪਹਿਲਾਂ ਆਪਣੀ ਤਬਦੀਲੀ ਨਾਲ ਸੰਬੰਧਿਤ ਕਮਾਂਡਾਂ ਚਲਾਓ। CI ਵੀ ਇਹੀ ਕਮਾਂਡਾਂ ਵਰਤਦਾ ਹੈ।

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

- **R ਪਾਠ:** ਇਸ ਤੋਂ ਪੈਕੇਜ ਇੰਸਟਾਲ ਕਰੋ `r-packages.txt` ਨਾਲ `pak`, ਫਿਰ ਇੱਕ ਨੂੰ ਇਸ ਨਾਲ ਰੈਂਡਰ ਕਰੋ `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **ਲਿੰਕ:** `lychee` ਅੰਗਰੇਜ਼ੀ Markdown ਦੀ ਜਾਂਚ ਕਰਦਾ ਹੈ। `.github/workflows/validate-content.yml` ਵਿੱਚ ਵਰਕਫਲੋ ਵਿੱਚ ਸਹੀ ਆਰਗੂਮੈਂਟ ਅਤੇ ਬਾਹਰ ਰੱਖੇ ਜਾਣ ਵਾਲੇ ਪਾਥ ਦਿਖਾਏ ਗਏ ਹਨ। ਟੁੱਟੇ ਲਿੰਕ ਠੀਕ ਕਰੋ ਜਾਂ ਬਦਲੋ। `.lycheeignore` ਵਿੱਚ ਕੋਈ ਸਹੀ URL ਸਿਰਫ਼ ਇਹ ਪੱਕਾ ਕਰਨ ਤੋਂ ਬਾਅਦ ਜੋੜੋ ਕਿ ਪੰਨਾ ਚਾਲੂ ਹੈ ਪਰ ਸਵੈਚਾਲਿਤ ਜਾਂਚਕਰਤਿਆਂ ਨੂੰ ਰੋਕਦਾ ਹੈ। ਹਰ ਅਪਵਾਦ ਲਈ ਐਂਕਰ ਦਿਓ, ਤਾਂ ਜੋ ਉਸੇ ਹੋਸਟ ਦੇ ਹੋਰ ਪੰਨਿਆਂ ਦੀ ਜਾਂਚ ਹੁੰਦੀ ਰਹੇ।
- **ਨੋਟਬੁੱਕ ਛੋਟਾਂ:** `.github/scripts/run_notebooks.py` ਉਹ ਨਮੂਨੇ ਸੂਚੀਬੱਧ ਕਰਦਾ ਹੈ ਜੋ ਸ਼ੁਰੂਆਤੀ ਨਮੂਨੇ ਹੋਣ ਜਾਂ ਬਾਹਰੀ ਡਾਟਾਸੈੱਟਾਂ ਜਾਂ ਪੈਕੇਜਾਂ ਦੀ ਲੋੜ ਹੋਣ ਕਰਕੇ ਬਿਨਾਂ ਨਿਗਰਾਨੀ ਨਹੀਂ ਚੱਲ ਸਕਦੇ। ਚਲਾਏ ਗਏ ਕਿਸੇ ਵੀ ਨੋਟਬੁੱਕ ਬਲਾਕ ਦੀ ਅਸਫਲਤਾ ਨਾਲ ਜਾਂਚ ਅਸਫਲ ਹੋ ਜਾਂਦੀ ਹੈ; ਲੋੜੀਂਦੀ ਸ਼ਰਤ ਪੂਰੀ ਹੋਣ 'ਤੇ ਛੋਟ ਹਟਾਓ। ਇਸਦੀ `LONG_RUNNING` ਸਾਰਣੀ ਵਿੱਚ Gymnasium ਹੱਲ ਦਿੱਤਾ ਗਿਆ ਹੈ, ਜਿਸਨੂੰ ਸਿਖਲਾਈ ਲਈ ਲਗਭਗ 5 ਤੋਂ 7 ਮਿੰਟ ਲੱਗਦੇ ਹਨ; ਇਸ ਲਈ ਹਰ ਸੈੱਲ ਦਾ ਟਾਈਮਆਉਟ ਵਧਾਓ।

## ਕੋਡ ਸ਼ੈਲੀ ਅਤੇ ਸਮੱਗਰੀ ਸੰਬੰਧੀ ਰਵਾਇਤਾਂ

- Python ਕੋਡ PEP 8 ਅਨੁਸਾਰ ਲਿਖੋ, ਸਪਸ਼ਟ ਨਾਮ ਵਰਤੋ ਅਤੇ ਔਖੇ ਕਦਮਾਂ ਲਈ ਛੋਟੀਆਂ ਟਿੱਪਣੀਆਂ ਦਿਓ।
- ਮੌਜੂਦਾ API ਵਰਤੋ: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` ਦੀ ਥਾਂ `append`, ਅਸਾਈਨਮੈਂਟ ਦੀ ਥਾਂ `inplace=True`, `gymnasium` ਦੀ ਥਾਂ `gym`, ਅਤੇ ਹਟਾਏ ਗਏ NumPy ਉਪਨਾਮ ਨਾ ਵਰਤੋ, ਜਿਵੇਂ `np.float` ਜਾਂ `np.int`.
- ਨੋਟਬੁੱਕਾਂ: ਆਉਟਪੁੱਟ ਸਾਫ਼ ਕਰੋ ਜਾਂ ਮੁੜ ਚਲਾਓ, ਤਾਂ ਜੋ ਕਿਸੇ ਵਿੱਚ ਵੀ ਟਰੇਸਬੈਕ ਜਾਂ ਡੀਪ੍ਰੀਕੇਸ਼ਨ ਚੇਤਾਵਨੀਆਂ ਨਾ ਹੋਣ। ਸੈੱਟ ਕਰੋ `random_state` ਕਿਸੇ ਵੀ ਰੈਂਡਮ ਚੀਜ਼ ਲਈ, ਤਾਂ ਜੋ ਨਤੀਜੇ ਦੁਹਰਾਏ ਜਾ ਸਕਣ। ਰਾਜ਼, ਟੋਕਨ ਜਾਂ ਨਿੱਜੀ ਪਾਥ ਕਦੇ ਸੰਭਾਲ ਕੇ ਨਾ ਰੱਖੋ।
- ਲਿਖਤ: ਸ਼ੁਰੂਆਤ ਕਰਨ ਵਾਲਿਆਂ ਲਈ ਆਸਾਨ, ਸੁਆਗਤਯੋਗ ਅਤੇ ਹੌਸਲਾ ਵਧਾਉਣ ਵਾਲੀ ਹੋਵੇ। ਹਰ ਸ਼ਬਦ ਪਹਿਲੀ ਵਾਰ ਆਉਣ 'ਤੇ ਉਸਦੀ ਪਰਿਭਾਸ਼ਾ ਦਿਓ, ਅਤੇ ਕੋਡ ਨੂੰ ਸੌਖੇ ਤੋਂ ਔਖੇ ਵੱਲ ਵਧਾਓ।
- ਪਾਠ ਦੀ ਬਣਤਰ ਕਾਇਮ ਰੱਖੋ: README, ਨੋਟਬੁੱਕ, ਹੱਲ, ਅਸਾਈਨਮੈਂਟ ਅਤੇ ਕਵਿਜ਼। ਪਾਠ ਨੰਬਰ, ਕਵਿਜ਼ ID, ਡਾਟਾਸੈੱਟ ਦੇ ਨਾਮ ਅਤੇ ਲਿੰਕ ਸਥਿਰ ਰੱਖੋ। ਜੇ ਕਿਸੇ ਚੀਜ਼ ਦਾ ਨਾਮ ਬਦਲਣਾ ਲਾਜ਼ਮੀ ਹੋਵੇ, ਤਾਂ ਅੰਗਰੇਜ਼ੀ ਦੇ ਹਰ ਹਵਾਲੇ ਨੂੰ ਅੱਪਡੇਟ ਕਰੋ।
- ਪਹੁੰਚਯੋਗਤਾ: ਅਰਥਪੂਰਨ alt text, ਵੇਰਵੇ ਵਾਲਾ ਲਿੰਕ ਟੈਕਸਟ (ਕਦੇ ਵੀ “ਇੱਥੇ” ਨਹੀਂ), ਅਤੇ ਸਿਰਲੇਖ ਪੱਧਰ ਸਹੀ ਕ੍ਰਮ ਵਿੱਚ।
- README ਦੇ ਕੋਡ ਸਨਿੱਪਟ ਉਸ ਨੋਟਬੁੱਕ ਜਾਂ ਹੱਲ ਦੇ ਕੋਡ ਨਾਲ ਬਿਲਕੁਲ ਇੱਕੋ ਜਿਹੇ ਰੱਖੋ ਜਿਸਦਾ ਉਹ ਵੇਰਵਾ ਦਿੰਦੇ ਹਨ।

## ਨਿਰਭਰਤਾਵਾਂ ਅਤੇ ਸੁਰੱਖਿਆ

- Python ਪੈਕੇਜ ਇੱਥੇ ਹਨ `requirements.txt` (ਸਿੱਖਣ ਵਾਲਿਆਂ ਲਈ), `requirements-dev.txt` (ਸੰਭਾਲਕਾਂ ਲਈ), ਅਤੇ `requirements-onnx.txt` (ਵਿਕਲਪਿਕ ONNX Runtime ਸਮੋਕ-ਟੈਸਟ ਨਿਰਭਰਤਾ). Flask ਪਾਠ ਵਿੱਚ ਇਹ ਵੀ ਹੈ `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node ਪੈਕੇਜ ਇੱਥੇ ਹਨ `package.json` (ਰੂਟ ਵਿੱਚ, PDF ਐਕਸਪੋਰਟ ਲਈ: `marked`, `parse5`, ਜੋ ਪਾਠ ਦੇ HTML ਨੂੰ ਪਾਰਸ ਕਰਦਾ ਹੈ ਤਾਂ ਜੋ ਸਰਗਰਮ ਸਮੱਗਰੀ ਹਟਾਈ ਜਾ ਸਕੇ, ਅਤੇ `playwright-core`, ਜੋ ਇੰਸਟਾਲ ਕੀਤੇ ਬ੍ਰਾਊਜ਼ਰ ਨੂੰ ਚਲਾਉਂਦਾ ਹੈ ਅਤੇ ਕੁਝ ਵੀ ਡਾਊਨਲੋਡ ਨਹੀਂ ਕਰਦਾ) ਅਤੇ `quiz-app/package.json`, ਹਰ ਇੱਕ ਨਾਲ `package-lock.json`। ਲੌਕਫਾਈਲਾਂ ਵਿੱਚ ਜਨਤਕ ਰਜਿਸਟਰੀ URL ਵਰਤਣੇ ਲਾਜ਼ਮੀ ਹਨ।
- ਚਲਾਉਣ ਵੇਲੇ PyPI, npm ਅਤੇ ਪ੍ਰੋਜੈਕਟ ਦੇ ਰਿਲੀਜ਼ ਨੋਟਾਂ ਵਿੱਚ ਮੌਜੂਦਾ ਵਰਜਨ ਵੇਖੋ। ਯਾਦਦਾਸ਼ਤ ਵਿੱਚ ਰੱਖੇ ਵਰਜਨਾਂ 'ਤੇ ਭਰੋਸਾ ਨਾ ਕਰੋ, ਅਤੇ ਜਦੋਂ ਘੱਟੋ-ਘੱਟ ਲੋੜੀਂਦਾ ਵਰਜਨ ਜਾਂ ਪਿੰਨ ਬਦਲੋ ਤਾਂ ਸਰੋਤ ਦਰਜ ਕਰੋ।
- ਇੱਕ ਵਾਰ ਵਿੱਚ ਇੱਕ ਥੀਮ ਅੱਪਡੇਟ ਕਰੋ, ਉੱਪਰ ਦਿੱਤੀਆਂ ਸੰਬੰਧਿਤ ਕਮਾਂਡਾਂ ਚਲਾਓ, ਅਤੇ `npm audit` ਨੂੰ ਉੱਚ ਅਤੇ ਗੰਭੀਰ ਖੋਜਾਂ ਤੋਂ ਮੁਕਤ ਰੱਖੋ।
- ਰਾਜ਼, API ਕੁੰਜੀਆਂ, ਟੋਕਨ ਜਾਂ ਨਿੱਜੀ URL ਕਦੇ ਕਮਿਟ ਨਾ ਕਰੋ।
- ਵਰਕਫਲੋ ਵਰਤਦੇ ਹਨ `permissions: contents: read` ਜਦ ਤੱਕ ਕਿਸੇ ਜੌਬ ਨੂੰ ਵੱਧ ਦੀ ਲੋੜ ਨਾ ਹੋਵੇ, ਅਤੇ ਕਾਰਵਾਈਆਂ ਨੂੰ ਪੂਰੇ commit SHA ਨਾਲ ਪਿੰਨ ਕਰੋ ਤੇ ਟਿੱਪਣੀ ਵਿੱਚ ਵਰਜਨ ਲਿਖੋ।
- Dependabot pip, npm, devcontainers, Docker ਅਤੇ GitHub Actions ਲਈ ਹਰ ਹਫ਼ਤੇ ਸਮੂਹਬੱਧ ਅੱਪਡੇਟ ਖੋਲ੍ਹਦਾ ਹੈ (`.github/dependabot.yml`). Dependabot ਪੁੱਲ ਰਿਕਵੈਸਟ ਨੂੰ ਸਿਰਫ਼ ਉਦੋਂ ਮਰਜ ਕਰੋ ਜਦੋਂ ਜਾਂਚਾਂ ਪਾਸ ਹੋਣ ਅਤੇ ਤਬਦੀਲੀ ਮਾਈਨਰ ਜਾਂ ਪੈਚ ਅੱਪਡੇਟ ਹੋਵੇ। ਮੇਜਰ ਅੱਪਡੇਟ ਲਈ ਸੰਭਾਲਕ ਨੂੰ ਸੂਚਿਤ ਕਰੋ।
- Pickle ਭਰੋਸੇਯੋਗ ਨਾ ਹੋਣ ਵਾਲੀਆਂ ਫਾਈਲਾਂ ਲਈ ਸੁਰੱਖਿਅਤ ਨਹੀਂ ਹੈ। ਸਿਰਫ਼ ਆਪਣੇ ਸਿਖਲਾਈ ਦਿੱਤੇ ਮਾਡਲ ਲੋਡ ਕਰੋ, ਅਤੇ ਵੈੱਬ ਐਪਾਂ ਨੂੰ ਸਥਾਨਕ ਸਿੱਖਣ ਡੈਮੋ ਵਜੋਂ ਹੀ ਰੱਖੋ।

## ਪੁੱਲ ਰਿਕਵੈਸਟ ਲਈ ਹਦਾਇਤਾਂ

- ਇਸ ਤੋਂ ਬ੍ਰਾਂਚ ਬਣਾਓ `main` ਛੋਟੇ ਨਾਮ ਨਾਲ, ਜਿਵੇਂ `fix/regression-lesson-3-typo`. ਕਦੇ ਵੀ `main` 'ਤੇ ਫੋਰਸ-ਪੁਸ਼ ਨਾ ਕਰੋ ਅਤੇ ਨਾ ਹੀ ਬ੍ਰਾਂਚ ਸੁਰੱਖਿਆ ਨੂੰ ਬਾਈਪਾਸ ਕਰੋ।
- ਸਿਰਲੇਖ ਦਾ ਫਾਰਮੈਟ: `[Section] Brief description`, ਉਦਾਹਰਨ ਲਈ `[Regression] Fix typo in lesson 5`.
- ਹਰ ਪੁੱਲ ਰਿਕਵੈਸਟ ਛੋਟੀ ਅਤੇ ਇੱਕ ਹੀ ਥੀਮ ਬਾਰੇ ਰੱਖੋ।
- ਵੇਰਵੇ ਵਿੱਚ ਦੱਸੋ ਕਿ ਕੀ ਬਦਲਿਆ ਅਤੇ ਕਿਉਂ। ਮੁੱਦਿਆਂ ਨੂੰ `Fixes #123`ਨਾਲ ਲਿੰਕ ਕਰੋ। ਜਿਨ੍ਹਾਂ ਯੋਗਦਾਨਕਾਰਾਂ ਦੇ ਕੰਮ 'ਤੇ ਤੁਸੀਂ ਅੱਗੇ ਕੰਮ ਕਰਦੇ ਹੋ, ਉਨ੍ਹਾਂ ਨੂੰ ਸਿਹਰਾ ਦਿਓ।
- ਖੋਲ੍ਹਣ ਤੋਂ ਪਹਿਲਾਂ: ਉੱਪਰ ਦਿੱਤੀਆਂ ਸੰਬੰਧਿਤ ਕਮਾਂਡਾਂ ਚਲਾਓ, ਲਿੰਕਾਂ ਅਤੇ ਚਿੱਤਰਾਂ ਦੀ ਕਾਰਗੁਜ਼ਾਰੀ ਜਾਂਚੋ, ਅਤੇ ਪੁਸ਼ਟੀ ਕਰੋ ਕਿ ਕੋਈ ਅਨੁਵਾਦ ਪਾਥ ਨਹੀਂ ਬਦਲਿਆ।
- Microsoft Contributor License Agreement 'ਤੇ ਦਸਤਖ਼ਤ ਕਰੋ ਅਤੇ [ਆਚਾਰ ਸੰਹਿਤਾ](CODE_OF_CONDUCT.md).
- ਵਿੱਚ ਤਬਦੀਲੀਆਂ ਲਈ `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` ਅਤੇ `CONTRIBUTING.md` ਨੂੰ ਮਨੁੱਖੀ ਸੰਭਾਲਕ ਦੀ ਸਮੀਖਿਆ ਦੀ ਲੋੜ ਹੈ।

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ਅਸਵੀਕਾਰੋਪਣ**:
ਇਸ ਦਸਤਾਵੇਜ਼ ਦਾ ਅਨੁਵਾਦ ਏਆਈ ਅਨੁਵਾਦ ਸੇਵਾ [Co-op Translator](https://github.com/Azure/co-op-translator) ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਕੀਤਾ ਗਿਆ ਹੈ। ਜਦੋਂ ਕਿ ਅਸੀਂ ਸਹੀਤਾਵਾਂ ਲਈ ਯਤਨਸ਼ੀਲ ਹਾਂ, ਕਿਰਪਾ ਕਰਕੇ ਧਿਆਨ ਰੱਖੋ ਕਿ ਸਵੈਚਾਲਿਤ ਅਨੁਵਾਦਾਂ ਵਿੱਚ ਗਲਤੀਆਂ ਜਾਂ ਅਸਮੱਤਿਆਵਾਂ ਹੋ ਸਕਦੀਆਂ ਹਨ। ਮੂਲ ਦਸਤਾਵੇਜ਼ ਆਪਣੀ ਮੂਲ ਭਾਸ਼ਾ ਵਿੱਚ ਅਧਿਕਾਰਕ ਸਰੋਤ ਮੰਨਿਆ ਜਾਣਾ ਚਾਹੀਦਾ ਹੈ। ਜਰੂਰੀ ਜਾਣਕਾਰੀ ਲਈ, ਪੇਸ਼ੇਵਰ ਮਨੁੱਖੀ ਅਨੁਵਾਦ ਦੀ ਸਿਫ਼ਾਰਸ਼ ਕੀਤੀ ਜਾਂਦੀ ਹੈ। ਅਸੀਂ ਇਸ ਅਨੁਵਾਦ ਦੇ ਉਪਯੋਗ ਤੋਂ ਪੈਦਾ ਹੋਣ ਵਾਲੀਆਂ ਕਿਸੇ ਵੀ ਗਲਤਫਹਿਮੀਆਂ ਜਾਂ ਗਲਤ ਵਿਆਖਿਆਵਾਂ ਲਈ ਜਵਾਬਦੇਹ ਨਹੀਂ ਹਾਂ।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->