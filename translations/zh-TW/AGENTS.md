# AGENTS.md

提供在 **Machine Learning for Beginners**. 如需閱讀給人類看的介紹，請參閱 [README.md](README.md)。給人類的規則請參閱 [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) 和 [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## 請勿修改翻譯內容

`translations/`, `translated_images/` 以及任何名為 `translations` 或 `translated_images` 的巢狀資料夾；它們由 Co-op Translator 自動產生。

- 絕不可編輯、檢查程式碼風格、執行、驗證、檢查連結、重新命名、移動或刪除這些路徑中的檔案。
- 絕不可手動翻譯內容。只編輯英文原始檔；翻譯流程會自動處理。
- 新增的所有指令碼、搜尋、工作流程路徑篩選器和報告都必須排除這些路徑。
- 若提取要求手動修改翻譯檔案，請要求對方撤回這些修改。
- 這項規則也適用於應用程式使用的巢狀資料夾，包括 `quiz-app/src/assets/translations/`。請勿檢視或執行會讀取這些資料夾中檔案的指令；請將其視為無法使用，並在因此無法完成要求的檢查時回報。

## 專案概覽

一門免費的 12 週、26 堂課的經典機器學習入門課程。每堂課都使用來自世界各地文化的真實資料，因此請保留「環遊世界」主題、課程順序和親切語氣。

| 資料夾 | 主題 |
| --- | --- |
| `1-Introduction/` | 機器學習基礎、歷史、公平性、技術 |
| `2-Regression/` | 使用 Python 和 R 進行迴歸 |
| `3-Web-App/` | 提供 pickle 模型的 Flask 應用程式 |
| `4-Classification/` | 分類器，以及位於 `4-Applied/` |
| `5-Clustering/` | 中的 ONNX 應用程式 |
| `6-NLP/` | 分群 |
| `7-TimeSeries/` | 自然語言處理 |
| `8-Reinforcement/` | 使用 ARIMA 和 SVR 進行預測 |
| `9-Real-World/` | Q-learning 和 Gymnasium |
| `quiz-app/` | 應用與負責任的 AI (Vue 3 和 Vite 測驗應用程式) |
| `index.html` | 52 份測驗 (Docsify 網站) |

無需建置步驟 `README.md`, `notebook.ipynb`, `solution/` (課程資料夾通常包含 `solution/R/*.rmd`), `assignment.md` Python 筆記本與 `images/`以及

## 。請將 scikit-learn 作為核心程式庫。深度學習屬於 AI-for-Beginners，不在本課程範圍內。

僅檢出英文原始檔 (稀疏檢出；複製儲存庫後執行一次):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Python 環境 (Python 3.11 或更新版本):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R 環境 (在 RStudio 或 VS Code 中開啟 `.rmd` R 檔案):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

測驗應用程式 (Node.js 22.12 或更新版本)。在翻譯排除規則下，請勿啟動應用程式或執行測驗/建置：它們會載入巢狀的 `quiz-app/src/assets/translations/` 資料夾。CI 會安裝相依套件，並只檢查非翻譯原始檔的程式碼風格。

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify 網站：

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF 匯出 (Node.js 22 或更新版本，以及 Google Chrome 或 Microsoft Edge). `export-pdf.mjs` 會將 `docs/_sidebar.md` 中列出的課程轉換成 `pdf/readme.pdf`。它絕不會讀取、連結或請求翻譯資料夾，瀏覽器也只能載入本機英文圖片。課程 HTML 會經過解析，並清除指令碼和其他作用中內容；頁面則會在停用 JavaScript 的情況下呈現。設定 `PDF_BROWSER_PATH` 即可使用其他 Chromium 核心瀏覽器。 `pdf/readme.pdf` 是已發布的版本，因此請勿提交夾帶無關變更的重新產生 PDF。

```bash
npm ci
npm run convert
```

Codespaces 和開發容器：在 Codespace 中開啟儲存庫。 `.devcontainer/` 會提供 Python 和 Node。啟動後，請執行上述 Python 指令。

## 建置與測試指令

完成前，請執行符合變更內容的指令。CI 使用相同的指令。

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

- **R 課程:** 從 `r-packages.txt` 安裝套件，並使用 `pak`，然後用 `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **連結:** `lychee` 檢查英文 Markdown。 `.github/workflows/validate-content.yml` 中的工作流程列出了確切的引數和排除項目。請修正或替換失效的連結。只有在確認頁面仍可使用、但會阻擋自動檢查器時，才將確切 URL 加入 `.lycheeignore` 。請只錨定該例外，讓同一主機上的其他頁面仍會接受檢查。
- **略過筆記本:** `.github/scripts/run_notebooks.py` 會列出無法在無人看管的情況下執行的範例，因為它們是起始範例，或需要外部資料集或套件。任何已執行筆記本區塊中的失敗都會使驗證失敗；解決前置條件後，請移除略過設定。其 `LONG_RUNNING` 表格為 Gymnasium 解答提供較長的單格逾時；該解答約需訓練 5 到 7 分鐘。

## 程式碼風格與內容慣例

- Python 程式碼請遵循 PEP 8，使用清楚的名稱，並為複雜步驟加上簡短註解。
- 使用目前的 API： `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` 而非 `append`，使用指派而非 `inplace=True`, `gymnasium` 而非 `gym`，也不要使用已移除的 NumPy 別名，例如 `np.float` 或 `np.int`.
- 筆記本：清除或重新執行輸出，確保其中沒有追蹤錯誤或棄用警告。設定 `random_state` 讓所有隨機結果都可重現。絕不可儲存密碼、權杖或個人路徑。
- 寫作：對初學者友善、熱情且鼓勵人心。每個術語首次出現時都要加以定義，並讓程式碼由簡入繁。
- 維持課程結構：README、筆記本、解答、作業和測驗。保持課程編號、測驗 ID、資料集名稱和連結穩定。如有必要重新命名，請更新所有英文參照。
- 無障礙設計：使用有意義的替代文字、具描述性的連結文字 (絕不可寫「這裡」)，並依序排列標題層級。
- README 程式碼片段必須與其所描述的筆記本或解答程式碼完全一致。

## 相依套件與安全性

- Python 套件位於 `requirements.txt` (學員), `requirements-dev.txt` (維護者)，以及 `requirements-onnx.txt` (選用的 ONNX Runtime 冒煙測試相依套件)。Flask 課程也有 `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node 套件位於 `package.json` (PDF 匯出所用的根目錄中： `marked`, `parse5`，用來解析課程 HTML，以便移除作用中內容；以及 `playwright-core`，用來控制已安裝的瀏覽器，且不會下載任何內容) ； `quiz-app/package.json`每個套件都使用 `package-lock.json`。鎖定檔必須使用公開的登錄檔 URL。
- 執行時請至 PyPI、npm 和專案發行說明查詢目前版本。不要依賴記憶中的版本；變更最低版本或固定版本時，請記錄來源。
- 一次只更新一個主題，執行上述相應指令，並確保 `npm audit` 沒有高風險和重大問題。
- 絕不可提交密碼、API 金鑰、權杖或私人 URL。
- 工作流程使用 `permissions: contents: read` ，除非工作需要更多，並將動作固定在完整的提交 SHA，且在註解中標示版本。
- Dependabot 每週會為 pip、npm、devcontainers、Docker 和 GitHub Actions 提出分組更新 (`.github/dependabot.yml`)。只有在檢查通過且變更屬於次要或修補更新時，才合併 Dependabot 提取要求。主要版本更新請標記給維護者處理。
- Pickle 對不受信任的檔案並不安全。只載入自己訓練的模型，並將網頁應用程式維持為本機學習示範。

## 提取要求指南

- 從 `main` 建立分支，並使用簡短名稱，例如 `fix/regression-lesson-3-typo`。絕不可對 `main` 強制推送，也不可略過分支保護。
- 標題格式： `[Section] Brief description`，例如 `[Regression] Fix typo in lesson 5`.
- 讓每個提取要求維持小幅且聚焦於單一主題。
- 在說明中寫明變更內容及原因。使用 `Fixes #123`連結相關問題。請肯定你所依據之貢獻者的付出。
- 開啟提取要求前：執行上述相關指令、檢查連結和圖片是否正常，並確認沒有變更任何翻譯路徑。
- 簽署 Microsoft Contributor License Agreement，並遵守 [行為準則](CODE_OF_CONDUCT.md).
- 對 `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` 和 `CONTRIBUTING.md` 的變更需要由人類維護者審查。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->