# AGENTS.md

致在以下項目工作的程式編寫代理的指示： **Machine Learning for Beginners**. 如需閱讀提供給人類的介紹，請參閱 [README.md](README.md)。人員須遵守的規則載於 [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) 及 [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## 請勿修改翻譯內容

`translations/`, `translated_images/` 以及任何名為 `translations` 或 `translated_images` 的巢狀資料夾；這些內容由 Co-op Translator 自動產生。

- 切勿編輯、檢查程式碼風格、執行、驗證、檢查連結、重新命名、移動或刪除這些路徑中的檔案。
- 切勿手動翻譯內容。只編輯英文原始檔；翻譯管線會處理這些內容。
- 請勿在你新增的任何指令碼、搜尋、工作流程路徑篩選器及報告中包含這些路徑。
- 如有拉取要求手動修改了翻譯檔案，請要求提交者移除這些修改。
- 此規則亦適用於應用程式使用的巢狀資料夾，包括 `quiz-app/src/assets/translations/`。請勿檢查或執行會讀取這些資料夾內檔案的指令；請將這些資料夾視為無法使用，並在因此無法完成所要求的檢查時作出說明。

## 項目概覽

免費的 12 週課程，共 26 節，教授適合初學者的經典機器學習。每節課都會使用來自世界各地不同文化的真實數據，因此請保留「環遊世界」的主題、課程順序及親切語氣。

| 資料夾 | 主題 |
| --- | --- |
| `1-Introduction/` | 機器學習基礎、歷史、公平性、技術 |
| `2-Regression/` | 使用 Python 和 R 進行迴歸 |
| `3-Web-App/` | 提供 pickle 模型的 Flask 應用程式 |
| `4-Classification/` | 分類器，以及位於 `4-Applied/` |
| `5-Clustering/` | 的 ONNX 應用程式 |
| `6-NLP/` | 分群 |
| `7-TimeSeries/` | 自然語言處理 |
| `8-Reinforcement/` | 使用 ARIMA 和 SVR 進行預測 |
| `9-Real-World/` | Q-learning 和 Gymnasium |
| `quiz-app/` | 應用程式及負責任 AI (Vue 3 和 Vite 測驗應用程式) |
| `index.html` | 52 個測驗 (Docsify 網站) |

無需建置步驟 `README.md`, `notebook.ipynb`, `solution/` (課程資料夾通常包含 `solution/R/*.rmd`), `assignment.md` Python 筆記本及 `images/`和。請將 scikit-learn 保留為核心程式庫。深度學習屬於 AI-for-Beginners，不在本項目範圍內。

## 設定指令

僅簽出英文原始檔 (淺層簽出，複製存放庫後執行一次):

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

R 環境 (在 RStudio 或 VS Code 中開啟 `.rmd` 檔案):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

測驗應用程式 (Node.js 22.12 或更新版本)。根據翻譯排除規定，請勿啟動應用程式或執行測驗/建置：這些操作會載入巢狀的 `quiz-app/src/assets/translations/` 資料夾。CI 會安裝相依項目，並只檢查非翻譯原始檔的程式碼風格。

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify 網站：

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF 匯出 (Node.js 22 或更新版本，以及 Google Chrome 或 Microsoft Edge). `export-pdf.mjs` 會將 `docs/_sidebar.md` 中列出的課程轉換為 `pdf/readme.pdf`。它不會讀取、連結或要求翻譯資料夾，而瀏覽器只會載入本機英文圖片。課程 HTML 會經過解析並清除指令碼及其他主動內容，而且頁面會在停用 JavaScript 的情況下呈現。設定 `PDF_BROWSER_PATH` 即可使用其他以 Chromium 為基礎的瀏覽器。 `pdf/readme.pdf` 是已發佈的副本，因此請勿提交包含無關變更的重新產生 PDF。

```bash
npm ci
npm run convert
```

Codespaces 和開發容器：在 Codespace 中開啟存放庫。 `.devcontainer/` 提供 Python 和 Node。啟動後，執行上述 Python 指令。

## 建置及測試指令

完成前，請執行適用於你所作變更的指令。CI 會使用相同指令。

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

- **R 課程:** 從 `r-packages.txt` 安裝套件，並 `pak`，然後使用 `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **連結:** `lychee` 會檢查英文 Markdown。位於 `.github/workflows/validate-content.yml` 的工作流程列出確切的引數及排除項目。修正或替換失效連結。只有在確認頁面仍然有效但會阻擋自動檢查器後，才將確切 URL 加入 `.lycheeignore` 。為每項例外設定錨點，避免同一主機上的其他頁面也被跳過檢查。
- **略過的筆記本:** `.github/scripts/run_notebooks.py` 列出無法在無人看管下執行的範例，因為它們是起始範本，或需要外部資料集或套件。每個已執行筆記本中的錯誤都會令驗證失敗；先決條件解決後，請移除略過項目。其 `LONG_RUNNING` 表格列出 Gymnasium 解決方案；該方案約需訓練 5 至 7 分鐘，因此每個儲存格的逾時時間較長。

## 程式碼風格及內容慣例

- 撰寫 Python 時遵循 PEP 8，使用清晰的名稱，並為較難理解的步驟加入簡短註解。
- 使用目前的 API： `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` 而非 `append`，使用 assignment 而非 `inplace=True`, `gymnasium` ，並且不要使用已移除的 NumPy 別名，例如 `gym`或 `np.float` 筆記本：清除或重新執行輸出，確保其中沒有追蹤錯誤或棄用警告。 `np.int`.
- 為任何隨機操作設定 `random_state` ，確保結果可重複。切勿儲存秘密、權杖或個人路徑。
- 寫作風格：適合初學者、親切並具鼓勵性。每個術語首次出現時都要加以定義，並由簡單到複雜逐步編寫程式碼。
- 保留課程結構：README、筆記本、解答、作業及測驗。保持課程編號、測驗 ID、資料集名稱及連結穩定。如必須重新命名，請更新所有英文參照。
- 無障礙設計：使用有意義的替代文字及描述性連結文字 (切勿使用「此處」)，並依序使用標題層級。
- 確保 README 程式碼片段與其所描述的筆記本或解答程式碼完全一致。

## 相依項目及安全性

- Python 套件位於 `requirements.txt` (學員), `requirements-dev.txt` (維護者)，以及 `requirements-onnx.txt` (可選的 ONNX Runtime 冒煙測試相依項目)。Flask 課程亦使用 `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node 套件位於 `package.json` (根目錄，用於匯出 PDF： `marked`, `parse5`，用於解析課程 HTML，以便移除主動內容；以及 `playwright-core`，用於操控已安裝的瀏覽器，且不會下載任何內容) 及 `quiz-app/package.json`，兩者均採用 `package-lock.json`。鎖定檔必須使用公開套件登錄檔 URL。
- 執行時，請在 PyPI、npm 及項目的發行說明中查找目前版本。不要依賴記憶中的版本；如有更改最低版本或固定版本，請記錄資料來源。
- 每次只更新一個主題，執行上述相應指令，並確保 `npm audit` 沒有高危及嚴重問題。
- 切勿提交秘密、API 金鑰、權杖或私人 URL。
- 工作流程使用 `permissions: contents: read` ，除非工作需要更多；並將動作固定至完整提交 SHA，在註解中附上版本。
- Dependabot 每週會為 pip、npm、devcontainers、Docker 及 GitHub Actions 建立分組更新 (`.github/dependabot.yml`)。只有在檢查全部通過，而且變更屬於次要或修補版本更新時，才合併 Dependabot 拉取要求。重大版本更新請標示並交由維護者處理。
- pickle 不適用於不受信任的檔案。只載入你自行訓練的模型，並將網絡應用程式維持為本機學習示範。

## 拉取要求指引

- 從 `main` 建立分支，並使用簡短名稱，例如 `fix/regression-lesson-3-typo`。切勿對 `main` 強制推送或略過分支保護。
- 標題格式： `[Section] Brief description`，例如 `[Regression] Fix typo in lesson 5`.
- 每個拉取要求都應保持精簡，並只涵蓋一個主題。
- 在描述中說明變更內容及原因。使用 `Fixes #123`連結相關問題。請向你所沿用其作品的貢獻者致謝。
- 開啟拉取要求前：執行上述相關指令，檢查連結及圖片是否正常，並確認沒有更改任何翻譯路徑。
- 簽署 Microsoft Contributor License Agreement，並遵守 [Code of Conduct](CODE_OF_CONDUCT.md).
- 對 `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` 及 `CONTRIBUTING.md` 的變更須由人類維護者審核。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->