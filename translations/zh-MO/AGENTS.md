# AGENTS.md

適用於 <strong>初學者機器學習</strong>. 如需閱讀面向一般讀者的介紹，請參閱 [README.md](README.md)。面向使用者的規則載於 [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) 及 [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## 請勿修改翻譯內容

`translations/`, `translated_images/` 以及任何名為 `translations` 或 `translated_images` 的巢狀資料夾；它們由 Co-op Translator 自動產生。

- 切勿編輯、檢查程式風格、執行、驗證、檢查連結、重新命名、移動或刪除這些路徑中的檔案。
- 切勿手動翻譯內容。只編輯英文原始碼；翻譯流程會自動處理。
- 請勿將這些路徑加入你新增的任何指令碼、搜尋、工作流程路徑篩選器或報告。
- 如果拉取請求手動修改了翻譯檔案，請要求提交者撤回這些修改。
- 此規則亦適用於應用程式使用的巢狀資料夾，包括 `quiz-app/src/assets/translations/`。請勿檢視或執行會讀取這些資料夾內檔案的指令；請將其視為無法存取，並在因此無法完成所要求的檢查時予以說明。

## 專案概覽

為初學者而設的免費經典機器學習課程，為期 12 週，共 26 節課。每節課都會使用來自世界各地文化的真實資料，因此請保留「環遊世界」的主題、課程順序和親切語調。

| 資料夾 | 主題 |
| --- | --- |
| `1-Introduction/` | 機器學習基礎、歷史、公平性、技術 |
| `2-Regression/` | 使用 Python 和 R 進行迴歸 |
| `3-Web-App/` | 提供 pickle 模型服務的 Flask 應用程式 |
| `4-Classification/` | 分類器，以及位於 `4-Applied/` |
| `5-Clustering/` | 中的 ONNX 應用程式 |
| `6-NLP/` | 分群 |
| `7-TimeSeries/` | 自然語言處理 |
| `8-Reinforcement/` | 使用 ARIMA 和 SVR 進行預測 |
| `9-Real-World/` | Q-learning 和 Gymnasium |
| `quiz-app/` | 應用程式和負責任的 AI (Vue 3 和 Vite 測驗應用程式) |
| `index.html` | 52 個測驗 (Docsify 網站) |

無需建置步驟 `README.md`, `notebook.ipynb`, `solution/` (課程資料夾通常包含 `solution/R/*.rmd`), `assignment.md` Python 筆記本和 `images/`以及

## 。請將 scikit-learn 保留為核心程式庫。深度學習內容應放在 AI-for-Beginners，而非此處。

設定指令 (僅檢出英文原始碼):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

淺層檢出；複製後執行一次 (Python 環境):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

Python 3.11 或更新版本 (R 環境 `.rmd` 在 RStudio 或 VS Code 中開啟):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

檔案 (測驗應用程式)Node.js 22.12 或更新版本/。根據翻譯排除規則，請勿啟動應用程式或執行測驗 `quiz-app/src/assets/translations/` 建置：它們會載入巢狀的

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

資料夾。CI 會安裝依賴套件，並只檢查非翻譯原始碼的程式風格。

```bash
npx docsify-cli serve              # http://localhost:3000
```

Docsify 網站： (匯出 PDF). `export-pdf.mjs` Node.js 22 或更新版本，以及 Google Chrome 或 Microsoft Edge `docs/_sidebar.md` 會將 `pdf/readme.pdf`中列出的課程轉換成 `PDF_BROWSER_PATH` 。它絕不會讀取、連結或要求翻譯資料夾，而瀏覽器只會載入本機英文圖片。課程 HTML 會經過剖析，並清除指令碼及其他主動內容；頁面則會在停用 JavaScript 的情況下呈現。設定 `pdf/readme.pdf` 以使用其他以 Chromium 為基礎的瀏覽器。

```bash
npm ci
npm run convert
```

是已發佈的版本，因此請勿提交包含無關變更的重新產生 PDF。 `.devcontainer/` Codespaces 和開發容器：在 Codespace 中開啟儲存庫。

## 會提供 Python 和 Node。啟動後執行上面的 Python 指令。

建置及測試指令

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

- **請在完成前執行與你的變更相符的項目。CI 會使用相同的指令。:** R 課程 `r-packages.txt` 從 `pak`安裝套件，並使用 `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **呈現其中一個:** `lychee` 連結 `.github/workflows/validate-content.yml` 會檢查英文 Markdown。 `.lycheeignore` 中的工作流程列出了確切的引數和排除項目。修正或替換失效的連結。只有在確認頁面仍然有效但會阻擋自動檢查器後，才將確切網址加入
- **。為每個例外加上錨點，確保同一主機上的其他頁面仍會接受檢查。:** `.github/scripts/run_notebooks.py` 筆記本略過項目 `LONG_RUNNING` 列出因為是入門範例，或需要外部資料集或套件，而無法在無人看管下執行的範例。任何已執行筆記本中的失敗都會令驗證失敗；解決前置條件後，請移除略過項目。其

## 表格列出 Gymnasium 解答；此解答約需訓練 5 至 7 分鐘，因此每個儲存格的逾時時間較長。

- 程式碼風格及內容慣例
- Python 程式碼須符合 PEP 8，使用清晰的名稱，並為較難理解的步驟加上簡短註解。 `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` 使用現行 API：使用 `append`而非 `inplace=True`, `gymnasium` ；使用指派，而非 `gym`；並且不要使用已移除的 NumPy 別名，例如 `np.float` 或 `np.int`.
- 。 `random_state` 筆記本：清除或重新執行輸出，確保不含追蹤記錄或棄用警告。設定
- 以確保任何隨機結果都可重現。切勿儲存秘密、權杖或個人路徑。
- 寫作：適合初學者，親切且鼓勵人心。每個術語首次出現時都要加以定義，並由簡入繁地編寫程式碼。
- 維持課程結構：README、筆記本、解答、作業和測驗。保持課程編號、測驗 ID、資料集名稱和連結穩定。如必須重新命名，請更新所有英文參照。 (無障礙設計：提供有意義的替代文字、描述清晰的連結文字)（絕不可只寫「這裡」），
- 並按順序使用標題層級。

## README 中的程式碼片段必須與其所描述的筆記本或解答程式碼完全一致。

- 依賴套件及安全性 `requirements.txt` (Python 套件位於), `requirements-dev.txt` (學員)維護人員 `requirements-onnx.txt` (；以及)可選的 ONNX Runtime 冒煙測試依賴套件 `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- 。Flask 課程亦有 `package.json` (Node 套件位於 `marked`, `parse5`根目錄，用於匯出 PDF： `playwright-core`，它會剖析課程 HTML，以便移除主動內容；以及) ，它會控制已安裝的瀏覽器，而且不會下載任何內容 `quiz-app/package.json`和 `package-lock.json`，兩者各自都設有
- 。鎖定檔必須使用公開的套件登錄檔網址。
- 執行時請在 PyPI、npm 和專案的發行說明中查找現行版本。不要依賴記憶中的版本；變更最低版本或固定版本時，請記錄資料來源。 `npm audit` 每次只升級一個主題，執行上面的相應指令，並確保
- 沒有高危及嚴重問題。
- 切勿提交秘密、API 金鑰、權杖或私人網址。 `permissions: contents: read` 工作流程使用
- ，除非工作需要更多，並將動作固定至完整的提交 SHA，且在註解中標明版本。 (`.github/dependabot.yml`)Dependabot 每週會為 pip、npm、devcontainers、Docker 和 GitHub Actions 開啟分組更新
- 。只有在檢查通過且變更屬於次要或修補程式更新時，才合併 Dependabot 拉取請求。主要版本更新請交由維護人員處理。

## Pickle 不適用於不受信任的檔案。只載入你自己訓練的模型，並將網頁應用程式保留為本機學習示範。

- 拉取請求指引 `main` 從 `fix/regression-lesson-3-typo`建立分支，並使用簡短名稱，例如 `main` 。切勿對
- 強制推送，也不要繞過分支保護。 `[Section] Brief description`標題格式： `[Regression] Fix typo in lesson 5`.
- ，例如
- 每個拉取請求應保持精簡，並只涉及一個主題。 `Fixes #123`在描述中說明變更內容及原因。使用
- 連結相關問題。請註明你所依據的貢獻者的貢獻。
- 提交前：執行上面的相關指令，檢查連結和圖片是否正常，並確認沒有修改任何翻譯路徑。 [簽署 Microsoft Contributor License Agreement，並遵守](CODE_OF_CONDUCT.md).
- 行為準則 `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` 對 `CONTRIBUTING.md` 的變更必須由人類維護人員審查。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->