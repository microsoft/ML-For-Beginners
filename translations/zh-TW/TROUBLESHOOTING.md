# 疑難排解指南

本指南可協助您解決使用「機器學習入門」課程時常見的問題。如果您在此找不到解決方法，請查看我們的 [Discord 討論區](https://aka.ms/foundry/discord) 或 [提出問題](https://github.com/microsoft/ML-For-Beginners/issues).

## 目錄

- [安裝問題](#installation-issues)
- [Jupyter Notebook 問題](#jupyter-notebook-issues)
- [Python 套件問題](#python-package-issues)
- [R 環境問題](#r-environment-issues)
- [測驗應用程式問題](#quiz-application-issues)
- [資料與檔案路徑問題](#data-and-file-path-issues)
- [常見錯誤訊息](#common-error-messages)
- [效能問題](#performance-issues)
- [環境與設定](#environment-and-configuration)

---

## 安裝問題

### Python 安裝

<strong>問題</strong>: `python: command not found`

<strong>解決方法</strong>:
1. 從以下網站安裝 Python 3.11 或更新版本： [python.org](https://www.python.org/downloads/)
2. 確認安裝狀態： `python --version` 或 `python3 --version`
3. 在 macOS 上/在 Linux 上，您可能需要使用 `python3` 而非 `python`

<strong>問題</strong>: 多個 Python 版本互相衝突

<strong>解決方法</strong>:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Jupyter 安裝

<strong>問題</strong>: `jupyter: command not found`

<strong>解決方法</strong>:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

<strong>問題</strong>: Jupyter 無法在瀏覽器中啟動

<strong>解決方法</strong>:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### R 安裝

<strong>問題</strong>: R 套件無法安裝

<strong>解決方法</strong>:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

<strong>問題</strong>: Jupyter 中無法使用 IRkernel

<strong>解決方法</strong>:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Jupyter Notebook 問題

### 核心問題

<strong>問題</strong>: 核心不斷停止或重新啟動

<strong>解決方法</strong>:
1. 重新啟動核心： `Kernel → Restart`
2. 清除輸出並重新啟動： `Kernel → Restart & Clear Output`
3. 檢查是否有記憶體問題 (請參閱 [效能問題](#performance-issues))
4. 嘗試逐一執行儲存格，找出有問題的程式碼

<strong>問題</strong>: 選取了錯誤的 Python 核心

<strong>解決方法</strong>:
1. 檢查目前的核心： `Kernel → Change Kernel`
2. 選取正確的 Python 版本
3. 如果找不到核心，請建立一個：
```bash
python -m ipykernel install --user --name=ml-env
```

<strong>問題</strong>: 核心無法啟動

<strong>解決方法</strong>:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Notebook 儲存格問題

<strong>問題</strong>: 儲存格正在執行，但沒有顯示輸出

<strong>解決方法</strong>:
1. 檢查儲存格是否仍在執行 (查看是否有 `[*]` 指示器)
2. 重新啟動核心並執行所有儲存格： `Kernel → Restart & Run All`
3. 檢查瀏覽器主控台是否有 JavaScript 錯誤 (F12)

<strong>問題</strong>: 無法執行儲存格－按一下「執行」沒有反應

<strong>解決方法</strong>:
1. 檢查 Jupyter 伺服器是否仍在終端機中執行
2. 重新整理瀏覽器頁面
3. 關閉並重新開啟 Notebook
4. 重新啟動 Jupyter 伺服器

---

## Python 套件問題

### 匯入錯誤

<strong>問題</strong>: `ModuleNotFoundError: No module named 'sklearn'`

<strong>解決方法</strong>:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

<strong>問題</strong>: `ImportError: cannot import name 'X' from 'sklearn'`

<strong>解決方法</strong>:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### 版本衝突

<strong>問題</strong>: 套件版本不相容錯誤

<strong>解決方法</strong>:
```bash
# Create a new virtual environment
python -m venv fresh-env
source fresh-env/bin/activate  # or fresh-env\Scripts\activate on Windows

# From the repository root, install the supported package ranges
python -m pip install -r requirements.txt

# For validation tools used by maintainers
python -m pip install -r requirements-dev.txt
# Only for the ONNX Runtime smoke test (not supported on every Python release)
python -m pip install -r requirements-onnx.txt
```

<strong>問題</strong>: `pip install` 執行時發生權限錯誤

<strong>解決方法</strong>:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### 載入資料問題

<strong>問題</strong>: `FileNotFoundError` 載入 CSV 檔案時

<strong>解決方法</strong>:
```python
import os
# Check current working directory
print(os.getcwd())

# Use relative paths from notebook location
df = pd.read_csv('../../data/filename.csv')

# Or use absolute paths
df = pd.read_csv('/full/path/to/data/filename.csv')
```

---

## R 環境問題

### 套件安裝

<strong>問題</strong>: 套件安裝因編譯錯誤而失敗

<strong>解決方法</strong>:
```r
# Install binary version (Windows/macOS)
install.packages("package-name", type = "binary")

# Update R to latest version if packages require it
# Check R version
R.version.string

# Install system dependencies (Linux)
# For Ubuntu/Debian, in terminal:
# sudo apt-get install r-base-dev
```

<strong>問題</strong>: `tidyverse` 無法安裝

<strong>解決方法</strong>:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### RMarkdown 問題

<strong>問題</strong>: RMarkdown 無法轉譯

<strong>解決方法</strong>:
```r
# rmarkdown and knitr are installed from r-packages.txt

# RStudio includes Pandoc. For another editor, install it using:
# https://pandoc.org/installing.html
rmarkdown::pandoc_available()

# TinyTeX is only needed when rendering to PDF
install.packages("tinytex")
tinytex::install_tinytex()
```

---

## 測驗應用程式問題

### 建置與安裝

<strong>問題</strong>: `npm install` 執行失敗

<strong>解決方法</strong>:
```bash
# Clear npm cache
npm cache clean --force

# Remove node_modules and package-lock.json
rm -rf node_modules package-lock.json

# Reinstall
npm install

# If still fails, try with legacy peer deps
npm install --legacy-peer-deps
```

<strong>問題</strong>: 連接埠 8080 已在使用中

<strong>解決方法</strong>:
```bash
# Use different port
npm run serve -- --port 8081

# Or find and kill process using port 8080
# On Linux/macOS:
lsof -ti:8080 | xargs kill -9

# On Windows:
netstat -ano | findstr :8080
taskkill /PID <PID> /F
```

### 建置錯誤

<strong>問題</strong>: `npm run build` 執行失敗

<strong>解決方法</strong>:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

<strong>問題</strong>: Lint 錯誤導致無法建置

<strong>解決方法</strong>:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## 資料與檔案路徑問題

### 路徑問題

<strong>問題</strong>: 執行 Notebook 時找不到資料檔案

<strong>解決方法</strong>:
1. **請務必從 Notebook 所在的目錄執行**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. <strong>檢查程式碼中的相對路徑</strong>
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. <strong>必要時使用絕對路徑</strong>
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### 缺少資料檔案

<strong>問題</strong>: 找不到資料集檔案

<strong>解決方法</strong>:
1. 檢查資料是否應該位於儲存庫中－大多數資料集都已包含在內
2. 有些課程可能需要下載資料－請查看課程的 README
3. 確認您已取得最新變更：
   ```bash
   git pull origin main
   ```

---

## 常見錯誤訊息

### 記憶體錯誤

<strong>錯誤</strong>: `MemoryError` 或在處理資料時核心停止

<strong>解決方法</strong>:
```python
# Load data in chunks
for chunk in pd.read_csv('large_file.csv', chunksize=10000):
    process(chunk)

# Or read only needed columns
df = pd.read_csv('file.csv', usecols=['col1', 'col2'])

# Free memory when done
del large_dataframe
import gc
gc.collect()
```

### 收斂警告

<strong>警告</strong>: `ConvergenceWarning: Maximum number of iterations reached`

<strong>解決方法</strong>:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### 繪圖問題

<strong>問題</strong>: 圖表未在 Jupyter 中顯示

<strong>解決方法</strong>:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

<strong>問題</strong>: Seaborn 圖表看起來不同或發生錯誤

<strong>解決方法</strong>:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/編碼錯誤

<strong>問題</strong>: `UnicodeDecodeError` 讀取檔案時

<strong>解決方法</strong>:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## 效能問題

### Notebook 執行速度緩慢

<strong>問題</strong>: Notebook 執行速度非常慢

<strong>解決方法</strong>:
1. <strong>重新啟動核心以釋放記憶體</strong>: `Kernel → Restart`
2. **關閉未使用的 Notebook** 以釋放資源
3. <strong>使用較小的資料樣本進行測試</strong>:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. <strong>分析程式碼效能</strong> 以找出效能瓶頸：
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### 記憶體使用量過高

<strong>問題</strong>: 系統記憶體不足

<strong>解決方法</strong>:
```python
# Check memory usage
df.info(memory_usage='deep')

# Optimize data types
df['column'] = df['column'].astype('int32')  # Instead of int64

# Drop unnecessary columns
df = df[['col1', 'col2']]  # Keep only needed columns

# Process in batches
for batch in np.array_split(df, 10):
    process(batch)
```

---

## 環境與設定

### 虛擬環境問題

<strong>問題</strong>: 虛擬環境無法啟用

<strong>解決方法</strong>:
```bash
# Windows
python -m venv venv
venv\Scripts\activate.bat

# macOS/Linux
python3 -m venv venv
source venv/bin/activate

# Check if activated (should show venv name in prompt)
which python  # Should point to venv python
```

<strong>問題</strong>: 已安裝套件，但在 Notebook 中找不到

<strong>解決方法</strong>:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git 問題

<strong>問題</strong>: 無法拉取最新變更－發生合併衝突

<strong>解決方法</strong>:
```bash
# Stash your changes
git stash

# Pull latest
git pull origin main

# Reapply your changes
git stash pop

# If conflicts, resolve manually or:
git checkout --theirs path/to/file  # Take remote version
git checkout --ours path/to/file    # Keep your version
```

### VS Code 整合

<strong>問題</strong>: 無法在 VS Code 中開啟 Jupyter Notebook

<strong>解決方法</strong>:
1. 在 VS Code 中安裝 Python 擴充功能
2. 在 VS Code 中安裝 Jupyter 擴充功能
3. 選取正確的 Python 解譯器： `Ctrl+Shift+P` →「Python：選取解譯器」
4. 重新啟動 VS Code

---

## 其他資源

- **Discord 討論區**: [在以下頻道中提出問題並分享解決方法： #ml-for-beginners 頻道](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [機器學習入門模組](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- <strong>影片教學</strong>: [YouTube 播放清單](https://aka.ms/ml-beginners-videos)
- <strong>問題追蹤工具</strong>: [回報錯誤](https://github.com/microsoft/ML-For-Beginners/issues)

---

## 問題仍未解決？

如果您已嘗試上述解決方法，但問題仍未解決：

1. <strong>搜尋現有問題</strong>: [GitHub Issues](https://github.com/microsoft/ML-For-Beginners/issues)
2. **查看 Discord 上的討論**: [Discord 討論區](https://aka.ms/foundry/discord)
3. <strong>提出新問題</strong>: 請包含以下資訊：
   - 您的作業系統及版本
   - Python/R 版本
   - 錯誤訊息 (完整的追蹤資訊)
   - 重現問題的步驟
   - 您已嘗試過的方法

我們會竭誠協助您! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->