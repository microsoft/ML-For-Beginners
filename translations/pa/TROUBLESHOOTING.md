# ਸਮੱਸਿਆ-ਨਿਵਾਰਣ ਗਾਈਡ

ਇਹ ਗਾਈਡ ਤੁਹਾਨੂੰ ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਫ਼ਾਰ ਬਿਗਿਨਰਜ਼ ਪਾਠਕ੍ਰਮ ਨਾਲ ਕੰਮ ਕਰਦੇ ਸਮੇਂ ਆਉਣ ਵਾਲੀਆਂ ਆਮ ਸਮੱਸਿਆਵਾਂ ਹੱਲ ਕਰਨ ਵਿੱਚ ਮਦਦ ਕਰਦੀ ਹੈ। ਜੇ ਤੁਹਾਨੂੰ ਇੱਥੇ ਹੱਲ ਨਹੀਂ ਮਿਲਦਾ, ਤਾਂ ਕਿਰਪਾ ਕਰਕੇ ਵੇਖੋ [Discord ਚਰਚਾਵਾਂ](https://aka.ms/foundry/discord) ਜਾਂ [ਇੱਕ ਸਮੱਸਿਆ ਦਰਜ ਕਰੋ](https://github.com/microsoft/ML-For-Beginners/issues).

## ਵਿਸ਼ਾ-ਸੂਚੀ

- [ਇੰਸਟਾਲੇਸ਼ਨ ਸਮੱਸਿਆਵਾਂ](#installation-issues)
- [Jupyter Notebook ਦੀਆਂ ਸਮੱਸਿਆਵਾਂ](#jupyter-notebook-issues)
- [Python ਪੈਕੇਜ ਸਮੱਸਿਆਵਾਂ](#python-package-issues)
- [R ਵਾਤਾਵਰਣ ਦੀਆਂ ਸਮੱਸਿਆਵਾਂ](#r-environment-issues)
- [ਕੁਇਜ਼ ਐਪਲੀਕੇਸ਼ਨ ਦੀਆਂ ਸਮੱਸਿਆਵਾਂ](#quiz-application-issues)
- [ਡਾਟਾ ਅਤੇ ਫ਼ਾਈਲ ਪਾਥ ਦੀਆਂ ਸਮੱਸਿਆਵਾਂ](#data-and-file-path-issues)
- [ਆਮ ਗਲਤੀ ਸੁਨੇਹੇ](#common-error-messages)
- [ਕਾਰਗੁਜ਼ਾਰੀ ਸੰਬੰਧੀ ਸਮੱਸਿਆਵਾਂ](#performance-issues)
- [ਵਾਤਾਵਰਣ ਅਤੇ ਸੰਰਚਨਾ](#environment-and-configuration)

---

## ਇੰਸਟਾਲੇਸ਼ਨ ਸਮੱਸਿਆਵਾਂ

### Python ਇੰਸਟਾਲੇਸ਼ਨ

**ਸਮੱਸਿਆ**: `python: command not found`

**ਹੱਲ**:
1. ਇੱਥੋਂ Python 3.11 ਜਾਂ ਇਸ ਤੋਂ ਨਵਾਂ ਸੰਸਕਰਣ ਇੰਸਟਾਲ ਕਰੋ [python.org](https://www.python.org/downloads/)
2. ਇੰਸਟਾਲੇਸ਼ਨ ਦੀ ਪੁਸ਼ਟੀ ਕਰੋ: `python --version` ਜਾਂ `python3 --version`
3. macOS ਉੱਤੇ/Linux ਉੱਤੇ, ਤੁਹਾਨੂੰ ਵਰਤਣ ਦੀ ਲੋੜ ਹੋ ਸਕਦੀ ਹੈ `python3` ਦੀ ਬਜਾਏ `python`

**ਸਮੱਸਿਆ**: Python ਦੇ ਕਈ ਸੰਸਕਰਣਾਂ ਕਾਰਨ ਟਕਰਾਅ

**ਹੱਲ**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Jupyter ਇੰਸਟਾਲੇਸ਼ਨ

**ਸਮੱਸਿਆ**: `jupyter: command not found`

**ਹੱਲ**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**ਸਮੱਸਿਆ**: Jupyter ਬ੍ਰਾਊਜ਼ਰ ਵਿੱਚ ਸ਼ੁਰੂ ਨਹੀਂ ਹੁੰਦਾ

**ਹੱਲ**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### R ਇੰਸਟਾਲੇਸ਼ਨ

**ਸਮੱਸਿਆ**: R ਪੈਕੇਜ ਇੰਸਟਾਲ ਨਹੀਂ ਹੁੰਦੇ

**ਹੱਲ**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**ਸਮੱਸਿਆ**: Jupyter ਵਿੱਚ IRkernel ਉਪਲਬਧ ਨਹੀਂ ਹੈ

**ਹੱਲ**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Jupyter Notebook ਦੀਆਂ ਸਮੱਸਿਆਵਾਂ

### ਕਰਨਲ ਦੀਆਂ ਸਮੱਸਿਆਵਾਂ

**ਸਮੱਸਿਆ**: ਕਰਨਲ ਵਾਰ-ਵਾਰ ਬੰਦ ਹੋ ਜਾਂਦਾ ਹੈ ਜਾਂ ਮੁੜ ਚਾਲੂ ਹੁੰਦਾ ਹੈ

**ਹੱਲ**:
1. ਕਰਨਲ ਮੁੜ ਚਾਲੂ ਕਰੋ: `Kernel → Restart`
2. ਆਉਟਪੁੱਟ ਸਾਫ਼ ਕਰਕੇ ਮੁੜ ਚਾਲੂ ਕਰੋ: `Kernel → Restart & Clear Output`
3. ਮੈਮੋਰੀ ਦੀਆਂ ਸਮੱਸਿਆਵਾਂ ਦੀ ਜਾਂਚ ਕਰੋ (ਵੇਖੋ [ਕਾਰਗੁਜ਼ਾਰੀ ਸੰਬੰਧੀ ਸਮੱਸਿਆਵਾਂ](#performance-issues))
4. ਸਮੱਸਿਆ ਪੈਦਾ ਕਰਨ ਵਾਲੇ ਕੋਡ ਦੀ ਪਛਾਣ ਕਰਨ ਲਈ ਸੈੱਲ ਵੱਖ-ਵੱਖ ਚਲਾਉਣ ਦੀ ਕੋਸ਼ਿਸ਼ ਕਰੋ

**ਸਮੱਸਿਆ**: ਗਲਤ Python ਕਰਨਲ ਚੁਣਿਆ ਗਿਆ ਹੈ

**ਹੱਲ**:
1. ਮੌਜੂਦਾ ਕਰਨਲ ਦੀ ਜਾਂਚ ਕਰੋ: `Kernel → Change Kernel`
2. ਸਹੀ Python ਸੰਸਕਰਣ ਚੁਣੋ
3. ਜੇ ਕਰਨਲ ਮੌਜੂਦ ਨਹੀਂ ਹੈ, ਤਾਂ ਇਸਨੂੰ ਬਣਾਓ:
```bash
python -m ipykernel install --user --name=ml-env
```

**ਸਮੱਸਿਆ**: ਕਰਨਲ ਸ਼ੁਰੂ ਨਹੀਂ ਹੁੰਦਾ

**ਹੱਲ**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Notebook ਸੈੱਲ ਦੀਆਂ ਸਮੱਸਿਆਵਾਂ

**ਸਮੱਸਿਆ**: ਸੈੱਲ ਚੱਲ ਰਹੇ ਹਨ ਪਰ ਆਉਟਪੁੱਟ ਨਹੀਂ ਦਿਖਾ ਰਹੇ

**ਹੱਲ**:
1. ਜਾਂਚੋ ਕਿ ਸੈੱਲ ਹਾਲੇ ਵੀ ਚੱਲ ਰਿਹਾ ਹੈ ਜਾਂ ਨਹੀਂ (ਲੱਭੋ `[*]` ਸੰਕੇਤਕ)
2. ਕਰਨਲ ਮੁੜ ਚਾਲੂ ਕਰਕੇ ਸਾਰੇ ਸੈੱਲ ਚਲਾਓ: `Kernel → Restart & Run All`
3. JavaScript ਦੀਆਂ ਗਲਤੀਆਂ ਲਈ ਬ੍ਰਾਊਜ਼ਰ ਕੰਸੋਲ ਦੀ ਜਾਂਚ ਕਰੋ (F12)

**ਸਮੱਸਿਆ**: ਸੈੱਲ ਨਹੀਂ ਚਲਾ ਸਕਦੇ — "Run" ਉੱਤੇ ਕਲਿੱਕ ਕਰਨ 'ਤੇ ਕੋਈ ਜਵਾਬ ਨਹੀਂ ਆਉਂਦਾ

**ਹੱਲ**:
1. ਜਾਂਚੋ ਕਿ Jupyter ਸਰਵਰ ਹਾਲੇ ਵੀ ਟਰਮੀਨਲ ਵਿੱਚ ਚੱਲ ਰਿਹਾ ਹੈ ਜਾਂ ਨਹੀਂ
2. ਬ੍ਰਾਊਜ਼ਰ ਪੰਨਾ ਰੀਫ੍ਰੈਸ਼ ਕਰੋ
3. Notebook ਬੰਦ ਕਰਕੇ ਮੁੜ ਖੋਲ੍ਹੋ
4. Jupyter ਸਰਵਰ ਮੁੜ ਚਾਲੂ ਕਰੋ

---

## Python ਪੈਕੇਜ ਸਮੱਸਿਆਵਾਂ

### ਇੰਪੋਰਟ ਦੀਆਂ ਗਲਤੀਆਂ

**ਸਮੱਸਿਆ**: `ModuleNotFoundError: No module named 'sklearn'`

**ਹੱਲ**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**ਸਮੱਸਿਆ**: `ImportError: cannot import name 'X' from 'sklearn'`

**ਹੱਲ**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### ਸੰਸਕਰਣਾਂ ਦੇ ਟਕਰਾਅ

**ਸਮੱਸਿਆ**: ਪੈਕੇਜ ਸੰਸਕਰਣਾਂ ਦੀ ਅਸੰਗਤਤਾ ਸੰਬੰਧੀ ਗਲਤੀਆਂ

**ਹੱਲ**:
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

**ਸਮੱਸਿਆ**: `pip install` ਅਧਿਕਾਰ ਸੰਬੰਧੀ ਗਲਤੀਆਂ ਨਾਲ ਅਸਫਲ ਹੁੰਦਾ ਹੈ

**ਹੱਲ**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### ਡਾਟਾ ਲੋਡ ਕਰਨ ਦੀਆਂ ਸਮੱਸਿਆਵਾਂ

**ਸਮੱਸਿਆ**: `FileNotFoundError` CSV ਫ਼ਾਈਲਾਂ ਲੋਡ ਕਰਦੇ ਸਮੇਂ

**ਹੱਲ**:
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

## R ਵਾਤਾਵਰਣ ਦੀਆਂ ਸਮੱਸਿਆਵਾਂ

### ਪੈਕੇਜ ਇੰਸਟਾਲੇਸ਼ਨ

**ਸਮੱਸਿਆ**: ਕੰਪਾਈਲੇਸ਼ਨ ਦੀਆਂ ਗਲਤੀਆਂ ਕਾਰਨ ਪੈਕੇਜ ਇੰਸਟਾਲੇਸ਼ਨ ਅਸਫਲ ਹੁੰਦੀ ਹੈ

**ਹੱਲ**:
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

**ਸਮੱਸਿਆ**: `tidyverse` ਇੰਸਟਾਲ ਨਹੀਂ ਹੁੰਦਾ

**ਹੱਲ**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### RMarkdown ਦੀਆਂ ਸਮੱਸਿਆਵਾਂ

**ਸਮੱਸਿਆ**: RMarkdown ਰੈਂਡਰ ਨਹੀਂ ਹੁੰਦਾ

**ਹੱਲ**:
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

## ਕੁਇਜ਼ ਐਪਲੀਕੇਸ਼ਨ ਦੀਆਂ ਸਮੱਸਿਆਵਾਂ

### ਬਿਲਡ ਅਤੇ ਇੰਸਟਾਲੇਸ਼ਨ

**ਸਮੱਸਿਆ**: `npm install` ਅਸਫਲ ਹੁੰਦਾ ਹੈ

**ਹੱਲ**:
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

**ਸਮੱਸਿਆ**: Port 8080 ਪਹਿਲਾਂ ਹੀ ਵਰਤੋਂ ਵਿੱਚ ਹੈ

**ਹੱਲ**:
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

### ਬਿਲਡ ਦੀਆਂ ਗਲਤੀਆਂ

**ਸਮੱਸਿਆ**: `npm run build` ਅਸਫਲ ਹੁੰਦਾ ਹੈ

**ਹੱਲ**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**ਸਮੱਸਿਆ**: ਲਿੰਟਿੰਗ ਦੀਆਂ ਗਲਤੀਆਂ ਬਿਲਡ ਨੂੰ ਰੋਕ ਰਹੀਆਂ ਹਨ

**ਹੱਲ**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## ਡਾਟਾ ਅਤੇ ਫ਼ਾਈਲ ਪਾਥ ਦੀਆਂ ਸਮੱਸਿਆਵਾਂ

### ਪਾਥ ਦੀਆਂ ਸਮੱਸਿਆਵਾਂ

**ਸਮੱਸਿਆ**: Notebook ਚਲਾਉਂਦੇ ਸਮੇਂ ਡਾਟਾ ਫ਼ਾਈਲਾਂ ਨਹੀਂ ਮਿਲਦੀਆਂ

**ਹੱਲ**:
1. **Notebook ਹਮੇਸ਼ਾ ਉਸਦੀ ਆਪਣੀ ਡਾਇਰੈਕਟਰੀ ਤੋਂ ਚਲਾਓ**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **ਕੋਡ ਵਿੱਚ ਸੰਬੰਧਿਤ ਪਾਥਾਂ ਦੀ ਜਾਂਚ ਕਰੋ**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **ਲੋੜ ਪੈਣ 'ਤੇ ਪੂਰੇ ਪਾਥ ਵਰਤੋ**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### ਗੁੰਮ ਡਾਟਾ ਫ਼ਾਈਲਾਂ

**ਸਮੱਸਿਆ**: ਡਾਟਾਸੈੱਟ ਫ਼ਾਈਲਾਂ ਗੁੰਮ ਹਨ

**ਹੱਲ**:
1. ਜਾਂਚੋ ਕਿ ਡਾਟਾ ਰਿਪੋਜ਼ਟਰੀ ਵਿੱਚ ਹੋਣਾ ਚਾਹੀਦਾ ਹੈ ਜਾਂ ਨਹੀਂ — ਜ਼ਿਆਦਾਤਰ ਡਾਟਾਸੈੱਟ ਸ਼ਾਮਲ ਹੁੰਦੇ ਹਨ
2. ਕੁਝ ਪਾਠਾਂ ਲਈ ਡਾਟਾ ਡਾਊਨਲੋਡ ਕਰਨ ਦੀ ਲੋੜ ਹੋ ਸਕਦੀ ਹੈ — ਪਾਠ ਦੀ README ਵੇਖੋ
3. ਯਕੀਨੀ ਬਣਾਓ ਕਿ ਤੁਸੀਂ ਨਵੀਨਤਮ ਤਬਦੀਲੀਆਂ ਖਿੱਚ ਲਈਆਂ ਹਨ:
   ```bash
   git pull origin main
   ```

---

## ਆਮ ਗਲਤੀ ਸੁਨੇਹੇ

### ਮੈਮੋਰੀ ਦੀਆਂ ਗਲਤੀਆਂ

**ਗਲਤੀ**: `MemoryError` ਜਾਂ ਡਾਟਾ ਪ੍ਰੋਸੈਸ ਕਰਦੇ ਸਮੇਂ ਕਰਨਲ ਬੰਦ ਹੋ ਜਾਂਦਾ ਹੈ

**ਹੱਲ**:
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

### ਕਨਵਰਜੈਂਸ ਚੇਤਾਵਨੀਆਂ

**ਚੇਤਾਵਨੀ**: `ConvergenceWarning: Maximum number of iterations reached`

**ਹੱਲ**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### ਪਲਾਟ ਬਣਾਉਣ ਦੀਆਂ ਸਮੱਸਿਆਵਾਂ

**ਸਮੱਸਿਆ**: Jupyter ਵਿੱਚ ਪਲਾਟ ਨਹੀਂ ਦਿਖਾਈ ਦੇ ਰਹੇ

**ਹੱਲ**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**ਸਮੱਸਿਆ**: Seaborn ਪਲਾਟ ਵੱਖਰੇ ਦਿਖਦੇ ਹਨ ਜਾਂ ਗਲਤੀਆਂ ਦਿੰਦੇ ਹਨ

**ਹੱਲ**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### ਯੂਨੀਕੋਡ/ਏਨਕੋਡਿੰਗ ਦੀਆਂ ਗਲਤੀਆਂ

**ਸਮੱਸਿਆ**: `UnicodeDecodeError` ਫ਼ਾਈਲਾਂ ਪੜ੍ਹਦੇ ਸਮੇਂ

**ਹੱਲ**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## ਕਾਰਗੁਜ਼ਾਰੀ ਸੰਬੰਧੀ ਸਮੱਸਿਆਵਾਂ

### Notebook ਹੌਲੀ ਚੱਲਣਾ

**ਸਮੱਸਿਆ**: Notebook ਚਲਾਉਣ ਵਿੱਚ ਬਹੁਤ ਸਮਾਂ ਲੱਗਦਾ ਹੈ

**ਹੱਲ**:
1. **ਮੈਮੋਰੀ ਖਾਲੀ ਕਰਨ ਲਈ ਕਰਨਲ ਮੁੜ ਚਾਲੂ ਕਰੋ**: `Kernel → Restart`
2. **ਨਾ ਵਰਤੇ ਜਾ ਰਹੇ Notebook ਬੰਦ ਕਰੋ** ਸਰੋਤ ਖਾਲੀ ਕਰਨ ਲਈ
3. **ਜਾਂਚ ਲਈ ਛੋਟੇ ਡਾਟਾ ਨਮੂਨੇ ਵਰਤੋ**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **ਆਪਣੇ ਕੋਡ ਦੀ ਪ੍ਰੋਫ਼ਾਈਲਿੰਗ ਕਰੋ** ਰੁਕਾਵਟਾਂ ਲੱਭਣ ਲਈ:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### ਮੈਮੋਰੀ ਦੀ ਵੱਧ ਵਰਤੋਂ

**ਸਮੱਸਿਆ**: ਸਿਸਟਮ ਦੀ ਮੈਮੋਰੀ ਖ਼ਤਮ ਹੋ ਰਹੀ ਹੈ

**ਹੱਲ**:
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

## ਵਾਤਾਵਰਣ ਅਤੇ ਸੰਰਚਨਾ

### ਵਰਚੁਅਲ ਵਾਤਾਵਰਣ ਦੀਆਂ ਸਮੱਸਿਆਵਾਂ

**ਸਮੱਸਿਆ**: ਵਰਚੁਅਲ ਵਾਤਾਵਰਣ ਸਰਗਰਮ ਨਹੀਂ ਹੁੰਦਾ

**ਹੱਲ**:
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

**ਸਮੱਸਿਆ**: ਪੈਕੇਜ ਇੰਸਟਾਲ ਹਨ ਪਰ Notebook ਵਿੱਚ ਨਹੀਂ ਮਿਲਦੇ

**ਹੱਲ**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git ਦੀਆਂ ਸਮੱਸਿਆਵਾਂ

**ਸਮੱਸਿਆ**: ਨਵੀਨਤਮ ਤਬਦੀਲੀਆਂ ਨਹੀਂ ਖਿੱਚ ਸਕਦੇ — ਮਰਜ ਟਕਰਾਅ

**ਹੱਲ**:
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

### VS Code ਇੰਟੀਗ੍ਰੇਸ਼ਨ

**ਸਮੱਸਿਆ**: Jupyter Notebook VS Code ਵਿੱਚ ਨਹੀਂ ਖੁੱਲ੍ਹਦੇ

**ਹੱਲ**:
1. VS Code ਵਿੱਚ Python ਐਕਸਟੈਂਸ਼ਨ ਇੰਸਟਾਲ ਕਰੋ
2. VS Code ਵਿੱਚ Jupyter ਐਕਸਟੈਂਸ਼ਨ ਇੰਸਟਾਲ ਕਰੋ
3. ਸਹੀ Python ਇੰਟਰਪ੍ਰੀਟਰ ਚੁਣੋ: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. VS Code ਮੁੜ ਚਾਲੂ ਕਰੋ

---

## ਵਾਧੂ ਸਰੋਤ

- **Discord ਚਰਚਾਵਾਂ**: [ਇੱਥੇ ਸਵਾਲ ਪੁੱਛੋ ਅਤੇ ਹੱਲ ਸਾਂਝੇ ਕਰੋ #ml-for-beginners ਚੈਨਲ](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [ਬਿਗਿਨਰਜ਼ ਲਈ ML ਮੋਡੀਊਲ](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **ਵੀਡੀਓ ਟਿਊਟੋਰਿਅਲ**: [YouTube ਪਲੇਲਿਸਟ](https://aka.ms/ml-beginners-videos)
- **ਸਮੱਸਿਆ ਟ੍ਰੈਕਰ**: [ਬੱਗਾਂ ਦੀ ਰਿਪੋਰਟ ਕਰੋ](https://github.com/microsoft/ML-For-Beginners/issues)

---

## ਹਾਲੇ ਵੀ ਸਮੱਸਿਆਵਾਂ ਆ ਰਹੀਆਂ ਹਨ?

ਜੇ ਤੁਸੀਂ ਉਪਰਲੇ ਹੱਲ ਅਜ਼ਮਾ ਲਏ ਹਨ ਅਤੇ ਫਿਰ ਵੀ ਸਮੱਸਿਆਵਾਂ ਆ ਰਹੀਆਂ ਹਨ:

1. **ਮੌਜੂਦਾ ਸਮੱਸਿਆਵਾਂ ਖੋਜੋ**: [GitHub ਸਮੱਸਿਆਵਾਂ](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Discord ਵਿੱਚ ਚਰਚਾਵਾਂ ਵੇਖੋ**: [Discord ਚਰਚਾਵਾਂ](https://aka.ms/foundry/discord)
3. **ਨਵੀਂ ਸਮੱਸਿਆ ਦਰਜ ਕਰੋ**: ਇਹ ਜਾਣਕਾਰੀ ਸ਼ਾਮਲ ਕਰੋ:
   - ਤੁਹਾਡਾ ਓਪਰੇਟਿੰਗ ਸਿਸਟਮ ਅਤੇ ਸੰਸਕਰਣ
   - Python/R ਦਾ ਸੰਸਕਰਣ
   - ਗਲਤੀ ਸੁਨੇਹਾ (ਪੂਰਾ ਟ੍ਰੇਸਬੈਕ)
   - ਸਮੱਸਿਆ ਦੁਹਰਾਉਣ ਦੇ ਕਦਮ
   - ਤੁਸੀਂ ਹੁਣ ਤੱਕ ਕੀ ਕੋਸ਼ਿਸ਼ ਕੀਤੀ ਹੈ

ਅਸੀਂ ਮਦਦ ਲਈ ਇੱਥੇ ਹਾਂ! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ਅਸਵੀਕਾਰੋਪਣ**:
ਇਸ ਦਸਤਾਵੇਜ਼ ਦਾ ਅਨੁਵਾਦ ਏਆਈ ਅਨੁਵਾਦ ਸੇਵਾ [Co-op Translator](https://github.com/Azure/co-op-translator) ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਕੀਤਾ ਗਿਆ ਹੈ। ਜਦੋਂ ਕਿ ਅਸੀਂ ਸਹੀਤਾਵਾਂ ਲਈ ਯਤਨਸ਼ੀਲ ਹਾਂ, ਕਿਰਪਾ ਕਰਕੇ ਧਿਆਨ ਰੱਖੋ ਕਿ ਸਵੈਚਾਲਿਤ ਅਨੁਵਾਦਾਂ ਵਿੱਚ ਗਲਤੀਆਂ ਜਾਂ ਅਸਮੱਤਿਆਵਾਂ ਹੋ ਸਕਦੀਆਂ ਹਨ। ਮੂਲ ਦਸਤਾਵੇਜ਼ ਆਪਣੀ ਮੂਲ ਭਾਸ਼ਾ ਵਿੱਚ ਅਧਿਕਾਰਕ ਸਰੋਤ ਮੰਨਿਆ ਜਾਣਾ ਚਾਹੀਦਾ ਹੈ। ਜਰੂਰੀ ਜਾਣਕਾਰੀ ਲਈ, ਪੇਸ਼ੇਵਰ ਮਨੁੱਖੀ ਅਨੁਵਾਦ ਦੀ ਸਿਫ਼ਾਰਸ਼ ਕੀਤੀ ਜਾਂਦੀ ਹੈ। ਅਸੀਂ ਇਸ ਅਨੁਵਾਦ ਦੇ ਉਪਯੋਗ ਤੋਂ ਪੈਦਾ ਹੋਣ ਵਾਲੀਆਂ ਕਿਸੇ ਵੀ ਗਲਤਫਹਿਮੀਆਂ ਜਾਂ ਗਲਤ ਵਿਆਖਿਆਵਾਂ ਲਈ ਜਵਾਬਦੇਹ ਨਹੀਂ ਹਾਂ।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->