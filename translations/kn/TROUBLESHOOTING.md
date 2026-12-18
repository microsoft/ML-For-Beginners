# ಸಮಸ್ಯೆ ಪರಿಹಾರ ಮಾರ್ಗದರ್ಶಿ

Machine Learning for Beginners ಪಠ್ಯಕ್ರಮದೊಂದಿಗೆ ಕೆಲಸ ಮಾಡುವಾಗ ಎದುರಾಗುವ ಸಾಮಾನ್ಯ ಸಮಸ್ಯೆಗಳನ್ನು ಪರಿಹರಿಸಲು ಈ ಮಾರ್ಗದರ್ಶಿ ನಿಮಗೆ ಸಹಾಯ ಮಾಡುತ್ತದೆ. ಇಲ್ಲಿ ಪರಿಹಾರ ಸಿಗದಿದ್ದರೆ, ದಯವಿಟ್ಟು ನಮ್ಮ [Discord ಚರ್ಚೆಗಳು](https://aka.ms/foundry/discord) ಅಥವಾ [ಸಮಸ್ಯೆಯನ್ನು ವರದಿ ಮಾಡಿ](https://github.com/microsoft/ML-For-Beginners/issues).

## ವಿಷಯ ಸೂಚಿ

- [ಸ್ಥಾಪನೆ ಸಮಸ್ಯೆಗಳು](#installation-issues)
- [Jupyter Notebook ಸಮಸ್ಯೆಗಳು](#jupyter-notebook-issues)
- [Python ಪ್ಯಾಕೇಜ್ ಸಮಸ್ಯೆಗಳು](#python-package-issues)
- [R ಪರಿಸರದ ಸಮಸ್ಯೆಗಳು](#r-environment-issues)
- [ರಸಪ್ರಶ್ನೆ ಅಪ್ಲಿಕೇಶನ್ ಸಮಸ್ಯೆಗಳು](#quiz-application-issues)
- [ಡೇಟಾ ಮತ್ತು ಫೈಲ್ ಪಥದ ಸಮಸ್ಯೆಗಳು](#data-and-file-path-issues)
- [ಸಾಮಾನ್ಯ ದೋಷ ಸಂದೇಶಗಳು](#common-error-messages)
- [ಕಾರ್ಯಕ್ಷಮತೆ ಸಮಸ್ಯೆಗಳು](#performance-issues)
- [ಪರಿಸರ ಮತ್ತು ಸಂರಚನೆ](#environment-and-configuration)

---

## ಸ್ಥಾಪನೆ ಸಮಸ್ಯೆಗಳು

### Python ಸ್ಥಾಪನೆ

**ಸಮಸ್ಯೆ**: `python: command not found`

**ಪರಿಹಾರ**:
1. ಇಲ್ಲಿಂದ Python 3.11 ಅಥವಾ ಅದಕ್ಕಿಂತ ಹೆಚ್ಚಿನ ಆವೃತ್ತಿಯನ್ನು ಸ್ಥಾಪಿಸಿ: [python.org](https://www.python.org/downloads/)
2. ಸ್ಥಾಪನೆಯನ್ನು ಪರಿಶೀಲಿಸಿ: `python --version` ಅಥವಾ `python3 --version`
3. macOS ನಲ್ಲಿ/Linux ನಲ್ಲಿ, ನೀವು ಇದನ್ನು ಬಳಸಬೇಕಾಗಬಹುದು: `python3` ಇದರ ಬದಲಾಗಿ `python`

**ಸಮಸ್ಯೆ**: ಹಲವು Python ಆವೃತ್ತಿಗಳಿಂದ ಸಂಘರ್ಷ ಉಂಟಾಗುತ್ತಿದೆ

**ಪರಿಹಾರ**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Jupyter ಸ್ಥಾಪನೆ

**ಸಮಸ್ಯೆ**: `jupyter: command not found`

**ಪರಿಹಾರ**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**ಸಮಸ್ಯೆ**: Jupyter ಬ್ರೌಸರ್‌ನಲ್ಲಿ ತೆರೆಯುತ್ತಿಲ್ಲ

**ಪರಿಹಾರ**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### R ಸ್ಥಾಪನೆ

**ಸಮಸ್ಯೆ**: R ಪ್ಯಾಕೇಜ್‌ಗಳು ಸ್ಥಾಪನೆಯಾಗುತ್ತಿಲ್ಲ

**ಪರಿಹಾರ**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**ಸಮಸ್ಯೆ**: Jupyter ನಲ್ಲಿ IRkernel ಲಭ್ಯವಿಲ್ಲ

**ಪರಿಹಾರ**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Jupyter Notebook ಸಮಸ್ಯೆಗಳು

### ಕರ್ನಲ್ ಸಮಸ್ಯೆಗಳು

**ಸಮಸ್ಯೆ**: ಕರ್ನಲ್ ನಿರಂತರವಾಗಿ ನಿಂತುಹೋಗುತ್ತದೆ ಅಥವಾ ಮರುಪ್ರಾರಂಭವಾಗುತ್ತದೆ

**ಪರಿಹಾರ**:
1. ಕರ್ನಲ್ ಮರುಪ್ರಾರಂಭಿಸಿ: `Kernel → Restart`
2. ಔಟ್‌ಪುಟ್ ತೆರವುಗೊಳಿಸಿ ಮರುಪ್ರಾರಂಭಿಸಿ: `Kernel → Restart & Clear Output`
3. ಮೆಮೊರಿ ಸಮಸ್ಯೆಗಳಿವೆಯೇ ಎಂದು ಪರಿಶೀಲಿಸಿ (ಇದನ್ನು ನೋಡಿ [ಕಾರ್ಯಕ್ಷಮತೆ ಸಮಸ್ಯೆಗಳು](#performance-issues))
4. ಸಮಸ್ಯೆ ಉಂಟುಮಾಡುವ ಕೋಡ್ ಅನ್ನು ಗುರುತಿಸಲು ಸೆಲ್‌ಗಳನ್ನು ಒಂದೊಂದಾಗಿ ಚಲಾಯಿಸಿ

**ಸಮಸ್ಯೆ**: ತಪ್ಪಾದ Python ಕರ್ನಲ್ ಆಯ್ಕೆಯಾಗಿದೆ

**ಪರಿಹಾರ**:
1. ಪ್ರಸ್ತುತ ಕರ್ನಲ್ ಪರಿಶೀಲಿಸಿ: `Kernel → Change Kernel`
2. ಸರಿಯಾದ Python ಆವೃತ್ತಿಯನ್ನು ಆಯ್ಕೆಮಾಡಿ
3. ಕರ್ನಲ್ ಕಾಣಿಸದಿದ್ದರೆ, ಅದನ್ನು ರಚಿಸಿ:
```bash
python -m ipykernel install --user --name=ml-env
```

**ಸಮಸ್ಯೆ**: ಕರ್ನಲ್ ಪ್ರಾರಂಭವಾಗುವುದಿಲ್ಲ

**ಪರಿಹಾರ**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Notebook ಸೆಲ್ ಸಮಸ್ಯೆಗಳು

**ಸಮಸ್ಯೆ**: ಸೆಲ್‌ಗಳು ಚಲಿಸುತ್ತಿವೆ, ಆದರೆ ಔಟ್‌ಪುಟ್ ಕಾಣಿಸುತ್ತಿಲ್ಲ

**ಪರಿಹಾರ**:
1. ಸೆಲ್ ಇನ್ನೂ ಚಲಿಸುತ್ತಿದೆಯೇ ಎಂದು ಪರಿಶೀಲಿಸಿ (ಇದನ್ನು ನೋಡಿ: `[*]` ಸೂಚಕ)
2. ಕರ್ನಲ್ ಮರುಪ್ರಾರಂಭಿಸಿ ಮತ್ತು ಎಲ್ಲಾ ಸೆಲ್‌ಗಳನ್ನು ಚಲಾಯಿಸಿ: `Kernel → Restart & Run All`
3. JavaScript ದೋಷಗಳಿಗಾಗಿ ಬ್ರೌಸರ್ ಕನ್ಸೋಲ್ ಪರಿಶೀಲಿಸಿ (F12)

**ಸಮಸ್ಯೆ**: ಸೆಲ್‌ಗಳನ್ನು ಚಲಾಯಿಸಲು ಸಾಧ್ಯವಿಲ್ಲ — "Run" ಕ್ಲಿಕ್ ಮಾಡಿದಾಗ ಪ್ರತಿಕ್ರಿಯೆ ಇಲ್ಲ

**ಪರಿಹಾರ**:
1. ಟರ್ಮಿನಲ್‌ನಲ್ಲಿ Jupyter ಸರ್ವರ್ ಇನ್ನೂ ಚಾಲನೆಯಲ್ಲಿದೆಯೇ ಎಂದು ಪರಿಶೀಲಿಸಿ
2. ಬ್ರೌಸರ್ ಪುಟವನ್ನು ರಿಫ್ರೆಶ್ ಮಾಡಿ
3. Notebook ಮುಚ್ಚಿ ಮತ್ತೆ ತೆರೆಯಿರಿ
4. Jupyter ಸರ್ವರ್ ಮರುಪ್ರಾರಂಭಿಸಿ

---

## Python ಪ್ಯಾಕೇಜ್ ಸಮಸ್ಯೆಗಳು

### ಆಮದು ದೋಷಗಳು

**ಸಮಸ್ಯೆ**: `ModuleNotFoundError: No module named 'sklearn'`

**ಪರಿಹಾರ**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**ಸಮಸ್ಯೆ**: `ImportError: cannot import name 'X' from 'sklearn'`

**ಪರಿಹಾರ**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### ಆವೃತ್ತಿ ಸಂಘರ್ಷಗಳು

**ಸಮಸ್ಯೆ**: ಪ್ಯಾಕೇಜ್ ಆವೃತ್ತಿಗಳ ಹೊಂದಾಣಿಕೆಯಿಲ್ಲದ ದೋಷಗಳು

**ಪರಿಹಾರ**:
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

**ಸಮಸ್ಯೆ**: `pip install` ಅನುಮತಿ ದೋಷಗಳೊಂದಿಗೆ ವಿಫಲಗೊಳ್ಳುತ್ತದೆ

**ಪರಿಹಾರ**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### ಡೇಟಾ ಲೋಡ್ ಮಾಡುವ ಸಮಸ್ಯೆಗಳು

**ಸಮಸ್ಯೆ**: `FileNotFoundError` CSV ಫೈಲ್‌ಗಳನ್ನು ಲೋಡ್ ಮಾಡುವಾಗ

**ಪರಿಹಾರ**:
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

## R ಪರಿಸರದ ಸಮಸ್ಯೆಗಳು

### ಪ್ಯಾಕೇಜ್ ಸ್ಥಾಪನೆ

**ಸಮಸ್ಯೆ**: ಕಂಪೈಲೇಶನ್ ದೋಷಗಳಿಂದಾಗಿ ಪ್ಯಾಕೇಜ್ ಸ್ಥಾಪನೆ ವಿಫಲಗೊಳ್ಳುತ್ತದೆ

**ಪರಿಹಾರ**:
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

**ಸಮಸ್ಯೆ**: `tidyverse` ಸ್ಥಾಪನೆಯಾಗುವುದಿಲ್ಲ

**ಪರಿಹಾರ**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### RMarkdown ಸಮಸ್ಯೆಗಳು

**ಸಮಸ್ಯೆ**: RMarkdown ರೆಂಡರ್ ಆಗುವುದಿಲ್ಲ

**ಪರಿಹಾರ**:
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

## ರಸಪ್ರಶ್ನೆ ಅಪ್ಲಿಕೇಶನ್ ಸಮಸ್ಯೆಗಳು

### ಬಿಲ್ಡ್ ಮತ್ತು ಸ್ಥಾಪನೆ

**ಸಮಸ್ಯೆ**: `npm install` ವಿಫಲಗೊಳ್ಳುತ್ತದೆ

**ಪರಿಹಾರ**:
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

**ಸಮಸ್ಯೆ**: 8080 ಪೋರ್ಟ್ ಈಗಾಗಲೇ ಬಳಕೆಯಲ್ಲಿದೆ

**ಪರಿಹಾರ**:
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

### ಬಿಲ್ಡ್ ದೋಷಗಳು

**ಸಮಸ್ಯೆ**: `npm run build` ವಿಫಲಗೊಳ್ಳುತ್ತದೆ

**ಪರಿಹಾರ**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**ಸಮಸ್ಯೆ**: ಲಿಂಟಿಂಗ್ ದೋಷಗಳು ಬಿಲ್ಡ್‌ಗೆ ಅಡ್ಡಿಯಾಗುತ್ತಿವೆ

**ಪರಿಹಾರ**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## ಡೇಟಾ ಮತ್ತು ಫೈಲ್ ಪಥದ ಸಮಸ್ಯೆಗಳು

### ಪಥದ ಸಮಸ್ಯೆಗಳು

**ಸಮಸ್ಯೆ**: Notebook ಗಳನ್ನು ಚಲಾಯಿಸುವಾಗ ಡೇಟಾ ಫೈಲ್‌ಗಳು ಕಂಡುಬರುವುದಿಲ್ಲ

**ಪರಿಹಾರ**:
1. **Notebook ಗಳನ್ನು ಯಾವಾಗಲೂ ಅವು ಇರುವ ಡೈರೆಕ್ಟರಿಯಿಂದ ಚಲಾಯಿಸಿ**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **ಕೋಡ್‌ನಲ್ಲಿನ ಸಾಪೇಕ್ಷ ಪಥಗಳನ್ನು ಪರಿಶೀಲಿಸಿ**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **ಅಗತ್ಯವಿದ್ದರೆ ಸಂಪೂರ್ಣ ಪಥಗಳನ್ನು ಬಳಸಿ**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### ಡೇಟಾ ಫೈಲ್‌ಗಳು ಕಾಣೆಯಾಗಿವೆ

**ಸಮಸ್ಯೆ**: ಡೇಟಾಸೆಟ್ ಫೈಲ್‌ಗಳು ಕಾಣೆಯಾಗಿವೆ

**ಪರಿಹಾರ**:
1. ಡೇಟಾ ರೆಪೊಸಿಟರಿಯಲ್ಲಿ ಇರಬೇಕೇ ಎಂದು ಪರಿಶೀಲಿಸಿ — ಹೆಚ್ಚಿನ ಡೇಟಾಸೆಟ್‌ಗಳನ್ನು ಸೇರಿಸಲಾಗಿದೆ
2. ಕೆಲವು ಪಾಠಗಳಿಗೆ ಡೇಟಾವನ್ನು ಡೌನ್‌ಲೋಡ್ ಮಾಡಬೇಕಾಗಬಹುದು — ಪಾಠದ README ಪರಿಶೀಲಿಸಿ
3. ನೀವು ಇತ್ತೀಚಿನ ಬದಲಾವಣೆಗಳನ್ನು ಪಡೆದುಕೊಂಡಿದ್ದೀರಿ ಎಂದು ಖಚಿತಪಡಿಸಿಕೊಳ್ಳಿ:
   ```bash
   git pull origin main
   ```

---

## ಸಾಮಾನ್ಯ ದೋಷ ಸಂದೇಶಗಳು

### ಮೆಮೊರಿ ದೋಷಗಳು

**ದೋಷ**: `MemoryError` ಅಥವಾ ಡೇಟಾವನ್ನು ಸಂಸ್ಕರಿಸುವಾಗ ಕರ್ನಲ್ ನಿಂತುಹೋಗುತ್ತದೆ

**ಪರಿಹಾರ**:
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

### ಕನ್ವರ್ಜೆನ್ಸ್ ಎಚ್ಚರಿಕೆಗಳು

**ಎಚ್ಚರಿಕೆ**: `ConvergenceWarning: Maximum number of iterations reached`

**ಪರಿಹಾರ**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### ಪ್ಲಾಟಿಂಗ್ ಸಮಸ್ಯೆಗಳು

**ಸಮಸ್ಯೆ**: Jupyter ನಲ್ಲಿ ಪ್ಲಾಟ್‌ಗಳು ಕಾಣಿಸುತ್ತಿಲ್ಲ

**ಪರಿಹಾರ**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**ಸಮಸ್ಯೆ**: Seaborn ಪ್ಲಾಟ್‌ಗಳು ವಿಭಿನ್ನವಾಗಿ ಕಾಣುತ್ತವೆ ಅಥವಾ ದೋಷಗಳನ್ನು ಉಂಟುಮಾಡುತ್ತವೆ

**ಪರಿಹಾರ**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### ಯುನಿಕೋಡ್/ಎನ್‌ಕೋಡಿಂಗ್ ದೋಷಗಳು

**ಸಮಸ್ಯೆ**: `UnicodeDecodeError` ಫೈಲ್‌ಗಳನ್ನು ಓದುವಾಗ

**ಪರಿಹಾರ**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## ಕಾರ್ಯಕ್ಷಮತೆ ಸಮಸ್ಯೆಗಳು

### Notebook ನಿಧಾನವಾಗಿ ಕಾರ್ಯಗತಗೊಳ್ಳುವುದು

**ಸಮಸ್ಯೆ**: Notebook ಗಳು ಚಲಾಯಿಸಲು ಬಹಳ ನಿಧಾನವಾಗಿವೆ

**ಪರಿಹಾರ**:
1. **ಮೆಮೊರಿಯನ್ನು ಮುಕ್ತಗೊಳಿಸಲು ಕರ್ನಲ್ ಮರುಪ್ರಾರಂಭಿಸಿ**: `Kernel → Restart`
2. **ಬಳಕೆಯಲ್ಲಿಲ್ಲದ Notebook ಗಳನ್ನು ಮುಚ್ಚಿ** ಸಂಪನ್ಮೂಲಗಳನ್ನು ಮುಕ್ತಗೊಳಿಸಲು
3. **ಪರೀಕ್ಷೆಗಾಗಿ ಚಿಕ್ಕ ಡೇಟಾ ಮಾದರಿಗಳನ್ನು ಬಳಸಿ**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **ನಿಮ್ಮ ಕೋಡ್‌ನ ಕಾರ್ಯಕ್ಷಮತೆಯನ್ನು ವಿಶ್ಲೇಷಿಸಿ** ಕಾರ್ಯಕ್ಷಮತೆಯ ಅಡಚಣೆಗಳನ್ನು ಕಂಡುಹಿಡಿಯಲು:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### ಹೆಚ್ಚಿನ ಮೆಮೊರಿ ಬಳಕೆ

**ಸಮಸ್ಯೆ**: ಸಿಸ್ಟಮ್‌ನ ಮೆಮೊರಿ ಖಾಲಿಯಾಗುತ್ತಿದೆ

**ಪರಿಹಾರ**:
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

## ಪರಿಸರ ಮತ್ತು ಸಂರಚನೆ

### ವರ್ಚುವಲ್ ಪರಿಸರದ ಸಮಸ್ಯೆಗಳು

**ಸಮಸ್ಯೆ**: ವರ್ಚುವಲ್ ಪರಿಸರ ಸಕ್ರಿಯವಾಗುತ್ತಿಲ್ಲ

**ಪರಿಹಾರ**:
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

**ಸಮಸ್ಯೆ**: ಪ್ಯಾಕೇಜ್‌ಗಳು ಸ್ಥಾಪನೆಯಾಗಿವೆ, ಆದರೆ Notebook ನಲ್ಲಿ ಕಂಡುಬರುತ್ತಿಲ್ಲ

**ಪರಿಹಾರ**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git ಸಮಸ್ಯೆಗಳು

**ಸಮಸ್ಯೆ**: ಇತ್ತೀಚಿನ ಬದಲಾವಣೆಗಳನ್ನು ಪಡೆಯಲು ಸಾಧ್ಯವಿಲ್ಲ — ವಿಲೀನ ಸಂಘರ್ಷಗಳು

**ಪರಿಹಾರ**:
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

### VS Code ಏಕೀಕರಣ

**ಸಮಸ್ಯೆ**: Jupyter Notebook ಗಳು VS Code ನಲ್ಲಿ ತೆರೆಯುತ್ತಿಲ್ಲ

**ಪರಿಹಾರ**:
1. VS Code ನಲ್ಲಿ Python ವಿಸ್ತರಣೆಯನ್ನು ಸ್ಥಾಪಿಸಿ
2. VS Code ನಲ್ಲಿ Jupyter ವಿಸ್ತರಣೆಯನ್ನು ಸ್ಥಾಪಿಸಿ
3. ಸರಿಯಾದ Python ಇಂಟರ್ಪ್ರಿಟರ್ ಆಯ್ಕೆಮಾಡಿ: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. VS Code ಮರುಪ್ರಾರಂಭಿಸಿ

---

## ಹೆಚ್ಚುವರಿ ಸಂಪನ್ಮೂಲಗಳು

- **Discord ಚರ್ಚೆಗಳು**: [ಇಲ್ಲಿ ಪ್ರಶ್ನೆಗಳನ್ನು ಕೇಳಿ ಮತ್ತು ಪರಿಹಾರಗಳನ್ನು ಹಂಚಿಕೊಳ್ಳಿ: #ml-for-beginners ಚಾನಲ್](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [ML for Beginners ಮಾಡ್ಯೂಲ್‌ಗಳು](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **ವೀಡಿಯೊ ಟ್ಯುಟೋರಿಯಲ್‌ಗಳು**: [YouTube ಪ್ಲೇಲಿಸ್ಟ್](https://aka.ms/ml-beginners-videos)
- **ಸಮಸ್ಯೆ ಟ್ರ್ಯಾಕರ್**: [ದೋಷಗಳನ್ನು ವರದಿ ಮಾಡಿ](https://github.com/microsoft/ML-For-Beginners/issues)

---

## ಇನ್ನೂ ಸಮಸ್ಯೆಗಳಿವೆಯೇ?

ಮೇಲಿನ ಪರಿಹಾರಗಳನ್ನು ಪ್ರಯತ್ನಿಸಿದರೂ ಇನ್ನೂ ಸಮಸ್ಯೆಗಳು ಎದುರಾಗುತ್ತಿದ್ದರೆ:

1. **ಈಗಾಗಲೇ ಇರುವ ಸಮಸ್ಯೆಗಳನ್ನು ಹುಡುಕಿ**: [GitHub ಸಮಸ್ಯೆಗಳು](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Discord ನಲ್ಲಿ ಚರ್ಚೆಗಳನ್ನು ಪರಿಶೀಲಿಸಿ**: [Discord ಚರ್ಚೆಗಳು](https://aka.ms/foundry/discord)
3. **ಹೊಸ ಸಮಸ್ಯೆಯನ್ನು ವರದಿ ಮಾಡಿ**: ಇವುಗಳನ್ನು ಸೇರಿಸಿ:
   - ನಿಮ್ಮ ಆಪರೇಟಿಂಗ್ ಸಿಸ್ಟಮ್ ಮತ್ತು ಆವೃತ್ತಿ
   - Python/R ಆವೃತ್ತಿ
   - ದೋಷ ಸಂದೇಶ (ಸಂಪೂರ್ಣ ಟ್ರೇಸ್‌ಬ್ಯಾಕ್)
   - ಸಮಸ್ಯೆಯನ್ನು ಮರುಸೃಷ್ಟಿಸುವ ಹಂತಗಳು
   - ನೀವು ಈಗಾಗಲೇ ಪ್ರಯತ್ನಿಸಿರುವುದೇನು

ನಿಮಗೆ ಸಹಾಯ ಮಾಡಲು ನಾವು ಇಲ್ಲಿದ್ದೇವೆ! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ಅಸ್ವೀಕಾರ**:
ಈ ದಸ್ತಾವೇಜು AI ಅನುವಾದ ಸೇವೆ [Co-op Translator](https://github.com/Azure/co-op-translator) ಬಳಸಿ ಅನುವಾದಿಸಲಾಗಿದೆ. ನಾವು ನಿಖರತೆಯನ್ನು ಸಾಧಿಸಲು ಪ್ರಯತ್ನಿಸುತ್ತಿದ್ದರೂ, ದಯವಿಟ್ಟು ಗಮನಿಸಿ, ಸ್ವಯಂಚಾಲಿತ ಅನುವಾದಗಳಲ್ಲಿ ದೋಷಗಳು ಅಥವಾ ಅಸಡ್ಡೆಗಳು ಇರಬಹುದು. ಮೂಲ ಭಾಷೆಯಲ್ಲಿರುವ ಮೂಲ ದಸ್ತಾವೇಜು ಪ್ರಾಮಾಣಿಕ ಮೂಲವೆಂದು ಪರಿಗಣಿಸಬೇಕು. ಪ್ರಮುಖ ಮಾಹಿತಿಗಾಗಿ, ವೃತ್ತಿಪರ ಮಾನವ ಅನುವಾದವನ್ನು ಶಿಫಾರಸು ಮಾಡಲಾಗುತ್ತದೆ. ಈ ಅನುವಾದವನ್ನು ಬಳಸುವ ಮೂಲಕ ಉಂಟಾಗುವ ಯಾವುದೇ ತಪ್ಪು ಅರ್ಥಗಳ ಅಥವಾ ತಪ್ಪು ವ್ಯಾಖ್ಯಾನಗಳ ಬಗ್ಗೆ ನಾವು ಹೊಣೆಗಾರರಲ್ಲ.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->