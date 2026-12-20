# Guide to solve wahala

Dis guide go help you solve common wahala wey you fit get when you dey use the Machine Learning for Beginners curriculum. If you no find solution here, abeg check our [Discord Discussions](https://aka.ms/foundry/discord) or [open an issue](https://github.com/microsoft/ML-For-Beginners/issues).

## Contents

- [Installation Wahala](#installation-issues)
- [Jupyter Notebook Wahala](#jupyter-notebook-issues)
- [Python Package Wahala](#python-package-issues)
- [R Environment Wahala](#r-environment-issues)
- [Quiz Application Wahala](#quiz-application-issues)
- [Data and File Path Wahala](#data-and-file-path-issues)
- [Common Error Messages](#common-error-messages)
- [Performance Wahala](#performance-issues)
- [Environment and Configuration](#environment-and-configuration)

---

## Installation Wahala

### Python Installation

**Wahala**: `python: command not found`

**Solution**:
1. Install Python 3.11 or higher from [python.org](https://www.python.org/downloads/)
2. Check say installation don work: `python --version` or `python3 --version`
3. For macOS/Linux, you fit need to use `python3` instead of `python`

**Wahala**: Different Python versions dey cause conflict

**Solution**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Jupyter Installation

**Wahala**: `jupyter: command not found`

**Solution**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Wahala**: Jupyter no go open for browser

**Solution**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### R Installation

**Wahala**: R packages no dey install

**Solution**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Wahala**: IRkernel no dey available for Jupyter

**Solution**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Jupyter Notebook Wahala

### Kernel Wahala

**Wahala**: Kernel dey crash or restart again and again

**Solution**:
1. Restart the kernel: `Kernel → Restart`
2. Clear output and restart: `Kernel → Restart & Clear Output`
3. Check whether memory dey cause wahala (see [Performance Wahala](#performance-issues))
4. Try to run cells one by one make you identify the code wey dey cause wahala

**Wahala**: Dem select wrong Python kernel

**Solution**:
1. Check the current kernel: `Kernel → Change Kernel`
2. Select the correct Python version
3. If kernel no dey, create am:
```bash
python -m ipykernel install --user --name=ml-env
```

**Wahala**: Kernel no go start

**Solution**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Notebook Cell Wahala

**Wahala**: Cells dey run but dem no dey show output

**Solution**:
1. Check whether cell still dey run (look for `[*]` indicator)
2. Restart kernel and run all cells: `Kernel → Restart & Run All`
3. Check browser console for JavaScript errors (F12)

**Wahala**: No fit run cells - nothing dey happen when you click "Run"

**Solution**:
1. Check whether Jupyter server still dey run for terminal
2. Refresh the browser page
3. Close and open the notebook again
4. Restart Jupyter server

---

## Python Package Wahala

### Import Errors

**Wahala**: `ModuleNotFoundError: No module named 'sklearn'`

**Solution**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Wahala**: `ImportError: cannot import name 'X' from 'sklearn'`

**Solution**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Version Conflicts

**Wahala**: Errors because package versions no compatible

**Solution**:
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

**Wahala**: `pip install` dey fail because of permission errors

**Solution**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Data Loading Wahala

**Wahala**: `FileNotFoundError` when you dey load CSV files

**Solution**:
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

## R Environment Wahala

### Package Installation

**Wahala**: Package installation dey fail with compilation errors

**Solution**:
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

**Wahala**: `tidyverse` no go install

**Solution**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### RMarkdown Wahala

**Wahala**: RMarkdown no go render

**Solution**:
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

## Quiz Application Wahala

### Build and Installation

**Wahala**: `npm install` dey fail

**Solution**:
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

**Wahala**: Port 8080 don dey use

**Solution**:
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

### Build Errors

**Wahala**: `npm run build` dey fail

**Solution**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Wahala**: Linting errors dey stop the build

**Solution**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Data and File Path Wahala

### Path Wahala

**Wahala**: E no fit find data files when notebooks dey run

**Solution**:
1. **Always run notebooks from the directory wey dem dey inside**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Check relative paths for the code**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Use absolute paths if e need am**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Data Files Wey Missing

**Wahala**: Dataset files dey missing

**Solution**:
1. Check whether data suppose dey inside the repository - dem include most datasets
2. Some lessons fit need you to download data - check the lesson README
3. Make sure say you don pull the latest changes:
   ```bash
   git pull origin main
   ```

---

## Common Error Messages

### Memory Errors

**Error**: `MemoryError` or kernel dey crash when e dey process data

**Solution**:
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

### Convergence Warnings

**Warning**: `ConvergenceWarning: Maximum number of iterations reached`

**Solution**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Plotting Wahala

**Wahala**: Plots no dey show for Jupyter

**Solution**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Wahala**: Seaborn plots dey look different or dey cause errors

**Solution**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Encoding Errors

**Wahala**: `UnicodeDecodeError` when you dey read files

**Solution**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Performance Wahala

### Notebook Dey Run Slowly

**Wahala**: Notebooks dey take plenty time to run

**Solution**:
1. **Restart kernel to free memory**: `Kernel → Restart`
2. **Close notebooks wey you no dey use** make resources free
3. **Use smaller data samples for testing**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Check how your code dey perform** to find places wey dey slow am down:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Memory Use Too High

**Wahala**: System memory don nearly finish

**Solution**:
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

## Environment and Configuration

### Virtual Environment Wahala

**Wahala**: Virtual environment no dey activate

**Solution**:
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

**Wahala**: Packages don install but notebook no fit find dem

**Solution**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git Wahala

**Wahala**: No fit pull latest changes - merge conflicts dey

**Solution**:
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

### VS Code Integration

**Wahala**: Jupyter notebooks no dey open for VS Code

**Solution**:
1. Install Python extension for VS Code
2. Install Jupyter extension for VS Code
3. Select the correct Python interpreter: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. Restart VS Code

---

## More Resources

- **Discord Discussions**: [Ask questions and share solutions for the #ml-for-beginners channel](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [ML for Beginners modules](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Video Tutorials**: [YouTube Playlist](https://aka.ms/ml-beginners-videos)
- **Issue Tracker**: [Report bugs](https://github.com/microsoft/ML-For-Beginners/issues)

---

## You Still Get Wahala?

If you don try the solutions above and you still dey get wahala:

1. **Search for issues wey people don report**: [GitHub Issues](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Check discussions for Discord**: [Discord Discussions](https://aka.ms/foundry/discord)
3. **Open a new issue**: Include:
   - Your operating system and version
   - Python/R version
   - Error message (full traceback)
   - Steps to reproduce the wahala
   - Wetin you don already try

We dey here to help! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->