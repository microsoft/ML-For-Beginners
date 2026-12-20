# Gabay sa Pag-troubleshoot

Tinutulungan ka ng gabay na ito na lutasin ang mga karaniwang problema sa paggamit ng kurikulum na Machine Learning for Beginners. Kung wala kang makitang solusyon dito, tingnan ang aming [Mga Talakayan sa Discord](https://aka.ms/foundry/discord) o [magbukas ng isyu](https://github.com/microsoft/ML-For-Beginners/issues).

## Talaan ng mga Nilalaman

- [Mga Problema sa Pag-install](#installation-issues)
- [Mga Problema sa Jupyter Notebook](#jupyter-notebook-issues)
- [Mga Problema sa Python Package](#python-package-issues)
- [Mga Problema sa R Environment](#r-environment-issues)
- [Mga Problema sa Quiz Application](#quiz-application-issues)
- [Mga Problema sa Data at File Path](#data-and-file-path-issues)
- [Mga Karaniwang Mensahe ng Error](#common-error-messages)
- [Mga Problema sa Performance](#performance-issues)
- [Environment at Configuration](#environment-and-configuration)

---

## Mga Problema sa Pag-install

### Pag-install ng Python

**Problema**: `python: command not found`

**Solusyon**:
1. Mag-install ng Python 3.11 o mas bago mula sa [python.org](https://www.python.org/downloads/)
2. Tiyakin ang pagkaka-install: `python --version` o `python3 --version`
3. Sa macOS/Linux, maaaring kailanganin mong gamitin ang `python3` sa halip na `python`

**Problema**: Nagkakasalungat ang maraming bersyon ng Python

**Solusyon**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Pag-install ng Jupyter

**Problema**: `jupyter: command not found`

**Solusyon**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Problema**: Hindi nagbubukas ang Jupyter sa browser

**Solusyon**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Pag-install ng R

**Problema**: Hindi ma-install ang mga R package

**Solusyon**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Problema**: Hindi available ang IRkernel sa Jupyter

**Solusyon**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Mga Problema sa Jupyter Notebook

### Mga Problema sa Kernel

**Problema**: Paulit-ulit na nagla-crash o nagre-restart ang kernel

**Solusyon**:
1. I-restart ang kernel: `Kernel → Restart`
2. Burahin ang output at mag-restart: `Kernel → Restart & Clear Output`
3. Suriin kung may mga problema sa memory (tingnan ang [Mga Problema sa Performance](#performance-issues))
4. Subukang patakbuhin nang paisa-isa ang mga cell para matukoy ang problematikong code

**Problema**: Maling Python kernel ang napili

**Solusyon**:
1. Suriin ang kasalukuyang kernel: `Kernel → Change Kernel`
2. Piliin ang tamang bersyon ng Python
3. Kung nawawala ang kernel, gawin ito:
```bash
python -m ipykernel install --user --name=ml-env
```

**Problema**: Hindi nagsisimula ang kernel

**Solusyon**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Mga Problema sa Cell ng Notebook

**Problema**: Tumatakbo ang mga cell pero walang ipinapakitang output

**Solusyon**:
1. Tingnan kung tumatakbo pa ang cell (hanapin ang `[*]` indicator)
2. I-restart ang kernel at patakbuhin ang lahat ng cell: `Kernel → Restart & Run All`
3. Suriin ang console ng browser kung may mga error sa JavaScript (F12)

**Problema**: Hindi mapatakbo ang mga cell - walang tugon kapag iki-click ang "Run"

**Solusyon**:
1. Tingnan kung tumatakbo pa ang Jupyter server sa terminal
2. I-refresh ang pahina ng browser
3. Isara at buksang muli ang notebook
4. I-restart ang Jupyter server

---

## Mga Problema sa Python Package

### Mga Error sa Import

**Problema**: `ModuleNotFoundError: No module named 'sklearn'`

**Solusyon**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Problema**: `ImportError: cannot import name 'X' from 'sklearn'`

**Solusyon**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Mga Salungatan sa Bersyon

**Problema**: Mga error dahil hindi magkatugma ang bersyon ng package

**Solusyon**:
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

**Problema**: `pip install` nabibigo dahil sa mga error sa pahintulot

**Solusyon**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Mga Problema sa Pag-load ng Data

**Problema**: `FileNotFoundError` kapag naglo-load ng mga CSV file

**Solusyon**:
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

## Mga Problema sa R Environment

### Pag-install ng Package

**Problema**: Nabibigo ang pag-install ng package dahil sa mga error sa pag-compile

**Solusyon**:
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

**Problema**: `tidyverse` hindi ma-install

**Solusyon**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Mga Problema sa RMarkdown

**Problema**: Hindi nagre-render ang RMarkdown

**Solusyon**:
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

## Mga Problema sa Quiz Application

### Pagbuo at Pag-install

**Problema**: `npm install` nabibigo

**Solusyon**:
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

**Problema**: Ginagamit na ang port 8080

**Solusyon**:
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

### Mga Error sa Pagbuo

**Problema**: `npm run build` nabibigo

**Solusyon**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Problema**: Mga error sa lint na pumipigil sa pagbuo

**Solusyon**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Mga Problema sa Data at File Path

### Mga Problema sa Path

**Problema**: Hindi makita ang mga data file kapag pinapatakbo ang mga notebook

**Solusyon**:
1. **Palaging patakbuhin ang mga notebook mula sa direktoryong kinalalagyan ng mga ito**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Suriin ang mga relative path sa code**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Gumamit ng mga absolute path kung kinakailangan**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Nawawalang mga Data File

**Problema**: Nawawala ang mga dataset file

**Solusyon**:
1. Tingnan kung dapat nasa repository ang data - kasama ang karamihan sa mga dataset
2. Maaaring kailangang mag-download ng data para sa ilang aralin - tingnan ang README ng aralin
3. Tiyaking nakuha mo ang pinakabagong mga pagbabago:
   ```bash
   git pull origin main
   ```

---

## Mga Karaniwang Mensahe ng Error

### Mga Error sa Memory

**Error**: `MemoryError` o nagka-crash ang kernel habang nagpoproseso ng data

**Solusyon**:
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

### Mga Babala sa Convergence

**Babala**: `ConvergenceWarning: Maximum number of iterations reached`

**Solusyon**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Mga Problema sa Pag-plot

**Problema**: Hindi lumalabas ang mga plot sa Jupyter

**Solusyon**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Problema**: Iba ang hitsura ng mga Seaborn plot o nagdudulot ang mga ito ng mga error

**Solusyon**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Mga Error sa Encoding

**Problema**: `UnicodeDecodeError` kapag nagbabasa ng mga file

**Solusyon**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Mga Problema sa Performance

### Mabagal na Pagpapatakbo ng Notebook

**Problema**: Napakabagal patakbuhin ng mga notebook

**Solusyon**:
1. **I-restart ang kernel para magbakante ng memory**: `Kernel → Restart`
2. **Isara ang mga notebook na hindi ginagamit** para magbakante ng mga resource
3. **Gumamit ng mas maliliit na sample ng data para sa pagsubok**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **I-profile ang iyong code** para mahanap ang mga bahaging nagpapabagal:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Mataas na Paggamit ng Memory

**Problema**: Nauubusan ng memory ang system

**Solusyon**:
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

## Environment at Configuration

### Mga Problema sa Virtual Environment

**Problema**: Hindi naa-activate ang virtual environment

**Solusyon**:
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

**Problema**: Naka-install ang mga package pero hindi makita sa notebook

**Solusyon**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Mga Problema sa Git

**Problema**: Hindi makuha ang pinakabagong mga pagbabago - may mga salungatan sa merge

**Solusyon**:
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

### Pagsasama sa VS Code

**Problema**: Hindi bumubukas ang mga Jupyter notebook sa VS Code

**Solusyon**:
1. I-install ang Python extension sa VS Code
2. I-install ang Jupyter extension sa VS Code
3. Piliin ang tamang Python interpreter: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. I-restart ang VS Code

---

## Mga Karagdagang Mapagkukunan

- **Mga Talakayan sa Discord**: [Magtanong at magbahagi ng mga solusyon sa #channel na ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [Mga module ng ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Mga Video Tutorial**: [Playlist sa YouTube](https://aka.ms/ml-beginners-videos)
- **Tagasubaybay ng Isyu**: [Mag-ulat ng mga bug](https://github.com/microsoft/ML-For-Beginners/issues)

---

## May Problema Pa Rin?

Kung sinubukan mo na ang mga solusyon sa itaas pero nakakaranas ka pa rin ng mga problema:

1. **Maghanap sa mga kasalukuyang isyu**: [Mga Isyu sa GitHub](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Tingnan ang mga talakayan sa Discord**: [Mga Talakayan sa Discord](https://aka.ms/foundry/discord)
3. **Magbukas ng bagong isyu**: Isama ang:
   - Ang iyong operating system at bersyon nito
   - Bersyon ng Python/Bersyon ng R
   - Mensahe ng error (buong traceback)
   - Mga hakbang para muling maganap ang problema
   - Mga nasubukan mo na

Nandito kami para tumulong! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->