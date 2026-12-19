# Felsökningsguide

Den här guiden hjälper dig att lösa vanliga problem när du arbetar med läroplanen Machine Learning for Beginners. Om du inte hittar en lösning här kan du läsa våra [Discord-diskussioner](https://aka.ms/foundry/discord) eller [skapa ett ärende](https://github.com/microsoft/ML-For-Beginners/issues).

## Innehållsförteckning

- [Installationsproblem](#installation-issues)
- [Problem med Jupyter Notebook](#jupyter-notebook-issues)
- [Problem med Python-paket](#python-package-issues)
- [Problem med R-miljön](#r-environment-issues)
- [Problem med frågeappen](#quiz-application-issues)
- [Problem med data och filsökvägar](#data-and-file-path-issues)
- [Vanliga felmeddelanden](#common-error-messages)
- [Prestandaproblem](#performance-issues)
- [Miljö och konfiguration](#environment-and-configuration)

---

## Installationsproblem

### Python-installation

**Problem**: `python: command not found`

**Lösning**:
1. Installera Python 3.11 eller senare från [python.org](https://www.python.org/downloads/)
2. Verifiera installationen: `python --version` eller `python3 --version`
3. På macOS/Linux kan du behöva använda `python3` i stället för `python`

**Problem**: Flera Python-versioner orsakar konflikter

**Lösning**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Jupyter-installation

**Problem**: `jupyter: command not found`

**Lösning**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Problem**: Jupyter startar inte i webbläsaren

**Lösning**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### R-installation

**Problem**: R-paket går inte att installera

**Lösning**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Problem**: IRkernel är inte tillgängligt i Jupyter

**Lösning**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Problem med Jupyter Notebook

### Kärnproblem

**Problem**: Kärnan kraschar eller startar om hela tiden

**Lösning**:
1. Starta om kärnan: `Kernel → Restart`
2. Rensa utdata och starta om: `Kernel → Restart & Clear Output`
3. Kontrollera om det finns minnesproblem (se [Prestandaproblem](#performance-issues))
4. Prova att köra cellerna en i taget för att hitta problematisk kod

**Problem**: Fel Python-kärna har valts

**Lösning**:
1. Kontrollera den aktuella kärnan: `Kernel → Change Kernel`
2. Välj rätt Python-version
3. Om kärnan saknas, skapa den:
```bash
python -m ipykernel install --user --name=ml-env
```

**Problem**: Kärnan startar inte

**Lösning**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Problem med anteckningsboksceller

**Problem**: Cellerna körs men visar inga utdata

**Lösning**:
1. Kontrollera om cellen fortfarande körs (leta efter `[*]` indikatorn)
2. Starta om kärnan och kör alla celler: `Kernel → Restart & Run All`
3. Kontrollera om det finns JavaScript-fel i webbläsarens konsol (F12)

**Problem**: Det går inte att köra celler – inget händer när du klickar på ”Kör”

**Lösning**:
1. Kontrollera om Jupyter-servern fortfarande körs i terminalen
2. Uppdatera webbläsarsidan
3. Stäng och öppna anteckningsboken igen
4. Starta om Jupyter-servern

---

## Problem med Python-paket

### Importfel

**Problem**: `ModuleNotFoundError: No module named 'sklearn'`

**Lösning**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Problem**: `ImportError: cannot import name 'X' from 'sklearn'`

**Lösning**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Versionskonflikter

**Problem**: Fel på grund av inkompatibla paketversioner

**Lösning**:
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

**Problem**: `pip install` misslyckas med behörighetsfel

**Lösning**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Problem med datainläsning

**Problem**: `FileNotFoundError` när CSV-filer läses in

**Lösning**:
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

## Problem med R-miljön

### Paketinstallation

**Problem**: Paketinstallationen misslyckas med kompileringsfel

**Lösning**:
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

**Problem**: `tidyverse` går inte att installera

**Lösning**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Problem med RMarkdown

**Problem**: RMarkdown renderas inte

**Lösning**:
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

## Problem med frågeappen

### Bygg och installation

**Problem**: `npm install` misslyckas

**Lösning**:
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

**Problem**: Port 8080 används redan

**Lösning**:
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

### Byggfel

**Problem**: `npm run build` misslyckas

**Lösning**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Problem**: Lintningsfel hindrar bygget

**Lösning**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Problem med data och filsökvägar

### Sökvägsproblem

**Problem**: Datafiler hittas inte när anteckningsböcker körs

**Lösning**:
1. **Kör alltid anteckningsböcker från katalogen de ligger i**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Kontrollera relativa sökvägar i koden**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Använd absoluta sökvägar vid behov**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Datafiler saknas

**Problem**: Datauppsättningsfiler saknas

**Lösning**:
1. Kontrollera om data ska finnas i kodförrådet – de flesta datauppsättningar ingår
2. Vissa lektioner kan kräva att du laddar ned data – se lektionens README
3. Se till att du har hämtat de senaste ändringarna:
   ```bash
   git pull origin main
   ```

---

## Vanliga felmeddelanden

### Minnesfel

**Fel**: `MemoryError` eller så kraschar kärnan vid databearbetning

**Lösning**:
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

### Konvergensvarningar

**Varning**: `ConvergenceWarning: Maximum number of iterations reached`

**Lösning**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Problem med diagram

**Problem**: Diagram visas inte i Jupyter

**Lösning**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Problem**: Seaborn-diagram ser annorlunda ut eller ger fel

**Lösning**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Kodningsfel

**Problem**: `UnicodeDecodeError` när filer läses

**Lösning**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Prestandaproblem

### Långsam körning av anteckningsböcker

**Problem**: Anteckningsböckerna körs mycket långsamt

**Lösning**:
1. **Starta om kärnan för att frigöra minne**: `Kernel → Restart`
2. **Stäng oanvända anteckningsböcker** för att frigöra resurser
3. **Använd mindre dataurval vid testning**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Profilera koden** för att hitta flaskhalsar:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Hög minnesanvändning

**Problem**: Systemet börjar få slut på minne

**Lösning**:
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

## Miljö och konfiguration

### Problem med virtuella miljöer

**Problem**: Den virtuella miljön aktiveras inte

**Lösning**:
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

**Problem**: Paket har installerats men hittas inte i anteckningsboken

**Lösning**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git-problem

**Problem**: Det går inte att hämta de senaste ändringarna – sammanslagningskonflikter

**Lösning**:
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

### VS Code-integrering

**Problem**: Jupyter-anteckningsböcker öppnas inte i VS Code

**Lösning**:
1. Installera Python-tillägget i VS Code
2. Installera Jupyter-tillägget i VS Code
3. Välj rätt Python-tolk: `Ctrl+Shift+P` → ”Python: Select Interpreter”
4. Starta om VS Code

---

## Ytterligare resurser

- **Discord-diskussioner**: [Ställ frågor och dela lösningar i kanalen #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [modulerna i ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Videohandledningar**: [YouTube-spellista](https://aka.ms/ml-beginners-videos)
- **Ärendespårare**: [Rapportera buggar](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Har du fortfarande problem?

Om du har provat lösningarna ovan men fortfarande har problem:

1. **Sök bland befintliga ärenden**: [GitHub-ärenden](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Kolla diskussionerna på Discord**: [Discord-diskussioner](https://aka.ms/foundry/discord)
3. **Öppna ett nytt ärende**: Ta med:
   - Ditt operativsystem och dess version
   - Python/R-version
   - Felmeddelande (fullständig stackspårning)
   - Steg för att återskapa problemet
   - Vad du redan har provat

Vi finns här för att hjälpa dig! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->