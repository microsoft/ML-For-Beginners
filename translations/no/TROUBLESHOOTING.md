# Feilsøkingsveiledning

Denne veiledningen hjelper deg med å løse vanlige problemer når du bruker læreplanen Machine Learning for Beginners. Hvis du ikke finner en løsning her, kan du se i [Discord-diskusjoner](https://aka.ms/foundry/discord) eller [opprette en sak](https://github.com/microsoft/ML-For-Beginners/issues).

## Innholdsfortegnelse

- [Installasjonsproblemer](#installation-issues)
- [Problemer med Jupyter Notebook](#jupyter-notebook-issues)
- [Problemer med Python-pakker](#python-package-issues)
- [Problemer med R-miljøet](#r-environment-issues)
- [Problemer med quizprogrammet](#quiz-application-issues)
- [Problemer med data og filbaner](#data-and-file-path-issues)
- [Vanlige feilmeldinger](#common-error-messages)
- [Ytelsesproblemer](#performance-issues)
- [Miljø og konfigurasjon](#environment-and-configuration)

---

## Installasjonsproblemer

### Installere Python

**Problem**: `python: command not found`

**Løsning**:
1. Installer Python 3.11 eller nyere fra [python.org](https://www.python.org/downloads/)
2. Bekreft installasjonen: `python --version` eller `python3 --version`
3. På macOS/Linux kan det hende du må bruke `python3` i stedet for `python`

**Problem**: Flere Python-versjoner skaper konflikter

**Løsning**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Installere Jupyter

**Problem**: `jupyter: command not found`

**Løsning**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Problem**: Jupyter starter ikke i nettleseren

**Løsning**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Installere R

**Problem**: R-pakker kan ikke installeres

**Løsning**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Problem**: IRkernel er ikke tilgjengelig i Jupyter

**Løsning**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Problemer med Jupyter Notebook

### Kjerneproblemer

**Problem**: Kjernen avsluttes eller starter på nytt hele tiden

**Løsning**:
1. Start kjernen på nytt: `Kernel → Restart`
2. Tøm utdataene og start på nytt: `Kernel → Restart & Clear Output`
3. Se etter minneproblemer (se [Ytelsesproblemer](#performance-issues))
4. Prøv å kjøre cellene én om gangen for å finne problematisk kode

**Problem**: Feil Python-kjerne er valgt

**Løsning**:
1. Kontroller gjeldende kjerne: `Kernel → Change Kernel`
2. Velg riktig Python-versjon
3. Hvis kjernen mangler, oppretter du den:
```bash
python -m ipykernel install --user --name=ml-env
```

**Problem**: Kjernen starter ikke

**Løsning**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Problemer med notebook-celler

**Problem**: Cellene kjører, men viser ingen utdata

**Løsning**:
1. Kontroller om cellen fortsatt kjører (se etter `[*]` indikatoren)
2. Start kjernen på nytt og kjør alle cellene: `Kernel → Restart & Run All`
3. Se etter JavaScript-feil i nettleserkonsollen (F12)

**Problem**: Kan ikke kjøre celler – ingen respons når du klikker på «Kjør»

**Løsning**:
1. Kontroller om Jupyter-serveren fortsatt kjører i terminalen
2. Oppdater nettlesersiden
3. Lukk og åpne notebooken på nytt
4. Start Jupyter-serveren på nytt

---

## Problemer med Python-pakker

### Importfeil

**Problem**: `ModuleNotFoundError: No module named 'sklearn'`

**Løsning**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Problem**: `ImportError: cannot import name 'X' from 'sklearn'`

**Løsning**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Versjonskonflikter

**Problem**: Feil på grunn av inkompatible pakkeversjoner

**Løsning**:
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

**Problem**: `pip install` mislykkes med tillatelsesfeil

**Løsning**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Problemer med datainnlasting

**Problem**: `FileNotFoundError` ved innlasting av CSV-filer

**Løsning**:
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

## Problemer med R-miljøet

### Installere pakker

**Problem**: Installasjon av pakker mislykkes med kompileringsfeil

**Løsning**:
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

**Problem**: `tidyverse` kan ikke installeres

**Løsning**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Problemer med RMarkdown

**Problem**: RMarkdown kan ikke gjengis

**Løsning**:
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

## Problemer med quizprogrammet

### Bygging og installasjon

**Problem**: `npm install` mislykkes

**Løsning**:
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

**Problem**: Port 8080 er allerede i bruk

**Løsning**:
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

### Byggefeil

**Problem**: `npm run build` mislykkes

**Løsning**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Problem**: Linting-feil hindrer bygging

**Løsning**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Problemer med data og filbaner

### Problemer med filbaner

**Problem**: Datafiler blir ikke funnet når notebooker kjøres

**Løsning**:
1. **Kjør alltid notebooker fra katalogen de ligger i**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Kontroller relative filbaner i koden**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Bruk absolutte filbaner ved behov**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Manglende datafiler

**Problem**: Datasettfiler mangler

**Løsning**:
1. Kontroller om dataene skal finnes i repositoriet – de fleste datasettene er inkludert
2. Noen leksjoner kan kreve at du laster ned data – se README-filen for leksjonen
3. Sørg for at du har hentet de nyeste endringene:
   ```bash
   git pull origin main
   ```

---

## Vanlige feilmeldinger

### Minnefeil

**Feil**: `MemoryError` eller kjernen avsluttes når data behandles

**Løsning**:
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

### Konvergensadvarsler

**Advarsel**: `ConvergenceWarning: Maximum number of iterations reached`

**Løsning**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Problemer med plotting

**Problem**: Plott vises ikke i Jupyter

**Løsning**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Problem**: Seaborn-plott ser annerledes ut eller gir feil

**Løsning**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Kodingsfeil

**Problem**: `UnicodeDecodeError` når filer leses

**Løsning**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Ytelsesproblemer

### Treg kjøring av notebooker

**Problem**: Notebooker kjører svært sakte

**Løsning**:
1. **Start kjernen på nytt for å frigjøre minne**: `Kernel → Restart`
2. **Lukk notebooker som ikke er i bruk** for å frigjøre ressurser
3. **Bruk mindre datautvalg til testing**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Profiler koden** for å finne flaskehalser:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Høyt minneforbruk

**Problem**: Systemet går tom for minne

**Løsning**:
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

## Miljø og konfigurasjon

### Problemer med virtuelle miljøer

**Problem**: Det virtuelle miljøet aktiveres ikke

**Løsning**:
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

**Problem**: Pakker er installert, men blir ikke funnet i notebooken

**Løsning**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git-problemer

**Problem**: Kan ikke hente de nyeste endringene – flettekonflikter

**Løsning**:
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

### VS Code-integrasjon

**Problem**: Jupyter-notebooker åpnes ikke i VS Code

**Løsning**:
1. Installer Python-utvidelsen i VS Code
2. Installer Jupyter-utvidelsen i VS Code
3. Velg riktig Python-tolker: `Ctrl+Shift+P` → «Python: Select Interpreter»
4. Start VS Code på nytt

---

## Flere ressurser

- **Discord-diskusjoner**: [Still spørsmål og del løsninger i kanalen #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [ML for Beginners-moduler](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Videoveiledninger**: [YouTube-spilleliste](https://aka.ms/ml-beginners-videos)
- **Saksoversikt**: [Rapporter feil](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Har du fortsatt problemer?

Hvis du har prøvd løsningene ovenfor og fortsatt opplever problemer:

1. **Søk etter eksisterende saker**: [GitHub Issues](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Se diskusjoner i Discord**: [Discord-diskusjoner](https://aka.ms/foundry/discord)
3. **Opprett en ny sak**: Ta med:
   - Operativsystem og versjon
   - Python-/versjon for R
   - Feilmelding (fullstendig sporingsrapport)
   - Trinn for å gjenskape problemet
   - Hva du allerede har prøvd

Vi er her for å hjelpe! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->