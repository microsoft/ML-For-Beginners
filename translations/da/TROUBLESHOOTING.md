# Fejlfindingsvejledning

Denne vejledning hjælper dig med at løse almindelige problemer, når du arbejder med Machine Learning for Beginners-pensummet. Hvis du ikke finder en løsning her, kan du se vores [Discord-diskussioner](https://aka.ms/foundry/discord) eller [oprette et issue](https://github.com/microsoft/ML-For-Beginners/issues).

## Indholdsfortegnelse

- [Installationsproblemer](#installation-issues)
- [Problemer med Jupyter-notebooks](#jupyter-notebook-issues)
- [Problemer med Python-pakker](#python-package-issues)
- [Problemer med R-miljøet](#r-environment-issues)
- [Problemer med quizprogrammet](#quiz-application-issues)
- [Problemer med data- og filstier](#data-and-file-path-issues)
- [Almindelige fejlmeddelelser](#common-error-messages)
- [Ydelsesproblemer](#performance-issues)
- [Miljø og konfiguration](#environment-and-configuration)

---

## Installationsproblemer

### Installation af Python

**Problem**: `python: command not found`

**Løsning**:
1. Installer Python 3.11 eller nyere fra [python.org](https://www.python.org/downloads/)
2. Bekræft installationen: `python --version` eller `python3 --version`
3. På macOS/På Linux kan det være nødvendigt at bruge `python3` i stedet for `python`

**Problem**: Flere Python-versioner skaber konflikter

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

### Installation af Jupyter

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

**Problem**: Jupyter starter ikke i browseren

**Løsning**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Installation af R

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

**Problem**: IRkernel er ikke tilgængelig i Jupyter

**Løsning**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Problemer med Jupyter-notebooks

### Problemer med kerner

**Problem**: Kernen bliver ved med at gå ned eller genstarte

**Løsning**:
1. Genstart kernen: `Kernel → Restart`
2. Ryd outputtet, og genstart: `Kernel → Restart & Clear Output`
3. Undersøg, om der er problemer med hukommelsen (se [Ydelsesproblemer](#performance-issues))
4. Prøv at køre cellerne enkeltvis for at finde problematisk kode

**Problem**: Forkert Python-kerne er valgt

**Løsning**:
1. Kontrollér den aktuelle kerne: `Kernel → Change Kernel`
2. Vælg den korrekte Python-version
3. Hvis kernen mangler, skal du oprette den:
```bash
python -m ipykernel install --user --name=ml-env
```

**Problem**: Kernen starter ikke

**Løsning**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Problemer med notebook-celler

**Problem**: Cellerne kører, men viser ikke noget output

**Løsning**:
1. Kontrollér, om cellen stadig kører (se efter `[*]` indikator)
2. Genstart kernen, og kør alle celler: `Kernel → Restart & Run All`
3. Se efter JavaScript-fejl i browserens konsol (F12)

**Problem**: Kan ikke køre celler – der sker ikke noget, når der klikkes på "Kør"

**Løsning**:
1. Kontrollér, om Jupyter-serveren stadig kører i terminalen
2. Genindlæs browsersiden
3. Luk notebooken, og åbn den igen
4. Genstart Jupyter-serveren

---

## Problemer med Python-pakker

### Importfejl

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

### Versionskonflikter

**Problem**: Fejl på grund af inkompatible pakkeversioner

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

**Problem**: `pip install` giver fejl på grund af manglende tilladelser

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

### Problemer med indlæsning af data

**Problem**: `FileNotFoundError` ved indlæsning af CSV-filer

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

### Installation af pakker

**Problem**: Installation af pakker mislykkes med kompileringsfejl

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

**Problem**: RMarkdown kan ikke gengives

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

### Bygning og installation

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

**Problem**: Port 8080 er allerede i brug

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

### Byggefejl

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

**Problem**: Linting-fejl forhindrer bygningen

**Løsning**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Problemer med data- og filstier

### Stiproblemer

**Problem**: Datafiler blev ikke fundet under kørsel af notebooks

**Løsning**:
1. **Kør altid notebooks fra den mappe, de ligger i**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Kontrollér de relative stier i koden**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Brug absolutte stier, hvis det er nødvendigt**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Manglende datafiler

**Problem**: Datasætfiler mangler

**Løsning**:
1. Kontrollér, om dataene skal være i repositoriet – de fleste datasæt er inkluderet
2. Nogle lektioner kræver muligvis, at du downloader data – se lektionens README
3. Sørg for, at du har hentet de seneste ændringer:
   ```bash
   git pull origin main
   ```

---

## Almindelige fejlmeddelelser

### Hukommelsesfejl

**Fejl**: `MemoryError` eller kernen går ned under behandling af data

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

### Advarsler om konvergens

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

### Problemer med plot

**Problem**: Plot vises ikke i Jupyter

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

**Problem**: Seaborn-plot ser anderledes ud eller giver fejl

**Løsning**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Kodningsfejl

**Problem**: `UnicodeDecodeError` ved læsning af filer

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

## Ydelsesproblemer

### Langsom kørsel af notebooks

**Problem**: Notebooks er meget langsomme at køre

**Løsning**:
1. **Genstart kernen for at frigøre hukommelse**: `Kernel → Restart`
2. **Luk notebooks, du ikke bruger** for at frigøre ressourcer
3. **Brug mindre dataudsnit til test**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Profilér koden** for at finde flaskehalse:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Højt hukommelsesforbrug

**Problem**: Systemet løber tør for hukommelse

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

## Miljø og konfiguration

### Problemer med virtuelle miljøer

**Problem**: Det virtuelle miljø aktiveres ikke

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

**Problem**: Pakker er installeret, men kan ikke findes i notebooken

**Løsning**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Problemer med Git

**Problem**: Kan ikke hente de seneste ændringer – fletningskonflikter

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

### VS Code-integration

**Problem**: Jupyter-notebooks åbnes ikke i VS Code

**Løsning**:
1. Installer Python-udvidelsen i VS Code
2. Installer Jupyter-udvidelsen i VS Code
3. Vælg den korrekte Python-fortolker: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. Genstart VS Code

---

## Yderligere ressourcer

- **Discord-diskussioner**: [Stil spørgsmål, og del løsninger i kanalen #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [ML for Beginners-moduler](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Videovejledninger**: [YouTube-playliste](https://aka.ms/ml-beginners-videos)
- **Issue-tracker**: [Rapportér fejl](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Har du stadig problemer?

Hvis du har prøvet løsningerne ovenfor og stadig oplever problemer:

1. **Søg efter eksisterende issues**: [GitHub-issues](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Se diskussionerne på Discord**: [Discord-diskussioner](https://aka.ms/foundry/discord)
3. **Opret et nyt issue**: Medtag:
   - Dit operativsystem og dets version
   - Python-version/R-version
   - Fejlmeddelelse (fuld traceback)
   - Trin til at genskabe problemet
   - Hvad du allerede har prøvet

Vi er her for at hjælpe! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->