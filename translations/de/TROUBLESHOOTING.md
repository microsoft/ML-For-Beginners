# Leitfaden zur Fehlerbehebung

Dieser Leitfaden hilft Ihnen, häufige Probleme bei der Arbeit mit dem Lehrplan „Machine Learning for Beginners“ zu lösen. Wenn Sie hier keine Lösung finden, sehen Sie bitte in unseren [Discord-Diskussionen](https://aka.ms/foundry/discord) nach oder [melden Sie ein Problem](https://github.com/microsoft/ML-For-Beginners/issues).

## Inhaltsverzeichnis

- [Installationsprobleme](#installation-issues)
- [Probleme mit Jupyter-Notebooks](#jupyter-notebook-issues)
- [Probleme mit Python-Paketen](#python-package-issues)
- [Probleme mit der R-Umgebung](#r-environment-issues)
- [Probleme mit der Quiz-Anwendung](#quiz-application-issues)
- [Probleme mit Daten und Dateipfaden](#data-and-file-path-issues)
- [Häufige Fehlermeldungen](#common-error-messages)
- [Leistungsprobleme](#performance-issues)
- [Umgebung und Konfiguration](#environment-and-configuration)

---

## Installationsprobleme

### Python-Installation

**Problem**: `python: command not found`

**Lösung**:
1. Installieren Sie Python 3.11 oder höher von [python.org](https://www.python.org/downloads/)
2. Installation überprüfen: `python --version` oder `python3 --version`
3. Unter macOS/Linux `python3` anstelle von `python`

**Problem**: Mehrere Python-Versionen verursachen Konflikte

**Lösung**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Jupyter-Installation

**Problem**: `jupyter: command not found`

**Lösung**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Problem**: Jupyter wird nicht im Browser gestartet

**Lösung**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### R-Installation

**Problem**: R-Pakete lassen sich nicht installieren

**Lösung**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Problem**: IRkernel ist in Jupyter nicht verfügbar

**Lösung**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Probleme mit Jupyter-Notebooks

### Kernel-Probleme

**Problem**: Der Kernel stürzt ständig ab oder wird neu gestartet

**Lösung**:
1. Kernel neu starten: `Kernel → Restart`
2. Ausgabe löschen und neu starten: `Kernel → Restart & Clear Output`
3. Auf Speicherprobleme prüfen (siehe [Leistungsprobleme](#performance-issues))
4. Führen Sie Zellen einzeln aus, um problematischen Code zu identifizieren

**Problem**: Falscher Python-Kernel ausgewählt

**Lösung**:
1. Aktuellen Kernel überprüfen: `Kernel → Change Kernel`
2. Die richtige Python-Version auswählen
3. Wenn der Kernel fehlt, erstellen Sie ihn:
```bash
python -m ipykernel install --user --name=ml-env
```

**Problem**: Kernel lässt sich nicht starten

**Lösung**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Probleme mit Notebook-Zellen

**Problem**: Zellen werden ausgeführt, zeigen aber keine Ausgabe an

**Lösung**:
1. Prüfen Sie, ob die Zelle noch ausgeführt wird (achten Sie auf den `[*]` Indikator)
2. Kernel neu starten und alle Zellen ausführen: `Kernel → Restart & Run All`
3. Browserkonsole auf JavaScript-Fehler überprüfen (F12)

**Problem**: Zellen können nicht ausgeführt werden – beim Klicken auf „Run“ passiert nichts

**Lösung**:
1. Prüfen Sie, ob der Jupyter-Server noch im Terminal läuft
2. Browserseite aktualisieren
3. Notebook schließen und erneut öffnen
4. Jupyter-Server neu starten

---

## Probleme mit Python-Paketen

### Importfehler

**Problem**: `ModuleNotFoundError: No module named 'sklearn'`

**Lösung**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Problem**: `ImportError: cannot import name 'X' from 'sklearn'`

**Lösung**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Versionskonflikte

**Problem**: Fehler aufgrund inkompatibler Paketversionen

**Lösung**:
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

**Problem**: `pip install` schlägt aufgrund von Berechtigungsfehlern fehl

**Lösung**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Probleme beim Laden von Daten

**Problem**: `FileNotFoundError` beim Laden von CSV-Dateien

**Lösung**:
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

## Probleme mit der R-Umgebung

### Paketinstallation

**Problem**: Die Paketinstallation schlägt aufgrund von Kompilierungsfehlern fehl

**Lösung**:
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

**Problem**: `tidyverse` lässt sich nicht installieren

**Lösung**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### RMarkdown-Probleme

**Problem**: RMarkdown lässt sich nicht rendern

**Lösung**:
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

## Probleme mit der Quiz-Anwendung

### Erstellung und Installation

**Problem**: `npm install` schlägt fehl

**Lösung**:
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

**Problem**: Port 8080 wird bereits verwendet

**Lösung**:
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

### Erstellungsfehler

**Problem**: `npm run build` schlägt fehl

**Lösung**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Problem**: Linting-Fehler verhindern die Erstellung

**Lösung**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Probleme mit Daten und Dateipfaden

### Pfadprobleme

**Problem**: Datendateien werden beim Ausführen von Notebooks nicht gefunden

**Lösung**:
1. **Führen Sie Notebooks immer aus ihrem jeweiligen Verzeichnis aus**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Relative Pfade im Code überprüfen**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Bei Bedarf absolute Pfade verwenden**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Fehlende Datendateien

**Problem**: Datensatzdateien fehlen

**Lösung**:
1. Prüfen Sie, ob die Daten im Repository enthalten sein sollten – die meisten Datensätze sind enthalten
2. Für einige Lektionen müssen möglicherweise Daten heruntergeladen werden – lesen Sie die README der Lektion
3. Stellen Sie sicher, dass Sie die neuesten Änderungen abgerufen haben:
   ```bash
   git pull origin main
   ```

---

## Häufige Fehlermeldungen

### Speicherfehler

**Fehler**: `MemoryError` oder der Kernel stürzt bei der Datenverarbeitung ab

**Lösung**:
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

### Konvergenzwarnungen

**Warnung**: `ConvergenceWarning: Maximum number of iterations reached`

**Lösung**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Probleme mit Diagrammen

**Problem**: Diagramme werden in Jupyter nicht angezeigt

**Lösung**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Problem**: Seaborn-Diagramme sehen anders aus oder verursachen Fehler

**Lösung**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Kodierungsfehler

**Problem**: `UnicodeDecodeError` beim Lesen von Dateien

**Lösung**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Leistungsprobleme

### Langsame Ausführung von Notebooks

**Problem**: Notebooks werden sehr langsam ausgeführt

**Lösung**:
1. **Kernel neu starten, um Speicher freizugeben**: `Kernel → Restart`
2. **Nicht verwendete Notebooks schließen** um Ressourcen freizugeben
3. **Zum Testen kleinere Datenstichproben verwenden**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Code profilieren** um Engpässe zu finden:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Hoher Speicherverbrauch

**Problem**: Dem System geht der Speicher aus

**Lösung**:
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

## Umgebung und Konfiguration

### Probleme mit virtuellen Umgebungen

**Problem**: Virtuelle Umgebung wird nicht aktiviert

**Lösung**:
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

**Problem**: Pakete installiert, aber im Notebook nicht gefunden

**Lösung**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git-Probleme

**Problem**: Neueste Änderungen können wegen Merge-Konflikten nicht abgerufen werden

**Lösung**:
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

### VS-Code-Integration

**Problem**: Jupyter-Notebooks lassen sich in VS Code nicht öffnen

**Lösung**:
1. Python-Erweiterung in VS Code installieren
2. Jupyter-Erweiterung in VS Code installieren
3. Den richtigen Python-Interpreter auswählen: `Ctrl+Shift+P` → „Python: Select Interpreter“
4. VS Code neu starten

---

## Zusätzliche Ressourcen

- **Discord-Diskussionen**: [Stellen Sie Fragen und teilen Sie Lösungen im #Kanal ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [ML for Beginners-Module](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Video-Tutorials**: [YouTube-Playlist](https://aka.ms/ml-beginners-videos)
- **Problemverfolgung**: [Fehler melden](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Bestehen weiterhin Probleme?

Wenn Sie die obigen Lösungen ausprobiert haben und weiterhin Probleme auftreten:

1. **Vorhandene Probleme durchsuchen**: [GitHub-Probleme](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Diskussionen auf Discord ansehen**: [Discord-Diskussionen](https://aka.ms/foundry/discord)
3. **Ein neues Problem melden**: Geben Sie Folgendes an:
   - Ihr Betriebssystem und dessen Version
   - Python/R-Version
   - Fehlermeldung (vollständiger Stacktrace)
   - Schritte zur Reproduktion des Problems
   - Was Sie bereits versucht haben

Wir helfen Ihnen gerne weiter! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->