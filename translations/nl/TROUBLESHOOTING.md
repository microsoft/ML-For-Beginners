# Handleiding voor probleemoplossing

Deze handleiding helpt je veelvoorkomende problemen op te lossen bij het werken met het curriculum Machine Learning for Beginners. Als je hier geen oplossing vindt, kijk dan op onze [Discord-discussies](https://aka.ms/foundry/discord) of [meld een probleem](https://github.com/microsoft/ML-For-Beginners/issues).

## Inhoudsopgave

- [Installatieproblemen](#installation-issues)
- [Problemen met Jupyter Notebooks](#jupyter-notebook-issues)
- [Problemen met Python-pakketten](#python-package-issues)
- [Problemen met de R-omgeving](#r-environment-issues)
- [Problemen met de quizapplicatie](#quiz-application-issues)
- [Problemen met gegevens en bestandspaden](#data-and-file-path-issues)
- [Veelvoorkomende foutmeldingen](#common-error-messages)
- [Prestatieproblemen](#performance-issues)
- [Omgeving en configuratie](#environment-and-configuration)

---

## Installatieproblemen

### Python installeren

**Probleem**: `python: command not found`

**Oplossing**:
1. Installeer Python 3.11 of hoger vanaf [python.org](https://www.python.org/downloads/)
2. Controleer de installatie: `python --version` of `python3 --version`
3. Op macOS/Linux `python3` in plaats van `python`

**Probleem**: Meerdere Python-versies veroorzaken conflicten

**Oplossing**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Jupyter installeren

**Probleem**: `jupyter: command not found`

**Oplossing**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Probleem**: Jupyter wordt niet geopend in de browser

**Oplossing**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### R installeren

**Probleem**: R-pakketten kunnen niet worden geïnstalleerd

**Oplossing**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Probleem**: IRkernel is niet beschikbaar in Jupyter

**Oplossing**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Problemen met Jupyter Notebooks

### Kernelproblemen

**Probleem**: De kernel blijft uitvallen of opnieuw opstarten

**Oplossing**:
1. Start de kernel opnieuw: `Kernel → Restart`
2. Wis de uitvoer en start opnieuw: `Kernel → Restart & Clear Output`
3. Controleer op geheugenproblemen (zie [Prestatieproblemen](#performance-issues))
4. Voer cellen afzonderlijk uit om problematische code op te sporen

**Probleem**: De verkeerde Python-kernel is geselecteerd

**Oplossing**:
1. Controleer de huidige kernel: `Kernel → Change Kernel`
2. Selecteer de juiste Python-versie
3. Maak een kernel aan als deze ontbreekt:
```bash
python -m ipykernel install --user --name=ml-env
```

**Probleem**: De kernel start niet

**Oplossing**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Problemen met notebookcellen

**Probleem**: Cellen worden uitgevoerd, maar er verschijnt geen uitvoer

**Oplossing**:
1. Controleer of de cel nog wordt uitgevoerd (let op de `[*]` indicator)
2. Start de kernel opnieuw en voer alle cellen uit: `Kernel → Restart & Run All`
3. Controleer de browserconsole op JavaScript-fouten (F12)

**Probleem**: Kan cellen niet uitvoeren — er gebeurt niets wanneer je op ‘Uitvoeren’ klikt

**Oplossing**:
1. Controleer of de Jupyter-server nog actief is in de terminal
2. Vernieuw de browserpagina
3. Sluit het notebook en open het opnieuw
4. Start de Jupyter-server opnieuw

---

## Problemen met Python-pakketten

### Importfouten

**Probleem**: `ModuleNotFoundError: No module named 'sklearn'`

**Oplossing**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Probleem**: `ImportError: cannot import name 'X' from 'sklearn'`

**Oplossing**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Versieconflicten

**Probleem**: Fouten door incompatibele pakketversies

**Oplossing**:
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

**Probleem**: `pip install` mislukt met machtigingsfouten

**Oplossing**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Problemen met het laden van gegevens

**Probleem**: `FileNotFoundError` bij het laden van CSV-bestanden

**Oplossing**:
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

## Problemen met de R-omgeving

### Pakketten installeren

**Probleem**: Het installeren van pakketten mislukt door compilatiefouten

**Oplossing**:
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

**Probleem**: `tidyverse` kan niet worden geïnstalleerd

**Oplossing**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Problemen met RMarkdown

**Probleem**: RMarkdown kan niet worden weergegeven

**Oplossing**:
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

## Problemen met de quizapplicatie

### Bouwen en installeren

**Probleem**: `npm install` mislukt

**Oplossing**:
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

**Probleem**: Poort 8080 is al in gebruik

**Oplossing**:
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

### Buildfouten

**Probleem**: `npm run build` mislukt

**Oplossing**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Probleem**: Lintfouten verhinderen het bouwen

**Oplossing**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Problemen met gegevens en bestandspaden

### Problemen met paden

**Probleem**: Gegevensbestanden worden niet gevonden bij het uitvoeren van notebooks

**Oplossing**:
1. **Voer notebooks altijd uit vanuit de map waarin ze staan**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Controleer de relatieve paden in de code**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Gebruik zo nodig absolute paden**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Ontbrekende gegevensbestanden

**Probleem**: Datasetbestanden ontbreken

**Oplossing**:
1. Controleer of de gegevens in de repository horen te staan — de meeste datasets zijn inbegrepen
2. Voor sommige lessen moet je gegevens downloaden — raadpleeg de README van de les
3. Zorg ervoor dat je de nieuwste wijzigingen hebt opgehaald:
   ```bash
   git pull origin main
   ```

---

## Veelvoorkomende foutmeldingen

### Geheugenfouten

**Fout**: `MemoryError` of de kernel valt uit tijdens het verwerken van gegevens

**Oplossing**:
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

### Convergentiewaarschuwingen

**Waarschuwing**: `ConvergenceWarning: Maximum number of iterations reached`

**Oplossing**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Problemen met grafieken

**Probleem**: Grafieken worden niet weergegeven in Jupyter

**Oplossing**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Probleem**: Seaborn-grafieken zien er anders uit of veroorzaken fouten

**Oplossing**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode-/coderingsfouten

**Probleem**: `UnicodeDecodeError` bij het lezen van bestanden

**Oplossing**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Prestatieproblemen

### Notebook wordt langzaam uitgevoerd

**Probleem**: Notebooks worden erg langzaam uitgevoerd

**Oplossing**:
1. **Start de kernel opnieuw om geheugen vrij te maken**: `Kernel → Restart`
2. **Sluit ongebruikte notebooks** om systeembronnen vrij te maken
3. **Gebruik kleinere gegevenssteekproeven om te testen**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Analyseer de prestaties van je code** om knelpunten te vinden:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Hoog geheugengebruik

**Probleem**: Het systeem heeft onvoldoende geheugen

**Oplossing**:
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

## Omgeving en configuratie

### Problemen met virtuele omgevingen

**Probleem**: De virtuele omgeving wordt niet geactiveerd

**Oplossing**:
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

**Probleem**: Pakketten zijn geïnstalleerd, maar worden niet gevonden in het notebook

**Oplossing**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git-problemen

**Probleem**: Kan de nieuwste wijzigingen niet ophalen — samenvoegconflicten

**Oplossing**:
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

### Integratie met VS Code

**Probleem**: Jupyter-notebooks worden niet geopend in VS Code

**Oplossing**:
1. Installeer de Python-extensie in VS Code
2. Installeer de Jupyter-extensie in VS Code
3. Selecteer de juiste Python-interpreter: `Ctrl+Shift+P` → ‘Python: Select Interpreter’
4. Start VS Code opnieuw

---

## Aanvullende bronnen

- **Discord-discussies**: [Stel vragen en deel oplossingen in het #kanaal ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [modules van ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Videohandleidingen**: [YouTube-afspeellijst](https://aka.ms/ml-beginners-videos)
- **Probleemtracker**: [Meld bugs](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Nog steeds problemen?

Als je de bovenstaande oplossingen hebt geprobeerd en nog steeds problemen ondervindt:

1. **Zoek naar bestaande problemen**: [GitHub-problemen](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Bekijk de discussies op Discord**: [Discord-discussies](https://aka.ms/foundry/discord)
3. **Meld een nieuw probleem**: Vermeld het volgende:
   - Je besturingssysteem en versie
   - Python-/versie van R
   - Foutmelding (volledige stacktrace)
   - Stappen om het probleem te reproduceren
   - Wat je al hebt geprobeerd

We helpen je graag verder! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->