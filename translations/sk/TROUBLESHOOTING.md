# Sprievodca riešením problémov

Táto príručka vám pomôže vyriešiť bežné problémy pri práci s učebnými materiálmi Machine Learning for Beginners. Ak tu nenájdete riešenie, pozrite si naše [Diskusie na Discorde](https://aka.ms/foundry/discord) alebo [nahláste problém](https://github.com/microsoft/ML-For-Beginners/issues).

## Obsah

- [Problémy s inštaláciou](#installation-issues)
- [Problémy s Jupyter Notebookom](#jupyter-notebook-issues)
- [Problémy s balíkmi Pythonu](#python-package-issues)
- [Problémy s prostredím R](#r-environment-issues)
- [Problémy s kvízovou aplikáciou](#quiz-application-issues)
- [Problémy s údajmi a cestami k súborom](#data-and-file-path-issues)
- [Bežné chybové hlásenia](#common-error-messages)
- [Problémy s výkonom](#performance-issues)
- [Prostredie a konfigurácia](#environment-and-configuration)

---

## Problémy s inštaláciou

### Inštalácia Pythonu

**Problém**: `python: command not found`

**Riešenie**:
1. Nainštalujte Python 3.11 alebo novší z [python.org](https://www.python.org/downloads/)
2. Overte inštaláciu: `python --version` alebo `python3 --version`
3. V systéme macOS/Linux môže byť potrebné použiť `python3` namiesto `python`

**Problém**: Konflikty spôsobené viacerými verziami Pythonu

**Riešenie**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Inštalácia Jupyteru

**Problém**: `jupyter: command not found`

**Riešenie**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Problém**: Jupyter sa neotvorí v prehliadači

**Riešenie**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Inštalácia R

**Problém**: Balíky R sa nedajú nainštalovať

**Riešenie**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Problém**: IRkernel nie je v Jupyteri dostupný

**Riešenie**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Problémy s Jupyter Notebookom

### Problémy s jadrom

**Problém**: Jadro neustále prestáva fungovať alebo sa reštartuje

**Riešenie**:
1. Reštartujte jadro: `Kernel → Restart`
2. Vymažte výstup a reštartujte: `Kernel → Restart & Clear Output`
3. Skontrolujte problémy s pamäťou (pozrite si [Problémy s výkonom](#performance-issues))
4. Skúste spúšťať bunky jednotlivo, aby ste identifikovali problematický kód

**Problém**: Je vybraté nesprávne jadro Pythonu

**Riešenie**:
1. Skontrolujte aktuálne jadro: `Kernel → Change Kernel`
2. Vyberte správnu verziu Pythonu
3. Ak jadro chýba, vytvorte ho:
```bash
python -m ipykernel install --user --name=ml-env
```

**Problém**: Jadro sa nespustí

**Riešenie**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Problémy s bunkami poznámkového bloku

**Problém**: Bunky sa spúšťajú, ale nezobrazujú výstup

**Riešenie**:
1. Skontrolujte, či sa bunka stále spúšťa (hľadajte `[*]` indikátor)
2. Reštartujte jadro a spustite všetky bunky: `Kernel → Restart & Run All`
3. Skontrolujte, či konzola prehliadača nehlási chyby JavaScriptu (F12)

**Problém**: Bunky sa nedajú spustiť – po kliknutí na „Spustiť“ sa nič nestane

**Riešenie**:
1. Skontrolujte, či server Jupyter stále beží v termináli
2. Obnovte stránku prehliadača
3. Zatvorte a znova otvorte poznámkový blok
4. Reštartujte server Jupyter

---

## Problémy s balíkmi Pythonu

### Chyby pri importe

**Problém**: `ModuleNotFoundError: No module named 'sklearn'`

**Riešenie**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Problém**: `ImportError: cannot import name 'X' from 'sklearn'`

**Riešenie**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Konflikty verzií

**Problém**: Chyby nekompatibilných verzií balíkov

**Riešenie**:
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

**Problém**: `pip install` zlyhá s chybami oprávnení

**Riešenie**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Problémy s načítavaním údajov

**Problém**: `FileNotFoundError` pri načítavaní súborov CSV

**Riešenie**:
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

## Problémy s prostredím R

### Inštalácia balíkov

**Problém**: Inštalácia balíkov zlyhá s chybami kompilácie

**Riešenie**:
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

**Problém**: `tidyverse` sa nepodarí nainštalovať

**Riešenie**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Problémy s RMarkdownom

**Problém**: RMarkdown sa nevykreslí

**Riešenie**:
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

## Problémy s kvízovou aplikáciou

### Zostavenie a inštalácia

**Problém**: `npm install` zlyhá

**Riešenie**:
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

**Problém**: Port 8080 sa už používa

**Riešenie**:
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

### Chyby zostavenia

**Problém**: `npm run build` zlyhá

**Riešenie**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Problém**: Chyby lintovania bránia zostaveniu

**Riešenie**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Problémy s údajmi a cestami k súborom

### Problémy s cestami

**Problém**: Pri spúšťaní poznámkových blokov sa nenašli dátové súbory

**Riešenie**:
1. **Poznámkové bloky vždy spúšťajte z adresára, v ktorom sa nachádzajú**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Skontrolujte relatívne cesty v kóde**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **V prípade potreby použite absolútne cesty**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Chýbajúce dátové súbory

**Problém**: Chýbajú súbory s dátovými súbormi

**Riešenie**:
1. Skontrolujte, či majú byť dáta v repozitári – väčšina dátových súborov je súčasťou repozitára
2. Niektoré lekcie môžu vyžadovať stiahnutie dát – pozrite si súbor README k lekcii
3. Uistite sa, že ste stiahli najnovšie zmeny:
   ```bash
   git pull origin main
   ```

---

## Bežné chybové hlásenia

### Chyby súvisiace s pamäťou

**Chyba**: `MemoryError` alebo sa jadro ukončí pri spracovaní údajov

**Riešenie**:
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

### Upozornenia o konvergencii

**Upozornenie**: `ConvergenceWarning: Maximum number of iterations reached`

**Riešenie**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Problémy s vykresľovaním grafov

**Problém**: Grafy sa v Jupyteri nezobrazujú

**Riešenie**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Problém**: Grafy Seaborn vyzerajú inak alebo spôsobujú chyby

**Riešenie**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Chyby kódovania

**Problém**: `UnicodeDecodeError` pri čítaní súborov

**Riešenie**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Problémy s výkonom

### Pomalé spúšťanie poznámkových blokov

**Problém**: Poznámkové bloky sa spúšťajú veľmi pomaly

**Riešenie**:
1. **Reštartujte jadro, aby ste uvoľnili pamäť**: `Kernel → Restart`
2. **Zatvorte nepoužívané poznámkové bloky** a uvoľnite tak zdroje
3. **Na testovanie použite menšie vzorky dát**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Analyzujte výkon svojho kódu** a nájdite úzke miesta:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Vysoké využitie pamäte

**Problém**: Systému dochádza pamäť

**Riešenie**:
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

## Prostredie a konfigurácia

### Problémy s virtuálnym prostredím

**Problém**: Virtuálne prostredie sa neaktivuje

**Riešenie**:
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

**Problém**: Balíky sú nainštalované, ale v poznámkovom bloku sa nenašli

**Riešenie**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Problémy s Gitom

**Problém**: Nedajú sa stiahnuť najnovšie zmeny – konflikty pri zlučovaní

**Riešenie**:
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

### Integrácia s VS Code

**Problém**: Poznámkové bloky Jupyter sa vo VS Code neotvoria

**Riešenie**:
1. Nainštalujte rozšírenie Python vo VS Code
2. Nainštalujte rozšírenie Jupyter vo VS Code
3. Vyberte správny interpreter Pythonu: `Ctrl+Shift+P` → „Python: Vybrať interpreter“
4. Reštartujte VS Code

---

## Ďalšie zdroje

- **Diskusie na Discorde**: [Pýtajte sa a zdieľajte riešenia v kanáli #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [Moduly ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Videonávody**: [Zoznam videí na YouTube](https://aka.ms/ml-beginners-videos)
- **Sledovanie problémov**: [Nahláste chyby](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Stále máte problémy?

Ak ste vyskúšali vyššie uvedené riešenia a problémy pretrvávajú:

1. **Vyhľadajte existujúce problémy**: [Problémy na GitHube](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Pozrite si diskusie na Discorde**: [Diskusie na Discorde](https://aka.ms/foundry/discord)
3. **Otvorte nový problém**: Uveďte:
   - Váš operačný systém a jeho verziu
   - verziu Pythonu/verziu R
   - chybové hlásenie (úplný výpis zásobníka)
   - Postup na zopakovanie problému
   - Čo ste už vyskúšali

Radi vám pomôžeme! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->