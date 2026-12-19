# Průvodce řešením problémů

Tento průvodce vám pomůže vyřešit běžné problémy při práci s učebním plánem Machine Learning for Beginners. Pokud zde řešení nenajdete, podívejte se prosím do našich [diskuzí na Discordu](https://aka.ms/foundry/discord) nebo [nahlaste problém](https://github.com/microsoft/ML-For-Beginners/issues).

## Obsah

- [Problémy s instalací](#installation-issues)
- [Problémy s Jupyter Notebookem](#jupyter-notebook-issues)
- [Problémy s balíčky Pythonu](#python-package-issues)
- [Problémy s prostředím R](#r-environment-issues)
- [Problémy s aplikací kvízů](#quiz-application-issues)
- [Problémy s daty a cestami k souborům](#data-and-file-path-issues)
- [Časté chybové zprávy](#common-error-messages)
- [Problémy s výkonem](#performance-issues)
- [Prostředí a konfigurace](#environment-and-configuration)

---

## Problémy s instalací

### Instalace Pythonu

**Problém**: `python: command not found`

**Řešení**:
1. Nainstalujte Python 3.11 nebo novější z webu [python.org](https://www.python.org/downloads/)
2. Ověřte instalaci: `python --version` nebo `python3 --version`
3. V systému macOS/v Linuxu možná budete muset použít `python3` namísto `python`

**Problém**: Konflikty způsobené více verzemi Pythonu

**Řešení**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Instalace Jupyteru

**Problém**: `jupyter: command not found`

**Řešení**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Problém**: Jupyter se nespustí v prohlížeči

**Řešení**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Instalace R

**Problém**: Balíčky R se nedaří nainstalovat

**Řešení**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Problém**: IRkernel není v Jupyteru dostupný

**Řešení**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Problémy s Jupyter Notebookem

### Problémy s kernelem

**Problém**: Kernel opakovaně přestává fungovat nebo se restartuje

**Řešení**:
1. Restartujte kernel: `Kernel → Restart`
2. Vymažte výstup a restartujte: `Kernel → Restart & Clear Output`
3. Zkontrolujte problémy s pamětí (viz [Problémy s výkonem](#performance-issues))
4. Zkuste spouštět buňky jednotlivě a najít problematický kód

**Problém**: Je vybraný nesprávný kernel Pythonu

**Řešení**:
1. Zkontrolujte aktuální kernel: `Kernel → Change Kernel`
2. Vyberte správnou verzi Pythonu
3. Pokud kernel chybí, vytvořte ho:
```bash
python -m ipykernel install --user --name=ml-env
```

**Problém**: Kernel se nespustí

**Řešení**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Problémy s buňkami notebooku

**Problém**: Buňky se spouštějí, ale nezobrazují výstup

**Řešení**:
1. Zkontrolujte, zda se buňka stále spouští (hledejte `[*]` indikátor)
2. Restartujte kernel a spusťte všechny buňky: `Kernel → Restart & Run All`
3. Zkontrolujte chyby JavaScriptu v konzoli prohlížeče (F12)

**Problém**: Buňky nelze spustit – po kliknutí na „Spustit“ se nic neděje

**Řešení**:
1. Zkontrolujte, zda server Jupyteru stále běží v terminálu
2. Obnovte stránku prohlížeče
3. Zavřete a znovu otevřete notebook
4. Restartujte server Jupyteru

---

## Problémy s balíčky Pythonu

### Chyby při importu

**Problém**: `ModuleNotFoundError: No module named 'sklearn'`

**Řešení**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Problém**: `ImportError: cannot import name 'X' from 'sklearn'`

**Řešení**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Konflikty verzí

**Problém**: Chyby způsobené nekompatibilitou verzí balíčků

**Řešení**:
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

**Problém**: `pip install` selže kvůli chybám oprávnění

**Řešení**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Problémy s načítáním dat

**Problém**: `FileNotFoundError` při načítání souborů CSV

**Řešení**:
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

## Problémy s prostředím R

### Instalace balíčků

**Problém**: Instalace balíčků selhává kvůli chybám při kompilaci

**Řešení**:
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

**Problém**: `tidyverse` se nedaří nainstalovat

**Řešení**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Problémy s RMarkdownem

**Problém**: RMarkdown se nevykreslí

**Řešení**:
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

## Problémy s aplikací kvízů

### Sestavení a instalace

**Problém**: `npm install` selže

**Řešení**:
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

**Problém**: Port 8080 se již používá

**Řešení**:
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

### Chyby při sestavení

**Problém**: `npm run build` selže

**Řešení**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Problém**: Chyby lintingu brání sestavení

**Řešení**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Problémy s daty a cestami k souborům

### Problémy s cestami

**Problém**: Při spouštění notebooků se nedaří najít datové soubory

**Řešení**:
1. **Notebooky spouštějte vždy z adresáře, ve kterém se nacházejí**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Zkontrolujte relativní cesty v kódu**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **V případě potřeby použijte absolutní cesty**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Chybějící datové soubory

**Problém**: Chybí soubory datových sad

**Řešení**:
1. Ověřte, zda mají být data v úložišti – většina datových sad je součástí úložiště
2. Některé lekce mohou vyžadovat stažení dat – podívejte se do souboru README lekce
3. Ujistěte se, že jste stáhli nejnovější změny:
   ```bash
   git pull origin main
   ```

---

## Časté chybové zprávy

### Chyby paměti

**Chyba**: `MemoryError` nebo kernel přestane fungovat při zpracování dat

**Řešení**:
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

### Upozornění na nesoučinnost

**Upozornění**: `ConvergenceWarning: Maximum number of iterations reached`

**Řešení**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Problémy s vykreslováním grafů

**Problém**: Grafy se v Jupyteru nezobrazují

**Řešení**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Problém**: Grafy Seabornu vypadají jinak nebo způsobují chyby

**Řešení**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Chyby kódování

**Problém**: `UnicodeDecodeError` při čtení souborů

**Řešení**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Problémy s výkonem

### Pomalé spouštění notebooků

**Problém**: Spouštění notebooků je velmi pomalé

**Řešení**:
1. **Restartujte kernel a uvolněte paměť**: `Kernel → Restart`
2. **Zavřete nepoužívané notebooky** a uvolněte tak prostředky
3. **Při testování používejte menší vzorky dat**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Profilujte svůj kód** a najděte úzká hrdla:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Vysoké využití paměti

**Problém**: Systému dochází paměť

**Řešení**:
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

## Prostředí a konfigurace

### Problémy s virtuálním prostředím

**Problém**: Virtuální prostředí se neaktivuje

**Řešení**:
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

**Problém**: Balíčky jsou nainstalované, ale v notebooku je nelze najít

**Řešení**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Problémy s Gitem

**Problém**: Nelze stáhnout nejnovější změny – konflikty při slučování

**Řešení**:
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

### Integrace s VS Code

**Problém**: Notebooky Jupyter se ve VS Code neotevřou

**Řešení**:
1. Nainstalujte rozšíření Python ve VS Code
2. Nainstalujte rozšíření Jupyter ve VS Code
3. Vyberte správný interpret Pythonu: `Ctrl+Shift+P` → „Python: Select Interpreter“
4. Restartujte VS Code

---

## Další zdroje

- **Diskuze na Discordu**: [Pokládejte otázky a sdílejte řešení v kanálu #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [Moduly ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Video návody**: [Seznam videí na YouTube](https://aka.ms/ml-beginners-videos)
- **Sledování problémů**: [Nahlaste chyby](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Stále máte problémy?

Pokud jste vyzkoušeli výše uvedená řešení a problémy přetrvávají:

1. **Vyhledejte existující problémy**: [Problémy na GitHubu](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Prohlédněte si diskuze na Discordu**: [Diskuze na Discordu](https://aka.ms/foundry/discord)
3. **Otevřete nový problém**: Uveďte:
   - Operační systém a jeho verzi
   - verzi Pythonu/verzi R
   - chybovou zprávu (úplný výpis zásobníku)
   - Postup, jak problém zopakovat
   - Co jste již vyzkoušeli

Jsme tu, abychom vám pomohli! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->