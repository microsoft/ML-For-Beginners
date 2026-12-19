# Hibaelhárítási útmutató

Ez az útmutató segít megoldani a Machine Learning for Beginners tananyag használata során felmerülő gyakori problémákat. Ha itt nem találsz megoldást, kérjük, tekintsd meg a [Discord-beszélgetéseket](https://aka.ms/foundry/discord) vagy [jelents be egy hibát](https://github.com/microsoft/ML-For-Beginners/issues).

## Tartalomjegyzék

- [Telepítési problémák](#installation-issues)
- [Jupyter Notebook-problémák](#jupyter-notebook-issues)
- [Python-csomagokkal kapcsolatos problémák](#python-package-issues)
- [R-környezeti problémák](#r-environment-issues)
- [Kvízalkalmazással kapcsolatos problémák](#quiz-application-issues)
- [Adatokkal és fájlútvonalakkal kapcsolatos problémák](#data-and-file-path-issues)
- [Gyakori hibaüzenetek](#common-error-messages)
- [Teljesítményproblémák](#performance-issues)
- [Környezet és konfiguráció](#environment-and-configuration)

---

## Telepítési problémák

### A Python telepítése

**Probléma**: `python: command not found`

**Megoldás**:
1. Telepítsd a Python 3.11-es vagy újabb verzióját innen: [python.org](https://www.python.org/downloads/)
2. Ellenőrizd a telepítést: `python --version` vagy `python3 --version`
3. macOS rendszeren/Linux rendszeren előfordulhat, hogy ezt kell használnod: `python3` helyett `python`

**Probléma**: Több Python-verzió ütközést okoz

**Megoldás**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### A Jupyter telepítése

**Probléma**: `jupyter: command not found`

**Megoldás**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Probléma**: A Jupyter nem indul el a böngészőben

**Megoldás**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Az R telepítése

**Probléma**: Az R-csomagok telepítése nem sikerül

**Megoldás**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Probléma**: Az IRkernel nem érhető el a Jupyterben

**Megoldás**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Jupyter Notebook-problémák

### Kernellel kapcsolatos problémák

**Probléma**: A kernel folyamatosan leáll vagy újraindul

**Megoldás**:
1. Indítsd újra a kernelt: `Kernel → Restart`
2. Töröld a kimenetet, majd indítsd újra: `Kernel → Restart & Clear Output`
3. Ellenőrizd, hogy van-e memóriaprobléma (lásd: [Teljesítményproblémák](#performance-issues))
4. Futtasd egyenként a cellákat a problémát okozó kód azonosításához

**Probléma**: Nem a megfelelő Python-kernel van kiválasztva

**Megoldás**:
1. Az aktuális kernel ellenőrzése: `Kernel → Change Kernel`
2. Válaszd ki a megfelelő Python-verziót
3. Ha hiányzik a kernel, hozd létre:
```bash
python -m ipykernel install --user --name=ml-env
```

**Probléma**: A kernel nem indul el

**Megoldás**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Notebook-cellákkal kapcsolatos problémák

**Probléma**: A cellák lefutnak, de nem jelenik meg a kimenet

**Megoldás**:
1. Ellenőrizd, hogy fut-e még a cella (keresd a `[*]` jelzést)
2. Indítsd újra a kernelt, és futtasd az összes cellát: `Kernel → Restart & Run All`
3. Ellenőrizd a böngésző konzoljában, vannak-e JavaScript-hibák (F12)

**Probléma**: Nem futtathatók a cellák – a „Futtatás” gombra kattintva nem történik semmi

**Megoldás**:
1. Ellenőrizd a terminálban, hogy fut-e még a Jupyter-kiszolgáló
2. Frissítsd a böngészőoldalt
3. Zárd be, majd nyisd meg újra a notebookot
4. Indítsd újra a Jupyter-kiszolgálót

---

## Python-csomagokkal kapcsolatos problémák

### Importálási hibák

**Probléma**: `ModuleNotFoundError: No module named 'sklearn'`

**Megoldás**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Probléma**: `ImportError: cannot import name 'X' from 'sklearn'`

**Megoldás**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Verzióütközések

**Probléma**: A csomagverziók inkompatibilitásával kapcsolatos hibák

**Megoldás**:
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

**Probléma**: `pip install` engedélyekkel kapcsolatos hibával leáll

**Megoldás**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Adatbetöltési problémák

**Probléma**: `FileNotFoundError` CSV-fájlok betöltésekor

**Megoldás**:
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

## R-környezeti problémák

### Csomagtelepítés

**Probléma**: A csomag telepítése fordítási hibák miatt nem sikerül

**Megoldás**:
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

**Probléma**: `tidyverse` telepítése nem sikerül

**Megoldás**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### RMarkdown-problémák

**Probléma**: Az RMarkdown nem renderelődik

**Megoldás**:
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

## Kvízalkalmazással kapcsolatos problémák

### Összeállítás és telepítés

**Probléma**: `npm install` nem sikerül

**Megoldás**:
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

**Probléma**: A 8080-as port már használatban van

**Megoldás**:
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

### Összeállítási hibák

**Probléma**: `npm run build` nem sikerül

**Megoldás**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Probléma**: A lintelési hibák megakadályozzák az összeállítást

**Megoldás**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Adatokkal és fájlútvonalakkal kapcsolatos problémák

### Útvonalproblémák

**Probléma**: Az adatfájlok nem találhatók a notebookok futtatásakor

**Megoldás**:
1. **A notebookokat mindig az őket tartalmazó könyvtárból futtasd**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Ellenőrizd a kódban a relatív útvonalakat**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Szükség esetén használj abszolút útvonalakat**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Hiányzó adatfájlok

**Probléma**: Hiányoznak az adatkészlet fájljai

**Megoldás**:
1. Ellenőrizd, hogy az adatoknak szerepelniük kell-e a tárolóban – a legtöbb adatkészlet mellékelve van
2. Egyes leckék adatletöltést igényelhetnek – nézd meg a lecke README-fájlját
3. Győződj meg róla, hogy letöltötted a legújabb módosításokat:
   ```bash
   git pull origin main
   ```

---

## Gyakori hibaüzenetek

### Memóriahibák

**Hiba**: `MemoryError` vagy a kernel leáll az adatok feldolgozásakor

**Megoldás**:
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

### Konvergenciával kapcsolatos figyelmeztetések

**Figyelmeztetés**: `ConvergenceWarning: Maximum number of iterations reached`

**Megoldás**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Ábrázolási problémák

**Probléma**: Az ábrák nem jelennek meg a Jupyterben

**Megoldás**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Probléma**: A Seaborn-ábrák máshogy néznek ki, vagy hibát okoznak

**Megoldás**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode-/kódolási hibák

**Probléma**: `UnicodeDecodeError` fájlok olvasásakor

**Megoldás**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Teljesítményproblémák

### A notebook lassú végrehajtása

**Probléma**: A notebookok futtatása nagyon lassú

**Megoldás**:
1. **A memória felszabadításához indítsd újra a kernelt**: `Kernel → Restart`
2. **Zárd be a nem használt notebookokat** az erőforrások felszabadításához
3. **Teszteléshez használj kisebb mintákat az adatokból**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Profilozd a kódot** a szűk keresztmetszetek megtalálásához:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Magas memóriahasználat

**Probléma**: A rendszer memóriája elfogy

**Megoldás**:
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

## Környezet és konfiguráció

### Virtuális környezettel kapcsolatos problémák

**Probléma**: A virtuális környezet nem aktiválódik

**Megoldás**:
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

**Probléma**: A csomagok telepítve vannak, de a notebookban nem találhatók

**Megoldás**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git-problémák

**Probléma**: Nem tölthetők le a legújabb módosítások – összeolvasztási ütközések

**Megoldás**:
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

### VS Code-integráció

**Probléma**: A Jupyter-notebookok nem nyílnak meg a VS Code-ban

**Megoldás**:
1. Telepítsd a Python-bővítményt a VS Code-ban
2. Telepítsd a Jupyter-bővítményt a VS Code-ban
3. Válaszd ki a megfelelő Python-értelmezőt: `Ctrl+Shift+P` → „Python: Select Interpreter”
4. Indítsd újra a VS Code-ot

---

## További források

- **Discord-beszélgetések**: [Tegyél fel kérdéseket, és oszd meg a megoldásokat az alábbi csatornán: #ml-for-beginners csatorna](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [ML for Beginners-modulok](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Videós oktatóanyagok**: [YouTube-lejátszási lista](https://aka.ms/ml-beginners-videos)
- **Hibajegykezelő**: [Hibák bejelentése](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Továbbra is problémáid vannak?

Ha kipróbáltad a fenti megoldásokat, de továbbra is problémákat tapasztalsz:

1. **Keress rá a már meglévő hibajegyekre**: [GitHub-hibajegyek](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Nézd meg a Discord-beszélgetéseket**: [Discord-beszélgetések](https://aka.ms/foundry/discord)
3. **Nyiss új hibajegyet**: Add meg a következőket:
   - Az operációs rendszered és annak verziója
   - Python/az R verziója
   - Hibaüzenet (teljes veremkivonat)
   - A probléma reprodukálásának lépései
   - Amit eddig már kipróbáltál

Segítünk! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->