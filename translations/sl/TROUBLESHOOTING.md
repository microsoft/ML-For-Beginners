# Vodnik za odpravljanje težav

Ta vodnik vam pomaga odpraviti pogoste težave pri uporabi učnega načrta Strojno učenje za začetnike. Če rešitve ne najdete tukaj, preverite naše [razprave na Discordu](https://aka.ms/foundry/discord) ali [odprite prijavo težave](https://github.com/microsoft/ML-For-Beginners/issues).

## Kazalo vsebine

- [Težave z namestitvijo](#installation-issues)
- [Težave z zvezki Jupyter](#jupyter-notebook-issues)
- [Težave s paketi Python](#python-package-issues)
- [Težave z okoljem R](#r-environment-issues)
- [Težave z aplikacijo za kvize](#quiz-application-issues)
- [Težave s podatki in potmi do datotek](#data-and-file-path-issues)
- [Pogosta sporočila o napakah](#common-error-messages)
- [Težave z zmogljivostjo](#performance-issues)
- [Okolje in konfiguracija](#environment-and-configuration)

---

## Težave z namestitvijo

### Namestitev Pythona

**Težava**: `python: command not found`

**Rešitev**:
1. Namestite Python 3.11 ali novejšo različico s spletnega mesta [python.org](https://www.python.org/downloads/)
2. Preverite namestitev: `python --version` ali `python3 --version`
3. V macOS/Linuxu boste morda morali uporabiti `python3` namesto `python`

**Težava**: Konflikti zaradi več različic Pythona

**Rešitev**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Namestitev Jupytra

**Težava**: `jupyter: command not found`

**Rešitev**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Težava**: Jupyter se ne zažene v brskalniku

**Rešitev**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Namestitev R

**Težava**: Paketov R ni mogoče namestiti

**Rešitev**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Težava**: IRkernel ni na voljo v Jupyterju

**Rešitev**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Težave z zvezki Jupyter

### Težave z jedrom

**Težava**: Jedro se nenehno ustavlja ali znova zaganja

**Rešitev**:
1. Znova zaženite jedro: `Kernel → Restart`
2. Počistite izhod in znova zaženite: `Kernel → Restart & Clear Output`
3. Preverite, ali prihaja do težav s pomnilnikom (glejte [Težave z zmogljivostjo](#performance-issues))
4. Poskusite izvajati celice posamično, da prepoznate problematično kodo

**Težava**: Izbrano je napačno jedro Pythona

**Rešitev**:
1. Preverite trenutno jedro: `Kernel → Change Kernel`
2. Izberite pravo različico Pythona
3. Če jedra ni na seznamu, ga ustvarite:
```bash
python -m ipykernel install --user --name=ml-env
```

**Težava**: Jedro se ne zažene

**Rešitev**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Težave s celicami zvezka

**Težava**: Celice se izvajajo, vendar ne prikazujejo izhoda

**Rešitev**:
1. Preverite, ali se celica še izvaja (poiščite `[*]` indikator)
2. Znova zaženite jedro in zaženite vse celice: `Kernel → Restart & Run All`
3. V konzoli brskalnika preverite, ali so prisotne napake JavaScripta (F12)

**Težava**: Celic ni mogoče zagnati – klik na »Run« ne povzroči odziva

**Rešitev**:
1. Preverite, ali strežnik Jupyter še vedno deluje v terminalu
2. Osvežite stran brskalnika
3. Zaprite in znova odprite zvezek
4. Znova zaženite strežnik Jupyter

---

## Težave s paketi Python

### Napake pri uvozu

**Težava**: `ModuleNotFoundError: No module named 'sklearn'`

**Rešitev**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Težava**: `ImportError: cannot import name 'X' from 'sklearn'`

**Rešitev**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Konflikti različic

**Težava**: Napake zaradi nezdružljivosti različic paketov

**Rešitev**:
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

**Težava**: `pip install` se konča z napakami zaradi dovoljenj

**Rešitev**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Težave z nalaganjem podatkov

**Težava**: `FileNotFoundError` pri nalaganju datotek CSV

**Rešitev**:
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

## Težave z okoljem R

### Namestitev paketov

**Težava**: Namestitev paketa ne uspe zaradi napak pri prevajanju

**Rešitev**:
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

**Težava**: `tidyverse` se ne namesti

**Rešitev**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Težave z RMarkdown

**Težava**: RMarkdown se ne upodobi

**Rešitev**:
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

## Težave z aplikacijo za kvize

### Gradnja in namestitev

**Težava**: `npm install` ne uspe

**Rešitev**:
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

**Težava**: Vrata 8080 so že v uporabi

**Rešitev**:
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

### Napake pri gradnji

**Težava**: `npm run build` ne uspe

**Rešitev**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Težava**: Napake pri preverjanju sloga preprečujejo gradnjo

**Rešitev**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Težave s podatki in potmi do datotek

### Težave s potmi

**Težava**: Podatkovnih datotek ni mogoče najti pri zagonu zvezkov

**Rešitev**:
1. **Zvezke vedno zaženite iz mape, v kateri so shranjeni**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Preverite relativne poti v kodi**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Po potrebi uporabite absolutne poti**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Manjkajoče podatkovne datoteke

**Težava**: Podatkovne datoteke manjkajo

**Rešitev**:
1. Preverite, ali bi morali biti podatki v repozitoriju – večina naborov podatkov je vključena
2. Pri nekaterih lekcijah je treba prenesti podatke – preverite README lekcije
3. Poskrbite, da imate najnovejše spremembe:
   ```bash
   git pull origin main
   ```

---

## Pogosta sporočila o napakah

### Napake zaradi pomnilnika

**Napaka**: `MemoryError` ali pa se jedro ustavi med obdelavo podatkov

**Rešitev**:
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

### Opozorila o konvergenci

**Opozorilo**: `ConvergenceWarning: Maximum number of iterations reached`

**Rešitev**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Težave z izrisovanjem grafov

**Težava**: Grafi se v Jupyterju ne prikažejo

**Rešitev**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Težava**: Grafi Seaborn so videti drugače ali povzročajo napake

**Rešitev**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Napake pri kodiranju

**Težava**: `UnicodeDecodeError` pri branju datotek

**Rešitev**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Težave z zmogljivostjo

### Počasno izvajanje zvezkov

**Težava**: Zvezki se izvajajo zelo počasi

**Rešitev**:
1. **Znova zaženite jedro, da sprostite pomnilnik**: `Kernel → Restart`
2. **Zaprite neuporabljene zvezke** za sprostitev virov
3. **Za preizkušanje uporabite manjše vzorce podatkov**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Profilirajte kodo** da poiščete ozka grla:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Velika poraba pomnilnika

**Težava**: V sistemu zmanjkuje pomnilnika

**Rešitev**:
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

## Okolje in konfiguracija

### Težave z navideznim okoljem

**Težava**: Navideznega okolja ni mogoče aktivirati

**Rešitev**:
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

**Težava**: Paketi so nameščeni, vendar jih v zvezku ni mogoče najti

**Rešitev**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Težave z Gitom

**Težava**: Najnovejših sprememb ni mogoče prenesti – konflikti pri združevanju

**Rešitev**:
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

### Integracija z VS Code

**Težava**: Zvezkov Jupyter ni mogoče odpreti v VS Code

**Rešitev**:
1. Namestite razširitev Python v VS Code
2. Namestite razširitev Jupyter v VS Code
3. Izberite ustrezni tolmač Pythona: `Ctrl+Shift+P` → »Python: Select Interpreter«
4. Znova zaženite VS Code

---

## Dodatni viri

- **Razprave na Discordu**: [Zastavite vprašanja in delite rešitve v kanalu #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [moduli ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Videovadnice**: [YouTubov seznam predvajanja](https://aka.ms/ml-beginners-videos)
- **Sledenje težavam**: [Prijavite napake](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Težave še vedno niso odpravljene?

Če ste preizkusili zgornje rešitve, a imate še vedno težave:

1. **Poiščite obstoječe prijave težav**: [prijave težav na GitHubu](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Preverite razprave na Discordu**: [razprave na Discordu](https://aka.ms/foundry/discord)
3. **Odprite novo prijavo težave**: Vključite:
   - Operacijski sistem in različico
   - različico Pythona/različico R
   - Sporočilo o napaki (celoten izpis sledenja)
   - Korake za ponovitev težave
   - Kaj ste že poskusili

Z veseljem vam bomo pomagali! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->