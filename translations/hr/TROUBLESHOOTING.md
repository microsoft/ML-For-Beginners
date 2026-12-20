# Vodič za otklanjanje poteškoća

Ovaj vodič pomaže vam riješiti uobičajene probleme pri radu s nastavnim planom Machine Learning for Beginners. Ako ovdje ne pronađete rješenje, pogledajte naše [Rasprave na Discordu](https://aka.ms/foundry/discord) ili [prijavite problem](https://github.com/microsoft/ML-For-Beginners/issues).

## Sadržaj

- [Problemi s instalacijom](#installation-issues)
- [Problemi s Jupyterovim bilježnicama](#jupyter-notebook-issues)
- [Problemi s paketima za Python](#python-package-issues)
- [Problemi s okruženjem R](#r-environment-issues)
- [Problemi s aplikacijom za kvizove](#quiz-application-issues)
- [Problemi s podacima i putanjama datoteka](#data-and-file-path-issues)
- [Uobičajene poruke o pogreškama](#common-error-messages)
- [Problemi s performansama](#performance-issues)
- [Okruženje i konfiguracija](#environment-and-configuration)

---

## Problemi s instalacijom

### Instalacija Pythona

**Problem**: `python: command not found`

**Rješenje**:
1. Instalirajte Python 3.11 ili noviji s web-mjesta [python.org](https://www.python.org/downloads/)
2. Provjerite instalaciju: `python --version` ili `python3 --version`
3. Na sustavima macOS/Linux možda ćete morati upotrijebiti `python3` umjesto `python`

**Problem**: Sukob uzrokuje više verzija Pythona

**Rješenje**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Instalacija Jupytera

**Problem**: `jupyter: command not found`

**Rješenje**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Problem**: Jupyter se ne pokreće u pregledniku

**Rješenje**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Instalacija R-a

**Problem**: Paketi za R ne mogu se instalirati

**Rješenje**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Problem**: IRkernel nije dostupan u Jupyteru

**Rješenje**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Problemi s Jupyterovim bilježnicama

### Problemi s jezgrom

**Problem**: Jezgra se stalno zaustavlja ili ponovno pokreće

**Rješenje**:
1. Ponovno pokrenite jezgru: `Kernel → Restart`
2. Očistite izlaz i ponovno pokrenite: `Kernel → Restart & Clear Output`
3. Provjerite postoje li problemi s memorijom (pogledajte [Problemi s performansama](#performance-issues))
4. Pokušajte zasebno pokretati ćelije kako biste pronašli problematičan kod

**Problem**: Odabrana je pogrešna jezgra Pythona

**Rješenje**:
1. Provjerite trenutačnu jezgru: `Kernel → Change Kernel`
2. Odaberite ispravnu verziju Pythona
3. Ako jezgra nedostaje, izradite je:
```bash
python -m ipykernel install --user --name=ml-env
```

**Problem**: Jezgra se ne pokreće

**Rješenje**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Problemi s ćelijama bilježnice

**Problem**: Ćelije se pokreću, ali ne prikazuju izlaz

**Rješenje**:
1. Provjerite radi li ćelija još uvijek (potražite `[*]` pokazatelj)
2. Ponovno pokrenite jezgru i pokrenite sve ćelije: `Kernel → Restart & Run All`
3. Provjerite ima li pogrešaka JavaScripta u konzoli preglednika (F12)

**Problem**: Nije moguće pokrenuti ćelije – nema odgovora nakon klika na „Pokreni”

**Rješenje**:
1. Provjerite radi li Jupyterov poslužitelj još uvijek u terminalu
2. Osvježite stranicu preglednika
3. Zatvorite i ponovno otvorite bilježnicu
4. Ponovno pokrenite Jupyterov poslužitelj

---

## Problemi s paketima za Python

### Pogreške pri uvozu

**Problem**: `ModuleNotFoundError: No module named 'sklearn'`

**Rješenje**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Problem**: `ImportError: cannot import name 'X' from 'sklearn'`

**Rješenje**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Sukobi verzija

**Problem**: Pogreške zbog nekompatibilnosti verzija paketa

**Rješenje**:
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

**Problem**: `pip install` uzrokuje pogreške zbog nedovoljnih dopuštenja

**Rješenje**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Problemi s učitavanjem podataka

**Problem**: `FileNotFoundError` prilikom učitavanja CSV datoteka

**Rješenje**:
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

## Problemi s okruženjem R

### Instalacija paketa

**Problem**: Instalacija paketa ne uspijeva zbog pogrešaka pri kompilaciji

**Rješenje**:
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

**Problem**: `tidyverse` ne može se instalirati

**Rješenje**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Problemi s RMarkdownom

**Problem**: RMarkdown se ne prikazuje

**Rješenje**:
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

## Problemi s aplikacijom za kvizove

### Izrada i instalacija

**Problem**: `npm install` ne uspijeva

**Rješenje**:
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

**Problem**: Priključak 8080 već se upotrebljava

**Rješenje**:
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

### Pogreške pri izradi

**Problem**: `npm run build` ne uspijeva

**Rješenje**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Problem**: Pogreške pri lintanju onemogućuju izradu

**Rješenje**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Problemi s podacima i putanjama datoteka

### Problemi s putanjama

**Problem**: Datoteke s podacima nisu pronađene pri pokretanju bilježnica

**Rješenje**:
1. **Bilježnice uvijek pokrećite iz direktorija u kojem se nalaze**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Provjerite relativne putanje u kodu**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Po potrebi upotrijebite apsolutne putanje**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Nedostajuće datoteke s podacima

**Problem**: Nedostaju datoteke skupa podataka

**Rješenje**:
1. Provjerite trebaju li se podaci nalaziti u repozitoriju – većina skupova podataka uključena je u njega
2. Za neke lekcije potrebno je preuzeti podatke – pogledajte README lekcije
3. Provjerite jeste li preuzeli najnovije promjene:
   ```bash
   git pull origin main
   ```

---

## Uobičajene poruke o pogreškama

### Pogreške s memorijom

**Pogreška**: `MemoryError` ili se jezgra zaustavi tijekom obrade podataka

**Rješenje**:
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

### Upozorenja o konvergenciji

**Upozorenje**: `ConvergenceWarning: Maximum number of iterations reached`

**Rješenje**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Problemi s grafičkim prikazom

**Problem**: Grafikoni se ne prikazuju u Jupyteru

**Rješenje**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Problem**: Grafikoni Seaborna izgledaju drukčije ili uzrokuju pogreške

**Rješenje**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Pogreške kodiranja

**Problem**: `UnicodeDecodeError` pri čitanju datoteka

**Rješenje**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Problemi s performansama

### Sporo izvršavanje bilježnica

**Problem**: Bilježnice se vrlo sporo izvršavaju

**Rješenje**:
1. **Ponovno pokrenite jezgru da biste oslobodili memoriju**: `Kernel → Restart`
2. **Zatvorite bilježnice koje ne upotrebljavate** kako biste oslobodili resurse
3. **Za testiranje upotrijebite manje uzorke podataka**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Profilirajte svoj kod** kako biste pronašli uska grla:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Velika potrošnja memorije

**Problem**: Sustavu ponestaje memorije

**Rješenje**:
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

## Okruženje i konfiguracija

### Problemi s virtualnim okruženjem

**Problem**: Virtualno okruženje se ne aktivira

**Rješenje**:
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

**Problem**: Paketi su instalirani, ali nisu pronađeni u bilježnici

**Rješenje**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Problemi s Gitom

**Problem**: Nije moguće preuzeti najnovije promjene – sukobi pri spajanju

**Rješenje**:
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

### Integracija s VS Codeom

**Problem**: Jupyterove bilježnice ne otvaraju se u VS Codeu

**Rješenje**:
1. Instalirajte proširenje za Python u VS Codeu
2. Instalirajte proširenje za Jupyter u VS Codeu
3. Odaberite ispravan interpreter za Python: `Ctrl+Shift+P` → „Python: Select Interpreter”
4. Ponovno pokrenite VS Code

---

## Dodatni resursi

- **Rasprave na Discordu**: [Postavljajte pitanja i dijelite rješenja na kanalu #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [moduli ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Videozapisi s uputama**: [Popis za reprodukciju na YouTubeu](https://aka.ms/ml-beginners-videos)
- **Praćenje problema**: [Prijavite pogreške](https://github.com/microsoft/ML-For-Beginners/issues)

---

## I dalje imate problema?

Ako ste isprobali gornja rješenja, a problemi i dalje postoje:

1. **Pretražite postojeće probleme**: [Problemi na GitHubu](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Provjerite rasprave na Discordu**: [Rasprave na Discordu](https://aka.ms/foundry/discord)
3. **Otvorite novi problem**: Uključite:
   - operacijski sustav i verziju
   - verziju Pythona/verziju R-a
   - poruku o pogrešci (cijeli zapis poziva)
   - korake za ponavljanje problema
   - što ste već pokušali

Ovdje smo da vam pomognemo! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->