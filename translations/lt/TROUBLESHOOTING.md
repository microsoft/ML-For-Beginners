# Trikčių šalinimo vadovas

Šis vadovas padės išspręsti dažnas problemas, kylančias dirbant su „Machine Learning for Beginners“ mokymo programa. Jei čia nerandate sprendimo, apsilankykite mūsų [Discord diskusijose](https://aka.ms/foundry/discord) arba [praneškite apie problemą](https://github.com/microsoft/ML-For-Beginners/issues).

## Turinys

- [Diegimo problemos](#installation-issues)
- [Jupyter Notebook problemos](#jupyter-notebook-issues)
- [Python paketų problemos](#python-package-issues)
- [R aplinkos problemos](#r-environment-issues)
- [Testų programos problemos](#quiz-application-issues)
- [Duomenų ir failų kelių problemos](#data-and-file-path-issues)
- [Dažniausi klaidų pranešimai](#common-error-messages)
- [Našumo problemos](#performance-issues)
- [Aplinkos ir konfigūracijos nustatymai](#environment-and-configuration)

---

## Diegimo problemos

### Python diegimas

**Problema**: `python: command not found`

**Sprendimas**:
1. Įdiekite Python 3.11 arba naujesnę versiją iš [python.org](https://www.python.org/downloads/)
2. Patikrinkite, ar įdiegta: `python --version` arba `python3 --version`
3. macOS sistemoje/Linux sistemoje gali reikėti naudoti `python3` vietoj `python`

**Problema**: Dėl kelių Python versijų kyla konfliktų

**Sprendimas**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Jupyter diegimas

**Problema**: `jupyter: command not found`

**Sprendimas**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Problema**: Jupyter nepasileidžia naršyklėje

**Sprendimas**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### R diegimas

**Problema**: Nepavyksta įdiegti R paketų

**Sprendimas**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Problema**: Jupyter aplinkoje nėra IRkernel

**Sprendimas**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Jupyter Notebook problemos

### Branduolio problemos

**Problema**: Branduolys nuolat užstringa arba pasileidžia iš naujo

**Sprendimas**:
1. Paleiskite branduolį iš naujo: `Kernel → Restart`
2. Išvalykite išvestį ir paleiskite iš naujo: `Kernel → Restart & Clear Output`
3. Patikrinkite, ar nėra atminties problemų (žr. [Našumo problemos](#performance-issues))
4. Pabandykite vykdyti langelius po vieną, kad nustatytumėte probleminį kodą

**Problema**: Pasirinktas netinkamas Python branduolys

**Sprendimas**:
1. Patikrinkite dabartinį branduolį: `Kernel → Change Kernel`
2. Pasirinkite tinkamą Python versiją
3. Jei branduolio nėra, sukurkite jį:
```bash
python -m ipykernel install --user --name=ml-env
```

**Problema**: Branduolio nepavyksta paleisti

**Sprendimas**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Užrašinės langelių problemos

**Problema**: Langelių kodas vykdomas, bet išvestis nerodoma

**Sprendimas**:
1. Patikrinkite, ar langelis vis dar vykdomas (ieškokite `[*]` indikatoriaus)
2. Paleiskite branduolį iš naujo ir vykdykite visus langelius: `Kernel → Restart & Run All`
3. Patikrinkite, ar naršyklės konsolėje nėra JavaScript klaidų (F12)

**Problema**: Nepavyksta vykdyti langelių – spustelėjus „Run“ nieko nevyksta

**Sprendimas**:
1. Patikrinkite, ar Jupyter serveris vis dar veikia terminale
2. Atnaujinkite naršyklės puslapį
3. Uždarykite ir vėl atidarykite užrašinę
4. Paleiskite Jupyter serverį iš naujo

---

## Python paketų problemos

### Importavimo klaidos

**Problema**: `ModuleNotFoundError: No module named 'sklearn'`

**Sprendimas**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Problema**: `ImportError: cannot import name 'X' from 'sklearn'`

**Sprendimas**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Versijų konfliktai

**Problema**: Nesuderinamos paketų versijos

**Sprendimas**:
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

**Problema**: `pip install` nepavyksta dėl leidimų klaidų

**Sprendimas**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Duomenų įkėlimo problemos

**Problema**: `FileNotFoundError` įkeliant CSV failus

**Sprendimas**:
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

## R aplinkos problemos

### Paketų diegimas

**Problema**: Diegiant paketą kyla kompiliavimo klaidų

**Sprendimas**:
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

**Problema**: `tidyverse` nepavyksta įdiegti

**Sprendimas**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### RMarkdown problemos

**Problema**: Nepavyksta generuoti RMarkdown dokumento

**Sprendimas**:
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

## Testų programos problemos

### Kūrimas ir diegimas

**Problema**: `npm install` nepavyksta

**Sprendimas**:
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

**Problema**: 8080 prievadas jau naudojamas

**Sprendimas**:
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

### Kūrimo klaidos

**Problema**: `npm run build` nepavyksta

**Sprendimas**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Problema**: Dėl lintavimo klaidų nepavyksta atlikti kūrimo

**Sprendimas**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Duomenų ir failų kelių problemos

### Kelių problemos

**Problema**: Vykdant užrašines nerandami duomenų failai

**Sprendimas**:
1. **Visada vykdykite užrašines iš katalogo, kuriame jos yra**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Patikrinkite santykinius kelius kode**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Jei reikia, naudokite absoliučiuosius kelius**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Trūksta duomenų failų

**Problema**: Trūksta duomenų rinkinio failų

**Sprendimas**:
1. Patikrinkite, ar duomenys turėtų būti saugykloje – dauguma duomenų rinkinių yra įtraukti
2. Kai kuriose pamokose gali reikėti atsisiųsti duomenis – patikrinkite pamokos README failą
3. Įsitikinkite, kad gavote naujausius pakeitimus:
   ```bash
   git pull origin main
   ```

---

## Dažniausi klaidų pranešimai

### Atminties klaidos

**Klaida**: `MemoryError` arba apdorojant duomenis užstringa branduolys

**Sprendimas**:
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

### Konvergavimo įspėjimai

**Įspėjimas**: `ConvergenceWarning: Maximum number of iterations reached`

**Sprendimas**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Grafikų braižymo problemos

**Problema**: Jupyter aplinkoje nerodomi grafikai

**Sprendimas**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Problema**: Seaborn grafikai atrodo kitaip arba pateikia klaidų

**Sprendimas**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/kodavimo klaidos

**Problema**: `UnicodeDecodeError` skaitant failus

**Sprendimas**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Našumo problemos

### Lėtas užrašinių vykdymas

**Problema**: Užrašinės vykdomos labai lėtai

**Sprendimas**:
1. **Paleiskite branduolį iš naujo, kad atlaisvintumėte atmintį**: `Kernel → Restart`
2. **Uždarykite nenaudojamas užrašines** kad atlaisvintumėte išteklių
3. **Bandymams naudokite mažesnius duomenų pavyzdžius**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Profiluokite savo kodą** kad rastumėte našumo kliūtis:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Didelis atminties naudojimas

**Problema**: Sistemai trūksta atminties

**Sprendimas**:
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

## Aplinkos ir konfigūracijos nustatymai

### Virtualiosios aplinkos problemos

**Problema**: Nepavyksta aktyvinti virtualiosios aplinkos

**Sprendimas**:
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

**Problema**: Paketai įdiegti, bet užrašinėje nerandami

**Sprendimas**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git problemos

**Problema**: Nepavyksta gauti naujausių pakeitimų – kyla suliejimo konfliktų

**Sprendimas**:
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

### VS Code integracija

**Problema**: VS Code nepavyksta atidaryti Jupyter užrašinių

**Sprendimas**:
1. Įdiekite Python plėtinį programoje VS Code
2. Įdiekite Jupyter plėtinį programoje VS Code
3. Pasirinkite tinkamą Python interpretatorių: `Ctrl+Shift+P` → „Python: Select Interpreter“
4. Paleiskite VS Code iš naujo

---

## Papildomi ištekliai

- **Discord diskusijos**: [Užduokite klausimų ir dalykitės sprendimais kanale #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [„ML for Beginners“ moduliai](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Mokomieji vaizdo įrašai**: [YouTube grojaraštis](https://aka.ms/ml-beginners-videos)
- **Problemų sekimo sistema**: [Praneškite apie klaidas](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Vis dar kyla problemų?

Jei išbandėte pirmiau pateiktus sprendimus, bet problemos vis dar neišsprendėte:

1. **Paieškokite esamų problemų**: [GitHub problemos](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Peržiūrėkite diskusijas Discord serveryje**: [Discord diskusijos](https://aka.ms/foundry/discord)
3. **Praneškite apie naują problemą**: Nurodykite:
   - Operacinę sistemą ir jos versiją
   - Python versiją/R versiją
   - Klaidos pranešimą (visą klaidos seką)
   - Problemos atkūrimo veiksmus
   - Ką jau bandėte

Esame pasiruošę padėti! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->