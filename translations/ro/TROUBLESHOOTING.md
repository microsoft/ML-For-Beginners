# Ghid de depanare

Acest ghid vă ajută să rezolvați problemele frecvente întâlnite când lucrați cu programa Machine Learning for Beginners. Dacă nu găsiți aici o soluție, consultați [Discuțiile de pe Discord](https://aka.ms/foundry/discord) sau [deschideți o solicitare](https://github.com/microsoft/ML-For-Beginners/issues).

## Cuprins

- [Probleme de instalare](#installation-issues)
- [Probleme cu notebookurile Jupyter](#jupyter-notebook-issues)
- [Probleme cu pachetele Python](#python-package-issues)
- [Probleme cu mediul R](#r-environment-issues)
- [Probleme cu aplicația de teste](#quiz-application-issues)
- [Probleme cu datele și căile fișierelor](#data-and-file-path-issues)
- [Mesaje de eroare frecvente](#common-error-messages)
- [Probleme de performanță](#performance-issues)
- [Mediu și configurare](#environment-and-configuration)

---

## Probleme de instalare

### Instalarea Python

**Problemă**: `python: command not found`

**Soluție**:
1. Instalați Python 3.11 sau o versiune ulterioară de pe [python.org](https://www.python.org/downloads/)
2. Verificați instalarea: `python --version` sau `python3 --version`
3. pe macOS/Linux, poate fi necesar să folosiți `python3` în loc de `python`

**Problemă**: Mai multe versiuni Python provoacă conflicte

**Soluție**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Instalarea Jupyter

**Problemă**: `jupyter: command not found`

**Soluție**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Problemă**: Jupyter nu se deschide în browser

**Soluție**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Instalarea R

**Problemă**: Pachetele R nu se instalează

**Soluție**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Problemă**: IRkernel nu este disponibil în Jupyter

**Soluție**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Probleme cu notebookurile Jupyter

### Probleme cu nucleul

**Problemă**: Nucleul se oprește sau repornește în mod repetat

**Soluție**:
1. Reporniți nucleul: `Kernel → Restart`
2. Ștergeți rezultatele și reporniți: `Kernel → Restart & Clear Output`
3. Verificați dacă există probleme de memorie (consultați [Probleme de performanță](#performance-issues))
4. Încercați să rulați celulele individual pentru a identifica codul problematic

**Problemă**: Este selectat nucleul Python greșit

**Soluție**:
1. Verificați nucleul curent: `Kernel → Change Kernel`
2. Selectați versiunea Python corectă
3. Dacă lipsește nucleul, creați-l:
```bash
python -m ipykernel install --user --name=ml-env
```

**Problemă**: Nucleul nu pornește

**Soluție**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Probleme cu celulele notebookului

**Problemă**: Celulele rulează, dar rezultatul nu este afișat

**Soluție**:
1. Verificați dacă celula încă rulează (căutați `[*]` indicatorul)
2. Reporniți nucleul și rulați toate celulele: `Kernel → Restart & Run All`
3. Verificați în consola browserului dacă există erori JavaScript (F12)

**Problemă**: Nu pot rula celulele — nu se întâmplă nimic când fac clic pe „Run”

**Soluție**:
1. Verificați dacă serverul Jupyter încă rulează în terminal
2. Reîmprospătați pagina din browser
3. Închideți și redeschideți notebookul
4. Reporniți serverul Jupyter

---

## Probleme cu pachetele Python

### Erori la import

**Problemă**: `ModuleNotFoundError: No module named 'sklearn'`

**Soluție**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Problemă**: `ImportError: cannot import name 'X' from 'sklearn'`

**Soluție**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Conflicte de versiuni

**Problemă**: Erori de incompatibilitate a versiunilor pachetelor

**Soluție**:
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

**Problemă**: `pip install` eșuează cu erori de permisiuni

**Soluție**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Probleme la încărcarea datelor

**Problemă**: `FileNotFoundError` la încărcarea fișierelor CSV

**Soluție**:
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

## Probleme cu mediul R

### Instalarea pachetelor

**Problemă**: Instalarea pachetului eșuează cu erori de compilare

**Soluție**:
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

**Problemă**: `tidyverse` nu se instalează

**Soluție**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Probleme cu RMarkdown

**Problemă**: RMarkdown nu se generează

**Soluție**:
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

## Probleme cu aplicația de teste

### Compilare și instalare

**Problemă**: `npm install` eșuează

**Soluție**:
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

**Problemă**: Portul 8080 este deja utilizat

**Soluție**:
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

### Erori de compilare

**Problemă**: `npm run build` eșuează

**Soluție**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Problemă**: Erorile de linting împiedică compilarea

**Soluție**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Probleme cu datele și căile fișierelor

### Probleme cu căile

**Problemă**: Fișierele de date nu sunt găsite la rularea notebookurilor

**Soluție**:
1. **Rulați întotdeauna notebookurile din directorul în care se află**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Verificați căile relative din cod**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Folosiți căi absolute dacă este necesar**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Fișiere de date lipsă

**Problemă**: Lipsesc fișierele setului de date

**Soluție**:
1. Verificați dacă datele ar trebui să fie în depozit — majoritatea seturilor de date sunt incluse
2. Unele lecții pot necesita descărcarea datelor — consultați README-ul lecției
3. Asigurați-vă că ați preluat cele mai recente modificări:
   ```bash
   git pull origin main
   ```

---

## Mesaje de eroare frecvente

### Erori de memorie

**Eroare**: `MemoryError` sau nucleul se oprește la procesarea datelor

**Soluție**:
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

### Avertismente privind convergența

**Avertisment**: `ConvergenceWarning: Maximum number of iterations reached`

**Soluție**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Probleme cu graficele

**Problemă**: Graficele nu sunt afișate în Jupyter

**Soluție**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Problemă**: Graficele Seaborn arată diferit sau generează erori

**Soluție**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Erori de codare

**Problemă**: `UnicodeDecodeError` la citirea fișierelor

**Soluție**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Probleme de performanță

### Executarea lentă a notebookului

**Problemă**: Notebookurile rulează foarte lent

**Soluție**:
1. **Reporniți nucleul pentru a elibera memoria**: `Kernel → Restart`
2. **Închideți notebookurile nefolosite** pentru a elibera resurse
3. **Folosiți eșantioane mai mici de date pentru testare**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Analizați performanța codului** pentru a găsi blocajele:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Utilizare ridicată a memoriei

**Problemă**: Sistemul rămâne fără memorie

**Soluție**:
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

## Mediu și configurare

### Probleme cu mediile virtuale

**Problemă**: Mediul virtual nu se activează

**Soluție**:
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

**Problemă**: Pachetele sunt instalate, dar nu sunt găsite în notebook

**Soluție**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Probleme cu Git

**Problemă**: Nu pot prelua cele mai recente modificări — conflicte de îmbinare

**Soluție**:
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

### Integrarea cu VS Code

**Problemă**: Notebookurile Jupyter nu se deschid în VS Code

**Soluție**:
1. Instalați extensia Python în VS Code
2. Instalați extensia Jupyter în VS Code
3. Selectați interpretorul Python corect: `Ctrl+Shift+P` → „Python: Select Interpreter”
4. Reporniți VS Code

---

## Resurse suplimentare

- **Discuțiile de pe Discord**: [Adresați întrebări și împărtășiți soluții în canalul #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [Modulele ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Tutoriale video**: [Listă de redare YouTube](https://aka.ms/ml-beginners-videos)
- **Sistem de urmărire a problemelor**: [Raportați erori](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Încă aveți probleme?

Dacă ați încercat soluțiile de mai sus și întâmpinați în continuare probleme:

1. **Căutați problemele existente**: [Probleme GitHub](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Consultați discuțiile de pe Discord**: [Discuțiile de pe Discord](https://aka.ms/foundry/discord)
3. **Deschideți o solicitare nouă**: Includeți:
   - Sistemul de operare și versiunea acestuia
   - versiunea Python/versiunea R
   - Mesajul de eroare (urma completă a erorii)
   - Pașii pentru reproducerea problemei
   - Ce ați încercat deja

Suntem aici să vă ajutăm! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->