# Mwongozo wa Utatuzi wa Matatizo

Mwongozo huu utakusaidia kutatua matatizo ya kawaida unapofanya kazi na mtaala wa Machine Learning for Beginners. Ikiwa hutapata suluhisho hapa, tafadhali angalia [Majadiliano ya Discord](https://aka.ms/foundry/discord) au [fungua suala](https://github.com/microsoft/ML-For-Beginners/issues).

## Yaliyomo

- [Matatizo ya Usakinishaji](#installation-issues)
- [Matatizo ya Jupyter Notebook](#jupyter-notebook-issues)
- [Matatizo ya Vifurushi vya Python](#python-package-issues)
- [Matatizo ya Mazingira ya R](#r-environment-issues)
- [Matatizo ya Programu ya Maswali](#quiz-application-issues)
- [Matatizo ya Data na Njia za Faili](#data-and-file-path-issues)
- [Ujumbe wa Kawaida wa Makosa](#common-error-messages)
- [Matatizo ya Utendaji](#performance-issues)
- [Mazingira na Mipangilio](#environment-and-configuration)

---

## Matatizo ya Usakinishaji

### Usakinishaji wa Python

**Tatizo**: `python: command not found`

**Suluhisho**:
1. Sakinisha Python 3.11 au toleo jipya zaidi kutoka [python.org](https://www.python.org/downloads/)
2. Thibitisha usakinishaji: `python --version` au `python3 --version`
3. Kwenye macOS/Linux, huenda ukahitaji kutumia `python3` badala ya `python`

**Tatizo**: Matoleo mengi ya Python yanasababisha migongano

**Suluhisho**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Usakinishaji wa Jupyter

**Tatizo**: `jupyter: command not found`

**Suluhisho**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Tatizo**: Jupyter haifunguki kwenye kivinjari

**Suluhisho**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Usakinishaji wa R

**Tatizo**: Vifurushi vya R havisakinishwi

**Suluhisho**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Tatizo**: IRkernel haipatikani katika Jupyter

**Suluhisho**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Matatizo ya Jupyter Notebook

### Matatizo ya Kernel

**Tatizo**: Kernel huacha kufanya kazi au huanza upya mara kwa mara

**Suluhisho**:
1. Anzisha upya kernel: `Kernel → Restart`
2. Futa matokeo na uanzishe upya: `Kernel → Restart & Clear Output`
3. Angalia matatizo ya kumbukumbu (tazama [Matatizo ya Utendaji](#performance-issues))
4. Jaribu kuendesha visanduku kimoja baada ya kingine ili kutambua msimbo wenye tatizo

**Tatizo**: Kernel isiyo sahihi ya Python imechaguliwa

**Suluhisho**:
1. Angalia kernel ya sasa: `Kernel → Change Kernel`
2. Chagua toleo sahihi la Python
3. Ikiwa kernel haipo, iunde:
```bash
python -m ipykernel install --user --name=ml-env
```

**Tatizo**: Kernel haianzi

**Suluhisho**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Matatizo ya Visanduku vya Notebook

**Tatizo**: Visanduku vinaendeshwa lakini havionyeshi matokeo

**Suluhisho**:
1. Angalia kama kisanduku bado kinaendeshwa (tafuta `[*]` kiashiria)
2. Anzisha upya kernel na uendeshe visanduku vyote: `Kernel → Restart & Run All`
3. Angalia hitilafu za JavaScript kwenye dashibodi ya kivinjari (F12)

**Tatizo**: Haiwezekani kuendesha visanduku - hakuna kinachotokea unapobofya "Run"

**Suluhisho**:
1. Angalia kama seva ya Jupyter bado inaendeshwa kwenye terminal
2. Onyesha upya ukurasa wa kivinjari
3. Funga na ufungue tena notebook
4. Anzisha upya seva ya Jupyter

---

## Matatizo ya Vifurushi vya Python

### Hitilafu za Uingizaji

**Tatizo**: `ModuleNotFoundError: No module named 'sklearn'`

**Suluhisho**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Tatizo**: `ImportError: cannot import name 'X' from 'sklearn'`

**Suluhisho**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Migongano ya Matoleo

**Tatizo**: Hitilafu za kutopatana kwa matoleo ya vifurushi

**Suluhisho**:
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

**Tatizo**: `pip install` inashindwa kutokana na hitilafu za ruhusa

**Suluhisho**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Matatizo ya Kupakia Data

**Tatizo**: `FileNotFoundError` wakati wa kupakia faili za CSV

**Suluhisho**:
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

## Matatizo ya Mazingira ya R

### Usakinishaji wa Vifurushi

**Tatizo**: Usakinishaji wa kifurushi unashindwa kutokana na hitilafu za ukusanyaji wa msimbo

**Suluhisho**:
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

**Tatizo**: `tidyverse` haisakinishwi

**Suluhisho**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Matatizo ya RMarkdown

**Tatizo**: RMarkdown haitoi matokeo

**Suluhisho**:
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

## Matatizo ya Programu ya Maswali

### Uundaji na Usakinishaji

**Tatizo**: `npm install` inashindwa

**Suluhisho**:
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

**Tatizo**: Lango 8080 tayari linatumika

**Suluhisho**:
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

### Hitilafu za Uundaji

**Tatizo**: `npm run build` inashindwa

**Suluhisho**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Tatizo**: Hitilafu za ukaguzi wa msimbo zinazuia uundaji

**Suluhisho**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Matatizo ya Data na Njia za Faili

### Matatizo ya Njia

**Tatizo**: Faili za data hazipatikani wakati wa kuendesha notebook

**Suluhisho**:
1. **Endesha notebook kila mara ukiwa kwenye saraka iliyo na notebook hiyo**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Angalia njia za faili zinazohusiana kwenye msimbo**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Tumia njia kamili za faili inapohitajika**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Faili za Data Zilizokosekana

**Tatizo**: Faili za seti ya data hazipo

**Suluhisho**:
1. Angalia kama data inapaswa kuwa kwenye hazina - seti nyingi za data zimejumuishwa
2. Baadhi ya masomo yanaweza kuhitaji kupakua data - angalia README ya somo
3. Hakikisha umepakua mabadiliko ya hivi karibuni:
   ```bash
   git pull origin main
   ```

---

## Ujumbe wa Kawaida wa Makosa

### Hitilafu za Kumbukumbu

**Hitilafu**: `MemoryError` au kernel huacha kufanya kazi wakati wa kuchakata data

**Suluhisho**:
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

### Maonyo ya Kutokufikia Muunganiko

**Onyo**: `ConvergenceWarning: Maximum number of iterations reached`

**Suluhisho**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Matatizo ya Kuchora Grafu

**Tatizo**: Grafu hazionekani kwenye Jupyter

**Suluhisho**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Tatizo**: Grafu za Seaborn zinaonekana tofauti au husababisha hitilafu

**Suluhisho**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Hitilafu za Usimbaji

**Tatizo**: `UnicodeDecodeError` wakati wa kusoma faili

**Suluhisho**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Matatizo ya Utendaji

### Uendeshaji Polepole wa Notebook

**Tatizo**: Notebook zinaendeshwa polepole sana

**Suluhisho**:
1. **Anzisha upya kernel ili kuachilia kumbukumbu**: `Kernel → Restart`
2. **Funga notebook zisizotumika** ili kuachilia rasilimali
3. **Tumia sampuli ndogo za data kwa majaribio**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Changanua utendaji wa msimbo wako** ili kupata sehemu zinazosababisha ucheleweshaji:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Matumizi Makubwa ya Kumbukumbu

**Tatizo**: Mfumo unakaribia kukosa kumbukumbu

**Suluhisho**:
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

## Mazingira na Mipangilio

### Matatizo ya Mazingira Pepe

**Tatizo**: Mazingira pepe hayawashwi

**Suluhisho**:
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

**Tatizo**: Vifurushi vimesakinishwa lakini havipatikani kwenye notebook

**Suluhisho**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Matatizo ya Git

**Tatizo**: Haiwezekani kupakua mabadiliko ya hivi karibuni - migongano ya kuunganisha

**Suluhisho**:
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

### Muunganisho wa VS Code

**Tatizo**: Jupyter notebook hazifunguki kwenye VS Code

**Suluhisho**:
1. Sakinisha kiendelezi cha Python kwenye VS Code
2. Sakinisha kiendelezi cha Jupyter kwenye VS Code
3. Chagua mkalimani sahihi wa Python: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. Anzisha upya VS Code

---

## Rasilimali za Ziada

- **Majadiliano ya Discord**: [Uliza maswali na ushiriki suluhisho kwenye #chaneli ya ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [Moduli za ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Mafunzo ya Video**: [Orodha ya Video za YouTube](https://aka.ms/ml-beginners-videos)
- **Kifuatiliaji cha Masuala**: [Ripoti hitilafu](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Bado Unakumbana na Matatizo?

Ikiwa umejaribu suluhisho zilizo hapo juu na bado unakumbana na matatizo:

1. **Tafuta masuala yaliyopo**: [Masuala ya GitHub](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Angalia majadiliano kwenye Discord**: [Majadiliano ya Discord](https://aka.ms/foundry/discord)
3. **Fungua suala jipya**: Jumuisha:
   - Mfumo wako wa uendeshaji na toleo lake
   - Python/toleo la R
   - Ujumbe wa hitilafu (rekodi kamili ya maelezo ya hitilafu)
   - Hatua za kuzalisha tena tatizo
   - Mambo ambayo tayari umejaribu

Tuko hapa kukusaidia! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->