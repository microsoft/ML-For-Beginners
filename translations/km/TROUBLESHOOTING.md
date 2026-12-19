# មគ្គុទ្ទេសក៍ដោះស្រាយបញ្ហា

មគ្គុទ្ទេសក៍នេះជួយអ្នកដោះស្រាយបញ្ហាទូទៅ នៅពេលប្រើកម្មវិធីសិក្សា Machine Learning for Beginners។ ប្រសិនបើអ្នករកមិនឃើញដំណោះស្រាយនៅទីនេះទេ សូមពិនិត្យមើល [ការពិភាក្សានៅ Discord](https://aka.ms/foundry/discord) ឬ [បើកបញ្ហាថ្មី](https://github.com/microsoft/ML-For-Beginners/issues).

## មាតិកា

- [បញ្ហាក្នុងការដំឡើង](#installation-issues)
- [បញ្ហា Jupyter Notebook](#jupyter-notebook-issues)
- [បញ្ហាកញ្ចប់ Python](#python-package-issues)
- [បញ្ហាបរិស្ថាន R](#r-environment-issues)
- [បញ្ហាកម្មវិធីសំណួរ](#quiz-application-issues)
- [បញ្ហាទិន្នន័យ និងផ្លូវឯកសារ](#data-and-file-path-issues)
- [សារកំហុសទូទៅ](#common-error-messages)
- [បញ្ហាដំណើរការ](#performance-issues)
- [បរិស្ថាន និងការកំណត់រចនាសម្ព័ន្ធ](#environment-and-configuration)

---

## បញ្ហាក្នុងការដំឡើង

### ការដំឡើង Python

**បញ្ហា**: `python: command not found`

**ដំណោះស្រាយ**:
1. ដំឡើង Python 3.11 ឬថ្មីជាងនេះពី [python.org](https://www.python.org/downloads/)
2. ផ្ទៀងផ្ទាត់ការដំឡើង៖ `python --version` ឬ `python3 --version`
3. នៅលើ macOS/Linux អ្នកប្រហែលជាត្រូវប្រើ `python3` ជំនួសឱ្យ `python`

**បញ្ហា**: Python ច្រើនកំណែបង្កជម្លោះគ្នា

**ដំណោះស្រាយ**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### ការដំឡើង Jupyter

**បញ្ហា**: `jupyter: command not found`

**ដំណោះស្រាយ**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**បញ្ហា**: Jupyter មិនបើកដំណើរការក្នុងកម្មវិធីរុករកទេ

**ដំណោះស្រាយ**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### ការដំឡើង R

**បញ្ហា**: មិនអាចដំឡើងកញ្ចប់ R បាន

**ដំណោះស្រាយ**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**បញ្ហា**: IRkernel មិនមាននៅក្នុង Jupyter

**ដំណោះស្រាយ**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## បញ្ហា Jupyter Notebook

### បញ្ហា Kernel

**បញ្ហា**: Kernel បន្តឈប់ដំណើរការ ឬចាប់ផ្ដើមឡើងវិញ

**ដំណោះស្រាយ**:
1. ចាប់ផ្ដើម kernel ឡើងវិញ៖ `Kernel → Restart`
2. សម្អាតលទ្ធផល ហើយចាប់ផ្ដើមឡើងវិញ៖ `Kernel → Restart & Clear Output`
3. ពិនិត្យមើលបញ្ហាអង្គចងចាំ (មើល [បញ្ហាដំណើរការ](#performance-issues))
4. សាកល្បងដំណើរការក្រឡានីមួយៗ ដើម្បីកំណត់អត្តសញ្ញាណកូដដែលបង្កបញ្ហា

**បញ្ហា**: បានជ្រើសរើស Python kernel មិនត្រឹមត្រូវ

**ដំណោះស្រាយ**:
1. ពិនិត្យ kernel បច្ចុប្បន្ន៖ `Kernel → Change Kernel`
2. ជ្រើសរើសកំណែ Python ត្រឹមត្រូវ
3. ប្រសិនបើ kernel បាត់ សូមបង្កើតវា៖
```bash
python -m ipykernel install --user --name=ml-env
```

**បញ្ហា**: Kernel មិនអាចចាប់ផ្ដើមបាន

**ដំណោះស្រាយ**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### បញ្ហាក្រឡា Notebook

**បញ្ហា**: ក្រឡាកំពុងដំណើរការ ប៉ុន្តែមិនបង្ហាញលទ្ធផល

**ដំណោះស្រាយ**:
1. ពិនិត្យថាតើក្រឡានៅតែកំពុងដំណើរការឬអត់ (រកមើល `[*]` សូចនាករ)
2. ចាប់ផ្ដើម kernel ឡើងវិញ ហើយដំណើរការក្រឡាទាំងអស់៖ `Kernel → Restart & Run All`
3. ពិនិត្យកុងសូលកម្មវិធីរុករករកកំហុស JavaScript (F12)

**បញ្ហា**: មិនអាចដំណើរការក្រឡាបានទេ — គ្មានការឆ្លើយតបនៅពេលចុច "Run"

**ដំណោះស្រាយ**:
1. ពិនិត្យថាតើម៉ាស៊ីនមេ Jupyter នៅតែដំណើរការក្នុង terminal ឬអត់
2. ផ្ទុកទំព័រកម្មវិធីរុករកឡើងវិញ
3. បិទ ហើយបើក notebook ឡើងវិញ
4. ចាប់ផ្ដើមម៉ាស៊ីនមេ Jupyter ឡើងវិញ

---

## បញ្ហាកញ្ចប់ Python

### បញ្ហា Import

**បញ្ហា**: `ModuleNotFoundError: No module named 'sklearn'`

**ដំណោះស្រាយ**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**បញ្ហា**: `ImportError: cannot import name 'X' from 'sklearn'`

**ដំណោះស្រាយ**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### ជម្លោះកំណែ

**បញ្ហា**: កំហុសភាពមិនឆបគ្នានៃកំណែកញ្ចប់

**ដំណោះស្រាយ**:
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

**បញ្ហា**: `pip install` បរាជ័យដោយសារកំហុសសិទ្ធិប្រើប្រាស់

**ដំណោះស្រាយ**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### បញ្ហាការផ្ទុកទិន្នន័យ

**បញ្ហា**: `FileNotFoundError` នៅពេលផ្ទុកឯកសារ CSV

**ដំណោះស្រាយ**:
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

## បញ្ហាបរិស្ថាន R

### ការដំឡើងកញ្ចប់

**បញ្ហា**: ការដំឡើងកញ្ចប់បរាជ័យ ដោយមានកំហុសក្នុងការចងក្រង

**ដំណោះស្រាយ**:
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

**បញ្ហា**: `tidyverse` មិនអាចដំឡើងបាន

**ដំណោះស្រាយ**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### បញ្ហា RMarkdown

**បញ្ហា**: RMarkdown មិនអាចបង្ហាញលទ្ធផលបាន

**ដំណោះស្រាយ**:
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

## បញ្ហាកម្មវិធីសំណួរ

### ការបង្កើត និងការដំឡើង

**បញ្ហា**: `npm install` បរាជ័យ

**ដំណោះស្រាយ**:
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

**បញ្ហា**: Port 8080 កំពុងត្រូវបានប្រើរួចហើយ

**ដំណោះស្រាយ**:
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

### កំហុសក្នុងការបង្កើត

**បញ្ហា**: `npm run build` បរាជ័យ

**ដំណោះស្រាយ**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**បញ្ហា**: កំហុស Linting រារាំងការបង្កើត

**ដំណោះស្រាយ**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## បញ្ហាទិន្នន័យ និងផ្លូវឯកសារ

### បញ្ហាផ្លូវឯកសារ

**បញ្ហា**: រកមិនឃើញឯកសារទិន្នន័យនៅពេលដំណើរការ notebook

**ដំណោះស្រាយ**:
1. **ដំណើរការ notebook ពីថតដែលផ្ទុកវាជានិច្ច**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **ពិនិត្យផ្លូវឯកសារទាក់ទងនៅក្នុងកូដ**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **ប្រើផ្លូវឯកសារដាច់ខាត ប្រសិនបើចាំបាច់**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### បាត់ឯកសារទិន្នន័យ

**បញ្ហា**: បាត់ឯកសារសំណុំទិន្នន័យ

**ដំណោះស្រាយ**:
1. ពិនិត្យថាតើទិន្នន័យគួរតែមាននៅក្នុងឃ្លាំងឬអត់ — សំណុំទិន្នន័យភាគច្រើនត្រូវបានដាក់បញ្ចូលរួចហើយ
2. មេរៀនខ្លះអាចតម្រូវឱ្យទាញយកទិន្នន័យ — ពិនិត្យ README របស់មេរៀន
3. ត្រូវប្រាកដថាអ្នកបានទាញយកការផ្លាស់ប្ដូរថ្មីបំផុត៖
   ```bash
   git pull origin main
   ```

---

## សារកំហុសទូទៅ

### កំហុសអង្គចងចាំ

**កំហុស**: `MemoryError` ឬ kernel ឈប់ដំណើរការនៅពេលកំពុងដំណើរការទិន្នន័យ

**ដំណោះស្រាយ**:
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

### ការព្រមានអំពីការសម្របសម្រួល

**ការព្រមាន**: `ConvergenceWarning: Maximum number of iterations reached`

**ដំណោះស្រាយ**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### បញ្ហាការគូសក្រាហ្វ

**បញ្ហា**: ក្រាហ្វមិនបង្ហាញនៅក្នុង Jupyter

**ដំណោះស្រាយ**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**បញ្ហា**: ក្រាហ្វ Seaborn មើលទៅខុសគ្នា ឬបង្ហាញកំហុស

**ដំណោះស្រាយ**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### យូនីកូដ/កំហុសការអ៊ិនកូដ

**បញ្ហា**: `UnicodeDecodeError` នៅពេលអានឯកសារ

**ដំណោះស្រាយ**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## បញ្ហាដំណើរការ

### ការដំណើរការ Notebook យឺត

**បញ្ហា**: Notebook ដំណើរការយឺតខ្លាំង

**ដំណោះស្រាយ**:
1. **ចាប់ផ្ដើម kernel ឡើងវិញ ដើម្បីបញ្ចេញអង្គចងចាំ**: `Kernel → Restart`
2. **បិទ notebook ដែលមិនប្រើ** ដើម្បីបញ្ចេញធនធាន
3. **ប្រើសំណាកទិន្នន័យតូចជាងមុនសម្រាប់ការសាកល្បង**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **វិភាគដំណើរការកូដរបស់អ្នក** ដើម្បីរកចំណុចរាំងស្ទះ៖
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### ការប្រើប្រាស់អង្គចងចាំខ្ពស់

**បញ្ហា**: ប្រព័ន្ធកំពុងអស់អង្គចងចាំ

**ដំណោះស្រាយ**:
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

## បរិស្ថាន និងការកំណត់រចនាសម្ព័ន្ធ

### បញ្ហាបរិស្ថាននិម្មិត

**បញ្ហា**: មិនអាចធ្វើឱ្យបរិស្ថាននិម្មិតសកម្មបាន

**ដំណោះស្រាយ**:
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

**បញ្ហា**: បានដំឡើងកញ្ចប់ហើយ ប៉ុន្តែមិនឃើញនៅក្នុង notebook

**ដំណោះស្រាយ**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### បញ្ហា Git

**បញ្ហា**: មិនអាចទាញយកការផ្លាស់ប្ដូរថ្មីបំផុតបាន — មានជម្លោះពេលបញ្ចូលបញ្ចូលគ្នា

**ដំណោះស្រាយ**:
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

### ការរួមបញ្ចូលជាមួយ VS Code

**បញ្ហា**: មិនអាចបើក Jupyter notebook នៅក្នុង VS Code បាន

**ដំណោះស្រាយ**:
1. ដំឡើងផ្នែកបន្ថែម Python នៅក្នុង VS Code
2. ដំឡើងផ្នែកបន្ថែម Jupyter នៅក្នុង VS Code
3. ជ្រើសរើសកម្មវិធីបកស្រាយ Python ត្រឹមត្រូវ៖ `Ctrl+Shift+P` → "Python: Select Interpreter"
4. ចាប់ផ្ដើម VS Code ឡើងវិញ

---

## ធនធានបន្ថែម

- **ការពិភាក្សានៅ Discord**: [សួរសំណួរ និងចែករំលែកដំណោះស្រាយនៅក្នុងឆានែល #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [ម៉ូឌុល ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **វីដេអូបង្រៀន**: [បញ្ជីចាក់ YouTube](https://aka.ms/ml-beginners-videos)
- **កម្មវិធីតាមដានបញ្ហា**: [រាយការណ៍កំហុស](https://github.com/microsoft/ML-For-Beginners/issues)

---

## នៅតែមានបញ្ហាមែនទេ?

ប្រសិនបើអ្នកបានសាកល្បងដំណោះស្រាយខាងលើហើយ ប៉ុន្តែនៅតែជួបបញ្ហា៖

1. **ស្វែងរកបញ្ហាដែលមានស្រាប់**: [បញ្ហា GitHub](https://github.com/microsoft/ML-For-Beginners/issues)
2. **ពិនិត្យមើលការពិភាក្សានៅ Discord**: [ការពិភាក្សានៅ Discord](https://aka.ms/foundry/discord)
3. **បើកបញ្ហាថ្មី**: រួមបញ្ចូលព័ត៌មាន៖
   - ប្រព័ន្ធប្រតិបត្តិការ និងកំណែរបស់អ្នក
   - កំណែ Python/កំណែ R
   - សារកំហុស (ដានការហៅពេញលេញ)
   - ជំហានដើម្បីបង្កើតបញ្ហាឡើងវិញ
   - អ្វីៗដែលអ្នកបានសាកល្បងរួចហើយ

យើងនៅទីនេះដើម្បីជួយអ្នក! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ការបដិសេធ**:
ឯកសារនេះត្រូវបានបម្លែងភាសា ដោយប្រើសេវាបម្លែងភាសា AI [Co-op Translator](https://github.com/Azure/co-op-translator)។ ទោះយើងខ្ញុំមានក្តីប្រាថ្នាឱ្យបានច្បាស់លាស់ តែសូមយល់ដឹងថាការបម្លែងដោយស្វ័យប្រវត្តិក៏អាចមានកំហុសឬភាពមិនត្រឹមត្រូវ។ ឯកសារដើមជាភាសាទីតាំងគួរត្រូវបានគេប្រើជាប្រភពច្បាស់លាស់។ សម្រាប់ព័ត៌មានសំខាន់ៗ សូមណែនាំឱ្យប្រើប្រាស់ការប្រែដោយមនុស្សជំនាញ។ យើងខ្ញុំមិនទទួលខុសត្រូវចំពោះការយល់ច្រឡំ ឬការបកស្រាយខុសបន្ទាប់ពីការប្រើប្រាស់ការបម្លែងនេះនោះទេ។
<!-- CO-OP TRANSLATOR DISCLAIMER END -->