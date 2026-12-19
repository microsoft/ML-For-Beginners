# مسائل حل کرنے کی رہنما کتاب

یہ رہنما کتاب آپ کو مشین لرننگ فار بیگنرز کے نصاب کے ساتھ کام کرتے وقت پیش آنے والے عام مسائل حل کرنے میں مدد دیتی ہے۔ اگر یہاں آپ کو حل نہ ملے تو براہِ کرم ہمارے [Discord مباحثے](https://aka.ms/foundry/discord) یا [مسئلہ درج کریں](https://github.com/microsoft/ML-For-Beginners/issues).

## فہرستِ مضامین

- [انسٹالیشن کے مسائل](#installation-issues)
- [Jupyter Notebook کے مسائل](#jupyter-notebook-issues)
- [Python پیکیج کے مسائل](#python-package-issues)
- [R ماحول کے مسائل](#r-environment-issues)
- [کوئز ایپلیکیشن کے مسائل](#quiz-application-issues)
- [ڈیٹا اور فائل کے راستوں کے مسائل](#data-and-file-path-issues)
- [عام خرابی کے پیغامات](#common-error-messages)
- [کارکردگی کے مسائل](#performance-issues)
- [ماحول اور ترتیب](#environment-and-configuration)

---

## انسٹالیشن کے مسائل

### Python کی انسٹالیشن

**مسئلہ**: `python: command not found`

**حل**:
1. Python 3.11 یا اس سے نیا ورژن یہاں سے انسٹال کریں: [python.org](https://www.python.org/downloads/)
2. انسٹالیشن کی توثیق کریں: `python --version` یا `python3 --version`
3. macOS پر/Linux پر، آپ کو یہ استعمال کرنا پڑ سکتا ہے: `python3` کے بجائے `python`

**مسئلہ**: Python کے متعدد ورژنز کی وجہ سے تنازعات

**حل**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Jupyter کی انسٹالیشن

**مسئلہ**: `jupyter: command not found`

**حل**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**مسئلہ**: Jupyter براؤزر میں شروع نہیں ہوتا

**حل**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### R کی انسٹالیشن

**مسئلہ**: R کے پیکیجز انسٹال نہیں ہوتے

**حل**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**مسئلہ**: Jupyter میں IRkernel دستیاب نہیں

**حل**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Jupyter Notebook کے مسائل

### کرنل کے مسائل

**مسئلہ**: کرنل بار بار بند یا دوبارہ شروع ہو رہا ہے

**حل**:
1. کرنل دوبارہ شروع کریں: `Kernel → Restart`
2. آؤٹ پٹ صاف کرکے دوبارہ شروع کریں: `Kernel → Restart & Clear Output`
3. میموری کے مسائل دیکھیں (دیکھیں [کارکردگی کے مسائل](#performance-issues))
4. مسئلہ پیدا کرنے والے کوڈ کی شناخت کے لیے سیلز ایک ایک کرکے چلائیں

**مسئلہ**: غلط Python کرنل منتخب کیا گیا ہے

**حل**:
1. موجودہ کرنل دیکھیں: `Kernel → Change Kernel`
2. درست Python ورژن منتخب کریں
3. اگر کرنل موجود نہ ہو تو اسے بنائیں:
```bash
python -m ipykernel install --user --name=ml-env
```

**مسئلہ**: کرنل شروع نہیں ہوگا

**حل**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### نوٹ بک سیل کے مسائل

**مسئلہ**: سیلز چل رہی ہیں مگر آؤٹ پٹ دکھائی نہیں دے رہا

**حل**:
1. دیکھیں کہ آیا سیل ابھی چل رہا ہے (تلاش کریں `[*]` اشارے کو)
2. کرنل دوبارہ شروع کرکے تمام سیلز چلائیں: `Kernel → Restart & Run All`
3. JavaScript کی خرابیوں کے لیے براؤزر کا کنسول دیکھیں (F12)

**مسئلہ**: سیلز نہیں چل رہیں — "Run" پر کلک کرنے پر کوئی ردِعمل نہیں ہوتا

**حل**:
1. دیکھیں کہ آیا Jupyter سرور اب بھی ٹرمینل میں چل رہا ہے
2. براؤزر کا صفحہ تازہ کریں
3. نوٹ بک بند کرکے دوبارہ کھولیں
4. Jupyter سرور دوبارہ شروع کریں

---

## Python پیکیج کے مسائل

### امپورٹ کی خرابیاں

**مسئلہ**: `ModuleNotFoundError: No module named 'sklearn'`

**حل**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**مسئلہ**: `ImportError: cannot import name 'X' from 'sklearn'`

**حل**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### ورژنز کے تنازعات

**مسئلہ**: پیکیج کے ورژن کی عدم مطابقت کی خرابیاں

**حل**:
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

**مسئلہ**: `pip install` اجازت سے متعلق خرابیوں کے ساتھ ناکام ہوتا ہے

**حل**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### ڈیٹا لوڈ کرنے کے مسائل

**مسئلہ**: `FileNotFoundError` CSV فائلیں لوڈ کرتے وقت

**حل**:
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

## R ماحول کے مسائل

### پیکیج کی انسٹالیشن

**مسئلہ**: پیکیج کی انسٹالیشن کمپائلیشن کی خرابیوں کے ساتھ ناکام ہو جاتی ہے

**حل**:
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

**مسئلہ**: `tidyverse` انسٹال نہیں ہوگا

**حل**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### RMarkdown کے مسائل

**مسئلہ**: RMarkdown رینڈر نہیں ہوگا

**حل**:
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

## کوئز ایپلیکیشن کے مسائل

### بلڈ اور انسٹالیشن

**مسئلہ**: `npm install` ناکام ہوتا ہے

**حل**:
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

**مسئلہ**: پورٹ 8080 پہلے سے استعمال میں ہے

**حل**:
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

### بلڈ کی خرابیاں

**مسئلہ**: `npm run build` ناکام ہوتا ہے

**حل**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**مسئلہ**: لِنٹنگ کی خرابیاں بلڈ کو روک رہی ہیں

**حل**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## ڈیٹا اور فائل کے راستوں کے مسائل

### راستوں کے مسائل

**مسئلہ**: نوٹ بکس چلاتے وقت ڈیٹا فائلیں نہیں ملتیں

**حل**:
1. **نوٹ بکس ہمیشہ ان کی متعلقہ ڈائریکٹری سے چلائیں**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **کوڈ میں نسبتی راستے دیکھیں**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **ضرورت پڑنے پر مطلق راستے استعمال کریں**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### ڈیٹا فائلیں غائب ہیں

**مسئلہ**: ڈیٹا سیٹ کی فائلیں غائب ہیں

**حل**:
1. دیکھیں کہ آیا ڈیٹا ریپوزٹری میں ہونا چاہیے — زیادہ تر ڈیٹا سیٹس شامل ہوتے ہیں
2. کچھ اسباق کے لیے ڈیٹا ڈاؤن لوڈ کرنا ضروری ہو سکتا ہے — سبق کی README دیکھیں
3. یقینی بنائیں کہ آپ نے تازہ ترین تبدیلیاں حاصل کر لی ہیں:
   ```bash
   git pull origin main
   ```

---

## عام خرابی کے پیغامات

### میموری کی خرابیاں

**خرابی**: `MemoryError` یا ڈیٹا پر کارروائی کرتے وقت کرنل بند ہو جاتا ہے

**حل**:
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

### کنورجنس سے متعلق انتباہات

**انتباہ**: `ConvergenceWarning: Maximum number of iterations reached`

**حل**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### پلاٹ بنانے کے مسائل

**مسئلہ**: Jupyter میں پلاٹس دکھائی نہیں دیتے

**حل**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**مسئلہ**: Seaborn کے پلاٹس مختلف دکھائی دیتے ہیں یا خرابیاں پیدا کرتے ہیں

**حل**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### یونیکوڈ/انکوڈنگ کی خرابیاں

**مسئلہ**: `UnicodeDecodeError` فائلیں پڑھتے وقت

**حل**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## کارکردگی کے مسائل

### نوٹ بک کی سست رفتار سے تکمیل

**مسئلہ**: نوٹ بکس چلنے میں بہت سست ہیں

**حل**:
1. **میموری خالی کرنے کے لیے کرنل دوبارہ شروع کریں**: `Kernel → Restart`
2. **غیر استعمال شدہ نوٹ بکس بند کریں** وسائل خالی کرنے کے لیے
3. **آزمائش کے لیے ڈیٹا کے چھوٹے نمونے استعمال کریں**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **اپنے کوڈ کی کارکردگی کا تجزیہ کریں** رکاوٹوں کی شناخت کے لیے:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### میموری کا زیادہ استعمال

**مسئلہ**: سسٹم کی میموری ختم ہو رہی ہے

**حل**:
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

## ماحول اور ترتیب

### ورچوئل ماحول کے مسائل

**مسئلہ**: ورچوئل ماحول فعال نہیں ہو رہا

**حل**:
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

**مسئلہ**: پیکیجز انسٹال ہیں مگر نوٹ بک میں نہیں مل رہے

**حل**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git کے مسائل

**مسئلہ**: تازہ ترین تبدیلیاں حاصل نہیں کر سکتے — مرج کے تنازعات

**حل**:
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

### VS Code کا انضمام

**مسئلہ**: Jupyter نوٹ بکس VS Code میں نہیں کھلتیں

**حل**:
1. VS Code میں Python ایکسٹینشن انسٹال کریں
2. VS Code میں Jupyter ایکسٹینشن انسٹال کریں
3. درست Python انٹرپریٹر منتخب کریں: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. VS Code دوبارہ شروع کریں

---

## مزید وسائل

- **Discord مباحثے**: [سوالات پوچھیں اور حل شیئر کریں #ml-for-beginners چینل میں](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [مشین لرننگ فار بیگنرز کے ماڈیولز](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **ویڈیو ٹیوٹوریلز**: [YouTube پلے لسٹ](https://aka.ms/ml-beginners-videos)
- **مسائل کا ٹریکر**: [خرابیوں کی اطلاع دیں](https://github.com/microsoft/ML-For-Beginners/issues)

---

## اب بھی مسائل درپیش ہیں؟

اگر آپ نے اوپر دیے گئے حل آزما لیے ہیں اور پھر بھی مسائل کا سامنا ہے:

1. **موجودہ مسائل تلاش کریں**: [GitHub کے مسائل](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Discord میں مباحثے دیکھیں**: [Discord مباحثے](https://aka.ms/foundry/discord)
3. **نیا مسئلہ درج کریں**: یہ معلومات شامل کریں:
   - آپ کا آپریٹنگ سسٹم اور ورژن
   - Python/R کا ورژن
   - خرابی کا پیغام (مکمل ٹریس بیک)
   - مسئلہ دوبارہ پیدا کرنے کے مراحل
   - آپ نے اب تک کیا کچھ آزمایا ہے

ہم مدد کے لیے موجود ہیں! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ڈس کلیمر**:
یہ دستاویز AI ترجمہ سروس [Co-op Translator](https://github.com/Azure/co-op-translator) کے ذریعے ترجمہ کی گئی ہے۔ جبکہ ہم درستگی کے لیے کوشاں ہیں، براہ کرم اس بات سے آگاہ رہیں کہ خودکار ترجمے میں غلطیاں یا عدم درستیاں ہو سکتی ہیں۔ اصل دستاویز اپنے مادری زبان میں مستند ماخذ سمجھی جائے گی۔ حساس معلومات کے لیے پیشہ ور انسانی ترجمہ کی سفارش کی جاتی ہے۔ اس ترجمے کے استعمال سے پیدا ہونے والی کسی بھی غلط فہمی یا غلط تشریح کی ذمہ داری ہم قبول نہیں کرتے۔
<!-- CO-OP TRANSLATOR DISCLAIMER END -->