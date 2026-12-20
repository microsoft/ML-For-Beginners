# সমস্যা সমাধানের নির্দেশিকা

এই নির্দেশিকাটি Machine Learning for Beginners পাঠ্যক্রম ব্যবহার করার সময় দেখা দেওয়া সাধারণ সমস্যাগুলো সমাধানে সাহায্য করবে। এখানে সমাধান না পেলে, অনুগ্রহ করে আমাদের দেখুন [Discord আলোচনা](https://aka.ms/foundry/discord) অথবা [একটি সমস্যা জানান](https://github.com/microsoft/ML-For-Beginners/issues).

## সূচিপত্র

- [ইনস্টলেশন-সংক্রান্ত সমস্যা](#installation-issues)
- [Jupyter Notebook-সংক্রান্ত সমস্যা](#jupyter-notebook-issues)
- [Python প্যাকেজ-সংক্রান্ত সমস্যা](#python-package-issues)
- [R পরিবেশ-সংক্রান্ত সমস্যা](#r-environment-issues)
- [কুইজ অ্যাপ্লিকেশন-সংক্রান্ত সমস্যা](#quiz-application-issues)
- [ডেটা ও ফাইলের পাথ-সংক্রান্ত সমস্যা](#data-and-file-path-issues)
- [সাধারণ ত্রুটির বার্তা](#common-error-messages)
- [কর্মক্ষমতা-সংক্রান্ত সমস্যা](#performance-issues)
- [পরিবেশ ও কনফিগারেশন](#environment-and-configuration)

---

## ইনস্টলেশন-সংক্রান্ত সমস্যা

### Python ইনস্টলেশন

**সমস্যা**: `python: command not found`

**সমাধান**:
1. এখান থেকে Python 3.11 বা তার পরের সংস্করণ ইনস্টল করুন: [python.org](https://www.python.org/downloads/)
2. ইনস্টলেশন যাচাই করুন: `python --version` অথবা `python3 --version`
3. macOS-এ/Linux-এ আপনাকে `python3` এর বদলে এটি ব্যবহার করতে হতে পারে `python`

**সমস্যা**: Python-এর একাধিক সংস্করণের কারণে দ্বন্দ্ব হচ্ছে

**সমাধান**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Jupyter ইনস্টলেশন

**সমস্যা**: `jupyter: command not found`

**সমাধান**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**সমস্যা**: ব্রাউজারে Jupyter চালু হচ্ছে না

**সমাধান**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### R ইনস্টলেশন

**সমস্যা**: R প্যাকেজ ইনস্টল হচ্ছে না

**সমাধান**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**সমস্যা**: Jupyter-এ IRkernel উপলভ্য নেই

**সমাধান**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Jupyter Notebook-সংক্রান্ত সমস্যা

### কার্নেল-সংক্রান্ত সমস্যা

**সমস্যা**: কার্নেল বারবার বন্ধ হয়ে যাচ্ছে বা পুনরায় চালু হচ্ছে

**সমাধান**:
1. কার্নেল পুনরায় চালু করুন: `Kernel → Restart`
2. আউটপুট মুছে কার্নেল পুনরায় চালু করুন: `Kernel → Restart & Clear Output`
3. মেমরির সমস্যা আছে কি না দেখুন (দেখুন [কর্মক্ষমতা-সংক্রান্ত সমস্যা](#performance-issues))
4. সমস্যাযুক্ত কোড শনাক্ত করতে সেলগুলো এক এক করে চালানোর চেষ্টা করুন

**সমস্যা**: ভুল Python কার্নেল নির্বাচন করা হয়েছে

**সমাধান**:
1. বর্তমান কার্নেল পরীক্ষা করুন: `Kernel → Change Kernel`
2. সঠিক Python সংস্করণ নির্বাচন করুন
3. কার্নেলটি তালিকায় না থাকলে, এটি তৈরি করুন:
```bash
python -m ipykernel install --user --name=ml-env
```

**সমস্যা**: কার্নেল চালু হচ্ছে না

**সমাধান**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Notebook সেলের সমস্যা

**সমস্যা**: সেল চলছে, কিন্তু কোনো আউটপুট দেখা যাচ্ছে না

**সমাধান**:
1. সেলটি এখনও চলছে কি না দেখুন (খুঁজে দেখুন `[*]` সূচক)
2. কার্নেল পুনরায় চালু করে সব সেল চালান: `Kernel → Restart & Run All`
3. JavaScript ত্রুটির জন্য ব্রাউজারের কনসোল পরীক্ষা করুন (F12)

**সমস্যা**: সেল চালানো যাচ্ছে না—"Run"-এ ক্লিক করলে কোনো সাড়া নেই

**সমাধান**:
1. টার্মিনালে Jupyter সার্ভার এখনও চলছে কি না দেখুন
2. ব্রাউজারের পৃষ্ঠা রিফ্রেশ করুন
3. Notebook বন্ধ করে আবার খুলুন
4. Jupyter সার্ভার পুনরায় চালু করুন

---

## Python প্যাকেজ-সংক্রান্ত সমস্যা

### ইমপোর্ট ত্রুটি

**সমস্যা**: `ModuleNotFoundError: No module named 'sklearn'`

**সমাধান**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**সমস্যা**: `ImportError: cannot import name 'X' from 'sklearn'`

**সমাধান**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### সংস্করণের দ্বন্দ্ব

**সমস্যা**: প্যাকেজের সংস্করণ অসামঞ্জস্য-সংক্রান্ত ত্রুটি

**সমাধান**:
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

**সমস্যা**: `pip install` অনুমতি-সংক্রান্ত ত্রুটির কারণে ব্যর্থ হয়

**সমাধান**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### ডেটা লোড-সংক্রান্ত সমস্যা

**সমস্যা**: `FileNotFoundError` CSV ফাইল লোড করার সময়

**সমাধান**:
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

## R পরিবেশ-সংক্রান্ত সমস্যা

### প্যাকেজ ইনস্টলেশন

**সমস্যা**: কম্পাইলেশন ত্রুটির কারণে প্যাকেজ ইনস্টলেশন ব্যর্থ হয়

**সমাধান**:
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

**সমস্যা**: `tidyverse` ইনস্টল হচ্ছে না

**সমাধান**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### RMarkdown-সংক্রান্ত সমস্যা

**সমস্যা**: RMarkdown রেন্ডার হচ্ছে না

**সমাধান**:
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

## কুইজ অ্যাপ্লিকেশন-সংক্রান্ত সমস্যা

### বিল্ড ও ইনস্টলেশন

**সমস্যা**: `npm install` ব্যর্থ হয়

**সমাধান**:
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

**সমস্যা**: 8080 পোর্টটি ইতিমধ্যে ব্যবহৃত হচ্ছে

**সমাধান**:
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

### বিল্ড ত্রুটি

**সমস্যা**: `npm run build` ব্যর্থ হয়

**সমাধান**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**সমস্যা**: লিন্টিং ত্রুটির কারণে বিল্ড হচ্ছে না

**সমাধান**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## ডেটা ও ফাইলের পাথ-সংক্রান্ত সমস্যা

### পাথ-সংক্রান্ত সমস্যা

**সমস্যা**: Notebook চালানোর সময় ডেটা ফাইল খুঁজে পাওয়া যাচ্ছে না

**সমাধান**:
1. **সব সময় Notebook যে ডিরেক্টরিতে আছে, সেখান থেকেই এটি চালান**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **কোডে আপেক্ষিক পাথগুলো পরীক্ষা করুন**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **প্রয়োজনে সম্পূর্ণ পাথ ব্যবহার করুন**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### ডেটা ফাইল অনুপস্থিত

**সমস্যা**: ডেটাসেট ফাইলগুলো অনুপস্থিত

**সমাধান**:
1. ডেটা রিপোজিটরিতে থাকার কথা কি না দেখুন—বেশিরভাগ ডেটাসেট অন্তর্ভুক্ত থাকে
2. কিছু পাঠে ডেটা ডাউনলোড করতে হতে পারে—পাঠের README দেখুন
3. সর্বশেষ পরিবর্তনগুলো এনেছেন কি না নিশ্চিত করুন:
   ```bash
   git pull origin main
   ```

---

## সাধারণ ত্রুটির বার্তা

### মেমরি-সংক্রান্ত ত্রুটি

**ত্রুটি**: `MemoryError` অথবা ডেটা প্রক্রিয়াকরণের সময় কার্নেল বন্ধ হয়ে যায়

**সমাধান**:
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

### কনভার্জেন্স সতর্কতা

**সতর্কতা**: `ConvergenceWarning: Maximum number of iterations reached`

**সমাধান**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### প্লট-সংক্রান্ত সমস্যা

**সমস্যা**: Jupyter-এ প্লট দেখা যাচ্ছে না

**সমাধান**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**সমস্যা**: Seaborn-এর প্লট দেখতে আলাদা লাগছে বা ত্রুটি দেখাচ্ছে

**সমাধান**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### ইউনিকোড/এনকোডিং ত্রুটি

**সমস্যা**: `UnicodeDecodeError` ফাইল পড়ার সময়

**সমাধান**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## কর্মক্ষমতা-সংক্রান্ত সমস্যা

### Notebook ধীরে চলছে

**সমস্যা**: Notebook চালাতে খুব বেশি সময় লাগছে

**সমাধান**:
1. **মেমরি খালি করতে কার্নেল পুনরায় চালু করুন**: `Kernel → Restart`
2. **অব্যবহৃত Notebook বন্ধ করুন** সম্পদ খালি করতে
3. **পরীক্ষার জন্য ছোট ডেটা নমুনা ব্যবহার করুন**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **আপনার কোডের কার্যক্ষমতা বিশ্লেষণ করুন** ধীরগতির অংশগুলো খুঁজে পেতে:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### মেমরির ব্যবহার বেশি

**সমস্যা**: সিস্টেমের মেমরি ফুরিয়ে যাচ্ছে

**সমাধান**:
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

## পরিবেশ ও কনফিগারেশন

### ভার্চুয়াল এনভায়রনমেন্ট-সংক্রান্ত সমস্যা

**সমস্যা**: ভার্চুয়াল এনভায়রনমেন্ট সক্রিয় হচ্ছে না

**সমাধান**:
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

**সমস্যা**: প্যাকেজ ইনস্টল করা হয়েছে, কিন্তু Notebook-এ পাওয়া যাচ্ছে না

**সমাধান**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git-সংক্রান্ত সমস্যা

**সমস্যা**: সর্বশেষ পরিবর্তন আনতে পারছেন না—মার্জ দ্বন্দ্ব হচ্ছে

**সমাধান**:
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

### VS Code ইন্টিগ্রেশন

**সমস্যা**: VS Code-এ Jupyter Notebook খুলছে না

**সমাধান**:
1. VS Code-এ Python এক্সটেনশন ইনস্টল করুন
2. VS Code-এ Jupyter এক্সটেনশন ইনস্টল করুন
3. সঠিক Python ইন্টারপ্রেটার নির্বাচন করুন: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. VS Code পুনরায় চালু করুন

---

## অতিরিক্ত সহায়ক তথ্য

- **Discord আলোচনা**: [এখানে প্রশ্ন করুন এবং সমাধান শেয়ার করুন #ml-for-beginners চ্যানেলে](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [ML for Beginners-এর মডিউল](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **ভিডিও টিউটোরিয়াল**: [YouTube প্লেলিস্ট](https://aka.ms/ml-beginners-videos)
- **সমস্যা ট্র্যাকিং**: [বাগ জানান](https://github.com/microsoft/ML-For-Beginners/issues)

---

## এখনও সমস্যা হচ্ছে?

উপরের সমাধানগুলো চেষ্টা করার পরও যদি সমস্যা থেকে যায়:

1. **আগে থেকে থাকা সমস্যাগুলো খুঁজুন**: [GitHub সমস্যা](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Discord-এ আলোচনা দেখুন**: [Discord আলোচনা](https://aka.ms/foundry/discord)
3. **নতুন সমস্যা জানান**: যা যা অন্তর্ভুক্ত করবেন:
   - আপনার অপারেটিং সিস্টেম ও সংস্করণ
   - Python/R-এর সংস্করণ
   - ত্রুটির বার্তা (সম্পূর্ণ ট্রেসব্যাক)
   - সমস্যাটি আবার ঘটানোর ধাপগুলো
   - আপনি ইতিমধ্যে যা যা চেষ্টা করেছেন

আমরা সাহায্য করতে প্রস্তুত! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**অস্বীকৃতি**:
এই নথিটি AI অনুবাদ পরিষেবা [Co-op Translator](https://github.com/Azure/co-op-translator) ব্যবহার করে অনূদিত হয়েছে। যদিও আমরা শুদ্ধতার জন্য চেষ্টা করি, অনুগ্রহ করে মনে রাখবেন যে স্বয়ংক্রিয় অনুবাদে ত্রুটি বা অসঙ্গতি থাকতে পারে। মূল নথিটি তার স্বভাষায় কর্তৃত্বপূর্ণ উৎস হিসেবে বিবেচিত হওয়া উচিত। গুরুত্বপূর্ণ তথ্যের জন্য পেশাদার মানব অনুবাদ সুপারিশ করা হয়। এই অনুবাদের ব্যবহারে প্রয়োজনীয় ভুল বোঝাবুঝি বা ভুল ব্যাখ্যার জন্য আমরা দায়বদ্ধ নই।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->