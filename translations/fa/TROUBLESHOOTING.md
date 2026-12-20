# راهنمای عیب‌یابی

این راهنما به شما کمک می‌کند مشکلات رایج هنگام کار با برنامهٔ درسی یادگیری ماشین برای مبتدیان را حل کنید. اگر راه‌حلی را اینجا پیدا نکردید، لطفاً [گفت‌وگوهای Discord](https://aka.ms/foundry/discord) یا [یک issue باز کنید](https://github.com/microsoft/ML-For-Beginners/issues).

## فهرست مطالب

- [مشکلات نصب](#installation-issues)
- [مشکلات Jupyter Notebook](#jupyter-notebook-issues)
- [مشکلات بسته‌های Python](#python-package-issues)
- [مشکلات محیط R](#r-environment-issues)
- [مشکلات برنامهٔ آزمون](#quiz-application-issues)
- [مشکلات داده‌ها و مسیر فایل‌ها](#data-and-file-path-issues)
- [پیام‌های خطای رایج](#common-error-messages)
- [مشکلات عملکرد](#performance-issues)
- [محیط و پیکربندی](#environment-and-configuration)

---

## مشکلات نصب

### نصب Python

**مشکل**: `python: command not found`

**راه‌حل**:
1. Python 3.11 یا نسخهٔ بالاتر را از [python.org](https://www.python.org/downloads/)
2. نصب را بررسی کنید: `python --version` یا `python3 --version`
3. در macOS/در Linux، ممکن است لازم باشد از `python3` به‌جای `python`

**مشکل**: تداخل ناشی از چند نسخهٔ Python

**راه‌حل**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### نصب Jupyter

**مشکل**: `jupyter: command not found`

**راه‌حل**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**مشکل**: Jupyter در مرورگر اجرا نمی‌شود

**راه‌حل**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### نصب R

**مشکل**: بسته‌های R نصب نمی‌شوند

**راه‌حل**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**مشکل**: IRkernel در Jupyter در دسترس نیست

**راه‌حل**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## مشکلات Jupyter Notebook

### مشکلات کرنل

**مشکل**: کرنل پیوسته از کار می‌افتد یا دوباره راه‌اندازی می‌شود

**راه‌حل**:
1. کرنل را راه‌اندازی مجدد کنید: `Kernel → Restart`
2. خروجی را پاک کنید و دوباره راه‌اندازی کنید: `Kernel → Restart & Clear Output`
3. مشکلات حافظه را بررسی کنید (نگاه کنید به [مشکلات عملکرد](#performance-issues))
4. سلول‌ها را یکی‌یکی اجرا کنید تا کد مشکل‌ساز را پیدا کنید

**مشکل**: کرنل Python اشتباه انتخاب شده است

**راه‌حل**:
1. کرنل فعلی را بررسی کنید: `Kernel → Change Kernel`
2. نسخهٔ درست Python را انتخاب کنید
3. اگر کرنل وجود ندارد، آن را ایجاد کنید:
```bash
python -m ipykernel install --user --name=ml-env
```

**مشکل**: کرنل شروع به کار نمی‌کند

**راه‌حل**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### مشکلات سلول‌های Notebook

**مشکل**: سلول‌ها اجرا می‌شوند اما خروجی نمایش داده نمی‌شود

**راه‌حل**:
1. بررسی کنید که آیا سلول هنوز در حال اجراست (به دنبال `[*]` نشانگر بگردید)
2. کرنل را دوباره راه‌اندازی کنید و همهٔ سلول‌ها را اجرا کنید: `Kernel → Restart & Run All`
3. کنسول مرورگر را برای خطاهای JavaScript بررسی کنید (F12)

**مشکل**: نمی‌توان سلول‌ها را اجرا کرد؛ با کلیک روی «اجرا» پاسخی دریافت نمی‌شود

**راه‌حل**:
1. بررسی کنید که سرور Jupyter هنوز در ترمینال در حال اجرا باشد
2. صفحهٔ مرورگر را تازه‌سازی کنید
3. Notebook را ببندید و دوباره باز کنید
4. سرور Jupyter را دوباره راه‌اندازی کنید

---

## مشکلات بسته‌های Python

### خطاهای Import

**مشکل**: `ModuleNotFoundError: No module named 'sklearn'`

**راه‌حل**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**مشکل**: `ImportError: cannot import name 'X' from 'sklearn'`

**راه‌حل**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### ناسازگاری نسخه‌ها

**مشکل**: خطاهای ناسازگاری نسخهٔ بسته‌ها

**راه‌حل**:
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

**مشکل**: `pip install` به‌دلیل خطاهای مجوز اجرا نمی‌شود

**راه‌حل**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### مشکلات بارگذاری داده‌ها

**مشکل**: `FileNotFoundError` هنگام بارگذاری فایل‌های CSV

**راه‌حل**:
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

## مشکلات محیط R

### نصب بسته‌ها

**مشکل**: نصب بسته به‌دلیل خطاهای کامپایل ناموفق است

**راه‌حل**:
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

**مشکل**: `tidyverse` نصب نمی‌شود

**راه‌حل**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### مشکلات RMarkdown

**مشکل**: RMarkdown خروجی نمی‌سازد

**راه‌حل**:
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

## مشکلات برنامهٔ آزمون

### ساخت و نصب

**مشکل**: `npm install` اجرا نمی‌شود

**راه‌حل**:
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

**مشکل**: درگاه 8080 از قبل در حال استفاده است

**راه‌حل**:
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

### خطاهای ساخت

**مشکل**: `npm run build` اجرا نمی‌شود

**راه‌حل**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**مشکل**: خطاهای Lint مانع ساخت می‌شوند

**راه‌حل**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## مشکلات داده‌ها و مسیر فایل‌ها

### مشکلات مسیر

**مشکل**: هنگام اجرای Notebookها فایل‌های داده پیدا نمی‌شوند

**راه‌حل**:
1. **همیشه Notebookها را از پوشه‌ای که در آن قرار دارند اجرا کنید**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **مسیرهای نسبی را در کد بررسی کنید**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **در صورت نیاز از مسیرهای مطلق استفاده کنید**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### فایل‌های دادهٔ مفقود

**مشکل**: فایل‌های مجموعه‌داده وجود ندارند

**راه‌حل**:
1. بررسی کنید که آیا داده‌ها باید در مخزن باشند؛ بیشتر مجموعه‌داده‌ها موجودند
2. برای بعضی درس‌ها ممکن است لازم باشد داده‌ها را دانلود کنید؛ README درس را بررسی کنید
3. مطمئن شوید آخرین تغییرات را دریافت کرده‌اید:
   ```bash
   git pull origin main
   ```

---

## پیام‌های خطای رایج

### خطاهای حافظه

**خطا**: `MemoryError` یا هنگام پردازش داده‌ها کرنل از کار می‌افتد

**راه‌حل**:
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

### هشدارهای همگرایی

**هشدار**: `ConvergenceWarning: Maximum number of iterations reached`

**راه‌حل**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### مشکلات ترسیم نمودار

**مشکل**: نمودارها در Jupyter نمایش داده نمی‌شوند

**راه‌حل**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**مشکل**: نمودارهای Seaborn متفاوت به نظر می‌رسند یا خطا می‌دهند

**راه‌حل**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/خطاهای کدگذاری

**مشکل**: `UnicodeDecodeError` هنگام خواندن فایل‌ها

**راه‌حل**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## مشکلات عملکرد

### اجرای کند Notebook

**مشکل**: اجرای Notebookها بسیار کند است

**راه‌حل**:
1. **برای آزاد کردن حافظه، کرنل را دوباره راه‌اندازی کنید**: `Kernel → Restart`
2. **Notebookهای بلااستفاده را ببندید** تا منابع آزاد شوند
3. **برای آزمایش از نمونه‌های کوچک‌تر داده استفاده کنید**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **عملکرد کدتان را ارزیابی کنید** تا گلوگاه‌ها را پیدا کنید:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### استفادهٔ زیاد از حافظه

**مشکل**: حافظهٔ سیستم رو به اتمام است

**راه‌حل**:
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

## محیط و پیکربندی

### مشکلات محیط مجازی

**مشکل**: محیط مجازی فعال نمی‌شود

**راه‌حل**:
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

**مشکل**: بسته‌ها نصب شده‌اند اما در Notebook پیدا نمی‌شوند

**راه‌حل**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### مشکلات Git

**مشکل**: نمی‌توان آخرین تغییرات را دریافت کرد؛ تداخل‌های ادغام وجود دارد

**راه‌حل**:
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

### یکپارچه‌سازی با VS Code

**مشکل**: Jupyter Notebookها در VS Code باز نمی‌شوند

**راه‌حل**:
1. افزونهٔ Python را در VS Code نصب کنید
2. افزونهٔ Jupyter را در VS Code نصب کنید
3. مفسر درست Python را انتخاب کنید: `Ctrl+Shift+P` → «Python: Select Interpreter»
4. VS Code را دوباره راه‌اندازی کنید

---

## منابع تکمیلی

- **گفت‌وگوهای Discord**: [در کانال #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [ماژول‌های یادگیری ماشین برای مبتدیان](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **آموزش‌های ویدیویی**: [فهرست پخش YouTube](https://aka.ms/ml-beginners-videos)
- **سامانهٔ پیگیری issueها**: [گزارش اشکال](https://github.com/microsoft/ML-For-Beginners/issues)

---

## هنوز مشکل دارید؟

اگر راه‌حل‌های بالا را امتحان کرده‌اید و همچنان با مشکل روبه‌رو هستید:

1. **issueهای موجود را جست‌وجو کنید**: [Issueهای GitHub](https://github.com/microsoft/ML-For-Beginners/issues)
2. **گفت‌وگوهای Discord را بررسی کنید**: [گفت‌وگوهای Discord](https://aka.ms/foundry/discord)
3. **یک issue جدید باز کنید**: این موارد را ذکر کنید:
   - سیستم‌عامل و نسخهٔ آن
   - نسخهٔ Python/نسخهٔ R
   - پیام خطا (ردیابی کامل پشتهٔ خطا)
   - مراحل بازتولید مشکل
   - کارهایی که تاکنون امتحان کرده‌اید

ما برای کمک به شما اینجا هستیم! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**سلب مسئولیت**:
این سند با استفاده از سرویس ترجمه هوش مصنوعی [Co-op Translator](https://github.com/Azure/co-op-translator) ترجمه شده است. در حالی که ما در تلاش برای دقت هستیم، لطفاً توجه داشته باشید که ترجمه‌های خودکار ممکن است شامل خطاها یا نادرستی‌هایی باشند. سند اصلی به زبان مادری خود باید به عنوان منبع معتبر در نظر گرفته شود. برای اطلاعات حیاتی، ترجمه حرفه‌ای انسانی توصیه می‌شود. ما در قبال هرگونه سوء تفاهم یا برداشت نادرست ناشی از استفاده از این ترجمه مسئولیتی نداریم.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->