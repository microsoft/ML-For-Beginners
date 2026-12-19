# دليل استكشاف الأخطاء وإصلاحها

يساعدك هذا الدليل على حل المشكلات الشائعة عند استخدام منهج تعلّم الآلة للمبتدئين. إذا لم تجد حلاً هنا، يُرجى الاطلاع على [مناقشات Discord](https://aka.ms/foundry/discord) أو [الإبلاغ عن مشكلة](https://github.com/microsoft/ML-For-Beginners/issues).

## جدول المحتويات

- [مشكلات التثبيت](#installation-issues)
- [مشكلات دفاتر Jupyter](#jupyter-notebook-issues)
- [مشكلات حزم Python](#python-package-issues)
- [مشكلات بيئة R](#r-environment-issues)
- [مشكلات تطبيق الاختبارات](#quiz-application-issues)
- [مشكلات البيانات ومسارات الملفات](#data-and-file-path-issues)
- [رسائل الخطأ الشائعة](#common-error-messages)
- [مشكلات الأداء](#performance-issues)
- [البيئة والإعدادات](#environment-and-configuration)

---

## مشكلات التثبيت

### تثبيت Python

**المشكلة**: `python: command not found`

**الحل**:
1. ثبّت Python 3.11 أو إصدارًا أحدث من [python.org](https://www.python.org/downloads/)
2. تحقق من التثبيت: `python --version` أو `python3 --version`
3. على macOS/Linux، قد تحتاج إلى استخدام `python3` بدلاً من `python`

**المشكلة**: تسبب إصدارات Python المتعددة تعارضات

**الحل**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### تثبيت Jupyter

**المشكلة**: `jupyter: command not found`

**الحل**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**المشكلة**: لا يفتح Jupyter في المتصفح

**الحل**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### تثبيت R

**المشكلة**: تعذّر تثبيت حزم R

**الحل**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**المشكلة**: لا يتوفر IRkernel في Jupyter

**الحل**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## مشكلات دفاتر Jupyter

### مشكلات النواة

**المشكلة**: تتوقف النواة باستمرار أو يُعاد تشغيلها

**الحل**:
1. أعِد تشغيل النواة: `Kernel → Restart`
2. امسح المخرجات وأعِد التشغيل: `Kernel → Restart & Clear Output`
3. تحقق من مشكلات الذاكرة (راجع [مشكلات الأداء](#performance-issues))
4. جرّب تشغيل الخلايا كلًّا على حدة لتحديد الشيفرة البرمجية المسببة للمشكلة

**المشكلة**: تم تحديد نواة Python غير صحيحة

**الحل**:
1. تحقق من النواة الحالية: `Kernel → Change Kernel`
2. حدد إصدار Python الصحيح
3. إذا كانت النواة غير موجودة، فأنشئها:
```bash
python -m ipykernel install --user --name=ml-env
```

**المشكلة**: لا تبدأ النواة

**الحل**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### مشكلات خلايا دفتر الملاحظات

**المشكلة**: تعمل الخلايا، لكن لا تظهر لها مخرجات

**الحل**:
1. تحقق مما إذا كانت الخلية لا تزال قيد التشغيل (ابحث عن `[*]` المؤشر)
2. أعِد تشغيل النواة وشغّل جميع الخلايا: `Kernel → Restart & Run All`
3. تحقق من وحدة تحكم المتصفح بحثًا عن أخطاء JavaScript (F12)

**المشكلة**: تعذّر تشغيل الخلايا — لا توجد استجابة عند النقر على «تشغيل»

**الحل**:
1. تحقق مما إذا كان خادم Jupyter لا يزال قيد التشغيل في الطرفية
2. حدّث صفحة المتصفح
3. أغلق دفتر الملاحظات وأعِد فتحه
4. أعِد تشغيل خادم Jupyter

---

## مشكلات حزم Python

### أخطاء الاستيراد

**المشكلة**: `ModuleNotFoundError: No module named 'sklearn'`

**الحل**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**المشكلة**: `ImportError: cannot import name 'X' from 'sklearn'`

**الحل**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### تعارضات الإصدارات

**المشكلة**: أخطاء عدم التوافق بين إصدارات الحزم

**الحل**:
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

**المشكلة**: `pip install` يفشل بسبب أخطاء الأذونات

**الحل**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### مشكلات تحميل البيانات

**المشكلة**: `FileNotFoundError` عند تحميل ملفات CSV

**الحل**:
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

## مشكلات بيئة R

### تثبيت الحزم

**المشكلة**: يفشل تثبيت الحزم بسبب أخطاء التجميع

**الحل**:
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

**المشكلة**: `tidyverse` يتعذّر تثبيته

**الحل**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### مشكلات RMarkdown

**المشكلة**: يتعذّر عرض RMarkdown

**الحل**:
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

## مشكلات تطبيق الاختبارات

### الإنشاء والتثبيت

**المشكلة**: `npm install` يفشل

**الحل**:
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

**المشكلة**: المنفذ 8080 قيد الاستخدام بالفعل

**الحل**:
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

### أخطاء الإنشاء

**المشكلة**: `npm run build` يفشل

**الحل**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**المشكلة**: تمنع أخطاء التدقيق البرمجي عملية الإنشاء

**الحل**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## مشكلات البيانات ومسارات الملفات

### مشكلات المسارات

**المشكلة**: لم يُعثر على ملفات البيانات عند تشغيل دفاتر الملاحظات

**الحل**:
1. **شغّل دفاتر الملاحظات دائمًا من الدليل الذي يحتويها**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **تحقق من المسارات النسبية في الشيفرة البرمجية**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **استخدم المسارات المطلقة عند الحاجة**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### ملفات بيانات مفقودة

**المشكلة**: ملفات مجموعة البيانات مفقودة

**الحل**:
1. تحقق مما إذا كان ينبغي أن تكون البيانات في المستودع — فمعظم مجموعات البيانات مضمنة فيه
2. قد تتطلب بعض الدروس تنزيل البيانات — راجع ملف README الخاص بالدرس
3. تأكد من سحب أحدث التغييرات:
   ```bash
   git pull origin main
   ```

---

## رسائل الخطأ الشائعة

### أخطاء الذاكرة

**الخطأ**: `MemoryError` أو تتوقف النواة عند معالجة البيانات

**الحل**:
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

### تحذيرات التقارب

**تحذير**: `ConvergenceWarning: Maximum number of iterations reached`

**الحل**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### مشكلات الرسم البياني

**المشكلة**: لا تظهر الرسوم البيانية في Jupyter

**الحل**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**المشكلة**: تبدو رسوم Seaborn مختلفة أو تُظهر أخطاء

**الحل**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/أخطاء الترميز

**المشكلة**: `UnicodeDecodeError` عند قراءة الملفات

**الحل**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## مشكلات الأداء

### بطء تنفيذ دفاتر الملاحظات

**المشكلة**: يستغرق تشغيل دفاتر الملاحظات وقتًا طويلًا جدًا

**الحل**:
1. **أعِد تشغيل النواة لتحرير الذاكرة**: `Kernel → Restart`
2. **أغلق دفاتر الملاحظات غير المستخدمة** لتحرير الموارد
3. **استخدم عينات بيانات أصغر للاختبار**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **حلّل أداء الشيفرة البرمجية** للعثور على مواطن البطء:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### استهلاك مرتفع للذاكرة

**المشكلة**: نفاد ذاكرة النظام

**الحل**:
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

## البيئة والإعدادات

### مشكلات البيئة الافتراضية

**المشكلة**: لا يتم تفعيل البيئة الافتراضية

**الحل**:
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

**المشكلة**: الحزم مثبّتة، لكن لا يعثر عليها دفتر الملاحظات

**الحل**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### مشكلات Git

**المشكلة**: تعذّر سحب أحدث التغييرات — تعارضات الدمج

**الحل**:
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

### تكامل VS Code

**المشكلة**: لا تفتح دفاتر Jupyter في VS Code

**الحل**:
1. ثبّت إضافة Python في VS Code
2. ثبّت إضافة Jupyter في VS Code
3. حدد مفسّر Python الصحيح: `Ctrl+Shift+P` → «Python: Select Interpreter»
4. أعِد تشغيل VS Code

---

## موارد إضافية

- **مناقشات Discord**: [اطرح الأسئلة وشارك الحلول في قناة #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [وحدات تعلّم الآلة للمبتدئين](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **دروس الفيديو**: [قائمة تشغيل YouTube](https://aka.ms/ml-beginners-videos)
- **متعقّب المشكلات**: [الإبلاغ عن الأخطاء](https://github.com/microsoft/ML-For-Beginners/issues)

---

## هل ما زلت تواجه مشكلات؟

إذا جرّبت الحلول أعلاه وما زلت تواجه مشكلات:

1. **ابحث في المشكلات الحالية**: [مشكلات GitHub](https://github.com/microsoft/ML-For-Beginners/issues)
2. **راجع المناقشات في Discord**: [مناقشات Discord](https://aka.ms/foundry/discord)
3. **أرسل بلاغًا جديدًا عن مشكلة**: وأدرج فيه:
   - نظام التشغيل لديك وإصداره
   - إصدار Python/إصدار R
   - رسالة الخطأ (التتبّع الكامل للاستدعاءات)
   - خطوات إعادة إظهار المشكلة
   - ما جرّبته بالفعل

نحن هنا لمساعدتك! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**تنويه**:
تمت ترجمة هذا المستند باستخدام خدمة الترجمة بالذكاء الاصطناعي [Co-op Translator](https://github.com/Azure/co-op-translator). بينما نسعى للدقة، يرجى العلم أن الترجمات الآلية قد تحتوي على أخطاء أو عدم دقة. يجب اعتبار المستند الأصلي بلغته الأصلية المصدر الرسمي والمعتمد. للمعلومات الهامة، يُنصح بالاستعانة بترجمة بشرية محترفة. نحن غير مسؤولين عن أي سوء فهم أو تفسير ناتج عن استخدام هذه الترجمة.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->