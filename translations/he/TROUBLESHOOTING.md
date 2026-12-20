# מדריך לפתרון בעיות

המדריך הזה יעזור לכם לפתור בעיות נפוצות בעבודה עם תוכנית הלימודים למתחילים בלמידת מכונה. אם לא מצאתם כאן פתרון, עיינו ב [דיונים ב-Discord](https://aka.ms/foundry/discord) או [פתחו דיווח על בעיה](https://github.com/microsoft/ML-For-Beginners/issues).

## תוכן העניינים

- [בעיות בהתקנה](#installation-issues)
- [בעיות במחברות Jupyter](#jupyter-notebook-issues)
- [בעיות בחבילות Python](#python-package-issues)
- [בעיות בסביבת R](#r-environment-issues)
- [בעיות ביישום החידונים](#quiz-application-issues)
- [בעיות בנתונים ובנתיבי קבצים](#data-and-file-path-issues)
- [הודעות שגיאה נפוצות](#common-error-messages)
- [בעיות ביצועים](#performance-issues)
- [סביבה ותצורה](#environment-and-configuration)

---

## בעיות בהתקנה

### התקנת Python

**בעיה**: `python: command not found`

**פתרון**:
1. התקינו את Python 3.11 ומעלה מ- [python.org](https://www.python.org/downloads/)
2. ודאו שההתקנה הושלמה: `python --version` או `python3 --version`
3. ב-macOS/ב-Linux ייתכן שתצטרכו להשתמש ב- `python3` במקום ב- `python`

**בעיה**: מספר גרסאות של Python גורמות להתנגשויות

**פתרון**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### התקנת Jupyter

**בעיה**: `jupyter: command not found`

**פתרון**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**בעיה**: Jupyter לא נפתח בדפדפן

**פתרון**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### התקנת R

**בעיה**: חבילות R לא מותקנות

**פתרון**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**בעיה**: IRkernel אינו זמין ב-Jupyter

**פתרון**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## בעיות במחברות Jupyter

### בעיות בליבה

**בעיה**: הליבה מפסיקה לפעול או מופעלת מחדש שוב ושוב

**פתרון**:
1. הפעילו מחדש את הליבה: `Kernel → Restart`
2. נקו את הפלט והפעילו מחדש: `Kernel → Restart & Clear Output`
3. בדקו אם יש בעיות זיכרון (ראו [בעיות ביצועים](#performance-issues))
4. נסו להריץ תאים בנפרד כדי לזהות קוד בעייתי

**בעיה**: נבחרה ליבת Python שגויה

**פתרון**:
1. בדקו את הליבה הנוכחית: `Kernel → Change Kernel`
2. בחרו את גרסת Python הנכונה
3. אם הליבה חסרה, צרו אותה:
```bash
python -m ipykernel install --user --name=ml-env
```

**בעיה**: הליבה לא מופעלת

**פתרון**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### בעיות בתאים במחברת

**בעיה**: התאים פועלים, אך לא מציגים פלט

**פתרון**:
1. בדקו אם התא עדיין פועל (חפשו את `[*]` הסימן)
2. הפעילו מחדש את הליבה והריצו את כל התאים: `Kernel → Restart & Run All`
3. בדקו אם יש שגיאות JavaScript במסוף הדפדפן (F12)

**בעיה**: אי אפשר להריץ תאים — לחיצה על "Run" אינה גורמת לתגובה

**פתרון**:
1. בדקו אם שרת Jupyter עדיין פועל במסוף
2. רעננו את דף הדפדפן
3. סגרו את המחברת ופתחו אותה מחדש
4. הפעילו מחדש את שרת Jupyter

---

## בעיות בחבילות Python

### שגיאות ייבוא

**בעיה**: `ModuleNotFoundError: No module named 'sklearn'`

**פתרון**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**בעיה**: `ImportError: cannot import name 'X' from 'sklearn'`

**פתרון**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### התנגשויות בין גרסאות

**בעיה**: שגיאות עקב אי-תאימות בין גרסאות של חבילות

**פתרון**:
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

**בעיה**: `pip install` נכשלת עם שגיאות הרשאה

**פתרון**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### בעיות בטעינת נתונים

**בעיה**: `FileNotFoundError` בעת טעינת קובצי CSV

**פתרון**:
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

## בעיות בסביבת R

### התקנת חבילות

**בעיה**: התקנת החבילה נכשלת עקב שגיאות הידור

**פתרון**:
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

**בעיה**: `tidyverse` לא מותקן

**פתרון**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### בעיות ב-RMarkdown

**בעיה**: RMarkdown לא מרנדר

**פתרון**:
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

## בעיות ביישום החידונים

### בנייה והתקנה

**בעיה**: `npm install` נכשל

**פתרון**:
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

**בעיה**: יציאה 8080 כבר נמצאת בשימוש

**פתרון**:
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

### שגיאות בנייה

**בעיה**: `npm run build` נכשל

**פתרון**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**בעיה**: שגיאות Lint מונעות את הבנייה

**פתרון**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## בעיות בנתונים ובנתיבי קבצים

### בעיות בנתיבים

**בעיה**: קובצי הנתונים לא נמצאים בעת הפעלת מחברות

**פתרון**:
1. **הפעילו תמיד את המחברות מהתיקייה שבה הן נמצאות**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **בדקו את הנתיבים היחסיים בקוד**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **השתמשו בנתיבים מוחלטים במקרה הצורך**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### קובצי נתונים חסרים

**בעיה**: קובצי מערך הנתונים חסרים

**פתרון**:
1. בדקו אם הנתונים אמורים להימצא במאגר — רוב מערכי הנתונים כלולים בו
2. בחלק מהשיעורים יש להוריד נתונים — בדקו את קובץ README של השיעור
3. ודאו שמשכתם את השינויים העדכניים ביותר:
   ```bash
   git pull origin main
   ```

---

## הודעות שגיאה נפוצות

### שגיאות זיכרון

**שגיאה**: `MemoryError` או שהליבה מפסיקה לפעול בעת עיבוד נתונים

**פתרון**:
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

### אזהרות התכנסות

**אזהרה**: `ConvergenceWarning: Maximum number of iterations reached`

**פתרון**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### בעיות בתרשימים

**בעיה**: תרשימים לא מוצגים ב-Jupyter

**פתרון**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**בעיה**: תרשימי Seaborn נראים אחרת או גורמים לשגיאות

**פתרון**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/שגיאות קידוד

**בעיה**: `UnicodeDecodeError` בעת קריאת קבצים

**פתרון**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## בעיות ביצועים

### הפעלה איטית של מחברות

**בעיה**: המחברות פועלות באיטיות רבה

**פתרון**:
1. **הפעילו מחדש את הליבה כדי לפנות זיכרון**: `Kernel → Restart`
2. **סגרו מחברות שאינן בשימוש** כדי לפנות משאבים
3. **השתמשו במדגמי נתונים קטנים יותר לבדיקה**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **נתחו את ביצועי הקוד** כדי לאתר צווארי בקבוק:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### שימוש רב בזיכרון

**בעיה**: המערכת עומדת לאזול בזיכרון

**פתרון**:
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

## סביבה ותצורה

### בעיות בסביבה וירטואלית

**בעיה**: הסביבה הווירטואלית לא מופעלת

**פתרון**:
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

**בעיה**: החבילות הותקנו, אך אינן נמצאות במחברת

**פתרון**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### בעיות ב-Git

**בעיה**: אי אפשר למשוך את השינויים העדכניים ביותר — התנגשויות מיזוג

**פתרון**:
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

### שילוב עם VS Code

**בעיה**: מחברות Jupyter לא נפתחות ב-VS Code

**פתרון**:
1. התקינו את ההרחבה של Python ב-VS Code
2. התקינו את ההרחבה של Jupyter ב-VS Code
3. בחרו את מפרש Python הנכון: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. הפעילו מחדש את VS Code

---

## משאבים נוספים

- **דיונים ב-Discord**: [שאלו שאלות ושתפו פתרונות בערוץ #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [יחידות הלימוד של ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **סרטוני הדרכה**: [רשימת השמעה ב-YouTube](https://aka.ms/ml-beginners-videos)
- **מעקב אחר בעיות**: [דווחו על באגים](https://github.com/microsoft/ML-For-Beginners/issues)

---

## עדיין נתקלים בבעיות?

אם ניסיתם את הפתרונות שלמעלה ועדיין נתקלתם בבעיות:

1. **חפשו בדיווחים קיימים על בעיות**: [דיווחי בעיות ב-GitHub](https://github.com/microsoft/ML-For-Beginners/issues)
2. **בדקו את הדיונים ב-Discord**: [דיונים ב-Discord](https://aka.ms/foundry/discord)
3. **פתחו דיווח חדש על בעיה**: כללו בו:
   - מערכת ההפעלה שלכם והגרסה שלה
   - גרסת Python/גרסת R
   - הודעת השגיאה (מעקב המחסנית המלא)
   - השלבים לשחזור הבעיה
   - מה כבר ניסיתם

אנחנו כאן כדי לעזור! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**כתב ויתור**:
מסמך זה תורגם באמצעות שירות תרגום אוטומטי [Co-op Translator](https://github.com/Azure/co-op-translator). למרות שאנו שואפים לדיוק, יש לקחת בחשבון שתרגומים אוטומטיים עלולים להכיל שגיאות או אי-דיוקים. יש להחשיב את המסמך המקורי בשפתו הטבעית כמקור הסמכות. למידע קריטי מומלץ להשתמש בתרגום מקצועי על ידי מתרגם אדם. אנו לא אחראים לכל אי-הבנה או פירוש שגוי הנובע מהשימוש בתרגום זה.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->