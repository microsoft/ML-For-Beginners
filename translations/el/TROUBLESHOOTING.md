# Οδηγός αντιμετώπισης προβλημάτων

Αυτός ο οδηγός σάς βοηθά να επιλύσετε συνηθισμένα προβλήματα κατά τη χρήση του προγράμματος σπουδών Machine Learning for Beginners. Αν δεν βρείτε εδώ κάποια λύση, ανατρέξτε στις [Συζητήσεις στο Discord](https://aka.ms/foundry/discord) ή [ανοίξτε ένα ζήτημα](https://github.com/microsoft/ML-For-Beginners/issues).

## Πίνακας περιεχομένων

- [Προβλήματα εγκατάστασης](#installation-issues)
- [Προβλήματα με τα Jupyter Notebook](#jupyter-notebook-issues)
- [Προβλήματα με πακέτα Python](#python-package-issues)
- [Προβλήματα με το περιβάλλον R](#r-environment-issues)
- [Προβλήματα με την εφαρμογή κουίζ](#quiz-application-issues)
- [Προβλήματα με δεδομένα και διαδρομές αρχείων](#data-and-file-path-issues)
- [Συνηθισμένα μηνύματα σφάλματος](#common-error-messages)
- [Προβλήματα απόδοσης](#performance-issues)
- [Περιβάλλον και διαμόρφωση](#environment-and-configuration)

---

## Προβλήματα εγκατάστασης

### Εγκατάσταση της Python

**Πρόβλημα**: `python: command not found`

**Λύση**:
1. Εγκαταστήστε την Python 3.11 ή νεότερη έκδοση από το [python.org](https://www.python.org/downloads/)
2. Επαληθεύστε την εγκατάσταση: `python --version` ή `python3 --version`
3. Σε macOS/Linux, ίσως χρειαστεί να χρησιμοποιήσετε `python3` αντί για `python`

**Πρόβλημα**: Πολλαπλές εκδόσεις Python προκαλούν διενέξεις

**Λύση**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Εγκατάσταση του Jupyter

**Πρόβλημα**: `jupyter: command not found`

**Λύση**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Πρόβλημα**: Το Jupyter δεν ανοίγει στο πρόγραμμα περιήγησης

**Λύση**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Εγκατάσταση της R

**Πρόβλημα**: Δεν είναι δυνατή η εγκατάσταση πακέτων R

**Λύση**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Πρόβλημα**: Το IRkernel δεν είναι διαθέσιμο στο Jupyter

**Λύση**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Προβλήματα με τα Jupyter Notebook

### Προβλήματα με τον πυρήνα

**Πρόβλημα**: Ο πυρήνας τερματίζεται ή επανεκκινείται συνεχώς

**Λύση**:
1. Επανεκκινήστε τον πυρήνα: `Kernel → Restart`
2. Εκκαθαρίστε την έξοδο και επανεκκινήστε: `Kernel → Restart & Clear Output`
3. Ελέγξτε για προβλήματα μνήμης (δείτε [Προβλήματα απόδοσης](#performance-issues))
4. Δοκιμάστε να εκτελέσετε τα κελιά μεμονωμένα για να εντοπίσετε τον προβληματικό κώδικα

**Πρόβλημα**: Έχει επιλεγεί λάθος πυρήνας Python

**Λύση**:
1. Ελέγξτε τον τρέχοντα πυρήνα: `Kernel → Change Kernel`
2. Επιλέξτε τη σωστή έκδοση Python
3. Αν λείπει ο πυρήνας, δημιουργήστε τον:
```bash
python -m ipykernel install --user --name=ml-env
```

**Πρόβλημα**: Ο πυρήνας δεν ξεκινά

**Λύση**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Προβλήματα με τα κελιά του Notebook

**Πρόβλημα**: Τα κελιά εκτελούνται, αλλά δεν εμφανίζουν έξοδο

**Λύση**:
1. Ελέγξτε αν το κελί εξακολουθεί να εκτελείται (αναζητήστε την `[*]` ένδειξη)
2. Επανεκκινήστε τον πυρήνα και εκτελέστε όλα τα κελιά: `Kernel → Restart & Run All`
3. Ελέγξτε την κονσόλα του προγράμματος περιήγησης για σφάλματα JavaScript (F12)

**Πρόβλημα**: Δεν είναι δυνατή η εκτέλεση κελιών — δεν γίνεται τίποτα όταν κάνετε κλικ στο «Run»

**Λύση**:
1. Ελέγξτε αν ο διακομιστής Jupyter εξακολουθεί να εκτελείται στο τερματικό
2. Ανανεώστε τη σελίδα του προγράμματος περιήγησης
3. Κλείστε και ανοίξτε ξανά το Notebook
4. Επανεκκινήστε τον διακομιστή Jupyter

---

## Προβλήματα με πακέτα Python

### Σφάλματα εισαγωγής

**Πρόβλημα**: `ModuleNotFoundError: No module named 'sklearn'`

**Λύση**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Πρόβλημα**: `ImportError: cannot import name 'X' from 'sklearn'`

**Λύση**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Διενέξεις εκδόσεων

**Πρόβλημα**: Σφάλματα ασυμβατότητας εκδόσεων πακέτων

**Λύση**:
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

**Πρόβλημα**: `pip install` αποτυγχάνει με σφάλματα δικαιωμάτων

**Λύση**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Προβλήματα φόρτωσης δεδομένων

**Πρόβλημα**: `FileNotFoundError` κατά τη φόρτωση αρχείων CSV

**Λύση**:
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

## Προβλήματα με το περιβάλλον R

### Εγκατάσταση πακέτων

**Πρόβλημα**: Η εγκατάσταση πακέτων αποτυγχάνει με σφάλματα μεταγλώττισης

**Λύση**:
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

**Πρόβλημα**: `tidyverse` δεν εγκαθίσταται

**Λύση**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Προβλήματα με το RMarkdown

**Πρόβλημα**: Το RMarkdown δεν αποδίδεται

**Λύση**:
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

## Προβλήματα με την εφαρμογή κουίζ

### Δημιουργία και εγκατάσταση

**Πρόβλημα**: `npm install` αποτυγχάνει

**Λύση**:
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

**Πρόβλημα**: Η θύρα 8080 χρησιμοποιείται ήδη

**Λύση**:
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

### Σφάλματα δημιουργίας

**Πρόβλημα**: `npm run build` αποτυγχάνει

**Λύση**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Πρόβλημα**: Σφάλματα linting εμποδίζουν τη δημιουργία

**Λύση**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Προβλήματα με δεδομένα και διαδρομές αρχείων

### Προβλήματα διαδρομών

**Πρόβλημα**: Δεν εντοπίζονται αρχεία δεδομένων κατά την εκτέλεση των Notebook

**Λύση**:
1. **Εκτελείτε πάντα τα Notebook από τον κατάλογο στον οποίο βρίσκονται**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Ελέγξτε τις σχετικές διαδρομές στον κώδικα**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Χρησιμοποιήστε απόλυτες διαδρομές, αν χρειάζεται**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Αρχεία δεδομένων που λείπουν

**Πρόβλημα**: Λείπουν αρχεία συνόλων δεδομένων

**Λύση**:
1. Ελέγξτε αν τα δεδομένα πρέπει να βρίσκονται στο αποθετήριο — περιλαμβάνονται τα περισσότερα σύνολα δεδομένων
2. Για ορισμένα μαθήματα μπορεί να χρειάζεται λήψη δεδομένων — ελέγξτε το README του μαθήματος
3. Βεβαιωθείτε ότι έχετε λάβει τις πιο πρόσφατες αλλαγές:
   ```bash
   git pull origin main
   ```

---

## Συνηθισμένα μηνύματα σφάλματος

### Σφάλματα μνήμης

**Σφάλμα**: `MemoryError` ή ο πυρήνας τερματίζεται κατά την επεξεργασία δεδομένων

**Λύση**:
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

### Προειδοποιήσεις σύγκλισης

**Προειδοποίηση**: `ConvergenceWarning: Maximum number of iterations reached`

**Λύση**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Προβλήματα σχεδίασης γραφημάτων

**Πρόβλημα**: Δεν εμφανίζονται γραφήματα στο Jupyter

**Λύση**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Πρόβλημα**: Τα γραφήματα Seaborn φαίνονται διαφορετικά ή προκαλούν σφάλματα

**Λύση**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Σφάλματα κωδικοποίησης

**Πρόβλημα**: `UnicodeDecodeError` κατά την ανάγνωση αρχείων

**Λύση**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Προβλήματα απόδοσης

### Αργή εκτέλεση Notebook

**Πρόβλημα**: Η εκτέλεση των Notebook είναι πολύ αργή

**Λύση**:
1. **Επανεκκινήστε τον πυρήνα για να ελευθερώσετε μνήμη**: `Kernel → Restart`
2. **Κλείστε τα Notebook που δεν χρησιμοποιείτε** για να ελευθερώσετε πόρους
3. **Χρησιμοποιήστε μικρότερα δείγματα δεδομένων για δοκιμές**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Καταγράψτε την απόδοση του κώδικά σας** για να εντοπίσετε τα σημεία συμφόρησης:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Υψηλή χρήση μνήμης

**Πρόβλημα**: Το σύστημα εξαντλεί τη μνήμη

**Λύση**:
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

## Περιβάλλον και διαμόρφωση

### Προβλήματα εικονικού περιβάλλοντος

**Πρόβλημα**: Το εικονικό περιβάλλον δεν ενεργοποιείται

**Λύση**:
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

**Πρόβλημα**: Τα πακέτα έχουν εγκατασταθεί, αλλά δεν εντοπίζονται στο Notebook

**Λύση**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Προβλήματα με το Git

**Πρόβλημα**: Δεν είναι δυνατή η λήψη των πιο πρόσφατων αλλαγών — διενέξεις συγχώνευσης

**Λύση**:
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

### Ενσωμάτωση με το VS Code

**Πρόβλημα**: Τα Jupyter Notebook δεν ανοίγουν στο VS Code

**Λύση**:
1. Εγκαταστήστε την επέκταση Python στο VS Code
2. Εγκαταστήστε την επέκταση Jupyter στο VS Code
3. Επιλέξτε τον σωστό διερμηνευτή Python: `Ctrl+Shift+P` → «Python: Select Interpreter»
4. Επανεκκινήστε το VS Code

---

## Πρόσθετοι πόροι

- **Συζητήσεις στο Discord**: [Κάντε ερωτήσεις και μοιραστείτε λύσεις στο κανάλι #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [Ενότητες ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Εκπαιδευτικά βίντεο**: [Λίστα αναπαραγωγής στο YouTube](https://aka.ms/ml-beginners-videos)
- **Παρακολούθηση ζητημάτων**: [Αναφέρετε σφάλματα](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Εξακολουθείτε να αντιμετωπίζετε προβλήματα;

Αν δοκιμάσατε τις παραπάνω λύσεις και εξακολουθείτε να αντιμετωπίζετε προβλήματα:

1. **Αναζητήστε υπάρχοντα ζητήματα**: [Ζητήματα GitHub](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Ελέγξτε τις συζητήσεις στο Discord**: [Συζητήσεις στο Discord](https://aka.ms/foundry/discord)
3. **Ανοίξτε ένα νέο ζήτημα**: Συμπεριλάβετε:
   - Το λειτουργικό σας σύστημα και την έκδοσή του
   - την έκδοση Python/την έκδοση R
   - το μήνυμα σφάλματος (ολόκληρο το ίχνος στοίβας)
   - Τα βήματα για την αναπαραγωγή του προβλήματος
   - Τι έχετε ήδη δοκιμάσει

Είμαστε εδώ για να βοηθήσουμε! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Αποποίηση ευθυνών**:
Αυτό το έγγραφο έχει μεταφραστεί χρησιμοποιώντας την υπηρεσία μετάφρασης με τεχνητή νοημοσύνη [Co-op Translator](https://github.com/Azure/co-op-translator). Ενώ επιδιώκουμε την ακρίβεια, παρακαλούμε να έχετε υπόψη ότι οι αυτοματοποιημένες μεταφράσεις ενδέχεται να περιέχουν λάθη ή ανακρίβειες. Το πρωτότυπο έγγραφο στη μητρική του γλώσσα πρέπει να θεωρείται η αυθεντική πηγή. Για κρίσιμες πληροφορίες, συνιστάται επαγγελματική ανθρώπινη μετάφραση. Δεν φέρουμε ευθύνη για τυχόν παρεξηγήσεις ή λανθασμένες ερμηνείες που προκύπτουν από τη χρήση αυτής της μετάφρασης.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->