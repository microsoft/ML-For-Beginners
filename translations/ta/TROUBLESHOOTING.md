# சிக்கல்களைத் தீர்க்கும் வழிகாட்டி

Machine Learning for Beginners பாடத்திட்டத்தைப் பயன்படுத்தும்போது ஏற்படும் பொதுவான சிக்கல்களைத் தீர்க்க இந்த வழிகாட்டி உதவும். இங்கே தீர்வு கிடைக்கவில்லை என்றால், எங்கள் [Discord கலந்துரையாடல்கள்](https://aka.ms/foundry/discord) அல்லது [ஒரு சிக்கலைப் பதிவு செய்யுங்கள்](https://github.com/microsoft/ML-For-Beginners/issues).

## உள்ளடக்க அட்டவணை

- [நிறுவல் சிக்கல்கள்](#installation-issues)
- [Jupyter Notebook சிக்கல்கள்](#jupyter-notebook-issues)
- [Python தொகுப்புச் சிக்கல்கள்](#python-package-issues)
- [R சூழல் சிக்கல்கள்](#r-environment-issues)
- [வினாடி வினா பயன்பாட்டுச் சிக்கல்கள்](#quiz-application-issues)
- [தரவு மற்றும் கோப்புப் பாதைச் சிக்கல்கள்](#data-and-file-path-issues)
- [பொதுவான பிழைச் செய்திகள்](#common-error-messages)
- [செயல்திறன் சிக்கல்கள்](#performance-issues)
- [சூழல் மற்றும் உள்ளமைவு](#environment-and-configuration)

---

## நிறுவல் சிக்கல்கள்

### Python நிறுவல்

**சிக்கல்**: `python: command not found`

**தீர்வு**:
1. இதிலிருந்து Python 3.11 அல்லது அதற்குப் பிந்தைய பதிப்பை நிறுவவும்: [python.org](https://www.python.org/downloads/)
2. நிறுவலைச் சரிபார்க்கவும்: `python --version` அல்லது `python3 --version`
3. macOS-இல்/Linux-இல், நீங்கள் `python3` இதற்குப் பதிலாக `python`

**சிக்கல்**: பல Python பதிப்புகளால் முரண்பாடுகள் ஏற்படுகின்றன

**தீர்வு**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Jupyter நிறுவல்

**சிக்கல்**: `jupyter: command not found`

**தீர்வு**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**சிக்கல்**: உலாவியில் Jupyter தொடங்கவில்லை

**தீர்வு**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### R நிறுவல்

**சிக்கல்**: R தொகுப்புகளை நிறுவ முடியவில்லை

**தீர்வு**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**சிக்கல்**: Jupyter-இல் IRkernel கிடைக்கவில்லை

**தீர்வு**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Jupyter Notebook சிக்கல்கள்

### கர்னல் சிக்கல்கள்

**சிக்கல்**: கர்னல் தொடர்ந்து செயலிழக்கிறது அல்லது மறுதொடக்கம் ஆகிறது

**தீர்வு**:
1. கர்னலை மறுதொடக்கம் செய்யவும்: `Kernel → Restart`
2. வெளியீட்டை அழித்து மறுதொடக்கம் செய்யவும்: `Kernel → Restart & Clear Output`
3. நினைவகச் சிக்கல்கள் உள்ளதா எனச் சரிபார்க்கவும் (பார்க்கவும் [செயல்திறன் சிக்கல்கள்](#performance-issues))
4. சிக்கலான குறியீட்டைக் கண்டறிய, செல்களைத் தனித்தனியாக இயக்கிப் பார்க்கவும்

**சிக்கல்**: தவறான Python கர்னல் தேர்ந்தெடுக்கப்பட்டுள்ளது

**தீர்வு**:
1. தற்போதைய கர்னலைச் சரிபார்க்கவும்: `Kernel → Change Kernel`
2. சரியான Python பதிப்பைத் தேர்ந்தெடுக்கவும்
3. கர்னல் பட்டியலில் இல்லையெனில், அதை உருவாக்கவும்:
```bash
python -m ipykernel install --user --name=ml-env
```

**சிக்கல்**: கர்னல் தொடங்கவில்லை

**தீர்வு**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Notebook செல் சிக்கல்கள்

**சிக்கல்**: செல்கள் இயங்குகின்றன, ஆனால் வெளியீடு காட்டப்படவில்லை

**தீர்வு**:
1. செல் இன்னும் இயங்குகிறதா எனச் சரிபார்க்கவும் (தேடிப் பார்க்கவும் `[*]` குறியீடு)
2. கர்னலை மறுதொடக்கம் செய்து எல்லா செல்களையும் இயக்கவும்: `Kernel → Restart & Run All`
3. JavaScript பிழைகள் உள்ளனவா என உலாவி கன்சோலில் சரிபார்க்கவும் (F12)

**சிக்கல்**: செல்களை இயக்க முடியவில்லை — "Run" என்பதைக் கிளிக் செய்தால் பதில் இல்லை

**தீர்வு**:
1. முனையத்தில் Jupyter சேவையகம் இன்னும் இயங்குகிறதா எனச் சரிபார்க்கவும்
2. உலாவிப் பக்கத்தைப் புதுப்பிக்கவும்
3. Notebook-ஐ மூடிவிட்டு மீண்டும் திறக்கவும்
4. Jupyter சேவையகத்தை மறுதொடக்கம் செய்யவும்

---

## Python தொகுப்புச் சிக்கல்கள்

### இறக்குமதிப் பிழைகள்

**சிக்கல்**: `ModuleNotFoundError: No module named 'sklearn'`

**தீர்வு**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**சிக்கல்**: `ImportError: cannot import name 'X' from 'sklearn'`

**தீர்வு**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### பதிப்பு முரண்பாடுகள்

**சிக்கல்**: தொகுப்புப் பதிப்பு பொருந்தாமைப் பிழைகள்

**தீர்வு**:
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

**சிக்கல்**: `pip install` அனுமதிப் பிழைகளுடன் தோல்வியடைகிறது

**தீர்வு**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### தரவு ஏற்றுவதில் சிக்கல்கள்

**சிக்கல்**: `FileNotFoundError` CSV கோப்புகளை ஏற்றும்போது

**தீர்வு**:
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

## R சூழல் சிக்கல்கள்

### தொகுப்பு நிறுவல்

**சிக்கல்**: தொகுப்பை நிறுவும்போது தொகுப்பாக்கப் பிழைகள் ஏற்படுகின்றன

**தீர்வு**:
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

**சிக்கல்**: `tidyverse` நிறுவ முடியவில்லை

**தீர்வு**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### RMarkdown சிக்கல்கள்

**சிக்கல்**: RMarkdown-ஐ வழங்க முடியவில்லை

**தீர்வு**:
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

## வினாடி வினா பயன்பாட்டுச் சிக்கல்கள்

### உருவாக்கமும் நிறுவலும்

**சிக்கல்**: `npm install` தோல்வியடைகிறது

**தீர்வு**:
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

**சிக்கல்**: Port 8080 ஏற்கனவே பயன்பாட்டில் உள்ளது

**தீர்வு**:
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

### உருவாக்கப் பிழைகள்

**சிக்கல்**: `npm run build` தோல்வியடைகிறது

**தீர்வு**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**சிக்கல்**: Linting பிழைகள் உருவாக்கத்தைத் தடுக்கின்றன

**தீர்வு**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## தரவு மற்றும் கோப்புப் பாதைச் சிக்கல்கள்

### பாதைச் சிக்கல்கள்

**சிக்கல்**: Notebook-களை இயக்கும்போது தரவுக் கோப்புகள் கிடைக்கவில்லை

**தீர்வு**:
1. **Notebook-களை எப்போதும் அவை உள்ள கோப்பகத்திலிருந்து இயக்கவும்**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **குறியீட்டிலுள்ள தொடர்புடைய பாதைகளைச் சரிபார்க்கவும்**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **தேவைப்பட்டால் முழுமையான பாதைகளைப் பயன்படுத்தவும்**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### தரவுக் கோப்புகள் இல்லை

**சிக்கல்**: தரவுத்தொகுப்புக் கோப்புகள் இல்லை

**தீர்வு**:
1. தரவு களஞ்சியத்தில் இருக்க வேண்டுமா எனச் சரிபார்க்கவும் — பெரும்பாலான தரவுத்தொகுப்புகள் அதில் சேர்க்கப்பட்டுள்ளன
2. சில பாடங்களுக்கு தரவைப் பதிவிறக்க வேண்டியிருக்கலாம் — பாடத்தின் README-ஐப் பார்க்கவும்
3. சமீபத்திய மாற்றங்களைப் பெற்றுள்ளீர்கள் என்பதை உறுதிசெய்யவும்:
   ```bash
   git pull origin main
   ```

---

## பொதுவான பிழைச் செய்திகள்

### நினைவகப் பிழைகள்

**பிழை**: `MemoryError` அல்லது தரவைச் செயலாக்கும்போது கர்னல் செயலிழக்கிறது

**தீர்வு**:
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

### ஒருங்கிணைவு எச்சரிக்கைகள்

**எச்சரிக்கை**: `ConvergenceWarning: Maximum number of iterations reached`

**தீர்வு**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### வரைபடச் சிக்கல்கள்

**சிக்கல்**: Jupyter-இல் வரைபடங்கள் காட்டப்படவில்லை

**தீர்வு**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**சிக்கல்**: Seaborn வரைபடங்கள் வேறுபட்டுத் தெரிகின்றன அல்லது பிழைகளைத் தருகின்றன

**தீர்வு**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### யூனிகோட்/குறியாக்கப் பிழைகள்

**சிக்கல்**: `UnicodeDecodeError` கோப்புகளைப் படிக்கும்போது

**தீர்வு**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## செயல்திறன் சிக்கல்கள்

### Notebook மெதுவாக இயங்குதல்

**சிக்கல்**: Notebook-கள் இயங்க மிகவும் மெதுவாக உள்ளன

**தீர்வு**:
1. **நினைவகத்தை விடுவிக்க கர்னலை மறுதொடக்கம் செய்யவும்**: `Kernel → Restart`
2. **பயன்படுத்தாத Notebook-களை மூடவும்** வளங்களை விடுவிக்க
3. **சோதனைக்குச் சிறிய தரவு மாதிரிகளைப் பயன்படுத்தவும்**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **உங்கள் குறியீட்டின் செயல்திறனைப் பகுப்பாய்வு செய்யவும்** தடைகளை கண்டறிய:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### அதிக நினைவகப் பயன்பாடு

**சிக்கல்**: கணினியின் நினைவகம் தீர்ந்து வருகிறது

**தீர்வு**:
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

## சூழல் மற்றும் உள்ளமைவு

### மெய்நிகர் சூழல் சிக்கல்கள்

**சிக்கல்**: மெய்நிகர் சூழல் செயல்படுத்தப்படவில்லை

**தீர்வு**:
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

**சிக்கல்**: தொகுப்புகள் நிறுவப்பட்டுள்ளன, ஆனால் Notebook-இல் கிடைக்கவில்லை

**தீர்வு**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git சிக்கல்கள்

**சிக்கல்**: சமீபத்திய மாற்றங்களைப் பெற முடியவில்லை — ஒன்றிணைப்பில் முரண்பாடுகள்

**தீர்வு**:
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

### VS Code ஒருங்கிணைப்பு

**சிக்கல்**: VS Code-இல் Jupyter Notebook-களைத் திறக்க முடியவில்லை

**தீர்வு**:
1. VS Code-இல் Python நீட்சியை நிறுவவும்
2. VS Code-இல் Jupyter நீட்சியை நிறுவவும்
3. சரியான Python மொழிபெயர்ப்பியைத் தேர்ந்தெடுக்கவும்: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. VS Code-ஐ மறுதொடக்கம் செய்யவும்

---

## கூடுதல் ஆதாரங்கள்

- **Discord கலந்துரையாடல்கள்**: [கேள்விகளைக் கேட்டு தீர்வுகளைப் பகிரவும்: #ml-for-beginners சேனலில்](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [ML for Beginners தொகுதிகள்](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **காணொளிப் பயிற்சிகள்**: [YouTube பட்டியல்](https://aka.ms/ml-beginners-videos)
- **சிக்கல் கண்காணிப்பி**: [பிழைகளைப் புகாரளிக்கவும்](https://github.com/microsoft/ML-For-Beginners/issues)

---

## இன்னும் சிக்கல்கள் உள்ளனவா?

மேலே உள்ள தீர்வுகளை முயற்சித்தும் இன்னும் சிக்கல்கள் இருந்தால்:

1. **ஏற்கனவே உள்ள சிக்கல்களைத் தேடவும்**: [GitHub சிக்கல்கள்](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Discord-இல் உள்ள கலந்துரையாடல்களைப் பார்க்கவும்**: [Discord கலந்துரையாடல்கள்](https://aka.ms/foundry/discord)
3. **புதிய சிக்கலைப் பதிவு செய்யவும்**: பின்வருவனவற்றைச் சேர்க்கவும்:
   - உங்கள் இயங்குதளமும் அதன் பதிப்பும்
   - Python/R பதிப்பு
   - பிழைச் செய்தி (முழுமையான பிழைத் தடம்)
   - சிக்கலை மீண்டும் உருவாக்குவதற்கான படிகள்
   - நீங்கள் ஏற்கனவே முயற்சித்தவை

உதவ நாங்கள் இருக்கிறோம்! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**மறுப்பு**:
இந்த ஆவணம் AI மொழிபெயர்ப்பு சேவை [Co-op Translator](https://github.com/Azure/co-op-translator) பயன்படுத்தி மொழிபெயர்க்கப்பட்டுள்ளது. நாங்கள் துல்லியத்திற்காக முயற்சி செய்துள்ளோம், ஆனால் தானாக செய்யப்படும் மொழிபெயர்ப்புகளில் பிழைகள் அல்லது தவறுகள் இருக்கலாம் என்பதை கவனத்தில் கொள்ளவும். அசல் ஆவணம் அதன் தாய்மொழியில் அதிகாரப்பூர்வ ஆதாரமாக கருதப்பட வேண்டும். முக்கியமான தகவல்களுக்கு, தொழில்நுட்பமான மனித மொழிபெயர்ப்பு பரிந்துரைக்கப்படுகிறது. இந்த மொழிபெயர்ப்பைப் பயன்படுத்துவதால் ஏற்படும் எந்த தவறான புரிதல்கள் அல்லது தவறான விளக்கத்திற்கும் நாங்கள் பொறுப்பில்வில்லை.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->