# ట్రబుల్‌షూటింగ్ మార్గదర్శిని

Machine Learning for Beginners పాఠ్యాంశంతో పని చేస్తున్నప్పుడు ఎదురయ్యే సాధారణ సమస్యలను పరిష్కరించడంలో ఈ మార్గదర్శిని మీకు సహాయపడుతుంది. ఇక్కడ పరిష్కారం కనిపించకపోతే, దయచేసి మా [Discord చర్చలను](https://aka.ms/foundry/discord) లేదా [సమస్యను నమోదు చేయండి](https://github.com/microsoft/ML-For-Beginners/issues).

## విషయ సూచిక

- [ఇన్‌స్టాలేషన్ సమస్యలు](#installation-issues)
- [Jupyter Notebook సమస్యలు](#jupyter-notebook-issues)
- [Python ప్యాకేజీ సమస్యలు](#python-package-issues)
- [R ఎన్విరాన్‌మెంట్ సమస్యలు](#r-environment-issues)
- [క్విజ్ అప్లికేషన్ సమస్యలు](#quiz-application-issues)
- [డేటా మరియు ఫైల్ పాత్ సమస్యలు](#data-and-file-path-issues)
- [సాధారణ దోష సందేశాలు](#common-error-messages)
- [పనితీరు సమస్యలు](#performance-issues)
- [ఎన్విరాన్‌మెంట్ మరియు కాన్ఫిగరేషన్](#environment-and-configuration)

---

## ఇన్‌స్టాలేషన్ సమస్యలు

### Python ఇన్‌స్టాలేషన్

**సమస్య**: `python: command not found`

**పరిష్కారం**:
1. Python 3.11 లేదా అంతకంటే కొత్త సంస్కరణను ఇక్కడి నుంచి ఇన్‌స్టాల్ చేయండి: [python.org](https://www.python.org/downloads/)
2. ఇన్‌స్టాలేషన్‌ను ధృవీకరించండి: `python --version` లేదా `python3 --version`
3. macOSలో/Linuxలో, మీరు `python3` బదులుగా ఉపయోగించాల్సి రావచ్చు `python`

**సమస్య**: అనేక Python సంస్కరణల వల్ల సంఘర్షణలు ఏర్పడుతున్నాయి

**పరిష్కారం**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Jupyter ఇన్‌స్టాలేషన్

**సమస్య**: `jupyter: command not found`

**పరిష్కారం**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**సమస్య**: Jupyter బ్రౌజర్‌లో ప్రారంభం కావడం లేదు

**పరిష్కారం**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### R ఇన్‌స్టాలేషన్

**సమస్య**: R ప్యాకేజీలు ఇన్‌స్టాల్ కావడం లేదు

**పరిష్కారం**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**సమస్య**: Jupyterలో IRkernel అందుబాటులో లేదు

**పరిష్కారం**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Jupyter Notebook సమస్యలు

### కెర్నల్ సమస్యలు

**సమస్య**: కెర్నల్ పదేపదే ఆగిపోతోంది లేదా మళ్లీ ప్రారంభమవుతోంది

**పరిష్కారం**:
1. కెర్నల్‌ను పునఃప్రారంభించండి: `Kernel → Restart`
2. అవుట్‌పుట్‌ను తొలగించి పునఃప్రారంభించండి: `Kernel → Restart & Clear Output`
3. మెమరీ సమస్యలున్నాయేమో తనిఖీ చేయండి (చూడండి [పనితీరు సమస్యలు](#performance-issues))
4. సమస్యాత్మక కోడ్‌ను గుర్తించడానికి సెల్‌లను ఒక్కొక్కటిగా అమలు చేయడానికి ప్రయత్నించండి

**సమస్య**: తప్పు Python కెర్నల్ ఎంచుకోబడింది

**పరిష్కారం**:
1. ప్రస్తుత కెర్నల్‌ను తనిఖీ చేయండి: `Kernel → Change Kernel`
2. సరైన Python సంస్కరణను ఎంచుకోండి
3. కెర్నల్ కనిపించకపోతే, దాన్ని సృష్టించండి:
```bash
python -m ipykernel install --user --name=ml-env
```

**సమస్య**: కెర్నల్ ప్రారంభం కావడం లేదు

**పరిష్కారం**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### నోట్‌బుక్ సెల్ సమస్యలు

**సమస్య**: సెల్‌లు అమలవుతున్నాయి, కానీ అవుట్‌పుట్ కనిపించడం లేదు

**పరిష్కారం**:
1. సెల్ ఇంకా అమలవుతోందో లేదో తనిఖీ చేయండి (దీని కోసం చూడండి `[*]` సూచిక)
2. కెర్నల్‌ను పునఃప్రారంభించి, అన్ని సెల్‌లను అమలు చేయండి: `Kernel → Restart & Run All`
3. JavaScript లోపాల కోసం బ్రౌజర్ కన్సోల్‌ను తనిఖీ చేయండి (F12)

**సమస్య**: సెల్‌లను అమలు చేయలేకపోతున్నాను — "Run" క్లిక్ చేసినప్పుడు స్పందన లేదు

**పరిష్కారం**:
1. టెర్మినల్‌లో Jupyter సర్వర్ ఇంకా నడుస్తోందో లేదో తనిఖీ చేయండి
2. బ్రౌజర్ పేజీని రిఫ్రెష్ చేయండి
3. నోట్‌బుక్‌ను మూసి మళ్లీ తెరవండి
4. Jupyter సర్వర్‌ను పునఃప్రారంభించండి

---

## Python ప్యాకేజీ సమస్యలు

### ఇంపోర్ట్ లోపాలు

**సమస్య**: `ModuleNotFoundError: No module named 'sklearn'`

**పరిష్కారం**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**సమస్య**: `ImportError: cannot import name 'X' from 'sklearn'`

**పరిష్కారం**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### సంస్కరణల మధ్య వైరుధ్యాలు

**సమస్య**: ప్యాకేజీ సంస్కరణ అననుకూలత లోపాలు

**పరిష్కారం**:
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

**సమస్య**: `pip install` అనుమతి లోపాలతో విఫలమవుతోంది

**పరిష్కారం**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### డేటా లోడింగ్ సమస్యలు

**సమస్య**: `FileNotFoundError` CSV ఫైళ్లను లోడ్ చేస్తున్నప్పుడు

**పరిష్కారం**:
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

## R ఎన్విరాన్‌మెంట్ సమస్యలు

### ప్యాకేజీ ఇన్‌స్టాలేషన్

**సమస్య**: కంపైల్ లోపాలతో ప్యాకేజీ ఇన్‌స్టాలేషన్ విఫలమవుతోంది

**పరిష్కారం**:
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

**సమస్య**: `tidyverse` ఇన్‌స్టాల్ కావడం లేదు

**పరిష్కారం**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### RMarkdown సమస్యలు

**సమస్య**: RMarkdown రెండర్ కావడం లేదు

**పరిష్కారం**:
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

## క్విజ్ అప్లికేషన్ సమస్యలు

### బిల్డ్ మరియు ఇన్‌స్టాలేషన్

**సమస్య**: `npm install` విఫలమవుతోంది

**పరిష్కారం**:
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

**సమస్య**: 8080 పోర్ట్ ఇప్పటికే ఉపయోగంలో ఉంది

**పరిష్కారం**:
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

### బిల్డ్ లోపాలు

**సమస్య**: `npm run build` విఫలమవుతోంది

**పరిష్కారం**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**సమస్య**: లింటింగ్ లోపాల వల్ల బిల్డ్ ఆగిపోతోంది

**పరిష్కారం**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## డేటా మరియు ఫైల్ పాత్ సమస్యలు

### పాత్ సమస్యలు

**సమస్య**: నోట్‌బుక్‌లను అమలు చేస్తున్నప్పుడు డేటా ఫైళ్లు కనిపించడం లేదు

**పరిష్కారం**:
1. **నోట్‌బుక్‌లను ఎల్లప్పుడూ అవి ఉన్న డైరెక్టరీ నుంచే అమలు చేయండి**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **కోడ్‌లోని సాపేక్ష పాత్‌లను తనిఖీ చేయండి**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **అవసరమైతే సంపూర్ణ పాత్‌లను ఉపయోగించండి**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### డేటా ఫైళ్లు లేవు

**సమస్య**: డేటాసెట్ ఫైళ్లు లేవు

**పరిష్కారం**:
1. డేటా రిపాజిటరీలో ఉండాల్సి ఉందో లేదో తనిఖీ చేయండి — చాలా డేటాసెట్‌లు ఇందులో ఉంటాయి
2. కొన్ని పాఠాలకు డేటాను డౌన్‌లోడ్ చేయాల్సి రావచ్చు — పాఠం READMEని తనిఖీ చేయండి
3. మీరు తాజా మార్పులను పొందారని నిర్ధారించుకోండి:
   ```bash
   git pull origin main
   ```

---

## సాధారణ దోష సందేశాలు

### మెమరీ లోపాలు

**లోపం**: `MemoryError` లేదా డేటాను ప్రాసెస్ చేస్తున్నప్పుడు కెర్నల్ ఆగిపోతోంది

**పరిష్కారం**:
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

### కన్వర్జెన్స్ హెచ్చరికలు

**హెచ్చరిక**: `ConvergenceWarning: Maximum number of iterations reached`

**పరిష్కారం**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### ప్లాటింగ్ సమస్యలు

**సమస్య**: Jupyterలో ప్లాట్‌లు కనిపించడం లేదు

**పరిష్కారం**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**సమస్య**: Seaborn ప్లాట్‌లు భిన్నంగా కనిపిస్తున్నాయి లేదా లోపాలు చూపుతున్నాయి

**పరిష్కారం**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### యూనికోడ్/ఎన్‌కోడింగ్ లోపాలు

**సమస్య**: `UnicodeDecodeError` ఫైళ్లను చదువుతున్నప్పుడు

**పరిష్కారం**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## పనితీరు సమస్యలు

### నోట్‌బుక్ అమలు నెమ్మదిగా ఉండటం

**సమస్య**: నోట్‌బుక్‌లు అమలు కావడానికి చాలా సమయం పడుతోంది

**పరిష్కారం**:
1. **మెమరీని ఖాళీ చేయడానికి కెర్నల్‌ను పునఃప్రారంభించండి**: `Kernel → Restart`
2. **ఉపయోగించని నోట్‌బుక్‌లను మూసివేయండి** వనరులను ఖాళీ చేయడానికి
3. **పరీక్ష కోసం చిన్న డేటా నమూనాలను ఉపయోగించండి**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **మీ కోడ్ పనితీరును విశ్లేషించండి** అడ్డంకులను గుర్తించడానికి:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### అధిక మెమరీ వినియోగం

**సమస్య**: సిస్టమ్‌లో మెమరీ అయిపోతోంది

**పరిష్కారం**:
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

## ఎన్విరాన్‌మెంట్ మరియు కాన్ఫిగరేషన్

### వర్చువల్ ఎన్విరాన్‌మెంట్ సమస్యలు

**సమస్య**: వర్చువల్ ఎన్విరాన్‌మెంట్ సక్రియం కావడం లేదు

**పరిష్కారం**:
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

**సమస్య**: ప్యాకేజీలు ఇన్‌స్టాల్ అయ్యాయి, కానీ నోట్‌బుక్‌లో కనిపించడం లేదు

**పరిష్కారం**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git సమస్యలు

**సమస్య**: తాజా మార్పులను పొందలేకపోతున్నాను — విలీనం చేసే సమయంలో వైరుధ్యాలు

**పరిష్కారం**:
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

### VS Code ఇంటిగ్రేషన్

**సమస్య**: VS Codeలో Jupyter నోట్‌బుక్‌లు తెరుచుకోవడం లేదు

**పరిష్కారం**:
1. VS Codeలో Python ఎక్స్‌టెన్షన్‌ను ఇన్‌స్టాల్ చేయండి
2. VS Codeలో Jupyter ఎక్స్‌టెన్షన్‌ను ఇన్‌స్టాల్ చేయండి
3. సరైన Python ఇంటర్‌ప్రెటర్‌ను ఎంచుకోండి: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. VS Codeను పునఃప్రారంభించండి

---

## అదనపు వనరులు

- **Discord చర్చలు**: [ఇక్కడ ప్రశ్నలు అడగండి, పరిష్కారాలను పంచుకోండి: #ml-for-beginners ఛానెల్](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [ప్రారంభకుల కోసం ML మాడ్యూల్స్](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **వీడియో ట్యుటోరియల్స్**: [YouTube ప్లేలిస్ట్](https://aka.ms/ml-beginners-videos)
- **సమస్యల ట్రాకర్**: [బగ్‌లను నివేదించండి](https://github.com/microsoft/ML-For-Beginners/issues)

---

## ఇంకా సమస్యలు ఉన్నాయా?

పైన పేర్కొన్న పరిష్కారాలను ప్రయత్నించినా ఇంకా సమస్యలు ఎదురవుతుంటే:

1. **ఇప్పటికే ఉన్న సమస్యలను వెతకండి**: [GitHub సమస్యలు](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Discordలోని చర్చలను చూడండి**: [Discord చర్చలు](https://aka.ms/foundry/discord)
3. **కొత్త సమస్యను నమోదు చేయండి**: ఈ వివరాలను చేర్చండి:
   - మీ ఆపరేటింగ్ సిస్టమ్ మరియు సంస్కరణ
   - Python/R సంస్కరణ
   - దోష సందేశం (పూర్తి ట్రేస్‌బ్యాక్)
   - సమస్యను మళ్లీ సృష్టించడానికి దశలు
   - మీరు ఇప్పటికే ప్రయత్నించినవి

మీకు సహాయం చేయడానికి మేమున్నాం! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**అస్వీకరణ**:
ఈ పత్రం AI అనువాద సేవ [Co-op Translator](https://github.com/Azure/co-op-translator) ఉపయోగించి అనువదించబడింది. మేము ఖచ్చితత్వానికి ప్రయత్నిస్తున్నప్పటికీ, ఆటోమేటెడ్ అనువాదాలు తప్పులు లేదా అసమగ్రతలను కలిగి ఉండవచ్చు. దాని స్వదేశ భాషలో ఉన్న అసలు పత్రాన్ని అధికారం కలిగిన మూలంగా పరిగణించాలి. కీలకమైన సమాచారం కోసం, ప్రొఫెషనల్ మానవ అనువాదాన్ని సిఫారసు చేస్తాము. ఈ అనువాదం ఉపయోగం వల్ల కలిగే ఏవైనా అపార్థాలు లేదా తప్పుదారులు కోసం మేము బాధ్యత వహించము.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->