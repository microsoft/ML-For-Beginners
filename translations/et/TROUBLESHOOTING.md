# Tõrkeotsingu juhend

See juhend aitab lahendada levinud probleeme, mis võivad tekkida algajatele mõeldud masinõppe õppekava läbimisel. Kui te siit lahendust ei leia, vaadake palun meie [Discordi arutelusid](https://aka.ms/foundry/discord) või [teatage probleemist](https://github.com/microsoft/ML-For-Beginners/issues).

## Sisukord

- [Paigaldamisega seotud probleemid](#installation-issues)
- [Jupyter Notebooki probleemid](#jupyter-notebook-issues)
- [Pythoni pakettidega seotud probleemid](#python-package-issues)
- [R-keskkonna probleemid](#r-environment-issues)
- [Viktoriinirakenduse probleemid](#quiz-application-issues)
- [Andmete ja failiteede probleemid](#data-and-file-path-issues)
- [Levinud veateated](#common-error-messages)
- [Jõudlusprobleemid](#performance-issues)
- [Keskkond ja konfiguratsioon](#environment-and-configuration)

---

## Paigaldamisega seotud probleemid

### Pythoni paigaldamine

**Probleem**: `python: command not found`

**Lahendus**:
1. Paigaldage Python 3.11 või uuem versioon saidilt [python.org](https://www.python.org/downloads/)
2. Kontrollige paigaldust: `python --version` või `python3 --version`
3. macOS-is/Linuxis peate võib-olla kasutama `python3` asemel `python`

**Probleem**: Mitu Pythoni versiooni põhjustavad konflikte

**Lahendus**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Jupyteri paigaldamine

**Probleem**: `jupyter: command not found`

**Lahendus**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Probleem**: Jupyter ei avane brauseris

**Lahendus**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### R-i paigaldamine

**Probleem**: R-i pakette ei õnnestu paigaldada

**Lahendus**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Probleem**: IRkernel pole Jupyteris saadaval

**Lahendus**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Jupyter Notebooki probleemid

### Kerneli probleemid

**Probleem**: Kernel jookseb pidevalt kokku või taaskäivitub

**Lahendus**:
1. Taaskäivitage kernel: `Kernel → Restart`
2. Tühjendage väljund ja taaskäivitage: `Kernel → Restart & Clear Output`
3. Kontrollige mäluprobleeme (vt [Jõudlusprobleemid](#performance-issues))
4. Probleemse koodi tuvastamiseks proovige käivitada lahtreid ükshaaval

**Probleem**: Valitud on vale Pythoni kernel

**Lahendus**:
1. Kontrollige praegust kernelit: `Kernel → Change Kernel`
2. Valige õige Pythoni versioon
3. Kui kernel puudub, looge see:
```bash
python -m ipykernel install --user --name=ml-env
```

**Probleem**: Kernel ei käivitu

**Lahendus**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Märkmiku lahtrite probleemid

**Probleem**: Lahtrid töötavad, kuid väljundit ei kuvata

**Lahendus**:
1. Kontrollige, kas lahter töötab endiselt (otsige `[*]` tähist)
2. Taaskäivitage kernel ja käivitage kõik lahtrid: `Kernel → Restart & Run All`
3. Kontrollige brauseri konsoolist JavaScripti vigu (F12)

**Probleem**: Lahtrite käivitamine ei õnnestu – nupul „Käivita“ klõpsamisel ei juhtu midagi

**Lahendus**:
1. Kontrollige, kas Jupyteri server töötab terminalis endiselt
2. Värskendage brauseri lehte
3. Sulgege märkmik ja avage see uuesti
4. Taaskäivitage Jupyteri server

---

## Pythoni pakettidega seotud probleemid

### Importimise vead

**Probleem**: `ModuleNotFoundError: No module named 'sklearn'`

**Lahendus**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Probleem**: `ImportError: cannot import name 'X' from 'sklearn'`

**Lahendus**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Versioonikonfliktid

**Probleem**: Pakettide versioonide ühildumatuse vead

**Lahendus**:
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

**Probleem**: `pip install` annab õiguste vea

**Lahendus**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Andmete laadimise probleemid

**Probleem**: `FileNotFoundError` CSV-failide laadimisel

**Lahendus**:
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

## R-keskkonna probleemid

### Pakettide paigaldamine

**Probleem**: Paketi paigaldamine nurjub kompileerimisvigade tõttu

**Lahendus**:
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

**Probleem**: `tidyverse` ei paigaldu

**Lahendus**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### RMarkdowni probleemid

**Probleem**: RMarkdowni renderdamine ei õnnestu

**Lahendus**:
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

## Viktoriinirakenduse probleemid

### Järk ja paigaldamine

**Probleem**: `npm install` nurjub

**Lahendus**:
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

**Probleem**: Port 8080 on juba kasutusel

**Lahendus**:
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

### Järgu vead

**Probleem**: `npm run build` nurjub

**Lahendus**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Probleem**: Lintimise vead takistavad järgu loomist

**Lahendus**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Andmete ja failiteede probleemid

### Teeprobleemid

**Probleem**: Märkmike käivitamisel ei leita andmefaile

**Lahendus**:
1. **Käivitage märkmikud alati nende asukohakaustast**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Kontrollige koodis suhtelisi failiteid**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Vajaduse korral kasutage absoluutseid failiteid**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Puuduvad andmefailid

**Probleem**: Andmestikufailid puuduvad

**Lahendus**:
1. Kontrollige, kas andmed peaksid olema hoidlas – enamik andmestikke on kaasas
2. Mõne õppetunni jaoks tuleb andmed alla laadida – vaadake õppetunni README-faili
3. Veenduge, et olete hankinud uusimad muudatused:
   ```bash
   git pull origin main
   ```

---

## Levinud veateated

### Mäluga seotud vead

**Viga**: `MemoryError` või kernel jookseb andmete töötlemisel kokku

**Lahendus**:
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

### Koondumishoiatused

**Hoiatus**: `ConvergenceWarning: Maximum number of iterations reached`

**Lahendus**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Graafikute kuvamise probleemid

**Probleem**: Jupyteris graafikuid ei kuvata

**Lahendus**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Probleem**: Seaborniga loodud graafikud näevad teistsugused välja või põhjustavad vigu

**Lahendus**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode'i/kodeeringuvead

**Probleem**: `UnicodeDecodeError` failide lugemisel

**Lahendus**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Jõudlusprobleemid

### Märkmiku aeglane käivitamine

**Probleem**: Märkmikud töötavad väga aeglaselt

**Lahendus**:
1. **Vaba mälu vabastamiseks taaskäivitage kernel**: `Kernel → Restart`
2. **Sulgege kasutamata märkmikud** ressursside vabastamiseks
3. **Kasutage testimisel väiksemaid andmenäidiseid**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Profileerige oma koodi** kitsaskohtade leidmiseks:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Suur mälukasutus

**Probleem**: Süsteemi mälu hakkab otsa saama

**Lahendus**:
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

## Keskkond ja konfiguratsioon

### Virtuaalkeskkonna probleemid

**Probleem**: Virtuaalkeskkond ei aktiveeru

**Lahendus**:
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

**Probleem**: Paketid on paigaldatud, kuid neid ei leita märkmikust

**Lahendus**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Giti probleemid

**Probleem**: Uusimate muudatuste tõmbamine ei õnnestu – ühendamiskonfliktid

**Lahendus**:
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

### VS Code'i integratsioon

**Probleem**: Jupyteri märkmikud ei avane VS Code'is

**Lahendus**:
1. Paigaldage VS Code'is Pythoni laiendus
2. Paigaldage VS Code'is Jupyteri laiendus
3. Valige õige Pythoni interpretaator: `Ctrl+Shift+P` → „Python: Select Interpreter“
4. Taaskäivitage VS Code

---

## Lisaressursid

- **Discordi arutelud**: [Esitage küsimusi ja jagage lahendusi kanalis #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [Algajatele mõeldud masinõppe moodulid](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Videoõpetused**: [YouTube'i esitusloend](https://aka.ms/ml-beginners-videos)
- **Probleemide jälgija**: [Teatage vigadest](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Probleemid ei lahene ikka?

Kui olete ülaltoodud lahendusi proovinud, kuid probleemid püsivad:

1. **Otsige olemasolevatest probleemiteadetest**: [GitHubi probleemiteated](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Vaadake Discordi arutelusid**: [Discordi arutelud](https://aka.ms/foundry/discord)
3. **Avage uus probleemiteade**: Lisage järgmine teave:
   - Teie operatsioonisüsteem ja versioon
   - Pythoni/R-i versioon
   - Veateade (täielik virnajälg)
   - Probleemi taastekitamise juhised
   - Mida olete juba proovinud

Oleme siin, et aidata! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->