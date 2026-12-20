# Водич за решавање проблема

Овај водич вам помаже да решите уобичајене проблеме при коришћењу наставног програма Machine Learning for Beginners. Ако овде не пронађете решење, погледајте наше [Discord дискусије](https://aka.ms/foundry/discord) или [пријавите проблем](https://github.com/microsoft/ML-For-Beginners/issues).

## Садржај

- [Проблеми са инсталацијом](#installation-issues)
- [Проблеми са Jupyter свескама](#jupyter-notebook-issues)
- [Проблеми са Python пакетима](#python-package-issues)
- [Проблеми са R окружењем](#r-environment-issues)
- [Проблеми са апликацијом за квизове](#quiz-application-issues)
- [Проблеми са подацима и путањама до датотека](#data-and-file-path-issues)
- [Уобичајене поруке о грешкама](#common-error-messages)
- [Проблеми са перформансама](#performance-issues)
- [Окружење и конфигурација](#environment-and-configuration)

---

## Проблеми са инсталацијом

### Инсталација Python-а

**Проблем**: `python: command not found`

**Решење**:
1. Инсталирајте Python 3.11 или новији са [python.org](https://www.python.org/downloads/)
2. Проверите инсталацију: `python --version` или `python3 --version`
3. На macOS-у/Linux-у, можда ћете морати да користите `python3` уместо `python`

**Проблем**: Више верзија Python-а изазива сукобе

**Решење**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Инсталација Jupyter-а

**Проблем**: `jupyter: command not found`

**Решење**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Проблем**: Jupyter се не покреће у прегледачу

**Решење**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Инсталација R-а

**Проблем**: R пакети не могу да се инсталирају

**Решење**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Проблем**: IRkernel није доступан у Jupyter-у

**Решење**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Проблеми са Jupyter свескама

### Проблеми са кернелом

**Проблем**: Кернел се стално гаси или поново покреће

**Решење**:
1. Поново покрените кернел: `Kernel → Restart`
2. Обришите излаз и поново покрените: `Kernel → Restart & Clear Output`
3. Проверите да ли има проблема са меморијом (погледајте [Проблеми са перформансама](#performance-issues))
4. Покушајте да покрећете ћелије једну по једну да бисте пронашли проблематичан код

**Проблем**: Изабран је погрешан Python кернел

**Решење**:
1. Проверите тренутни кернел: `Kernel → Change Kernel`
2. Изаберите исправну верзију Python-а
3. Ако кернел недостаје, направите га:
```bash
python -m ipykernel install --user --name=ml-env
```

**Проблем**: Кернел не може да се покрене

**Решење**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Проблеми са ћелијама свеске

**Проблем**: Ћелије се извршавају, али не приказују излаз

**Решење**:
1. Проверите да ли се ћелија још увек извршава (потражите `[*]` индикатор)
2. Поново покрените кернел и покрените све ћелије: `Kernel → Restart & Run All`
3. Проверите да ли у конзоли прегледача има JavaScript грешака (F12)

**Проблем**: Не могу да покренем ћелије — ништа се не дешава када кликнем на „Покрени“

**Решење**:
1. Проверите да ли Jupyter сервер и даље ради у терминалу
2. Освежите страницу прегледача
3. Затворите и поново отворите свеску
4. Поново покрените Jupyter сервер

---

## Проблеми са Python пакетима

### Грешке при увозу

**Проблем**: `ModuleNotFoundError: No module named 'sklearn'`

**Решење**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Проблем**: `ImportError: cannot import name 'X' from 'sklearn'`

**Решење**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Сукоби верзија

**Проблем**: Грешке због некомпатибилности верзија пакета

**Решење**:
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

**Проблем**: `pip install` није успело због грешака у дозволама

**Решење**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Проблеми са учитавањем података

**Проблем**: `FileNotFoundError` при учитавању CSV датотека

**Решење**:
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

## Проблеми са R окружењем

### Инсталација пакета

**Проблем**: Инсталација пакета не успева због грешака при компајлирању

**Решење**:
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

**Проблем**: `tidyverse` не може да се инсталира

**Решење**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Проблеми са RMarkdown-ом

**Проблем**: RMarkdown не може да се рендерује

**Решење**:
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

## Проблеми са апликацијом за квизове

### Изградња и инсталација

**Проблем**: `npm install` не успева

**Решење**:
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

**Проблем**: Порт 8080 се већ користи

**Решење**:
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

### Грешке при изградњи

**Проблем**: `npm run build` не успева

**Решење**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Проблем**: Грешке линтера онемогућавају изградњу

**Решење**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Проблеми са подацима и путањама до датотека

### Проблеми са путањама

**Проблем**: Датотеке са подацима нису пронађене при покретању свески

**Решење**:
1. **Увек покрећите свеске из директоријума у ком се налазе**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Проверите релативне путање у коду**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **По потреби користите апсолутне путање**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Недостају датотеке са подацима

**Проблем**: Недостају датотеке скупа података

**Решење**:
1. Проверите да ли подаци треба да буду у репозиторијуму — већина скупова података је укључена
2. За неке лекције можда је потребно преузети податке — погледајте README лекције
3. Проверите да ли сте преузели најновије измене:
   ```bash
   git pull origin main
   ```

---

## Уобичајене поруке о грешкама

### Грешке због меморије

**Грешка**: `MemoryError` или се кернел гаси при обради података

**Решење**:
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

### Упозорења о конвергенцији

**Упозорење**: `ConvergenceWarning: Maximum number of iterations reached`

**Решење**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Проблеми са графиконима

**Проблем**: Графикони се не приказују у Jupyter-у

**Решење**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Проблем**: Seaborn графикони изгледају другачије или изазивају грешке

**Решење**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Грешке у кодирању

**Проблем**: `UnicodeDecodeError` при читању датотека

**Решење**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Проблеми са перформансама

### Споро извршавање свеске

**Проблем**: Свеске се веома споро извршавају

**Решење**:
1. **Поново покрените кернел да бисте ослободили меморију**: `Kernel → Restart`
2. **Затворите свеске које не користите** да бисте ослободили ресурсе
3. **За тестирање користите мање узорке података**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Профилишите код** да бисте пронашли уска грла:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Велика потрошња меморије

**Проблем**: Систему понестаје меморије

**Решење**:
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

## Окружење и конфигурација

### Проблеми са виртуелним окружењем

**Проблем**: Виртуелно окружење се не активира

**Решење**:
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

**Проблем**: Пакети су инсталирани, али нису пронађени у свесци

**Решење**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Проблеми са Git-ом

**Проблем**: Не могу да преузмем најновије измене — сукоби при спајању

**Решење**:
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

### Интеграција са VS Code-ом

**Проблем**: Jupyter свеске се не отварају у VS Code-у

**Решење**:
1. Инсталирајте Python проширење у VS Code-у
2. Инсталирајте Jupyter проширење у VS Code-у
3. Изаберите исправан Python интерпретер: `Ctrl+Shift+P` → „Python: Select Interpreter“
4. Поново покрените VS Code

---

## Додатни ресурси

- **Discord дискусије**: [Поставите питања и поделите решења на каналу #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [модули курса ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Видео-упутства**: [YouTube плејлиста](https://aka.ms/ml-beginners-videos)
- **Праћење проблема**: [Пријавите грешке](https://github.com/microsoft/ML-For-Beginners/issues)

---

## И даље имате проблема?

Ако сте испробали наведена решења, а проблеми и даље постоје:

1. **Претражите постојеће проблеме**: [GitHub Issues](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Погледајте дискусије на Discord-у**: [Discord дискусије](https://aka.ms/foundry/discord)
3. **Отворите нови проблем**: Наведите:
   - оперативни систем и верзију
   - верзију Python-а/верзију R-а
   - поруку о грешци (потпун stack trace)
   - кораке за репродуковање проблема
   - шта сте већ испробали

Ту смо да помогнемо! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Изјава о одрицању одговорности**:
Овај документ је преведен коришћењем услуге за аутоматски превод [Co-op Translator](https://github.com/Azure/co-op-translator). Иако тежимо тачности, имајте у виду да аутоматски преводи могу садржати грешке или нетачности. Оригинални документ на његовом изворном језику треба сматрати ауторитативним извором. За критичне информације препоручује се професионални људски превод. Нисмо одговорни за било каква неспоразума или погрешна тумачења која произилазе из коришћења овог превода.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->