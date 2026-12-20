# Ръководство за отстраняване на проблеми

Това ръководство ще ви помогне да разрешите често срещани проблеми при работа с учебната програма „Машинно обучение за начинаещи“. Ако не намерите решение тук, разгледайте нашите [обсъждания в Discord](https://aka.ms/foundry/discord) или [отворете нов проблем](https://github.com/microsoft/ML-For-Beginners/issues).

## Съдържание

- [Проблеми с инсталирането](#installation-issues)
- [Проблеми с Jupyter Notebook](#jupyter-notebook-issues)
- [Проблеми с пакетите на Python](#python-package-issues)
- [Проблеми със средата на R](#r-environment-issues)
- [Проблеми с приложението за тестове](#quiz-application-issues)
- [Проблеми с данните и пътищата до файловете](#data-and-file-path-issues)
- [Често срещани съобщения за грешка](#common-error-messages)
- [Проблеми с производителността](#performance-issues)
- [Среда и конфигурация](#environment-and-configuration)

---

## Проблеми с инсталирането

### Инсталиране на Python

**Проблем**: `python: command not found`

**Решение**:
1. Инсталирайте Python 3.11 или по-нова версия от [python.org](https://www.python.org/downloads/)
2. Проверете инсталирането: `python --version` или `python3 --version`
3. В macOS/Linux може да се наложи да използвате `python3` вместо `python`

**Проблем**: Конфликти поради няколко версии на Python

**Решение**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Инсталиране на Jupyter

**Проблем**: `jupyter: command not found`

**Решение**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Проблем**: Jupyter не се отваря в браузъра

**Решение**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Инсталиране на R

**Проблем**: Пакетите на R не се инсталират

**Решение**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Проблем**: IRkernel не е наличен в Jupyter

**Решение**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Проблеми с Jupyter Notebook

### Проблеми с ядрата

**Проблем**: Ядрото постоянно спира или се рестартира

**Решение**:
1. Рестартирайте ядрото: `Kernel → Restart`
2. Изчистете изхода и рестартирайте: `Kernel → Restart & Clear Output`
3. Проверете за проблеми с паметта (вижте [Проблеми с производителността](#performance-issues))
4. Опитайте да изпълнявате клетките поотделно, за да откриете проблемния код

**Проблем**: Избрано е грешно ядро на Python

**Решение**:
1. Проверете текущото ядро: `Kernel → Change Kernel`
2. Изберете правилната версия на Python
3. Ако ядрото липсва, създайте го:
```bash
python -m ipykernel install --user --name=ml-env
```

**Проблем**: Ядрото не се стартира

**Решение**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Проблеми с клетките на Notebook

**Проблем**: Клетките се изпълняват, но резултатът не се показва

**Решение**:
1. Проверете дали клетката все още се изпълнява (потърсете `[*]` индикатора)
2. Рестартирайте ядрото и изпълнете всички клетки: `Kernel → Restart & Run All`
3. Проверете конзолата на браузъра за грешки в JavaScript (F12)

**Проблем**: Не мога да изпълня клетките — нищо не се случва при щракване върху „Изпълни“

**Решение**:
1. Проверете дали сървърът на Jupyter все още работи в терминала
2. Обновете страницата в браузъра
3. Затворете и отворете отново Notebook
4. Рестартирайте сървъра на Jupyter

---

## Проблеми с пакетите на Python

### Грешки при импортиране

**Проблем**: `ModuleNotFoundError: No module named 'sklearn'`

**Решение**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Проблем**: `ImportError: cannot import name 'X' from 'sklearn'`

**Решение**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Конфликти между версиите

**Проблем**: Грешки поради несъвместимост на версиите на пакетите

**Решение**:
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

**Проблем**: `pip install` се проваля с грешки за разрешенията

**Решение**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Проблеми със зареждането на данни

**Проблем**: `FileNotFoundError` при зареждане на CSV файлове

**Решение**:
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

## Проблеми със средата на R

### Инсталиране на пакети

**Проблем**: Инсталирането на пакет се проваля с грешки при компилиране

**Решение**:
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

**Проблем**: `tidyverse` не се инсталира

**Решение**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Проблеми с RMarkdown

**Проблем**: RMarkdown не се визуализира

**Решение**:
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

## Проблеми с приложението за тестове

### Компилиране и инсталиране

**Проблем**: `npm install` се проваля

**Решение**:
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

**Проблем**: Порт 8080 вече се използва

**Решение**:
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

### Грешки при компилиране

**Проблем**: `npm run build` се проваля

**Решение**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Проблем**: Грешки при проверката на кода възпрепятстват компилирането

**Решение**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Проблеми с данните и пътищата до файловете

### Проблеми с пътищата

**Проблем**: Файловете с данни не са открити при изпълнение на Notebook

**Решение**:
1. **Винаги изпълнявайте Notebook от директорията, в която се намира**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Проверете относителните пътища в кода**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **При необходимост използвайте абсолютни пътища**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Липсващи файлове с данни

**Проблем**: Липсват файлове с набори от данни

**Решение**:
1. Проверете дали данните трябва да са в хранилището — повечето набори от данни са включени
2. За някои уроци може да се наложи да изтеглите данни — проверете README файла на урока
3. Уверете се, че сте изтеглили последните промени:
   ```bash
   git pull origin main
   ```

---

## Често срещани съобщения за грешка

### Грешки, свързани с паметта

**Грешка**: `MemoryError` или ядрото спира при обработка на данни

**Решение**:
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

### Предупреждения за сходимост

**Предупреждение**: `ConvergenceWarning: Maximum number of iterations reached`

**Решение**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Проблеми с графиките

**Проблем**: Графиките не се показват в Jupyter

**Решение**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Проблем**: Графиките на Seaborn изглеждат различно или предизвикват грешки

**Решение**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Грешки при кодирането

**Проблем**: `UnicodeDecodeError` при четене на файлове

**Решение**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Проблеми с производителността

### Бавно изпълнение на Notebook

**Проблем**: Notebook се изпълняват много бавно

**Решение**:
1. **Рестартирайте ядрото, за да освободите памет**: `Kernel → Restart`
2. **Затворете Notebook, които не използвате** за да освободите ресурси
3. **Използвайте по-малки примерни набори от данни за тестване**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Анализирайте производителността на кода си** за да откриете тесните места:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Голямо използване на паметта

**Проблем**: Системата изчерпва паметта

**Решение**:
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

## Среда и конфигурация

### Проблеми с виртуалната среда

**Проблем**: Виртуалната среда не се активира

**Решение**:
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

**Проблем**: Пакетите са инсталирани, но не се откриват в Notebook

**Решение**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Проблеми с Git

**Проблем**: Не мога да изтегля последните промени — има конфликти при сливането

**Решение**:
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

### Интеграция с VS Code

**Проблем**: Jupyter Notebook не се отварят във VS Code

**Решение**:
1. Инсталирайте разширението Python във VS Code
2. Инсталирайте разширението Jupyter във VS Code
3. Изберете правилния интерпретатор на Python: `Ctrl+Shift+P` → „Python: Select Interpreter“
4. Рестартирайте VS Code

---

## Допълнителни ресурси

- **Обсъждания в Discord**: [Задавайте въпроси и споделяйте решения в канала #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [модулите за машинно обучение за начинаещи](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Видео уроци**: [Плейлист в YouTube](https://aka.ms/ml-beginners-videos)
- **Проследяване на проблеми**: [Докладвайте грешки](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Все още имате проблеми?

Ако сте изпробвали решенията по-горе, но проблемите продължават:

1. **Потърсете съществуващи проблеми**: [Проблеми в GitHub](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Проверете обсъжданията в Discord**: [Обсъждания в Discord](https://aka.ms/foundry/discord)
3. **Отворете нов проблем**: Включете:
   - Операционната си система и версията ѝ
   - Версията на Python/Версията на R
   - Съобщението за грешка (пълното проследяване на стека)
   - Стъпките за възпроизвеждане на проблема
   - Какво вече сте опитали

Тук сме, за да помогнем! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Отказ от отговорност**:
Този документ е преведен с помощта на AI преводачески услуга [Co-op Translator](https://github.com/Azure/co-op-translator). Въпреки че се стремим към точност, моля имайте предвид, че автоматизираните преводи могат да съдържат грешки или неточности. Оригиналният документ на неговия роден език трябва да се счита за авторитетен източник. За критична информация се препоръчва професионален човешки превод. Ние не носим отговорност за каквито и да е недоразумения или неправилни тълкувания, произтичащи от използването на този превод.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->