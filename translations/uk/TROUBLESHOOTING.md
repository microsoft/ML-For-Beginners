# Посібник з усунення неполадок

Цей посібник допоможе вам розв’язати поширені проблеми під час роботи з навчальною програмою Machine Learning for Beginners. Якщо тут ви не знайдете розв’язання, перегляньте наші [Обговорення в Discord](https://aka.ms/foundry/discord) або [створіть issue](https://github.com/microsoft/ML-For-Beginners/issues).

## Зміст

- [Проблеми з інсталяцією](#installation-issues)
- [Проблеми з ноутбуками Jupyter](#jupyter-notebook-issues)
- [Проблеми з пакетами Python](#python-package-issues)
- [Проблеми із середовищем R](#r-environment-issues)
- [Проблеми із застосунком вікторин](#quiz-application-issues)
- [Проблеми з даними та шляхами до файлів](#data-and-file-path-issues)
- [Поширені повідомлення про помилки](#common-error-messages)
- [Проблеми з продуктивністю](#performance-issues)
- [Середовище та конфігурація](#environment-and-configuration)

---

## Проблеми з інсталяцією

### Інсталяція Python

**Проблема**: `python: command not found`

**Рішення**:
1. Установіть Python 3.11 або новішої версії з [python.org](https://www.python.org/downloads/)
2. Перевірте інсталяцію: `python --version` або `python3 --version`
3. У macOS/Linux може знадобитися використовувати `python3` замість `python`

**Проблема**: Кілька версій Python спричиняють конфлікти

**Рішення**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Інсталяція Jupyter

**Проблема**: `jupyter: command not found`

**Рішення**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Проблема**: Jupyter не запускається у браузері

**Рішення**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Інсталяція R

**Проблема**: Не вдається встановити пакети R

**Рішення**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Проблема**: IRkernel недоступний у Jupyter

**Рішення**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Проблеми з ноутбуками Jupyter

### Проблеми з ядром

**Проблема**: Ядро постійно аварійно завершує роботу або перезапускається

**Рішення**:
1. Перезапустіть ядро: `Kernel → Restart`
2. Очистьте вивід і перезапустіть: `Kernel → Restart & Clear Output`
3. Перевірте, чи немає проблем із пам’яттю (див. [Проблеми з продуктивністю](#performance-issues))
4. Спробуйте запускати комірки окремо, щоб знайти проблемний код

**Проблема**: Вибрано неправильне ядро Python

**Рішення**:
1. Перевірте поточне ядро: `Kernel → Change Kernel`
2. Виберіть правильну версію Python
3. Якщо ядра немає, створіть його:
```bash
python -m ipykernel install --user --name=ml-env
```

**Проблема**: Ядро не запускається

**Рішення**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Проблеми з комірками ноутбука

**Проблема**: Комірки виконуються, але вивід не відображається

**Рішення**:
1. Перевірте, чи комірка ще виконується (знайдіть `[*]` індикатор)
2. Перезапустіть ядро й виконайте всі комірки: `Kernel → Restart & Run All`
3. Перевірте консоль браузера на наявність помилок JavaScript (F12)

**Проблема**: Не вдається виконати комірки — натискання кнопки «Run» не дає результату

**Рішення**:
1. Перевірте, чи сервер Jupyter досі працює в терміналі
2. Оновіть сторінку браузера
3. Закрийте й знову відкрийте ноутбук
4. Перезапустіть сервер Jupyter

---

## Проблеми з пакетами Python

### Помилки імпорту

**Проблема**: `ModuleNotFoundError: No module named 'sklearn'`

**Рішення**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Проблема**: `ImportError: cannot import name 'X' from 'sklearn'`

**Рішення**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Конфлікти версій

**Проблема**: Помилки несумісності версій пакетів

**Рішення**:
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

**Проблема**: `pip install` завершується з помилками доступу

**Рішення**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Проблеми із завантаженням даних

**Проблема**: `FileNotFoundError` під час завантаження файлів CSV

**Рішення**:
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

## Проблеми із середовищем R

### Інсталяція пакетів

**Проблема**: Не вдається встановити пакет через помилки компіляції

**Рішення**:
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

**Проблема**: `tidyverse` не встановлюється

**Рішення**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Проблеми з RMarkdown

**Проблема**: Не вдається сформувати документ RMarkdown

**Рішення**:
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

## Проблеми із застосунком вікторин

### Збірка та інсталяція

**Проблема**: `npm install` завершується невдало

**Рішення**:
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

**Проблема**: Порт 8080 уже використовується

**Рішення**:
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

### Помилки збірки

**Проблема**: `npm run build` завершується невдало

**Рішення**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Проблема**: Помилки лінтингу перешкоджають збірці

**Рішення**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Проблеми з даними та шляхами до файлів

### Проблеми зі шляхами

**Проблема**: Не знайдено файли даних під час запуску ноутбуків

**Рішення**:
1. **Завжди запускайте ноутбуки з каталогу, у якому вони містяться**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Перевірте відносні шляхи в коді**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **За потреби використовуйте абсолютні шляхи**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Відсутні файли даних

**Проблема**: Файли набору даних відсутні

**Рішення**:
1. Перевірте, чи мають дані бути в репозиторії — більшість наборів даних уже включено
2. Для деяких уроків може знадобитися завантажити дані — перегляньте README уроку
3. Переконайтеся, що отримали останні зміни:
   ```bash
   git pull origin main
   ```

---

## Поширені повідомлення про помилки

### Помилки пам’яті

**Помилка**: `MemoryError` або ядро завершує роботу під час обробки даних

**Рішення**:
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

### Попередження про збіжність

**Попередження**: `ConvergenceWarning: Maximum number of iterations reached`

**Рішення**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Проблеми з побудовою графіків

**Проблема**: Графіки не відображаються в Jupyter

**Рішення**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Проблема**: Графіки Seaborn виглядають інакше або спричиняють помилки

**Рішення**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Помилки кодування

**Проблема**: `UnicodeDecodeError` під час читання файлів

**Рішення**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Проблеми з продуктивністю

### Повільне виконання ноутбука

**Проблема**: Ноутбуки виконуються дуже повільно

**Рішення**:
1. **Перезапустіть ядро, щоб звільнити пам’ять**: `Kernel → Restart`
2. **Закрийте невикористовувані ноутбуки** щоб звільнити ресурси
3. **Для тестування використовуйте менші вибірки даних**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Профілюйте код** щоб знайти вузькі місця:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Високе споживання пам’яті

**Проблема**: У системі закінчується пам’ять

**Рішення**:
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

## Середовище та конфігурація

### Проблеми з віртуальним середовищем

**Проблема**: Не вдається активувати віртуальне середовище

**Рішення**:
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

**Проблема**: Пакети встановлено, але їх не знайдено в ноутбуці

**Рішення**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Проблеми з Git

**Проблема**: Не вдається отримати останні зміни — конфлікти злиття

**Рішення**:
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

### Інтеграція з VS Code

**Проблема**: Не вдається відкрити ноутбуки Jupyter у VS Code

**Рішення**:
1. Установіть розширення Python у VS Code
2. Установіть розширення Jupyter у VS Code
3. Виберіть правильний інтерпретатор Python: `Ctrl+Shift+P` → «Python: Select Interpreter»
4. Перезапустіть VS Code

---

## Додаткові ресурси

- **Обговорення в Discord**: [Ставте запитання й діліться рішеннями в каналі #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [Модулі ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Відеоуроки**: [Плейлист YouTube](https://aka.ms/ml-beginners-videos)
- **Система відстеження проблем**: [Повідомити про помилки](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Проблеми не зникли?

Якщо ви спробували наведені вище рішення, але проблеми досі виникають:

1. **Пошукайте серед наявних проблем**: [Проблеми на GitHub](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Перегляньте обговорення в Discord**: [Обговорення в Discord](https://aka.ms/foundry/discord)
3. **Створіть новий issue**: Додайте таку інформацію:
   - Ваша операційна система та її версія
   - Версія Python/Версія R
   - Повідомлення про помилку (повний журнал трасування)
   - Кроки для відтворення проблеми
   - Що ви вже пробували

Ми готові допомогти! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Відмова від відповідальності**:
Цей документ було перекладено за допомогою сервісу штучного інтелекту для перекладу [Co-op Translator](https://github.com/Azure/co-op-translator). Хоча ми прагнемо до точності, будь ласка, майте на увазі, що автоматичні переклади можуть містити помилки або неточності. Оригінальний документ рідною мовою слід вважати авторитетним джерелом. Для критично важливої інформації рекомендується професійний людський переклад. Ми не несемо відповідальності за будь-які непорозуміння або неправильні тлумачення, що виникли внаслідок використання цього перекладу.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->