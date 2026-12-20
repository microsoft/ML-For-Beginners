# Руководство по устранению неполадок

Это руководство поможет решить распространённые проблемы при работе с учебной программой «Машинное обучение для начинающих». Если здесь нет решения вашей проблемы, загляните в раздел [Обсуждения в Discord](https://aka.ms/foundry/discord) или [создайте запрос](https://github.com/microsoft/ML-For-Beginners/issues).

## Содержание

- [Проблемы с установкой](#installation-issues)
- [Проблемы с блокнотами Jupyter](#jupyter-notebook-issues)
- [Проблемы с пакетами Python](#python-package-issues)
- [Проблемы со средой R](#r-environment-issues)
- [Проблемы с приложением викторин](#quiz-application-issues)
- [Проблемы с данными и путями к файлам](#data-and-file-path-issues)
- [Распространённые сообщения об ошибках](#common-error-messages)
- [Проблемы с производительностью](#performance-issues)
- [Среда и конфигурация](#environment-and-configuration)

---

## Проблемы с установкой

### Установка Python

**Проблема**: `python: command not found`

**Решение**:
1. Установите Python версии 3.11 или выше с сайта [python.org](https://www.python.org/downloads/)
2. Проверьте установку: `python --version` или `python3 --version`
3. в macOS/в Linux может потребоваться использовать `python3` вместо `python`

**Проблема**: Конфликты из-за нескольких версий Python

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

### Установка Jupyter

**Проблема**: `jupyter: command not found`

**Решение**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Проблема**: Jupyter не запускается в браузере

**Решение**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Установка R

**Проблема**: Не удаётся установить пакеты R

**Решение**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Проблема**: IRkernel недоступен в Jupyter

**Решение**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Проблемы с блокнотами Jupyter

### Проблемы с ядром

**Проблема**: Ядро постоянно завершает работу или перезапускается

**Решение**:
1. Перезапустите ядро: `Kernel → Restart`
2. Очистите вывод и перезапустите: `Kernel → Restart & Clear Output`
3. Проверьте, нет ли проблем с памятью (см. [Проблемы с производительностью](#performance-issues))
4. Попробуйте выполнять ячейки по отдельности, чтобы найти проблемный код

**Проблема**: Выбрано неправильное ядро Python

**Решение**:
1. Проверьте текущее ядро: `Kernel → Change Kernel`
2. Выберите правильную версию Python
3. Если нужного ядра нет, создайте его:
```bash
python -m ipykernel install --user --name=ml-env
```

**Проблема**: Ядро не запускается

**Решение**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Проблемы с ячейками блокнота

**Проблема**: Ячейки выполняются, но вывод не отображается

**Решение**:
1. Проверьте, продолжает ли выполняться ячейка (поищите `[*]` индикатор)
2. Перезапустите ядро и выполните все ячейки: `Kernel → Restart & Run All`
3. Проверьте консоль браузера на наличие ошибок JavaScript (F12)

**Проблема**: Не удаётся выполнить ячейки — при нажатии «Выполнить» ничего не происходит

**Решение**:
1. Проверьте, продолжает ли работать сервер Jupyter в терминале
2. Обновите страницу браузера
3. Закройте и снова откройте блокнот
4. Перезапустите сервер Jupyter

---

## Проблемы с пакетами Python

### Ошибки импорта

**Проблема**: `ModuleNotFoundError: No module named 'sklearn'`

**Решение**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Проблема**: `ImportError: cannot import name 'X' from 'sklearn'`

**Решение**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Конфликты версий

**Проблема**: Ошибки несовместимости версий пакетов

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

**Проблема**: `pip install` завершается с ошибками доступа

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

### Проблемы с загрузкой данных

**Проблема**: `FileNotFoundError` при загрузке CSV-файлов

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

## Проблемы со средой R

### Установка пакетов

**Проблема**: Не удаётся установить пакет из-за ошибок компиляции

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

**Проблема**: `tidyverse` не удаётся установить

**Решение**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Проблемы с RMarkdown

**Проблема**: Не удаётся выполнить рендеринг RMarkdown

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

## Проблемы с приложением викторин

### Сборка и установка

**Проблема**: `npm install` завершается с ошибкой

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

**Проблема**: Порт 8080 уже используется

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

### Ошибки сборки

**Проблема**: `npm run build` завершается с ошибкой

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

**Проблема**: Ошибки линтинга мешают сборке

**Решение**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Проблемы с данными и путями к файлам

### Проблемы с путями

**Проблема**: Файлы данных не найдены при запуске блокнотов

**Решение**:
1. **Всегда запускайте блокноты из содержащей их папки**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Проверьте относительные пути в коде**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **При необходимости используйте абсолютные пути**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Отсутствующие файлы данных

**Проблема**: Отсутствуют файлы наборов данных

**Решение**:
1. Проверьте, должны ли данные находиться в репозитории — большинство наборов данных включены
2. Для некоторых уроков может потребоваться скачать данные — проверьте README урока
3. Убедитесь, что вы получили последние изменения:
   ```bash
   git pull origin main
   ```

---

## Распространённые сообщения об ошибках

### Ошибки памяти

**Ошибка**: `MemoryError` или ядро завершает работу при обработке данных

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

### Предупреждения о сходимости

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

### Проблемы с построением графиков

**Проблема**: Графики не отображаются в Jupyter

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

**Проблема**: Графики Seaborn выглядят иначе или вызывают ошибки

**Решение**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Юникод/Ошибки кодировки

**Проблема**: `UnicodeDecodeError` при чтении файлов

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

## Проблемы с производительностью

### Медленное выполнение блокнота

**Проблема**: Блокноты выполняются очень медленно

**Решение**:
1. **Перезапустите ядро, чтобы освободить память**: `Kernel → Restart`
2. **Закройте неиспользуемые блокноты** чтобы освободить ресурсы
3. **Для тестирования используйте выборки меньшего размера**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Профилируйте код** чтобы найти узкие места:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Высокое потребление памяти

**Проблема**: В системе заканчивается память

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

### Проблемы с виртуальной средой

**Проблема**: Не удаётся активировать виртуальную среду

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

**Проблема**: Пакеты установлены, но не обнаруживаются в блокноте

**Решение**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Проблемы с Git

**Проблема**: Не удаётся получить последние изменения — конфликты слияния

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

**Проблема**: Блокноты Jupyter не открываются в VS Code

**Решение**:
1. Установите расширение Python в VS Code
2. Установите расширение Jupyter в VS Code
3. Выберите правильный интерпретатор Python: `Ctrl+Shift+P` → «Python: Select Interpreter»
4. Перезапустите VS Code

---

## Дополнительные ресурсы

- **Обсуждения в Discord**: [Задавайте вопросы и делитесь решениями в канале #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [Модули «Машинное обучение для начинающих»](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Видеоуроки**: [Плейлист на YouTube](https://aka.ms/ml-beginners-videos)
- **Отслеживание проблем**: [Сообщить об ошибках](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Проблемы не устранены?

Если вы попробовали приведённые выше решения, но проблема всё ещё возникает:

1. **Поищите существующие проблемы**: [Проблемы на GitHub](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Посмотрите обсуждения в Discord**: [Обсуждения в Discord](https://aka.ms/foundry/discord)
3. **Создайте новую проблему**: Укажите:
   - Операционную систему и её версию
   - Версию Python/Версию R
   - Сообщение об ошибке (полную трассировку стека)
   - Действия для воспроизведения проблемы
   - Что вы уже пробовали

Мы готовы помочь! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Отказ от ответственности**:
Этот документ был переведен с использованием сервиса машинного перевода [Co-op Translator](https://github.com/Azure/co-op-translator). Несмотря на наши усилия по обеспечению точности, имейте в виду, что автоматический перевод может содержать ошибки или неточности. Оригинальный документ на его исходном языке следует считать авторитетным источником. Для получения критически важной информации рекомендуется обратиться к профессиональному человеческому переводу. Мы не несем ответственности за любые недоразумения или неправильные толкования, возникшие в результате использования этого перевода.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->