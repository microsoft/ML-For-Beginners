# Przewodnik rozwiązywania problemów

Ten przewodnik pomoże Ci rozwiązać typowe problemy napotykane podczas pracy z programem nauczania Machine Learning for Beginners. Jeśli nie znajdziesz tutaj rozwiązania, sprawdź nasze [dyskusje na Discordzie](https://aka.ms/foundry/discord) lub [zgłoś problem](https://github.com/microsoft/ML-For-Beginners/issues).

## Spis treści

- [Problemy z instalacją](#installation-issues)
- [Problemy z notatnikami Jupyter](#jupyter-notebook-issues)
- [Problemy z pakietami Pythona](#python-package-issues)
- [Problemy ze środowiskiem R](#r-environment-issues)
- [Problemy z aplikacją quizową](#quiz-application-issues)
- [Problemy z danymi i ścieżkami do plików](#data-and-file-path-issues)
- [Typowe komunikaty o błędach](#common-error-messages)
- [Problemy z wydajnością](#performance-issues)
- [Środowisko i konfiguracja](#environment-and-configuration)

---

## Problemy z instalacją

### Instalacja Pythona

**Problem**: `python: command not found`

**Rozwiązanie**:
1. Zainstaluj Pythona 3.11 lub nowszego ze strony [python.org](https://www.python.org/downloads/)
2. Sprawdź instalację: `python --version` lub `python3 --version`
3. W systemach macOS/Linuxie może być konieczne użycie `python3` zamiast `python`

**Problem**: Konflikty spowodowane wieloma wersjami Pythona

**Rozwiązanie**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Instalacja Jupyter

**Problem**: `jupyter: command not found`

**Rozwiązanie**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Problem**: Jupyter nie uruchamia się w przeglądarce

**Rozwiązanie**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Instalacja R

**Problem**: Nie można zainstalować pakietów R

**Rozwiązanie**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Problem**: IRkernel jest niedostępny w Jupyter

**Rozwiązanie**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Problemy z notatnikami Jupyter

### Problemy z jądrem

**Problem**: Jądro ciągle przestaje działać lub uruchamia się ponownie

**Rozwiązanie**:
1. Uruchom ponownie jądro: `Kernel → Restart`
2. Wyczyść wyniki i uruchom ponownie: `Kernel → Restart & Clear Output`
3. Sprawdź, czy nie ma problemów z pamięcią (zobacz [Problemy z wydajnością](#performance-issues))
4. Spróbuj uruchamiać komórki pojedynczo, aby zidentyfikować problematyczny kod

**Problem**: Wybrano nieprawidłowe jądro Pythona

**Rozwiązanie**:
1. Sprawdź bieżące jądro: `Kernel → Change Kernel`
2. Wybierz właściwą wersję Pythona
3. Jeśli brakuje jądra, utwórz je:
```bash
python -m ipykernel install --user --name=ml-env
```

**Problem**: Jądro nie uruchamia się

**Rozwiązanie**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Problemy z komórkami notatnika

**Problem**: Komórki są wykonywane, ale nie wyświetlają wyników

**Rozwiązanie**:
1. Sprawdź, czy komórka nadal jest wykonywana (poszukaj `[*]` wskaźnika)
2. Uruchom ponownie jądro i wykonaj wszystkie komórki: `Kernel → Restart & Run All`
3. Sprawdź konsolę przeglądarki pod kątem błędów JavaScript (F12)

**Problem**: Nie można uruchomić komórek — kliknięcie przycisku „Uruchom” nie przynosi reakcji

**Rozwiązanie**:
1. Sprawdź, czy serwer Jupyter nadal działa w terminalu
2. Odśwież stronę przeglądarki
3. Zamknij i ponownie otwórz notatnik
4. Uruchom ponownie serwer Jupyter

---

## Problemy z pakietami Pythona

### Błędy importowania

**Problem**: `ModuleNotFoundError: No module named 'sklearn'`

**Rozwiązanie**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Problem**: `ImportError: cannot import name 'X' from 'sklearn'`

**Rozwiązanie**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Konflikty wersji

**Problem**: Błędy niezgodności wersji pakietów

**Rozwiązanie**:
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

**Problem**: `pip install` kończy się błędami uprawnień

**Rozwiązanie**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Problemy z wczytywaniem danych

**Problem**: `FileNotFoundError` podczas wczytywania plików CSV

**Rozwiązanie**:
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

## Problemy ze środowiskiem R

### Instalacja pakietów

**Problem**: Instalacja pakietu kończy się błędami kompilacji

**Rozwiązanie**:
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

**Problem**: `tidyverse` nie chce się zainstalować

**Rozwiązanie**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Problemy z RMarkdown

**Problem**: RMarkdown nie renderuje dokumentu

**Rozwiązanie**:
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

## Problemy z aplikacją quizową

### Kompilacja i instalacja

**Problem**: `npm install` kończy się niepowodzeniem

**Rozwiązanie**:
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

**Problem**: Port 8080 jest już używany

**Rozwiązanie**:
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

### Błędy kompilacji

**Problem**: `npm run build` kończy się niepowodzeniem

**Rozwiązanie**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Problem**: Błędy lintowania uniemożliwiają kompilację

**Rozwiązanie**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Problemy z danymi i ścieżkami do plików

### Problemy ze ścieżkami

**Problem**: Nie znaleziono plików danych podczas uruchamiania notatników

**Rozwiązanie**:
1. **Zawsze uruchamiaj notatniki z katalogu, w którym się znajdują**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Sprawdź ścieżki względne w kodzie**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **W razie potrzeby użyj ścieżek bezwzględnych**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Brakujące pliki danych

**Problem**: Brakuje plików zbioru danych

**Rozwiązanie**:
1. Sprawdź, czy dane powinny znajdować się w repozytorium — większość zbiorów danych jest dołączona
2. Niektóre lekcje mogą wymagać pobrania danych — sprawdź plik README lekcji
3. Upewnij się, że pobrano najnowsze zmiany:
   ```bash
   git pull origin main
   ```

---

## Typowe komunikaty o błędach

### Błędy pamięci

**Błąd**: `MemoryError` lub jądro przestaje działać podczas przetwarzania danych

**Rozwiązanie**:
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

### Ostrzeżenia o braku zbieżności

**Ostrzeżenie**: `ConvergenceWarning: Maximum number of iterations reached`

**Rozwiązanie**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Problemy z wykresami

**Problem**: Wykresy nie są wyświetlane w Jupyter

**Rozwiązanie**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Problem**: Wykresy Seaborn wyglądają inaczej lub powodują błędy

**Rozwiązanie**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Błędy kodowania

**Problem**: `UnicodeDecodeError` podczas odczytywania plików

**Rozwiązanie**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Problemy z wydajnością

### Powolne wykonywanie notatników

**Problem**: Notatniki działają bardzo wolno

**Rozwiązanie**:
1. **Uruchom ponownie jądro, aby zwolnić pamięć**: `Kernel → Restart`
2. **Zamknij nieużywane notatniki** aby zwolnić zasoby
3. **Do testów używaj mniejszych próbek danych**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Przeprowadź profilowanie kodu** aby znaleźć wąskie gardła:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Wysokie zużycie pamięci

**Problem**: W systemie zaczyna brakować pamięci

**Rozwiązanie**:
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

## Środowisko i konfiguracja

### Problemy ze środowiskami wirtualnymi

**Problem**: Nie można aktywować środowiska wirtualnego

**Rozwiązanie**:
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

**Problem**: Pakiety są zainstalowane, ale nie są dostępne w notatniku

**Rozwiązanie**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Problemy z Git

**Problem**: Nie można pobrać najnowszych zmian — konflikty scalania

**Rozwiązanie**:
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

### Integracja z VS Code

**Problem**: Nie można otworzyć notatników Jupyter w VS Code

**Rozwiązanie**:
1. Zainstaluj rozszerzenie Python w VS Code
2. Zainstaluj rozszerzenie Jupyter w VS Code
3. Wybierz właściwy interpreter Pythona: `Ctrl+Shift+P` → „Python: Select Interpreter”
4. Uruchom ponownie VS Code

---

## Dodatkowe zasoby

- **Dyskusje na Discordzie**: [Zadawaj pytania i dziel się rozwiązaniami na kanale #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [Moduły ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Samouczki wideo**: [Lista odtwarzania YouTube](https://aka.ms/ml-beginners-videos)
- **System zgłaszania problemów**: [Zgłaszaj błędy](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Nadal masz problemy?

Jeśli wypróbowano powyższe rozwiązania, a problemy nadal występują:

1. **Wyszukaj istniejące zgłoszenia**: [Zgłoszenia GitHub](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Sprawdź dyskusje na Discordzie**: [Dyskusje na Discordzie](https://aka.ms/foundry/discord)
3. **Otwórz nowe zgłoszenie**: Podaj:
   - system operacyjny i jego wersję
   - wersję Pythona/wersję R
   - komunikat o błędzie (pełny ślad stosu)
   - kroki pozwalające odtworzyć problem
   - co udało Ci się już wypróbować

Chętnie pomożemy! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->