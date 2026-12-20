# Guida alla risoluzione dei problemi

Questa guida ti aiuta a risolvere i problemi più comuni durante l'utilizzo del programma Machine Learning for Beginners. Se qui non trovi una soluzione, consulta le nostre [discussioni su Discord](https://aka.ms/foundry/discord) oppure [apri una segnalazione](https://github.com/microsoft/ML-For-Beginners/issues).

## Indice

- [Problemi di installazione](#installation-issues)
- [Problemi con i notebook Jupyter](#jupyter-notebook-issues)
- [Problemi con i pacchetti Python](#python-package-issues)
- [Problemi con l'ambiente R](#r-environment-issues)
- [Problemi con l'applicazione dei quiz](#quiz-application-issues)
- [Problemi relativi a dati e percorsi dei file](#data-and-file-path-issues)
- [Messaggi di errore comuni](#common-error-messages)
- [Problemi di prestazioni](#performance-issues)
- [Ambiente e configurazione](#environment-and-configuration)

---

## Problemi di installazione

### Installazione di Python

**Problema**: `python: command not found`

**Soluzione**:
1. Installa Python 3.11 o versione successiva da [python.org](https://www.python.org/downloads/)
2. Verifica l'installazione: `python --version` oppure `python3 --version`
3. Su macOS/Linux, potrebbe essere necessario usare `python3` al posto di `python`

**Problema**: Più versioni di Python causano conflitti

**Soluzione**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Installazione di Jupyter

**Problema**: `jupyter: command not found`

**Soluzione**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Problema**: Jupyter non si avvia nel browser

**Soluzione**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Installazione di R

**Problema**: Impossibile installare i pacchetti R

**Soluzione**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Problema**: IRkernel non è disponibile in Jupyter

**Soluzione**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Problemi con i notebook Jupyter

### Problemi con il kernel

**Problema**: Il kernel continua a interrompersi o riavviarsi

**Soluzione**:
1. Riavvia il kernel: `Kernel → Restart`
2. Cancella l'output e riavvia: `Kernel → Restart & Clear Output`
3. Verifica la presenza di problemi di memoria (vedi [Problemi di prestazioni](#performance-issues))
4. Prova a eseguire le celle singolarmente per individuare il codice problematico

**Problema**: È selezionato il kernel Python sbagliato

**Soluzione**:
1. Controlla il kernel attuale: `Kernel → Change Kernel`
2. Seleziona la versione corretta di Python
3. Se manca il kernel, crealo:
```bash
python -m ipykernel install --user --name=ml-env
```

**Problema**: Il kernel non si avvia

**Soluzione**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Problemi con le celle del notebook

**Problema**: Le celle vengono eseguite, ma non mostrano l'output

**Soluzione**:
1. Verifica se la cella è ancora in esecuzione (cerca l' `[*]` indicatore)
2. Riavvia il kernel ed esegui tutte le celle: `Kernel → Restart & Run All`
3. Controlla nella console del browser la presenza di errori JavaScript (F12)

**Problema**: Impossibile eseguire le celle: nessuna risposta quando si fa clic su "Esegui"

**Soluzione**:
1. Verifica che il server Jupyter sia ancora in esecuzione nel terminale
2. Aggiorna la pagina del browser
3. Chiudi e riapri il notebook
4. Riavvia il server Jupyter

---

## Problemi con i pacchetti Python

### Errori di importazione

**Problema**: `ModuleNotFoundError: No module named 'sklearn'`

**Soluzione**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Problema**: `ImportError: cannot import name 'X' from 'sklearn'`

**Soluzione**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Conflitti tra versioni

**Problema**: Errori di incompatibilità tra le versioni dei pacchetti

**Soluzione**:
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

**Problema**: `pip install` genera errori di autorizzazione

**Soluzione**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Problemi di caricamento dei dati

**Problema**: `FileNotFoundError` durante il caricamento di file CSV

**Soluzione**:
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

## Problemi con l'ambiente R

### Installazione dei pacchetti

**Problema**: L'installazione dei pacchetti non riesce a causa di errori di compilazione

**Soluzione**:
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

**Problema**: `tidyverse` non si installa

**Soluzione**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Problemi con RMarkdown

**Problema**: RMarkdown non viene renderizzato

**Soluzione**:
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

## Problemi con l'applicazione dei quiz

### Compilazione e installazione

**Problema**: `npm install` non riesce

**Soluzione**:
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

**Problema**: La porta 8080 è già in uso

**Soluzione**:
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

### Errori di compilazione

**Problema**: `npm run build` non riesce

**Soluzione**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Problema**: Errori di linting che impediscono la compilazione

**Soluzione**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Problemi relativi a dati e percorsi dei file

### Problemi relativi ai percorsi

**Problema**: File di dati non trovati durante l'esecuzione dei notebook

**Soluzione**:
1. **Esegui sempre i notebook dalla directory che li contiene**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Controlla i percorsi relativi nel codice**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Se necessario, usa percorsi assoluti**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### File di dati mancanti

**Problema**: Mancano i file del dataset

**Soluzione**:
1. Verifica se i dati devono essere presenti nel repository: la maggior parte dei dataset è inclusa
2. Per alcune lezioni potrebbe essere necessario scaricare i dati: consulta il README della lezione
3. Assicurati di aver scaricato le modifiche più recenti:
   ```bash
   git pull origin main
   ```

---

## Messaggi di errore comuni

### Errori di memoria

**Errore**: `MemoryError` oppure il kernel si interrompe durante l'elaborazione dei dati

**Soluzione**:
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

### Avvisi di mancata convergenza

**Avviso**: `ConvergenceWarning: Maximum number of iterations reached`

**Soluzione**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Problemi con i grafici

**Problema**: I grafici non vengono visualizzati in Jupyter

**Soluzione**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Problema**: I grafici Seaborn hanno un aspetto diverso o generano errori

**Soluzione**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Errori di codifica

**Problema**: `UnicodeDecodeError` durante la lettura dei file

**Soluzione**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Problemi di prestazioni

### Esecuzione lenta dei notebook

**Problema**: I notebook vengono eseguiti molto lentamente

**Soluzione**:
1. **Riavvia il kernel per liberare memoria**: `Kernel → Restart`
2. **Chiudi i notebook che non usi** per liberare risorse
3. **Usa campioni di dati più piccoli per i test**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Esegui il profiling del codice** per individuare i colli di bottiglia:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Utilizzo elevato della memoria

**Problema**: Il sistema sta esaurendo la memoria

**Soluzione**:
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

## Ambiente e configurazione

### Problemi con gli ambienti virtuali

**Problema**: L'ambiente virtuale non si attiva

**Soluzione**:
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

**Problema**: I pacchetti sono installati, ma non vengono trovati nel notebook

**Soluzione**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Problemi con Git

**Problema**: Impossibile scaricare le modifiche più recenti: conflitti di merge

**Soluzione**:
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

### Integrazione con VS Code

**Problema**: I notebook Jupyter non si aprono in VS Code

**Soluzione**:
1. Installa l'estensione Python in VS Code
2. Installa l'estensione Jupyter in VS Code
3. Seleziona l'interprete Python corretto: `Ctrl+Shift+P` → "Python: Seleziona interprete"
4. Riavvia VS Code

---

## Risorse aggiuntive

- **Discussioni su Discord**: [Fai domande e condividi soluzioni nel canale #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [moduli di ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Video tutorial**: [Playlist YouTube](https://aka.ms/ml-beginners-videos)
- **Sistema di tracciamento dei problemi**: [Segnala bug](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Hai ancora problemi?

Se hai provato le soluzioni qui sopra e continui ad avere problemi:

1. **Cerca tra i problemi già segnalati**: [Problemi su GitHub](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Consulta le discussioni su Discord**: [Discussioni su Discord](https://aka.ms/foundry/discord)
3. **Apri una nuova segnalazione**: Includi:
   - Il sistema operativo e la versione
   - La versione di Python/La versione di R
   - Il messaggio di errore (il traceback completo)
   - I passaggi per riprodurre il problema
   - Cosa hai già provato

Siamo qui per aiutarti! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->