# Guide de dépannage

Ce guide vous aide à résoudre les problèmes courants rencontrés avec le programme Machine Learning for Beginners. Si vous ne trouvez pas de solution ici, consultez également nos [discussions sur Discord](https://aka.ms/foundry/discord) ou [signalez un problème](https://github.com/microsoft/ML-For-Beginners/issues).

## Table des matières

- [Problèmes d’installation](#installation-issues)
- [Problèmes liés aux notebooks Jupyter](#jupyter-notebook-issues)
- [Problèmes liés aux packages Python](#python-package-issues)
- [Problèmes liés à l’environnement R](#r-environment-issues)
- [Problèmes liés à l’application de quiz](#quiz-application-issues)
- [Problèmes liés aux données et aux chemins d’accès aux fichiers](#data-and-file-path-issues)
- [Messages d’erreur courants](#common-error-messages)
- [Problèmes de performances](#performance-issues)
- [Environnement et configuration](#environment-and-configuration)

---

## Problèmes d’installation

### Installation de Python

**Problème**: `python: command not found`

**Solution**:
1. Installez Python 3.11 ou une version ultérieure depuis [python.org](https://www.python.org/downloads/)
2. Vérifiez l’installation : `python --version` ou `python3 --version`
3. Sur macOS/Linux, vous devrez peut-être utiliser `python3` à la place de `python`

**Problème**: Plusieurs versions de Python provoquent des conflits

**Solution**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Installation de Jupyter

**Problème**: `jupyter: command not found`

**Solution**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Problème**: Jupyter ne se lance pas dans le navigateur

**Solution**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Installation de R

**Problème**: Les packages R ne s’installent pas

**Solution**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Problème**: IRkernel n’est pas disponible dans Jupyter

**Solution**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Problèmes liés aux notebooks Jupyter

### Problèmes liés au noyau

**Problème**: Le noyau cesse de fonctionner ou redémarre sans cesse

**Solution**:
1. Redémarrez le noyau : `Kernel → Restart`
2. Effacez les résultats et redémarrez : `Kernel → Restart & Clear Output`
3. Vérifiez s’il y a des problèmes de mémoire (voir [Problèmes de performances](#performance-issues))
4. Essayez d’exécuter les cellules individuellement pour repérer le code problématique

**Problème**: Le mauvais noyau Python est sélectionné

**Solution**:
1. Vérifiez le noyau actuel : `Kernel → Change Kernel`
2. Sélectionnez la bonne version de Python
3. Si le noyau est absent, créez-le :
```bash
python -m ipykernel install --user --name=ml-env
```

**Problème**: Le noyau ne démarre pas

**Solution**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Problèmes liés aux cellules du notebook

**Problème**: Les cellules s’exécutent, mais aucun résultat ne s’affiche

**Solution**:
1. Vérifiez si la cellule est toujours en cours d’exécution (repérez l’ `[*]` indicateur)
2. Redémarrez le noyau et exécutez toutes les cellules : `Kernel → Restart & Run All`
3. Vérifiez les erreurs JavaScript dans la console du navigateur (F12)

**Problème**: Impossible d’exécuter les cellules : aucun résultat lorsque vous cliquez sur « Exécuter »

**Solution**:
1. Vérifiez si le serveur Jupyter fonctionne toujours dans le terminal
2. Actualisez la page du navigateur
3. Fermez puis rouvrez le notebook
4. Redémarrez le serveur Jupyter

---

## Problèmes liés aux packages Python

### Erreurs d’importation

**Problème**: `ModuleNotFoundError: No module named 'sklearn'`

**Solution**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Problème**: `ImportError: cannot import name 'X' from 'sklearn'`

**Solution**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Conflits de versions

**Problème**: Erreurs d’incompatibilité de versions de packages

**Solution**:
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

**Problème**: `pip install` échoue avec des erreurs d’autorisation

**Solution**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Problèmes de chargement des données

**Problème**: `FileNotFoundError` lors du chargement de fichiers CSV

**Solution**:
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

## Problèmes liés à l’environnement R

### Installation de packages

**Problème**: L’installation du package échoue avec des erreurs de compilation

**Solution**:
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

**Problème**: `tidyverse` ne s’installe pas

**Solution**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Problèmes liés à RMarkdown

**Problème**: Le rendu de RMarkdown échoue

**Solution**:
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

## Problèmes liés à l’application de quiz

### Compilation et installation

**Problème**: `npm install` échoue

**Solution**:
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

**Problème**: Le port 8080 est déjà utilisé

**Solution**:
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

### Erreurs de compilation

**Problème**: `npm run build` échoue

**Solution**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Problème**: Des erreurs de lint empêchent la compilation

**Solution**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Problèmes liés aux données et aux chemins d’accès aux fichiers

### Problèmes de chemins d’accès

**Problème**: Les fichiers de données sont introuvables lors de l’exécution des notebooks

**Solution**:
1. **Exécutez toujours les notebooks depuis le répertoire qui les contient**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Vérifiez les chemins relatifs dans le code**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Utilisez des chemins absolus si nécessaire**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Fichiers de données manquants

**Problème**: Les fichiers de jeux de données sont manquants

**Solution**:
1. Vérifiez si les données doivent se trouver dans le dépôt : la plupart des jeux de données y sont inclus
2. Certaines leçons peuvent nécessiter le téléchargement de données : consultez le README de la leçon
3. Assurez-vous d’avoir récupéré les dernières modifications :
   ```bash
   git pull origin main
   ```

---

## Messages d’erreur courants

### Erreurs de mémoire

**Erreur**: `MemoryError` ou le noyau cesse de fonctionner lors du traitement des données

**Solution**:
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

### Avertissements de convergence

**Avertissement**: `ConvergenceWarning: Maximum number of iterations reached`

**Solution**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Problèmes liés aux graphiques

**Problème**: Les graphiques ne s’affichent pas dans Jupyter

**Solution**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Problème**: Les graphiques Seaborn ont un aspect différent ou provoquent des erreurs

**Solution**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Erreurs d’encodage

**Problème**: `UnicodeDecodeError` lors de la lecture de fichiers

**Solution**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Problèmes de performances

### Exécution lente des notebooks

**Problème**: L’exécution des notebooks est très lente

**Solution**:
1. **Redémarrez le noyau pour libérer de la mémoire**: `Kernel → Restart`
2. **Fermez les notebooks inutilisés** afin de libérer des ressources
3. **Utilisez des échantillons de données plus petits pour les tests**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Profilez votre code** pour repérer les goulots d’étranglement :
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Utilisation élevée de la mémoire

**Problème**: Le système manque de mémoire

**Solution**:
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

## Environnement et configuration

### Problèmes liés aux environnements virtuels

**Problème**: L’environnement virtuel ne s’active pas

**Solution**:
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

**Problème**: Les packages sont installés, mais introuvables dans le notebook

**Solution**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Problèmes liés à Git

**Problème**: Impossible de récupérer les dernières modifications : conflits de fusion

**Solution**:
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

### Intégration à VS Code

**Problème**: Les notebooks Jupyter ne s’ouvrent pas dans VS Code

**Solution**:
1. Installez l’extension Python dans VS Code
2. Installez l’extension Jupyter dans VS Code
3. Sélectionnez le bon interpréteur Python : `Ctrl+Shift+P` → « Python: Select Interpreter »
4. Redémarrez VS Code

---

## Ressources supplémentaires

- **Discussions sur Discord**: [Posez vos questions et partagez des solutions dans le canal #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [Modules ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Tutoriels vidéo**: [Playlist YouTube](https://aka.ms/ml-beginners-videos)
- **Suivi des problèmes**: [Signalez des bogues](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Vous rencontrez toujours des problèmes ?

Si vous avez essayé les solutions ci-dessus et que vous rencontrez toujours des problèmes :

1. **Recherchez parmi les problèmes existants**: [Problèmes GitHub](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Consultez les discussions sur Discord**: [Discussions sur Discord](https://aka.ms/foundry/discord)
3. **Ouvrez un nouveau problème**: Indiquez :
   - Votre système d’exploitation et sa version
   - la version de Python/la version de R
   - le message d’erreur (la trace complète de l’erreur)
   - Les étapes pour reproduire le problème
   - Ce que vous avez déjà essayé

Nous sommes là pour vous aider! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->