# Guía de solución de problemas

Esta guía te ayuda a resolver problemas comunes al trabajar con el plan de estudios de Machine Learning for Beginners. Si no encuentras aquí una solución, consulta nuestras [conversaciones en Discord](https://aka.ms/foundry/discord) o [abre un problema](https://github.com/microsoft/ML-For-Beginners/issues).

## Índice

- [Problemas de instalación](#installation-issues)
- [Problemas con los cuadernos de Jupyter](#jupyter-notebook-issues)
- [Problemas con los paquetes de Python](#python-package-issues)
- [Problemas con el entorno de R](#r-environment-issues)
- [Problemas con la aplicación de cuestionarios](#quiz-application-issues)
- [Problemas con los datos y las rutas de archivos](#data-and-file-path-issues)
- [Mensajes de error comunes](#common-error-messages)
- [Problemas de rendimiento](#performance-issues)
- [Entorno y configuración](#environment-and-configuration)

---

## Problemas de instalación

### Instalación de Python

**Problema**: `python: command not found`

**Solución**:
1. Instala Python 3.11 o una versión posterior desde [python.org](https://www.python.org/downloads/)
2. Verifica la instalación: `python --version` o `python3 --version`
3. En macOS/Linux, quizá tengas que usar `python3` en lugar de `python`

**Problema**: Los conflictos entre varias versiones de Python

**Solución**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Instalación de Jupyter

**Problema**: `jupyter: command not found`

**Solución**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Problema**: Jupyter no se abre en el navegador

**Solución**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Instalación de R

**Problema**: No se pueden instalar los paquetes de R

**Solución**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Problema**: IRkernel no está disponible en Jupyter

**Solución**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Problemas con los cuadernos de Jupyter

### Problemas con el kernel

**Problema**: El kernel sigue fallando o reiniciándose

**Solución**:
1. Reinicia el kernel: `Kernel → Restart`
2. Borra la salida y reinicia: `Kernel → Restart & Clear Output`
3. Comprueba si hay problemas de memoria (consulta [Problemas de rendimiento](#performance-issues))
4. Prueba a ejecutar las celdas de una en una para identificar el código problemático

**Problema**: Se seleccionó un kernel de Python incorrecto

**Solución**:
1. Comprueba el kernel actual: `Kernel → Change Kernel`
2. Selecciona la versión correcta de Python
3. Si falta el kernel, créalo:
```bash
python -m ipykernel install --user --name=ml-env
```

**Problema**: El kernel no se inicia

**Solución**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Problemas con las celdas del cuaderno

**Problema**: Las celdas se ejecutan, pero no muestran resultados

**Solución**:
1. Comprueba si la celda sigue ejecutándose (busca el `[*]` indicador)
2. Reinicia el kernel y ejecuta todas las celdas: `Kernel → Restart & Run All`
3. Comprueba si hay errores de JavaScript en la consola del navegador (F12)

**Problema**: No se pueden ejecutar las celdas: no ocurre nada al hacer clic en «Ejecutar»

**Solución**:
1. Comprueba si el servidor de Jupyter sigue ejecutándose en la terminal
2. Actualiza la página del navegador
3. Cierra y vuelve a abrir el cuaderno
4. Reinicia el servidor de Jupyter

---

## Problemas con los paquetes de Python

### Errores de importación

**Problema**: `ModuleNotFoundError: No module named 'sklearn'`

**Solución**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Problema**: `ImportError: cannot import name 'X' from 'sklearn'`

**Solución**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Conflictos de versiones

**Problema**: Errores de incompatibilidad entre versiones de paquetes

**Solución**:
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

**Problema**: `pip install` falla con errores de permisos

**Solución**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Problemas al cargar datos

**Problema**: `FileNotFoundError` al cargar archivos CSV

**Solución**:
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

## Problemas con el entorno de R

### Instalación de paquetes

**Problema**: La instalación del paquete falla con errores de compilación

**Solución**:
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

**Problema**: `tidyverse` no se instala

**Solución**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Problemas con RMarkdown

**Problema**: RMarkdown no se renderiza

**Solución**:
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

## Problemas con la aplicación de cuestionarios

### Compilación e instalación

**Problema**: `npm install` falla

**Solución**:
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

**Problema**: El puerto 8080 ya está en uso

**Solución**:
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

### Errores de compilación

**Problema**: `npm run build` falla

**Solución**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Problema**: Los errores de linting impiden la compilación

**Solución**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Problemas con los datos y las rutas de archivos

### Problemas con las rutas

**Problema**: No se encuentran los archivos de datos al ejecutar los cuadernos

**Solución**:
1. **Ejecuta siempre los cuadernos desde el directorio que los contiene**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Comprueba las rutas relativas en el código**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Usa rutas absolutas si es necesario**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Faltan archivos de datos

**Problema**: Faltan archivos del conjunto de datos

**Solución**:
1. Comprueba si los datos deben estar en el repositorio: la mayoría de los conjuntos de datos están incluidos
2. Algunas lecciones pueden requerir que descargues datos; consulta el README de la lección
3. Asegúrate de haber descargado los cambios más recientes:
   ```bash
   git pull origin main
   ```

---

## Mensajes de error comunes

### Errores de memoria

**Error**: `MemoryError` o el kernel falla al procesar datos

**Solución**:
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

### Advertencias de convergencia

**Advertencia**: `ConvergenceWarning: Maximum number of iterations reached`

**Solución**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Problemas con los gráficos

**Problema**: Los gráficos no se muestran en Jupyter

**Solución**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Problema**: Los gráficos de Seaborn se ven distintos o generan errores

**Solución**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Errores de codificación

**Problema**: `UnicodeDecodeError` al leer archivos

**Solución**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Problemas de rendimiento

### Ejecución lenta de los cuadernos

**Problema**: Los cuadernos tardan mucho en ejecutarse

**Solución**:
1. **Reinicia el kernel para liberar memoria**: `Kernel → Restart`
2. **Cierra los cuadernos que no uses** para liberar recursos
3. **Usa muestras de datos más pequeñas para las pruebas**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Analiza el rendimiento de tu código** para encontrar cuellos de botella:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Uso elevado de memoria

**Problema**: El sistema se está quedando sin memoria

**Solución**:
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

## Entorno y configuración

### Problemas con el entorno virtual

**Problema**: El entorno virtual no se activa

**Solución**:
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

**Problema**: Los paquetes están instalados, pero no se encuentran en el cuaderno

**Solución**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Problemas con Git

**Problema**: No se pueden descargar los cambios más recientes: hay conflictos de combinación

**Solución**:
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

### Integración con VS Code

**Problema**: Los cuadernos de Jupyter no se abren en VS Code

**Solución**:
1. Instala la extensión de Python en VS Code
2. Instala la extensión de Jupyter en VS Code
3. Selecciona el intérprete de Python correcto: `Ctrl+Shift+P` → «Python: Select Interpreter»
4. Reinicia VS Code

---

## Recursos adicionales

- **Conversaciones en Discord**: [Haz preguntas y comparte soluciones en el canal #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [Módulos de ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Tutoriales en video**: [Lista de reproducción de YouTube](https://aka.ms/ml-beginners-videos)
- **Seguimiento de problemas**: [Informa de errores](https://github.com/microsoft/ML-For-Beginners/issues)

---

## ¿Sigues teniendo problemas?

Si ya probaste las soluciones anteriores y sigues teniendo problemas:

1. **Busca problemas existentes**: [Problemas de GitHub](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Consulta las conversaciones en Discord**: [Conversaciones en Discord](https://aka.ms/foundry/discord)
3. **Abre un nuevo problema**: Incluye:
   - Tu sistema operativo y su versión
   - La versión de Python/La versión de R
   - El mensaje de error (el seguimiento completo de la pila)
   - Los pasos para reproducir el problema
   - Qué has probado hasta ahora

Estamos aquí para ayudarte! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->