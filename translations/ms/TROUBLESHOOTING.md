# Panduan Penyelesaian Masalah

Panduan ini membantu anda menyelesaikan masalah lazim semasa menggunakan kurikulum Machine Learning for Beginners. Jika anda tidak menemui penyelesaian di sini, sila semak [Perbincangan Discord](https://aka.ms/foundry/discord) atau [buka isu](https://github.com/microsoft/ML-For-Beginners/issues).

## Kandungan

- [Masalah Pemasangan](#installation-issues)
- [Masalah Jupyter Notebook](#jupyter-notebook-issues)
- [Masalah Pakej Python](#python-package-issues)
- [Masalah Persekitaran R](#r-environment-issues)
- [Masalah Aplikasi Kuiz](#quiz-application-issues)
- [Masalah Data dan Laluan Fail](#data-and-file-path-issues)
- [Mesej Ralat Lazim](#common-error-messages)
- [Masalah Prestasi](#performance-issues)
- [Persekitaran dan Konfigurasi](#environment-and-configuration)

---

## Masalah Pemasangan

### Pemasangan Python

**Masalah**: `python: command not found`

**Penyelesaian**:
1. Pasang Python 3.11 atau lebih baharu daripada [python.org](https://www.python.org/downloads/)
2. Sahkan pemasangan: `python --version` atau `python3 --version`
3. Pada macOS/Linux, anda mungkin perlu menggunakan `python3` dan bukannya `python`

**Masalah**: Beberapa versi Python menyebabkan konflik

**Penyelesaian**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Pemasangan Jupyter

**Masalah**: `jupyter: command not found`

**Penyelesaian**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Masalah**: Jupyter tidak dibuka dalam pelayar

**Penyelesaian**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Pemasangan R

**Masalah**: Pakej R tidak dapat dipasang

**Penyelesaian**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Masalah**: IRkernel tidak tersedia dalam Jupyter

**Penyelesaian**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Masalah Jupyter Notebook

### Masalah Kernel

**Masalah**: Kernel asyik terhenti atau dimulakan semula

**Penyelesaian**:
1. Mulakan semula kernel: `Kernel → Restart`
2. Kosongkan output dan mulakan semula: `Kernel → Restart & Clear Output`
3. Semak masalah memori (lihat [Masalah Prestasi](#performance-issues))
4. Cuba jalankan sel satu demi satu untuk mengenal pasti kod yang bermasalah

**Masalah**: Kernel Python yang salah dipilih

**Penyelesaian**:
1. Semak kernel semasa: `Kernel → Change Kernel`
2. Pilih versi Python yang betul
3. Jika kernel tiada, cipta kernel:
```bash
python -m ipykernel install --user --name=ml-env
```

**Masalah**: Kernel tidak dapat dimulakan

**Penyelesaian**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Masalah Sel Notebook

**Masalah**: Sel sedang berjalan tetapi output tidak dipaparkan

**Penyelesaian**:
1. Semak sama ada sel masih berjalan (cari `[*]` penunjuk)
2. Mulakan semula kernel dan jalankan semua sel: `Kernel → Restart & Run All`
3. Semak konsol pelayar untuk ralat JavaScript (F12)

**Masalah**: Tidak dapat menjalankan sel - tiada respons apabila mengklik "Run"

**Penyelesaian**:
1. Semak sama ada pelayan Jupyter masih berjalan dalam terminal
2. Muat semula halaman pelayar
3. Tutup dan buka semula notebook
4. Mulakan semula pelayan Jupyter

---

## Masalah Pakej Python

### Ralat Import

**Masalah**: `ModuleNotFoundError: No module named 'sklearn'`

**Penyelesaian**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Masalah**: `ImportError: cannot import name 'X' from 'sklearn'`

**Penyelesaian**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Konflik Versi

**Masalah**: Ralat ketidakserasian versi pakej

**Penyelesaian**:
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

**Masalah**: `pip install` gagal dengan ralat kebenaran

**Penyelesaian**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Masalah Pemuatan Data

**Masalah**: `FileNotFoundError` semasa memuatkan fail CSV

**Penyelesaian**:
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

## Masalah Persekitaran R

### Pemasangan Pakej

**Masalah**: Pemasangan pakej gagal dengan ralat kompilasi

**Penyelesaian**:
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

**Masalah**: `tidyverse` tidak dapat dipasang

**Penyelesaian**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Masalah RMarkdown

**Masalah**: RMarkdown tidak dapat dipaparkan

**Penyelesaian**:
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

## Masalah Aplikasi Kuiz

### Binaan dan Pemasangan

**Masalah**: `npm install` gagal

**Penyelesaian**:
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

**Masalah**: Port 8080 sudah digunakan

**Penyelesaian**:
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

### Ralat Binaan

**Masalah**: `npm run build` gagal

**Penyelesaian**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Masalah**: Ralat lint menghalang binaan

**Penyelesaian**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Masalah Data dan Laluan Fail

### Masalah Laluan

**Masalah**: Fail data tidak ditemui semasa menjalankan notebook

**Penyelesaian**:
1. **Sentiasa jalankan notebook dari direktori yang mengandunginya**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Semak laluan relatif dalam kod**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Gunakan laluan mutlak jika perlu**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Fail Data Tiada

**Masalah**: Fail set data tiada

**Penyelesaian**:
1. Semak sama ada data sepatutnya berada dalam repositori - kebanyakan set data disertakan
2. Sesetengah pelajaran mungkin memerlukan data dimuat turun - semak README pelajaran
3. Pastikan anda telah mengambil perubahan terkini:
   ```bash
   git pull origin main
   ```

---

## Mesej Ralat Lazim

### Ralat Memori

**Ralat**: `MemoryError` atau kernel terhenti semasa memproses data

**Penyelesaian**:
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

### Amaran Penumpuan

**Amaran**: `ConvergenceWarning: Maximum number of iterations reached`

**Penyelesaian**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Masalah Plot

**Masalah**: Plot tidak dipaparkan dalam Jupyter

**Penyelesaian**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Masalah**: Plot Seaborn kelihatan berbeza atau menyebabkan ralat

**Penyelesaian**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Ralat Pengekodan

**Masalah**: `UnicodeDecodeError` semasa membaca fail

**Penyelesaian**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Masalah Prestasi

### Pelaksanaan Notebook Perlahan

**Masalah**: Notebook mengambil masa yang sangat lama untuk dijalankan

**Penyelesaian**:
1. **Mulakan semula kernel untuk membebaskan memori**: `Kernel → Restart`
2. **Tutup notebook yang tidak digunakan** untuk membebaskan sumber
3. **Gunakan sampel data yang lebih kecil untuk pengujian**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Profilkan kod anda** untuk mencari kesesakan prestasi:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Penggunaan Memori Tinggi

**Masalah**: Sistem kehabisan memori

**Penyelesaian**:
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

## Persekitaran dan Konfigurasi

### Masalah Persekitaran Maya

**Masalah**: Persekitaran maya tidak diaktifkan

**Penyelesaian**:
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

**Masalah**: Pakej dipasang tetapi tidak ditemui dalam notebook

**Penyelesaian**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Masalah Git

**Masalah**: Tidak dapat mengambil perubahan terkini - konflik cantuman

**Penyelesaian**:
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

### Integrasi VS Code

**Masalah**: Notebook Jupyter tidak dapat dibuka dalam VS Code

**Penyelesaian**:
1. Pasang sambungan Python dalam VS Code
2. Pasang sambungan Jupyter dalam VS Code
3. Pilih pentafsir Python yang betul: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. Mulakan semula VS Code

---

## Sumber Tambahan

- **Perbincangan Discord**: [Ajukan soalan dan kongsi penyelesaian dalam saluran #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [Modul ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Tutorial Video**: [Senarai Main YouTube](https://aka.ms/ml-beginners-videos)
- **Penjejak Isu**: [Laporkan pepijat](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Masih Menghadapi Masalah?

Jika anda telah mencuba penyelesaian di atas tetapi masih menghadapi masalah:

1. **Cari isu sedia ada**: [Isu GitHub](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Semak perbincangan dalam Discord**: [Perbincangan Discord](https://aka.ms/foundry/discord)
3. **Buka isu baharu**: Sertakan:
   - Sistem pengendalian dan versinya
   - versi Python/versi R
   - Mesej ralat (jejak balik penuh)
   - Langkah untuk menghasilkan semula masalah
   - Perkara yang telah anda cuba

Kami sedia membantu! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->