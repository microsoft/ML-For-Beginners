# Panduan Pemecahan Masalah

Panduan ini membantu Anda mengatasi masalah umum saat menggunakan kurikulum Machine Learning for Beginners. Jika Anda tidak menemukan solusinya di sini, silakan kunjungi [Diskusi Discord](https://aka.ms/foundry/discord) atau [ajukan issue](https://github.com/microsoft/ML-For-Beginners/issues).

## Daftar Isi

- [Masalah Instalasi](#installation-issues)
- [Masalah Jupyter Notebook](#jupyter-notebook-issues)
- [Masalah Paket Python](#python-package-issues)
- [Masalah Lingkungan R](#r-environment-issues)
- [Masalah Aplikasi Kuis](#quiz-application-issues)
- [Masalah Data dan Jalur File](#data-and-file-path-issues)
- [Pesan Kesalahan Umum](#common-error-messages)
- [Masalah Kinerja](#performance-issues)
- [Lingkungan dan Konfigurasi](#environment-and-configuration)

---

## Masalah Instalasi

### Instalasi Python

**Masalah**: `python: command not found`

**Solusi**:
1. Instal Python 3.11 atau versi lebih baru dari [python.org](https://www.python.org/downloads/)
2. Verifikasi instalasi: `python --version` atau `python3 --version`
3. Di macOS/Linux, Anda mungkin perlu menggunakan `python3` alih-alih `python`

**Masalah**: Beberapa versi Python menimbulkan konflik

**Solusi**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Instalasi Jupyter

**Masalah**: `jupyter: command not found`

**Solusi**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Masalah**: Jupyter tidak terbuka di browser

**Solusi**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Instalasi R

**Masalah**: Paket R tidak dapat diinstal

**Solusi**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Masalah**: IRkernel tidak tersedia di Jupyter

**Solusi**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Masalah Jupyter Notebook

### Masalah Kernel

**Masalah**: Kernel terus berhenti atau dimulai ulang

**Solusi**:
1. Mulai ulang kernel: `Kernel → Restart`
2. Hapus output dan mulai ulang: `Kernel → Restart & Clear Output`
3. Periksa masalah memori (lihat [Masalah Kinerja](#performance-issues))
4. Coba jalankan sel satu per satu untuk mengidentifikasi kode yang bermasalah

**Masalah**: Kernel Python yang dipilih salah

**Solusi**:
1. Periksa kernel saat ini: `Kernel → Change Kernel`
2. Pilih versi Python yang benar
3. Jika kernel tidak ada, buat:
```bash
python -m ipykernel install --user --name=ml-env
```

**Masalah**: Kernel tidak dapat dimulai

**Solusi**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Masalah Sel Notebook

**Masalah**: Sel berjalan tetapi tidak menampilkan output

**Solusi**:
1. Periksa apakah sel masih berjalan (cari `[*]` indikator)
2. Mulai ulang kernel dan jalankan semua sel: `Kernel → Restart & Run All`
3. Periksa kesalahan JavaScript di konsol browser (F12)

**Masalah**: Tidak dapat menjalankan sel—tidak ada respons saat mengeklik "Run"

**Solusi**:
1. Periksa apakah server Jupyter masih berjalan di terminal
2. Muat ulang halaman browser
3. Tutup lalu buka kembali notebook
4. Mulai ulang server Jupyter

---

## Masalah Paket Python

### Kesalahan Impor

**Masalah**: `ModuleNotFoundError: No module named 'sklearn'`

**Solusi**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Masalah**: `ImportError: cannot import name 'X' from 'sklearn'`

**Solusi**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Konflik Versi

**Masalah**: Kesalahan ketidakcocokan versi paket

**Solusi**:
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

**Masalah**: `pip install` gagal karena kesalahan izin

**Solusi**:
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

**Masalah**: `FileNotFoundError` saat memuat file CSV

**Solusi**:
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

## Masalah Lingkungan R

### Instalasi Paket

**Masalah**: Instalasi paket gagal karena kesalahan kompilasi

**Solusi**:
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

**Masalah**: `tidyverse` tidak dapat diinstal

**Solusi**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Masalah RMarkdown

**Masalah**: RMarkdown tidak dapat dirender

**Solusi**:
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

## Masalah Aplikasi Kuis

### Build dan Instalasi

**Masalah**: `npm install` gagal

**Solusi**:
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

**Masalah**: Port 8080 sedang digunakan

**Solusi**:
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

### Kesalahan Build

**Masalah**: `npm run build` gagal

**Solusi**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Masalah**: Kesalahan linting menghalangi proses build

**Solusi**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Masalah Data dan Jalur File

### Masalah Jalur

**Masalah**: File data tidak ditemukan saat menjalankan notebook

**Solusi**:
1. **Selalu jalankan notebook dari direktori tempat notebook tersebut berada**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Periksa jalur relatif dalam kode**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Gunakan jalur absolut jika diperlukan**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### File Data Hilang

**Masalah**: File dataset hilang

**Solusi**:
1. Periksa apakah data seharusnya ada di repositori—sebagian besar dataset sudah disertakan
2. Beberapa pelajaran mungkin memerlukan pengunduhan data—lihat README pelajaran
3. Pastikan Anda sudah mengambil perubahan terbaru:
   ```bash
   git pull origin main
   ```

---

## Pesan Kesalahan Umum

### Kesalahan Memori

**Kesalahan**: `MemoryError` atau kernel berhenti saat memproses data

**Solusi**:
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

### Peringatan Konvergensi

**Peringatan**: `ConvergenceWarning: Maximum number of iterations reached`

**Solusi**:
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

**Masalah**: Plot tidak ditampilkan di Jupyter

**Solusi**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Masalah**: Plot Seaborn terlihat berbeda atau menimbulkan kesalahan

**Solusi**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Kesalahan Encoding

**Masalah**: `UnicodeDecodeError` saat membaca file

**Solusi**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Masalah Kinerja

### Eksekusi Notebook Lambat

**Masalah**: Notebook berjalan sangat lambat

**Solusi**:
1. **Mulai ulang kernel untuk mengosongkan memori**: `Kernel → Restart`
2. **Tutup notebook yang tidak digunakan** untuk mengosongkan sumber daya
3. **Gunakan sampel data yang lebih kecil untuk pengujian**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Buat profil kode Anda** untuk menemukan hambatan kinerja:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Penggunaan Memori Tinggi

**Masalah**: Memori sistem hampir habis

**Solusi**:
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

## Lingkungan dan Konfigurasi

### Masalah Lingkungan Virtual

**Masalah**: Lingkungan virtual tidak aktif

**Solusi**:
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

**Masalah**: Paket sudah diinstal tetapi tidak ditemukan di notebook

**Solusi**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Masalah Git

**Masalah**: Tidak dapat mengambil perubahan terbaru—konflik penggabungan

**Solusi**:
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

**Masalah**: Jupyter notebook tidak dapat dibuka di VS Code

**Solusi**:
1. Instal ekstensi Python di VS Code
2. Instal ekstensi Jupyter di VS Code
3. Pilih interpreter Python yang benar: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. Mulai ulang VS Code

---

## Sumber Daya Tambahan

- **Diskusi Discord**: [Ajukan pertanyaan dan bagikan solusi di #saluran ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [Modul ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Tutorial Video**: [Daftar Putar YouTube](https://aka.ms/ml-beginners-videos)
- **Pelacak Issue**: [Laporkan bug](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Masih Mengalami Masalah?

Jika Anda sudah mencoba solusi di atas tetapi masih mengalami masalah:

1. **Cari issue yang sudah ada**: [GitHub Issues](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Lihat diskusi di Discord**: [Diskusi Discord](https://aka.ms/foundry/discord)
3. **Buat issue baru**: Sertakan:
   - Sistem operasi dan versinya
   - Versi Python/Versi R
   - Pesan kesalahan (pelacakan tumpukan lengkap)
   - Langkah-langkah untuk mereproduksi masalah
   - Hal-hal yang sudah Anda coba

Kami siap membantu! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->